"""The query gate: decide what to do with a /chat message before any LLM call (docs/designs/query-gate-design.md).

A small local model only gives the message a label; the rules here choose the action. `decide` takes the label, search and
library functions as arguments, and keeps no state: what the next turn needs is stored on the gate's own reply message."""
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from agent.tools import headings
from app import settings
from app.ingest import markdown_path
from app.vectorstore import get_vector_store

log = logging.getLogger(__name__)

# what an unanswered ask_user call gets when the person types something else (backend/routes/chat.py)
CANCELLED = "The person did not answer and asked something else."

# The order is part of the question: changing it changed 4 of 30 labels in testing.
LABELS = {
    "specific": "Asks for a particular fact, method, number, explanation, or a summary or comparison focused on one topic",
    "summarize": "Asks for a summary or overview of a whole document, or what a document is about, naming no narrower topic",
    "compare": "Asks to compare whole documents, naming no particular aspect",
    "unclear": "Does not say what is wanted: too vague, a fragment, or random text",
}
INSTRUCTIONS = ("Which kind of request is `message`, sent in a chat about the person's research papers? "
                "Use `recent_conversation` to resolve words like it or that.")

CAPABILITIES = ("I answer questions about the papers you upload, with citations. You can ask about a fact, method or result, "
                "ask me to summarize a paper or compare two or three of them, or say \"list my papers\".")
UPLOAD_FIRST = "Upload a PDF first: I answer from your own papers."
ASK_CONTEXT = ("I'm not sure what you want to know. Ask about something in your papers, or ask me to summarize one "
               "or compare two of them.")

GREETINGS = {"hi", "hello", "hey", "help", "what can you do"}
LIST_PHRASES = {"list my papers", "list my documents", "show my papers", "what papers do i have", "which documents do i have"}
GENERIC_NAMES = {"article", "document", "file", "paper", "report", "thesis"}  # "this paper" does not name paper.pdf
FILLER = {"and", "both", "document", "documents", "just", "one", "paper", "papers", "please", "the", "this", "that", "with"}
NEEDED = {"summarize": (1, 1), "compare": (2, 3)}  # fewest and most papers a task takes

# characters read per paper for a task
OPENING_CHARS, INTRO_CHARS, ENDING_CHARS, WHOLE_CHARS = 4000, 5000, 3000, 12000


@dataclass
class Decision:
    action: str  # "pass" (today's flow) | "reply" (answer with `reply`, no LLM call) | "task" (run `task` on `sources`)
    rule: int  # the row of the design's table that decided; 0 = the gate itself failed
    reply: str = ""
    extra: dict = field(default_factory=dict)  # additional_kwargs of the reply message
    task: str = ""
    sources: list[str] = field(default_factory=list)
    label: str | None = None
    score: float | None = None
    docs: list[Document] | None = None  # the passages, when the gate already searched
    error: str | None = None  # exception class name


def _phrase(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(" .!?")


def _norm(text: str) -> str:
    return " ".join(text.casefold().replace("-", " ").replace("_", " ").split())


def _aliases(source: str, title: str) -> list[str]:
    """The ways a message can name this paper, normalised, longest first."""
    short = re.split(r":| - ", title)[0]
    names = {_norm(n) for n in (source.rsplit(".", 1)[0], title, short)}
    return sorted({_norm(source)} | {n for n in names if len(n) >= 4 and n not in GENERIC_NAMES}, key=len, reverse=True)


def _word(name: str) -> str:
    return rf"(?<!\w){re.escape(name)}(?!\w)"


def named(message: str, library: dict[str, str]) -> list[str]:
    text = _norm(message)
    return [s for s in sorted(library) if any(re.search(_word(a), text) for a in _aliases(s, library[s]))]


def cited(answer: str, library: dict[str, str]) -> list[str]:
    return [s for s in sorted(library) if re.search(rf"(?<![\w-]){re.escape(s)}", answer, re.IGNORECASE)]


def _unknown_files(message: str, library: dict[str, str]) -> list[str]:
    # endswith: of a file name with spaces only the last word is picked up here
    found = re.findall(r"[\w.\-]+\.pdf\b", message, re.IGNORECASE)
    return [f for f in found if not any(s.casefold().endswith(f.casefold()) for s in library)]


def _numbered(sources: list[str], library: dict[str, str]) -> str:
    return "\n".join(f"{i}. {s}" + (f" ({library[s]})" if library[s] else "") for i, s in enumerate(sources, 1))


def _ask_which(task: str, options: list[str], library: dict[str, str], fixed: list[str] | None = None, lead: str = "") -> Decision:
    fixed = fixed or []
    if task == "summarize":
        question = "Which paper should I summarize? Reply with its number or name."
    elif fixed:
        question = f"What should I compare {fixed[0]} with? Reply with one or two numbers or names."
    else:
        question = "Which papers should I compare? Reply with two or three numbers or names."
    return Decision("reply", 9, reply=f"{lead}{question}\n\n{_numbered(options, library)}",
                    extra={"gate": "question", "pending": {"task": task, "options": options, "fixed": fixed}})


def _choose(task: str, message: str, last_answer: str, library: dict[str, str]) -> Decision:
    """Which papers a task is about: the ones named, else the ones the last answer cited, else the only ones, else ask."""
    def run(sources: list[str]) -> Decision:
        return Decision("task", 9, task=task, sources=sorted(sources))

    names = named(message, library)
    fewest, most = NEEDED[task]
    if fewest <= len(names) <= most:
        return run(names)
    if len(names) > most:
        return _ask_which(task, names, library, lead="I can compare up to 3 papers at a time. " if task == "compare" else "")
    if unknown := _unknown_files(message, library):
        return Decision("reply", 9, reply=f"I don't have {unknown[0]}. Your papers:\n\n{_numbered(sorted(library), library)}",
                        extra={"gate": "reply"})
    if len(library) < fewest:
        return Decision("reply", 9, reply=f"I need two papers to compare, and you have only {next(iter(library))}.",
                        extra={"gate": "reply"})
    mentioned = [s for s in cited(last_answer, library) if s not in names]
    if names:  # a comparison with one paper named: the one other paper under discussion completes it
        if len(mentioned) == 1:
            return run(names + mentioned)
        return _ask_which(task, [s for s in sorted(library) if s not in names], library, fixed=names)
    if fewest <= len(mentioned) <= most:
        return run(mentioned)
    if len(library) == fewest:
        return run(list(library))
    return _ask_which(task, sorted(library), library)


def _pending_answer(message: str, pending: dict, library: dict[str, str]) -> list[str] | None:
    """The papers for the waiting task when `message` answers "which paper?" and nothing else, otherwise None."""
    options = [s for s in pending["options"] if s in library]
    text = message.strip().casefold()
    if re.fullmatch(r"(?:\d+|and|[\s#,&.])+", text) and re.search(r"\d", text):
        numbers = [int(n) for n in re.findall(r"\d+", text)]
        if not all(1 <= n <= len(pending["options"]) for n in numbers):
            return None
        chosen = [pending["options"][n - 1] for n in numbers]
    else:
        chosen = named(message, {s: library[s] for s in options})
        rest = _norm(message)
        for source in chosen:
            for alias in _aliases(source, library[source]):
                rest = re.sub(_word(alias), " ", rest)
        if not chosen or not set(re.findall(r"\w+", rest)) <= FILLER:  # a real question that mentions a paper is not an answer
            return None
    sources = sorted(set(pending["fixed"]) | set(chosen))
    fewest, most = NEEDED[pending["task"]]
    return sources if fewest <= len(sources) <= most and set(sources) <= set(library) else None


def _asked_before(before: list[AnyMessage]) -> bool:
    """Was the last turn a question? Then this message may be a short answer to it, and must not be sent back."""
    if not before:
        return False
    last = before[-1]
    if isinstance(last, ToolMessage):  # a cancelled ask_user pause: the results of that step end the history
        tail = []
        for m in reversed(before):
            if not isinstance(m, ToolMessage):
                break
            tail.append(m.text)
        return CANCELLED in tail
    return isinstance(last, AIMessage) and (last.additional_kwargs.get("gate") == "question" or last.text.rstrip().endswith("?"))


def _recent(before: list[AnyMessage]) -> list[str]:
    """The last question and the last answer, cut short: the model's context is small."""
    user = next((m.text for m in reversed(before)
                 if isinstance(m, HumanMessage) and m.additional_kwargs.get("lc_source") != "summarization"), "")
    answer = next((m.text for m in reversed(before) if isinstance(m, AIMessage) and m.text.strip()), "")
    return [f"{who}: {text[:300]}" for who, text in (("user", user), ("assistant", answer)) if text]


def decide(
    messages: list[AnyMessage], *, library: Callable[[], dict[str, str]], classify: Callable[[str, list[str]], str],
    search: Callable[[], tuple[list[Document], float]],
) -> Decision:
    """`messages` is the conversation, ending with the new question. `library` is {file name: title}. Never raises:
    a broken gate must not block a real question, so any failure means today's flow."""
    try:
        return _decide(messages, library, classify, search)
    except Exception as exc:  # noqa: BLE001
        log.warning("query gate failed (%s)", type(exc).__name__)
        return Decision("pass", 0, error=type(exc).__name__)


def _decide(messages, library, classify, search) -> Decision:
    at = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    message, before = messages[at].text, messages[:at]
    if re.search(r"https?://", message, re.IGNORECASE):
        return Decision("pass", 2)
    if _phrase(message) in GREETINGS:
        return Decision("reply", 3, reply=CAPABILITIES, extra={"gate": "reply"})
    papers = library()
    if _phrase(message) in LIST_PHRASES:
        reply = f"Your papers:\n\n{_numbered(sorted(papers), papers)}" if papers else f"You have no papers yet. {UPLOAD_FIRST}"
        return Decision("reply", 4, reply=reply, extra={"gate": "reply"})
    if not papers:
        return Decision("reply", 5, reply=UPLOAD_FIRST, extra={"gate": "reply"})

    last = before[-1] if before and isinstance(before[-1], AIMessage) else None
    if last and (pending := last.additional_kwargs.get("pending")):
        if sources := _pending_answer(message, pending, papers):
            return Decision("task", 6, task=pending["task"], sources=sources)
    if len(message) > settings.GATE_MAX_CHARS:
        return Decision("pass", 7)

    try:
        label = classify(message, _recent(before))
    except Exception as exc:  # noqa: BLE001  # no model, old Ollama, timeout, strange answer
        log.warning("query gate model failed (%s)", type(exc).__name__)
        return Decision("pass", 8, error=type(exc).__name__)

    if label in NEEDED:
        # a gate reply lists files the person did not discuss, so it never counts as citing them
        answer = last.text if last and not last.additional_kwargs.get("gate") else ""
        decision = _choose(label, message, answer, papers)
        decision.label = label
        return decision
    if label == "unclear":
        docs, score = search()
        if score < settings.GATE_MIN_RERANK and not _asked_before(before):
            return Decision("reply", 10, reply=ASK_CONTEXT, extra={"gate": "question"}, label=label, score=score)
        return Decision("pass", 11, label=label, score=score, docs=docs)
    return Decision("pass", 11, label=label)


# ---- what the app already knows ----

def library_titles(owner: int | None) -> dict[str, str]:
    """{file name: title} of the owner's papers; the title is the document's first heading, "" if there is none."""
    titles = {}
    for source in sorted({d.metadata["source"] for d in get_vector_store(owner).scan()}):
        path = markdown_path(source, owner)
        titles[source] = next((t for _, _, t in headings(path.read_text(encoding="utf-8"))), "") if path.exists() else ""
    return titles


def _parts(md: str) -> list[tuple[int, int, int]]:
    """(first line, line after the last, character limit) of what a task reads: the text before the introduction (this holds
    the abstract even without an "Abstract" heading), the introduction and the ending; else the start of the document."""
    found, end_of_doc = headings(md), len(md.splitlines())

    def section(head: tuple[int, int, str], limit: int) -> tuple[int, int, int]:
        start, level, _ = head
        return start - 1, next((n - 1 for n, lv, _ in found if n > start and lv <= level), end_of_doc), limit

    intro = next((h for h in found if "introduction" in h[2].casefold()), None)
    if intro:
        later = [h for h in found if h[0] > intro[0]]
        for words in (("conclusion", "concluding"), ("discussion",), ("summary",)):
            if ending := next((h for h in later if any(w in h[2].casefold() for w in words)), None):
                return [(0, intro[0] - 1, OPENING_CHARS), section(intro, INTRO_CHARS), section(ending, ENDING_CHARS)]
    return [(0, end_of_doc, WHOLE_CHARS)]


def task_context(sources: list[str], read: Callable[[str], str | None]) -> tuple[str, list[tuple[str, str]]] | None:
    """The text a task gives the model, and the (file, heading) pairs in it (for the citation check). `read` returns a
    paper's markdown or None; None here means some paper cannot be read, so the task cannot run."""
    blocks, seen = [], []
    for source in sources:
        md = read(source)
        if not md:
            return None
        lines, pieces = md.splitlines(), []
        for start, stop, limit in _parts(md):
            piece = "\n".join(lines[start:stop])[:limit].strip()
            pieces.append(piece)
            seen += [(source, title) for n, _, title in headings(md) if start < n <= stop and title in piece]
        blocks.append(f"=== File: {source} ===\n" + "\n\n[...]\n\n".join(pieces))
    return "\n\n".join(blocks), seen


# ---- the model ----

def _ollama_url() -> str:
    """OLLAMA_HOST as the ollama library reads it: the scheme and the port may be left out."""
    host = (os.environ.get("OLLAMA_HOST") or "127.0.0.1").strip().rstrip("/")
    url = urlsplit(host if "://" in host else f"http://{host}")
    netloc = url.netloc.replace("0.0.0.0", "127.0.0.1")
    if url.port is None and url.scheme == "http":
        netloc += ":11434"
    return f"{url.scheme}://{netloc}"


def laya_label(message: str, recent: list[str], timeout: float | None = None) -> str:
    """Ask the decision model for one label. Ollama's /v1/systemone follows TypeSafe's Jev API; the ollama library has no call for it."""
    r = httpx.post(f"{_ollama_url()}/v1/systemone", timeout=timeout or settings.GATE_TIMEOUT, json={
        "model": settings.GATE_MODEL,
        "state": {"recent_conversation": recent, "message": message},
        "questions": {"kind": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": LABELS}},
        "keep_alive": -1,  # stay loaded: a reload can outlast the timeout, and then that message would skip the gate
    })
    r.raise_for_status()
    label = r.json()["answers"]["kind"]["choice"]
    if label not in LABELS:
        raise ValueError("unknown label")
    return label


def warm_up() -> None:
    """Load the model at startup, so the first question does not wait for it. A failure is logged, not fatal."""
    try:
        laya_label("warm-up", [], timeout=settings.GATE_LOAD_TIMEOUT)  # Ollama drops a load whose request gives up
    except Exception as exc:  # noqa: BLE001
        log.warning("query gate model is not available (%s): messages go through unlabelled", type(exc).__name__)
