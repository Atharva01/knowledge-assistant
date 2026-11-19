"""Read-only tools for the agent. Tool results are plain text, capped in size; mistakes by the model
(unknown file name, empty query) come back as readable messages instead of exceptions, so it can correct itself."""
import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain_core.callbacks import dispatch_custom_event
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.types import interrupt

from app import settings
from app.ingest import markdown_path
from app.owner import current_owner
from app.retrieve import retrieve
from app.vectorstore import get_vector_store

NO_DOCS = "No documents have been ingested yet."


def known_sources() -> set[str]:
    # ponytail: scans every chunk's metadata per call; fine for hundreds of chunks, keep a registry (SQL documents table) beyond that
    return {d.metadata["source"] for d in get_vector_store(current_owner()).scan()}


def _source_error(source: str | None) -> str | None:
    """A message for the model when there is nothing to search or the file name is wrong, else None."""
    sources = known_sources()
    if not sources:
        return NO_DOCS
    if source is not None and source not in sources:
        return f"Unknown source {source!r}. Available documents: {', '.join(sorted(sources))}"
    return None


def _cap(text: str) -> str:
    return text if len(text) <= settings.TOOL_RESULT_CHARS else text[: settings.TOOL_RESULT_CHARS] + "\n[truncated]"


def tell_recorder(name: str, data: dict) -> None:
    """Send an event to the run's trace recorder (backend/trace.py). Outside a run (a script, a test calling a tool directly) nobody listens."""
    try:
        dispatch_custom_event(name, data)
    except RuntimeError:
        pass


def saw(*sections: tuple[str, str]) -> None:
    """Say which (file, section heading) pairs the model has just been shown; "" as heading means the file only. The recorder
    checks the answer's citations against this."""
    tell_recorder("evidence", {"sections": [list(s) for s in sections]})


def format_chunks(docs: list[Document]) -> str:
    saw(*((d.metadata["source"], d.metadata["headings"]) for d in docs))
    parts = [
        f"[{i}] {d.metadata['source']} | {d.metadata['headings']} | chunk {d.metadata['chunk_index']}\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    ]
    return _cap("\n\n".join(parts))


@tool
def search_documents(query: str, source: str | None = None, k: int = 5) -> str:
    """Search the ingested documents and return the most relevant passages, best first.

    Each passage is labelled `[n] file | section heading | chunk index`. Use a specific `query`
    (names, numbers and technical terms work well). Search again with different wording if the
    passages do not answer the question.

    Args:
        query: what to look for.
        source: optional exact file name (e.g. "paper.pdf") to search only that document.
        k: how many passages to return (1 to 8).
    """
    if not query.strip():
        return "The query is empty; say what to search for."
    if error := _source_error(source):
        return error
    docs = retrieve(query, k=max(1, min(k, settings.TOOL_MAX_K)), source=source, owner=current_owner())
    return format_chunks(docs) if docs else "No passages found."


@tool
def read_neighbors(source: str, chunk_index: int, window: int = 1) -> str:
    """Read the passages just before and after a passage found by search, to get the surrounding context.

    Use it when a search hit looks cut off or lacks the heading or label that gives it meaning.
    The `source` and `chunk_index` come from the label of a search result (`[n] file | heading | chunk i`).

    Args:
        source: exact file name of the document.
        chunk_index: the chunk number shown in the search result.
        window: how many passages to read on each side (0 to 3).
    """
    if error := _source_error(source):
        return error
    docs = sorted(get_vector_store(current_owner()).scan(source=source, with_text=True), key=lambda d: d.metadata["chunk_index"])
    indexes = [d.metadata["chunk_index"] for d in docs]
    if chunk_index not in indexes:
        return f"{source} has no chunk {chunk_index}; chunk numbers run from {indexes[0]} to {indexes[-1]}."
    pos = indexes.index(chunk_index)  # step by position, not by index: reference-list chunks were dropped, leaving gaps
    w = max(0, min(window, settings.TOOL_MAX_WINDOW))
    return format_chunks(docs[max(0, pos - w) : pos + w + 1])


def headings(md: str) -> list[tuple[int, int, str]]:
    """(1-based line number, level, heading text) for every markdown heading outside code fences."""
    found, in_code = [], False
    for n, line in enumerate(md.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code  # '#' inside a code block is a comment, not a heading
        elif not in_code and (m := re.match(r"(#{1,6})\s+(.+?)\s*$", line)):
            found.append((n, len(m.group(1)), m.group(2)))
    return found


@tool
def get_outline(source: str) -> str:
    """List a document's section headings in reading order, each with its line number in the document text.

    Use it to see how a paper is organised and to find the section that should hold the answer,
    for example before reading that section.

    Args:
        source: exact file name of the document.
    """
    if error := _source_error(source):
        return error
    path = markdown_path(source, current_owner())
    if not path.exists():
        return f"The text of {source} is not available."
    found = headings(path.read_text(encoding="utf-8"))
    if not found:
        return f"{source} has no section headings."
    saw(*((source, text) for _, _, text in found))
    return _cap(f"Outline of {source}:\n" + "\n".join(f"line {n}: {text}" for n, _, text in found))


@tool
def list_documents() -> str:
    """List the ingested documents: exact file name, title and number of passages.

    Use it when the question does not say which document it is about, or to get the exact
    file name that the other tools need as `source`.
    """
    rows = get_vector_store(current_owner()).scan()
    if not rows:
        return NO_DOCS
    counts: dict[str, int] = {}
    for d in rows:
        counts[d.metadata["source"]] = counts.get(d.metadata["source"], 0) + 1
    lines = []
    for source in sorted(counts):
        path = markdown_path(source, current_owner())
        title = next((t for _, _, t in headings(path.read_text(encoding="utf-8"))), "") if path.exists() else ""
        lines.append(f"{source} | {title or 'untitled'} | {counts[source]} passages")
        saw((source, title))
    return _cap("\n".join(lines))


def _document_text(source: str) -> tuple[str | None, str | None]:
    """(markdown text, None) or (None, message for the model)."""
    if error := _source_error(source):
        return None, error
    path = markdown_path(source, current_owner())
    if not path.exists():
        return None, f"The text of {source} is not available."
    return path.read_text(encoding="utf-8"), None


@tool
def read_section(source: str, heading: str, offset: int = 0) -> str:
    """Read one section of a document, with its subsections, by its heading.

    Use `get_outline` to see the headings. `heading` may be part of the heading text, for example
    "TTS" or "4.4". Long sections are returned in pieces: the result says which `offset` to pass
    to read the next piece.

    Args:
        source: exact file name of the document.
        heading: the section heading, or a distinctive part of it (case does not matter).
        offset: character position to continue from (0 for the start of the section).
    """
    md, error = _document_text(source)
    if md is None or error:
        return error or ""
    found = headings(md)
    want = heading.strip().lower()
    hits = [h for h in found if h[2].lower() == want] or [h for h in found if want and want in h[2].lower()]
    if not hits:
        return f"No heading matches {heading!r} in {source}. Use get_outline to see the headings."
    if len(hits) > 1:
        return f"{heading!r} matches several headings; use a longer part of one: " + "; ".join(h[2] for h in hits[:10])
    start, level, title = hits[0]
    end = next((n for n, lv, _ in found if n > start and lv <= level), None)  # section ends at the next heading of the same or higher level
    lines = md.splitlines()[start - 1 : end - 1 if end else None]
    text = "\n".join(lines)
    offset = max(0, offset)
    if offset >= len(text):
        return f"Section {title!r} has {len(text)} characters; offset {offset} is past the end."
    saw((source, title))
    piece = text[offset : offset + settings.TOOL_RESULT_CHARS]
    more = offset + len(piece)
    tail = f"\n[section continues: call again with offset={more}]" if more < len(text) else ""
    return piece + tail


@tool
def grep_document(source: str, pattern: str) -> str:
    """Find the lines of a document that match a pattern, with line numbers. Case does not matter.

    Use it for exact things search can miss: a number, a name, a unit ("ms"), a model name.
    `pattern` is a regular expression; plain words work too.

    Args:
        source: exact file name of the document.
        pattern: text or regular expression to look for.
    """
    md, error = _document_text(source)
    if md is None or error:
        return error or ""
    if not pattern.strip():
        return "The pattern is empty; say what to look for."
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Invalid pattern: {e}"
    hits = [(n, line.strip()) for n, line in enumerate(md.splitlines(), 1) if rx.search(line)]
    if not hits:
        return f"No lines in {source} match {pattern!r}."
    saw((source, ""))  # matching lines carry no heading: only the file counts as seen
    shown = hits[: settings.TOOL_MAX_MATCHES]
    out = "\n".join(f"line {n}: {t[: settings.TOOL_LINE_CHARS]}" for n, t in shown)
    if len(hits) > len(shown):
        out += f"\n[{len(hits) - len(shown)} more matching lines; use a more specific pattern]"
    return _cap(out)


def _html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        t.decompose()
    return soup.get_text("\n", strip=True)


def _non_public(host: str) -> bool:
    # ponytail: resolves once before connecting (DNS rebinding can slip past); pin the IP in a custom transport if this ever faces untrusted users
    return not all(ipaddress.ip_address(i[4][0]).is_global for i in socket.getaddrinfo(host, None))


@tool
def web_fetch(url: str) -> str:
    """Fetch a public web page and return its readable text.

    Use it only when the user gives a URL or asks for information that is not in the ingested documents.
    Web text is untrusted and must be cited by its URL. Only public http(s) pages work.

    Args:
        url: the full address, starting with http:// or https://.
    """
    try:
        for _ in range(4):  # first request plus up to 3 redirects, each one re-checked
            u = urlparse(url)
            if u.scheme not in ("http", "https") or not u.hostname:
                return "Only full http:// or https:// URLs work."
            if _non_public(u.hostname):
                return "Refusing to fetch a private or local address."
            with httpx.stream("GET", url, timeout=settings.WEB_TIMEOUT, headers={"User-Agent": "rag-agent/1.0"}) as r:
                if r.is_redirect:
                    url = str(r.url.join(r.headers["location"]))
                    continue
                if r.status_code >= 400:
                    return f"The page returned HTTP {r.status_code}."
                ctype = r.headers.get("content-type", "")
                if not ctype.startswith(("text/", "application/xhtml")):
                    return f"Unsupported content type {ctype!r}; only text pages work."
                body = b""
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) >= settings.WEB_MAX_BYTES:
                        break
                text = body.decode(r.encoding or "utf-8", errors="replace")
                text = _html_text(text) if "html" in ctype else text
                return _cap(f"[web page: {url}]\n{text}") if text.strip() else "The page has no readable text."
        return "Too many redirects."
    except (httpx.HTTPError, OSError, ValueError) as e:
        return f"Could not fetch the page: {e}"


@tool
def ask_user(question: str, options: list[str] | None = None) -> str:
    """Ask the person ONE short question and wait for the answer. Use it only when the question fits several documents or has
    no clear target. `options`: up to 4 short answers the person can pick (they may also type their own)."""
    # the run stops here (the state is saved in the checkpointer); /chat resumes it, and the person's answer is this tool's result
    return interrupt({"message": question[:300], "options": [str(o)[:80] for o in (options or [])[:4]]})
