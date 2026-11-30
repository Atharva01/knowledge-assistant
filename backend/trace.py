"""What an agent run did, written to `runs` and `run_steps` (backend/models.py).

`RunRecorder` is a LangChain callback handler attached to one run in backend/routes/chat.py. It sees every model call and
tool call, writes each step as it finishes and the run row when it ends. It keeps tool arguments (cut to 500 characters) and
result sizes, never prompts, answers or tool results. A failure in here is logged by exception class and never reaches the user."""
import logging
import re
import time
import uuid
from datetime import UTC, datetime, timedelta

from langchain_core.callbacks import AsyncCallbackHandler
from sqlalchemy import delete, select, update
from sqlalchemy.orm import sessionmaker

from backend.metrics import observe_run
from backend.models import Message, Run, RunStep

log = logging.getLogger(__name__)
ARGS_MAX = 500


# "(paper.pdf, Section 3)", also after a ";". ponytail: a file name containing a comma or bracket is missed
CITATION = re.compile(r"[(;]\s*([^(),;]+?\.pdf),\s*([^();\n]+)", re.IGNORECASE)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def check_citations(answer: str, seen: dict[str, set[str]]) -> list[dict]:
    """Every (file, heading) citation in `answer`, each marked "supported" when the model was shown that file and a section of
    it with that heading (a heading path "A > B" counts for both parts, and a part may contain the cited words or the other way round)."""
    out = []
    for source, heading in CITATION.findall(answer):
        source, heading = source.strip(), heading.strip()
        shown = seen.get(_norm(source))
        parts = {p for h in shown or () for p in (h, *h.split(" > "))}
        want = _norm(heading)
        if shown is None:
            status = "file_not_seen"
        elif want and any(want in p or p in want for p in parts if p):
            status = "supported"
        else:
            status = "heading_not_seen"
        out.append({"source": source[:200], "heading": heading[:200], "status": status})
    return out


def _bare(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.strip().casefold()).rstrip("/")


def url_origin(url: str, said: str, context: str) -> str:
    """Where a web_fetch URL came from: "user" (the person wrote it in this conversation), "this_run" (it was in a passage or tool
    result the model read during this run: the way an injected link gets followed) or "unverified" (not found anywhere we can see)."""
    bare = _bare(url)
    if not bare:
        return "unverified"
    if bare in said.casefold():
        return "user"
    return "this_run" if bare in context.casefold() else "unverified"


def start(factory: sessionmaker, user_id: int, thread_id: str, client_run_id: str | None, request_id: str | None = None) -> "RunRecorder":
    """Record that a run began (so a crash leaves a 'running' row, not nothing) and return the recorder for it."""
    run_id = uuid.uuid4().hex
    with factory() as db:
        db.add(Run(id=run_id, user_id=user_id, thread_id=thread_id, client_run_id=client_run_id, request_id=request_id, status="running"))
        db.commit()
        said = "\n".join(db.scalars(select(Message.content).where(Message.thread_id == thread_id, Message.role == "user")))
    return RunRecorder(factory, run_id, said[-100_000:])


def tidy(factory: sessionmaker, keep_days: int) -> None:
    """At startup: a run still 'running' belongs to a process that no longer exists (needs a single uvicorn process, like
    uploads), and runs older than `keep_days` are deleted with their steps (0 = keep everything). Saved answers stay; they just lose the link."""
    now = datetime.now(UTC)
    with factory() as db:
        db.execute(update(Run).where(Run.status == "running").values(status="error", error="Interrupted", finished_at=now))
        if keep_days > 0:
            old = select(Run.id).where(Run.started_at < now - timedelta(days=keep_days))
            db.execute(update(Message).where(Message.run_id.in_(old)).values(run_id=None))
            db.execute(delete(RunStep).where(RunStep.run_id.in_(old)))
            db.execute(delete(Run).where(Run.id.in_(old)))
        db.commit()


def _via(metadata: dict) -> dict | None:
    """A step made inside a sub-agent carries its name in the run metadata (set by the tool that started it); mark it in `detail`."""
    return {"subagent": str(metadata["subagent"])[:64]} if metadata.get("subagent") else None


class RunRecorder(AsyncCallbackHandler):
    def __init__(self, factory: sessionmaker, run_id: str, said: str = ""):
        self.factory, self.run_id = factory, run_id
        self.said = said  # everything the person has written in this thread; read to classify web_fetch URLs, never stored
        self.context = ""  # passages and tool results the model read in this run (capped); same use, never stored
        self.open: dict = {}  # LangChain run id -> (step, perf_counter at start)
        self.steps: list[dict] = []
        self.seen: dict[str, set[str]] = {}  # file name (normalised) -> headings of the sections the model was shown; never stored
        self._seq = 0

    def _step(self, kind: str, name: str, **extra) -> dict:
        self._seq += 1
        step = {"seq": self._seq, "kind": kind, "name": name, "status": "ok", "error": None, "started_at": datetime.now(UTC),
                "duration_ms": 0, "input_tokens": None, "output_tokens": None, "args": None, "result_size": None, "detail": None}
        return step | extra

    def _begin(self, key, kind: str, name: str, **extra) -> None:
        self.open[key] = (self._step(kind, name, **extra), time.perf_counter())

    def _end(self, key, status: str = "ok", error: BaseException | None = None, **extra) -> None:
        if key not in self.open:
            return
        step, t0 = self.open.pop(key)
        step.update(extra, status=status, error=type(error).__name__ if error else None, duration_ms=round((time.perf_counter() - t0) * 1000))
        self._save(step)

    def _save(self, step: dict) -> None:
        """Write a finished step now, so /runs/{id} shows a run's progress while it is still going (and keeps the steps of a run
        that dies half way). A failed write is logged and dropped: tracing must not break the answer."""
        self.steps.append(step)
        try:
            with self.factory() as db:
                db.add(RunStep(run_id=self.run_id, **step))
                db.commit()
        except Exception as exc:  # noqa: BLE001
            log.warning("could not save a step of run %s (%s)", self.run_id, type(exc).__name__)

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        metadata = metadata or {}
        summarizing = str(metadata.get("langgraph_node", "")).startswith("SummarizationMiddleware")
        self._begin(run_id, "summarize" if summarizing else "llm", metadata.get("ls_model_name") or "unknown", detail=_via(metadata))

    async def on_llm_end(self, response, *, run_id, **kwargs):
        generations = response.generations[0] if response.generations else []
        usage = (getattr(generations[0].message, "usage_metadata", None) if generations else None) or {}
        self._end(run_id, input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))

    async def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, "error", error)

    async def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = serialized.get("name") or "unknown"
        detail = _via(kwargs.get("metadata") or {})
        if name == "web_fetch":
            detail = (detail or {}) | {"url_origin": url_origin(str((kwargs.get("inputs") or {}).get("url", "")), self.said, self.context)}
        self._begin(run_id, "tool", name, args=str(input_str)[:ARGS_MAX], detail=detail)

    async def on_tool_end(self, output, *, run_id, **kwargs):
        content = getattr(output, "content", output)
        content = content if isinstance(content, str) else str(content)
        self.context = (self.context + "\n" + content)[-200_000:]
        self._end(run_id, result_size=len(content))

    async def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, "error", error)

    async def on_custom_event(self, name, data, **kwargs):
        if name == "evidence":  # sent by the tools (agent/tools.py) for every file section the model was shown
            for source, heading in data["sections"]:
                self.seen.setdefault(_norm(source), set()).update([_norm(heading)] if heading else [])
        elif name == "prefetch":  # sent by agent/graph.py once the automatic search has finished
            self.note_prefetch(int(data["duration_ms"]), list(data["chunk_ids"]), str(data.get("text", "")))
        elif name == "gate":  # sent by agent/graph.py when the query gate has decided; it carries no message text
            self._save(self._step("gate", data["action"], duration_ms=int(data["duration_ms"]),
                                  detail={k: data[k] for k in ("label", "rule", "score", "error")},
                                  started_at=datetime.now(UTC) - timedelta(milliseconds=int(data["duration_ms"]))))

    def note_prefetch(self, duration_ms: int, chunk_ids: list[str], text: str = "") -> None:
        """The automatic search before the model call: one step with the ids of the passages it found (also used by /ask)."""
        self.context = (self.context + "\n" + text)[-200_000:]
        self._save(self._step("prefetch", "retrieve", duration_ms=duration_ms, detail={"chunk_ids": chunk_ids},
                              started_at=datetime.now(UTC) - timedelta(milliseconds=duration_ms)))

    def finish(self, status: str, answer: str = "") -> None:
        """Close the run: `status` is "ok", "paused", "error" or "cancelled". Steps still open when it ends are marked cancelled.
        `answer` is only read to check its citations; it is not stored."""
        for key in list(self.open):
            self._end(key, "cancelled")
        steps = sorted(self.steps, key=lambda s: s["seq"])
        calls = [s for s in steps if s["kind"] in ("llm", "summarize")]
        failed = next((s["error"] for s in steps if s["status"] == "error"), None)
        citations = check_citations(answer, self.seen)
        unsupported = sum(c["status"] != "supported" for c in citations)
        observe_run(status, sum(s["input_tokens"] or 0 for s in calls), sum(s["output_tokens"] or 0 for s in calls),
                    [(s["name"], s["status"]) for s in steps if s["kind"] == "tool"], unsupported)
        try:
            with self.factory() as db:
                run = db.get(Run, self.run_id)
                if run is not None:
                    run.status = status
                    run.error = failed or ("RunError" if status == "error" else None)
                    run.model = next((s["name"] for s in calls if s["kind"] == "llm"), None)
                    run.input_tokens = sum(s["input_tokens"] or 0 for s in calls)
                    run.output_tokens = sum(s["output_tokens"] or 0 for s in calls)
                    run.citations = citations or None
                    run.unsupported_citations = unsupported
                    run.finished_at = datetime.now(UTC)
                db.commit()
        except Exception as exc:  # the answer was already sent: losing its trace must not turn into an error  # noqa: BLE001
            log.warning("could not save the trace of run %s (%s)", self.run_id, type(exc).__name__)
