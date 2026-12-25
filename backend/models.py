from datetime import UTC, date, datetime

from sqlalchemy import JSON, Date, DateTime, ForeignKey, Index, Text, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base


def now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    """A person who can log in. Accounts come from the command line (`python -m backend.create_user`), the sign-up page, or Google sign-in."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(unique=True)
    password_hash: Mapped[str | None]  # scrypt, "salt$digest"; NULL for accounts that only sign in with Google
    google_sub: Mapped[str | None] = mapped_column(unique=True, default=None)  # Google's stable user id
    email: Mapped[str | None] = mapped_column(default=None)
    role: Mapped[str] = mapped_column(default="user", server_default="user")  # "user" | "admin"
    status: Mapped[str] = mapped_column(default="active", server_default="active")  # "active" | "pending" (awaiting approval) | "disabled"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Thread(Base):
    """One conversation, owned by one user. The agent's memory is in the LangGraph checkpointer under the same id."""

    __tablename__ = "threads"

    id: Mapped[str] = mapped_column(primary_key=True)  # the AG-UI threadId
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), index=True)  # NULL = from before logins existed: belongs to nobody and is never shown
    title: Mapped[str]  # first user message, shortened
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Message(Base):
    """What the person saw in a conversation (their questions, the answers). Kept apart from the agent's own memory in
    the checkpointer, which summarization trims: the page must never lose history because the agent's context shrank."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)  # also the display order
    thread_id: Mapped[str] = mapped_column(index=True)
    role: Mapped[str]  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text)
    run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id"))  # the agent run that wrote this answer (NULL for questions and older rows)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Run(Base):
    """One agent run (one POST /chat): who asked, how it ended, what it cost. The steps are in `run_steps`. Never holds the
    prompt or the answer (the answer is in `messages`, linked by `run_id`), so this table is safe to keep and to show."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(primary_key=True)  # made by the server; the client's runId is not trusted to be unique
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    thread_id: Mapped[str] = mapped_column(index=True)
    client_run_id: Mapped[str | None]  # the AG-UI runId the browser sent
    request_id: Mapped[str | None]  # the X-Request-ID of the /chat request: joins this row to the log lines
    status: Mapped[str]  # "running" | "paused" | "ok" | "error" | "cancelled"
    error: Mapped[str | None]  # exception class name of the first failed step, never its message
    model: Mapped[str | None]
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    # each (file, heading) citation in the answer: {"source", "heading", "status": "supported" | "file_not_seen" | "heading_not_seen"}
    citations: Mapped[list | None] = mapped_column(JSON)
    unsupported_citations: Mapped[int] = mapped_column(default=0, server_default="0")  # how many of them are not "supported"
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Feedback(Base):
    """A person's verdict on one answer, claim or citation of a run. Not used by the agent: it only collects cases for the evidence
    gate and the citation check (docs/designs/hitl-design.md, Part 1). Holds a quote of the person's own paper, so it is private."""

    __tablename__ = "feedback"
    __table_args__ = (Index("uq_feedback_answer", "run_id", "user_id", unique=True, sqlite_where=text("kind = 'answer'")),)  # one verdict per answer

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    thread_id: Mapped[str] = mapped_column(index=True)
    kind: Mapped[str]  # "claim" | "citation" | "answer"
    verdict: Mapped[str]  # "wrong" (the person corrected the agent) | "fine" | "good" (said about an answer that followed a correction)
    source: Mapped[str | None]  # the cited file name, for a citation or claim
    heading: Mapped[str | None]  # the cited section heading
    quote: Mapped[str | None] = mapped_column(Text)  # the exact passage the flag is about
    note: Mapped[str | None] = mapped_column(Text)  # the person's own words: for "wrong", what the answer should have said
    corrects_run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id"))  # set on a verdict about a corrected answer: the run that was wrong
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class RunStep(Base):
    """One thing the agent did inside a run, in order: the prefetch search, a model call, a tool call, a summarization."""

    __tablename__ = "run_steps"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)  # SQLite foreign keys are not enforced here: deleting a run deletes its steps first
    seq: Mapped[int]  # order the steps started in
    kind: Mapped[str]  # "prefetch" | "llm" | "tool" | "summarize"
    name: Mapped[str]  # tool name, or model name
    status: Mapped[str]  # "ok" | "error" | "cancelled" (still open when the run ended, e.g. Stop)
    error: Mapped[str | None]  # exception class name only
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[int]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    args: Mapped[str | None]  # tool arguments (what the agent searched for), cut to 500 characters
    result_size: Mapped[int | None]  # characters a tool returned; the text itself is not kept
    detail: Mapped[dict | None] = mapped_column(JSON)  # step-specific facts, e.g. {"chunk_ids": [...]} for a search


class Document(Base):
    """Ingest outcome per PDF and user. The chunks are in that user's Chroma collection; this row says whether getting
    them there worked. The same PDF uploaded by two users is two rows."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("user_id", "doc_hash"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), index=True)  # NULL = the legacy shared collection
    doc_hash: Mapped[str]
    source: Mapped[str]  # file name
    status: Mapped[str]  # "ingested" | "failed"
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Usage(Base):
    """What one user has spent on one UTC day (see backend/quota.py)."""

    __tablename__ = "usage"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    chats: Mapped[int] = mapped_column(default=0)
    uploads: Mapped[int] = mapped_column(default=0)


class RefreshToken(Base):
    """One refresh token. Only its SHA-256 is stored. Tokens rotate on every use inside a `family` (one login): using a token
    a second time means it was copied, so the whole family is revoked (see backend/auth.py)."""

    __tablename__ = "refresh_tokens"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    token_hash: Mapped[str] = mapped_column(unique=True)
    family_id: Mapped[str] = mapped_column(index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LoginAttempt(Base):
    """A failed login (keyed "user:<name>|<address>" and "ip:<address>") or a sign-up try ("signup:<address>"). In the database so the
    lockout survives a restart."""

    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(index=True)
    failed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class UploadJob(Base):
    """One upload's background ingest (see backend/routes/documents.py). Kept in the database so the list survives a restart."""

    __tablename__ = "upload_jobs"

    id: Mapped[str] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    source: Mapped[str]
    state: Mapped[str]  # "queued" | "running" | "done" | "failed"
    stage: Mapped[str]
    done: Mapped[int] = mapped_column(default=0)
    total: Mapped[int] = mapped_column(default=0)
    percent: Mapped[int] = mapped_column(default=0)
    chunks: Mapped[int | None]
    already_ingested: Mapped[bool] = mapped_column(default=False)
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
