from datetime import datetime, timezone

from sqlalchemy import DateTime, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base


def now() -> datetime:
    return datetime.now(timezone.utc)


class Thread(Base):
    """One conversation. The messages themselves are in the LangGraph checkpointer under the same id."""

    __tablename__ = "threads"

    id: Mapped[str] = mapped_column(primary_key=True)  # the AG-UI threadId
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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Document(Base):
    """Ingest outcome per PDF. The chunks are in Chroma; this row says whether getting them there worked."""

    __tablename__ = "documents"

    doc_hash: Mapped[str] = mapped_column(primary_key=True)
    source: Mapped[str]  # file name
    status: Mapped[str]  # "ingested" | "failed"
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
