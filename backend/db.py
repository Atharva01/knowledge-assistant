"""SQLAlchemy plumbing for our own tables (threads, documents). Chunks live in Chroma and messages in the
LangGraph checkpointer; this database only holds what they cannot: the thread list and document status."""
from collections.abc import Iterator

from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app import settings


class Base(DeclarativeBase):
    pass


# check_same_thread=False: FastAPI hands one request's session to different threads (dependency vs. handler)
engine = create_engine(settings.DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def get_session_factory() -> sessionmaker:
    """FastAPI dependency for code that opens sessions itself (a streaming response outlives its request's session).
    Tests replace this one function to point everything at a throwaway database."""
    return SessionLocal


def get_db(factory: sessionmaker = Depends(get_session_factory)) -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    with factory() as db:
        yield db
