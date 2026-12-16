import functools
import gc
import json
import os

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field
from ragrefine import Refiner
from ragrefine.rerank import SentenceTransformersReranker

from app import retrieve, settings, vectorstore
from app.embeddings import get_embeddings

# Files whose behaviour does not depend on the vector store. The Qdrant CI job (VECTOR_BACKEND=qdrant) skips them: the Chroma job already runs them.
# A new test file is not listed here, so it runs in both jobs until someone decides otherwise. test_trace.py stays in both on purpose.
CHROMA_ONLY = {
    "test_audit.py", "test_auth.py", "test_embeddings.py", "test_eval.py", "test_eval_metrics.py", "test_feedback.py", "test_from_feedback.py",
    "test_hitl_spike.py", "test_inference.py", "test_jobs.py", "test_logs.py", "test_markdown.py", "test_metrics.py", "test_migrate_to_qdrant.py",
    "test_pdf_engine.py", "test_quota.py", "test_ready.py", "test_refresh.py", "test_roles.py", "test_runs_api.py",
    "test_vectorstore.py",  # parametrized over both stores by itself, and CI runs it again against a real Qdrant server
}


def pytest_collection_modifyitems(config, items):
    if os.environ.get("VECTOR_BACKEND") != "qdrant":
        return
    skip = pytest.mark.skip(reason="does not depend on the vector store; runs in the Chroma job")
    for item in items:
        if item.path.name in CHROMA_ONLY:
            item.add_marker(skip)


@functools.cache
def _tester_hash() -> str:
    """One scrypt hash for the whole session: hashing it per test cost ~50 ms each."""
    from backend.auth import hash_password

    return hash_password("correct horse")


class ScriptedModel(BaseChatModel):
    """Chat model for agent tests: plays back prepared AIMessages and records what it was shown on each call."""

    replies: list[AIMessage]
    seen: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, *args, **kwargs):
        return self

    def _next(self, messages) -> AIMessage:
        self.seen.append(list(messages))
        return self.replies[len(self.seen) - 1]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # streamed like a real model: AG-UI text events come from stream chunks
        reply = self._next(messages)
        calls = [{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i} for i, c in enumerate(reply.tool_calls)]
        yield ChatGenerationChunk(message=AIMessageChunk(content=reply.content, tool_call_chunks=calls, usage_metadata=reply.usage_metadata))


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    """The suite makes hundreds of requests from one fake address, so the limiter would trip mid-run.
    tests/test_ratelimit.py switches it back on and resets the counters."""
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    from backend.ratelimit import limiter

    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture(autouse=True)
def _tmp_db(tmp_path):
    """Every test gets its own empty SQL database; the real app.db is never touched. Yields a session factory."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from backend.db import Base, get_session_factory
    from backend.main import app

    engine = create_engine(f"sqlite:///{tmp_path / 'app.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)

    app.dependency_overrides[get_session_factory] = lambda: factory
    yield factory
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.fixture(autouse=True)
def _local_embeddings(monkeypatch):
    """Never call a hosted embedding API from tests, whatever .env says; the store fixtures inject fake embeddings anyway."""
    monkeypatch.setattr(settings, "EMBED_PROVIDER", "ollama")
    get_embeddings.cache_clear()
    yield
    get_embeddings.cache_clear()


def settle(client, timeout=10):
    """Wait until the caller's uploads have all finished (they ingest in a background thread); returns them, newest first."""
    import time

    end = time.time() + timeout
    while time.time() < end:
        jobs = client.get("/documents/jobs").json()
        if all(j["state"] in ("done", "failed") for j in jobs):
            return jobs
        time.sleep(0.02)
    raise AssertionError(f"uploads did not finish: {jobs}")


@pytest.fixture(autouse=True)
def tester(_tmp_db, monkeypatch):
    """Every test is logged in as the user 'tester' unless it removes the override (tests/test_auth.py does)."""
    from backend.auth import current_user
    from backend.main import app
    from backend.models import User

    monkeypatch.setenv("JWT_SECRET", "t" * 40)
    monkeypatch.delenv("SIGNUP_CLOSED", raising=False)  # sign-up is open unless a test closes it
    with _tmp_db() as db:
        user = User(username="tester", password_hash=_tester_hash())
        db.add(user)
        db.commit()
    app.dependency_overrides[current_user] = lambda: user
    return user


@pytest.fixture(autouse=True)
def _tmp_docs_dirs(tmp_path, monkeypatch):
    """Ingest copies PDFs and writes markdown; keep every test out of the real docs/ folders."""
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(settings, "MARKDOWN_DIR", tmp_path / "processed")


def _tmp_store(tmp_path, monkeypatch, embeddings):
    """Point the app at a throwaway Chroma dir (or, with VECTOR_BACKEND=qdrant, a private in-memory Qdrant); never touch the real chroma_db/."""
    monkeypatch.setattr(settings, "CHROMA_PATH", str(tmp_path / "chroma"))
    if embeddings is not None:
        monkeypatch.setattr(vectorstore, "get_embeddings", lambda: embeddings)
    vectorstore._qdrant_client.cache_clear()  # a fresh in-memory Qdrant for every test (used when VECTOR_BACKEND=qdrant)
    vectorstore.get_vector_store.cache_clear()
    store = vectorstore.get_vector_store()
    yield store
    vectorstore.get_vector_store.cache_clear()
    vectorstore._qdrant_client.cache_clear()
    store.close()  # release the database's file handles (matters on Windows)
    gc.collect()


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Temp Chroma store with fake embeddings: fast, offline."""
    yield from _tmp_store(tmp_path, monkeypatch, DeterministicFakeEmbedding(size=16))


@pytest.fixture
def user_store(store, tester):
    """The logged-in test user's own collection (what /documents and the agent see for 'tester')."""
    return vectorstore.get_vector_store(tester.id)


@pytest.fixture
def real_store(tmp_path, monkeypatch):
    """Temp Chroma store with the real Ollama embeddings (integration tests)."""
    yield from _tmp_store(tmp_path, monkeypatch, None)


class FakeCrossEncoder:
    """Scores a pair by how often 'needle' appears in the passage: deterministic, no model download."""

    def predict(self, pairs, *, batch_size):
        return [float(text.count("needle")) for _, text in pairs]


@pytest.fixture
def fake_rerank(monkeypatch):
    """Swap the TinyBERT reranker for FakeCrossEncoder."""
    refiner = Refiner(reranker=SentenceTransformersReranker("fake", cross_encoder=FakeCrossEncoder()))
    monkeypatch.setattr(retrieve, "_refiner", lambda: refiner)
