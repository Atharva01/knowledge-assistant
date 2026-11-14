"""Every user has their own documents: their own Chroma collection, files and database rows."""
import asyncio

import pytest
from conftest import ScriptedModel, settle
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from agent import graph
from app import ingest, vectorstore
from backend.auth import current_user
from backend.main import app
from backend.models import User

client = TestClient(app)


def chunk(source="a.pdf", doc_hash="h1"):
    return Document(id=f"{doc_hash}:0", page_content="needle in the haystack", metadata={
        "doc_hash": doc_hash, "source": source, "headings": "Sec", "chunk_index": 0, "n_chunks": 1})


@pytest.fixture
def other(_tmp_db):
    """A second user, and a way to act as them."""
    with _tmp_db() as db:
        user = User(username="other", password_hash="x$y")
        db.add(user)
        db.commit()
    return user


def act_as(user):
    app.dependency_overrides[current_user] = lambda: user


def test_each_user_lists_only_their_own_documents(user_store, tester, other):
    user_store.add_documents([chunk("mine.pdf", "h1")])
    vectorstore.get_vector_store(other.id).add_documents([chunk("theirs.pdf", "h2")])
    assert [d["source"] for d in client.get("/documents").json()] == ["mine.pdf"]
    act_as(other)
    assert [d["source"] for d in client.get("/documents").json()] == ["theirs.pdf"]


def test_a_user_cannot_delete_someone_elses_document(user_store, tester, other):
    user_store.add_documents([chunk("mine.pdf", "h1")])
    act_as(other)
    assert client.delete("/documents/h1").status_code == 404
    act_as(tester)
    assert [d["source"] for d in client.get("/documents").json()] == ["mine.pdf"]


def test_new_user_starts_with_an_empty_library_and_legacy_documents_are_hidden(store, user_store, other):
    store.add_documents([chunk("legacy.pdf")])  # the old shared collection
    act_as(other)
    assert client.get("/documents").json() == []


def test_upload_goes_to_the_users_own_space(user_store, tester, other, monkeypatch):
    seen = []
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: seen.append(owner) or 1)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})
    settle(client)
    act_as(other)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})  # same file, another user
    settle(client)
    assert seen == [tester.id, other.id]
    assert ingest.markdown_path("a.pdf", tester.id) != ingest.markdown_path("a.pdf", other.id)


def test_a_user_only_sees_their_own_upload_jobs(tester, other, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 1)
    client.post("/documents", files={"file": ("mine.pdf", b"%PDF-fake", "application/pdf")})
    settle(client)
    act_as(other)
    assert client.get("/documents/jobs").json() == []
    client.post("/documents", files={"file": ("theirs.pdf", b"%PDF-fake", "application/pdf")})
    assert [j["source"] for j in settle(client)] == ["theirs.pdf"]


def run_agent(model, question, owner, tmp_path, name="s"):
    async def go():
        async with graph.open_checkpointer(str(tmp_path / f"{name}.db")) as saver:
            agent = graph.build_agent(saver, model=model)
            config = {"configurable": {"thread_id": "t", **({} if owner == "missing" else {"user_id": owner})}}
            return await agent.ainvoke({"messages": [HumanMessage(question)]}, config)
    return asyncio.run(go())


def test_the_agent_only_searches_the_asking_users_documents(store, fake_rerank, tester, other, tmp_path):
    vectorstore.get_vector_store(tester.id).add_documents([chunk("mine.pdf")])
    call = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c1"}])

    model = ScriptedModel(replies=[call, AIMessage(content="ok")])
    mine = run_agent(model, "needle?", tester.id, tmp_path, "mine")
    assert "mine.pdf" in model.seen[0][0].text  # the prefetched passages in the system prompt
    assert any("mine.pdf" in m.text for m in mine["messages"] if m.type == "tool")

    model = ScriptedModel(replies=[call, AIMessage(content="ok")])
    theirs = run_agent(model, "needle?", other.id, tmp_path, "theirs")
    assert "mine.pdf" not in model.seen[0][0].text  # nothing leaks into their prompt
    assert [m.text for m in theirs["messages"] if m.type == "tool"] == ["No documents have been ingested yet."]


def test_an_agent_run_without_a_user_fails_loudly(store, fake_rerank, tmp_path):
    with pytest.raises(RuntimeError, match="user_id"):
        run_agent(ScriptedModel(replies=[AIMessage(content="never")]), "q", "missing", tmp_path)


def test_migration_keeps_existing_document_rows_as_legacy(tmp_path):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    from app import settings

    cfg = Config(str(settings.ROOT / "alembic.ini"))
    url = f"sqlite:///{tmp_path / 'm.db'}"
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "0003")
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text("insert into documents (doc_hash, source, status, error, created_at) values ('h', 'a.pdf', 'ingested', null, '2026-11-12 10:00:00')"))
    command.upgrade(cfg, "head")
    with engine.connect() as c:
        assert c.execute(text("select user_id, doc_hash, source, status from documents")).all() == [(None, "h", "a.pdf", "ingested")]
    engine.dispose()
