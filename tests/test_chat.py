import asyncio
import json
import types

import pytest
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_agent
from app import settings
from backend.main import app
from backend.routes.chat import is_reasoning

client = TestClient(app)  # no `with`: skips the lifespan; each test installs its own agent below


def body(text, thread="t1", run="r1", msg="m1"):
    return {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {},
            "messages": [{"id": msg, "role": "user", "content": text}]}


def install(model):
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=build_agent(InMemorySaver(), model=model), emit_raw_events=False)


def events(text, **kw):
    r = client.post("/chat", json=body(text, **kw), headers={"accept": "text/event-stream"})
    assert r.status_code == 200
    return [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]


@pytest.fixture(autouse=True)
def _no_agent_left_behind():
    yield
    if hasattr(app.state, "chat_agent"):
        del app.state.chat_agent


def test_chat_streams_the_agent_run_in_order(user_store, fake_rerank):
    user_store.add([Document(id="a:0", page_content="needle", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    install(ScriptedModel(replies=[AIMessage(content="the answer")]))
    evs = events("question?")
    types_ = [e["type"] for e in evs]
    assert types_[0] == "RUN_STARTED" and types_[-1] == "RUN_FINISHED"
    assert "TEXT_MESSAGE_CONTENT" in types_ and "STATE_SNAPSHOT" in types_
    assert "the answer" in "".join(e["delta"] for e in evs if e["type"] == "TEXT_MESSAGE_CONTENT")
    state = next(e for e in evs if e["type"] == "STATE_SNAPSHOT")["snapshot"]
    assert state["cited_chunks"] == [{"source": "a.pdf", "chunk_index": 0, "headings": "Sec"}]
    assert "prefetch" not in state  # the passage text stays out of what the browser receives


def test_tool_calls_are_streamed(user_store, fake_rerank):
    user_store.add([Document(id="a:0", page_content="x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    call = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c1"}])
    install(ScriptedModel(replies=[call, AIMessage(content="done")]))
    types_ = [e["type"] for e in events("what do you have?")]
    assert ["TOOL_CALL_START", "TOOL_CALL_END", "TOOL_CALL_RESULT"] == [t for t in types_ if t.startswith("TOOL_CALL")][:1] + \
        [t for t in types_ if t in ("TOOL_CALL_END", "TOOL_CALL_RESULT")][:2]


def test_resume_thread_sends_only_new_message_and_gets_full_history_back(store, fake_rerank):
    model = ScriptedModel(replies=[AIMessage(content="first answer"), AIMessage(content="second answer")])
    install(model)
    events("first question", run="r1", msg="m1")
    evs = events("follow up", run="r2", msg="m2")  # no history in the request: it comes from the checkpointer
    snapshot = next(e for e in evs if e["type"] == "MESSAGES_SNAPSHOT")["messages"]
    assert [m["content"] for m in snapshot if m["role"] in ("user", "assistant")] == [
        "first question", "first answer", "follow up", "second answer"]
    assert [m.text for m in model.seen[1][1:]] == ["first question", "first answer", "follow up"]


def test_model_failure_ends_with_run_error(store, fake_rerank):
    class Boom(ScriptedModel):
        def _stream(self, *a, **k):
            raise RuntimeError("deepseek down")

    install(Boom(replies=[]))
    last = events("hi")[-1]
    assert last["type"] == "RUN_ERROR" and "deepseek down" in last["message"]


def test_reasoning_events_are_dropped():
    def ev(t):
        return types.SimpleNamespace(type=types.SimpleNamespace(value=t))

    assert is_reasoning(ev("REASONING_MESSAGE_CONTENT")) and is_reasoning(ev("REASONING_START"))
    assert not is_reasoning(ev("TEXT_MESSAGE_CONTENT")) and not is_reasoning(ev("TOOL_CALL_START"))


def test_chat_records_the_thread_once_and_lists_it(store, fake_rerank):
    install(ScriptedModel(replies=[AIMessage(content="a"), AIMessage(content="b")]))
    events("What is the TTFB?", thread="th-1", run="r1", msg="m1")
    events("and the model?", thread="th-1", run="r2", msg="m2")
    listed = client.get("/threads").json()
    assert [(t["id"], t["title"]) for t in listed] == [("th-1", "What is the TTFB?")]
    assert listed[0]["created_at"].endswith(("Z", "+00:00"))  # explicit UTC, not an ambiguous local time


def test_thread_history_returns_questions_and_answers_only(user_store, fake_rerank):
    user_store.add([Document(id="a:0", page_content="x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    call = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c1"}])
    install(ScriptedModel(replies=[call, AIMessage(content="first answer"), AIMessage(content="second answer")]))
    events("first question", thread="th-h", run="r1", msg="m1")
    events("second question", thread="th-h", run="r2", msg="m2")
    seen = client.get("/threads/th-h/messages").json()
    assert [(m["role"], m["content"]) for m in seen] == [
        ("user", "first question"), ("assistant", "first answer"), ("user", "second question"), ("assistant", "second answer"),
    ]  # the tool call and its result are not part of what the user saw
    assert [bool(m["run_id"]) for m in seen] == [False, True, False, True]  # an answer says which run wrote it
    assert client.get("/threads/unknown/messages").json() == []


def test_summarizer_output_is_never_shown_and_history_survives_it(store, fake_rerank, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_SUMMARIZE_TOKENS", 1)  # summarise as soon as anything can be cut
    monkeypatch.setattr(settings, "AGENT_KEEP_MESSAGES", 2)
    install(ScriptedModel(replies=[AIMessage(content="a1"), AIMessage(content="## SESSION INTENT notes"), AIMessage(content="a2"),
                                   AIMessage(content="## SESSION INTENT notes 2"), AIMessage(content="a3")]))
    shown = ""
    for i in (1, 2, 3):
        evs = events(f"q{i}", thread="th-s", run=f"r{i}", msg=f"m{i}")
        shown += "".join(e["delta"] for e in evs if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert "SESSION INTENT" not in shown and "a2" in shown
    # the agent's memory was trimmed, but the saved transcript has every question and answer
    assert [(m["role"], m["content"]) for m in client.get("/threads/th-s/messages").json()] == [
        ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"), ("user", "q3"), ("assistant", "a3")]


def test_cannot_write_into_someone_elses_thread(store, fake_rerank, _tmp_db):
    from backend.models import Thread, User
    with _tmp_db() as db:
        other = User(username="other", password_hash="x$y")
        db.add(other)
        db.flush()
        db.add(Thread(id="theirs", user_id=other.id, title="theirs"))
        db.commit()
    install(ScriptedModel(replies=[AIMessage(content="never")]))
    r = client.post("/chat", json=body("hi", thread="theirs"), headers={"accept": "text/event-stream"})
    assert r.status_code == 404


def test_old_thread_without_saved_transcript_falls_back_to_agent_memory(store, fake_rerank, _tmp_db, tester):
    import asyncio

    from backend.models import Thread
    with _tmp_db() as db:  # a conversation from before the transcript table: a thread row, no saved messages
        db.add(Thread(id="legacy", user_id=tester.id, title="old question"))
        db.commit()
    install(ScriptedModel(replies=[AIMessage(content="old answer")]))
    cfg = {"configurable": {"thread_id": "legacy", "user_id": tester.id}}
    asyncio.run(app.state.chat_agent.graph.ainvoke({"messages": [("user", "old question")]}, cfg))
    assert [m["content"] for m in client.get("/threads/legacy/messages").json()] == ["old question", "old answer"]


def test_migration_matches_the_models(tmp_path):
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect

    from alembic import command
    from app import settings

    cfg = Config(str(settings.ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{tmp_path / 'migrated.db'}")
    command.upgrade(cfg, "head")
    assert {"threads", "documents"} <= set(inspect(create_engine(cfg.get_main_option("sqlalchemy.url"))).get_table_names())
    command.check(cfg)  # raises if the models changed without a new migration


def test_chat_page_is_served():
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "/static/app.js" in r.text
    assert 'authed("/chat"' in client.get("/static/app.js").text  # the page's script talks to /chat
    assert "--accent" in client.get("/static/app.css").text and "function markdown" in client.get("/static/markdown.js").text
    login = client.get("/login")  # public: it is where people without a token go
    assert login.status_code == 200 and "/auth/login" in login.text


def test_delete_thread_removes_list_entry_transcript_and_agent_memory(store, fake_rerank, _tmp_db):
    install(ScriptedModel(replies=[AIMessage(content="a1"), AIMessage(content="b1")]))
    events("hello", thread="gone", run="r1", msg="m1")
    events("keep me", thread="kept", run="r2", msg="m2")
    assert client.delete("/threads/gone").status_code == 204
    assert [t["id"] for t in client.get("/threads").json()] == ["kept"]
    assert client.get("/threads/gone/messages").json() == []
    state = asyncio.run(app.state.chat_agent.graph.aget_state({"configurable": {"thread_id": "gone"}}))
    assert not state.values.get("messages")  # the agent's memory went with it
    assert client.get("/threads/kept/messages").json()  # others are untouched
    assert client.delete("/threads/gone").status_code == 404


def test_cannot_delete_someone_elses_thread(_tmp_db):
    from backend.models import Thread, User
    with _tmp_db() as db:
        other = User(username="other", password_hash="x$y")
        db.add(other)
        db.flush()
        db.add(Thread(id="theirs", user_id=other.id, title="theirs"))
        db.commit()
    assert client.delete("/threads/theirs").status_code == 404
    with _tmp_db() as db:
        assert db.get(Thread, "theirs") is not None


def test_chat_without_agent_is_503():
    assert client.post("/chat", json=body("hi")).status_code == 503
