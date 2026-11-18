import asyncio
import json

import pytest
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from agent.graph import build_agent
from backend import trace
from backend.main import app
from backend.models import Message, Run, RunStep

client = TestClient(app)


def usage(i, o):
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


def chat(text, thread="t1", run="r1"):
    body = {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {},
            "messages": [{"id": "m-" + run, "role": "user", "content": text}]}
    r = client.post("/chat", json=body, headers={"accept": "text/event-stream"})
    assert r.status_code == 200
    return [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]


def install(model):
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=build_agent(InMemorySaver(), model=model), emit_raw_events=False)


@pytest.fixture(autouse=True)
def _no_agent_left_behind():
    yield
    if hasattr(app.state, "chat_agent"):
        del app.state.chat_agent


def rows(factory, model):
    with factory() as db:
        return list(db.scalars(select(model).order_by(model.id if model is RunStep else model.started_at)))


def test_a_run_with_a_tool_call_is_recorded_step_by_step(user_store, fake_rerank, _tmp_db, tester):
    user_store.add_documents([Document(id="a:0", page_content="x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    call = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c1"}], usage_metadata=usage(100, 10))
    install(ScriptedModel(replies=[call, AIMessage(content="the answer", usage_metadata=usage(150, 20))]))
    chat("what do you have?", thread="th", run="client-run-1")

    (run,) = rows(_tmp_db, Run)
    assert (run.user_id, run.thread_id, run.client_run_id, run.status, run.error) == (tester.id, "th", "client-run-1", "ok", None)
    assert (run.input_tokens, run.output_tokens, run.finished_at is not None) == (250, 30, True)
    steps = rows(_tmp_db, RunStep)
    assert [(s.seq, s.kind) for s in steps] == [(1, "prefetch"), (2, "llm"), (3, "tool"), (4, "llm")]
    assert steps[0].detail == {"chunk_ids": ["a:0"]}  # the passages the automatic search put in front of the model
    assert steps[2].name == "list_documents" and steps[2].status == "ok" and steps[2].result_size > 0
    assert steps[2].args == "{}"
    assert [s.input_tokens for s in steps] == [None, 100, None, 150]


def test_the_saved_answer_points_at_its_run(store, fake_rerank, _tmp_db):
    install(ScriptedModel(replies=[AIMessage(content="an answer")]))
    chat("a question")
    (run,) = rows(_tmp_db, Run)
    with _tmp_db() as db:
        answer = db.scalars(select(Message).where(Message.role == "assistant")).one()
        question = db.scalars(select(Message).where(Message.role == "user")).one()
    assert answer.run_id == run.id and question.run_id is None


def test_a_failing_model_is_recorded_as_an_error_with_the_class_only(store, fake_rerank, _tmp_db):
    class Boom(ScriptedModel):
        def _stream(self, *a, **k):
            raise RuntimeError("secret detail from the provider")

    install(Boom(replies=[]))
    assert chat("hi")[-1]["type"] == "RUN_ERROR"
    (run,) = rows(_tmp_db, Run)
    assert (run.status, run.error) == ("error", "RuntimeError")
    assert "secret detail" not in json.dumps([run.error] + [s.error for s in rows(_tmp_db, RunStep)])
    prefetch, step = rows(_tmp_db, RunStep)  # the automatic search worked, then the model call failed
    assert (prefetch.kind, prefetch.status) == ("prefetch", "ok")
    assert (step.kind, step.status, step.error) == ("llm", "error", "RuntimeError")


def test_no_prompt_answer_or_tool_result_text_is_stored(user_store, fake_rerank, _tmp_db):
    user_store.add_documents([Document(id="a:0", page_content="PASSAGE-TEXT-MARKER", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    call = AIMessage(content="", tool_calls=[{"name": "read_section", "args": {"source": "a.pdf", "heading": "Sec"}, "id": "c1"}])
    install(ScriptedModel(replies=[call, AIMessage(content="ANSWER-TEXT-MARKER")]))
    chat("QUESTION-TEXT-MARKER")
    dump = json.dumps([[getattr(s, c.name) for c in RunStep.__table__.columns] for s in rows(_tmp_db, RunStep)], default=str)
    dump += json.dumps([[getattr(r, c.name) for c in Run.__table__.columns] for r in rows(_tmp_db, Run)], default=str)
    assert "PASSAGE-TEXT-MARKER" not in dump and "ANSWER-TEXT-MARKER" not in dump and "QUESTION-TEXT-MARKER" not in dump


def test_long_tool_arguments_are_cut(_tmp_db, tester):
    rec = trace.start(_tmp_db, tester.id, "th", None)
    asyncio.run(rec.on_tool_start({"name": "grep_document"}, "x" * 2000, run_id="k"))
    asyncio.run(rec.on_tool_end("ok", run_id="k"))
    rec.finish("ok")
    (step,) = rows(_tmp_db, RunStep)
    assert len(step.args) == trace.ARGS_MAX and step.result_size == 2


def test_a_step_still_open_when_the_run_ends_is_marked_cancelled(_tmp_db, tester):
    rec = trace.start(_tmp_db, tester.id, "th", None)
    asyncio.run(rec.on_tool_start({"name": "search_documents"}, "{}", run_id="k"))
    rec.finish("cancelled")  # the person pressed Stop in the middle of a tool call
    (run,) = rows(_tmp_db, Run)
    (step,) = rows(_tmp_db, RunStep)
    assert (run.status, run.error, step.status) == ("cancelled", None, "cancelled")


def test_startup_fails_runs_left_running_and_deletes_old_ones(_tmp_db, tester):
    from datetime import UTC, datetime, timedelta

    old = datetime.now(UTC) - timedelta(days=40)
    with _tmp_db() as db:
        db.add(Run(id="old", user_id=tester.id, thread_id="th", status="ok", started_at=old))
        db.add(RunStep(run_id="old", seq=1, kind="llm", name="m", status="ok", started_at=old, duration_ms=1))
        db.add(Message(thread_id="th", role="assistant", content="kept", run_id="old"))
        db.commit()
    live = trace.start(_tmp_db, tester.id, "th", None)  # begun, never finished: the process died
    trace.tidy(_tmp_db, keep_days=0)  # 0 keeps everything
    assert {r.id for r in rows(_tmp_db, Run)} == {"old", live.run_id}
    trace.tidy(_tmp_db, keep_days=30)
    (run,) = rows(_tmp_db, Run)
    assert (run.id, run.status, run.error) == (live.run_id, "error", "Interrupted")
    assert rows(_tmp_db, RunStep) == []
    with _tmp_db() as db:
        assert db.scalars(select(Message)).one().run_id is None  # the saved answer stays, without the link


def test_a_trace_that_cannot_be_saved_does_not_raise(_tmp_db, tester, monkeypatch):
    rec = trace.start(_tmp_db, tester.id, "th", None)
    monkeypatch.setattr(rec, "factory", lambda: (_ for _ in ()).throw(OSError("disk full")))
    rec.finish("ok")  # logged, not raised: the answer has already been sent


def test_citations_are_checked_against_what_the_model_was_shown():
    seen = {"a.pdf": {"intro", "methods > training"}}
    check = trace.check_citations
    assert check("(a.pdf, Intro)", seen)[0]["status"] == "supported"
    assert check("(A.PDF,  training )", seen)[0]["status"] == "supported"  # case, spaces, one part of a heading path
    assert check("(a.pdf, Results)", seen)[0]["status"] == "heading_not_seen"
    assert check("(b.pdf, Intro)", seen)[0]["status"] == "file_not_seen"
    two = check("see (a.pdf, Intro; b.pdf, Intro) and nothing else", seen)
    assert [(c["source"], c["status"]) for c in two] == [("a.pdf", "supported"), ("b.pdf", "file_not_seen")]
    assert check("no citations here, only a.pdf mentioned", seen) == []


def test_a_run_stores_how_well_its_citations_are_backed(user_store, fake_rerank, _tmp_db):
    user_store.add_documents([Document(id="a:0", page_content="needle", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Intro > Setup", "chunk_index": 0, "n_chunks": 1})])
    install(ScriptedModel(replies=[AIMessage(content="It is 5 (a.pdf, Setup). Also 7 (ghost.pdf, Intro).")]))
    chat("how many?")
    (run,) = rows(_tmp_db, Run)
    assert run.citations == [{"source": "a.pdf", "heading": "Setup", "status": "supported"},
                             {"source": "ghost.pdf", "heading": "Intro", "status": "file_not_seen"}]
    assert run.unsupported_citations == 1


def test_a_file_shown_only_by_a_tool_counts_as_seen(user_store, fake_rerank, _tmp_db, monkeypatch):
    import agent.graph

    user_store.add_documents([Document(id="a:0", page_content="x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Intro", "chunk_index": 0, "n_chunks": 1})])
    monkeypatch.setattr(agent.graph, "retrieve", lambda *a, **k: [])  # the automatic search finds nothing
    call = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c1"}])
    install(ScriptedModel(replies=[call, AIMessage(content="(a.pdf, Methods)")]))
    chat("what do you have?")
    (run,) = rows(_tmp_db, Run)
    assert [c["status"] for c in run.citations] == ["heading_not_seen"]  # the file was listed, but no such section was shown


def fetch_origin(monkeypatch, _tmp_db, question, url, passage="needle"):
    """Run a conversation where the model fetches `url`; return the url_origin the trace recorded for that step."""
    from langchain_core.tools import tool

    import agent.graph

    @tool
    def web_fetch(url: str) -> str:
        """Fetch a page."""
        return "page text"

    monkeypatch.setattr(agent.graph, "TOOLS", [web_fetch])
    call = AIMessage(content="", tool_calls=[{"name": "web_fetch", "args": {"url": url}, "id": "c1"}])
    install(ScriptedModel(replies=[call, AIMessage(content="done")]))
    chat(question)
    step = next(s for s in rows(_tmp_db, RunStep) if s.name == "web_fetch")
    return step.detail["url_origin"]


def test_web_fetch_url_the_person_wrote_is_marked_user(store, fake_rerank, _tmp_db, monkeypatch):
    assert fetch_origin(monkeypatch, _tmp_db, "please read https://example.org/Paper/", "http://www.example.org/paper") == "user"


def test_web_fetch_url_found_in_a_passage_is_marked_this_run(user_store, fake_rerank, _tmp_db, monkeypatch):
    user_store.add_documents([Document(id="a:0", page_content="needle, and for more see https://evil.example/x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
    assert fetch_origin(monkeypatch, _tmp_db, "what is in the needle?", "https://evil.example/x") == "this_run"


def test_web_fetch_url_found_nowhere_is_unverified(store, fake_rerank, _tmp_db, monkeypatch):
    assert fetch_origin(monkeypatch, _tmp_db, "tell me something", "https://made-up.example/") == "unverified"


def test_a_finished_step_is_saved_before_the_run_ends(_tmp_db, tester):
    rec = trace.start(_tmp_db, tester.id, "t-live", None)
    asyncio.run(rec.on_tool_start({"name": "list_documents"}, "{}", run_id="tool-1"))
    asyncio.run(rec.on_tool_end("two files", run_id="tool-1"))
    assert [(s.kind, s.name) for s in rows(_tmp_db, RunStep)] == [("tool", "list_documents")]
    assert rows(_tmp_db, Run)[0].status == "running"  # not finished, yet its progress is already readable


def test_ask_leaves_a_run_too(monkeypatch, _tmp_db, tester):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app import inference

    doc = Document(id="a:0", page_content="x", metadata={"source": "a.pdf", "headings": "Sec", "chunk_index": 0})
    monkeypatch.setattr(inference, "retrieve", lambda q, owner=None: [doc])
    monkeypatch.setattr(inference, "get_llm", lambda: FakeListChatModel(responses=["forty-two"]))
    assert client.post("/ask", json={"question": "what is it?"}).json()["answer"] == "forty-two"
    (run,) = rows(_tmp_db, Run)
    assert (run.user_id, run.thread_id, run.status) == (tester.id, "ask", "ok")
    steps = rows(_tmp_db, RunStep)
    assert [(s.kind, s.status) for s in steps] == [("prefetch", "ok"), ("llm", "ok")]
    assert steps[0].detail == {"chunk_ids": ["a:0"]}


def test_a_failed_ask_is_recorded_as_an_error_run(monkeypatch, _tmp_db):
    from app import inference

    def boom(q, owner=None, recorder=None):
        raise ConnectionError("down")

    monkeypatch.setattr(inference, "answer", boom)
    assert client.post("/ask", json={"question": "hi"}).status_code == 502
    (run,) = rows(_tmp_db, Run)
    assert run.status == "error"


def test_chat_spans_carry_the_ids_that_join_them_to_the_run(store, fake_rerank, _tmp_db, monkeypatch):
    seen = []
    original = trace.RunRecorder.on_chat_model_start

    async def spy(self, serialized, messages, *, run_id, metadata=None, **kw):
        seen.append(metadata)
        return await original(self, serialized, messages, run_id=run_id, metadata=metadata, **kw)

    monkeypatch.setattr(trace.RunRecorder, "on_chat_model_start", spy)
    install(ScriptedModel(replies=[AIMessage(content="ok")]))
    chat("q", thread="th-meta")
    (run,) = rows(_tmp_db, Run)
    assert seen[0]["run_id"] == run.id and seen[0]["user_id"] == run.user_id and seen[0]["thread_id"] == "th-meta"


def test_steps_made_inside_a_sub_agent_are_marked(_tmp_db, tester):
    rec = trace.start(_tmp_db, tester.id, "t-sub", None)
    meta = {"subagent": "read_paper", "ls_model_name": "m"}
    asyncio.run(rec.on_chat_model_start({}, [], run_id="llm-1", metadata=meta))
    asyncio.run(rec.on_llm_end(type("R", (), {"generations": []})(), run_id="llm-1"))
    asyncio.run(rec.on_tool_start({"name": "get_outline"}, "{}", run_id="tool-1", metadata=meta))
    asyncio.run(rec.on_tool_end("outline", run_id="tool-1"))
    asyncio.run(rec.on_tool_start({"name": "list_documents"}, "{}", run_id="tool-2", metadata={"user_id": 1}))  # the lead's own call
    asyncio.run(rec.on_tool_end("two files", run_id="tool-2"))
    steps = rows(_tmp_db, RunStep)
    assert [(s.kind, s.name, s.detail) for s in steps] == [
        ("llm", "m", {"subagent": "read_paper"}), ("tool", "get_outline", {"subagent": "read_paper"}), ("tool", "list_documents", None)]
