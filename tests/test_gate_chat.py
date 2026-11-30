"""The query gate behind /chat (docs/designs/query-gate-design.md): scripted chat model, faked labels."""
import json

import pytest
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

import agent.graph as graph
from agent import gate
from app import ingest, settings
from backend.main import app
from backend.models import Message, Run, RunStep, Usage

client = TestClient(app)
MD = "## The A Paper\n\nOPENING words.\n\n## 1 Introduction\n\nINTRO words.\n\n## 2 Method\n\nMETHOD words.\n\n## 3 Conclusion\n\nENDING words."


class ToolSpy(ScriptedModel):
    """Also records the names of the tools offered on each model call."""

    offered: list = []

    def bind_tools(self, tools, **kwargs):
        self.offered.append([getattr(t, "name", None) for t in tools])
        return self


@pytest.fixture(autouse=True)
def _gate_on(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(settings, "QUERY_GATE", True)
    for name in ("a.pdf", "b.pdf"):
        user_store.add([Document(id=f"{name}:0", page_content="hay", metadata={
            "doc_hash": name, "source": name, "headings": "Sec", "chunk_index": 0, "n_chunks": 1})])
        path = ingest.markdown_path(name, tester.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(MD, encoding="utf-8")
    yield
    if hasattr(app.state, "chat_agent"):
        del app.state.chat_agent


def label_as(monkeypatch, *labels):
    left = list(labels)
    monkeypatch.setattr(gate, "laya_label", lambda message, recent: left.pop(0))


def install(model):
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=graph.build_agent(InMemorySaver(), model=model), emit_raw_events=False,
                                          emit_interrupt_outcome=True)
    return model


def post(text, run="r1", history=(), resume=None, thread="t1"):
    messages = [*history, {"id": f"m-{run}", "role": "user", "content": text}] if text else []
    body = {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {}, "resume": resume,
            "messages": messages}
    r = client.post("/chat", json=body, headers={"accept": "text/event-stream"})
    assert r.status_code == 200, r.text
    evs = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    assert evs[-1]["type"] == "RUN_FINISHED", evs[-1]
    return evs


def shown(evs):
    return "".join(e["delta"] for e in evs if e["type"] == "TEXT_MESSAGE_CONTENT")


def snapshot(evs):
    return next(e for e in reversed(evs) if e["type"] == "MESSAGES_SNAPSHOT")["messages"]


def rows(factory, model, **where):
    with factory() as db:
        return list(db.scalars(select(model).filter_by(**where)))


def test_a_fixed_reply_makes_no_model_call_and_appears_and_is_saved_once(_tmp_db):
    model = install(ScriptedModel(replies=[AIMessage(content="real answer")]))
    evs = post("hi")
    assert model.seen == [] and shown(evs) == gate.CAPABILITIES
    assert [e["type"] for e in evs].count("TEXT_MESSAGE_START") == 1
    assert [m["content"] for m in snapshot(evs) if m["role"] == "assistant"] == [gate.CAPABILITIES]
    assert [m.content for m in rows(_tmp_db, Message, role="assistant")] == [gate.CAPABILITIES]
    (run,) = rows(_tmp_db, Run)
    assert run.status == "ok" and (run.input_tokens, run.output_tokens, run.model) == (0, 0, None)
    with _tmp_db() as db:
        assert sum(u.chats for u in db.scalars(select(Usage))) == 1  # a gate reply still counts against the quota


def test_the_next_turn_works_after_a_gate_reply(monkeypatch):
    label_as(monkeypatch, "specific")
    model = install(ScriptedModel(replies=[AIMessage(content="real answer")]))
    first = post("hello")
    evs = post("what is the latency?", run="r2", history=snapshot(first))  # the page sends the whole history back
    assert shown(evs) == "real answer"
    assert [m.text for m in model.seen[0][1:]] == ["hello", gate.CAPABILITIES, "what is the latency?"]
    assert "Passages found for the latest question" in model.seen[0][0].text


@pytest.mark.parametrize("echo_history", [True, False])
def test_which_paper_answered_by_number_runs_the_task_without_tools(monkeypatch, echo_history):
    label_as(monkeypatch, "summarize")  # one label only: the answer must not need the model
    model = install(ToolSpy(replies=[AIMessage(content="It is about A (a.pdf, 1 Introduction).")], offered=[]))
    first = post("summarize this paper")
    assert model.seen == [] and "1. a.pdf (The A Paper)" in shown(first)
    post("1", run="r2", history=snapshot(first) if echo_history else ())
    system = model.seen[0][0].text
    assert all(s in system for s in ("OPENING words", "INTRO words", "ENDING words", "a.pdf"))
    assert "METHOD words" not in system and "search_documents" not in system and "b.pdf" not in system
    assert model.offered == []  # no tools were bound for this call


def test_a_task_turn_checks_citations_against_the_sections_read_and_the_next_turn_has_tools_again(monkeypatch, _tmp_db):
    label_as(monkeypatch, "compare", "specific")
    model = install(ToolSpy(replies=[AIMessage(content="(a.pdf, 3 Conclusion) (b.pdf, 2 Method)"), AIMessage(content="ok")], offered=[]))
    post("compare my papers")
    (run,) = rows(_tmp_db, Run)
    assert [c["status"] for c in run.citations] == ["supported", "heading_not_seen"]
    post("what is the latency?", run="r2")
    assert "search_documents" in model.offered[-1] and "How to work" in model.seen[-1][0].text


def test_an_unreadable_paper_falls_back_to_todays_flow(monkeypatch, tester):
    label_as(monkeypatch, "summarize")
    ingest.markdown_path("a.pdf", tester.id).unlink()
    model = install(ScriptedModel(replies=[AIMessage(content="searched answer")]))
    assert shown(post("summarize a.pdf")) == "searched answer"
    assert "How to work" in model.seen[0][0].text


def test_a_broken_gate_means_todays_flow(monkeypatch):
    def broken(owner):
        raise RuntimeError("store down")

    monkeypatch.setattr(gate, "library_titles", broken)
    install(ScriptedModel(replies=[AIMessage(content="answer anyway")]))
    assert shown(post("what is the latency?")) == "answer anyway"


def test_an_unclear_message_with_a_weak_search_asks_then_lets_the_reply_through(monkeypatch):
    label_as(monkeypatch, "unclear", "unclear")
    monkeypatch.setattr(settings, "GATE_MIN_RERANK", 0.5)  # the fake reranker scores 'hay' 0
    model = install(ScriptedModel(replies=[AIMessage(content="answer")]))
    assert shown(post("hmm")) == gate.ASK_CONTEXT and model.seen == []
    assert shown(post("asdf", run="r2")) == "answer"


def test_the_gate_step_is_recorded_without_any_message_text(monkeypatch, _tmp_db):
    label_as(monkeypatch, "unclear")
    monkeypatch.setattr(settings, "GATE_MIN_RERANK", -1.0)
    install(ScriptedModel(replies=[AIMessage(content="answer")]))
    post("SECRET-WORDS here")
    steps = sorted(rows(_tmp_db, RunStep), key=lambda s: s.seq)
    assert [s.kind for s in steps] == ["gate", "prefetch", "llm"]
    assert steps[0].name == "pass" and steps[0].detail == {"label": "unclear", "rule": 11, "score": 0.0, "error": None}
    assert steps[1].detail["chunk_ids"]
    assert "SECRET" not in json.dumps([[s.name, s.args, s.detail] for s in steps])


def test_answering_ask_user_never_passes_the_gate(monkeypatch, _tmp_db):
    label_as(monkeypatch, "specific")  # one label only
    ask = AIMessage(content="", tool_calls=[{"name": "ask_user", "args": {"question": "Which?", "options": ["A", "B"]}, "id": "c1"}])
    install(ScriptedModel(replies=[ask, AIMessage(content="You chose B.")]))
    pause = post("what is the latency?")[-1]["outcome"]["interrupts"][0]
    evs = post(None, run="r2", resume=[{"interruptId": pause["id"], "status": "resolved", "payload": "hi"}])
    assert shown(evs) == "You chose B."


def test_a_new_message_instead_of_an_answer_is_not_sent_back(monkeypatch):
    label_as(monkeypatch, "specific", "unclear")
    monkeypatch.setattr(settings, "GATE_MIN_RERANK", 0.5)
    ask = AIMessage(content="", tool_calls=[{"name": "ask_user", "args": {"question": "Which?", "options": ["A", "B"]}, "id": "c1"}])
    install(ScriptedModel(replies=[ask, AIMessage(content="never mind then")]))
    post("what is the latency?")
    assert shown(post("hmm", run="r2")) == "never mind then"


def test_with_the_gate_off_nothing_changes(monkeypatch, _tmp_db):
    monkeypatch.setattr(settings, "QUERY_GATE", False)
    monkeypatch.setattr(gate, "decide", lambda *a, **k: pytest.fail("the gate ran while off"))
    install(ScriptedModel(replies=[AIMessage(content="model says hi")]))
    assert shown(post("hi")) == "model says hi"
    assert [s.kind for s in sorted(rows(_tmp_db, RunStep), key=lambda s: s.seq)] == ["prefetch", "llm"]
