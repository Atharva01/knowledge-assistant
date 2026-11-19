"""The pause-and-resume spike (docs/designs/hitl-design.md, "Spike tests"): can the real agent (agent/graph.py, with its Prefetch, tool-limit
and summarization middleware) pause at a question to the person, be resumed through POST /chat, and keep its state?

No production code is changed. A throwaway `ask_user` tool (raises `interrupt()`) is added to the agent's tool list inside each test, and
the AG-UI adapter is built with `emit_interrupt_outcome=True`. All models are scripted: no DeepSeek calls.
Tests marked xfail (strict) describe what H3 must change; each flips to a failure the day H3 fixes it, so the mark is removed then.
The spike's findings are in docs/designs/hitl-spike-results.md."""
import asyncio
import json

import pytest
from ag_ui.core import ResumeEntry, RunAgentInput, RunFinishedEvent, RunFinishedInterruptOutcome, TextMessageContentEvent, UserMessage
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from pydantic import Field
from sqlalchemy import select

import agent.graph as graph
from app import settings
from backend.auth import current_user
from backend.main import app
from backend.models import Run, Usage, User

client = TestClient(app)  # no `with`: skips the lifespan; each test installs its own agent
SENT: list[str] = []


@tool
def ask_user(question: str, options: list[str] | None = None) -> str:
    """Ask the person a short question and wait for the answer."""
    return interrupt({"message": question, "options": options or []})


@tool
def send_note(text: str) -> str:
    """A tool that does something that needs approval (stands in for read_paper)."""
    SENT.append(text)
    return f"sent: {text}"


class SpikeModel(ScriptedModel):
    """ScriptedModel that answers the summarizer's prompt by itself, so a summary does not use up a scripted reply."""

    summaries: int = Field(default=0)

    def _next(self, messages):
        if "Context Extraction Assistant" in str(messages):
            self.summaries += 1
            return AIMessage(content="SUMMARY: the person chose B")
        return super()._next(messages)


def asks(question="Which paper?", call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": "ask_user", "args": {"question": question, "options": ["A", "B"]}, "id": call_id}])


def notes(text, call_id="n1"):
    return AIMessage(content="", tool_calls=[{"name": "send_note", "args": {"text": text}, "id": call_id}])


def build(model, saver=None, *, review=False, tester_id=None):
    """The real build_agent (all its middleware), with the spike's tools; optionally with HITL review of send_note."""
    if review:
        real = graph.create_agent
        graph.create_agent = lambda *a, middleware, **k: real(*a, middleware=[*middleware, HumanInTheLoopMiddleware(interrupt_on={"send_note": True})], **k)
    try:
        return graph.build_agent(saver or InMemorySaver(), model=model)
    finally:
        if review:
            graph.create_agent = real


def install(model, saver=None, **kw):
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=build(model, saver, **kw), emit_raw_events=False, emit_interrupt_outcome=True)


@pytest.fixture(autouse=True)
def _spike_setup(monkeypatch, user_store, fake_rerank, tester):
    SENT.clear()
    monkeypatch.setattr(graph, "TOOLS", [*graph.TOOLS, ask_user, send_note])
    yield
    if hasattr(app.state, "chat_agent"):
        del app.state.chat_agent


def body(text, thread="t1", run="r1", resume=None):
    b = {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {},
         "messages": [{"id": f"m-{run}", "role": "user", "content": text}] if text else []}
    if resume:
        b["resume"] = resume
    return b


def post(text, **kw):
    r = client.post("/chat", json=body(text, **kw), headers={"accept": "text/event-stream"})
    assert r.status_code == 200, r.text
    return [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]


def paused(evs):
    """The interrupts a run ended with ([] when it finished normally)."""
    return (evs[-1].get("outcome") or {}).get("interrupts") or []


def answer(evs):
    return "".join(e["delta"] for e in evs if e["type"] == "TEXT_MESSAGE_CONTENT")


def resolve(interrupt_id, payload):
    return [{"interruptId": interrupt_id, "status": "resolved", "payload": payload}]


def test_pause_then_restart_then_resume_gives_the_right_answer(tmp_path, tester):
    path = str(tmp_path / "agent_state.db")

    async def run(model, **fields):
        async with graph.open_checkpointer(path) as saver:  # a new connection each time: the server was restarted in between
            agent = LangGraphAgent(name="rag_agent", graph=build(model, saver), emit_raw_events=False, emit_interrupt_outcome=True,
                                   config={"configurable": {"user_id": tester.id}})
            return [e async for e in agent.run(RunAgentInput(thread_id="t-restart", state={}, tools=[], context=[], forwarded_props={}, **fields))]

    ask = [UserMessage(id="m1", role="user", content="which paper has the number?")]
    first = asyncio.run(run(SpikeModel(replies=[asks()]), run_id="r1", messages=ask))
    finish = first[-1]
    assert isinstance(finish, RunFinishedEvent) and isinstance(finish.outcome, RunFinishedInterruptOutcome)
    after = SpikeModel(replies=[AIMessage(content="You chose B, so the answer is 42.")])
    answer_b = [ResumeEntry(interrupt_id=finish.outcome.interrupts[0].id, status="resolved", payload="B")]
    second = asyncio.run(run(after, run_id="r2", messages=[], resume=answer_b))
    assert "answer is 42" in "".join(e.delta for e in second if isinstance(e, TextMessageContentEvent))
    tool_msgs = [m for m in after.seen[0] if isinstance(m, ToolMessage)]  # the model saw the person's answer as the tool result
    assert [m.content for m in tool_msgs] == ["B"]


@pytest.mark.parametrize("decision,sent,shown", [
    ({"type": "approve"}, ["hello"], "sent: hello"),
    ({"type": "edit", "edited_action": {"name": "send_note", "args": {"text": "edited"}}}, ["edited"], "sent: edited"),
    ({"type": "reject", "message": "not now"}, [], "not now"),
])
def test_reject_and_edit_decisions_behave_as_documented(decision, sent, shown):
    model = SpikeModel(replies=[notes("hello"), AIMessage(content="done")])
    install(model, review=True)
    first = post("send a note")
    (pause,) = paused(first)
    assert SENT == []  # nothing ran before the person decided
    second = post(None, run="r2", resume=resolve(pause["id"], {"decisions": [decision]}))
    assert answer(second) == "done" and SENT == sent
    assert shown in "".join(str(m.content) for m in model.seen[-1] if isinstance(m, ToolMessage))


def test_a_second_resume_of_the_same_pause_is_refused():
    """Measured: the second resume is ignored without an error (the run starts and finishes, the model is not called). The pause cannot be
    replayed, but the person gets no message either. H3 should answer it with a clear error."""
    model = SpikeModel(replies=[asks(), AIMessage(content="first answer"), AIMessage(content="never played")])
    install(model)
    (pause,) = paused(post("which paper?"))
    assert answer(post(None, run="r2", resume=resolve(pause["id"], "B"))) == "first answer"
    again = post(None, run="r3", resume=resolve(pause["id"], "A"))  # the same interrupt id, answered a second time
    assert "never played" not in answer(again) and "first answer" not in answer(again)
    assert len(model.seen) == 2  # the model was not called a third time: the old pause cannot be replayed


def test_another_user_cannot_resume_the_thread_404(_tmp_db):
    install(SpikeModel(replies=[asks(), AIMessage(content="leaked")]))
    (pause,) = paused(post("which paper?", thread="mine"))
    with _tmp_db() as db:
        other = User(username="intruder", password_hash="x$y")
        db.add(other)
        db.commit()
    app.dependency_overrides[current_user] = lambda: other
    r = client.post("/chat", json=body(None, thread="mine", run="r2", resume=resolve(pause["id"], "B")), headers={"accept": "text/event-stream"})
    assert r.status_code == 404


def _small_summaries(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_SUMMARIZE_TOKENS", 1)  # every turn that has history is summarized
    monkeypatch.setattr(settings, "AGENT_KEEP_MESSAGES", 2)


def _orphans(messages):
    """Tool results that no earlier AI message asked for (a model API refuses such a history)."""
    asked = set()
    bad = []
    for m in messages:
        if isinstance(m, AIMessage):
            asked |= {c["id"] for c in m.tool_calls}
        if isinstance(m, ToolMessage) and m.tool_call_id not in asked:
            bad.append(m.tool_call_id)
    return bad


def test_the_answer_survives_a_summary_on_a_long_thread(monkeypatch):
    """Structure only: a scripted summarizer cannot show that a real one keeps the answer (see the live placeholder below)."""
    _small_summaries(monkeypatch)
    model = SpikeModel(replies=[asks(), AIMessage(content="You chose B."), AIMessage(content="turn two"), AIMessage(content="turn three")])
    install(model)
    (pause,) = paused(post("which paper?"))
    post(None, run="r2", resume=resolve(pause["id"], "B"))
    post("another question", run="r3")
    post("a third question", run="r4")
    assert model.summaries >= 1
    for shown in model.seen:
        assert _orphans(shown) == []  # the history sent to the model stays valid after a summary


@pytest.mark.skip(reason="needs the real model: does DeepSeek's summary keep the person's answer? Ask the owner before spending credits")
def test_the_answer_survives_a_summary_with_the_real_model():
    ...


def test_a_pause_in_the_same_turn_as_a_summary_keeps_the_pending_tool_call(monkeypatch):
    _small_summaries(monkeypatch)
    model = SpikeModel(replies=[AIMessage(content="first answer"), asks(call_id="late"), AIMessage(content="You chose B.")])
    install(model)
    post("a first question")
    evs = post("a second question that needs a choice", run="r2")  # summarized, then the model asks the person
    assert model.summaries >= 1
    (pause,) = paused(evs)
    done = post(None, run="r3", resume=resolve(pause["id"], "B"))
    assert answer(done) == "You chose B." and paused(done) == []
    tool_msgs = [m for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.content) for m in tool_msgs] == [("late", "B")] and _orphans(model.seen[-1]) == []


@pytest.mark.skip(reason="needs H3: the expiry (HITL_PAUSE_MINUTES) is not built; today a pause waits for ever")
def test_an_expired_pause_says_so_and_the_thread_accepts_a_new_message():
    ...


def _chats_used(_tmp_db):
    with _tmp_db() as db:
        return sum(u.chats for u in db.scalars(select(Usage)))


@pytest.mark.xfail(strict=True, reason="H3: today a resume spends a second chat quota (backend/routes/chat.py spends one per request)")
def test_one_question_and_one_resume_spend_one_chat_quota(_tmp_db):
    install(SpikeModel(replies=[asks(), AIMessage(content="done")]))
    (pause,) = paused(post("which paper?"))
    post(None, run="r2", resume=resolve(pause["id"], "B"))
    assert _chats_used(_tmp_db) == 1


@pytest.mark.xfail(strict=True, reason="H3: today a run that stops at a question is saved as 'ok'; the plan says 'paused', then 'ok'")
def test_the_run_record_shows_paused_then_ok(_tmp_db):
    install(SpikeModel(replies=[asks(), AIMessage(content="done")]))
    (pause,) = paused(post("which paper?"))
    with _tmp_db() as db:
        assert db.scalars(select(Run).order_by(Run.started_at)).first().status == "paused"
    post(None, run="r2", resume=resolve(pause["id"], "B"))

