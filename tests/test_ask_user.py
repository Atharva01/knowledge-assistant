"""ask_user (docs/designs/hitl-design.md, Part 2): the agent stops at a question, /chat resumes it, quota and run record are right.
Scripted models only. The restart, approve/edit/reject and compaction cases are in the spike branch's tests."""
import json

import pytest
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

import agent.graph as graph
from agent.tools import ask_user
from backend.main import app
from backend.models import Run, Usage

client = TestClient(app)


def asks(question="Which paper?", options=("A", "B"), call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": "ask_user", "args": {"question": question, "options": list(options)}, "id": call_id}])


@pytest.fixture(autouse=True)
def _agent(user_store, fake_rerank, tester):
    yield
    if hasattr(app.state, "chat_agent"):
        del app.state.chat_agent


def install(model):
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=graph.build_agent(InMemorySaver(), model=model), emit_raw_events=False,
                                          emit_interrupt_outcome=True)


def post(text, thread="t1", run="r1", resume=None):
    body = {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {}, "resume": resume,
            "messages": [{"id": f"m-{run}", "role": "user", "content": text}] if text else []}
    r = client.post("/chat", json=body, headers={"accept": "text/event-stream"})
    assert r.status_code == 200, r.text
    return [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]


def pause_of(evs):
    (pause,) = (evs[-1].get("outcome") or {}).get("interrupts") or [None]
    return pause


def chats_used(_tmp_db):
    with _tmp_db() as db:
        return sum(u.chats for u in db.scalars(select(Usage)))


def test_the_tool_is_in_the_agent_and_the_prompt_asks_for_one_question():
    assert ask_user in graph.TOOLS and "ask_user" in graph.SYSTEM


def test_the_question_and_up_to_4_short_options_reach_the_page():
    install(ScriptedModel(replies=[asks("Q" * 500, options=[f"option {i}" * 30 for i in range(9)])]))
    value = pause_of(post("which paper?"))["metadata"]["langgraph"]["raw"]  # the page reads the options from here
    assert len(value["message"]) == 300 and len(value["options"]) == 4 and all(len(o) <= 80 for o in value["options"])


def test_a_question_and_its_answer_spend_one_chat_and_the_run_record_says_paused_then_ok(_tmp_db):
    model = ScriptedModel(replies=[asks(), AIMessage(content="You chose B.")])
    install(model)
    pause = pause_of(post("which paper?"))
    with _tmp_db() as db:
        assert db.scalars(select(Run)).one().status == "paused"
    done = post(None, run="r2", resume=[{"interruptId": pause["id"], "status": "resolved", "payload": "B"}])
    assert "You chose B." in "".join(e.get("delta", "") for e in done) and (done[-1].get("outcome") or {}).get("type") != "interrupt"
    assert chats_used(_tmp_db) == 1
    with _tmp_db() as db:
        assert [r.status for r in db.scalars(select(Run).order_by(Run.started_at))] == ["paused", "ok"]
    assert [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)] == ["B"]
