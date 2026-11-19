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



def resume_with(interrupt_id, payload="B"):
    return [{"interruptId": interrupt_id, "status": "resolved", "payload": payload}]


def raw_post(thread="t1", run="r2", resume=None, text=None):
    body = {"threadId": thread, "runId": run, "state": {}, "tools": [], "context": [], "forwardedProps": {}, "resume": resume,
            "messages": [{"id": "m", "role": "user", "content": text}] if text else []}
    return client.post("/chat", json=body, headers={"accept": "text/event-stream"})


def test_a_second_answer_to_the_same_question_is_refused_with_a_clear_error(_tmp_db):
    install(ScriptedModel(replies=[asks(), AIMessage(content="first answer"), AIMessage(content="never")]))
    pause = pause_of(post("which paper?"))
    post(None, run="r2", resume=resume_with(pause["id"]))
    again = raw_post(run="r3", resume=resume_with(pause["id"], "A"))
    assert again.status_code == 409 and "no longer open" in again.json()["detail"]
    assert chats_used(_tmp_db) == 1


def test_an_answer_that_names_no_open_question_is_refused():
    install(ScriptedModel(replies=[asks()]))
    pause_of(post("which paper?"))
    assert raw_post(resume=resume_with("not-a-real-id")).status_code == 409


def test_an_answer_on_a_thread_with_no_question_is_refused_and_creates_nothing(_tmp_db):
    install(ScriptedModel(replies=[AIMessage(content="plain answer")]))
    assert raw_post(thread="unknown", resume=resume_with("x")).status_code == 404
    assert client.get("/threads").json() == []


def test_a_new_message_closes_the_open_question_and_gets_its_own_answer(_tmp_db):
    model = ScriptedModel(replies=[asks(), AIMessage(content="four")])
    install(model)
    old = pause_of(post("which paper?"))
    evs = post("never mind, what is 2+2?", run="r2")
    assert "four" in "".join(e.get("delta", "") for e in evs) and pause_of(evs) is None
    history = model.seen[-1]  # the model sees the question, a result that says it was not answered, then the new message
    assert [m.content for m in history if isinstance(m, ToolMessage)] == ["The person did not answer and asked something else."]
    assert history[-1].content == "never mind, what is 2+2?"
    assert client.get("/threads/t1/pause").json() is None
    assert raw_post(run="r3", resume=resume_with(old["id"])).status_code == 409  # the old question cannot be answered any more
    with _tmp_db() as db:
        assert [r.status for r in db.scalars(select(Run).order_by(Run.started_at))] == ["cancelled", "ok"]


def test_a_person_who_comes_back_finds_the_question_and_can_answer_it():
    install(ScriptedModel(replies=[asks("Which paper?", ("A", "B")), AIMessage(content="You chose B.")]))
    pause = pause_of(post("which paper?"))
    again = client.get("/threads/t1/pause").json()  # what the page asks when it opens the thread
    assert again == {"id": pause["id"], "message": "Which paper?", "options": ["A", "B"]}
    done = post(None, run="r2", resume=resume_with(again["id"], "B"))
    assert "You chose B." in "".join(e.get("delta", "") for e in done) and client.get("/threads/t1/pause").json() is None


def test_nobody_else_sees_the_question(_tmp_db):
    from backend.auth import current_user
    from backend.models import User
    install(ScriptedModel(replies=[asks()]))
    pause = pause_of(post("which paper?"))
    with _tmp_db() as db:
        other = User(username="intruder", password_hash="x$y")
        db.add(other)
        db.commit()
    app.dependency_overrides[current_user] = lambda: other
    assert client.get("/threads/t1/pause").json() is None
    assert raw_post(resume=resume_with(pause["id"])).status_code == 404


def test_the_transcript_keeps_the_question_and_the_answer():
    install(ScriptedModel(replies=[asks("Which paper?"), AIMessage(content="You chose B.")]))
    pause = pause_of(post("which paper?"))
    def transcript():
        return [{"role": m["role"], "content": m["content"]} for m in client.get("/threads/t1/messages").json()]

    assert transcript()[-1] == {"role": "question", "content": "Which paper?"}
    post(None, run="r2", resume=resume_with(pause["id"], "B"))
    assert transcript() == [
        {"role": "user", "content": "which paper?"}, {"role": "question", "content": "Which paper?"},
        {"role": "user", "content": "B"}, {"role": "assistant", "content": "You chose B."}]


def test_a_new_message_does_not_give_a_finished_tool_call_a_second_result():
    both = AIMessage(content="", tool_calls=[{"name": "list_documents", "args": {}, "id": "c0"},
                                             {"name": "ask_user", "args": {"question": "Which?", "options": ["A"]}, "id": "c1"}])
    model = ScriptedModel(replies=[both, AIMessage(content="four")])
    install(model)
    pause_of(post("which paper?"))
    evs = post("never mind", run="r2")
    assert "four" in "".join(e.get("delta", "") for e in evs)
    ids = [m.tool_call_id for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert sorted(ids) == ["c0", "c1"]  # one result per call, no duplicates


def test_a_conversation_with_a_run_in_flight_refuses_a_second_request():
    from backend.routes import chat
    install(ScriptedModel(replies=[asks()]))
    chat.running.add("t1")  # what a run that is still streaming leaves behind
    try:
        for r in (raw_post(text="again"), raw_post(resume=resume_with("x"))):
            assert r.status_code == 409 and "already in progress" in r.json()["detail"]
        assert raw_post(thread="t2", text="other conversation").status_code == 200  # other conversations are not blocked
    finally:
        chat.running.discard("t1")


def test_the_lock_is_released_after_a_run_a_refused_request_and_a_failed_run():
    from backend.routes import chat
    install(ScriptedModel(replies=[asks(), AIMessage(content="ok")]))  # a third call has no reply: the run fails
    pause = pause_of(post("which paper?"))
    assert chat.running == set()  # the run paused and ended
    assert raw_post(run="r2", resume=resume_with("not-a-real-id")).status_code == 409 and chat.running == set()  # refused before the stream
    post(None, run="r3", resume=resume_with(pause["id"]))
    assert chat.running == set()
    try:
        raw_post(run="r4", text="one more")  # the model has no reply left
    except Exception:
        pass
    assert chat.running == set()


def test_with_the_daily_limit_used_up_by_the_question_the_answer_works_once_and_costs_nothing(_tmp_db, monkeypatch):
    from app import settings
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    install(ScriptedModel(replies=[asks(), AIMessage(content="You chose B."), AIMessage(content="never")]))
    pause = pause_of(post("which paper?"))  # takes the only slot
    assert chats_used(_tmp_db) == 1
    post(None, run="r2", resume=resume_with(pause["id"]))  # free: the question already counted
    assert raw_post(run="r3", resume=resume_with(pause["id"], "A")).status_code == 409  # one pause, one answer
    assert raw_post(run="r4", text="and another").status_code == 429  # a new question is still refused
    assert chats_used(_tmp_db) == 1
