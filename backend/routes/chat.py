"""POST /chat: the agent over AG-UI. The body is the standard AG-UI `RunAgentInput` (threadId, runId, messages, ...),
the reply is a stream of AG-UI events (server-sent events). The agent's own memory lives in its checkpointer, keyed by
`threadId`: a client may send only the new user message and still continue the thread. What the person SEES (questions
and answers) is saved separately in the `messages` table, because the agent's memory gets trimmed by summarization."""
from ag_ui.core.types import RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app import settings
from backend import quota, trace
from backend.auth import current_user
from backend.db import get_session_factory
from backend.logs import request_id_var
from backend.models import Message, Run, Thread, User

router = APIRouter(tags=["chat"])


def last_user_text(input_data: RunAgentInput) -> str | None:
    answer = next((r.payload for r in input_data.resume or [] if isinstance(r.payload, str) and r.payload.strip()), None)
    return answer or next((m.content for m in reversed(input_data.messages) if m.role == "user" and isinstance(m.content, str)), None)


def remember_question(db: Session, input_data: RunAgentInput, user: User) -> None:
    """Add a new thread to the thread list (titled with its first question, owned by `user`) and save the question."""
    question = last_user_text(input_data)
    thread = db.get(Thread, input_data.thread_id)
    if thread is None:
        db.add(Thread(id=input_data.thread_id, user_id=user.id, title=(question or "New conversation")[:60]))
    elif thread.user_id != user.id:  # someone else's conversation: the agent's memory under this id must stay theirs
        raise HTTPException(404, "unknown thread")
    if question:
        db.add(Message(thread_id=input_data.thread_id, role="user", content=question))
    db.commit()


def config_of(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def open_pause(agent, thread_id: str):
    """The agent's state for this thread when it is stopped at a question (ask_user), else None."""
    state = await agent.graph.aget_state(config_of(thread_id))
    return state if state.interrupts else None


async def cancel_pause(agent, state, thread_id: str) -> None:
    """The person sent a new message instead of answering: close the open question. Each tool call that was waiting gets a result
    that says so (a model API refuses a history with an unanswered tool call), then the new message starts a normal run."""
    msgs = state.values["messages"]
    start = max((i for i, m in enumerate(msgs) if isinstance(m, AIMessage)), default=-1)
    # A call that finished in the same step as the question has its result only as a pending write, which aupdate_state would drop:
    # write that result again (same message id, so no duplicate). Only the calls without a result get the "not answered" text.
    results = {m.tool_call_id: m for m in msgs[start + 1:] if isinstance(m, ToolMessage)}
    done = [results.get(c["id"]) or ToolMessage(content="The person did not answer and asked something else.", tool_call_id=c["id"], name=c["name"])
            for c in (msgs[start].tool_calls if start >= 0 else [])]
    await agent.graph.aupdate_state(config_of(thread_id), {"messages": done}, as_node="tools")


def is_reasoning(event) -> bool:
    """The model's hidden reasoning (REASONING_* events) is not for the UI."""
    return event.type.value.startswith("REASONING")


# Thread ids with a /chat run in flight. In memory: this app runs as one process (with more, this needs a shared lock).
running: set[str] = set()


@router.get("/models")
def models(user: User = Depends(current_user)) -> dict:
    """The models a question may be asked with; the first is the default. Empty: there is nothing to pick."""
    return {"models": list(settings.LLM_CHOICES)}


def agent_for(input_data: RunAgentInput, request: Request):
    """The agent for the model the page asked for (forwardedProps.model). Only configured models: a client cannot name any other."""
    props = input_data.forwarded_props
    choice = props.get("model") if isinstance(props, dict) else None
    if not choice:
        return getattr(request.app.state, "chat_agent", None)  # built once in the lifespan (backend/main.py)
    agent = getattr(request.app.state, "chat_agents", {}).get(choice) if isinstance(choice, str) else None
    if agent is None:
        raise HTTPException(400, "that model is not available")
    return agent


@router.post("/chat")
async def chat(
    input_data: RunAgentInput, request: Request, factory: sessionmaker = Depends(get_session_factory),
    user: User = Depends(current_user),
) -> StreamingResponse:
    """One run per conversation at a time: a double click or a second tab would resume the same question twice."""
    if input_data.thread_id in running:
        raise HTTPException(409, "A run is already in progress for this conversation.")
    running.add(input_data.thread_id)  # no await between the check and this line
    try:
        return await start_run(input_data, request, factory, user)
    except BaseException:  # a request that fails before the stream starts must not leave the conversation locked
        running.discard(input_data.thread_id)
        raise


async def start_run(input_data: RunAgentInput, request: Request, factory: sessionmaker, user: User) -> StreamingResponse:
    agent = agent_for(input_data, request)
    input_data = input_data.model_copy(update={"forwarded_props": {}})  # ours only: the AG-UI adapter has its own uses for this field
    if agent is None:
        raise HTTPException(503, "chat agent is not ready")
    if input_data.resume:  # answering a question: it must be this person's thread and a question that is still open
        with factory() as db:
            thread = db.get(Thread, input_data.thread_id)
            if thread is None or thread.user_id != user.id:
                raise HTTPException(404, "unknown thread")
        pause = await open_pause(agent, input_data.thread_id)
        if pause is None or not {r.interrupt_id for r in input_data.resume} <= {i.id for i in pause.interrupts}:
            raise HTTPException(409, "That question is no longer open: it was already answered, or you asked something else.")
    with factory() as db:
        if not input_data.resume:  # a resume answers a question that was already counted
            quota.spend(db, user, "chats")  # a run counts once, not per tool call; a failed run still counts
        remember_question(db, input_data, user)  # ponytail: a quick blocking SQLite write inside the async handler; fine for a few users
    if not input_data.resume and (pause := await open_pause(agent, input_data.thread_id)):
        await cancel_pause(agent, pause, input_data.thread_id)
        with factory() as db:
            db.execute(update(Run).where(Run.thread_id == input_data.thread_id, Run.status == "paused").values(status="cancelled"))
            db.commit()
    encoder = EventEncoder(accept=request.headers.get("accept", ""))  # the encoder ignores it
    recorder = trace.start(factory, user.id, input_data.thread_id, input_data.run_id, request_id_var.get())
    run = agent.clone()  # the adapter keeps per-run state on the instance, so every request needs its own copy
    # server-side: tells the agent whose documents it may search (app/owner.py); the recorder writes the run's trace
    # metadata: Phoenix shows it on every span, so a span, a runs row and a log line join on run_id / request_id (thread_id is the session)
    run.config = {"configurable": {"user_id": user.id}, "callbacks": [recorder],
                  "metadata": {"user_id": user.id, "run_id": recorder.run_id, "request_id": request_id_var.get()}}

    async def events():
        step, hidden, answers, questions = "", set(), {}, []  # answers: message id -> text shown to the person, in order
        status = "cancelled"  # stays so when the person presses Stop: the generator is closed before the run ends
        try:
            async for event in run.run(input_data):
                kind = event.type.value
                if kind == "RUN_ERROR":
                    status = "error"
                elif kind == "RUN_FINISHED" and status != "error":
                    stopped = getattr(event.outcome, "interrupts", None) or []  # not empty: the run waits for the person's answer
                    status = "paused" if stopped else "ok"
                    questions += [i.message for i in stopped if i.message]
                if kind == "STEP_STARTED":
                    step = event.step_name
                if kind.startswith("TEXT_MESSAGE"):
                    mid = event.message_id
                    # The summarizer's output is streamed like an answer, but it is the agent's private notes: never show it.
                    if kind == "TEXT_MESSAGE_START" and step.startswith("SummarizationMiddleware"):
                        hidden.add(mid)
                    if mid in hidden:
                        continue
                    if kind == "TEXT_MESSAGE_START":
                        answers[mid] = ""
                    elif kind == "TEXT_MESSAGE_CONTENT":
                        answers[mid] = answers.get(mid, "") + event.delta
                elif is_reasoning(event):
                    continue
                yield encoder.encode(event)
        except Exception:
            status = "error"
            raise
        finally:  # also runs when the person presses Stop: keep whatever was already written
            try:
                recorder.finish(status, "\n".join(answers.values()))
                with factory() as db:
                    for text in answers.values():
                        if text.strip():
                            db.add(Message(thread_id=input_data.thread_id, role="assistant", content=text, run_id=recorder.run_id))
                    for text in questions:  # shown to the person as a question, not as an answer (plain text, see the page)
                        db.add(Message(thread_id=input_data.thread_id, role="question", content=text, run_id=recorder.run_id))
                    db.commit()
            finally:  # last, so the next request sees the saved messages
                running.discard(input_data.thread_id)

    return StreamingResponse(events(), media_type=encoder.get_content_type())
