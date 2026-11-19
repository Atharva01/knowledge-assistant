"""POST /chat: the agent over AG-UI. The body is the standard AG-UI `RunAgentInput` (threadId, runId, messages, ...),
the reply is a stream of AG-UI events (server-sent events). The agent's own memory lives in its checkpointer, keyed by
`threadId`: a client may send only the new user message and still continue the thread. What the person SEES (questions
and answers) is saved separately in the `messages` table, because the agent's memory gets trimmed by summarization."""
from ag_ui.core.types import RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from backend import quota, trace
from backend.auth import current_user
from backend.db import get_session_factory
from backend.logs import request_id_var
from backend.models import Message, Thread, User

router = APIRouter(tags=["chat"])


def last_user_text(input_data: RunAgentInput) -> str | None:
    return next((m.content for m in reversed(input_data.messages) if m.role == "user" and isinstance(m.content, str)), None)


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


def is_reasoning(event) -> bool:
    """The model's hidden reasoning (REASONING_* events) is not for the UI."""
    return event.type.value.startswith("REASONING")


@router.post("/chat")
async def chat(
    input_data: RunAgentInput, request: Request, factory: sessionmaker = Depends(get_session_factory),
    user: User = Depends(current_user),
) -> StreamingResponse:
    agent = getattr(request.app.state, "chat_agent", None)  # built once in the lifespan (backend/main.py)
    if agent is None:
        raise HTTPException(503, "chat agent is not ready")
    with factory() as db:
        if not input_data.resume:  # a resume answers a question that was already counted
            quota.spend(db, user, "chats")  # a run counts once, not per tool call; a failed run still counts
        remember_question(db, input_data, user)  # ponytail: a quick blocking SQLite write inside the async handler; fine for a few users
    encoder = EventEncoder(accept=request.headers.get("accept", ""))  # the encoder ignores it
    recorder = trace.start(factory, user.id, input_data.thread_id, input_data.run_id, request_id_var.get())
    run = agent.clone()  # the adapter keeps per-run state on the instance, so every request needs its own copy
    # server-side: tells the agent whose documents it may search (app/owner.py); the recorder writes the run's trace
    # metadata: Phoenix shows it on every span, so a span, a runs row and a log line join on run_id / request_id (thread_id is the session)
    run.config = {"configurable": {"user_id": user.id}, "callbacks": [recorder],
                  "metadata": {"user_id": user.id, "run_id": recorder.run_id, "request_id": request_id_var.get()}}

    async def events():
        step, hidden, answers = "", set(), {}  # answers: message id -> text shown to the person, in order
        status = "cancelled"  # stays so when the person presses Stop: the generator is closed before the run ends
        try:
            async for event in run.run(input_data):
                kind = event.type.value
                if kind == "RUN_ERROR":
                    status = "error"
                elif kind == "RUN_FINISHED" and status != "error":
                    status = "paused" if getattr(event.outcome, "type", None) == "interrupt" else "ok"  # paused: waiting for the person's answer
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
            recorder.finish(status, "\n".join(answers.values()))
            with factory() as db:
                for text in answers.values():
                    if text.strip():
                        db.add(Message(thread_id=input_data.thread_id, role="assistant", content=text, run_id=recorder.run_id))
                db.commit()

    return StreamingResponse(events(), media_type=encoder.get_content_type())
