from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete, select, tuple_
from sqlalchemy.orm import Session

from backend.auth import current_user
from backend.db import get_db
from backend.models import Feedback, Message, Run, Thread, User
from backend.routes.chat import open_pause
from backend.schemas import MessageOut, PauseOut, ThreadOut

router = APIRouter(prefix="/threads", tags=["threads"])

CORRECTION_PREFIX = "That is wrong. "  # backend/static/app.js sends this same text before the note: keep them equal


@router.get("", response_model=list[ThreadOut])
def list_threads(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[Thread]:
    return list(db.scalars(select(Thread).where(Thread.user_id == user.id).order_by(Thread.created_at.desc())))


@router.delete("/{thread_id}", status_code=204)
async def delete_thread(thread_id: str, request: Request, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    """Remove a conversation: its list entry, its saved transcript and the agent's memory of it."""
    thread = db.get(Thread, thread_id)
    if thread is None or thread.user_id != user.id:
        raise HTTPException(404, "unknown thread")
    db.execute(delete(Message).where(Message.thread_id == thread_id))
    db.execute(delete(Feedback).where(Feedback.thread_id == thread_id))  # a flag holds a quote of the person's paper: it goes with the conversation
    db.delete(thread)
    db.commit()
    agent = getattr(request.app.state, "chat_agent", None)
    if agent is not None:
        await agent.graph.checkpointer.adelete_thread(thread_id)


@router.get("/{thread_id}/pause", response_model=PauseOut | None)
async def thread_pause(thread_id: str, request: Request, db: Session = Depends(get_db), user: User = Depends(current_user)) -> PauseOut | None:
    """The question this conversation is waiting on, or null. The page asks when it opens a thread, so a person who left in the middle
    of a question finds it again, with its buttons."""
    thread = db.get(Thread, thread_id)
    agent = getattr(request.app.state, "chat_agent", None)
    if thread is None or thread.user_id != user.id or agent is None:
        return None
    state = await open_pause(agent, thread_id)
    if state is None:
        return None
    first = state.interrupts[0]
    value = first.value if isinstance(first.value, dict) else {}
    return PauseOut(id=first.id, message=str(value.get("message", "")), options=[str(o) for o in value.get("options", [])])


@router.get("/{thread_id}/messages", response_model=list[MessageOut])
async def thread_messages(
    thread_id: str, request: Request, db: Session = Depends(get_db), user: User = Depends(current_user)
) -> list[MessageOut]:
    """What a person saw in this conversation: their questions and the agent's answers (no tool traffic)."""
    thread = db.get(Thread, thread_id)
    if thread is None or thread.user_id != user.id:  # unknown and someone else's look the same: nothing to see
        return []
    saved = db.scalars(select(Message).where(Message.thread_id == thread_id).order_by(Message.id)).all()
    if saved:
        answers = select(Feedback.run_id, Feedback.verdict).where(Feedback.thread_id == thread_id, Feedback.user_id == user.id, Feedback.kind == "answer")
        verdicts = dict(db.execute(answers).tuples().all())
        out = [MessageOut(role=m.role, content=m.content, run_id=m.run_id, feedback=verdicts.get(m.run_id) if m.run_id else None) for m in saved]
        latest = next((m for m in reversed(out) if m.role == "assistant" and m.run_id), None)
        if latest and latest.feedback is None:  # the page asks "fine, good or wrong?" only after a correction was really sent
            run = db.get(Run, latest.run_id)
            before = db.scalar(select(Run.id).where(Run.thread_id == thread_id, Run.user_id == user.id,
                                                    tuple_(Run.started_at, Run.id) < tuple_(run.started_at, run.id))
                               .order_by(Run.started_at.desc(), Run.id.desc()).limit(1)) if run else None
            flag = db.scalar(select(Feedback).where(Feedback.run_id == before, Feedback.user_id == user.id, Feedback.kind == "answer",
                                                    Feedback.verdict == "wrong")) if before else None
            i = next(i for i, m in enumerate(saved) if m.run_id == latest.run_id)
            asked = saved[i - 1].content if i > 0 and saved[i - 1].role == "user" else None
            if flag and flag.note and asked is not None and asked.strip() == (CORRECTION_PREFIX + flag.note).strip():
                latest.verdict_due_for = before
        return out
    # Conversations from before the transcript table existed: rebuild what we can from the agent's memory
    # (which summarization may have trimmed).
    agent = getattr(request.app.state, "chat_agent", None)
    if agent is None:
        raise HTTPException(503, "chat agent is not ready")
    state = await agent.graph.aget_state({"configurable": {"thread_id": thread_id}})
    out = []
    for m in state.values.get("messages", []):
        if m.additional_kwargs.get("lc_source") == "summarization":  # the stand-in for old turns, not something the user wrote
            continue
        if isinstance(m, HumanMessage):
            out.append(MessageOut(role="user", content=m.text))
        elif isinstance(m, AIMessage) and m.text.strip() and not m.tool_calls:
            out.append(MessageOut(role="assistant", content=m.text))
    return out
