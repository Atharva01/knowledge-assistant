from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.auth import current_user
from backend.db import get_db
from backend.models import Feedback, Message, Thread, User
from backend.schemas import MessageOut, ThreadOut

router = APIRouter(prefix="/threads", tags=["threads"])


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
        return [MessageOut(role=m.role, content=m.content, run_id=m.run_id, feedback=verdicts.get(m.run_id) if m.run_id else None) for m in saved]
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
