from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import get_db
from backend.models import Message, Thread
from backend.schemas import MessageOut, ThreadOut

router = APIRouter(prefix="/threads", tags=["threads"])


@router.get("", response_model=list[ThreadOut])
def list_threads(db: Session = Depends(get_db)) -> list[Thread]:
    return list(db.scalars(select(Thread).order_by(Thread.created_at.desc())))


@router.get("/{thread_id}/messages", response_model=list[MessageOut])
async def thread_messages(thread_id: str, request: Request, db: Session = Depends(get_db)) -> list[MessageOut]:
    """What a person saw in this conversation: their questions and the agent's answers (no tool traffic)."""
    saved = db.scalars(select(Message).where(Message.thread_id == thread_id).order_by(Message.id)).all()
    if saved:
        return [MessageOut(role=m.role, content=m.content) for m in saved]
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
