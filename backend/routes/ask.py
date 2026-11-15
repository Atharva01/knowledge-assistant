from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import sessionmaker

from app import inference
from backend import quota, trace
from backend.auth import current_user
from backend.db import get_session_factory
from backend.logs import request_id_var
from backend.models import User
from backend.schemas import AskRequest, AskResponse, SourceOut

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest, factory: sessionmaker = Depends(get_session_factory), user: User = Depends(current_user),
) -> AskResponse:
    # logged-in users only (every call spends LLM credits), over their own documents.
    # Plain `def`: FastAPI runs it in a thread, so the blocking LLM call does not stall the server
    with factory() as db:
        quota.spend(db, user, "chats")  # same daily count as /chat, or this route would sidestep the limit
    recorder = trace.start(factory, user.id, "ask", None, request_id_var.get())  # runs of this route all have thread_id "ask"
    status = "error"
    try:
        result = inference.answer(req.question, owner=user.id, recorder=recorder)
        status = "ok"
    except Exception as e:  # LLM/network failure: a bad gateway, not a server bug
        raise HTTPException(502, f"answer failed: {type(e).__name__}: {e}") from e
    finally:
        recorder.finish(status)
    sources = [
        SourceOut(
            source=d.metadata["source"], headings=d.metadata["headings"],
            chunk_index=d.metadata["chunk_index"], text=d.page_content,
        )
        for d in result.sources
    ]
    return AskResponse(answer=result.text, sources=sources)
