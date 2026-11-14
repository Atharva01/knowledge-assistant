from fastapi import APIRouter, Depends, HTTPException

from app import inference
from backend.auth import current_user
from backend.models import User
from backend.schemas import AskRequest, AskResponse, SourceOut

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, user: User = Depends(current_user)) -> AskResponse:  # logged-in users only (every call spends LLM credits), over their own documents. Plain `def`: FastAPI runs it in a thread, so the blocking LLM call does not stall the server
    try:
        result = inference.answer(req.question, owner=user.id)
    except Exception as e:  # LLM/network failure: a bad gateway, not a server bug
        raise HTTPException(502, f"answer failed: {type(e).__name__}: {e}") from e
    sources = [
        SourceOut(
            source=d.metadata["source"], headings=d.metadata["headings"],
            chunk_index=d.metadata["chunk_index"], text=d.page_content,
        )
        for d in result.sources
    ]
    return AskResponse(answer=result.text, sources=sources)
