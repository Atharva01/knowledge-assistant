from fastapi import APIRouter, Depends, HTTPException

from app import inference
from backend.auth import current_user
from backend.schemas import AskRequest, AskResponse, SourceOut

router = APIRouter(tags=["ask"], dependencies=[Depends(current_user)])  # logged-in users only: every call spends LLM credits


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:  # plain `def`: FastAPI runs it in a thread, so the blocking LLM call doesn't stall the server
    try:
        result = inference.answer(req.question)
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
