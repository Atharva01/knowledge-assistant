"""POST /feedback: a person flags an answer, a claim or a citation of one of their runs (docs/designs/hitl-design.md, Part 1).
Nothing here changes the agent. The rows only collect cases for the evidence gate and the citation check (python -m eval.from_feedback)."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from backend.auth import current_user
from backend.db import get_db
from backend.models import Feedback, Run, User

router = APIRouter(prefix="/feedback", tags=["feedback"])


class FeedbackIn(BaseModel):
    run_id: str = Field(max_length=64)  # the server's run id (saved with each answer), or the runId the page sent to /chat
    kind: Literal["answer", "claim", "citation"] = "answer"
    verdict: Literal["wrong", "unsupported", "ok"]
    source: str | None = Field(default=None, max_length=300)  # the cited file name (claim, citation)
    heading: str | None = Field(default=None, max_length=300)
    quote: str | None = Field(default=None, max_length=2000)  # the exact passage the flag is about
    note: str | None = Field(default=None, max_length=2000)


class FeedbackOut(BaseModel):
    id: int
    run_id: str
    kind: str
    verdict: str


@router.post("", response_model=FeedbackOut, status_code=201)
def flag(body: FeedbackIn, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Feedback:
    """Save a verdict. A person flags only their own runs (another user's run id gives 404). A second verdict on the same answer
    replaces the first (people change their mind); claims and citations can be flagged many times."""
    run = db.scalar(select(Run).where(Run.user_id == user.id, or_(Run.id == body.run_id, Run.client_run_id == body.run_id)))
    if run is None:
        raise HTTPException(404, "unknown run")
    row = None
    if body.kind == "answer":
        row = db.scalar(select(Feedback).where(Feedback.run_id == run.id, Feedback.user_id == user.id, Feedback.kind == "answer"))
    if row is None:
        row = Feedback(user_id=user.id, run_id=run.id, thread_id=run.thread_id, kind=body.kind)
        db.add(row)
    row.verdict, row.source, row.heading, row.quote, row.note = body.verdict, body.source, body.heading, body.quote, body.note
    db.commit()
    return row
