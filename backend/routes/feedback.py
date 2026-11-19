"""POST /feedback: the person's verdicts (docs/designs/hitl-design.md, Part 1). Nothing here changes the agent. The rows only collect
cases for the evidence gate and the citation check (python -m eval.from_feedback).

The page asks for a verdict at one moment only: when the person corrected the agent and the agent has answered again.
1. The person says an answer is wrong and writes what it should say: verdict "wrong", the note is the correction.
2. The page sends the correction to the agent as the next message.
3. The page asks about the new answer: "fine", "good" or "wrong". That verdict has `corrects_run_id` = the run that was wrong."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.auth import current_user
from backend.db import get_db
from backend.models import Feedback, Run, User

router = APIRouter(prefix="/feedback", tags=["feedback"])


class FeedbackIn(BaseModel):
    run_id: str = Field(max_length=64)  # the server's run id (saved with each answer), or the runId the page sent to /chat
    verdict: Literal["wrong", "fine", "good"]
    kind: Literal["answer", "claim", "citation"] = "answer"
    corrects_run_id: str | None = Field(default=None, max_length=64)  # only with "fine" or "good", and "wrong" after a correction
    source: str | None = Field(default=None, max_length=300)  # the cited file name (claim, citation)
    heading: str | None = Field(default=None, max_length=300)
    quote: str | None = Field(default=None, max_length=2000)  # the exact passage the flag is about
    note: str | None = Field(default=None, max_length=2000)


class FeedbackOut(BaseModel):
    id: int
    run_id: str
    kind: str
    verdict: str


def own_run(db: Session, user: User, run_id: str) -> Run:
    """The user's run with this server id or page-made id. Someone else's run, or none, gives 404."""
    run = db.scalar(select(Run).where(Run.user_id == user.id, or_(Run.id == run_id, Run.client_run_id == run_id)))
    if run is None:
        raise HTTPException(404, "unknown run")
    return run


def check_link(db: Session, user: User, run: Run, earlier: Run) -> None:
    """`earlier` must be the wrong answer this run corrects: another run, same conversation, not later, and flagged "wrong" by this user."""
    if earlier.id == run.id:
        raise HTTPException(422, "corrects_run_id is the same run")
    if earlier.thread_id != run.thread_id:
        raise HTTPException(422, "corrects_run_id is from another conversation")
    if earlier.started_at > run.started_at:  # <=, not <: two runs can get the same clock reading
        raise HTTPException(422, "corrects_run_id started after the run")
    flagged = db.scalar(select(Feedback.id).where(Feedback.run_id == earlier.id, Feedback.user_id == user.id, Feedback.kind == "answer",
                                                  Feedback.verdict == "wrong"))
    if flagged is None:
        raise HTTPException(422, "corrects_run_id was not flagged wrong")


def answer_row(db: Session, user: User, run: Run) -> Feedback | None:
    return db.scalar(select(Feedback).where(Feedback.run_id == run.id, Feedback.user_id == user.id, Feedback.kind == "answer"))


@router.post("", response_model=FeedbackOut, status_code=201)
def flag(body: FeedbackIn, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Feedback:
    """Save a verdict. A person flags only their own runs. A second verdict on the same answer replaces the first (people change their
    mind); claims and citations can be flagged many times."""
    run = own_run(db, user, body.run_id)
    earlier = None
    if body.corrects_run_id:
        if body.kind != "answer":
            raise HTTPException(422, "corrects_run_id only goes with kind answer")
        earlier = own_run(db, user, body.corrects_run_id)
        check_link(db, user, run, earlier)
    row = answer_row(db, user, run) if body.kind == "answer" else None
    for attempt in range(2):
        if row is None:
            row = Feedback(user_id=user.id, run_id=run.id, thread_id=run.thread_id, kind=body.kind)
            db.add(row)
        row.verdict, row.source, row.heading, row.quote, row.note = body.verdict, body.source, body.heading, body.quote, body.note
        if earlier:  # a later "wrong" without the link keeps the link the earlier rating had
            row.corrects_run_id = earlier.id
        try:
            db.commit()
            return row
        except IntegrityError:  # a double click: the other request inserted the answer row first, so update that one
            db.rollback()
            row = answer_row(db, user, run) if body.kind == "answer" else None
            if row is None or attempt:
                raise
    raise AssertionError("unreachable")
