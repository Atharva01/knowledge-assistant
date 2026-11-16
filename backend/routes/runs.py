"""Read the trace of agent runs (written by backend/trace.py). A person sees only their own runs; an admin sees everyone's."""
from datetime import UTC, datetime, timedelta
from math import ceil

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from backend.auth import current_user
from backend.db import get_db
from backend.models import Run, RunStep, User
from backend.schemas import RunDetailOut, RunOut, RunStatsOut, StepOut

router = APIRouter(prefix="/runs", tags=["runs"])


def visible(user: User) -> list:
    """The filter that keeps a normal user to their own runs (none for an admin)."""
    return [] if user.role == "admin" else [Run.user_id == user.id]


def percentile(sorted_values: list[int], p: float) -> int | None:
    return sorted_values[max(0, ceil(p * len(sorted_values)) - 1)] if sorted_values else None  # nearest rank


@router.get("", response_model=list[RunOut])
def list_runs(
    status: str | None = None, thread_id: str | None = None, tool: str | None = None,
    unsupported: bool = False, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
    db: Session = Depends(get_db), user: User = Depends(current_user),
) -> list[Run]:
    """Newest first. `tool=web_fetch` keeps runs that called that tool; `unsupported=true` keeps runs with a citation the model had no evidence for."""
    query = select(Run).where(*visible(user))
    if status:
        query = query.where(Run.status == status)
    if thread_id:
        query = query.where(Run.thread_id == thread_id)
    if tool:
        query = query.where(exists().where(RunStep.run_id == Run.id, RunStep.kind == "tool", RunStep.name == tool))
    if unsupported:
        query = query.where(Run.unsupported_citations > 0)
    return list(db.scalars(query.order_by(Run.started_at.desc(), Run.id).limit(limit).offset(offset)))


@router.get("/stats", response_model=RunStatsOut)
def run_stats(hours: int = Query(24, ge=1, le=720), db: Session = Depends(get_db), user: User = Depends(current_user)) -> RunStatsOut:
    """Totals for the last `hours` hours. ponytail: reads the window's runs into memory for the percentiles; fine for thousands, use SQL beyond."""
    since = datetime.now(UTC) - timedelta(hours=hours)
    runs = list(db.scalars(select(Run).where(Run.started_at >= since, *visible(user))))
    durations = sorted(round((r.finished_at - r.started_at).total_seconds() * 1000) for r in runs if r.finished_at)
    unverified = db.scalar(
        select(func.count()).select_from(RunStep).join(Run, Run.id == RunStep.run_id)
        .where(Run.started_at >= since, *visible(user), RunStep.name == "web_fetch", RunStep.detail["url_origin"].as_string() != "user")
    )
    return RunStatsOut(
        hours=hours, runs=len(runs), errors=sum(r.status == "error" for r in runs), cancelled=sum(r.status == "cancelled" for r in runs),
        p50_ms=percentile(durations, 0.50), p95_ms=percentile(durations, 0.95),
        input_tokens=sum(r.input_tokens for r in runs), output_tokens=sum(r.output_tokens for r in runs),
        runs_with_unsupported_citations=sum(r.unsupported_citations > 0 for r in runs), unverified_web_fetches=unverified or 0,
    )


@router.get("/{run_id}", response_model=RunDetailOut)
def get_run(run_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> RunDetailOut:
    """One run with its steps in order. Someone else's run and a missing run look the same."""
    run = db.scalar(select(Run).where(Run.id == run_id, *visible(user)))
    if run is None:
        raise HTTPException(404, "unknown run")
    steps = db.scalars(select(RunStep).where(RunStep.run_id == run_id).order_by(RunStep.seq))
    return RunDetailOut(**RunOut.model_validate(run).model_dump(), citations=run.citations, steps=[StepOut.model_validate(s) for s in steps])
