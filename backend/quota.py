"""Daily per-user limits on questions and uploads (every question spends LLM credits, every upload spends CPU)."""
import logging
from datetime import UTC, date, datetime, timedelta
from typing import cast

from fastapi import HTTPException
from sqlalchemy import CursorResult, select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from app import settings
from backend.audit import event
from backend.models import Usage, User


def today() -> date:  # a function so tests can move the clock
    return datetime.now(UTC).date()


def limits() -> dict[str, int]:
    return {"chats": settings.QUOTA_CHATS_PER_DAY, "uploads": settings.QUOTA_UPLOADS_PER_DAY}


def spend(db: Session, user: User, kind: str) -> None:
    """Count one `kind` ("chats" | "uploads") for today, or raise 429 when today's limit is used up. One SQL statement, so two
    simultaneous requests cannot both take the last slot."""
    if user.role == "admin":  # operators are not limited
        return
    limit, day, column = limits()[kind], today(), Usage.__table__.c[kind]
    if limit <= 0:  # 0 (or less) means unlimited, nothing to count
        return
    taken = cast(CursorResult, db.execute(
        insert(Usage).values(user_id=user.id, day=day, chats=int(kind == "chats"), uploads=int(kind == "uploads"))
        .on_conflict_do_update(index_elements=["user_id", "day"], set_={kind: column + 1}, where=column < limit)
    )).rowcount > 0
    db.commit()
    if not taken:
        event("quota.exceeded", logging.WARNING, user_id=user.id, kind=kind, limit=limit)
        midnight = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
        wait = int((midnight - datetime.now(UTC)).total_seconds()) + 1
        raise HTTPException(429, f"Daily limit of {limit} reached. It resets at midnight UTC.", headers={"Retry-After": str(wait)})


def refund(db: Session, user: User, kind: str) -> None:
    """Give back one slot taken by spend(), for work that failed through our fault (not the client's). Never goes below zero."""
    if user.role == "admin" or limits()[kind] <= 0:  # spend() counted nothing for these
        return
    column = Usage.__table__.c[kind]
    db.execute(update(Usage).where(Usage.user_id == user.id, Usage.day == today(), column > 0).values({kind: column - 1}))
    db.commit()


def remaining(db: Session, user: User) -> dict[str, int | None]:
    """What is left today per kind; None for an unlimited kind (and for everything, for an admin: spend() never limits them)."""
    if user.role == "admin":
        return {k: None for k in limits()}
    row = db.scalar(select(Usage).where(Usage.user_id == user.id, Usage.day == today()))
    return {k: max(0, v - (getattr(row, k) if row else 0)) if v > 0 else None for k, v in limits().items()}
