"""Operator routes: list accounts, approve / disable them, grant or remove the admin role."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.audit import event
from backend.auth import require_admin
from backend.db import get_db
from backend.models import User
from backend.schemas import AdminUserOut, AdminUserPatch

router = APIRouter(prefix="/admin", tags=["admin"])


def active_admins(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.status == "active")) or 0


def change_user(db: Session, user: User, role: str | None = None, status: str | None = None) -> None:
    """Shared by the API and the command line. The last active admin can be neither demoted nor disabled."""
    role, status = role or user.role, status or user.status
    leaves_admin_pool = user.role == "admin" and user.status == "active" and (role != "admin" or status != "active")
    user.role, user.status = role, status
    # Write first, then count: the flush takes SQLite's write lock, so a concurrent change waits here and its count sees ours.
    # (Counting before the write would let two admins demoting each other both see "2" and leave none.)
    db.flush()
    if leaves_admin_pool and active_admins(db) == 0:
        db.rollback()
        raise ValueError("this is the last active admin")
    db.commit()


@router.get("/users", response_model=list[AdminUserOut])
def list_users(db: Session = Depends(get_db), admin: User = Depends(require_admin)) -> list[User]:
    return list(db.scalars(select(User).order_by(User.id)))


@router.patch("/users/{user_id}", response_model=AdminUserOut)
def patch_user(user_id: int, patch: AdminUserPatch, db: Session = Depends(get_db), admin: User = Depends(require_admin)) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "no such user")
    try:
        change_user(db, user, patch.role, patch.status)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    event("admin.user_changed", admin_id=admin.id, admin=admin.username, target_id=user.id, target=user.username, role=user.role, status=user.status)
    return user
