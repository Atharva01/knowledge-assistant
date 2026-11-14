from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import settings
from backend import quota
from backend.auth import (
    UsernameTaken,
    authenticate,
    create_user,
    current_user,
    make_token,
    registration_mode,
    throttle,
)
from backend.db import get_db
from backend.models import User
from backend.schemas import LoginRequest, OptionsOut, SignupRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/options", response_model=OptionsOut)
def options() -> OptionsOut:
    mode = registration_mode()
    return OptionsOut(signup=mode != "off", mode=mode)


@router.post("/login", response_model=TokenOut)
def login(req: LoginRequest, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    throttle(request, "login")
    user = authenticate(db, req.username, req.password)
    if user is None:
        raise HTTPException(401, "wrong username or password")  # same message for both cases
    if user.status != "active":  # only said after the right password, so it does not reveal which names exist
        raise HTTPException(403, "your account is waiting for approval" if user.status == "pending" else "your account is disabled")
    return TokenOut(access_token=make_token(user), username=user.username)


@router.post("/signup", response_model=TokenOut, status_code=201, responses={202: {"description": "awaiting approval"}})
def signup(req: SignupRequest, request: Request, db: Session = Depends(get_db)) -> TokenOut:
    throttle(request, "signup")
    mode = registration_mode()
    if mode == "off":
        raise HTTPException(403, "sign-up is closed")
    # The throttle is per address, so without a cap anyone could bury real requests under pending rows.
    if mode == "approval" and db.scalar(select(func.count()).select_from(User).where(User.status == "pending")) >= settings.MAX_PENDING:
        raise HTTPException(503, "too many accounts are waiting for approval, try again later")
    try:
        user = create_user(db, req.username, req.password, status="active" if mode == "open" else "pending")
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except UsernameTaken:
        raise HTTPException(409, "that username is taken") from None
    if user.status == "pending":  # no token until an admin approves
        return JSONResponse({"detail": "account created; it can log in once an admin approves it"}, status_code=202)
    return TokenOut(access_token=make_token(user), username=user.username)  # logged in straight away


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user), db: Session = Depends(get_db)) -> UserOut:
    return UserOut(username=user.username, quota=quota.remaining(db, user))
