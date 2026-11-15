from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import settings
from backend import quota
from backend.auth import (
    REFRESH_COOKIE,
    UsernameTaken,
    authenticate,
    create_user,
    current_user,
    issue_refresh,
    login_failed,
    login_succeeded,
    make_token,
    refuse_if_locked,
    registration_mode,
    revoke_refresh,
    rotate_refresh,
    set_refresh_cookie,
    throttle_signup,
)
from backend.db import get_db
from backend.models import User
from backend.schemas import LoginRequest, OptionsOut, QuotaOut, SignupRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


def tokens(db: Session, request: Request, response: Response, user: User, family: str | None = None) -> TokenOut:
    """A fresh access token in the body, a fresh refresh token in the cookie."""
    set_refresh_cookie(response, request, issue_refresh(db, user, family))
    return TokenOut(access_token=make_token(user), username=user.username, expires_in=settings.ACCESS_TOKEN_MINUTES * 60)


@router.get("/options", response_model=OptionsOut)
def options() -> OptionsOut:
    mode = registration_mode()
    return OptionsOut(signup=mode != "off", mode=mode)


@router.post("/login", response_model=TokenOut)
def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut:
    refuse_if_locked(db, request, req.username)
    user = authenticate(db, req.username, req.password)
    if user is None:
        login_failed(db, request, req.username)
        raise HTTPException(401, "wrong username or password")  # same message for both cases
    login_succeeded(db, request, req.username)
    if user.status != "active":  # only said after the right password, so it does not reveal which names exist
        raise HTTPException(403, "your account is waiting for approval" if user.status == "pending" else "your account is disabled")
    return tokens(db, request, response, user)


@router.post("/signup", response_model=TokenOut, status_code=201, responses={202: {"description": "awaiting approval"}})
def signup(req: SignupRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut | JSONResponse:
    throttle_signup(db, request)
    mode = registration_mode()
    if mode == "off":
        raise HTTPException(403, "sign-up is closed")
    # The throttle is per address, so without a cap anyone could bury real requests under pending rows.
    if mode == "approval" and (db.scalar(select(func.count()).select_from(User).where(User.status == "pending")) or 0) >= settings.MAX_PENDING:
        raise HTTPException(503, "too many accounts are waiting for approval, try again later")
    try:
        user = create_user(db, req.username, req.password, status="active" if mode == "open" else "pending")
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    except UsernameTaken:
        raise HTTPException(409, "that username is taken") from None
    if user.status == "pending":  # no token until an admin approves
        return JSONResponse({"detail": "account created; it can log in once an admin approves it"}, status_code=202)
    return tokens(db, request, response, user)  # logged in straight away


@router.post("/refresh", response_model=TokenOut)
def refresh(request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut | JSONResponse:
    """Trade the refresh cookie for a new access token (and a new cookie). The page calls this on load and when a token runs out."""
    try:
        user, new_raw = rotate_refresh(db, request.cookies.get(REFRESH_COOKIE))
    except HTTPException:  # built by hand: headers set on the injected `response` are dropped when an HTTPException is raised
        refused = JSONResponse({"detail": "please log in again"}, status_code=401)
        refused.delete_cookie(REFRESH_COOKIE, path="/auth")
        return refused
    set_refresh_cookie(response, request, new_raw)
    return TokenOut(access_token=make_token(user), username=user.username, expires_in=settings.ACCESS_TOKEN_MINUTES * 60)


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)) -> None:
    revoke_refresh(db, request.cookies.get(REFRESH_COOKIE))
    response.delete_cookie(REFRESH_COOKIE, path="/auth")


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user), db: Session = Depends(get_db)) -> UserOut:
    return UserOut(username=user.username, quota=QuotaOut(**quota.remaining(db, user)))
