import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import settings
from backend import quota
from backend.audit import event, who
from backend.auth import (
    REFRESH_COOKIE,
    UsernameTaken,
    authenticate,
    client_address,
    create_user,
    current_user,
    find_or_create_google_user,
    google_enabled,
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
    users_full,
)
from backend.db import get_db
from backend.google import GoogleTokenError, GoogleUnavailable, make_nonce, verify_google_credential
from backend.models import User
from backend.schemas import GoogleLoginRequest, LoginRequest, NonceOut, OptionsOut, QuotaOut, SignupRequest, TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


def tokens(db: Session, request: Request, response: Response, user: User, family: str | None = None) -> TokenOut:
    """A fresh access token in the body, a fresh refresh token in the cookie."""
    set_refresh_cookie(response, request, issue_refresh(db, user, family))
    return TokenOut(access_token=make_token(user), username=user.username, expires_in=settings.ACCESS_TOKEN_MINUTES * 60)


@router.get("/options", response_model=OptionsOut)
def options(db: Session = Depends(get_db)) -> OptionsOut:
    mode = registration_mode()
    return OptionsOut(signup=mode != "off" and not users_full(db) and not google_enabled(), mode=mode,
                      google_client_id=settings.GOOGLE_CLIENT_ID or None)  # with Google on, password sign-up is hidden; password login stays


@router.post("/login", response_model=TokenOut)
def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut:
    refuse_if_locked(db, request, req.username)
    user = authenticate(db, req.username, req.password)
    if user is None:
        event("auth.login_failed", logging.WARNING, client=client_address(request), **who(db, req.username))
        login_failed(db, request, req.username)
        raise HTTPException(401, "wrong username or password")  # same message for both cases
    login_succeeded(db, request, req.username)
    if user.status != "active":  # only said after the right password, so it does not reveal which names exist
        event("auth.login_refused", logging.WARNING, user_id=user.id, username=user.username, reason=user.status, client=client_address(request))
        raise HTTPException(403, "your account is waiting for approval" if user.status == "pending" else "your account is disabled")
    event("auth.login_ok", user_id=user.id, username=user.username, client=client_address(request))
    return tokens(db, request, response, user)


@router.post("/signup", response_model=TokenOut, status_code=201, responses={202: {"description": "awaiting approval"}})
def signup(req: SignupRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut | JSONResponse:
    if google_enabled():
        raise HTTPException(403, "use Google sign-in")
    throttle_signup(db, request)
    mode = registration_mode()
    if mode == "off":
        event("auth.signup_refused", logging.WARNING, reason="closed", client=client_address(request))
        raise HTTPException(403, "sign-up is closed")
    if users_full(db):
        event("auth.signup_refused", logging.WARNING, reason="user_cap", client=client_address(request))
        raise HTTPException(403, "sign-up is full")
    # The throttle is per address, so without a cap anyone could bury real requests under pending rows.
    if mode == "approval" and (db.scalar(select(func.count()).select_from(User).where(User.status == "pending")) or 0) >= settings.MAX_PENDING:
        event("auth.signup_refused", logging.WARNING, reason="pending_cap", client=client_address(request))
        raise HTTPException(503, "too many accounts are waiting for approval, try again later")
    try:
        user = create_user(db, req.username, req.password, status="active" if mode == "open" else "pending")
    except ValueError as e:
        event("auth.signup_refused", reason="invalid", client=client_address(request))
        raise HTTPException(400, str(e)) from None
    except UsernameTaken:
        event("auth.signup_refused", reason="taken", client=client_address(request))
        raise HTTPException(409, "that username is taken") from None
    event("auth.signup", user_id=user.id, username=user.username, status=user.status, client=client_address(request))
    if user.status == "pending":  # no token until an admin approves
        return JSONResponse({"detail": "account created; it can log in once an admin approves it"}, status_code=202)
    return tokens(db, request, response, user)  # logged in straight away


@router.get("/google/nonce", response_model=NonceOut)
def google_nonce() -> NonceOut:
    if not google_enabled():
        raise HTTPException(404, "Google sign-in is not enabled")
    return NonceOut(nonce=make_nonce())


@router.post("/google", response_model=TokenOut, responses={202: {"description": "awaiting approval"}})
def google_login(req: GoogleLoginRequest, request: Request, response: Response, db: Session = Depends(get_db)) -> TokenOut | JSONResponse:
    if not google_enabled():
        raise HTTPException(404, "Google sign-in is not enabled")
    client = client_address(request)
    try:
        identity = verify_google_credential(req.credential, req.nonce)
    except GoogleUnavailable:
        event("auth.google_refused", logging.WARNING, reason="keys_unavailable", client=client)
        raise HTTPException(503, "Google sign-in is temporarily unavailable") from None
    except GoogleTokenError as e:
        event("auth.google_refused", logging.WARNING, reason=e.reason, client=client)  # one generic message out, the reason only in the log
        raise HTTPException(401, "Google sign-in failed") from None
    user = find_or_create_google_user(db, identity, request)
    if user.status == "pending":
        return JSONResponse({"detail": "account created; it can log in once an admin approves it"}, status_code=202)
    if user.status != "active":
        event("auth.login_refused", logging.WARNING, user_id=user.id, username=user.username, reason=user.status, client=client)
        raise HTTPException(403, "your account is disabled")
    event("auth.google_login_ok", user_id=user.id, username=user.username, client=client)
    return tokens(db, request, response, user)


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
