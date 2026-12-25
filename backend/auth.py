"""Login: scrypt password hashes (stdlib) and short-lived HS256 JWTs. The token goes in `Authorization: Bearer <jwt>`.
JWT_SECRET must be set in the environment (or .env): tokens are only as private as that secret."""
import hashlib
import hmac
import logging
import os
import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, cast

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import settings
from backend.audit import event, who  # noqa: F401  who is re-exported for the routes
from backend.db import get_db
from backend.models import LoginAttempt, RefreshToken, User

load_dotenv(settings.ROOT / ".env")  # does not override a variable already set in the shell
if TYPE_CHECKING:
    from backend.google import GoogleIdentity  # google.py imports secret() from here
_bearer = HTTPBearer(auto_error=False)  # auto_error off: a missing header becomes our own 401 below


def secret() -> str:
    value = os.environ.get("JWT_SECRET", "")
    if len(value) < 32:
        raise RuntimeError('JWT_SECRET must be set to a random string of 32+ characters, e.g. python -c "import secrets; print(secrets.token_urlsafe(48))"')
    return value


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return f"{salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()}"


def check_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$")
    candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    return hmac.compare_digest(candidate, bytes.fromhex(digest))


_DUMMY_HASH = hash_password("not-a-real-password")  # checked for unknown usernames so the response time does not reveal which exist


USERNAME_RULE = "username must be 3-32 characters: letters, digits, _ . -"
_USERNAME = re.compile(r"[a-z0-9_.-]{3,32}")


def normalize_username(raw: str) -> str:
    return raw.strip().lower()  # "Alice " and "alice" are the same account


def registration_mode() -> str:
    """"off" (accounts only from the command line), "approval" (sign-up makes a pending account an admin must enable) or "open".
    SIGNUP_CLOSED=true is the older name for "off". A misspelt value closes sign-up: failing closed is the safe way."""
    mode = os.environ.get("REGISTRATION_MODE", "").strip().lower()
    if not mode:
        return "off" if os.environ.get("SIGNUP_CLOSED", "").lower() in {"1", "true", "yes"} else "open"
    return mode if mode in {"off", "approval", "open"} else "off"


def signup_open() -> bool:
    return registration_mode() != "off"


def users_full(db: Session) -> bool:
    """True once settings.MAX_USERS non-admin accounts exist. Near the cap two simultaneous sign-ups can overshoot it by one or two."""
    return settings.MAX_USERS > 0 and (db.scalar(select(func.count()).select_from(User).where(User.role != "admin")) or 0) >= settings.MAX_USERS


class UsernameTaken(Exception):
    pass


def create_user(db: Session, username: str, password: str, role: str = "user", status: str = "active") -> User:
    """The one place accounts are made (sign-up endpoint and the command line). A new account starts empty: its
    conversations are rows in `threads` carrying its user id, and nobody inherits another account's (or an unowned) one."""
    username = normalize_username(username)
    if not _USERNAME.fullmatch(username):
        raise ValueError(USERNAME_RULE)
    if not 8 <= len(password) <= 256:  # the cap keeps a huge password from turning into a huge scrypt job
        raise ValueError("password must be 8-256 characters")
    user = User(username=username, password_hash=hash_password(password), role=role, status=status)
    db.add(user)
    try:
        db.flush()  # assigns user.id; the unique constraint catches two sign-ups for the same name at once
    except IntegrityError:
        db.rollback()
        raise UsernameTaken(username) from None
    db.commit()
    return user


def client_address(request: Request) -> str:
    return request.client.host if request.client else "?"  # behind the proxy this is the real address (uvicorn --proxy-headers)


def failures(db: Session, key: str, minutes: float) -> int:
    since = datetime.now(UTC) - timedelta(minutes=minutes)
    return db.scalar(select(func.count()).select_from(LoginAttempt).where(LoginAttempt.key == key, LoginAttempt.failed_at > since)) or 0


def add_failure(db: Session, *keys: str) -> None:
    db.add_all(LoginAttempt(key=k) for k in keys)
    # purge old rows as we go
    db.execute(delete(LoginAttempt).where(LoginAttempt.failed_at < datetime.now(UTC) - timedelta(days=1)).execution_options(synchronize_session=False))
    db.commit()


def _user_key(request: Request, username: str) -> str:
    """The per-user counter is per (username, address): keyed on the name alone, anyone could lock a known account out."""
    return f"user:{normalize_username(username)}|{client_address(request)}"


def refuse_if_locked(db: Session, request: Request, username: str) -> None:
    """429 while this username from this address (or this address alone) has too many recent wrong passwords."""
    if (failures(db, _user_key(request, username), settings.LOCKOUT_MINUTES) >= settings.LOCKOUT_USER_FAILURES
            or failures(db, f"ip:{client_address(request)}", settings.LOCKOUT_MINUTES) >= settings.LOCKOUT_IP_FAILURES):
        event("auth.login_locked", logging.WARNING, client=client_address(request), **who(db, username))
        raise HTTPException(429, "too many attempts, try again in a few minutes", headers={"Retry-After": str(settings.LOCKOUT_MINUTES * 60)})


def login_failed(db: Session, request: Request, username: str) -> None:
    add_failure(db, _user_key(request, username), f"ip:{client_address(request)}")


def login_succeeded(db: Session, request: Request, username: str) -> None:
    db.execute(delete(LoginAttempt).where(LoginAttempt.key == _user_key(request, username)))
    db.commit()


def throttle_signup(db: Session, request: Request) -> None:
    """Every sign-up try counts: at most settings.AUTH_ATTEMPTS per window per address."""
    key = f"signup:{client_address(request)}"
    if failures(db, key, settings.AUTH_WINDOW_SECONDS / 60) >= settings.AUTH_ATTEMPTS:
        event("auth.signup_throttled", logging.WARNING, client=client_address(request))
        raise HTTPException(429, "too many attempts, try again in a few minutes", headers={"Retry-After": str(settings.AUTH_WINDOW_SECONDS)})
    add_failure(db, key)


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.username == normalize_username(username)))
    stored = user.password_hash if user else None
    ok = check_password(password, stored or _DUMMY_HASH)  # a Google-only account (no hash) costs the same as an unknown name
    return user if user and stored and ok else None


def google_enabled() -> bool:
    return bool(settings.GOOGLE_CLIENT_ID)


def _google_username(email: str) -> str:
    local = re.sub(r"[^a-z0-9_.-]", "_", email.split("@")[0].lower())[:20]
    if len(local) < 3:
        local += "user"
    return f"{local}-{secrets.token_hex(2)}"


def find_or_create_google_user(db: Session, identity: "GoogleIdentity", request: Request) -> User:
    """The account for a verified Google identity, matched on the stable `sub` (never on email). A new one obeys the
    same closed / cap / approval rules as password sign-up."""
    user = db.scalar(select(User).where(User.google_sub == identity.sub))
    if user is not None:
        if user.email != identity.email:
            user.email = identity.email
            db.commit()
        return user
    mode = registration_mode()
    client = client_address(request)
    if mode == "off":
        event("auth.signup_refused", logging.WARNING, reason="closed", client=client)
        raise HTTPException(403, "sign-up is closed")
    if users_full(db):
        event("auth.signup_refused", logging.WARNING, reason="user_cap", client=client)
        raise HTTPException(403, "sign-up is full")
    if mode == "approval" and (db.scalar(select(func.count()).select_from(User).where(User.status == "pending")) or 0) >= settings.MAX_PENDING:
        event("auth.signup_refused", logging.WARNING, reason="pending_cap", client=client)
        raise HTTPException(503, "too many accounts are waiting for approval, try again later")
    throttle_signup(db, request)
    for _ in range(5):
        user = User(username=_google_username(identity.email), password_hash=None, google_sub=identity.sub, email=identity.email,
                    role="user", status="active" if mode == "open" else "pending")
        db.add(user)
        try:
            db.commit()
        except IntegrityError:  # a double click made the same account, or the random suffix collided
            db.rollback()
            existing = db.scalar(select(User).where(User.google_sub == identity.sub))
            if existing is not None:
                return existing
            continue
        event("auth.signup", user_id=user.id, username=user.username, status=user.status, client=client, via="google")
        return user
    raise HTTPException(503, "please try again")


def make_token(user: User) -> str:
    expires = datetime.now(UTC) + timedelta(minutes=settings.ACCESS_TOKEN_MINUTES)
    return jwt.encode({"sub": str(user.id), "exp": expires}, secret(), algorithm="HS256")


# ---- refresh tokens: opaque, stored as a hash, rotated on every use, revoked as a family when one is used twice
REFRESH_COOKIE = "refresh_token"


def _hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)  # SQLite hands datetimes back without a zone


def issue_refresh(db: Session, user: User, family: str | None = None) -> str:
    raw = secrets.token_urlsafe(48)
    db.add(RefreshToken(user_id=user.id, token_hash=_hash(raw), family_id=family or uuid.uuid4().hex,
                        expires_at=datetime.now(UTC) + timedelta(days=settings.REFRESH_TOKEN_DAYS)))
    # purge long-dead rows
    db.execute(delete(RefreshToken).where(RefreshToken.expires_at < datetime.now(UTC) - timedelta(days=1)).execution_options(synchronize_session=False))
    db.commit()
    return raw


def _revoke_family(db: Session, family: str) -> None:
    now = datetime.now(UTC)
    for row in db.scalars(select(RefreshToken).where(RefreshToken.family_id == family, RefreshToken.revoked_at.is_(None))):
        row.revoked_at = now
    db.commit()


def rotate_refresh(db: Session, raw: str | None) -> tuple[User, str]:
    """Trade a valid refresh token for its successor, or raise 401. A token that was already used is a copy: revoke the family,
    unless it was used only moments ago (two tabs sharing the cookie): that one is refused but the family stays valid."""
    unauthorized = HTTPException(401, "please log in again")
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == _hash(raw))) if raw else None
    if row is None or row.revoked_at is not None or _utc(row.expires_at) < datetime.now(UTC):
        raise unauthorized
    now = datetime.now(UTC)
    # One statement claims the token, so two simultaneous requests cannot both win.
    claimed = cast(CursorResult, db.execute(update(RefreshToken).where(RefreshToken.id == row.id, RefreshToken.used_at.is_(None))
                                            .values(used_at=now).execution_options(synchronize_session=False))).rowcount
    db.commit()
    if not claimed:
        if now - _utc(cast(datetime, row.used_at)) > timedelta(seconds=settings.REFRESH_REUSE_LEEWAY_SECONDS):
            event("auth.refresh_reuse", logging.WARNING, user_id=row.user_id)  # a copied token: the whole login is revoked
            _revoke_family(db, row.family_id)
        raise unauthorized
    user = db.get(User, row.user_id)
    if user is None or user.status != "active":
        raise unauthorized
    return user, issue_refresh(db, user, row.family_id)


def revoke_refresh(db: Session, raw: str | None) -> None:
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == _hash(raw))) if raw else None
    if row is not None:
        _revoke_family(db, row.family_id)


def set_refresh_cookie(response: Response, request: Request, raw: str) -> None:
    """HttpOnly (scripts cannot read it), SameSite=Strict, only ever sent to /auth/*. Secure over HTTPS (COOKIE_SECURE overrides)."""
    forced = os.environ.get("COOKIE_SECURE", "").lower()
    secure = forced in {"1", "true", "yes"} if forced else request.url.scheme == "https"
    response.set_cookie(REFRESH_COOKIE, raw, max_age=settings.REFRESH_TOKEN_DAYS * 86400, path="/auth", httponly=True, samesite="strict", secure=secure)


def current_user(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)) -> User:
    """FastAPI dependency: the logged-in user, or 401. Tests replace this one function."""
    unauthorized = HTTPException(401, "not logged in", headers={"WWW-Authenticate": "Bearer"})
    if creds is None:
        event("auth.token_rejected", logging.DEBUG, reason="missing", client=client_address(request))
        raise unauthorized
    try:
        user_id = int(jwt.decode(creds.credentials, secret(), algorithms=["HS256"])["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):  # bad signature, expired, malformed
        event("auth.token_rejected", logging.WARNING, reason="invalid", client=client_address(request))
        raise unauthorized from None
    user = db.get(User, user_id)
    if user is None or user.status != "active":  # account deleted, disabled or never approved: a token already issued stops working at once
        event("auth.token_rejected", logging.WARNING, reason="inactive", user_id=user_id, client=client_address(request))
        raise unauthorized
    request.state.user_id = user.id  # for the request log line (backend/logs.py)
    return user


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        event("authz.admin_required", logging.WARNING, user_id=user.id)
        raise HTTPException(403, "admins only")
    return user
