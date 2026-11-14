"""Login: scrypt password hashes (stdlib) and short-lived HS256 JWTs. The token goes in `Authorization: Bearer <jwt>`.
JWT_SECRET must be set in the environment (or .env): tokens are only as private as that secret."""
import hashlib
import hmac
import os
import re
import time
from collections import deque
from datetime import datetime, timedelta, timezone

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import settings
from backend.db import get_db
from backend.models import User

load_dotenv(settings.ROOT / ".env")  # does not override a variable already set in the shell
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


_attempts: dict[tuple[str, str], deque] = {}  # (client address, "login"|"signup") -> times of recent attempts


def throttle(request: Request, bucket: str) -> None:
    """At most settings.AUTH_ATTEMPTS tries per window per address. ponytail: in memory and per process (we run one
    worker); behind a reverse proxy the address is the proxy's, so let the proxy forward the real one or limit there."""
    key, now = (request.client.host if request.client else "?", bucket), time.monotonic()
    recent = _attempts.setdefault(key, deque())
    while recent and now - recent[0] > settings.AUTH_WINDOW_SECONDS:
        recent.popleft()
    if len(recent) >= settings.AUTH_ATTEMPTS:
        raise HTTPException(429, "too many attempts, try again in a few minutes", headers={"Retry-After": str(settings.AUTH_WINDOW_SECONDS)})
    recent.append(now)


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.username == normalize_username(username)))
    ok = check_password(password, user.password_hash if user else _DUMMY_HASH)
    return user if user and ok else None


def make_token(user: User) -> str:
    expires = datetime.now(timezone.utc) + timedelta(hours=settings.JWT_TTL_HOURS)
    return jwt.encode({"sub": str(user.id), "exp": expires}, secret(), algorithm="HS256")


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)) -> User:
    """FastAPI dependency: the logged-in user, or 401. Tests replace this one function."""
    unauthorized = HTTPException(401, "not logged in", headers={"WWW-Authenticate": "Bearer"})
    if creds is None:
        raise unauthorized
    try:
        user_id = int(jwt.decode(creds.credentials, secret(), algorithms=["HS256"])["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):  # bad signature, expired, malformed
        raise unauthorized from None
    user = db.get(User, user_id)
    if user is None or user.status != "active":  # account deleted, disabled or never approved: a token already issued stops working at once
        raise unauthorized
    return user


def require_admin(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(403, "admins only")
    return user
