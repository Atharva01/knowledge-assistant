"""Login: scrypt password hashes (stdlib) and short-lived HS256 JWTs. The token goes in `Authorization: Bearer <jwt>`.
JWT_SECRET must be set in the environment (or .env): tokens are only as private as that secret."""
import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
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


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.username == username))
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
    if user is None:  # account deleted after the token was issued
        raise unauthorized
    return user
