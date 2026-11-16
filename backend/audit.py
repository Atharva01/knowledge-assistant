"""Security events: what an investigation of an incident needs (OWASP logging guidance): authentication successes and failures,
lockouts, refused or reused sessions, authorization failures, admin changes, quota refusals.

Each is one line on the "security" logger with an `event` name and fields (the request id and time come from backend/logs.py).
Never a password, token or message text. A username is logged only when that account exists; for an unknown name only a short hash,
because people sometimes type their password into the username box, and the hash still shows repeated tries on one name. Values are
cut to 64 characters, and the JSON formatter escapes control characters, so a hostile name cannot forge a second log line."""
import hashlib
import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import User

log = logging.getLogger("security")
MAX = 64


def event(name: str, level: int = logging.INFO, **fields) -> None:
    log.log(level, name, extra={"event": name, **{k: v[:MAX] if isinstance(v, str) else v for k, v in fields.items()}})


def who(db: Session, username: str) -> dict:
    """The fields that identify a login attempt: the username if the account exists, else a hash of what was typed."""
    cleaned = username.strip().lower()
    if db.scalar(select(User.id).where(User.username == cleaned)) is not None:
        return {"username": cleaned}
    return {"username_hash": hashlib.sha256(cleaned.encode()).hexdigest()[:10]}
