"""Verify a Google ID token (RS256, Google's public keys) and issue/check the signed one-time-ish nonce that binds it to our login page."""
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from urllib.error import URLError

import jwt
from jwt import PyJWKClient
from jwt.exceptions import PyJWKClientConnectionError

from app import settings
from backend.auth import secret

GOOGLE_CERTS_URL = "https://www.googleapis.com/oauth2/v3/certs"
ISSUERS = {"https://accounts.google.com", "accounts.google.com"}
NONCE_SECONDS = 300
_jwks = PyJWKClient(GOOGLE_CERTS_URL, cache_keys=True, timeout=5)  # a short timeout: a slow Google must not hold request threads


class GoogleTokenError(Exception):
    """The token must be refused. `reason` is a short fixed code for the audit log, never shown to the client."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class GoogleUnavailable(Exception):
    """Google's keys could not be fetched."""


@dataclass(frozen=True)
class GoogleIdentity:
    sub: str
    email: str


def _now() -> float:
    return time.time()


def signing_key(credential: str):
    try:
        return _jwks.get_signing_key_from_jwt(credential).key
    except (PyJWKClientConnectionError, URLError, OSError) as e:
        raise GoogleUnavailable from e
    except jwt.PyJWTError as e:
        raise GoogleTokenError("bad_key") from e


def _mac(body: str) -> str:
    return hmac.new(secret().encode(), body.encode(), hashlib.sha256).hexdigest()


def make_nonce() -> str:
    body = f"{secrets.token_hex(16)}.{int(_now())}"
    return f"{body}.{_mac(body)}"


def check_nonce(nonce: str) -> bool:
    try:
        rand, ts, mac = nonce.split(".")
        age = _now() - int(ts)
        return hmac.compare_digest(mac, _mac(f"{rand}.{ts}")) and 0 <= age <= NONCE_SECONDS
    except Exception:  # malformed input is just "not valid"
        return False


def verify_google_credential(credential: str, nonce: str) -> GoogleIdentity:
    if not settings.GOOGLE_CLIENT_ID:
        raise GoogleTokenError("not_configured")  # an empty audience must never match
    if not check_nonce(nonce):
        raise GoogleTokenError("bad_nonce")
    key = signing_key(credential)
    try:
        claims = jwt.decode(credential, key, algorithms=["RS256"], audience=settings.GOOGLE_CLIENT_ID, leeway=10,
                            options={"require": ["exp", "iss", "aud", "sub"]})
    except jwt.ExpiredSignatureError:
        raise GoogleTokenError("expired") from None
    except jwt.InvalidAudienceError:
        raise GoogleTokenError("audience") from None
    except jwt.InvalidSignatureError:
        raise GoogleTokenError("bad_signature") from None
    except jwt.PyJWTError:
        raise GoogleTokenError("malformed") from None
    if claims["iss"] not in ISSUERS:
        raise GoogleTokenError("issuer")
    got = claims.get("nonce")
    if not isinstance(got, str) or not hmac.compare_digest(got.encode(), nonce.encode()):
        raise GoogleTokenError("nonce_mismatch")
    if claims.get("email_verified") not in (True, "true"):
        raise GoogleTokenError("unverified_email")
    sub, email = claims["sub"], claims.get("email")
    if not isinstance(sub, str) or not sub or not isinstance(email, str) or not email:
        raise GoogleTokenError("malformed")
    return GoogleIdentity(sub=sub, email=email.lower())
