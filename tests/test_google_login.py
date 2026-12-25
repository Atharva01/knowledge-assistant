import base64
import hashlib
import hmac
import json
import logging
import re
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app import settings
from backend import google
from backend.auth import create_user, current_user
from backend.main import app
from backend.models import User

client = TestClient(app)
CLIENT_ID = "test-client.apps.googleusercontent.com"
USERNAME = re.compile(r"^[a-z0-9_.-]{3,32}$")
KEY = rsa.generate_private_key(65537, 2048)
ATTACKER = rsa.generate_private_key(65537, 2048)
FAILED = "Google sign-in failed"


def make_credential(private_key, n, /, **override):
    now = int(time.time())
    claims = {"iss": "https://accounts.google.com", "aud": CLIENT_ID, "sub": "sub-1", "email": "Jane@Example.com", "email_verified": True,
              "iat": now, "exp": now + 3600, "nonce": n}
    claims.update(override)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, private_key, algorithm="RS256")


@pytest.fixture
def google_on(monkeypatch, caplog):
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", CLIENT_ID)
    monkeypatch.setattr(google, "signing_key", lambda credential: KEY.public_key())
    monkeypatch.setenv("REGISTRATION_MODE", "open")
    app.dependency_overrides.pop(current_user, None)
    client.cookies.clear()
    caplog.set_level(logging.DEBUG, logger="security")
    yield
    client.cookies.clear()


def nonce():
    return client.get("/auth/google/nonce").json()["nonce"]


def post(credential, n):
    return client.post("/auth/google", json={"credential": credential, "nonce": n})


def login_google(key=None, **override):
    n = nonce()
    return post(make_credential(key or KEY, n, **override), n)


def users(db, **where):
    return db.scalars(select(User).filter_by(**where)).all()


def events(caplog, name=None):
    return [r for r in caplog.records if r.name == "security" and (name is None or r.event == name)]


def test_happy_path_creates_a_google_user(google_on, _tmp_db):
    r = login_google()
    assert r.status_code == 200 and r.json()["access_token"]
    assert "refresh_token" in r.headers["set-cookie"]
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {r.json()['access_token']}"}).status_code == 200
    with _tmp_db() as db:
        (u,) = users(db, google_sub="sub-1")
        assert (u.email, u.role, u.password_hash, u.status) == ("jane@example.com", "user", None, "active")
        assert USERNAME.match(u.username) and re.match(r"^jane-[0-9a-f]{4}$", u.username)


def test_same_sub_twice_is_one_user_and_the_email_updates(google_on, _tmp_db):
    assert login_google().status_code == 200
    assert login_google(email="new@example.com").status_code == 200
    with _tmp_db() as db:
        (u,) = users(db, google_sub="sub-1")
        assert u.email == "new@example.com"
        assert db.scalar(select(func.count()).select_from(User).where(User.google_sub.is_not(None))) == 1


def _hs256_confusion(nonce_):
    pem = KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=")  # noqa: E731
    now = int(time.time())
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"iss": "https://accounts.google.com", "aud": CLIENT_ID, "sub": "sub-1", "email": "a@b.co", "email_verified": True,
                           "exp": now + 3600, "nonce": nonce_}).encode())
    sig = b64(hmac.new(pem, head + b"." + body, hashlib.sha256).digest())
    return (head + b"." + body + b"." + sig).decode()


BAD = {
    "wrong_aud": lambda n: make_credential(KEY, n, aud="other.apps.googleusercontent.com"),
    "wrong_iss": lambda n: make_credential(KEY, n, iss="https://evil.example.com"),
    "expired": lambda n: make_credential(KEY, n, exp=int(time.time()) - 3600, iat=int(time.time()) - 7200),
    "unverified_email": lambda n: make_credential(KEY, n, email_verified=False),
    "email_verified_missing": lambda n: make_credential(KEY, n, email_verified=None),
    "nonce_claim_missing": lambda n: make_credential(KEY, n, nonce=None),
    "nonce_claim_different": lambda n: make_credential(KEY, n, nonce="not-the-nonce"),
    "attacker_key": lambda n: make_credential(ATTACKER, n),
    "alg_none": lambda n: jwt.encode({"iss": "https://accounts.google.com", "aud": CLIENT_ID, "sub": "s", "email": "a@b.co",
                                      "email_verified": True, "exp": int(time.time()) + 3600, "nonce": n}, None, algorithm="none"),
    "hs256_key_confusion": _hs256_confusion,
    "garbage": lambda n: "not.a.jwt",
    "missing_sub": lambda n: make_credential(KEY, n, sub=None),
}


@pytest.mark.parametrize("kind", BAD)
def test_bad_tokens_get_the_same_401(google_on, _tmp_db, kind):
    n = nonce()
    r = post(BAD[kind](n), n)
    assert r.status_code == 401 and r.json() == {"detail": FAILED}
    with _tmp_db() as db:
        assert users(db, google_sub="sub-1") == [] and db.scalar(select(func.count()).select_from(User)) == 1  # only "tester"


def test_a_tampered_nonce_is_refused(google_on):
    n = nonce()
    bad = n[:-1] + ("0" if n[-1] != "0" else "1")
    r = post(make_credential(KEY, bad), bad)
    assert r.status_code == 401 and r.json() == {"detail": FAILED}


def test_an_old_nonce_is_refused(google_on, monkeypatch):
    n = nonce()
    later = time.time() + google.NONCE_SECONDS + 10
    monkeypatch.setattr(google, "_now", lambda: later)
    r = post(make_credential(KEY, n), n)
    assert r.status_code == 401 and r.json() == {"detail": FAILED}


def test_a_nonce_under_another_jwt_secret_is_refused(google_on, monkeypatch):
    n = nonce()
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    r = post(make_credential(KEY, n), n)
    assert r.status_code == 401 and r.json() == {"detail": FAILED}


def test_unreachable_google_keys_give_503_and_no_user(google_on, _tmp_db, monkeypatch):
    def down(credential):
        raise google.GoogleUnavailable()

    monkeypatch.setattr(google, "signing_key", down)
    assert login_google().status_code == 503
    with _tmp_db() as db:
        assert users(db, google_sub="sub-1") == []


def test_google_off_has_no_routes_and_an_empty_audience_never_works(monkeypatch, _tmp_db):
    monkeypatch.setattr(settings, "GOOGLE_CLIENT_ID", "")
    monkeypatch.setattr(google, "signing_key", lambda credential: KEY.public_key())
    assert client.get("/auth/google/nonce").status_code == 404
    assert post(make_credential(KEY, "x", aud=""), "x").status_code == 404
    assert client.get("/auth/options").json()["google_client_id"] is None


def test_approval_mode_makes_a_pending_user(google_on, _tmp_db, monkeypatch):
    monkeypatch.setenv("REGISTRATION_MODE", "approval")
    r = login_google()
    assert r.status_code == 202 and "access_token" not in r.json()
    assert login_google().status_code == 202  # still pending
    with _tmp_db() as db:
        (u,) = users(db, google_sub="sub-1")
        assert u.status == "pending"


def test_a_disabled_google_user_is_refused(google_on, _tmp_db):
    assert login_google().status_code == 200
    with _tmp_db() as db:
        (u,) = users(db, google_sub="sub-1")
        u.status = "disabled"
        db.commit()
    r = login_google()
    assert r.status_code == 403 and "your account is disabled" in r.json()["detail"]


def test_mode_off_refuses_new_google_users_but_not_existing_ones(google_on, monkeypatch):
    assert login_google(sub="old").status_code == 200
    monkeypatch.setenv("REGISTRATION_MODE", "off")
    r = login_google(sub="new")
    assert r.status_code == 403 and "sign-up is closed" in r.json()["detail"]
    assert login_google(sub="old").status_code == 200


def test_the_user_cap_refuses_new_google_users_only(google_on, _tmp_db, monkeypatch):
    with _tmp_db() as db:
        count = db.scalar(select(func.count()).select_from(User).where(User.role != "admin"))
    monkeypatch.setattr(settings, "MAX_USERS", count + 1)
    assert login_google(sub="first", email="first@example.com").status_code == 200
    r = login_google(sub="second", email="second@example.com")
    assert r.status_code == 403 and "sign-up is full" in r.json()["detail"]
    assert login_google(sub="first", email="first@example.com").status_code == 200


def test_password_side_with_google_on(google_on, _tmp_db):
    assert login_google().status_code == 200
    with _tmp_db() as db:
        (g,) = users(db, google_sub="sub-1")
        create_user(db, "boss", "correct horse", role="admin")
        name = g.username
    for pw in ("", "correct horse", "anything at all"):
        assert client.post("/auth/login", json={"username": name, "password": pw}).status_code in (401, 422)
    assert client.post("/auth/login", json={"username": name, "password": "correct horse"}).status_code == 401
    assert client.post("/auth/login", json={"username": "tester", "password": "correct horse"}).status_code == 200
    assert client.post("/auth/login", json={"username": "boss", "password": "correct horse"}).status_code == 200
    r = client.post("/auth/signup", json={"username": "newbie", "password": "correct horse"})
    assert r.status_code == 403 and "use Google sign-in" in r.json()["detail"]
    assert client.get("/auth/options").json() == {"signup": False, "mode": "open", "google_client_id": CLIENT_ID}


def test_success_and_refusal_are_audited_without_the_credential(google_on, caplog):
    n = nonce()
    good = make_credential(KEY, n)
    assert post(good, n).status_code == 200
    assert events(caplog, "auth.google_login_ok")
    n = nonce()
    bad = make_credential(ATTACKER, n)
    assert post(bad, n).status_code == 401
    (e,) = events(caplog, "auth.google_refused")
    assert isinstance(e.reason, str) and e.reason
    assert good not in caplog.text and bad not in caplog.text


@pytest.mark.parametrize("email", ["Jane.Doe+news@Example.com", "x" * 40 + "@example.com", "a@x.io", "weird!#$%@example.com"])
def test_username_derivation_always_matches_the_rule(google_on, _tmp_db, email):
    assert login_google(email=email).status_code == 200
    with _tmp_db() as db:
        (u,) = users(db, google_sub="sub-1")
        assert USERNAME.match(u.username), u.username


def test_google_routes_use_the_strict_auth_rate_limit():
    from backend.ratelimit import ROUTES

    assert ("POST", "/auth/google") in ROUTES["auth"] and ("GET", "/auth/google/nonce") in ROUTES["auth"]
