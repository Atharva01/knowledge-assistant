from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import settings
from backend.auth import current_user, hash_password
from backend.main import app
from backend.models import LoginAttempt, RefreshToken, User

client = TestClient(app)
PASSWORD = "correct horse"


@pytest.fixture(autouse=True)
def real_auth():
    app.dependency_overrides.pop(current_user, None)  # the real token check, not the 'tester' override
    client.cookies.clear()
    yield
    client.cookies.clear()


def login(name="tester", password=PASSWORD):
    return client.post("/auth/login", json={"username": name, "password": password})


def test_login_sets_a_locked_down_cookie_and_a_short_token():
    r = login()
    cookie = r.headers["set-cookie"].lower()
    assert "refresh_token=" in cookie and "httponly" in cookie and "samesite=strict" in cookie and "path=/auth" in cookie
    assert "secure" not in cookie  # plain http (tests, local runs)
    assert r.json()["expires_in"] == settings.ACCESS_TOKEN_MINUTES * 60
    assert "refresh_token" not in r.json()  # never in the body: scripts cannot read it


def test_cookie_is_secure_over_https_or_when_forced(monkeypatch):
    https = TestClient(app, base_url="https://testserver")
    assert "secure" in https.post("/auth/login", json={"username": "tester", "password": PASSWORD}).headers["set-cookie"].lower()
    monkeypatch.setenv("COOKIE_SECURE", "true")
    assert "secure" in login().headers["set-cookie"].lower()


def test_refresh_rotates_and_the_new_token_works():
    login()
    first = client.cookies.get("refresh_token", path="/auth")
    r = client.post("/auth/refresh")
    assert r.status_code == 200
    second = client.cookies.get("refresh_token", path="/auth")
    assert second and second != first
    assert client.get("/auth/me", headers={"authorization": f"Bearer {r.json()['access_token']}"}).status_code == 200


def test_reusing_an_old_refresh_token_revokes_the_whole_family(_tmp_db):
    login()
    old = client.cookies.get("refresh_token", path="/auth")
    assert client.post("/auth/refresh").status_code == 200  # the legitimate use; the client now holds the newer token
    with _tmp_db() as db:  # that use is no longer recent enough to be a second tab
        for row in db.scalars(select(RefreshToken).where(RefreshToken.used_at.is_not(None))):
            row.used_at = datetime.now(UTC) - timedelta(seconds=settings.REFRESH_REUSE_LEEWAY_SECONDS + 5)
        db.commit()
    thief = TestClient(app)  # another browser with a copy of the old token
    thief.cookies.set("refresh_token", old, path="/auth")
    assert thief.post("/auth/refresh").status_code == 401
    assert client.post("/auth/refresh").status_code == 401  # the newer token of the family is dead too


def test_two_tabs_refreshing_at_once_do_not_log_the_user_out():
    login()
    old = client.cookies.get("refresh_token", path="/auth")
    assert client.post("/auth/refresh").status_code == 200  # tab one
    newest = client.cookies.get("refresh_token", path="/auth")
    tab_two = TestClient(app)  # tab two still sent the cookie it had before tab one rotated it
    tab_two.cookies.set("refresh_token", old, path="/auth")
    assert tab_two.post("/auth/refresh").status_code == 401  # refused, but only that request
    client.cookies.set("refresh_token", newest, path="/auth")
    assert client.post("/auth/refresh").status_code == 200  # the family is still valid


def test_missing_expired_and_unknown_tokens_are_refused(_tmp_db):
    assert client.post("/auth/refresh").status_code == 401
    client.cookies.set("refresh_token", "not-a-token", path="/auth")
    assert client.post("/auth/refresh").status_code == 401
    login()
    with _tmp_db() as db:
        for row in db.scalars(select(RefreshToken)):
            row.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        db.commit()
    assert client.post("/auth/refresh").status_code == 401


def test_a_failed_refresh_clears_the_cookie():
    client.cookies.set("refresh_token", "not-a-token", path="/auth")
    r = client.post("/auth/refresh")
    assert r.status_code == 401 and r.json() == {"detail": "please log in again"}
    cookie = r.headers["set-cookie"].lower()
    assert "refresh_token=" in cookie and "max-age=0" in cookie and "path=/auth" in cookie


def test_logout_revokes_the_token():
    login()
    assert client.post("/auth/logout").status_code == 204
    assert client.post("/auth/refresh").status_code == 401


def test_a_disabled_user_cannot_refresh(_tmp_db):
    login()
    with _tmp_db() as db:
        db.scalar(select(User).where(User.username == "tester")).status = "disabled"
        db.commit()
    assert client.post("/auth/refresh").status_code == 401


def test_refresh_accepts_post_only():
    assert client.get("/auth/refresh").status_code == 405


def test_lockout_per_user_survives_a_new_session_and_clears_on_success(_tmp_db):
    for _ in range(settings.LOCKOUT_USER_FAILURES):
        assert login(password="wrong password").status_code == 401
    assert login().status_code == 429  # locked even for the right password
    with _tmp_db() as db:  # a restart: nothing in memory, the state is in the database
        assert db.scalars(select(LoginAttempt)).all()
    with _tmp_db() as db:
        for row in db.scalars(select(LoginAttempt).where(LoginAttempt.key.like("user:%"))):
            row.failed_at = datetime.now(UTC) - timedelta(minutes=settings.LOCKOUT_MINUTES + 1)  # the window passes
        db.commit()
    assert login().status_code == 200
    with _tmp_db() as db:
        assert not db.scalars(select(LoginAttempt).where(LoginAttempt.key.like("user:%"))).all()  # success clears the user's key


def test_failures_from_one_address_do_not_lock_the_user_out_for_another():
    for _ in range(settings.LOCKOUT_USER_FAILURES):
        assert login(password="wrong password").status_code == 401
    assert login().status_code == 429  # the attacker's address is locked out
    owner = TestClient(app, client=("203.0.113.7", 50000))  # the real owner, elsewhere
    assert owner.post("/auth/login", json={"username": "tester", "password": PASSWORD}).status_code == 200


def test_lockout_per_address(_tmp_db):
    with _tmp_db() as db:
        db.add_all(User(username=f"user{i:02d}", password_hash=hash_password(PASSWORD)) for i in range(settings.LOCKOUT_IP_FAILURES))
        db.commit()
    for i in range(settings.LOCKOUT_IP_FAILURES):  # many different usernames from one address
        assert login(f"user{i:02d}", "wrong password").status_code == 401
    assert login("tester").status_code == 429
