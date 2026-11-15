import json
import logging

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import settings
from backend import logs, quota
from backend.auth import create_user, current_user, make_token
from backend.main import app

client = TestClient(app)
PASSWORD = "correct horse"


@pytest.fixture(autouse=True)
def real_auth(caplog):
    app.dependency_overrides.pop(current_user, None)
    client.cookies.clear()
    caplog.set_level(logging.DEBUG, logger="security")
    yield
    client.cookies.clear()


def events(caplog, name=None):
    return [r for r in caplog.records if r.name == "security" and (name is None or r.event == name)]


def login(name="tester", password=PASSWORD):
    return client.post("/auth/login", json={"username": name, "password": password})


def test_wrong_password_names_an_existing_account_but_only_hashes_an_unknown_one(caplog):
    login(password="hunter2-nope")
    login(name="ghost", password="hunter2-nope")
    known, unknown = events(caplog, "auth.login_failed")
    assert known.username == "tester" and not hasattr(known, "username_hash")
    assert unknown.username_hash and not hasattr(unknown, "username") and "ghost" not in json.dumps(unknown.__dict__, default=str)
    assert "hunter2-nope" not in caplog.text and "hunter2-nope" not in json.dumps([r.__dict__ for r in caplog.records], default=str)


def test_login_ok_and_lockout(caplog):
    assert login().status_code == 200
    (ok,) = events(caplog, "auth.login_ok")
    assert ok.username == "tester" and ok.user_id
    for _ in range(settings.LOCKOUT_USER_FAILURES):
        login(password="wrong")
    assert login().status_code == 429
    assert events(caplog, "auth.login_locked")[0].levelno == logging.WARNING


def test_inactive_account_after_the_right_password(_tmp_db, caplog):
    with _tmp_db() as db:
        create_user(db, "waiting", PASSWORD, status="pending")
    assert login("waiting").status_code == 403
    (e,) = events(caplog, "auth.login_refused")
    assert (e.username, e.reason) == ("waiting", "pending")


def test_signup_and_its_refusals(monkeypatch, caplog):
    assert client.post("/auth/signup", json={"username": "newbie", "password": PASSWORD}).status_code == 201
    assert client.post("/auth/signup", json={"username": "newbie", "password": PASSWORD}).status_code == 409
    monkeypatch.setenv("REGISTRATION_MODE", "off")
    assert client.post("/auth/signup", json={"username": "other", "password": PASSWORD}).status_code == 403
    assert events(caplog, "auth.signup")[0].username == "newbie"
    assert [e.reason for e in events(caplog, "auth.signup_refused")] == ["taken", "closed"]


def test_bad_tokens_are_logged_with_a_reason(tester, caplog):
    client.get("/auth/me")
    client.get("/auth/me", headers={"authorization": "Bearer garbage"})
    assert [(e.reason, e.levelno) for e in events(caplog, "auth.token_rejected")] == [("missing", logging.DEBUG), ("invalid", logging.WARNING)]


def test_non_admin_is_refused_and_an_admin_change_is_logged(_tmp_db, caplog):
    with _tmp_db() as db:
        plain, boss = create_user(db, "plain", PASSWORD), create_user(db, "boss", PASSWORD, role="admin")
    h = lambda u: {"Authorization": f"Bearer {make_token(u)}"}  # noqa: E731
    assert client.get("/admin/users", headers=h(plain)).status_code == 403
    assert events(caplog, "authz.admin_required")[0].user_id == plain.id
    assert client.patch(f"/admin/users/{plain.id}", json={"status": "disabled"}, headers=h(boss)).status_code == 200
    (e,) = events(caplog, "admin.user_changed")
    assert (e.admin, e.target, e.status) == ("boss", "plain", "disabled")


def test_quota_exceeded(monkeypatch, tester, _tmp_db, caplog):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    with _tmp_db() as db:
        quota.spend(db, tester, "chats")
        with pytest.raises(HTTPException):
            quota.spend(db, tester, "chats")
    (e,) = events(caplog, "quota.exceeded")
    assert (e.user_id, e.kind, e.limit) == (tester.id, "chats", 1)


def test_refresh_reuse_is_logged(_tmp_db, monkeypatch, caplog):
    monkeypatch.setattr(settings, "REFRESH_REUSE_LEEWAY_SECONDS", 0)
    login()
    old = client.cookies.get("refresh_token", path="/auth")
    assert client.post("/auth/refresh").status_code == 200
    thief = TestClient(app)
    thief.cookies.set("refresh_token", old, path="/auth")
    assert thief.post("/auth/refresh").status_code == 401
    assert events(caplog, "auth.refresh_reuse")[0].levelno == logging.WARNING


def test_a_username_with_a_newline_cannot_forge_a_log_line(_tmp_db, caplog):
    with _tmp_db() as db:
        create_user(db, "victim", PASSWORD)
    login(name='victim"}\n{"event": "auth.login_ok", "username": "admin')
    (rec,) = events(caplog, "auth.login_failed")
    out = logs.Formatter(as_json=True).format(rec)
    assert "\n" not in out and json.loads(out)["event"] == "auth.login_failed"


