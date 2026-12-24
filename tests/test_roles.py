import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.auth import create_user, current_user, hash_password, make_token
from backend.main import app
from backend.models import User
from backend.routes.admin import change_user

client = TestClient(app)


@pytest.fixture
def real_auth():
    """Use the real token check instead of the 'tester' override (as tests/test_auth.py does)."""
    app.dependency_overrides.pop(current_user, None)


def bearer(user):
    return {"Authorization": f"Bearer {make_token(user)}"}


def make(db, name, role="user", status="active"):
    return create_user(db, name, "correct horse", role=role, status=status)


@pytest.mark.parametrize("env,expected", [({}, "open"), ({"SIGNUP_CLOSED": "true"}, "off"), ({"REGISTRATION_MODE": "approval"}, "approval"),
                                          ({"REGISTRATION_MODE": "open", "SIGNUP_CLOSED": "true"}, "open"), ({"REGISTRATION_MODE": "typo"}, "off")])
def test_registration_mode_and_the_old_switch(monkeypatch, env, expected):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert client.get("/auth/options").json()["mode"] == expected


def test_mode_off_refuses_signup(monkeypatch):
    monkeypatch.setenv("REGISTRATION_MODE", "off")
    assert client.post("/auth/signup", json={"username": "newbie", "password": "correct horse"}).status_code == 403


def test_approval_mode_creates_a_pending_account_that_cannot_log_in(real_auth, _tmp_db, monkeypatch):
    monkeypatch.setenv("REGISTRATION_MODE", "approval")
    r = client.post("/auth/signup", json={"username": "newbie", "password": "correct horse"})
    assert r.status_code == 202 and "access_token" not in r.json()  # no token
    r = client.post("/auth/login", json={"username": "newbie", "password": "correct horse"})
    assert r.status_code == 403 and "approval" in r.json()["detail"]
    assert client.post("/auth/login", json={"username": "newbie", "password": "wrong password"}).status_code == 401  # no hint without the password
    with _tmp_db() as db:
        user = db.scalar(select(User).where(User.username == "newbie"))
        assert client.get("/auth/me", headers=bearer(user)).status_code == 401  # a token minted anyway does not work either
        change_user(db, user, status="active")
    assert client.post("/auth/login", json={"username": "newbie", "password": "correct horse"}).status_code == 200


def test_disabling_an_account_stops_its_token_at_once(real_auth, _tmp_db):
    with _tmp_db() as db:
        user = make(db, "alice")
        headers = bearer(user)
        assert client.get("/auth/me", headers=headers).status_code == 200
        change_user(db, user, status="disabled")
    assert client.get("/auth/me", headers=headers).status_code == 401


def test_only_admins_reach_admin_routes_and_the_last_admin_is_protected(real_auth, _tmp_db):
    with _tmp_db() as db:
        plain, boss = make(db, "plain"), make(db, "boss", role="admin")
        assert client.get("/admin/users", headers=bearer(plain)).status_code == 403
        assert [u["username"] for u in client.get("/admin/users", headers=bearer(boss)).json()] == ["tester", "plain", "boss"]
        h = bearer(boss)
        assert client.patch(f"/admin/users/{boss.id}", json={"role": "user"}, headers=h).status_code == 409  # the last admin
        assert client.patch(f"/admin/users/{boss.id}", json={"status": "disabled"}, headers=h).status_code == 409
        assert client.patch(f"/admin/users/{plain.id}", json={"role": "admin"}, headers=h).status_code == 200
        assert client.patch(f"/admin/users/{boss.id}", json={"role": "user"}, headers=h).status_code == 200  # now there is another
        assert client.patch("/admin/users/999", json={"status": "active"}, headers=bearer(plain)).status_code == 404


def test_a_demotion_that_would_leave_no_admin_is_rolled_back(_tmp_db):
    """Two admins demoting each other: the second change is checked after the first one is written, so it is refused and undone."""
    with _tmp_db() as first, _tmp_db() as second:
        a, b = make(first, "alice", role="admin"), make(first, "bob", role="admin")
        stale_b = second.get(User, b.id)  # the second request loaded its row before the first one wrote
        change_user(first, a, role="user")
        with pytest.raises(ValueError, match="last active admin"):
            change_user(second, stale_b, status="disabled")
        second.expire_all()
        assert (stale_b.role, stale_b.status) == ("admin", "active")


def test_approval_mode_refuses_signups_when_too_many_are_pending(real_auth, _tmp_db, monkeypatch):
    from app import settings

    monkeypatch.setenv("REGISTRATION_MODE", "approval")
    monkeypatch.setattr(settings, "MAX_PENDING", 1)
    assert client.post("/auth/signup", json={"username": "first", "password": "correct horse"}).status_code == 202
    r = client.post("/auth/signup", json={"username": "second", "password": "correct horse"})
    assert r.status_code == 503 and "waiting for approval" in r.json()["detail"]
    with _tmp_db() as db:  # approving frees a slot
        change_user(db, db.scalar(select(User).where(User.username == "first")), status="active")
    assert client.post("/auth/signup", json={"username": "second", "password": "correct horse"}).status_code == 202


def test_open_signup_stops_at_max_users(real_auth, _tmp_db, monkeypatch):
    from app import settings

    monkeypatch.setenv("REGISTRATION_MODE", "open")
    monkeypatch.setattr(settings, "MAX_USERS", 3)  # the suite's autouse "tester" is already one of them
    for name in ("first", "second"):
        assert client.post("/auth/signup", json={"username": name, "password": "correct horse"}).status_code == 201
    assert client.get("/auth/options").json()["signup"] is False
    r = client.post("/auth/signup", json={"username": "third", "password": "correct horse"})
    assert r.status_code == 403 and "full" in r.json()["detail"]


def test_admins_are_not_limited_by_quotas(_tmp_db, monkeypatch):
    from app import settings
    from backend import quota

    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    with _tmp_db() as db:
        boss = make(db, "boss", role="admin")
        for _ in range(3):
            quota.spend(db, boss, "chats")


def test_existing_accounts_stay_active_after_the_migration(tmp_path, monkeypatch):
    """Upgrade a 0005 database that already holds a user: the new columns default to an active, ordinary user."""
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    from alembic import command
    from app import settings

    monkeypatch.setattr(settings, "DB_URL", f"sqlite:///{tmp_path / 'm.db'}")
    cfg = Config(str(settings.ROOT / "alembic.ini"))
    command.upgrade(cfg, "0005")
    engine = create_engine(settings.DB_URL)
    with engine.begin() as c:
        c.execute(text("INSERT INTO users (username, password_hash, created_at) VALUES ('old', :h, '2026-01-01')"), {"h": hash_password("x" * 8)})
    command.upgrade(cfg, "head")
    with engine.connect() as c:
        assert c.execute(text("SELECT role, status FROM users WHERE username='old'")).one() == ("user", "active")
    engine.dispose()
