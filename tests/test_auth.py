import jwt
import pytest
from fastapi.testclient import TestClient

from backend.auth import check_password, current_user, hash_password, make_token
from backend.main import app
from backend.models import Message, Thread, User

client = TestClient(app)


@pytest.fixture
def logged_out():
    """Undo the autouse 'tester' login so the real token check runs."""
    app.dependency_overrides.pop(current_user, None)


def login(username="tester", password="correct horse"):
    return client.post("/auth/login", json={"username": username, "password": password})


def bearer(token):
    return {"authorization": f"Bearer {token}"}


def test_password_hash_round_trip():
    stored = hash_password("s3cret-pass")
    assert check_password("s3cret-pass", stored) and not check_password("S3cret-pass", stored)
    assert hash_password("s3cret-pass") != stored  # random salt


def test_login_gives_a_token_that_opens_the_api(logged_out):
    res = login()
    assert res.status_code == 200 and res.json()["username"] == "tester"
    assert client.get("/auth/me", headers=bearer(res.json()["access_token"])).json()["username"] == "tester"


def test_wrong_password_and_unknown_user_look_the_same(logged_out):
    a, b = login(password="nope"), login(username="ghost", password="nope")
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


@pytest.mark.parametrize("path", ["/threads", "/documents", "/auth/me"])
def test_api_needs_a_token(logged_out, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers=bearer("garbage")).status_code == 401


def test_chat_and_ask_need_a_token(logged_out):
    assert client.post("/chat", json={}).status_code == 401  # auth runs before the body is even validated
    assert client.post("/ask", json={"question": "hi"}).status_code == 401


def test_expired_and_forged_tokens_are_rejected(logged_out, tester, monkeypatch):
    expired = jwt.encode({"sub": str(tester.id), "exp": 1}, "t" * 40, algorithm="HS256")
    forged = jwt.encode({"sub": str(tester.id), "exp": 9999999999}, "x" * 40, algorithm="HS256")
    assert client.get("/auth/me", headers=bearer(expired)).status_code == 401
    assert client.get("/auth/me", headers=bearer(forged)).status_code == 401
    assert client.get("/auth/me", headers=bearer(make_token(tester))).status_code == 200


def test_token_of_a_deleted_user_is_rejected(logged_out, tester, _tmp_db):
    token = make_token(tester)
    with _tmp_db() as db:
        db.delete(db.get(User, tester.id))
        db.commit()
    assert client.get("/auth/me", headers=bearer(token)).status_code == 401


def test_missing_secret_is_an_error(monkeypatch):
    from backend.auth import secret
    monkeypatch.setenv("JWT_SECRET", "short")
    with pytest.raises(RuntimeError):
        secret()


def test_conversations_are_private_to_their_owner(_tmp_db, tester):
    with _tmp_db() as db:
        other = User(username="other", password_hash="x$y")
        db.add(other)
        db.flush()
        db.add_all([Thread(id="mine", user_id=tester.id, title="mine"), Thread(id="theirs", user_id=other.id, title="theirs"),
                    Thread(id="orphan", user_id=None, title="orphan"),
                    Message(thread_id="mine", role="user", content="hello"), Message(thread_id="theirs", role="user", content="secret")])
        db.commit()
    assert [t["id"] for t in client.get("/threads").json()] == ["mine"]
    seen = client.get("/threads/mine/messages").json()
    assert [(m["role"], m["content"]) for m in seen] == [("user", "hello")]
    assert client.get("/threads/theirs/messages").json() == []
    assert client.get("/threads/orphan/messages").json() == []


# ---------- sign-up ----------
def signup(username="newbie", password="long enough pw"):
    return client.post("/auth/signup", json={"username": username, "password": password})


@pytest.fixture
def signup_page(logged_out):
    """Logged out, sign-up open (the default)."""


def test_signup_can_be_switched_off(logged_out, monkeypatch):
    assert client.get("/auth/options").json() == {"signup": True, "mode": "open", "google_client_id": None}
    monkeypatch.setenv("SIGNUP_CLOSED", "true")
    assert client.get("/auth/options").json() == {"signup": False, "mode": "off", "google_client_id": None}
    assert signup().status_code == 403


def test_signup_creates_an_account_and_logs_in(signup_page):
    res = signup(username="  NewBie ")  # case and spaces do not matter
    assert res.status_code == 201 and res.json()["username"] == "newbie"
    assert client.get("/auth/me", headers=bearer(res.json()["access_token"])).json()["username"] == "newbie"
    assert login("NEWBIE", "long enough pw").status_code == 200  # and the account works for ordinary login


def test_signup_rejects_taken_name_and_weak_input(signup_page):
    assert signup().status_code == 201
    assert signup(username="NEWBIE").status_code == 409  # username is the only identity: same name in another case is taken
    assert signup(username="a").status_code == 400 and signup(username="has space").status_code == 400
    assert signup(username="fine-name", password="short").status_code == 400
    assert signup(username="fine-name", password="x" * 300).status_code == 400


def test_new_accounts_start_empty_and_never_inherit_conversations(signup_page, _tmp_db, tester):
    with _tmp_db() as db:
        db.add_all([Thread(id="unowned", user_id=None, title="unowned"), Thread(id="testers", user_id=tester.id, title="testers")])
        db.commit()
    first = signup(username="first").json()["access_token"]
    second = signup(username="second").json()["access_token"]
    assert client.get("/threads", headers=bearer(first)).json() == []  # not even the first account gets the unowned one
    assert client.get("/threads", headers=bearer(second)).json() == []
    assert client.get("/threads/unowned/messages", headers=bearer(first)).json() == []


def test_attempts_are_throttled(signup_page):
    from app import settings
    codes = [signup(username="x" * 2).status_code for _ in range(settings.AUTH_ATTEMPTS + 1)]  # invalid name: cheap, still counts
    assert codes[:-1] == [400] * settings.AUTH_ATTEMPTS and codes[-1] == 429
    assert login().status_code == 200  # login has its own bucket
