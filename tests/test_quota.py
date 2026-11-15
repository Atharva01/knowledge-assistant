from datetime import date, timedelta

import pytest
from conftest import settle
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import inference, ingest, settings
from backend import quota
from backend.main import app
from backend.models import Usage, User
from backend.routes import documents

client = TestClient(app)


def fake_pdf():
    return {"file": ("a.pdf", b"%PDF-fake", "application/pdf")}


def test_upload_limit_is_enforced_with_retry_after(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 2)
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 1)
    assert [client.post("/documents", files=fake_pdf()).status_code for _ in range(3)] == [202, 202, 429]
    r = client.post("/documents", files=fake_pdf())
    assert r.status_code == 429 and 0 < int(r.headers["Retry-After"]) <= 86401
    settle(client)


def test_a_rejected_upload_does_not_use_a_slot(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 1)
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 1)
    assert client.post("/documents", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}).status_code == 415
    assert client.get("/auth/me").json()["quota"]["uploads"] == 1
    assert client.post("/documents", files=fake_pdf()).status_code == 202
    settle(client)


def test_ask_spends_the_same_daily_chat_count(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    monkeypatch.setattr(inference, "answer", lambda q, owner=None, recorder=None: inference.Answer("ok", []))
    assert [client.post("/ask", json={"question": "q"}).status_code for _ in range(2)] == [200, 429]


def test_count_resets_on_the_next_utc_day(_tmp_db, tester, monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    with _tmp_db() as db:
        quota.spend(db, tester, "chats")
        monkeypatch.setattr(quota, "today", lambda: date.today() + timedelta(days=1))  # the clock moves
        quota.spend(db, tester, "chats")  # a new day: allowed again
        rows = db.scalars(select(Usage).where(Usage.user_id == tester.id)).all()
        assert sorted(r.chats for r in rows) == [1, 1]


def test_two_users_do_not_share_a_count(_tmp_db, tester, monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)
    with _tmp_db() as db:
        other = User(username="other", password_hash="x")
        db.add(other)
        db.commit()
        quota.spend(db, tester, "chats")
        quota.spend(db, other, "chats")  # own count: allowed


def test_the_last_slot_goes_to_exactly_one_request(_tmp_db, tester, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from fastapi import HTTPException

    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 1)

    def attempt(_):
        with _tmp_db() as db:
            try:
                quota.spend(db, tester, "chats")
                return True
            except HTTPException:
                return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(attempt, range(8))) == 1


def test_me_reports_what_is_left(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 5)
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 3)
    assert client.get("/auth/me").json()["quota"] == {"chats": 5, "uploads": 3}


def test_a_failed_first_save_gives_the_upload_slot_back(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 1)
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 1)

    def broken_save(self, force=False):
        raise RuntimeError("database is locked")

    with monkeypatch.context() as broken:
        broken.setattr(documents.Job, "save", broken_save)
        with pytest.raises(RuntimeError):
            client.post("/documents", files=fake_pdf())
    assert client.get("/auth/me").json()["quota"]["uploads"] == 1  # nothing was queued, so nothing was spent
    assert client.post("/documents", files=fake_pdf()).status_code == 202  # and the one slot still works
    settle(client)


def test_a_too_large_upload_still_uses_its_slot(monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 1)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/documents", files={"file": ("a.pdf", b"%PDF-" + b"x" * 100, "application/pdf")}).status_code == 413
    assert client.get("/auth/me").json()["quota"]["uploads"] == 0  # the bytes were already read, so it counts


def test_an_admin_is_reported_as_unlimited(_tmp_db, monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 5)
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 3)
    with _tmp_db() as db:
        assert quota.remaining(db, User(id=1, username="boss", role="admin")) == {"chats": None, "uploads": None}


def test_a_limit_of_zero_means_unlimited(_tmp_db, tester, monkeypatch):
    monkeypatch.setattr(settings, "QUOTA_CHATS_PER_DAY", 0)
    monkeypatch.setattr(settings, "QUOTA_UPLOADS_PER_DAY", 3)
    with _tmp_db() as db:
        for _ in range(5):
            quota.spend(db, tester, "chats")  # never raises
        assert quota.remaining(db, tester) == {"chats": None, "uploads": 3}
    assert client.get("/auth/me").json()["quota"] == {"chats": None, "uploads": 3}
