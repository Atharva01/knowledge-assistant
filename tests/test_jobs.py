import time

import pytest
from conftest import settle
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app import ingest
from backend.main import app
from backend.models import UploadJob
from backend.routes import documents

client = TestClient(app)


def pdf():
    return {"file": ("a.pdf", b"%PDF-fake", "application/pdf")}


def test_jobs_are_in_the_database_and_listed_from_there(_tmp_db, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 3)
    client.post("/documents", files=pdf())
    job = settle(client)[0]
    with _tmp_db() as db:  # not just in this process's memory
        row = db.get(UploadJob, job["id"])
        assert (row.state, row.percent, row.chunks, row.finished_at is not None) == ("done", 100, 3, True)
    assert client.get("/documents/jobs").json() == [job]  # a fresh request (a fresh app instance would read the same table)


def test_a_restart_marks_unfinished_jobs_as_interrupted(_tmp_db):
    with _tmp_db() as db:
        db.add_all([UploadJob(id="q", user_id=1, source="a.pdf", state="queued", stage="waiting"),
                    UploadJob(id="r", user_id=1, source="b.pdf", state="running", stage="reading", percent=40),
                    UploadJob(id="d", user_id=1, source="c.pdf", state="done", stage="done", percent=100)])
        db.commit()
    documents.mark_interrupted(_tmp_db)  # what the lifespan does at startup
    jobs = {j["id"]: j for j in client.get("/documents/jobs").json()}
    assert jobs["q"]["state"] == jobs["r"]["state"] == "failed" and "restart" in jobs["r"]["error"] and jobs["r"]["percent"] == 40
    assert jobs["d"]["state"] == "done"


def test_finished_jobs_older_than_a_day_are_deleted(_tmp_db, monkeypatch):
    from datetime import UTC, datetime, timedelta

    with _tmp_db() as db:
        db.add(UploadJob(id="old", user_id=1, source="x.pdf", state="done", stage="done", finished_at=datetime.now(UTC) - timedelta(hours=25)))
        db.commit()
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 1)
    client.post("/documents", files=pdf())  # finishing any job prunes
    settle(client)
    with _tmp_db() as db:
        assert db.get(UploadJob, "old") is None


def test_progress_writes_are_throttled_and_percent_never_goes_back(_tmp_db):
    writes = []

    def counting_factory():
        writes.append(1)
        return _tmp_db()

    job = documents.Job(user_id=1, source="a.pdf", factory=counting_factory)
    with _tmp_db() as db:  # the row needs its user to exist only for the foreign key; sqlite does not enforce it by default
        assert db.scalar(select(func.count()).select_from(UploadJob)) == 0
    job.save(force=True)
    start = len(writes)
    for i in range(1, 101):  # a hundred quick page events inside one second
        job.update("reading", i, 100)
    assert len(writes) - start <= 1  # not one write per event
    job.update("reading", 5, 100)  # a late, lower event
    assert job.percent >= 70
    time.sleep(1.05)
    job.update("reading", 100, 100)
    with _tmp_db() as db:
        assert db.get(UploadJob, job.id).percent == job.percent == 75


def test_a_failed_progress_write_does_not_abort_the_ingest_but_a_failed_final_write_does():
    def broken_factory():
        raise RuntimeError("database is locked")

    job = documents.Job(user_id=1, source="a.pdf", factory=broken_factory)
    job.update("reading", 5, 100)  # runs inside the ingest: must carry on
    assert job.percent > 0
    with pytest.raises(RuntimeError):
        job.save(force=True)  # start and end of a job must be recorded


def test_a_database_error_while_queueing_an_upload_leaves_no_temp_folder(_tmp_db, monkeypatch):
    from pathlib import Path

    made = []
    real = documents.tempfile.mkdtemp
    monkeypatch.setattr(documents.tempfile, "mkdtemp", lambda: made.append(real()) or made[-1])

    def broken_save(self, force=False):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(documents.Job, "save", broken_save)
    with pytest.raises(RuntimeError):
        TestClient(app).post("/documents", files=pdf())  # the test client re-raises the 500's exception
    assert made and not any(Path(p).exists() for p in made)
