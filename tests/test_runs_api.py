from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models import Run, RunStep, User

client = TestClient(app)


def add_run(factory, user_id, run_id, *, minutes_ago=1, seconds=2.0, steps=(), **fields):
    """Insert a finished run (and steps given as (kind, name, detail)) as if the agent had just done it."""
    started = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    fields = {"thread_id": "th", "status": "ok", **fields}
    with factory() as db:
        db.add(Run(id=run_id, user_id=user_id, started_at=started, finished_at=started + timedelta(seconds=seconds), **fields))
        for seq, (kind, name, detail) in enumerate(steps, 1):
            db.add(RunStep(run_id=run_id, seq=seq, kind=kind, name=name, status="ok", started_at=started, duration_ms=5, detail=detail))
        db.commit()


@pytest.fixture
def other(_tmp_db):
    with _tmp_db() as db:
        user = User(username="other", password_hash="x$y")
        db.add(user)
        db.commit()
    return user


def ids(response):
    assert response.status_code == 200
    return [r["id"] for r in response.json()]


def test_a_person_lists_only_their_own_runs_newest_first(_tmp_db, tester, other):
    add_run(_tmp_db, tester.id, "old", minutes_ago=30)
    add_run(_tmp_db, tester.id, "new", minutes_ago=2)
    add_run(_tmp_db, other.id, "theirs")
    assert ids(client.get("/runs")) == ["new", "old"]


def test_an_admin_sees_everyones_runs(_tmp_db, tester, other, monkeypatch):
    add_run(_tmp_db, tester.id, "mine", minutes_ago=5)
    add_run(_tmp_db, other.id, "theirs", minutes_ago=1)
    monkeypatch.setattr(tester, "role", "admin")
    assert ids(client.get("/runs")) == ["theirs", "mine"]
    assert client.get("/runs/theirs").status_code == 200


def test_filters(_tmp_db, tester):
    add_run(_tmp_db, tester.id, "plain", minutes_ago=4)
    add_run(_tmp_db, tester.id, "failed", minutes_ago=3, status="error", error="RuntimeError", thread_id="th-2")
    add_run(_tmp_db, tester.id, "fetched", minutes_ago=2, steps=[("tool", "web_fetch", {"url_origin": "user"})])
    add_run(_tmp_db, tester.id, "unbacked", minutes_ago=1, unsupported_citations=2)
    assert ids(client.get("/runs?status=error")) == ["failed"]
    assert ids(client.get("/runs?thread_id=th-2")) == ["failed"]
    assert ids(client.get("/runs?tool=web_fetch")) == ["fetched"]
    assert ids(client.get("/runs?unsupported=true")) == ["unbacked"]
    assert ids(client.get("/runs?limit=2&offset=1")) == ["fetched", "failed"]
    assert client.get("/runs?limit=0").status_code == 422


def test_one_run_comes_with_its_steps_in_order_and_its_citations(_tmp_db, tester):
    add_run(_tmp_db, tester.id, "r1", model="m", input_tokens=10, output_tokens=2,
            citations=[{"source": "a.pdf", "heading": "Intro", "status": "supported"}],
            steps=[("prefetch", "retrieve", {"chunk_ids": ["a:0"]}), ("llm", "m", None), ("tool", "list_documents", None)])
    body = client.get("/runs/r1").json()
    assert [(s["seq"], s["kind"]) for s in body["steps"]] == [(1, "prefetch"), (2, "llm"), (3, "tool")]
    assert body["steps"][0]["detail"] == {"chunk_ids": ["a:0"]}
    assert body["citations"][0]["status"] == "supported" and body["started_at"].endswith(("Z", "+00:00"))


def test_someone_elses_run_and_a_missing_run_look_the_same(_tmp_db, tester, other):
    add_run(_tmp_db, other.id, "theirs")
    assert client.get("/runs/theirs").status_code == 404
    assert client.get("/runs/nope").json() == client.get("/runs/theirs").json() == {"detail": "unknown run"}


def test_stats_cover_the_window_and_only_the_callers_runs(_tmp_db, tester, other):
    for i, secs in enumerate([1, 2, 3, 4, 10]):
        add_run(_tmp_db, tester.id, f"ok{i}", seconds=secs, input_tokens=100, output_tokens=10)
    add_run(_tmp_db, tester.id, "bad", status="error", seconds=1, unsupported_citations=1,
            steps=[("tool", "web_fetch", {"url_origin": "this_run"}), ("tool", "web_fetch", {"url_origin": "user"})])
    add_run(_tmp_db, tester.id, "stopped", status="cancelled", seconds=1)
    add_run(_tmp_db, tester.id, "ancient", minutes_ago=60 * 30)  # outside the 24 h window
    add_run(_tmp_db, other.id, "theirs", status="error")
    stats = client.get("/runs/stats").json()
    assert (stats["runs"], stats["errors"], stats["cancelled"]) == (7, 1, 1)
    assert (stats["input_tokens"], stats["output_tokens"]) == (500, 50)
    assert (stats["p50_ms"], stats["p95_ms"]) == (2000, 10000)  # nearest rank over 1, 1, 1, 2, 3, 4, 10 seconds
    assert (stats["runs_with_unsupported_citations"], stats["unverified_web_fetches"]) == (1, 1)
    assert client.get("/runs/stats?hours=48").json()["runs"] == 8
    assert client.get("/runs/stats?hours=0").status_code == 422


def test_stats_with_no_runs_have_no_percentiles(_tmp_db, tester):
    stats = client.get("/runs/stats").json()
    assert (stats["runs"], stats["p50_ms"], stats["p95_ms"]) == (0, None, None)
