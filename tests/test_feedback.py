"""POST /feedback (docs/designs/hitl-design.md, Part 1): a person flags their own answers; nobody else's; nothing reaches the agent."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.auth import current_user
from backend.main import app
from backend.models import Feedback, Message, Run, Thread, User

client = TestClient(app)


@pytest.fixture
def answered(_tmp_db, tester):
    """One finished run of the logged-in user, with its question and answer saved."""
    with _tmp_db() as db:
        db.add_all([Thread(id="t1", user_id=tester.id, title="q"), Run(id="run-1", user_id=tester.id, thread_id="t1", client_run_id="page-1", status="ok")])
        db.flush()
        db.add_all([Message(thread_id="t1", role="user", content="how many cases?"),
                    Message(thread_id="t1", role="assistant", content="285 (a.pdf, Data)", run_id="run-1")])
        db.commit()


def rows(db):
    return list(db.scalars(select(Feedback).order_by(Feedback.id)))


def test_a_flag_is_saved_with_its_run_and_thread(answered, _tmp_db, tester):
    r = client.post("/feedback", json={"run_id": "run-1", "kind": "citation", "verdict": "unsupported", "source": "a.pdf", "heading": "Data",
                                       "quote": "285 cases", "note": "the paper says 210"})
    assert r.status_code == 201 and r.json()["verdict"] == "unsupported"
    with _tmp_db() as db:
        (row,) = rows(db)
        assert (row.user_id, row.run_id, row.thread_id, row.kind, row.source, row.quote) == (tester.id, "run-1", "t1", "citation", "a.pdf", "285 cases")


def test_the_page_may_use_the_run_id_it_sent_to_chat(answered, _tmp_db):
    assert client.post("/feedback", json={"run_id": "page-1", "verdict": "wrong"}).status_code == 201
    with _tmp_db() as db:
        assert rows(db)[0].run_id == "run-1"  # saved under the server's id


def test_a_second_verdict_on_the_same_answer_replaces_the_first(answered, _tmp_db):
    client.post("/feedback", json={"run_id": "run-1", "verdict": "wrong", "note": "no"})
    client.post("/feedback", json={"run_id": "run-1", "verdict": "ok"})
    with _tmp_db() as db:
        (row,) = rows(db)
        assert (row.verdict, row.note) == ("ok", None)


def test_claims_and_citations_can_be_flagged_many_times(answered, _tmp_db):
    for heading in ("A", "B"):
        client.post("/feedback", json={"run_id": "run-1", "kind": "citation", "verdict": "wrong", "heading": heading})
    with _tmp_db() as db:
        assert len(rows(db)) == 2


def test_an_unknown_run_or_someone_elses_run_is_404(answered, _tmp_db):
    assert client.post("/feedback", json={"run_id": "nope", "verdict": "wrong"}).status_code == 404
    with _tmp_db() as db:
        other = User(username="other", password_hash="x$y")
        db.add(other)
        db.commit()
    app.dependency_overrides[current_user] = lambda: other
    assert client.post("/feedback", json={"run_id": "run-1", "verdict": "wrong"}).status_code == 404
    with _tmp_db() as db:
        assert rows(db) == []


@pytest.mark.parametrize("bad", [
    {"verdict": "maybe"}, {"verdict": "wrong", "kind": "essay"}, {"verdict": "wrong", "note": "x" * 2001}, {"verdict": "wrong", "quote": "x" * 2001}])
def test_bad_input_is_rejected(answered, bad):
    assert client.post("/feedback", json={"run_id": "run-1", **bad}).status_code == 422


def test_the_transcript_shows_which_run_wrote_an_answer_and_the_verdict(answered):
    client.post("/feedback", json={"run_id": "run-1", "verdict": "unsupported"})
    assert client.get("/threads/t1/messages").json() == [
        {"role": "user", "content": "how many cases?", "run_id": None, "feedback": None},
        {"role": "assistant", "content": "285 (a.pdf, Data)", "run_id": "run-1", "feedback": "unsupported"}]


def test_deleting_the_conversation_deletes_its_flags(answered, _tmp_db):
    client.post("/feedback", json={"run_id": "run-1", "kind": "citation", "verdict": "wrong", "quote": "private text"})
    assert client.delete("/threads/t1").status_code == 204
    with _tmp_db() as db:
        assert rows(db) == []
