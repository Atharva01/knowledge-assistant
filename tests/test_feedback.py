"""POST /feedback (docs/designs/hitl-design.md, Part 1): the person corrects a wrong answer, then rates the corrected one.
Nobody else's runs, nothing reaches the agent."""
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.auth import current_user
from backend.main import app
from backend.models import Feedback, Message, Run, Thread, User

client = TestClient(app)


@pytest.fixture
def answered(_tmp_db, tester):
    """Two finished runs of the logged-in user in one thread: a question, its answer, then a correction and the corrected answer."""
    with _tmp_db() as db:
        db.add_all([Thread(id="t1", user_id=tester.id, title="q"), Run(id="run-1", user_id=tester.id, thread_id="t1", client_run_id="page-1", status="ok"),
                    Run(id="run-2", user_id=tester.id, thread_id="t1", client_run_id="page-2", status="ok")])
        db.flush()
        db.add_all([Message(thread_id="t1", role="user", content="how many cases?"),
                    Message(thread_id="t1", role="assistant", content="285 (a.pdf, Data)", run_id="run-1"),
                    Message(thread_id="t1", role="user", content="That is wrong. it is 210"),
                    Message(thread_id="t1", role="assistant", content="210 (a.pdf, Data)", run_id="run-2")])
        db.commit()


def rows(db):
    return list(db.scalars(select(Feedback).order_by(Feedback.id)))


def wrong(**kw):
    return client.post("/feedback", json={"run_id": "run-1", "verdict": "wrong", "note": "it is 210", **kw})


def test_a_correction_is_saved_with_its_run_thread_and_owner(answered, _tmp_db, tester):
    r = wrong(source="a.pdf", heading="Data", quote="285 cases")
    assert r.status_code == 201 and r.json()["verdict"] == "wrong"
    with _tmp_db() as db:
        (row,) = rows(db)
        assert (row.user_id, row.run_id, row.thread_id, row.kind, row.note, row.corrects_run_id) == (tester.id, "run-1", "t1", "answer", "it is 210", None)


def test_the_verdict_on_the_corrected_answer_points_at_the_run_that_was_wrong(answered, _tmp_db):
    wrong()
    assert client.post("/feedback", json={"run_id": "page-2", "verdict": "good", "corrects_run_id": "run-1"}).status_code == 201
    with _tmp_db() as db:
        later = rows(db)[1]
        assert (later.run_id, later.verdict, later.corrects_run_id) == ("run-2", "good", "run-1")  # saved under the server's ids


def test_a_second_verdict_on_the_same_answer_replaces_the_first(answered, _tmp_db):
    client.post("/feedback", json={"run_id": "run-1", "verdict": "wrong", "note": "no"})
    client.post("/feedback", json={"run_id": "run-1", "verdict": "fine"})
    with _tmp_db() as db:
        (row,) = rows(db)
        assert (row.verdict, row.note) == ("fine", None)


def test_an_unknown_run_or_someone_elses_run_is_404(answered, _tmp_db):
    assert client.post("/feedback", json={"run_id": "nope", "verdict": "wrong"}).status_code == 404
    assert client.post("/feedback", json={"run_id": "run-2", "verdict": "good", "corrects_run_id": "nope"}).status_code == 404
    with _tmp_db() as db:
        other = User(username="other", password_hash="x$y")
        db.add(other)
        db.commit()
    app.dependency_overrides[current_user] = lambda: other
    assert wrong().status_code == 404
    with _tmp_db() as db:
        assert rows(db) == []


@pytest.mark.parametrize("bad", [
    {"verdict": "maybe"}, {"verdict": "ok"}, {"verdict": "wrong", "kind": "essay"},
    {"verdict": "wrong", "note": "x" * 2001}, {"verdict": "wrong", "quote": "x" * 2001}])
def test_bad_input_is_rejected(answered, bad):
    assert client.post("/feedback", json={"run_id": "run-1", **bad}).status_code == 422


def messages():
    return client.get("/threads/t1/messages").json()


def test_the_transcript_says_which_run_wrote_an_answer_and_the_verdict(answered):
    wrong()
    answers = [m for m in messages() if m["role"] == "assistant"]
    assert [(m["run_id"], m["feedback"]) for m in answers] == [("run-1", "wrong"), ("run-2", None)]


def test_the_verdict_is_asked_for_only_after_a_correction(answered):
    assert [m["verdict_due_for"] for m in messages()] == [None] * 4  # nothing flagged: nothing is asked
    wrong()
    assert [m["verdict_due_for"] for m in messages()] == [None, None, None, "run-1"]  # the corrected answer, and only it
    client.post("/feedback", json={"run_id": "run-2", "verdict": "fine", "corrects_run_id": "run-1"})
    assert [m["verdict_due_for"] for m in messages()] == [None] * 4  # answered: not asked again


def _ask_instead(_tmp_db, text):
    with _tmp_db() as db:
        db.scalars(select(Message).where(Message.content.like("That is wrong.%"))).one().content = text
        db.commit()


def test_an_unrelated_question_after_a_flag_is_not_asked_about(answered, _tmp_db):
    wrong()  # the flag was saved but the correction never reached the agent
    _ask_instead(_tmp_db, "what is the dataset size?")
    assert [m["verdict_due_for"] for m in messages()] == [None] * 4


def test_a_correction_with_a_different_note_is_not_asked_about(answered, _tmp_db):
    wrong(note="it is 999")
    assert [m["verdict_due_for"] for m in messages()] == [None] * 4


def test_runs_with_the_same_start_time_still_find_the_right_run_before(answered, _tmp_db):
    with _tmp_db() as db:
        for r in db.scalars(select(Run)):
            r.started_at = datetime(2026, 1, 1, tzinfo=UTC)
        db.commit()
    wrong()
    assert [m["verdict_due_for"] for m in messages()] == [None, None, None, "run-1"]


def test_deleting_the_conversation_deletes_its_flags(answered, _tmp_db):
    wrong(quote="private text")
    assert client.delete("/threads/t1").status_code == 204
    with _tmp_db() as db:
        assert rows(db) == []


def rate_b(**kw):
    return client.post("/feedback", json={"run_id": "run-2", "verdict": "good", "corrects_run_id": "run-1", **kw})


def test_the_link_needs_a_wrong_flag_on_the_run_it_points_at(answered):
    r = rate_b()  # run-1 was never flagged
    assert r.status_code == 422 and "not flagged wrong" in r.json()["detail"]
    client.post("/feedback", json={"run_id": "run-1", "verdict": "fine"})  # flagged, but not "wrong"
    assert rate_b().status_code == 422
    wrong()
    assert rate_b().status_code == 201


def test_the_link_cannot_point_at_the_run_itself(answered):
    wrong()
    assert rate_b(corrects_run_id="run-2").status_code == 422
    assert client.post("/feedback", json={"run_id": "run-1", "verdict": "good", "corrects_run_id": "page-1"}).status_code == 422  # same run, other id


def test_the_link_cannot_point_at_another_conversation(answered, _tmp_db, tester):
    with _tmp_db() as db:
        db.add_all([Thread(id="t2", user_id=tester.id, title="other"), Run(id="run-x", user_id=tester.id, thread_id="t2", status="ok")])
        db.commit()
    client.post("/feedback", json={"run_id": "run-x", "verdict": "wrong", "note": "n"})
    r = rate_b(corrects_run_id="run-x")
    assert r.status_code == 422 and "another conversation" in r.json()["detail"]


def test_the_link_cannot_point_at_a_later_run(answered, _tmp_db):
    with _tmp_db() as db:
        db.get(Run, "run-1").started_at = datetime(2026, 1, 2, tzinfo=UTC)
        db.get(Run, "run-2").started_at = datetime(2026, 1, 1, tzinfo=UTC)
        db.commit()
    wrong()
    r = rate_b()
    assert r.status_code == 422 and "after" in r.json()["detail"]


def test_the_link_only_goes_with_kind_answer(answered):
    wrong()
    for kind in ("claim", "citation"):
        assert rate_b(kind=kind).status_code == 422


def test_a_later_wrong_does_not_wipe_the_link(answered, _tmp_db):
    wrong()
    rate_b()
    assert client.post("/feedback", json={"run_id": "run-2", "verdict": "wrong", "note": "still off"}).status_code == 201
    with _tmp_db() as db:
        later = rows(db)[1]
        assert (later.verdict, later.note, later.corrects_run_id) == ("wrong", "still off", "run-1")


def test_the_database_allows_one_answer_verdict_per_run_and_user(answered, _tmp_db, tester):
    from sqlalchemy.exc import IntegrityError
    with _tmp_db() as db:
        def add(kind):
            db.add(Feedback(user_id=tester.id, run_id="run-1", thread_id="t1", kind=kind, verdict="wrong"))
            db.flush()
        add("answer")
        add("claim")  # claims and citations can be many
        add("claim")
        add("citation")
        add("citation")
        with pytest.raises(IntegrityError):
            add("answer")


def test_two_clicks_that_both_miss_the_row_still_give_one_row(answered, _tmp_db, tester, monkeypatch):
    import backend.routes.feedback as fb
    real = fb.answer_row
    calls = []

    def racing(db, user, run):
        if not calls:  # the first look finds nothing, and the other request inserts its row before ours
            calls.append(1)
            with _tmp_db() as other:
                other.add(Feedback(user_id=user.id, run_id=run.id, thread_id=run.thread_id, kind="answer", verdict="fine"))
                other.commit()
            return None
        return real(db, user, run)

    monkeypatch.setattr(fb, "answer_row", racing)
    assert client.post("/feedback", json={"run_id": "run-1", "verdict": "wrong", "note": "it is 210"}).status_code == 201
    with _tmp_db() as db:
        (row,) = rows(db)
        assert (row.verdict, row.note) == ("wrong", "it is 210")
