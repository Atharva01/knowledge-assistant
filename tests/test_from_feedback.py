"""python -m eval.from_feedback: flags become eval cases (the question, the verdict, the cited passage)."""
from backend.models import Feedback, Message, Run, Thread
from eval.from_feedback import cases


def _setup(db, user):
    db.add_all([Thread(id="t1", user_id=user.id, title="q"), Run(id="r1", user_id=user.id, thread_id="t1", status="ok"),
                Run(id="r2", user_id=user.id, thread_id="t1", status="ok")])
    db.flush()
    db.add_all([Message(thread_id="t1", role="user", content="first question"), Message(thread_id="t1", role="assistant", content="a1", run_id="r1"),
                Message(thread_id="t1", role="user", content="second question"), Message(thread_id="t1", role="assistant", content="a2", run_id="r2")])
    db.add_all([Feedback(user_id=user.id, run_id="r1", thread_id="t1", kind="citation", verdict="unsupported",
                         source="a.pdf", heading="Data", quote="285 cases"),
                Feedback(user_id=user.id, run_id="r2", thread_id="t1", kind="answer", verdict="wrong", note="no"),
                Feedback(user_id=user.id, run_id="r2", thread_id="t1", kind="answer", verdict="ok")])
    db.commit()


def test_each_flag_carries_the_question_it_was_about(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        rows = cases(db)
    assert [(r["q"], r["verdict"], r["kind"], r["source"], r["quote"]) for r in rows] == [
        ("first question", "unsupported", "citation", "a.pdf", "285 cases"), ("second question", "wrong", "answer", None, None)]


def test_flags_that_say_ok_are_left_out_unless_asked_for(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        assert [r["verdict"] for r in cases(db, include_ok=True)] == ["unsupported", "wrong", "ok"]


def test_a_flag_on_a_run_without_an_answer_still_comes_out_with_no_question(_tmp_db, tester):
    with _tmp_db() as db:
        db.add_all([Thread(id="t9", user_id=tester.id, title="q"), Run(id="r9", user_id=tester.id, thread_id="t9", status="ok")])
        db.flush()
        db.add(Feedback(user_id=tester.id, run_id="r9", thread_id="t9", kind="answer", verdict="wrong"))
        db.commit()
        assert [r["q"] for r in cases(db)] == [None]
