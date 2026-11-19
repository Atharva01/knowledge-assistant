"""python -m eval.from_feedback: corrections become eval cases (question, bad answer, correction, outcome)."""
from backend.models import Feedback, Message, Run, Thread
from eval.from_feedback import cases


def _setup(db, user):
    db.add_all([Thread(id="t1", user_id=user.id, title="q"), *[Run(id=r, user_id=user.id, thread_id="t1", status="ok") for r in ("r1", "r2", "r3")]])
    db.flush()
    db.add_all([Message(thread_id="t1", role="user", content="how many cases?"), Message(thread_id="t1", role="assistant", content="285", run_id="r1"),
                Message(thread_id="t1", role="user", content="wrong, it is 210"), Message(thread_id="t1", role="assistant", content="210", run_id="r2")])
    db.add_all([Feedback(user_id=user.id, run_id="r1", thread_id="t1", kind="answer", verdict="wrong", note="it is 210", source="a.pdf", heading="Data"),
                Feedback(user_id=user.id, run_id="r2", thread_id="t1", kind="answer", verdict="good", corrects_run_id="r1")])
    db.commit()


def test_a_correction_comes_out_with_the_question_the_bad_answer_and_the_outcome(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        (case,) = cases(db)
    assert (case["q"], case["bad_answer"], case["correction"], case["source"], case["outcome"]) == ("how many cases?", "285", "it is 210", "a.pdf", "good")


def test_only_wrong_flags_become_cases(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        assert [c["run_id"] for c in cases(db)] == ["r1"]  # the "good" verdict on r2 is an outcome, not a case


def test_a_wrong_rating_without_a_note_is_the_outcome_not_a_second_case(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        db.get(Feedback, 2).verdict = "wrong"  # the corrected answer was rated wrong, with no correction written
        db.commit()
        (case,) = cases(db)
    assert (case["run_id"], case["outcome"]) == ("r1", "wrong")


def test_a_second_correction_is_its_own_case_and_an_unrated_one_has_no_outcome(_tmp_db, tester):
    with _tmp_db() as db:
        _setup(db, tester)
        db.get(Feedback, 2).verdict = "wrong"
        db.get(Feedback, 2).note = "no, 211"  # the corrected answer was corrected again
        db.add(Feedback(user_id=tester.id, run_id="r3", thread_id="t1", kind="answer", verdict="wrong", note="still no"))
        db.commit()
        got = cases(db)
    assert [(c["run_id"], c["outcome"]) for c in got] == [("r1", "wrong"), ("r2", None), ("r3", None)]


def test_a_flag_on_a_run_without_an_answer_comes_out_with_no_question(_tmp_db, tester):
    with _tmp_db() as db:
        db.add_all([Thread(id="t9", user_id=tester.id, title="q"), Run(id="r9", user_id=tester.id, thread_id="t9", status="ok")])
        db.flush()
        db.add(Feedback(user_id=tester.id, run_id="r9", thread_id="t9", kind="answer", verdict="wrong", note="no"))
        db.commit()
        assert [(c["q"], c["bad_answer"]) for c in cases(db)] == [(None, None)]
