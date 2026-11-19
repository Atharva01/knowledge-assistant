"""The feedback table (Part 1 of docs/designs/hitl-design.md): created by the migration, one row per verdict."""
from sqlalchemy import select

from backend.models import Feedback, Run, User


def test_a_verdict_is_saved_with_its_run_and_owner(_tmp_db):
    with _tmp_db() as db:
        _check(db)


def _check(db):
    user = User(username="reader", password_hash="x")
    db.add(user)
    db.flush()
    db.add(Run(id="r1", user_id=user.id, thread_id="t1", status="ok"))
    db.add(Feedback(user_id=user.id, run_id="r1", thread_id="t1", kind="citation", verdict="unsupported",
                    source="a.pdf", heading="Methods", quote="we trained for 10 epochs", note="the paper says 20"))
    db.commit()
    row = db.scalars(select(Feedback)).one()
    assert (row.user_id, row.run_id, row.kind, row.verdict, row.source) == (user.id, "r1", "citation", "unsupported", "a.pdf")
    assert row.created_at is not None
