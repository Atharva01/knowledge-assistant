"""Turn corrections into eval cases.   python -m eval.from_feedback [--out eval/feedback.jsonl]

One line per correction (a "wrong" flag with a note): the question, the answer that was wrong, what the person said it should be
(the correction), the cited file, heading and quote if any, and the outcome: how the person rated the corrected answer ("fine",
"good", "wrong"), or null if they never said. A "wrong" rating with no note is not a case: it is only the outcome of the case it
rates. A case with a "wrong" outcome is a question the agent could not fix even with help. A quote comes from the person's own
paper, so the output file is private: it is in .gitignore. No model calls."""
import argparse
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import Feedback, Message

OUT = Path(__file__).with_name("feedback.jsonl")


def answer_of(db: Session, run_id: str) -> Message | None:
    return db.scalar(select(Message).where(Message.run_id == run_id, Message.role == "assistant").order_by(Message.id).limit(1))


def question_of(db: Session, answer: Message | None) -> str | None:
    """The last thing the person said before this answer."""
    if answer is None:
        return None
    return db.scalar(select(Message.content).where(Message.thread_id == answer.thread_id, Message.role == "user", Message.id < answer.id)
                     .order_by(Message.id.desc()).limit(1))


def cases(db: Session) -> list[dict]:
    out = []
    for f in db.scalars(select(Feedback).where(Feedback.verdict == "wrong", Feedback.note.is_not(None), Feedback.note != "").order_by(Feedback.id)):
        bad = answer_of(db, f.run_id)
        later = db.scalar(select(Feedback.verdict).where(Feedback.corrects_run_id == f.run_id).order_by(Feedback.id.desc()).limit(1))
        out.append({"q": question_of(db, bad), "bad_answer": bad.content if bad else None, "correction": f.note, "kind": f.kind,
                    "source": f.source, "heading": f.heading, "quote": f.quote, "outcome": later, "run_id": f.run_id, "thread_id": f.thread_id})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn corrections into eval cases.")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    with SessionLocal() as db:
        rows = cases(db)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} case(s) written to {args.out}")


if __name__ == "__main__":
    main()
