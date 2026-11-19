"""Turn the flags people left on answers into eval cases.   python -m eval.from_feedback [--all] [--out eval/feedback.jsonl]

One line per flag: the question, the verdict, and the cited file, heading and quote. By default only "wrong" and "unsupported"
flags are written (the cases the evidence gate and the citation check must catch); --all adds "ok". A quote comes from the
person's own paper, so the output file is private: it is in .gitignore. No model calls."""
import argparse
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import SessionLocal
from backend.models import Feedback, Message

OUT = Path(__file__).with_name("feedback.jsonl")


def question_of(db: Session, run_id: str, thread_id: str) -> str | None:
    """The question this run answered: the last thing the person said before the run's first answer."""
    answer = db.scalar(select(Message.id).where(Message.run_id == run_id).order_by(Message.id).limit(1))
    if answer is None:
        return None
    return db.scalar(select(Message.content).where(Message.thread_id == thread_id, Message.role == "user", Message.id < answer)
                     .order_by(Message.id.desc()).limit(1))


def cases(db: Session, include_ok: bool = False) -> list[dict]:
    query = select(Feedback).order_by(Feedback.id)
    if not include_ok:
        query = query.where(Feedback.verdict != "ok")
    return [{"q": question_of(db, f.run_id, f.thread_id), "verdict": f.verdict, "kind": f.kind, "source": f.source, "heading": f.heading,
             "quote": f.quote, "note": f.note, "run_id": f.run_id, "thread_id": f.thread_id} for f in db.scalars(query)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn the flags people left on answers into eval cases.")
    parser.add_argument("--all", action="store_true", help="also write the flags that say the answer was fine")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    with SessionLocal() as db:
        rows = cases(db, args.all)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} flagged case(s) written to {args.out}")


if __name__ == "__main__":
    main()
