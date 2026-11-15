"""How far can the judge be trusted?   python -m eval.calibrate eval/calibration.jsonl

Hand-label about 20 (claim, passage) pairs, one JSON per line:
  {"claim": "...", "passage": "...", "label": "supported|partial|unsupported"}
Prints the judge's agreement with you, and where it disagrees. Do this before reading any groundedness number."""
import json
import sys
from collections import Counter
from pathlib import Path

from eval.judge import llm_judge


def main(path: str) -> None:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        sys.exit("no labelled examples")
    verdicts = [llm_judge(r["claim"], r["passage"]) for r in rows]
    agree = sum(v == r["label"] for v, r in zip(verdicts, rows, strict=True))
    print(f"judge agrees with your labels on {agree}/{len(rows)} ({agree / len(rows):.0%})")
    print("confusion (yours, judge):", dict(Counter((r["label"], v) for v, r in zip(verdicts, rows, strict=True))))
    for v, r in zip(verdicts, rows, strict=True):
        if v != r["label"]:
            print(f"  you said {r['label']}, judge said {v}: {r['claim'][:100]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m eval.calibrate <labelled.jsonl>")
    main(sys.argv[1])
