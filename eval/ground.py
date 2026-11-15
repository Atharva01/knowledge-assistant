"""Citation accuracy and groundedness of the one-shot answers over eval/qa.jsonl.

Run:  python -m eval.ground --owner <username> [--limit N] [--repeats 3] [--out eval/report.json]
Costs credits: per question, one answer call plus one judge call per citation, times --repeats. Not run in CI.
Then:  python -m eval.gate eval/report.json   (add --record the first time to write the thresholds)"""
import argparse
import json
from pathlib import Path

from app.inference import answer
from eval.judge import llm_judge
from eval.metrics import band, rates, score, total
from eval.run import QA, owner_id

METRICS = ("groundedness_rate", "citation_accuracy", "hallucinated_citation_rate")


def run_once(rows: list[dict], owner: int, judge) -> dict:
    parts = []
    for row in rows:
        a = answer(row["q"], owner=owner)
        parts.append(score(a.text, [s.page_content for s in a.sources], judge))
    counts = total(parts)
    return rates(counts) | {"counts": counts}


def main(owner: int, limit: int | None, repeats: int, out: str) -> None:
    rows = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    runs = [run_once(rows, owner, llm_judge) for _ in range(repeats)]
    metrics = {m: band([r[m] for r in runs]) for m in METRICS}
    report = {"questions": len(rows), "repeats": repeats, "judge": "same model as the answers (self-preference bias possible)",
              "metrics": metrics, "runs": runs}
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    for m, b in metrics.items():
        print(f"{m:<28} mean {b['mean']:.3f}  range {b['min']:.3f}-{b['max']:.3f}" if b["mean"] is not None else f"{m:<28} n/a")
    # sentences without a recognised citation: a high share next to few claims means the citation format is not being parsed
    counts = total([r["counts"] for r in runs])
    print(f"sentences without a recognised citation: {counts['uncited_sentences']} (claims: {counts['claims']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--owner", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="eval/report.json")
    a = p.parse_args()
    main(owner_id(a.owner), a.limit, a.repeats, a.out)
