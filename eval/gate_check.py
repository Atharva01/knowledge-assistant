"""Measure the query gate on labelled messages with the real label model and search; no LLM calls.

Run:  python -m eval.gate_check <cases.jsonl> --owner <username>
One case per line: {"message": "...", "expect": "specific" | "summarize" | "compare" | "unclear", "history": [["question", "answer"]]}
("history" is optional). The pass marks are in docs/designs/query-gate-design.md. They need a new set of cases, written
before the first run, whenever the label wording or the cutoff changes."""
import argparse
import json
import statistics
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agent import gate
from app import settings
from app.retrieve import retrieve_scored
from eval.run import owner_id


def measures(rows: list[tuple[str, gate.Decision]], seconds: list[float]) -> dict:
    """Each count is (how many, out of how many). `rows` is (expected label, the gate's decision)."""
    def count(expected: set[str], test) -> tuple[int, int]:
        hits = [test(expect, d) for expect, d in rows if expect in expected]
        return sum(hits), len(hits)

    return {
        "real questions blocked": count({"specific"}, lambda _, d: d.action == "reply" and d.rule == 10),
        "real questions turned into a task": count({"specific"}, lambda _, d: d.label in gate.NEEDED or d.action == "task"),
        # a task, or "which paper?" for that task
        "summarize and compare routed correctly": count({"summarize", "compare"}, lambda expect, d: expect in (d.label, d.task)),
        "unclear messages asked for context": count({"unclear"}, lambda _, d: d.action == "reply" and d.rule == 10),
        "median label seconds": statistics.median(seconds) if seconds else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("cases", type=Path)
    parser.add_argument("--owner", required=True, help="username whose library the messages are about")
    args = parser.parse_args()
    owner = owner_id(args.owner)
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    papers = gate.library_titles(owner)
    gate.laya_label("warm-up", [], timeout=settings.GATE_LOAD_TIMEOUT)  # loads the model; fails loudly when it is not available
    seconds: list[float] = []

    def classify(message: str, recent: list[str]) -> str:
        t0 = time.perf_counter()
        label = gate.laya_label(message, recent)
        seconds.append(time.perf_counter() - t0)
        return label

    rows = []
    for case in cases:
        history = [m for q, a in case.get("history", []) for m in (HumanMessage(q), AIMessage(a))]
        message = case["message"]
        d = gate.decide([*history, HumanMessage(message)], library=lambda: papers, classify=classify,
                        search=lambda text=message: retrieve_scored(text, owner=owner))
        rows.append((case["expect"], d))
        score = "" if d.score is None else f" score={d.score:.2f}"
        print(f"want={case['expect']:9} got={d.label or '-':9} rule={d.rule:<2} {d.action:5}{score} {d.error or ''} | {case['message']}")
    for name, value in measures(rows, seconds).items():
        print(f"{name}: {'/'.join(map(str, value)) if isinstance(value, tuple) else value}")


if __name__ == "__main__":
    main()
