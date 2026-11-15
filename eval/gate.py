"""Fail (exit 1) when a report is worse than eval/thresholds.json.   python -m eval.gate eval/report.json

A threshold is recorded together with the date and the report it came from (`python -m eval.gate <report> --record`), so a
number is never a guess. A metric whose threshold is null is not checked. The gate compares the pessimistic edge of each
metric's run-to-run range (lowest run if higher is better, highest otherwise) with the limit, so only a clear drop fails;
--record stores that same edge, so the report a limit came from always passes it."""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

THRESHOLDS = Path(__file__).with_name("thresholds.json")
HIGHER_IS_BETTER = {"groundedness_rate": True, "citation_accuracy": True, "hallucinated_citation_rate": False}


def check(report: dict, thresholds: dict) -> list[str]:
    """Human-readable failures; empty means the report passes."""
    failures = []
    for metric, higher in HIGHER_IS_BETTER.items():
        limit = thresholds.get("limits", {}).get(metric)
        band = report["metrics"].get(metric)
        if limit is None or band is None or band["mean"] is None:
            continue
        worst = band["min"] if higher else band["max"]
        if (higher and worst < limit) or (not higher and worst > limit):
            failures.append(f"{metric}: {worst:.3f} is {'below' if higher else 'above'} the limit {limit:.3f}")
    return failures


def record(report: dict, report_path: str) -> dict:
    """Use this report's pessimistic edges (the value check() compares) as the new limits, with today's date and the report's name."""
    limits = {m: report["metrics"][m]["min" if higher else "max"]
              for m, higher in HIGHER_IS_BETTER.items() if report["metrics"].get(m, {}).get("mean") is not None}
    return {"recorded": date.today().isoformat(), "report": report_path, "limits": limits}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report")
    parser.add_argument("--record", action="store_true", help="write this report's pessimistic edges (worst run per metric) as the new thresholds")
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    if args.record:
        THRESHOLDS.write_text(json.dumps(record(report, args.report), indent=1) + "\n", encoding="utf-8")
        print(f"thresholds recorded in {THRESHOLDS}")
        return
    failures = check(report, json.loads(THRESHOLDS.read_text(encoding="utf-8")))
    print("\n".join(failures) if failures else "gate passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
