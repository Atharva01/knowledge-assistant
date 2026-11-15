"""Run the benchmark: each engine in its own fresh process, alternating (py, rs, rs, py, py, rs, ...) so slow drift on the machine
(thermal throttling, background load) hits both engines alike. One conversion at a time: this PC has little spare memory.

    python spike/run_bench.py --runs 3                 # full: all PDFs in docs/raw/u1 and u2
    python spike/run_bench.py --runs 1 --limit 2       # smoke test
Then:  python spike/report.py   and   python spike/compare.py"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
PY = {"docling": ROOT / "spike/.venv-py/Scripts/python.exe", "docling_rs": ROOT / "spike/.venv-rs/Scripts/python.exe"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="fresh processes per engine")
    ap.add_argument("--passes", type=int, default=1, help="warm passes per process")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cooldown", type=int, default=15, help="seconds between processes")
    ap.add_argument("--pdfs", nargs="+", default=["docs/raw/u1", "docs/raw/u2"])
    args = ap.parse_args()

    for i in range(args.runs):
        order = ("docling", "docling_rs") if i % 2 == 0 else ("docling_rs", "docling")  # alternate who goes first
        for engine in order:
            free = psutil.virtual_memory().available / 2**30
            print(f"\n=== run {i} {engine} (free RAM {free:.1f} GB) ===", flush=True)
            if free < 1.2:
                print("WARNING: little free memory; close other programs for a cleaner measurement", flush=True)
            cmd = [str(PY[engine]), "spike/worker.py", "--engine", engine, "--pdfs", *args.pdfs,
                   "--out", f"spike/results/{engine}_{i}.json", "--passes", str(args.passes)]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            if subprocess.run(cmd, cwd=ROOT).returncode != 0:
                sys.exit(f"{engine} run {i} failed")
            time.sleep(args.cooldown)


if __name__ == "__main__":
    main()
