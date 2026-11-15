"""Assemble spike/RESULTS.md from the raw outputs: report.py, compare.py and the two saved eval runs.   python spike/make_results.py"""
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent


def run(script: str) -> str:
    return subprocess.run([sys.executable, str(HERE / script)], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()


def eval_table(user: str) -> str:
    lines = (HERE / "results" / f"eval_{user}.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    keep = [line for line in lines if line.startswith(("56 questions", "config", "----", "dense  ", "rerank  "))]
    return "\n".join(keep)


def main() -> None:
    text = f"""# Raw results

Generated {date.today().isoformat()} by `spike/make_results.py` from the scripts' own output. Nothing here is edited by hand.
Interpretation and caveats are in [REPORT.md](REPORT.md).

## Performance (`report.py`)

{run("report.py")}

## Extraction quality (`compare.py`)

{run("compare.py")}

## Retrieval (`eval.run`, 56 questions)

Python Docling markdown (user `pydocling`):

```
{eval_table("pydocling")}
```

docling.rs markdown (user `rsdocling`):

```
{eval_table("rsdocling")}
```
"""
    (HERE / "RESULTS.md").write_text(text, encoding="utf-8")
    print(f"wrote {HERE / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
