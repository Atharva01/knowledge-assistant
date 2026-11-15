"""Aggregate spike/results/*.json into the performance tables.   python spike/report.py

Definitions
  cold start      import + DocumentConverter() + the first conversion (the cost a freshly started server pays once)
  warm            conversions in a process whose models are already loaded (what an upload actually costs)
  pages/s         total pages / total wall seconds of one pass over the corpus
  cores used      cpu seconds / wall seconds of a conversion (how parallel the engine really is)
  speedup         python wall / rust wall for the same document in runs of the same index (geometric mean over documents)
  peak RSS        highest resident memory sampled (every 20 ms) during any conversion in a process
Medians over runs; 'range' is min-max across runs, i.e. the noise to judge a difference against."""
import json
import math
import os
import re
import statistics as st
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
ENGINES = ("docling", "docling_rs")
LABEL = {"docling": "Python Docling", "docling_rs": "docling.rs"}


def load() -> dict[str, list[dict]]:
    # not glob(f"{e}_*.json"): "docling_*" would also match the docling_rs_* files
    return {e: [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json")) if re.fullmatch(rf"{e}_\d+", p.stem)] for e in ENGINES}


def med(xs):
    return st.median(xs) if xs else float("nan")


def rng(xs) -> str:
    return f"{min(xs):.2f}-{max(xs):.2f}" if xs else "n/a"


def dir_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20 if path.exists() else float("nan")


def footprint() -> dict[str, dict[str, float]]:
    root = Path(__file__).parent
    hf = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub"
    py_models = sum(dir_mb(p) for p in hf.glob("models--*") if any(k in p.name.lower() for k in ("docling", "ds4sd", "rapidocr")))
    return {"docling": {"packages_mb": dir_mb(root / ".venv-py/Lib/site-packages"), "models_mb": py_models},
            "docling_rs": {"packages_mb": dir_mb(root / ".venv-rs/Lib/site-packages"), "models_mb": dir_mb(Path.home() / ".cache" / "docling.rs")}}


def per_doc(runs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in runs:
        for d in r["docs"]:
            out.setdefault(d["name"], []).append(d)
    return out


def table(rows: list[list[str]], header: list[str]) -> str:
    line = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    return line + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main() -> None:
    data = load()
    if not all(data.values()):
        raise SystemExit("need results for both engines: python spike/run_bench.py")
    meta = data["docling"][0]
    print(f"Machine: {meta['cpu_count']} logical CPUs, {meta['ram_gb']:.1f} GB RAM, Python {meta['python']}; "
          + ", ".join(f"{LABEL[e]} {data[e][0]['version']} ({len(data[e])} runs)" for e in ENGINES) + "\n")

    # --- 1. headline
    rows = []
    stats = {}
    for e in ENGINES:
        runs = data[e]
        pages = [sum(d["pages"] or 0 for d in r["docs"]) for r in runs]
        wall = [sum(d["wall_s"] for d in r["docs"]) for r in runs]
        pps = [p / w for p, w in zip(pages, wall, strict=True)]
        cold = [r["import_s"] + r["init_s"] + r["cold"]["wall_s"] for r in runs]
        peak = [max(d["peak_rss_mb"] for d in r["docs"] + [r["cold"]]) for r in runs]
        cores = [sum(d["cpu_s"] for d in r["docs"]) / sum(d["wall_s"] for d in r["docs"]) for r in runs]
        cpu_per_page = [sum(d["cpu_s"] for d in r["docs"]) / p for r, p in zip(runs, pages, strict=True)]
        fails = [sum(1 for d in r["docs"] + [r["cold"]] if d["error"] or d["status"] not in ("success", "ConversionStatus.SUCCESS")) for r in runs]
        stats[e] = {"pps": med(pps), "cold": med(cold), "peak": med(peak)}
        rows.append([LABEL[e], f"{med(pps):.2f} ({rng(pps)})", f"{1000 / med(pps):.0f}", f"{med(cold):.1f} ({rng(cold)})",
                     f"{med([r['import_s'] for r in runs]):.1f} / {med([r['init_s'] for r in runs]):.1f} / {med([r['cold']['wall_s'] for r in runs]):.1f}",
                     f"{med(peak):.0f} ({med(peak) / 1024:.2f} GB)", f"{med(cores):.1f}", f"{med(cpu_per_page):.2f}", f"{sum(fails)}"])
    print("## Headline\n")
    print(table(rows, ["engine", "pages/s warm (range)", "ms/page", "cold start s (range)", "import / init / first convert s", "peak RSS MB", "cores used",
                       "cpu-s/page", "failed"]))
    a, b = stats["docling"], stats["docling_rs"]
    print(f"\nWarm throughput: docling.rs is {b['pps'] / a['pps']:.2f}x Python Docling. Cold start: {a['cold'] / b['cold']:.2f}x faster. "
          f"Peak memory: {b['peak'] / a['peak']:.2f}x of Python Docling's.\n")

    # --- 2. per document
    py, rs = per_doc(data["docling"]), per_doc(data["docling_rs"])
    rows, ratios = [], []
    for name in sorted(py):
        if name not in rs:
            continue
        pw = [d["wall_s"] for d in py[name]]
        rw = [d["wall_s"] for d in rs[name]]
        pages = py[name][0]["pages"] or 1
        ratio = med(pw) / med(rw)
        ratios.append(ratio)
        rows.append([name[:38], str(pages), f"{med(pw):.1f}", f"{med(rw):.1f}", f"{ratio:.2f}x", f"{med(pw) / pages * 1000:.0f} / {med(rw) / pages * 1000:.0f}",
                     f"{med([d['peak_rss_mb'] for d in py[name]]):.0f} / {med([d['peak_rss_mb'] for d in rs[name]]):.0f}"])
    print("## Per document (warm, median over runs)\n")
    print(table(rows, ["document", "pages", "py s", "rs s", "speedup", "ms/page py / rs", "peak RSS MB py / rs"]))
    if ratios:
        gm = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        print(f"\nGeometric-mean speedup over {len(ratios)} documents: {gm:.2f}x (min {min(ratios):.2f}x, max {max(ratios):.2f}x)\n")

    # --- 3. noise
    rows = []
    for e in ENGINES:
        totals = [sum(d["wall_s"] for d in r["docs"]) for r in data[e]]
        cv = st.pstdev(totals) / st.mean(totals) * 100 if len(totals) > 1 else float("nan")
        rows.append([LABEL[e], str(len(totals)), ", ".join(f"{t:.0f}" for t in totals), f"{cv:.1f}%"])
    print("## Run-to-run noise (total warm seconds per run)\n")
    print(table(rows, ["engine", "runs", "seconds per run", "coefficient of variation"]))

    # --- 4. footprint
    fp = footprint()
    rows = [[LABEL[e], f"{fp[e]['packages_mb']:.0f}", f"{fp[e]['models_mb']:.0f}", f"{fp[e]['packages_mb'] + fp[e]['models_mb']:.0f}"] for e in ENGINES]
    print("\n## Install footprint (clean environment, MB)\n")
    print(table(rows, ["engine", "site-packages", "model files", "total"]))
    print("\nModel files for Python Docling are the Hugging Face cache entries for docling / ds4sd / rapidocr on this machine (approximate).")


if __name__ == "__main__":
    main()
