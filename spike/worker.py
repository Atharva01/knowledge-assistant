"""One benchmark process for ONE engine. Run it with that engine's own interpreter (see run_bench.py).

    spike/.venv-py/Scripts/python spike/worker.py --engine docling    --pdfs docs/raw/u1 docs/raw/u2 --out spike/results/docling_0.json
    spike/.venv-rs/Scripts/python spike/worker.py --engine docling_rs --pdfs docs/raw/u1 docs/raw/u2 --out spike/results/docling_rs_0.json

What it records (all from inside the process, so the numbers are the engine's own):
  import_s     time to import the converter module
  init_s       time to construct DocumentConverter()
  cold         the first conversion in the process (loads the models lazily), the cost a freshly started server pays once
  docs[]       one warm conversion per PDF (same process, models already loaded): wall_s, cpu_s, peak_rss_mb, pages, progress events
  Markdown is written to --md-dir/<engine>/<name>.md so quality can be compared afterwards.
Nothing here imports the app (app/*): the engines are compared on their own."""
import argparse
import json
import os
import platform
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

import psutil

PROC = psutil.Process()


class PeakSampler(threading.Thread):
    """Samples this process's resident memory every 20 ms; `reset()` then `peak` give the maximum seen since the reset."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak = 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.peak = max(self.peak, PROC.memory_info().rss)
            time.sleep(0.02)

    def reset(self) -> None:
        self.peak = PROC.memory_info().rss

    def stop(self) -> None:
        self._halt.set()


def load_engine(engine: str):
    """(DocumentConverter class, version string). Same constructor call for both engines: the app's own defaults."""
    t = time.perf_counter()
    if engine == "docling":
        from docling.document_converter import DocumentConverter
        dist = "docling"
    else:
        from docling_rs import DocumentConverter
        dist = "docling-rs"
    return DocumentConverter, metadata.version(dist), time.perf_counter() - t


def convert_once(converter, path: Path, sampler: PeakSampler) -> tuple[dict, str]:
    """One conversion with timing, CPU time, peak memory and progress-event bookkeeping."""
    events = {"n": 0, "first_page_s": None}
    start = time.perf_counter()

    def on_event(event) -> None:  # both engines send an event with completed_pages / total_pages per page
        if getattr(event, "completed_pages", None) is not None:
            events["n"] += 1
            if events["first_page_s"] is None:
                events["first_page_s"] = time.perf_counter() - start

    cpu0 = time.process_time()
    sampler.reset()
    rss0 = PROC.memory_info().rss
    error = None
    markdown = ""
    pages = status = None
    try:
        result = converter.convert(str(path), progress_callback=on_event)
        status = str(getattr(result.status, "value", result.status))
        pages = len(result.document.pages)
        markdown = result.document.export_to_markdown()
    except Exception as e:  # a failed conversion is a result, not a crash of the benchmark
        error = f"{type(e).__name__}: {e}"[:300]
    wall = time.perf_counter() - start
    return {
        "name": path.name, "status": status, "error": error, "pages": pages,
        "wall_s": wall, "cpu_s": time.process_time() - cpu0,
        "rss_before_mb": rss0 / 2**20, "peak_rss_mb": sampler.peak / 2**20,
        "progress_events": events["n"], "first_page_s": events["first_page_s"], "md_chars": len(markdown),
    }, markdown


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["docling", "docling_rs"], required=True)
    ap.add_argument("--pdfs", nargs="+", required=True, help="PDF files or folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md-dir", default="spike/md")
    ap.add_argument("--passes", type=int, default=1, help="warm passes over the corpus after the cold conversion")
    ap.add_argument("--limit", type=int, help="only the first N PDFs (smoke test)")
    args = ap.parse_args()

    pdfs = sorted(p for a in args.pdfs for p in ([Path(a)] if Path(a).is_file() else Path(a).glob("*.pdf")))
    pdfs = sorted(pdfs, key=lambda p: (p.stat().st_size, p.name))[: args.limit]  # smallest first: the cold run is the cheapest file
    sampler = PeakSampler()
    sampler.start()

    cls, version, import_s = load_engine(args.engine)
    t = time.perf_counter()
    converter = cls()
    init_s = time.perf_counter() - t
    rss_after_init = PROC.memory_info().rss / 2**20

    cold, _ = convert_once(converter, pdfs[0], sampler)  # first conversion: models load lazily here
    docs, md_dir = [], Path(args.md_dir) / args.engine
    md_dir.mkdir(parents=True, exist_ok=True)
    for n in range(args.passes):
        for pdf in pdfs:
            rec, md = convert_once(converter, pdf, sampler)
            rec["pass"] = n
            docs.append(rec)
            if n == 0 and not rec["error"]:
                (md_dir / f"{pdf.stem}.md").write_text(md, encoding="utf-8")
            print(f"[{args.engine}] pass {n} {pdf.name[:40]:<40} {rec['pages']}p {rec['wall_s']:.1f}s "
                  f"peak {rec['peak_rss_mb']:.0f}MB {rec['status']}", flush=True)
    sampler.stop()

    out = {
        "engine": args.engine, "version": version, "python": platform.python_version(), "machine": platform.processor(),
        "cpu_count": os.cpu_count(), "ram_gb": psutil.virtual_memory().total / 2**30,
        "import_s": import_s, "init_s": init_s, "rss_after_init_mb": rss_after_init, "cold": cold, "docs": docs,
        "process_peak_working_set_mb": getattr(PROC.memory_info(), "peak_wset", 0) / 2**20,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
