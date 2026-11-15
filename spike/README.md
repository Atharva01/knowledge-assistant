# docling.rs spike

Question: can docling.rs (a Rust port of Docling with a PyO3 Python package) replace Python Docling for PDF extraction here,
without hurting retrieval?

- [REPORT.md](REPORT.md): the verdict, the numbers that matter, and what the spike does not show. Start here.
- [RESULTS.md](RESULTS.md): the unedited output of the scripts below (every table), so the report's numbers can be checked.

## What was measured

| Layer | Script | Metrics |
|---|---|---|
| Performance | `worker.py`, `run_bench.py`, `report.py` | Warm pages/s and ms/page, cold start (import + init + first conversion), CPU-seconds per page, cores busy, peak resident memory (sampled every 20 ms), run-to-run noise, install footprint |
| Extraction quality | `compare.py` | Heading recall/precision/level agreement, table count and cell F1, word F1, length ratio, References section, and whether the strings `eval/qa.jsonl` needs are present in the markdown |
| Retrieval | `ingest_md.py` + `python -m eval.run --owner ...` | Recall@1/3/5 and MRR, dense and reranked, per engine |

## Method

- Each engine runs in its own clean virtual environment (`spike/.venv-py`, `spike/.venv-rs`), as a fresh process per run, at the
  versions in REPORT.md. Both use the app's default `DocumentConverter()` settings.
- Runs alternate (python, rust, rust, python, python, rust) so slow drift on the machine hits both alike; one conversion at a time.
- Per process: a cold conversion first (models load), then one warm pass over the corpus. Python Docling's models were already in
  the Hugging Face cache, so its cold start excludes downloading.
- Retrieval uses two throwaway users (`pydocling`, `rsdocling`) in an isolated `DATA_DIR=spike/data`; the app's real database and
  Chroma store are never touched. Only the PDF-to-markdown step differs: chunking and embedding are the app's own.

## Reproduce

```
uv venv spike/.venv-py --python 3.13 && VIRTUAL_ENV=spike/.venv-py uv pip install docling==2.150.0 psutil
uv venv spike/.venv-rs --python 3.13 && VIRTUAL_ENV=spike/.venv-rs uv pip install docling-rs psutil
spike/.venv-rs/Scripts/python spike/fetch_models.py      # about 1.5 GB, took about 35 minutes
python spike/run_bench.py --runs 3                       # about 25 minutes, needs about 3 GB of free RAM
python spike/report.py                                   # performance tables
python spike/compare.py                                  # extraction quality
python spike/ingest_md.py                                # needs Ollama with nomic-embed-text
DATA_DIR=spike/data python -m eval.run --owner pydocling
DATA_DIR=spike/data python -m eval.run --owner rsdocling
python spike/make_results.py                             # rebuild RESULTS.md
```

On Linux use `bin/python` instead of `Scripts/python.exe` (edit `PY` in `run_bench.py`). The corpus is whatever PDFs are in
`docs/raw/u1` and `docs/raw/u2`, which are local files and not in the repository, so a rerun needs its own PDFs and will give
different numbers.

## Files

`worker.py` measures one engine in one process; `run_bench.py` runs the alternating schedule; `report.py` aggregates;
`compare.py` diffs the two markdown sets; `ingest_md.py` indexes them for the retrieval eval; `fetch_models.py` downloads the
docling.rs models; `make_results.py` assembles RESULTS.md. Environments, raw JSON, markdown and the data folder are gitignored.
