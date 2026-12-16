# Rust in this project

Two optional pieces, both off by default. Nothing changes until you set a variable, and going back means unsetting it.

| Piece | Setting | What it is | Whose code |
|---|---|---|---|
| PDF extraction | `PDF_ENGINE=docling-rs` | [docling.rs](https://github.com/docling-project/docling.rs), a Rust port of Docling (PyPI `docling-rs`, installed with `uv sync --extra local --extra rust`) | The docling-project's; this repo only has the Python glue (`app/settings.py`, `ingest.convert()`, `app/fetch_rust_models.py`) |
| Markdown chunking | `CHUNKER=rust` | [`rust/chunker`](chunker), a PyO3 crate (installed with `uv sync --extra local --extra rust-chunker`, needs a Rust toolchain) | Written here |

## docling.rs instead of Python Docling

Measured on one machine (12 logical CPUs, 15.8 GB RAM, Windows 11, CPU only): Python Docling 2.150.0 against docling.rs 2.84.0, in clean
environments, with the app's default `DocumentConverter()` settings, over 7 PDFs and 100 pages (4 papers, an exam guide, a slide deck, a
receipt). Verdict: a switchable engine is worth having, with the limits below.

| | Python Docling | docling.rs |
|---|---|---|
| Warm throughput | 0.27 pages/s (3,689 ms/page) | 1.37 pages/s (728 ms/page): **5.1x** |
| Cold start (import, init, first conversion) | 29.2 s | 2.6 s: **11x** |
| CPU-seconds per page | 16.5 | 3.3 |
| Peak memory | 2.48 GB | 2.24 GB (about the same; no smaller instance) |
| Packages installed | 1,161 MB | 214 MB |
| Model files | about 505 MB | 705 MB for the default pipeline (`download_models()` fetches 1.46 GB, about 35 minutes) |

Per document, the speedup runs from 2.3x (one-page receipt) to 8.7x (23-page exam guide).

**Quality is the same.** Against Python Docling as the reference: headings 98% recall and precision with 100% level agreement; 15 tables at
99 to 100% token F1; word F1 99 to 100%; all 56 gold answer strings from `eval/qa.jsonl` present in both. On the app's own retrieval eval
(56 questions) dense recall@5 and MRR are identical (0.82 / 0.60), and reranked results differ by one question at recall@1 (0.70 vs 0.68).
Both engines miss the same 9 questions.

**In the running app** (a real upload through the server with `PDF_ENGINE=docling-rs`): `Patch-CLIP.pdf` took 25.2 s against 103.5 s
earlier with Python Docling. One run each, not a controlled benchmark, and both include chunking and embedding.

**Scanned (image-only) PDFs.** docling.rs does OCR with no extra setup. One page from each of 7 documents (five papers, the exam guide, a
receipt) was rendered to pixels, so it had no text layer, then converted and scored by word F1 against the original page's text:

| | Result |
|---|---|
| Mean word F1 / recall / precision | 0.93 / 0.90 / 0.96 |
| Per page F1 | 0.99 (exam guide), 0.96, 0.96, 0.95 (three papers), 0.91, 0.90 (two papers), 0.83 (receipt, a quarter of its words missed) |
| Time per page | 6.7 s on average, about 9x slower than the 0.73 s of a page with a text layer |

Typical slips are look-alike characters (`CI/CD` read as `Cl/CD`). Treat these as a best case: the pages are clean 2x renders with no noise,
skew or stains, and the reference text comes from `pypdf`, which handles some LaTeX fonts imperfectly. A real photographed or faxed scan
would score lower. Not measured here: the same pages through Python Docling's OCR, so there is no comparison between the two engines.

### Switching

```
uv sync --extra local --extra rust
python -m app.fetch_rust_models     # one-time model download, about 1.5 GB
PDF_ENGINE=docling-rs               # in .env; the default is docling
```

### What this does not show

- **Linux and Docker.** Everything was measured on Windows. The Linux wheel exists but was not tried, so speed may differ.
- **OCR on real scans.** Only clean synthetic scans of 7 pages were tried (see above), and not against Python Docling's OCR.
- **Large documents and concurrency.** The longest PDF has 26 pages, converted one at a time.
- **A small evidence base.** 100 pages and 7 documents; the gold questions cover 3 of them. Other documents could differ in tables or
  reading order.
- **Maturity.** docling.rs calls itself experimental, and not every GitHub release reaches PyPI, so the version is pinned.
- **Torch stays.** The reranker (`ragrefine[rerank]`) still needs it.

Until Linux, long documents and real scans are checked (tracked in issue #14), the default stays `docling`.

## The Rust chunker

`rust/chunker` ports the markdown chunking (split by heading, split by size, merge tiny chunks) from the LangChain splitters to Rust:
logic in [`src/split.rs`](chunker/src/split.rs), the PyO3 binding in [`src/lib.rs`](chunker/src/lib.rs). It must return the same chunks, and
`tests/test_chunker_rust.py` checks text, headings and order against the real splitters on seeded random markdown and on real converted
documents. About 5x faster than the Python path (0.8 ms against 3.7 ms for a 76k-character paper), which is a few milliseconds of an
ingest that takes tens of seconds, so it is not a speed fix; conversion is where the time goes. Built and tested on Windows with the
`windows-gnu` toolchain only; there is no Rust job in CI. See the README's "Rust chunker" section for the install and test commands.

## Reproducing the benchmark

The harness (`worker.py`, `run_bench.py`, `report.py`, `compare.py`, `ingest_md.py`, `fetch_models.py`, `make_results.py`), the raw result
tables and its own method notes were removed from the tree and are kept in git history at commit `097d125`:

```
git show 097d125:spike/README.md          # method and reproduce commands
git show 097d125:spike/RESULTS.md         # the unedited output tables behind the numbers above
git restore --source=097d125 spike/       # bring the scripts back
```

The corpus was whatever PDFs were in `docs/raw/u1` and `docs/raw/u2`, which are local files, so a rerun needs its own PDFs and gives
different numbers.
