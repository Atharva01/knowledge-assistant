# Spike: docling.rs instead of Python Docling for PDF extraction

Measured 2026-11-15 on one machine: 12 logical CPUs (i5-11400H), 15.8 GB RAM, Windows 11, CPU only, Python 3.13.5.
Python Docling 2.150.0 (torch 2.15.0+cpu), docling.rs 2.84.0 (PyPI `docling-rs`, ONNX Runtime, no torch). Both in clean virtual
environments, both with the app's own default `DocumentConverter()` settings. Corpus: 7 PDFs, 100 pages (4 papers, an exam
guide, a slide deck, a receipt). Reproduce: `python spike/run_bench.py --runs 3`, `spike/report.py`, `spike/compare.py`,
`spike/ingest_md.py` then `DATA_DIR=spike/data python -m eval.run --owner pydocling|rsdocling`.

## Verdict: GO for a switchable engine (`PDF_ENGINE=docling|docling-rs`), with the limits below

| Criterion (set before measuring) | Result | Pass |
|---|---|---|
| Failed conversions: 0 | 0 of 21 (+3 cold) per engine | yes |
| Headings found vs Python Docling >= 95% | 98% recall, 98% precision, 100% level agreement | yes |
| R@5 no worse than one question (0.02) | 0.84 vs 0.84 (reranked), 0.82 vs 0.82 (dense) | yes |
| MRR within 0.03 | 0.76 vs 0.77 (reranked), 0.60 vs 0.60 (dense) | yes |
| 2x faster or 30% less memory | 5.1x warm, 11x cold start; memory 0.90x (not a gain) | yes (speed) |

## Performance (3 fresh processes per engine, alternating order)

| | Python Docling | docling.rs |
|---|---|---|
| Warm throughput, pages/s (range) | 0.27 (0.27-0.29) | 1.37 (1.32-1.43) |
| ms per page | 3689 | 728 |
| Whole corpus, seconds per pass | 369, 372, 344 | 76, 73, 70 |
| Cold start: import + init + first conversion (median, range) | 29.2 s (15.8-31.7) | 2.6 s (2.2-7.4) |
| Peak resident memory | 2.48 GB | 2.24 GB |
| Memory after init | 322 MB | 96 MB |
| CPU-seconds per page | 16.5 | 3.3 |
| Cores busy during a conversion | 4.5 | 4.5 |
| Run-to-run noise (coefficient of variation) | 3.5% | 3.2% |

Per document, docling.rs speedup: 2.3x (receipt, 1 page) to 8.7x (23-page exam guide); geometric mean 4.2x. It does the same
work with about 5x less CPU time; it uses the same number of cores, just for much less time. Peak memory is about the same
(2 to 2.5 GB), so it does not make the instance smaller; the receipt is the only case with a big difference (0.4 vs 1.2 GB).

## Install footprint (clean environments)

| | Python Docling | docling.rs |
|---|---|---|
| Packages (site-packages) | 1161 MB | 214 MB |
| Model files, default pipeline | about 505 MB (Hugging Face cache, approximate) | 705 MB |
| Model files, everything `download_models()` fetches | n/a | 1463 MB (adds optional code/formula/picture models) |

`download_models()` takes about 35 minutes on this connection and fetches about 1.5 GB, not the advertised ~700 MB, because it
includes optional enrichment models the default pipeline does not use. The app's torch dependency does not go away yet: the
reranker (`ragrefine[rerank]`) still needs it.

## Output quality (Python Docling is the reference)

| | Result |
|---|---|
| Headings | 98% recall and precision, level agreement 100% |
| Tables | 15 compared, token F1 99-100% |
| Text | word F1 99-100%, length ratio 1.00 (1.02 for the slide deck) |
| References section | same length within 0.7% (CXR-CML: 6938 vs 6893 chars) |
| Gold answer strings from `eval/qa.jsonl` present in the markdown | 56/56 for both |
| Chunks produced by the app's own chunker | 179 vs 180 |

The only heading differences: Python Docling turned a running page header ("2 R. Madhipati et al.") into two headings in
CXR-CML, which docling.rs did not; docling.rs found two section headings in the slide deck ("Signal Independent Beamformers",
"Maximum Directivity Beamformer") that Python Docling left as plain text. Neither is a loss.

## Retrieval (the existing eval, 56 questions, isolated per-engine libraries)

| | Python Docling | docling.rs |
|---|---|---|
| Dense R@1 / R@3 / R@5 / MRR | 0.45 / 0.73 / 0.82 / 0.60 | 0.45 / 0.73 / 0.82 / 0.60 |
| Reranked R@1 / R@3 / R@5 / MRR | 0.70 / 0.80 / 0.84 / 0.77 | 0.68 / 0.80 / 0.84 / 0.76 |

One question is 0.018, so the 0.70 vs 0.68 at R@1 is one question. Both engines miss the same 9 questions at k=5.

## What this does NOT show

- **Linux and Docker:** everything was measured on Windows. The Linux wheel exists but was not tried; speed may differ.
- **Scanned and image-only PDFs (OCR path):** every PDF here has a text layer. OCR quality and speed are untested, and this is the
  riskiest gap.
- **Large documents and concurrency:** the longest PDF is 26 pages; one conversion at a time.
- **Small evidence base:** 100 pages, 7 documents; the gold questions cover 3 of them (56 questions).
- **Maturity:** docling.rs calls itself experimental; not every GitHub release reaches PyPI. Pin the version.
- **Parity is measured, not guaranteed:** other documents could differ in tables or reading order.

## Recommended next steps

1. Add `PDF_ENGINE` (default stays Python Docling) with an adapter for the progress event in `app/ingest.py`; keep both so rollback is one setting.
2. Test the OCR path on 3 to 5 scanned PDFs, and run the same benchmark inside the Linux container before making docling.rs the default.
3. Only then consider the Rust chunker and the ONNX reranker (the plan's stages B and C).
