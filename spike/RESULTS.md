# Raw results

Generated 2026-11-15 by `spike/make_results.py` from the scripts' own output. Nothing here is edited by hand.
Interpretation and caveats are in [REPORT.md](REPORT.md).

## Performance (`report.py`)

Machine: 12 logical CPUs, 15.8 GB RAM, Python 3.13.5; Python Docling 2.150.0 (3 runs), docling.rs 2.84.0 (3 runs)

## Headline

| engine | pages/s warm (range) | ms/page | cold start s (range) | import / init / first convert s | peak RSS MB | cores used | cpu-s/page | failed |
|---|---|---|---|---|---|---|---|---|
| Python Docling | 0.27 (0.27-0.29) | 3689 | 29.2 (15.78-31.67) | 5.0 / 0.2 / 20.0 | 2539 (2.48 GB) | 4.5 | 16.47 | 0 |
| docling.rs | 1.37 (1.32-1.43) | 728 | 2.6 (2.21-7.39) | 1.2 / 0.0 / 1.5 | 2294 (2.24 GB) | 4.5 | 3.26 | 0 |

Warm throughput: docling.rs is 5.07x Python Docling. Cold start: 11.07x faster. Peak memory: 0.90x of Python Docling's.

## Per document (warm, median over runs)

| document | pages | py s | rs s | speedup | ms/page py / rs | peak RSS MB py / rs |
|---|---|---|---|---|---|---|
| 1802.10508v1.pdf | 11 | 42.4 | 10.6 | 4.00x | 3855 / 965 | 1892 / 2197 |
| 2603.05413v1.pdf | 13 | 43.1 | 12.3 | 3.52x | 3315 / 942 | 1952 / 2249 |
| AWS-Certified-Machine-Learning-Enginee | 23 | 112.0 | 12.9 | 8.67x | 4871 / 562 | 2150 / 1855 |
| CXR-CML.pdf | 10 | 32.2 | 9.0 | 3.59x | 3223 / 897 | 1914 / 2006 |
| Review of Zero-Shot and Few-Shot AI Al | 16 | 50.3 | 12.5 | 4.02x | 3143 / 782 | 2183 / 2294 |
| Speech Enhancement - Module 6.pdf | 26 | 79.2 | 14.1 | 5.60x | 3044 / 544 | 2539 / 1930 |
| receipt.pdf | 1 | 3.0 | 1.3 | 2.33x | 3035 / 1304 | 1189 / 403 |

Geometric-mean speedup over 7 documents: 4.20x (min 2.33x, max 8.67x)

## Run-to-run noise (total warm seconds per run)

| engine | runs | seconds per run | coefficient of variation |
|---|---|---|---|
| Python Docling | 3 | 369, 372, 344 | 3.5% |
| docling.rs | 3 | 76, 73, 70 | 3.2% |

## Install footprint (clean environment, MB)

| engine | site-packages | model files | total |
|---|---|---|---|
| Python Docling | 1161 | 505 | 1666 |
| docling.rs | 214 | 1463 | 1677 |

Model files for Python Docling are the Hugging Face cache entries for docling / ds4sd / rapidocr on this machine (approximate).

## Extraction quality (`compare.py`)

| document | headings py / rs | heading recall | precision | level agree | tables py / rs | table F1 | text F1 | length rs/py | references py / rs |
|---|---|---|---|---|---|---|---|---|---|
| 1802.10508v1 | 10 / 10 | 100% | 100% | 100% | 4 / 4 | 99% | 100% | 1.00 | 3793 / 3793 |
| 2603.05413v1 | 28 / 28 | 100% | 100% | 100% | 5 / 5 | 100% | 100% | 1.00 | 3534 / 3535 |
| AWS-Certified-Machine-Learning-Eng | 75 / 75 | 100% | 100% | 100% | 0 / 0 | 100% | 100% | 1.00 | - / - |
| CXR-CML | 9 / 7 | 88% | 100% | 100% | 3 / 3 | 100% | 100% | 1.00 | 6938 / 6893 |
| Review of Zero-Shot and Few-Shot A | 11 / 11 | 100% | 100% | 100% | 3 / 3 | 100% | 100% | 1.00 | 19719 / 19719 |
| Speech Enhancement - Module 6 | 29 / 30 | 100% | 85% | 100% | 0 / 0 | 100% | 99% | 1.02 | - / - |
| receipt | 1 / 1 | 100% | 100% | 100% | 0 / 0 | 100% | 100% | 1.00 | - / - |

Mean over 7 documents: heading recall 98%, precision 98%, level agreement 100%, table F1 100%, text F1 100%

## Gold strings from eval/qa.jsonl present in the markdown

| source | questions | py has all | rs has all | rs lost (py had) | rs gained |
|---|---|---|---|---|---|
| 1802.10508v1 | 24 | 24 | 24 | 0 | 0 |
| 2603.05413v1 | 28 | 28 | 28 | 0 | 0 |
| receipt | 4 | 4 | 4 | 0 | 0 |

All gold questions: Python Docling keeps the answer text for 56/56, docling.rs for 56/56.

## Retrieval (`eval.run`, 56 questions)

Python Docling markdown (user `pydocling`):

```
56 questions | corpus: 179 chunks from 7 docs
config        R@1    R@3    R@5    MRR   p50ms   p95ms
------------------------------------------------------
dense        0.45   0.73   0.82   0.60      44      70
rerank       0.70   0.80   0.84   0.77     284     317
```

docling.rs markdown (user `rsdocling`):

```
56 questions | corpus: 180 chunks from 7 docs
config        R@1    R@3    R@5    MRR   p50ms   p95ms
------------------------------------------------------
dense        0.45   0.73   0.82   0.60      47      64
rerank       0.68   0.80   0.84   0.76     297     321
```
