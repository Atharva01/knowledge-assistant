# Evaluation and tests

Retrieval quality is measured on [QASPER](https://allenai.org/data/qasper) (Dasigi et al. 2021, CC BY 4.0): questions that people wrote about NLP papers, each with the paragraphs that answer it marked as evidence. This is a general-domain benchmark, not tuned to this project's own documents.

**Setup**

- **Corpus:** 40 papers (downloaded from arXiv, parsed with docling.rs by the normal ingest path) giving 1,342 chunks.
- **Questions:** 149 answerable questions with a written answer, in [eval/qasper.jsonl](../eval/qasper.jsonl). Another 19 unanswerable ones are in [eval/qasper_unanswerable.jsonl](../eval/qasper_unanswerable.jsonl); they are not used by the retrieval numbers.
- **Labels:** a chunk counts as correct when at least half of the 4-word runs of a QASPER evidence paragraph appear in it and it holds the answer text. The sampler and labeller are [eval/qasper.py](../eval/qasper.py) and make no model calls. 17 of the 149 labels overlap less than 75% and have not been reviewed by hand.
- **Models:** all NVIDIA NIM free endpoints (`nemotron-3.5-embed-1b`, 2048 dims; `nemotron-3.5-rerank-8b`), chosen so the whole run cost nothing, except the two library-wide reranked rows (†, see below). Production uses Voyage, so absolute numbers will differ.
- **Metrics:** recall@k (is a correct chunk in the top k?), MRR, and latency of the retrieval call alone (no LLM). The pool is 30 candidates and the reranker keeps the top 5.
- **Configs:** `dense` (vector only), `bm25` (keyword only), `hybrid` (vector + BM25, rank fusion), `rerank` (dense, then reranker) and `hyb+rerank` (what production runs: `HYBRID_SEARCH` is on by default).

**Results, searching inside the question's own paper** (149 questions; no reranker fallbacks)

| Config | R@1 | R@3 | R@5 | R@10 | MRR | p50 / p95 latency |
|---|---|---|---|---|---|---|
| dense | 0.32 | 0.57 | 0.65 | 0.85 | 0.49 | 205 / 364 ms |
| bm25 | 0.17 | 0.40 | 0.57 | 0.77 | 0.34 | 5 / 9 ms |
| hybrid | 0.32 | 0.56 | 0.67 | 0.85 | 0.48 | 247 / 383 ms |
| **rerank** | **0.37** | **0.64** | **0.77** | **0.92** | **0.55** | 2,376 / 14,157 ms |
| hyb+rerank | 0.37 | 0.64 | 0.77 | 0.92 | 0.55 | 3,889 / 18,058 ms |

**Results, searching all 40 papers at once** (the library-wide case)

| Config | R@1 | R@3 | R@5 | R@10 | MRR | p50 / p95 latency |
|---|---|---|---|---|---|---|
| dense | 0.15 | 0.26 | 0.36 | 0.50 | 0.25 | 217 / 485 ms |
| bm25 | 0.08 | 0.15 | 0.19 | 0.36 | 0.15 | 4 / 5 ms |
| hybrid | 0.15 | 0.29 | 0.35 | 0.47 | 0.25 | 214 / 346 ms |
| rerank † | 0.16 | 0.34 | 0.40 | 0.49 | 0.27 | 440 / 717 ms |
| hyb+rerank † | 0.17 | 0.35 | 0.44 | 0.54 | 0.29 | 448 / 577 ms |

† Measured later with **Sarvam `embeddinggemma-2` (768 dims) for the dense search and Voyage `rerank-2.5-lite` for reranking** (0 fallbacks over 298 rerank calls), because NVIDIA's hosted embedding and rerank endpoints went into a `DEGRADED` state and refused every call. The other rows use NVIDIA's embeddings, so the † rows are **not a like-for-like comparison** with them: part of the gain over `dense` may come from the different embedding model. Their latency is Voyage on a paid account from a PC, not NVIDIA's free tier.

**What the numbers say**

- **The reranker is the one change that clearly helps.** Inside a paper it adds 12 points of R@5 (0.65 to 0.77) and 6 of MRR over dense search. It also costs 2 to 14 seconds per question on this free endpoint, which is why the latency is shown next to the quality.
- **Hybrid search did not help here.** BM25 alone is weak on QASPER (R@5 0.57 against 0.65 for dense) because the questions are natural language with few exact terms, and fusing it with dense search matches dense within noise (0.67 against 0.65). It stays on by default (`HYBRID_SEARCH=true`) for exact terms such as codes and dataset names, which this set does not test; `HYBRID_SEARCH=false` removes it.
- **Searching the whole library is much harder than searching one paper.** Dense R@5 falls from 0.65 to 0.36. The cause is mostly the questions: many assume the paper is known ("How large is their data set?"), so with 40 papers mixed together the right answer sits in another paper's chunks. In the library-wide run, 70 of the 96 questions missed at rank 5 had a top-1 chunk from the wrong paper. The agent's `search_documents` tool accepts a `source` filter for this reason; the automatic prefetch search before each question does not use one.
- **A reranker also helps across the whole library, but less, and the comparison is not clean.** The † rows reach R@5 0.40 and 0.44 against 0.36 for dense, still far below the 0.77 inside a paper: reranking cannot recover a passage the first stage never retrieved from the right paper.
- **A pool of 30 is enough.** With the paper known, dense R@30 is 0.99, so the reranker is not starved of candidates; with the whole library it is 0.66, which is a retrieval problem, not a reranking one.

**Limits.** These are retrieval results only; answer quality (groundedness, citations) is not measured, so there is still no judge model and no threshold. One reranker, one embedding model and 149 questions: differences of two or three points (for example hybrid against dense) are noise. Labels come from overlap with QASPER's evidence paragraphs and can miss other chunks that also answer the question. The latency figures are from a PC calling NVIDIA's free tier, not from the deployment. The two library-wide reranked rows use a different embedding model and reranker from the rest of the table (see †), because NVIDIA's hosted endpoints went into a `DEGRADED` state mid-run; the ones inside a paper were measured before that.

**Rerank failures are counted, not hidden.** NVIDIA's free reranker screens requests for unsafe content and rejects a whole batch (HTTP 422) when one passage trips it. The production code keeps the order it had (the fused order with hybrid search on, otherwise the dense order) when a rerank call fails, so unnoticed this looks like a worse reranker. The eval runner splits a rejected batch until the one passage is alone and puts it last, and reports `fallbacks=` per row (0 in every row above). Voyage has no such screen.

**Reproduce**

```
python -m eval.qasper_run fetch  --pdfs data/qasper-pdfs           # about 40 PDFs from arXiv, 2 s apart
python -m eval.qasper_run ingest --pdfs data/qasper-pdfs --owner qasperuser
python -m eval.qasper_run run    --owner qasperuser [--limit 5]    # both tables, plus request and token counts
#   --configs rerank,hyb+rerank --scopes library-wide   run only some rows; answered questions are saved, so a crash resumes
```

Run it with the NVIDIA providers above and a separate `DATA_DIR` (2048-dim vectors). The same steps run on the deployed stack (Railway, Qdrant Cloud) as described in [docs/eval-railway.md](eval-railway.md). Use public papers only: NVIDIA's free endpoints must not receive private documents.

## Tests and evals

```
pytest                       # offline unit tests
pytest -m integration        # real Ollama / DeepSeek
python -m eval.run --owner <username>        # retrieval on your own library: recall, MRR, latency
python -m eval.qasper_run run --owner <user> # retrieval on QASPER, see Evaluation
python -m eval.agent_run --owner <username>  # answers: agent vs one-shot (calls DeepSeek)
```

Experiment results: [RETRIEVAL_EXPERIMENTS.md](../RETRIEVAL_EXPERIMENTS.md).
