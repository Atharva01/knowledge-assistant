# Qdrant: results (Q5)

Question: does the app give the same answers on Qdrant as on Chroma? Short answer: yes, on this data.

## Setup

- Data: a copy of the real library of one user (214 chunks, 7 PDFs). Chroma was read from the copy. Qdrant got the same data from `python -m backend.migrate_to_qdrant`.
- Qdrant: `qdrant/qdrant:v1.20.2` in Docker on the same Windows machine, REST over HTTP, API key on.
- Embeddings: Ollama `nomic-embed-text:v1.5`. Reranker: the app's default.
- Same code, same questions. Only `VECTOR_BACKEND` changed.

## Retrieval (`python -m eval.run`, 56 questions, no LLM)

| Backend | Config | R@1 | R@3 | R@5 | MRR | p50 ms | p95 ms | Misses at k=5 |
|---|---|---|---|---|---|---|---|---|
| Chroma | dense | 0.46 | 0.71 | 0.79 | 0.60 | 37 | 80 | 12 |
| Qdrant | dense | 0.46 | 0.71 | 0.79 | 0.60 | 73 | 106 | 12 |
| Chroma | rerank | 0.66 | 0.80 | 0.86 | 0.75 | 244 | 310 | 8 |
| Qdrant | rerank | 0.66 | 0.80 | 0.86 | 0.75 | 278 | 420 | 8 |

Quality is identical. Qdrant is about 36 ms slower per search (the HTTP call). That is small next to the reranker and the LLM.

## Agent on cross-paper questions (`eval.agent_run`, 8 questions, DeepSeek)

| Backend | Correct | p50 | p95 | Tool calls per question | Tokens in/out per question |
|---|---|---|---|---|---|
| Chroma | 8/8 | 5.3 s | 7.9 s | 3.0 | 10996 / 543 |
| Qdrant | 8/8 | 6.0 s | 10.6 s | 3.2 | 14274 / 626 |

The same questions are right on both. The agent chose different tools in some runs, and token use differs. The model is not deterministic, and 8 questions is too few to say that Qdrant costs more tokens. Treat the token difference as noise until a larger run shows otherwise.

## Findings

- **Bug found and fixed here:** `get_embeddings()` built a new Ollama client on every call. The Qdrant store calls it on every search, so each search paid a new HTTP connection: dense p50 was 507 ms. Chroma keeps one client, so it never showed. The function is now cached (one client per process): 507 ms became 73 ms. Chroma was not affected.
- Stored vectors and search order match too (Q4: 30 queries, same order, largest distance difference 1.1e-06).

## Not covered

- Library size: 214 chunks. Speed at tens of thousands of chunks is not measured.
- Eval is one user's papers. The answer check is a strict text match, not a judge.
- Single process only. Several app processes at once is the next step, not tested here (see the PR for what still blocks it).
- Memory use on the small AWS instance, and `terraform apply`.
