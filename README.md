# Knowledge Assistant

Ask questions about your own research PDFs and get answers that cite the file and section they came from.
Every user has a private library, and a tool-using agent reads across papers.

![Answer with the agent's steps and citations (local run)](docs/assets/ui-chat-answer.png)

*A local run: DeepSeek `deepseek-v4-flash` for answers, Sarvam embeddings, no reranker.*

## What it does

- **Upload PDFs.** Each user gets a private library. Nothing is shared between accounts.
- **Ask in plain language.** An agent searches, reads sections and cites its sources.
- **Compare across papers.** It can open an outline, read a section or grep a document.

## Architecture

![System architecture](docs/assets/system-architecture.png)

[Detailed diagram](docs/assets/system-architecture-detailed.png), with a label on every connection.

| Part | What it does |
|---|---|
| **Ingest** | [docling.rs](https://pypi.org/project/docling-rs/) turns a PDF into markdown. About 5x faster per page and 11x faster cold start than Docling (7 PDFs, measured on a local Windows PC). |
| **Chunking** | Splits by heading, then by size, and merges tiny pieces. An optional Rust port is about 5x faster. |
| **Embeddings** | Hosted: Voyage `voyage-4-lite` or Sarvam `embeddinggemma-2`. The server needs no GPU. |
| **Vector store** | Qdrant Cloud in production, Chroma locally. One collection per user, so a search only sees its owner's documents. |
| **Retrieval** | Vector search and BM25 merged by rank, then Voyage `rerank-2.5-lite` keeps the top 5. |
| **Agent** | LangGraph loop with six read-only tools. Streams to the page as AG-UI events over SSE. |
| **Answers** | DeepSeek or Sarvam (`sarvam-105b`), chosen in `.env`. An optional model picker is in the UI. |
| **API and UI** | FastAPI serving a plain static page. No build step. |
| **Auth and limits** | JWT login with a rotating refresh cookie, per-user daily quotas, per-address rate limits, and sign-up modes `open`, `approval` or `off`. Optional Google sign-in, off by default. |
| **Storage** | SQLite with Alembic migrations for users, threads, documents and runs. |
| **Observability** | Every agent run is saved with its steps and citation checks. Optional Phoenix traces, JSON logs and Prometheus metrics. |
| **Deploy** | Docker image on Railway, invite-only and still under testing. Terraform for a single AWS server is written but has never been applied. |

The agent answers a question like this:

![The agent loop](docs/assets/agent-loop.png)

[Detailed diagram](docs/assets/agent-loop-detailed.png), with the tool names and limits.

## Results

Retrieval on [QASPER](https://allenai.org/data/qasper): 40 papers, 149 questions, recall of the right chunk in the top 5.

![Recall@5 by configuration](docs/assets/recall-by-config.png)

![What each retrieval stage adds (recall@5, within one paper)](docs/assets/rag-pipeline.png)

- **The reranker helps.** Inside a paper, recall@5 goes from 0.65 to 0.77.
- **Hybrid search matches dense search within noise** (0.67 against 0.65). It stays on for exact terms such as codes and dataset names.
- **Searching all 40 papers is much harder** (0.36 for dense). The right chunk is often in another paper.
- **Retrieval only.** Answer quality is not measured yet. Full tables, setup and limits: [docs/evaluation.md](docs/evaluation.md).

![Your library](docs/assets/ui-library.png)

## Quick start

```
uv sync
echo DEEPSEEK_API_KEY=... > .env                # answers
echo VOYAGE_API_KEY=...  >> .env                # embeddings and reranking
echo EMBED_PROVIDER=voyage >> .env
echo RERANK_PROVIDER=voyage >> .env
echo JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))") >> .env
python -m backend.create_user alice             # prompts for a password
uvicorn backend.main:app                        # one worker only
```

Open `http://localhost:8000`, log in and upload a PDF. Every model call goes to a hosted provider, so nothing else needs to run.
Providers, quotas, the API and the database layout are in [docs/reference.md](docs/reference.md).

## Providers

Pick each one in `.env`.

| Part | Setting | Options |
|---|---|---|
| Embeddings | `EMBED_PROVIDER` | `voyage`, `sarvam` |
| Reranker | `RERANK_PROVIDER` | `voyage`, `none` |
| Answers | `LLM_PROVIDER` | `deepseek`, `sarvam` |
| Vectors | `VECTOR_BACKEND` | `qdrant`, `chroma` (default) |

`ollama`, a local reranker and `nvidia` are also accepted for testing. NVIDIA's free endpoints forbid production use and private data, so use public papers only.

## Docs

- [Deploying on Railway](docs/deploy-railway.md)
- [Evaluation and tests](docs/evaluation.md)
- [Reference: API, databases, traces, logs, metrics](docs/reference.md)
- [Why it is built this way](docs/DECISIONS.md)

## Limits

- Answer quality (groundedness, citations) is not measured, so there are no recorded thresholds.
- The Docker image is built and run by Railway but has never been run on the development PC.
- The Terraform has never been applied.
- The agent has no write tools, sub-agents or MCP server. One server and one ingest worker, so no scaling out.
