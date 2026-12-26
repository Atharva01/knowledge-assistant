<div align="center">

# Knowledge Assistant

**Ask questions about your own research PDFs and get answers that cite the exact file and section.**

Every user gets a private library, and a tool-using agent reads across papers to synthesize grounded answers.

[![Python](https://img.shields.io/badge/Python-uv-3776AB?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/) [![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/) [![Vector DB](https://img.shields.io/badge/Vectors-Qdrant%20%7C%20Chroma-DC244C)](https://qdrant.tech/) [![Docker](https://img.shields.io/badge/Deploy-Docker%20%7C%20Railway-2496ED?logo=docker&logoColor=white)](docs/deploy-railway.md)

[Features](#-what-it-does) · [Architecture](#-architecture) · [Results](#-results) · [Quick Start](#-quick-start) · [Providers](#-providers) · [Docs](#-docs)

<br />

<img src="docs/assets/ui-chat-answer.png" alt="Answer with the agent's steps and citations (local run)" width="100%" />

<sub><em>Local run: DeepSeek <code>deepseek-v4-flash</code> for answers, Sarvam embeddings, no reranker.</em></sub>

</div>

---

## ✨ What it does

- **🔒 Private PDF libraries** — Upload your own PDFs into an isolated account. Nothing is shared between users.
- **💬 Plain-language Q&A** — A tool-using agent searches, reads relevant sections, and cites its sources.
- **📚 Cross-paper synthesis** — Inspects document outlines, reads full sections, and greps across files to compare findings.

---

## 🏗 Architecture

![System architecture](docs/assets/system-architecture.png)

> Need more detail? View the **[detailed system diagram](docs/assets/system-architecture-detailed.png)** with a label on every connection.

| Layer | Implementation |
| :--- | :--- |
| **Ingest** | [docling.rs](https://pypi.org/project/docling-rs/) converts PDFs to Markdown (~5x faster per page and ~11x faster cold start than Docling; measured on 7 PDFs on a local Windows PC). |
| **Chunking** | Splits by heading, then by size, and merges tiny pieces. Optional Rust port is ~5x faster. |
| **Embeddings** | Hosted via Voyage (`voyage-4-lite`) or Sarvam (`embeddinggemma-2`). **No GPU required.** |
| **Vector store** | Qdrant Cloud in production, Chroma locally. One collection per user so searches only see the owner's documents. |
| **Retrieval** | Vector search + BM25 merged by rank, then Voyage `rerank-2.5-lite` keeps the top 5. |
| **Agent** | LangGraph loop with 6 read-only tools. Streams to the browser as AG-UI events over SSE. |
| **Answers** | DeepSeek or Sarvam (`sarvam-105b`), configured in `.env`, with an optional model picker in the UI. |
| **API & UI** | FastAPI serving a plain static page. **No frontend build step.** |
| **Auth & limits** | JWT login with rotating refresh cookies, per-user daily quotas, per-IP rate limits, and sign-up modes (`open`, `approval`, `off`). Optional Google sign-in (off by default). |
| **Storage** | SQLite with Alembic migrations for users, threads, documents, and runs. |
| **Observability** | Saves every agent run with its steps and citation checks. Optional Phoenix traces, JSON logs, and Prometheus metrics. |
| **Deploy** | Docker image on Railway *(invite-only, currently under testing)*. |

### How the agent answers a question

![The agent loop](docs/assets/agent-loop.png)

---

## 📊 Results

Evaluated on [QASPER](https://allenai.org/data/qasper): **40 papers, 149 questions** — measuring recall of the right chunk in the top 5 (`recall@5`).

**Recall@5 by configuration**

![Recall@5 by configuration](docs/assets/recall-by-config.png)

**What each retrieval stage adds** (single paper)

![What each retrieval stage adds (recall@5, within one paper)](docs/assets/rag-pipeline.png)

- **Reranking makes a big difference** — Within a single paper, `recall@5` jumps from **0.65 → 0.77**.
- **Hybrid search matches dense within noise** — **0.67 vs. 0.65**; kept enabled to catch exact matches like codes and dataset names.
- **Cross-paper search is much harder** — **0.36** for dense search across all 40 papers, as the target chunk often lives in another document.
- **Retrieval only** — Answer quality is not yet measured. See **[docs/evaluation.md](docs/evaluation.md)** for full tables, setup, and limits.

<br />

<img src="docs/assets/ui-library.png" alt="Your library" width="100%" />

---

## 🚀 Quick start

Every model call goes to a hosted provider, so nothing else needs to run locally.

```bash
uv sync

# Configure providers & auth
cat << EOF > .env
DEEPSEEK_API_KEY=...
VOYAGE_API_KEY=...
EMBED_PROVIDER=voyage
RERANK_PROVIDER=voyage
JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
EOF

# Create your first user (prompts for a password)
python -m backend.create_user alice

# Start the server (single worker only)
uvicorn backend.main:app
```

Open `http://localhost:8000`, log in, and upload a PDF.

---

## 🔌 Providers

Pick each one in `.env`.

| Part | Setting | Options |
| :--- | :--- | :--- |
| Embeddings | `EMBED_PROVIDER` | `voyage`, `sarvam` |
| Reranker | `RERANK_PROVIDER` | `voyage`, `none` |
| Answers | `LLM_PROVIDER` | `deepseek`, `sarvam` |
| Vectors | `VECTOR_BACKEND` | `qdrant`, `chroma` (default) |

`ollama`, a local reranker and `nvidia` are also accepted for testing. NVIDIA's free endpoints forbid production use and private data, so use public papers only.

---

## 📖 Docs

- [Deploying on Railway](docs/deploy-railway.md)
- [Evaluation and tests](docs/evaluation.md)
- [Reference: API, databases, traces, logs, metrics](docs/reference.md)
- [Why it is built this way](docs/DECISIONS.md)

---

## 👤 Author

Built by **Atharva Dharmadhikari** · [GitHub](https://github.com/Atharva01)
