# rag-one-shot

RAG over research PDFs, with per-user libraries and a tool-using agent on top.

```
PDF -> docling.rs -> markdown -> chunks -> embeddings -> vector store -> hybrid search (vector + BM25, fused by rank) -> rerank -> answer
```

Every model call can run on a hosted provider, so the server needs no GPU. Pick each one in `.env`:

| Part | Hosted (production) | Local |
|---|---|---|
| Embeddings (`EMBED_PROVIDER`) | `voyage` (`voyage-4-lite`, 1024 dims), `sarvam` (`embeddinggemma-2`, 768) | `ollama` (`nomic-embed-text:v1.5`, 768) |
| Reranker (`RERANK_PROVIDER`) | `voyage` (`rerank-2.5-lite`) | `local` (TinyBERT cross-encoder, needs torch) |
| Answers (`LLM_PROVIDER`) | `deepseek`, `sarvam` (`sarvam-105b`) | none |
| Vectors (`VECTOR_BACKEND`) | `qdrant` (Qdrant Cloud) | `chroma` (default) |
| Database | SQLite (`app.db`) | same |

`nvidia` is also accepted for all three model parts, for **testing only** (see the NVIDIA note at the end). An agent (LangChain + LangGraph) with read-only document tools sits on top and is served over AG-UI. How well retrieval works is measured in [Evaluation](#evaluation). Deployment is described in [docs/deploy-railway.md](docs/deploy-railway.md).

## Run

```
uv sync --extra local
ollama pull nomic-embed-text:v1.5          # embeddings
echo DEEPSEEK_API_KEY=... > .env          # answers
echo JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))") >> .env  # signs login tokens; the server refuses to start without it
python -m app.ingest docs/raw/paper.pdf   # command-line ingest into the legacy shared collection (users upload in the page instead)
python -m backend.create_user alice       # create an account from the command line 
uvicorn backend.main:app                  # one worker only (models in memory, Chroma has one writer, a starting process fails the unfinished upload jobs it finds)
```

Embeddings come from Ollama by default. `EMBED_PROVIDER=sarvam` in `.env` (with `SARVAM_API_KEY`) switches to Sarvam's hosted `embeddinggemma-2` through its OpenAI-compatible API, billed per input token. Both models return 768 dimensions, but they are different vector spaces: after switching, the documents must be re-ingested (delete the collection and upload them again), or searches compare vectors that mean different things.

Answers come from DeepSeek by default. `LLM_PROVIDER=sarvam` (also `SARVAM_API_KEY`) switches the one-shot and agent models to `sarvam-105b` (override with `LLM_MODEL`).

Sign-up on the login page is open: pick a username and password (the username is the only identity and is unique, case-insensitive). Every chat spends your LLM credits, so for a public deployment set `REGISTRATION_MODE` in `.env`: `open` (default), `approval` (sign-up makes a pending account that an admin must enable; at most `MAX_PENDING` of them, default 50, then sign-up answers 503) or `off` (accounts only from the command line). `MAX_USERS` (default 0, no limit) stops sign-ups once that many accounts exist. `GOOGLE_CLIENT_ID` (default empty, off) switches sign-up to "Continue with Google" and closes password sign-up; setup is in `docs/deploy-railway.md`. `SIGNUP_CLOSED=true` still works as an alias for `off`. **Upgrading an existing install:** migration 0006 makes every existing account a plain user, so `/admin` stays closed (and `approval` sign-ups stay pending) until you run `python -m backend.manage_user <name> --admin` for one of them, as the first step after upgrading. For a new operator account use `python -m backend.create_user <name> --admin`; admins list and change accounts with `GET /admin/users` and `PATCH /admin/users/{id}`, or on the command line with `python -m backend.manage_user <name> --approve|--disable|--enable|--admin|--user`. The last active admin cannot be demoted or disabled, and admins are not limited by the daily quotas. Logins use a 15-minute access token (`ACCESS_TOKEN_MINUTES`) kept in the page's memory plus a 14-day refresh token (`REFRESH_TOKEN_DAYS`) in an HttpOnly, SameSite=Strict cookie that is rotated on every use (`Secure` over HTTPS, or force it with `COOKIE_SECURE=true`). Five wrong passwords for one username from one address (so strangers cannot lock the owner out), or 20 from one address, lock further logins for 15 minutes; sign-up is limited to 10 tries per 5 minutes per address. The counters live in the database, so a restart does not reset them. Usernames are lowercase, 3-32 characters of letters, digits, `_ . -`; passwords 8-256 characters.

Uploads must be real PDFs (the file's first bytes are checked) of at most 50 MB; set `MAX_UPLOAD_MB` in `.env` to change that. Larger files get a 413, other files a 415.

PDF extraction runs on docling.rs (the PyPI package `docling-rs`) by default, a Rust port of Docling: about 5x faster per page and an 11x faster cold start on the spike's 7 PDFs, with the same headings, tables and retrieval scores, but the same peak memory (see `rust/README.md`, including what it did not test: many scanned PDFs and Linux). Run `python -m app.fetch_rust_models` once (about 1.5 GB of models). `PDF_ENGINE=docling` in `.env` switches to Python Docling (needs `uv sync --extra local`). An unknown value stops the server at start-up; remove the setting to go back to the default. Documents already ingested are not redone; new uploads use whichever engine is set (the spike's output was near-identical, 179 vs 180 chunks, not byte-identical).

Each user may ask 200 questions and upload 30 PDFs per UTC day (`QUOTA_CHATS_PER_DAY`, `QUOTA_UPLOADS_PER_DAY`); beyond that the API answers 429 with a `Retry-After` header. `GET /auth/me` shows what is left. Set a limit to `0` for no limit (it then shows `null`).

Separately, one client address may make a limited number of requests per minute, before any route runs (`backend/ratelimit.py`): `RATE_LIMIT_AUTH_PER_MINUTE` (20, log in, sign up, refresh, log out), `RATE_LIMIT_CHAT_PER_MINUTE` (20, `/chat` and `/ask`), `RATE_LIMIT_UPLOAD_PER_MINUTE` (10, `POST /documents`) and `RATE_LIMIT_DEFAULT_PER_MINUTE` (300, everything else; must stay generous because the page polls `/documents/jobs` while an upload runs). Each is a token bucket that refills continuously, so a burst may spend a minute's allowance at once. Refused requests answer 429 with `Retry-After` and a `rate_limit.exceeded` line on the `security` logger (at most one a minute per address and bucket). Set a bucket to `0` for no limit, or `RATE_LIMIT_ENABLED=false` to switch it off. `/health` and `/ready` are never limited. The counters live in memory: one process, and a restart resets them.

Open `/`; without a login you land on `/login`. Everything except `/`, `/login`, `/auth/login`, `/health` and `/ready` needs `Authorization: Bearer <token>`. Conversations and document libraries are both private per user (see Documents are per user).

## API

| Route | What |
|---|---|
| `POST /auth/login` | `{username, password}` returns a JWT (valid 12 hours); `GET /auth/me` returns the current user |
| `POST /auth/signup` | `{username, password}` creates an account and returns a JWT; 409 when the name is taken, 400 for invalid input, 403 when sign-up is switched off, 429 when throttled. `GET /auth/options` says whether sign-up is on |
| `POST /ask` | one-shot answer with sources (retrieve, then one LLM call) |
| `POST /chat` | the agent, as AG-UI events (SSE). Body is the AG-UI `RunAgentInput` (`threadId`, `runId`, `messages`). Send only the new user message: the thread's history is kept server-side in `agent_state.db`. Reasoning events are filtered out |
| `GET /` | the chat page (`backend/static/`: `index.html`, `app.css`, `app.js`, `markdown.js`; plain files, no build step; talks to `/chat`). `GET /login` is the sign-in page |
| `GET /threads` | conversations seen so far, newest first |
| `DELETE /threads/{id}` | delete a conversation: list entry, saved transcript and the agent's memory of it |
| `GET /threads/{id}/messages` | the saved transcript (questions and answers as the person saw them) |
| `GET /runs` | the logged-in user's agent runs (an admin sees everyone's), newest first; filters `status`, `thread_id`, `tool`, `unsupported=true`, `limit`, `offset` |
| `GET /runs/{id}` | one run with its ordered steps and checked citations; `GET /runs/stats?hours=24` gives run, error and token totals, p50 and p95 duration, and the counts of runs with unsupported citations and of web fetches whose URL the person did not write |
| `GET/POST/DELETE /documents` | the logged-in user's own library: list, upload (ingest), delete; each upload also records `ingested` or `failed` in `app.db` |
| `GET /health` | liveness: the process is up (always `ok`) |
| `GET /ready` | readiness: checks the SQL database, the vector database (`vectors`: Chroma, or Qdrant when `VECTOR_BACKEND=qdrant`), the embedding model (`embeddings`: the Ollama model is pulled, or one short call to the hosted provider) and the agent; 200 when all are `ok`, 503 naming the failed ones (`ok`/`fail` only, the reason is in the log). No login, for a platform probe |

## Databases

| File | Owner | Holds |
|---|---|---|
| `chroma_db/` | Chroma | chunks and embeddings: one collection per user (`docs_u<id>`), so a search can only ever see its owner's documents. `docs` is the legacy shared collection |
| `agent_state.db` | LangGraph | conversation messages per thread |
| `app.db` | SQLAlchemy + Alembic | `users`, `threads` and `documents` (each owned by a user), `messages` (the transcript the page shows; the agent's own memory is trimmed by summarization), `runs` and `run_steps` (a trace of every agent run, see below) tables |

### Agent run traces

Every `POST /chat` and `POST /ask` writes one `runs` row (`/ask` runs have `thread_id` `ask`; they have the prefetch and model steps only, no tools and no citation check). Steps are saved as each one finishes, so `GET /runs/{id}` shows a run's progress while it is still going. Each `/chat` span in Phoenix carries `user_id`, `run_id` and `request_id` in its metadata (the thread id is the Phoenix session), which join it to the `runs` row and the log lines. A `/chat` run writes one `runs` row (user, thread, status, model, token totals) and one `run_steps` row per thing the agent did, in order: the automatic prefetch search (with the ids of the passages it found), each model call (tokens, duration), each tool call (name, arguments cut to 500 characters, size of the result) and summarizations. Saved answers carry the `run_id` of the run that wrote them (`messages.run_id`). The `(file.pdf, section)` citations in the answer are checked against the file sections the model was actually shown (by the prefetch search or a tool), and `runs.citations` records each one as `supported`, `file_not_seen` or `heading_not_seen` (`runs.unsupported_citations` counts the rest): a deterministic check that the model cited something it saw, not that the passage supports the claim. Each `web_fetch` step also records where its URL came from in `detail.url_origin`: `user` (the person wrote it in this conversation), `this_run` (it appeared in a passage or tool result read during the run, which is how an injected link would get followed) or `unverified` (found nowhere the recorder can see, so possibly invented; a URL from an earlier turn's tool result lands here too). It never stores prompts, answers or tool results, and an error is kept as its class name only. A run still open at start-up is marked `error` (`Interrupted`), and runs older than `RUN_RETENTION_DAYS` (default 30, `0` keeps them all) are deleted then, with their steps.

#### Trace UI (optional): Phoenix

For a clickable trace tree of each run (model and tool spans, timings, tokens) run an [Arize Phoenix](https://github.com/Arize-ai/phoenix) server and point the app at it. Off by default.

```
uv sync --extra local --extra tracing                             # 7 small packages: the OpenTelemetry client side
uvx --from arize-phoenix==21.0.0 phoenix serve      # the UI on http://localhost:6006 (or the compose profile below)
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006    # in .env, then restart; PHOENIX_PROJECT names the project (default rag-one-shot)
```

With Docker: `UV_SYNC_ARGS="--extra tracing" PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006 docker compose --profile tracing up --build` (the compose path has not been run, like the rest of the image). Unlike the `runs` tables, Phoenix receives the full prompts, passages and tool results, so it listens on localhost only and Caddy does not proxy it; set `OPENINFERENCE_HIDE_INPUTS=true` and `OPENINFERENCE_HIDE_OUTPUTS=true` to keep that content out and send only span structure and timings. Setting the endpoint without the extra stops the server at start-up. Phoenix shows what happened inside one run; the citation checks, ownership and `/runs` stay in the app's own tables.

`app.db` is created and migrated at server start. After changing `backend/models.py`:
`alembic revision --autogenerate -m "what changed"` (a test fails if a model change has no migration).

### Documents are per user

Each account has its own library: its own Chroma collection, and its own folders `docs/raw/u<id>/` and `docs/processed/u<id>/`. New accounts start empty. The agent learns whose documents to search from the logged-in user (set server-side in the run's config, `app/owner.py`), and a run without a user fails instead of falling back to shared data. Documents ingested before accounts existed stay in the legacy shared collection, invisible to everyone, until you give them to one account (stop the server first):

```
python -m backend.claim_documents <username>
```

## Logs

One JSON object per line on stdout (`LOG_FORMAT=text` for a readable console; `LOG_LEVEL`, default `INFO`): time, level, logger, message, the request id, and the fields of the call. Every request gets an id (a well-formed inbound `X-Request-ID` of 8 to 64 letters, digits, `.`, `_`, `-` is kept, anything else replaced), returned in the `X-Request-ID` response header and written to `runs.request_id` (also in `GET /runs`), so a log line, a failed response and a run's trace join on that one id. Each request writes one `request` line when its response has finished (for `/chat`, when the stream ends): method, route template, path, status, `duration_ms`, `user_id` and client address; `/health` lines are at `DEBUG`. An exception is logged as its class and the last three places it passed (`exc_type`, `where`), never its message, which can carry secrets or document text.

Security events go on the `security` logger, one line each with an `event` field: `auth.login_ok`, `auth.login_failed`, `auth.login_locked`, `auth.login_refused` (right password, account not active), `auth.signup`, `auth.signup_refused`, `auth.signup_throttled`, `auth.refresh_reuse` (a copied refresh token: the login is revoked), `auth.token_rejected` (`missing` at `DEBUG`, `invalid` and `inactive` at `WARNING`), `authz.admin_required`, `admin.user_changed` and `quota.exceeded`. Never a password, token or message text. A username appears only when that account exists; for an unknown name only a 10-character hash (people type passwords into the username box). Values are cut to 64 characters and JSON escapes control characters, so a hostile name cannot forge a second line.

## Metrics

`GET /metrics` (Prometheus text format, admin Bearer token) serves service counters: `http_requests_total` and `http_request_duration_seconds` by method, route template and status class, `agent_runs_total` by outcome, `agent_tokens_total` by direction, `agent_tool_calls_total` by tool and status, and `agent_unsupported_citations_total`. Labels have small fixed sets of values and never contain a user, thread, document or question, so one client cannot create endless series. Counters live in the process and reset on restart (one worker). Per-run detail is in `/runs` and Phoenix, not here.

## Agent tools (`agent/tools.py`, all read-only)

`search_documents`, `read_neighbors`, `get_outline`, `list_documents`, `read_section`, `grep_document`.

## Rust chunker (optional)

[`rust/chunker`](rust/chunker) is a PyO3 crate that does the markdown chunking (split by heading, split by size, merge tiny chunks) instead of the LangChain splitters. It is a port, not a redesign: `tests/test_chunker_rust.py` checks that it returns the same text and headings, in the same order, as the Python path on seeded random markdown and on every converted document in `docs/processed`.

```
uv sync --extra local --extra rust-chunker    # builds the crate; needs a Rust toolchain (cargo)
CHUNKER=rust                    # in .env; the default is python
cargo test --manifest-path rust/chunker/Cargo.toml
```

Measured on this repo's eight converted documents (best of 7, in-process, including building the `Document` objects): about 5x faster than Python, e.g. 0.8 ms against 3.7 ms for a 76k-character paper. Chunking is a few milliseconds of an ingest that takes tens of seconds (PDF conversion and embedding dominate), so this does not change upload time you can notice. Characters are counted as code points like Python's `len()`; Unicode categories come from the `unicode-general-category` crate, so a character newly assigned in a Unicode release newer than Python's could differ.

## Evaluation

Retrieval quality is measured on [QASPER](https://allenai.org/data/qasper) (Dasigi et al. 2021, CC BY 4.0): questions that people wrote about NLP papers, each with the paragraphs that answer it marked as evidence. This is a general-domain benchmark, not tuned to this project's own documents.

**Setup**

- **Corpus:** 40 papers (downloaded from arXiv, parsed with docling.rs by the normal ingest path) giving 1,342 chunks.
- **Questions:** 149 answerable questions with a written answer, in [eval/qasper.jsonl](eval/qasper.jsonl). Another 19 unanswerable ones are in [eval/qasper_unanswerable.jsonl](eval/qasper_unanswerable.jsonl); they are not used by the retrieval numbers.
- **Labels:** a chunk counts as correct when at least half of the 4-word runs of a QASPER evidence paragraph appear in it and it holds the answer text. The sampler and labeller are [eval/qasper.py](eval/qasper.py) and make no model calls. 17 of the 149 labels overlap less than 75% and have not been reviewed by hand.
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

Run it with the NVIDIA providers above and a separate `DATA_DIR` (2048-dim vectors). The same steps run on the deployed stack (Railway, Qdrant Cloud) as described in [docs/eval-railway.md](docs/eval-railway.md). Use public papers only: NVIDIA's free endpoints must not receive private documents.

## Tests and evals

```
pytest                       # offline unit tests
pytest -m integration        # real Ollama / DeepSeek
python -m eval.run --owner <username>        # retrieval on your own library: recall, MRR, latency
python -m eval.qasper_run run --owner <user> # retrieval on QASPER, see Evaluation
python -m eval.agent_run --owner <username>  # answers: agent vs one-shot (calls DeepSeek)
```

Experiment results: [RETRIEVAL_EXPERIMENTS.md](RETRIEVAL_EXPERIMENTS.md).

## Decisions and limits

Why the project is shaped this way (research assistant, no group ACL, SQLite + Chroma, single-server AWS) is in [docs/DECISIONS.md](docs/DECISIONS.md).

What is not done: the Docker image is built and run by Railway but has never been run on the development PC (no Docker there), and the Terraform has never been applied; retrieval is measured on QASPER but answer quality (citation and groundedness metrics) is not, so there are no recorded thresholds; the agent has no MCP server, sub-agents or write tools; and there is one server and one ingest worker, so no scaling out.

**NVIDIA NIM (local testing only).** `EMBED_PROVIDER=nvidia`, `RERANK_PROVIDER=nvidia`, `LLM_PROVIDER=nvidia` with `NVIDIA_API_KEY` in `.env` use NVIDIA's free endpoints. Their trial terms forbid production use and sending personal or confidential data, so do not use them on a public deployment or with private PDFs. Vectors are 2048 wide: use a separate `DATA_DIR`, as vectors from another embedding model cannot be searched.

**Hybrid search.** Each question runs a vector search and a BM25 keyword search over the same chunks; the two ranked lists are merged by position (reciprocal rank fusion, constant 60) and the merged top 30 go to the reranker. This finds exact terms (a code, a dataset name) that an embedding blurs. `HYBRID_SEARCH=false` goes back to vector-only. The BM25 index is built in memory from the owner's chunks on the first search and rebuilt after any upload or delete.

**Model picker.** `LLM_CHOICES=provider:model,provider:model` (providers `deepseek`, `sarvam`, `nvidia`) puts a model list under the question box; the first entry is the default. Only listed models are accepted. Embeddings and rerank are not selectable.
