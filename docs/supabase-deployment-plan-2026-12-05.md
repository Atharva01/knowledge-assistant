# Supabase deployment plan — 2026-12-05

Target: run the RAG backend with its state in Supabase-managed Postgres, the app process on a
container platform (Fly.io / Render / Railway), and chunk vectors in pgvector. **No Supabase Auth.**

## Decisions taken

| Topic | Decision |
|---|---|
| `app.db` (`users`, `threads`, `documents`, `runs`, quotas) | Supabase Postgres via SQLAlchemy + Alembic |
| LangGraph agent state (`agent_state.db`) | Postgres checkpointer (`langgraph-checkpoint-postgres`) |
| Chunks (`chroma_db/` or Qdrant) | pgvector, **embedding dimension configurable**; provider still open |
| Auth | **Keep the custom JWT system** (no GoTrue); email/synthetic-email question is moot |
| Existing data | None — fresh deployment |
| App runtime | Fly.io / Render / Railway container |
| Login hardening | Not a priority: the deployment will be heavily rate limited and will stop taking queries |

Supabase supplies managed data services only. The API process still needs a host for Docling,
the reranker, and (if kept) Ollama.

## Ground facts

- `uv` 0.9.18 is available; `.venv` runs Python 3.13.5; `uv.lock` is current.
- Docker 29.7.2 is running; `pgvector/pgvector:pg16` is available for local validation.
- No local PostgreSQL service, so Postgres validation must use the container.
- The baseline offline test run was started but **not completed**; treat the starting state as unverified.

## Phases

### Phase 0 — Dependencies and settings

- Add `psycopg[binary]`, `langgraph-checkpoint-postgres`, `pgvector`.
- `app/settings.py`:
  - `DB_URL` from `DATABASE_URL`, default the existing SQLite file.
  - `CHECKPOINT_URL` from `DATABASE_URL`, default `agent_state.db`.
  - `VECTOR_BACKEND` accepts `pgvector`; `VECTOR_URL` and `EMBED_DIM` become required for it.
  - Keep `chroma` as the local/test default so the offline suite is unchanged.
- No schema change yet.

### Phase 1 — `app.db` on Postgres

Files: `backend/db.py`, `backend/models.py`, `backend/quota.py`, `alembic/env.py`.

Known breakages (confirmed by reading the code):

1. `create_engine(..., connect_args={"check_same_thread": False})` is SQLite-only.
   Make engine kwargs dialect-conditional; add `pool_pre_ping=True`, `pool_size`,
   `pool_recycle` for Postgres.
2. `backend/quota.py` imports `sqlalchemy.dialects.sqlite.insert`. The
   `on_conflict_do_update(...)` call is identical on Postgres, so dispatch on
   `db.get_bind().dialect.name`.
3. `backend/models.py` uses `sqlite_where=text("kind = 'answer'")` on the partial unique
   index. Add `postgresql_where` with the same predicate.
4. `alembic/env.py` already reads `settings.DB_URL`; verify migrations 0001–0012 on real
   Postgres. `render_as_batch=True` is harmless on Postgres but should become conditional.
5. Timezones are already safe: `_utc()` / `_as_utc()` accept aware datetimes, which is what
   Postgres returns (SQLite returns naive).
6. Tests: `tests/conftest.py` creates a throwaway SQLite database per test. Keep it. Add
   Postgres coverage behind a `TEST_DATABASE_URL` marker instead of requiring Supabase for
   the unit suite.

Connection strings: use the Supabase **session pooler** (port 5432) for both SQLAlchemy and
the checkpointer. The transaction pooler (6543) breaks prepared statements, which the
checkpointer relies on. Direct connections are IPv6-only on Supabase.

### Phase 2 — LangGraph state on Postgres

Files: `agent/graph.py` (`open_checkpointer`), `backend/main.py` (lifespan).

- Select `AsyncPostgresSaver` when `CHECKPOINT_URL` is a Postgres URL, else `AsyncSqliteSaver`.
- Call `await saver.setup()` once (creates the checkpoint tables); it is idempotent.
- Keep the whole server on one worker: the graph, models and per-process caches are not
  multi-worker safe.
- Open question to verify at implementation time: `AsyncPostgresSaver` with pgbouncer needs
  `prepare_threshold` disabled. If the session pooler handles it, no change is needed.

### Phase 3 — pgvector store

Files: `app/vectorstore.py`, `app/settings.py`, `backend/routes/ready.py`.

- New `PgVectorStore(VectorStore)` implementing `add`, `search`, `scan`, `count`, `delete`,
  `delete_ids`, `ping`, `close`.
- One table, owner-scoped (preserves the "a search can only see its owner's documents"
  invariant that per-user collections provide today):

  ```sql
  create extension if not exists vector;
  create table chunks (
      owner        integer not null,
      id           text    not null,
      source       text    not null,
      doc_hash     text    not null,
      content      text    not null,
      metadata     jsonb   not null default '{}'::jsonb,
      embedding    vector(<EMBED_DIM>) not null,
      primary key (owner, id)
  );
  create index chunks_owner_source on chunks (owner, source);
  create index chunks_embedding on chunks using hnsw (embedding vector_cosine_ops);
  ```

- `search` orders by `embedding <=> :query_vector` (cosine distance) with `owner` and
  optional `source` filters; `scan` supports `doc_hash`/`source` filters plus `with_text`.
- `EMBED_DIM` sets the column width. Changing the provider later means a new table or a
  re-embed; document that.
- `ready.py` already pings through `get_vector_store()`, so it works unchanged once the
  backend is selectable.
- Keep Chroma as the default for local dev and tests. Deployed environments set
  `VECTOR_BACKEND=pgvector`.

### Phase 4 — Embeddings (done, 2026-12-05)

Implemented behind `EMBED_PROVIDER` in [app/settings.py](../app/settings.py):

- `ollama` (default): local `nomic-embed-text:v1.5`.
- `sarvam`: hosted `embeddinggemma-2` over Sarvam's OpenAI-compatible `POST /v2/embeddings`, via
  `langchain_openai.OpenAIEmbeddings` with `check_embedding_ctx_length=False` (the default sends
  tiktoken ids, which the endpoint refuses).
- Task prefixes are provider-specific: nomic's `search_document:` / `search_query:` versus
  EmbeddingGemma 2's `title: none | text: ` / `task: search result | query: `.
- `EMBED_DIM` defaults to 768, which both models return; `EMBED_DIM != 768` is refused for Sarvam
  because EmbeddingGemma 2 has no `dimensions` parameter.
- `/ready` now reports an `embeddings` check (renamed from `ollama`): the Ollama model must be
  pulled, or one short hosted request must succeed.
- Verified against the live API: 768 dims, unit norm, cosine 0.854 on a matching pair.

Switching provider invalidates the existing vectors (same width, different space): re-ingest the
documents. **Hosted embeddings do not shrink the image** — Docling and the
`SentenceTransformersReranker` both need `torch`; expect ~4 GB RAM and a model download at boot.
Keep `HF_HOME` on a persistent volume.

### Phase 5 — Hosting

- `Dockerfile` stays the app image; add `fly.toml` or `render.yaml`.
- Persistent volume for `DATA_DIR` (`docs/raw`, `docs/processed`, `HF_HOME`); the agent's
  tools read markdown from disk synchronously, so a bucket alone is not a substitute.
- Drop Caddy and the Qdrant service from the deployed compose; TLS is the platform's job.
- Set `FORWARDED_ALLOW_IPS` / proxy headers for the platform so `request.client.host` stays
  the real client address (it keys sign-up throttling and logs).
- Health check: `/health` for liveness, `/ready` for readiness.
- Rate limiting happens at the platform edge, consistent with the "heavily rate limited"
  decision.

## Risks

- **pgvector on Supabase** needs the `vector` extension enabled on the project; verify early.
- **Free-tier storage**: 6 KB per 1536-dim chunk; 10k chunks ≈ 60 MB. Fine, but budget it.
- **Alembic on Postgres** may surface SQLite-isms beyond the three known spots; migration
  0001–0012 must be run against the container, not assumed.
- **Single writer / single worker** remains: uploads, checkpoints and the agent share one
  process. Hosting must not add a second instance without revisiting this.

## Verification

1. `uv run pytest -q` (offline suite, SQLite + Chroma) unchanged and green.
2. Against `pgvector/pgvector:pg16` on localhost:55432: `alembic upgrade head`, create a user,
   upload a PDF, ask a question, restart and confirm thread memory survives.
3. Postgres-specific tests behind `TEST_DATABASE_URL`: upsert quota path, partial unique
   index, checkpoint round-trip.
4. Smoke the built image with `VECTOR_BACKEND=pgvector` and `DATABASE_URL` pointing at the
   container.

## Status

Planning only. No code has been changed; the docker test container and the baseline test run
were stopped and removed.
