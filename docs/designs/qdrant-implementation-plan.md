# Plan: move vectors from local Chroma to a Qdrant server

Status: draft for review (2026-11-18). Nothing is built. Branches and PRs are not created.
Goal: weakness #1 of the system review. Chroma's local store has one writer, so the app can only run as one process. Qdrant is a vector database written in Rust that runs as its own server and takes many clients.

## Scope

In: a store interface, a Qdrant backend, compose and Terraform wiring, a Chroma to Qdrant migration script, a parity check.
Out (separate follow-ups, the app still runs as ONE process after this plan):
- the in-process ingest thread and `_ingest_lock` (`backend/routes/documents.py`)
- `mark_interrupted` and `trace.tidy` at startup (they fail other processes' jobs)
- per-process Prometheus counters
- `known_sources()` scanning all chunks per tool call (it needs a documents registry)

## Evidence (read from code on main, plus one probe)

- 8 production places use the Chroma API directly: `agent/tools.py` (3x `.get(where=...)`), `app/ingest.py` (`.get`, `add_documents`), `app/retrieve.py` (`similarity_search_with_score(filter=)`), `routes/documents.py` (`.get`, `.delete(where=)`), `routes/ready.py`, `eval/run.py`, `backend/claim_documents.py`.
- 14 test files use the store. `conftest.py` calls `store._client.clear_system_cache()`; `test_ingest.py` calls `store.get()["ids"]` and `store.delete(ids=)`; `test_eval.py` fakes `similarity_search_with_score`.
- Probe (`qdrant-client` 1.20.0, in-memory mode): cosine search with a payload filter, filtered scroll, and filtered delete all work.

## Differences that can break us

| # | Chroma today | Qdrant | Handling |
|---|---|---|---|
| 1 | cosine returns a distance, lower is better; `retrieve.py` passes it as `retrieval_score` | returns a similarity, higher is better | the store class returns distance (`1 - score`), so `retrieve.py` is unchanged |
| 2 | chunk id is the string `"{doc_hash}:{i}"` | point ids must be a UUID or an unsigned integer | point id = `uuid5(NAMESPACE, chunk_id)`; keep the original id in the payload and return it as `Document.id` |
| 3 | `.get()` returns everything | `scroll` is paged | the store class loops until `next_offset` is empty |
| 4 | a missing collection is created on first use, `.get` on it returns nothing | reading a missing collection raises | create on write; reads on a missing collection return empty |
| 5 | `where={"source": x}` | filter objects, and a payload index is needed to filter fast on a server | create keyword indexes on `source` and `doc_hash` when creating a collection |
| 6 | the embedding function lives inside the store | Qdrant stores vectors only | the store class calls `get_embeddings()` itself, as today |
| 7 | the vector size is implicit | the collection needs a size | read it from the first embedding (`len(embed_query)`), once, at creation |
| 8 | one `get_vector_store(owner)` per owner | `:memory:` mode is private to each client object | one shared client per process, with one collection per owner |
| 9 | two processes could create the same collection | a create race returns "already exists" | catch it and continue |

## Transport (decided)

Plain REST over HTTP, port 6333, nothing else: no gRPC, no WebSockets, no `QDRANT_PREFER_GRPC` setting. Only the app talks to Qdrant, on the compose-internal network, and compose does not publish any Qdrant port. The browser never reaches it.

| App action | Qdrant REST call |
|---|---|
| First write for a user | `PUT /collections/{name}`, `PUT /collections/{name}/index` (`source`, `doc_hash`) |
| Upload | `PUT /collections/{name}/points` |
| Search | `POST /collections/{name}/points/query` |
| List, read section, already-ingested check | `POST /collections/{name}/points/scroll` |
| Delete a document | `POST /collections/{name}/points/delete` |
| `/ready` | `GET /readyz` |

These come from Qdrant's documented API as I know it, not from a run against a real server (only the in-memory client was probed). Q3 verifies them.

## Auth between the app and Qdrant (added after review)

The first draft relied only on the network: compose keeps Qdrant off every published port. That is one layer. Anything else that joins the compose network (a compromised container, a future service) could read or delete every user's chunks, and a mistaken `ports:` line would expose it to the internet. So Qdrant gets its own secret.

- Qdrant API key: the server reads `QDRANT__SERVICE__API_KEY`, and clients send it in the `api-key` header. The app sets `QDRANT_API_KEY` and passes it to `QdrantClient(url=..., api_key=...)`.
- The key is 32+ random characters. Locally it comes from `.env`; compose refuses to start without it (`${QDRANT_API_KEY:?...}`), like `JWT_SECRET`.
- On AWS: Terraform makes it with `random_password` and stores it in SSM next to the JWT secret, adds it to the instance role's allowed parameters, and `user_data` writes it to `/opt/app/.env`. Same pattern as `JWT_SECRET`, same caveat (it is also in the Terraform state file, which must stay private).
- The app refuses to start with `VECTOR_BACKEND=qdrant` and an empty `QDRANT_API_KEY` unless `QDRANT_URL` is the in-memory test mode.
- Never logged: `/ready` and the logs name the failure class only.
- TLS is not added. Traffic stays on the compose-internal network, and an API key sent over plain HTTP can be sniffed on that network. The client warns about this, and we accept it inside one host. If Qdrant ever moves to another machine, add TLS first (`https://` URL, a certificate) before that move.
- Not used: a read-only key for search. Search and ingest are the same process, so a second key adds config without limiting anything today.
- To check in Q3 against a real server: a request without the key and one with a wrong key both get 401 or 403, and the app works with the right key. I believe `/readyz` may be open without a key, but I have not verified it. If it is open, the app's `/ready` check must still use an authenticated call so a wrong key shows up as not ready.

## Design

New class in `app/vectorstore.py`, the only place that knows the backend:

```
VectorStore (per owner)
  add(chunks: list[Document])                    # embeds, upserts, idempotent by chunk id
  search(query, k, source=None) -> [(Document, distance)]
  scan(source=None, doc_hash=None, with_text=False) -> list[Document]   # all matches, paged
  delete(doc_hash) -> int
  count() / ping()
```

Backend choice: `VECTOR_BACKEND=chroma|qdrant` in `app/settings.py`. A typo stops the server, like `CHUNKER` and `PDF_ENGINE`. The default stays `chroma`, so local runs and tests behave as before. Compose sets `qdrant`. Config: `QDRANT_URL` (empty means in-memory, for tests only).

```
callers ──► VectorStore ──► ChromaBackend  (default, local dir)
                      └──► QdrantBackend  (server over HTTP, per-owner collection docs_u<id>)
```

Per-user isolation is unchanged: one collection per owner, named by the existing `collection_name()`.

## Tests

- `tests/test_vectorstore.py`: one contract suite run against both backends. Cases: add is idempotent; search order matches distance; a source filter; scan returns every chunk beyond one page; delete by `doc_hash`; reading a missing collection gives empty; two owners cannot see each other's chunks; chunk ids round-trip.
- Existing tests keep passing on Chroma. CI gets a second job that runs the whole suite with `VECTOR_BACKEND=qdrant` on the in-memory client. This is the main guard against parity bugs.
- `test_ready.py` covers the renamed vector-store check, including "server down gives 503".
- Migration test: Chroma with 2 owners to Qdrant, counts equal, a second run changes nothing.
- Needs the real server and stays unverified until run by hand: the compose service, the volume, and a restart that keeps data.

## Branch tree and PRs

```
main
 +-- integration/qdrant                          the only branch that PRs into main (opened last)
      |-- feat/qdrant-store-interface   Q1
      |    +-- feat/qdrant-backend      Q2   (stacked on Q1: needs its interface)
      |         |-- feat/qdrant-deploy  Q3
      |         |-- feat/qdrant-migrate Q4
      |         +-- feat/qdrant-verify  Q5
```

Rules (same as the sub-agents tree): draft PRs, merge commits only (no squash, no rebase), merge bottom-up, each child merges its base in before merging, trailer on every commit, nothing merges without your explicit go.

| PR | Base | What | Size |
|---|---|---|---|
| Q1 store interface | integration/qdrant | `VectorStore` over Chroma only. Move the 8 callers and the fixtures onto it. No behavior change. Contract tests, Chroma side. | medium |
| Q2 qdrant backend | Q1 | `QdrantBackend`, `VECTOR_BACKEND`, `QDRANT_URL` and `QDRANT_API_KEY` (start-up refuses an empty key), `qdrant-client` dependency, `uv.lock`, contract tests for both backends, CI job under qdrant. | medium |
| Q3 deploy | Q2 | `qdrant` service in `docker-compose.yml` (pinned image, volume `${DATA_ROOT}/qdrant`, no published port, API key required on both services, health check, app waits for it), authenticated `/ready` check, Terraform: `mkdir /data/qdrant`, a random key in SSM, the instance role and `user_data`; checks that a missing or wrong key is refused, `deploy/README.md` and `README.md` notes. | small |
| Q4 migrate | Q2 | `python -m backend.migrate_to_qdrant`: reads Chroma collections, upserts the stored vectors (no re-embedding), prints counts per collection, safe to re-run. Chroma data stays untouched for rollback. | small |
| Q5 verify | Q2 | Run `eval.run` retrieval metrics and the cross-paper eval on both backends, write `docs/designs/qdrant-results.md`. | small |
| Final | main | `integration/qdrant` into `main`, draft, lists what is unverified. | |

## Risks

- Parity: ordering ties and tiny float differences can change top-k order. The eval comparison in Q5 measures it.
- A new service on a single server: more memory, one more thing to back up. The EBS snapshot is crash-consistent. Whether Qdrant recovers cleanly from it is unverified.
- `langchain-qdrant` is not used on purpose: the callers need `scan`, filtered delete and id control, and a thin class over `qdrant-client` is smaller than adapting to LangChain's shape.
- Chroma and `chromadb` stay as a dependency (default backend and the migration source). Removing them is a later cleanup.
- Qdrant image tag: pick the server version the client documents as compatible, and check that the tag exists before pinning.

## Order of work

Q1, Q2, then Q3, Q4 and Q5 in any order, then the final PR. Each step ends green on ruff, pyright, pytest and `uv lock --check`.

## Open decisions (defaults apply until you answer)

- D1 default backend in code: `chroma` (recommended; compose switches to `qdrant`). Alternative: flip the code default in Q5 after the parity numbers.
- D2 CI: full suite once more under qdrant (recommended, about 4 extra minutes). Alternative: contract tests only.
- D3 the migration runs on the server by hand, once, with the app stopped (recommended). Alternative: an automatic migration at start-up.
