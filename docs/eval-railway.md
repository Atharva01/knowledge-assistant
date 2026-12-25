# Running the retrieval eval on Railway

Runs `eval/qasper_run.py` on the deployed stack: Railway CPU, Qdrant Cloud and NVIDIA NIM. Results show deployed latency; recall
should match a local run. NVIDIA's free endpoints are for **testing only**: keep this environment private, use public papers only,
and delete it afterwards.

## 1. Environment (Railway dashboard)
1. In the project, create a **new empty environment** (e.g. `eval`). Do not duplicate production: that copies the live keys.
2. Add a service from this repo, branch `integration/railway-eval` (settings, source, branch). It builds from the `Dockerfile`.
3. Add a **volume** at `/data`. Keep replicas at 1.
4. Variables: paste `eval/railway-eval.env.example` with the three secrets filled in. `COLLECTION_PREFIX=evaldocs` keeps the eval
   out of the live `docs_u*` collections: check it is set **before** anything is ingested.
5. No public domain is needed. Wait for the deploy to pass its health check, then for the log line `docling.rs models downloaded`
   (about 1.5 GB, first start only; ingest fails before it).

## 2. Run (Railway shell of the eval service)
Every command runs as the app user, so files on the volume stay readable by the server:

```
R="setpriv --reuid=1000 --regid=1000 --init-groups env HOME=/home/app"
cd /app
$R /app/.venv/bin/python -m backend.create_user qasperuser            # asks for a password (it is never used to log in)
$R /app/.venv/bin/python -m eval.qasper_run fetch  --pdfs /data/qasper-pdfs        # ~40 papers, 2 s apart
$R /app/.venv/bin/python -m eval.qasper_run ingest --pdfs /data/qasper-pdfs --owner qasperuser
$R /app/.venv/bin/python -m eval.qasper_run run    --owner qasperuser --limit 5     # smoke test, about 2 minutes
nohup $R /app/.venv/bin/python -m eval.qasper_run run --owner qasperuser > /data/eval.log 2>&1 &   # full run, about an hour
tail -f /data/eval.log
```

Expect `149 of 149` (or close) questions with a matching chunk and about 1,342 chunks. If far fewer match, arXiv served a newer
PDF version than the dataset's and the labels no longer line up: stop and say so.

The log ends with `COUNTS`: embed and rerank requests, retries, total tokens, `passages_flagged` (NVIDIA content-safety rejections)
and `rerank_fallbacks`. Two tables are printed, paper-scoped and library-wide. Copy the log out before deleting anything.

## 3. Clean up
- Delete the `eval` environment (its volume goes with it).
- Delete the `evaldocs_u*` collections in Qdrant Cloud.
- Delete your private copy of the variables file.
