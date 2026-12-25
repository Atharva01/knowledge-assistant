"""Run the retrieval eval on the QASPER set against whatever deployment the environment points at (Railway + Qdrant Cloud + NVIDIA NIM).

  python -m eval.qasper_run fetch  --pdfs /data/qasper-pdfs                  # download the papers named in eval/qasper.jsonl from arXiv
  python -m eval.qasper_run ingest --pdfs /data/qasper-pdfs --owner <user>    # parse, chunk, embed and store them in that user's library
  python -m eval.qasper_run run    --owner <user> [--limit 5]                 # five configs, two scopes, with request and token counts

The user's library must hold only these papers. Every NVIDIA call is counted (requests, retries, total_tokens from the response)
so the cost of a run is a measured number. NVIDIA's free endpoints are for testing only and must not see personal files.

NVIDIA's reranker screens every request for unsafe content and answers 422 for the whole batch when one passage trips it; that
is handled here, not in app/rerank.py (a Voyage reranker has no such screen): the batch is split until the passage is alone and
that passage scores last.
"""

import argparse
import collections
import json
import logging
import time
import types
import urllib.request
from pathlib import Path

import httpx

from app import embeddings, rerank, settings
from app.lexical import rrf
from app.retrieve import retrieve
from eval import run

QA = Path(__file__).with_name("qasper.jsonl")
KS = (1, 3, 5, 10)
POOL = 30
CONFIGS = ("dense", "bm25", "hybrid", "rerank", "hyb+rerank")
SCOPES = ("paper-scoped", "library-wide")
COUNT: collections.Counter = collections.Counter()


def counting_post() -> None:
    """Count every embedding and rerank request and wait out 429 and 5xx answers instead of failing the run."""
    original = httpx.Client.post

    def post(self, url, *args, **kwargs):
        kind = "rerank" if "reranking" in str(url) else "embed"
        for attempt in range(6):
            COUNT[f"{kind}_requests"] += 1
            try:
                response = original(self, url, *args, **kwargs)
                if response.status_code == 200:
                    COUNT[f"{kind}_tokens"] += response.json().get("usage", {}).get("total_tokens", 0)
                if (response.status_code != 429 and response.status_code < 500) or attempt == 5:
                    return response
            except httpx.TransportError:
                if attempt == 5:
                    raise
            COUNT[f"{kind}_retries"] += 1
            time.sleep(10 * (attempt + 1))
        raise RuntimeError("unreachable")

    httpx.Client.post = post


EMBED = types.SimpleNamespace(ms=0.0, hit=False)  # the last query embedding: how long it took, and whether it came from the cache
PACE_SECONDS = 2.5  # after every reranked question: NVIDIA's free tier allows about 40 requests a minute


def cache_query_embeddings() -> None:
    """Embed each question once. The five configs and two scopes ask the same 149 questions, so without this a hosted embedding
    endpoint is called ~1,200 times instead of 149. The first call's time is added back to every use, so latencies stay end-to-end."""
    cache: dict[str, tuple[list[float], float]] = {}
    for cls in (embeddings.SarvamEmbeddings, embeddings.NvidiaEmbeddings):
        original = cls.embed_query

        def cached(self, text, _original=original, **kwargs):
            EMBED.hit = text in cache
            if not EMBED.hit:
                start = time.perf_counter()
                cache[text] = (_original(self, text, **kwargs), (time.perf_counter() - start) * 1000)
            EMBED.ms = cache[text][1]
            return cache[text][0]

        cls.embed_query = cached


def load_progress(path: Path) -> dict[tuple[str, str, int], dict]:
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            done[(row["scope"], row["config"], row["i"])] = row
    return done


def splitting_order(self, query, candidates):
    url = f"https://ai.api.nvidia.com/v1/retrieval/{self._model}/reranking"

    def logits(chunk):
        response = self._client.post(url, json={"model": self._model, "query": {"text": query}, "passages": [{"text": c.text} for c in chunk]})
        if response.status_code == 422:
            if len(chunk) > 1:
                half = len(chunk) // 2
                return logits(chunk[:half]) + logits(chunk[half:])
            COUNT["passages_flagged"] += 1
            return [-1e9]
        response.raise_for_status()
        out = [0.0] * len(chunk)
        for row in response.json()["rankings"]:
            out[int(row["index"])] = float(row["logit"])
        return out

    # ponytail: logits of different calls are compared, which is fine for a pointwise cross-encoder
    return sorted(enumerate(logits(list(candidates))), key=lambda t: -t[1])


def papers() -> list[str]:
    """Every paper in the library: the answerable set plus the papers that only carry an unanswerable question (they are distractors)."""
    files = (QA, QA.with_name("qasper_unanswerable.jsonl"))
    return sorted({json.loads(line)["source"] for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()})


def fetch(pdfs: Path) -> None:
    pdfs.mkdir(parents=True, exist_ok=True)
    for name in papers():
        if (pdfs / name).exists():
            continue
        req = urllib.request.Request(f"https://arxiv.org/pdf/{name.removesuffix('.pdf')}", headers={"User-Agent": "rag-eval-fetch"})
        blob = urllib.request.urlopen(req, timeout=60).read()
        if not blob.startswith(b"%PDF"):
            raise SystemExit(f"{name}: arXiv did not return a PDF")
        (pdfs / name).write_bytes(blob)
        print("downloaded", name, flush=True)
        time.sleep(2)  # arXiv asks automated clients to go slowly


def ingest(pdfs: Path, owner: int, markdown: Path | None = None) -> None:
    import app.ingest as ingest_module
    from app.ingest import ingest as add

    if markdown:  # same chunks as an earlier run: skip the slow PDF parsing, only the embeddings change
        ingest_module.convert = lambda path, progress=None: (markdown / f"{Path(path).stem}.md").read_text(encoding="utf-8")
    counting_post()
    for name in papers():
        print(name, add(pdfs / name, owner), flush=True)
    print("COUNTS", dict(COUNT))


def evaluate(
    owner: int, limit: int | None = None, progress: Path | None = None, configs: tuple = CONFIGS, scopes: tuple = SCOPES, pace: float = PACE_SECONDS
) -> None:
    from app.vectorstore import get_vector_store

    for what, given, allowed in (("config", configs, CONFIGS), ("scope", scopes, SCOPES)):
        if unknown := [g for g in given if g not in allowed]:
            raise SystemExit(f"unknown {what} {unknown}; choose from {list(allowed)}")
    counting_post()
    cache_query_embeddings()
    progress = progress or Path(settings.DATA) / "eval_progress.jsonl"  # one line per answered question: a crash resumes, not restarts
    done = load_progress(progress)
    rerank.NvidiaReranker._order = splitting_order
    logging.getLogger("app.rerank").addHandler(type("H", (logging.Handler,), {"emit": lambda self, r: COUNT.update(rerank_fallbacks=1)})())
    store = get_vector_store(owner)
    rows = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = {run.key(d.metadata): (run.norm(d.page_content), d.metadata["source"]) for d in store.scan(with_text=True)}
    relevant = [{k for k, (text, src) in corpus.items() if src == r["source"] and all(run.norm(a) in text for a in r["answer_contains"])} for r in rows]
    kept = [(r, rel) for r, rel in zip(rows, relevant, strict=True) if rel][:limit]  # --limit: a smoke test before the full run
    print(f"{len(kept)} of {len(rows)} questions have a matching chunk | corpus: {len(corpus)} chunks")
    if not kept:
        raise SystemExit("no labelled chunk matched: check COLLECTION_PREFIX, DATA_DIR and that the papers were ingested for this owner")

    def ranked(name, q, source):
        if name == "dense":
            return [run.key(d.metadata) for d, _ in store.search(q, k=POOL, source=source)]
        if name == "bm25":
            return [run.key(d.metadata) for d, _ in store.keyword_search(q, k=POOL, source=source)]
        if name == "hybrid":
            return [i for i, _ in rrf([ranked("dense", q, source), ranked("bm25", q, source)])][:POOL]
        return [run.key(d.metadata) for d in retrieve(q, k=POOL, n=POOL, owner=owner, source=source, hybrid=(name == "hyb+rerank"))]

    for scope in scopes:
        print(f"\n== {scope}, {len(kept)} questions ==\n{'config':<12}" + "".join(f"R@{k:<5}" for k in KS) + "MRR    p50ms  p95ms")
        for name in configs:
            ranks, lat, fallbacks = [], [], 0
            for i, (r, rel) in enumerate(kept):
                row = done.get((scope, name, i))
                if row is None:
                    before = COUNT["rerank_fallbacks"]
                    EMBED.ms, EMBED.hit = 0.0, False
                    t = time.perf_counter()
                    found = ranked(name, r["q"], r["source"] if scope == "paper-scoped" else None)
                    elapsed = (time.perf_counter() - t) * 1000 + (EMBED.ms if EMBED.hit else 0)
                    rank = next((j for j, k in enumerate(found, 1) if k in rel), None)
                    row = {"scope": scope, "config": name, "i": i, "rank": rank, "ms": elapsed, "fb": COUNT["rerank_fallbacks"] - before}
                    with progress.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    if "rerank" in name:
                        time.sleep(pace)  # outside the timed part
                lat.append(row["ms"])
                ranks.append(row["rank"])
                fallbacks += row["fb"]
            lat.sort()
            n = len(kept)
            print(
                f"{name:<12}"
                + "".join(f"{sum(1 for x in ranks if x and x <= k) / n:<7.2f}" for k in KS)
                + f"{sum(1 / x for x in ranks if x) / n:<7.2f}{lat[n // 2]:<7.0f}{lat[int(0.95 * (n - 1))]:<7.0f}"
                + f" fallbacks={fallbacks}",
                flush=True,
            )
    print("\nCOUNTS", dict(COUNT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("fetch", "ingest", "run"))
    parser.add_argument("--pdfs", type=Path)
    parser.add_argument("--owner")
    parser.add_argument("--limit", type=int, help="run: only the first N questions (a smoke test)")
    parser.add_argument("--configs", default=",".join(CONFIGS), help="run: comma-separated subset, e.g. rerank,hyb+rerank")
    parser.add_argument("--scopes", default=",".join(SCOPES), help="run: comma-separated subset, e.g. library-wide")
    parser.add_argument(
        "--pace", type=float, default=PACE_SECONDS, help="run: seconds to wait after each reranked question (NVIDIA ~2.5, Voyage without a payment method ~20)"
    )
    parser.add_argument("--markdown", type=Path, help="ingest: folder of already parsed <paper>.md files (skips PDF parsing)")
    parser.add_argument("--progress", type=Path, help="run: where answered questions are saved, so a crash resumes (default: <data>/eval_progress.jsonl)")
    args = parser.parse_args()
    if args.step == "fetch":
        fetch(args.pdfs)
    elif args.step == "ingest":
        ingest(args.pdfs, run.owner_id(args.owner), args.markdown)
    else:
        evaluate(run.owner_id(args.owner), args.limit, args.progress, tuple(args.configs.split(",")), tuple(args.scopes.split(",")), args.pace)
