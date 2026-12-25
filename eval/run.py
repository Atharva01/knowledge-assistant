"""Retrieval eval: recall@k, MRR and latency per config over eval/qa.jsonl.

Run:  python -m eval.run --owner <username>   (the PDFs must be in that user's library: upload them in the UI)

A chunk counts as relevant if it comes from the row's `source` and its text contains ALL
`answer_contains` strings (NFKC, lowercased, whitespace-collapsed). Labels therefore survive
re-chunking, and no LLM judge is needed.
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from sqlalchemy import select

from app.lexical import rrf
from app.retrieve import retrieve
from app.vectorstore import get_vector_store
from backend.auth import normalize_username
from backend.db import SessionLocal
from backend.models import User

QA = Path(__file__).with_name("qa.jsonl")
KS = (1, 3, 5)
POOL = 30  # chunks retrieved per query


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).lower()


def key(meta: dict) -> str:  # same as the chunk id: "{doc_hash}:{chunk_index}"
    return f"{meta['doc_hash']}:{meta['chunk_index']}"


def owner_id(username: str) -> int:
    """The id of the user whose library is evaluated (each user has their own Chroma collection)."""
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == normalize_username(username)))
    if user is None:
        sys.exit(f"no user named {username!r}")
    return user.id


def dense(query: str, owner: int) -> list[str]:
    hits = get_vector_store(owner).search(query, k=POOL)
    return [key(d.metadata) for d, _ in hits]


def bm25(query: str, owner: int) -> list[str]:
    return [key(d.metadata) for d, _ in get_vector_store(owner).keyword_search(query, k=POOL)]


def hybrid(query: str, owner: int) -> list[str]:  # dense and BM25 lists fused by rank, no reranker: what the reranker is handed
    store = get_vector_store(owner)
    lists = [[key(d.metadata) for d, _ in hits] for hits in (store.search(query, k=POOL), store.keyword_search(query, k=POOL))]
    return [i for i, _ in rrf(lists)]


def reranked(query: str, owner: int) -> list[str]:  # app.retrieve with a dense pool, full pool so ranks beyond k are visible
    return [key(d.metadata) for d in retrieve(query, k=POOL, n=POOL, owner=owner, hybrid=False)]


def hybrid_reranked(query: str, owner: int) -> list[str]:  # app.retrieve with the hybrid pool: the production path
    return [key(d.metadata) for d in retrieve(query, k=POOL, n=POOL, owner=owner, hybrid=True)]


CONFIGS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "rerank": reranked, "hyb+rerank": hybrid_reranked}


def pct(sorted_ms: list[float], p: float) -> float:
    return sorted_ms[int(p * (len(sorted_ms) - 1))]


def main(owner: int) -> None:
    rows = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = {key(d.metadata): (norm(d.page_content), d.metadata["source"]) for d in get_vector_store(owner).scan(with_text=True)}
    if not corpus:
        sys.exit("this user's library is empty: upload the PDFs in the UI first")

    relevant = []
    for r in rows:
        rel = {k for k, (text, src) in corpus.items()
               if src == r["source"] and all(norm(a) in text for a in r["answer_contains"])}
        if not rel:  # a gold label that matches nothing is a bug in qa.jsonl, not a retrieval miss
            sys.exit(f"gold error: no chunk in {r['source']} contains {r['answer_contains']} ({r['q']!r})")
        relevant.append(rel)

    print(f"{len(rows)} questions | corpus: {len(corpus)} chunks from {len({s for _, s in corpus.values()})} docs")
    if len(corpus) < 100:
        print(f"WARNING: recall@{max(KS)} covers {max(KS) / len(corpus):.0%} of the corpus; "
              "with so few chunks differences between configs are mostly noise. Ingest more documents.")

    header = f"{'config':<11}" + "".join(f"{f'R@{k}':>7}" for k in KS) + f"{'MRR':>7}{'p50ms':>8}{'p95ms':>8}"
    print("\n" + header + "\n" + "-" * len(header))
    misses = {}
    for name, fn in CONFIGS.items():
        fn(rows[0]["q"], owner)  # warm-up: first call loads the embedding model
        ranks, lat = [], []
        for r, rel in zip(rows, relevant, strict=True):
            t = time.perf_counter()
            ranked = fn(r["q"], owner)
            lat.append((time.perf_counter() - t) * 1000)
            ranks.append(next((i for i, k in enumerate(ranked, 1) if k in rel), None))
        lat.sort()
        recall = [sum(1 for x in ranks if x and x <= k) / len(rows) for k in KS]
        mrr = sum(1 / x for x in ranks if x) / len(rows)
        print(f"{name:<11}" + "".join(f"{v:>7.2f}" for v in recall)
              + f"{mrr:>7.2f}{pct(lat, .5):>8.0f}{pct(lat, .95):>8.0f}")
        misses[name] = [r["q"] for r, x in zip(rows, ranks, strict=True) if not x or x > max(KS)]

    for name, qs in misses.items():
        print(f"\n{name}: {len(qs)} miss(es) at k={max(KS)}" + "".join(f"\n  - {q}" for q in qs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True, help="username whose library is evaluated")
    main(owner_id(parser.parse_args().owner))
