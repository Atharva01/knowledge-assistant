import json

import httpx
from langchain_core.documents import Document
from ragrefine import Candidate

from app import retrieve as r
from app import settings
from app.rerank import VoyageReranker

CANDIDATES = [Candidate(id=f"c{i}", text=f"text {i}", retrieval_rank=i + 1) for i in range(3)]


def reranker(handler) -> VoyageReranker:
    return VoyageReranker("rerank-2.5-lite", "key", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_orders_candidates_by_score_and_sends_the_documents():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        rows = [{"index": 0, "relevance_score": 0.1}, {"index": 2, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.5}]
        return httpx.Response(200, json={"data": rows})

    ranked = reranker(handler).rank("q", CANDIDATES)
    assert [s.candidate.id for s in ranked] == ["c2", "c1", "c0"]
    assert [s.rank for s in ranked] == [1, 2, 3] and ranked[0].backend == "voyage"
    assert seen == {"query": "q", "model": "rerank-2.5-lite", "documents": ["text 0", "text 1", "text 2"]}


def test_a_failed_call_keeps_the_dense_order():
    missing = httpx.Response(200, json={"data": [{"index": 0, "relevance_score": 1}]})  # scores one candidate of three
    for response in (httpx.Response(500), httpx.Response(429), missing):
        ranked = reranker(lambda request, response=response: response).rank("q", CANDIDATES)
        assert [s.candidate.id for s in ranked] == ["c0", "c1", "c2"]
        assert ranked[0].backend == "voyage-fallback"


def test_a_timeout_keeps_the_dense_order():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    assert [s.candidate.id for s in reranker(handler).rank("q", CANDIDATES)] == ["c0", "c1", "c2"]


def test_provider_none_returns_the_dense_order_without_a_reranker(store, monkeypatch):
    monkeypatch.setattr(settings, "RERANK_PROVIDER", "none")
    monkeypatch.setattr(r, "_refiner", lambda: (_ for _ in ()).throw(AssertionError("must not build a reranker")))
    store.add([Document(id=f"h:{i}", page_content=f"doc {i}", metadata={"doc_hash": "h", "chunk_index": i}) for i in range(6)])
    assert len(r.retrieve("q", k=3, n=6)) == 3
