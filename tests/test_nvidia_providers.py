import json

import httpx
from ragrefine import Candidate

from app.embeddings import NvidiaEmbeddings
from app.rerank import NvidiaReranker


def _client(seen: list, reply):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return reply

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embeddings_send_passage_for_documents_and_no_dimension():
    seen: list = []
    reply = httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    emb = NvidiaEmbeddings("m", "k", 2048, client=_client(seen, reply))
    emb.embed_documents(["a"])
    emb.embed_query("q")
    assert [body["input_type"] for _, body in seen] == ["passage", "query"]
    assert "output_dimension" not in seen[0][1]


def _candidates():
    return [Candidate(id=str(i), text=t, retrieval_rank=i + 1, retrieval_score=0.0) for i, t in enumerate(["a", "b"])]


def test_rerank_orders_by_logit():
    seen: list = []
    reply = httpx.Response(200, json={"rankings": [{"index": 0, "logit": -3.0}, {"index": 1, "logit": -1.0}]})
    ranked = NvidiaReranker("nvidia/r", "k", client=_client(seen, reply)).rank("q", _candidates())
    assert [r.candidate.id for r in ranked] == ["1", "0"]
    assert seen[0][0].endswith("/retrieval/nvidia/r/reranking")
    assert seen[0][1] == {"model": "nvidia/r", "query": {"text": "q"}, "passages": [{"text": "a"}, {"text": "b"}]}


def test_rerank_failure_keeps_dense_order():
    ranked = NvidiaReranker("nvidia/r", "k", client=_client([], httpx.Response(422))).rank("q", _candidates())
    assert [r.candidate.id for r in ranked] == ["0", "1"]
    assert ranked[0].backend == "nvidia-fallback"
