import httpx
import pytest

from app.embeddings import VoyageEmbeddings


def _client(seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content)
        seen.append(body)
        # return rows out of order: the class must restore input order
        data = [{"index": i, "embedding": [float(i)]} for i in range(len(body["input"]))][::-1]
        return httpx.Response(200, json={"data": data})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_documents_and_query_use_input_types_and_keep_order():
    seen: list = []
    emb = VoyageEmbeddings("voyage-4-lite", "k", 1024, client=_client(seen))
    assert emb.embed_documents(["a", "b", "c"]) == [[0.0], [1.0], [2.0]]
    emb.embed_query("q")
    assert seen[0]["input_type"] == "document" and seen[0]["output_dimension"] == 1024
    assert seen[1]["input_type"] == "query" and seen[1]["input"] == ["q"]


def test_batches_over_the_limit():
    seen: list = []
    emb = VoyageEmbeddings("voyage-4-lite", "k", 1024, client=_client(seen))
    assert len(emb.embed_documents(["x"] * 300)) == 300
    assert [len(b["input"]) for b in seen] == [128, 128, 44]


def test_http_error_propagates():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429)))
    with pytest.raises(httpx.HTTPStatusError):
        VoyageEmbeddings("voyage-4-lite", "k", 1024, client=client).embed_query("q")
