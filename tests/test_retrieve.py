from langchain_core.documents import Document

from app import retrieve as r


def fill(store, n=10, needle_at=7):
    docs = [Document(id=f"h:{i}", page_content=("needle " * 3 if i == needle_at else f"hay {i}"),
                     metadata={"doc_hash": "h", "chunk_index": i}) for i in range(n)]
    store.add(docs)


def test_reranker_promotes_best_chunk_to_top(store, fake_rerank):
    fill(store)
    top = r.retrieve("anything", k=3, n=10)
    assert top[0].id == "h:7"  # fake embeddings put it anywhere in the pool; the reranker puts it first
    assert len(top) == 3


def test_returns_stored_documents_from_pool(store, fake_rerank):
    fill(store)
    top = r.retrieve("anything", k=5, n=4)  # pool of 4: output must be a subset of it
    assert len(top) == 4
    assert all(d.metadata["doc_hash"] == "h" and d.page_content for d in top)


def test_empty_store_skips_the_model(store, monkeypatch):
    def boom():
        raise AssertionError("must not load the reranker")

    monkeypatch.setattr(r, "_refiner", boom)
    assert r.retrieve("q") == []


def test_source_filter_restricts_the_search(store, fake_rerank):
    store.add([
        Document(id="a:0", page_content="needle needle", metadata={"doc_hash": "a", "source": "a.pdf", "chunk_index": 0}),
        Document(id="b:0", page_content="hay", metadata={"doc_hash": "b", "source": "b.pdf", "chunk_index": 0}),
    ])
    assert [d.id for d in r.retrieve("q", source="b.pdf")] == ["b:0"]  # a.pdf has the better passage but is filtered out
    assert {d.id for d in r.retrieve("q")} == {"a:0", "b:0"}


def test_retrieve_scored_returns_the_best_reranker_score(store, fake_rerank):
    fill(store)
    docs, score = r.retrieve_scored("anything", k=3, n=10)
    assert docs[0].id == "h:7" and score == 3.0  # FakeCrossEncoder counts 'needle'


def test_retrieve_scored_on_an_empty_store_is_the_weakest_score(store):
    assert r.retrieve_scored("q") == ([], float("-inf"))
