from langchain_core.documents import Document

from app import retrieve as r
from app.lexical import BM25, rrf


def doc(i, text, source="a.pdf"):
    return Document(id=f"h:{i}", page_content=text, metadata={"doc_hash": "h", "chunk_index": i, "source": source})


def test_bm25_ranks_the_rare_exact_code_first():
    docs = [doc(0, "payment failed, retry later"), doc(1, "error E-4012 payment timed out"), doc(2, "error E-4013 payment declined")]
    ranked = [d.id for d, _ in BM25(docs).search("customer sees error E-4012", k=3)]
    assert ranked[0] == "h:1"  # "4012" occurs in one chunk only, so it outweighs the shared words


def test_bm25_returns_nothing_when_no_word_matches():
    assert BM25([doc(0, "alpha beta")]).search("gamma", k=3) == []


def test_bm25_source_filter():
    docs = [doc(0, "needle", "a.pdf"), doc(1, "needle needle", "b.pdf")]
    assert [d.id for d, _ in BM25(docs).search("needle", k=3, source="a.pdf")] == ["h:0"]


def test_rrf_matches_the_worked_example():
    vector = ["Slow checkout", "E-4013", "Retry guidance", "E-4012", "Failed payments", "Payment methods"]
    keyword = ["E-4012", "E-4013", "Slow checkout", "Failed payments", "Retry guidance", "Payment methods"]
    fused = rrf([vector, keyword])
    assert [c for c, _ in fused][:3] == ["Slow checkout", "E-4013", "E-4012"]
    assert round(fused[0][1], 5) == 0.03227  # 1/61 + 1/63


def test_hybrid_retrieve_finds_a_chunk_the_dense_pool_leaves_out(store, fake_rerank):
    store.add([doc(i, f"hay {i}") for i in range(9)] + [doc(9, "needle zq4012")])
    # the pool holds 2 of 10 chunks and the fake embedding knows nothing about "zq4012"; the keyword list puts the chunk in the pool anyway
    assert r.retrieve("zq4012", k=1, n=2)[0].id == "h:9"


def test_keyword_index_follows_writes(store):
    store.add([doc(0, "alpha")])
    assert [d.id for d, _ in store.keyword_search("alpha", 5)] == ["h:0"]
    store.add([doc(1, "alpha alpha")])  # a write drops the index, so the new chunk is searchable at once
    assert {d.id for d, _ in store.keyword_search("alpha", 5)} == {"h:0", "h:1"}
    store.delete("h")  # a deleted document must never come back from the keyword list
    assert store.keyword_search("alpha", 5) == []


def test_hybrid_can_be_switched_off(store, fake_rerank, monkeypatch):
    monkeypatch.setattr(r.settings, "HYBRID_SEARCH", False)
    store.add([doc(i, f"hay {i}") for i in range(3)])

    def boom(*a, **k):
        raise AssertionError("no keyword search when HYBRID_SEARCH is off")

    monkeypatch.setattr(type(store), "keyword_search", boom)
    assert len(r.retrieve("hay", k=2, n=3)) == 2
