"""The VectorStore contract: what the rest of the app relies on, whichever database is behind it."""
import pytest
from langchain_core.documents import Document

from app import settings, vectorstore


@pytest.fixture(params=["chroma", "qdrant"])
def store(request, store, monkeypatch):
    """The same contract on both databases (Qdrant here is its in-memory mode: no server needed). Overrides conftest's `store`."""
    monkeypatch.setattr(settings, "VECTOR_BACKEND", request.param)
    monkeypatch.setattr(settings, "QDRANT_URL", "")
    vectorstore._qdrant_client.cache_clear()
    vectorstore.get_vector_store.cache_clear()
    yield vectorstore.get_vector_store()
    vectorstore.get_vector_store.cache_clear()
    vectorstore._qdrant_client.cache_clear()


def chunk(source="a.pdf", doc_hash="h1", i=0, n=1, text="needle"):
    return Document(id=f"{doc_hash}:{i}", page_content=f"{text} {i}", metadata={
        "doc_hash": doc_hash, "source": source, "headings": "Sec", "chunk_index": i, "n_chunks": n})


def test_adding_the_same_chunk_twice_keeps_one_copy(store):
    store.add([chunk()])
    store.add([chunk()])
    assert store.count() == 1


def test_search_returns_chunks_with_their_ids_and_a_distance(store):
    store.add([chunk(i=0), chunk(i=1, n=2)])
    hits = store.search("needle 0", k=5)
    assert {d.id for d, _ in hits} == {"h1:0", "h1:1"}
    assert hits[0][0].id == "h1:0" and hits[0][1] <= hits[1][1]  # nearest first, lower distance is closer


def test_search_can_be_limited_to_one_source(store):
    store.add([chunk("a.pdf", "h1"), chunk("b.pdf", "h2")])
    assert {d.metadata["source"] for d, _ in store.search("needle", k=5, source="b.pdf")} == {"b.pdf"}


def test_scan_filters_by_source_and_by_hash_and_by_both(store):
    store.add([chunk("a.pdf", "h1", 0, 2), chunk("a.pdf", "h1", 1, 2), chunk("b.pdf", "h2")])
    assert len(store.scan()) == 3
    assert len(store.scan(source="a.pdf")) == 2
    assert [d.id for d in store.scan(doc_hash="h2")] == ["h2:0"]
    assert [d.id for d in store.scan(source="a.pdf", doc_hash="h2")] == []


def test_scan_returns_text_only_when_asked(store):
    store.add([chunk()])
    assert store.scan()[0].page_content == ""
    assert store.scan(with_text=True)[0].page_content == "needle 0"


def test_scan_reads_every_chunk_not_just_a_page(store):
    store.add([chunk(i=i, n=300) for i in range(300)])
    assert len(store.scan()) == 300


def test_delete_removes_one_document_only(store):
    store.add([chunk("a.pdf", "h1"), chunk("b.pdf", "h2")])
    store.delete("h1")
    assert [d.id for d in store.scan()] == ["h2:0"]


def test_delete_ids_removes_single_chunks(store):
    store.add([chunk(i=0, n=2), chunk(i=1, n=2)])
    store.delete_ids(["h1:0"])
    assert [d.id for d in store.scan()] == ["h1:1"]


def test_an_empty_store_scans_and_searches_empty(store):
    assert store.scan() == [] and store.search("x", k=3) == [] and store.count() == 0


def test_each_owner_has_their_own_chunks(store):
    store.add([chunk("legacy.pdf")])
    vectorstore.get_vector_store(5).add([chunk("mine.pdf", "h9")])
    assert [d.metadata["source"] for d in vectorstore.get_vector_store(5).scan()] == ["mine.pdf"]
    assert [d.metadata["source"] for d in store.scan()] == ["legacy.pdf"]
    assert vectorstore.get_vector_store(6).scan() == []


def test_ping_succeeds_on_a_working_store(store):
    store.ping()


def test_a_chunk_without_an_id_is_refused(store):
    with pytest.raises(ValueError, match="needs an id"):
        store.add([Document(page_content="x", metadata={"doc_hash": "h", "source": "a.pdf", "headings": "", "chunk_index": 0, "n_chunks": 1})])


def import_settings(**env):
    """Import app.settings in a fresh interpreter with these environment variables (it reads them once, at import)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(settings.__file__).resolve().parent.parent
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("VECTOR_", "QDRANT_"))}
    return subprocess.run([sys.executable, "-c", "import app.settings"], cwd=root, env={**clean, **env}, capture_output=True, text=True)


def test_a_mistyped_backend_stops_the_server():
    result = import_settings(VECTOR_BACKEND="qdrnat")
    assert result.returncode != 0 and "VECTOR_BACKEND must be" in result.stderr


def test_qdrant_without_an_api_key_stops_the_server():
    result = import_settings(VECTOR_BACKEND="qdrant", QDRANT_URL="http://qdrant:6333")
    assert result.returncode != 0 and "QDRANT_API_KEY must be set" in result.stderr


def test_qdrant_with_a_key_or_in_memory_starts():
    assert import_settings(VECTOR_BACKEND="qdrant", QDRANT_URL="http://qdrant:6333", QDRANT_API_KEY="k" * 32).returncode == 0
    assert import_settings(VECTOR_BACKEND="qdrant").returncode == 0  # no URL = in-memory, for tests
    assert import_settings().returncode == 0  # default: chroma
