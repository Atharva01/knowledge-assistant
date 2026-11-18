"""The VectorStore contract: what the rest of the app relies on, whichever database is behind it."""
import os
import uuid

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import settings, vectorstore

# Set both to run the Qdrant half of the contract against a real server instead of the in-memory mode, e.g.
#   QDRANT_TEST_URL=http://127.0.0.1:6333 QDRANT_TEST_KEY=... pytest tests/test_vectorstore.py
REAL_URL, REAL_KEY = os.environ.get("QDRANT_TEST_URL", ""), os.environ.get("QDRANT_TEST_KEY", "")
real_server = pytest.mark.skipif(not REAL_URL, reason="needs QDRANT_TEST_URL (a running Qdrant server)")


@pytest.fixture(params=["chroma", "qdrant"])
def store(request, store, monkeypatch):
    """The same contract on both databases (Qdrant here is its in-memory mode unless QDRANT_TEST_URL is set). Overrides conftest's `store`."""
    monkeypatch.setattr(settings, "VECTOR_BACKEND", request.param)
    monkeypatch.setattr(settings, "QDRANT_URL", REAL_URL)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", REAL_KEY)
    prefix = f"t{uuid.uuid4().hex[:8]}"  # a real server keeps its collections: every test gets names of its own and removes them
    monkeypatch.setattr(settings, "COLLECTION", prefix)
    vectorstore._qdrant_client.cache_clear()
    vectorstore.get_vector_store.cache_clear()
    yield vectorstore.get_vector_store()
    if request.param == "qdrant" and REAL_URL:
        client = vectorstore._qdrant_client()
        for c in client.get_collections().collections:
            if c.name.startswith(prefix):
                client.delete_collection(c.name)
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


@real_server
def test_a_real_server_refuses_a_wrong_key_and_a_missing_key(monkeypatch):
    monkeypatch.setattr(settings, "VECTOR_BACKEND", "qdrant")
    monkeypatch.setattr(settings, "QDRANT_URL", REAL_URL)
    for key in ("wrong-key-wrong-key-wrong-key-1234", ""):
        monkeypatch.setattr(settings, "QDRANT_API_KEY", key)
        vectorstore._qdrant_client.cache_clear()
        vectorstore.get_vector_store.cache_clear()
        with pytest.raises(Exception):  # noqa: B017  # the client's own error class differs between versions
            vectorstore.get_vector_store().ping()
    vectorstore._qdrant_client.cache_clear()
    vectorstore.get_vector_store.cache_clear()


@real_server
def test_a_real_server_gets_indexes_on_source_and_doc_hash(store, monkeypatch):
    if not isinstance(store, vectorstore.QdrantStore):
        pytest.skip("Qdrant half only")
    store.add([chunk()])
    schema = vectorstore._qdrant_client().get_collection(store._name).payload_schema
    assert {"source", "doc_hash"} <= set(schema)


@real_server
def test_two_stores_creating_the_same_collection_at_once_both_work(monkeypatch):
    import threading

    monkeypatch.setattr(settings, "VECTOR_BACKEND", "qdrant")
    monkeypatch.setattr(settings, "QDRANT_URL", REAL_URL)
    monkeypatch.setattr(settings, "QDRANT_API_KEY", REAL_KEY)
    monkeypatch.setattr(settings, "COLLECTION", f"t{uuid.uuid4().hex[:8]}")
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16))
    vectorstore._qdrant_client.cache_clear()
    stores = [vectorstore.QdrantStore(vectorstore.collection_name(1), vectorstore._qdrant_client()) for _ in range(6)]
    errors = []

    def write(i, s):
        try:
            s.add([chunk(doc_hash=f"h{i}")])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i, s)) for i, s in enumerate(stores)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and stores[0].count() == 6
    vectorstore._qdrant_client().delete_collection(vectorstore.collection_name(1))
    vectorstore._qdrant_client.cache_clear()
