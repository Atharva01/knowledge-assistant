import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from sqlalchemy import select

from app import inference, ingest
from backend.main import app
from backend.models import Document as DocumentRow

client = TestClient(app)  # no `with`: skips the lifespan, so no model warm-up in tests


def chunk(i, source="a.pdf", doc_hash="h1", n=2):
    return Document(
        id=f"{doc_hash}:{i}", page_content=f"text {i}",
        metadata={"doc_hash": doc_hash, "source": source, "headings": f"Sec {i}", "chunk_index": i, "n_chunks": n},
    )


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(inference, "answer", lambda q, owner=None: inference.Answer("It is 42 [1].", [chunk(0)]))
    r = client.post("/ask", json={"question": "meaning?"})
    assert r.status_code == 200
    assert r.json() == {
        "answer": "It is 42 [1].",
        "sources": [{"source": "a.pdf", "headings": "Sec 0", "chunk_index": 0, "text": "text 0"}],
    }


def test_ask_rejects_empty_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_llm_failure_is_502(monkeypatch):
    def boom(q, owner=None):
        raise RuntimeError("deepseek down")

    monkeypatch.setattr(inference, "answer", boom)
    assert client.post("/ask", json={"question": "q"}).status_code == 502


def test_documents_list_and_delete(user_store):
    user_store.add_documents([chunk(0), chunk(1), chunk(0, "b.pdf", "h2", 1)])
    docs = client.get("/documents").json()
    assert docs == [
        {"doc_hash": "h1", "source": "a.pdf", "n_chunks": 2},
        {"doc_hash": "h2", "source": "b.pdf", "n_chunks": 1},
    ]
    assert client.delete("/documents/h1").status_code == 204
    assert [d["doc_hash"] for d in client.get("/documents").json()] == ["h2"]
    assert client.delete("/documents/h1").status_code == 404


def test_upload_ingests_then_reports_already_ingested(monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None: None if calls else (calls.append(p.name) or 3))
    files = {"file": ("../evil/a.pdf", b"%PDF fake", "application/pdf")}
    first = client.post("/documents", files=files).json()
    assert first["status"] == "ingested" and first["chunks"] == 3 and first["source"] == "a.pdf"  # path stripped
    second = client.post("/documents", files=files).json()
    assert second["status"] == "already_ingested" and second["chunks"] is None
    assert second["doc_hash"] == first["doc_hash"]


def test_upload_rejects_non_pdf():
    r = client.post("/documents", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 415


def test_delete_removes_stored_markdown(user_store, tester):
    user_store.add_documents([chunk(0, doc_hash="h9", n=1)])
    md = ingest.markdown_path("a.pdf", tester.id)  # chunk() defaults to source a.pdf
    md.parent.mkdir(parents=True), md.write_text("# x", encoding="utf-8")
    assert client.delete("/documents/h9").status_code == 204
    assert not md.exists()


def test_upload_records_status_and_delete_removes_the_row(_tmp_db, user_store, tester, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None: 3)
    doc = client.post("/documents", files={"file": ("a.pdf", b"%PDF fake", "application/pdf")}).json()
    with _tmp_db() as db:
        row = db.scalars(select(DocumentRow).where(DocumentRow.user_id == tester.id, DocumentRow.doc_hash == doc["doc_hash"])).one()
        assert (row.source, row.status, row.error) == ("a.pdf", "ingested", None)
    user_store.add_documents([chunk(0, doc_hash=doc["doc_hash"], n=1)])
    assert client.delete(f"/documents/{doc['doc_hash']}").status_code == 204
    with _tmp_db() as db:
        assert db.scalars(select(DocumentRow)).all() == []


def test_failed_ingest_is_recorded_then_surfaces(_tmp_db, monkeypatch):
    def broken(p, owner=None):
        raise RuntimeError("docling crashed")

    monkeypatch.setattr(ingest, "ingest", broken)
    failing = TestClient(app, raise_server_exceptions=False)
    r = failing.post("/documents", files={"file": ("a.pdf", b"%PDF fake", "application/pdf")})
    assert r.status_code == 500
    with _tmp_db() as db:
        row = db.scalars(select(DocumentRow)).one()
        assert row.status == "failed" and "docling crashed" in row.error


def test_upload_name_clash_is_409(monkeypatch):
    def clash(p, owner=None):
        raise FileExistsError("a.pdf already exists in docs/raw with different content")

    monkeypatch.setattr(ingest, "ingest", clash)
    r = client.post("/documents", files={"file": ("a.pdf", b"%PDF other", "application/pdf")})
    assert r.status_code == 409
