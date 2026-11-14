from pathlib import Path

import pytest
from conftest import settle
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
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: None if calls else (calls.append(p.name) or 3))
    files = {"file": ("../evil/a.pdf", b"%PDF-fake", "application/pdf")}
    r = client.post("/documents", files=files)
    assert r.status_code == 202  # accepted: the work happens in the background
    first = settle(client)[0]
    assert (first["state"], first["percent"], first["chunks"], first["source"]) == ("done", 100, 3, "a.pdf")  # path stripped
    client.post("/documents", files=files)
    second = settle(client)[0]
    assert second["state"] == "done" and second["already_ingested"] and second["chunks"] is None


def test_upload_rejects_non_pdf():
    r = client.post("/documents", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 415


def test_upload_rejects_a_file_that_is_not_a_pdf_inside():
    r = client.post("/documents", files={"file": ("a.pdf", b"MZ not a pdf", "application/pdf")})
    assert r.status_code == 415


def test_upload_over_the_limit_is_413_and_leaves_no_folder(monkeypatch):
    from backend.routes import documents

    monkeypatch.setattr(documents.settings, "MAX_UPLOAD_BYTES", 1000)
    made = []
    real = documents.tempfile.mkdtemp
    monkeypatch.setattr(documents.tempfile, "mkdtemp", lambda: made.append(real()) or made[-1])
    # small enough to pass the Content-Length check (limit + 1 MB), big enough to trip the byte count in the route
    r = client.post("/documents", files={"file": ("a.pdf", b"%PDF-" + b"x" * 2000, "application/pdf")})
    assert r.status_code == 413
    assert made and not any(Path(p).exists() for p in made)
    # a body far over the limit is refused from its header alone, before the route runs
    r = client.post("/documents", files={"file": ("a.pdf", b"%PDF-" + b"x" * (2 << 20), "application/pdf")})
    assert r.status_code == 413


def test_chunked_upload_over_the_limit_is_413_before_the_route_runs(monkeypatch):
    from backend.routes import documents

    monkeypatch.setattr(documents.settings, "MAX_UPLOAD_BYTES", 1000)
    made = []
    monkeypatch.setattr(documents.tempfile, "mkdtemp", lambda: made.append(1))

    def body():  # a generator body goes out chunked: no Content-Length for the middleware to check
        for _ in range(3):
            yield b"x" * (1 << 20)

    r = client.post("/documents", content=body(), headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert not made  # refused while the body streamed in, the route never started


def test_delete_removes_stored_markdown(user_store, tester):
    user_store.add_documents([chunk(0, doc_hash="h9", n=1)])
    md = ingest.markdown_path("a.pdf", tester.id)  # chunk() defaults to source a.pdf
    md.parent.mkdir(parents=True), md.write_text("# x", encoding="utf-8")
    assert client.delete("/documents/h9").status_code == 204
    assert not md.exists()


def test_upload_records_status_and_delete_removes_the_row(_tmp_db, user_store, tester, monkeypatch):
    monkeypatch.setattr(ingest, "ingest", lambda p, owner=None, progress=None: 3)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})
    settle(client)
    with _tmp_db() as db:
        row = db.scalars(select(DocumentRow).where(DocumentRow.user_id == tester.id)).one()
        assert (row.source, row.status, row.error) == ("a.pdf", "ingested", None)
        doc_hash = row.doc_hash
    user_store.add_documents([chunk(0, doc_hash=doc_hash, n=1)])
    assert client.delete(f"/documents/{doc_hash}").status_code == 204
    with _tmp_db() as db:
        assert db.scalars(select(DocumentRow)).all() == []


def test_failed_ingest_is_recorded_and_shown_on_the_job(_tmp_db, monkeypatch):
    def broken(p, owner=None, progress=None):
        raise RuntimeError("docling crashed")

    monkeypatch.setattr(ingest, "ingest", broken)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})
    job = settle(client)[0]
    assert job["state"] == "failed" and job["error"] == "Could not read this PDF"  # no exception text for the user
    with _tmp_db() as db:
        row = db.scalars(select(DocumentRow)).one()
        assert row.status == "failed" and "docling crashed" in row.error  # kept for diagnosis


def test_upload_name_clash_fails_the_job_with_the_reason(monkeypatch):
    def clash(p, owner=None, progress=None):
        raise FileExistsError("a.pdf already exists in docs/raw with different content")

    monkeypatch.setattr(ingest, "ingest", clash)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-other", "application/pdf")})
    job = settle(client)[0]
    assert job["state"] == "failed" and "already exists" in job["error"]


def test_job_percent_follows_the_stages_and_never_goes_backwards(monkeypatch):
    seen = []

    def slow(p, owner=None, progress=None):
        for stage, done, total in [("reading", 1, 4), ("reading", 4, 4), ("reading", 3, 4), ("embedding", 0, 2), ("embedding", 2, 2)]:
            progress(stage, done, total)
            seen.append(next(iter(documents._jobs.values())).percent)
        return 2

    from backend.routes import documents

    monkeypatch.setattr(ingest, "ingest", slow)
    client.post("/documents", files={"file": ("a.pdf", b"%PDF-fake", "application/pdf")})
    settle(client)
    assert seen == sorted(seen) and seen[1] == seen[2]  # a late, out-of-order page event does not move the bar back
    assert 0 < seen[0] < seen[1] <= 75 and seen[-1] == 100
