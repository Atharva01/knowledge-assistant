import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import ingest
from app.vectorstore import get_vector_store
from backend.auth import current_user
from backend.db import get_db
from backend.models import Document, User
from backend.schemas import DocumentOut, IngestResponse

# Every user has their own library: their own Chroma collection, PDFs and markdown (see app/vectorstore.py).
router = APIRouter(prefix="/documents", tags=["documents"])
_ingest_lock = threading.Lock()  # ponytail: Chroma's local store has one writer, so ingests run one at a time; add a job queue if uploads must not wait


def record(db: Session, user_id: int, doc_hash: str, source: str, status: str, error: str | None) -> None:
    """Insert or update this user's row for the document."""
    row = db.scalar(select(Document).where(Document.user_id == user_id, Document.doc_hash == doc_hash))
    if row is None:
        row = Document(user_id=user_id, doc_hash=doc_hash)
        db.add(row)
    row.source, row.status, row.error = source, status, error
    db.commit()


@router.get("", response_model=list[DocumentOut])
def list_documents(user: User = Depends(current_user)) -> list[DocumentOut]:
    rows = get_vector_store(user.id).get(include=["metadatas"])["metadatas"]
    docs = {m["doc_hash"]: DocumentOut(doc_hash=m["doc_hash"], source=m["source"], n_chunks=m["n_chunks"]) for m in rows}
    return sorted(docs.values(), key=lambda d: d.source)


@router.post("", response_model=IngestResponse)
def upload_document(file: UploadFile, db: Session = Depends(get_db), user: User = Depends(current_user)) -> IngestResponse:
    # ponytail: synchronous (request blocks while Docling + embedding run); add a status field + background task if it times out
    name = Path(file.filename or "").name  # basename only: no path traversal; it becomes the stored `source`
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "only .pdf files are supported")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        doc_hash = ingest.fingerprint(path)
        try:
            with _ingest_lock:
                n = ingest.ingest(path, user.id)
        except FileExistsError as e:  # same file name already stored with different content
            raise HTTPException(409, str(e)) from e
        except Exception as e:  # Docling / embedding failure: keep a record of it, then let it surface as a 500
            record(db, user.id, doc_hash, name, "failed", f"{type(e).__name__}: {e}"[:500])
            raise
    record(db, user.id, doc_hash, name, "ingested", None)
    return IngestResponse(
        doc_hash=doc_hash, source=name, status="already_ingested" if n is None else "ingested", chunks=n
    )


@router.delete("/{doc_hash}", status_code=204)
def delete_document(doc_hash: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> None:
    store = get_vector_store(user.id)  # only this user's collection is searched: another user's hash is simply "no such document"
    with _ingest_lock:
        rows = store.get(where={"doc_hash": doc_hash}, limit=1, include=["metadatas"])
        if not rows["ids"]:
            raise HTTPException(404, "no such document")
        store.delete(where={"doc_hash": doc_hash})
        ingest.markdown_path(rows["metadatas"][0]["source"], user.id).unlink(missing_ok=True)  # the raw PDF is kept on purpose
    if row := db.scalar(select(Document).where(Document.user_id == user.id, Document.doc_hash == doc_hash)):
        db.delete(row)
        db.commit()
