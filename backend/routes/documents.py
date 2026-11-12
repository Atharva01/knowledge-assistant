import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app import ingest
from app.vectorstore import get_vector_store
from backend.auth import current_user
from backend.db import get_db
from backend.models import Document
from backend.schemas import DocumentOut, IngestResponse

# The document library is shared: any logged-in user can list, upload and delete.
router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(current_user)])
_ingest_lock = threading.Lock()  # ponytail: Chroma's local store has one writer, so ingests run one at a time; add a job queue if uploads must not wait


@router.get("", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    rows = get_vector_store().get(include=["metadatas"])["metadatas"]
    docs = {m["doc_hash"]: DocumentOut(doc_hash=m["doc_hash"], source=m["source"], n_chunks=m["n_chunks"]) for m in rows}
    return sorted(docs.values(), key=lambda d: d.source)


@router.post("", response_model=IngestResponse)
def upload_document(file: UploadFile, db: Session = Depends(get_db)) -> IngestResponse:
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
                n = ingest.ingest(path)
        except FileExistsError as e:  # same file name already stored with different content
            raise HTTPException(409, str(e)) from e
        except Exception as e:  # Docling / embedding failure: keep a record of it, then let it surface as a 500
            db.merge(Document(doc_hash=doc_hash, source=name, status="failed", error=f"{type(e).__name__}: {e}"[:500]))
            db.commit()
            raise
    db.merge(Document(doc_hash=doc_hash, source=name, status="ingested", error=None))
    db.commit()
    return IngestResponse(
        doc_hash=doc_hash, source=name, status="already_ingested" if n is None else "ingested", chunks=n
    )


@router.delete("/{doc_hash}", status_code=204)
def delete_document(doc_hash: str, db: Session = Depends(get_db)) -> None:
    store = get_vector_store()
    with _ingest_lock:
        rows = store.get(where={"doc_hash": doc_hash}, limit=1, include=["metadatas"])
        if not rows["ids"]:
            raise HTTPException(404, "no such document")
        store.delete(where={"doc_hash": doc_hash})
        ingest.markdown_path(rows["metadatas"][0]["source"]).unlink(missing_ok=True)  # the raw PDF is kept on purpose
    if row := db.get(Document, doc_hash):
        db.delete(row)
        db.commit()
