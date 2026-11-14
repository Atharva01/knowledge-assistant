import logging
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app import ingest, settings
from app.vectorstore import get_vector_store
from backend import quota
from backend.auth import current_user
from backend.db import get_db, get_session_factory
from backend.models import Document, User
from backend.schemas import DocumentOut, JobOut

log = logging.getLogger(__name__)
READ_FAILED = "Could not read this PDF"  # what the user sees; the real exception goes to the log and documents.error

# Every user has their own library: their own Chroma collection, PDFs and markdown (see app/vectorstore.py).
router = APIRouter(prefix="/documents", tags=["documents"])
_ingest_lock = threading.Lock()  # Chroma's local store has one writer: ingests and deletes take turns
_worker = ThreadPoolExecutor(max_workers=1)  # one ingest at a time, in upload order; the rest show as "waiting"
_jobs: dict[str, "Job"] = {}  # ponytail: in memory, so a server restart forgets them (the page then says "interrupted"); use a table if jobs must survive restarts

# Where a job is on the 0-100 bar. Docling's page loop is by far the slowest part, so it gets most of the bar.
READING = (3, 75)
EMBEDDING = (75, 100)


@dataclass
class Job:
    user_id: int
    source: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    stage: str = "waiting"
    done: int = 0
    total: int = 0
    percent: int = 0
    chunks: int | None = None
    already_ingested: bool = False
    error: str | None = None
    finished_at: float = 0.0

    def update(self, stage: str, done: int = 0, total: int = 0) -> None:
        """Ingest progress callback (runs in the worker thread; Docling may call it from several threads)."""
        lo, hi = READING if stage in ("preparing", "reading") else EMBEDDING
        self.stage, self.done, self.total = stage, done, total
        self.percent = max(self.percent, lo + (hi - lo) * done // total if total else lo)  # max(): never backwards


def finish(job: Job, error: str | None = None) -> None:
    job.state, job.error, job.finished_at = ("failed" if error else "done"), error, time.time()
    if not error:
        job.stage, job.percent = "done", 100
    cutoff = time.time() - 3600  # forget finished jobs after an hour
    for k in [k for k, j in _jobs.items() if j.finished_at and j.finished_at < cutoff]:
        del _jobs[k]


def run_job(job: Job, tmp: str, path: Path, doc_hash: str, factory: sessionmaker) -> None:
    try:
        with _ingest_lock:
            job.state = "running"
            job.update("preparing")
            n = ingest.ingest(path, job.user_id, job.update)
        with factory() as db:
            record(db, job.user_id, doc_hash, job.source, "ingested", None)
        job.chunks, job.already_ingested = n, n is None
        finish(job)
    except FileExistsError as e:  # same file name already stored with different content
        finish(job, str(e))
    except Exception as e:  # Docling / embedding failure: keep a record of it too
        log.exception("ingest of %s failed", job.source)
        with factory() as db:
            record(db, job.user_id, doc_hash, job.source, "failed", f"{type(e).__name__}: {e}"[:500])
        finish(job, READ_FAILED)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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


@router.post("", response_model=JobOut, status_code=202)
def upload_document(
    file: UploadFile, factory: sessionmaker = Depends(get_session_factory), user: User = Depends(current_user),
) -> Job:
    """Save the upload and queue its ingest; returns at once. Progress: GET /documents/jobs."""
    name = Path(file.filename or "").name  # basename only: no path traversal; it becomes the stored `source`
    if not name.lower().endswith(".pdf"):
        raise HTTPException(415, "only .pdf files are supported")
    head = file.file.read(5)
    if head != b"%PDF-":  # the extension alone proves nothing
        raise HTTPException(415, "this file is not a PDF")
    with factory() as db:
        quota.spend(db, user, "uploads")  # after the cheap checks, so a rejected file keeps its slot; a 413 mid-stream still counts (the bytes were already read)
    tmp = tempfile.mkdtemp()  # the job deletes it when it ends
    path = Path(tmp) / name
    try:
        with open(path, "wb") as f:  # the upload is closed once this request ends, so it must be copied now
            f.write(head)
            size = len(head)
            while block := file.file.read(1 << 20):
                size += len(block)
                if size > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"file is larger than {settings.MAX_UPLOAD_BYTES // (1 << 20)} MB")
                f.write(block)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    job = Job(user_id=user.id, source=name)
    _jobs[job.id] = job
    _worker.submit(run_job, job, tmp, path, ingest.fingerprint(path), factory)
    return job


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(user: User = Depends(current_user)) -> list[Job]:
    """This user's uploads (running, waiting and recently finished), newest first."""
    return [j for j in reversed(list(_jobs.values())) if j.user_id == user.id]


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
