import logging
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from app import ingest, settings
from app.vectorstore import get_vector_store
from backend import quota
from backend.auth import current_user
from backend.db import get_db, get_session_factory
from backend.models import Document, UploadJob, User
from backend.schemas import DocumentOut, JobOut

log = logging.getLogger(__name__)
READ_FAILED = "Could not read this PDF"  # what the user sees; the real exception goes to the log and documents.error

# Every user has their own library: their own Chroma collection, PDFs and markdown (see app/vectorstore.py).
router = APIRouter(prefix="/documents", tags=["documents"])
_ingest_lock = threading.Lock()  # Chroma's local store has one writer: ingests and deletes take turns
_worker = ThreadPoolExecutor(max_workers=1)  # one ingest at a time, in upload order; the rest show as "waiting"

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
    factory: sessionmaker | None = field(default=None, repr=False)  # where progress is saved; None = not saved (unit tests)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _saved_at: float = field(default=-1e9, repr=False)

    def update(self, stage: str, done: int = 0, total: int = 0) -> None:
        """Ingest progress callback (runs in the worker thread; Docling may call it from several threads)."""
        lo, hi = READING if stage in ("preparing", "reading") else EMBEDDING
        self.stage, self.done, self.total = stage, done, total
        self.percent = max(self.percent, lo + (hi - lo) * done // total if total else lo)  # max(): never backwards
        self.save()

    def save(self, force: bool = False) -> None:
        """Write this job to the database. Progress writes are throttled to one a second (Docling reports every page); start and end are forced."""
        if self.factory is None:
            return
        with self._lock:
            if not force and time.monotonic() - self._saved_at < 1:
                return
            self._saved_at = time.monotonic()
        try:
            with self.factory() as db:  # a short session of its own, so a long ingest never holds a transaction open
                row = db.get(UploadJob, self.id) or UploadJob(id=self.id, user_id=self.user_id)
                row.source, row.state, row.stage, row.done, row.total, row.percent = self.source, self.state, self.stage, self.done, self.total, self.percent
                row.chunks, row.already_ingested, row.error = self.chunks, self.already_ingested, self.error
                row.finished_at = datetime.now(UTC) if self.state in ("done", "failed") else None
                db.add(row)
                db.commit()
        except Exception:
            if force:  # start and end must be recorded
                raise
            # a progress bar is not worth aborting the ingest (e.g. sqlite "database is locked")
            log.warning("could not save progress of job %s", self.id, exc_info=True)


def finish(job: Job, error: str | None = None) -> None:
    job.state, job.error = ("failed" if error else "done"), error
    if not error:
        job.stage, job.percent = "done", 100
    job.save(force=True)
    if job.factory is not None:
        with job.factory() as db:  # forget finished jobs after a day
            db.execute(delete(UploadJob).where(UploadJob.finished_at < datetime.now(UTC) - timedelta(hours=24)))
            db.commit()


def mark_interrupted(factory: sessionmaker) -> None:
    """At startup: a job still queued or running belongs to a process that no longer exists.
    Requires a single uvicorn process: with several, one starting would fail the others' live jobs."""
    with factory() as db:
        db.execute(update(UploadJob).where(UploadJob.state.in_(("queued", "running")))
                   .values(state="failed", error="Interrupted by a restart. Upload it again.", finished_at=datetime.now(UTC)))
        db.commit()


def run_job(job: Job, tmp: str, path: Path, doc_hash: str, factory: sessionmaker) -> None:
    try:
        with _ingest_lock:
            job.state = "running"
            job.save(force=True)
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
        # after the cheap checks, so a rejected file keeps its slot; a 413 mid-stream still counts (the bytes were already read)
        quota.spend(db, user, "uploads")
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
        job = Job(user_id=user.id, source=name, factory=factory)
        try:
            job.save(force=True)  # inside the try: a database error here must not leak the temp dir either
            _worker.submit(run_job, job, tmp, path, ingest.fingerprint(path), factory)
        except Exception:  # our fault, not the client's (a 413 above still counts): give the slot back
            try:
                with factory() as db:
                    quota.refund(db, user, "uploads")
            except Exception:
                log.warning("could not refund the upload slot of %s", name, exc_info=True)  # the original error is what matters
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return job


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(db: Session = Depends(get_db), user: User = Depends(current_user)) -> list[UploadJob]:
    """This user's uploads (running, waiting and finished in the last day), newest first."""
    return list(db.scalars(select(UploadJob).where(UploadJob.user_id == user.id).order_by(UploadJob.created_at.desc(), UploadJob.id.desc())))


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
