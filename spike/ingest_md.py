"""Index each engine's markdown into its own user's library, in an isolated data folder (spike/data), so the existing eval can compare
retrieval quality: the real app.db and Chroma store are never touched.

    python spike/ingest_md.py                                   # users pydocling and rsdocling, all markdown in spike/md/<engine>/
    DATA_DIR=spike/data python -m eval.run --owner pydocling
    DATA_DIR=spike/data python -m eval.run --owner rsdocling

Needs Ollama running (nomic-embed-text). Uses the app's own chunk() / serialize(), so only the PDF-to-markdown step differs."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["DATA_DIR"] = str(ROOT / "spike" / "data")  # before any app import: settings reads it at import time
sys.path.insert(0, str(ROOT))

from alembic.config import Config  # noqa: E402
from sqlalchemy import select  # noqa: E402

from alembic import command  # noqa: E402
from app import ingest, settings  # noqa: E402
from app.vectorstore import get_vector_store  # noqa: E402
from backend.auth import create_user  # noqa: E402
from backend.db import SessionLocal  # noqa: E402
from backend.models import User  # noqa: E402

USERS = {"docling": "pydocling", "docling_rs": "rsdocling"}  # usernames need 3+ characters
PDF_DIRS = [ROOT / "docs/raw/u1", ROOT / "docs/raw/u2"]


def pdf_for(stem: str) -> Path:
    return next(p for d in PDF_DIRS for p in d.glob("*.pdf") if p.stem == stem)


def main() -> None:
    (ROOT / "spike" / "data").mkdir(exist_ok=True)
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    with SessionLocal() as db:
        ids = {}
        for engine, name in USERS.items():
            user = db.scalar(select(User).where(User.username == name)) or create_user(db, name, "spike-password")
            ids[engine] = user.id
    for engine, owner in ids.items():
        store, total, started = get_vector_store(owner), 0, time.perf_counter()
        for md_file in sorted((ROOT / "spike" / "md" / engine).glob("*.md")):
            pdf = pdf_for(md_file.stem)
            docs = ingest.serialize(ingest.chunk(ingest.clean_markdown(md_file.read_text(encoding="utf-8"))), ingest.fingerprint(pdf), pdf.name)
            for i in range(0, len(docs), settings.BATCH_SIZE):
                batch = docs[i : i + settings.BATCH_SIZE]
                store.add_documents(batch, ids=[d.id for d in batch])  # same ids: a rerun overwrites
            total += len(docs)
            print(f"{USERS[engine]:<9} {pdf.name[:44]:<44} {len(docs):>4} chunks")
        print(f"{USERS[engine]}: {total} chunks in {time.perf_counter() - started:.0f}s\n")


if __name__ == "__main__":
    main()
