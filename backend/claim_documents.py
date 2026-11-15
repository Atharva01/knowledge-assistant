"""Give the documents ingested before accounts existed (the shared "docs" collection) to one user:
    python -m backend.claim_documents <username>
Stop the server first (Chroma is a single-writer local store). Moves the collection, the PDFs in docs/raw and the
markdown in docs/processed into that user's own spaces. Refuses if the user already has documents."""
import shutil
import sys
from typing import cast

import chromadb
from sqlalchemy import select, update

from app import settings
from app.vectorstore import collection_name, owner_subdir
from backend.db import SessionLocal
from backend.models import Document, User


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m backend.claim_documents <username>")
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.username == sys.argv[1].strip().lower()))
        if user is None:
            sys.exit(f"no user {sys.argv[1]!r}")
        client = chromadb.PersistentClient(settings.CHROMA_PATH)
        names = {cast(str, getattr(c, "name", c)) for c in client.list_collections()}  # some chromadb versions return plain names
        target = collection_name(user.id)
        if collection_name(None) not in names:
            sys.exit("there are no legacy documents to claim")
        if target in names:
            sys.exit(f"{user.username} already has documents ({target}); nothing was changed")
        client.get_collection(collection_name(None)).modify(name=target)
        for root, suffix in ((settings.RAW_DIR, "*.pdf"), (settings.MARKDOWN_DIR, "*.md")):
            dest = root / owner_subdir(user.id)
            dest.mkdir(parents=True, exist_ok=True)
            for f in root.glob(suffix):
                shutil.move(f, dest / f.name)
        db.execute(update(Document).where(Document.user_id.is_(None)).values(user_id=user.id))
        db.commit()
    print(f"{user.username} now owns the legacy documents ({target})")


if __name__ == "__main__":
    main()
