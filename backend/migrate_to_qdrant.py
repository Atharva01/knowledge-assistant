"""Copy every Chroma collection into Qdrant, vectors included (nothing is embedded again):
    python -m backend.migrate_to_qdrant
Needs QDRANT_URL and QDRANT_API_KEY (the server the app will use). Stop the app first: Chroma is a single-writer local store.
Safe to run again: a chunk keeps the same Qdrant id, so a second run overwrites with the same data. Chroma is only read, never
changed, so going back is just setting VECTOR_BACKEND=chroma. When it finishes, set VECTOR_BACKEND=qdrant and restart the app."""
import re
import sys

import chromadb
from chromadb.api import ClientAPI
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from app import settings
from app.vectorstore import QdrantStore, _qdrant_client  # pyright: ignore[reportPrivateUsage]

PAGE = 256  # chunks read from Chroma and written to Qdrant at a time


def collection_names(client: ClientAPI) -> list[str]:
    """Our collections only: the legacy shared one ("docs") and the per-user ones ("docs_u<id>")."""
    mine = re.compile(rf"{re.escape(settings.COLLECTION)}(_u\d+)?")
    return sorted(n for n in (str(getattr(c, "name", c)) for c in client.list_collections()) if mine.fullmatch(n))


def copy_collection(chroma: ClientAPI, name: str, qdrant: QdrantClient) -> tuple[int, int]:
    """Copy one collection. Returns (chunks in Chroma, chunks in Qdrant afterwards)."""
    source = chroma.get_collection(name)
    target = QdrantStore(name, qdrant)
    total = source.count()
    for offset in range(0, total, PAGE):
        rows = source.get(limit=PAGE, offset=offset, include=["documents", "metadatas", "embeddings"])
        texts, metas = rows["documents"] or [], rows["metadatas"] or []
        chunks = [Document(id=i, page_content=t, metadata=dict(m)) for i, t, m in zip(rows["ids"], texts, metas, strict=True)]
        target.add_embedded(chunks, [[float(x) for x in v] for v in (rows["embeddings"] if rows["embeddings"] is not None else [])])
    return total, target.count()


def migrate(chroma_path: str, qdrant: QdrantClient, out=print) -> bool:
    """Copy all our collections. Returns True when every collection ends with the same number of chunks on both sides."""
    chroma = chromadb.PersistentClient(chroma_path)
    names = collection_names(chroma)
    if not names:
        out(f"no collections to copy in {chroma_path} (wrong DATA_DIR?)")
        return True
    ok = True
    for name in names:
        before, after = copy_collection(chroma, name, qdrant)
        same = before == after
        ok &= same
        out(f"{name}: {before} chunks in Chroma, {after} in Qdrant {'(same)' if same else '(DIFFERENT: check before switching)'}")
    return ok


def main() -> None:
    if not settings.QDRANT_URL:
        sys.exit("QDRANT_URL is empty: set it to the Qdrant server (and QDRANT_API_KEY); an in-memory copy would be lost at once")
    ok = migrate(settings.CHROMA_PATH, _qdrant_client())
    if not ok:
        sys.exit("some collections differ; do not switch yet")
    print("done: set VECTOR_BACKEND=qdrant and restart the app")


if __name__ == "__main__":
    main()
