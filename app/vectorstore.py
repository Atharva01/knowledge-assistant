from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma

from app import settings
from app.embeddings import get_embeddings


def collection_name(owner: int | None) -> str:
    """Every user has their own collection (their own index: a search can never see another user's chunks).
    `owner=None` is the legacy shared collection, used by scripts, evals and documents from before accounts existed."""
    return settings.COLLECTION if owner is None else f"{settings.COLLECTION}_u{owner}"


def owner_subdir(owner: int | None) -> Path:
    """Where an owner's PDFs and markdown live under docs/raw and docs/processed."""
    return Path() if owner is None else Path(f"u{owner}")


@lru_cache(maxsize=None)
def get_vector_store(owner: int | None = None) -> Chroma:
    """The one place that knows about the storage backend. Created once per process and owner."""
    return Chroma(
        collection_name=collection_name(owner),
        embedding_function=get_embeddings(),
        persist_directory=settings.CHROMA_PATH,
        # only applied when the collection is first created; changing it later means deleting chroma_db/
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
