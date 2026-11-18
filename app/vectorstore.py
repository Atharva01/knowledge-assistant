from functools import cache
from pathlib import Path

from chromadb.api.types import Where
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app import settings
from app.embeddings import get_embeddings


def collection_name(owner: int | None) -> str:
    """Every user has their own collection (their own index: a search can never see another user's chunks).
    `owner=None` is the legacy shared collection, used by scripts, evals and documents from before accounts existed."""
    return settings.COLLECTION if owner is None else f"{settings.COLLECTION}_u{owner}"


def owner_subdir(owner: int | None) -> Path:
    """Where an owner's PDFs and markdown live under docs/raw and docs/processed."""
    return Path() if owner is None else Path(f"u{owner}")


class VectorStore:
    """One owner's chunks. The only place that knows which vector database is behind it (today Chroma), so the rest of the app
    never uses a database API directly. A chunk is a `Document` whose `id` is "{doc_hash}:{chunk_index}"."""

    def __init__(self, chroma: Chroma):
        self._chroma = chroma

    def add(self, chunks: list[Document]) -> None:
        """Embed and store chunks; storing the same chunk id again overwrites it. A chunk without an id is refused (the id is how a re-run finds it)."""
        ids = [c.id for c in chunks]
        if not all(ids):
            raise ValueError("every chunk needs an id")
        self._chroma.add_documents(chunks, ids=ids)  # pyright: ignore[reportArgumentType]  # all ids are str here

    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        """The k nearest chunks as (chunk, cosine distance), nearest first; `source` limits it to one PDF file name."""
        return self._chroma.similarity_search_with_score(query, k=k, filter={"source": source} if source else None)

    def scan(self, source: str | None = None, doc_hash: str | None = None, with_text: bool = False) -> list[Document]:
        """Every chunk (not just the nearest) matching all the given filters. `page_content` is empty unless `with_text`."""
        conditions = [{k: v} for k, v in (("source", source), ("doc_hash", doc_hash)) if v is not None]
        where: Where | None = None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}  # pyright: ignore[reportAssignmentType]  # Chroma's Where type is invariant
        rows = self._chroma.get(where=where, include=["documents", "metadatas"] if with_text else ["metadatas"])
        texts = rows["documents"] if with_text else [""] * len(rows["ids"])
        return [Document(id=i, page_content=t, metadata=m) for i, t, m in zip(rows["ids"], texts, rows["metadatas"], strict=True)]

    def count(self) -> int:
        return len(self._chroma.get(include=[])["ids"])

    def delete(self, doc_hash: str) -> None:
        """Remove every chunk of one document."""
        self._chroma.delete(where={"doc_hash": doc_hash})

    def delete_ids(self, ids: list[str]) -> None:
        self._chroma.delete(ids=ids)

    def ping(self) -> None:
        """Raises if the database cannot be reached (the /ready check)."""
        self._chroma.get(limit=1)

    def close(self) -> None:
        """Release file handles (matters on Windows, and for tests that delete the folder)."""
        self._chroma._client.clear_system_cache()  # pyright: ignore[reportPrivateUsage]


@cache
def get_vector_store(owner: int | None = None) -> VectorStore:
    """The one place that knows about the storage backend. Created once per process and owner."""
    return VectorStore(Chroma(
        collection_name=collection_name(owner),
        embedding_function=get_embeddings(),
        persist_directory=settings.CHROMA_PATH,
        # only applied when the collection is first created; changing it later means deleting chroma_db/
        collection_configuration={"hnsw": {"space": "cosine"}},
    ))
