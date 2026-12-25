import time
import uuid
from abc import ABC, abstractmethod
from functools import cache
from pathlib import Path

from chromadb.api.types import Where
from langchain_chroma import Chroma
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app import settings
from app.embeddings import get_embeddings
from app.lexical import BM25


def collection_name(owner: int | None) -> str:
    """Every user has their own collection (their own index: a search can never see another user's chunks).
    `owner=None` is the legacy shared collection, used by scripts, evals and documents from before accounts existed."""
    return settings.COLLECTION if owner is None else f"{settings.COLLECTION}_u{owner}"


def owner_subdir(owner: int | None) -> Path:
    """Where an owner's PDFs and markdown live under docs/raw and docs/processed."""
    return Path() if owner is None else Path(f"u{owner}")


def _check_ids(chunks: list[Document]) -> list[str]:
    ids = [c.id for c in chunks]
    if not all(ids):
        raise ValueError("every chunk needs an id")  # the id is how a re-run finds a chunk again
    return ids  # pyright: ignore[reportReturnType]  # all ids are str here


class VectorStore(ABC):
    """One owner's chunks. The only place that knows which vector database is behind it, so the rest of the app never uses a
    database API directly. A chunk is a `Document` whose `id` is "{doc_hash}:{chunk_index}"."""

    @abstractmethod
    def add(self, chunks: list[Document]) -> None:
        """Embed and store chunks; storing the same chunk id again overwrites it. A chunk without an id is refused."""

    @abstractmethod
    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        """The k nearest chunks as (chunk, cosine distance), nearest first (lower is closer); `source` limits it to one PDF file name."""

    @abstractmethod
    def scan(self, source: str | None = None, doc_hash: str | None = None, with_text: bool = False) -> list[Document]:
        """Every chunk (not just the nearest) matching all the given filters. `page_content` is empty unless `with_text`."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def delete(self, doc_hash: str) -> None:
        """Remove every chunk of one document."""

    @abstractmethod
    def delete_ids(self, ids: list[str]) -> None: ...

    @abstractmethod
    def ping(self) -> None:
        """Raises if the database cannot be reached or refuses us (the /ready check)."""

    def close(self) -> None:
        """Release file handles (matters on Windows, and for tests that delete the folder). Nothing to do unless a backend overrides it."""
        return None

    _lex: tuple[int, BM25] | None = None  # (chunk count, index): built by the first keyword search, dropped by every write

    def keyword_search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        """The k best BM25 matches, best first. The index lives in memory and is rebuilt when a write drops it or the chunk count changed
        (a write by another process); a library of papers is thousands of chunks, so a rebuild takes milliseconds."""
        n = self.count()
        if self._lex is None or self._lex[0] != n:
            self._lex = (n, BM25(self.scan(with_text=True)))
        return self._lex[1].search(query, k, source)


class ChromaStore(VectorStore):
    def __init__(self, chroma: Chroma):
        self._chroma = chroma

    def add(self, chunks: list[Document]) -> None:
        self._lex = None
        self._chroma.add_documents(chunks, ids=_check_ids(chunks))

    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        return self._chroma.similarity_search_with_score(query, k=k, filter={"source": source} if source else None)

    def scan(self, source: str | None = None, doc_hash: str | None = None, with_text: bool = False) -> list[Document]:
        conditions = [{k: v} for k, v in (("source", source), ("doc_hash", doc_hash)) if v is not None]
        where: Where | None = None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}  # pyright: ignore[reportAssignmentType]  # Chroma's Where type is invariant
        rows = self._chroma.get(where=where, include=["documents", "metadatas"] if with_text else ["metadatas"])
        texts = rows["documents"] if with_text else [""] * len(rows["ids"])
        return [Document(id=i, page_content=t, metadata=m) for i, t, m in zip(rows["ids"], texts, rows["metadatas"], strict=True)]

    def count(self) -> int:
        return len(self._chroma.get(include=[])["ids"])

    def delete(self, doc_hash: str) -> None:
        self._lex = None
        self._chroma.delete(where={"doc_hash": doc_hash})

    def delete_ids(self, ids: list[str]) -> None:
        self._lex = None
        self._chroma.delete(ids=ids)

    def ping(self) -> None:
        self._chroma.get(limit=1)

    def close(self) -> None:
        self._chroma._client.clear_system_cache()  # pyright: ignore[reportPrivateUsage]


# Qdrant point ids must be a UUID or an integer, so a chunk id ("{doc_hash}:{i}") becomes a UUID derived from it. The chunk id itself
# and the text are stored in the payload next to the chunk's metadata.
_NAMESPACE = uuid.UUID("6f1a3d52-0c4e-4b8e-9d57-2f9a1b6c7e10")
_TEXT, _CHUNK_ID = "text", "chunk_id"
_PAGE = 256  # points read per scroll request


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _retry(call, tries: int = 6, pause: float = 0.2):
    """Run `call`, and again after a short wait when the server answers 5xx. Measured against a real server: a write that arrives
    while another process is still creating the same collection gets a 500 saying "please retry"; a retry then succeeds."""
    for attempt in range(tries):
        try:
            return call()
        except UnexpectedResponse as exc:
            if (exc.status_code or 0) < 500 or attempt == tries - 1:
                raise
            time.sleep(pause * 2**attempt)


@cache
def _qdrant_client() -> QdrantClient:
    """One client per process (it pools its HTTP connections). An empty QDRANT_URL means a private in-memory database: tests only."""
    if not settings.QDRANT_URL:
        return QdrantClient(":memory:")
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY or None, timeout=30)


class QdrantStore(VectorStore):
    def __init__(self, name: str, client: QdrantClient):
        self._name, self._client = name, client

    def _exists(self) -> bool:
        return self._client.collection_exists(self._name)

    def _ensure(self, size: int) -> None:
        if self._exists():
            return
        try:
            self._client.create_collection(self._name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
        except Exception:
            if not self._exists():  # another process may have created it a moment ago: that is fine
                raise
            return
        for field in ("source", "doc_hash"):  # a server filters fast only on indexed fields
            self._client.create_payload_index(self._name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _filter(source: str | None = None, doc_hash: str | None = None) -> models.Filter | None:
        must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in (("source", source), ("doc_hash", doc_hash)) if v is not None]
        return models.Filter(must=must) if must else None  # pyright: ignore[reportArgumentType]  # a list of FieldCondition is a valid list of conditions

    @staticmethod
    def _document(payload: dict, with_text: bool = True) -> Document:
        meta = {k: v for k, v in payload.items() if k not in (_TEXT, _CHUNK_ID)}
        return Document(id=payload[_CHUNK_ID], page_content=payload.get(_TEXT, "") if with_text else "", metadata=meta)

    def add(self, chunks: list[Document]) -> None:
        _check_ids(chunks)
        if not chunks:
            return
        self.add_embedded(chunks, get_embeddings().embed_documents([c.page_content for c in chunks]))

    def add_embedded(self, chunks: list[Document], vectors: list[list[float]]) -> None:
        """Store chunks whose vectors are already computed (the migration from Chroma copies them: nothing is embedded again)."""
        ids = _check_ids(chunks)
        if not chunks:
            return
        self._lex = None
        self._ensure(len(vectors[0]))
        points = [
            models.PointStruct(id=_point_id(i), vector=v, payload={**c.metadata, _TEXT: c.page_content, _CHUNK_ID: i})
            for i, v, c in zip(ids, vectors, chunks, strict=True)
        ]
        _retry(lambda: self._client.upsert(self._name, points=points))

    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        if not self._exists():
            return []
        result = self._client.query_points(self._name, query=get_embeddings().embed_query(query), limit=k,
                                           query_filter=self._filter(source=source), with_payload=True)
        return [(self._document(p.payload or {}), 1.0 - p.score) for p in result.points]  # cosine similarity -> distance, like Chroma

    def scan(self, source: str | None = None, doc_hash: str | None = None, with_text: bool = False) -> list[Document]:
        if not self._exists():
            return []
        selector = True if with_text else models.PayloadSelectorExclude(exclude=[_TEXT])
        out, offset = [], None
        while True:
            points, offset = self._client.scroll(self._name, scroll_filter=self._filter(source, doc_hash), limit=_PAGE, offset=offset,
                                                 with_payload=selector, with_vectors=False)
            out += [self._document(p.payload or {}, with_text) for p in points]
            if offset is None:
                return out

    def count(self) -> int:
        return self._client.count(self._name, exact=True).count if self._exists() else 0

    def delete(self, doc_hash: str) -> None:
        self._lex = None
        if self._exists():
            self._client.delete(self._name, points_selector=models.FilterSelector(filter=self._filter(doc_hash=doc_hash)))  # pyright: ignore[reportArgumentType]  # the filter is not None here

    def delete_ids(self, ids: list[str]) -> None:
        self._lex = None
        if self._exists():
            self._client.delete(self._name, points_selector=models.PointIdsList(points=[_point_id(i) for i in ids]))  # pyright: ignore[reportArgumentType]  # str ids are valid

    def ping(self) -> None:
        self._client.get_collections()  # a call that needs the API key, so a wrong key shows up as "not ready"


@cache
def get_vector_store(owner: int | None = None) -> VectorStore:
    """The one place that knows about the storage backend. Created once per process and owner."""
    if settings.VECTOR_BACKEND == "qdrant":
        return QdrantStore(collection_name(owner), _qdrant_client())
    return ChromaStore(Chroma(
        collection_name=collection_name(owner),
        embedding_function=get_embeddings(),
        persist_directory=settings.CHROMA_PATH,
        # only applied when the collection is first created; changing it later means deleting chroma_db/
        collection_configuration={"hnsw": {"space": "cosine"}},
    ))
