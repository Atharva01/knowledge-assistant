from functools import lru_cache

from langchain_core.documents import Document
from ragrefine import Candidate, CandidateSet, Refiner
from ragrefine.rerank import SentenceTransformersReranker

from app import settings
from app.vectorstore import get_vector_store


@lru_cache(maxsize=1)
def _refiner() -> Refiner:
    # lazy: the cross-encoder loads (and downloads on first use) when the first query arrives
    return Refiner(reranker=SentenceTransformersReranker(settings.RERANK_MODEL))


def retrieve(
    query: str, k: int = settings.TOP_K, n: int = settings.CANDIDATES, source: str | None = None
) -> list[Document]:
    """Dense top-n from Chroma, reranked by a cross-encoder; returns the best k stored chunks.
    `source` (a PDF file name) restricts the search to one document."""
    where = {"source": source} if source else None
    hits = get_vector_store().similarity_search_with_score(query, k=n, filter=where)
    if not hits:  # empty store: skip loading the model
        return []
    by_id = {doc.id: doc for doc, _ in hits}
    candidates = CandidateSet(
        name="chroma",
        candidates=tuple(
            Candidate(id=doc.id, text=doc.page_content, retrieval_rank=rank, retrieval_score=float(dist))
            for rank, (doc, dist) in enumerate(hits, start=1)
        ),
    )
    result = _refiner().refine(query=query, candidate_set=candidates, top_k=k)
    return [by_id[rc.candidate.id] for rc in result.candidates]
