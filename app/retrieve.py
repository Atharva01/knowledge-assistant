from functools import lru_cache
from typing import cast

from langchain_core.documents import Document
from ragrefine import Candidate, CandidateSet, Refiner
from ragrefine.rerank import SentenceTransformersReranker

from app import settings
from app.embeddings import get_embeddings
from app.vectorstore import get_vector_store


@lru_cache(maxsize=1)
def _refiner() -> Refiner:
    # lazy: the cross-encoder loads (and downloads on first use) when the first query arrives
    return Refiner(reranker=SentenceTransformersReranker(settings.RERANK_MODEL))


def warm_up() -> None:
    """Load the embedding and rerank models now (about 15 s), so the first user request does not pay for it."""
    _refiner().refine(
        query="warm-up", top_k=1,
        candidate_set=CandidateSet(name="warm-up", candidates=(Candidate(id="w", text="warm-up", retrieval_rank=1, retrieval_score=0.0),)),
    )
    get_embeddings().embed_query("warm-up")


def retrieve(
    query: str, k: int = settings.TOP_K, n: int = settings.CANDIDATES, source: str | None = None, owner: int | None = None
) -> list[Document]:
    """The passages of `retrieve_scored`, without the score."""
    return retrieve_scored(query, k, n, source, owner)[0]


def retrieve_scored(
    query: str, k: int = settings.TOP_K, n: int = settings.CANDIDATES, source: str | None = None, owner: int | None = None
) -> tuple[list[Document], float]:
    """Dense top-n from the owner's collection, reranked by a cross-encoder; returns the best k stored chunks.
    `source` (a PDF file name) restricts the search to one document.
    The number is the reranker's score for the best chunk (higher is stronger): -inf when nothing was found, inf when the
    reranker gave no score, so that a missing score never makes a search look weak (see agent/gate.py)."""
    hits = get_vector_store(owner).search(query, k=n, source=source)
    if not hits:  # empty store: skip loading the model
        return [], float("-inf")
    by_id = {doc.id: doc for doc, _ in hits}
    candidates = CandidateSet(
        name="chroma",
        candidates=tuple(
            Candidate(id=cast(str, doc.id), text=doc.page_content, retrieval_rank=rank, retrieval_score=float(dist))
            for rank, (doc, dist) in enumerate(hits, start=1)
        ),
    )
    result = _refiner().refine(query=query, candidate_set=candidates, top_k=k)
    best = result.candidates[0].signals.get("neural") if result.candidates else None
    score = best.score if best else None
    return [by_id[rc.candidate.id] for rc in result.candidates], float("inf") if score is None else score
