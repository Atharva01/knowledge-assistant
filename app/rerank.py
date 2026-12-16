"""Voyage AI as the reranker: a hosted cross-encoder behind ragrefine's `NeuralReranker` protocol, so `retrieve()` does not change.

POST https://api.voyageai.com/v1/rerank with the query and the candidate texts; the answer lists every candidate's index and
relevance score, best first. Reranking is a quality boost, not a point of failure: if the call fails (timeout, 429, 5xx, a bad
body), the candidates come back in their dense order and the failure is logged, so a question still gets an answer."""

import logging
from collections.abc import Sequence

import httpx
from ragrefine import Candidate
from ragrefine.rerank.base import ScoredCandidate

log = logging.getLogger(__name__)
VOYAGE_URL = "https://api.voyageai.com/v1/rerank"


class VoyageReranker:
    backend = "voyage"

    def __init__(self, model: str, api_key: str, timeout: float = 5.0, client: httpx.Client | None = None):
        self.name = model
        self._model = model
        self._client = client or httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def rank(self, query: str, candidates: Sequence[Candidate]) -> Sequence[ScoredCandidate]:
        if not candidates:
            return []
        try:
            order = self._order(query, candidates)
        except Exception as exc:  # any failure: keep the dense order. Only the error's class is logged, never the body (it echoes document text)
            log.warning("rerank failed, keeping the dense order", extra={"error": type(exc).__name__, "model": self._model})
            return [ScoredCandidate(c, 0.0, i, self._model, None, f"{self.backend}-fallback") for i, c in enumerate(candidates, start=1)]
        return [ScoredCandidate(candidates[i], score, rank, self._model, None, self.backend) for rank, (i, score) in enumerate(order, start=1)]

    def _order(self, query: str, candidates: Sequence[Candidate]) -> list[tuple[int, float]]:
        """(candidate index, score) best first, covering every candidate exactly once, or an exception."""
        response = self._client.post(VOYAGE_URL, json={"query": query, "model": self._model, "documents": [c.text for c in candidates]})
        response.raise_for_status()
        rows = [(int(r["index"]), float(r["relevance_score"])) for r in response.json()["data"]]
        if sorted(i for i, _ in rows) != list(range(len(candidates))):  # a missing or repeated index would drop or duplicate a chunk
            raise ValueError("Voyage did not score every candidate exactly once")
        return sorted(rows, key=lambda r: -r[1])  # the API sorts already; do not depend on it


class NvidiaReranker(VoyageReranker):
    """NVIDIA NIM, testing only (settings.nvidia_api_key). Same fallback as Voyage; the score is a logit, higher is better."""

    backend = "nvidia"

    def _order(self, query, candidates):
        response = self._client.post(
            f"https://ai.api.nvidia.com/v1/retrieval/{self._model}/reranking",
            json={"model": self._model, "query": {"text": query}, "passages": [{"text": c.text} for c in candidates]},
        )
        response.raise_for_status()
        rows = [(int(r["index"]), float(r["logit"])) for r in response.json()["rankings"]]
        if sorted(i for i, _ in rows) != list(range(len(candidates))):
            raise ValueError("NVIDIA did not score every candidate exactly once")
        return sorted(rows, key=lambda r: -r[1])
