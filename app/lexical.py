"""Keyword search (BM25) and rank fusion (RRF), so an exact term (an error code, a model name, a dataset id) finds its chunk even
when the embedding does not. The index is built in memory from the owner's chunks; see VectorStore.keyword_search."""
import re
from collections import Counter
from math import log

from langchain_core.documents import Document

K1, B = 1.5, 0.75  # BM25 defaults: term-frequency saturation and length normalisation
RRF_K = 60  # reciprocal rank fusion: keeps the gap between rank 1 and rank 2 small, so no single list dominates
_WORDS = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _WORDS.findall(text.lower())  # "E-4012" -> "e", "4012": the number is rare, so it carries the match


class BM25:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        counts = [Counter(tokens(d.page_content)) for d in docs]
        self._tf = counts
        self._len = [sum(c.values()) for c in counts]
        self._avg = (sum(self._len) / len(docs)) if docs else 1.0
        self._postings: dict[str, list[int]] = {}
        for i, c in enumerate(counts):
            for w in c:
                self._postings.setdefault(w, []).append(i)
        n = len(docs)
        self._idf = {w: log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self._postings.items()}

    def search(self, query: str, k: int, source: str | None = None) -> list[tuple[Document, float]]:
        """The k best chunks that share at least one word with the query, best first; `source` limits it to one PDF file name."""
        scores: dict[int, float] = {}
        for w in set(tokens(query)):
            for i in self._postings.get(w, ()):
                tf = self._tf[i][w]
                norm = tf * (K1 + 1) / (tf + K1 * (1 - B + B * self._len[i] / self._avg))
                scores[i] = scores.get(i, 0.0) + self._idf[w] * norm
        ranked = sorted(scores, key=lambda i: -scores[i])
        return [(self.docs[i], scores[i]) for i in ranked if source is None or self.docs[i].metadata.get("source") == source][:k]


def rrf(rankings: list[list[str]]) -> list[tuple[str, float]]:
    """Combine ranked id lists by position, not score (cosine and BM25 scores are on different scales): sum of 1 / (60 + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, ident in enumerate(ranking, start=1):
            scores[ident] = scores.get(ident, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: -item[1])
