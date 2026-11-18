from functools import cache

from langchain_ollama import OllamaEmbeddings

from app import settings


class NomicEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings that adds the task prefixes nomic-embed-text requires.

    Prefixes are added here, at embedding time only, so stored text stays clean.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        # not super().embed_query: the parent routes it through self.embed_documents, which would add the doc prefix too
        return super().embed_documents([f"search_query: {text}"])[0]


@cache
def get_embeddings() -> NomicEmbeddings:
    """One client per process: a new one for every call costs a new HTTP connection each time (measured: ~0.5 s per Qdrant search)."""
    return NomicEmbeddings(
        model=settings.EMBED_MODEL,
        num_ctx=settings.EMBED_NUM_CTX,  # Ollama's default is 2048 and silently truncates; make it explicit
        keep_alive=600,  # seconds; keeps the model loaded between batches
    )
