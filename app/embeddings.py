from functools import cache

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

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


class SarvamEmbeddings(OpenAIEmbeddings):
    """EmbeddingGemma 2 over Sarvam's OpenAI-compatible API.

    Every string carries a task prefix (the API adds none, and retrieval quality drops without one). check_embedding_ctx_length
    is off: the OpenAI default tokenises with tiktoken and sends ids, which this endpoint refuses.
    """

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs) -> list[list[float]]:
        return super().embed_documents([f"title: none | text: {t}" for t in texts], chunk_size=chunk_size, **kwargs)

    def embed_query(self, text: str, **kwargs) -> list[float]:
        # not super().embed_query: the parent routes it through self.embed_documents, which would add the document prefix
        return super().embed_documents([f"task: search result | query: {text}"], **kwargs)[0]


def _sarvam_key() -> str:
    return settings.sarvam_api_key()


@cache
def get_embeddings() -> Embeddings:
    """One client per process: a new one for every call costs a new HTTP connection each time (measured: ~0.5 s per Qdrant search)."""
    if settings.EMBED_PROVIDER == "sarvam":
        return SarvamEmbeddings(
            model=settings.EMBED_MODEL,
            api_key=SecretStr(_sarvam_key()),
            base_url=settings.SARVAM_BASE_URL,
            check_embedding_ctx_length=False,  # send strings, not tiktoken ids
        )
    return NomicEmbeddings(
        model=settings.EMBED_MODEL,
        num_ctx=settings.EMBED_NUM_CTX,  # Ollama's default is 2048 and silently truncates; make it explicit
        keep_alive=600,  # seconds; keeps the model loaded between batches
    )
