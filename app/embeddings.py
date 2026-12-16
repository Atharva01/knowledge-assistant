from functools import cache

import httpx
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


class VoyageEmbeddings(Embeddings):
    """Voyage AI embeddings. Unlike the other providers, errors are not swallowed: a failed embed must fail the ingest or the question."""

    URL = "https://api.voyageai.com/v1/embeddings"
    BATCH = 128

    def __init__(self, model: str, api_key: str, dim: int, timeout: float = 30.0, client: httpx.Client | None = None):
        self._model, self._dim = model, dim
        self._client = client or httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def _body(self, texts: list[str], input_type: str) -> dict:
        return {"input": texts, "model": self._model, "input_type": input_type, "output_dimension": self._dim}

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            response = self._client.post(
                self.URL,
                json=self._body(texts[i : i + self.BATCH], input_type),
            )
            response.raise_for_status()
            rows = sorted(response.json()["data"], key=lambda r: r["index"])
            out.extend(r["embedding"] for r in rows)
        if len(out) != len(texts):
            raise ValueError("The embedding API returned a different number of vectors than texts")
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document") if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


class NvidiaEmbeddings(VoyageEmbeddings):
    """NVIDIA NIM, testing only (settings.nvidia_api_key). Same response shape as Voyage; documents are "passage" and the width is fixed."""

    URL = "https://integrate.api.nvidia.com/v1/embeddings"
    BATCH = 32

    def _body(self, texts: list[str], input_type: str) -> dict:
        input_type = "passage" if input_type == "document" else input_type
        return {"input": texts, "model": self._model, "input_type": input_type, "encoding_format": "float"}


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
    if settings.EMBED_PROVIDER == "voyage":
        return VoyageEmbeddings(settings.EMBED_MODEL, settings.voyage_api_key(), settings.EMBED_DIM)
    if settings.EMBED_PROVIDER == "nvidia":
        return NvidiaEmbeddings(settings.EMBED_MODEL, settings.nvidia_api_key(), settings.EMBED_DIM)
    return NomicEmbeddings(
        model=settings.EMBED_MODEL,
        num_ctx=settings.EMBED_NUM_CTX,  # Ollama's default is 2048 and silently truncates; make it explicit
        keep_alive=600,  # seconds; keeps the model loaded between batches
    )
