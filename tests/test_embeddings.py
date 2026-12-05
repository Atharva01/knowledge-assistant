from app import settings
from app.embeddings import NomicEmbeddings, SarvamEmbeddings, get_embeddings


def test_task_prefixes_are_added_exactly_once(monkeypatch):
    e = NomicEmbeddings(model="x")
    sent = []
    monkeypatch.setattr(
        e._client, "embed",
        lambda model, texts, **kw: sent.append(texts) or {"embeddings": [[0.0]] * len(texts)},
    )
    e.embed_query("q")
    e.embed_documents(["d1", "d2"])
    assert sent == [["search_query: q"], ["search_document: d1", "search_document: d2"]]


def test_sarvam_prefixes_are_added_exactly_once(monkeypatch):
    from langchain_openai import OpenAIEmbeddings
    from pydantic import SecretStr

    e = SarvamEmbeddings(model="embeddinggemma-2", api_key=SecretStr("x"), base_url="http://localhost", check_embedding_ctx_length=False)
    sent = []
    monkeypatch.setattr(OpenAIEmbeddings, "embed_documents", lambda self, texts, chunk_size=None, **kw: sent.append(texts) or [[0.0]] * len(texts))
    e.embed_query("q")
    e.embed_documents(["d1", "d2"])
    assert sent == [["task: search result | query: q"], ["title: none | text: d1", "title: none | text: d2"]]


def test_get_embeddings_uses_settings():
    e = get_embeddings()
    assert isinstance(e, NomicEmbeddings)
    assert (e.model, e.num_ctx) == (settings.EMBED_MODEL, settings.EMBED_NUM_CTX)


def test_get_embeddings_follows_the_provider(monkeypatch):
    monkeypatch.setattr(settings, "EMBED_PROVIDER", "sarvam")
    monkeypatch.setattr(settings, "EMBED_MODEL", "embeddinggemma-2")
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    get_embeddings.cache_clear()
    try:
        e = get_embeddings()
        assert isinstance(e, SarvamEmbeddings)
        assert str(e.openai_api_base) == settings.SARVAM_BASE_URL and e.check_embedding_ctx_length is False
    finally:
        get_embeddings.cache_clear()
