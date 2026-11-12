from app import settings
from app.embeddings import NomicEmbeddings, get_embeddings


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


def test_get_embeddings_uses_settings():
    e = get_embeddings()
    assert (e.model, e.num_ctx) == (settings.EMBED_MODEL, settings.EMBED_NUM_CTX)
