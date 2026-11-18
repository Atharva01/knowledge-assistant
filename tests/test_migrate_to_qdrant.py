"""python -m backend.migrate_to_qdrant: copies Chroma collections, vectors included, into Qdrant."""
import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from app import settings, vectorstore
from backend import migrate_to_qdrant as migrate

EMBED = DeterministicFakeEmbedding(size=16)


@pytest.fixture
def chroma_dir(tmp_path, monkeypatch):
    """A throwaway Chroma folder and fake embeddings; the Qdrant side is a private in-memory database."""
    monkeypatch.setattr(settings, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: EMBED)
    return settings.CHROMA_PATH


def chroma(name: str) -> vectorstore.ChromaStore:
    return vectorstore.ChromaStore(Chroma(collection_name=name, embedding_function=EMBED, persist_directory=settings.CHROMA_PATH,
                                          collection_configuration={"hnsw": {"space": "cosine"}}))


def chunk(source="a.pdf", doc_hash="h1", i=0, n=1, text="needle"):
    return Document(id=f"{doc_hash}:{i}", page_content=f"{text} {i}", metadata={
        "doc_hash": doc_hash, "source": source, "headings": "Sec > Sub", "chunk_index": i, "n_chunks": n})


def test_every_collection_is_copied_with_its_text_and_metadata(chroma_dir):
    chroma("docs").add([chunk("legacy.pdf", "h0")])
    chroma("docs_u3").add([chunk("a.pdf", "h1", 0, 2), chunk("a.pdf", "h1", 1, 2)])
    qdrant, lines = QdrantClient(":memory:"), []
    assert migrate.migrate(chroma_dir, qdrant, lines.append) is True
    assert lines == ["docs: 1 chunks in Chroma, 1 in Qdrant (same)", "docs_u3: 2 chunks in Chroma, 2 in Qdrant (same)"]
    copied = vectorstore.QdrantStore("docs_u3", qdrant).scan(with_text=True)
    assert sorted((d.id, d.page_content, d.metadata["headings"]) for d in copied) == [("h1:0", "needle 0", "Sec > Sub"), ("h1:1", "needle 1", "Sec > Sub")]


def test_search_gives_the_same_chunks_and_distances_as_chroma(chroma_dir):
    source = chroma("docs_u3")
    source.add([chunk(i=i, n=6, text=f"passage about topic {i}") for i in range(6)])
    qdrant = QdrantClient(":memory:")
    migrate.migrate(chroma_dir, qdrant, lambda _: None)
    want = source.search("passage about topic 2", k=6)
    got = vectorstore.QdrantStore("docs_u3", qdrant).search("passage about topic 2", k=6)
    assert [d.id for d, _ in got] == [d.id for d, _ in want]
    assert [round(x, 4) for _, x in got] == [round(x, 4) for _, x in want]  # the same distance, not only the same order


def test_a_second_run_changes_nothing(chroma_dir):
    chroma("docs_u3").add([chunk(i=i, n=3) for i in range(3)])
    qdrant = QdrantClient(":memory:")
    assert migrate.migrate(chroma_dir, qdrant, lambda _: None) and migrate.migrate(chroma_dir, qdrant, lambda _: None)
    assert vectorstore.QdrantStore("docs_u3", qdrant).count() == 3


def test_more_than_one_page_is_copied(chroma_dir, monkeypatch):
    monkeypatch.setattr(migrate, "PAGE", 5)
    chroma("docs_u3").add([chunk(i=i, n=12) for i in range(12)])
    qdrant = QdrantClient(":memory:")
    assert migrate.migrate(chroma_dir, qdrant, lambda _: None) is True
    assert vectorstore.QdrantStore("docs_u3", qdrant).count() == 12


def test_collections_that_are_not_ours_are_left_alone(chroma_dir):
    chroma("docs_u3").add([chunk()])
    chroma("other_project").add([chunk("x.pdf", "hx")])
    chroma("docs_backup").add([chunk("y.pdf", "hy")])
    qdrant = QdrantClient(":memory:")
    migrate.migrate(chroma_dir, qdrant, lambda _: None)
    assert [c.name for c in qdrant.get_collections().collections] == ["docs_u3"]


def test_extra_chunks_already_in_qdrant_are_reported_not_hidden(chroma_dir):
    chroma("docs_u3").add([chunk()])
    qdrant, lines = QdrantClient(":memory:"), []
    vectorstore.QdrantStore("docs_u3", qdrant).add([chunk("stale.pdf", "hs")])  # left by an earlier, different import
    assert migrate.migrate(chroma_dir, qdrant, lines.append) is False
    assert "DIFFERENT" in lines[0] and "1 chunks in Chroma, 2 in Qdrant" in lines[0]


def test_an_empty_chroma_folder_is_fine(chroma_dir):
    lines = []
    assert migrate.migrate(chroma_dir, QdrantClient(":memory:"), lines.append) is True and lines[0].startswith("no collections to copy in ")


def test_the_command_refuses_to_copy_into_an_in_memory_database(chroma_dir, monkeypatch):
    monkeypatch.setattr(settings, "QDRANT_URL", "")
    with pytest.raises(SystemExit, match="QDRANT_URL is empty"):
        migrate.main()
