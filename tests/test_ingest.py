import pytest
from langchain_core.documents import Document

from app import ingest, settings


def section(text, **headings):
    """A chunk as the splitters yield it: text plus h1/h2/h3 metadata."""
    return Document(page_content=text, metadata=headings)


@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(b"%PDF fake")  # only its bytes matter: convert/chunk are stubbed below
    return p


@pytest.fixture
def pipeline(monkeypatch):
    """Stub Docling: 70 chunks = batches of 32 + 32 + 6."""
    chunks = [section(f"chunk {i}", h1="Intro") for i in range(70)]
    monkeypatch.setattr(ingest, "convert", lambda path, progress=None: "# Intro\n\nstub markdown")
    monkeypatch.setattr(ingest, "chunk", lambda md: chunks)


def test_fingerprint_depends_on_content(tmp_path):
    a, b, c = (tmp_path / n for n in "abc")
    a.write_bytes(b"x"), b.write_bytes(b"x"), c.write_bytes(b"y")
    assert ingest.fingerprint(a) == ingest.fingerprint(b) != ingest.fingerprint(c)


def test_clean_markdown_strips_docling_placeholders_and_unescapes_underscores():
    md = "body <!-- formula-not-decoded --> call check\\_availability and eleven\\_turbo\\_v2\\_5 <!-- image -->"
    out = ingest.clean_markdown(md)
    assert "<!--" not in out and "formula-not-decoded" not in out
    assert "check_availability and eleven_turbo_v2_5" in out


def test_chunk_splits_by_heading():
    pad = "word " * 80  # sections above MIN_CHUNK, so they are not merged
    md = f"# Title\n\nintro {pad}\n\n## Methods\n\nbody {pad}\n\n## References\n\n[1] {pad}"
    assert [c.metadata for c in ingest.chunk(md)] == [
        {"h1": "Title"},
        {"h1": "Title", "h2": "Methods"},
        {"h1": "Title", "h2": "References"},
    ]


def test_chunk_caps_size_of_long_sections():
    chunks = ingest.chunk("## Long\n\n" + "word " * 2000)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= settings.CHUNK_SIZE for c in chunks)


def test_chunk_merges_tiny_orphans_into_previous():
    body = "word " * 100  # 500 chars, above MIN_CHUNK
    md = f"## Results\n\n{body}\n\n## Measured latency.\n\nTTFB: 219ms"
    [c] = ingest.chunk(md)
    assert "TTFB: 219ms" in c.page_content and c.metadata == {"h2": "Results"}


def test_chunk_does_not_merge_when_result_exceeds_cap():
    md = "## A\n\n" + "word " * 298 + "\n\n## B\n\nshort"  # ~1450 chars + 'short' exceeds CHUNK_SIZE
    assert len(ingest.chunk(md)) == 2


def test_serialize_contract():
    [doc] = ingest.serialize([section("eﬃcient", h1="Methods", h2="2.1 Data")], "h", "p.pdf")
    assert doc.id == "h:0"
    assert doc.page_content == "efficient"  # NFKC: ligature expanded
    assert doc.metadata == {
        "doc_hash": "h", "source": "p.pdf",
        "headings": "Methods > 2.1 Data", "chunk_index": 0, "n_chunks": 1,
    }


def test_serialize_drops_references_and_blanks_but_keeps_ids_stable():
    chunks = [
        section("body", h1="1 Intro"),
        section("refs", h1="Paper", h2="6 References"),
        section("bib", h1="Bibliography"),
        section("  ", h1="1 Intro"),
        section("more body", h1="2 Methods"),
    ]
    docs = ingest.serialize(chunks, "h", "p.pdf")
    assert [d.id for d in docs] == ["h:0", "h:4"]  # ids keep original chunk index
    assert all(d.metadata["n_chunks"] == 2 for d in docs)


def test_serialize_without_headings():
    [doc] = ingest.serialize([section("text")], "h", "p.pdf")
    assert doc.metadata["headings"] == ""


def test_ingest_is_idempotent_and_skips_conversion(store, pdf, pipeline, monkeypatch):
    assert ingest.ingest(pdf) == 70
    assert len(store.get()["ids"]) == 70

    def boom(path):
        raise AssertionError("second run must not convert")

    monkeypatch.setattr(ingest, "convert", boom)
    assert ingest.ingest(pdf) is None
    assert len(store.get()["ids"]) == 70


def test_partial_ingest_is_retried(store, pdf, pipeline):
    ingest.ingest(pdf)
    store.delete(ids=[store.get(limit=1)["ids"][0]])  # simulate a crash that lost a chunk
    assert not ingest.already_ingested(ingest.fingerprint(pdf))
    assert ingest.ingest(pdf) == 70
    assert len(store.get()["ids"]) == 70


def test_ingest_writes_markdown_file_and_skip_keeps_it(store, pdf, pipeline):
    ingest.ingest(pdf)
    path = ingest.markdown_path("a.pdf")
    assert path.read_text(encoding="utf-8") == "# Intro\n\nstub markdown"
    assert path == settings.MARKDOWN_DIR / "a.md"  # named after the PDF; the autouse fixture redirected it away from docs/
    assert ingest.ingest(pdf) is None and path.exists()


def test_missing_markdown_is_restored_without_reembedding(store, pdf, pipeline, monkeypatch):
    ingest.ingest(pdf)
    path = ingest.markdown_path("a.pdf")
    path.unlink()  # e.g. a document ingested before markdown was stored
    monkeypatch.setattr(store, "add_documents", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not re-embed")))
    assert ingest.ingest(pdf) is None  # nothing new ingested...
    assert path.read_text(encoding="utf-8") == "# Intro\n\nstub markdown"  # ...but the file is back


def test_store_raw_copies_into_raw_dir_and_is_idempotent(pdf):
    dest = ingest.store_raw(pdf)
    assert dest == settings.RAW_DIR / "a.pdf" and dest.read_bytes() == pdf.read_bytes()
    assert ingest.store_raw(pdf) == dest  # same content again: no error
    assert ingest.store_raw(dest) == dest  # already inside raw: no copy onto itself


def test_store_raw_rejects_same_name_with_different_content(tmp_path, pdf):
    ingest.store_raw(pdf)
    other = tmp_path / "other" / "a.pdf"
    other.parent.mkdir()
    other.write_bytes(b"%PDF different")
    with pytest.raises(FileExistsError):
        ingest.store_raw(other)


def test_ingest_diverts_the_pdf_to_raw(store, pdf, pipeline):
    ingest.ingest(pdf)
    assert (settings.RAW_DIR / "a.pdf").exists()
