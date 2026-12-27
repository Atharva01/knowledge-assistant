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


def test_clean_markdown_squeezes_table_padding():
    md = "| Model         | MAP   |\n|---------------|-------|\n| NBOW          | 0.71  |\n\nplain  text  keeps  its  spaces"
    assert ingest.clean_markdown(md) == "| Model | MAP |\n|---|---|\n| NBOW | 0.71 |\n\nplain  text  keeps  its  spaces"


def table(rows: int) -> str:
    return "| Model | MAP |\n|---|---|\n" + "\n".join(f"| model{i:03d} | 0.{i:03d} |" for i in range(rows))


def test_cut_table_gets_its_column_names_on_every_piece():
    pieces = ingest.chunk("## Results\n\n" + table(200))
    assert len(pieces) > 2
    assert all(c.page_content.startswith("| Model | MAP |\n|---|---|") for c in pieces[1:])  # the first piece starts with the heading
    rows = [r for c in pieces for r in c.page_content.split("\n") if r.startswith("| model")]
    assert rows[0] == "| model000 | 0.000 |" and rows[-1] == "| model199 | 0.199 |"  # no row lost; overlap may repeat some


def test_cut_table_whose_separator_row_is_in_the_second_piece():
    intro = "word " * 290  # the first table row lands at the end of the first chunk, the separator in the next
    pieces = ingest.chunk("## Results\n\n" + intro + "\n" + table(120))
    assert len(pieces) > 2
    assert all("| Model | MAP |\n|---|---|" in c.page_content for c in pieces[1:])


def test_separator_row_copied_by_the_overlap_does_not_hide_the_column_names():
    a, b = Document(page_content="intro\n| H |\n|---|"), Document(page_content="|---|\n| a |\n| b |")
    _, b = ingest.repeat_table_headers([a, b])
    assert b.page_content == "| H |\n|---|\n| a |\n| b |"


def test_heading_with_no_text_goes_with_the_next_section_not_the_table_before():
    body = "word " * 100
    c0, c1 = ingest.chunk(f"## A\n\n{table(5)}\n\n{body}\n\n## Empty\n\n## Next\n\n{body}")
    assert "## Empty" not in c0.page_content and c1.page_content.startswith("## Empty")
    assert c1.metadata == {"h2": "Next"}


def test_column_names_never_push_a_chunk_past_the_size_limit():
    pieces = ingest.chunk("## Results\n\n" + table(300))
    assert all(len(c.page_content) <= settings.CHUNK_SIZE for c in pieces)
    rows = [r for c in pieces for r in c.page_content.split("\n") if r.startswith("| model")]
    assert {f"| model{i:03d} | 0.{i:03d} |" for i in range(300)} <= set(rows)  # every row is still there
    assert all(c.page_content.split("\n")[0] == "| Model | MAP |" for c in pieces[1:])


def test_column_names_are_skipped_when_a_single_row_would_not_fit_under_them():
    wide = "| " + "x" * (settings.CHUNK_SIZE - 5) + " |"
    a, b = Document(page_content="| H |\n|---|"), Document(page_content=wide)
    assert ingest.repeat_table_headers([a, b])[1].page_content == wide


def test_short_table_stays_whole_and_text_is_left_alone():
    md = "## Results\n\n" + table(5) + "\n\nAfter the table, a plain paragraph."
    [c] = ingest.chunk(md)
    assert c.page_content.count("| Model | MAP |") == 1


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
    assert store.count() == 70

    def boom(path):
        raise AssertionError("second run must not convert")

    monkeypatch.setattr(ingest, "convert", boom)
    assert ingest.ingest(pdf) is None
    assert store.count() == 70


def test_partial_ingest_is_retried(store, pdf, pipeline):
    ingest.ingest(pdf)
    store.delete_ids([store.scan()[0].id])  # simulate a crash that lost a chunk
    assert not ingest.already_ingested(ingest.fingerprint(pdf))
    assert ingest.ingest(pdf) == 70
    assert store.count() == 70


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
    monkeypatch.setattr(store, "add", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not re-embed")))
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
