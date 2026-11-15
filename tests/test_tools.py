from langchain_core.documents import Document

from agent import tools
from app import ingest, settings


def add(store, source, i, text, headings="Sec", doc_hash=None):
    h = doc_hash or source
    store.add_documents([Document(
        id=f"{h}:{i}", page_content=text,
        metadata={"doc_hash": h, "source": source, "headings": headings, "chunk_index": i, "n_chunks": 9},
    )])


def search(**kw):
    return tools.search_documents.invoke({"query": "anything", **kw})


def test_search_returns_labelled_passages_best_first(store, fake_rerank):
    add(store, "a.pdf", 0, "hay", "Intro")
    add(store, "a.pdf", 1, "needle needle", "Results > Latency")
    out = search()
    assert out.startswith("[1] a.pdf | Results > Latency | chunk 1\nneedle needle")  # reranker put the needle first
    assert "[2] a.pdf | Intro | chunk 0\nhay" in out


def test_search_source_filter(store, fake_rerank):
    add(store, "a.pdf", 0, "needle needle")
    add(store, "b.pdf", 0, "hay")
    out = search(source="b.pdf")
    assert "b.pdf" in out and "a.pdf" not in out


def test_unknown_source_lists_what_exists_and_does_not_search(store, monkeypatch):
    add(store, "a.pdf", 0, "x")
    monkeypatch.setattr(tools, "retrieve", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not search")))
    out = search(source="nope.pdf")
    assert "Unknown source 'nope.pdf'" in out and "a.pdf" in out


def test_empty_query_and_empty_store(store):
    assert "empty" in tools.search_documents.invoke({"query": "  "})
    assert search() == tools.NO_DOCS


def test_k_is_clamped(store, fake_rerank, monkeypatch):
    add(store, "a.pdf", 0, "x")
    seen = []
    real = tools.retrieve
    monkeypatch.setattr(tools, "retrieve", lambda q, k, source=None, owner=None: seen.append(k) or real(q, k=k, source=source, owner=owner))
    search(k=500), search(k=0)
    assert seen == [settings.TOOL_MAX_K, 1]


def test_result_is_capped(store, fake_rerank, monkeypatch):
    monkeypatch.setattr(settings, "TOOL_RESULT_CHARS", 200)
    add(store, "a.pdf", 0, "word " * 500)
    out = search()
    assert len(out) <= 200 + len("\n[truncated]") and out.endswith("[truncated]")


def read(**kw):
    return tools.read_neighbors.invoke(kw)


def fill_with_gap(store):
    for i in (0, 1, 2, 5, 6):  # chunks 3 and 4 were reference lists, dropped at ingest
        add(store, "a.pdf", i, f"text {i}", f"Sec {i}")


def test_read_neighbors_returns_surrounding_chunks_in_order(store):
    fill_with_gap(store)
    out = read(source="a.pdf", chunk_index=1, window=1)
    assert [line for line in out.splitlines() if line.startswith("[")] == [
        "[1] a.pdf | Sec 0 | chunk 0", "[2] a.pdf | Sec 1 | chunk 1", "[3] a.pdf | Sec 2 | chunk 2",
    ]


def test_read_neighbors_steps_over_index_gaps(store):
    fill_with_gap(store)
    out = read(source="a.pdf", chunk_index=2, window=1)
    assert "chunk 1" in out and "chunk 2" in out and "chunk 5" in out  # the next real chunk, not the missing 3


def test_read_neighbors_edges_window_zero_and_clamp(store):
    fill_with_gap(store)
    assert read(source="a.pdf", chunk_index=0, window=0).count("\n[") == 0  # only the chunk itself
    first = read(source="a.pdf", chunk_index=0, window=1)
    assert "chunk 0" in first and "chunk 1" in first  # nothing before the first chunk
    assert read(source="a.pdf", chunk_index=2, window=99).count("[") == 5  # clamped to 3 each side, doc has 5 chunks


def test_read_neighbors_bad_arguments(store):
    fill_with_gap(store)
    assert "Unknown source" in read(source="nope.pdf", chunk_index=0)
    assert "no chunk 3; chunk numbers run from 0 to 6" in read(source="a.pdf", chunk_index=3)


def test_read_neighbors_only_reads_the_requested_source(store):
    add(store, "a.pdf", 0, "from a")
    add(store, "b.pdf", 0, "from b")
    out = read(source="a.pdf", chunk_index=0, window=3)
    assert "from a" in out and "from b" not in out


def write_markdown(source, md):
    path = ingest.markdown_path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")


def outline(**kw):
    return tools.get_outline.invoke(kw)


def test_outline_lists_headings_with_line_numbers(store):
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", "# Title\n\ntext\n\n## 1 Intro\n\nmore\n\n### 1.1 Scope\n")
    assert outline(source="a.pdf") == "Outline of a.pdf:\nline 1: Title\nline 5: 1 Intro\nline 9: 1.1 Scope"


def test_outline_ignores_hash_comments_inside_code_fences(store):
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", "## Setup\n\n```\n# Standard OpenAI API\nclient = OpenAI()\n```\n\n## Next\n")
    out = outline(source="a.pdf")
    assert "Standard OpenAI API" not in out and "line 1: Setup" in out and "line 8: Next" in out


def test_outline_edge_cases(store):
    add(store, "a.pdf", 0, "x")
    assert "not available" in outline(source="a.pdf")  # no markdown file written
    write_markdown("a.pdf", "just text, no headings")
    assert "no section headings" in outline(source="a.pdf")
    assert "Unknown source" in outline(source="nope.pdf")


def test_list_documents(store):
    assert tools.list_documents.invoke({}) == tools.NO_DOCS
    add(store, "b.pdf", 0, "x")
    add(store, "a.pdf", 0, "x")
    add(store, "a.pdf", 1, "y")
    write_markdown("a.pdf", "# Paper A\n\n## Intro\n")  # b.pdf has no markdown: falls back to 'untitled'
    assert tools.list_documents.invoke({}) == "a.pdf | Paper A | 2 passages\nb.pdf | untitled | 1 passages"


DOC = "# Paper\n\nintro\n\n## 4 Pipeline\n\nlead\n\n### 4.4 TTS (ElevenLabs)\n\nTTFB 219-236ms\n\n### 4.5 Buffer\n\nbuffer text\n\n## 5 End\n\nthe end\n"


def section(**kw):
    return tools.read_section.invoke(kw)


def grep(**kw):
    return tools.grep_document.invoke(kw)


def test_read_section_includes_subsections_and_stops_at_same_level(store):
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", DOC)
    out = section(source="a.pdf", heading="4 Pipeline")
    assert "TTFB 219-236ms" in out and "buffer text" in out and "the end" not in out
    sub = section(source="a.pdf", heading="4.4")  # partial match; stops at the next ### heading
    assert "219-236ms" in sub and "buffer text" not in sub


def test_read_section_bad_heading_and_ambiguity(store):
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", DOC)
    assert "No heading matches" in section(source="a.pdf", heading="nope")
    assert "matches several headings" in section(source="a.pdf", heading="4.")
    assert "Unknown source" in section(source="z.pdf", heading="x")


def test_read_section_pages_with_offset(store, monkeypatch):
    monkeypatch.setattr(settings, "TOOL_RESULT_CHARS", 30)
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", "## Long\n\n" + "abcdefghij" * 10 + "\n")
    first = section(source="a.pdf", heading="Long")
    assert "[section continues: call again with offset=30]" in first
    assert "offset" not in section(source="a.pdf", heading="Long", offset=90)  # last piece, no hint
    assert "past the end" in section(source="a.pdf", heading="Long", offset=9999)


def test_grep_finds_lines_with_numbers(store):
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", DOC)
    assert grep(source="a.pdf", pattern="ttfb") == "line 11: TTFB 219-236ms"
    assert "No lines" in grep(source="a.pdf", pattern="zzz")


def test_grep_bad_input_and_limits(store, monkeypatch):
    monkeypatch.setattr(settings, "TOOL_MAX_MATCHES", 2)
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", "hit\nhit\nhit\n")
    assert "1 more matching lines" in grep(source="a.pdf", pattern="hit")
    assert "Invalid pattern" in grep(source="a.pdf", pattern="(")
    assert "empty" in grep(source="a.pdf", pattern=" ")
    assert "Unknown source" in grep(source="z.pdf", pattern="x")


def test_outline_is_capped(store, monkeypatch):
    monkeypatch.setattr(settings, "TOOL_RESULT_CHARS", 100)
    add(store, "a.pdf", 0, "x")
    write_markdown("a.pdf", "".join(f"## Section {i}\n\n" for i in range(50)))
    assert outline(source="a.pdf").endswith("[truncated]")


def test_web_fetch_refuses_local_and_bad_urls():
    def fetch(u):
        return tools.web_fetch.invoke({"url": u})

    assert "private or local" in fetch("http://127.0.0.1:8000/x")
    assert "private or local" in fetch("http://localhost/")
    assert "Only full http" in fetch("file:///etc/passwd")
    assert "Only full http" in fetch("not a url")


def test_html_text_drops_scripts_and_nav():
    out = tools._html_text("<html><nav>menu</nav><script>evil()</script><body><h1>Title</h1><p>Body text</p></body></html>")
    assert out == "Title\nBody text"
