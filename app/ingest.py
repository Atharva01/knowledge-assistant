import hashlib
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app import settings
from app.vectorstore import get_vector_store, owner_subdir

SKIP_HEADINGS = {"references", "bibliography"}  # reference lists: high noise, low retrieval value
HEADER_KEYS = ("h1", "h2", "h3")

_by_header = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
)
_by_size = RecursiveCharacterTextSplitter(
    chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
)


def fingerprint(path: Path) -> str:
    # ponytail: hashes the file only, so changing chunk settings does not re-ingest; delete chroma_db/ and re-run
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def already_ingested(doc_hash: str, owner: int | None = None) -> bool:
    """True only if ALL chunks of this document are stored (a crash mid-ingest must be retried)."""
    rows = get_vector_store(owner).scan(doc_hash=doc_hash)
    return bool(rows) and len(rows) == rows[0].metadata["n_chunks"]


def store_raw(path: Path, owner: int | None = None) -> Path:
    """Keep a copy of the PDF under docs/raw/<owner> (markdown and chunks are derived from it)."""
    dest = settings.RAW_DIR / owner_subdir(owner) / path.name
    if dest.exists():
        if not dest.samefile(path) and fingerprint(dest) != fingerprint(path):  # overwriting would corrupt the first document
            raise FileExistsError(f"{dest.name} already exists in docs/raw with different content; rename the file")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return dest


def markdown_path(source: str, owner: int | None = None) -> Path:
    """docs/processed/<owner>/<pdf name without .pdf>.md; names are unique per owner because docs/raw rejects clashes."""
    return settings.MARKDOWN_DIR / owner_subdir(owner) / f"{Path(source).stem}.md"


def _squeeze_row(m: re.Match) -> str:
    row = re.sub(r"[ \t]{2,}", " ", m.group(0)).rstrip()
    return re.sub(r"-{3,}", "---", row) if is_separator_row(row) else row


def clean_markdown(md: str) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)  # Docling placeholders: images, undecoded formulas
    md = re.sub(r"^[ \t]*\|.*$", _squeeze_row, md, flags=re.M)  # Docling pads table cells to the column width: blanks were two thirds of a table
    return md.replace("\\_", "_")  # markdown export escapes underscores: eleven\_turbo\_v2\_5 -> eleven_turbo_v2_5


def convert(path: Path, progress=None) -> str:
    """PDF -> cleaned markdown (the text that is both stored on disk and chunked).
    `progress(stage, done, total)` is told how far Docling is, page by page."""
    # lazy imports: loading either engine takes seconds, and the agent's tools only need markdown_path
    if settings.PDF_ENGINE == "docling-rs":
        from docling_rs import DocumentConverter  # pyright: ignore[reportMissingImports]  # same API as Docling, see rust/README.md

        def page_done(event) -> bool:  # docling.rs has no ConversionProgressKind: its page events carry completed_pages
            return getattr(event, "completed_pages", None) is not None
    else:
        from docling.datamodel.progress import ConversionProgressKind
        from docling.document_converter import DocumentConverter

        def page_done(event) -> bool:
            return event.kind == ConversionProgressKind.PAGE_COMPLETED

    def on_event(event) -> None:  # the engine logs and ignores errors raised here, so a bad UI callback cannot break an ingest
        if progress and page_done(event):
            progress("reading", event.completed_pages, event.total_pages)

    result = DocumentConverter().convert(str(path), progress_callback=on_event if progress else None)
    return clean_markdown(result.document.export_to_markdown())


def chunk(md: str) -> list[Document]:
    """Markdown -> sections by heading -> size-capped chunks, tiny ones merged (a bare heading into the next one, the rest into the previous),
    table column names repeated on cut tables. CHUNKER picks the implementation; the output is the same."""
    return _chunk_rust(md) if settings.CHUNKER == "rust" else _chunk_python(md)


def _chunk_rust(md: str) -> list[Document]:
    try:
        from rag_chunker import chunk as rust_chunk  # pyright: ignore[reportMissingImports]  # optional extra: uv sync --extra rust-chunker
    except ImportError as e:
        raise RuntimeError("CHUNKER=rust needs the rust-chunker extra: uv sync --extra rust-chunker (builds rust/chunker, needs a Rust toolchain)") from e
    return [
        Document(page_content=text, metadata={k: h for k, h in zip(HEADER_KEYS, headings, strict=True) if h is not None})
        for text, headings in rust_chunk(md, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, settings.MIN_CHUNK)
    ]


def is_table_row(line: str) -> bool:
    return line.strip().startswith("|")


def is_separator_row(line: str) -> bool:
    """The `|---|---|` row under a table's column names."""
    s = line.strip()
    return len(s) > 1 and s[0] == s[-1] == "|" and "-" in s and not set(s) - set("|-: \t")


def repeat_table_headers(chunks: list[Document]) -> list[Document]:
    """A table cut across chunks leaves its later pieces as bare rows of numbers. Put the column names (the table's rows down to the
    `|---|` row) on top of each piece. A piece that would pass CHUNK_SIZE with them is cut at a line and the rest starts a new chunk.
    rust/chunker/src/split.rs does the same: the two must give the same chunks."""
    out: list[Document] = []
    todo = chunks[::-1]  # a stack: the rest of a cut chunk goes back on top
    head: list[str] = []  # the open table's rows, from its first row down to and including the separator
    open_, sep_seen = False, False
    while todo:
        c = todo.pop()
        lines = c.page_content.split("\n")
        lead = 0
        while lead < len(lines) and is_table_row(lines[lead]):
            lead += 1
        # a separator row with no row above it in this chunk is the overlap copy of the previous chunk's, not a new table's
        sep_first = is_separator_row(lines[0])
        has_sep = any(is_separator_row(x) for x in lines[1:lead])
        need = "\n".join(head[:-1] if sep_first and sep_seen else head)  # the overlap copy already has the separator
        room = settings.CHUNK_SIZE - len(need) - 1
        if open_ and lead and (sep_first or sep_seen != has_sep) and 2 * len(need) <= settings.CHUNK_SIZE and len(lines[0]) <= room:
            used, keep = 0, 0
            for i, x in enumerate(lines):  # how many lines fit under the column names
                if i and used + 1 + len(x) > room:
                    break
                used += len(x) + (1 if i else 0)
                keep = i + 1
            body = c.page_content
            if keep < len(lines):
                rest = "\n".join(lines[keep:]).strip()
                lines = lines[:keep]
                body = "\n".join(lines).strip()
                if rest:
                    todo.append(Document(page_content=rest, metadata=dict(c.metadata)))
            c.page_content = need + "\n" + body
        out.append(c)
        start = len(lines)
        while start and is_table_row(lines[start - 1]):
            start -= 1
        if start == len(lines):  # the chunk does not end inside a table
            head, open_, sep_seen = [], False, False
            continue
        run = lines[start:]
        sep_at = next((i for i, x in enumerate(run) if is_separator_row(x)), None)
        if open_ and start == 0 and not (sep_seen and sep_at):  # the same table goes on
            if not sep_seen:
                head += run if sep_at is None else run[: sep_at + 1]
                sep_seen = sep_at is not None
        else:  # a new table starts here
            head, sep_seen = (run if sep_at is None else run[: sep_at + 1]), sep_at is not None
        open_ = True
    return out


def is_heading_only(text: str) -> bool:
    """Only heading lines: a section with a title and no text of its own (Docling gives '## 4 Analysis' then '## 4.1 ...' straight after)."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    return bool(lines) and all(re.match(r"#{1,6}( |$)", x) for x in lines)


def _chunk_python(md: str) -> list[Document]:
    chunks = [c for c in _by_size.split_documents(_by_header.split_text(md)) if c.page_content.strip()]
    merged: list[Document] = []

    def add(c: Document) -> None:
        if (merged and len(c.page_content) < settings.MIN_CHUNK
                and len(merged[-1].page_content) + len(c.page_content) + 2 <= settings.CHUNK_SIZE):
            merged[-1].page_content += "\n\n" + c.page_content  # ponytail: ignores heading boundaries; previous chunk's headings win
        else:
            merged.append(c)

    title: Document | None = None  # a heading-only chunk waits here for the text it titles
    for c in chunks:  # orphan fix: a tiny chunk (run-in label, stray line) loses its context, so glue it to the previous one
        if title is not None:
            if len(title.page_content) + len(c.page_content) + 2 <= settings.CHUNK_SIZE:
                c.page_content = title.page_content + "\n\n" + c.page_content  # a title belongs to the text after it, not to the table before it
            else:
                add(title)
            title = None
        if len(c.page_content) < settings.MIN_CHUNK and is_heading_only(c.page_content):
            title = c
        else:
            add(c)
    if title is not None:
        add(title)
    return repeat_table_headers(merged)


def serialize(chunks: list[Document], doc_hash: str, source: str) -> list[Document]:
    docs = []
    for i, c in enumerate(chunks):
        headings = [c.metadata[k] for k in HEADER_KEYS if k in c.metadata]
        if any(h.lower().lstrip("0123456789. ") in SKIP_HEADINGS for h in headings):
            continue
        text = unicodedata.normalize("NFKC", c.page_content).strip()  # NFKC: 'ﬁ' -> 'fi'
        if not text:
            continue
        docs.append(Document(
            id=f"{doc_hash}:{i}",  # deterministic: re-ingest overwrites instead of duplicating
            page_content=text,
            metadata={  # flat str/int only: Chroma rejects None and (older versions) lists
                "doc_hash": doc_hash,
                "source": source,
                "headings": " > ".join(headings),
                "chunk_index": i,
            },
        ))
    for d in docs:
        d.metadata["n_chunks"] = len(docs)  # lets already_ingested detect partial ingests
    return docs


def ingest(path: str | Path, owner: int | None = None, progress=None) -> int | None:
    """Ingest one document into the owner's collection. Returns the chunk count, or None if it was already ingested.
    `progress(stage, done, total)`, if given, hears about the slow parts: reading pages, then embedding passages."""
    progress = progress or (lambda *a: None)
    path = store_raw(Path(path), owner)
    doc_hash = fingerprint(path)
    done = already_ingested(doc_hash, owner)
    md_path = markdown_path(path.name, owner)
    if done and md_path.exists():
        return None
    md = convert(path, progress)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8")  # a crashed ingest is retried, which just overwrites it
    if done:  # chunks are already stored: only the markdown file was missing (older ingests, or it was deleted)
        return None
    docs = serialize(chunk(md), doc_hash, path.name)
    store = get_vector_store(owner)
    progress("embedding", 0, len(docs))
    for i in range(0, len(docs), settings.BATCH_SIZE):  # embed + upsert per batch; a retry just overwrites
        batch = docs[i : i + settings.BATCH_SIZE]
        store.add(batch)
        progress("embedding", i + len(batch), len(docs))
    return len(docs)  # ponytail: 0 chunks stores nothing, so such a file is reconverted on every run


if __name__ == "__main__":  # python -m app.ingest <file.pdf>
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        sys.exit("usage: python -m app.ingest <file.pdf>  (file must exist)")
    n = ingest(sys.argv[1])
    print("skipped (already ingested)" if n is None else f"ingested {n} chunks")
