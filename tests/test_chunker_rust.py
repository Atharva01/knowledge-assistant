"""The Rust chunker (rust/chunker) must give exactly the chunks the Python splitters give: same text, same headings, same order.

Skipped unless it is installed (uv sync --extra rust-chunker).
Inputs: seeded random markdown full of awkward cases, and any documents already converted under docs/processed.
"""
import random

import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import ingest, settings

pytest.importorskip("rag_chunker", reason="the rust-chunker extra is not installed")

PRODUCTION = (settings.CHUNK_SIZE, settings.CHUNK_OVERLAP, settings.MIN_CHUNK)
SMALL = (120, 20, 40)  # tiny chunks: every merge, overlap and recursion path runs often
WORDS = "alpha beta gamma delta loss patch ﬁne café 数据 naïve 😀 x=3 *a*b* `code` <sub>p</sub> 3.14 | a | b |".split()
# no-break space, zero-width space, tab, a control char Python calls whitespace, CR, line separator, BOM, double space
ODD = [" ", "​", "\t", "\x1c", "\r", " ", "﻿", "  "]


def fragment(rng: random.Random) -> str:
    kind = rng.randrange(14)
    words = " ".join(rng.choice(WORDS) for _ in range(rng.choice([1, 3, 12, 40, 250])))
    if kind == 0:
        return "#" * rng.randint(1, 4) + rng.choice([" ", "", "  "]) + words[:30]  # "#", "#x", "#### deep": some are not headings
    if kind == 1:
        return "#" * rng.randint(1, 3) + " " + rng.choice(["References", "1. Bibliography", "Method"])
    if kind == 2:
        opening = rng.choice(["```", "```python", "~~~", "``` inline ```"])
        return "\n".join([opening, "  " + words, "", words, rng.choice(["```", "~~~", ""])])  # the closing fence may be missing
    if kind == 3:
        return words.replace(" ", rng.choice(ODD), rng.randint(0, 5))
    if kind == 4:
        return "x" * rng.choice([50, 130, 400, 2000])  # one token longer than the chunk: split by characters
    if kind == 5:
        return "\n" * rng.randint(1, 4)
    if kind == 6:
        return "- " + words + "\n- " + words
    if kind in (12, 13):  # a table, long enough to be cut; kind 13 has no separator row
        sep = ["|---|---|"] if kind == 12 else []
        return "\n".join(["| name | value |", *sep, *(f"| {words[:8]} | {i} |" for i in range(rng.choice([2, 12, 60])))])
    return words


def random_markdown(seed: int) -> str:
    rng = random.Random(seed)
    return rng.choice(["\n\n", "\n", "\n\n\n"]).join(fragment(rng) for _ in range(rng.randint(1, 40)))


def chunks(monkeypatch, md: str, engine: str, size: int, overlap: int, min_chunk: int):
    monkeypatch.setattr(settings, "CHUNKER", engine)
    monkeypatch.setattr(settings, "CHUNK_SIZE", size)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", overlap)
    monkeypatch.setattr(settings, "MIN_CHUNK", min_chunk)
    monkeypatch.setattr(ingest, "_by_size", RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap))
    return [(d.page_content, d.metadata) for d in ingest.chunk(md)]


@pytest.mark.parametrize("config", [PRODUCTION, SMALL], ids=["production", "small"])
def test_random_markdown_gives_the_same_chunks(monkeypatch, config):
    for seed in range(250):
        md = random_markdown(seed)
        assert chunks(monkeypatch, md, "rust", *config) == chunks(monkeypatch, md, "python", *config), f"seed {seed}: {md!r}"


@pytest.mark.parametrize("md", sorted(settings.MARKDOWN_DIR.rglob("*.md")), ids=lambda p: p.name)
def test_real_documents_give_the_same_chunks(monkeypatch, md):
    text = md.read_text(encoding="utf-8")
    assert chunks(monkeypatch, text, "rust", *PRODUCTION) == chunks(monkeypatch, text, "python", *PRODUCTION)


def test_edge_inputs(monkeypatch):
    for md in ["", "\n", "   ", "#", "# ", "```", "~~~\nx", "# A\n```\nunclosed\n\n# B", "﻿# bom", "a\n\n\n\nb"]:
        assert chunks(monkeypatch, md, "rust", *PRODUCTION) == chunks(monkeypatch, md, "python", *PRODUCTION), repr(md)


def test_overlap_larger_than_size_is_rejected():
    import rag_chunker  # pyright: ignore[reportMissingImports]

    with pytest.raises(ValueError, match="chunk_overlap"):
        rag_chunker.chunk("text", 100, 200, 10)
