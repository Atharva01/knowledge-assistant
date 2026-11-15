def chunk(
    md: str, chunk_size: int, chunk_overlap: int, min_chunk: int
) -> list[tuple[str, tuple[str | None, str | None, str | None]]]:
    """Markdown -> [(text, (h1, h2, h3))]: sections by heading, size-capped chunks, tiny ones merged into the previous.

    Sizes are in characters (code points). Raises ValueError if chunk_overlap > chunk_size.
    """
