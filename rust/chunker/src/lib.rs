//! Python binding: `rag_chunker.chunk(markdown, chunk_size, chunk_overlap, min_chunk)`.
//! All the logic is in `split`; this file only converts types and gives the GIL back while chunking.

mod split;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Headings = (Option<String>, Option<String>, Option<String>);

/// Markdown -> [(text, (h1, h2, h3))]: sections by heading, then size-capped chunks, then orphans merged.
/// Sizes are in characters (code points), like Python's len().
#[pyfunction]
fn chunk(py: Python<'_>, md: &str, chunk_size: usize, chunk_overlap: usize, min_chunk: usize) -> PyResult<Vec<(String, Headings)>> {
    if chunk_overlap > chunk_size {
        return Err(PyValueError::new_err(format!("chunk_overlap ({chunk_overlap}) must not exceed chunk_size ({chunk_size})")));
    }
    let md = md.to_owned();
    let chunks = py.detach(move || split::chunk(&md, chunk_size, chunk_overlap, min_chunk));
    Ok(chunks
        .into_iter()
        .map(|c| {
            let [h1, h2, h3] = c.headings;
            (c.text, (h1, h2, h3))
        })
        .collect())
}

#[pymodule]
fn rag_chunker(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chunk, m)?)
}
