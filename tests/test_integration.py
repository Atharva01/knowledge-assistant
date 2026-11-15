from pathlib import Path

import pytest
from langchain_core.documents import Document

from app import ingest

pytestmark = pytest.mark.integration  # real Docling + Ollama: run with `pytest -m integration`

RECEIPT = Path(__file__).resolve().parent.parent / "docs" / "raw" / "receipt.pdf"


def test_receipt_end_to_end(real_store):
    assert ingest.ingest(RECEIPT) > 0
    stored = len(real_store.get()["ids"])

    assert ingest.ingest(RECEIPT) is None  # second run is a no-op
    assert len(real_store.get()["ids"]) == stored

    doc, _ = real_store.similarity_search_with_score("What is the amount paid?", k=1)[0]
    assert "2997" in doc.page_content
    assert doc.metadata["source"] == "receipt.pdf" and doc.metadata["headings"]


def test_retrieve_with_real_reranker(real_store):
    from app.retrieve import retrieve

    real_store.add_documents([
        Document(id="x:0", page_content="The weather in Paris is mild in spring.", metadata={"doc_hash": "x", "chunk_index": 0}),
        Document(id="x:1", page_content="Total amount paid: 2997 INR by card.", metadata={"doc_hash": "x", "chunk_index": 1}),
        Document(id="x:2", page_content="Cats sleep for most of the day.", metadata={"doc_hash": "x", "chunk_index": 2}),
    ])
    assert retrieve("What is the amount paid?", k=1)[0].id == "x:1"


def test_answer_end_to_end(real_store):
    from app.inference import answer

    real_store.add_documents([
        Document(id="x:0", page_content="Total amount paid: 2997 INR by card.",
                 metadata={"doc_hash": "x", "chunk_index": 0, "source": "r.pdf", "headings": "Receipt"}),
        Document(id="x:1", page_content="Cats sleep for most of the day.", metadata={"doc_hash": "x", "chunk_index": 1, "source": "c.pdf", "headings": "Cats"}),
    ])
    result = answer("What is the amount paid?")  # real embeddings, reranker and DeepSeek
    assert "2997" in result.text and result.sources[0].id == "x:0"
