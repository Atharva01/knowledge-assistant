"""Convert a document with Docling and print the generated markdown.

Edit the fields below, or override from the command line:
    uv run python -X utf8 test_docling_ollama.py [INPUT_FILE] [default|ollama]

BACKEND "default": Docling's local layout + table models (no Ollama needed).
BACKEND "ollama":  granite-docling VLM served by Ollama.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions
from docling.models.inference_engines.vlm.base import VlmEngineType
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline

# ---------------- fields ----------------
INPUT_FILE = "docs/raw/receipt.pdf"
BACKEND = "default"  # "default" | "ollama"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "ibm/granite-docling:258m"  # the name Docling's granite_docling preset requests
# ----------------------------------------


def check_ollama() -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5) as r:
            names = {m["name"] for m in json.load(r)["models"]}
    except OSError as e:
        sys.exit(f"FAIL: Ollama not reachable at {OLLAMA_URL} ({e}). Start it first.")
    if OLLAMA_MODEL not in names:
        sys.exit(f"FAIL: run `ollama pull {OLLAMA_MODEL}` (installed: {sorted(names)})")


def build_converter(backend: str) -> DocumentConverter:
    if backend == "default":
        return DocumentConverter()
    check_ollama()
    opts = VlmPipelineOptions(
        vlm_options=VlmConvertOptions.from_preset(
            "granite_docling",
            # timeout > default 60s: the first call also loads the model into memory
            engine_options=ApiVlmEngineOptions(engine_type=VlmEngineType.API_OLLAMA, timeout=300),
        ),
        enable_remote_services=True,  # required by Docling for any HTTP engine, even localhost
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=opts)}
    )


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE)
    backend = sys.argv[2] if len(sys.argv) > 2 else BACKEND
    if not path.exists():
        sys.exit(f"FAIL: input file not found: {path.resolve()}")
    if backend not in ("default", "ollama"):
        sys.exit(f"FAIL: backend must be 'default' or 'ollama', got {backend!r}")

    print(f"Input:   {path.resolve()}\nBackend: {backend}")
    t = time.time()
    res = build_converter(backend).convert(str(path))
    doc = res.document
    md = doc.export_to_markdown()

    print(f"Done in {time.time() - t:.1f}s | pages={len(doc.pages)} texts={len(doc.texts)} "
          f"tables={len(doc.tables)} pictures={len(doc.pictures)} chars={len(md)}")
    print("\n" + "=" * 30 + " MARKDOWN " + "=" * 30)
    print(md)
    print("=" * 70)

    if not md.strip():
        if backend == "ollama":  # show what the model sent back: usually missing DocTags element tags
            raw = getattr(getattr(res.pages[0].predictions, "vlm_response", None), "text", "")
            print(f"RAW VLM RESPONSE ({len(raw)} chars): {raw[:600]!r}")
        sys.exit("FAIL: Docling produced empty markdown")
