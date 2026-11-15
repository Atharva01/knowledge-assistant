"""One-time model download for PDF_ENGINE=docling-rs:  python -m app.fetch_rust_models
About 1.5 GB (it also fetches optional code/formula models); the spike measured about 35 minutes on a home connection."""
from docling_rs import download_models  # pyright: ignore[reportMissingImports]  # optional extra: uv sync --extra rust

if __name__ == "__main__":
    download_models()
    print("docling.rs models downloaded")
