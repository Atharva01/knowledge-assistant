"""PDF_ENGINE: which converter ingest.convert() calls, and how page progress reaches the UI. Both engines are faked (no models, no PDFs)."""
import enum
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import ingest, settings

MD = "# T\n\nbody <!-- image --> a\\_b"  # what export_to_markdown() returns: a placeholder and an escaped underscore
ROOT = Path(__file__).resolve().parent.parent


def fake_converter(events):
    """A DocumentConverter whose convert() sends `events` to the progress callback, like both real engines do per page."""
    seen = {}

    class DocumentConverter:
        def convert(self, path, progress_callback=None):
            seen["path"], seen["callback"] = path, progress_callback
            for e in events:
                if progress_callback:
                    progress_callback(e)
            return SimpleNamespace(document=SimpleNamespace(export_to_markdown=lambda: MD))

    return DocumentConverter, seen


def test_docling_rs_engine_cleans_the_markdown_and_reports_only_page_events(monkeypatch, tmp_path):
    converter, seen = fake_converter([
        SimpleNamespace(completed_pages=1, total_pages=2),
        SimpleNamespace(other="not a page event"),  # no completed_pages: ignored
        SimpleNamespace(completed_pages=2, total_pages=2),
    ])
    monkeypatch.setitem(sys.modules, "docling_rs", types.SimpleNamespace(DocumentConverter=converter))
    monkeypatch.setattr(settings, "PDF_ENGINE", "docling-rs")
    told = []
    out = ingest.convert(tmp_path / "a.pdf", lambda *a: told.append(a))
    assert out == "# T\n\nbody  a_b"  # same clean_markdown as the Python engine
    assert told == [("reading", 1, 2), ("reading", 2, 2)]
    assert seen["path"] == str(tmp_path / "a.pdf")


def test_default_engine_still_filters_on_docling_page_completed(monkeypatch, tmp_path):
    class Kind(enum.Enum):
        PAGE_COMPLETED = 1
        DOCUMENT_STARTED = 2

    converter, _ = fake_converter([
        SimpleNamespace(kind=Kind.DOCUMENT_STARTED, completed_pages=0, total_pages=2),  # not a finished page: ignored
        SimpleNamespace(kind=Kind.PAGE_COMPLETED, completed_pages=1, total_pages=2),
    ])
    monkeypatch.setitem(sys.modules, "docling.datamodel.progress", types.SimpleNamespace(ConversionProgressKind=Kind))
    monkeypatch.setitem(sys.modules, "docling.document_converter", types.SimpleNamespace(DocumentConverter=converter))
    monkeypatch.setattr(settings, "PDF_ENGINE", "docling")
    told = []
    assert ingest.convert(tmp_path / "a.pdf", lambda *a: told.append(a)) == "# T\n\nbody  a_b"
    assert told == [("reading", 1, 2)]


def settings_with(engine: str | None) -> subprocess.CompletedProcess:
    """Import app.settings in a clean process: the engine is validated at import, so the server cannot start with a typo."""
    env = {k: v for k, v in os.environ.items() if k != "PDF_ENGINE"}
    if engine is not None:
        env["PDF_ENGINE"] = engine
    return subprocess.run([sys.executable, "-c", "from app import settings; print(settings.PDF_ENGINE)"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("value, expected", [(None, "docling-rs"), ("", "docling-rs"), (" Docling ", "docling")])
def test_engine_setting_defaults_to_docling_rs_and_is_normalised(value, expected):
    result = settings_with(value)
    assert result.returncode == 0 and result.stdout.strip() == expected


def test_unknown_engine_stops_the_server_before_it_starts():
    result = settings_with("doclng")
    assert result.returncode != 0 and "PDF_ENGINE must be" in result.stderr
