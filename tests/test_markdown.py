"""The page's markdown renderer (backend/static/markdown.js), run through node: formatting works and hostile text stays inert."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parent.parent / "backend" / "static" / "markdown.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def render(text: str) -> str:
    source = json.dumps(JS.read_text(encoding="utf-8"))
    script = f"const markdown = new Function({source} + '; return markdown;')(); process.stdout.write(markdown({json.dumps(text)}));"
    return subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout


def test_italics_and_sub_sup_render_as_in_a_paper_answer():
    out = render("- **Loss:** two terms: *L<sub>patch</sub>* and *L<sup>c</sup><sub>patch</sub>* align patches.")
    assert "<strong>Loss:</strong>" in out
    assert "<em>L<sub>patch</sub></em>" in out and "<em>L<sup>c</sup><sub>patch</sub></em>" in out
    assert "&lt;sub&gt;" not in out and "*L" not in out


@pytest.mark.parametrize("hostile", [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    '<sub onclick="x()">a</sub>',  # an attribute: not the bare tag, so it stays text
    "<sub><img src=x></sub>",  # markup inside: not plain text, so it stays text
])
def test_hostile_markup_stays_inert(hostile):
    out = render(hostile)
    assert "<script" not in out and "<img" not in out and "<sub onclick" not in out and "<sub><img" not in out
    assert "&lt;" in out


def test_asterisks_in_maths_and_code_are_left_alone():
    assert "<em>" not in render("3 * 4 * 5 and 2*3*4")
    assert render("use `a*b*c` here") == "<p>use <code>a*b*c</code> here</p>"
