"""Vercel serves the UI and forwards API calls (backend/static/vercel.json): a route missing there is a 404 in production only."""

import json
import re
from pathlib import Path

from backend.main import app

INTERNAL = {"/", "/login", "/ready", "/metrics"}  # pages Vercel serves itself, and operator endpoints kept off the public site


def test_every_api_route_is_forwarded():
    rules = json.loads(Path("backend/static/vercel.json").read_text())["rewrites"]
    patterns = [re.sub(r"/:path\*", "(/.*)?", r["source"]) for r in rules if r["destination"].startswith("https://")]
    for path in set(app.openapi()["paths"]) - INTERNAL:
        url = re.sub(r"\{\w+\}", "x", path)
        assert any(re.fullmatch(p, url) for p in patterns), f"{path} has no rewrite in vercel.json"
