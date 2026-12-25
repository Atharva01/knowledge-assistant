"""Vercel serves the UI and forwards API calls (backend/static/vercel.json): a route missing there is a 404 in production only."""

import json
import re
from pathlib import Path

from backend.main import app

INTERNAL = {"/", "/login", "/ready", "/metrics"}  # pages Vercel serves itself, and operator endpoints kept off the public site


VERCEL_JSON = Path(__file__).parent.parent / "backend" / "static" / "vercel.json"


def _rules():
    return json.loads(VERCEL_JSON.read_text())["rewrites"]


def test_every_api_route_is_forwarded():
    rules = _rules()
    patterns = [re.sub(r"/:path\*", "(/.*)?", r["source"]) for r in rules if r["destination"].startswith("https://")]
    for path in set(app.openapi()["paths"]) - INTERNAL:
        url = re.sub(r"\{\w+\}", "x", path)
        assert any(re.fullmatch(p, url) for p in patterns), f"{path} has no rewrite in vercel.json"


def test_forwards_keep_the_path_and_share_one_backend_host():
    forwards = [r for r in _rules() if r["destination"].startswith("https://")]
    hosts = {re.match(r"https://([^/]+)", r["destination"]).group(1) for r in forwards}
    assert len(hosts) == 1, f"every forward must point at the same host, found {hosts}"
    for r in forwards:
        assert r["destination"].split(hosts.copy().pop(), 1)[1] == r["source"], f"{r['source']} is forwarded to a different path: {r['destination']}"
