import pytest
from fastapi.testclient import TestClient

from backend import metrics
from backend.auth import create_user, current_user, make_token
from backend.main import app

client = TestClient(app)


@pytest.fixture
def real_auth():
    app.dependency_overrides.pop(current_user, None)


def bearer(user):
    return {"Authorization": f"Bearer {make_token(user)}"}


def test_metrics_is_admin_only(real_auth, _tmp_db):
    with _tmp_db() as db:
        plain, boss = create_user(db, "plain", "correct horse"), create_user(db, "boss", "correct horse", role="admin")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers=bearer(plain)).status_code == 403
    r = client.get("/metrics", headers=bearer(boss))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")


def test_requests_are_counted_by_route_template_not_by_path(real_auth, _tmp_db):
    with _tmp_db() as db:
        boss = create_user(db, "boss", "correct horse", role="admin")
    client.get("/runs/9991", headers=bearer(boss))
    client.get("/runs/9992", headers=bearer(boss))
    client.request("BREW", "/health")
    body = client.get("/metrics", headers=bearer(boss)).text
    assert 'route="/runs/{run_id}"' in body and "/runs/999" not in body
    assert 'method="OTHER"' in body and "BREW" not in body


def test_a_run_adds_counters_with_no_user_or_text_in_labels():
    before = metrics.registry.get_sample_value("agent_runs_total", {"status": "ok"}) or 0
    metrics.observe_run("ok", 100, 20, [("search_documents", "ok")], 1)
    assert metrics.registry.get_sample_value("agent_runs_total", {"status": "ok"}) == before + 1
    assert metrics.registry.get_sample_value("agent_tokens_total", {"direction": "input"}) >= 100
    assert metrics.registry.get_sample_value("agent_tool_calls_total", {"tool": "search_documents", "status": "ok"}) >= 1
