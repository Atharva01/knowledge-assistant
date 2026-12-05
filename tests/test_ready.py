import types

import pytest
from fastapi.testclient import TestClient
from ollama import Client as RealClient

from backend.main import app
from backend.routes import ready

client = TestClient(app)


def fake_ollama(*names):
    """A stand-in for ollama.Client whose list() reports these model names."""
    models = [types.SimpleNamespace(model=n) for n in names]
    return lambda **kw: types.SimpleNamespace(list=lambda: types.SimpleNamespace(models=models))


@pytest.fixture
def all_up(store, monkeypatch):
    """A running app: temp database and Chroma are real, Ollama is faked as up with the model pulled, the agent is 'built'."""
    monkeypatch.setattr(ready, "Client", fake_ollama(ready.settings.EMBED_MODEL))
    app.state.chat_agent = object()
    yield
    del app.state.chat_agent


def test_ready_when_everything_is_up(all_up):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"database": "ok", "vectors": "ok", "embeddings": "ok", "agent": "ok"}}


def test_a_down_dependency_gives_503_naming_only_which_one(all_up, monkeypatch, caplog):
    def boom():
        raise ConnectionError("http://secret-host:11434 refused")

    monkeypatch.setattr(ready, "check_vectors", boom)
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready"
    assert r.json()["checks"] == {"database": "ok", "vectors": "fail", "embeddings": "ok", "agent": "ok"}
    assert "secret-host" not in r.text
    (line,) = [x for x in caplog.records if x.getMessage() == "readiness check failed"]
    assert (line.check, line.error_type) == ("vectors", "ConnectionError") and "secret-host" not in line.getMessage()


def test_unreachable_ollama_fails(all_up, monkeypatch):
    monkeypatch.setattr(ready, "Client", RealClient)  # the real client, against a port nobody listens on
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    assert client.get("/ready").json()["checks"]["embeddings"] == "fail"


def test_an_unpulled_embedding_model_fails(store, monkeypatch):
    monkeypatch.setattr(ready, "Client", fake_ollama("llama3:8b"))
    app.state.chat_agent = object()
    try:
        assert client.get("/ready").json()["checks"]["embeddings"] == "fail"
    finally:
        del app.state.chat_agent


def test_no_agent_means_not_ready(store, monkeypatch):
    monkeypatch.setattr(ready, "check_embeddings", lambda: None)
    assert not hasattr(app.state, "chat_agent")
    r = client.get("/ready")
    assert (r.status_code, r.json()["checks"]["agent"]) == (503, "fail")


def test_ready_needs_no_login_and_health_stays_static(store, monkeypatch):
    from backend.auth import current_user

    monkeypatch.setattr(ready, "check_embeddings", lambda: None)
    del app.dependency_overrides[current_user]  # a probe has no token
    assert client.get("/ready").status_code in (200, 503)  # answers, never 401
    assert client.get("/health").json() == {"status": "ok"}
