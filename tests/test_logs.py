import json
import logging
import sys

import pytest
from fastapi.testclient import TestClient

from backend import logs
from backend.main import app
from backend.models import Run

client = TestClient(app)


def record(msg="hello", exc=None, **extra):
    rec = logging.LogRecord("x.y", logging.WARNING, __file__, 1, msg, None, exc)
    rec.__dict__.update(extra)
    return rec


def test_json_line_has_the_request_id_and_the_extra_fields():
    token = logs.request_id_var.set("req-12345678")
    try:
        line = json.loads(logs.Formatter(as_json=True).format(record("done", event="x.happened", count=3)))
    finally:
        logs.request_id_var.reset(token)
    assert (line["msg"], line["level"], line["logger"], line["request_id"]) == ("done", "WARNING", "x.y", "req-12345678")
    assert (line["event"], line["count"]) == ("x.happened", 3) and line["ts"].endswith("+00:00")


def test_an_exception_is_logged_as_class_and_place_never_its_message():
    try:
        raise ValueError("secret-token-in-the-message")
    except ValueError:
        line = logs.Formatter(as_json=True).format(record("failed", exc=sys.exc_info()))
    assert "secret-token-in-the-message" not in line
    body = json.loads(line)
    assert body["exc_type"] == "ValueError" and body["where"][-1].startswith("test_logs.py:") and "test_an_exception" in body["where"][-1]


def test_text_format_is_one_readable_line():
    text = logs.Formatter(as_json=False).format(record("done", status=200))
    assert "WARNING x.y [-] done status=200" in text


def test_every_response_carries_a_request_id_and_a_good_inbound_one_is_kept():
    made = client.get("/health").headers["x-request-id"]
    assert len(made) == 32
    assert client.get("/health", headers={"X-Request-ID": "trace-abc-12345"}).headers["x-request-id"] == "trace-abc-12345"
    for bad in ("short", "has space in it 123", "x" * 65, "new\tline-12345"):  # too short, bad characters, too long
        assert client.get("/health", headers={"X-Request-ID": bad}).headers["x-request-id"] != bad


def test_each_request_writes_one_line_with_route_status_duration_and_user(caplog, tester):
    from backend.auth import current_user, make_token

    del app.dependency_overrides[current_user]  # use the real login check, which is what records who the user is
    caplog.set_level(logging.DEBUG, logger="backend.logs")
    r = client.get("/threads", headers={"Authorization": f"Bearer {make_token(tester)}"})
    (line,) = [x for x in caplog.records if x.getMessage() == "request" and x.route == "/threads"]
    assert (line.method, line.status, line.path, line.user_id) == ("GET", 200, "/threads", tester.id)
    assert isinstance(line.duration_ms, int) and line.levelno == logging.INFO
    assert r.headers["x-request-id"]


def test_unmatched_paths_and_health_checks_are_logged_at_the_right_level(caplog):
    caplog.set_level(logging.DEBUG, logger="backend.logs")
    client.get("/health")
    client.get("/no/such/thing")
    by_route = {r.route: r for r in caplog.records if r.getMessage() == "request"}
    assert by_route["/health"].levelno == logging.DEBUG  # polled constantly: not at INFO
    assert by_route["unmatched"].path == "/no/such/thing" and by_route["unmatched"].status == 404


@pytest.mark.parametrize(("name", "value"), [("LOG_FORMAT", "yaml"), ("LOG_LEVEL", "LOUD")])
def test_settings_reject_unknown_log_format_and_level(monkeypatch, name, value):
    import importlib.util

    from app import settings

    monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("settings_copy", settings.__file__)  # a throwaway copy: the real module stays untouched
    assert spec and spec.loader
    with pytest.raises(ValueError, match=name):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_a_run_keeps_the_request_id_of_its_chat_request(store, fake_rerank, _tmp_db):
    from ag_ui_langgraph import LangGraphAgent
    from conftest import ScriptedModel
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from sqlalchemy import select

    from agent.graph import build_agent

    model = ScriptedModel(replies=[AIMessage(content="hi")])
    app.state.chat_agent = LangGraphAgent(name="rag_agent", graph=build_agent(InMemorySaver(), model=model), emit_raw_events=False)
    body = {"threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [], "forwardedProps": {},
            "messages": [{"id": "m1", "role": "user", "content": "hello"}]}
    try:
        r = client.post("/chat", json=body, headers={"accept": "text/event-stream", "X-Request-ID": "from-the-edge-1234"})
    finally:
        del app.state.chat_agent
    assert r.headers["x-request-id"] == "from-the-edge-1234"
    with _tmp_db() as db:
        assert db.scalars(select(Run)).one().request_id == "from-the-edge-1234"
