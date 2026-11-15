import sys
import types

import pytest

from app import settings, tracing


def test_tracing_is_off_unless_an_endpoint_is_set(monkeypatch):
    monkeypatch.setattr(settings, "PHOENIX_COLLECTOR_ENDPOINT", "")
    assert tracing.setup() is False


def test_endpoint_without_the_extra_stops_start_up(monkeypatch):
    monkeypatch.setattr(settings, "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
    monkeypatch.setitem(sys.modules, "phoenix.otel", None)  # None in sys.modules makes the import raise ImportError
    with pytest.raises(RuntimeError, match="uv sync --extra tracing"):
        tracing.setup()


def test_endpoint_turns_on_the_langchain_instrumentor(monkeypatch):
    calls = {}
    otel = types.ModuleType("phoenix.otel")
    otel.register = lambda **kw: calls.setdefault("register", kw) and "provider"  # pyright: ignore[reportAttributeAccessIssue]
    lc = types.ModuleType("openinference.instrumentation.langchain")

    class Instrumentor:
        def instrument(self, **kw):
            calls["instrument"] = kw

    lc.LangChainInstrumentor = Instrumentor  # pyright: ignore[reportAttributeAccessIssue]
    for name, module in [("phoenix.otel", otel), ("openinference.instrumentation.langchain", lc)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(settings, "PHOENIX_COLLECTOR_ENDPOINT", "http://phoenix:6006/")
    assert tracing.setup() is True
    assert calls["register"]["endpoint"] == "http://phoenix:6006/v1/traces"  # the trailing slash does not double up
    assert calls["register"]["project_name"] == settings.PHOENIX_PROJECT
    assert calls["instrument"] == {"tracer_provider": "provider"}
