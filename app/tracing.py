"""Optional: send the agent's LangChain / LangGraph spans (OpenTelemetry) to a Phoenix server for its trace UI.

Off unless PHOENIX_COLLECTOR_ENDPOINT is set. Phoenix receives the full prompts, passages and tool results of every run, unlike the
`runs` tables (backend/trace.py), so run it where only the operator can reach it (docker-compose.yml binds it to localhost), or hide
the content with OPENINFERENCE_HIDE_INPUTS=true and OPENINFERENCE_HIDE_OUTPUTS=true, which leaves only the span structure and timings."""
from app import settings


def setup() -> bool:
    """Start exporting spans; returns whether tracing is on. Stops the server at start-up when it is asked for but cannot work."""
    if not settings.PHOENIX_COLLECTOR_ENDPOINT:
        return False
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor  # pyright: ignore[reportMissingImports]  # optional extra
        from phoenix.otel import register  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("PHOENIX_COLLECTOR_ENDPOINT is set but the tracing extra is not installed: run `uv sync --extra tracing`") from exc
    provider = register(
        project_name=settings.PHOENIX_PROJECT, endpoint=settings.PHOENIX_COLLECTOR_ENDPOINT.rstrip("/") + "/v1/traces",
        batch=True, set_global_tracer_provider=False, auto_instrument=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=provider)
    return True
