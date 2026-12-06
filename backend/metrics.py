"""Service metrics for Prometheus (GET /metrics, admin token). Counts only: no user, thread, document or question appears in a
label, and every label has a small fixed set of values (route templates, status classes, our own tool names), so a client cannot
inflate the number of series. Per-run detail stays in the runs tables and Phoenix."""
from prometheus_client import CollectorRegistry, Counter, Histogram

registry = CollectorRegistry()
METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}

requests = Counter("http_requests_total", "HTTP requests", ["method", "route", "status"], registry=registry)
request_seconds = Histogram("http_request_duration_seconds", "Time until the response finished (for /chat: the stream ended)",
                            ["route"], buckets=(.05, .1, .25, .5, 1, 2.5, 5, 10, 30, 60, 120), registry=registry)
runs = Counter("agent_runs_total", "Agent runs by outcome", ["status"], registry=registry)
tokens = Counter("agent_tokens_total", "Model tokens used by agent runs", ["direction"], registry=registry)
tool_calls = Counter("agent_tool_calls_total", "Tool calls made by agent runs", ["tool", "status"], registry=registry)
unsupported = Counter("agent_unsupported_citations_total", "Citations that the evidence check could not support", registry=registry)
rate_limited = Counter("rate_limited_total", "Requests refused by the in-app rate limiter", ["bucket"], registry=registry)


def observe_request(method: str, route: str, status: int, seconds: float) -> None:
    requests.labels(method if method in METHODS else "OTHER", route, f"{status // 100}xx").inc()
    request_seconds.labels(route).observe(seconds)


def observe_run(status: str, input_tokens: int, output_tokens: int, tools: list[tuple[str, str]], unsupported_citations: int) -> None:
    runs.labels(status).inc()
    tokens.labels("input").inc(input_tokens)
    tokens.labels("output").inc(output_tokens)
    for name, outcome in tools:
        tool_calls.labels(name, outcome).inc()
    unsupported.inc(unsupported_citations)
