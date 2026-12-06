"""The in-app rate limiter (backend/ratelimit.py): one Cloudflare rule exists for the whole zone, so per-route
limits have to be enforced here."""
import pytest
from fastapi.testclient import TestClient

from app import settings
from backend import ratelimit
from backend.main import app
from backend.ratelimit import Limiter, bucket_for


@pytest.fixture(autouse=True)
def _limits_on(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MINUTE",
                        {"auth": 3, "chat": 2, "upload": 1, "default": 5})
    ratelimit.limiter.reset()
    yield
    ratelimit.limiter.reset()


def test_routes_are_grouped_by_kind():
    assert bucket_for("POST", "/auth/login") == "auth"
    assert bucket_for("POST", "/auth/signup") == "auth"
    assert bucket_for("POST", "/chat") == "chat"
    assert bucket_for("POST", "/ask") == "chat"
    assert bucket_for("POST", "/documents") == "upload"
    assert bucket_for("GET", "/documents") == "default"  # reading is cheap, uploading is not
    assert bucket_for("GET", "/threads") == "default"


class TestBucket:
    def test_allowance_is_spent_then_refills(self):
        lim = Limiter()
        assert all(lim.take("chat", "1.1.1.1", 60, now=0.0)[0] for _ in range(60))  # one minute's worth, at once
        assert lim.take("chat", "1.1.1.1", 60, now=0.0) == (False, 1, True)  # 60/min = 1/s, so one second to wait
        assert lim.take("chat", "1.1.1.1", 60, now=1.4)[0] is True  # one request has refilled

    def test_burst_may_spend_a_whole_minute_at_once(self):
        lim = Limiter()
        assert all(lim.take("default", "a", 5, now=0.0)[0] for _ in range(5))
        assert lim.take("default", "a", 5, now=0.0)[0] is False

    def test_clients_do_not_share_an_allowance(self):
        lim = Limiter()
        assert all(lim.take("auth", "10.0.0.1", 2, now=0.0)[0] for _ in range(2))
        assert lim.take("auth", "10.0.0.1", 2, now=0.0)[0] is False
        assert lim.take("auth", "10.0.0.2", 2, now=0.0)[0] is True  # a second address is unaffected

    def test_buckets_are_independent(self):
        lim = Limiter()
        assert all(lim.take("auth", "a", 2, now=0.0)[0] for _ in range(2))
        assert lim.take("auth", "a", 2, now=0.0)[0] is False
        assert lim.take("chat", "a", 2, now=0.0)[0] is True  # hammering login must not block asking

    def test_retry_after_is_positive_and_bounded(self):
        lim = Limiter()
        lim.take("upload", "a", 1, now=0.0)
        allowed, retry_after, _ = lim.take("upload", "a", 1, now=0.0)
        assert allowed is False and 1 <= retry_after <= 60

    def test_zero_means_unlimited(self):
        lim = Limiter()
        assert all(lim.take("chat", "a", 0, now=0.0)[0] for _ in range(1000))
        assert lim.size() == 0  # nothing is counted, so nothing is stored

    def test_blocked_requests_are_logged_at_most_once_a_minute(self, monkeypatch):
        monkeypatch.setattr(ratelimit, "LOG_EVERY", 10.0)  # the window is a minute in production; shrink it to keep the test fast
        lim = Limiter()
        lim.take("auth", "a", 1, now=0.0)  # spend the single token, so everything below is blocked
        flags = [lim.take("auth", "a", 1, now=t)[2] for t in (1.0, 2.0, 6.0, 12.0)]
        assert flags == [True, False, False, True]  # the first block logs, then at most one per window

    def test_idle_entries_are_swept_so_a_spray_cannot_grow_the_table(self):
        lim = Limiter()
        for i in range(50):
            lim.take("default", f"10.0.0.{i}", 5, now=0.0)
        assert lim.size() == 50
        lim.take("default", "10.0.0.1", 5, now=ratelimit.PRUNE_AFTER + ratelimit.SWEEP_EVERY + 1)
        assert lim.size() == 1  # every idle bucket dropped, only the caller remains


def test_health_is_never_limited():
    client = TestClient(app)
    for _ in range(50):  # far past the 'default' allowance
        assert client.get("/health").status_code == 200


def test_a_flood_is_refused_with_429_and_retry_after():
    client = TestClient(app)
    # /auth/refresh is in the 'auth' bucket and needs no body, so this measures the limiter and not the login lockout.
    codes = [client.post("/auth/refresh").status_code for _ in range(5)]
    assert codes[:3] == [401, 401, 401]  # inside the allowance: the real handler answers
    assert codes[3:] == [429, 429]  # past it the limiter answers, before the handler runs
    refused = client.post("/auth/refresh")
    assert refused.headers["retry-after"].isdigit()
    assert refused.json()["detail"].startswith("Too many requests")


def test_limiting_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    client = TestClient(app)
    codes = [client.post("/auth/refresh").status_code for _ in range(6)]
    assert codes == [401] * 6  # never 429


def test_the_metrics_counter_names_the_bucket():
    from backend import metrics

    before = metrics.registry.get_sample_value("rate_limited_total", {"bucket": "auth"}) or 0.0
    client = TestClient(app)
    for _ in range(5):
        client.post("/auth/refresh")
    after = metrics.registry.get_sample_value("rate_limited_total", {"bucket": "auth"}) or 0.0
    assert after - before >= 1.0
