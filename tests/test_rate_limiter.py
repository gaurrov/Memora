"""
Unit tests for the rate limiter (src/core/rate_limiter.py).

Covers the in-memory store (window rollover, eviction at 10k+ entries), the
fixed-window limiter (allow up to the limit, reject the N+1th, Retry-After),
the Redis store's single-round-trip atomic increment and its fallback to the
in-memory store, proxy-aware client IP, and bucket selection. No Redis server
is required: the Redis store is exercised with a stub.
"""
import asyncio

import pytest
from starlette.requests import Request

from src.core import rate_limiter as rate_limiter_module
from src.core.config import settings
from src.core.rate_limiter import (
    FixedWindowRateLimiter,
    MemoryRateLimitStore,
    RateLimitPolicy,
    RedisRateLimitStore,
    client_ip,
    rate_limit_bucket,
)


class _FakeClock:
    """Stand-in for time.monotonic() / time.time() that can be advanced."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


@pytest.fixture
def fake_clock(monkeypatch):
    clock = _FakeClock(start=1_000_000.0)
    monkeypatch.setattr(rate_limiter_module.time, "monotonic", clock)
    monkeypatch.setattr(rate_limiter_module.time, "time", clock)
    return clock


def _limiter(limit: int = 3, window: int = 60) -> FixedWindowRateLimiter:
    policy = RateLimitPolicy(limit=limit, window_seconds=window)
    return FixedWindowRateLimiter(
        MemoryRateLimitStore(),
        policies={"default": policy, "login": RateLimitPolicy(limit=10, window_seconds=60)},
        key_prefix="test",
    )


def _request(headers: dict[str, str] | None = None, peer: str = "10.9.9.9") -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "headers": raw, "client": (peer, 5000)})


class _FakePipeline:
    def __init__(self, redis: "_FakeRedis") -> None:
        self._redis = redis
        self.ops: list[tuple] = []

    async def __aenter__(self) -> "_FakePipeline":
        return self

    async def __aexit__(self, *exc) -> bool:
        return False

    def incr(self, key: str) -> "_FakePipeline":
        self.ops.append(("INCR", key))
        return self

    def expire(self, key: str, ttl: int, nx: bool = False) -> "_FakePipeline":
        self.ops.append(("EXPIRE", key, ttl, nx))
        return self

    async def execute(self) -> list:
        self._redis.executed.append(self.ops)
        if self._redis.error is not None:
            raise self._redis.error
        return [self._redis.count, 1]


class _FakeRedis:
    def __init__(self, count: int = 1, error: Exception | None = None) -> None:
        self.count = count
        self.error = error
        self.transactions: list[bool] = []
        self.executed: list[list[tuple]] = []

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        self.transactions.append(transaction)
        return _FakePipeline(self)


class TestMemoryRateLimitStore:
    def test_window_rollover_resets_count(self, fake_clock):
        store = MemoryRateLimitStore()
        assert asyncio.run(store.increment("client-a", ttl_seconds=60)) == 1
        assert asyncio.run(store.increment("client-a", ttl_seconds=60)) == 2

        fake_clock.advance(61)  # next 60s window

        assert asyncio.run(store.increment("client-a", ttl_seconds=60)) == 1

    def test_distinct_clients_have_independent_counts(self, fake_clock):
        store = MemoryRateLimitStore()
        asyncio.run(store.increment("alice", ttl_seconds=60))
        asyncio.run(store.increment("alice", ttl_seconds=60))
        assert asyncio.run(store.increment("bob", ttl_seconds=60)) == 1

    def test_evicts_stale_entries_when_over_10k(self, fake_clock):
        """Crossing the 10_000-entry threshold prunes stale windows."""
        store = MemoryRateLimitStore()
        ttl = 60
        window = int(fake_clock() // ttl)
        for index in range(10_000):
            store._counts[(f"stale-{index}", 0)] = (1, fake_clock() - ttl * 3)
        store._counts[("hitting", window)] = (1, fake_clock())

        assert asyncio.run(store.increment("hitting", ttl_seconds=ttl)) == 2
        assert list(store._counts) == [("hitting", window)]


class TestFixedWindowRateLimiter:
    def test_allows_up_to_limit_then_rejects_nth_plus_one(self):
        limiter = _limiter(limit=3)
        decisions = [asyncio.run(limiter.check("default", "ip:1")) for _ in range(4)]
        assert [d.allowed for d in decisions] == [True, True, True, False]

    def test_buckets_and_clients_are_independent(self):
        limiter = _limiter(limit=1)
        assert asyncio.run(limiter.check("default", "ip:1")).allowed is True
        assert asyncio.run(limiter.check("default", "ip:1")).allowed is False
        assert asyncio.run(limiter.check("default", "ip:2")).allowed is True
        assert asyncio.run(limiter.check("login", "ip:1")).allowed is True

    def test_window_rollover_resets_the_budget(self, fake_clock):
        limiter = _limiter(limit=1)
        assert asyncio.run(limiter.check("default", "ip:1")).allowed is True
        assert asyncio.run(limiter.check("default", "ip:1")).allowed is False
        fake_clock.advance(61)
        assert asyncio.run(limiter.check("default", "ip:1")).allowed is True

    def test_retry_after_is_remaining_window_seconds(self, fake_clock):
        limiter = _limiter(limit=0, window=60)  # every request rejected
        # Clock starts at 1_000_000 (40 s into its 60 s window); +35 s => 15 s in.
        fake_clock.advance(35)
        decision = asyncio.run(limiter.check("default", "ip:1"))
        assert decision.allowed is False
        assert decision.retry_after == 45

    def test_rejection_is_recorded_per_bucket(self, monkeypatch):
        seen: list[str] = []
        monkeypatch.setattr(rate_limiter_module, "record_rejection", seen.append)
        limiter = _limiter(limit=0)
        asyncio.run(limiter.check("default", "ip:1"))
        assert seen == ["rate_limit_default"]


class TestRedisRateLimitStore:
    def test_increment_is_one_transaction_with_nx_expire(self):
        redis = _FakeRedis(count=4)
        store = RedisRateLimitStore(redis)

        assert asyncio.run(store.increment("k", 60)) == 4
        assert redis.transactions == [True]
        assert redis.executed == [[("INCR", "k"), ("EXPIRE", "k", 60, True)]]

    def test_falls_back_to_memory_store_on_redis_error(self):
        redis = _FakeRedis(error=ConnectionError("redis unreachable"))
        store = RedisRateLimitStore(redis)

        assert asyncio.run(store.increment("client-a", ttl_seconds=60)) == 1
        assert asyncio.run(store.increment("client-a", ttl_seconds=60)) == 2
        assert len(redis.executed) == 2
        assert len(store._fallback._counts) == 1

    def test_recovers_to_redis_when_it_comes_back(self):
        redis = _FakeRedis(error=ConnectionError("still down"))
        store = RedisRateLimitStore(redis)

        assert asyncio.run(store.increment("k", 60)) == 1  # falls back
        redis.error = None
        redis.count = 7
        assert asyncio.run(store.increment("k", 60)) == 7  # redis authoritative again


class TestClientIp:
    @pytest.fixture(autouse=True)
    def _trusted(self, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 0)

    def test_ignores_forwarded_for_when_no_proxy_is_trusted(self):
        req = _request({"X-Forwarded-For": "6.6.6.6"}, peer="10.9.9.9")
        assert client_ip(req) == "10.9.9.9"

    def test_takes_nth_from_right_and_ignores_spoofed_left_entries(self, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 1)
        req = _request({"X-Forwarded-For": "6.6.6.6, 203.0.113.7"}, peer="10.0.0.2")
        assert client_ip(req) == "203.0.113.7"

    def test_two_trusted_proxies_skip_two_hops(self, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 2)
        req = _request({"X-Forwarded-For": "6.6.6.6, 203.0.113.7, 10.0.0.1"}, peer="10.0.0.2")
        assert client_ip(req) == "203.0.113.7"

    def test_falls_back_to_peer_when_header_has_fewer_hops_than_proxies(self, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 2)
        req = _request({"X-Forwarded-For": "203.0.113.7"}, peer="10.0.0.2")
        assert client_ip(req) == "10.0.0.2"

    def test_missing_header_falls_back_to_peer(self, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 1)
        assert client_ip(_request(peer="10.0.0.2")) == "10.0.0.2"


@pytest.mark.parametrize(
    ("method", "path", "bucket"),
    [
        ("POST", "/api/v1/chat", "chat"),
        ("POST", "/api/v1/chat/stream", "chat"),
        ("POST", "/api/v1/documents/upload", "upload"),
        ("POST", "/api/v1/auth/login", "login"),
        ("POST", "/api/v1/auth/register", "login"),
        ("POST", "/api/v1/auth/refresh", "refresh"),
        ("POST", "/api/v1/auth/logout", "default"),
        ("GET", "/api/v1/chat", "default"),
        ("GET", "/api/v1/documents/upload", "default"),
        ("GET", "/api/v1/documents", "default"),
    ],
)
def test_bucket_selection_per_path(method, path, bucket):
    assert rate_limit_bucket(method, path) == bucket


def test_ip_keyed_buckets_are_login_and_refresh():
    assert rate_limiter_module.IP_KEYED_BUCKETS == {"login", "refresh"}


def test_build_limiter_uses_memory_store_and_settings_limits(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_ENABLED", False)
    monkeypatch.setattr(settings, "RATE_LIMIT_CHAT_LIMIT", 5)
    monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD_LIMIT", 6)
    monkeypatch.setattr(settings, "RATE_LIMIT_REFRESH_LIMIT", 7)
    limiter = rate_limiter_module.build_rate_limiter()

    assert isinstance(limiter._store, MemoryRateLimitStore)
    assert limiter._policies["chat"].limit == 5
    assert limiter._policies["upload"].limit == 6
    assert limiter._policies["refresh"].limit == 7
    assert limiter._policies["login"].limit == settings.RATE_LIMIT_LOGIN_LIMIT


def test_close_rate_limiter_is_noop_when_never_built():
    rate_limiter_module.get_rate_limiter.cache_clear()
    asyncio.run(rate_limiter_module.close_rate_limiter())
    assert rate_limiter_module.get_rate_limiter.cache_info().currsize == 0
