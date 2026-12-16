"""
Rate limiting.

Fixed-window counters per (bucket, client, window). The counter lives in Redis
(``redis.asyncio``) when ``REDIS_ENABLED=true`` and in a process-local store
otherwise, or when Redis errors (fail-open to memory, throttled warning).

Redis increment is one MULTI/EXEC round trip: ``INCR key`` + ``EXPIRE key ttl NX``.
The TTL is only set when the key is new, so a crash can never leave a key
without expiry. Requires Redis >= 7 (``EXPIRE ... NX``).

Buckets (see ``rate_limit_bucket``): ``default``, ``login``, ``refresh``,
``chat``, ``upload``. ``login`` and ``refresh`` are keyed by client IP; the
rest are keyed by user id when the request carries a valid access token.
"""
import logging
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from redis.asyncio import Redis
from starlette.requests import Request

from src.core.config import settings
from src.core.metrics import record_rejection

logger = logging.getLogger("second_brain.rate_limit")

_WARN_THROTTLE_SECONDS = 30.0
IP_KEYED_BUCKETS = frozenset({"login", "refresh"})


class RateLimitStore(Protocol):
    async def increment(self, key: str, ttl_seconds: int) -> int:
        """Atomically increment `key`, setting its TTL to `ttl_seconds` only when newly created."""
        ...

    async def aclose(self) -> None: ...


class RedisRateLimitStore:
    def __init__(self, redis: Redis) -> None:
        self._redis = redis
        self._fallback = MemoryRateLimitStore()
        self._last_warn = 0.0

    async def increment(self, key: str, ttl_seconds: int) -> int:
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, ttl_seconds, nx=True)
                count, _ = await pipe.execute()
            return int(count)
        except Exception as exc:  # noqa: BLE001 - degrade to memory store
            now = time.monotonic()
            if now - self._last_warn >= _WARN_THROTTLE_SECONDS:
                self._last_warn = now
                logger.warning("Redis unavailable for rate limiting, using in-memory fallback: %s", exc)
            return await self._fallback.increment(key, ttl_seconds)

    async def aclose(self) -> None:
        await self._redis.aclose()


class MemoryRateLimitStore:
    """Thread-safe in-process store (lock is never held across an await)."""

    def __init__(self) -> None:
        self._counts: dict[tuple[str, int], tuple[int, float]] = {}
        self._lock = threading.Lock()

    async def increment(self, key: str, ttl_seconds: int) -> int:
        window = int(time.monotonic() // ttl_seconds)
        with self._lock:
            entry = self._counts.get((key, window))
            now = time.monotonic()
            if entry is None:
                self._counts[(key, window)] = (1, now)
                return 1
            count, _created = entry
            new_count = count + 1
            self._counts[(key, window)] = (new_count, _created)
            # Opportunistically evict stale windows.
            if len(self._counts) > 10_000:
                for k in [k for k, (_, c) in self._counts.items() if now - c > ttl_seconds * 2]:
                    self._counts.pop(k, None)
            return new_count

    async def aclose(self) -> None:
        return None


@dataclass(frozen=True)
class RateLimitPolicy:
    """How many requests a client may make per window before rejection."""

    limit: int
    window_seconds: int


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    retry_after: int  # seconds until the current fixed window resets (>= 1)


class FixedWindowRateLimiter:
    def __init__(
        self,
        store: RateLimitStore,
        *,
        policies: Mapping[str, RateLimitPolicy],
        key_prefix: str = "ratelimit",
    ) -> None:
        self._store = store
        self._policies = dict(policies)
        self._key_prefix = key_prefix

    async def check(self, bucket: str, client_id: str) -> RateLimitDecision:
        """Record one request for `client_id` in `bucket` and report whether it is within the limit."""
        policy = self._policies[bucket]
        now = time.time()
        window = int(now // policy.window_seconds)
        key = f"{self._key_prefix}:{bucket}:{client_id}:{window}"
        count = await self._store.increment(key, policy.window_seconds)
        allowed = count <= policy.limit
        if not allowed:
            record_rejection(f"rate_limit_{bucket}")
        retry_after = math.ceil(policy.window_seconds - now % policy.window_seconds)
        return RateLimitDecision(allowed=allowed, retry_after=retry_after)

    async def aclose(self) -> None:
        await self._store.aclose()


def rate_limit_bucket(method: str, path: str) -> str:
    """Map a request to its rate-limit bucket. Only POSTs get cost-aware buckets."""
    prefix = settings.API_V1_PREFIX
    if method == "POST":
        if path in (f"{prefix}/chat", f"{prefix}/chat/stream"):
            return "chat"
        if path == f"{prefix}/documents/upload":
            return "upload"
        if path in (f"{prefix}/auth/login", f"{prefix}/auth/register"):
            return "login"
        if path == f"{prefix}/auth/refresh":
            return "refresh"
    return "default"


def client_ip(request: Request) -> str:
    """
    Client IP, proxy-aware. With RATE_LIMIT_TRUSTED_PROXY_COUNT=N>0 the client is
    the Nth-from-right X-Forwarded-For entry (appended by the outermost trusted
    proxy); entries to its left are client-controlled and ignored. If the header
    has fewer than N entries, fall back to the socket peer.
    """
    n = settings.RATE_LIMIT_TRUSTED_PROXY_COUNT
    if n > 0:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        if len(hops) >= n:
            return hops[-n]
    return request.client.host if request.client is not None else "unknown"


def build_rate_limiter() -> FixedWindowRateLimiter:
    """Construct the configured limiter, preferring Redis when enabled."""
    store: RateLimitStore
    if settings.REDIS_ENABLED:
        redis = Redis.from_url(
            settings.REDIS_URL,
            socket_timeout=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            socket_connect_timeout=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
            socket_keepalive=True,
            max_connections=max(settings.REDIS_CONNECTION_POOL_SIZE, 1),
        )
        store = RedisRateLimitStore(redis)
    else:
        store = MemoryRateLimitStore()

    window = settings.RATE_LIMIT_DEFAULT_WINDOW_SECONDS
    return FixedWindowRateLimiter(
        store,
        policies={
            "default": RateLimitPolicy(settings.RATE_LIMIT_DEFAULT_LIMIT, window),
            "login": RateLimitPolicy(settings.RATE_LIMIT_LOGIN_LIMIT, settings.RATE_LIMIT_LOGIN_WINDOW_SECONDS),
            "refresh": RateLimitPolicy(settings.RATE_LIMIT_REFRESH_LIMIT, window),
            "chat": RateLimitPolicy(settings.RATE_LIMIT_CHAT_LIMIT, window),
            "upload": RateLimitPolicy(settings.RATE_LIMIT_UPLOAD_LIMIT, window),
        },
        key_prefix=f"{settings.REDIS_CACHE_PREFIX}:ratelimit",
    )


@lru_cache(maxsize=1)
def get_rate_limiter() -> FixedWindowRateLimiter:
    """Process-wide rate limiter singleton (built once per process)."""
    return build_rate_limiter()


async def close_rate_limiter() -> None:
    """Shutdown hook: close the Redis connection pool if the limiter was built."""
    if get_rate_limiter.cache_info().currsize == 0:
        return
    await get_rate_limiter().aclose()
    get_rate_limiter.cache_clear()
