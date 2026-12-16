"""
Rate-limit middleware through the real app (src.main.app).

RATE_LIMIT_ENABLED is forced on (tests/conftest.py disables it) with tiny limits.
The limiter singleton is cleared before and after each test so every test starts
with an empty in-memory store. Routes run after the middleware; these tests only
assert on whether the middleware returned 429, not on the downstream status.
"""
import pytest
from fastapi.testclient import TestClient

from src.core import rate_limiter as rate_limiter_module
from src.core.config import settings
from src.core.security import create_access_token
from src.main import app

API = settings.API_V1_PREFIX


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "REDIS_ENABLED", False)
    monkeypatch.setattr(settings, "RATE_LIMIT_TRUSTED_PROXY_COUNT", 0)
    monkeypatch.setattr(settings, "RATE_LIMIT_DEFAULT_LIMIT", 3)
    monkeypatch.setattr(settings, "RATE_LIMIT_LOGIN_LIMIT", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_REFRESH_LIMIT", 1)
    monkeypatch.setattr(settings, "RATE_LIMIT_CHAT_LIMIT", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_UPLOAD_LIMIT", 1)
    rate_limiter_module.get_rate_limiter.cache_clear()
    yield TestClient(app, raise_server_exceptions=False)  # no lifespan: no Qdrant/model warmup
    rate_limiter_module.get_rate_limiter.cache_clear()


def _bearer(user_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user_id)}"}


def test_login_429_includes_retry_after(client):
    first_two = [client.post(f"{API}/auth/login", json={}).status_code for _ in range(2)]
    assert 429 not in first_two

    rejected = client.post(f"{API}/auth/login", json={})
    assert rejected.status_code == 429
    assert 1 <= int(rejected.headers["Retry-After"]) <= 60
    assert "Too many requests" in rejected.json()["detail"]


def test_refresh_has_its_own_bucket_separate_from_login(client):
    for _ in range(3):
        client.post(f"{API}/auth/login", json={})  # exhausts login bucket (limit 2)
    assert client.post(f"{API}/auth/login", json={}).status_code == 429

    assert client.post(f"{API}/auth/refresh", json={}).status_code != 429
    assert client.post(f"{API}/auth/refresh", json={}).status_code == 429


def test_chat_bucket_is_keyed_per_user_and_shared_across_chat_paths(client):
    alice = _bearer("user-alice")
    assert client.post(f"{API}/chat", json={}, headers=alice).status_code != 429
    assert client.post(f"{API}/chat/stream", json={}, headers=alice).status_code != 429
    assert client.post(f"{API}/chat", json={}, headers=alice).status_code == 429

    # A different user has their own budget (same IP, same test client).
    assert client.post(f"{API}/chat", json={}, headers=_bearer("user-bob")).status_code != 429


def test_invalid_token_falls_back_to_ip_identity(client):
    bad = {"Authorization": "Bearer not-a-jwt"}
    assert client.post(f"{API}/chat", json={}, headers=bad).status_code != 429
    assert client.post(f"{API}/chat", json={}, headers={"Authorization": "Bearer x.y.z"}).status_code != 429
    # Both requests were keyed by IP, so the shared chat budget (2) is now exhausted for any bad token.
    assert client.post(f"{API}/chat", json={}, headers={"Authorization": "Bearer junk"}).status_code == 429
    # A valid token is keyed by user, which has its own untouched budget.
    assert client.post(f"{API}/chat", json={}, headers=_bearer("user-carol")).status_code != 429


def test_upload_bucket_limits_posts_to_documents_upload(client):
    headers = _bearer("user-dave")
    assert client.post(f"{API}/documents/upload", headers=headers).status_code != 429
    rejected = client.post(f"{API}/documents/upload", headers=headers)
    assert rejected.status_code == 429
    assert int(rejected.headers["Retry-After"]) >= 1


def test_default_bucket_applies_to_other_paths(client):
    for _ in range(3):
        assert client.get(f"{API}/documents").status_code != 429
    assert client.get(f"{API}/documents").status_code == 429


def test_health_is_exempt(client):
    for _ in range(10):
        assert client.get("/health/live").status_code != 429


def test_disabled_limiter_never_rejects(client, monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    for _ in range(5):
        assert client.post(f"{API}/auth/login", json={}).status_code != 429
