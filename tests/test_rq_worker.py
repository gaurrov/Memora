"""
Unit tests for the RQ dispatch wiring (no Redis server required).

RQ must use its own binary-safe connection (no decode_responses, no short
read timeout) and enqueue idempotent, retrying jobs.
"""
import uuid

import pytest
from rq import Retry

from src.core.config import settings
from src.workers import rq_worker


@pytest.fixture(autouse=True)
def _clear_caches():
    # Capture the real cached callables: tests may monkeypatch the module attrs.
    cached = (rq_worker.rq_connection, rq_worker.rq_queue)
    for fn in cached:
        fn.cache_clear()
    yield
    for fn in cached:
        fn.cache_clear()


def test_connection_requires_redis_enabled(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_ENABLED", False)
    with pytest.raises(RuntimeError):
        rq_worker.rq_connection()


def test_connection_is_binary_safe_without_read_timeout(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_ENABLED", True)
    kwargs = rq_worker.rq_connection().connection_pool.connection_kwargs
    assert kwargs.get("decode_responses", False) is False
    assert kwargs.get("socket_timeout") is None


def test_dispatch_enqueues_idempotent_retrying_job(monkeypatch):
    calls: list[tuple[tuple, dict]] = []

    class FakeQueue:
        def enqueue(self, *args, **kwargs):
            calls.append((args, kwargs))
            return type("Job", (), {"id": kwargs["job_id"]})()

    monkeypatch.setattr(rq_worker, "rq_queue", lambda: FakeQueue())
    document_id = uuid.uuid4()

    rq_worker.dispatch_to_rq(document_id)

    (args, kwargs), = calls
    assert args[1] == document_id
    assert args[0].__name__ == "process_document_task"
    assert kwargs["job_id"] == f"ingest-{document_id}"
    assert kwargs["job_timeout"] == settings.RQ_DEFAULT_TIMEOUT
    assert isinstance(kwargs["retry"], Retry)
    assert kwargs["retry"].max == settings.RQ_MAX_RETRIES
