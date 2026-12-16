"""
RQ (Redis Queue) integration.

Provides:
  - ``rq_queue()``  -- process-wide RQ Queue singleton
  - ``dispatch_to_rq()`` -- callable that enqueues via RQ instead of running inline
  - ``run_rq_worker()`` -- entry point for a standalone RQ worker process

Design:
  The FastAPI app calls ``dispatch_to_rq(document_id)`` which pushes the
  job onto Redis.  A separate worker process picks it up, calls
  ``process_document_task(document_id)``, and stores the result.

  RQ gets its OWN Redis connection: the shared cache client
  (``src.core.redis_client.get_redis``) uses ``decode_responses=True``
  (RQ stores pickled binary payloads) and a ~1s socket timeout (RQ's
  worker blocks on BLPOP for minutes), both of which break RQ.
"""
import logging
import sys
from functools import lru_cache
from uuid import UUID

from redis import Redis
from rq import Queue, Retry, Worker

from src.core.config import settings

logger = logging.getLogger("second_brain.workers.rq")

# Backoff between retries of a failed ingestion job (seconds).
_RETRY_INTERVALS = [10, 60, 300]


@lru_cache(maxsize=1)
def rq_connection() -> Redis:
    """Dedicated binary-safe Redis connection for RQ (no read timeout)."""
    if not settings.REDIS_ENABLED:
        raise RuntimeError("Redis is required for TASK_WORKER=rq but REDIS_ENABLED=false.")
    return Redis.from_url(
        settings.REDIS_URL,
        socket_connect_timeout=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
        socket_keepalive=True,
        health_check_interval=30,
    )


@lru_cache(maxsize=1)
def rq_queue() -> Queue:
    """Process-wide RQ Queue singleton."""
    return Queue(name=settings.RQ_QUEUE_NAME, connection=rq_connection())


def dispatch_to_rq(document_id: UUID) -> None:
    """
    Enqueue ``process_document_task(document_id)`` onto the RQ queue.

    The job id is derived from the document id, so a duplicate dispatch for
    the same document is deduplicated by RQ instead of ingesting twice.
    """
    from src.services.ingestion_service import process_document_task

    job = rq_queue().enqueue(
        process_document_task,
        document_id,
        job_id=f"ingest-{document_id}",
        job_timeout=settings.RQ_DEFAULT_TIMEOUT,
        result_ttl=settings.RQ_RESULT_TTL,
        retry=Retry(
            max=settings.RQ_MAX_RETRIES,
            interval=_RETRY_INTERVALS[: max(settings.RQ_MAX_RETRIES, 1)],
        ),
    )
    logger.info(
        "Enqueued document %s as RQ job %s (queue=%s)",
        document_id, job.id, settings.RQ_QUEUE_NAME,
    )


def run_rq_worker() -> None:
    """
    Entry point for the RQ worker process.

    RQ installs its own SIGINT/SIGTERM handlers (warm shutdown: finish the
    current job, then exit) and auto-generates a unique worker name, so
    multiple replicas can run side by side.
    """
    try:
        connection = rq_connection()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    worker = Worker([Queue(name=settings.RQ_QUEUE_NAME, connection=connection)], connection=connection)
    logger.info(
        "Starting RQ worker %s on queue '%s' (timeout=%ds)",
        worker.name, settings.RQ_QUEUE_NAME, settings.RQ_DEFAULT_TIMEOUT,
    )
    worker.work()


__all__ = ["rq_connection", "rq_queue", "dispatch_to_rq", "run_rq_worker"]
