# Postmortem: search latency spike on 2026-02-11

Summary: Between 14:10 and 14:55 UTC, p95 search latency rose from 180 ms to 4.2 s.

Root cause: A bulk re-index job held the Qdrant write lock on the shared collection, which blocked read-heavy queries from completing.

Fix: The re-index job now writes to a shadow collection and swaps aliases when it finishes. Throttling was added with a limit of 200 points per second.

Follow-up: Add an alert when p95 latency exceeds 1 s for five minutes. Owner: Sanjay Mehta.
