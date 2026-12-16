# Ledger API v2 - error reference

All errors return a JSON body with the fields `code`, `message` and `request_id`.

| Code | HTTP status | Meaning |
|---|---|---|
| ERR-4001 | 400 | Malformed JSON body |
| ERR-4012 | 401 | Access token expired |
| ERR-4021 | 409 | Idempotency key reused with a different payload |
| ERR-4033 | 403 | Account is frozen for this tenant |
| ERR-5003 | 503 | Ledger shard temporarily unavailable, retry with backoff |

Rate limits: 600 requests per minute per API key. Exceeding the limit returns ERR-4290 with a Retry-After header.
