# On-call runbook: payments-worker

## Restarting the worker
If the payments-worker queue backlog grows above 5000 jobs, restart the worker deployment with `kubectl rollout restart deployment/payments-worker`. Check the backlog first in the Grafana panel "Queue depth".

## Database failover
When the primary Postgres node is unreachable for more than 60 seconds, page the database on-call engineer. Do not promote the replica manually; the failover operator promotes it automatically after the lease expires.

## Certificate expiry
TLS certificates for the internal gateway are rotated every 90 days by cert-manager. If a certificate expires in less than 7 days and the renewal has not run, run `make rotate-gateway-cert` from the infra repository.

## Escalation
Severity 1 incidents must be acknowledged within 5 minutes. Severity 2 incidents within 30 minutes. The secondary on-call engineer is Priya Raman.
