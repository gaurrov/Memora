# Internal glossary

- Tenant: a customer organisation. All data is isolated per tenant.
- Shard: a horizontal partition of the ledger database, keyed by account id.
- Cutover: the moment production traffic switches from the legacy system to the new one.
- Quiet hours: 22:00 to 07:00 local time, when non-critical alerts are muted.
- Canary: a small percentage of traffic routed to a new release before the full rollout.
- Blue-green: a deployment model with two identical environments, switched by a router.
