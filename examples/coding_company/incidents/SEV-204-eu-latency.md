# SEV-204: EU-West API Latency Spike (PgBouncer Pool Saturation)

- **Date:** 2026-11-10
- **Severity:** SEV-2
- **Region:** eu-west-1
- **Owner:** @carlos
- **Status:** Resolved

## Root Cause
A batch analytics backfill exhausted PgBouncer transaction pool (`max_client_conn=400`), raising p99 `/v2/events` latency from 42ms to 1,850ms for 27 minutes.

## Remediation
Isolated backfill jobs onto dedicated read-replica pool (`replica-batch-eu`) and enforced per-tenant connection limit of 25.
