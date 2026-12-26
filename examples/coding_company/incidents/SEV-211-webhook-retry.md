# SEV-211: Webhook Delivery Retry Storm on 429 Responses

- **Date:** 2026-12-01
- **Severity:** SEV-1
- **Region:** us-east-1
- **Owner:** @devon
- **Status:** Resolved
- **Ticket:** T-822

## Root Cause
Downstream customer endpoint returned HTTP 429 without `Retry-After`; worker retried immediately in a tight loop instead of applying decorrelated exponential jitter, backing up the shared SQS queue by 140k messages.

## Remediation
Shipped PR #1482 enforcing decorrelated jitter (`base=2s, cap=300s, max_attempts=8`) and per-destination dead-letter circuit breakers.
