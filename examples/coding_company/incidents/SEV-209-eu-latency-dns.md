# SEV-209: EU-West API Latency Spike (CoreDNS Conntrack Exhaustion)

- **Date:** 2026-11-26
- **Severity:** SEV-2
- **Region:** eu-west-1
- **Owner:** @carlos
- **Status:** Resolved
- **Ticket:** T-814

## Root Cause
After cluster upgrade `k8s-1.31.4`, CoreDNS pod autoscaling lagged during a traffic burst, hitting Linux `nf_conntrack_max` (131072) and causing 2.1s DNS lookup stalls on `/v2/webhooks/dispatch` for 19 minutes.

## Remediation
Enabled NodeLocal DNSCache across all `eu-west-1` nodes and raised `nf_conntrack_max` to 524288. Verified p99 dropped back to 38ms.
