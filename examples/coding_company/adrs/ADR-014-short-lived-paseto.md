# ADR-014: Short-Lived PASETO v4 Local Tokens with Zero-RTT Key Rotation

- **Status:** Accepted (Supersedes ADR-007)
- **Date:** 2026-11-18
- **Owner:** @maya
- **Ticket:** T-801

## Decision
All production API services MUST issue 15-minute `v4.local` PASETO tokens with automatic refresh rotation.
RS256 24-hour JWTs (ADR-007) are deprecated and scheduled for hard cutoff on 2026-12-20.
Edge gateways validate PASETO tokens locally in <0.4ms without Redis round-trips.
