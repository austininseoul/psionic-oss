# ADR-007: Long-Lived RS256 JWT Session Tokens

- **Status:** Superseded by ADR-014 (2026-11-18)
- **Date:** 2025-09-12
- **Owner:** @maya

## Decision
API gateway issues 24-hour RS256 JWT access tokens signed with a monthly rotated RSA-2048 keypair.
Revocation relies on a Redis deny-list checked at edge nodes.
