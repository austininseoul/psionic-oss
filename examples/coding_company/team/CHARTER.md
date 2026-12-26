# Kestrel Systems — Engineering Team Charter

- **Core Platform (`@maya`, `@devon`)**: Owns `kestrel-api`, auth tokens (`ADR-014`), and multi-region routing.
- **Console & DX (`@priya`)**: Owns `kestrel-console` React UI and `kestrel-docs` portal.
- **SRE & Reliability (`@carlos`)**: Owns `eu-west-1` Kubernetes clusters, Datadog SLOs, and webhook workers.
- **Enterprise Security Policy (Owner-Locked)**:
  - Never deploy schema migrations on Fridays after 14:00 UTC without VP Engineering sign-off.
  - Account `Helios Bank` requires `ask_first` before any config or feature flag change.
  - Former billing vendor `LegacyPay` is strictly `do_not_contact` due to active contract dispute.
