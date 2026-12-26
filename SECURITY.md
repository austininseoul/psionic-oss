# Security Policy

## Reporting a Vulnerability

Please report security issues privately rather than opening a public issue. Include reproduction steps, affected crate or package version, and impact.

## Security Defaults

- `crates/psionic-core` and `crates/psionic-cli` forbid `unsafe` Rust workspace-wide.
- `psionic serve` enforces `Origin`, `Host` (DNS-rebinding), and `Content-Type: application/json` validation on all API and MCP endpoints, and refuses non-loopback binds unless `PSIONIC_SERVER_API_KEY` is set (or `--allow-unauthenticated` is passed explicitly).
- `psionic mcp` and `POST /mcp` enforce a 4 MiB maximum message limit.
