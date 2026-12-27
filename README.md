# Psionic — Open-Core Long-Term Memory Engine for AI Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Psionic is a single-file SQLite WAL memory engine, 9-tool MCP server, and self-hosted HTTP daemon built in Rust for AI agents (Claude Code, Codex, Cursor, Antigravity, and custom runtimes).

## What Is Open-Source (MIT)

| Component | Path | Purpose |
| --- | --- | --- |
| **Psionic CLI & Self-Hosted Daemon** | [`crates/psionic-cli`](crates/psionic-cli) | Local single-file SQLite WAL CLI, 9-tool stdio MCP server (`psionic mcp`), and HTTP + Streamable HTTP MCP daemon (`psionic serve`) |
| **5-Lane Hybrid Engine** | [`crates/psionic-core`](crates/psionic-core) | SQLite WAL store, FTS5 BM25, rare-term, substring/trigram, entity graph, int8 cosine vectors, strategies |
| **Local Embeddings** | [`crates/psionic-embed`](crates/psionic-embed) | Optional in-process ONNX BGE-small embeddings and pure-Rust int8 quantization |
| **Stateful RLM Engine** | [`crates/psionic-rlm`](crates/psionic-rlm) | Sandboxed in-process JavaScript RLM engine over read-only SQLite memory |
| **Benchmark Seal Verifier** | [`crates/psionic-sota`](crates/psionic-sota) | Cryptographic SHA-256 dataset and verdict sealer/verifier |
| **Strategy Engine** | [`crates/psionic-strategies`](crates/psionic-strategies) | Deterministic reusable retrieval strategy ranking and storage |
| **MCP Bridge & Setup CLI** | [`packages/psionic-mcp`](packages/psionic-mcp) | Stdio-to-HTTP MCP bridge, `--local` mode, `doctor`, and 5-client config generator |
| **TypeScript SDK** | [`packages/psionic-sdk`](packages/psionic-sdk) | Zero-dependency TypeScript/JavaScript REST client |
| **Public Benchmark Subset** | [`benchmarks/`](benchmarks) | Derived public SHA-256 benchmark verdicts and manifest |

## Quickstart: Local Single-File SQLite (Zero Cloud Dependency)

Install the prebuilt binary (Linux x86_64/arm64, macOS arm64/x86_64, verified against `SHA256SUMS`):

```bash
curl -fsSL https://raw.githubusercontent.com/austininseoul/psionic-oss/main/scripts/install.sh | sh
```

Or build from source (Rust 1.88+ / Edition 2024):

```bash
cargo build --release --locked --bin psionic

./target/release/psionic --vault ~/.psionic retain --ref deploy-target "Production API deploys to Cloudflare Workers." --tag infra
./target/release/psionic --vault ~/.psionic recall "Where does the production API deploy?"
./target/release/psionic --vault ~/.psionic reflect "production API"
```

### Connect Local Binary to Claude Code, Codex, or Cursor

```bash
claude mcp add psionic -- psionic --vault ~/.psionic mcp
codex mcp add psionic -- psionic --vault ~/.psionic mcp
psionic setup cursor --vault ~/.psionic
```

## Quickstart: Self-Host via Docker (HTTP + Streamable HTTP MCP)

```bash
export PSIONIC_SERVER_API_KEY="$(openssl rand -hex 24)"
docker compose up -d --build
curl -sSf http://127.0.0.1:8791/health
curl -sSf http://127.0.0.1:8791/.well-known/mcp/server-card.json
```

## Managed Cloud Option

Prefer zero infrastructure management with hosted multi-tenant vaults and global edge routing? Connect directly to [Psionic Cloud](https://cloud.psionic.sh) over Streamable HTTP MCP, or read the full guides at [psionic.sh/docs](https://psionic.sh/docs/).

## Verification

```bash
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
node --test "packages/psionic-sdk/test/*.test.mjs" "packages/psionic-mcp/test/*.test.mjs"
```

## License

MIT — see [LICENSE](LICENSE).

## Glama MCP Server Listing

Psionic is listed on [Glama MCP Servers](https://glama.ai/mcp/servers/austininseoul/psionic-oss), where you can:
- browse the server's 9 tools and inspect its quality score
- test the server online using [MCP Inspector](https://glama.ai/mcp/inspector)

[![Psionic MCP server](https://glama.ai/mcp/servers/austininseoul/psionic-oss/badges/score.svg)](https://glama.ai/mcp/servers/austininseoul/psionic-oss)
