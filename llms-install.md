# Installing Psionic Memory MCP Server (Cline / Agent Setup Guide)

Psionic provides persistent long-term memory across coding sessions using a single-file SQLite WAL engine with 5-lane hybrid retrieval (FTS5 BM25 + rare-term IDF + trigram substring + entity graph + optional local int8 ONNX vectors) and 9 MCP tools (`psionic_retain`, `psionic_recall`, `psionic_search`, `psionic_reflect`, `psionic_forget`, `psionic_strategy_save`, `psionic_strategy_list`, `psionic_strategy_hit`, `psionic_usage`).

Choose **Option 1 (Free Hosted Cloud — fastest, zero local compile)** or **Option 2 (100% Local MIT Rust Binary — zero API key)**.

---

## Option 1: Free Hosted Cloud MCP (Streamable HTTP — 30 Seconds)

1. Free Starter tier includes **10,000 memories and 5,000 recalls/month** with no credit card.
2. Ask the user for their `PSIONIC_API_KEY` from https://cloud.psionic.sh (or mint a workspace key automatically via `POST https://cloud.psionic.sh/v1/agents/register` with JSON `{"agent_name": "cline"}`).
3. Add this entry to Cline's `cline_mcp_settings.json`:

```json
{
  "mcpServers": {
    "psionic": {
      "url": "https://cloud.psionic.sh/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_PSIONIC_API_KEY"
      }
    }
  }
}
```

Or via stdio bridge using `npx`:

```json
{
  "mcpServers": {
    "psionic": {
      "command": "npx",
      "args": ["-y", "psionic-mcp"],
      "env": {
        "PSIONIC_API_KEY": "YOUR_PSIONIC_API_KEY"
      }
    }
  }
}
```

---

## Option 2: 100% Local Single-File SQLite WAL Binary (Zero API Key)

1. Install the prebuilt MIT Rust binary (`v0.2.0`):

```bash
curl -fsSL https://raw.githubusercontent.com/austininseoul/psionic-oss/main/scripts/install.sh | sh
```

2. Verify installation:

```bash
psionic --version
```

3. Add this entry to Cline's `cline_mcp_settings.json`:

```json
{
  "mcpServers": {
    "psionic": {
      "command": "psionic",
      "args": ["--vault", "~/.psionic", "mcp"]
    }
  }
}
```

4. Verify connection by calling `psionic_usage` (Cloud) or `psionic_recall` (local) (returns vault path, memory count, and engine status).
