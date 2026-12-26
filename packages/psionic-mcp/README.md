# psionic-mcp

Official MCP server for [Psionic](https://psionic.sh/docs/) long-term AI agent memory.

Connect Claude Code, Cursor, Codex, Antigravity, or Claude Desktop to one shared memory vault over Streamable HTTP or stdio.

## Option 1: Remote Streamable HTTP (no install needed)

Endpoint: `https://cloud.psionic.sh/mcp`
Discovery card: `https://cloud.psionic.sh/.well-known/mcp/server-card.json`

```bash
# Claude Code
claude mcp add --transport http psionic https://cloud.psionic.sh/mcp \
  --header "Authorization: Bearer $PSIONIC_API_KEY"

# Codex
codex mcp add psionic --url https://cloud.psionic.sh/mcp \
  --bearer-token-env-var PSIONIC_API_KEY
```

## Option 2: Stdio bridge via `npx` (Claude Desktop and stdio-only hosts)

```json
{
  "mcpServers": {
    "psionic": {
      "command": "npx",
      "args": ["-y", "psionic-mcp"],
      "env": {
        "PSIONIC_API_KEY": "psn_live_YOUR_KEY"
      }
    }
  }
}
```

## Tools exposed (9 tools + 3 prompts + 3 resources)

- `psionic_retain` — Save or update a memory by `ref`
- `psionic_recall` — Retrieve ranked memories and a prompt-ready `prompt_block`
- `psionic_search` — Filter or list memories by corpus, tag, and date
- `psionic_reflect` — Build a cited timeline and highlight updates between memories
- `psionic_forget` — Permanently delete a memory by `ref` or `id`
- `psionic_strategy_save` — Save a reusable retrieval or workflow strategy
- `psionic_strategy_list` — List saved strategies ordered by hit count
- `psionic_strategy_hit` — Record a successful strategy reuse
- `psionic_usage` — Inspect current period memory and recall usage

## Verify your connection

```bash
PSIONIC_API_KEY=psn_live_... npx -y psionic-mcp doctor
```

## License

MIT
