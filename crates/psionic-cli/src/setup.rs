//! Coding-agent MCP configuration generator for local binary or self-hosted HTTP.

use anyhow::{Result, bail};
use serde_json::json;

fn sh_quote(val: &str) -> String {
    if !val.is_empty()
        && val
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~' | b':'))
    {
        val.to_string()
    } else {
        format!("'{}'", val.replace('\'', "'\"'\"'"))
    }
}

pub fn render_client_setup(
    client: &str,
    vault_path: &str,
    remote_url: Option<&str>,
) -> Result<String> {
    let client_norm = client.trim().to_lowercase();
    if let Some(url) = remote_url.map(str::trim).filter(|s| !s.is_empty()) {
        let base = url.trim_end_matches('/');
        let endpoint = format!("{base}/mcp");
        return match client_norm.as_str() {
            "claude-code" => Ok(format!(
                "claude mcp add --transport http psionic {} --header \"Authorization: Bearer $PSIONIC_API_KEY\"",
                sh_quote(&endpoint)
            )),
            "codex" => Ok(format!(
                "codex mcp add psionic --url {} --bearer-token-env-var PSIONIC_API_KEY",
                sh_quote(&endpoint)
            )),
            "cursor" => Ok(serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "psionic": {
                        "url": endpoint,
                        "headers": { "Authorization": "Bearer ${env:PSIONIC_API_KEY}" }
                    }
                }
            }))?),
            "antigravity" => Ok(serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "psionic": {
                        "serverUrl": endpoint,
                        "headers": { "Authorization": "Bearer YOUR_API_KEY" }
                    }
                }
            }))?),
            "claude-desktop" => Ok(serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "psionic": {
                        "command": "npx",
                        "args": ["-y", "psionic-mcp", "--url", base],
                        "env": { "PSIONIC_API_KEY": "YOUR_API_KEY" }
                    }
                }
            }))?),
            other => bail!(
                "Unknown client '{other}'. Expected: claude-code, codex, cursor, antigravity, claude-desktop"
            ),
        };
    }

    let q_vault = sh_quote(vault_path);
    match client_norm.as_str() {
        "claude-code" => Ok(format!(
            "claude mcp add psionic -- psionic --vault {q_vault} mcp"
        )),
        "codex" => Ok(format!(
            "codex mcp add psionic -- psionic --vault {q_vault} mcp"
        )),
        "cursor" | "claude-desktop" | "antigravity" => Ok(serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "psionic": {
                    "command": "psionic",
                    "args": ["--vault", vault_path, "mcp"]
                }
            }
        }))?),
        other => bail!(
            "Unknown client '{other}'. Expected: claude-code, codex, cursor, antigravity, claude-desktop"
        ),
    }
}
