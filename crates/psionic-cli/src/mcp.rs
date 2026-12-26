//! Shared JSON-RPC 2.0 MCP engine (9 tools, 3 prompts, 3 resources)
//! used identically by both `psionic mcp` (stdio) and `psionic serve` (`POST /mcp`).

use anyhow::Result;
use serde_json::{Map, Value, json};
use std::io::{BufRead, Write};

use crate::vault::{
    LocalVault, RecallInput, ReflectInput, RetainInput, SaveStrategyRequest, SearchInput,
};

pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
pub const DEFAULT_PROTOCOL_VERSION: &str = "2025-11-25";
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_BATCH: usize = 20;

pub fn is_supported_protocol(version: &str) -> bool {
    SUPPORTED_PROTOCOL_VERSIONS.contains(&version)
}

pub fn server_info() -> Value {
    json!({
        "name": "psionic-open",
        "version": env!("CARGO_PKG_VERSION"),
    })
}

pub fn tool_list() -> Value {
    json!([
        {
            "name": "psionic_retain",
            "description": "Save a memory to the local SQLite WAL vault. Pass a ref to update it later.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string", "minLength": 1, "description": "Memory text to save (max 512 KB)." },
                    "ref": { "type": "string", "minLength": 1, "maxLength": 256, "description": "Optional stable ref key for upsert." },
                    "title": { "type": "string", "maxLength": 256 },
                    "corpus": { "type": "string", "maxLength": 64, "default": "memory" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "date": { "type": "string", "description": "ISO date YYYY-MM-DD." },
                    "metadata": { "type": "object" }
                },
                "required": ["content"]
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_recall",
            "description": "Find the memories most relevant to a question using 5-lane hybrid search.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "minLength": 1 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 8 },
                    "max_tokens": { "type": "integer", "minimum": 64, "maximum": 32000, "default": 1600 },
                    "corpus": { "type": "string" },
                    "tag": { "type": "string" },
                    "after": { "type": "string" },
                    "before": { "type": "string" }
                },
                "required": ["query"]
            },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_search",
            "description": "Search or list memories by corpus, tag and date. Without a query, lists the newest.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "corpus": { "type": "string" },
                    "tag": { "type": "string" },
                    "after": { "type": "string" },
                    "before": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 20 },
                    "offset": { "type": "integer", "minimum": 0, "default": 0 }
                }
            },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_reflect",
            "description": "Build a cited chronological timeline, flag possible updates between memories, and return a prompt block.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "minLength": 1 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 12 },
                    "max_tokens": { "type": "integer", "minimum": 128, "maximum": 32000, "default": 2000 },
                    "corpus": { "type": "string" },
                    "tag": { "type": "string" }
                },
                "required": ["query"]
            },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_forget",
            "description": "Permanently delete one memory by its ref or id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ref": { "type": "string", "minLength": 1 },
                    "id": { "type": "string", "minLength": 1 }
                }
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_strategy_save",
            "description": "Save a reusable retrieval or problem-solving strategy. Saving the same name updates it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "when_to_use": { "type": "string", "minLength": 1 },
                    "recipe": { "type": "string", "minLength": 1 },
                    "scope": { "type": "string" }
                },
                "required": ["name", "when_to_use", "recipe"]
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true, "idempotentHint": true, "openWorldHint": false }
        },
        {
            "name": "psionic_strategy_list",
            "description": "List saved strategies in this vault, ordered by most used first.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_strategy_hit",
            "description": "Increment the hit count of a strategy after applying it successfully.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "minLength": 1, "maxLength": 64 }
                },
                "required": ["id"]
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        },
        {
            "name": "psionic_usage",
            "description": "Return local SQLite vault memory, chunk, strategy counts and database size.",
            "inputSchema": { "type": "object", "properties": {} },
            "annotations": { "readOnlyHint": true, "destructiveHint": false, "idempotentHint": false, "openWorldHint": false }
        }
    ])
}

pub fn prompt_list() -> Value {
    json!([
        {
            "name": "recall_before_answer",
            "description": "Check the vault before answering a question that may depend on prior sessions.",
            "arguments": [{ "name": "topic", "description": "Question or project topic to check in memory.", "required": true }]
        },
        {
            "name": "remember_decision",
            "description": "Store a durable architecture, preference or project decision in the vault.",
            "arguments": [
                { "name": "decision", "description": "Decision or fact to keep.", "required": true },
                { "name": "ref", "description": "Optional stable ref key for future updates." }
            ]
        },
        {
            "name": "session_handoff",
            "description": "Build a concise session handoff brief from vault memories on a topic.",
            "arguments": [{ "name": "topic", "description": "Project or feature name to summarize.", "required": true }]
        }
    ])
}

pub fn resource_list() -> Value {
    json!([
        {
            "uri": "psionic://vault/usage",
            "name": "Vault Usage",
            "description": "Current local SQLite vault memory, chunk, strategy counts and size.",
            "mimeType": "application/json"
        },
        {
            "uri": "psionic://vault/recent",
            "name": "Recent Memories",
            "description": "The 20 most recently stored memories in this vault.",
            "mimeType": "application/json"
        },
        {
            "uri": "psionic://vault/strategies",
            "name": "Saved Strategies",
            "description": "Saved retrieval and problem-solving strategies ordered by hit count.",
            "mimeType": "application/json"
        }
    ])
}

pub fn server_card(base_url: &str, auth_required: bool) -> Value {
    let base = base_url.trim_end_matches('/');
    json!({
        "schemaVersion": "1.0",
        "serverInfo": server_info(),
        "protocolVersions": SUPPORTED_PROTOCOL_VERSIONS,
        "transport": {
            "type": "streamable-http",
            "endpoint": format!("{base}/mcp"),
            "stdioCommand": "psionic mcp"
        },
        "authentication": if auth_required {
            json!({ "type": "bearer", "header": "Authorization" })
        } else {
            json!({ "type": "none" })
        },
        "tools": tool_list(),
        "prompts": prompt_list(),
        "resources": resource_list(),
    })
}

pub fn rpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message.into() }
    })
}

pub fn handle_payload(vault: &LocalVault, payload: Value) -> (Option<Value>, Option<String>) {
    if let Value::Array(items) = payload {
        if items.is_empty() || items.len() > MAX_BATCH {
            return (
                Some(rpc_error(
                    Value::Null,
                    -32600,
                    format!("Batch size must be 1..={MAX_BATCH}"),
                )),
                None,
            );
        }
        let mut replies = Vec::new();
        let mut proto = None;
        for item in items {
            let (rep, p) = handle_single(vault, item);
            if proto.is_none() {
                proto = p;
            }
            if let Some(v) = rep {
                replies.push(v);
            }
        }
        if replies.is_empty() {
            (None, proto)
        } else {
            (Some(Value::Array(replies)), proto)
        }
    } else {
        handle_single(vault, payload)
    }
}

fn handle_single(vault: &LocalVault, msg: Value) -> (Option<Value>, Option<String>) {
    let Some(obj) = msg.as_object() else {
        return (Some(rpc_error(Value::Null, -32600, "Invalid JSON-RPC request")), None);
    };
    let has_id = obj.contains_key("id");
    let id = obj.get("id").cloned().unwrap_or(Value::Null);
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return (Some(rpc_error(id, -32600, "jsonrpc must be '2.0'")), None);
    }
    let Some(method) = obj.get("method").and_then(Value::as_str) else {
        return (Some(rpc_error(id, -32600, "method must be a string")), None);
    };
    let params = match obj.get("params") {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => {
            if !has_id {
                return (None, None);
            }
            return (Some(rpc_error(id, -32602, "params must be an object")), None);
        }
    };

    if !has_id {
        return (None, None);
    }
    if method.starts_with("notifications/") {
        return (
            Some(rpc_error(id, -32600, "Notifications must not include an id")),
            None,
        );
    }

    match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let chosen = if is_supported_protocol(requested) {
                requested
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            let result = json!({
                "protocolVersion": chosen,
                "capabilities": {
                    "tools": { "listChanged": false },
                    "prompts": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false }
                },
                "serverInfo": server_info(),
                "instructions": "Use psionic_recall before answering questions that may depend on prior sessions, psionic_retain to persist durable facts or decisions, and psionic_reflect to resolve timelines."
            });
            (
                Some(json!({ "jsonrpc": "2.0", "id": id, "result": result })),
                Some(chosen.to_string()),
            )
        }
        "ping" => (Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })), None),
        "tools/list" => (
            Some(json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tool_list() } })),
            None,
        ),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return (Some(rpc_error(id, -32602, "tools/call requires string name")), None);
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => Value::Object(Map::new()),
                Some(v) if v.is_object() => v.clone(),
                Some(_) => {
                    return (
                        Some(rpc_error(id, -32602, "tools/call arguments must be an object")),
                        None,
                    );
                }
            };
            match dispatch_tool(vault, name, args) {
                Ok(out) => {
                    let text = serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string());
                    (
                        Some(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": out,
                                "isError": false
                            }
                        })),
                        None,
                    )
                }
                Err(ToolError::Unknown(msg)) => (Some(rpc_error(id, -32602, msg)), None),
                Err(ToolError::Invalid(msg)) | Err(ToolError::Exec(msg)) => (
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": msg }],
                            "isError": true
                        }
                    })),
                    None,
                ),
            }
        }
        "prompts/list" => (
            Some(json!({ "jsonrpc": "2.0", "id": id, "result": { "prompts": prompt_list() } })),
            None,
        ),
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return (Some(rpc_error(id, -32602, "prompts/get requires string name")), None);
            };
            let args = params.get("arguments").and_then(Value::as_object);
            let rendered = match name {
                "recall_before_answer" => {
                    let Some(topic) = args
                        .and_then(|a| a.get("topic"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return (
                            Some(rpc_error(id, -32602, "recall_before_answer requires non-empty topic")),
                            None,
                        );
                    };
                    format!(
                        "Call psionic_recall with query \"{topic}\" before answering. Cite any returned memory refs, and if the vault has conflicting updates, call psionic_reflect to inspect the timeline."
                    )
                }
                "remember_decision" => {
                    let Some(decision) = args
                        .and_then(|a| a.get("decision"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return (
                            Some(rpc_error(id, -32602, "remember_decision requires non-empty decision")),
                            None,
                        );
                    };
                    let ref_clause = args
                        .and_then(|a| a.get("ref"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|r| format!(" using ref \"{r}\""))
                        .unwrap_or_default();
                    format!(
                        "Call psionic_retain{ref_clause} to store this decision clearly with searchable tags and concrete identifiers: {decision}"
                    )
                }
                "session_handoff" => {
                    let Some(topic) = args
                        .and_then(|a| a.get("topic"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return (
                            Some(rpc_error(id, -32602, "session_handoff requires non-empty topic")),
                            None,
                        );
                    };
                    format!(
                        "Call psionic_reflect for \"{topic}\" and psionic_strategy_list, then output a handoff brief with current status, open risks, and cited memory refs."
                    )
                }
                _ => {
                    return (
                        Some(rpc_error(id, -32602, format!("Unknown prompt: {name}"))),
                        None,
                    );
                }
            };
            (
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "messages": [{
                            "role": "user",
                            "content": { "type": "text", "text": rendered }
                        }]
                    }
                })),
                None,
            )
        }
        "resources/list" => (
            Some(json!({ "jsonrpc": "2.0", "id": id, "result": { "resources": resource_list() } })),
            None,
        ),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Value::as_str) else {
                return (Some(rpc_error(id, -32602, "resources/read requires string uri")), None);
            };
            let data = match uri {
                "psionic://vault/usage" => vault.usage().and_then(|v| Ok(serde_json::to_value(v)?)),
                "psionic://vault/recent" => vault
                    .search(SearchInput {
                        limit: Some(20),
                        ..SearchInput::default()
                    })
                    .and_then(|v| Ok(serde_json::to_value(v)?)),
                "psionic://vault/strategies" => vault
                    .strategy_list(100)
                    .map(|v| json!({ "strategies": v })),
                _ => {
                    return (
                        Some(rpc_error(id, -32002, format!("Resource not found: {uri}"))),
                        None,
                    );
                }
            };
            match data {
                Ok(val) => (
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
                            }]
                        }
                    })),
                    None,
                ),
                Err(e) => (Some(rpc_error(id, -32603, e.to_string())), None),
            }
        }
        _ => (Some(rpc_error(id, -32601, format!("Method not found: {method}"))), None),
    }
}

enum ToolError {
    Unknown(String),
    Invalid(String),
    Exec(String),
}

fn dispatch_tool(vault: &LocalVault, name: &str, args: Value) -> std::result::Result<Value, ToolError> {
    match name {
        "psionic_retain" => {
            let input: RetainInput =
                serde_json::from_value(args).map_err(|e| ToolError::Invalid(e.to_string()))?;
            let out = vault.retain(input).map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_recall" => {
            let input: RecallInput =
                serde_json::from_value(args).map_err(|e| ToolError::Invalid(e.to_string()))?;
            let out = vault.recall(input).map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_search" => {
            let input: SearchInput =
                serde_json::from_value(args).map_err(|e| ToolError::Invalid(e.to_string()))?;
            let out = vault.search(input).map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_reflect" => {
            let input: ReflectInput =
                serde_json::from_value(args).map_err(|e| ToolError::Invalid(e.to_string()))?;
            let out = vault.reflect(input).map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_forget" => {
            let parse_opt_str = |field: &str| -> std::result::Result<Option<&str>, ToolError> {
                match args.get(field) {
                    None | Some(Value::Null) => Ok(None),
                    Some(Value::String(s)) => Ok(Some(s.trim()).filter(|v| !v.is_empty())),
                    Some(_) => Err(ToolError::Invalid(format!("psionic_forget {field} must be a string"))),
                }
            };
            let ref_arg = parse_opt_str("ref")?;
            let id_arg = parse_opt_str("id")?;
            let key = match (ref_arg, id_arg) {
                (Some(r), Some(i)) if r != i => {
                    return Err(ToolError::Invalid("Provide either ref or id, not two different values".to_string()));
                }
                (Some(r), _) => r,
                (None, Some(i)) => i,
                (None, None) => {
                    return Err(ToolError::Invalid("psionic_forget requires non-empty ref or id".to_string()));
                }
            };
            let out = vault.forget(key).map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_strategy_save" => {
            let req: SaveStrategyRequest =
                serde_json::from_value(args).map_err(|e| ToolError::Invalid(e.to_string()))?;
            let out = vault
                .strategy_save(req)
                .map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        "psionic_strategy_list" => {
            let rows = vault
                .strategy_list(100)
                .map_err(|e| ToolError::Exec(e.to_string()))?;
            Ok(json!({ "strategies": rows }))
        }
        "psionic_strategy_hit" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ToolError::Invalid("psionic_strategy_hit requires id".to_string()))?;
            let hit = vault
                .strategy_hit(id)
                .map_err(|e| ToolError::Exec(e.to_string()))?;
            Ok(json!({ "id": id, "recorded": hit }))
        }
        "psionic_usage" => {
            let out = vault.usage().map_err(|e| ToolError::Exec(e.to_string()))?;
            serde_json::to_value(out).map_err(|e| ToolError::Exec(e.to_string()))
        }
        _ => Err(ToolError::Unknown(format!("Unknown tool: {name}"))),
    }
}

/// Run the stdio JSON-RPC 2.0 loop over arbitrary `BufRead` / `Write` streams
/// (enforces a hard 4 MiB line cap without ever emitting spurious parse errors on EOF).
pub fn run_stdio_streams<R: BufRead, W: Write>(
    vault: &LocalVault,
    mut reader: R,
    mut writer: W,
) -> Result<()> {
    let mut line_buf: Vec<u8> = Vec::new();
    let mut discarding = false;

    loop {
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        };
        if available.is_empty() {
            if !discarding && !line_buf.is_empty() {
                process_line(vault, &line_buf, &mut writer)?;
                line_buf.clear();
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if discarding {
                discarding = false;
                line_buf.clear();
            } else if line_buf.len().saturating_add(nl_pos) > MAX_LINE_BYTES {
                line_buf.clear();
                write_json(&mut writer, &rpc_error(Value::Null, -32600, "Message exceeds 4 MB line limit"))?;
            } else {
                line_buf.extend_from_slice(&available[..nl_pos]);
                process_line(vault, &line_buf, &mut writer)?;
                line_buf.clear();
            }
            reader.consume(nl_pos + 1);
        } else {
            let chunk_len = available.len();
            if !discarding {
                if line_buf.len().saturating_add(chunk_len) > MAX_LINE_BYTES {
                    discarding = true;
                    line_buf.clear();
                    write_json(&mut writer, &rpc_error(Value::Null, -32600, "Message exceeds 4 MB line limit"))?;
                } else {
                    line_buf.extend_from_slice(available);
                }
            }
            reader.consume(chunk_len);
        }
    }
    Ok(())
}

fn process_line<W: Write>(vault: &LocalVault, raw: &[u8], writer: &mut W) -> Result<()> {
    let text = match std::str::from_utf8(raw) {
        Ok(s) => s.trim(),
        Err(_) => {
            return write_json(writer, &rpc_error(Value::Null, -32700, "Invalid UTF-8"));
        }
    };
    if text.is_empty() {
        return Ok(());
    }
    let parsed: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => {
            return write_json(writer, &rpc_error(Value::Null, -32700, "Parse error"));
        }
    };
    let (reply, _) = handle_payload(vault, parsed);
    if let Some(msg) = reply {
        write_json(writer, &msg)?;
    }
    Ok(())
}

fn write_json<W: Write>(writer: &mut W, val: &Value) -> Result<()> {
    serde_json::to_writer(&mut *writer, val)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
