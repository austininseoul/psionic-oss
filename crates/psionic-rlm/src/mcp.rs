//! Minimal stdio MCP client (newline-delimited JSON-RPC 2.0).
use std::{collections::BTreeMap, process::Stdio, time::Duration};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Split},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::timeout,
};

use crate::{
    infer::TOKEN_ENV,
    types::{Result, RlmError},
};

const PROTOCOL: &str = "2025-06-18";
const CALL_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_TOOL_PAGES: usize = 100;

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub text: String,
    pub is_error: bool,
}

pub struct McpClient {
    // Held only so that dropping the client kills the server.
    _child: Child,
    stdin: ChildStdin,
    lines: Split<BufReader<ChildStdout>>,
    next_id: u64,
}

impl McpClient {
    /// Starts the server and completes the MCP handshake. Server stderr is inherited.
    pub async fn spawn(
        command: &str,
        args: &[String],
        env: &BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut child = Command::new(command)
            .args(args)
            .env_remove(TOKEN_ENV)
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| failed(format!("cannot start `{command}`: {e}")))?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            return Err(failed("server has no stdio pipes".into()));
        };
        let mut client = Self {
            _child: child,
            stdin,
            lines: BufReader::new(stdout).split(b'\n'),
            next_id: 0,
        };
        client
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL,
                    "capabilities": {},
                    "clientInfo": {"name": "psionic-rlm", "version": env!("CARGO_PKG_VERSION")},
                }),
            )
            .await?;
        client
            .send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .await?;
        Ok(client)
    }

    pub async fn list_tools(&mut self) -> Result<Vec<ToolDef>> {
        let mut tools = Vec::new();
        let mut params = json!({});
        for _ in 0..MAX_TOOL_PAGES {
            let page = self.request("tools/list", params.clone()).await?;
            for tool in page["tools"].as_array().into_iter().flatten() {
                let name = tool["name"]
                    .as_str()
                    .ok_or_else(|| failed("tool without a name".into()))?;
                tools.push(ToolDef {
                    name: name.to_owned(),
                    description: tool["description"].as_str().unwrap_or_default().to_owned(),
                    input_schema: tool
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object"})),
                });
            }
            match page["nextCursor"].as_str() {
                Some(cursor) if params["cursor"] == cursor => {
                    return Err(failed("tools/list repeated its cursor".into()));
                }
                Some(cursor) => params = json!({"cursor": cursor}),
                None => return Ok(tools),
            }
        }
        Err(failed(format!(
            "tools/list exceeded {MAX_TOOL_PAGES} pages"
        )))
    }

    pub async fn call_tool(&mut self, name: &str, args: &Value) -> Result<ToolResult> {
        let result = self
            .request("tools/call", json!({"name": name, "arguments": args}))
            .await?;
        let mut parts: Vec<String> = Vec::new();
        for block in result["content"].as_array().into_iter().flatten() {
            let text = block["text"]
                .as_str()
                .or_else(|| block["resource"]["text"].as_str());
            parts.push(match text {
                Some(text) => text.to_owned(),
                None => format!("[{} content]", block["type"].as_str().unwrap_or("unknown")),
            });
        }
        if parts.is_empty()
            && let Some(structured) = result.get("structuredContent")
        {
            parts.push(structured.to_string());
        }
        Ok(ToolResult {
            text: parts.join("\n"),
            is_error: result["isError"].as_bool().unwrap_or(false),
        })
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        timeout(CALL_TIMEOUT, self.exchange(method, params))
            .await
            .map_err(|_| RlmError::Deadline(format!("mcp {method} exceeded {CALL_TIMEOUT:?}")))?
    }

    async fn exchange(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await?;
        loop {
            let line = self
                .lines
                .next_segment()
                .await?
                .ok_or_else(|| failed(format!("server closed its output during {method}")))?;
            // Servers that print stray non-JSON lines are tolerated. Decoding is lossy so that
            // a reply with one bad byte still reports the outcome of a call that already ran.
            let line = String::from_utf8_lossy(&line);
            let Ok(mut message) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if message.get("method").is_some() {
                self.answer_server(&message).await?;
            } else if message["id"] == id {
                // Other ids are late replies to calls that already timed out.
                if let Some(error) = message.get("error") {
                    return Err(failed(format!("{method}: {error}")));
                }
                return Ok(message["result"].take());
            }
        }
    }

    async fn answer_server(&mut self, message: &Value) -> Result<()> {
        let Some(id) = message.get("id") else {
            return Ok(());
        };
        let reply = if message["method"] == "ping" {
            json!({"jsonrpc": "2.0", "id": id, "result": {}})
        } else {
            json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "unsupported"}})
        };
        self.send(&reply).await
    }

    async fn send(&mut self, message: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(message)?;
        line.push(b'\n');
        self.stdin.write_all(&line).await?;
        self.stdin.flush().await?;
        Ok(())
    }
}

fn failed(message: String) -> RlmError {
    RlmError::Invalid(format!("mcp: {message}"))
}
