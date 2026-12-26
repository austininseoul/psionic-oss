//! Root agent loop over raw Messages JSON.
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    assets::Assets,
    engine::{RlmSession, SessionConfig},
    infer::{BrokerSubModelProvider, claude_model, text_of, usage_of},
    mcp::{McpClient, ToolDef},
    scopewall::ScopeWall,
    search::{SearchOpts, Searcher},
    store::{Store, Strategy},
    types::{Limits, Result, RlmError, Usage},
};

pub const DEFAULT_ROOT_MODEL: &str = "claude-sonnet-5-6";
pub const DEFAULT_MAX_TURNS: usize = 40;
/// Kept low enough that a non-streamed reply finishes inside the 120 s request timeout.
const MAX_TOKENS: u32 = 8_000;
const MEMORY_DIR_BYTES: u64 = 8 * 1024 * 1024;
/// Longest tool name the Messages API accepts.
const TOOL_NAME_CHARS: usize = 128;
/// Kept from app tools in every mode, so that a task sees the same app tool names in both.
const RESERVED_TOOLS: [&str; 5] = [
    "rlm",
    "memory_search",
    "memory_read",
    "memory_sql",
    "write_memory",
];

const DIRECT_SYSTEM: &str = "You are an assistant that acts for one user through app tools. \
The user's history is available through memory_search, memory_read and memory_sql. \
Look up what you need, carry out the request with the app tools, then briefly report what you did.";

const RLM_DESCRIPTION: &str = "Run JavaScript over the user's history. The code is the body of an async function: \
top-level `await` and `return` work. Output is console.log lines plus the returned value; only that output reaches you, \
so filter and summarise in code. `state` persists between calls.
memory.search(query, {limit, kind: 'entries'|'docs'|'all', after, before, role, sessionId}) -> [{kind, id, sessionId, seq, path, title, ts, role, text, score}]
memory.query(sql, {params}) -> {columns, rows, truncated}; one SELECT over entries(id, session_id, seq, ts, role, kind, text), docs(id, path, title, ts, text), retrieval_strategies
memory.read(sessionId, seq, {before, after, hydrate}) -> [entry]
infer.run(prompt, {system, schema, json, maxTokens}) -> Promise<string|object>, a small sub-model that sees only the prompt; run several with Promise.all; infer.remaining()
strategies.save({name, when, recipe}); strategies.list()
lib.multiSearch([phrasings], opts), lib.timeline(term), lib.context(hits, {before, after}), lib.compact(rows, maxChars)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Memory only through the JavaScript session.
    Rlm,
    /// Baseline: memory tools return rows straight into the root context.
    Direct,
}

/// Command line of the MCP server that provides the app tools.
#[derive(Debug, Clone, Deserialize)]
pub struct AppServer {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

pub struct AgentConfig {
    pub db_path: PathBuf,
    pub scope: String,
    pub session_id: String,
    pub prompt: String,
    pub mode: Mode,
    pub model: String,
    pub gateway: BrokerSubModelProvider,
    pub assets: Assets,
    pub limits: Limits,
    pub max_turns: usize,
    pub apps: Option<AppServer>,
    /// Adds the `write_memory` tool, confined to this directory.
    pub memory_dir: Option<MemoryDir>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseRecord {
    pub usage: Usage,
    pub latency_ms: u64,
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolRecord {
    /// Index into `AgentRun::responses`.
    pub turn: usize,
    pub id: String,
    pub name: String,
    pub input: Value,
    pub is_error: bool,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AgentRun {
    pub model: String,
    pub final_text: String,
    /// The API stop reason, or `max_turns`, or `error`.
    pub stop: String,
    /// Set whenever the run did not complete, not only when `stop` is `error`.
    pub error: Option<String>,
    pub root_usage: Usage,
    pub sub_usage: Usage,
    pub latency_ms: u64,
    pub responses: Vec<ResponseRecord>,
    pub tool_calls: Vec<ToolRecord>,
    pub system: String,
    pub messages: Vec<Value>,
}

/// Setup problems are `Err`. A model call that fails later ends the run with `stop = "error"`,
/// because app tools may already have acted and the transcript must survive.
pub async fn run_agent(mut config: AgentConfig) -> Result<AgentRun> {
    let started = Instant::now();
    let model = claude_model(&config.model)?;
    let system = match config.mode {
        Mode::Direct => DIRECT_SYSTEM.to_owned(),
        Mode::Rlm => {
            let saved = Store::open(&config.db_path)?.list_strategies(&config.scope)?;
            system_prompt(&config.assets, &saved)
        }
    };
    let mut run = AgentRun {
        model: model.clone(),
        system,
        messages: vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": config.prompt.clone()}],
        })],
        ..AgentRun::default()
    };
    let gateway = config.gateway.clone();
    let (sub_gateway, meter) = config.gateway.metered();
    config.gateway = sub_gateway;
    let max_turns = config.max_turns;
    let (mut toolbox, mut tools) = Toolbox::open(config).await?;
    if let Some(last) = tools.last_mut() {
        last["cache_control"] = json!({"type": "ephemeral"});
    }

    let mut app_acted = false;
    run.stop = "max_turns".into();
    for turn in 0..max_turns {
        let body = json!({
            "model": model,
            "max_tokens": MAX_TOKENS,
            "system": [{"type": "text", "text": run.system, "cache_control": {"type": "ephemeral"}}],
            "tools": tools,
            "messages": with_cache_marker(&run.messages),
        });
        let asked = Instant::now();
        let mut response = match gateway.messages(body).await {
            Ok(response) => response,
            Err(e) => {
                run.stop = "error".into();
                run.error = Some(e.to_string());
                break;
            }
        };
        let usage = usage_of(&response);
        run.root_usage.add(&usage);
        let stop_reason = response["stop_reason"].as_str().map(str::to_owned);
        run.responses.push(ResponseRecord {
            usage,
            latency_ms: millis(asked),
            stop_reason: stop_reason.clone(),
        });
        let content = response["content"].take();
        run.final_text = text_of(&content);
        let calls: Vec<Value> = content
            .as_array()
            .into_iter()
            .flatten()
            .filter(|b| b["type"] == "tool_use")
            .cloned()
            .collect();
        run.messages
            .push(json!({"role": "assistant", "content": content}));
        if calls.is_empty() {
            run.stop = stop_reason.unwrap_or_else(|| "unknown".into());
            break;
        }
        // A cut-off reply may hold a half-written call, so none of its calls run.
        let truncated = matches!(
            stop_reason.as_deref(),
            Some("max_tokens" | "model_context_window_exceeded")
        );
        // A refused reply must not act, and ends the run.
        let refused = stop_reason.as_deref() == Some("refusal");
        let mut results = Vec::with_capacity(calls.len());
        for mut call in calls {
            let name = call["name"].as_str().unwrap_or_default().to_owned();
            let id = call["id"].as_str().unwrap_or_default().to_owned();
            let input = call["input"].take();
            let begun = Instant::now();
            let outcome = if refused {
                Err("not executed: the reply was a refusal".into())
            } else if truncated {
                Err(
                    "not executed: the reply hit the output token limit; retry with smaller calls"
                        .into(),
                )
            } else {
                toolbox.call(&name, &input).await
            };
            let is_error = outcome.is_err();
            app_acted |= !is_error && toolbox.app_tools.contains_key(&name);
            let mut text = outcome.unwrap_or_else(|e| e);
            if text.is_empty() {
                text.push_str("(no output)");
            }
            results.push(json!({
                "type": "tool_result", "tool_use_id": id, "content": text, "is_error": is_error,
            }));
            run.tool_calls.push(ToolRecord {
                turn,
                id,
                name,
                input,
                is_error,
                latency_ms: millis(begun),
            });
        }
        run.messages
            .push(json!({"role": "user", "content": results}));
        if refused {
            run.stop = "refusal".into();
            break;
        }
    }
    if run.error.is_none() {
        run.error = incomplete(&run, app_acted);
    }
    run.latency_ms = millis(started);
    drop(toolbox);
    run.sub_usage = meter.total().await;
    Ok(run)
}

/// Why a run that ended without a failed model call still does not count as done.
fn incomplete(run: &AgentRun, app_acted: bool) -> Option<String> {
    match run.stop.as_str() {
        "end_turn" | "stop_sequence" => (run.final_text.trim().is_empty() && !app_acted)
            .then(|| "the model ended without an answer or a successful app tool call".into()),
        "max_turns" => Some(format!(
            "the model was still calling tools after {} replies",
            run.responses.len()
        )),
        stop => Some(format!("the last reply is incomplete: {stop}")),
    }
}

fn system_prompt(assets: &Assets, saved: &[Strategy]) -> String {
    let mut prompt = assets.root_system.trim_end().to_owned();
    let builtin = assets
        .strategies
        .iter()
        .filter(|s| saved.iter().all(|kept| kept.name != s.name));
    for (i, s) in builtin.chain(saved).enumerate() {
        if i == 0 {
            prompt.push_str("\n\nRetrieval strategies that worked before:");
        }
        prompt.push_str(&format!("\n- {} (when {}): {}", s.name, s.when, s.recipe));
    }
    prompt
}

/// Marks the last block of the last message; the recorded transcript stays unmarked.
fn with_cache_marker(messages: &[Value]) -> Vec<Value> {
    let mut messages = messages.to_vec();
    if let Some(block) = messages
        .last_mut()
        .and_then(|m| m["content"].as_array_mut())
        .and_then(|blocks| blocks.last_mut())
    {
        block["cache_control"] = json!({"type": "ephemeral"});
    }
    messages
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

enum Memory {
    Rlm(Box<RlmSession>),
    Direct(Box<(ScopeWall, Searcher)>),
}

struct Toolbox {
    memory: Memory,
    apps: Option<McpClient>,
    /// Name shown to the model -> name on the app server.
    app_tools: HashMap<String, String>,
    memory_dir: Option<MemoryDir>,
    output_chars: usize,
}

impl Toolbox {
    async fn open(config: AgentConfig) -> Result<(Self, Vec<Value>)> {
        let output_chars = config.limits.output_chars;
        let scopes = vec![config.scope.clone()];
        let (memory, mut tools) = match config.mode {
            Mode::Rlm => {
                let session = RlmSession::new(SessionConfig {
                    db_path: config.db_path,
                    scopes,
                    write_scope: config.scope,
                    session_id: config.session_id,
                    limits: config.limits,
                    weights: config.assets.weights,
                    provider: Arc::new(config.gateway),
                    helpers_js: config.assets.helpers_js,
                    archive: None,
                })?;
                (Memory::Rlm(Box::new(session)), rlm_tools())
            }
            Mode::Direct => {
                let wall = ScopeWall::open(&config.db_path, &scopes, &config.limits)?;
                let searcher = Searcher::open(
                    &config.db_path,
                    &scopes,
                    &config.limits,
                    config.assets.weights,
                )?;
                (Memory::Direct(Box::new((wall, searcher))), direct_tools())
            }
        };
        if config.memory_dir.is_some() {
            tools.push(json!({
                "name": "write_memory",
                "description": "Create or fully replace one UTF-8 text file in the memory directory.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path, e.g. MEMORY.md or topics/work.md"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            }));
        }
        let mut apps = None;
        let mut app_tools = HashMap::new();
        if let Some(server) = config.apps {
            let mut client = McpClient::spawn(&server.command, &server.args, &server.env).await?;
            let listed = client.list_tools().await?;
            for (exposed, tool) in exposed_names(&listed).into_iter().zip(listed) {
                tools.push(json!({
                    "name": exposed,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }));
                app_tools.insert(exposed, tool.name);
            }
            apps = Some(client);
        }
        let toolbox = Self {
            memory,
            apps,
            app_tools,
            memory_dir: config.memory_dir,
            output_chars,
        };
        Ok((toolbox, tools))
    }

    /// `Err` is the text of an `is_error` tool result.
    async fn call(&mut self, name: &str, input: &Value) -> std::result::Result<String, String> {
        if let Some(app_name) = self.app_tools.get(name)
            && let Some(apps) = &mut self.apps
        {
            let result = apps
                .call_tool(app_name, input)
                .await
                .map_err(|e| cap(e.to_string(), self.output_chars))?;
            let text = cap(result.text, self.output_chars);
            return if result.is_error { Err(text) } else { Ok(text) };
        }
        if name == "write_memory"
            && let Some(dir) = &self.memory_dir
        {
            return write_memory(dir, input).map_err(|e| e.to_string());
        }
        match &mut self.memory {
            Memory::Rlm(session) if name == "rlm" => {
                let code = text_arg(input, "code").map_err(|e| e.to_string())?;
                let turn = session.eval(code).await;
                match turn.error {
                    None => Ok(turn.output),
                    Some(error) if turn.output.is_empty() => Err(error),
                    Some(error) => Err(format!("{}\n{error}", turn.output)),
                }
            }
            Memory::Direct(tools) if name.starts_with("memory_") => {
                let text =
                    direct_call(&tools.0, &tools.1, name, input).map_err(|e| e.to_string())?;
                Ok(cap(text, self.output_chars))
            }
            _ => Err(format!("unknown tool `{name}`")),
        }
    }
}

/// One unique, API-valid name per app tool. Names that need no change always keep theirs.
fn exposed_names(tools: &[ToolDef]) -> Vec<String> {
    let valid = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    let usable = |name: &str| {
        !RESERVED_TOOLS.contains(&name)
            && (1..=TOOL_NAME_CHARS).contains(&name.len())
            && name.bytes().all(valid)
    };
    let mut taken: HashSet<String> = HashSet::new();
    let kept: Vec<bool> = tools
        .iter()
        .map(|t| usable(&t.name) && taken.insert(t.name.clone()))
        .collect();
    tools
        .iter()
        .zip(kept)
        .map(|(tool, kept)| {
            if kept {
                return tool.name.clone();
            }
            let mut base: String = tool
                .name
                .chars()
                .map(|c| {
                    if u8::try_from(c).is_ok_and(valid) {
                        c
                    } else {
                        '_'
                    }
                })
                .take(TOOL_NAME_CHARS)
                .collect();
            if !usable(&base) {
                base.insert_str(0, "app_");
            }
            let mut name = base.clone();
            let mut n = 1;
            while !taken.insert(name.clone()) {
                n += 1;
                let suffix = format!("_{n}");
                name = base
                    .chars()
                    .take(TOOL_NAME_CHARS - suffix.len())
                    .chain(suffix.chars())
                    .collect();
            }
            name
        })
        .collect()
}

fn rlm_tools() -> Vec<Value> {
    vec![json!({
        "name": "rlm",
        "description": RLM_DESCRIPTION,
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "JavaScript to run"}},
            "required": ["code"],
        },
    })]
}

fn direct_tools() -> Vec<Value> {
    let text = json!({"type": "string"});
    let int = json!({"type": "integer"});
    vec![
        json!({
            "name": "memory_search",
            "description": "Search the user's history. Returns ranked messages and documents.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": text, "limit": int, "after": text, "before": text, "role": text, "sessionId": text,
                    "kind": {"type": "string", "enum": ["entries", "docs", "all"]},
                },
                "required": ["query"],
            },
        }),
        json!({
            "name": "memory_read",
            "description": "Read one message with its neighbours. hydrate loads the full text of oversized messages.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sessionId": text, "seq": int, "before": int, "after": int, "hydrate": {"type": "boolean"},
                },
                "required": ["sessionId", "seq"],
            },
        }),
        json!({
            "name": "memory_sql",
            "description": "Run one SQLite SELECT over entries(id, session_id, seq, ts, role, kind, text) and docs(id, path, title, ts, text).",
            "input_schema": {
                "type": "object",
                "properties": {"sql": text, "params": {"type": "array", "items": {}}},
                "required": ["sql"],
            },
        }),
    ]
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReadArgs {
    session_id: String,
    seq: i64,
    #[serde(default = "neighbours")]
    before: u32,
    #[serde(default = "neighbours")]
    after: u32,
    #[serde(default)]
    hydrate: bool,
}

fn neighbours() -> u32 {
    3
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SqlArgs {
    sql: String,
    #[serde(default)]
    params: Vec<Value>,
}

fn direct_call(wall: &ScopeWall, searcher: &Searcher, name: &str, input: &Value) -> Result<String> {
    let value = match name {
        "memory_search" => {
            let query = text_arg(input, "query")?;
            let mut opts = input.clone();
            if let Some(map) = opts.as_object_mut() {
                map.remove("query");
            }
            let opts: SearchOpts = serde_json::from_value(opts)?;
            serde_json::to_string(&searcher.search(query, &opts)?)?
        }
        "memory_read" => {
            let args = ReadArgs::deserialize(input)?;
            let rows = wall.read(
                &args.session_id,
                args.seq,
                args.before as usize,
                args.after as usize,
                args.hydrate,
            )?;
            serde_json::to_string(&rows)?
        }
        "memory_sql" => {
            let args = SqlArgs::deserialize(input)?;
            serde_json::to_string(&wall.query(&args.sql, &args.params)?)?
        }
        _ => return Err(RlmError::Invalid(format!("unknown tool `{name}`"))),
    };
    Ok(value)
}

fn text_arg<'a>(input: &'a Value, key: &str) -> Result<&'a str> {
    input[key]
        .as_str()
        .ok_or_else(|| RlmError::Invalid(format!("`{key}` must be a string")))
}

fn cap(mut text: String, max_chars: usize) -> String {
    if let Some((cut, _)) = text.char_indices().nth(max_chars) {
        let dropped = text[cut..].chars().count();
        text.truncate(cut);
        text.push_str(&format!("…[+{dropped} chars]"));
    }
    text
}

fn write_memory(dir: &MemoryDir, input: &Value) -> Result<String> {
    let content = text_arg(input, "content")?;
    let path = text_arg(input, "path")?;
    dir.write(path, content)?;
    Ok(format!("wrote {} bytes to {path}", content.len()))
}

/// A directory the model may fill with plain files. Assumes no concurrent writer.
#[derive(Debug, Clone)]
pub struct MemoryDir {
    root: PathBuf,
}

impl MemoryDir {
    /// Creates `root`; refuses one that already has files, which could pass for this run's output.
    pub fn create(root: &Path) -> Result<Self> {
        fs::create_dir_all(root)?;
        if fs::read_dir(root)?.next().is_some() {
            return Err(RlmError::Invalid(format!(
                "{} is not empty",
                root.display()
            )));
        }
        Ok(Self {
            root: root.canonicalize()?,
        })
    }

    pub fn write(&self, path: &str, content: &str) -> Result<()> {
        let denied = |why: &str| RlmError::Denied(format!("write_memory path `{path}`: {why}"));
        let relative = Path::new(path);
        let mut parts = Vec::new();
        for part in relative.components() {
            match part {
                Component::Normal(name) if !name.as_encoded_bytes().starts_with(b".") => {
                    parts.push(name)
                }
                _ => return Err(denied("must be relative, without `..` or dotfiles")),
            }
        }
        let Some((file, parents)) = parts.split_last() else {
            return Err(denied("is empty"));
        };
        if path.ends_with('/') || path.contains(['\\', '\0']) {
            return Err(denied("is not a plain file path"));
        }
        // Every existing component is checked before anything is created.
        let mut target = self.root.clone();
        for parent in parents {
            target.push(parent);
            if fs::symlink_metadata(&target).is_ok_and(|m| !m.is_dir()) {
                return Err(denied("goes through something that is not a directory"));
            }
        }
        let parent = target.clone();
        target.push(file);
        let replaced = match fs::symlink_metadata(&target) {
            Ok(meta) if !meta.is_file() => return Err(denied("is not a regular file")),
            Ok(meta) => meta.len(),
            Err(_) => 0,
        };
        let used: u64 = self
            .files()?
            .iter()
            .map(|(_, bytes)| bytes.len() as u64)
            .sum();
        if used - replaced + content.len() as u64 > MEMORY_DIR_BYTES {
            return Err(RlmError::Budget(
                "memory directory is limited to 8 MiB".into(),
            ));
        }
        fs::create_dir_all(parent)?;
        fs::write(target, content)?;
        Ok(())
    }

    /// Every file, sorted by relative path.
    pub fn files(&self) -> Result<Vec<(String, Vec<u8>)>> {
        read_tree(&self.root)
    }
}

/// Regular files under `root` sorted by relative path. A symlink is an error.
pub fn read_tree(root: &Path) -> Result<Vec<(String, Vec<u8>)>> {
    let (files, irregular) = walk_tree(root)?;
    match irregular.first() {
        Some(path) => Err(RlmError::Denied(format!(
            "{} is not a regular file",
            path.display()
        ))),
        None => Ok(files),
    }
}

/// Regular files with their contents, and the paths of everything that is neither a regular
/// file nor a directory. Symlinks are never followed.
pub type Tree = (Vec<(String, Vec<u8>)>, Vec<PathBuf>);

pub fn walk_tree(root: &Path) -> Result<Tree> {
    let mut files = Vec::new();
    let mut irregular = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let (path, kind) = (entry.path(), entry.file_type()?);
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                let name = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned();
                files.push((name, fs::read(&path)?));
            } else {
                irregular.push(path);
            }
        }
    }
    files.sort();
    irregular.sort();
    Ok((files, irregular))
}
