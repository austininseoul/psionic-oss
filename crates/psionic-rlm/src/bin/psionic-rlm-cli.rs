//! JSON on stdout, logs on stderr.
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
};

use clap::{Parser, Subcommand, ValueEnum};
use psionic_rlm::{
    Limits, Result, RlmError,
    agent::{
        AgentConfig, AgentRun, AppServer, DEFAULT_MAX_TURNS, DEFAULT_ROOT_MODEL, MemoryDir, Mode,
        read_tree, run_agent, walk_tree,
    },
    assets::Assets,
    engine::{RlmSession, SessionConfig},
    infer::BrokerSubModelProvider,
    scrub::scrub,
    store::{NewDoc, NewEntry, Store},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const INLINE_BYTES: usize = 32 * 1024;
const EXCERPT_CHARS: usize = 4_000;
const FRONTIER_PROMPT: &str = "Study the whole stored history and build a memory directory from it with write_memory. \
Write MEMORY.md as a concise index plus topic files holding the durable facts, preferences, decisions and dates, \
with the latest superseding version of each. Keep every file small and cite session ids.";

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    DolphinJson,
    Jsonl,
    Dir,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModeArg {
    Rlm,
    Direct,
}

#[derive(clap::Args)]
struct Common {
    #[arg(long)]
    db: PathBuf,
    #[arg(long)]
    assets: Option<PathBuf>,
    #[arg(long, default_value = DEFAULT_ROOT_MODEL)]
    model: String,
}

#[derive(Subcommand)]
enum Cmd {
    Ingest {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        scope: String,
        #[arg(long, value_enum)]
        format: Format,
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },
    Rlm {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        scope: String,
        #[arg(long, value_enum, default_value = "rlm")]
        mode: ModeArg,
        /// Run one raw JavaScript turn without a root model.
        #[arg(long, conflicts_with = "prompt")]
        code: Option<String>,
        #[arg(required_unless_present = "code")]
        prompt: Option<String>,
    },
    EvalDolphin {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        task: PathBuf,
        #[arg(long, value_enum, default_value = "rlm")]
        mode: ModeArg,
        #[arg(long)]
        out: PathBuf,
    },
    EvalFrontier {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(execute(Cli::parse().command));
    // An abandoned HTTP attempt must not delay exit.
    runtime.shutdown_background();
    match result {
        Ok((value, ok)) => {
            println!("{value}");
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn execute(command: Cmd) -> Result<(Value, bool)> {
    match command {
        Cmd::Ingest {
            db,
            scope,
            format,
            paths,
        } => {
            let mut ingest = Ingest::new(&db, scope)?;
            for path in paths {
                ingest
                    .path(format, &path)
                    .map_err(|e| RlmError::Invalid(format!("{}: {e}", path.display())))?;
            }
            ingest.store.register_scope(&ingest.scope)?;
            Ok((ingest.report(), true))
        }
        Cmd::Rlm {
            common,
            scope,
            code: Some(code),
            ..
        } => {
            require_db(&common.db, Some(&scope))?;
            let assets = Assets::load(common.assets.as_deref())?;
            let (gateway, meter) = BrokerSubModelProvider::from_env()?.metered();
            let mut session = RlmSession::new(SessionConfig {
                db_path: common.db,
                scopes: vec![scope.clone()],
                write_scope: scope,
                session_id: session_id(),
                limits: Limits::default(),
                weights: assets.weights,
                provider: Arc::new(gateway),
                helpers_js: assets.helpers_js,
                archive: None,
            })?;
            let mut turn = session.eval(&code).await;
            drop(session);
            turn.sub_usage = meter.total().await;
            Ok((serde_json::to_value(&turn)?, turn.error.is_none()))
        }
        Cmd::Rlm {
            common,
            scope,
            mode,
            prompt,
            ..
        } => {
            require_db(&common.db, Some(&scope))?;
            let run = agent(common, scope, prompt.unwrap_or_default(), mode, None, None).await?;
            Ok((serde_json::to_value(&run)?, run.error.is_none()))
        }
        Cmd::EvalDolphin {
            common,
            task,
            mode,
            out,
        } => {
            let task: Task = serde_json::from_slice(&fs::read(task)?)?;
            // A persona may start with no history.
            require_db(&common.db, None)?;
            // Opened before the run, whose app calls cannot be undone; an earlier result stays
            // in place until there is a new one.
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&out)?;
            let prompt = format!("[{}] {}", task.narrative_time, task.message);
            let run = agent(common, task.persona, prompt, mode, Some(task.apps), None).await?;
            let json = serde_json::to_vec_pretty(&run)?;
            // Devices and pipes cannot be truncated.
            let written = file
                .metadata()
                .and_then(|m| if m.is_file() { file.set_len(0) } else { Ok(()) })
                .and_then(|()| file.write_all(&json));
            if let Err(e) = written {
                eprintln!("error: cannot write {}: {e}", out.display());
                return Ok((serde_json::to_value(&run)?, false));
            }
            Ok((summary(&run), run.error.is_none()))
        }
        Cmd::EvalFrontier {
            common,
            corpus,
            out,
        } => {
            let inputs = verified_inputs(&corpus)?;
            // A foreign database is refused before any schema is written into it.
            if common.db.is_file() {
                Store::inspect(&common.db)?;
            }
            let mut ingest = Ingest::new(&common.db, "frontier".into())?;
            // Older rows would be input the checksums never covered.
            if ingest.store.has_data(None)? {
                return Err(RlmError::Invalid(format!(
                    "{} is not empty",
                    common.db.display()
                )));
            }
            let dir = MemoryDir::create(&out)?;
            for (name, bytes) in inputs {
                let known =
                    name.ends_with(".jsonl") && ingest.transcript(&name, &name, &lossy(&bytes))?;
                if !known {
                    ingest.doc(&name, bytes)?;
                }
            }
            let report = ingest.report();
            let run = agent(
                common,
                "frontier".into(),
                FRONTIER_PROMPT.into(),
                ModeArg::Rlm,
                None,
                Some(dir.clone()),
            )
            .await?;
            let files = dir.files()?;
            let indexed = files
                .iter()
                .any(|(n, b)| n == "MEMORY.md" && !b.trim_ascii().is_empty());
            if !indexed {
                eprintln!("error: no MEMORY.md was written");
            }
            let mut digest = Sha256::new();
            for (name, bytes) in &files {
                digest.update(format!("{}  {name}\n", hex(bytes)));
            }
            let digest: String = digest
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let value = json!({"digest": digest, "files": files.len(), "ingest": report, "run": summary(&run)});
            Ok((value, indexed && run.error.is_none()))
        }
    }
}

/// A missing database or a mistyped scope would pass for an empty history.
fn require_db(db: &Path, scope: Option<&str>) -> Result<()> {
    if !db.is_file() {
        return Err(RlmError::Invalid(format!(
            "no database at {}",
            db.display()
        )));
    }
    let initialised = Store::inspect(db)?;
    if let Some(scope) = scope
        && !(initialised && Store::open(db)?.has_data(Some(scope))?)
    {
        return Err(RlmError::Invalid(format!(
            "unknown scope `{scope}`: {} holds nothing for it",
            db.display()
        )));
    }
    Ok(())
}

/// Only these fields reach the run; anything else in the task file is ignored.
#[derive(Deserialize)]
struct Task {
    persona: String,
    message: String,
    narrative_time: String,
    apps: AppServer,
}

async fn agent(
    c: Common,
    scope: String,
    prompt: String,
    mode: ModeArg,
    apps: Option<AppServer>,
    memory_dir: Option<MemoryDir>,
) -> Result<AgentRun> {
    run_agent(AgentConfig {
        db_path: c.db,
        scope,
        session_id: session_id(),
        prompt,
        mode: match mode {
            ModeArg::Rlm => Mode::Rlm,
            ModeArg::Direct => Mode::Direct,
        },
        model: c.model,
        gateway: BrokerSubModelProvider::from_env()?,
        assets: Assets::load(c.assets.as_deref())?,
        limits: Limits::default(),
        max_turns: DEFAULT_MAX_TURNS,
        apps,
        memory_dir,
    })
    .await
}

fn summary(run: &AgentRun) -> Value {
    json!({"stop": run.stop, "error": run.error, "root_usage": run.root_usage, "sub_usage": run.sub_usage})
}

fn session_id() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    format!(
        "cli-{}-{}",
        now.map_or(0, |d| d.as_millis()),
        std::process::id()
    )
}

fn stem(path: &Path) -> String {
    path.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// One bad byte or a BOM must not cost a whole transcript.
fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes)).into_owned()
}

/// Undoes the escaping `sha256sum` applies to a line that starts with `\`.
fn unescape(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut chars = name.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '\\' => match chars.next() {
                Some('n') => '\n',
                Some('r') => '\r',
                Some(other) => other,
                None => '\\',
            },
            c => c,
        });
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn verified_inputs(corpus: &Path) -> Result<Vec<(String, Vec<u8>)>> {
    let bad = |why: String| RlmError::Denied(format!("corpus: {why}"));
    let sums = fs::read_to_string(corpus.join("SHA256SUMS"))
        .map_err(|e| bad(format!("SHA256SUMS: {e}")))?;
    let mut listed = HashSet::new();
    for line in sums.lines().filter(|l| !l.trim().is_empty()) {
        let escaped = line.starts_with('\\');
        let (sum, name) = line
            .strip_prefix('\\')
            .unwrap_or(line)
            .split_once(char::is_whitespace)
            .ok_or_else(|| bad("malformed SHA256SUMS".into()))?;
        let name = name
            .trim_start()
            .trim_start_matches('*')
            .trim_start_matches("./");
        let name = if escaped {
            unescape(name)
        } else {
            name.to_owned()
        };
        if name.starts_with('/') || name.split('/').any(|p| p == "..") {
            return Err(bad(format!("{name} escapes the corpus")));
        }
        // Names are relative to the corpus or, for sums made inside it, to `inputs/`.
        let mut why = format!("{name} is missing");
        let found =
            [name.clone(), format!("inputs/{name}")]
                .into_iter()
                .find(|path| match fs::read(corpus.join(path)) {
                    Ok(bytes) if hex(&bytes).eq_ignore_ascii_case(sum) => true,
                    Ok(_) => {
                        why = format!("{path} does not match its checksum");
                        false
                    }
                    Err(_) => false,
                });
        listed.insert(found.ok_or_else(|| bad(why))?);
    }
    let inputs = read_tree(&corpus.join("inputs"))?;
    for (name, _) in &inputs {
        if !listed.contains(&format!("inputs/{name}")) {
            return Err(bad(format!("inputs/{name} is not in SHA256SUMS")));
        }
    }
    Ok(inputs)
}

#[derive(Deserialize)]
struct Dolphin {
    sessions: Vec<DolphinSession>,
}

#[derive(Deserialize)]
struct DolphinSession {
    id: String,
    narrative_date: String,
    messages: Vec<String>,
}

struct Ingest {
    store: Store,
    scope: String,
    entries: usize,
    /// Messages that were already stored.
    unchanged: usize,
    docs: usize,
    skipped: usize,
}

impl Ingest {
    fn new(db: &Path, scope: String) -> Result<Self> {
        Ok(Self {
            store: Store::open(db)?,
            scope,
            entries: 0,
            unchanged: 0,
            docs: 0,
            skipped: 0,
        })
    }

    fn report(&self) -> Value {
        json!({"entries": self.entries, "unchanged": self.unchanged, "docs": self.docs, "skipped": self.skipped})
    }

    fn path(&mut self, format: Format, path: &Path) -> Result<()> {
        // The full path: two files that merely share a name must not hide each other's messages.
        // A moved file is stored again.
        let source = path
            .canonicalize()
            .map_err(|e| RlmError::Invalid(format!("{}: {e}", path.display())))?
            .to_string_lossy()
            .into_owned();
        match format {
            Format::DolphinJson => self.dolphin(&source, &lossy(&fs::read(path)?))?,
            Format::Jsonl => {
                self.transcript(&source, &stem(path), &lossy(&fs::read(path)?))?;
            }
            Format::Dir => {
                let (files, irregular) = walk_tree(path)?;
                for path in irregular {
                    eprintln!("skipped {}: not a regular file", path.display());
                    self.skipped += 1;
                }
                for (name, bytes) in files {
                    self.doc(&name, bytes)?;
                }
            }
        }
        Ok(())
    }

    fn add(&mut self, source: &str, session: &str, batch: &[NewEntry]) -> Result<()> {
        let added = self
            .store
            .append_entries(&self.scope, source, session, batch)?;
        self.entries += added;
        self.unchanged += batch.len() - added;
        Ok(())
    }

    fn dolphin(&mut self, source: &str, text: &str) -> Result<()> {
        let file: Dolphin = serde_json::from_str(text)?;
        // A session listed twice in one file is one run of messages.
        let mut order = Vec::new();
        let mut batches: HashMap<String, Vec<NewEntry>> = HashMap::new();
        for s in file.sessions {
            let batch = batches.entry(s.id.clone()).or_insert_with(|| {
                order.push(s.id.clone());
                Vec::new()
            });
            batch.extend(
                s.messages
                    .into_iter()
                    .map(|m| new_entry(&s.id, &s.narrative_date, "unknown", "message", m)),
            );
        }
        for id in order {
            self.add(source, &id, &batches[&id])?;
        }
        Ok(())
    }

    /// Returns whether any line was a recognised transcript message.
    fn transcript(&mut self, source: &str, file: &str, text: &str) -> Result<bool> {
        let lines: Vec<Value> = match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(records)) => records,
            Ok(whole) => vec![whole],
            Err(_) => text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| serde_json::from_str(l).unwrap_or(Value::Null))
                .collect(),
        };
        let mut session = file.to_owned();
        // One batch per session, in order of first appearance.
        let mut batches: Vec<(String, Vec<NewEntry>)> = Vec::new();
        for line in &lines {
            let p = &line["payload"];
            if let Some(id) = line["sessionId"]
                .as_str()
                .or(line["session_id"].as_str())
                .or(p["id"].as_str().filter(|_| line["type"] == "session_meta"))
            {
                session = id.to_owned();
            }
            let messages = messages_of(line);
            if messages.is_empty() {
                self.skipped += 1;
                continue;
            }
            let at = batches
                .iter()
                .position(|(id, _)| *id == session)
                .unwrap_or_else(|| {
                    batches.push((session.clone(), Vec::new()));
                    batches.len() - 1
                });
            for (ts, role, kind, text) in messages {
                let mut entry = new_entry(&session, &ts, &role, kind, text);
                if entry.text.len() > INLINE_BYTES {
                    entry.blob = Some(self.store.put_blob(&self.scope, entry.text.as_bytes())?);
                    entry.text = excerpt(&entry.text);
                }
                batches[at].1.push(entry);
            }
        }
        let recognised = !batches.is_empty();
        for (session, batch) in batches {
            self.add(source, &session, &batch)?;
        }
        Ok(recognised)
    }

    fn doc(&mut self, name: &str, bytes: Vec<u8>) -> Result<()> {
        let hidden = name.split('/').any(|p| p.starts_with('.'));
        let Some(text) = String::from_utf8(bytes).ok().filter(|_| !hidden) else {
            eprintln!("skipped {name}: hidden or not UTF-8");
            self.skipped += 1;
            return Ok(());
        };
        let title = text
            .lines()
            .find_map(|l| l.strip_prefix("# "))
            .unwrap_or(name)
            .to_owned();
        let added = self.store.add_doc(
            &self.scope,
            &NewDoc {
                path: name.into(),
                title,
                ts: String::new(),
                text,
            },
        )?;
        if added {
            self.docs += 1;
        } else {
            self.unchanged += 1;
        }
        Ok(())
    }
}

/// `seq` is assigned by [`Store::append_entries`].
fn new_entry(session: &str, ts: &str, role: &str, kind: &str, text: String) -> NewEntry {
    NewEntry {
        session_id: session.into(),
        seq: 0,
        ts: ts.into(),
        role: role.into(),
        kind: kind.into(),
        text,
        blob: None,
    }
}

/// Scrubbed before cutting: half a secret would no longer be recognised later.
fn excerpt(text: &str) -> String {
    let text = scrub(text);
    let head: String = text.chars().take(EXCERPT_CHARS).collect();
    let skip = text.chars().count().saturating_sub(EXCERPT_CHARS);
    let tail: String = text.chars().skip(skip).collect();
    format!("{head}\n…[full text in blob]…\n{tail}")
}

/// `(ts, role, kind, text)` of one Claude Code, Codex, ATIF or plain `{role, content}` record.
fn messages_of(line: &Value) -> Vec<(String, String, &'static str, String)> {
    let string = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let ts = string(line.get("timestamp").unwrap_or(&line["ts"]));
    if let Some(steps) = line["steps"].as_array() {
        let mut out = Vec::new();
        for step in steps {
            let ts = string(&step["timestamp"]);
            let mut text = flatten(&step["message"]);
            let calls = step["tool_calls"].as_array().filter(|c| !c.is_empty());
            for call in calls.into_iter().flatten() {
                text.push_str(&format!(
                    "\n[tool_use {}] {}",
                    string(&call["function_name"]),
                    call["arguments"]
                ));
            }
            out.push((
                ts.clone(),
                string(&step["source"]),
                if calls.is_some() {
                    "tool_use"
                } else {
                    "message"
                },
                text,
            ));
            for result in step["observation"]["results"]
                .as_array()
                .into_iter()
                .flatten()
            {
                out.push((
                    ts.clone(),
                    "tool".into(),
                    "tool_result",
                    flatten(&result["content"]),
                ));
            }
        }
        return out;
    }
    let p = &line["payload"];
    if line["type"] == "response_item" {
        return match p["type"].as_str().unwrap_or_default() {
            "message" => vec![(ts, string(&p["role"]), "message", flatten(&p["content"]))],
            "function_call" | "custom_tool_call" => {
                let args = p.get("arguments").unwrap_or(&p["input"]);
                vec![(
                    ts,
                    "assistant".into(),
                    "tool_use",
                    format!("[tool_use {}] {}", string(&p["name"]), flatten(args)),
                )]
            }
            "local_shell_call" => vec![(
                ts,
                "assistant".into(),
                "tool_use",
                format!("[tool_use local_shell] {}", p["action"]),
            )],
            "function_call_output" | "custom_tool_call_output" | "local_shell_call_output" => {
                vec![(ts, "tool".into(), "tool_result", flatten(&p["output"]))]
            }
            _ => Vec::new(),
        };
    }
    let message = line
        .get("message")
        .filter(|m| m.is_object())
        .unwrap_or(line);
    let (Some(role), Some(content)) = (message["role"].as_str(), message.get("content")) else {
        return Vec::new();
    };
    let has = |kind: &str| {
        content
            .as_array()
            .is_some_and(|b| b.iter().any(|b| b["type"] == kind))
    };
    let kind = if has("tool_result") {
        "tool_result"
    } else if has("tool_use") {
        "tool_use"
    } else {
        "message"
    };
    vec![(ts, role.to_owned(), kind, flatten(content))]
}

fn is_binary(block: &Value) -> bool {
    matches!(
        block["type"].as_str(),
        Some("image" | "input_image" | "image_url")
    ) || block["source"]["type"] == "base64"
}

fn flatten(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks.iter().map(flatten).collect::<Vec<_>>().join("\n"),
        block if block["type"] == "tool_use" => format!(
            "[tool_use {}] {}",
            block["name"].as_str().unwrap_or_default(),
            block["input"]
        ),
        block if block["type"] == "tool_result" => {
            format!("[tool_result] {}", flatten(&block["content"]))
        }
        // Encoded bytes are useless to search and would bury the text around them.
        block if is_binary(block) => {
            let kind = block["type"].as_str().unwrap_or_default();
            let media = block["source"]["media_type"]
                .as_str()
                .or(block["mimeType"].as_str());
            match media {
                Some(media) => format!("[{kind} {media}]"),
                None => format!("[{kind}]"),
            }
        }
        block => block["text"]
            .as_str()
            .or(block["thinking"].as_str())
            .map_or_else(|| block.to_string(), str::to_owned),
    }
}
