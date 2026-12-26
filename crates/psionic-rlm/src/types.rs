//! Types shared by every module.
use std::{sync::Arc, time::Duration};

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, thiserror::Error)]
pub enum RlmError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("denied: {0}")]
    Denied(String),
    #[error("deadline: {0}")]
    Deadline(String),
    #[error("javascript: {0}")]
    Js(String),
    #[error("out of memory: {0}")]
    OutOfMemory(String),
    #[error("infer: {0}")]
    Infer(String),
    /// The gateway answered and billed the call, but the reply was unusable.
    #[error("infer: {message}")]
    InferBilled { message: String, usage: Usage },
    #[error("budget: {0}")]
    Budget(String),
    #[error("invalid: {0}")]
    Invalid(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, RlmError>;

/// Every hard limit the sandbox enforces.
#[derive(Debug, Clone)]
pub struct Limits {
    /// QuickJS heap cap.
    pub heap_bytes: usize,
    /// JS execution time of one turn, excluding time suspended on `infer.run`.
    pub turn_timeout: Duration,
    /// Wall clock of one turn, including sub-model calls.
    pub total_timeout: Duration,
    pub sql_deadline: Duration,
    pub row_cap: usize,
    /// Characters kept per SQL cell.
    pub cell_chars: usize,
    /// Characters of turn output returned to the root model.
    pub output_chars: usize,
    /// `infer.run` calls allowed over the whole session.
    pub max_subcalls: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            heap_bytes: 64 * 1024 * 1024,
            turn_timeout: Duration::from_secs(15),
            total_timeout: Duration::from_secs(60),
            sql_deadline: Duration::from_secs(2),
            row_cap: 200,
            cell_chars: 8_000,
            output_chars: 16_000,
            max_subcalls: 16,
        }
    }
}

/// Rows as JSON objects keyed by column name, already scrubbed and capped.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Map<String, Value>>,
    pub truncated: bool,
    #[serde(rename = "elapsedMs", default)]
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_input_tokens: u64,
    #[serde(default)]
    pub cache_creation_input_tokens: u64,
}

impl Usage {
    /// Every prompt token the model read, cached or not.
    pub fn context_tokens(&self) -> u64 {
        self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens
    }

    pub fn add(&mut self, other: &Usage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_input_tokens += other.cache_read_input_tokens;
        self.cache_creation_input_tokens += other.cache_creation_input_tokens;
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SubModelRequest {
    pub prompt: String,
    pub system: Option<String>,
    /// `None` uses the provider default.
    pub model: Option<String>,
    pub max_tokens: Option<u32>,
    /// JSON Schema. When set (or `json` is true) the reply must parse as JSON.
    pub schema: Option<Value>,
    pub json: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SubModelReply {
    pub text: String,
    /// Parsed reply when JSON was requested.
    pub json: Option<Value>,
    pub usage: Usage,
}

/// A sub-model backend. Calls from one `Promise.all` run concurrently.
pub trait SubModelProvider: Send + Sync {
    fn run(&self, request: SubModelRequest) -> BoxFuture<'static, Result<SubModelReply>>;
}

pub type SharedProvider = Arc<dyn SubModelProvider>;

/// What one JS turn produced.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TurnOutput {
    /// `console.log` lines, then the returned value, capped at `Limits::output_chars`.
    pub output: String,
    /// Set when the turn threw, timed out or ran out of memory. The session stays usable.
    pub error: Option<String>,
    pub elapsed_ms: u64,
    pub subcalls: usize,
    pub sub_usage: Usage,
}
