use serde::{Deserialize, Serialize};

/// The isolation boundary. Every read takes one.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Scope {
    pub user: String,
    pub profile: String,
}

impl Scope {
    pub fn new(user: impl Into<String>, profile: impl Into<String>) -> Self {
        Self {
            user: user.into(),
            profile: profile.into(),
        }
    }
}

/// One session turn. `ts` is unix seconds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub id: i64,
    pub project: String,
    pub session_id: String,
    pub seq: i64,
    pub ts: i64,
    pub role: String,
    pub text: String,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("embedding asset: {0}")]
    Asset(&'static str),
    #[error("strategy sql rejected: {0}")]
    Sql(String),
    #[error("invalid input: {0}")]
    Invalid(&'static str),
    #[error("unknown strategy")]
    UnknownStrategy,
    #[error("strategy is retired")]
    Retired,
}

pub type Result<T> = std::result::Result<T, Error>;
