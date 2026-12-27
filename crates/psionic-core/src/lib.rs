//! Unified SQLite WAL memory spine.

pub mod compaction;
pub mod decisions;
pub mod demos;
pub mod entities;
pub mod entry_vectors;
pub mod env;
pub mod error;
pub mod facts_gate;
mod fs_util;
pub mod hooks;
pub mod ingest;
pub mod kb;
pub mod llm;
pub mod media;
pub mod modality;
pub mod retrieval;
pub mod rx;
pub mod schema;
pub mod search;
pub mod session_compactor;
mod sql_wall;
pub mod store;
pub mod strategies;
pub mod transcript_chain;
pub mod transcript_pages;
pub mod transcript_search;
pub mod transcript_text;

pub(crate) mod legacy {
    use std::env::VarError;
    use std::path::{Path, PathBuf};

    pub const BRIEF_TOKEN_HEADER: &str = "x-psionic-brief-token";
    pub const LEGACY_DRIVE_BACKEND: &str = "__disabled_legacy_drive__";
    pub const EXTRA_AGENT_BINS: &[&str] = &[];
    pub const LEGACY_CLI_LLM_BIN: Option<&str> = None;
    pub const EXTRA_FRAME_TAG: &str = "";
    pub const OPENROUTER_BLOCKED_MSG: &str =
        "openrouter blocked (set PSIONIC_ALLOW_OPENROUTER=true to enable)";
    pub const OPENROUTER_DISABLED_MSG: &str = "openrouter disabled by PSIONIC_ALLOW_OPENROUTER=false";
    pub const BUDGET_UNSET_MSG: &str =
        "openrouter blocked (PSIONIC_DAILY_BUDGET_USD unset; default cap is $0.00)";
    pub const MEDIA_VAULT_HINT: &str = "Set PSIONIC_MEDIA_VAULT_URL to connect a Media Vault";

    pub fn budget_zero_msg(c: f64) -> String {
        format!("openrouter blocked (PSIONIC_DAILY_BUDGET_USD=${c:.4} <= $0.00)")
    }

    pub fn env_fallback(_name: &str) -> Result<String, VarError> {
        Err(VarError::NotPresent)
    }

    pub fn warn_avm_deprecated(_used: &str) {}

    pub fn legacy_gateway_url_env() -> Result<String, VarError> {
        Err(VarError::NotPresent)
    }

    pub fn legacy_gateway_token_env() -> Result<String, VarError> {
        Err(VarError::NotPresent)
    }

    pub fn legacy_gateway_token_path(_home: &Path) -> Option<PathBuf> {
        None
    }

    pub fn default_session_dirs(home: &Path) -> Vec<PathBuf> {
        vec![home.join(".psionic/sessions")]
    }

    pub fn is_legacy_runtime(_name: &str) -> bool {
        false
    }

    pub fn detect_legacy_scheme(_u: &str) -> Option<&'static str> {
        None
    }

    pub fn resolve_legacy_drive_path(_u: &str) -> Option<PathBuf> {
        None
    }

    pub fn resolve_legacy_media_vault_env() -> Result<String, VarError> {
        Err(VarError::NotPresent)
    }
}
