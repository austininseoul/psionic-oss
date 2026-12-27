//! Seams that let optional crates extend the core without the core depending on them.

use crate::store::UnifiedMemoryStore;
use anyhow::Result;
use serde_json::Value;
use std::path::Path;
use std::time::Duration;

/// Ranked lookup over `visual_items`, implemented by optional media adapters.
pub trait MediaRecall: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn search_media(
        &self,
        store: &UnifiedMemoryStore,
        query: &str,
        profile_id: Option<&str>,
        modality: Option<&str>,
        include_inactive: bool,
        top_k: usize,
        timeout_ms: u64,
    ) -> Value;
}

/// Whiteboard rendering and topology analysis used by the demo builders, implemented by optional media adapters.
pub trait DemoArtifacts {
    fn render_whiteboard(&self, store: &UnifiedMemoryStore, out: &Path, title: &str) -> Result<()>;
    fn conflict_walls(&self, store: &UnifiedMemoryStore) -> usize;
}

/// Why [`TextEmbedder::embed_timeout`] gave up although the embedder itself may be fine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedUnavailable {
    /// Too many timed calls are already waiting.
    Busy,
    TimedOut,
}

impl std::fmt::Display for EmbedUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Busy => "embedder is busy",
            Self::TimedOut => "embedding timed out",
        })
    }
}

impl std::error::Error for EmbedUnavailable {}

/// Text embeddings, implemented by `psionic-embed`. Vectors are L2-normalized.
pub trait TextEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    /// Length of every vector.
    fn dim(&self) -> usize;
    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>>;
    /// Embed one query or document, blocking for at most `timeout`.
    ///
    /// Fails with [`EmbedUnavailable`] when it gives up; work nobody waits for anymore must not pile up.
    fn embed_timeout(&self, text: &str, is_query: bool, timeout: Duration) -> Result<Vec<f32>>;
}
