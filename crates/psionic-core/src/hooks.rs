//! Seams that let optional crates extend the core without the core depending on them.

use crate::store::UnifiedMemoryStore;
use anyhow::Result;
use serde_json::Value;
use std::path::Path;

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

/// Text embeddings, implemented by `psionic-embed`. Vectors are L2-normalized.
pub trait TextEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>>;
}
