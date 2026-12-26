//! Optional in-process embeddings.
//!
//! [`quant`] is always available. Feature `onnx-local` adds a BGE-small-en-v1.5 embedder on ONNX Runtime.

pub mod quant;

#[cfg(feature = "onnx-local")]
mod model_files;
#[cfg(feature = "onnx-local")]
pub mod onnx;
#[cfg(any(feature = "onnx-local", test))]
mod pooling;
#[cfg(any(feature = "onnx-local", test))]
mod text;
#[cfg(any(feature = "onnx-local", test))]
mod worker;

use psionic_core::hooks::TextEmbedder;
use std::sync::Arc;

/// Model tag stored beside every vector.
pub const MODEL_ID: &str = "bge-small-en-v1.5";
pub const EMBEDDING_DIM: usize = 384;

/// The embedder this build provides: `None` without feature `onnx-local` or when `PSIONIC_NO_EMBEDDINGS` is set.
///
/// Fails when ONNX Runtime cannot be loaded. The model itself is downloaded and loaded on first use.
#[cfg(feature = "onnx-local")]
pub fn default_embedder() -> anyhow::Result<Option<Arc<dyn TextEmbedder>>> {
    if onnx::env_truthy("NO_EMBEDDINGS") {
        return Ok(None);
    }
    let embedder = onnx::OnnxEmbedder::new(onnx::OnnxConfig::from_env()?)?;
    Ok(Some(Arc::new(embedder)))
}

/// The embedder this build provides: always `None` without feature `onnx-local`.
#[cfg(not(feature = "onnx-local"))]
pub fn default_embedder() -> anyhow::Result<Option<Arc<dyn TextEmbedder>>> {
    Ok(None)
}

#[cfg(all(test, not(feature = "onnx-local")))]
mod tests {
    #[test]
    fn no_embedder_without_the_feature() -> anyhow::Result<()> {
        assert!(super::default_embedder()?.is_none());
        Ok(())
    }
}
