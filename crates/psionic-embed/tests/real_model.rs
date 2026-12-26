//! Runs the real model where ONNX Runtime and the model files are already installed; never downloads.
//! A separate binary because a loaded runtime stays loaded for the whole process.
#![cfg(feature = "onnx-local")]

use psionic_core::hooks::TextEmbedder;
use psionic_embed::EMBEDDING_DIM;
use psionic_embed::onnx::{OnnxConfig, OnnxEmbedder};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn ranks_by_meaning() -> anyhow::Result<()> {
    let config = OnnxConfig {
        offline: true,
        ..OnnxConfig::from_env()?
    };
    if !config.model_dir.join("model_optimized.onnx").is_file() {
        eprintln!("skipped: no model in {}", config.model_dir.display());
        return Ok(());
    }
    let runtime_configured = config.dylib.is_some();
    let embedder = match OnnxEmbedder::new(config) {
        Ok(embedder) => embedder,
        Err(error) if !runtime_configured => {
            eprintln!("skipped: {error}");
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    let query = embedder.embed_query("paying for hosting bills")?;
    assert_eq!(query.len(), EMBEDDING_DIM);
    assert!((dot(&query, &query) - 1.0).abs() < 1e-4);
    let docs = embedder.embed_documents(&[
        "Quarterly billing invoice for cloud servers".to_owned(),
        "How to bake sourdough bread with starter".to_owned(),
        "Monthly Stripe payment receipt and charges".to_owned(),
    ])?;
    let scores: Vec<f32> = docs.iter().map(|d| dot(&query, d)).collect();
    assert!(scores[0] > scores[1] + 0.15, "{scores:?}");
    assert!(scores[2] > scores[1] + 0.15, "{scores:?}");
    Ok(())
}
