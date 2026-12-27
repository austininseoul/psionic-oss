//! BGE-small-en-v1.5 on ONNX Runtime: 384 dimensions, CLS pooling, L2 norm.

use crate::pooling::cls_pool;
use crate::text::clip_to_window;
use crate::worker::{Engine, Worker};
use crate::{EMBEDDING_DIM, MODEL_ID, model_files};
use anyhow::{Context, Result, anyhow, bail, ensure};
use ort::environment::{Environment, EnvironmentBuilder};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use psionic_core::hooks::TextEmbedder;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokenizers::{AddedToken, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};

/// Texts per model run. Queries from other threads get a turn between runs.
const EMBED_BATCH: usize = 16;
const DEFAULT_IDLE_MS: u64 = 2 * 60_000;
const DEFAULT_INPUT_CHARS: usize = 8192;
const QUERY_CACHE_MAX: usize = 512;
const INTRA_OP_THREAD_CAP: usize = 4;
const MAX_TOKENS: usize = 512;

pub(crate) fn env_truthy(name: &str) -> bool {
    env_text(name)
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

fn env_text(name: &str) -> Option<String> {
    non_blank(psionic_core::env::var(name).ok())
}

fn non_blank(value: Option<String>) -> Option<String> {
    value.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn env_number<T: std::str::FromStr>(name: &str, default: T) -> Result<T> {
    match env_text(name) {
        None => Ok(default),
        Some(raw) => raw
            .parse()
            .map_err(|_| anyhow!("PSIONIC_{name} must be a whole number, got {raw:?}")),
    }
}

#[derive(Debug, Clone)]
pub struct OnnxConfig {
    /// Holds the ONNX model and tokenizer files; missing ones are downloaded here.
    pub model_dir: PathBuf,
    /// Unload the model after this long without work.
    pub idle: Duration,
    /// Instruction prepended to queries only.
    pub query_prefix: String,
    /// Longest input in UTF-16 units; 0 means no limit.
    pub max_input_chars: usize,
    /// Never download.
    pub offline: bool,
    /// Hugging Face base URL.
    pub endpoint: String,
    /// Exact ONNX Runtime library to load; unused on macOS, where it is linked in.
    pub dylib: Option<PathBuf>,
}

impl OnnxConfig {
    /// `PSIONIC_EMBED_{MODEL_DIR,IDLE_MS,QUERY_PREFIX,MAX_INPUT_CHARS,OFFLINE}`, `PSIONIC_CACHE_DIR`,
    /// `PSIONIC_ORT_DYLIB_PATH`, `PSIONIC_ORT_DYLIB`, plus `HF_ENDPOINT` and `ORT_DYLIB_PATH`.
    pub fn from_env() -> Result<Self> {
        let model_dir = match env_text("EMBED_MODEL_DIR") {
            Some(dir) => PathBuf::from(dir),
            None => match env_text("CACHE_DIR") {
                Some(cache) => PathBuf::from(cache).join(MODEL_ID),
                None => dirs::cache_dir()
                    .context("no cache directory for the embedding model; set PSIONIC_EMBED_MODEL_DIR or PSIONIC_CACHE_DIR")?
                    .join("psionic")
                    .join(MODEL_ID),
            },
        };
        Ok(Self {
            model_dir,
            idle: Duration::from_millis(env_number("EMBED_IDLE_MS", DEFAULT_IDLE_MS)?.max(100)),
            // Not trimmed: the space after an instruction matters.
            query_prefix: psionic_core::env::var("EMBED_QUERY_PREFIX").unwrap_or_default(),
            max_input_chars: env_number("EMBED_MAX_INPUT_CHARS", DEFAULT_INPUT_CHARS)?,
            offline: env_truthy("EMBED_OFFLINE"),
            endpoint: non_blank(std::env::var("HF_ENDPOINT").ok())
                .unwrap_or_else(|| "https://huggingface.co".to_owned()),
            dylib: env_text("ORT_DYLIB_PATH")
                .or_else(|| env_text("ORT_DYLIB"))
                .or_else(|| non_blank(std::env::var("ORT_DYLIB_PATH").ok()))
                .map(PathBuf::from),
        })
    }
}

/// Runs the model on one worker thread that unloads it when idle. Calls block until the vectors are ready.
pub struct OnnxEmbedder {
    query_prefix: String,
    max_input_chars: usize,
    queries: Mutex<QueryCache>,
    worker: Worker,
}

impl OnnxEmbedder {
    /// Load ONNX Runtime now, so a missing library is reported here; the model loads on first use.
    pub fn new(config: OnnxConfig) -> Result<Self> {
        let environment = ort_environment(config.dylib.as_deref())?;
        let OnnxConfig {
            model_dir,
            idle,
            query_prefix,
            max_input_chars,
            offline,
            endpoint,
            dylib: _,
        } = config;
        let worker = Worker::new(idle, move || {
            let engine = BgeEngine::load(&environment, &model_dir, &endpoint, offline)?;
            Ok(Box::new(engine))
        });
        Ok(Self {
            query_prefix,
            max_input_chars,
            queries: Mutex::default(),
            worker,
        })
    }

    /// The cached vector of `query`, or the one `run` computes.
    fn query_vector(
        &self,
        query: &str,
        run: impl FnOnce(Vec<String>) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        ensure!(!query.is_empty(), "cannot embed an empty query");
        let text = clip_to_window(
            &format!("{}{query}", self.query_prefix),
            self.max_input_chars,
        );
        let cached = self
            .queries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .vectors
            .get(&text)
            .cloned();
        if let Some(vector) = cached {
            return Ok(vector);
        }
        let vector = only_vector(run(vec![text.clone()])?)?;
        self.queries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .put(text, vector.clone());
        Ok(vector)
    }
}

fn only_vector(mut vectors: Vec<Vec<f32>>) -> Result<Vec<f32>> {
    vectors.pop().context("embedding model returned no vector")
}

impl TextEmbedder for OnnxEmbedder {
    fn model_id(&self) -> &str {
        MODEL_ID
    }

    fn dim(&self) -> usize {
        EMBEDDING_DIM
    }

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(EMBED_BATCH) {
            let clipped = batch
                .iter()
                .map(|t| clip_to_window(t, self.max_input_chars))
                .collect();
            vectors.extend(self.worker.embed(clipped)?);
        }
        Ok(vectors)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.query_vector(query, |texts| self.worker.embed(texts))
    }

    fn embed_timeout(&self, text: &str, is_query: bool, timeout: Duration) -> Result<Vec<f32>> {
        let run = |texts| self.worker.embed_timeout(texts, timeout);
        if is_query {
            return self.query_vector(text, run);
        }
        only_vector(run(vec![clip_to_window(text, self.max_input_chars)])?)
    }
}

/// Recent query vectors, oldest evicted first.
#[derive(Default)]
struct QueryCache {
    vectors: HashMap<String, Vec<f32>>,
    order: VecDeque<String>,
}

impl QueryCache {
    fn put(&mut self, query: String, vector: Vec<f32>) {
        if self.vectors.insert(query.clone(), vector).is_some() {
            return;
        }
        self.order.push_back(query);
        if self.order.len() > QUERY_CACHE_MAX
            && let Some(oldest) = self.order.pop_front()
        {
            self.vectors.remove(&oldest);
        }
    }
}

/// The process-wide ONNX Runtime environment. Only success is remembered, so a failed load can be retried.
fn ort_environment(dylib: Option<&Path>) -> Result<Environment> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut slot = ENVIRONMENT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort_builder(dylib)?
        .with_name("psionic-embed")
        .build()
        .map_err(|e| anyhow!("start ONNX Runtime: {e}"))?;
    Ok(slot.insert(environment).clone())
}

#[cfg(target_os = "macos")]
fn ort_builder(_dylib: Option<&Path>) -> Result<EnvironmentBuilder> {
    Ok(ort::init())
}

#[cfg(not(target_os = "macos"))]
fn ort_candidate_paths(
    dylib: Option<&Path>,
    exe_dir: Option<&Path>,
    windows: bool,
) -> Vec<PathBuf> {
    if let Some(path) = dylib {
        return vec![path.to_path_buf()];
    }
    let names: &[&str] = if windows {
        &["onnxruntime.dll"]
    } else {
        &["libonnxruntime.so.1", "libonnxruntime.so"]
    };
    exe_dir
        .into_iter()
        .flat_map(|dir| names.iter().map(move |name| dir.join(name)))
        .filter(|path| path.is_file())
        .chain(names.iter().map(PathBuf::from))
        .collect()
}

/// Try the configured library alone, else one beside the executable, else the system loader's search path.
/// `ort::init` would panic without a library; `init_from` returns the error.
#[cfg(not(target_os = "macos"))]
fn ort_builder(dylib: Option<&Path>) -> Result<EnvironmentBuilder> {
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_deref().and_then(Path::parent);
    let candidates = ort_candidate_paths(dylib, exe_dir, cfg!(target_os = "windows"));
    let mut errors = Vec::new();
    for path in &candidates {
        match ort::init_from(path) {
            Ok(builder) => return Ok(builder),
            Err(error) => errors.push(error.to_string()),
        }
    }
    let lib_hint = if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    };
    bail!(
        "ONNX Runtime 1.{} or newer is not available: {}. Install {lib_hint} or set PSIONIC_ORT_DYLIB_PATH / PSIONIC_ORT_DYLIB",
        ort::MINOR_VERSION,
        errors.join("; ")
    )
}

struct BgeEngine {
    tokenizer: Tokenizer,
    session: Session,
}

impl BgeEngine {
    fn load(
        environment: &Environment,
        model_dir: &Path,
        endpoint: &str,
        offline: bool,
    ) -> Result<Self> {
        model_files::ensure_present(model_dir, endpoint, offline)?;
        let tokenizer = load_tokenizer(model_dir)?;
        let model = model_dir.join(model_files::MODEL_FILE);
        let session = match create_session(environment, &model) {
            Err(error)
                if !offline
                    && error
                        .to_string()
                        .to_ascii_lowercase()
                        .contains("protobuf parsing failed") =>
            {
                // The file on disk is corrupt: set it aside and download it again.
                let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
                let aside = model.with_extension(format!("onnx.corrupt-{stamp}"));
                std::fs::rename(&model, &aside)
                    .with_context(|| format!("set aside corrupt model ({error})"))?;
                model_files::ensure_present(model_dir, endpoint, offline)?;
                create_session(environment, &model)?
            }
            other => other?,
        };
        Ok(Self { tokenizer, session })
    }
}

impl Engine for BgeEngine {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let inputs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        // The tokenizer pads every row to the longest one and truncates to the model's limit.
        let batch = encodings.len();
        let tokens = encodings.first().map_or(0, |e| e.get_ids().len());
        let tensor = |row: fn(&tokenizers::Encoding) -> &[u32]| {
            let values: Vec<i64> = encodings
                .iter()
                .flat_map(|e| row(e).iter().copied().map(i64::from))
                .collect();
            Tensor::from_array(([batch, tokens], values))
                .map_err(|e| anyhow!("build model input: {e}"))
        };
        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => tensor(|e| e.get_ids())?,
                "attention_mask" => tensor(|e| e.get_attention_mask())?,
                "token_type_ids" => tensor(|e| e.get_type_ids())?,
            ])
            .map_err(|e| anyhow!("run embedding model: {e}"))?;
        let (shape, hidden) = outputs
            .get("last_hidden_state")
            .context("model output has no last_hidden_state")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("read last_hidden_state: {e}"))?;
        let dims = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<Vec<_>, _>>()?;
        let shape = <[usize; 3]>::try_from(dims)
            .map_err(|dims| anyhow!("unexpected model output shape {dims:?}"))?;
        cls_pool(hidden, shape, batch, EMBEDDING_DIM)
    }
}

fn create_session(environment: &Environment, model: &Path) -> Result<Session> {
    let threads = std::thread::available_parallelism()
        .map_or(2, std::num::NonZeroUsize::get)
        .min(INTRA_OP_THREAD_CAP);
    let options = |e: &dyn std::fmt::Display| anyhow!("configure ONNX session: {e}");
    Session::builder(environment)
        .map_err(|e| options(&e))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| options(&e))?
        .with_intra_threads(threads)
        .map_err(|e| options(&e))?
        .with_inter_threads(1)
        .map_err(|e| options(&e))?
        .with_intra_op_spinning(false)
        .map_err(|e| options(&e))?
        .with_inter_op_spinning(false)
        .map_err(|e| options(&e))?
        .commit_from_file(model)
        .map_err(|e| anyhow!("load model {}: {e}", model.display()))
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

fn load_tokenizer(model_dir: &Path) -> Result<Tokenizer> {
    let config = read_json(&model_dir.join("config.json"))?;
    let tokenizer_config = read_json(&model_dir.join("tokenizer_config.json"))?;
    let special_tokens = read_json(&model_dir.join("special_tokens_map.json"))?;

    let path = model_dir.join("tokenizer.json");
    let mut tokenizer =
        Tokenizer::from_file(&path).map_err(|e| anyhow!("load {}: {e}", path.display()))?;
    let model_max = tokenizer_config["model_max_length"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(MAX_TOKENS);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: model_max.min(MAX_TOKENS),
            ..Default::default()
        }))
        .map_err(|e| anyhow!("tokenizer truncation: {e}"))?;
    // Padding is masked out, so padding to the longest row gives the same CLS vectors as padding to 512.
    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        pad_id: config["pad_token_id"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0),
        pad_token: tokenizer_config["pad_token"]
            .as_str()
            .unwrap_or("[PAD]")
            .to_owned(),
        ..Default::default()
    }));

    let special: Vec<AddedToken> = special_tokens
        .as_object()
        .into_iter()
        .flat_map(|map| map.values())
        .filter_map(added_token)
        .collect();
    tokenizer.add_special_tokens(&special);
    Ok(tokenizer)
}

/// A `special_tokens_map.json` value: a plain string or an object with matching flags.
fn added_token(value: &serde_json::Value) -> Option<AddedToken> {
    let content = value.as_str().or_else(|| value["content"].as_str())?;
    let mut token = AddedToken::from(content.to_owned(), true);
    let flag = |name: &str| value.get(name).and_then(serde_json::Value::as_bool);
    if let Some(on) = flag("single_word") {
        token = token.single_word(on);
    }
    if let Some(on) = flag("lstrip") {
        token = token.lstrip(on);
    }
    if let Some(on) = flag("rstrip") {
        token = token.rstrip(on);
    }
    if let Some(on) = flag("normalized") {
        token = token.normalized(on);
    }
    Some(token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use psionic_core::env::overrides;

    #[test]
    fn config_reads_the_environment() -> Result<()> {
        let _guards = [
            overrides::set("EMBED_MODEL_DIR", Some("/models/bge")),
            overrides::set("EMBED_IDLE_MS", Some("5000")),
            overrides::set("EMBED_QUERY_PREFIX", Some("query: ")),
            overrides::set("EMBED_MAX_INPUT_CHARS", None),
            overrides::set("EMBED_OFFLINE", Some("true")),
            overrides::set("ORT_DYLIB_PATH", Some("/lib/ort.so")),
        ];
        let config = OnnxConfig::from_env()?;
        assert_eq!(config.model_dir, Path::new("/models/bge"));
        assert_eq!(config.idle, Duration::from_secs(5));
        assert_eq!(config.query_prefix, "query: ");
        assert_eq!(config.max_input_chars, DEFAULT_INPUT_CHARS);
        assert!(config.offline);
        assert_eq!(config.dylib.as_deref(), Some(Path::new("/lib/ort.so")));

        let _bad = overrides::set("EMBED_IDLE_MS", Some("soon"));
        assert!(OnnxConfig::from_env().is_err());
        Ok(())
    }

    #[test]
    fn embeddings_can_be_disabled() -> Result<()> {
        let _guard = overrides::set("NO_EMBEDDINGS", Some("1"));
        assert!(crate::default_embedder()?.is_none());
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn missing_or_invalid_runtime_is_a_clear_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let missing = dir.path().join("libonnxruntime.so");
        // Twice: a failed load must not poison or block the next one.
        for _ in 0..2 {
            let Err(error) = ort_builder(Some(&missing)) else {
                panic!("a missing library must fail");
            };
            let message = error.to_string();
            assert!(
                message.contains(&missing.display().to_string()),
                "{message}"
            );
            assert!(message.contains("PSIONIC_ORT_DYLIB_PATH"), "{message}");
        }
        std::fs::write(&missing, "not a library")?;
        assert!(ort_builder(Some(&missing)).is_err());
        Ok(())
    }

    #[test]
    fn query_cache_evicts_the_oldest() {
        let mut cache = QueryCache::default();
        for i in 0..=QUERY_CACHE_MAX {
            cache.put(i.to_string(), vec![i as f32]);
            cache.put(i.to_string(), vec![i as f32]);
        }
        assert_eq!(cache.vectors.len(), QUERY_CACHE_MAX);
        assert_eq!(cache.order.len(), QUERY_CACHE_MAX);
        assert!(!cache.vectors.contains_key("0"));
        assert!(cache.vectors.contains_key(&QUERY_CACHE_MAX.to_string()));
    }

    #[test]
    fn special_tokens_accept_both_forms() {
        let plain = added_token(&serde_json::json!("[CLS]"));
        assert_eq!(plain.map(|t| t.content).as_deref(), Some("[CLS]"));
        let object = serde_json::json!({"content": "[MASK]", "lstrip": true});
        assert!(added_token(&object).is_some_and(|t| t.content == "[MASK]" && t.lstrip));
        assert!(added_token(&serde_json::json!(3)).is_none());
    }

    #[test]
    fn config_honors_cache_dir_and_ort_dylib_alias() -> Result<()> {
        let _guards = [
            overrides::set("EMBED_MODEL_DIR", None),
            overrides::set("CACHE_DIR", Some("/var/cache/custom-psionic")),
            overrides::set("ORT_DYLIB_PATH", None),
            overrides::set("ORT_DYLIB", Some("/opt/ort/libonnxruntime.so")),
        ];
        let config = OnnxConfig::from_env()?;
        assert_eq!(
            config.model_dir,
            Path::new("/var/cache/custom-psionic").join(MODEL_ID)
        );
        assert_eq!(
            config.dylib.as_deref(),
            Some(Path::new("/opt/ort/libonnxruntime.so"))
        );
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn ort_candidates_include_windows_dll_and_linux_so() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dll = dir.path().join("onnxruntime.dll");
        std::fs::write(&dll, b"stub")?;
        let win = ort_candidate_paths(None, Some(dir.path()), true);
        assert_eq!(win, vec![dll, PathBuf::from("onnxruntime.dll")]);

        let linux = ort_candidate_paths(None, Some(dir.path()), false);
        assert_eq!(
            linux,
            vec![
                PathBuf::from("libonnxruntime.so.1"),
                PathBuf::from("libonnxruntime.so")
            ]
        );
        Ok(())
    }
}
