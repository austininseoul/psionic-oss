//! Lightweight multi-backend LLM client (pure Rust).
//!
//! Supports:
//!   - `gateway:<model>` (OpenAI-compatible HTTP gateway, e.g. local `omp auth-gateway` on `:4777` — Claude sub, $0 extra API cost)
//!   - `agy:<model>` (local `agy` CLI one-shot — Gemini 4 Hydrogen/Carbon/Neon or Claude 5.5 via Antigravity sub, $0 extra API cost)
//!   - `openrouter:<model>` (via `OPENROUTER_API_KEY`, e.g. `anthropic/claude-haiku-5.5`, `deepseek/deepseek-v4.1-flash-1017`, `google/gemini-4-hydrogen`)
//!   - `omp:<model>` (local `omp` CLI one-shot)
//!   - `http:<model>` (any plain endpoint at `PSIONIC_LLM_URL` with optional `PSIONIC_LLM_TOKEN`: a URL ending in
//!     `/messages` speaks Anthropic messages, anything else OpenAI chat-completions)
//!
//! An auth *broker* only stores credentials. Completions go through `auth-gateway serve`, itself a broker client,
//! which the `gateway:` and `http:` backends both reach.
//!
//! Also includes `parse_json_object` and deterministic Gregorian calendar anchor enrichment.

use chrono::{Datelike, Duration, NaiveDate};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration as StdDuration, Instant};

use crate::store::UnifiedMemoryStore;

pub const OPENROUTER_CHAT_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

static HTTP_CLIENT: Lazy<Result<reqwest::Client, String>> = Lazy::new(|| {
    reqwest::Client::builder()
        .pool_max_idle_per_host(32)
        .timeout(StdDuration::from_secs(120))
        .build()
        .map_err(|e| format!("failed building HTTP client: {e}"))
});

static CACHED_GW_TOKEN: Lazy<Mutex<Option<String>>> = Lazy::new(|| Mutex::new(None));

static FENCE_START_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"^```[a-zA-Z0-9_-]*\r?\n?"));
static FENCE_END_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\r?\n?```$"));
static DMY_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})"));
static ISO_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"(\d{4})-(\d{2})-(\d{2})"));
static MDY_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})"));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmReply {
    pub text: String,
    pub elapsed_s: f64,
    pub backend: String,
    pub model: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cost_usd: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LlmCallOptions<'a> {
    pub model: &'a str,
    pub system_prompt: Option<&'a str>,
    pub temperature: f64,
    pub max_tokens: u32,
    pub json_mode: bool,
    pub timeout_s: u64,
    pub retries: usize,
}

impl<'a> Default for LlmCallOptions<'a> {
    fn default() -> Self {
        Self {
            model: "gateway:anthropic/claude-haiku-5-5:low",
            system_prompt: None,
            temperature: 0.0,
            max_tokens: 2048,
            json_mode: false,
            timeout_s: 120,
            retries: 2,
        }
    }
}

#[derive(Clone)]
pub struct UsageTag<'a> {
    pub store: &'a UnifiedMemoryStore,
    pub operation: &'a str,
    pub hub: Option<&'a str>,
    pub session_id: &'a str,
    pub profile_id: &'a str,
}

/// Explicit opt-in gate for OpenRouter calls (default false to guarantee $0 local operation).
pub fn openrouter_allowed() -> bool {
    crate::env::var("ALLOW_OPENROUTER")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Parse `PSIONIC_DAILY_BUDGET_USD` as a finite USD amount, returning `None` if unset or invalid.
pub fn configured_daily_budget_usd() -> Option<f64> {
    crate::env::var("DAILY_BUDGET_USD")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

/// Enforce daily USD budget against global spend (and per-hub spend when tagged),
/// denying callers when `usage` is absent and no positive cap is configured.
pub(crate) fn check_daily_budget(
    usage: Option<&UsageTag<'_>>,
    cap_override: Option<f64>,
) -> Result<(), String> {
    let check_status = |bs: Value, scope: &str| -> Result<(), String> {
        let cap = bs.get("daily_cap_usd").and_then(Value::as_f64);
        let exceeded = bs
            .get("budget_exceeded")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let spent = bs
            .get("daily_spend_usd")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        match cap {
            Some(c) if !c.is_finite() || c <= 0.0 || exceeded => Err(format!(
                "openrouter daily budget exceeded ({scope}, spent=${spent:.4}, cap=${c:.4})"
            )),
            None => Err(
                crate::legacy::BUDGET_UNSET_MSG.to_string(),
            ),
            _ => Ok(()),
        }
    };
    match usage {
        Some(u) => {
            check_status(u.store.budget_status(cap_override, None), "global")?;
            if u.hub.is_some() {
                check_status(u.store.budget_status(cap_override, u.hub), "hub")?;
            }
            Ok(())
        }
        None => match cap_override.or_else(configured_daily_budget_usd) {
            Some(c) if c.is_finite() && c > 0.0 => Ok(()),
            Some(c) => Err(crate::legacy::budget_zero_msg(c)),
            None => Err(crate::legacy::BUDGET_UNSET_MSG.to_string()),
        },
    }
}

/// Hard OpenRouter allow + daily budget check enforced inside psionic-core.
pub fn check_openrouter_gate(usage: Option<&UsageTag<'_>>) -> Result<(), String> {
    if !openrouter_allowed() {
        return Err(crate::legacy::OPENROUTER_BLOCKED_MSG.to_string());
    }
    check_daily_budget(usage, None)
}

pub fn load_openrouter_key() -> String {
    for candidate in [
        std::env::var("OPENROUTER_API_KEY"),
        crate::env::var("OPENROUTER_API_KEY"),
    ]
    .into_iter()
    .flatten()
    {
        let trimmed = candidate.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    String::new()
}

pub const DEFAULT_USAGE_POOL_FALLBACK: &str = "gateway:openai-codex/gpt-6.3-astra:low";

pub fn resolve_gateway_url() -> String {
    for value in [
        crate::env::var("GATEWAY_URL"),
        crate::legacy::legacy_gateway_url_env(),
    ]
    .into_iter()
    .flatten()
    {
        let value = value.trim();
        if !value.is_empty() {
            return value.to_string();
        }
    }
    if let Some(home) = dirs::home_dir()
        && let Some(tok_path) = crate::legacy::legacy_gateway_token_path(&home)
        && tok_path.exists()
    {
        return "http://127.0.0.1:8798".to_string();
    }
    "http://127.0.0.1:4777".to_string()
}

pub fn resolve_gateway_token() -> String {
    for value in [
        crate::env::var("GATEWAY_TOKEN"),
        crate::legacy::legacy_gateway_token_env(),
    ]
    .into_iter()
    .flatten()
    {
        let value = value.trim();
        if !value.is_empty() {
            return value.to_string();
        }
    }
    {
        let g = CACHED_GW_TOKEN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tok) = g.as_ref() {
            return tok.clone();
        }
    }
    if let Some(home) = dirs::home_dir()
        && let Some(tok_path) = crate::legacy::legacy_gateway_token_path(&home)
        && let Ok(raw) = std::fs::read_to_string(tok_path)
    {
        let tok = raw.trim().to_string();
        if !tok.is_empty() {
            let mut g = CACHED_GW_TOKEN
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *g = Some(tok.clone());
            return tok;
        }
    }
    let mut bins: Vec<String> = Vec::with_capacity(3);
    if let Ok(custom) = crate::env::var("AGENT_BIN") {
        let custom = custom.trim();
        if !custom.is_empty() {
            bins.push(custom.to_string());
        }
    }
    for &bin in crate::legacy::EXTRA_AGENT_BINS {
        if !bins.iter().any(|existing| existing == bin) {
            bins.push(bin.to_string());
        }
    }
    for bin in &bins {
        if let Ok(out) = Command::new(bin).args(["auth-gateway", "token"]).output()
            && out.status.success()
        {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(last) = stdout.lines().rev().find(|l| !l.trim().is_empty()) {
                let tok = last.trim().to_string();
                let mut g = CACHED_GW_TOKEN
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *g = Some(tok.clone());
                return tok;
            }
        }
    }
    String::new()
}

pub fn is_responses_api_model(model_id: &str) -> bool {
    model_id.starts_with("openai-codex/")
}

pub fn parse_responses_sse(raw: &str) -> Option<(String, i64, i64)> {
    let trimmed = raw.trim();
    if trimmed.starts_with('{')
        && let Ok(v) = serde_json::from_str::<Value>(trimmed)
    {
        let mut text = String::new();
        if let Some(arr) = v.get("output").and_then(|x| x.as_array()) {
            for item in arr {
                if let Some(content) = item.get("content").and_then(|x| x.as_array()) {
                    for part in content {
                        if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                            text.push_str(t);
                        }
                    }
                }
            }
        }
        if !text.trim().is_empty() {
            let pt = v
                .pointer("/usage/input_tokens")
                .and_then(|x| x.as_i64())
                .unwrap_or(0);
            let ct = v
                .pointer("/usage/output_tokens")
                .and_then(|x| x.as_i64())
                .unwrap_or(0);
            return Some((text.trim().to_string(), pt, ct));
        }
    }
    let mut deltas = String::new();
    let mut completed: Option<(String, i64, i64)> = None;
    for line in raw.lines() {
        let Some(data) = line.strip_prefix("data:").map(str::trim_start) else {
            continue;
        };
        let Ok(ev) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        match ev.get("type").and_then(|x| x.as_str()) {
            Some("response.output_text.delta") => {
                if let Some(d) = ev.get("delta").and_then(|x| x.as_str()) {
                    deltas.push_str(d);
                }
            }
            Some("response.completed") => {
                let resp = ev.get("response").unwrap_or(&Value::Null);
                let mut text = String::new();
                if let Some(arr) = resp.get("output").and_then(|x| x.as_array()) {
                    for item in arr {
                        if let Some(content) = item.get("content").and_then(|x| x.as_array()) {
                            for part in content {
                                if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                                    text.push_str(t);
                                }
                            }
                        }
                    }
                }
                let pt = resp
                    .pointer("/usage/input_tokens")
                    .and_then(|x| x.as_i64())
                    .unwrap_or(0);
                let ct = resp
                    .pointer("/usage/output_tokens")
                    .and_then(|x| x.as_i64())
                    .unwrap_or(0);
                if !text.trim().is_empty() {
                    completed = Some((text.trim().to_string(), pt, ct));
                } else if !deltas.trim().is_empty() {
                    completed = Some((deltas.trim().to_string(), pt, ct));
                }
            }
            _ => {}
        }
    }
    if completed.is_some() {
        return completed;
    }
    if !deltas.trim().is_empty() {
        return Some((deltas.trim().to_string(), 0, 0));
    }
    None
}

pub fn resolve_fallback_models(primary: &str) -> Vec<String> {
    if let Ok(raw) = crate::env::var("FALLBACK_MODELS") {
        let t = raw.trim();
        if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("off") {
            return Vec::new();
        }
        if !t.is_empty() {
            return t
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty() && *s != primary)
                .map(str::to_string)
                .collect();
        }
    }
    let _ = primary;
    Vec::new()
}

fn split_backend_model(spec: &str) -> (&str, &str) {
    if let Some((b, rest)) = spec.split_once(':')
        && matches!(b, "gateway" | "openrouter" | "omp" | "agy" | "http")
        && !rest.is_empty()
    {
        return (b, rest);
    }
    if openrouter_allowed() {
        ("openrouter", spec)
    } else {
        ("unprefixed", spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpForm {
    OpenAiChat,
    AnthropicMessages,
}

/// Request URL and wire form for a configured `PSIONIC_LLM_URL`.
fn http_endpoint(configured: &str) -> (String, HttpForm) {
    let url = configured.trim().trim_end_matches('/');
    if url.ends_with("/messages") {
        (url.to_string(), HttpForm::AnthropicMessages)
    } else if url.ends_with("/chat/completions") {
        (url.to_string(), HttpForm::OpenAiChat)
    } else if url.ends_with("/v1") {
        (format!("{url}/chat/completions"), HttpForm::OpenAiChat)
    } else {
        (format!("{url}/v1/chat/completions"), HttpForm::OpenAiChat)
    }
}

/// Split a trailing effort suffix so model tags such as `ollama/qwen3:32b` survive.
pub fn split_effort(model: &str) -> (&str, Option<&str>) {
    match model.rsplit_once(':') {
        Some((id, effort))
            if matches!(
                effort,
                "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
            ) =>
        {
            (id, Some(effort))
        }
        _ => (model, None),
    }
}

/// OpenRouter keeps its opt-in and budget gates however it is addressed; other remote endpoints honour a
/// configured daily cap; loopback is free.
fn check_http_gate(url: &str, usage: Option<&UsageTag<'_>>) -> Result<(), String> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("invalid PSIONIC_LLM_URL: {e}"))?;
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    if host == "openrouter.ai" || host.ends_with(".openrouter.ai") {
        return check_openrouter_gate(usage);
    }
    let loopback = host == "localhost"
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if !loopback && configured_daily_budget_usd().is_some() {
        return check_daily_budget(usage, None);
    }
    Ok(())
}

fn http_request_body(
    form: HttpForm,
    model: &str,
    system: &str,
    prompt: &str,
    opts: &LlmCallOptions<'_>,
) -> Value {
    let (model, effort) = split_effort(model);
    let mut messages = Vec::new();
    if form == HttpForm::OpenAiChat && !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": prompt}));
    let mut body = json!({
        "model": model,
        "messages": messages,
        "max_tokens": opts.max_tokens,
    });
    match form {
        HttpForm::OpenAiChat => {
            body["temperature"] = json!(opts.temperature);
            if let Some(effort) = effort {
                body["reasoning_effort"] = json!(effort);
            }
            if opts.json_mode {
                body["response_format"] = json!({"type": "json_object"});
            }
        }
        HttpForm::AnthropicMessages => {
            if !system.is_empty() {
                body["system"] = json!(system);
            }
            if let Some(effort) = effort {
                body["thinking"] = json!({"type": "adaptive"});
                body["output_config"] = json!({"effort": effort});
            } else {
                body["temperature"] = json!(opts.temperature);
            }
        }
    }
    body
}

fn extract_chat_message_text(reply: &Value) -> String {
    let msg = reply.pointer("/choices/0/message");
    let pick = |field: &str| {
        msg.and_then(|m| m.get(field))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    pick("content")
        .or_else(|| pick("reasoning_content"))
        .or_else(|| pick("reasoning"))
        .unwrap_or_default()
}

/// Reply text, prompt tokens, completion tokens and reported USD cost.
fn parse_http_reply(form: HttpForm, reply: &Value) -> (String, i64, i64, f64) {
    let int = |path: &str| reply.pointer(path).and_then(Value::as_i64).unwrap_or(0);
    match form {
        HttpForm::OpenAiChat => (
            extract_chat_message_text(reply),
            int("/usage/prompt_tokens"),
            int("/usage/completion_tokens"),
            reply
                .pointer("/usage/cost")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        ),
        HttpForm::AnthropicMessages => {
            let blocks = reply.get("content").and_then(Value::as_array);
            let mut text: String = blocks
                .into_iter()
                .flatten()
                .filter_map(|block| block.get("text").and_then(Value::as_str))
                .collect();
            if text.trim().is_empty() {
                text = blocks
                    .into_iter()
                    .flatten()
                    .filter_map(|block| block.get("thinking").and_then(Value::as_str))
                    .collect();
            }
            let prompt_tokens = int("/usage/input_tokens")
                + int("/usage/cache_read_input_tokens")
                + int("/usage/cache_creation_input_tokens");
            (
                text.trim().to_string(),
                prompt_tokens,
                int("/usage/output_tokens"),
                0.0,
            )
        }
    }
}

fn failed_reply(backend: &str, model: &str, elapsed_s: f64, error: String) -> LlmReply {
    LlmReply {
        text: String::new(),
        elapsed_s,
        backend: backend.to_string(),
        model: model.to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
        cost_usd: 0.0,
        error: Some(error),
    }
}

async fn call_http_endpoint(
    client: &reqwest::Client,
    model: &str,
    system: &str,
    prompt: &str,
    opts: &LlmCallOptions<'_>,
    usage: Option<&UsageTag<'_>>,
) -> LlmReply {
    let started = Instant::now();
    let fail = |error: String| {
        let error = error.chars().take(240).collect();
        failed_reply("http", model, started.elapsed().as_secs_f64(), error)
    };
    let configured = crate::env::var("LLM_URL").unwrap_or_default();
    if configured.trim().is_empty() {
        return fail("http backend needs PSIONIC_LLM_URL".to_string());
    }
    let (url, form) = http_endpoint(&configured);
    if let Err(error) = check_http_gate(&url, usage) {
        return fail(error);
    }
    let token = crate::env::var("LLM_TOKEN").unwrap_or_default();
    let token = token.trim();
    let body = http_request_body(form, model, system, prompt, opts);
    let mut last_err = String::new();
    for attempt in 0..=opts.retries {
        let mut request = client
            .post(&url)
            .timeout(StdDuration::from_secs(opts.timeout_s))
            .json(&body);
        if form == HttpForm::AnthropicMessages {
            request = request.header("anthropic-version", "2023-06-01");
        }
        // Anthropic console keys are only accepted in `x-api-key`; gateways and OAuth tokens use bearer.
        if form == HttpForm::AnthropicMessages && token.starts_with("sk-ant-api") {
            request = request.header("x-api-key", token);
        } else if !token.is_empty() {
            request = request.bearer_auth(token);
        }
        let mut retryable = true;
        match request.send().await {
            Ok(response) => {
                let status = response.status();
                match response.text().await {
                    Ok(raw) if status.is_success() => match serde_json::from_str::<Value>(&raw) {
                        Ok(reply) => {
                            let (text, prompt_tokens, completion_tokens, cost_usd) =
                                parse_http_reply(form, &reply);
                            if !text.is_empty() {
                                return LlmReply {
                                    text,
                                    elapsed_s: started.elapsed().as_secs_f64(),
                                    backend: "http".to_string(),
                                    model: model.to_string(),
                                    prompt_tokens,
                                    completion_tokens,
                                    cost_usd,
                                    error: None,
                                };
                            }
                            last_err = "empty http reply".to_string();
                        }
                        Err(e) => last_err = format!("invalid http JSON: {e}"),
                    },
                    Ok(raw) => {
                        last_err = format!("http HTTP {}: {raw}", status.as_u16());
                        retryable =
                            status.is_server_error() || matches!(status.as_u16(), 408 | 429);
                    }
                    Err(e) => last_err = format!("http read error: {e}"),
                }
            }
            Err(e) => last_err = format!("http error: {e}"),
        }
        if !retryable || attempt >= opts.retries {
            break;
        }
        tokio::time::sleep(StdDuration::from_millis((attempt as u64 + 1) * 1500 + 250)).await;
    }
    fail(last_err)
}

fn emit_usage(reply: &LlmReply, usage: Option<&UsageTag<'_>>) {
    if let Some(u) = usage {
        let _ = u.store.record_usage(
            u.operation,
            &reply.backend,
            &reply.model,
            reply.prompt_tokens,
            reply.completion_tokens,
            reply.cost_usd,
            (reply.elapsed_s * 1000.0 * 100.0).round() / 100.0,
            u.hub,
            u.session_id,
            u.profile_id,
            reply.error.as_deref(),
        );
    }
}

pub async fn call_llm_async(
    prompt: &str,
    opts: LlmCallOptions<'_>,
    usage: Option<&UsageTag<'_>>,
) -> LlmReply {
    let primary_owned = if opts.model == "gateway:anthropic/claude-haiku-5-5:low" {
        crate::env::var("LLM_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| opts.model.to_string())
    } else {
        opts.model.to_string()
    };
    let mut chain = vec![primary_owned.clone()];
    chain.extend(resolve_fallback_models(&primary_owned));
    let mut last_reply: Option<LlmReply> = None;
    for (idx, candidate) in chain.iter().enumerate() {
        let mut step_opts = opts.clone();
        step_opts.model = candidate.as_str();
        if idx > 0 {
            step_opts.retries = step_opts.retries.min(1);
        }
        let reply = call_llm_single_async(prompt, step_opts, usage).await;
        if reply.error.is_none() && !reply.text.trim().is_empty() {
            return reply;
        }
        last_reply = Some(reply);
    }
    last_reply.unwrap_or_else(|| LlmReply {
        text: String::new(),
        elapsed_s: 0.0,
        backend: "gateway".to_string(),
        model: primary_owned,
        prompt_tokens: 0,
        completion_tokens: 0,
        cost_usd: 0.0,
        error: Some("no LLM candidates succeeded".to_string()),
    })
}

async fn call_llm_single_async(
    prompt: &str,
    opts: LlmCallOptions<'_>,
    usage: Option<&UsageTag<'_>>,
) -> LlmReply {
    let (backend, model_name) = split_backend_model(opts.model);
    let mut effective_sys = opts.system_prompt.unwrap_or("").trim().to_string();
    if opts.json_mode {
        let rule = "Output ONLY one valid JSON object. No markdown fences, no commentary.";
        if effective_sys.is_empty() {
            effective_sys = rule.to_string();
        } else {
            effective_sys = format!("{effective_sys}\n\n{rule}");
        }
    }

    let mut messages: Vec<Value> = Vec::new();
    if !effective_sys.is_empty() {
        messages.push(json!({"role": "system", "content": effective_sys}));
    }
    messages.push(json!({"role": "user", "content": prompt}));

    let t0 = Instant::now();
    let mut last_err = String::new();
    let client = match HTTP_CLIENT.as_ref() {
        Ok(client) => client,
        Err(error) => {
            let rep = failed_reply(backend, model_name, 0.0, error.clone());
            emit_usage(&rep, usage);
            return rep;
        }
    };

    if backend == "http" {
        let rep =
            call_http_endpoint(client, model_name, &effective_sys, prompt, &opts, usage).await;
        emit_usage(&rep, usage);
        return rep;
    }

    if backend == "gateway" {
        let base_url = resolve_gateway_url();
        let token = resolve_gateway_token();
        let (m_id, effort) = split_effort(model_name);
        let use_responses = is_responses_api_model(m_id);
        let url = if use_responses {
            format!("{}/v1/responses", base_url.trim_end_matches('/'))
        } else {
            format!("{}/v1/chat/completions", base_url.trim_end_matches('/'))
        };
        let body = if use_responses {
            let instructions = if effective_sys.is_empty() {
                "You are a concise, accurate assistant.".to_string()
            } else {
                effective_sys.clone()
            };
            let mut b = json!({
                "model": m_id,
                "instructions": instructions,
                "max_output_tokens": opts.max_tokens,
                "store": false,
                "stream": true,
                "input": [{
                    "role": "user",
                    "content": [{ "type": "input_text", "text": prompt }]
                }]
            });
            if let Some(eff) = effort {
                b["reasoning"] = json!({ "effort": eff });
            }
            if opts.json_mode {
                b["text"] = json!({ "format": { "type": "json_object" } });
            }
            b
        } else {
            let mut b = json!({
                "model": m_id,
                "messages": messages,
                "temperature": opts.temperature,
                "max_tokens": opts.max_tokens,
            });
            if let Some(eff) = effort {
                b["reasoning_effort"] = json!(eff);
            }
            if opts.json_mode {
                b["response_format"] = json!({ "type": "json_object" });
            }
            b
        };

        for attempt in 0..=opts.retries {
            let mut req = client
                .post(&url)
                .timeout(StdDuration::from_secs(opts.timeout_s))
                .json(&body);
            if !token.is_empty() {
                req = req.bearer_auth(&token);
            }
            let mut fast_fail = false;
            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    match resp.text().await {
                        Ok(txt) if status.is_success() => {
                            if use_responses {
                                if let Some((text, pt, ct)) = parse_responses_sse(&txt) {
                                    if !text.is_empty() {
                                        let rep = LlmReply {
                                            text,
                                            elapsed_s: t0.elapsed().as_secs_f64(),
                                            backend: "gateway".to_string(),
                                            model: model_name.to_string(),
                                            prompt_tokens: pt,
                                            completion_tokens: ct,
                                            cost_usd: 0.0,
                                            error: None,
                                        };
                                        emit_usage(&rep, usage);
                                        return rep;
                                    }
                                    last_err = "empty responses reply".to_string();
                                } else {
                                    last_err = format!(
                                        "unparseable responses SSE: {}",
                                        txt.chars().take(160).collect::<String>()
                                    );
                                }
                            } else if let Ok(parsed) = serde_json::from_str::<Value>(&txt) {
                                if let Some(err_val) = parsed.get("error").filter(|v| !v.is_null())
                                {
                                    last_err = format!(
                                        "gateway error payload: {}",
                                        err_val.to_string().chars().take(180).collect::<String>()
                                    );
                                    fast_fail = true;
                                } else {
                                    let text = extract_chat_message_text(&parsed);
                                    let usage_v = parsed.get("usage");
                                    let pt = usage_v
                                        .and_then(|u| u.get("prompt_tokens"))
                                        .and_then(|x| x.as_i64())
                                        .unwrap_or(0);
                                    let ct = usage_v
                                        .and_then(|u| u.get("completion_tokens"))
                                        .and_then(|x| x.as_i64())
                                        .unwrap_or(0);
                                    let cost = usage_v
                                        .and_then(|u| u.get("cost"))
                                        .and_then(|x| x.as_f64())
                                        .unwrap_or(0.0);
                                    if !text.is_empty() {
                                        let rep = LlmReply {
                                            text,
                                            elapsed_s: t0.elapsed().as_secs_f64(),
                                            backend: "gateway".to_string(),
                                            model: model_name.to_string(),
                                            prompt_tokens: pt,
                                            completion_tokens: ct,
                                            cost_usd: cost,
                                            error: None,
                                        };
                                        emit_usage(&rep, usage);
                                        return rep;
                                    }
                                    last_err = "empty gateway response".to_string();
                                }
                            } else {
                                last_err = format!(
                                    "invalid gateway JSON: {}",
                                    txt.chars().take(160).collect::<String>()
                                );
                            }
                        }
                        Ok(txt) => {
                            let code = status.as_u16();
                            last_err = format!(
                                "gateway HTTP {}: {}",
                                code,
                                txt.chars().take(220).collect::<String>()
                            );
                            if matches!(code, 401 | 403 | 404 | 429) {
                                fast_fail = true;
                            }
                        }
                        Err(e) => {
                            last_err = format!("gateway read error: {e}");
                        }
                    }
                }
                Err(e) => {
                    last_err = format!("gateway error: {e}");
                }
            }
            if fast_fail || attempt >= opts.retries {
                break;
            }
            let jitter = ((attempt as u64 + 1) * 1500) + 250;
            tokio::time::sleep(StdDuration::from_millis(jitter)).await;
        }
        let rep = LlmReply {
            text: String::new(),
            elapsed_s: t0.elapsed().as_secs_f64(),
            backend: "gateway".to_string(),
            model: model_name.to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cost_usd: 0.0,
            error: Some(last_err.chars().take(240).collect()),
        };
        emit_usage(&rep, usage);
        return rep;
    }

    if backend == "openrouter" {
        if let Err(gate_err) = check_openrouter_gate(usage) {
            let rep = LlmReply {
                text: String::new(),
                elapsed_s: t0.elapsed().as_secs_f64(),
                backend: "openrouter".to_string(),
                model: model_name.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                error: Some(gate_err),
            };
            emit_usage(&rep, usage);
            return rep;
        }
        let api_key = load_openrouter_key();
        let (m_id, effort) = split_effort(model_name);
        let mut body = json!({
            "model": m_id,
            "messages": messages,
            "temperature": opts.temperature,
            "max_tokens": opts.max_tokens,
        });
        if let Some(eff) = effort {
            body["reasoning"] = json!({"effort": eff});
        }
        if opts.json_mode {
            body["response_format"] = json!({"type": "json_object"});
        }

        for attempt in 0..=opts.retries {
            match client
                .post(OPENROUTER_CHAT_URL)
                .timeout(StdDuration::from_secs(opts.timeout_s))
                .bearer_auth(&api_key)
                .json(&body)
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    match resp.text().await {
                        Ok(txt) if status.is_success() => {
                            if let Ok(parsed) = serde_json::from_str::<Value>(&txt) {
                                let text = extract_chat_message_text(&parsed);
                                let usage_v = parsed.get("usage");
                                let pt = usage_v
                                    .and_then(|u| u.get("prompt_tokens"))
                                    .and_then(|x| x.as_i64())
                                    .unwrap_or(0);
                                let ct = usage_v
                                    .and_then(|u| u.get("completion_tokens"))
                                    .and_then(|x| x.as_i64())
                                    .unwrap_or(0);
                                let cost = usage_v
                                    .and_then(|u| u.get("cost"))
                                    .and_then(|x| x.as_f64())
                                    .unwrap_or(0.0);
                                if !text.is_empty() {
                                    let rep = LlmReply {
                                        text,
                                        elapsed_s: t0.elapsed().as_secs_f64(),
                                        backend: "openrouter".to_string(),
                                        model: model_name.to_string(),
                                        prompt_tokens: pt,
                                        completion_tokens: ct,
                                        cost_usd: cost,
                                        error: None,
                                    };
                                    emit_usage(&rep, usage);
                                    return rep;
                                }
                                last_err = "empty openrouter reply".to_string();
                            } else {
                                last_err = format!(
                                    "invalid openrouter JSON: {}",
                                    txt.chars().take(160).collect::<String>()
                                );
                            }
                        }
                        Ok(txt) => {
                            last_err = format!(
                                "openrouter HTTP {}: {}",
                                status.as_u16(),
                                txt.chars().take(220).collect::<String>()
                            );
                        }
                        Err(e) => last_err = format!("openrouter read error: {e}"),
                    }
                }
                Err(e) => last_err = format!("openrouter error: {e}"),
            }
            if attempt < opts.retries {
                let jitter = ((attempt as u64 + 1) * 1500) + 250;
                tokio::time::sleep(StdDuration::from_millis(jitter)).await;
            }
        }
        let rep = LlmReply {
            text: String::new(),
            elapsed_s: t0.elapsed().as_secs_f64(),
            backend: "openrouter".to_string(),
            model: model_name.to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cost_usd: 0.0,
            error: Some(last_err.chars().take(240).collect()),
        };
        emit_usage(&rep, usage);
        return rep;
    }

    if backend == "omp" {
        let mut args = vec![
            "-p".to_string(),
            "--no-session".to_string(),
            "--no-tools".to_string(),
            "--no-lsp".to_string(),
            "--mode".to_string(),
            "text".to_string(),
            "--model".to_string(),
            model_name.to_string(),
        ];
        if !effective_sys.is_empty() {
            args.push("--system-prompt".to_string());
            args.push(effective_sys);
        }
        let Some(cli_bin) = crate::legacy::LEGACY_CLI_LLM_BIN else {
            return LlmReply {
                text: String::new(),
                elapsed_s: t0.elapsed().as_secs_f64(),
                backend: "local-cli".to_string(),
                model: opts.model.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                error: Some("local CLI fallback disabled in open-core build".to_string()),
            };
        };
        let res = tokio::process::Command::new(cli_bin)
            .args(&args)
            .kill_on_drop(true)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn();
        let rep = match res {
            Ok(mut child) => {
                if let Some(mut stdin) = child.stdin.take() {
                    use tokio::io::AsyncWriteExt;
                    let _ = stdin.write_all(prompt.as_bytes()).await;
                }
                match tokio::time::timeout(
                    StdDuration::from_secs(opts.timeout_s),
                    child.wait_with_output(),
                )
                .await
                {
                    Ok(Ok(out)) => {
                        let mut text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if let Some(rest) = text.strip_prefix("Working...") {
                            text = rest.trim().to_string();
                        }
                        if out.status.success() && !text.is_empty() {
                            LlmReply {
                                text,
                                elapsed_s: t0.elapsed().as_secs_f64(),
                                backend: "omp".to_string(),
                                model: model_name.to_string(),
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                cost_usd: 0.0,
                                error: None,
                            }
                        } else {
                            let err_s = String::from_utf8_lossy(&out.stderr);
                            let msg = if err_s.trim().is_empty() {
                                &text
                            } else {
                                err_s.trim()
                            };
                            LlmReply {
                                text: String::new(),
                                elapsed_s: t0.elapsed().as_secs_f64(),
                                backend: "omp".to_string(),
                                model: model_name.to_string(),
                                prompt_tokens: 0,
                                completion_tokens: 0,
                                cost_usd: 0.0,
                                error: Some(msg.chars().take(240).collect()),
                            }
                        }
                    }
                    Ok(Err(e)) => LlmReply {
                        text: String::new(),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        backend: "omp".to_string(),
                        model: model_name.to_string(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        cost_usd: 0.0,
                        error: Some(e.to_string()),
                    },
                    Err(_) => LlmReply {
                        text: String::new(),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        backend: "omp".to_string(),
                        model: model_name.to_string(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        cost_usd: 0.0,
                        error: Some(format!("omp timed out after {}s", opts.timeout_s)),
                    },
                }
            }
            Err(e) => LlmReply {
                text: String::new(),
                elapsed_s: t0.elapsed().as_secs_f64(),
                backend: "omp".to_string(),
                model: model_name.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                error: Some(e.to_string()),
            },
        };
        emit_usage(&rep, usage);
        return rep;
    }

    if backend == "agy" {
        let full_prompt = if effective_sys.is_empty() {
            prompt.to_string()
        } else {
            format!("<system>\n{effective_sys}\n</system>\n\n{prompt}")
        };
        let mut cmd = tokio::process::Command::new("agy");
        cmd.kill_on_drop(true);
        cmd.args([
            "--disable-slash-commands",
            "--output-format",
            "text",
            "--model",
            model_name,
            "-p",
            &full_prompt,
        ]);
        let rep = match tokio::time::timeout(StdDuration::from_secs(opts.timeout_s), cmd.output())
            .await
        {
            Ok(Ok(out)) => {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if out.status.success() && !text.is_empty() {
                    LlmReply {
                        text,
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        backend: "agy".to_string(),
                        model: model_name.to_string(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        cost_usd: 0.0,
                        error: None,
                    }
                } else {
                    let err_s = String::from_utf8_lossy(&out.stderr);
                    let msg = if err_s.trim().is_empty() {
                        &text
                    } else {
                        err_s.trim()
                    };
                    LlmReply {
                        text: String::new(),
                        elapsed_s: t0.elapsed().as_secs_f64(),
                        backend: "agy".to_string(),
                        model: model_name.to_string(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        cost_usd: 0.0,
                        error: Some(msg.chars().take(240).collect()),
                    }
                }
            }
            Ok(Err(e)) => LlmReply {
                text: String::new(),
                elapsed_s: t0.elapsed().as_secs_f64(),
                backend: "agy".to_string(),
                model: model_name.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                error: Some(e.to_string()),
            },
            Err(_) => LlmReply {
                text: String::new(),
                elapsed_s: t0.elapsed().as_secs_f64(),
                backend: "agy".to_string(),
                model: model_name.to_string(),
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                error: Some(format!("agy timed out after {}s", opts.timeout_s)),
            },
        };
        emit_usage(&rep, usage);
        return rep;
    }

    let err_msg = if backend == "unprefixed" {
        format!(
            "model '{model_name}' requires an explicit backend prefix (gateway:, http:, agy:, omp:, or openrouter: with PSIONIC_ALLOW_OPENROUTER=true)"
        )
    } else {
        format!("unknown backend '{backend}'")
    };
    let rep = LlmReply {
        text: String::new(),
        elapsed_s: 0.0,
        backend: backend.to_string(),
        model: model_name.to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
        cost_usd: 0.0,
        error: Some(err_msg),
    };
    emit_usage(&rep, usage);
    rep
}

/// Synchronous wrapper over `call_llm_async` safe both inside and outside a Tokio runtime.
pub fn call_llm_sync(
    prompt: &str,
    opts: LlmCallOptions<'_>,
    usage: Option<&UsageTag<'_>>,
) -> LlmReply {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| handle.block_on(call_llm_async(prompt, opts, usage)))
    } else {
        match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt.block_on(call_llm_async(prompt, opts, usage)),
            Err(e) => {
                let (backend, model) = split_backend_model(opts.model);
                let error = format!("failed building tokio runtime: {e}");
                failed_reply(backend, model, 0.0, error)
            }
        }
    }
}

/// Robustly extract the first JSON object from an LLM reply.
pub fn parse_json_object(text: &str) -> serde_json::Map<String, Value> {
    let mut s = text.trim().to_string();
    if s.starts_with("```") {
        s = FENCE_START_RE.replace(&s, "").to_string();
        s = FENCE_END_RE.replace(s.trim(), "").to_string();
    }
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&s) {
        return map;
    }
    if let (Some(start), Some(end)) = (s.find('{'), s.rfind('}'))
        && end > start
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&s[start..=end])
    {
        return map;
    }
    serde_json::Map::new()
}

fn parse_month(mon: &str) -> Option<u32> {
    match mon.to_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

/// Deterministic Gregorian calendar anchor enrichment (`enrich_session_date`).
pub fn enrich_session_date(raw_date: &str) -> String {
    let text = raw_date.trim();
    if text.is_empty() || text.contains("[cal:") {
        return text.to_string();
    }
    let dt: Option<NaiveDate> = if let Some(cap) = DMY_RE.captures(text) {
        let day: u32 = cap[1].parse().unwrap_or(0);
        let mon = parse_month(&cap[2]).unwrap_or(0);
        let yr: i32 = cap[3].parse().unwrap_or(0);
        NaiveDate::from_ymd_opt(yr, mon, day)
    } else if let Some(cap) = ISO_RE.captures(text) {
        let yr: i32 = cap[1].parse().unwrap_or(0);
        let mon: u32 = cap[2].parse().unwrap_or(0);
        let day: u32 = cap[3].parse().unwrap_or(0);
        NaiveDate::from_ymd_opt(yr, mon, day)
    } else if let Some(cap) = MDY_RE.captures(text) {
        let mon = parse_month(&cap[1]).unwrap_or(0);
        let day: u32 = cap[2].parse().unwrap_or(0);
        let yr: i32 = cap[3].parse().unwrap_or(0);
        NaiveDate::from_ymd_opt(yr, mon, day)
    } else {
        None
    };

    let Some(dt) = dt else {
        return text.to_string();
    };
    let wd_idx = dt.weekday().num_days_from_monday() as i64; // Mon=0 .. Sun=6
    let wd = dt.format("%A").to_string();
    let yest = (dt - Duration::days(1)).format("%a %d %b %Y").to_string();
    let d_fri = match (wd_idx - 4).rem_euclid(7) {
        0 => 7,
        x => x,
    };
    let d_sat = match (wd_idx - 5).rem_euclid(7) {
        0 => 7,
        x => x,
    };
    let d_sun = match (wd_idx + 1).rem_euclid(7) {
        0 => 7,
        x => x,
    };
    let prev_fri = (dt - Duration::days(d_fri)).format("%d %b %Y").to_string();
    let prev_sat = (dt - Duration::days(d_sat)).format("%d %b %Y").to_string();
    let prev_sun = (dt - Duration::days(d_sun)).format("%d %b %Y").to_string();
    let start_this_wk = dt - Duration::days(wd_idx);
    let lw_mon = (start_this_wk - Duration::days(7))
        .format("%d %b")
        .to_string();
    let lw_sun = (start_this_wk - Duration::days(1))
        .format("%d %b %Y")
        .to_string();

    format!(
        "{wd}, {text} [cal: yesterday={yest}; prior Fri={prev_fri}; prior Sat={prev_sat}; prior Sun={prev_sun}; last week={lw_mon}–{lw_sun}]"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::overrides;

    #[test]
    fn enriches_gregorian_date_identically() {
        let out = enrich_session_date("1:56 pm on 23 July, 2023");
        assert!(out.starts_with("Sunday, 1:56 pm on 23 July, 2023 [cal:"));
        assert!(out.contains("yesterday=Sat 22 Jul 2023"));
        assert!(out.contains("prior Fri=21 Jul 2023"));
        assert!(out.contains("prior Sun=16 Jul 2023"));
        assert!(out.contains("last week=10 Jul–16 Jul 2023"));
    }

    #[test]
    fn parses_fenced_json_object() {
        let m = parse_json_object("```json\n{\"ok\": true, \"n\": 3}\n```");
        assert_eq!(m.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(m.get("n").and_then(|v| v.as_i64()), Some(3));
    }

    #[test]
    fn parses_all_llm_backends() {
        assert_eq!(
            split_backend_model("agy:gemini-4-hydrogen-low"),
            ("agy", "gemini-4-hydrogen-low")
        );
        assert_eq!(
            split_backend_model("gateway:anthropic/claude-haiku-5-5:low"),
            ("gateway", "anthropic/claude-haiku-5-5:low")
        );
        assert_eq!(
            split_backend_model("gateway:openai-codex/gpt-6.3-astra:low"),
            ("gateway", "openai-codex/gpt-6.3-astra:low")
        );
        assert_eq!(
            split_backend_model("openrouter:anthropic/claude-haiku-5.5"),
            ("openrouter", "anthropic/claude-haiku-5.5")
        );
        assert_eq!(
            split_backend_model("omp:anthropic/claude-sonnet-5-5"),
            ("omp", "anthropic/claude-sonnet-5-5")
        );
    }

    #[test]
    fn parses_responses_api_sse_completed_and_deltas() -> anyhow::Result<()> {
        let sse = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"OK\"}\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"OK!\"}]}],\"usage\":{\"input_tokens\":12,\"output_tokens\":3}}}\n"
        );
        let parsed = parse_responses_sse(sse).ok_or_else(|| anyhow::anyhow!("should parse SSE"))?;
        assert_eq!(parsed, ("OK!".to_string(), 12, 3));
        assert!(is_responses_api_model("openai-codex/gpt-6.3-astra"));
        assert!(!is_responses_api_model("anthropic/claude-haiku-5-5"));
        Ok(())
    }

    #[test]
    fn resolves_usage_pool_fallbacks_without_openrouter() {
        let _fallback = overrides::set("FALLBACK_MODELS", None);
        assert!(resolve_fallback_models("gateway:anthropic/claude-haiku-5-5:low").is_empty());
        assert!(resolve_fallback_models("gateway:openai-codex/gpt-6.3-astra:low").is_empty());
        assert!(resolve_fallback_models("openrouter:openai/gpt-4o").is_empty());

        let _explicit = overrides::set(
            "FALLBACK_MODELS",
            Some("gateway:openai-codex/gpt-6.3-astra:low,gateway:anthropic/claude-haiku-5-5:low"),
        );
        assert_eq!(
            resolve_fallback_models("gateway:anthropic/claude-haiku-5-5:low"),
            vec!["gateway:openai-codex/gpt-6.3-astra:low"]
        );
    }

    #[test]
    fn load_openrouter_key_reads_only_env_never_personal_files() {
        if std::env::var("OPENROUTER_API_KEY").is_err() {
            let _unset = overrides::set("OPENROUTER_API_KEY", None);
            assert!(load_openrouter_key().is_empty());
        }
        let _set = overrides::set("OPENROUTER_API_KEY", Some("sk-or-test-override"));
        if std::env::var("OPENROUTER_API_KEY").is_err() {
            assert_eq!(load_openrouter_key(), "sk-or-test-override");
        }
    }

    #[tokio::test]
    async fn blocks_openrouter_llm_call_when_opt_in_not_set() {
        let _allow = overrides::set("ALLOW_OPENROUTER", None);
        let rep = call_llm_async(
            "hello",
            LlmCallOptions {
                model: "openrouter:google/gemini-3.5-flash-lite",
                retries: 0,
                ..Default::default()
            },
            None,
        )
        .await;
        assert!(rep.text.is_empty());
        assert!(
            rep.error
                .as_deref()
                .unwrap_or("")
                .contains("ALLOW_OPENROUTER")
        );
    }

    #[test]
    fn budget_gate_denies_none_usage_without_positive_cap_and_enforces_global_cap()
    -> anyhow::Result<()> {
        let _allow = overrides::set("ALLOW_OPENROUTER", Some("true"));
        let _cap = overrides::set("DAILY_BUDGET_USD", None);
        assert!(check_openrouter_gate(None).is_err());
        for denied in ["0", "-1.5"] {
            let _cap = overrides::set("DAILY_BUDGET_USD", Some(denied));
            assert!(check_openrouter_gate(None).is_err());
        }
        let _cap = overrides::set("DAILY_BUDGET_USD", Some("1.00"));
        assert!(check_openrouter_gate(None).is_ok());

        let td = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        store.record_usage(
            "op",
            "openrouter",
            "m",
            10,
            0,
            1.05,
            5.0,
            Some("hub-a"),
            "s1",
            "p1",
            None,
        )?;
        let tag_b = UsageTag {
            store: &store,
            operation: "op",
            hub: Some("hub-b"),
            session_id: "s2",
            profile_id: "p1",
        };
        assert!(check_openrouter_gate(Some(&tag_b)).is_err());
        Ok(())
    }

    #[test]
    fn http_endpoint_picks_url_and_form() {
        let chat = "http://h/v1/chat/completions";
        for configured in ["http://h", "http://h/", "http://h/v1", chat] {
            assert_eq!(
                http_endpoint(configured),
                (chat.to_string(), HttpForm::OpenAiChat)
            );
        }
        assert_eq!(
            http_endpoint("http://h/v1/messages"),
            (
                "http://h/v1/messages".to_string(),
                HttpForm::AnthropicMessages
            )
        );
        assert_eq!(split_effort("llama3:8b"), ("llama3:8b", None));
        assert_eq!(split_effort("a/b:low"), ("a/b", Some("low")));
    }

    #[test]
    fn http_backend_cannot_bypass_openrouter_or_budget_gates() {
        let _allow = overrides::set("ALLOW_OPENROUTER", None);
        let _cap = overrides::set("DAILY_BUDGET_USD", Some("0"));
        assert!(check_http_gate(OPENROUTER_CHAT_URL, None).is_err());
        assert!(check_http_gate("https://llm.example.com/v1/messages", None).is_err());
        assert!(check_http_gate("http://127.0.0.1:4000/v1/messages", None).is_ok());
        assert!(check_http_gate("http://[::1]:4000/v1/messages", None).is_ok());
    }

    /// Serve one canned reply and return the raw request.
    async fn exchange(path: &str, reply: &str) -> anyhow::Result<(LlmReply, String)> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let _url = overrides::set(
            "LLM_URL",
            Some(&format!("http://{}{path}", listener.local_addr()?)),
        );
        let _token = overrides::set("LLM_TOKEN", Some("test-token"));
        let _fallback = overrides::set("FALLBACK_MODELS", Some("none"));
        let server = async {
            let (mut socket, _) = listener.accept().await?;
            let mut request = Vec::new();
            loop {
                let mut chunk = [0u8; 4096];
                let n = socket.read(&mut chunk).await?;
                request.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&request).into_owned();
                let done = text
                    .split_once("\r\n\r\n")
                    .is_some_and(|(_, body)| serde_json::from_str::<Value>(body).is_ok());
                if done || n == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        reply.len()
                    );
                    socket.write_all(head.as_bytes()).await?;
                    socket.write_all(reply.as_bytes()).await?;
                    return anyhow::Ok(text);
                }
            }
        };
        let options = LlmCallOptions {
            model: "http:test-model",
            system_prompt: Some("be brief"),
            retries: 0,
            timeout_s: 10,
            ..Default::default()
        };
        let (reply, request) = tokio::join!(call_llm_async("ping", options, None), server);
        Ok((reply, request?))
    }

    #[tokio::test]
    async fn http_backend_speaks_openai_chat_completions() -> anyhow::Result<()> {
        let (reply, request) = exchange(
            "",
            r#"{"choices":[{"message":{"content":"pong"}}],"usage":{"prompt_tokens":7,"completion_tokens":2}}"#,
        )
        .await?;
        assert_eq!(reply.error, None);
        assert_eq!(
            (
                reply.text.as_str(),
                reply.prompt_tokens,
                reply.completion_tokens
            ),
            ("pong", 7, 2)
        );
        assert!(request.starts_with("POST /v1/chat/completions "));
        assert!(request.contains("authorization: Bearer test-token"));
        assert!(request.contains(r#""role":"system""#));
        Ok(())
    }

    #[tokio::test]
    async fn http_backend_speaks_anthropic_messages() -> anyhow::Result<()> {
        let (reply, request) = exchange(
            "/v1/messages",
            r#"{"content":[{"type":"text","text":"po"},{"type":"text","text":"ng"}],"usage":{"input_tokens":7,"output_tokens":2}}"#,
        )
        .await?;
        assert_eq!(reply.error, None);
        assert_eq!(
            (
                reply.text.as_str(),
                reply.prompt_tokens,
                reply.completion_tokens
            ),
            ("pong", 7, 2)
        );
        assert!(request.starts_with("POST /v1/messages "));
        assert!(request.contains("anthropic-version: 2023-06-01"));
        assert!(request.contains(r#""system":"be brief""#));
        assert!(!request.contains(r#""role":"system""#));
        Ok(())
    }

    #[test]
    fn parse_responses_sse_accepts_no_space_data_prefix() -> anyhow::Result<()> {
        let sse = concat!(
            "event: response.output_text.delta\n",
            "data:{\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n",
            "event: response.completed\n",
            "data:{\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi there\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":2}}}\n"
        );
        let parsed = parse_responses_sse(sse)
            .ok_or_else(|| anyhow::anyhow!("must parse data:{{...}} without space"))?;
        assert_eq!(parsed, ("Hi there".to_string(), 5, 2));
        Ok(())
    }

    #[test]
    fn http_anthropic_omits_temperature_and_sets_thinking_when_effort_present() {
        let opts = LlmCallOptions {
            model: "http:claude-sonnet-5-6:low",
            temperature: 0.2,
            max_tokens: 1024,
            json_mode: true,
            ..Default::default()
        };
        let body = http_request_body(
            HttpForm::AnthropicMessages,
            "claude-sonnet-5-6:low",
            "sys",
            "hi",
            &opts,
        );
        assert!(
            body.get("temperature").is_none(),
            "temperature must be omitted when effort/thinking is sent: {body}"
        );
        assert_eq!(body["output_config"]["effort"], json!("low"));
        assert!(
            body.get("thinking").is_some(),
            "thinking block must be set with effort: {body}"
        );

        let openai =
            http_request_body(HttpForm::OpenAiChat, "ollama/qwen3:32b", "sys", "hi", &opts);
        assert_eq!(openai["model"], json!("ollama/qwen3:32b"));
        assert!(openai.get("reasoning_effort").is_none());
        assert_eq!(openai["response_format"]["type"], json!("json_object"));
    }

    #[test]
    fn parse_http_reply_falls_back_to_reasoning_content_when_content_empty() {
        let reply = json!({
            "choices": [{"message": {"content": "", "reasoning_content": "derived answer"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}
        });
        let (text, pt, ct, _) = parse_http_reply(HttpForm::OpenAiChat, &reply);
        assert_eq!((text.as_str(), pt, ct), ("derived answer", 3, 4));
    }

    #[tokio::test]
    async fn gateway_preserves_colon_tag_and_allows_quota_reached_in_200_text() -> anyhow::Result<()>
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let _url = overrides::set(
            "GATEWAY_URL",
            Some(&format!("http://{}", listener.local_addr()?)),
        );
        let _tok = overrides::set("GATEWAY_TOKEN", Some("gw-tok"));
        let _fb = overrides::set("FALLBACK_MODELS", Some("none"));
        let reply_body = r#"{"choices":[{"message":{"content":"Incident summary: quota reached on staging."}}],"usage":{"prompt_tokens":10,"completion_tokens":8}}"#;
        let server = async {
            let (mut socket, _) = listener.accept().await?;
            let mut buf = Vec::new();
            loop {
                let mut chunk = [0u8; 4096];
                let n = socket.read(&mut chunk).await?;
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).into_owned();
                let done = text
                    .split_once("\r\n\r\n")
                    .is_some_and(|(_, b)| serde_json::from_str::<Value>(b).is_ok());
                if done || n == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        reply_body.len()
                    );
                    socket.write_all(head.as_bytes()).await?;
                    socket.write_all(reply_body.as_bytes()).await?;
                    return anyhow::Ok(text);
                }
            }
        };
        let opts = LlmCallOptions {
            model: "gateway:ollama/qwen3:32b",
            json_mode: true,
            max_tokens: 1024,
            retries: 0,
            timeout_s: 10,
            ..Default::default()
        };
        let (rep, req) = tokio::join!(call_llm_async("summarize", opts, None), server);
        let req = req?;
        assert_eq!(
            rep.error, None,
            "must not reject 200 text mentioning quota reached"
        );
        assert!(rep.text.contains("quota reached"));
        assert!(
            req.contains(r#""model":"ollama/qwen3:32b""#),
            "colon tag mangled: {req}"
        );
        assert!(
            !req.contains(r#""reasoning_effort":"32b""#),
            "colon tag became effort: {req}"
        );
        assert!(
            req.contains(r#""response_format":{"type":"json_object"}"#),
            "json_mode dropped: {req}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn gateway_responses_forwards_max_output_tokens_json_mode_and_optional_reasoning()
    -> anyhow::Result<()> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let _url = overrides::set(
            "GATEWAY_URL",
            Some(&format!("http://{}", listener.local_addr()?)),
        );
        let _tok = overrides::set("GATEWAY_TOKEN", Some("gw-tok"));
        let _fb = overrides::set("FALLBACK_MODELS", Some("none"));
        let sse = "event: response.completed\ndata:{\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"{\\\"ok\\\":true}\"}]}],\"usage\":{\"input_tokens\":4,\"output_tokens\":3}}}\n";
        let server = async {
            let (mut socket, _) = listener.accept().await?;
            let mut buf = Vec::new();
            loop {
                let mut chunk = [0u8; 4096];
                let n = socket.read(&mut chunk).await?;
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).into_owned();
                let done = text
                    .split_once("\r\n\r\n")
                    .is_some_and(|(_, b)| serde_json::from_str::<Value>(b).is_ok());
                if done || n == 0 {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        sse.len()
                    );
                    socket.write_all(head.as_bytes()).await?;
                    socket.write_all(sse.as_bytes()).await?;
                    return anyhow::Ok(text);
                }
            }
        };
        let opts = LlmCallOptions {
            model: "gateway:openai-codex/gpt-6.3-astra",
            json_mode: true,
            max_tokens: 1500,
            retries: 0,
            timeout_s: 10,
            ..Default::default()
        };
        let (rep, req) = tokio::join!(call_llm_async("hi", opts, None), server);
        let req = req?;
        assert_eq!(rep.error, None, "rep={rep:?}");
        let (_, body_raw) = req
            .split_once("\r\n\r\n")
            .ok_or_else(|| anyhow::anyhow!("missing body"))?;
        let body: Value = serde_json::from_str(body_raw)?;
        assert_eq!(body["max_output_tokens"], json!(1500));
        assert_eq!(body["text"]["format"]["type"], json!("json_object"));
        assert!(
            body.get("reasoning").is_none(),
            "must not force reasoning when unrequested: {body}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn bare_model_id_rejected_when_openrouter_disallowed() {
        let _allow = overrides::set("ALLOW_OPENROUTER", None);
        let rep = call_llm_async(
            "hello",
            LlmCallOptions {
                model: "gpt-4o-mini",
                retries: 0,
                ..Default::default()
            },
            None,
        )
        .await;
        assert!(rep.text.is_empty());
        let err = rep.error.as_deref().unwrap_or("");
        assert!(
            err.contains("prefix") || err.contains("backend"),
            "expected clear provider-prefix error, got: {err}"
        );
    }
}
