//! Multimodal OpenRouter Decisions API client (`google/gemini-decision-2`) with
//! mandatory `PSIONIC_ALLOW_OPENROUTER` + `PSIONIC_DAILY_BUDGET_USD` enforcement and
//! automatic `$0` usage-pool fallback (`gateway:openai-codex/gpt-6.3-astra:low`).

use anyhow::{Result, anyhow};
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::llm::{
    DEFAULT_USAGE_POOL_FALLBACK, LlmCallOptions, UsageTag, call_llm_async, check_openrouter_gate,
    load_openrouter_key, parse_json_object,
};

pub const DEFAULT_DECISIONS_URL: &str = "https://openrouter.ai/api/alpha/decisions";
pub const DEFAULT_DECISION_MODEL: &str = "google/gemini-decision-2";

static DECISIONS_HTTP: Lazy<reqwest::Result<reqwest::Client>> = Lazy::new(|| {
    reqwest::Client::builder()
        .pool_max_idle_per_host(16)
        .timeout(Duration::from_secs(30))
        .build()
});

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DecisionQuestion {
    YesNo {
        ask: String,
        yes: Option<String>,
        no: Option<String>,
    },
    Choice {
        ask: String,
        options: BTreeMap<String, Option<String>>,
    },
    Score {
        ask: String,
        levels: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DecisionAnswer {
    YesNo {
        yes: bool,
        probability: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        level: usize,
        confidence: f64,
    },
}

impl DecisionAnswer {
    pub fn yes_prob(&self) -> Option<f64> {
        match self {
            DecisionAnswer::YesNo { probability, .. } => Some(*probability),
            _ => None,
        }
    }

    pub fn choice_label(&self) -> Option<&str> {
        match self {
            DecisionAnswer::Choice { choice, .. } => Some(choice.as_str()),
            _ => None,
        }
    }

    pub fn score_level(&self) -> Option<(usize, f64)> {
        match self {
            DecisionAnswer::Score { level, score, .. } => Some((*level, *score)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MediaPart {
    Text(String),
    ImageBase64 {
        mime: String,
        data_base64: String,
        media_resolution: Option<String>,
    },
    ImageUrl {
        url: String,
        media_resolution: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DecisionState {
    Text(String),
    Json(Value),
    Parts(Vec<MediaPart>),
}

impl DecisionState {
    pub fn to_wire_value(&self) -> Value {
        match self {
            DecisionState::Text(s) => Value::String(s.clone()),
            DecisionState::Json(v) => v.clone(),
            DecisionState::Parts(parts) => Value::Array(
                parts
                    .iter()
                    .map(|p| match p {
                        MediaPart::Text(t) => json!({ "type": "text", "text": t }),
                        MediaPart::ImageBase64 {
                            mime,
                            data_base64,
                            media_resolution,
                        } => {
                            let mut img = json!({
                                "url": format!("data:{mime};base64,{data_base64}")
                            });
                            if let Some(res) = media_resolution.as_deref().filter(|s| !s.is_empty())
                            {
                                img["detail"] = json!(res);
                            }
                            json!({ "type": "image_url", "image_url": img })
                        }
                        MediaPart::ImageUrl {
                            url,
                            media_resolution,
                        } => {
                            let mut img = json!({ "url": url });
                            if let Some(res) = media_resolution.as_deref().filter(|s| !s.is_empty())
                            {
                                img["detail"] = json!(res);
                            }
                            json!({ "type": "image_url", "image_url": img })
                        }
                    })
                    .collect(),
            ),
        }
    }

    pub fn to_fallback_prompt_text(&self) -> String {
        match self {
            DecisionState::Text(s) => s.clone(),
            DecisionState::Json(v) => serde_json::to_string_pretty(v).unwrap_or_default(),
            DecisionState::Parts(parts) => {
                let mut out = Vec::new();
                let mut img_count = 0usize;
                for p in parts {
                    match p {
                        MediaPart::Text(t) => out.push(t.clone()),
                        MediaPart::ImageBase64 { .. } | MediaPart::ImageUrl { .. } => {
                            img_count += 1;
                            out.push(format!("[image #{img_count} attached]"));
                        }
                    }
                }
                out.join("\n")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecisionsConfig {
    pub endpoint: String,
    pub model: String,
    pub fallback_model: String,
    pub timeout_ms: u64,
}

impl Default for DecisionsConfig {
    fn default() -> Self {
        let endpoint = crate::env::var("DECISIONS_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_DECISIONS_URL.to_string());
        let model = crate::env::var("DECISION_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_DECISION_MODEL.to_string());
        let fallback_model = crate::env::var("DECISION_FALLBACK_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_USAGE_POOL_FALLBACK.to_string());
        Self {
            endpoint,
            model,
            fallback_model,
            timeout_ms: 15_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionReply {
    pub answers: BTreeMap<String, DecisionAnswer>,
    pub backend: String,
    pub model: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cost_usd: f64,
    pub elapsed_ms: f64,
    pub fallback_used: bool,
    pub fallback_reason: Option<String>,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait DecisionsTransport: Send + Sync {
    fn post_decisions(
        &self,
        endpoint: &str,
        api_key: &str,
        body: Value,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<Value>>;
}

/// Answer JSON, model, prompt tokens, completion tokens, cost in USD.
pub type FallbackOutput = (Value, String, i64, i64, f64);

pub trait FallbackTransport: Send + Sync {
    fn decide_fallback<'a>(
        &'a self,
        fallback_model: &'a str,
        state: &'a DecisionState,
        questions: &'a BTreeMap<String, DecisionQuestion>,
        timeout: Duration,
        usage: Option<&'a UsageTag<'a>>,
    ) -> BoxFuture<'a, Result<FallbackOutput>>;

    /// Return `true` when `decide_fallback` already records its own `usage_events` row.
    fn records_usage(&self) -> bool {
        false
    }
}

pub struct HttpDecisionsTransport;

impl DecisionsTransport for HttpDecisionsTransport {
    fn post_decisions(
        &self,
        endpoint: &str,
        api_key: &str,
        body: Value,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<Value>> {
        let endpoint = endpoint.to_string();
        let api_key = api_key.to_string();
        Box::pin(async move {
            let client = DECISIONS_HTTP
                .as_ref()
                .map_err(|e| anyhow!("decisions HTTP client build failed: {e}"))?;
            let resp = client
                .post(&endpoint)
                .timeout(timeout)
                .bearer_auth(&api_key)
                .header("X-Title", "Psionic")
                .json(&body)
                .send()
                .await
                .map_err(|e| anyhow!("decisions HTTP error: {e}"))?;
            let status = resp.status();
            let raw = resp
                .text()
                .await
                .map_err(|e| anyhow!("decisions body read error: {e}"))?;
            if !status.is_success() {
                let snippet: String = raw.chars().take(240).collect();
                return Err(anyhow!("decisions HTTP {}: {}", status.as_u16(), snippet));
            }
            serde_json::from_str::<Value>(&raw)
                .map_err(|e| anyhow!("decisions JSON decode error: {e}"))
        })
    }
}

pub struct GatewayFallbackTransport;

impl FallbackTransport for GatewayFallbackTransport {
    fn records_usage(&self) -> bool {
        true
    }

    fn decide_fallback<'a>(
        &'a self,
        fallback_model: &'a str,
        state: &'a DecisionState,
        questions: &'a BTreeMap<String, DecisionQuestion>,
        timeout: Duration,
        usage: Option<&'a UsageTag<'a>>,
    ) -> BoxFuture<'a, Result<FallbackOutput>> {
        Box::pin(async move {
            let q_json = build_questions_wire(questions)?;
            let prompt = format!(
                "Evaluate the input state against every question key and output ONLY a JSON object with shape {{\"answers\": {{<key>: ...}}}}.\n\
                 Rules:\n\
                 - For type \"noul\", return {{\"noul\": <float 0.0..1.0>}}.\n\
                 - For type \"choice\", return {{\"choice\": \"<exact option key>\", \"confidence\": <float 0.0..1.0>}}.\n\
                 - For type \"score\", return {{\"score\": <float 0.0..(N-1)>, \"confidence\": <float 0.0..1.0>}}.\n\n\
                 STATE:\n{}\n\nQUESTIONS:\n{}",
                state.to_fallback_prompt_text(),
                serde_json::to_string_pretty(&Value::Object(q_json)).unwrap_or_default()
            );
            let opts = LlmCallOptions {
                model: fallback_model,
                system_prompt: Some(
                    "You are a calibrated structured decision engine. Output ONLY valid JSON.",
                ),
                temperature: 0.0,
                max_tokens: 1024,
                json_mode: true,
                timeout_s: timeout.as_secs().max(10),
                retries: 1,
            };
            let rep = call_llm_async(&prompt, opts, usage).await;
            if let Some(err) = rep.error {
                return Err(anyhow!("decision fallback failed: {err}"));
            }
            let obj = Value::Object(parse_json_object(&rep.text));
            Ok((
                obj,
                rep.model,
                rep.prompt_tokens,
                rep.completion_tokens,
                rep.cost_usd,
            ))
        })
    }
}

pub fn build_questions_wire(
    questions: &BTreeMap<String, DecisionQuestion>,
) -> Result<Map<String, Value>> {
    if questions.is_empty() {
        return Err(anyhow!("decisions request needs at least 1 question"));
    }
    if questions.len() > 1000 {
        return Err(anyhow!("decisions request supports at most 1000 questions"));
    }
    let mut out = Map::new();
    for (key, q) in questions {
        let body = match q {
            DecisionQuestion::YesNo { ask, yes, no } => {
                if ask.trim().is_empty() {
                    return Err(anyhow!("decision question \"{key}\" has empty text"));
                }
                match (
                    yes.as_deref().filter(|s| !s.is_empty()),
                    no.as_deref().filter(|s| !s.is_empty()),
                ) {
                    (Some(y), Some(n)) => json!({
                        "type": "noul",
                        "instructions": ask,
                        "criteria": { "true": y, "false": n }
                    }),
                    _ => json!({ "type": "noul", "instructions": ask }),
                }
            }
            DecisionQuestion::Choice { ask, options } => {
                if ask.trim().is_empty() {
                    return Err(anyhow!("decision question \"{key}\" has empty text"));
                }
                if options.len() < 2 || options.len() > 255 {
                    return Err(anyhow!(
                        "decision question \"{key}\" needs 2 to 255 options"
                    ));
                }
                let mut criteria = Map::new();
                for (k, v) in options {
                    criteria.insert(
                        k.clone(),
                        v.as_ref().map(|s| json!(s)).unwrap_or(Value::Null),
                    );
                }
                json!({
                    "type": "choice",
                    "instructions": ask,
                    "criteria": criteria
                })
            }
            DecisionQuestion::Score { ask, levels } => {
                if ask.trim().is_empty() {
                    return Err(anyhow!("decision question \"{key}\" has empty text"));
                }
                if levels.len() < 2 || levels.len() > 10 {
                    return Err(anyhow!("decision question \"{key}\" needs 2 to 10 levels"));
                }
                json!({
                    "type": "score",
                    "instructions": ask,
                    "criteria": levels
                })
            }
        };
        out.insert(key.clone(), body);
    }
    Ok(out)
}

fn is_unit(n: f64) -> bool {
    n.is_finite() && (0.0..=1.0).contains(&n)
}

pub fn parse_decision_answers(
    questions: &BTreeMap<String, DecisionQuestion>,
    payload: &Value,
) -> Result<BTreeMap<String, DecisionAnswer>> {
    let answers = payload
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("decisions response missing answers object"))?;
    let mut out = BTreeMap::new();
    for (key, q) in questions {
        let a = answers
            .get(key)
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("decisions response missing answer for \"{key}\""))?;
        match q {
            DecisionQuestion::YesNo { .. } => {
                let noul = a
                    .get("noul")
                    .and_then(Value::as_f64)
                    .filter(|&v| is_unit(v))
                    .ok_or_else(|| {
                        anyhow!("decisions answer \"{key}\": noul out of [0,1] range")
                    })?;
                out.insert(
                    key.clone(),
                    DecisionAnswer::YesNo {
                        yes: noul >= 0.5,
                        probability: noul,
                    },
                );
            }
            DecisionQuestion::Choice { options, .. } => {
                let choice = a.get("choice").and_then(Value::as_str).unwrap_or("");
                if !options.contains_key(choice) {
                    return Err(anyhow!(
                        "decisions answer \"{key}\": choice \"{choice}\" was not offered"
                    ));
                }
                let confidence = a
                    .get("confidence")
                    .and_then(Value::as_f64)
                    .filter(|&v| is_unit(v))
                    .ok_or_else(|| {
                        anyhow!("decisions answer \"{key}\": confidence out of [0,1] range")
                    })?;
                let mut probabilities = BTreeMap::new();
                if let Some(raw_probs) = a.get("probabilities").and_then(Value::as_object) {
                    for label in options.keys() {
                        if let Some(p) = raw_probs.get(label).and_then(Value::as_f64)
                            && is_unit(p)
                        {
                            probabilities.insert(label.clone(), p);
                        }
                    }
                }
                out.insert(
                    key.clone(),
                    DecisionAnswer::Choice {
                        choice: choice.to_string(),
                        confidence,
                        probabilities,
                    },
                );
            }
            DecisionQuestion::Score { levels, .. } => {
                let top = (levels.len() - 1) as f64;
                let score = a
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|&v| v.is_finite() && (0.0..=top).contains(&v))
                    .ok_or_else(|| anyhow!("decisions answer \"{key}\": score out of range"))?;
                let confidence = a
                    .get("confidence")
                    .and_then(Value::as_f64)
                    .filter(|&v| is_unit(v))
                    .ok_or_else(|| {
                        anyhow!("decisions answer \"{key}\": confidence out of [0,1] range")
                    })?;
                out.insert(
                    key.clone(),
                    DecisionAnswer::Score {
                        score,
                        level: score.round() as usize,
                        confidence,
                    },
                );
            }
        }
    }
    Ok(out)
}

pub struct DecisionsClient {
    config: DecisionsConfig,
    transport: Arc<dyn DecisionsTransport>,
    fallback: Arc<dyn FallbackTransport>,
    api_key_override: Option<String>,
    allow_openrouter_override: Option<bool>,
    daily_cap_override: Option<f64>,
}

impl DecisionsClient {
    pub fn new(config: DecisionsConfig) -> Self {
        Self {
            config,
            transport: Arc::new(HttpDecisionsTransport),
            fallback: Arc::new(GatewayFallbackTransport),
            api_key_override: None,
            allow_openrouter_override: None,
            daily_cap_override: None,
        }
    }

    pub fn with_transports(
        config: DecisionsConfig,
        transport: Arc<dyn DecisionsTransport>,
        fallback: Arc<dyn FallbackTransport>,
    ) -> Self {
        Self {
            config,
            transport,
            fallback,
            api_key_override: None,
            allow_openrouter_override: None,
            daily_cap_override: None,
        }
    }

    pub fn with_api_key_override(mut self, key: impl Into<String>) -> Self {
        self.api_key_override = Some(key.into());
        self
    }

    pub fn with_allow_openrouter_override(mut self, allow: bool) -> Self {
        self.allow_openrouter_override = Some(allow);
        self
    }

    pub fn with_daily_cap_override(mut self, cap_usd: f64) -> Self {
        self.daily_cap_override = Some(cap_usd);
        self
    }

    pub async fn decide(
        &self,
        state: &DecisionState,
        questions: &BTreeMap<String, DecisionQuestion>,
        usage: Option<&UsageTag<'_>>,
    ) -> Result<DecisionReply> {
        let t0 = Instant::now();
        let questions_wire = build_questions_wire(questions)?;
        let timeout = Duration::from_millis(self.config.timeout_ms.max(1000));

        // 1. Mandatory OpenRouter allow + budget gate before any network attempt.
        let gate_res = match self.allow_openrouter_override {
            Some(false) => Err(crate::legacy::OPENROUTER_DISABLED_MSG.to_string()),
            Some(true) => check_budget_only(usage, self.daily_cap_override),
            None => check_openrouter_gate(usage),
        };

        let fallback_reason: Option<String>;

        match gate_res {
            Ok(()) => {
                let key = self
                    .api_key_override
                    .clone()
                    .unwrap_or_else(load_openrouter_key);
                if key.trim().is_empty() {
                    fallback_reason = Some("OPENROUTER_API_KEY not configured".to_string());
                } else {
                    let body = json!({
                        "model": self.config.model,
                        "state": state.to_wire_value(),
                        "questions": Value::Object(questions_wire),
                    });
                    match self
                        .transport
                        .post_decisions(&self.config.endpoint, &key, body, timeout)
                        .await
                    {
                        Ok(raw) => match parse_decision_answers(questions, &raw) {
                            Ok(answers) => {
                                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                let input_tokens = raw
                                    .pointer("/usage/input_tokens")
                                    .or_else(|| raw.pointer("/usage/prompt_tokens"))
                                    .and_then(Value::as_i64)
                                    .unwrap_or(0);
                                let output_tokens = raw
                                    .pointer("/usage/output_tokens")
                                    .or_else(|| raw.pointer("/usage/completion_tokens"))
                                    .and_then(Value::as_i64)
                                    .unwrap_or(0);
                                let cost_usd = raw
                                    .pointer("/usage/cost")
                                    .and_then(Value::as_f64)
                                    .unwrap_or_else(|| (input_tokens as f64) * 0.10 / 1_000_000.0);
                                let actual_model = raw
                                    .get("model")
                                    .and_then(Value::as_str)
                                    .unwrap_or(&self.config.model)
                                    .to_string();
                                if let Some(u) = usage {
                                    let _ = u.store.record_usage(
                                        u.operation,
                                        "openrouter-decisions",
                                        &actual_model,
                                        input_tokens,
                                        output_tokens,
                                        cost_usd,
                                        elapsed_ms,
                                        u.hub,
                                        u.session_id,
                                        u.profile_id,
                                        None,
                                    );
                                }
                                return Ok(DecisionReply {
                                    answers,
                                    backend: "openrouter-decisions".to_string(),
                                    model: actual_model,
                                    input_tokens,
                                    output_tokens,
                                    cost_usd,
                                    elapsed_ms,
                                    fallback_used: false,
                                    fallback_reason: None,
                                });
                            }
                            Err(parse_err) => {
                                let msg = format!("primary parse failed: {parse_err}");
                                let parse_cost = raw
                                    .pointer("/usage/cost")
                                    .and_then(|v| v.as_f64())
                                    .unwrap_or(0.0);
                                record_decision_error(
                                    usage,
                                    &self.config.model,
                                    t0,
                                    parse_cost,
                                    &msg,
                                );
                                fallback_reason = Some(msg);
                            }
                        },
                        Err(net_err) => {
                            let msg = format!("{net_err}");
                            record_decision_error(usage, &self.config.model, t0, 0.0, &msg);
                            fallback_reason = Some(msg);
                        }
                    }
                }
            }
            Err(reason) => {
                fallback_reason = Some(reason);
            }
        }

        // 2. Automatic failover to $0 usage-pool gateway fallback.
        let (fb_json, fb_model, pt, ct, cost_usd) = self
            .fallback
            .decide_fallback(
                &self.config.fallback_model,
                state,
                questions,
                timeout,
                usage,
            )
            .await?;
        let answers = parse_decision_answers(questions, &fb_json)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !self.fallback.records_usage()
            && let Some(u) = usage
        {
            let _ = u.store.record_usage(
                u.operation,
                "decisions-fallback",
                &fb_model,
                pt,
                ct,
                cost_usd,
                elapsed_ms,
                u.hub,
                u.session_id,
                u.profile_id,
                None,
            );
        }
        Ok(DecisionReply {
            answers,
            backend: "decisions-fallback".to_string(),
            model: fb_model,
            input_tokens: pt,
            output_tokens: ct,
            cost_usd,
            elapsed_ms,
            fallback_used: true,
            fallback_reason,
        })
    }
}

fn check_budget_only(
    usage: Option<&UsageTag<'_>>,
    cap_override: Option<f64>,
) -> std::result::Result<(), String> {
    crate::llm::check_daily_budget(usage, cap_override)
}

fn record_decision_error(
    usage: Option<&UsageTag<'_>>,
    model: &str,
    t0: Instant,
    cost_usd: f64,
    err_msg: &str,
) {
    if let Some(u) = usage {
        let _ = u.store.record_usage(
            u.operation,
            "openrouter-decisions",
            model,
            0,
            0,
            cost_usd,
            t0.elapsed().as_secs_f64() * 1000.0,
            u.hub,
            u.session_id,
            u.profile_id,
            Some(err_msg),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::UnifiedMemoryStore;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;

    struct MockDecisions {
        calls: Arc<AtomicUsize>,
        response: std::result::Result<Value, String>,
    }

    impl DecisionsTransport for MockDecisions {
        fn post_decisions(
            &self,
            _endpoint: &str,
            _api_key: &str,
            _body: Value,
            _timeout: Duration,
        ) -> BoxFuture<'_, Result<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let res = self.response.clone();
            Box::pin(async move { res.map_err(|e| anyhow!(e)) })
        }
    }

    struct MockFallback {
        calls: Arc<AtomicUsize>,
        response: Value,
    }

    impl FallbackTransport for MockFallback {
        fn decide_fallback<'a>(
            &'a self,
            fallback_model: &'a str,
            _state: &'a DecisionState,
            _questions: &'a BTreeMap<String, DecisionQuestion>,
            _timeout: Duration,
            _usage: Option<&'a UsageTag<'a>>,
        ) -> BoxFuture<'a, Result<FallbackOutput>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let resp = self.response.clone();
            let model = fallback_model.to_string();
            Box::pin(async move { Ok((resp, model, 120, 24, 0.0)) })
        }
    }

    fn sample_questions() -> BTreeMap<String, DecisionQuestion> {
        let mut q = BTreeMap::new();
        q.insert(
            "is_raw".to_string(),
            DecisionQuestion::YesNo {
                ask: "Is this raw camera footage?".to_string(),
                yes: Some("Raw camera clip".to_string()),
                no: Some("Draft export or screen recording".to_string()),
            },
        );
        let mut opts = BTreeMap::new();
        opts.insert(
            "talking-head".to_string(),
            Some("Speaker facing camera".to_string()),
        );
        opts.insert(
            "b-roll".to_string(),
            Some("Supplemental scenic/action shot".to_string()),
        );
        q.insert(
            "shot_type".to_string(),
            DecisionQuestion::Choice {
                ask: "Primary shot type".to_string(),
                options: opts,
            },
        );
        q.insert(
            "usability".to_string(),
            DecisionQuestion::Score {
                ask: "B-roll usability rating".to_string(),
                levels: vec![
                    "unusable".into(),
                    "poor".into(),
                    "fair".into(),
                    "good".into(),
                    "excellent".into(),
                ],
            },
        );
        q
    }

    #[test]
    fn serializes_multimodal_parts_and_questions() -> Result<()> {
        let st = DecisionState::Parts(vec![
            MediaPart::Text("Clip frames".into()),
            MediaPart::ImageBase64 {
                mime: "image/jpeg".into(),
                data_base64: "AAAA".into(),
                media_resolution: Some("low".into()),
            },
        ]);
        let wire = st.to_wire_value();
        assert_eq!(wire.as_array().map(Vec::len), Some(2));
        assert_eq!(wire[1]["image_url"]["detail"], "low");
        let q = build_questions_wire(&sample_questions())?;
        assert_eq!(q["is_raw"]["type"], "noul");
        assert_eq!(q["shot_type"]["type"], "choice");
        assert_eq!(q["usability"]["type"], "score");
        Ok(())
    }

    #[test]
    fn rejects_invalid_choice_and_out_of_range_noul() {
        let q = sample_questions();
        let bad = json!({
            "answers": {
                "is_raw": { "noul": 1.4 },
                "shot_type": { "choice": "talking-head", "confidence": 0.9 },
                "usability": { "score": 3.0, "confidence": 0.8 }
            }
        });
        assert!(parse_decision_answers(&q, &bad).is_err());

        let bad_choice = json!({
            "answers": {
                "is_raw": { "noul": 0.9 },
                "shot_type": { "choice": "unknown-label", "confidence": 0.9 },
                "usability": { "score": 3.0, "confidence": 0.8 }
            }
        });
        assert!(parse_decision_answers(&q, &bad_choice).is_err());
    }

    #[tokio::test]
    async fn blocks_openrouter_when_disallowed_and_uses_zero_cost_fallback() -> Result<()> {
        let td = tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let fb_calls = Arc::new(AtomicUsize::new(0));
        let ok_json = json!({
            "answers": {
                "is_raw": { "noul": 0.92 },
                "shot_type": { "choice": "b-roll", "confidence": 0.88 },
                "usability": { "score": 3.4, "confidence": 0.81 }
            }
        });
        let client = DecisionsClient::with_transports(
            DecisionsConfig::default(),
            Arc::new(MockDecisions {
                calls: primary_calls.clone(),
                response: Ok(ok_json.clone()),
            }),
            Arc::new(MockFallback {
                calls: fb_calls.clone(),
                response: ok_json,
            }),
        )
        .with_api_key_override("test-key")
        .with_allow_openrouter_override(false);

        let usage = UsageTag {
            store: &store,
            operation: "footage_tag",
            hub: None,
            session_id: "s1",
            profile_id: "omb-footage",
        };
        let rep = client
            .decide(
                &DecisionState::Text("test".into()),
                &sample_questions(),
                Some(&usage),
            )
            .await?;
        assert_eq!(primary_calls.load(Ordering::SeqCst), 0);
        assert_eq!(fb_calls.load(Ordering::SeqCst), 1);
        assert!(rep.fallback_used);
        assert_eq!(rep.cost_usd, 0.0);
        assert_eq!(rep.answers["shot_type"].choice_label(), Some("b-roll"));
        Ok(())
    }

    #[tokio::test]
    async fn fails_over_on_http_429_and_logs_both_usage_events() -> Result<()> {
        let td = tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let fb_calls = Arc::new(AtomicUsize::new(0));
        let fb_json = json!({
            "answers": {
                "is_raw": { "noul": 0.12 },
                "shot_type": { "choice": "talking-head", "confidence": 0.91 },
                "usability": { "score": 2.0, "confidence": 0.75 }
            }
        });
        let client = DecisionsClient::with_transports(
            DecisionsConfig::default(),
            Arc::new(MockDecisions {
                calls: primary_calls.clone(),
                response: Err("decisions HTTP 429: rate limit".into()),
            }),
            Arc::new(MockFallback {
                calls: fb_calls.clone(),
                response: fb_json,
            }),
        )
        .with_api_key_override("test-key")
        .with_allow_openrouter_override(true)
        .with_daily_cap_override(1.00);

        let usage = UsageTag {
            store: &store,
            operation: "ingest_gate",
            hub: None,
            session_id: "s2",
            profile_id: "omb-footage",
        };
        let rep = client
            .decide(
                &DecisionState::Text("export v3.mp4".into()),
                &sample_questions(),
                Some(&usage),
            )
            .await?;
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fb_calls.load(Ordering::SeqCst), 1);
        assert!(rep.fallback_used);
        assert!(rep.fallback_reason.as_deref().unwrap_or("").contains("429"));
        let st = store.stats();
        assert_eq!(st["usage_events"], 2);
        Ok(())
    }

    #[tokio::test]
    async fn enforces_daily_budget_cap_and_records_exact_cost() -> Result<()> {
        let td = tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let fb_calls = Arc::new(AtomicUsize::new(0));
        let ok_primary = json!({
            "model": "google/gemini-decision-2",
            "answers": {
                "is_raw": { "noul": 0.97 },
                "shot_type": { "choice": "b-roll", "confidence": 0.95 },
                "usability": { "score": 3.8, "confidence": 0.90 }
            },
            "usage": { "input_tokens": 2200, "output_tokens": 0, "cost": 0.00022 }
        });
        let client = DecisionsClient::with_transports(
            DecisionsConfig::default(),
            Arc::new(MockDecisions {
                calls: primary_calls.clone(),
                response: Ok(ok_primary.clone()),
            }),
            Arc::new(MockFallback {
                calls: fb_calls.clone(),
                response: ok_primary,
            }),
        )
        .with_api_key_override("test-key")
        .with_allow_openrouter_override(true)
        .with_daily_cap_override(0.001);

        let usage = UsageTag {
            store: &store,
            operation: "footage_tag",
            hub: None,
            session_id: "s3",
            profile_id: "omb-footage",
        };
        // Call 1 succeeds on primary ($0.00022 < $0.001)
        let r1 = client
            .decide(
                &DecisionState::Text("clip 1".into()),
                &sample_questions(),
                Some(&usage),
            )
            .await?;
        assert!(!r1.fallback_used);
        assert!((r1.cost_usd - 0.00022).abs() < 1e-9);
        assert_eq!(r1.input_tokens, 2200);
        assert_eq!(r1.output_tokens, 0);

        // Exhaust cap explicitly -> Call 2 must bypass primary and hit $0 fallback
        store.record_usage(
            "seed",
            "openrouter-decisions",
            "m",
            10,
            0,
            0.002,
            5.0,
            None,
            "s3",
            "omb-footage",
            None,
        )?;
        let r2 = client
            .decide(
                &DecisionState::Text("clip 2".into()),
                &sample_questions(),
                Some(&usage),
            )
            .await?;
        assert!(r2.fallback_used);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        assert_eq!(fb_calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn records_parse_error_cost_and_blocks_none_usage_with_zero_cap() -> Result<()> {
        let td = tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let primary_calls = Arc::new(AtomicUsize::new(0));
        let fb_calls = Arc::new(AtomicUsize::new(0));
        let bad_primary = json!({
            "answers": { "is_raw": { "noul": 9.9 } },
            "usage": { "cost": 0.00042 }
        });
        let ok_fb = json!({
            "answers": {
                "is_raw": { "noul": 0.5 },
                "shot_type": { "choice": "b-roll", "confidence": 0.8 },
                "usability": { "score": 2.0, "confidence": 0.8 }
            }
        });
        let client = DecisionsClient::with_transports(
            DecisionsConfig::default(),
            Arc::new(MockDecisions {
                calls: primary_calls.clone(),
                response: Ok(bad_primary),
            }),
            Arc::new(MockFallback {
                calls: fb_calls.clone(),
                response: ok_fb.clone(),
            }),
        )
        .with_api_key_override("test-key")
        .with_allow_openrouter_override(true)
        .with_daily_cap_override(1.0);

        let usage = UsageTag {
            store: &store,
            operation: "footage_tag",
            hub: Some("hub-a"),
            session_id: "s4",
            profile_id: "omb-footage",
        };
        let rep = client
            .decide(
                &DecisionState::Text("clip".into()),
                &sample_questions(),
                Some(&usage),
            )
            .await?;
        assert!(rep.fallback_used);
        assert!((store.daily_spend_usd(None, None) - 0.00042).abs() < 1e-9);

        let zero_client = DecisionsClient::with_transports(
            DecisionsConfig::default(),
            Arc::new(MockDecisions {
                calls: primary_calls.clone(),
                response: Ok(ok_fb.clone()),
            }),
            Arc::new(MockFallback {
                calls: fb_calls.clone(),
                response: ok_fb,
            }),
        )
        .with_api_key_override("test-key")
        .with_allow_openrouter_override(true)
        .with_daily_cap_override(0.0);
        let rep2 = zero_client
            .decide(
                &DecisionState::Text("clip".into()),
                &sample_questions(),
                None,
            )
            .await?;
        assert!(rep2.fallback_used);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        Ok(())
    }
}
