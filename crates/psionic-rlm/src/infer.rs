//! Claude Messages client for the local auth gateway.
use std::{
    net::IpAddr,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use futures::future::BoxFuture;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use ureq::http::Uri;

use crate::types::{Result, RlmError, SubModelProvider, SubModelReply, SubModelRequest, Usage};

pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:4010";
pub const DEFAULT_SUB_MODEL: &str = "claude-haiku-5-5";
pub const TOKEN_ENV: &str = "PSIONIC_GATEWAY_TOKEN";
const URL_ENV: &str = "PSIONIC_GATEWAY_URL";
const MAX_ATTEMPTS: u32 = 5;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_SUB_MAX_TOKENS: u32 = 4096;
const MAX_REPLY_BYTES: u64 = 32 * 1024 * 1024;
const REPLY_TOOL: &str = "reply";
/// Without a system prompt the gateway's own product identity shows through.
const DEFAULT_SUB_SYSTEM: &str = "You process text for another program. Do exactly what the prompt asks, \
using only what it contains, and return just the answer. You have no name or product identity.";

/// Talks only to a loopback gateway and only to `claude-` models; there is no fallback provider.
#[derive(Clone)]
pub struct BrokerSubModelProvider {
    agent: ureq::Agent,
    url: String,
    token: Option<String>,
    default_model: String,
    backoff: Duration,
    meter: Option<mpsc::UnboundedSender<Usage>>,
}

/// Counts every reply the gateway sent, including those whose caller had already given up.
pub struct Meter(mpsc::UnboundedReceiver<Usage>);

impl Meter {
    /// Waits for requests still in flight. Every clone of the metered provider must be dropped
    /// first; the request timeout then bounds the wait.
    pub async fn total(mut self) -> Usage {
        let mut total = Usage::default();
        while let Some(usage) = self.0.recv().await {
            total.add(&usage);
        }
        total
    }
}

struct Failure {
    retry: bool,
    message: String,
}

impl BrokerSubModelProvider {
    pub fn from_env() -> Result<Self> {
        let base = std::env::var(URL_ENV).unwrap_or_else(|_| DEFAULT_BASE_URL.to_owned());
        let mut provider = Self::new(&base, DEFAULT_SUB_MODEL)?;
        provider.token = std::env::var(TOKEN_ENV).ok().filter(|t| !t.is_empty());
        Ok(provider)
    }

    pub fn new(base_url: &str, default_model: &str) -> Result<Self> {
        require_loopback(base_url)?;
        // Env proxies and redirects would both carry the request off loopback.
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_global(Some(REQUEST_TIMEOUT))
            .build()
            .new_agent();
        Ok(Self {
            agent,
            url: messages_url(base_url),
            token: None,
            default_model: claude_model(default_model)?,
            backoff: Duration::from_secs(1),
            meter: None,
        })
    }

    pub fn metered(mut self) -> (Self, Meter) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.meter = Some(sender);
        (self, Meter(receiver))
    }

    /// First retry delay; each further retry doubles it.
    pub fn with_backoff(mut self, backoff: Duration) -> Self {
        self.backoff = backoff;
        self
    }

    /// Raw Messages call. `body.model` is checked and normalised.
    pub fn messages(&self, mut body: Value) -> BoxFuture<'static, Result<Value>> {
        let this = self.clone();
        Box::pin(async move {
            let model = claude_model(body["model"].as_str().unwrap_or_default())?;
            body["model"] = Value::String(model);
            let payload = serde_json::to_vec(&body)?;
            drop(body);
            this.send(payload).await
        })
    }

    async fn send(self, payload: Vec<u8>) -> Result<Value> {
        let payload = std::sync::Arc::new(payload);
        let mut attempt = 0;
        loop {
            let (this, bytes) = (self.clone(), payload.clone());
            // One blocking task per attempt: dropping this future cancels the remaining retries.
            let outcome = tokio::task::spawn_blocking(move || this.post(&bytes))
                .await
                .map_err(|e| RlmError::Infer(format!("request task failed: {e}")))?;
            attempt += 1;
            match outcome {
                Ok(value) => return Ok(value),
                Err(f) if f.retry && attempt < MAX_ATTEMPTS => {
                    tokio::time::sleep(jittered(self.backoff * 2u32.pow(attempt - 1))).await;
                }
                Err(f) => {
                    return Err(RlmError::Infer(format!(
                        "{} (attempt {attempt})",
                        f.message
                    )));
                }
            }
        }
    }

    fn post(&self, payload: &[u8]) -> std::result::Result<Value, Failure> {
        let transport = |e: ureq::Error| Failure {
            retry: true,
            message: format!("transport: {e}"),
        };
        let mut request = self
            .agent
            .post(&self.url)
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        let mut response = request.send(payload).map_err(transport)?;
        let status = response.status().as_u16();
        let text = response
            .body_mut()
            .with_config()
            .limit(MAX_REPLY_BYTES)
            .read_to_string()
            .map_err(transport)?;
        if status != 200 {
            return Err(Failure {
                retry: status == 429 || (status >= 500 && !wraps_client_error(&text)),
                message: format!(
                    "HTTP {status}: {}",
                    text.chars().take(500).collect::<String>()
                ),
            });
        }
        let reply = serde_json::from_str(&text).map_err(|e| Failure {
            retry: false,
            message: format!("gateway returned invalid JSON: {e}"),
        })?;
        if let Some(meter) = &self.meter {
            // Fails only when nobody is counting any more.
            let _ = meter.send(usage_of(&reply));
        }
        Ok(reply)
    }
}

impl SubModelProvider for BrokerSubModelProvider {
    fn run(&self, request: SubModelRequest) -> BoxFuture<'static, Result<SubModelReply>> {
        let this = self.clone();
        Box::pin(async move {
            let structured = request.json || request.schema.is_some();
            let mut body = json!({
                "model": request.model.as_deref().unwrap_or(&this.default_model),
                "max_tokens": request.max_tokens.unwrap_or(DEFAULT_SUB_MAX_TOKENS),
                "system": request.system.as_deref().unwrap_or(DEFAULT_SUB_SYSTEM),
                "messages": [{"role": "user", "content": request.prompt}],
            });
            // Tool inputs must be objects, so any other root schema travels under `value`.
            let mut wrapped = false;
            if structured {
                let mut schema = request.schema.unwrap_or_else(|| json!({"type": "object"}));
                if !schema.is_object() {
                    return Err(RlmError::Invalid("schema must be a JSON object".into()));
                }
                if schema["type"] != "object" {
                    wrapped = true;
                    schema = wrap_schema(schema);
                }
                body["tools"] = json!([{
                    "name": REPLY_TOOL,
                    "description": "Return the answer.",
                    "input_schema": schema,
                }]);
                body["tool_choice"] = json!({"type": "tool", "name": REPLY_TOOL});
            }
            let mut reply = this.messages(body).await?;
            let usage = usage_of(&reply);
            if !structured {
                return Ok(SubModelReply {
                    text: text_of(&reply["content"]),
                    json: None,
                    usage,
                });
            }
            let unusable = |message: &str| RlmError::InferBilled {
                message: message.into(),
                usage: usage.clone(),
            };
            if reply["stop_reason"] == "max_tokens" {
                return Err(unusable("structured reply was cut off; raise maxTokens"));
            }
            let input = reply["content"]
                .as_array_mut()
                .and_then(|blocks| blocks.iter_mut().find(|b| b["type"] == "tool_use"))
                .map(|block| block["input"].take())
                .ok_or_else(|| unusable("model returned no structured reply"))?;
            let value = if wrapped {
                input
                    .get("value")
                    .cloned()
                    .ok_or_else(|| unusable("structured reply lacks `value`"))?
            } else {
                input
            };
            Ok(SubModelReply {
                text: value.to_string(),
                json: Some(value),
                usage,
            })
        })
    }
}

/// Accepts a base URL with or without the `/v1` that other clients want in it.
fn messages_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    format!("{}/v1/messages", base.strip_suffix("/v1").unwrap_or(base))
}

/// The gateway reports an upstream 4xx as its own 5xx whose message starts with the real status.
/// True when that status is one a retry cannot change.
fn wraps_client_error(body: &str) -> bool {
    let parsed: Value = serde_json::from_str(body).unwrap_or_default();
    let status: Option<u16> = parsed["error"]["message"]
        .as_str()
        .and_then(|m| m.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|digits| digits.parse().ok());
    match status {
        Some(408 | 409 | 429) => false,
        Some(400..=499) => true,
        _ => body.contains("invalid_request_error"),
    }
}

/// Puts `schema` under `value`, keeping its local references resolvable from the new root.
fn wrap_schema(mut schema: Value) -> Value {
    rebase_refs(&mut schema);
    let mut wrapper = json!({"type": "object", "properties": {}, "required": ["value"]});
    for key in ["$defs", "definitions"] {
        if let Some(defs) = schema.as_object_mut().and_then(|s| s.shift_remove(key)) {
            wrapper[key] = defs;
        }
    }
    wrapper["properties"]["value"] = schema;
    wrapper
}

fn rebase_refs(node: &mut Value) {
    match node {
        Value::Object(map) => {
            for (key, child) in map {
                match child {
                    Value::String(target) if key == "$ref" => {
                        let hoisted =
                            target.starts_with("#/$defs/") || target.starts_with("#/definitions/");
                        if !hoisted && (target == "#" || target.starts_with("#/")) {
                            target.insert_str(1, "/properties/value");
                        }
                    }
                    child => rebase_refs(child),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(rebase_refs),
        _ => {}
    }
}

/// Strips an `anthropic/` prefix and refuses anything that is not a Claude model.
pub fn claude_model(model: &str) -> Result<String> {
    let name = model.strip_prefix("anthropic/").unwrap_or(model);
    if name.starts_with("claude-") {
        Ok(name.to_owned())
    } else {
        Err(RlmError::Denied(format!(
            "model `{model}` is not a claude- model"
        )))
    }
}

pub fn usage_of(response: &Value) -> Usage {
    let count = |key: &str| response["usage"][key].as_u64().unwrap_or(0);
    Usage {
        input_tokens: count("input_tokens"),
        output_tokens: count("output_tokens"),
        cache_read_input_tokens: count("cache_read_input_tokens"),
        cache_creation_input_tokens: count("cache_creation_input_tokens"),
    }
}

/// Concatenated text blocks of a Messages `content` array.
pub fn text_of(content: &Value) -> String {
    content
        .as_array()
        .into_iter()
        .flatten()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect()
}

fn require_loopback(base_url: &str) -> Result<()> {
    let denied = || RlmError::Denied("gateway URL must be plain http on a loopback host".into());
    let uri: Uri = base_url.parse().map_err(|_| denied())?;
    let authority = uri.authority().ok_or_else(denied)?;
    let host = authority
        .host()
        .trim_start_matches('[')
        .trim_end_matches(']');
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    if uri.scheme_str() == Some("http")
        && loopback
        && !authority.as_str().contains('@')
        && uri.query().is_none()
    {
        Ok(())
    } else {
        Err(denied())
    }
}

/// Scales `delay` by a clock-derived factor in [0.5, 1.5).
fn jittered(delay: Duration) -> Duration {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    delay.mul_f64(0.5 + f64::from(nanos % 1_000_000) / 1_000_000.0)
}
