//! Self-hosted single-vault HTTP + Streamable HTTP MCP daemon (`psionic serve`).

use anyhow::{Context, Result, bail};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::net::{Ipv6Addr, SocketAddr};
use std::sync::Arc;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use crate::mcp::{
    MAX_LINE_BYTES, handle_payload, is_supported_protocol, rpc_error, server_card,
};
use crate::vault::{
    LocalVault, RecallInput, ReflectInput, RetainInput, SaveStrategyRequest, SearchInput,
    is_invalid_input,
};

#[derive(Clone)]
pub struct AppState {
    pub vault: LocalVault,
    pub public_base_url: String,
    pub api_key_hash: Option<[u8; 32]>,
    pub cors_origins: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub enforce_loopback_host: bool,
}

pub fn parse_cors_origins(raw: Option<&str>) -> Result<Vec<String>> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let origin = part.trim();
        if origin.is_empty() {
            continue;
        }
        if origin == "*" {
            bail!(
                "PSIONIC_CORS_ORIGINS cannot contain '*'. List explicit origins such as http://localhost:3000."
            );
        }
        if !(origin.starts_with("http://") || origin.starts_with("https://")) {
            bail!("Invalid CORS origin '{origin}': must start with http:// or https://");
        }
        HeaderValue::from_str(origin)
            .with_context(|| format!("Invalid CORS origin header value '{origin}'"))?;
        out.push(origin.to_string());
    }
    Ok(out)
}

impl AppState {
    pub fn try_new(
        vault: LocalVault,
        public_base_url: String,
        api_key: Option<String>,
        cors_origins_raw: Option<&str>,
        enforce_loopback_host: bool,
    ) -> Result<Self> {
        let api_key_hash = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
            .map(|k| sha256_bytes(k.as_bytes()));
        let cors_origins = parse_cors_origins(cors_origins_raw)?;
        let extra_env = std::env::var("PSIONIC_ALLOWED_HOSTS").ok();
        let allowed_hosts = parse_allowed_hosts(&public_base_url, extra_env.as_deref());
        Ok(Self {
            vault,
            public_base_url,
            api_key_hash,
            cors_origins,
            allowed_hosts,
            enforce_loopback_host,
        })
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        let Some(expected) = self.api_key_hash else {
            return true;
        };
        let Some(raw) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        else {
            return false;
        };
        let Some((scheme, token)) = raw.split_once(' ') else {
            return false;
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return false;
        }
        let actual = sha256_bytes(token.trim().as_bytes());
        constant_time_eq(&expected, &actual)
    }

    fn origin_allowed(&self, origin: &str) -> bool {
        let o = origin.trim();
        if self.cors_origins.iter().any(|allowed| allowed.eq_ignore_ascii_case(o)) {
            return true;
        }
        is_loopback_origin(o)
    }

    fn host_allowed(&self, host_header: &str) -> bool {
        let Some(host) = normalize_host_header(host_header) else {
            return false;
        };
        if is_loopback_host(&host) {
            return true;
        }
        if !self.enforce_loopback_host && self.api_key_hash.is_some() {
            return true;
        }
        self.allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(&host))
    }
}

pub fn parse_allowed_hosts(public_base_url: &str, raw_extra: Option<&str>) -> Vec<String> {
    let mut allowed_hosts = Vec::new();
    if let Some(host_part) = extract_url_host(public_base_url) {
        allowed_hosts.push(host_part);
    }
    if let Some(extra) = raw_extra {
        for h in extra.split(',').filter_map(normalize_config_host) {
            if !allowed_hosts.iter().any(|existing| existing.eq_ignore_ascii_case(&h)) {
                allowed_hosts.push(h);
            }
        }
    }
    allowed_hosts
}

pub fn is_loopback_host(host: &str) -> bool {
    let Some(h) = normalize_config_host(host) else {
        return false;
    };
    h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1"
}

/// Normalize a host from configuration (bind flag or PSIONIC_ALLOWED_HOSTS),
/// accepting bare IPv6 literals (e.g. `::1`, `fd00::1`) in addition to standard
/// `host[:port]` and `[ipv6][:port]` forms.
pub fn normalize_config_host(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(ip) = s.parse::<Ipv6Addr>() {
        return Some(ip.to_string());
    }
    normalize_host_header(s)
}

/// Strict HTTP Host / URL authority parser (RFC 9110 / RFC 3986).
/// Intentionally rejects empty ports (`localhost:`, `[::1]:`), userinfo (`@`),
/// bare IPv6 literals, and non-IPv6 bracketed values.
fn normalize_host_header(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.contains('@') || s.contains('/') || s.chars().any(char::is_whitespace) {
        return None;
    }
    if let Some(rest) = s.strip_prefix('[') {
        let (inner, after) = rest.split_once(']')?;
        let ip = inner.parse::<Ipv6Addr>().ok()?;
        let port_ok = after.is_empty()
            || after
                .strip_prefix(':')
                .is_some_and(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
        if !port_ok {
            return None;
        }
        return Some(ip.to_string());
    }
    if s.contains(']') {
        return None;
    }
    match s.rsplit_once(':') {
        Some((h, port))
            if !h.is_empty()
                && !h.contains(':')
                && !port.is_empty()
                && port.chars().all(|c| c.is_ascii_digit()) =>
        {
            Some(h.to_lowercase())
        }
        Some(_) => None,
        None => Some(s.to_lowercase()),
    }
}

fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))?;
    let authority = rest.split('/').next()?;
    normalize_host_header(authority)
}

fn is_loopback_origin(origin: &str) -> bool {
    extract_url_host(origin).is_some_and(|h| is_loopback_host(&h))
}

pub fn format_http_base_url(host: &str, port: u16) -> String {
    let clean = host.trim().trim_matches(['[', ']']);
    let display_host = if clean == "0.0.0.0" {
        "127.0.0.1"
    } else if clean == "::" {
        "::1"
    } else {
        clean
    };
    if display_host.contains(':') {
        format!("http://[{display_host}]:{port}")
    } else {
        format!("http://{display_host}:{port}")
    }
}

pub fn validate_resolved_addrs(
    host: &str,
    addrs: &[SocketAddr],
    api_key: Option<&str>,
    allow_unauthenticated: bool,
) -> Result<()> {
    if addrs.is_empty() {
        bail!("Could not resolve bind host '{host}' to any socket address");
    }
    let has_key = api_key.map(str::trim).is_some_and(|k| !k.is_empty());
    let all_loopback = addrs.iter().all(|a| a.ip().is_loopback());
    if !all_loopback && !has_key && !allow_unauthenticated {
        bail!(
            "Refusing to bind unauthenticated server to non-loopback host '{host}'. Set --api-key / PSIONIC_SERVER_API_KEY, bind to 127.0.0.1, or pass --allow-unauthenticated explicitly."
        );
    }
    Ok(())
}

pub async fn resolve_and_validate_bind(
    host: &str,
    port: u16,
    api_key: Option<&str>,
    allow_unauthenticated: bool,
) -> Result<Vec<SocketAddr>> {
    let clean = host.trim().trim_matches(['[', ']']);
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((clean, port))
        .await
        .with_context(|| format!("failed resolving bind host '{host}:{port}'"))?
        .collect();
    validate_resolved_addrs(host, &addrs, api_key, allow_unauthenticated)?;
    Ok(addrs)
}

fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(input);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn requires_json_content_type(method: &Method, path: &str) -> bool {
    *method == Method::POST && matches!(
        path,
        "/mcp" | "/v1/retain" | "/v1/recall" | "/v1/reflect" | "/v1/strategies"
    )
}

fn is_json_content_type(headers: &HeaderMap) -> bool {
    let Some(ct) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    let essence = ct.split(';').next().unwrap_or("").trim();
    essence.eq_ignore_ascii_case("application/json")
}

async fn api_security_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();
    if headers.get_all(header::HOST).iter().count() > 1 {
        return bad_request("Multiple Host headers are not allowed");
    }
    let host_candidate: Option<&str> = match headers.get(header::HOST) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s),
            Err(_) => return forbidden_response("Malformed Host header"),
        },
        None => req.uri().authority().map(|a| a.as_str()),
    };
    match host_candidate {
        Some(h) if state.host_allowed(h) => {}
        _ => {
            return forbidden_response(
                "Disallowed or missing Host header. Set PSIONIC_ALLOWED_HOSTS or PSIONIC_PUBLIC_URL for non-loopback hosts.",
            );
        }
    }
    if let Some(raw_origin) = headers.get(header::ORIGIN) {
        match raw_origin.to_str() {
            Ok(origin_val) if state.origin_allowed(origin_val) => {}
            _ => return forbidden_response("Disallowed Origin header"),
        }
    }
    if *req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    if !state.authorized(headers) {
        return unauthorized_response();
    }
    if requires_json_content_type(req.method(), req.uri().path()) && !is_json_content_type(headers) {
        return json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            json!({ "error": { "code": "unsupported_media_type", "message": "Content-Type must be application/json." } }),
            &[],
        );
    }
    next.run(req).await
}

pub fn build_router(state: AppState) -> Router {
    let allowed: Vec<HeaderValue> = state
        .cors_origins
        .iter()
        .filter_map(|o| HeaderValue::from_str(o).ok())
        .collect();
    let shared_state = Arc::new(state);

    let public_cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
        .allow_headers(Any);

    let public_routes = Router::new()
        .route("/health", get(get_health))
        .route("/.well-known/mcp/server-card.json", get(get_server_card))
        .route("/.well-known/mcp.json", get(get_server_card))
        .layer(public_cors)
        .with_state(shared_state.clone());

    let mut api_routes = Router::new()
        .route("/mcp", post(post_mcp))
        .route("/v1/retain", post(post_retain))
        .route("/v1/recall", post(post_recall))
        .route("/v1/memories", get(get_memories))
        .route("/v1/memories/{ref_id}", delete(delete_memory))
        .route("/v1/reflect", post(post_reflect))
        .route("/v1/strategies", get(get_strategies).post(post_strategy))
        .route("/v1/strategies/{id}/hit", post(post_strategy_hit))
        .route("/v1/usage", get(get_usage))
        .layer(DefaultBodyLimit::max(MAX_LINE_BYTES))
        .layer(middleware::from_fn_with_state(
            shared_state.clone(),
            api_security_middleware,
        ))
        .with_state(shared_state);

    if !allowed.is_empty() {
        let api_cors = CorsLayer::new()
            .allow_origin(AllowOrigin::list(allowed))
            .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
            .allow_headers([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                header::ACCEPT,
                header::HeaderName::from_static("mcp-protocol-version"),
            ]);
        api_routes = api_routes.layer(api_cors);
    }

    public_routes.merge(api_routes)
}

pub async fn serve(
    vault: LocalVault,
    host: &str,
    port: u16,
    api_key: Option<String>,
    allow_unauthenticated: bool,
) -> Result<()> {
    let addrs = resolve_and_validate_bind(host, port, api_key.as_deref(), allow_unauthenticated).await?;
    let all_loopback = addrs.iter().all(|a| a.ip().is_loopback());
    let cors_raw = std::env::var("PSIONIC_CORS_ORIGINS").ok();
    let public_base = std::env::var("PSIONIC_PUBLIC_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format_http_base_url(host, port));

    let state = AppState::try_new(
        vault,
        public_base.clone(),
        api_key,
        cors_raw.as_deref(),
        all_loopback,
    )?;
    let auth_mode = if state.api_key_hash.is_some() {
        "bearer-required"
    } else if all_loopback {
        "unauthenticated-loopback"
    } else {
        tracing::warn!(
            "psionic serving unauthenticated on non-loopback host '{host}'; configure --api-key / PSIONIC_SERVER_API_KEY to require Bearer auth (and set PSIONIC_ALLOWED_HOSTS or PSIONIC_PUBLIC_URL for remote Host headers)"
        );
        "unauthenticated-non-loopback"
    };
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addrs.as_slice()).await?;
    let bound = listener.local_addr()?;
    tracing::info!(
        "psionic listening on http://{bound} (public base: {public_base}, auth: {auth_mode})"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("failed installing Ctrl+C handler: {e}");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::error!("failed installing SIGTERM handler: {e}");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

fn json_response(status: StatusCode, body: Value, extra_headers: &[(&str, &str)]) -> Response {
    let mut res = (status, Json(body)).into_response();
    res.headers_mut().insert(
        header::HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    for (k, v) in extra_headers {
        if let (Ok(name), Ok(val)) = (
            header::HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            res.headers_mut().insert(name, val);
        }
    }
    res
}

fn serialize_json_response<T: Serialize>(status: StatusCode, data: &T) -> Response {
    match serde_json::to_value(data) {
        Ok(val) => json_response(status, val, &[]),
        Err(e) => {
            tracing::error!("response serialization failed: {e}");
            internal_error("Failed to serialize response")
        }
    }
}

fn unauthorized_response() -> Response {
    json_response(
        StatusCode::UNAUTHORIZED,
        json!({ "error": { "code": "unauthorized", "message": "Provide Authorization: Bearer <PSIONIC_SERVER_API_KEY>." } }),
        &[("www-authenticate", "Bearer")],
    )
}

fn forbidden_response(msg: &str) -> Response {
    json_response(
        StatusCode::FORBIDDEN,
        json!({ "error": { "code": "forbidden", "message": msg } }),
        &[],
    )
}

fn bad_request(msg: impl Into<String>) -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        json!({ "error": { "code": "bad_request", "message": msg.into() } }),
        &[],
    )
}

fn internal_error(msg: impl Into<String>) -> Response {
    json_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        json!({ "error": { "code": "internal_error", "message": msg.into() } }),
        &[],
    )
}

fn parse_json_body<T: DeserializeOwned>(body: &Bytes) -> std::result::Result<T, Response> {
    serde_json::from_slice(body).map_err(|e| bad_request(format!("Invalid JSON body: {e}")))
}

async fn run_blocking<F, T>(f: F) -> std::result::Result<T, Response>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(e)) if is_invalid_input(&e) => Err(bad_request(e.to_string())),
        Ok(Err(e)) => {
            tracing::error!("vault operation failed: {e:#}");
            Err(internal_error("Vault operation failed"))
        }
        Err(e) => {
            tracing::error!("blocking task join error: {e}");
            Err(internal_error("Internal worker error"))
        }
    }
}

async fn get_health() -> Response {
    json_response(
        StatusCode::OK,
        json!({
            "status": "ok",
            "engine": "psionic-open",
            "version": env!("CARGO_PKG_VERSION")
        }),
        &[],
    )
}

async fn get_server_card(State(state): State<Arc<AppState>>) -> Response {
    json_response(
        StatusCode::OK,
        server_card(&state.public_base_url, state.api_key_hash.is_some()),
        &[("cache-control", "public, max-age=300")],
    )
}

async fn post_mcp(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(proto) = headers
        .get("mcp-protocol-version")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !is_supported_protocol(proto)
    {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({
                "error": {
                    "code": "unsupported_protocol_version",
                    "message": format!("Unsupported MCP-Protocol-Version: {proto}")
                }
            }),
            &[],
        );
    }

    let payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                rpc_error(Value::Null, -32700, "Invalid JSON payload"),
                &[],
            );
        }
    };

    let vault = state.vault.clone();
    let (reply, negotiated) = match tokio::task::spawn_blocking(move || handle_payload(&vault, payload)).await {
        Ok(res) => res,
        Err(e) => {
            tracing::error!("MCP worker task failed: {e}");
            return internal_error("MCP worker task failed");
        }
    };

    match reply {
        None => {
            let mut res = StatusCode::ACCEPTED.into_response();
            res.headers_mut().insert(
                header::HeaderName::from_static("x-content-type-options"),
                HeaderValue::from_static("nosniff"),
            );
            res
        }
        Some(msg) => {
            if let Some(ver) = negotiated {
                json_response(StatusCode::OK, msg, &[("mcp-protocol-version", &ver)])
            } else {
                json_response(StatusCode::OK, msg, &[])
            }
        }
    }
}

async fn post_retain(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let input: RetainInput = match parse_json_body(&body) {
        Ok(v) => v,
        Err(res) => return res,
    };
    let vault = state.vault.clone();
    match run_blocking(move || vault.retain(input)).await {
        Ok(out) => serialize_json_response(
            if out.created { StatusCode::CREATED } else { StatusCode::OK },
            &out,
        ),
        Err(res) => res,
    }
}

async fn post_recall(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let input: RecallInput = match parse_json_body(&body) {
        Ok(v) => v,
        Err(res) => return res,
    };
    let vault = state.vault.clone();
    match run_blocking(move || vault.recall(input)).await {
        Ok(out) => serialize_json_response(StatusCode::OK, &out),
        Err(res) => res,
    }
}

async fn get_memories(
    State(state): State<Arc<AppState>>,
    Query(input): Query<SearchInput>,
) -> Response {
    let vault = state.vault.clone();
    match run_blocking(move || vault.search(input)).await {
        Ok(out) => serialize_json_response(StatusCode::OK, &out),
        Err(res) => res,
    }
}

async fn delete_memory(
    State(state): State<Arc<AppState>>,
    Path(ref_id): Path<String>,
) -> Response {
    let vault = state.vault.clone();
    match run_blocking(move || vault.forget(&ref_id)).await {
        Ok(out) => serialize_json_response(StatusCode::OK, &out),
        Err(res) => res,
    }
}

async fn post_reflect(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let input: ReflectInput = match parse_json_body(&body) {
        Ok(v) => v,
        Err(res) => return res,
    };
    let vault = state.vault.clone();
    match run_blocking(move || vault.reflect(input)).await {
        Ok(out) => serialize_json_response(StatusCode::OK, &out),
        Err(res) => res,
    }
}

async fn get_strategies(State(state): State<Arc<AppState>>) -> Response {
    let vault = state.vault.clone();
    match run_blocking(move || vault.strategy_list(100)).await {
        Ok(rows) => json_response(StatusCode::OK, json!({ "strategies": rows }), &[]),
        Err(res) => res,
    }
}

async fn post_strategy(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let input: SaveStrategyRequest = match parse_json_body(&body) {
        Ok(v) => v,
        Err(res) => return res,
    };
    let vault = state.vault.clone();
    match run_blocking(move || vault.strategy_save(input)).await {
        Ok(saved) => serialize_json_response(StatusCode::OK, &saved),
        Err(res) => res,
    }
}

async fn post_strategy_hit(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Response {
    let vault = state.vault.clone();
    let id_for_task = id.clone();
    match run_blocking(move || vault.strategy_hit(&id_for_task)).await {
        Ok(recorded) => json_response(StatusCode::OK, json!({ "id": id, "recorded": recorded }), &[]),
        Err(res) => res,
    }
}

async fn get_usage(State(state): State<Arc<AppState>>) -> Response {
    let vault = state.vault.clone();
    match run_blocking(move || vault.usage()).await {
        Ok(out) => serialize_json_response(StatusCode::OK, &out),
        Err(res) => res,
    }
}
