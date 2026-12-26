//! Integration tests covering LocalVault, stdio MCP (all 9 tools, 3 prompts, 3 resources,
//! 4 MB EOF guard), and self-hosted Axum HTTP + Streamable HTTP MCP + Bearer auth.

use anyhow::{Result, anyhow};
use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode, header};
use psionic_open::http::{
    AppState, build_router, format_http_base_url, is_loopback_host, parse_allowed_hosts,
    parse_cors_origins, resolve_and_validate_bind,
};
use psionic_open::mcp::run_stdio_streams;
use psionic_open::setup::render_client_setup;
use psionic_open::vault::{
    LocalVault, RecallInput, ReflectInput, RetainInput, SaveStrategyRequest, SearchInput,
};
use serde_json::{Value, json};
use std::io::Cursor;
use tempfile::tempdir;
use tower::ServiceExt;

#[test]
fn vault_full_lifecycle_retain_recall_reflect_forget_and_strategies() -> Result<()> {
    let dir = tempdir()?;
    let vault = LocalVault::open(dir.path())?;

    let first = vault.retain(RetainInput {
        content: "Acme Corp renewal date is 2026-09-15; billing owner is Maya Chen.".to_string(),
        ref_id: Some("acme-renewal".to_string()),
        title: None,
        corpus: Some("crm".to_string()),
        tags: vec!["billing".to_string(), "acme".to_string()],
        date: Some("2026-08-01".to_string()),
        metadata: Some(json!({ "tier": "enterprise" })),
    })?;
    assert!(first.created);
    assert_eq!(first.ref_id, "acme-renewal");

    let second = vault.retain(RetainInput {
        content: "Acme Corp updated renewal date to 2026-10-01; Maya Chen moved billing to Polar."
            .to_string(),
        ref_id: Some("acme-renewal-v2".to_string()),
        title: None,
        corpus: Some("crm".to_string()),
        tags: vec!["billing".to_string(), "acme".to_string()],
        date: Some("2026-09-02".to_string()),
        metadata: None,
    })?;
    assert!(second.created);

    // Hybrid recall finds exact identifiers and respects filters
    let recalled = vault.recall(RecallInput {
        query: "Acme Corp Maya Chen renewal".to_string(),
        limit: Some(5),
        max_tokens: Some(1200),
        corpus: Some("crm".to_string()),
        tag: Some("billing".to_string()),
        after: None,
        before: None,
    })?;
    assert_eq!(recalled.total_hits, 2);
    assert!(recalled.prompt_block.contains("acme-renewal"));

    // Reflect orders timeline chronologically and detects potential update
    let reflected = vault.reflect(ReflectInput {
        query: "Acme Corp renewal billing".to_string(),
        limit: Some(10),
        max_tokens: Some(1500),
        corpus: Some("crm".to_string()),
        tag: None,
    })?;
    assert_eq!(reflected.timeline.len(), 2);
    assert_eq!(reflected.timeline[0].ref_id, "acme-renewal");
    assert_eq!(reflected.timeline[1].ref_id, "acme-renewal-v2");
    assert!(!reflected.potential_updates.is_empty());

    // Strategies save, list, hit
    let strat = vault.strategy_save(SaveStrategyRequest {
        name: "check-renewals".to_string(),
        when_to_use: "Before answering customer contract questions".to_string(),
        recipe: "Call psionic_reflect on customer name".to_string(),
        scope: None,
    })?;
    assert!(vault.strategy_hit(&strat.id)?);
    let list = vault.strategy_list(10)?;
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].hit_count, 1);

    // Forget removes doc from store and FTS5
    let forgotten = vault.forget("acme-renewal")?;
    assert!(forgotten.deleted);
    let listed = vault.search(SearchInput {
        corpus: Some("crm".to_string()),
        ..SearchInput::default()
    })?;
    assert_eq!(listed.total, 1);
    assert_eq!(listed.memories[0].ref_id, "acme-renewal-v2");

    let usage = vault.usage()?;
    assert_eq!(usage.memories, 1);
    assert_eq!(usage.strategies, 1);
    assert!(usage.db_bytes > 0);
    Ok(())
}

#[test]
fn stdio_mcp_handles_all_nine_tools_prompts_resources_and_oversized_eof() -> Result<()> {
    let dir = tempdir()?;
    let vault = LocalVault::open(dir.path())?;

    let requests = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"psionic_retain","arguments":{"ref":"k1","content":"Deploy API to Fly.io in sin region","tags":["infra"]}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"psionic_recall","arguments":{"query":"Fly.io region"}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"psionic_search","arguments":{"tag":"infra"}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"psionic_reflect","arguments":{"query":"Fly.io"}}}),
        json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"psionic_strategy_save","arguments":{"name":"infra-check","when_to_use":"deploy","recipe":"recall infra"}}}),
        json!({"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"psionic_strategy_list","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"psionic_usage","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"psionic_forget","arguments":{"ref":"k1"}}}),
        json!({"jsonrpc":"2.0","id":11,"method":"prompts/list","params":{}}),
        json!({"jsonrpc":"2.0","id":12,"method":"prompts/get","params":{"name":"recall_before_answer","arguments":{"topic":"Fly.io"}}}),
        json!({"jsonrpc":"2.0","id":13,"method":"resources/list","params":{}}),
        json!({"jsonrpc":"2.0","id":14,"method":"resources/read","params":{"uri":"psionic://vault/usage"}}),
        json!({"jsonrpc":"2.0","id":15,"method":"tools/list","params":"not-an-object"}),
    ];

    let mut wire = String::new();
    for r in &requests {
        wire.push_str(&serde_json::to_string(r)?);
        wire.push('\n');
    }

    let mut out = Vec::new();
    run_stdio_streams(&vault, Cursor::new(wire.as_bytes()), &mut out)?;
    let out_str = String::from_utf8(out)?;
    let lines: Vec<Value> = out_str
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;

    // 16 inputs minus 1 notification = 15 replies
    assert_eq!(lines.len(), 15);
    assert_eq!(lines[0]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(lines[1]["result"]["tools"].as_array().map(Vec::len), Some(9));
    assert_eq!(lines[2]["result"]["structuredContent"]["created"], true);
    assert_eq!(lines[3]["result"]["structuredContent"]["total_hits"], 1);
    assert_eq!(lines[4]["result"]["structuredContent"]["total"], 1);
    assert_eq!(lines[5]["result"]["structuredContent"]["timeline"].as_array().map(Vec::len), Some(1));
    assert_eq!(lines[7]["result"]["structuredContent"]["strategies"].as_array().map(Vec::len), Some(1));
    assert_eq!(lines[8]["result"]["structuredContent"]["memories"], 1);
    assert_eq!(lines[9]["result"]["structuredContent"]["deleted"], true);
    assert_eq!(lines[10]["result"]["prompts"].as_array().map(Vec::len), Some(3));
    let handoff_prompt = lines[10]["result"]["prompts"]
        .as_array()
        .and_then(|arr| arr.iter().find(|p| p["name"] == "session_handoff"));
    assert_eq!(
        handoff_prompt.and_then(|p| p["arguments"][0]["required"].as_bool()),
        Some(true),
        "prompts/list must advertise session_handoff.topic as required"
    );
    assert!(lines[11]["result"]["messages"][0]["content"]["text"].as_str().unwrap_or("").contains("Fly.io"));
    assert_eq!(lines[12]["result"]["resources"].as_array().map(Vec::len), Some(3));
    assert!(lines[13]["result"]["contents"][0]["text"].as_str().unwrap_or("").contains("psionic-open"));
    assert_eq!(lines[14]["error"]["code"], -32602);

    // Verify psionic_forget handles {"ref": null, "id": "..."} and rejects conflicting ref+id as isError tool result
    vault.retain(RetainInput {
        content: "temp forget target".to_string(),
        ref_id: Some("f-null-test".to_string()),
        title: None,
        corpus: None,
        tags: vec![],
        date: None,
        metadata: None,
    })?;
    let f_wire = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
        json!({"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"psionic_forget","arguments":{"ref":"a","id":"b"}}}),
        json!({"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"psionic_forget","arguments":{"ref":123,"id":"f-null-test"}}}),
        json!({"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"psionic_forget","arguments":{"ref":null,"id":"f-null-test"}}}),
        json!({"jsonrpc":"2.0","id":24,"method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":25,"method":"prompts/get","params":{"name":"recall_before_answer","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":26,"method":"prompts/get","params":{"name":"session_handoff","arguments":{}}}),
        json!({"jsonrpc":"2.0","id":27,"method":"resources/read","params":{"uri":"psionic://vault/does-not-exist"}}),
    );
    let mut f_out = Vec::new();
    run_stdio_streams(&vault, Cursor::new(f_wire.as_bytes()), &mut f_out)?;
    let f_lines: Vec<Value> = String::from_utf8(f_out)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    assert_eq!(f_lines.len(), 7);
    assert_eq!(f_lines[0]["result"]["isError"], true);
    assert_eq!(f_lines[1]["result"]["isError"], true);
    assert_eq!(f_lines[2]["result"]["structuredContent"]["deleted"], true);
    assert_eq!(f_lines[3]["error"]["code"], -32600);
    assert_eq!(f_lines[4]["error"]["code"], -32602);
    assert_eq!(f_lines[5]["error"]["code"], -32602);
    assert_eq!(f_lines[6]["error"]["code"], -32002);

    // Oversized unterminated line at EOF emits exactly one -32600 error (no spurious -32700)
    let mut big = vec![b'x'; 4 * 1024 * 1024 + 64];
    big.extend_from_slice(b"trailing");
    let mut big_out = Vec::new();
    run_stdio_streams(&vault, Cursor::new(big), &mut big_out)?;
    let big_lines: Vec<Value> = String::from_utf8(big_out)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    assert_eq!(big_lines.len(), 1);
    assert_eq!(big_lines[0]["error"]["code"], -32600);
    Ok(())
}

#[tokio::test]
async fn http_daemon_serves_health_discovery_parity_mcp_rest_and_auth() -> Result<()> {
    let dir = tempdir()?;
    let vault = LocalVault::open(dir.path())?;
    let app = build_router(AppState::try_new(
        vault,
        "http://127.0.0.1:8791".to_string(),
        Some("secret-local-token".to_string()),
        None,
        true,
    )?);

    // 1. /health (unauthenticated)
    let res = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty())?)
        .await?;
    assert_eq!(res.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(res.into_body(), 1024 * 64).await?)?;
    assert_eq!(body["status"], "ok");

    // 2. GET vs HEAD /.well-known/mcp/server-card.json exact header parity + empty HEAD body
    let get_card = app
        .clone()
        .oneshot(Request::builder().uri("/.well-known/mcp/server-card.json").body(Body::empty())?)
        .await?;
    let head_card = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::HEAD)
                .uri("/.well-known/mcp/server-card.json")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(get_card.status(), StatusCode::OK);
    assert_eq!(head_card.status(), StatusCode::OK);
    for name in ["content-type", "x-content-type-options", "cache-control"] {
        let gv = get_card
            .headers()
            .get(name)
            .ok_or_else(|| anyhow!("missing GET header {name}"))?;
        let hv = head_card
            .headers()
            .get(name)
            .ok_or_else(|| anyhow!("missing HEAD header {name}"))?;
        assert_eq!(gv, hv);
    }
    assert_eq!(
        get_card.headers().get("x-content-type-options").and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    let head_bytes = to_bytes(head_card.into_body(), 1024).await?;
    assert!(head_bytes.is_empty());

    // 3. Protected /mcp refuses missing auth (401) and unsupported protocol version (400)
    let unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))?,
        )
        .await?;
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let bad_proto = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::AUTHORIZATION, "Bearer secret-local-token")
                .header("mcp-protocol-version", "1999-01-01")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))?,
        )
        .await?;
    assert_eq!(bad_proto.status(), StatusCode::BAD_REQUEST);

    // 4. Authorized REST retain -> MCP recall -> REST delete
    let ret = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/retain")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::AUTHORIZATION, "Bearer secret-local-token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "ref": "docker-note",
                        "content": "Self-hosted Psionic Docker listens on port 8791.",
                        "tags": ["docker"]
                    }))?,
                ))?,
        )
        .await?;
    assert_eq!(ret.status(), StatusCode::CREATED);

    let mcp_recall = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::AUTHORIZATION, "Bearer secret-local-token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "jsonrpc": "2.0",
                        "id": 99,
                        "method": "tools/call",
                        "params": {
                            "name": "psionic_recall",
                            "arguments": { "query": "Docker port 8791" }
                        }
                    }))?,
                ))?,
        )
        .await?;
    assert_eq!(mcp_recall.status(), StatusCode::OK);
    let rec_json: Value = serde_json::from_slice(&to_bytes(mcp_recall.into_body(), 1024 * 64).await?)?;
    assert_eq!(rec_json["result"]["structuredContent"]["total_hits"], 1);

    let del = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::DELETE)
                .uri("/v1/memories/docker-note")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::AUTHORIZATION, "Bearer secret-local-token")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(del.status(), StatusCode::OK);
    let del_json: Value = serde_json::from_slice(&to_bytes(del.into_body(), 1024 * 64).await?)?;
    assert_eq!(del_json["deleted"], true);

    // 5. Setup helper covers all 5 coding agents
    for client in ["claude-code", "codex", "cursor", "antigravity", "claude-desktop"] {
        let local_cfg = render_client_setup(client, "~/.psionic", None)?;
        assert!(local_cfg.contains("psionic"));
        let http_cfg = render_client_setup(client, "~/.psionic", Some("http://127.0.0.1:8791"))?;
        assert!(http_cfg.contains("psionic"));
    }
    Ok(())
}

#[tokio::test]
async fn security_and_pagination_invariants_hold() -> Result<()> {
    // Bind resolution & security for localhost, 127.0.0.1, ::1, [::1], and 0.0.0.0
    assert!(resolve_and_validate_bind("0.0.0.0", 8791, None, false).await.is_err());
    assert!(resolve_and_validate_bind("0.0.0.0", 8791, Some("k"), false).await.is_ok());
    assert!(resolve_and_validate_bind("0.0.0.0", 8791, None, true).await.is_ok());
    assert!(resolve_and_validate_bind("127.0.0.1", 8791, None, false).await.is_ok());
    assert!(resolve_and_validate_bind("localhost", 8791, None, false).await.is_ok());
    assert!(resolve_and_validate_bind("::1", 8791, None, false).await.is_ok());
    assert!(resolve_and_validate_bind("[::1]", 8791, None, false).await.is_ok());
    assert_eq!(format_http_base_url("::1", 8791), "http://[::1]:8791");
    assert_eq!(format_http_base_url("0.0.0.0", 8791), "http://127.0.0.1:8791");

    // PSIONIC_CORS_ORIGINS=* returns an explicit error (no panic)
    assert!(parse_cors_origins(Some("*")).is_err());
    assert!(parse_cors_origins(Some("not-a-url")).is_err());
    assert_eq!(
        parse_cors_origins(Some("http://localhost:3000, https://app.example.com"))?,
        vec!["http://localhost:3000", "https://app.example.com"]
    );

    let dir = tempdir()?;
    let vault = LocalVault::open(dir.path())?;
    // Invalid & non-zero-padded dates rejected cleanly
    for bad_date in ["not-a-date", "2026-1-5"] {
        assert!(vault.retain(RetainInput {
            content: "bad date".to_string(),
            ref_id: None,
            title: None,
            corpus: None,
            tags: vec![],
            date: Some(bad_date.to_string()),
            metadata: None,
        }).is_err());
    }

    for i in 0..5 {
        vault.retain(RetainInput {
            content: format!("Paginated memory entry number {i} for vault search."),
            ref_id: Some(format!("p-{i}")),
            title: None,
            corpus: Some("notes".to_string()),
            tags: vec!["page".to_string()],
            date: Some(format!("2026-10-0{}", i + 1)),
            metadata: None,
        })?;
    }
    let page = vault.search(SearchInput {
        tag: Some("page".to_string()),
        limit: Some(2),
        offset: Some(2),
        ..SearchInput::default()
    })?;
    assert_eq!(page.total, 5);
    assert_eq!(page.memories.len(), 2);

    // Unauthenticated loopback router still blocks foreign Origin, foreign Host, and text/plain POST (CSRF/DNS rebinding)
    let open_app = build_router(AppState::try_new(
        vault.clone(),
        "http://127.0.0.1:8791".to_string(),
        None,
        None,
        true,
    )?);

    let foreign_origin = open_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/mcp")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::ORIGIN, "https://evil.example")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))?,
        )
        .await?;
    assert_eq!(foreign_origin.status(), StatusCode::FORBIDDEN);

    let foreign_host = open_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/usage")
                .header(header::HOST, "rebind.evil.example:8791")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(foreign_host.status(), StatusCode::FORBIDDEN);

    let text_plain = open_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/retain")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from(r#"{"content":"csrf attempt"}"#))?,
        )
        .await?;
    assert_eq!(text_plain.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);


    // Missing Host fails closed (403)
    let no_host = open_app
        .clone()
        .oneshot(Request::builder().method(Method::GET).uri("/v1/usage").body(Body::empty())?)
        .await?;
    assert_eq!(no_host.status(), StatusCode::FORBIDDEN);

    // Positive IPv6 loopback Host and Origin values succeed (200)
    assert!(is_loopback_host("::1"));
    assert!(is_loopback_host("[::1]"));
    assert!(is_loopback_host("0:0:0:0:0:0:0:1"));
    for ok_host in ["[::1]", "[::1]:8791", "[0:0:0:0:0:0:0:1]:8791"] {
        let res = open_app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/usage")
                    .header(header::HOST, ok_host)
                    .header(header::ORIGIN, "http://[::1]:3000")
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(res.status(), StatusCode::OK, "valid IPv6 host rejected: {ok_host}");
    }

    // Bare IPv6 allowlist entries work while malformed config entries are dropped (never fail open)
    let parsed_hosts = parse_allowed_hosts(
        "http://127.0.0.1:8791",
        Some("fd00::1, [::1]:8791, https://bad.example, bad@host, [foo:bar]"),
    );
    assert_eq!(parsed_hosts, vec!["127.0.0.1", "fd00::1", "::1"]);
    let mut ipv6_state = AppState::try_new(
        vault.clone(),
        "http://[fd00::1]:8791".to_string(),
        None,
        None,
        false,
    )?;
    ipv6_state.allowed_hosts = parsed_hosts;
    let ipv6_app = build_router(ipv6_state);
    let ipv6_ok = ipv6_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/usage")
                .header(header::HOST, "[fd00::1]:8791")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(ipv6_ok.status(), StatusCode::OK);
    let ipv6_malformed_blocked = ipv6_app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/usage")
                .header(header::HOST, "https://bad.example")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(ipv6_malformed_blocked.status(), StatusCode::FORBIDDEN);

    // Bracketed, non-IPv6, and userinfo bypass attempts fail closed (403)
    for bad_host in ["[::1].evil.example", "[localhost]", "[foo:bar]", "127.0.0.1:8791@evil.example", "localhost:"] {
        let res = open_app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/usage")
                    .header(header::HOST, bad_host)
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(res.status(), StatusCode::FORBIDDEN, "host bypass not blocked: {bad_host}");
    }
    for bad_origin in ["http://[::1].evil.example", "http://[::1]:8791@evil.example"] {
        let res = open_app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/usage")
                    .header(header::HOST, "127.0.0.1:8791")
                    .header(header::ORIGIN, bad_origin)
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(res.status(), StatusCode::FORBIDDEN, "origin bypass not blocked: {bad_origin}");
    }

    // Duplicate Host headers rejected with 400 (RFC 9112)
    let dup_host = open_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/usage")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::HOST, "evil.example")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(dup_host.status(), StatusCode::BAD_REQUEST);

    // Non-loopback Host explicitly listed in public_base_url succeeds
    let lan_app = build_router(AppState::try_new(
        vault.clone(),
        "http://192.168.1.50:8791".to_string(),
        None,
        None,
        false,
    )?);
    let lan_ok = lan_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/usage")
                .header(header::HOST, "192.168.1.50:8791")
                .body(Body::empty())?,
        )
        .await?;
    assert_eq!(lan_ok.status(), StatusCode::OK);

    // Authenticated router enforces 401 + WWW-Authenticate on EVERY protected route before body buffering
    let authed_app = build_router(AppState::try_new(
        vault,
        "http://127.0.0.1:8791".to_string(),
        Some("tok-123".to_string()),
        None,
        true,
    )?);

    for (method, uri) in [
        (Method::POST, "/mcp"),
        (Method::POST, "/v1/retain"),
        (Method::POST, "/v1/recall"),
        (Method::GET, "/v1/memories"),
        (Method::DELETE, "/v1/memories/p-0"),
        (Method::POST, "/v1/reflect"),
        (Method::GET, "/v1/strategies"),
        (Method::POST, "/v1/strategies"),
        (Method::POST, "/v1/strategies/s1/hit"),
        (Method::GET, "/v1/usage"),
    ] {
        let res = authed_app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header(header::HOST, "127.0.0.1:8791")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::empty())?,
            )
            .await?;
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED, "route {uri} failed auth check");
        assert_eq!(
            res.headers().get("www-authenticate").and_then(|v| v.to_str().ok()),
            Some("Bearer")
        );
        assert!(res.headers().get("access-control-allow-origin").is_none());
    }

    // Lowercase bearer accepted; invalid JSON returns structured JSON 400 + nosniff
    let bad_json = authed_app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/retain")
                .header(header::HOST, "127.0.0.1:8791")
                .header(header::AUTHORIZATION, "bearer tok-123")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{broken"))?,
        )
        .await?;
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    assert_eq!(bad_json.headers().get("x-content-type-options").and_then(|v| v.to_str().ok()), Some("nosniff"));
    let err_body: Value = serde_json::from_slice(&to_bytes(bad_json.into_body(), 4096).await?)?;
    assert_eq!(err_body["error"]["code"], "bad_request");

    // Spaces in vault path are shell-quoted safely
    let quoted = render_client_setup("claude-code", "/tmp/my vault", None)?;
    assert!(quoted.contains("'/tmp/my vault'"));
    Ok(())
}
