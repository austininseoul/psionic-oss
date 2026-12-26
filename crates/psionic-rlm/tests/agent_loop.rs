#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

use psionic_rlm::{
    Limits, RlmError, SubModelProvider, SubModelRequest,
    agent::{AgentConfig, AgentRun, AppServer, DEFAULT_ROOT_MODEL, MemoryDir, Mode, run_agent},
    assets::Assets,
    infer::{BrokerSubModelProvider, DEFAULT_SUB_MODEL},
    store::Store,
};
use serde_json::{Value, json};

type Seen = Arc<Mutex<Vec<Value>>>;

fn server(replies: Vec<(u16, Value)>) -> (BrokerSubModelProvider, Seen) {
    let (url, seen) = serve(replies);
    let gateway = BrokerSubModelProvider::new(&url, DEFAULT_SUB_MODEL).unwrap();
    (gateway.with_backoff(Duration::from_millis(1)), seen)
}

/// Answers one request per reply, in order. The prompt `wait N` holds its reply back N ms.
fn serve(replies: Vec<(u16, Value)>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Seen::default();
    let log = seen.clone();
    std::thread::spawn(move || {
        for (status, reply) in replies {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let delay = body["messages"][0]["content"]
                .as_str()
                .and_then(|prompt| prompt.strip_prefix("wait "))
                .map_or(0, |ms| ms.parse().unwrap());
            log.lock().unwrap().push(body);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(delay));
                let text = reply.to_string();
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                    text.len()
                )
                .unwrap();
            });
        }
    });
    (url, seen)
}

fn reply(stop: &str, content: Value) -> (u16, Value) {
    (
        200,
        json!({"content": content, "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": null}}),
    )
}

fn call(id: &str, name: &str, input: Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": input})
}

const MCP: &str = r#"
import sys, json
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    r = {"initialize": {}, "tools/list": {"tools": [{"name": "send", "inputSchema": {"type": "object"}}]}}.get(m["method"])
    if r is None: r = {"content": [{"type": "text", "text": "sent " + m["params"]["arguments"]["to"]}]}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#;

async fn run(dir: &Path, mode: Mode, gateway: BrokerSubModelProvider) -> AgentRun {
    run_with(dir, mode, gateway, MCP).await
}

async fn run_with(dir: &Path, mode: Mode, gateway: BrokerSubModelProvider, mcp: &str) -> AgentRun {
    let db = dir.join("m.db");
    Store::open(&db).unwrap();
    run_agent(AgentConfig {
        db_path: db,
        scope: "s".into(),
        session_id: "t".into(),
        prompt: "go".into(),
        mode,
        model: DEFAULT_ROOT_MODEL.into(),
        gateway,
        assets: Assets::load(None).unwrap(),
        limits: Limits::default(),
        max_turns: 5,
        memory_dir: None,
        apps: Some(AppServer {
            command: "python3".into(),
            args: vec!["-c".into(), mcp.into()],
            env: Default::default(),
        }),
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn retries_and_guards() {
    let (gateway, seen) = server(vec![
        (429, json!({})),
        (529, json!({})),
        reply("end_turn", json!([{"type": "text", "text": "ok"}])),
    ]);
    let request = SubModelRequest {
        prompt: "hi".into(),
        ..Default::default()
    };
    assert_eq!(gateway.run(request).await.unwrap().text, "ok");
    assert_eq!(seen.lock().unwrap().len(), 3);
    assert_eq!(seen.lock().unwrap()[0]["model"], DEFAULT_SUB_MODEL);
    assert!(gateway.messages(json!({"model": "gpt-5"})).await.is_err());
    for url in [
        "http://example.com",
        "https://127.0.0.1",
        "http://127.0.0.1@example.com",
        "http://127.0.0.1.example.com",
    ] {
        assert!(
            BrokerSubModelProvider::new(url, DEFAULT_SUB_MODEL).is_err(),
            "{url}"
        );
    }
}

#[tokio::test]
async fn both_modes_answer_parallel_calls_in_order() {
    for (mode, tool, input) in [
        (Mode::Rlm, "rlm", json!({"code": "return 1 + 1"})),
        (Mode::Direct, "memory_search", json!({"query": "x"})),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (gateway, seen) = server(vec![
            reply(
                "tool_use",
                json!([
                    call("a", tool, input),
                    call("b", "nope", json!({})),
                    call("c", "send", json!({"to": "Al"}))
                ]),
            ),
            reply("end_turn", json!([{"type": "text", "text": "done"}])),
        ]);
        let run = run(dir.path(), mode, gateway).await;
        assert_eq!(
            (run.final_text.as_str(), run.stop.as_str()),
            ("done", "end_turn")
        );
        assert_eq!(run.root_usage.input_tokens, 20);
        let results = &run.messages[2]["content"];
        assert_eq!(results[0]["is_error"], false);
        assert_eq!(
            (&results[1]["tool_use_id"], &results[1]["is_error"]),
            (&json!("b"), &json!(true))
        );
        assert_eq!(results[2]["content"], "sent Al");
        let sent = seen.lock().unwrap();
        assert!(sent[1]["messages"][2]["content"][2]["cache_control"].is_object());
        assert!(sent[0]["tools"][0]["name"] == *tool);
    }
}

fn cli() -> std::process::Command {
    std::process::Command::new(env!("CARGO_BIN_EXE_psionic-rlm-cli"))
}

/// Ingests `files` in one command and returns its report.
fn ingest(db: &Path, format: &str, files: &[(&str, &str)]) -> Value {
    // Beside the database: a file's path is its identity across ingests.
    let paths = files.iter().map(|(name, text)| {
        let path = db.with_file_name(name);
        std::fs::write(&path, text).unwrap();
        path
    });
    let out = cli()
        .args(["ingest", "--scope", "p", "--format", format, "--db"])
        .arg(db)
        .args(paths)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

fn stored(db: &Path) -> Vec<(String, i64, String)> {
    let conn = rusqlite::Connection::open(db).unwrap();
    let mut stmt = conn
        .prepare("select session_id, seq, text from entries order by session_id, seq")
        .unwrap();
    stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn texts(db: &Path) -> Vec<String> {
    stored(db).into_iter().map(|(_, _, text)| text).collect()
}

#[test]
fn ingest_never_overwrites_and_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let file = |messages: &[&str]| {
        json!({"sessions": [{"id": "s1", "narrative_date": "2026-01-01", "messages": messages}]})
            .to_string()
    };
    let (one, two, grown) = (file(&["a"]), file(&["b", "c"]), file(&["a", "b", "c", "d"]));
    let load = |text: &str| {
        let report = ingest(&db, "dolphin-json", &[("f.json", text)]);
        (report["entries"].clone(), report["unchanged"].clone())
    };
    assert_eq!(load(&one), (json!(1), json!(0)));
    assert_eq!(load(&two), (json!(2), json!(0)));
    assert_eq!(texts(&db), ["a", "b", "c"]);
    assert_eq!(load(&one), (json!(0), json!(1)));
    assert_eq!(load(&two), (json!(0), json!(2)));
    assert_eq!(load(&grown), (json!(1), json!(3)));
    assert_eq!(texts(&db), ["a", "b", "c", "d"]);
    let seqs: Vec<i64> = stored(&db).iter().map(|row| row.1).collect();
    assert_eq!(seqs, [0, 1, 2, 3]);

    let db = dir.path().join("t.db");
    let line = |session: &str, text: &str| {
        json!({"sessionId": session, "message": {"role": "user", "content": text}}).to_string()
    };
    let first = [line("x", "x0"), line("y", "y0"), line("x", "x1")].join("\n");
    let resumed = line("x", "x2");
    for _ in 0..2 {
        ingest(&db, "jsonl", &[("a.jsonl", &first)]);
        ingest(&db, "jsonl", &[("b.jsonl", &resumed)]);
        assert_eq!(texts(&db), ["x0", "x1", "x2", "y0"]);
    }
}

#[test]
fn transcripts_keep_arrays_shell_calls_and_image_placeholders() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let array = json!([
        {"role": "user", "content": "hi"},
        {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
        ]}]},
    ]);
    let shell = [
        json!({"type": "response_item", "payload": {"type": "local_shell_call", "call_id": "c",
            "action": {"type": "exec", "command": ["ls", "-la"]}}}),
        json!({"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_image", "image_url": "data:image/png;base64,QUJD"}]}}),
    ]
    .map(|l| l.to_string())
    .join("\n");
    let pretty = serde_json::to_string_pretty(&array).unwrap();
    let report = ingest(&db, "jsonl", &[("a.jsonl", &pretty), ("b.jsonl", &shell)]);
    assert_eq!(
        (&report["entries"], &report["skipped"]),
        (&json!(5), &json!(0))
    );
    assert_eq!(
        texts(&db),
        [
            "hi",
            "look\n[image image/png]",
            "[tool_result] [image image/jpeg]",
            r#"[tool_use local_shell] {"type":"exec","command":["ls","-la"]}"#,
            "[input_image]",
        ]
    );
}

#[tokio::test]
async fn unfinished_runs_carry_an_error() {
    let say = |stop: &str, text: &str| reply(stop, json!([{"type": "text", "text": text}]));
    let act = || reply("tool_use", json!([call("a", "send", json!({"to": "Al"}))]));
    let recall = || {
        reply(
            "tool_use",
            json!([call("a", "rlm", json!({"code": "return 1"}))]),
        )
    };
    let empty = || reply("end_turn", json!([]));
    let cases = [
        (vec![say("end_turn", "done")], "end_turn", true),
        (vec![say("max_tokens", "partial")], "max_tokens", false),
        (vec![reply("refusal", json!([]))], "refusal", false),
        (
            vec![act(), say("max_tokens", "partial")],
            "max_tokens",
            false,
        ),
        ((0..5).map(|_| act()).collect(), "max_turns", false),
        (vec![empty()], "end_turn", false),
        (vec![recall(), empty()], "end_turn", false),
        (vec![act(), empty()], "end_turn", true),
    ];
    for (i, (replies, stop, ok)) in cases.into_iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let run = run(dir.path(), Mode::Rlm, server(replies).0).await;
        assert_eq!(
            (run.stop.as_str(), run.error.is_none()),
            (stop, ok),
            "case {i}"
        );
    }
}

/// Runs `eval-dolphin` against scripted replies; the app server appends every call to `calls`.
fn eval_dolphin(dir: &Path, out: &Path, replies: Vec<(u16, Value)>) -> std::process::Output {
    let db = dir.join("m.db");
    Store::open(&db).unwrap();
    let mcp = MCP.replace(
        "if r is None: ",
        "if r is None: open(sys.argv[1], 'a').write('call\\n'); ",
    );
    let task = dir.join("task.json");
    let body = json!({"persona": "p", "message": "go", "narrative_time": "2026-01-01", "apps": {
        "command": "python3", "args": ["-c", mcp, dir.join("calls")],
    }});
    std::fs::write(&task, body.to_string()).unwrap();
    cli()
        .env("PSIONIC_GATEWAY_URL", format!("{}/v1", serve(replies).0))
        .arg("eval-dolphin")
        .arg("--task")
        .arg(&task)
        .arg("--db")
        .arg(&db)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn eval_writes_unfinished_runs_and_checks_out_first() {
    let act = || reply("tool_use", json!([call("a", "send", json!({"to": "Al"}))]));
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("r.json");
    std::fs::write(&out, "x".repeat(100_000)).unwrap();
    let cut = reply("max_tokens", json!([{"type": "text", "text": "par"}]));
    let done = eval_dolphin(dir.path(), &out, vec![act(), cut]);
    assert!(!done.status.success());
    let run: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(
        (&run["stop"], &run["final_text"]),
        (&json!("max_tokens"), &json!("par"))
    );
    assert!(run["error"].is_string());
    assert!(dir.path().join("calls").exists());

    let dir = tempfile::tempdir().unwrap();
    let done = eval_dolphin(dir.path(), &dir.path().join("no/r.json"), vec![act()]);
    assert!(!done.status.success());
    assert!(!dir.path().join("calls").exists(), "the app acted");
}

#[tokio::test]
async fn app_output_is_capped_and_bad_stdout_bytes_are_skipped() {
    let mcp = MCP
        .replace(
            r#"r = {"content""#,
            r#"r = {"isError": m["params"]["arguments"]["to"] == "err", "content""#,
        )
        .replace(
            r#"m["params"]["arguments"]["to"]}"#,
            r#"m["params"]["arguments"]["to"] + "é" * 100000}"#,
        )
        .replace(
            "    print(",
            "    sys.stdout.buffer.write(b'\\xff\\xfe junk\\n'); sys.stdout.buffer.flush()\n    print(",
        );
    let dir = tempfile::tempdir().unwrap();
    let (gateway, _) = server(vec![
        reply(
            "tool_use",
            json!([
                call("a", "send", json!({"to": "Al"})),
                call("b", "send", json!({"to": "err"}))
            ]),
        ),
        reply("end_turn", json!([{"type": "text", "text": "done"}])),
    ]);
    let run = run_with(dir.path(), Mode::Direct, gateway, &mcp).await;
    let results = run.messages[2]["content"].as_array().unwrap();
    for (result, is_error) in results.iter().zip([false, true]) {
        let text = result["content"].as_str().unwrap();
        assert_eq!(result["is_error"], is_error);
        assert!(text.starts_with("sent "), "{}", &text[..50]);
        assert!(text.ends_with(" chars]") && text.chars().count() < 16_050);
    }
}

#[tokio::test]
async fn app_tool_names_are_made_valid_and_identical_in_both_modes() {
    let long = "x".repeat(200);
    let names = [
        "messages.send",
        "messages_send",
        "memory_search",
        "rlm",
        "é",
        &long,
        &long,
    ];
    let list: Vec<Value> = names
        .iter()
        .map(|n| json!({"name": n, "inputSchema": {"type": "object"}}))
        .collect();
    let mcp = MCP
        .replace(
            r#"[{"name": "send", "inputSchema": {"type": "object"}}]"#,
            &json!(list).to_string(),
        )
        .replace(r#""sent ""#, r#"m["params"]["name"] + " ""#);
    let mut exposed = Vec::new();
    for mode in [Mode::Rlm, Mode::Direct] {
        let dir = tempfile::tempdir().unwrap();
        let (gateway, seen) = server(vec![
            reply(
                "tool_use",
                json!([
                    call("a", "messages_send_2", json!({"to": "Al"})),
                    call("b", "messages_send", json!({"to": "Al"})),
                    call("c", "app_memory_search", json!({"to": "Al"}))
                ]),
            ),
            reply("end_turn", json!([{"type": "text", "text": "done"}])),
        ]);
        let run = run_with(dir.path(), mode, gateway, &mcp).await;
        let results = &run.messages[2]["content"];
        assert_eq!(results[0]["content"], "messages.send Al");
        assert_eq!(results[1]["content"], "messages_send Al");
        assert_eq!(results[2]["content"], "memory_search Al");
        let tools: Vec<String> = seen.lock().unwrap()[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_owned())
            .collect();
        let unique: std::collections::HashSet<_> = tools.iter().collect();
        assert_eq!(unique.len(), tools.len());
        assert!(tools.iter().all(|t| {
            (1..=128).contains(&t.len())
                && t.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
        }));
        exposed.push(tools[tools.len() - names.len()..].to_vec());
    }
    assert_eq!(exposed[0], exposed[1]);
}

#[tokio::test]
async fn sub_usage_counts_failed_and_abandoned_calls() {
    let cut = reply("max_tokens", json!([]));
    let (gateway, _) = server(vec![cut.clone()]);
    let request = SubModelRequest {
        json: true,
        ..Default::default()
    };
    match gateway.run(request).await {
        Err(RlmError::InferBilled { usage, .. }) => assert_eq!(usage.input_tokens, 10),
        other => panic!("{other:?}"),
    }

    let ok = || reply("end_turn", json!([{"type": "text", "text": "ok"}]));
    // The turn throws while the slow call is in flight, and the run ends before its reply.
    let throwing = "try { await infer.run('p', {json: true}) } catch {} \
        infer.run('wait 1500'); await infer.run('wait 100'); throw new Error('x')";
    let dir = tempfile::tempdir().unwrap();
    let (gateway, _) = server(vec![
        reply(
            "tool_use",
            json!([call("a", "rlm", json!({"code": throwing}))]),
        ),
        cut,
        ok(),
        ok(),
        reply("end_turn", json!([{"type": "text", "text": "done"}])),
    ]);
    let run = run(dir.path(), Mode::Rlm, gateway).await;
    assert_eq!(run.final_text, "done");
    assert_eq!(run.sub_usage.input_tokens, 30);
}

#[tokio::test]
async fn wrapped_schema_references_still_resolve() {
    let schema = json!({
        "$ref": "#/$defs/P",
        "$defs": {"P": {"type": "object", "properties": {"next": {"$ref": "#/$defs/P"}}}},
    });
    let list = json!({"type": "array", "items": {"$ref": "#"}});
    let answer = || {
        reply(
            "tool_use",
            json!([call("a", "reply", json!({"value": {"n": 1}}))]),
        )
    };
    let (gateway, seen) = server(vec![answer(), answer()]);
    for schema in [schema.clone(), list] {
        let request = SubModelRequest {
            schema: Some(schema),
            ..Default::default()
        };
        assert_eq!(
            gateway.run(request).await.unwrap().json,
            Some(json!({"n": 1}))
        );
    }
    let seen = seen.lock().unwrap();
    let sent = &seen[0]["tools"][0]["input_schema"];
    assert_eq!(sent["$defs"], schema["$defs"]);
    assert_eq!(sent["properties"]["value"], json!({"$ref": "#/$defs/P"}));
    let sent = &seen[1]["tools"][0]["input_schema"];
    assert_eq!(
        sent["properties"]["value"]["items"]["$ref"],
        "#/properties/value"
    );
}

#[tokio::test]
async fn wrapped_client_errors_are_not_retried() {
    let wrapped = |message: &str| {
        (
            502,
            json!({"type": "error", "error": {"type": "upstream_error", "message": message}}),
        )
    };
    let ok = || reply("end_turn", json!([{"type": "text", "text": "ok"}]));
    for (message, attempts) in [
        (
            r#"400 {"type":"error","error":{"type":"invalid_request_error"}}"#,
            1,
        ),
        ("upstream said invalid_request_error", 1),
        ("404 not found", 1),
        (
            r#"429 {"type":"error","error":{"type":"rate_limit_error"}}"#,
            2,
        ),
        ("529 overloaded", 2),
        ("connection reset", 2),
    ] {
        let (gateway, seen) = server(vec![wrapped(message), ok()]);
        let result = gateway.run(SubModelRequest::default()).await;
        assert_eq!(result.is_ok(), attempts == 2, "{message}");
        assert_eq!(seen.lock().unwrap().len(), attempts, "{message}");
    }
}

#[tokio::test]
async fn sub_calls_get_a_neutral_system_prompt_unless_one_is_given() {
    let ok = || reply("end_turn", json!([{"type": "text", "text": "ok"}]));
    let (gateway, seen) = server(vec![ok(), ok()]);
    for system in [None, Some("mine".to_owned())] {
        let request = SubModelRequest {
            system,
            ..Default::default()
        };
        gateway.run(request).await.unwrap();
    }
    let seen = seen.lock().unwrap();
    let default = seen[0]["system"].as_str().unwrap();
    assert!(!default.is_empty() && !default.contains("Claude"));
    assert_eq!(seen[1]["system"], "mine");
}

#[test]
fn memory_dir_is_confined() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryDir::create(dir.path()).unwrap();
    memory.write("a/b.md", "x").unwrap();
    std::os::unix::fs::symlink("/tmp", dir.path().join("link")).unwrap();
    for path in ["../x", "/tmp/x", ".env", "a/.x", "link/x", "link", "", "a"] {
        assert!(memory.write(path, "x").is_err(), "{path}");
    }
}

#[test]
fn cli_ingest_and_corpus_guard() {
    let dir = tempfile::tempdir().unwrap();
    let (db, file) = (dir.path().join("m.db"), dir.path().join("d.json"));
    std::fs::write(&file, r#"{"answer":"LEAK","sessions":[{"id":"s1","narrative_date":"2025-01-02","messages":["a","b"],"note":"LEAK"}]}"#).unwrap();
    assert!(
        cli()
            .args(["ingest", "--scope", "p", "--format", "dolphin-json", "--db"])
            .arg(&db)
            .arg(&file)
            .status()
            .unwrap()
            .success()
    );
    let rows: String = rusqlite::Connection::open(&db)
        .unwrap()
        .query_row(
            "select group_concat(session_id||seq||ts||text) from entries",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(rows, "s102025-01-02a,s112025-01-02b");
    // Later runs with a missing database must not create one.
    for args in [&["--code", "return 1"][..], &["hello"]] {
        let missing = dir.path().join("typo.db");
        let out = cli()
            .args(["rlm", "--scope", "p", "--db"])
            .arg(&missing)
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(String::from_utf8_lossy(&out.stderr).contains("no database"));
        assert!(!missing.exists());
    }
    std::fs::create_dir(dir.path().join("inputs")).unwrap();
    std::fs::write(dir.path().join("inputs/a.md"), "x").unwrap();
    for sums in [None, Some("00  inputs/a.md\n"), Some("")] {
        if let Some(sums) = sums {
            std::fs::write(dir.path().join("SHA256SUMS"), sums).unwrap();
        }
        let out = cli()
            .arg("eval-frontier")
            .arg("--corpus")
            .arg(dir.path())
            .arg("--db")
            .arg(&db)
            .arg("--out")
            .arg(dir.path().join("o"))
            .output()
            .unwrap();
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("corpus"));
    }
}

#[tokio::test]
async fn refusal_runs_no_tool_and_ends_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("memory");
    let (gateway, _) = server(vec![reply(
        "refusal",
        json!([call(
            "t1",
            "write_memory",
            json!({"path": "a.md", "content": "x"})
        )]),
    )]);
    let memory = MemoryDir::create(&out).unwrap();
    let run = run_agent(AgentConfig {
        db_path: {
            let db = dir.path().join("m.db");
            psionic_rlm::store::Store::open(&db).unwrap();
            db
        },
        scope: "p".into(),
        session_id: "s".into(),
        prompt: "go".into(),
        mode: Mode::Direct,
        model: "claude-sonnet-5-6".into(),
        gateway,
        assets: Assets::load(None).unwrap(),
        limits: Limits::default(),
        max_turns: 3,
        apps: None,
        memory_dir: Some(memory),
    })
    .await
    .unwrap();
    assert_eq!(run.stop, "refusal");
    assert!(run.tool_calls[0].is_error && !out.join("a.md").exists());
}

#[tokio::test]
async fn an_overflowed_reply_runs_no_tool() {
    let dir = tempfile::tempdir().unwrap();
    let (gateway, _) = server(vec![
        reply(
            "model_context_window_exceeded",
            json!([call("t1", "nothing", json!({}))]),
        ),
        reply("end_turn", json!([{"type": "text", "text": "done"}])),
    ]);
    let run = run(dir.path(), Mode::Direct, gateway).await;
    let result = &run.messages[run.messages.len() - 2]["content"][0]["content"];
    assert!(
        result.as_str().unwrap().starts_with("not executed"),
        "{result}"
    );
}
