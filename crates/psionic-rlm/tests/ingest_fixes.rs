#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::{path::Path, process::Command};

use psionic_rlm::{
    Limits,
    assets::Assets,
    scrub::scrub,
    search::{SearchOpts, Searcher},
    store::Store,
};
use serde_json::{Value, json};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_psionic-rlm-cli"))
}

fn dolphin(messages: &[&str]) -> Vec<u8> {
    json!({"sessions": [{"id": "s1", "narrative_date": "2026-01-01", "messages": messages}]})
        .to_string()
        .into_bytes()
}

fn command(db: &Path, format: &str, paths: &[&Path]) -> Command {
    let mut c = cli();
    c.args(["ingest", "--scope", "p", "--format", format, "--db"])
        .arg(db)
        .args(paths);
    c
}

fn run(db: &Path, format: &str, paths: &[&Path]) -> Value {
    let out = command(db, format, paths).output().unwrap();
    assert!(out.status.success(), "{out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

fn count(db: &Path, table: &str) -> i64 {
    rusqlite::Connection::open(db)
        .unwrap()
        .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
        .unwrap()
}

#[test]
fn ingest_identity_table() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let secret = "my key password=hunter2hunter2hunter2 ok";
    // (file, messages, rows afterwards)
    let cases: &[(&str, &[&str], i64)] = &[
        ("r1", &["yes", "ok", "yes"], 3),
        ("r1", &["yes", "ok", "yes"], 3),
        ("r2", &["ok"], 4),
        ("r1", &["yes", "ok", "yes", "new"], 5),
        ("s", &[secret, "next"], 7),
        ("s", &[secret, "next"], 7),
        ("s", &[secret, "next", "more"], 8),
    ];
    for (name, messages, rows) in cases {
        let file = dir.path().join(name);
        std::fs::write(&file, dolphin(messages)).unwrap();
        run(&db, "dolphin-json", &[&file]);
        assert_eq!(count(&db, "entries"), *rows, "{name} {messages:?}");
    }
}

#[test]
fn concurrent_ingests_keep_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    Store::open(&db).unwrap();
    let children: Vec<_> = (0..16)
        .map(|n| {
            let file = dir.path().join(format!("c{n}"));
            let messages: Vec<String> = (0..50).map(|i| format!("{n}-{i}")).collect();
            let refs: Vec<&str> = messages.iter().map(String::as_str).collect();
            std::fs::write(&file, dolphin(&refs)).unwrap();
            command(&db, "dolphin-json", &[&file]).spawn().unwrap()
        })
        .collect();
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    assert_eq!(count(&db, "entries"), 800);
}

#[test]
fn dirs_keep_both_and_bad_bytes_are_read_lossily() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    for (root, text) in [(&a, "one"), (&b, "two")] {
        std::fs::create_dir(root).unwrap();
        std::fs::write(root.join("README.md"), text).unwrap();
    }
    for _ in 0..2 {
        run(&db, "dir", &[&a, &b]);
        assert_eq!(count(&db, "docs"), 2);
    }
    let t = dir.path().join("t.jsonl");
    std::fs::write(&t, b"\xEF\xBB\xBF{\"role\":\"user\",\"content\":\"a\"}\n{\"role\":\"user\",\"content\":\"\xe9\"}\n").unwrap();
    assert_eq!(run(&db, "jsonl", &[&t])["entries"], 2);
    let out = command(&db, "jsonl", &[&dir.path().join("gone.jsonl")])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("gone.jsonl"));
}

#[test]
fn scope_and_corpus_checks() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let file = dir.path().join("f");
    std::fs::write(&file, dolphin(&["a"])).unwrap();
    run(&db, "dolphin-json", &[&file]);
    let out = cli()
        .args(["rlm", "--scope", "typo", "--code", "return 1", "--db"])
        .arg(&db)
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown scope"));
    std::fs::create_dir(dir.path().join("inputs")).unwrap();
    std::fs::write(dir.path().join("inputs/a\\b.md"), "x").unwrap();
    // As `cd inputs && sha256sum` writes it.
    let sum = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881";
    std::fs::write(
        dir.path().join("SHA256SUMS"),
        format!("\\{sum}  a\\\\b.md\n"),
    )
    .unwrap();
    let out = cli()
        .args(["eval-frontier", "--corpus"])
        .arg(dir.path())
        .arg("--db")
        .arg(&db)
        .arg("--out")
        .arg(dir.path().join("o"))
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && error.contains("m.db is not empty"),
        "{error}"
    );
}

#[test]
fn assets_are_validated() {
    for (name, text) in [
        ("weights.json", r#"{"ftss":1}"#),
        ("weights.json", r#"{"fts":-1}"#),
        ("weights.json", r#"{"rrf_k":-60}"#),
        ("weights.json", r#"{"candidates":0}"#),
        ("weights.json", r#"{"candidates":1e18}"#),
        (
            "strategies.json",
            r#"[{"name":"","when":"","recipe":"","verifiedBySession":""}]"#,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(name), text).unwrap();
        assert!(Assets::load(Some(dir.path())).is_err(), "{text}");
    }
    Assets::load(None).unwrap();
}

#[test]
fn scrubber_table() {
    for text in [
        "token: 2024-01-15T10:30:00Z",
        "Reset your password: https://example.com/reset/2024",
        "Token: approximately1500 per page",
        "password: minimum-length-is-12-characters",
        "secret: projects/acme/secrets/db-pass/versions/3",
        "PASSWORD=$DB_PASSWORD",
        "if token == \"endofsentence\":",
        "error: unexpected token: `identifier123`",
        "password=\"your-password-here\"",
        "bearer internationalization-responsibilities",
    ] {
        assert_eq!(scrub(text), text);
    }
    for (text, secret) in [
        ("DB_PASSWORD: 'correct horse battery 9'", "horse"),
        (
            "1: -----BEGIN PRIVATE KEY-----\n2: MIIEowIBAAKCAQEA7bq3Zx9PvLm2QwErTyUiOpAsDfGh\n3: -----END PRIVATE KEY-----",
            "MIIE",
        ),
        ("id ASIAABCDEFGHIJKLMNOP", "ASIAABCD"),
        ("https://bob:s3cretpw@example.com/x", "s3cretpw"),
        ("Authorization: Basic Ym9iOnMzY3JldA==", "Ym9i"),
    ] {
        let clean = scrub(text);
        assert!(!clean.contains(secret), "{clean}");
        assert_eq!(scrub(&clean), clean);
    }
}

#[test]
fn snippets_show_folded_and_stemmed_matches() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let mut store = Store::open(&db).unwrap();
    let cases = [
        ("istanbul", "İSTANBUL"),
        ("café", "cafe\u{301}"),
        ("running zebras", "zebra"),
    ];
    for (i, (_, word)) in cases.iter().enumerate() {
        let entry = psionic_rlm::store::NewEntry {
            session_id: format!("s{i}"),
            text: format!("{}{word}{}", "pad ".repeat(100), " tail".repeat(100)),
            ..Default::default()
        };
        store.insert_entries("p", &[entry]).unwrap();
    }
    let searcher =
        Searcher::open(&db, &["p".into()], &Limits::default(), Default::default()).unwrap();
    for (i, (query, word)) in cases.iter().enumerate() {
        let opts = SearchOpts {
            snippet_chars: 40,
            session_id: Some(format!("s{i}")),
            ..Default::default()
        };
        let hits = searcher.search(query, &opts).unwrap();
        assert!(hits[0].text.contains(word), "{query}: {}", hits[0].text);
    }
}

#[test]
fn edited_and_truncated_transcripts_add_only_what_diverges() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let file = dir.path().join("f");
    // (messages, rows afterwards)
    let cases: &[(&[&str], i64)] = &[
        (&["a", "b", "c", "d"], 4),
        (&["a", "b"], 4),
        (&["a", "b", "e"], 5),
        (&["a", "b", "e"], 5),
        (&["a", "B", "e"], 7),
        (&["a", "B", "e"], 7),
    ];
    for (messages, rows) in cases {
        std::fs::write(&file, dolphin(messages)).unwrap();
        run(&db, "dolphin-json", &[&file]);
        assert_eq!(count(&db, "entries"), *rows, "{messages:?}");
    }
}

fn rlm(db: &Path, scope: &str) -> std::process::Output {
    cli()
        .args(["rlm", "--scope", scope, "--code", "return 1", "--db"])
        .arg(db)
        .env("PSIONIC_GATEWAY_URL", "http://127.0.0.1:9")
        .output()
        .unwrap()
}

#[test]
fn foreign_databases_are_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("f.db");
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch("CREATE TABLE mine(x)").unwrap();
    drop(conn);
    let before = std::fs::read(&db).unwrap();
    let out = rlm(&db, "x");
    assert!(String::from_utf8_lossy(&out.stderr).contains("not a memory database"));
    assert_eq!(std::fs::read(&db).unwrap(), before);
}

#[test]
fn an_ingested_empty_scope_is_known() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let file = dir.path().join("f");
    std::fs::write(&file, r#"{"sessions":[]}"#).unwrap();
    run(&db, "dolphin-json", &[&file]);
    assert!(!String::from_utf8_lossy(&rlm(&db, "p").stderr).contains("unknown scope"));
    assert!(String::from_utf8_lossy(&rlm(&db, "q").stderr).contains("unknown scope"));
}

#[test]
fn a_symlink_is_skipped_by_dir_ingest() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let docs = dir.path().join("sd");
    std::fs::create_dir(&docs).unwrap();
    std::fs::write(docs.join("a.md"), "a").unwrap();
    std::os::unix::fs::symlink("/etc/hostname", docs.join("l")).unwrap();
    let report = run(&db, "dir", &[&docs]);
    assert_eq!(
        (&report["docs"], &report["skipped"]),
        (&json!(1), &json!(1))
    );
}
