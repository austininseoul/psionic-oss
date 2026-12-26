#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn every_line_gets_one_reply_and_the_database_persists() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("s.db");
    let run = |input: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_psionic-strategies-cli"))
            .args(["run", "--mode", "full", "--db"])
            .arg(&db)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let first = run(concat!(
        r#"{"op":"entry","id":7,"user":"a","profile":"p","project":"x","session":"s","seq":0,"ts":10,"role":"user","text":"no, drop the changelog"}"#,
        "\nnot json\n",
        r#"{"op":"learn","user":"a","profile":"p","project":"x","session":"s","query":"release notes","ts":20,"gold":[7]}"#,
        "\n",
    ));
    let lines: Vec<&str> = first.lines().collect();
    assert_eq!(lines[0], r#"{"ok":true}"#);
    assert!(lines[1].starts_with(r#"{"error":"#));
    assert_eq!(lines[2], r#"{"ok":true,"strategies":2}"#);
    let second = run(concat!(
        r#"{"op":"search","qid":"q","user":"a","profile":"p","project":"y","query":"changelog","ts":30,"k":5}"#,
        "\n",
        r#"{"op":"outcome","user":"a","profile":"p","name":"cue:no","session":"t","success":true,"ts":30}"#,
        "\n",
        r#"{"op":"strategies","user":"b","profile":"p"}"#,
        "\n",
    ));
    let second_lines: Vec<serde_json::Value> = second
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        second_lines,
        vec![
            serde_json::json!({"ids": [7], "qid": "q"}),
            serde_json::json!({"ok": true, "state": "promoted"}),
            serde_json::json!({"strategies": []}),
        ]
    );
}
