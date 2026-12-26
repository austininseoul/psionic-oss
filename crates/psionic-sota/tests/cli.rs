//! Drives the real binary against temporary results directories.

use std::ffi::OsStr;
use std::fs;
use std::os::fd::OwnedFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

struct Dir(PathBuf);

impl Dir {
    fn new(test: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("psionic-sota-{}-{test}", std::process::id()));
        fs::create_dir_all(path.join("results"))?;
        Ok(Dir(path))
    }

    fn results(&self) -> PathBuf {
        self.0.join("results")
    }

    fn write(&self, name: &str, text: &str) -> Result<String> {
        let path = self.0.join(name);
        fs::write(&path, text)?;
        path_str(&path).map(str::to_string)
    }

    fn report(&self, report: &Value) -> Result<()> {
        let suite = report["suite"]
            .as_str()
            .context("report missing string suite")?;
        let name = format!("results/{suite}.json");
        self.write(&name, &report.to_string())?;
        Ok(())
    }

    fn gates(&self, gates: Value) -> Result<()> {
        self.write("gates.json", &gates.to_string())?;
        Ok(())
    }

    fn seal(&self) -> Result<()> {
        let (code, out) = self.run("seal")?;
        assert_eq!(code, 0, "{out}");
        Ok(())
    }

    fn run(&self, command: &str) -> Result<(i32, String)> {
        let gates = self.0.join("gates.json");
        let results = self.results();
        cli(&[
            command,
            "--results",
            path_str(&results)?,
            "--gates",
            path_str(&gates)?,
        ])
    }

    /// Seals, then expects `verify` to fail with exactly this one integrity error.
    fn assert_unsound(&self, expected: &str) -> Result<()> {
        self.seal()?;
        self.assert_integrity_failure(expected)
    }

    fn assert_integrity_failure(&self, expected: &str) -> Result<()> {
        let (code, out) = self.run("verify")?;
        assert_eq!(code, 1, "{out}");
        assert_eq!(out.lines().count(), 1, "{out}");
        assert!(out.contains(expected), "{out}");
        assert_eq!(self.verdicts()?["gates"], json!([]));
        Ok(())
    }

    fn verdicts(&self) -> Result<Value> {
        Ok(serde_json::from_slice(&fs::read(
            self.results().join("verdicts.json"),
        )?)?)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn path_str(p: &Path) -> Result<&str> {
    p.to_str()
        .ok_or_else(|| anyhow!("non-UTF-8 path: {}", p.display()))
}

fn cli(args: &[&str]) -> Result<(i32, String)> {
    let out = Command::new(env!("CARGO_BIN_EXE_psionic-sota"))
        .args(args)
        .output()?;
    let text = String::from_utf8(out.stdout)? + &String::from_utf8(out.stderr)?;
    let code = out
        .status
        .code()
        .context("child terminated by signal without exit code")?;
    Ok((code, text))
}

/// Group a scores 1 and 1, group b scores 0: mean 66.67, macro 50.
fn report(suite: &str) -> Value {
    json!({
        "schema": "psionic-sota-report/1", "suite": suite, "metric": "accuracy", "tier": "live",
        "judge": "judge-1", "answer_models": ["m"], "dataset": {"name": "d", "sha256": "a".repeat(64)},
        "source": null, "aggregation": "mean", "n": 3, "errors": 1,
        "headline_pct": 66.67, "claimed_pct": 70.0,
        "rows": [
            {"id": "1", "group": "a", "score": 1.0},
            {"id": "2", "group": "a", "score": 1.0},
            {"id": "3", "group": "b", "score": 0.0}
        ],
        "notes": []
    })
}

fn reference_only(suite: &str) -> Value {
    let mut r = report(suite);
    r["tier"] = json!("reference_only");
    r["rows"] = json!([]);
    r["errors"] = json!(0);
    r["headline_pct"] = Value::Null;
    r
}

fn gate(suite: &str, op: &str, target: f64, judge: Option<&str>) -> Value {
    json!({"suite": suite, "target_pct": target, "op": op, "required_judge": judge,
           "requires_live": true, "expected_n": 3, "dataset_sha256": "a".repeat(64), "why": "test"})
}

/// One sound, sealed report that meets its gate.
fn sealed(test: &str) -> Result<Dir> {
    let dir = Dir::new(test)?;
    dir.report(&report("s"))?;
    dir.gates(json!([gate("s", ">=", 66.67, Some("judge-1"))]))?;
    dir.seal()?;
    Ok(dir)
}

#[test]
fn sealed_results_verify_and_reseal() -> Result<()> {
    let dir = sealed("ok")?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("MET"), "{out}");
    dir.seal()?;
    assert_eq!(dir.run("verify")?.0, 0);
    let ledger = fs::read_to_string(dir.results().join("ledger.jsonl"))?;
    assert_eq!(ledger.lines().count(), 2);
    Ok(())
}

#[test]
fn edits_after_sealing_fail() -> Result<()> {
    let dir = sealed("edit")?;
    let mut score = report("s");
    // Same mean, so only the hash can reveal it.
    score["rows"][0]["score"] = json!(0.0);
    score["rows"][2]["score"] = json!(1.0);
    dir.report(&score)?;
    dir.assert_integrity_failure("s.json: modified")?;

    let mut headline = report("s");
    headline["headline_pct"] = json!(99.0);
    dir.report(&headline)?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 1);
    assert!(
        out.contains("s.json: modified") && out.contains("headline_pct 99"),
        "{out}"
    );
    Ok(())
}

#[test]
fn missing_extra_and_gate_edits_fail() -> Result<()> {
    let dir = sealed("files")?;
    dir.report(&report("extra"))?;
    dir.assert_integrity_failure("extra.json: extra")?;
    fs::remove_file(dir.results().join("extra.json"))?;

    fs::remove_file(dir.results().join("s.json"))?;
    dir.assert_integrity_failure("s.json: missing")?;
    dir.report(&report("s"))?;

    dir.gates(json!([gate("s", ">=", 1.0, None)]))?;
    dir.assert_integrity_failure("gates file: modified")?;
    Ok(())
}

#[test]
fn subdirectories_are_sealed_but_never_gated() -> Result<()> {
    let dir = Dir::new("subdir")?;
    fs::create_dir_all(dir.results().join("base/deep"))?;
    dir.report(&report("s"))?;
    dir.write("results/base/s.json", &reference_only("s").to_string())?;
    dir.write("results/base/deep/only.json", &report("only").to_string())?;
    dir.gates(json!([
        gate("s", ">=", 1.0, None),
        gate("only", ">=", 1.0, None)
    ]))?;
    dir.seal()?;
    let manifest = fs::read_to_string(dir.results().join("manifest.json"))?;
    assert!(manifest.contains("\"base/deep/only.json\""), "{manifest}");

    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 2, "{out}");
    let verdicts = dir.verdicts()?;
    assert_eq!(verdicts["gates"][0]["verdict"], "MET");
    assert_eq!(verdicts["gates"][1]["verdict"], "NO_EVIDENCE");
    assert_eq!(verdicts["ungated"], json!(["base/deep/only", "base/s"]));

    let mut bad = report("only");
    bad["n"] = json!(4);
    dir.write("results/base/deep/only.json", &bad.to_string())?;
    dir.assert_unsound("base/deep/only.json: n is 4")?;

    dir.write("results/base/deep/only.json", &report("only").to_string())?;
    dir.assert_integrity_failure("base/deep/only.json: modified")?;
    fs::remove_file(dir.results().join("base/deep/only.json"))?;
    dir.assert_integrity_failure("base/deep/only.json: missing")?;
    Ok(())
}

#[test]
fn unexpected_files_fail_seal_and_verify() -> Result<()> {
    let dir = sealed("unexpected")?;
    fs::create_dir(dir.results().join("sub"))?;
    let mut names: Vec<(&[u8], &str)> = vec![
        (b"notes.txt", "\"notes.txt\": unexpected file"),
        (b"OTHER.JSON", "\"OTHER.JSON\": unexpected file"),
        (b".hidden", "\".hidden\": unexpected file"),
        (b"sub/ledger.jsonl", "\"sub/ledger.jsonl\": unexpected file"),
    ];
    if !cfg!(target_os = "macos") {
        // APFS rejects non-UTF-8 filenames at the kernel level (EILSEQ).
        names.push((b"bad\xff.json", "file name is not UTF-8"));
        names.push((b"sub/bad\xff", "file name is not UTF-8"));
    }
    for (name, expected) in names {
        let file = dir.results().join(OsStr::from_bytes(name));
        fs::write(&file, "{}")?;
        dir.assert_integrity_failure(expected)?;
        let (code, out) = dir.run("seal")?;
        assert_eq!(code, 1, "{out}");
        assert!(out.contains(expected), "{out}");
        fs::remove_file(file)?;
    }

    std::os::unix::fs::symlink("s.json", dir.results().join("link.json"))?;
    dir.assert_integrity_failure("not a regular file")?;
    assert_eq!(dir.run("seal")?.0, 1);
    Ok(())
}

#[test]
fn bad_suite_names_fail_seal_and_verify() -> Result<()> {
    let dir = sealed("names")?;
    fs::create_dir(dir.results().join("sub"))?;
    for (file, suite, expected) in [
        ("Upper.json", "Upper", "invalid suite name"),
        ("a-b.json", "a-b", "invalid suite name"),
        (".json", "", "invalid suite name"),
        ("sub/manifest.json", "manifest", "invalid suite name"),
        ("sub/verdicts.json", "verdicts", "invalid suite name"),
        ("other.json", "s", "other.json: holds suite \"s\""),
    ] {
        let name = format!("results/{file}");
        dir.write(&name, &report(suite).to_string())?;
        for command in ["seal", "verify"] {
            let (code, out) = dir.run(command)?;
            assert_eq!(code, 1, "{file}: {out}");
            assert!(out.contains(expected), "{file}: {out}");
        }
        fs::remove_file(dir.0.join(name))?;
    }

    dir.gates(json!([gate("sub/s", ">=", 1.0, None)]))?;
    let (code, out) = dir.run("seal")?;
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("invalid suite name \"sub/s\""), "{out}");
    Ok(())
}

#[test]
fn failed_verify_leaves_no_stale_verdicts() -> Result<()> {
    let dir = sealed("stale")?;
    assert_eq!(dir.run("verify")?.0, 0);
    assert!(dir.results().join("verdicts.json").exists());
    fs::remove_file(dir.0.join("gates.json"))?;
    assert_eq!(dir.run("verify")?.0, 1);
    assert!(!dir.results().join("verdicts.json").exists());
    Ok(())
}

#[test]
fn closed_stdout_keeps_the_exit_code() -> Result<()> {
    let dir = sealed("pipe")?;
    let (reader, writer) = UnixStream::pair()?;
    drop(reader);
    let results = dir.results();
    let out = Command::new(env!("CARGO_BIN_EXE_psionic-sota"))
        .args(["verify", "--results", path_str(&results)?, "--gates"])
        .arg(dir.0.join("gates.json"))
        .stdout(OwnedFd::from(writer))
        .output()?;
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    Ok(())
}

#[test]
fn broken_ledger_fails() -> Result<()> {
    let dir = sealed("ledger")?;
    dir.seal()?;
    let ledger = dir.results().join("ledger.jsonl");
    let original = fs::read_to_string(&ledger)?;
    let (first, second) = original
        .trim_end()
        .split_once('\n')
        .context("expected two ledger lines")?;

    // Rewriting history breaks the link held by the next entry.
    let mut entry: Value = serde_json::from_str(first)?;
    entry["manifest_sha256"] = json!("0".repeat(64));
    fs::write(&ledger, format!("{entry}\n{second}\n"))?;
    dir.assert_integrity_failure("ledger chain broken at line 2")?;
    assert_eq!(
        dir.run("seal")?.0,
        1,
        "seal must not extend a broken ledger"
    );

    // A dropped entry leaves a gap in the sequence.
    fs::write(&ledger, format!("{second}\n"))?;
    dir.assert_integrity_failure("ledger line 1 has seq 1")?;

    fs::write(&ledger, "")?;
    dir.assert_integrity_failure("ledger is empty")?;
    Ok(())
}

#[test]
fn unsound_reports_fail_even_when_sealed() -> Result<()> {
    let cases: [(&str, &str, Value, &str); 9] = [
        (
            "headline",
            "/headline_pct",
            json!(66.68),
            "rows give 66.6667",
        ),
        ("range", "/rows/0/score", json!(1.0001), "outside 0..1"),
        ("dup", "/rows/1/id", json!("1"), "duplicate row id"),
        ("n", "/n", json!(4), "n is 4 but there are 3 rows"),
        ("errors", "/errors", json!(2), "2 errors but only 1 rows"),
        ("schema", "/schema", json!("other/1"), "schema is"),
        ("tier", "/tier", json!("vibes"), "schema violation"),
        ("null", "/headline_pct", Value::Null, "headline_pct is null"),
        ("sha", "/dataset/sha256", json!("abc"), "is not a sha256"),
    ];
    for (name, pointer, value, expected) in cases {
        let dir = Dir::new(name)?;
        dir.gates(json!([gate("s", ">=", 1.0, None)]))?;
        let mut r = report("s");
        *r.pointer_mut(pointer).context("missing json pointer")? = value;
        dir.report(&r)?;
        dir.assert_unsound(expected)?;
    }

    let dir = Dir::new("absent")?;
    dir.gates(json!([gate("s", ">=", 1.0, None)]))?;
    let mut r = report("s");
    r.as_object_mut()
        .context("report not object")?
        .remove("judge");
    dir.report(&r)?;
    dir.assert_unsound("missing field `judge`")?;

    dir.write(
        "results/s.json",
        &report("s").to_string().replace("66.67", "NaN"),
    )?;
    let (code, out) = dir.run("seal")?;
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("s.json: reading its suite"), "{out}");

    let mut r = reference_only("s");
    r["headline_pct"] = json!(70.0);
    dir.report(&r)?;
    dir.assert_unsound("reference_only report carries a headline")?;

    let mut r = reference_only("s");
    r["errors"] = json!(1);
    dir.report(&r)?;
    dir.assert_unsound("reference_only report has 1 errors")?;
    Ok(())
}

#[test]
fn wrong_count_or_dataset_is_incomplete() -> Result<()> {
    let dir = Dir::new("incomplete")?;
    let sha = "a".repeat(64);
    let mut hashed = report("s");
    hashed["dataset"]["sha256"] = json!(sha);
    let mut recomputed = hashed.clone();
    recomputed["tier"] = json!("recomputed");
    let other = json!("b".repeat(64));
    for (r, expected_n, dataset, judge, verdict) in [
        (&hashed, 3, json!(sha), "judge-1", "MET"),
        (&hashed, 3, Value::Null, "judge-1", "INCOMPLETE"),
        (&hashed, 4, json!(sha), "judge-1", "INCOMPLETE"),
        (&hashed, 2, json!(sha), "judge-1", "INCOMPLETE"),
        (&hashed, 3, other.clone(), "judge-1", "INCOMPLETE"),
        (
            &{
                let mut r = report("s");
                r["dataset"]["sha256"] = Value::Null;
                r
            },
            3,
            json!(sha),
            "judge-1",
            "INCOMPLETE",
        ),
        // Precedence over the judge, but not over the tier or missing rows.
        (&hashed, 4, json!(sha), "judge-2", "INCOMPLETE"),
        (&hashed, 3, json!(sha), "judge-2", "NOT_COMPARABLE"),
        (&recomputed, 4, other.clone(), "judge-1", "NOT_RERUN"),
        (&reference_only("s"), 4, other, "judge-1", "NO_EVIDENCE"),
    ] {
        dir.report(r)?;
        let mut g = gate("s", ">=", 1.0, Some(judge));
        g["expected_n"] = json!(expected_n);
        g["dataset_sha256"] = dataset;
        dir.gates(json!([g]))?;
        dir.seal()?;
        let (code, out) = dir.run("verify")?;
        assert_eq!(code, if verdict == "MET" { 0 } else { 2 }, "{out}");
        assert!(out.ends_with(&format!(" {verdict}\n")), "{verdict}: {out}");
        assert_eq!(dir.verdicts()?["gates"][0]["verdict"], verdict);
    }

    for field in ["expected_n", "dataset_sha256"] {
        let mut g = gate("s", ">=", 1.0, None);
        g.as_object_mut().context("gate not object")?.remove(field);
        dir.gates(json!([g]))?;
        let (code, out) = dir.run("seal")?;
        assert_eq!(code, 1, "{out}");
        assert!(out.contains(&format!("missing field `{field}`")), "{out}");
    }
    Ok(())
}

#[test]
fn each_gate_gets_one_verdict() -> Result<()> {
    let dir = Dir::new("verdicts")?;
    let mut macro_avg = report("macro");
    macro_avg["aggregation"] = json!("macro_by_group");
    macro_avg["headline_pct"] = json!(50.0);
    let mut recomputed = report("recomputed");
    recomputed["tier"] = json!("recomputed");
    for r in [
        macro_avg,
        recomputed,
        report("strict"),
        report("judge"),
        reference_only("ref"),
    ] {
        dir.report(&r)?;
    }
    dir.gates(json!([
        gate("macro", ">=", 50.0, None),
        gate("strict", ">", 66.67, None),
        gate("judge", ">=", 1.0, Some("judge-2")),
        // Not live and the wrong judge: NOT_RERUN takes precedence.
        gate("recomputed", ">=", 1.0, Some("judge-2")),
        gate("ref", ">=", 1.0, Some("judge-2")),
        gate("absent", ">=", 1.0, None),
    ]))?;
    dir.seal()?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 2, "{out}");
    let expected = [
        ("MET", json!(50.0)),
        ("BELOW_TARGET", json!(66.67)),
        ("NOT_COMPARABLE", json!(66.67)),
        ("NOT_RERUN", json!(66.67)),
        ("NO_EVIDENCE", Value::Null),
        ("NO_EVIDENCE", Value::Null),
    ];
    let verdicts = dir.verdicts()?;
    let lines: Vec<_> = out.lines().skip(1).collect();
    assert_eq!(lines.len(), expected.len());
    for (i, (verdict, score)) in expected.iter().enumerate() {
        assert_eq!(verdicts["gates"][i]["verdict"], *verdict);
        assert_eq!(verdicts["gates"][i]["score_pct"], *score);
        assert!(lines[i].ends_with(&format!(" {verdict}")), "{}", lines[i]);
    }
    Ok(())
}

#[test]
fn usage_errors_are_not_exit_2() -> Result<()> {
    assert_eq!(cli(&["verify"])?.0, 1);
    assert_eq!(cli(&["--help"])?.0, 0);
    Ok(())
}

#[test]
fn project_gates_file_is_valid() -> Result<()> {
    let dir = Dir::new("project-gates")?;
    dir.report(&report("s"))?;
    let gates_raw = include_str!("../../../benchmarks/sota_harness/gates.json");
    let expected_gates: Vec<serde_json::Value> = serde_json::from_str(gates_raw)?;
    dir.write("gates.json", gates_raw)?;
    dir.seal()?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 2, "{out}");
    assert_eq!(out.matches("NO_EVIDENCE").count(), expected_gates.len(), "{out}");
    Ok(())
}

#[test]
fn scan_finds_ids_and_copied_text_without_printing_it() -> Result<()> {
    let dir = Dir::new("scan")?;
    let question = json!({
        "question_id": "case-7", "question_type": "x",
        "question": "Which colour did the Otter's boat have in spring?",
        "gold_answer": "The boat was painted bright green by Ada",
        "answer_facts": ["Ada keeps seven spare paint tins at home", "Too short"]
    });
    let questions = dir.write("q.jsonl", &format!("{question}\n"))?;
    let scan = |text: &str| -> Result<(i32, String)> {
        let file = dir.write("submission.py", text)?;
        cli(&["scan", "--submission", &file, "--questions", &questions])
    };

    let clean = "x = 'case-77'\n# the boat was painted bright\nqst_id = dsid_abc + qst_123\n";
    let (code, out) = scan(clean)?;
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("1 benchmark texts too short"), "{out}");

    let dsid = format!("y = 'dsid_{}'", "0a".repeat(16));
    let root_prefix = path_str(&dir.0)?;
    for (text, expected) in [
        ("\nif id == 'case-7':", ":2: question_id"),
        ("ids = ['qst_0042']", ":1: generic"),
        (dsid.as_str(), ":1: generic"),
        ("# WHICH colour, did the otters boat", ":1: question text"),
        (
            "a = ('boat was painted '\n     'bright-green by')",
            ":1: gold_answer text",
        ),
        (
            "s = 'keeps seven\\nspare paint tins at'",
            ":1: answer_facts text",
        ),
    ] {
        let (code, out) = scan(text)?;
        assert_eq!(code, 1, "{text}: {out}");
        assert!(out.contains(expected), "{text}: {out}");
        assert!(out.starts_with(root_prefix), "{out}");
        assert!(
            !out.contains("painted") && !out.contains("seven"),
            "leaked text: {out}"
        );
    }
    Ok(())
}

#[test]
fn scan_rejects_undecodable_submissions() -> Result<()> {
    let dir = Dir::new("scan-encoding")?;
    let question = json!({"question_id": "case-7", "question": "", "gold_answer": "",
                          "answer_facts": []});
    let questions = dir.write("q.jsonl", &question.to_string())?;
    let file = dir.0.join("submission.py");
    let scan = |bytes: &[u8]| -> Result<(i32, String)> {
        fs::write(&file, bytes)?;
        cli(&[
            "scan",
            "--submission",
            path_str(&file)?,
            "--questions",
            &questions,
        ])
    };
    let rejected: [(&[u8], &str); 8] = [
        (b"x = '\xff'", "not valid UTF-8"),
        (b"x = 1\0", "contains NUL bytes"),
        (b"# coding: latin-1", "encoding \"latin-1\""),
        (b"#!/x\r\n# -*- coding: utf-7 -*-", "encoding \"utf-7\""),
        (b"\r \t\x0c# vim: fileencoding=rot13", "encoding \"rot13\""),
        (b"\xef\xbb\xbf#coding=utf_16", "encoding \"utf_16\""),
        (b"# coding: , coding:cp1252", "encoding \"cp1252\""),
        (b"# coding: utf-8\n# coding: big5", "encoding \"big5\""),
    ];
    for (bytes, expected) in rejected {
        let (code, out) = scan(bytes)?;
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("submission.py: "), "{out}");
        assert!(out.contains(expected), "{out}");
    }
    let accepted: [&[u8]; 5] = [
        b"# -*- coding: UTF-8 -*-",
        b"# coding=utf8",
        b"\n\n# coding: latin-1",
        b"coding = 'latin-1'",
        "\u{feff}x = 'é'".as_bytes(),
    ];
    for bytes in accepted {
        let (code, out) = scan(bytes)?;
        assert_eq!(code, 0, "{out}");
    }
    Ok(())
}

#[test]
fn scan_rejects_unusable_questions() -> Result<()> {
    let dir = Dir::new("scan-bad")?;
    let file = dir.write("a.py", "pass")?;
    for text in ["", "{\"question\": \"no id\"}"] {
        let questions = dir.write("q.jsonl", text)?;
        let (code, out) = cli(&["scan", "--submission", &file, "--questions", &questions])?;
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("error:"), "{out}");
    }
    Ok(())
}

#[test]
fn null_dataset_sha256_cannot_be_met() -> Result<()> {
    let dir = Dir::new("null-dataset-sha")?;
    let mut r = report("s");
    r["dataset"]["sha256"] = Value::Null;
    dir.report(&r)?;
    let mut g = gate("s", ">=", 1.0, Some("judge-1"));
    g["dataset_sha256"] = Value::Null;
    dir.gates(json!([g]))?;
    dir.seal()?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 2, "null dataset_sha256 must not return MET: {out}");
    assert_eq!(dir.verdicts()?["gates"][0]["verdict"], "INCOMPLETE");
    Ok(())
}

#[test]
fn source_sha256_mismatch_on_disk_fails_verify() -> Result<()> {
    let dir = Dir::new("source-disk-sha")?;
    let raw = dir.0.join("raw_output.json");
    fs::write(&raw, b"real bytes")?;
    let mut r = report("s");
    r["dataset"]["sha256"] = json!("a".repeat(64));
    r["source"] = json!({"path": "../raw_output.json", "sha256": "0".repeat(64)});
    dir.report(&r)?;
    let mut g = gate("s", ">=", 1.0, Some("judge-1"));
    g["dataset_sha256"] = json!("a".repeat(64));
    dir.gates(json!([g]))?;
    dir.assert_unsound("source ../raw_output.json sha256 mismatch")?;
    Ok(())
}

#[test]
fn system_under_test_kind_separates_rust_engine_from_python_harness() -> Result<()> {
    let dir = Dir::new("sut-kind")?;
    let harness = dir.0.join("harness.py");
    fs::write(&harness, b"print('ok')\n")?;
    let harness_sha = psionic_sota::sha256_hex(b"print('ok')\n");

    let mut py_report = report("s");
    py_report["system_under_test"] = json!({
        "kind": "python_harness",
        "path": "../harness.py",
        "sha256": harness_sha,
    });
    dir.report(&py_report)?;

    let mut g = gate("s", ">=", 1.0, Some("judge-1"));
    g["required_system_kind"] = json!("rust_engine");
    dir.gates(json!([g]))?;
    dir.seal()?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 2, "{out}");
    assert_eq!(dir.verdicts()?["gates"][0]["verdict"], "NOT_COMPARABLE");

    let mut rust_report = report("s");
    rust_report["system_under_test"] = json!({
        "kind": "rust_engine",
        "path": "../harness.py",
        "sha256": harness_sha,
    });
    dir.report(&rust_report)?;
    dir.seal()?;
    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 0, "{out}");
    assert_eq!(dir.verdicts()?["gates"][0]["verdict"], "MET");

    fs::write(&harness, b"print('tampered')\n")?;
    dir.assert_integrity_failure("system_under_test ../harness.py sha256 mismatch")?;
    Ok(())
}

#[test]
fn missing_system_under_test_with_pinned_sha256_fails_verify() -> Result<()> {
    let dir = Dir::new("missing-sut-sha")?;
    let harness = dir.0.join("harness.py");
    fs::write(&harness, b"print('ok')\n")?;
    let harness_sha = psionic_sota::sha256_hex(b"print('ok')\n");

    let mut r = report("s");
    r["system_under_test"] = json!({
        "kind": "python_harness",
        "path": "../harness.py",
        "sha256": harness_sha,
    });
    dir.report(&r)?;
    dir.gates(json!([gate("s", ">=", 1.0, Some("judge-1"))]))?;
    dir.seal()?;

    let (code, out) = dir.run("verify")?;
    assert_eq!(code, 0, "{out}");

    fs::remove_file(&harness)?;
    dir.assert_integrity_failure("system_under_test ../harness.py missing on disk")?;
    Ok(())
}
