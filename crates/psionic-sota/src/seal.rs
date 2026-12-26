//! `manifest.json` (hashes of the reports and gates) and `ledger.jsonl` (hash chain of manifests).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::sha256_hex;
use crate::verify::parse_gates;

pub const MANIFEST: &str = "manifest.json";
pub const LEDGER: &str = "ledger.jsonl";
pub const VERDICTS: &str = "verdicts.json";

/// `prev` of the first ledger entry.
const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub gates_sha256: String,
    /// Report path, relative to the results directory, to sha256.
    pub reports: BTreeMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerEntry {
    pub seq: u64,
    pub manifest_sha256: String,
    /// sha256 of the previous ledger line, without its newline.
    pub prev: String,
}

/// The `suite` field, the only part of a report that `seal` looks at.
#[derive(Deserialize)]
struct SuiteName {
    suite: String,
}

/// Contents of every `*.json` report under `dir`, by relative path. Anything else, except the
/// files this tool writes at the top level, is added to `errors`; so are symlinks.
pub fn read_reports(dir: &Path, errors: &mut Vec<String>) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut reports = BTreeMap::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(subdir) = pending.pop() {
        let full = dir.join(&subdir);
        for entry in fs::read_dir(&full).with_context(|| format!("reading {}", full.display()))? {
            let entry = entry?;
            let path = subdir.join(entry.file_name());
            let kind = entry.file_type()?;
            let Some(name) = path.to_str() else {
                errors.push(format!("{path:?}: file name is not UTF-8"));
                continue;
            };
            if kind.is_dir() {
                pending.push(path);
            } else if !kind.is_file() {
                errors.push(format!("{name:?}: not a regular file"));
            } else if [MANIFEST, LEDGER, VERDICTS].contains(&name) {
                continue;
            } else if name.ends_with(".json") {
                let bytes = fs::read(entry.path()).with_context(|| format!("reading {name}"))?;
                reports.insert(name.to_string(), bytes);
            } else {
                errors.push(format!("{name:?}: unexpected file"));
            }
        }
    }
    Ok(reports)
}

/// Suite names are `[a-z0-9_]+` and must not collide with the files this tool writes.
pub fn check_suite_name(suite: &str) -> Result<()> {
    let valid = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_';
    ensure!(
        !suite.is_empty() && suite.bytes().all(valid) && !["manifest", "verdicts"].contains(&suite),
        "invalid suite name {suite:?}"
    );
    Ok(())
}

/// Checks the suite held by the report at `path`: a valid name, equal to the file stem.
pub fn check_report_name(path: &str, suite: &str) -> Result<()> {
    check_suite_name(suite)?;
    let file = path.rsplit('/').next().unwrap_or(path);
    ensure!(
        file.strip_suffix(".json") == Some(suite),
        "holds suite {suite:?}"
    );
    Ok(())
}

/// Checks the chain and returns its last entry with the hash the next entry must link to.
pub fn check_ledger(text: &str) -> Result<(Option<LedgerEntry>, String)> {
    let mut last = None;
    let mut prev = GENESIS.to_string();
    for (i, line) in text.lines().enumerate() {
        let entry: LedgerEntry = serde_json::from_str(line)
            .with_context(|| format!("ledger line {} is malformed", i + 1))?;
        ensure!(
            entry.seq == i as u64,
            "ledger line {} has seq {}",
            i + 1,
            entry.seq
        );
        ensure!(entry.prev == prev, "ledger chain broken at line {}", i + 1);
        prev = sha256_hex(line.as_bytes());
        last = Some(entry);
    }
    Ok((last, prev))
}

/// Writes the manifest and appends its ledger entry. Refuses to extend a broken ledger.
pub fn seal(dir: &Path, gates: &Path) -> Result<LedgerEntry> {
    let mut errors = Vec::new();
    let reports = read_reports(dir, &mut errors)?;
    ensure!(errors.is_empty(), "{}", errors.join("; "));
    ensure!(!reports.is_empty(), "no reports in {}", dir.display());
    for (path, bytes) in &reports {
        serde_json::from_slice(bytes)
            .context("reading its suite")
            .and_then(|r: SuiteName| check_report_name(path, &r.suite))
            .with_context(|| path.clone())?;
    }
    let gates = fs::read(gates).with_context(|| format!("reading {}", gates.display()))?;
    parse_gates(&gates).context("gates")?;

    let ledger_path = dir.join(LEDGER);
    let mut ledger = if ledger_path.exists() {
        fs::read_to_string(&ledger_path)?
    } else {
        String::new()
    };
    let (last, prev) = check_ledger(&ledger)?;

    let manifest = Manifest {
        gates_sha256: sha256_hex(&gates),
        reports: reports
            .into_iter()
            .map(|(name, bytes)| (name, sha256_hex(&bytes)))
            .collect(),
    };
    let manifest = serde_json::to_string_pretty(&manifest)? + "\n";
    let entry = LedgerEntry {
        seq: last.map_or(0, |e| e.seq + 1),
        manifest_sha256: sha256_hex(manifest.as_bytes()),
        prev,
    };
    if !ledger.is_empty() && !ledger.ends_with('\n') {
        ledger.push('\n');
    }
    ledger += &serde_json::to_string(&entry)?;
    ledger.push('\n');
    fs::write(dir.join(MANIFEST), manifest)?;
    fs::write(ledger_path, ledger)?;
    Ok(entry)
}
