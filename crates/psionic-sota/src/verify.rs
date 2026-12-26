//! Integrity checks over a sealed results directory, then one verdict per gate.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::report::{Report, SystemUnderTest, SystemUnderTestKind, Tier};
use crate::seal::{
    LEDGER, MANIFEST, Manifest, VERDICTS, check_ledger, check_report_name, check_suite_name,
    read_reports,
};
use crate::sha256_hex;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Op {
    #[serde(rename = ">=")]
    AtLeast,
    #[serde(rename = ">")]
    Above,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gate {
    pub suite: String,
    pub target_pct: f64,
    pub op: Op,
    #[serde(deserialize_with = "Option::deserialize")]
    pub required_judge: Option<String>,
    pub requires_live: bool,
    pub expected_n: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    pub dataset_sha256: Option<String>,
    #[serde(default)]
    pub required_system_kind: Option<SystemUnderTestKind>,
    pub why: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    Met,
    BelowTarget,
    NotComparable,
    Incomplete,
    NotRerun,
    NoEvidence,
}

#[derive(Debug, Serialize)]
pub struct GateResult {
    pub suite: String,
    pub verdict: Verdict,
    /// Recomputed from the rows, not copied from the report.
    pub score_pct: Option<f64>,
    pub claimed_pct: Option<f64>,
    pub op: Op,
    pub target_pct: f64,
    pub tier: Option<Tier>,
    pub judge: Option<String>,
    pub required_judge: Option<String>,
    pub n: Option<usize>,
    pub expected_n: usize,
    pub dataset_sha256: Option<String>,
    pub expected_dataset_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_under_test: Option<SystemUnderTest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub required_system_kind: Option<SystemUnderTestKind>,
}

#[derive(Debug, Serialize)]
pub struct Outcome {
    /// Any entry here voids the run: no gate is evaluated.
    pub integrity_errors: Vec<String>,
    pub gates: Vec<GateResult>,
    /// Reports no gate refers to, including every report in a subdirectory.
    pub ungated: Vec<String>,
}

impl Outcome {
    pub fn exit_code(&self) -> u8 {
        if !self.integrity_errors.is_empty() {
            1
        } else if self.gates.iter().any(|g| g.verdict != Verdict::Met) {
            2
        } else {
            0
        }
    }
}

/// Verifies `dir` against its seal, evaluates the gates and writes `verdicts.json`.
pub fn verify(dir: &Path, gates_path: &Path) -> Result<Outcome> {
    // First of all, so that no error below can leave stale verdicts behind.
    match fs::remove_file(dir.join(VERDICTS)) {
        Err(e) if e.kind() != ErrorKind::NotFound => {
            return Err(e).context("deleting the old verdicts.json");
        }
        _ => {}
    }
    let gates_bytes =
        fs::read(gates_path).with_context(|| format!("reading {}", gates_path.display()))?;
    let mut errors = Vec::new();
    let files = read_reports(dir, &mut errors)?;

    if let Err(e) = check_seal(dir, &files, &gates_bytes, &mut errors) {
        errors.push(format!("{e:#}"));
    }
    let reports = parse_reports(dir, &files, &mut errors);
    let gates = parse_gates(&gates_bytes).unwrap_or_else(|e| {
        errors.push(format!("gates: {e:#}"));
        Vec::new()
    });

    let mut outcome = Outcome {
        integrity_errors: errors,
        gates: Vec::new(),
        ungated: Vec::new(),
    };
    if outcome.integrity_errors.is_empty() {
        outcome.gates = gates
            .iter()
            .map(|g| evaluate(g, reports.get(&g.suite)))
            .collect();
        let gated: HashSet<_> = gates.iter().map(|g| &g.suite).collect();
        outcome.ungated = reports.into_keys().filter(|s| !gated.contains(s)).collect();
    }
    fs::write(
        dir.join(VERDICTS),
        serde_json::to_string_pretty(&outcome)? + "\n",
    )?;
    Ok(outcome)
}

fn check_seal(
    dir: &Path,
    files: &BTreeMap<String, Vec<u8>>,
    gates: &[u8],
    errors: &mut Vec<String>,
) -> Result<()> {
    let manifest_bytes = fs::read(dir.join(MANIFEST)).context("reading manifest.json")?;
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).context("parsing manifest.json")?;
    for (name, hash) in &manifest.reports {
        match files.get(name) {
            None => errors.push(format!("{name}: missing, but listed in the manifest")),
            Some(bytes) if sha256_hex(bytes) != *hash => {
                errors.push(format!("{name}: modified since it was sealed"));
            }
            Some(_) => {}
        }
    }
    for name in files.keys().filter(|n| !manifest.reports.contains_key(*n)) {
        errors.push(format!("{name}: extra, not listed in the manifest"));
    }
    if sha256_hex(gates) != manifest.gates_sha256 {
        errors.push("gates file: modified since it was sealed".into());
    }

    let ledger = fs::read_to_string(dir.join(LEDGER)).context("reading ledger.jsonl")?;
    let (last, _) = check_ledger(&ledger)?;
    let last = last.context("ledger is empty")?;
    ensure!(
        last.manifest_sha256 == sha256_hex(&manifest_bytes),
        "last ledger entry does not match manifest.json"
    );
    Ok(())
}

/// Reports by relative path without `.json`, which at the top level is the suite name. A gate's
/// suite has no `/`, so it can never select a report in a subdirectory.
fn resolve_artifact_path(dir: &Path, raw: &str) -> Option<PathBuf> {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.is_file().then(|| p.to_path_buf());
    }
    let rel = dir.join(p);
    if rel.is_file() {
        return Some(rel);
    }
    for anc in dir.ancestors() {
        if anc.join("Cargo.toml").is_file() || anc.join(".git").exists() {
            let from_root = anc.join(p);
            if from_root.is_file() {
                return Some(from_root);
            }
            break;
        }
    }
    None
}

fn check_file_sha256(
    dir: &Path,
    report_name: &str,
    label: &str,
    raw_path: &str,
    expected: &str,
    require_on_disk: bool,
    errors: &mut Vec<String>,
) {
    let Some(resolved) = resolve_artifact_path(dir, raw_path) else {
        if require_on_disk {
            errors.push(format!(
                "{report_name}: {label} {raw_path} missing on disk (expected sha256 {expected})"
            ));
        }
        return;
    };
    match fs::read(&resolved) {
        Ok(bytes) => {
            let actual = sha256_hex(&bytes);
            if !actual.eq_ignore_ascii_case(expected) {
                errors.push(format!(
                    "{report_name}: {label} {raw_path} sha256 mismatch (expected {expected}, got {actual})"
                ));
            }
        }
        Err(e) => {
            errors.push(format!("{report_name}: reading {label} {raw_path}: {e}"));
        }
    }
}

fn parse_reports(
    dir: &Path,
    files: &BTreeMap<String, Vec<u8>>,
    errors: &mut Vec<String>,
) -> BTreeMap<String, Report> {
    let mut reports = BTreeMap::new();
    for (name, bytes) in files {
        let report: Report = match serde_json::from_slice(bytes) {
            Ok(report) => report,
            Err(e) => {
                errors.push(format!("{name}: schema violation: {e}"));
                continue;
            }
        };
        errors.extend(
            report
                .problems()
                .into_iter()
                .map(|p| format!("{name}: {p}")),
        );
        if let Err(e) = check_report_name(name, &report.suite) {
            errors.push(format!("{name}: {e}"));
        }
        if let Some(source) = &report.source {
            check_file_sha256(
                dir,
                name,
                "source",
                &source.path,
                &source.sha256,
                false,
                errors,
            );
        }
        if let Some(sut) = &report.system_under_test
            && let Some(expected) = &sut.sha256
        {
            check_file_sha256(
                dir,
                name,
                "system_under_test",
                &sut.path,
                expected,
                true,
                errors,
            );
        }
        reports.insert(name.trim_end_matches(".json").to_string(), report);
    }
    reports
}

pub fn parse_gates(bytes: &[u8]) -> Result<Vec<Gate>> {
    let gates: Vec<Gate> = serde_json::from_slice(bytes)?;
    ensure!(!gates.is_empty(), "no gates defined");
    let mut seen = HashSet::new();
    for gate in &gates {
        check_suite_name(&gate.suite)?;
        ensure!(
            seen.insert(&gate.suite),
            "duplicate gate for {}",
            gate.suite
        );
    }
    Ok(gates)
}

fn evaluate(gate: &Gate, report: Option<&Report>) -> GateResult {
    let score_pct = report.and_then(Report::recompute_pct).map(round_pct);
    let verdict = match (report, score_pct) {
        (Some(report), Some(score)) => {
            if gate.requires_live && report.tier != Tier::Live {
                Verdict::NotRerun
            } else if report.n != gate.expected_n
                || gate.dataset_sha256.is_none()
                || gate.dataset_sha256 != report.dataset.sha256
            {
                Verdict::Incomplete
            } else if (gate.required_judge.is_some() && gate.required_judge != report.judge)
                || (gate.required_system_kind.is_some()
                    && gate.required_system_kind
                        != report.system_under_test.as_ref().map(|s| s.kind))
            {
                Verdict::NotComparable
            } else {
                let met = match gate.op {
                    Op::AtLeast => score >= gate.target_pct,
                    Op::Above => score > gate.target_pct,
                };
                if met {
                    Verdict::Met
                } else {
                    Verdict::BelowTarget
                }
            }
        }
        _ => Verdict::NoEvidence,
    };
    GateResult {
        suite: gate.suite.clone(),
        verdict,
        score_pct,
        claimed_pct: report.and_then(|r| r.claimed_pct),
        op: gate.op,
        target_pct: gate.target_pct,
        tier: report.map(|r| r.tier),
        judge: report.and_then(|r| r.judge.clone()),
        required_judge: gate.required_judge.clone(),
        n: report.map(|r| r.n),
        expected_n: gate.expected_n,
        dataset_sha256: report.and_then(|r| r.dataset.sha256.clone()),
        expected_dataset_sha256: gate.dataset_sha256.clone(),
        system_under_test: report.and_then(|r| r.system_under_test.clone()),
        required_system_kind: gate.required_system_kind,
    }
}

/// Rounds to the 2 decimals the targets are quoted in, but never rounds an imperfect score to 100.
fn round_pct(pct: f64) -> f64 {
    let rounded = (pct * 100.0).round() / 100.0;
    if pct < 100.0 {
        rounded.min(99.99)
    } else {
        rounded
    }
}
