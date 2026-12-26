//! The `psionic-sota-report/1` schema and its per-report checks.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

pub const SCHEMA: &str = "psionic-sota-report/1";

/// Headlines are rounded to 2 decimals, so they may be off by 0.005; the rest is float slack.
const HEADLINE_TOLERANCE: f64 = 0.005 + 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Live,
    Recomputed,
    ReferenceOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aggregation {
    Mean,
    MacroByGroup,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemUnderTestKind {
    RustEngine,
    PythonHarness,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemUnderTest {
    pub kind: SystemUnderTestKind,
    pub path: String,
    #[serde(default)]
    pub sha256: Option<String>,
}

// `deserialize_with` on the `Option` fields makes the key mandatory: null is allowed, absent is not.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub schema: String,
    pub suite: String,
    pub metric: String,
    pub tier: Tier,
    #[serde(deserialize_with = "Option::deserialize")]
    pub judge: Option<String>,
    pub answer_models: Vec<String>,
    pub dataset: Dataset,
    #[serde(deserialize_with = "Option::deserialize")]
    pub source: Option<Source>,
    #[serde(default)]
    pub system_under_test: Option<SystemUnderTest>,
    pub aggregation: Aggregation,
    pub n: usize,
    pub errors: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    pub headline_pct: Option<f64>,
    #[serde(deserialize_with = "Option::deserialize")]
    pub claimed_pct: Option<f64>,
    pub rows: Vec<Row>,
    pub notes: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub name: String,
    #[serde(deserialize_with = "Option::deserialize")]
    pub sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub id: String,
    pub group: String,
    pub score: f64,
}

impl Report {
    /// Unrounded headline recomputed from the rows; `None` without rows.
    pub fn recompute_pct(&self) -> Option<f64> {
        if self.rows.is_empty() {
            return None;
        }
        let mean = match self.aggregation {
            Aggregation::Mean => {
                self.rows.iter().map(|r| r.score).sum::<f64>() / self.rows.len() as f64
            }
            Aggregation::MacroByGroup => {
                let mut groups: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
                for row in &self.rows {
                    let (sum, count) = groups.entry(&row.group).or_default();
                    *sum += row.score;
                    *count += 1;
                }
                let sum: f64 = groups.values().map(|(s, c)| s / *c as f64).sum();
                sum / groups.len() as f64
            }
        };
        Some(100.0 * mean)
    }

    /// Every violated rule, empty when the report is sound.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA {
            out.push(format!("schema is {:?}, expected {SCHEMA:?}", self.schema));
        }
        let hashes = self
            .dataset
            .sha256
            .iter()
            .chain(self.source.iter().map(|s| &s.sha256))
            .chain(
                self.system_under_test
                    .iter()
                    .filter_map(|s| s.sha256.as_ref()),
            );
        for hash in hashes {
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                out.push(format!("{hash:?} is not a sha256"));
            }
        }
        if let Some(sut) = &self.system_under_test
            && sut.path.trim().is_empty()
        {
            out.push("system_under_test.path is empty".into());
        }

        let mut seen = HashSet::new();
        for row in &self.rows {
            if !seen.insert(&row.id) {
                out.push(format!("duplicate row id {:?}", row.id));
            }
            if !(0.0..=1.0).contains(&row.score) {
                out.push(format!(
                    "row {:?} has score {} outside 0..1",
                    row.id, row.score
                ));
            }
        }

        if self.tier == Tier::ReferenceOnly {
            if !self.rows.is_empty() {
                out.push("reference_only report has rows".into());
            }
            if self.errors != 0 {
                out.push(format!("reference_only report has {} errors", self.errors));
            }
            if self.headline_pct.is_some() {
                out.push("reference_only report carries a headline".into());
            }
            if self.claimed_pct.is_none() {
                out.push("reference_only report has no claimed_pct".into());
            }
            return out;
        }

        if self.n != self.rows.len() {
            out.push(format!(
                "n is {} but there are {} rows",
                self.n,
                self.rows.len()
            ));
        }
        let zeros = self.rows.iter().filter(|r| r.score == 0.0).count();
        if self.errors > zeros {
            out.push(format!(
                "{} errors but only {zeros} rows score 0",
                self.errors
            ));
        }
        match (self.headline_pct, self.recompute_pct()) {
            (Some(headline), Some(actual)) => {
                // Negated so that a NaN difference counts as a mismatch.
                let matches = (headline - actual).abs() <= HEADLINE_TOLERANCE;
                if !matches {
                    out.push(format!("headline_pct {headline} but rows give {actual:.4}"));
                }
            }
            (None, _) => out.push("headline_pct is null".into()),
            (_, None) => out.push("no rows".into()),
        }
        out
    }
}
