//! Anti-hardcoding scan: finds benchmark ids and benchmark text inside submission files.
//!
//! Texts shorter than [`SHINGLE`] words have no shingle and cannot be detected; they are counted
//! in [`Questions::unscannable`]. Paraphrased or encoded answers are not detected either.

use std::collections::{BTreeSet, HashSet};
use std::fmt;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

/// Consecutive words that count as copied text.
pub const SHINGLE: usize = 6;

#[derive(Deserialize)]
struct Question {
    question_id: String,
    question: String,
    gold_answer: String,
    answer_facts: Vec<String>,
}

#[derive(Default)]
pub struct Questions {
    ids: HashSet<String>,
    question: HashSet<String>,
    gold_answer: HashSet<String>,
    answer_facts: HashSet<String>,
    /// Texts too short to have a shingle.
    pub unscannable: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    QuestionId,
    GenericId,
    QuestionText,
    GoldAnswerText,
    AnswerFactText,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Kind::QuestionId => "question_id from the questions file",
            Kind::GenericId => "generic qst_/dsid_ identifier",
            Kind::QuestionText => "question text",
            Kind::GoldAnswerText => "gold_answer text",
            Kind::AnswerFactText => "answer_facts text",
        })
    }
}

impl Questions {
    pub fn add_jsonl(&mut self, text: &str) -> Result<()> {
        for (i, line) in text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
        {
            let q: Question =
                serde_json::from_str(line).with_context(|| format!("line {}", i + 1))?;
            ensure!(
                !q.question_id.is_empty(),
                "line {}: empty question_id",
                i + 1
            );
            self.ids.insert(q.question_id);
            self.unscannable += add_shingles(&mut self.question, &q.question);
            self.unscannable += add_shingles(&mut self.gold_answer, &q.gold_answer);
            for fact in &q.answer_facts {
                self.unscannable += add_shingles(&mut self.answer_facts, fact);
            }
        }
        ensure!(!self.ids.is_empty(), "no questions");
        Ok(())
    }

    /// Matches in one submission file, as (1-based line, kind). Text may span lines; it is
    /// reported at the line where it starts.
    pub fn scan(&self, text: &str) -> BTreeSet<(usize, Kind)> {
        let mut hits = BTreeSet::new();
        for (i, line) in text.lines().enumerate() {
            if self.ids.iter().any(|id| contains_id(line, id)) {
                hits.insert((i + 1, Kind::QuestionId));
            }
            if has_generic_id(&line.to_lowercase()) {
                hits.insert((i + 1, Kind::GenericId));
            }
        }
        let words: Vec<(usize, String)> = text
            .lines()
            .enumerate()
            .flat_map(|(i, line)| words(line).into_iter().map(move |w| (i + 1, w)))
            .collect();
        for window in words.windows(SHINGLE) {
            let shingle = window
                .iter()
                .map(|(_, w)| w.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            for (set, kind) in [
                (&self.question, Kind::QuestionText),
                (&self.gold_answer, Kind::GoldAnswerText),
                (&self.answer_facts, Kind::AnswerFactText),
            ] {
                if set.contains(&shingle) {
                    hits.insert((window[0].0, kind));
                }
            }
        }
        hits
    }
}

/// Text of a submission file. Rejects content that Python could read differently than the scan.
pub fn decode_submission(bytes: Vec<u8>) -> Result<String> {
    let text = String::from_utf8(bytes).context("not valid UTF-8")?;
    ensure!(!text.contains('\0'), "contains NUL bytes");
    // Python also ends lines at a lone carriage return.
    let lines = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    for coding in lines.split(['\n', '\r']).take(2).filter_map(coding_cookie) {
        ensure!(
            ["utf-8", "utf8"].contains(&coding.to_lowercase().replace('_', "-").as_str()),
            "declares source encoding {coding:?}, only utf-8 is allowed"
        );
    }
    Ok(text)
}

/// PEP 263: `^[ \t\f]*#.*?coding[:=][ \t]*([-_.a-zA-Z0-9]+)`.
fn coding_cookie(line: &str) -> Option<&str> {
    let comment = line
        .trim_start_matches([' ', '\t', '\x0c'])
        .strip_prefix('#')?;
    comment.match_indices("coding").find_map(|(at, p)| {
        let rest = comment[at + p.len()..]
            .strip_prefix([':', '='])?
            .trim_start_matches([' ', '\t']);
        let in_name = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
        let end = rest.find(|c| !in_name(c)).unwrap_or(rest.len());
        (end > 0).then(|| &rest[..end])
    })
}

/// Lowercase alphanumeric words. Apostrophes are dropped ("it's" is "its"); escaped newlines and
/// tabs in source code separate words like real ones.
fn words(text: &str) -> Vec<String> {
    text.replace("\\n", " ")
        .replace("\\t", " ")
        .replace("\\r", " ")
        .replace(['\'', '’'], "")
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Returns how many texts (0 or 1) were too short.
fn add_shingles(set: &mut HashSet<String>, text: &str) -> usize {
    let words = words(text);
    set.extend(words.windows(SHINGLE).map(|w| w.join(" ")));
    usize::from(words.len() < SHINGLE)
}

/// `id` occurs in `line` and is not part of a longer alphanumeric run.
fn contains_id(line: &str, id: &str) -> bool {
    line.match_indices(id).any(|(at, _)| {
        let before = line[..at].chars().next_back();
        let after = line[at + id.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

/// `qst_\d{4}` or `dsid_[0-9a-f]{32}` in an already lowercased line.
fn has_generic_id(line: &str) -> bool {
    let after = |prefix| {
        line.match_indices(prefix)
            .map(|(at, p)| &line.as_bytes()[at + p.len()..])
    };
    after("qst_").any(|rest| rest.len() >= 4 && rest[..4].iter().all(u8::is_ascii_digit))
        || after("dsid_")
            .any(|rest| rest.len() >= 32 && rest[..32].iter().all(u8::is_ascii_hexdigit))
}
