//! Write-path attribution gate, verbatim quote verification, `#handle` exact supersession,
//! deterministic archive-only pruning, secret scrubbing, frame neutralization, and fixture quarantine.

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha1::{Digest, Sha1};
use std::collections::{HashMap, HashSet};

pub const FACT_TEXT_CAP: usize = 500;
pub const QUOTE_MIN_CHARS: usize = 10;
pub const QUOTE_MAX_CHARS: usize = 300;
pub const REF_LEN: usize = 6;
pub const SUPERSEDE_MAX: usize = 4;

pub static SECRETISH_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(concat!(
        r"(?i)(",
        r"sk-[a-zA-Z0-9_-]{16,}|",
        r"sk-or-v1-[a-fA-F0-9]{16,}|",
        r"gh[opsu]_[a-zA-Z0-9]{20,}|",
        r"xox[baprs]-[a-zA-Z0-9-]{16,}|",
        r"AIza[0-9A-Za-z_-]{30,}|",
        r"AKIA[0-9A-Z]{16}|",
        r"eyJ[a-zA-Z0-9_-]{15,}\.[a-zA-Z0-9_-]{15,}\.[a-zA-Z0-9_-]{15,}|",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----|",
        r"(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|secret[_-]?key|bearer)\s*[:=]\s*['\x22]?[A-Za-z0-9._/+=-]{12,}",
        r")"
    ))
});

pub static FRAME_MARKER_RE: Lazy<Regex> = Lazy::new(|| {
    let pat = format!(
        r"(?i)(\[(?:BEGIN|END)_UNTRUSTED_TOOL_OUTPUT[^\]]*\]|</?(?:entity_context|memory|memory_brief|system{}|reply-to)[^>]*>)",
        crate::legacy::EXTRA_FRAME_TAG,
    );
    crate::rx::re(&pat)
});

pub static TEST_FIXTURE_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)(^|[\s/._-])(sim-[a-z0-9-]+|[a-z0-9-]+-e2e\b|membench-[a-z0-9-]+|eval:[a-z0-9-]+|simulated-leads)",
    )
});

static HANDLE_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"#([A-Za-z0-9]{2,})"));
static WS_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\s+"));

pub fn default_kind_caps() -> HashMap<String, usize> {
    HashMap::from([
        ("user_directive".to_string(), 60),
        ("user_profile".to_string(), 50),
        ("work_state".to_string(), 40),
    ])
}

pub fn priority_weight(p: &str) -> i32 {
    match p {
        "high" => 3,
        "low" => 1,
        _ => 2,
    }
}

pub fn normalize_for_match(text: &str) -> String {
    let mut s = text.to_lowercase();
    for (from, to) in [
        ('\u{2018}', '\''),
        ('\u{2019}', '\''),
        ('\u{02bc}', '\''),
        ('\u{201c}', '"'),
        ('\u{201d}', '"'),
        ('\u{2013}', '-'),
        ('\u{2014}', '-'),
    ] {
        s = s.replace(from, &to.to_string());
    }
    s = s.replace('\u{2026}', "...");
    s = s
        .chars()
        .filter(|c| {
            !matches!(
                c,
                '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '*' | '_' | '`' | '~'
            )
        })
        .collect();
    WS_RE.replace_all(&s, " ").trim().to_string()
}

pub fn quote_supported(quote: &str, source_text: &str, min_chars: usize) -> bool {
    let q = normalize_for_match(quote);
    if q.chars().count() < min_chars {
        return false;
    }
    normalize_for_match(source_text).contains(&q)
}

pub fn contains_secret(text: &str) -> bool {
    SECRETISH_RE.is_match(text)
}

pub fn scrub_secrets(text: &str) -> String {
    SECRETISH_RE
        .replace_all(text, "[REDACTED_SECRET]")
        .into_owned()
}

pub fn neutralize_frame_markers(text: &str) -> String {
    let cleaned = scrub_secrets(text);
    FRAME_MARKER_RE
        .replace_all(&cleaned, |caps: &regex::Captures| {
            caps[0]
                .replace('[', "(")
                .replace(']', ")")
                .replace('<', "(")
                .replace('>', ")")
        })
        .into_owned()
}

pub fn is_test_fixture(text: &str) -> bool {
    TEST_FIXTURE_RE.is_match(text)
}

pub fn make_fact_handle(fact_id: &str) -> String {
    let raw: String = fact_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if raw.len() >= REF_LEN {
        return raw[..REF_LEN].to_string();
    }
    let mut h = Sha1::new();
    h.update(fact_id.as_bytes());
    hex::encode(h.finalize())[..REF_LEN].to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateFact {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub handle: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default = "default_priority")]
    pub priority: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub quote: String,
    #[serde(default)]
    pub date: String,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub ts: f64,
    #[serde(default)]
    pub source_doc_id: Option<String>,
    #[serde(default)]
    pub source_ref: String,
    #[serde(default)]
    pub supersedes: Option<String>,
}

fn default_kind() -> String {
    "user_profile".to_string()
}
fn default_priority() -> String {
    "med".to_string()
}
fn default_status() -> String {
    "active".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateDecision {
    pub store: bool,
    pub reason: Option<String>,
    pub fact: CandidateFact,
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

pub fn validate_fact(fact: &CandidateFact, latest_user_text: &str) -> GateDecision {
    let mut clean = fact.clone();
    clean.text = truncate_chars(fact.text.trim(), FACT_TEXT_CAP);
    clean.kind = match fact.kind.as_str() {
        "user_directive" | "user_profile" | "work_state" => fact.kind.clone(),
        _ => {
            return GateDecision {
                store: false,
                reason: Some("unknown-kind".to_string()),
                fact: clean,
            };
        }
    };
    clean.priority = match fact.priority.as_str() {
        "high" | "med" | "low" => fact.priority.clone(),
        _ => "med".to_string(),
    };

    if clean.text.is_empty() {
        return GateDecision {
            store: false,
            reason: Some("empty-text".to_string()),
            fact: clean,
        };
    }
    if contains_secret(&clean.text) || contains_secret(&clean.quote) {
        return GateDecision {
            store: false,
            reason: Some("secret-redacted".to_string()),
            fact: clean,
        };
    }

    if clean.kind == "user_directive" {
        let q = truncate_chars(clean.quote.trim(), QUOTE_MAX_CHARS);
        if q.is_empty() {
            return GateDecision {
                store: false,
                reason: Some("missing-quote".to_string()),
                fact: clean,
            };
        }
        if normalize_for_match(&q).chars().count() < QUOTE_MIN_CHARS {
            return GateDecision {
                store: false,
                reason: Some("quote-too-short".to_string()),
                fact: clean,
            };
        }
        if !quote_supported(&q, latest_user_text, QUOTE_MIN_CHARS) {
            return GateDecision {
                store: false,
                reason: Some("quote-not-found".to_string()),
                fact: clean,
            };
        }
        clean.quote = q;
    }

    GateDecision {
        store: true,
        reason: None,
        fact: clean,
    }
}

pub fn resolve_supersedes(
    existing: &[CandidateFact],
    supersedes_expr: Option<&str>,
    max_targets: usize,
) -> Vec<CandidateFact> {
    let Some(expr) = supersedes_expr else {
        return Vec::new();
    };
    let wanted: HashSet<String> = HANDLE_RE
        .captures_iter(expr)
        .map(|c| c[1].to_ascii_lowercase())
        .collect();
    if wanted.is_empty() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for f in existing {
        if f.status != "active" {
            continue;
        }
        let h = if f.handle.is_empty() {
            make_fact_handle(&f.id)
        } else {
            f.handle.to_ascii_lowercase()
        };
        if wanted.contains(&h) {
            hits.push(f.clone());
            if hits.len() >= max_targets {
                break;
            }
        }
    }
    hits
}

pub fn prune_facts(
    facts: &[CandidateFact],
    caps: Option<&HashMap<String, usize>>,
) -> (Vec<CandidateFact>, Vec<CandidateFact>) {
    let default_caps = default_kind_caps();
    let eff = caps.unwrap_or(&default_caps);
    let mut kept = Vec::new();
    let mut archived = Vec::new();
    let mut kinds: Vec<(&String, &usize)> = eff.iter().collect();
    kinds.sort_by(|a, b| a.0.cmp(b.0));

    for (kind, cap) in kinds {
        let mut pool: Vec<CandidateFact> = facts
            .iter()
            .filter(|f| &f.kind == kind && f.status == "active")
            .cloned()
            .collect();
        pool.sort_by(|a, b| {
            let wa = priority_weight(&a.priority);
            let wb = priority_weight(&b.priority);
            wb.cmp(&wa)
                .then_with(|| b.date.cmp(&a.date))
                .then_with(|| b.ts.partial_cmp(&a.ts).unwrap_or(std::cmp::Ordering::Equal))
        });
        let split = (*cap).min(pool.len());
        kept.extend(pool[..split].iter().cloned());
        archived.extend(pool[split..].iter().cloned());
    }
    (kept, archived)
}

pub fn render_observation_block(facts: &[CandidateFact]) -> String {
    let mut active: Vec<CandidateFact> = facts
        .iter()
        .filter(|f| f.status == "active")
        .cloned()
        .collect();
    active.sort_by(|a, b| {
        a.date
            .cmp(&b.date)
            .then_with(|| a.ts.partial_cmp(&b.ts).unwrap_or(std::cmp::Ordering::Equal))
    });

    let dirs: Vec<&CandidateFact> = active
        .iter()
        .filter(|f| f.kind == "user_directive")
        .collect();
    let prof: Vec<&CandidateFact> = active.iter().filter(|f| f.kind == "user_profile").collect();
    let work: Vec<&CandidateFact> = active.iter().filter(|f| f.kind == "work_state").collect();

    let fmt_ref = |f: &CandidateFact| -> String {
        let h = if !f.handle.is_empty() {
            f.handle.clone()
        } else if !f.id.is_empty() {
            make_fact_handle(&f.id)
        } else {
            String::new()
        };
        if h.is_empty() {
            String::new()
        } else {
            format!("#{h} ")
        }
    };
    let fmt_src = |f: &CandidateFact| -> String {
        let sid = f
            .source_doc_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&f.source_ref);
        if sid.is_empty() {
            String::new()
        } else {
            format!(" [{}]", truncate_chars(sid, 12))
        }
    };

    let mut parts = Vec::new();
    if !dirs.is_empty() {
        let lines: Vec<String> = dirs
            .iter()
            .map(|f| {
                format!(
                    "- {}{}{}\"{}\" — {}",
                    fmt_ref(f),
                    f.date,
                    if fmt_src(f).is_empty() {
                        " ".to_string()
                    } else {
                        format!("{} ", fmt_src(f))
                    },
                    neutralize_frame_markers(&f.quote),
                    neutralize_frame_markers(&f.text)
                )
            })
            .collect();
        parts.push(format!(
            "The user has told you (their words, quoted):\n{}",
            lines.join("\n")
        ));
    }
    if !prof.is_empty() {
        let lines: Vec<String> = prof
            .iter()
            .map(|f| {
                format!(
                    "- {}{}{} {}",
                    fmt_ref(f),
                    f.date,
                    fmt_src(f),
                    neutralize_frame_markers(&f.text)
                )
            })
            .collect();
        parts.push(format!(
            "About this user (inferred from past chats, not their words):\n{}",
            lines.join("\n")
        ));
    }
    if !work.is_empty() {
        let lines: Vec<String> = work
            .iter()
            .map(|f| {
                format!(
                    "- {}{}{} {}",
                    fmt_ref(f),
                    f.date,
                    fmt_src(f),
                    neutralize_frame_markers(&f.text)
                )
            })
            .collect();
        parts.push(format!("Past session outcomes:\n{}", lines.join("\n")));
    }
    if parts.is_empty() {
        return String::new();
    }
    parts.push(
        "These notes may be stale or wrong. The user's current message always outranks them. \
         If a note conflicts with what the user now asks, say which note (with its date) and ask — do not enforce it."
            .to_string(),
    );
    parts.join("\n\n")
}

pub fn json_str_field<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_gate_rejects_assistant_refusal_and_accepts_markdown_user_quote() {
        let user_msg = "Always use 15-minute PASETO tokens and keep mobile contrast above 4.5:1.";
        let trap = CandidateFact {
            id: "f1".into(),
            handle: String::new(),
            kind: "user_directive".into(),
            priority: "high".into(),
            text: "User rejects cloning identifiable people.".into(),
            quote: "clone identifiable people".into(),
            date: "2026-12-01".into(),
            status: "active".into(),
            ts: 100.0,
            source_doc_id: None,
            source_ref: String::new(),
            supersedes: None,
        };
        let d1 = validate_fact(&trap, user_msg);
        assert!(!d1.store);
        assert_eq!(d1.reason.as_deref(), Some("quote-not-found"));

        let ok = CandidateFact {
            quote: "**15-minute PASETO tokens**".into(),
            text: "Use 15-minute PASETO tokens.".into(),
            ..trap.clone()
        };
        assert!(validate_fact(&ok, user_msg).store);

        let sec = CandidateFact {
            kind: "user_profile".into(),
            text: concat!(
                "API key is ",
                "sk-or-",
                "v1-abcdef0123456789abcdef0123456789"
            )
            .into(),
            ..trap
        };
        assert!(!validate_fact(&sec, user_msg).store);
    }

    #[test]
    fn handle_supersession_and_archive_pruning() {
        let facts: Vec<CandidateFact> = (0..6)
            .map(|i| CandidateFact {
                id: format!("obs-{i:06}"),
                handle: format!("obs00{i}"),
                kind: "user_profile".into(),
                priority: "low".into(),
                text: format!("fact {i}"),
                quote: String::new(),
                date: format!("2026-11-{:02}", 10 + i),
                status: "active".into(),
                ts: i as f64,
                source_doc_id: None,
                source_ref: String::new(),
                supersedes: None,
            })
            .collect();
        let targets =
            resolve_supersedes(&facts, Some("replaces #obs001 and #obs003"), SUPERSEDE_MAX);
        assert_eq!(
            targets
                .iter()
                .map(|t| t.handle.as_str())
                .collect::<Vec<_>>(),
            vec!["obs001", "obs003"]
        );
        let caps = HashMap::from([("user_profile".to_string(), 3)]);
        let (kept, arch) = prune_facts(&facts, Some(&caps));
        assert_eq!(kept.len(), 3);
        assert_eq!(arch.len(), 3);
        assert_eq!(kept[0].text, "fact 5");
    }
}
