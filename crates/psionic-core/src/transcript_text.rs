//! Text helpers shared by the transcript modules: timestamps, FTS query building, snippets and secret scrubbing.

use crate::rx::re;
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::UNIX_EPOCH;

/// Maximum keyword query terms (`server/history.ts` `FTS_MAX_WORDS`).
pub const FTS_MAX_WORDS: usize = 24;

const FTS_MAX_IDS: usize = 12;

const DAY_MS: i64 = 86_400_000;

static WORD_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[\p{L}\p{N}_]+"));

// Secret scrubbers matching `server/packScrub.ts` high-signal credential shapes.
static SCRUB_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16})\b",
    )
});

static SCRUB_BEARER_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}"));

static SCRUB_URL_CRED_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(https?://[^/\s:@]+:)([^/\s@]+)(@)"));

static SCRUB_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r#"(?i)((?:api[_-]?key|secret|token|password|passwd)\s*[:=]\s*["']?)([A-Za-z0-9._~+/=-]{12,})(["']?)"#,
    )
});

/// Search the current home first. Older transcripts can still be in the pre-migration home.
pub fn dual_session_dirs(home: &Path) -> Vec<PathBuf> {
    crate::legacy::default_session_dirs(home)
}

/// Redact credential/token shapes before returning past session snippets or messages.
pub fn scrub_secrets(text: &str) -> String {
    let s = SCRUB_TOKEN_RE.replace_all(text, "[REDACTED]");
    let s = SCRUB_BEARER_RE.replace_all(&s, "${1}[REDACTED]");
    let s = SCRUB_URL_CRED_RE.replace_all(&s, "${1}[REDACTED]${3}");
    SCRUB_ASSIGN_RE
        .replace_all(&s, "${1}[REDACTED]${3}")
        .into_owned()
}

/// Parse an RFC 3339 / ISO-8601 UTC/offset timestamp (`YYYY-MM-DDTHH:MM:SS[.sss](Z|±HH:MM)`) into epoch ms.
pub fn parse_iso_ms(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.len() < 10 {
        return None;
    }
    let bytes = s.as_bytes();
    let year: i64 = s.get(0..4)?.parse().ok()?;
    if *bytes.get(4)? != b'-' {
        return None;
    }
    let month: u32 = s.get(5..7)?.parse().ok()?;
    if *bytes.get(7)? != b'-' {
        return None;
    }
    let day: u32 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if s.len() == 10 {
        return Some(days * DAY_MS);
    }
    let sep = *bytes.get(10)?;
    if sep != b'T' && sep != b't' && sep != b' ' {
        return None;
    }
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    if *bytes.get(13)? != b':' {
        return None;
    }
    let min: i64 = s.get(14..16)?.parse().ok()?;
    let mut pos = 16usize;
    let sec: i64 = if bytes.get(pos) == Some(&b':') {
        pos += 1;
        let v: i64 = s.get(pos..pos + 2)?.parse().ok()?;
        pos += 2;
        v
    } else {
        0
    };
    let mut ms: i64 = 0;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        let frac = &s[start..pos];
        let mut digits = [0i64; 3];
        for (i, b) in frac.bytes().take(3).enumerate() {
            digits[i] = i64::from(b - b'0');
        }
        ms = digits[0] * 100 + digits[1] * 10 + digits[2];
    }
    let mut tz_offset_ms: i64 = 0;
    if pos < bytes.len() {
        match bytes[pos] {
            b'Z' | b'z' => {}
            b'+' | b'-' => {
                let sign = if bytes[pos] == b'+' { 1i64 } else { -1i64 };
                let rest = &s[pos + 1..];
                let (th, tm): (i64, i64) = if let Some((a, b)) = rest.split_once(':') {
                    (a.parse().ok()?, b.parse().ok()?)
                } else if rest.len() >= 4 {
                    (rest[0..2].parse().ok()?, rest[2..4].parse().ok()?)
                } else if rest.len() == 2 {
                    (rest.parse().ok()?, 0)
                } else {
                    return None;
                };
                tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
            }
            _ => {}
        }
    }
    if !(0..=23).contains(&hour) || !(0..=59).contains(&min) || !(0..=60).contains(&sec) {
        return None;
    }
    let utc = days * DAY_MS + hour * 3_600_000 + min * 60_000 + sec * 1000 + ms - tz_offset_ms;
    Some(utc)
}

/// Howard Hinnant's civil-from-days algorithm: days since 1970-01-01 -> `(year, month, day)`.
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = u64::try_from(z - era * 146_097).unwrap_or(0);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = i64::try_from(yoe).unwrap_or(0) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm: `(year, month, day)` -> days since 1970-01-01.
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = u64::try_from(y - era * 400).unwrap_or(0);
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + i64::try_from(doe).unwrap_or(0) - 719_468
}

/// Format epoch ms as `YYYY-MM-DD` (UTC).
pub fn iso_date_utc(ms: i64) -> String {
    let days = ms.div_euclid(DAY_MS);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Format epoch ms as `YYYY-MM-DD HH:MM` (UTC).
pub fn iso_minute_utc(ms: i64) -> String {
    let days = ms.div_euclid(DAY_MS);
    let rem = ms.rem_euclid(DAY_MS);
    let (y, m, d) = civil_from_days(days);
    let h = rem / 3_600_000;
    let mi = (rem % 3_600_000) / 60_000;
    format!("{y:04}-{m:02}-{d:02} {h:02}:{mi:02}")
}

/// Format epoch ms as RFC 3339 `YYYY-MM-DDTHH:MM:SS.sssZ`.
pub fn iso_timestamp_utc(ms: i64) -> String {
    let days = ms.div_euclid(DAY_MS);
    let rem = ms.rem_euclid(DAY_MS);
    let (y, m, d) = civil_from_days(days);
    let h = rem / 3_600_000;
    let mi = (rem % 3_600_000) / 60_000;
    let s = (rem % 60_000) / 1000;
    let millis = rem % 1000;
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

pub(crate) fn mtime_ms(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

/// Extract text parts from a session message `content` (string or array of `{type:"text", text}`).
pub fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                if p.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = p.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    out.push(t);
                }
            }
            out.join("\n")
        }
        _ => String::new(),
    }
}

/// Distinct, lower-cased FTS words matching `server/history.ts` `ftsWords`.
pub fn fts_words(text: &str, max: usize) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut words: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for m in WORD_RE.find_iter(&lower) {
        let w = m.as_str().to_owned();
        if seen.insert(w.clone()) {
            words.push(w);
        }
    }
    if words.len() <= max {
        return words;
    }
    let mut kept: HashSet<String> = words
        .iter()
        .filter(|w| w.chars().count() >= 3 && w.chars().any(char::is_numeric))
        .take(FTS_MAX_IDS.min(max))
        .cloned()
        .collect();
    let mut by_len = words.clone();
    by_len.sort_by_key(|b| std::cmp::Reverse(b.chars().count()));
    for w in by_len {
        if kept.len() >= max {
            break;
        }
        kept.insert(w);
    }
    words.into_iter().filter(|w| kept.contains(w)).collect()
}

/// FTS5 query string from free text (`any`: OR vs AND, every word as prefix).
pub fn fts_query(text: &str, any: bool) -> Option<String> {
    let words = fts_words(text, FTS_MAX_WORDS);
    if words.is_empty() {
        return None;
    }
    let sep = if any { " OR " } else { " " };
    Some(
        words
            .into_iter()
            .map(|w| format!("\"{w}\"*"))
            .collect::<Vec<_>>()
            .join(sep),
    )
}

/// Linear-time snippet around the earliest word-start match (`server/history.ts` `snippetOf`).
pub fn snippet_of(body: &str, words: &[String], around: usize) -> String {
    if body.is_empty() || words.is_empty() {
        return String::new();
    }
    // Map each char in `body` to its byte offset and lower-case single char (keeping original if expansion).
    let chars: Vec<(usize, char, char)> = body
        .char_indices()
        .map(|(i, c)| {
            let mut lc = c.to_lowercase();
            let first = lc.next().unwrap_or(c);
            let mapped = if lc.next().is_none() { first } else { c };
            (i, c, mapped)
        })
        .collect();
    let lower: String = chars.iter().map(|(_, _, l)| *l).collect();
    let lower_bytes: Vec<usize> = lower.char_indices().map(|(i, _)| i).collect();

    let mut ranked: Vec<&String> = words.iter().collect();
    ranked.sort_by_key(|b| std::cmp::Reverse(b.chars().count()));

    let mut best_char_idx: Option<usize> = None;
    let mut best_word_chars = 0usize;

    for w in ranked.into_iter().take(6) {
        if w.is_empty() {
            continue;
        }
        let mut from_byte = 0usize;
        while let Some(rel) = lower[from_byte..].find(w.as_str()) {
            let abs = from_byte + rel;
            if let Ok(ci) = lower_bytes.binary_search(&abs) {
                let boundary = ci == 0 || {
                    let prev = chars[ci - 1].2;
                    !(prev.is_alphanumeric() || prev == '_')
                };
                if boundary {
                    if best_char_idx.is_none_or(|cur| ci < cur) {
                        best_char_idx = Some(ci);
                        best_word_chars = w.chars().count();
                    }
                    break;
                }
            }
            from_byte = abs + 1;
            while from_byte < lower.len() && !lower.is_char_boundary(from_byte) {
                from_byte += 1;
            }
            if from_byte >= lower.len() {
                break;
            }
        }
    }

    let Some(at) = best_char_idx else {
        return String::new();
    };
    let total = chars.len();
    let start_c = at.saturating_sub(around);
    let end_c = (at + best_word_chars + around).min(total);
    let byte_of = |ci: usize| {
        if ci < total { chars[ci].0 } else { body.len() }
    };
    let lead = if start_c > 0 { "…" } else { "" };
    let trail = if end_c < total { "…" } else { "" };
    let s = format!(
        "{lead}{}«{}»{}{trail}",
        &body[byte_of(start_c)..byte_of(at)],
        &body[byte_of(at)..byte_of((at + best_word_chars).min(total))],
        &body[byte_of((at + best_word_chars).min(total))..byte_of(end_c)],
    );
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
