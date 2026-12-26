//! Secret redaction for every string that reaches a model.
use std::{borrow::Cow, sync::LazyLock};

use regex::{Captures, Regex};

/// Longest prefix of an assigned value inspected before accepting it. Quantifiers on patterns
/// that can still be rejected are bounded too, so rescanning after a rejection stays linear.
const MAX_INSPECTED: usize = 256;

const PATTERN: &str = concat!(
    r"(?P<pem>-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----)",
    r"|(?P<jwt>eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*)",
    r"|(?P<github>gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,})",
    r"|(?P<aws>(?:AKIA|ASIA)[0-9A-Z]{16})",
    // Greedy: an unencoded `@` or `/` belongs to the password.
    r#"|://[^\s/?#:@"'<>]{0,64}:(?P<urlpass>[^\s"'<>]{1,128})@"#,
    r#"|(?i:authorization)["']?\s{0,8}[:=]\s{0,8}["']?(?i:basic)\s{1,8}(?P<basic>[A-Za-z0-9+/=]{8,512})"#,
    r"|(?P<slack>xox[abprs]-[A-Za-z0-9-]{10,})",
    r"|(?P<google>AIza[0-9A-Za-z_-]{30,})",
    r"|sk-ant-(?P<anthropic>[A-Za-z0-9_-]{8,48})",
    r"|sk-(?:proj-|or-|svcacct-)?(?P<openai>[A-Za-z0-9_-]{16,48})",
    r"|(?i:bearer)(?:\s|%20|\+)+(?P<bearer>[A-Za-z0-9._~+/=-]{12,48})",
    r"|(?i:(?P<key>password|passwd|api[_-]?key|secret(?:[_-]?(?:access[_-]?)?key)?|token))",
    r#"(?:\\{0,8}["'`]|%2[27]|\\{1,8}u002[27])?"#,
    r"(?P<op>\s{0,8}(?:=>|:=|={1,3}|:|(?i:%3[da]|\\{1,8}u003[da]))\s{0,8})",
    r#"(?P<quote>(?:\\{0,8}["'`]|%2[27]|\\{1,8}u002[27]){0,3})"#,
);

fn regex() -> Option<&'static Regex> {
    static RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(PATTERN).ok());
    RE.as_ref()
}

/// Replaces secrets with `[REDACTED:<kind>]`; borrows when nothing matched.
pub fn scrub(text: &str) -> Cow<'_, str> {
    // PATTERN is a constant covered by tests; if it ever failed to compile, withhold everything.
    let Some(re) = regex() else {
        return Cow::Borrowed("[REDACTED:unscannable]");
    };
    let mut out = String::new();
    let (mut copied, mut at) = (0, 0);
    while let Some(found) = re.captures_at(text, at) {
        match classify(text, &found) {
            Ok((kind, start, end)) => {
                out.push_str(&text[copied..start]);
                out.push_str("[REDACTED:");
                out.push_str(kind);
                out.push(']');
                (copied, at) = (end, end);
            }
            Err(resume) => at = resume,
        }
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[copied..]);
    Cow::Owned(out)
}

/// `Ok((kind, start, end))` to redact, `Err(resume_at)` when the match is ordinary text.
fn classify(text: &str, found: &Captures<'_>) -> Result<(&'static str, usize, usize), usize> {
    let (start, end) = found.get(0).map_or((0, 0), |m| (m.start(), m.end()));
    for kind in ["jwt", "github", "slack", "google"] {
        if let Some(m) = found.name(kind) {
            return Ok((kind, m.start(), m.end()));
        }
    }
    if let Some(m) = found.name("aws") {
        // `REGION_ASIAPACIFICSOUTHEAST` is a name; a key id stands alone.
        let joined = text.as_bytes().get(m.end()).copied().is_some_and(is_word)
            || (text[..m.start()].ends_with('_')
                && !m.as_str().bytes().any(|b| b.is_ascii_digit()));
        if bounded(text, m.start()) && !joined {
            return Ok(("aws", m.start(), m.end()));
        }
        return Err(m.start() + 1);
    }
    if let Some(m) = found.name("basic") {
        return Ok(("basic", m.start(), m.end()));
    }
    if let Some(m) = found.name("urlpass") {
        let pass = m.as_str();
        // `host:443/path@v` has a port where a password would be.
        let port = pass
            .split_once(['/', '?', '#'])
            .is_some_and(|(port, _)| port.bytes().all(|b| b.is_ascii_digit()));
        let package = PACKAGE_SCHEMES
            .iter()
            .any(|scheme| text[..start].ends_with(scheme));
        if port || package || placeholder(pass) || pass.starts_with(['$', '{', '[', '*']) {
            return Err(start + 3);
        }
        return Ok(("credential", m.start(), m.end()));
    }
    if found.name("pem").is_some() {
        return pem_end(text, end)
            .map(|end| ("private_key", start, end))
            .ok_or(end);
    }
    if let Some(m) = found.name("anthropic") {
        let body = m.as_str();
        if versioned(body) || random(body) || (bounded(text, start) && opaque(body)) {
            return Ok(("anthropic", start, extend(text, end, is_key_byte)));
        }
        return Err(start + 3);
    }
    if let Some(m) = found.name("openai") {
        if bounded(text, start) && opaque(m.as_str()) {
            return Ok(("openai", start, extend(text, end, is_key_byte)));
        }
        return Err(start + 3);
    }
    if let Some(m) = found.name("bearer") {
        let words = m
            .as_str()
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'-');
        if (mixed(m.as_str()) || (m.len() >= 32 && !words)) && !is_code(m.as_str(), true) {
            let end = extend(text, end, |b| is_key_byte(b) || b"._~+/=".contains(&b));
            return Ok(("bearer", m.start(), end));
        }
        return Err(m.start());
    }
    let (Some(key), Some(op), Some(quote)) =
        (found.name("key"), found.name("op"), found.name("quote"))
    else {
        return Err(text.len());
    };
    let closing = quote
        .as_str()
        .bytes()
        .last()
        .filter(|b| b"\"'`".contains(b));
    let password = key.as_str().to_ascii_lowercase().starts_with("pass");
    // Looked at from the end of the match: a rejected assignment resumes there.
    if placeholder(&text[end..]) || angle_placeholder(&text[end..]) {
        return Err(end);
    }
    if let Some(q) = closing.filter(|q| password && *q != b'`')
        && let Some(stop) = passphrase_end(&text[end..], q)
    {
        return Ok(("credential", end, end + stop));
    }
    let inspected = value_end(text, end, closing, MAX_INSPECTED);
    let value = &text[end..inspected];
    let bracketed =
        value.starts_with(['{', '[', '(']) && !value.bytes().any(|b| b.is_ascii_digit());
    if value.chars().nth(11).is_none() || (quote.is_empty() && bracketed) {
        return Err(end);
    }
    let spaced = op.as_str().contains(char::is_whitespace);
    // `PASSWORD=some_words` is an environment file, not an expression.
    let env = !spaced && key.as_str().bytes().all(|b| !b.is_ascii_lowercase());
    if quote.is_empty() && !env && is_code(value, spaced) {
        return Err(end);
    }
    // `key: word` is prose; `key=word` and `"key":"word"` are assignments.
    let assigned = op.as_str().trim() != ":" || !quote.is_empty();
    // `ordinary` runs last: only a value about to be redacted pays for it.
    if (mixed(value) || (assigned && (password || !value.contains(SEPARATORS))))
        && !ordinary(
            value,
            op.as_str().trim(),
            quote.as_str(),
            // Bare `token`, not `access_token`: the former is what parsers talk about.
            key.as_str().eq_ignore_ascii_case("token")
                && !text[..key.start()].ends_with(['_', '-']),
        )
    {
        return Ok(("credential", end, value_end(text, end, closing, usize::MAX)));
    }
    Err(end)
}

const SEPARATORS: [char; 4] = ['-', '_', '.', '/'];

/// Schemes whose `name:tag@digest` looks like `user:password@host`.
const PACKAGE_SCHEMES: [&str; 5] = ["docker", "npm", "oci", "pkg", "jsr"];

/// Values starting like this point somewhere else rather than hold a secret.
const LINK_PREFIXES: [&str; 7] = [
    "http://", "https://", "file://", "ssm://", "vault://", "op://", "arn:",
];

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `${…}`, `{{…}}`, `$(…)`, `$NAME`, `%NAME%` or an earlier redaction, at the start.
fn placeholder(value: &str) -> bool {
    let name_len = |s: &str| {
        s.bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
            .count()
    };
    let ends = |rest: &str| {
        rest.bytes()
            .next()
            .is_none_or(|b| b.is_ascii_whitespace() || b"\"'`;,&)@".contains(&b))
    };
    ["${", "{{", "$(", "[REDACTED:"]
        .iter()
        .any(|p| value.starts_with(p))
        || value
            .strip_prefix('$')
            .is_some_and(|s| name_len(s) > 0 && ends(&s[name_len(s)..]))
        || value.strip_prefix('%').is_some_and(|s| {
            name_len(s) > 0 && s[name_len(s)..].strip_prefix('%').is_some_and(ends)
        })
}

/// `<your-password>`: words only, so `<Xk9…` is not one.
fn angle_placeholder(value: &str) -> bool {
    value.strip_prefix('<').is_some_and(|s| {
        let len = s
            .bytes()
            .take(64)
            .take_while(|b| b.is_ascii_alphabetic() || b" _-".contains(b))
            .count();
        len > 0 && s[len..].starts_with('>')
    })
}

/// End of a quoted pass phrase closed on the same line. A capitalised sentence with no word
/// mixing letters and digits is a UI message.
fn passphrase_end(rest: &str, quote: u8) -> Option<usize> {
    let close = rest
        .bytes()
        .take(MAX_INSPECTED)
        .position(|b| b == quote || b == b'\n')
        .filter(|&i| rest.as_bytes()[i] == quote)?;
    let value = rest[..close].trim_end_matches('\\');
    let mixed_word = value.split_whitespace().any(|w| {
        w.bytes().any(|b| b.is_ascii_digit()) && w.bytes().any(|b| b.is_ascii_alphabetic())
    });
    let message = value.starts_with(|c: char| c.is_uppercase()) && !mixed_word;
    (value.len() >= 12
        && value.split_whitespace().nth(1).is_some()
        && !message
        && !value.starts_with(['<', '[', '$', '{']))
    .then_some(value.len())
}

/// Values that look opaque but are timestamps, links, paths, references or prose.
fn ordinary(value: &str, op: &str, quote: &str, bare_token: bool) -> bool {
    let b = value.as_bytes();
    let digits =
        |r: std::ops::Range<usize>| b.get(r).is_some_and(|s| s.iter().all(u8::is_ascii_digit));
    let timestamp = digits(0..4)
        && b.get(4) == Some(&b'-')
        && digits(5..7)
        && b.get(7) == Some(&b'-')
        && digits(8..10)
        && b[10..]
            .iter()
            .all(|b| b.is_ascii_digit() || b"-:TtZz.+,;".contains(b));
    // Every segment is a word or a number, never both.
    let lower_path = value.matches('/').count() >= 2
        && b.iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"/-_.".contains(b))
        && value.split(SEPARATORS).all(|part| {
            part.bytes().all(|b| b.is_ascii_digit())
                || part.bytes().all(|b| b.is_ascii_lowercase())
                || part.strip_prefix('v').is_some_and(|n| n.len() <= 2)
        });
    let link = LINK_PREFIXES.iter().any(|p| value.starts_with(p));
    let lower = value.to_ascii_lowercase();
    let template = lower.starts_with("your") && lower.ends_with("here");
    let compared = op.starts_with("==") && b.iter().all(u8::is_ascii_lowercase);
    // `key: …` written as prose, bare or as inline code.
    let prose = op == ":" && (quote.is_empty() || quote == "`");
    let slug = value.split('-').count() >= 3
        && value.split('-').all(|part| {
            part.bytes().all(|b| b.is_ascii_lowercase()) || part.bytes().all(|b| b.is_ascii_digit())
        });
    let numbered_word = bare_token && {
        let word = value.trim_end_matches(|c: char| c.is_ascii_digit());
        !word.is_empty()
            && value.len() - word.len() <= 4
            && word.bytes().all(|b| b.is_ascii_lowercase())
    };
    timestamp || link || lower_path || template || compared || (prose && (slug || numbered_word))
}

fn is_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Stops only at ASCII bytes the predicate rejects, so the result is a char boundary.
fn extend(text: &str, from: usize, keep: impl Fn(u8) -> bool) -> usize {
    let rest = &text.as_bytes()[from..];
    from + rest
        .iter()
        .position(|b| b.is_ascii() && !keep(*b))
        .unwrap_or(rest.len())
}

/// End of an assigned value, looking at no more than `max` bytes. An unquoted value runs
/// through `&`, `;` and `,` unless they end the clause or introduce the next `name=`.
fn value_end(text: &str, from: usize, quote: Option<u8>, max: usize) -> usize {
    let bytes = text.as_bytes();
    let limit = text.floor_char_boundary(from.saturating_add(max).min(text.len()));
    let mut at = from;
    let mut open = 0usize;
    while at < limit {
        let rest = &bytes[at + 1..];
        let stop = match bytes[at] {
            b if b.is_ascii_whitespace() => true,
            b'\\' => quote.is_none() || rest.first().is_none_or(|b| b"\"'`\\nrtu".contains(b)),
            b if quote.is_some() => Some(b) == quote,
            b'"' | b'\'' | b'`' | b'>' => true,
            b'<' => at > from,
            b'(' | b'{' | b'[' => {
                open += 1;
                false
            }
            // An unopened closer ends the value only where a clause could end.
            b')' | b'}' | b']' if open == 0 => {
                rest.first().is_none_or(|b| !b.is_ascii_alphanumeric())
            }
            b')' | b'}' | b']' => {
                open -= 1;
                false
            }
            b'&' | b';' | b',' => {
                let name = rest
                    .iter()
                    .take(64)
                    .take_while(|b| is_key_byte(**b) || **b == b'.')
                    .count();
                match rest.get(name) {
                    None => name == 0,
                    Some(b'=') => name > 0,
                    Some(b) => name == 0 && (b.is_ascii_whitespace() || b"\"'`)}]".contains(b)),
                }
            }
            b'%' => matches!(rest, [b'2', b'0' | b'2' | b'6' | b'7', ..]),
            _ => false,
        };
        if stop {
            return at;
        }
        at += 1;
    }
    limit
}

/// Whether a token starts here. The tail of an escape (`\n`, `\u0022`, `\x22`, `%3D`) is
/// punctuation in disguise, so it counts as a boundary.
fn bounded(text: &str, start: usize) -> bool {
    let before = &text.as_bytes()[..start];
    let hex = |n: usize, lead: &[u8]| {
        before.len() >= n + lead.len()
            && before[before.len() - n..].iter().all(u8::is_ascii_hexdigit)
            && before[..before.len() - n].ends_with(lead)
    };
    match before {
        [.., b'\\', b'n' | b'r' | b't' | b'b' | b'f'] => true,
        _ if hex(2, b"%") || hex(2, b"\\x") || hex(4, b"\\u") => true,
        _ => !text[..start]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric),
    }
}

/// Lowercase-to-uppercase steps.
fn humps(value: &str) -> usize {
    value
        .as_bytes()
        .windows(2)
        .filter(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
        .count()
}

/// Has a digit or an inner capital, which hyphenated prose does not.
fn mixed(value: &str) -> bool {
    value.bytes().any(|b| b.is_ascii_digit()) || humps(value) > 0
}

/// Some separator-free run interleaves character classes too often to be words and numbers.
fn random(value: &str) -> bool {
    value.split(SEPARATORS).any(|run| {
        let flips = run
            .as_bytes()
            .windows(2)
            .filter(|w| w[0].is_ascii_digit() != w[1].is_ascii_digit())
            .count();
        run.len() >= 8
            && (flips >= 3 || (flips > 0 && run.len() >= 16) || humps(run) * 5 >= run.len())
    })
}

fn opaque(value: &str) -> bool {
    random(value) || !value.contains(SEPARATORS)
}

/// `api03-…`, `oat01-…`: the version segment of a real Anthropic key.
fn versioned(body: &str) -> bool {
    body.split_once('-').is_some_and(|(kind, _)| {
        matches!(
            kind.trim_end_matches(|c: char| c.is_ascii_digit()),
            "api" | "admin" | "oat" | "ort" | "sid"
        ) && kind.ends_with(|c: char| c.is_ascii_digit())
    })
}

/// An unquoted value that reads as an identifier or member path rather than a literal.
fn is_code(value: &str, spaced: bool) -> bool {
    let path = value
        .trim_start_matches(['&', '*'])
        .trim_end_matches([';', ','])
        .replace(['?', '!'], "")
        .replace("::", ".");
    let (path, call) = match path.split_once(['(', '[']) {
        Some((callee, _)) => (callee, true),
        None => (path.as_str(), false),
    };
    let identifiers = path.split('.').all(|part| {
        part.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == '$')
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
    });
    let digits = path.bytes().any(|b| b.is_ascii_digit());
    let named = path.contains('.')
        || (path.contains('_') && (spaced || !digits))
        || (spaced && (humps(path) > 0 || (call && !digits)));
    // Member names such as `getUserById` have many humps, so only digits prove randomness.
    identifiers && named && !(digits && random(path))
}

/// End of the key material after a BEGIN line, or `None` when no key body follows it (prose
/// or source code that merely mentions the marker). A missing END line is fine.
fn pem_end(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let base64 = |b: u8| b.is_ascii_alphanumeric() || b"+/=".contains(&b);
    let mut at = from;
    let mut end = None;
    let mut headers = 0;
    loop {
        // Line breaks, escaped line breaks, and the glue of string literals split over lines.
        while let Some(b) = bytes.get(at) {
            at += match b {
                b'\\' if matches!(bytes.get(at + 1), Some(b'n' | b'r' | b't')) => 2,
                b if b.is_ascii_whitespace() || b"\\\"',>|".contains(b) => 1,
                b'+' if bytes.get(at + 1).is_some_and(u8::is_ascii_whitespace) => 1,
                _ => break,
            };
        }
        // Line numbers added by file readers: `2: `, `2|`, `2→`.
        let digits = bytes[at..]
            .iter()
            .take(8)
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digits > 0 {
            let after = &bytes[at + digits..];
            let mark = if after.starts_with("→".as_bytes()) {
                "→".len()
            } else {
                usize::from(matches!(after.first(), Some(b':' | b'|' | b'\t')))
            };
            if mark > 0 {
                at += digits + mark;
                continue;
            }
        }
        if end.is_some() && bytes[at..].starts_with(b"-----END ") {
            let label = at + 9;
            return Some(match text[label..].find("-----") {
                Some(len) if len <= 60 => label + len + 5,
                _ => label,
            });
        }
        let stop = at + bytes[at..].iter().take_while(|b| base64(**b)).count();
        let run = &text[at..stop];
        let key = match end {
            None => run.len() >= 40 || (run.len() >= 16 && mixed(run)),
            Some(_) => {
                run.len() >= 40
                    || run
                        .bytes()
                        .any(|b| b.is_ascii_digit() || b"+/=".contains(&b))
                    || run.bytes().filter(u8::is_ascii_uppercase).count() > 1
            }
        };
        if key {
            at = stop;
            end = Some(stop);
            continue;
        }
        // `Proc-Type: 4,ENCRYPTED` and the like come before the body.
        let name = at
            + bytes[at..]
                .iter()
                .take(40)
                .take_while(|b| is_key_byte(**b))
                .count();
        if end.is_some() || headers == 8 || name == at || !bytes[name..].starts_with(b": ") {
            return end;
        }
        headers += 1;
        let line = &bytes[name..bytes.len().min(name + 200)];
        at = name
            + line
                .iter()
                .enumerate()
                .position(|(i, b)| *b == b'\n' || line[i..].starts_with(b"\\n"))?;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn redacts_each_kind() {
        let body = "a1B2".repeat(10);
        for (text, kind) in [
            (format!("sk-ant-api03-{body}"), "anthropic"),
            ("sk-ant-abcdefghijkl".into(), "anthropic"),
            (format!("sk-{body}"), "openai"),
            (format!("sk-proj-{body}"), "openai"),
            (format!("sk-or-v1-{body}"), "openai"),
            (format!("ghp_{body}"), "github"),
            (format!("github_pat_{body}"), "github"),
            (format!("AKIA{}", "ABCD".repeat(4)), "aws"),
            (format!("xoxb-{body}"), "slack"),
            (format!("AIza{body}"), "google"),
            (format!("eyJ{body}.eyJ{body}.{body}"), "jwt"),
        ] {
            for wrapped in [
                text.clone(),
                format!("x \"{text}\" y"),
                serde_json::json!({ "k": format!("line\n{text}\nend") }).to_string(),
            ] {
                let clean = scrub(&wrapped);
                assert!(clean.contains(&format!("[REDACTED:{kind}]")), "{clean}");
                assert!(!clean.contains(&text), "{clean}");
                assert_eq!(scrub(&clean), clean);
            }
        }
        assert_eq!(
            scrub(&format!("Authorization: Bearer {body} ok")),
            "Authorization: Bearer [REDACTED:bearer] ok"
        );
        let pem = format!("-----BEGIN RSA PRIVATE KEY-----\n{body}\n-----END RSA PRIVATE KEY-----");
        assert_eq!(scrub(&format!("a {pem} b")), "a [REDACTED:private_key] b");
        assert!(!scrub(&serde_json::json!([pem]).to_string()).contains(&body));
        assert!(!scrub(&pem[..60]).contains("a1B2"));
        let long = format!("sk-ant-{}", "a1B2".repeat(500));
        assert_eq!(scrub(&long), "[REDACTED:anthropic]");
    }

    /// `(input, part that must not survive)`, from the break reports.
    const MUST_REDACT: &[(&str, &str)] = &[
        ("password=Xk9fj(Q2mZpL7vB", "Q2mZ"),
        ("DB_PASSWORD=Xk9fjQ2m)ZpL7vB", "ZpL7"),
        ("password=<Xk9fjQ2mZpL7vB", "Q2mZ"),
        ("PASSWORD=Xk9${fjQ2mZpL7vB", "Q2mZ"),
        ("password='Xk9{{fjQ2mZpL7vB'", "Q2mZ"),
        ("password=2024-01-Xk9fjQ2mZpL7", "Q2mZ"),
        (r#"DB_PASSWORD="Xk9fj://Q2mZpL7vB""#, "Q2mZ"),
        ("password=xk9/fjq/2mzpl7vb", "2mzpl"),
        (r#"password="correct horse battery staple""#, "staple"),
        (r#"password: "Tr0ub4dor and 3 more words here ok""#, "words"),
        ("DB_PASSWORD: 'correct horse battery 9'", "battery"),
        ("access_token: qzvkwpxj93817264", "93817"),
        ("postgres://admin:p@ssw0rdLong1@db:5432/x", "ssw0rd"),
        ("postgres://admin:pa/ss0rdLong1@db/x", "ss0rd"),
        ("https://user:hunter2@host", "hunter2"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNl"),
        ("id ASIAABCDEFGHIJKLMNOP end", "ASIA"),
        ("password=Tr0ub4dor&3xyzzyQQ", "3xyz"),
        ("password=abc123;Def456ghi789", "Def4"),
        ("?password%3Dhunter2hunter2abc", "hunter"),
        ("?access_token%3Dabcdef123456ghij", "abcdef"),
        ("PASSWORD=''hunter2hunter2''", "hunter"),
        ("password => 'hunter2hunter2'", "hunter"),
        ("password := hunter2hunter2", "hunter"),
        ("?key%3Dsk-proj-Ab3dEf6hIj9kLmNoPqRs", "Ab3d"),
        (
            "1: -----BEGIN PRIVATE KEY-----\n2: MIIEowIBAAKCAQEA7bq3Zx9PvLm2",
            "MIIE",
        ),
        ("token: sha256:9f86d081884c7d659a2f", "9f86"),
        ("secret: prod-db-credentials-v2", "prod-db"),
        ("password=xxxxxxxxxxxxxxxx", "xxxx"),
    ];

    const MUST_KEEP: &[&str] = &[
        "REGION_ASIAPACIFICSOUTHEAST = 1",
        "EURASIANECONOMICUNION2024X",
        "token: tokio_util::sync::CancellationToken,",
        "token: &CancellationToken,",
        "token: crate::auth::AccessToken2,",
        r#""password": "Minimum 8 characters""#,
        r#"password: "At least 12 characters""#,
        "password: 'Step 2 of 3 done'",
        "docker://alpine:3.18@sha256:9f86d081",
        "npm://react:18.2.0@latest",
        "https://unpkg.com:443/react@18",
        "next_token = *const_token_ptr2",
        "PASSWORD=%DB_PASSWORD%",
        "password=<your-password>",
        "token: 2024-01-15T10:30:00Z",
        "Reset your password: https://example.com/reset/2024",
        "Token: approximately1500 per page",
        "password: minimum-length-is-12-characters",
        "secret: projects/acme/secrets/db-pass/versions/3",
        "PASSWORD=$DB_PASSWORD",
        r#"if token == "endofsentence":"#,
        "error: unexpected token: `identifier123`",
        r#"password="your-password-here""#,
        "bearer internationalization-responsibilities",
        "task-ant-colony-2024-results",
        "branch sk-1234-fix-login-redirect-bug",
        "cluster sk-region-eu-west-1-primary",
        "password = request.form_data",
        "self.password=password_field",
        "const token = response.usage.inputTokens;",
        "token = result1.sessionId",
        "token = authenticate(user_record)",
        "max_token: 4096",
    ];

    #[test]
    fn must_redact_and_must_keep() {
        let leaked: Vec<_> = MUST_REDACT
            .iter()
            .filter(|(text, secret)| {
                let clean = scrub(text);
                clean.contains(secret) || scrub(&clean) != clean
            })
            .map(|(text, _)| (text, scrub(text)))
            .collect();
        let damaged: Vec<_> = MUST_KEEP
            .iter()
            .filter(|text| scrub(text) != **text)
            .map(|text| scrub(text))
            .collect();
        assert!(
            leaked.is_empty() && damaged.is_empty(),
            "{leaked:#?} {damaged:#?}"
        );
    }

    #[test]
    fn redacts_assignments() {
        for text in [
            "password=correcthorsebattery",
            "DB_PASSWORD='hunter2hunter2'",
            "api_key=abcdef123456",
            "client_secret=abcdefghijkl",
            r#"{"access_token":"abcdef123456"}"#,
            r#"{\"password\":\"hunterhunterhunter\"}"#,
            "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG",
        ] {
            assert!(scrub(text).contains("[REDACTED:credential]"), "{text}");
        }
    }

    #[test]
    fn leaves_prose_and_ids_alone() {
        for text in [
            "the bearer of news",
            "bearer responsibilities include reporting",
            "skip-antenna",
            "task-ant-colony-optimisation",
            "task-123e4567-e89b-12d3-a456-426614174000",
            "sk-loading-spinner-container",
            "token budget",
            "max_tokens=1000000000000",
            "token: something-in-ordinary-prose",
            "the secret: perseverance",
            "commit 0b9f3a1c5d7e9f1a3b5c7d9e1f3a5b7c9d1e3f5a",
            "123e4567-e89b-12d3-a456-426614174000",
            "héllo wörld",
        ] {
            assert!(
                matches!(scrub(text), Cow::Borrowed(t) if t == text),
                "{text}"
            );
        }
    }

    #[test]
    fn redacts_encoded_and_punctuated_secrets() {
        let key = "sk-proj-Ab3dEf6hIj9kLmNoPqRs";
        for prefix in ["?key%3D", "q=%22", "a%20", r"\u0022", r"\x22", r"\n"] {
            let clean = scrub(&format!("{prefix}{key}")).into_owned();
            assert_eq!(clean, format!("{prefix}[REDACTED:openai]"));
        }
        for (text, clean) in [
            ("?password%3Dhunter2hunter2abc&u=1", "?password%3D[]&u=1"),
            (
                "?access_token%3Dabcdef123456ghij%26u%3D1",
                "?access_token%3D[]%26u%3D1",
            ),
            ("password=Tr0ub4dor&3xyzzyQQ", "password=[]"),
            ("password=abc123;Def456ghi789", "password=[]"),
            ("?password=hunter2hunter2&user=bob", "?password=[]&user=bob"),
            ("password=hunter2hunter2; next", "password=[]; next"),
            ("PASSWORD=''hunter2hunter2''", "PASSWORD=''[]''"),
            ("password => 'hunter2hunter2'", "password => '[]'"),
            ("password := hunter2hunter2", "password := []"),
            ("password := \"a&b;c(d)e,f123\"", "password := \"[]\""),
            ("API_TOKEN=correct_horse_battery9", "API_TOKEN=[]"),
        ] {
            let clean = clean.replace("[]", "[REDACTED:credential]");
            assert_eq!(scrub(text), clean);
            assert_eq!(scrub(&clean), clean);
        }
    }

    #[test]
    fn pem_is_bounded_by_its_body() {
        let line = "MIIEowIBAAKCAQEA7bq3Zx9PvLm2QwErTyUiOpAsDfGhJkLzXcVbNm1234567890";
        let begin = "-----BEGIN RSA PRIVATE KEY-----";
        let headers = "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0123456789ABCDEF\n\n";
        for eol in ["\n", "\\n", "\r\n"] {
            let body = format!("{begin}\n{headers}{line}\n{line}\nab12==\n").replace('\n', eol);
            let clean = scrub(&format!("{body}then prose follows")).into_owned();
            assert_eq!(
                clean,
                format!("[REDACTED:private_key]{eol}then prose follows")
            );
        }
        for text in [
            "the header -----BEGIN PRIVATE KEY----- before parsing the file and report it",
            "if (s.startsWith(\"-----BEGIN PRIVATE KEY-----\")) { load(s); }\nconst end = \"-----END PRIVATE KEY-----\";",
            "a = \"-----BEGIN PRIVATE KEY-----\", b = \"-----END PRIVATE KEY-----\"",
        ] {
            assert_eq!(scrub(text), text);
        }
    }

    #[test]
    fn leaves_names_and_code_alone() {
        for text in [
            "task-ant-colony-2024-results",
            "branch sk-1234-fix-login-redirect-bug",
            "cluster sk-region-eu-west-1-primary",
            "password = request.form_data",
            "self.password=password_field",
            "const token = response.usage.inputTokens;",
            "token = result1.sessionId",
            "password := request.FormValue(\"password\")",
            "tokens.map(token => token.sessionId)",
            "this.token = opts?.accessToken;",
            "token = getUserByIdOrName(1)",
            "password: \"${process.env.DB_PASSWORD_1}\"",
            "max_token: 4096",
        ] {
            assert_eq!(scrub(text), text);
        }
    }

    #[test]
    fn adversarial_input_stays_linear() {
        let started = std::time::Instant::now();
        for unit in [
            "sk-",
            "sk-ant-",
            "-----BEGIN PRIVATE KEY-----!",
            "token:",
            "token=a1.",
            "token:a-",
            "token=\\\\\"",
            "-----BEGIN PRIVATE KEY-----A-B: ",
            "bearer ",
        ] {
            scrub(&unit.repeat(500_000 / unit.len()));
            println!("{:?} {unit}", started.elapsed());
        }
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
    }
}
