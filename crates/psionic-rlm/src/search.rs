//! Trusted hybrid retrieval. Every statement here is fixed Rust SQL; user text is only
//! ever bound as a parameter, and reaches FTS5 solely as quoted strings.

use std::{
    cell::RefCell,
    collections::HashMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use rusqlite::{Connection, ErrorCode, OpenFlags, ToSql, params};
use serde::{Deserialize, Serialize};

use crate::{Limits, Result, RlmError, scrub::scrub};

const DIMS: usize = 384;
/// Query bytes considered; the rest is ignored.
const MAX_QUERY_BYTES: usize = 16 * 1024;
const MAX_TOKENS: usize = 32;
const MAX_TRIGRAMS: usize = 96;
const MAX_LIMIT: usize = 50;
const MAX_CANDIDATES: usize = 1_000;
/// Cosine below this is indistinguishable from hash collisions.
const MIN_COSINE: f32 = 0.12;

/// Text to fixed-size int8 vector.
pub trait Embedder {
    fn embed(&self, text: &str) -> Vec<i8>;
}

/// Deterministic 384-dimension signed feature hashing over lowercased words, word bigrams
/// and character 3-5-grams, L2-normalised and scaled by 127.
///
/// This measures lexical similarity (shared spellings), not meaning.
#[derive(Debug, Clone, Copy, Default)]
pub struct HashEmbedder;

// FNV-1a: stable across builds, unlike `DefaultHasher`; stored vectors depend on it.
fn fnv(seed: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(seed, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn add_feature(acc: &mut [f32; DIMS], hash: u64, weight: f32) {
    // FNV's high bits mix poorly on short keys.
    let mixed = (hash ^ (hash >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    let mixed = mixed ^ (mixed >> 33);
    let sign = if mixed >> 63 == 0 { weight } else { -weight };
    acc[(mixed % DIMS as u64) as usize] += sign;
}

impl Embedder for HashEmbedder {
    fn embed(&self, text: &str) -> Vec<i8> {
        const SEED: u64 = 0xcbf2_9ce4_8422_2325;
        let mut acc = [0f32; DIMS];
        let mut word = String::new();
        let mut bounds = Vec::new();
        let mut previous = None;
        for raw in words(text) {
            word.clear();
            word.push('^');
            word.extend(raw.chars().flat_map(char::to_lowercase));
            word.push('$');
            let whole = fnv(SEED, word.as_bytes());
            add_feature(&mut acc, whole, 1.0);
            if let Some(prev) = previous {
                add_feature(&mut acc, fnv(prev, word.as_bytes()), 0.7);
            }
            previous = Some(whole);
            bounds.clear();
            bounds.extend(word.char_indices().map(|(i, _)| i));
            bounds.push(word.len());
            for n in 3..=5 {
                for w in bounds.windows(n + 1) {
                    let gram = &word.as_bytes()[w[0]..w[n]];
                    add_feature(&mut acc, fnv(SEED ^ n as u64, gram), 0.35);
                }
            }
        }
        let norm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
        let scale = if norm > 0.0 { 127.0 / norm } else { 0.0 };
        acc.iter().map(|x| (x * scale).round() as i8).collect()
    }
}

/// Emoji and pictographs count as word characters so they stay searchable.
fn is_pictograph(c: char) -> bool {
    matches!(c, '\u{2600}'..='\u{27BF}' | '\u{1F000}'..='\u{1FAFF}')
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || is_pictograph(c)))
        .filter(|w| !w.is_empty())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weights {
    pub fts: f64,
    pub trigram: f64,
    pub vector: f64,
    pub phrase: f64,
    pub recency: f64,
    pub rrf_k: f64,
    /// Hits each leg contributes before fusion.
    pub candidates: f64,
    pub entry_boost: f64,
    pub doc_boost: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            fts: 1.0,
            trigram: 0.6,
            vector: 0.7,
            phrase: 1.2,
            recency: 0.1,
            rrf_k: 60.0,
            candidates: 100.0,
            entry_boost: 1.0,
            doc_boost: 1.0,
        }
    }
}

impl Weights {
    /// Rejects values that would silently switch off or invert ranking.
    pub fn validate(&self) -> Result<()> {
        const MAX: f64 = 1e6;
        for (name, value, min, max) in [
            ("fts", self.fts, 0.0, MAX),
            ("trigram", self.trigram, 0.0, MAX),
            ("vector", self.vector, 0.0, MAX),
            ("phrase", self.phrase, 0.0, MAX),
            ("recency", self.recency, 0.0, MAX),
            ("rrf_k", self.rrf_k, 0.0, MAX),
            ("candidates", self.candidates, 1.0, MAX_CANDIDATES as f64),
            ("entry_boost", self.entry_boost, 0.0, MAX),
            ("doc_boost", self.doc_boost, 0.0, MAX),
        ] {
            if !(min..=max).contains(&value) {
                return Err(RlmError::Invalid(format!(
                    "weight {name} = {value} is outside {min}..={max}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchKind {
    Entries,
    Docs,
    #[default]
    All,
}

/// `after` and `before` are inclusive and compare only as many characters of `ts` as the
/// bound has, so `before: "2024-03"` keeps all of March. `role` and `sessionId` exclude docs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct SearchOpts {
    pub limit: usize,
    pub kind: SearchKind,
    pub after: Option<String>,
    pub before: Option<String>,
    pub role: Option<String>,
    pub session_id: Option<String>,
    pub snippet_chars: usize,
}

impl Default for SearchOpts {
    fn default() -> Self {
        Self {
            limit: 10,
            kind: SearchKind::All,
            after: None,
            before: None,
            role: None,
            session_id: None,
            snippet_chars: 600,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hit {
    /// `"entry"` or `"doc"`.
    pub kind: String,
    pub id: i64,
    pub session_id: Option<String>,
    pub seq: Option<i64>,
    pub path: Option<String>,
    pub title: Option<String>,
    pub ts: String,
    pub role: Option<String>,
    pub text: String,
    pub score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Table {
    Entry,
    Doc,
}

struct CachedVector {
    table: Table,
    id: i64,
    ts: String,
    role: Option<String>,
    session_id: Option<String>,
    norm: f32,
    v: Vec<i8>,
}

struct VectorCache {
    /// `PRAGMA data_version` at load time; changes when another connection commits.
    version: i64,
    vectors: Vec<CachedVector>,
}

pub struct Searcher {
    conn: Connection,
    /// JSON array bound into every statement.
    scopes: String,
    limits: Limits,
    weights: Weights,
    cache: RefCell<Option<VectorCache>>,
    epoch: Instant,
    /// Microseconds after `epoch` at which the running statement is interrupted.
    deadline_us: Arc<AtomicU64>,
}

type Scores = HashMap<(Table, i64), f64>;

impl Searcher {
    pub fn open(
        db_path: impl AsRef<Path>,
        scopes: &[String],
        limits: &Limits,
        weights: Weights,
    ) -> Result<Self> {
        let mut conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(limits.sql_deadline)?;
        let epoch = Instant::now();
        let deadline_us = Arc::new(AtomicU64::new(u64::MAX));
        let watched = Arc::clone(&deadline_us);
        conn.progress_handler(
            1_000,
            Some(move || micros(epoch.elapsed()) >= watched.load(Ordering::Relaxed)),
        )?;
        Ok(Self {
            conn,
            scopes: serde_json::to_string(scopes)?,
            limits: limits.clone(),
            weights,
            cache: RefCell::new(None),
            epoch,
            deadline_us,
        })
    }

    pub fn search(&self, query: &str, opts: &SearchOpts) -> Result<Vec<Hit>> {
        let deadline = Instant::now() + self.limits.sql_deadline;
        self.deadline_us
            .store(micros(deadline - self.epoch), Ordering::Relaxed);
        match self.run(query, opts, deadline) {
            Err(RlmError::Sqlite(e))
                if e.sqlite_error_code() == Some(ErrorCode::OperationInterrupted) =>
            {
                Err(deadline_error())
            }
            other => other,
        }
    }

    fn run(&self, query: &str, opts: &SearchOpts, deadline: Instant) -> Result<Vec<Hit>> {
        let query = &query[..query.floor_char_boundary(MAX_QUERY_BYTES)];
        let sequence: Vec<String> = words(query)
            .take(MAX_TOKENS)
            .map(str::to_lowercase)
            .collect();
        let limit = opts.limit.min(MAX_LIMIT);
        if sequence.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut tokens: Vec<&str> = Vec::with_capacity(sequence.len());
        for t in &sequence {
            if !tokens.contains(&t.as_str()) {
                tokens.push(t);
            }
        }
        // Tokens hold only alphanumerics and pictographs, so quoting cannot be escaped.
        let any_word = or_query(tokens.iter().copied());
        let mut trigrams: Vec<String> = Vec::new();
        for token in &tokens {
            let chars: Vec<char> = token.chars().collect();
            for w in chars.windows(3) {
                let gram: String = w.iter().collect();
                if trigrams.len() < MAX_TRIGRAMS && !trigrams.contains(&gram) {
                    trigrams.push(gram);
                }
            }
        }
        let any_trigram = or_query(trigrams.iter().map(String::as_str));
        // unicode61 drops pictographs, so such queries are matched literally instead.
        let literal = query.chars().any(is_pictograph);
        let phrase = if literal {
            Some(query.trim().to_owned())
        } else {
            (sequence.len() > 1).then(|| format!("\"{}\"", sequence.join(" ")))
        };

        let mut tables = Vec::with_capacity(2);
        if opts.kind != SearchKind::Docs {
            tables.push(Table::Entry);
        }
        if opts.kind != SearchKind::Entries && opts.role.is_none() && opts.session_id.is_none() {
            tables.push(Table::Doc);
        }

        let w = &self.weights;
        let candidates = (w.candidates.max(1.0) as usize).min(MAX_CANDIDATES);
        let mut scores = Scores::new();
        for &table in &tables {
            let (base, fts, tri) = match table {
                Table::Entry => ("entries", "entries_fts", "entries_tri"),
                Table::Doc => ("docs", "docs_fts", "docs_tri"),
            };
            let ids = self.match_leg(table, base, fts, &any_word, opts, candidates)?;
            self.fuse(&mut scores, table, &ids, w.fts);
            if !any_trigram.is_empty() {
                let ids = self.match_leg(table, base, tri, &any_trigram, opts, candidates)?;
                self.fuse(&mut scores, table, &ids, w.trigram);
            }
            if let Some(phrase) = &phrase {
                let ids = if literal {
                    self.literal_leg(table, base, phrase, opts, candidates)?
                } else {
                    self.match_leg(table, base, fts, phrase, opts, candidates)?
                };
                self.fuse(&mut scores, table, &ids, w.phrase);
            }
        }
        if w.vector != 0.0 {
            self.vector_leg(query, opts, &tables, candidates, deadline, &mut scores)?;
        }
        self.hydrate(scores, &tokens, opts, limit, deadline)
    }

    fn fuse(&self, scores: &mut Scores, table: Table, ids: &[i64], weight: f64) {
        for (rank, id) in ids.iter().enumerate() {
            *scores.entry((table, *id)).or_default() +=
                weight / (self.weights.rrf_k + rank as f64 + 1.0);
        }
    }

    /// Ids of `index` MATCH `expr` in bm25 order.
    fn match_leg(
        &self,
        table: Table,
        base: &str,
        index: &str,
        expr: &str,
        opts: &SearchOpts,
        limit: usize,
    ) -> Result<Vec<i64>> {
        let sql = format!(
            "SELECT t.id FROM {index} JOIN {base} t ON t.id = {index}.rowid
             WHERE {index} MATCH ?1 AND t.scope IN (SELECT value FROM json_each(?2)) {}
             ORDER BY bm25({index}), t.id LIMIT ?3",
            filters(table)
        );
        self.ids(&sql, table, expr, opts, limit)
    }

    fn literal_leg(
        &self,
        table: Table,
        base: &str,
        needle: &str,
        opts: &SearchOpts,
        limit: usize,
    ) -> Result<Vec<i64>> {
        let sql = format!(
            "SELECT t.id FROM {base} t
             WHERE instr(t.text, ?1) > 0 AND t.scope IN (SELECT value FROM json_each(?2)) {}
             ORDER BY t.ts DESC, t.id LIMIT ?3",
            filters(table)
        );
        self.ids(&sql, table, needle, opts, limit)
    }

    fn ids(
        &self,
        sql: &str,
        table: Table,
        needle: &str,
        opts: &SearchOpts,
        limit: usize,
    ) -> Result<Vec<i64>> {
        let limit = limit as i64;
        let mut values: Vec<&dyn ToSql> =
            vec![&needle, &self.scopes, &limit, &opts.after, &opts.before];
        if table == Table::Entry {
            values.push(&opts.role);
            values.push(&opts.session_id);
        }
        let mut stmt = self.conn.prepare_cached(sql)?;
        let ids = stmt
            .query_map(&values[..], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(ids)
    }

    fn load_vectors(&self) -> Result<Vec<CachedVector>> {
        let mut stmt = self.conn.prepare(
            "SELECT 0, t.id, t.ts, t.role, t.session_id, v.v
             FROM vectors v JOIN entries t ON v.kind = 'entry' AND t.id = v.item_id
             WHERE t.scope IN (SELECT value FROM json_each(?1))
             UNION ALL
             SELECT 1, t.id, t.ts, NULL, NULL, v.v
             FROM vectors v JOIN docs t ON v.kind = 'doc' AND t.id = v.item_id
             WHERE t.scope IN (SELECT value FROM json_each(?1))",
        )?;
        let rows = stmt.query_map(params![self.scopes], |r| {
            let bytes = r.get_ref(5)?.as_blob()?;
            let v: Vec<i8> = bytes.iter().map(|b| i8::from_ne_bytes([*b])).collect();
            Ok(CachedVector {
                table: if r.get::<_, i64>(0)? == 0 {
                    Table::Entry
                } else {
                    Table::Doc
                },
                id: r.get(1)?,
                ts: r.get(2)?,
                role: r.get(3)?,
                session_id: r.get(4)?,
                norm: norm(&v),
                v,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    fn vector_leg(
        &self,
        query: &str,
        opts: &SearchOpts,
        tables: &[Table],
        limit: usize,
        deadline: Instant,
        scores: &mut Scores,
    ) -> Result<()> {
        let needle = HashEmbedder.embed(query);
        let needle_norm = norm(&needle);
        if needle_norm == 0.0 {
            return Ok(());
        }
        let version: i64 = self
            .conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))?;
        let mut slot = self.cache.borrow_mut();
        let cache = match &mut *slot {
            Some(c) if c.version == version => c,
            stale => stale.insert(VectorCache {
                version,
                vectors: self.load_vectors()?,
            }),
        };
        if Instant::now() >= deadline {
            return Err(deadline_error());
        }
        for &table in tables {
            let mut ranked: Vec<(f32, i64)> = cache
                .vectors
                .iter()
                .filter(|c| c.table == table && c.norm > 0.0 && admits(opts, c))
                .filter_map(|c| {
                    let dot: i32 = needle
                        .iter()
                        .zip(&c.v)
                        .map(|(a, b)| i32::from(*a) * i32::from(*b))
                        .sum();
                    let cosine = dot as f32 / (needle_norm * c.norm);
                    (cosine >= MIN_COSINE).then_some((cosine, c.id))
                })
                .collect();
            let order = |a: &(f32, i64), b: &(f32, i64)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            if ranked.len() > limit {
                ranked.select_nth_unstable_by(limit, order);
                ranked.truncate(limit);
            }
            ranked.sort_unstable_by(order);
            let ids: Vec<i64> = ranked.into_iter().map(|(_, id)| id).collect();
            self.fuse(scores, table, &ids, self.weights.vector);
        }
        Ok(())
    }

    /// Adds the recency leg and boosts, then loads and scrubs the winners.
    fn hydrate(
        &self,
        scores: Scores,
        tokens: &[&str],
        opts: &SearchOpts,
        limit: usize,
        deadline: Instant,
    ) -> Result<Vec<Hit>> {
        let mut ranked: Vec<((Table, i64), f64, String)> = Vec::with_capacity(scores.len());
        {
            let mut entry_ts = self.conn.prepare_cached(
                "SELECT ts FROM entries WHERE id = ?1 AND scope IN (SELECT value FROM json_each(?2))",
            )?;
            let mut doc_ts = self.conn.prepare_cached(
                "SELECT ts FROM docs WHERE id = ?1 AND scope IN (SELECT value FROM json_each(?2))",
            )?;
            for (key, score) in scores {
                let stmt = match key.0 {
                    Table::Entry => &mut entry_ts,
                    Table::Doc => &mut doc_ts,
                };
                let ts: String = stmt.query_row(params![key.1, self.scopes], |r| r.get(0))?;
                ranked.push((key, score, ts));
            }
        }
        let w = &self.weights;
        ranked.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
        let mut newer = 0;
        for i in 0..ranked.len() {
            // Equal timestamps share a rank.
            if i > 0 && ranked[i].2 != ranked[i - 1].2 {
                newer = i;
            }
            let boost = match ranked[i].0.0 {
                Table::Entry => w.entry_boost,
                Table::Doc => w.doc_boost,
            };
            ranked[i].1 = (ranked[i].1 + w.recency / (w.rrf_k + newer as f64 + 1.0)) * boost;
        }
        ranked.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(limit);

        let mut entry = self.conn.prepare_cached(
            "SELECT session_id, seq, NULL, NULL, role, text FROM entries
             WHERE id = ?1 AND scope IN (SELECT value FROM json_each(?2))",
        )?;
        let mut doc = self.conn.prepare_cached(
            "SELECT NULL, NULL, path, title, NULL, text FROM docs
             WHERE id = ?1 AND scope IN (SELECT value FROM json_each(?2))",
        )?;
        let mut hits = Vec::with_capacity(ranked.len());
        for ((table, id), score, ts) in ranked {
            if Instant::now() >= deadline {
                return Err(deadline_error());
            }
            let (stmt, kind) = match table {
                Table::Entry => (&mut entry, "entry"),
                Table::Doc => (&mut doc, "doc"),
            };
            hits.push(stmt.query_row(params![id, self.scopes], |r| {
                let clean = |i: usize| -> rusqlite::Result<Option<String>> {
                    Ok(r.get::<_, Option<String>>(i)?
                        .map(|s| scrub(&s).into_owned()))
                };
                let text: String = r.get(5)?;
                Ok(Hit {
                    kind: kind.to_owned(),
                    id,
                    session_id: clean(0)?,
                    seq: r.get(1)?,
                    path: clean(2)?,
                    title: clean(3)?,
                    ts: scrub(&ts).into_owned(),
                    role: clean(4)?,
                    // Scrub the whole text first so a cut secret cannot slip through.
                    text: snippet(&scrub(&text), tokens, opts.snippet_chars),
                    score,
                })
            })?);
        }
        Ok(hits)
    }
}

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

fn deadline_error() -> RlmError {
    RlmError::Deadline("search exceeded sql_deadline".to_owned())
}

fn or_query<'a>(terms: impl Iterator<Item = &'a str>) -> String {
    terms
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}

/// Parameters 4.. of the leg statements; [`admits`] mirrors this for cached vectors.
fn filters(table: Table) -> &'static str {
    match table {
        Table::Entry => {
            "AND (?4 IS NULL OR substr(t.ts, 1, length(?4)) >= ?4)
             AND (?5 IS NULL OR substr(t.ts, 1, length(?5)) <= ?5)
             AND (?6 IS NULL OR t.role = ?6)
             AND (?7 IS NULL OR t.session_id = ?7)"
        }
        Table::Doc => {
            "AND (?4 IS NULL OR substr(t.ts, 1, length(?4)) >= ?4)
             AND (?5 IS NULL OR substr(t.ts, 1, length(?5)) <= ?5)"
        }
    }
}

fn admits(opts: &SearchOpts, c: &CachedVector) -> bool {
    let prefix = |bound: &str| c.ts.get(..bound.len()).unwrap_or(&c.ts);
    opts.after.as_deref().is_none_or(|a| prefix(a) >= a)
        && opts.before.as_deref().is_none_or(|b| prefix(b) <= b)
        && (opts.role.is_none() || opts.role == c.role)
        && (opts.session_id.is_none() || opts.session_id == c.session_id)
}

fn norm(v: &[i8]) -> f32 {
    (v.iter().map(|x| i32::from(*x) * i32::from(*x)).sum::<i32>() as f32).sqrt()
}

/// At most `max` characters of `text`, positioned around the first matching token.
fn snippet(text: &str, tokens: &[&str], max: usize) -> String {
    let total = text.chars().count();
    if total <= max {
        return text.to_owned();
    }
    let lower: String = text.chars().flat_map(fold).collect();
    let find = |t: &str| lower.find(&t.chars().flat_map(fold).collect::<String>());
    // Exact spellings first; stems only when the match was a stemmed one.
    let at = tokens
        .iter()
        .filter_map(|t| find(t))
        .min()
        .or_else(|| tokens.iter().filter_map(|t| find(stem(t))).min())
        .map_or(0, |byte| {
            // Folding can change byte lengths, so count characters by their folded length.
            text.chars()
                .scan(0, |end, c| {
                    *end += fold(c).map(char::len_utf8).sum::<usize>();
                    Some(*end)
                })
                .take_while(|end| *end <= byte)
                .count()
        });
    let start = at.saturating_sub(max / 4).min(total - max);
    text.chars().skip(start).take(max).collect()
}

/// Lowercase without Latin diacritics, precomposed or combining, like the FTS tokenizer.
/// Final sigma joins the medial form because `str::to_lowercase` picks by context.
fn fold(c: char) -> impl Iterator<Item = char> {
    c.to_lowercase()
        .filter(|c| !matches!(c, '\u{300}'..='\u{36f}'))
        .map(|c| match c {
            'ς' => 'σ',
            'à'..='å' | 'ā' | 'ă' | 'ą' => 'a',
            'ç' | 'ć' | 'č' => 'c',
            'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
            'ì'..='ï' | 'ī' | 'į' | 'ı' => 'i',
            'ñ' | 'ń' | 'ň' => 'n',
            'ò'..='ö' | 'ø' | 'ō' | 'ő' => 'o',
            'ù'..='ü' | 'ū' | 'ů' | 'ű' | 'ų' => 'u',
            'ý' | 'ÿ' => 'y',
            'ś' | 'ş' | 'š' => 's',
            'ź' | 'ż' | 'ž' => 'z',
            c => c,
        })
}

/// A rough English stem, only for placing a snippet.
fn stem(word: &str) -> &str {
    ["ing", "ed", "es", "s"]
        .iter()
        .find_map(|suffix| word.strip_suffix(suffix).filter(|s| s.len() >= 3))
        .unwrap_or(word)
}
