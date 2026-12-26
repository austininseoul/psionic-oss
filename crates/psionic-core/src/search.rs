//! Unified Multi-Lane Hybrid Search Engine (pure Rust).
//!
//! 6 search lanes fused via stratified round-robin interleaving + Reciprocal Rank Fusion (`k=50`):
//!   - Lane 1: Sanitized FTS5 BM25 OR (`docs_fts`, hyphen/apostrophe fail-safe)
//!   - Lane 2: IDF rarest-term FTS5 AND (`fts_idf_and`, +0.08 precision bonus)
//!   - Lane 3: Trigram exact substring (`docs_trigram`, +0.07 bonus) for IDs, hexes, handles
//!   - Lane 4: 1-hop Entity Co-Occurrence Graph (`doc_entities` weighted by `1/ln(2+df)`)
//!   - Lane 5: Scoped int8 quantized dense cosine over `chunks`
//!   - Lane 6: Optional live federation to an external Argus 6-pillar server (`:8787`)

use chrono::{NaiveDate, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::ToSql;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::llm::{LlmCallOptions, call_llm_sync, parse_json_object};
use crate::store::{UnifiedMemoryStore, unpack_int8_cosine};

pub const RECALL_FOLDER_BOOST: f64 = 0.06;
pub const RECALL_RECENT_14D_BOOST: f64 = 0.05;
pub const STALE_EPISODIC_DAYS: f64 = 30.0;
pub const STALE_EPISODIC_MIN_NORM_SCORE: f64 = 0.76;
pub const MIN_DENSE_COSINE: f64 = 0.35;

static STOPWORDS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
        "did", "do", "does", "done", "for", "from", "get", "got", "had", "has", "have", "he",
        "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "just", "let", "me", "more", "most", "my", "no", "not", "now", "of", "on", "one", "only",
        "or", "other", "our", "out", "over", "said", "same", "she", "should", "so", "some",
        "still", "such", "tell", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "up", "us", "use", "used", "using",
        "very", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would", "you", "your", "about", "after", "all", "also", "any", "before",
        "between", "both", "during",
    ]
    .into_iter()
    .collect()
});

static PUNCT_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r#"[`'"()*:^~{}\[\]]+"#));
static FREE_HYPHEN_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\s+-\s+"));
static WORD_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[a-zA-Z0-9_]+"));
static CODE_OR_ID_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"([A-Z]{1,5}-\d{1,6}|@[a-zA-Z0-9_.-]+|#[0-9a-fA-F]{6}|[/\\._][a-zA-Z0-9_-]{2,}|[a-z][A-Z][a-z])",
    )
});
static NON_ALNUM_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[^a-z0-9]+"));

/// Fail-safe tokenizer preventing FTS5 parser errors on hyphens, backticks, or apostrophes.
pub fn sanitize_fts_terms(query: &str) -> Vec<String> {
    let clean = PUNCT_RE.replace_all(query, " ");
    let clean = FREE_HYPHEN_RE.replace_all(&clean, " ");
    let low = clean.to_lowercase();
    let raw_tokens: Vec<String> = WORD_RE
        .find_iter(&low)
        .map(|m| m.as_str().to_string())
        .collect();

    let mut id_like = Vec::new();
    let mut words = Vec::new();
    for t in &raw_tokens {
        if t.len() >= 2 && t.chars().any(|c| c.is_ascii_digit()) {
            id_like.push(t.clone());
        }
    }
    let id_set: HashSet<&str> = id_like.iter().map(|s| s.as_str()).collect();
    for t in &raw_tokens {
        if t.len() >= 2 && !STOPWORDS.contains(t.as_str()) && !id_set.contains(t.as_str()) {
            words.push(t.clone());
        }
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for t in id_like
        .into_iter()
        .take(12)
        .chain(words.into_iter().take(20))
    {
        if seen.insert(t.clone()) {
            out.push(t);
            if out.len() >= 24 {
                break;
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub doc_id: String,
    pub title: String,
    pub source_type: String,
    pub channel: String,
    pub profile_id: String,
    pub doc_date: Option<String>,
    pub snippet: String,
    pub score: f64,
    pub lanes: Vec<String>,
    pub federated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub query: String,
    pub hits: Vec<SearchHit>,
    pub lane_counts: HashMap<String, usize>,
    pub answer_order_reranked: bool,
    pub elapsed_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SearchOptions<'a> {
    pub extra_queries: &'a [String],
    pub query_vec: Option<&'a [f32]>,
    pub min_dense_cosine: Option<f64>,
    pub hub: Option<&'a str>,
    pub profile_ids: Option<&'a [String]>,
    pub source_types: Option<&'a [String]>,
    pub folder_hint: Option<&'a str>,
    pub date_from: Option<&'a str>,
    pub date_to: Option<&'a str>,
    pub reference_date: Option<&'a str>,
    pub top_k: usize,
    pub include_federated_argus: bool,
    pub answer_order_model: Option<&'a str>,
    pub deadline_ms: u64,
}

#[derive(Debug, Clone)]
struct RawHit {
    doc_id: String,
    title: String,
    source_type: String,
    channel: String,
    profile_id: String,
    doc_date: Option<String>,
    snip: String,
    federated: bool,
}

#[derive(Clone)]
pub struct HybridSearchEngine {
    pub store: UnifiedMemoryStore,
    pub argus_url: Option<String>,
}

impl HybridSearchEngine {
    pub fn new(store: UnifiedMemoryStore, argus_url: Option<String>) -> Self {
        Self {
            store,
            argus_url: argus_url.map(|u| u.trim_end_matches('/').to_string()),
        }
    }

    fn build_scope(
        hub: Option<&str>,
        profile_ids: Option<&[String]>,
        source_types: Option<&[String]>,
        date_from: Option<&str>,
        date_to: Option<&str>,
        alias: &str,
    ) -> (String, Vec<String>) {
        let mut clauses = vec!["1=1".to_string()];
        let mut params = Vec::new();
        if let Some(h) = hub {
            clauses.push(format!("({alias}.hub IS NULL OR {alias}.hub = ?)"));
            params.push(h.to_string());
        }
        if let Some(pids) = profile_ids
            && !pids.is_empty()
        {
            let qs = vec!["?"; pids.len()].join(",");
            clauses.push(format!("{alias}.profile_id IN ({qs})"));
            params.extend(pids.iter().cloned());
        }
        if let Some(sts) = source_types
            && !sts.is_empty()
        {
            let qs = vec!["?"; sts.len()].join(",");
            clauses.push(format!("{alias}.source_type IN ({qs})"));
            params.extend(sts.iter().cloned());
        }
        if let Some(df) = date_from
            && !df.is_empty()
        {
            clauses.push(format!(
                "({alias}.doc_date IS NULL OR {alias}.doc_date >= ?)"
            ));
            params.push(df.to_string());
        }
        if let Some(dt) = date_to
            && !dt.is_empty()
        {
            clauses.push(format!(
                "({alias}.doc_date IS NULL OR {alias}.doc_date <= ?)"
            ));
            params.push(dt.to_string());
        }
        (clauses.join(" AND "), params)
    }

    fn lane_fts_or(
        &self,
        terms: &[String],
        where_sql: &str,
        scope_params: &[String],
        limit: usize,
    ) -> rusqlite::Result<Vec<RawHit>> {
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let match_expr = terms
            .iter()
            .take(18)
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" OR ");
        let sql = format!(
            "SELECT d.doc_id, d.title, d.source_type, d.channel, d.profile_id, d.doc_date, \
             bm25(docs_fts, 4.0, 1.0) AS rank_score, \
             snippet(docs_fts, 1, '[', ']', ' ... ', 24) AS snip \
             FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid \
             WHERE docs_fts MATCH ? AND {where_sql} \
             ORDER BY rank_score ASC LIMIT ?"
        );
        let mut p: Vec<Box<dyn ToSql>> = Vec::with_capacity(scope_params.len() + 2);
        p.push(Box::new(match_expr));
        for sp in scope_params {
            p.push(Box::new(sp.clone()));
        }
        p.push(Box::new(limit as i64));
        let refs: Vec<&dyn ToSql> = p.iter().map(|b| b.as_ref()).collect();
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = c.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(refs), |r| {
            Ok(RawHit {
                doc_id: r.get(0)?,
                title: r.get(1)?,
                source_type: r.get(2)?,
                channel: r.get(3)?,
                profile_id: r.get(4)?,
                doc_date: r.get(5)?,
                snip: r.get::<_, Option<String>>(7)?.unwrap_or_default(),
                federated: false,
            })
        })?;
        rows.collect()
    }

    fn lane_fts_idf_and(
        &self,
        terms: &[String],
        where_sql: &str,
        scope_params: &[String],
        limit: usize,
    ) -> rusqlite::Result<Vec<RawHit>> {
        if terms.len() < 2 {
            return Ok(Vec::new());
        }
        let mut dfs: Vec<(i64, String)> = Vec::new();
        {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for t in terms.iter().take(16) {
                let q = format!("\"{t}\"");
                let cnt: i64 = c.query_row(
                    "SELECT COUNT(*) FROM docs_fts WHERE docs_fts MATCH ?1",
                    [&q],
                    |r| r.get(0),
                )?;
                if cnt > 0 {
                    dfs.push((cnt, t.clone()));
                }
            }
        }
        if dfs.len() < 2 {
            return Ok(Vec::new());
        }
        dfs.sort_by_key(|x| x.0);
        let ks = [dfs.len().min(4), dfs.len().min(3), 2];
        let sql = format!(
            "SELECT d.doc_id, d.title, d.source_type, d.channel, d.profile_id, d.doc_date, \
             bm25(docs_fts, 4.0, 1.0) AS rank_score, \
             snippet(docs_fts, 1, '[', ']', ' ... ', 24) AS snip \
             FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid \
             WHERE docs_fts MATCH ? AND {where_sql} \
             ORDER BY rank_score ASC LIMIT ?"
        );
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for k in ks {
            if k < 2 {
                continue;
            }
            let match_expr = dfs[..k]
                .iter()
                .map(|(_, t)| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(" AND ");
            let mut p: Vec<Box<dyn ToSql>> = Vec::with_capacity(scope_params.len() + 2);
            p.push(Box::new(match_expr));
            for sp in scope_params {
                p.push(Box::new(sp.clone()));
            }
            p.push(Box::new(limit as i64));
            let refs: Vec<&dyn ToSql> = p.iter().map(|b| b.as_ref()).collect();
            let mut stmt = c.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(refs), |r| {
                Ok(RawHit {
                    doc_id: r.get(0)?,
                    title: r.get(1)?,
                    source_type: r.get(2)?,
                    channel: r.get(3)?,
                    profile_id: r.get(4)?,
                    doc_date: r.get(5)?,
                    snip: r.get::<_, Option<String>>(7)?.unwrap_or_default(),
                    federated: false,
                })
            })?;
            let out: Vec<RawHit> = rows.collect::<rusqlite::Result<Vec<_>>>()?;
            if !out.is_empty() {
                return Ok(out);
            }
        }
        Ok(Vec::new())
    }

    fn lane_trigram(
        &self,
        query: &str,
        where_sql: &str,
        scope_params: &[String],
        limit: usize,
    ) -> rusqlite::Result<Vec<RawHit>> {
        if !self.store.enable_trigram {
            return Ok(Vec::new());
        }
        let code_tokens: Vec<String> = CODE_OR_ID_RE
            .find_iter(query)
            .map(|m| m.as_str().replace('"', "").trim().to_string())
            .filter(|s| s.len() >= 3)
            .take(4)
            .collect();
        if code_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT d.doc_id, d.title, d.source_type, d.channel, d.profile_id, d.doc_date, \
             snippet(docs_trigram, 1, '[', ']', ' ... ', 20) AS snip \
             FROM docs_trigram JOIN docs d ON d.id = docs_trigram.rowid \
             WHERE docs_trigram MATCH ? AND {where_sql} LIMIT ?"
        );
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for tok in code_tokens {
            let mut p: Vec<Box<dyn ToSql>> = Vec::with_capacity(scope_params.len() + 2);
            p.push(Box::new(format!("\"{tok}\"")));
            for sp in scope_params {
                p.push(Box::new(sp.clone()));
            }
            p.push(Box::new(limit as i64));
            let refs: Vec<&dyn ToSql> = p.iter().map(|b| b.as_ref()).collect();
            let mut stmt = c.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(refs), |r| {
                Ok(RawHit {
                    doc_id: r.get(0)?,
                    title: r.get(1)?,
                    source_type: r.get(2)?,
                    channel: r.get(3)?,
                    profile_id: r.get(4)?,
                    doc_date: r.get(5)?,
                    snip: r.get::<_, Option<String>>(6)?.unwrap_or_default(),
                    federated: false,
                })
            })?;
            for h in rows {
                let h = h?;
                if seen.insert(h.doc_id.clone()) {
                    out.push(h);
                }
            }
        }
        out.truncate(limit);
        Ok(out)
    }

    fn lane_graph(
        &self,
        seed_doc_ids: &[String],
        where_sql: &str,
        scope_params: &[String],
        limit: usize,
    ) -> rusqlite::Result<Vec<RawHit>> {
        if seed_doc_ids.is_empty() {
            return Ok(Vec::new());
        }
        let seeds: Vec<&String> = seed_doc_ids.iter().take(8).collect();
        let qs = vec!["?"; seeds.len()].join(",");
        let (weights, hit_rows) = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut eks = Vec::new();
            {
                let mut stmt = c.prepare(&format!(
                    "SELECT DISTINCT entity_key FROM doc_entities WHERE doc_id IN ({qs})"
                ))?;
                let p: Vec<&dyn ToSql> = seeds.iter().map(|s| *s as &dyn ToSql).collect();
                let rows =
                    stmt.query_map(rusqlite::params_from_iter(p), |r| r.get::<_, String>(0))?;
                for ek in rows {
                    let ek = ek?;
                    if !ek.starts_with("ch:") && !ek.starts_with("author:") {
                        eks.push(ek);
                        if eks.len() >= 25 {
                            break;
                        }
                    }
                }
            }
            if eks.is_empty() {
                return Ok(Vec::new());
            }
            let eqs = vec!["?"; eks.len()].join(",");
            let mut weights: HashMap<String, f64> = HashMap::new();
            {
                let mut stmt = c.prepare(&format!(
                    "SELECT entity_key, COUNT(DISTINCT doc_id) AS df FROM doc_entities WHERE entity_key IN ({eqs}) GROUP BY entity_key"
                ))?;
                let p: Vec<&dyn ToSql> = eks.iter().map(|s| s as &dyn ToSql).collect();
                let rows = stmt.query_map(rusqlite::params_from_iter(p), |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
                })?;
                for row in rows {
                    let (ek, df) = row?;
                    if df <= 2500 {
                        weights.insert(ek, 1.0 / (2.0 + df as f64).ln());
                    }
                }
            }
            if weights.is_empty() {
                return Ok(Vec::new());
            }
            let wkeys: Vec<String> = weights.keys().cloned().collect();
            let wqs = vec!["?"; wkeys.len()].join(",");
            let sql = format!(
                "SELECT de.doc_id, de.entity_key, d.title, d.source_type, d.channel, d.profile_id, d.doc_date \
                 FROM doc_entities de JOIN docs d ON d.doc_id = de.doc_id \
                 WHERE de.entity_key IN ({wqs}) AND {where_sql}"
            );
            let mut p: Vec<Box<dyn ToSql>> = Vec::with_capacity(wkeys.len() + scope_params.len());
            for k in &wkeys {
                p.push(Box::new(k.clone()));
            }
            for sp in scope_params {
                p.push(Box::new(sp.clone()));
            }
            let refs: Vec<&dyn ToSql> = p.iter().map(|b| b.as_ref()).collect();
            let mut stmt = c.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(refs), |r| {
                let title: String = r.get(2)?;
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    RawHit {
                        doc_id: r.get(0)?,
                        title: title.clone(),
                        source_type: r.get(3)?,
                        channel: r.get(4)?,
                        profile_id: r.get(5)?,
                        doc_date: r.get(6)?,
                        snip: title,
                        federated: false,
                    },
                ))
            })?;
            let collected = rows.collect::<rusqlite::Result<Vec<_>>>()?;
            (weights, collected)
        };
        let mut scores: HashMap<String, f64> = HashMap::new();
        let mut meta: HashMap<String, RawHit> = HashMap::new();
        for (did, ek, hit) in hit_rows {
            *scores.entry(did.clone()).or_insert(0.0) += weights.get(&ek).copied().unwrap_or(0.0);
            meta.entry(did).or_insert(hit);
        }
        let mut ranked: Vec<(String, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(ranked
            .into_iter()
            .take(limit)
            .filter_map(|(did, _)| meta.remove(&did))
            .collect())
    }

    fn lane_dense_int8(
        &self,
        query_vec: Option<&[f32]>,
        min_cosine: f64,
        where_sql: &str,
        scope_params: &[String],
        limit: usize,
    ) -> rusqlite::Result<Vec<RawHit>> {
        let Some(qv) = query_vec else {
            return Ok(Vec::new());
        };
        if qv.is_empty() {
            return Ok(Vec::new());
        }
        let qn: f64 = qv
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if qn <= 1e-12 {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT c.doc_id, c.title, c.source_type, c.profile_id, c.doc_date, c.snippet, c.vec_int8 \
             FROM chunks c JOIN docs d ON d.id = c.doc_rowid \
             WHERE c.vec_int8 IS NOT NULL AND {where_sql}"
        );
        let candidates: Vec<(Vec<u8>, RawHit)> = {
            let p: Vec<&dyn ToSql> = scope_params.iter().map(|s| s as &dyn ToSql).collect();
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = c.prepare(&sql)?;
            let rows = stmt.query_map(rusqlite::params_from_iter(p), |r| {
                let blob: Vec<u8> = r.get(6)?;
                Ok((
                    blob,
                    RawHit {
                        doc_id: r.get(0)?,
                        title: r.get(1)?,
                        source_type: r.get(2)?,
                        channel: String::new(),
                        profile_id: r.get(3)?,
                        doc_date: r.get(4)?,
                        snip: r.get(5)?,
                        federated: false,
                    },
                ))
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let mut best: HashMap<String, (f64, RawHit)> = HashMap::new();
        for (blob, hit) in candidates {
            let sim = unpack_int8_cosine(&blob, qv, Some(qn));
            if !sim.is_finite() || sim < min_cosine {
                continue;
            }
            let entry = best.get(&hit.doc_id);
            if entry.map(|(s, _)| sim > *s).unwrap_or(true) {
                best.insert(hit.doc_id.clone(), (sim, hit));
            }
        }
        let mut ranked: Vec<(f64, RawHit)> = best.into_values().collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(ranked.into_iter().take(limit).map(|(_, h)| h).collect())
    }

    fn lane_argus_federated(&self, query: &str, opts: &SearchOptions<'_>) -> Vec<RawHit> {
        let Some(base) = self.argus_url.as_deref() else {
            return Vec::new();
        };
        let mut body = json!({
            "queries": [query],
            "top_k": opts.top_k.max(15),
        });
        if let Some(sts) = opts.source_types
            && !sts.is_empty()
        {
            body["source_types"] = json!(sts);
        }
        if let Some(df) = opts.date_from {
            body["date_from"] = json!(df);
        }
        if let Some(dt) = opts.date_to {
            body["date_to"] = json!(dt);
        }
        let url = format!("{base}/hybrid_search");
        let fetch = async {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(4))
                .build()
                .ok()?;
            let resp = client.post(&url).json(&body).send().await.ok()?;
            let data: Value = resp.json().await.ok()?;
            let arr = data
                .get("hits")
                .or_else(|| data.get("results"))
                .and_then(|v| v.as_array())?;
            let mut out = Vec::new();
            for h in arr {
                let did = h
                    .get("doc_id")
                    .or_else(|| h.get("id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if did.is_empty() {
                    continue;
                }
                let snip = h
                    .get("snippet")
                    .or_else(|| h.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .chars()
                    .take(300)
                    .collect();
                out.push(RawHit {
                    doc_id: did,
                    title: h
                        .get("title")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    source_type: h
                        .get("source_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("argus")
                        .to_string(),
                    channel: String::new(),
                    profile_id: "argus".to_string(),
                    doc_date: h
                        .get("doc_date")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    snip,
                    federated: true,
                });
            }
            Some(out)
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            tokio::task::block_in_place(|| handle.block_on(fetch)).unwrap_or_default()
        } else if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            rt.block_on(fetch).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    pub fn search(&self, query: &str, opts: SearchOptions<'_>) -> SearchResult {
        let t0 = Instant::now();
        match self.try_search(query, opts) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("[psionic] hybrid search failed: {err}");
                SearchResult {
                    query: query.to_string(),
                    hits: Vec::new(),
                    lane_counts: HashMap::new(),
                    answer_order_reranked: false,
                    elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    error: Some(err.to_string()),
                }
            }
        }
    }

    pub fn try_search(
        &self,
        query: &str,
        opts: SearchOptions<'_>,
    ) -> rusqlite::Result<SearchResult> {
        let t0 = Instant::now();
        let top_k = if opts.top_k == 0 { 12 } else { opts.top_k };
        let deadline_ms = if opts.deadline_ms == 0 {
            5000
        } else {
            opts.deadline_ms
        };
        let (where_sql, scope_params) = Self::build_scope(
            opts.hub,
            opts.profile_ids,
            opts.source_types,
            opts.date_from,
            opts.date_to,
            "d",
        );

        let mut all_queries = vec![query.to_string()];
        all_queries.extend(opts.extra_queries.iter().cloned());

        let mut lane_order: Vec<String> = Vec::new();
        let mut lanes: HashMap<String, Vec<RawHit>> = HashMap::new();

        for (qi, q) in all_queries.iter().take(4).enumerate() {
            let terms = sanitize_fts_terms(q);
            let k_or = format!("fts_or_{qi}");
            let h_or = self.lane_fts_or(&terms, &where_sql, &scope_params, (top_k * 3).max(30))?;
            lane_order.push(k_or.clone());
            lanes.insert(k_or, h_or);

            let k_and = format!("fts_idf_and_{qi}");
            let h_and = self.lane_fts_idf_and(&terms, &where_sql, &scope_params, 25)?;
            lane_order.push(k_and.clone());
            lanes.insert(k_and, h_and);

            let tri = self.lane_trigram(q, &where_sql, &scope_params, 20)?;
            if !tri.is_empty() {
                let k_tri = format!("trigram_{qi}");
                lane_order.push(k_tri.clone());
                lanes.insert(k_tri, tri);
            }
        }

        let mut seed_ids: Vec<String> = Vec::new();
        if let Some(v) = lanes.get("fts_idf_and_0") {
            seed_ids.extend(v.iter().take(4).map(|h| h.doc_id.clone()));
        }
        if let Some(v) = lanes.get("fts_or_0") {
            seed_ids.extend(v.iter().take(4).map(|h| h.doc_id.clone()));
        }
        let graph_hits = self.lane_graph(&seed_ids, &where_sql, &scope_params, 25)?;
        if !graph_hits.is_empty() {
            lane_order.push("graph".to_string());
            lanes.insert("graph".to_string(), graph_hits);
        }

        let min_cos = opts.min_dense_cosine.unwrap_or(MIN_DENSE_COSINE);
        let dense_hits =
            self.lane_dense_int8(opts.query_vec, min_cos, &where_sql, &scope_params, 30)?;
        if !dense_hits.is_empty() {
            lane_order.push("dense_int8".to_string());
            lanes.insert("dense_int8".to_string(), dense_hits);
        }

        if opts.include_federated_argus && self.argus_url.is_some() {
            let fed = self.lane_argus_federated(query, &opts);
            if !fed.is_empty() {
                lane_order.push("argus_federated".to_string());
                lanes.insert("argus_federated".to_string(), fed);
            }
        }

        // Stratified round-robin interleaving (per_lane_quota=16, max_pool=120)
        let mut seen_pool = HashSet::new();
        let mut pool_ids: Vec<String> = Vec::new();
        let non_empty: Vec<&Vec<RawHit>> = lane_order
            .iter()
            .filter_map(|k| lanes.get(k))
            .filter(|v| !v.is_empty())
            .collect();
        let max_len = non_empty.iter().map(|v| v.len().min(16)).max().unwrap_or(0);
        'outer: for idx in 0..max_len {
            for lst in &non_empty {
                if idx < lst.len().min(16) {
                    let did = &lst[idx].doc_id;
                    if seen_pool.insert(did.clone()) {
                        pool_ids.push(did.clone());
                        if pool_ids.len() >= 120 {
                            break 'outer;
                        }
                    }
                }
            }
        }

        let mut rrf_scores: HashMap<String, f64> =
            pool_ids.iter().map(|d| (d.clone(), 0.0)).collect();
        let mut meta_by_id: HashMap<String, RawHit> = HashMap::new();
        let mut lane_hits_by_id: HashMap<String, Vec<String>> = HashMap::new();

        let weight_for = |lname: &str| -> f64 {
            if lname.starts_with("fts_idf_and") {
                1.35
            } else if lname.starts_with("trigram") {
                1.30
            } else if lname.starts_with("dense_int8") || lname.starts_with("argus_federated") {
                1.25
            } else if lname.starts_with("graph") {
                0.95
            } else {
                1.0
            }
        };

        for lname in &lane_order {
            if let Some(hits) = lanes.get(lname) {
                let w = weight_for(lname);
                for (rank, h) in hits.iter().enumerate() {
                    if let Some(sc) = rrf_scores.get_mut(&h.doc_id) {
                        *sc += w / (50.0 + (rank as f64) + 1.0);
                        lane_hits_by_id
                            .entry(h.doc_id.clone())
                            .or_default()
                            .push(lname.clone());
                        let replace = match meta_by_id.get(&h.doc_id) {
                            None => true,
                            Some(prev) => prev.snip.is_empty() && !h.snip.is_empty(),
                        };
                        if replace {
                            meta_by_id.insert(h.doc_id.clone(), h.clone());
                        }
                    }
                }
            }
        }

        let max_rrf = rrf_scores.values().copied().fold(0.0_f64, f64::max);
        let max_rrf = if max_rrf > 0.0 { max_rrf } else { 1.0 };

        let ref_date = opts
            .reference_date
            .and_then(|s| s.get(..10))
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
            .unwrap_or_else(|| Utc::now().date_naive());

        let folder_words: Vec<String> = opts
            .folder_hint
            .map(|fh| {
                NON_ALNUM_RE
                    .split(&fh.to_lowercase())
                    .filter(|w| w.len() >= 3)
                    .map(|w| w.to_string())
                    .collect()
            })
            .unwrap_or_default();

        let mut scored: Vec<SearchHit> = Vec::new();
        for did in pool_ids {
            let Some(m) = meta_by_id.get(&did) else {
                continue;
            };
            let raw_sc = rrf_scores.get(&did).copied().unwrap_or(0.0);
            let mut norm_sc = raw_sc / max_rrf;
            let lanes_hit = lane_hits_by_id.get(&did).cloned().unwrap_or_default();

            if lanes_hit.iter().any(|x| x.starts_with("fts_idf_and")) {
                norm_sc += 0.08;
            }
            if lanes_hit.iter().any(|x| x.starts_with("trigram")) {
                norm_sc += 0.07;
            }

            let hay =
                format!("{} {} {} {}", m.channel, m.profile_id, m.title, m.snip).to_lowercase();
            let folder_match =
                !folder_words.is_empty() && folder_words.iter().any(|w| hay.contains(w));

            let age_days: Option<f64> = m
                .doc_date
                .as_deref()
                .and_then(|s| s.get(..10))
                .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
                .map(|d| (ref_date - d).num_days().max(0) as f64);

            // Stale episodic noise gate (>30d episodic requires strong match unless folder-aligned)
            if m.source_type == "episodic"
                && let Some(age) = age_days
                && age > STALE_EPISODIC_DAYS
                && !folder_match
                && norm_sc < STALE_EPISODIC_MIN_NORM_SCORE
            {
                continue;
            }

            if folder_match {
                norm_sc += RECALL_FOLDER_BOOST;
            }
            if m.source_type == "episodic"
                && let Some(age) = age_days
                && age <= 14.0
            {
                norm_sc += RECALL_RECENT_14D_BOOST;
            }

            let mut unique_lanes: Vec<String> = lanes_hit
                .into_iter()
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            unique_lanes.sort();
            scored.push(SearchHit {
                doc_id: did,
                title: m.title.clone(),
                source_type: m.source_type.clone(),
                channel: m.channel.clone(),
                profile_id: m.profile_id.clone(),
                doc_date: m.doc_date.clone(),
                snippet: m.snip.clone(),
                score: (norm_sc * 10_000.0).round() / 10_000.0,
                lanes: unique_lanes,
                federated: m.federated,
            });
        }

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut final_hits: Vec<SearchHit> = scored.into_iter().take(top_k).collect();

        // Optional deadline-budgeted answer-order judge (skip if <1200ms left)
        let mut reranked = false;
        let remaining_ms = deadline_ms as f64 - (t0.elapsed().as_secs_f64() * 1000.0);
        if let Some(model) = opts.answer_order_model
            && !model.is_empty()
            && final_hits.len() >= 2
            && remaining_ms >= 1200.0
        {
            let excerpts = final_hits
                .iter()
                .take(8)
                .enumerate()
                .map(|(i, h)| {
                    let sn: String = h.snippet.chars().take(400).collect();
                    format!(
                        "[{i}] ({} | {}) {}: {}",
                        h.doc_date.as_deref().unwrap_or("?"),
                        h.source_type,
                        h.title,
                        sn
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            let prompt = format!(
                "Question: {query}\n\nCandidate excerpts:\n{excerpts}\n\n\
                     Return ONLY JSON {{\"order\": [indices ranked most likely to directly answer the question first]}}."
            );
            let reply = call_llm_sync(
                &prompt,
                LlmCallOptions {
                    model,
                    json_mode: true,
                    timeout_s: ((remaining_ms / 1000.0) as u64).max(2),
                    retries: 0,
                    ..Default::default()
                },
                None,
            );
            if reply.error.is_none()
                && let Some(arr) = parse_json_object(&reply.text)
                    .get("order")
                    .and_then(|v| v.as_array())
            {
                let mut valid: Vec<usize> = Vec::new();
                for v in arr {
                    if let Some(i) = v.as_u64().map(|x| x as usize)
                        && i < final_hits.len()
                        && !valid.contains(&i)
                    {
                        valid.push(i);
                    }
                }
                if !valid.is_empty() {
                    let mut reordered = Vec::with_capacity(final_hits.len());
                    for &i in &valid {
                        reordered.push(final_hits[i].clone());
                    }
                    for (i, h) in final_hits.iter().enumerate() {
                        if !valid.contains(&i) {
                            reordered.push(h.clone());
                        }
                    }
                    final_hits = reordered;
                    reranked = true;
                }
            }
        }

        let lane_counts: HashMap<String, usize> = lanes
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k, v.len()))
            .collect();

        Ok(SearchResult {
            query: query.to_string(),
            hits: final_hits,
            lane_counts,
            answer_order_reranked: reranked,
            elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
            error: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{DocInput, pack_int8_vec};

    #[test]
    fn dense_lane_enforces_minimum_cosine_floor() -> anyhow::Result<()> {
        let td = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let search = HybridSearchEngine::new(store.clone(), None);

        for (id, text, vec) in [
            (
                "doc-match",
                "unrelated lexical alpha",
                [1.0_f32, 0.0, 0.0, 0.0],
            ),
            (
                "doc-weak",
                "unrelated lexical beta",
                [0.2_f32, 0.9798, 0.0, 0.0],
            ),
            (
                "doc-ortho",
                "unrelated lexical gamma",
                [0.0_f32, 1.0, 0.0, 0.0],
            ),
            (
                "doc-opp",
                "unrelated lexical delta",
                [-1.0_f32, 0.0, 0.0, 0.0],
            ),
        ] {
            let _ = store.add_doc(
                &DocInput {
                    doc_id: id.to_string(),
                    content: text.to_string(),
                    title: id.to_string(),
                    profile_id: "global".to_string(),
                    hub: None,
                    source_type: "note".to_string(),
                    channel: "test".to_string(),
                    doc_date: Some("2026-12-20".to_string()),
                    author: "user".to_string(),
                    meta: json!({}),
                    blob_ref: None,
                },
                true,
                None,
            )?;
            let (blob, _) = pack_int8_vec(&vec);
            let c = store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute(
                "UPDATE chunks SET vec_int8 = ?1 WHERE doc_id = ?2",
                rusqlite::params![blob, id],
            )?;
        }

        let res = search.search(
            "zzzzzznomatch",
            SearchOptions {
                query_vec: Some(&[1.0_f32, 0.0, 0.0, 0.0]),
                top_k: 10,
                ..Default::default()
            },
        );
        let ids: Vec<&str> = res.hits.iter().map(|h| h.doc_id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["doc-match"],
            "expected only above-floor dense match, got: {ids:?}"
        );

        let relaxed = search.try_search(
            "zzzzzznomatch",
            SearchOptions {
                query_vec: Some(&[1.0_f32, 0.0, 0.0, 0.0]),
                min_dense_cosine: Some(0.15),
                top_k: 10,
                ..Default::default()
            },
        )?;
        let relaxed_ids: Vec<&str> = relaxed.hits.iter().map(|h| h.doc_id.as_str()).collect();
        assert_eq!(relaxed_ids, vec!["doc-match", "doc-weak"]);
        Ok(())
    }

    #[test]
    fn try_search_surfaces_sql_errors_instead_of_empty_hits() -> anyhow::Result<()> {
        let td = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let search = HybridSearchEngine::new(store.clone(), None);
        {
            let c = store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute_batch("DROP TABLE docs_fts;")?;
        }
        assert!(
            search
                .try_search("alpha", SearchOptions::default())
                .is_err()
        );
        let fallback = search.search("alpha", SearchOptions::default());
        assert!(fallback.hits.is_empty());
        assert!(fallback.error.is_some());
        Ok(())
    }
}
