//! Single-vault local memory engine backed by `psionic-core`'s SQLite WAL store
//! and 5-lane hybrid retrieval engine.

use anyhow::{Context, Result};
use chrono::NaiveDate;
use psionic_core::search::{HybridSearchEngine, SearchOptions};
use psionic_core::store::{DocInput, UnifiedMemoryStore, utc_now_iso, utc_today_ymd};
use psionic_core::strategies::{self, RetrievalStrategy, StrategyInput};
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const MAX_CONTENT_BYTES: usize = 512 * 1024;
pub const MAX_REF_LEN: usize = 256;
pub const DEFAULT_CORPUS: &str = "memory";
pub const DEFAULT_STRATEGY_SCOPE: &str = "vault";

#[derive(Clone)]
pub struct LocalVault {
    pub store: UnifiedMemoryStore,
    pub search: HybridSearchEngine,
    pub root: PathBuf,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RetainInput {
    pub content: String,
    #[serde(rename = "ref", alias = "ref_id", default)]
    pub ref_id: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub date: Option<String>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetainOutput {
    pub id: String,
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub created: bool,
    pub corpus: String,
    pub tags: Vec<String>,
    pub date: String,
    pub chunks: u64,
    pub updated_at: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct RecallInput {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub title: String,
    pub content: String,
    pub corpus: String,
    pub tags: Vec<String>,
    pub date: String,
    pub metadata: Value,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub title: String,
    pub content: String,
    pub snippet: String,
    pub corpus: String,
    pub tags: Vec<String>,
    pub date: String,
    pub score: f64,
    pub lanes: Vec<String>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallOutput {
    pub query: String,
    pub hits: Vec<RecallHit>,
    pub prompt_block: String,
    pub total_hits: usize,
    pub elapsed_ms: f64,
    pub lane_counts: HashMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct SearchInput {
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOutput {
    pub memories: Vec<MemoryRecord>,
    pub total: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ReflectInput {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub corpus: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineEntry {
    pub id: String,
    #[serde(rename = "ref")]
    pub ref_id: String,
    pub date: String,
    pub corpus: String,
    pub tags: Vec<String>,
    pub content: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateNote {
    pub earlier_ref: String,
    pub later_ref: String,
    pub shared_terms: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectOutput {
    pub query: String,
    pub timeline: Vec<TimelineEntry>,
    pub potential_updates: Vec<UpdateNote>,
    pub prompt_block: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgetOutput {
    pub deleted: bool,
    pub id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageSummary {
    pub engine: String,
    pub version: String,
    pub vault_name: String,
    pub db_bytes: u64,
    pub memories: i64,
    pub chunks: i64,
    pub strategies: i64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SaveStrategyRequest {
    pub name: String,
    pub when_to_use: String,
    pub recipe: String,
    #[serde(default)]
    pub scope: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultErrorKind {
    InvalidInput,
    Internal,
}

#[derive(Debug)]
pub struct VaultError {
    pub kind: VaultErrorKind,
    pub message: String,
}

impl VaultError {
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self { kind: VaultErrorKind::InvalidInput, message: msg.into() }
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self { kind: VaultErrorKind::Internal, message: msg.into() }
    }
}

impl std::fmt::Display for VaultError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for VaultError {}

pub fn is_invalid_input(err: &anyhow::Error) -> bool {
    err.downcast_ref::<VaultError>()
        .is_some_and(|e| e.kind == VaultErrorKind::InvalidInput)
}

fn validate_ymd(raw: &str, field: &str) -> Result<String> {
    let trimmed = raw.trim();
    let parsed = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d")
        .map_err(|_| anyhow::Error::new(VaultError::invalid(format!("{field} must be a valid ISO date (YYYY-MM-DD)"))))?;
    if parsed.format("%Y-%m-%d").to_string() != trimmed {
        return Err(anyhow::Error::new(VaultError::invalid(format!(
            "{field} must use zero-padded YYYY-MM-DD format"
        ))));
    }
    Ok(trimmed.to_string())
}

impl LocalVault {
    pub fn open(vault_dir: impl AsRef<Path>) -> Result<Self> {
        let root = vault_dir.as_ref().to_path_buf();
        let store = UnifiedMemoryStore::open(&root, true)
            .with_context(|| format!("failed to open Psionic vault at {}", root.display()))?;
        let search = HybridSearchEngine::new(store.clone(), None);
        Ok(Self {
            store,
            search,
            root,
        })
    }

    pub fn retain(&self, input: RetainInput) -> Result<RetainOutput> {
        let content = input.content.trim().to_string();
        if content.is_empty() {
            return Err(anyhow::Error::new(VaultError::invalid("content is required and cannot be empty")));
        }
        if content.len() > MAX_CONTENT_BYTES {
            return Err(anyhow::Error::new(VaultError::invalid(format!("content exceeds maximum size of {} bytes", MAX_CONTENT_BYTES))));
        }

        let ref_id = match input.ref_id.as_deref().map(str::trim) {
            Some(r) if !r.is_empty() => {
                if r.len() > MAX_REF_LEN || r.contains('\0') {
                    return Err(anyhow::Error::new(VaultError::invalid(format!("ref must be 1..={MAX_REF_LEN} characters without NUL bytes"))));
                }
                r.to_string()
            }
            _ => format!("mem_{}", Uuid::new_v4().simple()),
        };

        let corpus = input
            .corpus
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_CORPUS)
            .to_string();

        let tags = normalize_tags(&input.tags);
        let date = match input.date.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => validate_ymd(d, "date")?,
            None => utc_today_ymd(),
        };
        let updated_at = utc_now_iso();
        let title = input
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| derive_title(&content));

        let existed = self.store.get_doc(&ref_id).is_some();
        let user_meta = input.metadata.unwrap_or_else(|| Value::Object(Map::new()));
        let meta = json!({
            "tags": tags,
            "user": user_meta,
            "updated_at": updated_at,
        });

        let doc = DocInput {
            doc_id: ref_id.clone(),
            content,
            title,
            profile_id: "default".to_string(),
            hub: None,
            source_type: corpus.clone(),
            channel: tags.join(","),
            doc_date: Some(date.clone()),
            author: String::new(),
            meta,
            blob_ref: None,
        };

        let res = self.store.add_doc(&doc, true, None)?;
        let chunks = res.get("chunks").and_then(Value::as_u64).unwrap_or(0);

        Ok(RetainOutput {
            id: ref_id.clone(),
            ref_id,
            created: !existed,
            corpus,
            tags,
            date,
            chunks,
            updated_at,
        })
    }

    pub fn recall(&self, input: RecallInput) -> Result<RecallOutput> {
        let query = input.query.trim().to_string();
        if query.is_empty() {
            return Err(anyhow::Error::new(VaultError::invalid("query is required and cannot be empty")));
        }
        let limit = input.limit.unwrap_or(8).clamp(1, 50);
        let max_tokens = input.max_tokens.unwrap_or(1600).clamp(64, 32_000);
        let corpus_filter = input
            .corpus
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|c| vec![c.to_string()]);
        let tag_filter = input
            .tag
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let after = match input.after.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(validate_ymd(d, "after")?),
            None => None,
        };
        let before = match input.before.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(validate_ymd(d, "before")?),
            None => None,
        };

        let top_k = if tag_filter.is_some() {
            (limit * 10).clamp(120, 500)
        } else {
            (limit * 4).min(120)
        };
        let opts = SearchOptions {
            source_types: corpus_filter.as_deref(),
            date_from: after.as_deref(),
            date_to: before.as_deref(),
            top_k,
            ..SearchOptions::default()
        };

        let sr = self.search.try_search(&query, opts)?;
        let mut hits = Vec::new();
        for hit in sr.hits {
            let Some(record) = self.get_record(&hit.doc_id)? else {
                continue;
            };
            if let Some(ref want_tag) = tag_filter
                && !record.tags.iter().any(|t| t.eq_ignore_ascii_case(want_tag))
            {
                continue;
            }
            hits.push(RecallHit {
                id: record.id,
                ref_id: record.ref_id,
                title: record.title,
                content: record.content,
                snippet: hit.snippet,
                corpus: record.corpus,
                tags: record.tags,
                date: record.date,
                score: hit.score,
                lanes: hit.lanes,
                metadata: record.metadata,
            });
            if hits.len() >= limit {
                break;
            }
        }

        let prompt_block = pack_prompt_block(&hits, max_tokens);
        let total_hits = hits.len();

        Ok(RecallOutput {
            query,
            hits,
            prompt_block,
            total_hits,
            elapsed_ms: sr.elapsed_ms,
            lane_counts: sr.lane_counts,
        })
    }

    pub fn search(&self, input: SearchInput) -> Result<SearchOutput> {
        let limit = input.limit.unwrap_or(20).clamp(1, 200);
        let offset = input.offset.unwrap_or(0);
        let after = match input.after.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(validate_ymd(d, "after")?),
            None => None,
        };
        let before = match input.before.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(validate_ymd(d, "before")?),
            None => None,
        };

        if let Some(q) = input.query.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let corpus_filter = input
                .corpus
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|c| vec![c.to_string()]);
            let tag_filter = input
                .tag
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_lowercase);
            let opts = SearchOptions {
                source_types: corpus_filter.as_deref(),
                date_from: after.as_deref(),
                date_to: before.as_deref(),
                top_k: if tag_filter.is_some() { offset.saturating_add(limit).saturating_mul(5).clamp(120, 500) } else { offset.saturating_add(limit).clamp(50, 500) },
                ..SearchOptions::default()
            };
            let sr = self.search.try_search(q, opts)?;
            let mut matched = Vec::new();
            for hit in sr.hits {
                let Some(record) = self.get_record(&hit.doc_id)? else {
                    continue;
                };
                if let Some(ref want_tag) = tag_filter
                    && !record.tags.iter().any(|t| t.eq_ignore_ascii_case(want_tag))
                {
                    continue;
                }
                matched.push(record);
            }
            let total = matched.len();
            let memories = matched.into_iter().skip(offset).take(limit).collect();
            return Ok(SearchOutput { memories, total });
        }

        let corpus = input
            .corpus
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let tag_filter = input
            .tag
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let where_sql = "WHERE (?1 IS NULL OR d.source_type = ?1)
               AND (?2 IS NULL OR d.doc_date >= ?2)
               AND (?3 IS NULL OR d.doc_date <= ?3)
               AND (?4 IS NULL OR EXISTS (
                   SELECT 1 FROM json_each(COALESCE(json_extract(d.metadata_json, '$.tags'), '[]')) je
                   WHERE lower(CAST(je.value AS TEXT)) = ?4
               ))";

        let total_i64: i64 = conn.query_row(
            &format!("SELECT COUNT(*) FROM docs d {where_sql}"),
            params![corpus, after, before, tag_filter],
            |r| r.get(0),
        )?;
        let total = usize::try_from(total_i64).unwrap_or(0);

        let mut stmt = conn.prepare(&format!(
            "SELECT d.doc_id, d.title, d.content, d.source_type, COALESCE(d.doc_date, ''), d.metadata_json
             FROM docs d
             {where_sql}
             ORDER BY d.created_at DESC, d.id DESC
             LIMIT ?5 OFFSET ?6"
        ))?;
        let rows = stmt.query_map(
            params![
                corpus,
                after,
                before,
                tag_filter,
                i64::try_from(limit).unwrap_or(200),
                i64::try_from(offset).unwrap_or(0),
            ],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            },
        )?;

        let mut memories = Vec::new();
        for row in rows {
            let (doc_id, title, content, source_type, date, meta_json) = row?;
            memories.push(build_record(doc_id, title, content, source_type, date, &meta_json));
        }

        Ok(SearchOutput { memories, total })
    }

    pub fn reflect(&self, input: ReflectInput) -> Result<ReflectOutput> {
        let query = input.query.trim().to_string();
        if query.is_empty() {
            return Err(anyhow::Error::new(VaultError::invalid("query is required and cannot be empty")));
        }
        let limit = input.limit.unwrap_or(12).clamp(1, 50);
        let max_tokens = input.max_tokens.unwrap_or(2000).clamp(128, 32_000);

        let recalled = self.recall(RecallInput {
            query: query.clone(),
            limit: Some(limit),
            max_tokens: Some(max_tokens),
            corpus: input.corpus,
            tag: input.tag,
            after: None,
            before: None,
        })?;

        let mut timeline: Vec<TimelineEntry> = recalled
            .hits
            .into_iter()
            .map(|h| TimelineEntry {
                id: h.id,
                ref_id: h.ref_id,
                date: h.date,
                corpus: h.corpus,
                tags: h.tags,
                content: h.content,
                score: h.score,
            })
            .collect();
        timeline.sort_by(|a, b| a.date.cmp(&b.date).then_with(|| a.ref_id.cmp(&b.ref_id)));

        let potential_updates = detect_potential_updates(&timeline);
        let prompt_block = pack_timeline_block(&query, &timeline, &potential_updates, max_tokens);

        Ok(ReflectOutput {
            query,
            timeline,
            potential_updates,
            prompt_block,
        })
    }

    pub fn forget(&self, ref_or_id: &str) -> Result<ForgetOutput> {
        let key = ref_or_id.trim();
        if key.is_empty() {
            return Err(anyhow::Error::new(VaultError::invalid("ref or id is required")));
        }
        let deleted = self.store.delete_doc(key)?;
        Ok(ForgetOutput {
            deleted,
            id: key.to_string(),
        })
    }

    pub fn strategy_save(&self, req: SaveStrategyRequest) -> Result<RetrievalStrategy> {
        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let scope = req
            .scope
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_STRATEGY_SCOPE)
            .to_string();
        let saved = strategies::save(
            &conn,
            &StrategyInput {
                scope,
                profile_id: None,
                name: req.name,
                when_to_use: req.when_to_use,
                recipe: req.recipe,
                verified_session: None,
            },
        )?;
        Ok(saved)
    }

    pub fn strategy_list(&self, limit: usize) -> Result<Vec<RetrievalStrategy>> {
        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rows = strategies::list(&conn, None, None, limit.clamp(1, 200))?;
        Ok(rows)
    }

    pub fn strategy_hit(&self, id: &str) -> Result<bool> {
        let key = id.trim();
        if key.is_empty() {
            return Err(anyhow::Error::new(VaultError::invalid("strategy id is required")));
        }
        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = strategies::record_hit(&conn, key)?;
        Ok(updated)
    }

    pub fn usage(&self) -> Result<UsageSummary> {
        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let memories: i64 = conn.query_row("SELECT COUNT(*) FROM docs", [], |r| r.get(0))?;
        let chunks: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
        let strategies_count: i64 =
            conn.query_row("SELECT COUNT(*) FROM retrieval_strategies", [], |r| r.get(0))?;
        drop(conn);

        let db_bytes = std::fs::metadata(&self.store.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let vault_name = self
            .root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("psionic")
            .to_string();

        Ok(UsageSummary {
            engine: "psionic-open".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            vault_name,
            db_bytes,
            memories,
            chunks,
            strategies: strategies_count,
        })
    }

    fn get_record(&self, doc_id: &str) -> Result<Option<MemoryRecord>> {
        let conn = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let row = conn
            .query_row(
                "SELECT doc_id, title, content, source_type, COALESCE(doc_date, ''), metadata_json
                 FROM docs WHERE doc_id = ?1",
                params![doc_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.map(|(id, title, content, corpus, date, meta_json)| {
            build_record(id, title, content, corpus, date, &meta_json)
        }))
    }
}

fn build_record(
    id: String,
    title: String,
    content: String,
    corpus: String,
    date: String,
    meta_json: &str,
) -> MemoryRecord {
    let parsed: Value = serde_json::from_str(meta_json).unwrap_or(Value::Null);
    let tags = parsed
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let metadata = parsed
        .get("user")
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let updated_at = parsed
        .get("updated_at")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    MemoryRecord {
        ref_id: id.clone(),
        id,
        title,
        content,
        corpus,
        tags,
        date,
        metadata,
        updated_at,
    }
}

fn normalize_tags(raw: &[String]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tag in raw {
        let clean = tag.trim();
        if clean.is_empty() || clean.len() > 64 {
            continue;
        }
        let lower = clean.to_lowercase();
        if seen.insert(lower) {
            out.push(clean.to_string());
        }
        if out.len() >= 32 {
            break;
        }
    }
    out
}

fn derive_title(content: &str) -> String {
    let line = content
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("memory")
        .trim();
    let mut out = String::new();
    for ch in line.chars().take(96) {
        out.push(ch);
    }
    out
}

fn pack_prompt_block(hits: &[RecallHit], max_tokens: usize) -> String {
    let char_budget = max_tokens.saturating_mul(4);
    let mut lines = Vec::new();
    let mut used = 0usize;
    for (idx, hit) in hits.iter().enumerate() {
        let tag_str = if hit.tags.is_empty() {
            String::new()
        } else {
            format!(" [tags: {}]", hit.tags.join(", "))
        };
        let entry = format!(
            "- [{}] ({} | {}){} {}",
            hit.ref_id, hit.date, hit.corpus, tag_str, hit.content
        );
        if idx > 0 && used.saturating_add(entry.len()) > char_budget {
            continue;
        }
        used = used.saturating_add(entry.len() + 1);
        lines.push(entry);
    }
    lines.join("\n")
}

fn significant_tokens(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "about", "after", "again", "before", "being", "could", "every", "first", "found", "from",
        "have", "into", "just", "more", "most", "only", "other", "over", "same", "should", "since",
        "some", "such", "than", "that", "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "under", "until", "very", "what", "when", "where", "which", "while",
        "with", "would",
    ];
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(str::to_lowercase)
        .filter(|w| w.len() >= 4 && !STOP.contains(&w.as_str()))
        .collect()
}

fn detect_potential_updates(timeline: &[TimelineEntry]) -> Vec<UpdateNote> {
    let token_sets: Vec<HashSet<String>> = timeline
        .iter()
        .map(|e| significant_tokens(&e.content))
        .collect();
    let mut notes = Vec::new();
    for i in 0..timeline.len() {
        for j in (i + 1)..timeline.len() {
            let a = &timeline[i];
            let b = &timeline[j];
            if a.content == b.content {
                continue;
            }
            let shared_tags: Vec<String> = a
                .tags
                .iter()
                .filter(|t| b.tags.iter().any(|bt| bt.eq_ignore_ascii_case(t)))
                .cloned()
                .collect();
            let mut shared_words: Vec<String> = token_sets[i]
                .intersection(&token_sets[j])
                .cloned()
                .collect();
            shared_words.sort();
            if shared_words.len() >= 2 || (!shared_tags.is_empty() && !shared_words.is_empty()) {
                let mut shared: BTreeMap<String, ()> = BTreeMap::new();
                for s in shared_tags.into_iter().chain(shared_words.into_iter().take(5)) {
                    shared.insert(s, ());
                }
                notes.push(UpdateNote {
                    earlier_ref: a.ref_id.clone(),
                    later_ref: b.ref_id.clone(),
                    shared_terms: shared.into_keys().collect(),
                    note: format!(
                        "{} ({}) may supersede or update {} ({})",
                        b.ref_id, b.date, a.ref_id, a.date
                    ),
                });
            }
            if notes.len() >= 10 {
                return notes;
            }
        }
    }
    notes
}

fn pack_timeline_block(
    query: &str,
    timeline: &[TimelineEntry],
    updates: &[UpdateNote],
    max_tokens: usize,
) -> String {
    let char_budget = max_tokens.saturating_mul(4);
    let mut out = format!("Timeline for \"{query}\":\n");
    for (idx, item) in timeline.iter().enumerate() {
        let line = format!("- {} [{}]: {}\n", item.date, item.ref_id, item.content);
        if idx > 0 && out.len().saturating_add(line.len()) > char_budget {
            break;
        }
        out.push_str(&line);
    }
    if !updates.is_empty() {
        out.push_str("Potential updates:\n");
        for u in updates {
            let line = format!("- {}\n", u.note);
            if out.len().saturating_add(line.len()) > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }
    out.trim_end().to_string()
}
