//! Unified SQLite WAL Memory Store (`psionic.db`).

use crate::facts_gate::{contains_secret, scrub_secrets};
use crate::media::{MediaAsset, ResolvedMedia, ResolvedUri, detect_storage_backend, resolve_uri};
use crate::schema::{SCHEMA_SQL, schema_without_trigram};
use crate::sql_wall::{
    MAX_VALUE_BYTES, SchemaNames, apply_pre_wall_pragmas, apply_readonly_limits,
    compute_value_limit, costly_function_cap, is_function_allowed, is_json_table,
    reject_wall_bypass_syntax,
};
use anyhow::{Context, Result, anyhow};
use chrono::{DateTime, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::limits::Limit;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const CHUNK_CHARS: usize = 800;
pub const SNIPPET_CHARS: usize = 300;
pub const MAX_CURRENT_PER_SITE: usize = 40;
pub const MAX_HISTORY_PER_SITE: usize = 100;

static ENTITY_TOKEN_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(\b(?:T|P|D|ADR|SEV|PR|INC|ENG|OPS|CL|CMP)-\d{1,6}\b|@[a-zA-Z0-9_.-]{2,32}|#[a-zA-Z0-9_-]{2,32}|\b[A-Z]{2,6}-\d{2,6}\b)",
    )
});

static FORBIDDEN_SQL_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|SAVEPOINT|RELEASE|BEGIN|COMMIT|ROLLBACK)\b",
    )
});

/// Tables a hub- or profile-restricted SQL query may read, through filtered views.
pub const WALLED_TABLES: [&str; 8] = [
    "docs",
    "chunks",
    "entities",
    "entity_facts",
    "tickets",
    "precedents",
    "media_assets",
    "usage_events",
];

static HEADING_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"^(#{1,6})\s+(.*)$"));
static CSS_SELECTOR_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)(?:document\.querySelector|#[a-z0-9_-]{3,}\s*>\s*|div\.[a-z0-9_-]+|nth-child\(|data-testid=|\.[a-z0-9_-]+\s*>\s*[a-z]+)",
    )
});
static SHA256_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"^[0-9a-f]{64}$"));
static WS_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\s+"));

pub fn utc_now_iso() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn utc_now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

pub fn utc_today_ymd() -> String {
    Utc::now().format("%Y-%m-%d").to_string()
}

/// Quantize a float vector into unit-norm `i8` bytes (4x smaller than f32).
pub fn pack_int8_vec(vec: &[f32]) -> (Vec<u8>, f64) {
    if vec.is_empty() {
        return (Vec::new(), 0.0);
    }
    let norm = vec
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm <= 1e-12 {
        return (vec![0u8; vec.len()], 0.0);
    }
    let inv = 127.0 / norm;
    let bytes: Vec<u8> = vec
        .iter()
        .map(|&x| ((x as f64 * inv).round().clamp(-127.0, 127.0) as i8) as u8)
        .collect();
    (bytes, norm)
}

/// LLVM auto-vectorized int8 cosine similarity against a float query vector.
#[inline]
pub fn unpack_int8_cosine(blob: &[u8], query: &[f32], query_norm: Option<f64>) -> f64 {
    if blob.is_empty() || blob.len() != query.len() {
        return 0.0;
    }
    let qn = query_norm.unwrap_or_else(|| {
        query
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt()
    });
    if qn <= 1e-12 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    for (&b, &q) in blob.iter().zip(query.iter()) {
        dot += (b as i8 as f64) * (q as f64);
    }
    dot / (127.0 * qn)
}

/// Pure i8-vs-i8 SIMD-friendly dot product (for ultra-fast 100k+ chunk cosine scans).
#[inline]
pub fn int8_dot_cosine(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i8 as i64) * (y as i8 as i64);
    }
    (acc as f64) / (127.0 * 127.0)
}

/// Run a read and collect its rows. Prepare and bind errors are returned; a row that cannot be read is printed and
/// skipped.
pub(crate) fn query_rows<T>(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    map: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> rusqlite::Result<Vec<T>> {
    let mut stmt = conn.prepare(sql)?;
    let mut out = Vec::new();
    for row in stmt.query_map(params, map)? {
        match row {
            Ok(value) => out.push(value),
            Err(e) => eprintln!("[psionic] skipped unreadable row: {e}"),
        }
    }
    Ok(out)
}

/// For readers whose signature has no error channel: print the failure and return no rows.
pub(crate) fn rows_or_empty<T>(what: &str, rows: rusqlite::Result<Vec<T>>) -> Vec<T> {
    rows.unwrap_or_else(|e| {
        eprintln!("[psionic] {what} failed: {e}");
        Vec::new()
    })
}

pub fn deep_merge_json(base: &Value, overlay: &Value) -> Value {
    match (base, overlay) {
        (Value::Object(a), Value::Object(b)) => {
            let mut out = a.clone();
            for (k, v) in b {
                let merged = if let Some(prev) = out.get(k) {
                    deep_merge_json(prev, v)
                } else {
                    v.clone()
                };
                out.insert(k.clone(), merged);
            }
            Value::Object(out)
        }
        (_, other) => other.clone(),
    }
}

#[derive(Debug, Clone)]
pub struct TextChunk {
    pub line_start: i64,
    pub line_end: i64,
    pub title: String,
    pub heading: String,
    pub snippet: String,
    pub text: String,
}

pub fn chunk_text_markdown(title: &str, text: &str, max_chars: usize) -> Vec<TextChunk> {
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = norm.split('\n').collect();
    let mut chunks = Vec::new();
    let mut heading = String::new();
    let mut buf: Vec<(i64, String)> = Vec::new();
    let mut size: usize = 0;

    let flush = |chunks: &mut Vec<TextChunk>,
                 buf: &mut Vec<(i64, String)>,
                 size: &mut usize,
                 heading: &str| {
        if buf.is_empty() {
            return;
        }
        let body = buf
            .iter()
            .map(|(_, l)| l.trim())
            .collect::<Vec<_>>()
            .join("\n");
        let hdr = if heading.is_empty() {
            title.to_string()
        } else {
            format!("{title} > {heading}")
        };
        let embedded = format!("{hdr}\n{body}").trim().to_string();
        let joined = buf
            .iter()
            .map(|(_, l)| l.trim().trim_start_matches("- ").trim_start_matches("* "))
            .collect::<Vec<_>>()
            .join(" · ");
        let snippet: String = WS_RE
            .replace_all(&joined, " ")
            .chars()
            .take(SNIPPET_CHARS)
            .collect();
        let (Some(&(line_start, _)), Some(&(line_end, _))) = (buf.first(), buf.last()) else {
            return;
        };
        chunks.push(TextChunk {
            line_start,
            line_end,
            title: title.to_string(),
            heading: heading.to_string(),
            snippet,
            text: embedded,
        });
        buf.clear();
        *size = 0;
    };

    for (idx, line) in lines.iter().enumerate() {
        let ln_no = (idx + 1) as i64;
        if let Some(caps) = HEADING_RE.captures(line) {
            flush(&mut chunks, &mut buf, &mut size, &heading);
            if caps[1].len() > 1 {
                heading = caps[2].trim().to_string();
            }
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        if size > 0 && size + line.len() > max_chars {
            flush(&mut chunks, &mut buf, &mut size, &heading);
        }
        buf.push((ln_no, (*line).to_string()));
        size += line.len() + 1;
    }
    flush(&mut chunks, &mut buf, &mut size, &heading);

    if chunks.is_empty() && !text.trim().is_empty() {
        let clean = text.trim();
        let snippet: String = WS_RE
            .replace_all(clean, " ")
            .chars()
            .take(SNIPPET_CHARS)
            .collect();
        let full: String = format!("{title}\n{clean}")
            .chars()
            .take(max_chars * 2)
            .collect();
        chunks.push(TextChunk {
            line_start: 1,
            line_end: lines.len().max(1) as i64,
            title: title.to_string(),
            heading: String::new(),
            snippet,
            text: full,
        });
    }
    chunks
}

#[derive(Debug, Clone)]
pub struct BlobStore {
    pub root: PathBuf,
}

impl BlobStore {
    pub fn new(vault_root: &Path) -> Result<Self> {
        let root = vault_root.join("blobs");
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    pub fn put_bytes(&self, data: &[u8]) -> Result<String> {
        let digest = hex::encode(Sha256::digest(data));
        let target = self.root.join(&digest[..2]).join(&digest);
        if !target.exists() {
            if let Some(p) = target.parent() {
                fs::create_dir_all(p)?;
            }
            let tmp = target.with_extension("tmp");
            fs::write(&tmp, data)?;
            fs::rename(&tmp, &target)?;
        }
        Ok(format!("blob:sha256:{digest}"))
    }

    pub fn put_file(&self, path: &Path) -> Result<String> {
        let data = fs::read(path)?;
        self.put_bytes(&data)
    }

    pub fn resolve_path(&self, r: &str) -> Option<PathBuf> {
        let digest = r.strip_prefix("blob:sha256:")?.trim();
        if !SHA256_RE.is_match(digest) {
            return None;
        }
        let p = self.root.join(&digest[..2]).join(digest);
        if p.exists() { Some(p) } else { None }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub profile_id: String,
    pub display_name: String,
    pub kind: String,
    pub hub: Option<String>,
    pub description: String,
    pub extends: Vec<String>,
    pub modalities: Vec<String>,
    pub channels: Vec<String>,
    pub brand_aliases: Vec<String>,
    pub routing_keywords: Vec<String>,
    pub tokens: Value,
    pub guardrails: Vec<String>,
    pub router: Value,
    pub taste_md: String,
    pub active_snapshot: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocInput {
    pub doc_id: String,
    pub content: String,
    #[serde(default)]
    pub title: String,
    #[serde(default = "default_global")]
    pub profile_id: String,
    #[serde(default)]
    pub hub: Option<String>,
    #[serde(default = "default_note")]
    pub source_type: String,
    #[serde(default)]
    pub channel: String,
    #[serde(default)]
    pub doc_date: Option<String>,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub meta: Value,
    #[serde(default)]
    pub blob_ref: Option<String>,
}

fn default_global() -> String {
    "global".to_string()
}
fn default_note() -> String {
    "note".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqlResult {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub columns: Vec<String>,
    #[serde(default)]
    pub rows: Vec<Map<String, Value>>,
    #[serde(default)]
    pub row_count: usize,
    #[serde(default)]
    pub truncated: bool,
}

#[derive(Clone)]
pub struct UnifiedMemoryStore {
    pub root: PathBuf,
    pub db_path: PathBuf,
    pub enable_trigram: bool,
    pub blobs: BlobStore,
    pub conn: Arc<Mutex<Connection>>,
}

impl UnifiedMemoryStore {
    pub fn open(root: impl AsRef<Path>, enable_trigram: bool) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let db_path = root.join("psionic.db");
        let blobs = BlobStore::new(&root)?;

        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed opening {}", db_path.display()))?;
        conn.execute_batch("PRAGMA mmap_size=268435456; PRAGMA busy_timeout=5000;")?;
        if enable_trigram {
            conn.execute_batch(SCHEMA_SQL)?;
        } else {
            conn.execute_batch(&schema_without_trigram())?;
        }
        for ddl in [
            "ALTER TABLE video_assets ADD COLUMN production_stage TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE video_assets ADD COLUMN grade_state TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE video_assets ADD COLUMN content_category TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE video_assets ADD COLUMN has_burned_captions INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE video_assets ADD COLUMN has_graphics_overlay INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE video_assets ADD COLUMN is_clean_broll INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE video_assets ADD COLUMN classification_json TEXT NOT NULL DEFAULT '{}'",
            "ALTER TABLE video_assets ADD COLUMN classified_at TEXT NOT NULL DEFAULT ''",
        ] {
            let _ = conn.execute(ddl, []);
        }
        let _ = conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_video_assets_org ON video_assets(archived, production_stage, grade_state, content_category, has_burned_captions, is_clean_broll)",
            [],
        );
        crate::transcript_search::ensure_transcript_schema(&conn, enable_trigram)?;
        let _ = fs::set_permissions(&db_path, fs::Permissions::from_mode(0o600));

        Ok(Self {
            root,
            db_path,
            enable_trigram,
            blobs,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn log_change(&self, scope: &str, action: &str, diff: Value, source: &str, run_id: &str) {
        if let Ok(c) = self.conn.lock() {
            let _ = c.execute(
                "INSERT INTO changelog(ts, scope, action, source, run_id, diff_json) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![utc_now_iso(), scope, action, source, run_id, diff.to_string()],
            );
        }
    }

    // ------------------------------------------------------------------
    // Watermarks & Metadata
    // ------------------------------------------------------------------

    pub fn get_watermark(&self, job_name: &str) -> (i64, f64, Value) {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row(
            "SELECT last_doc_rowid, last_ts, meta_json FROM watermarks WHERE job_name = ?1",
            params![job_name],
            |r| {
                let rowid: i64 = r.get(0)?;
                let ts: f64 = r.get(1)?;
                let m: String = r.get(2)?;
                Ok((
                    rowid,
                    ts,
                    serde_json::from_str(&m).unwrap_or_else(|_| json!({})),
                ))
            },
        )
        .unwrap_or((0, 0.0, json!({})))
    }

    pub fn set_watermark(&self, job_name: &str, last_doc_rowid: i64, meta: Value) -> Result<()> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            "INSERT OR REPLACE INTO watermarks(job_name, last_doc_rowid, last_ts, meta_json) VALUES (?1, ?2, ?3, ?4)",
            params![job_name, last_doc_rowid, utc_now_ts(), meta.to_string()],
        )?;
        Ok(())
    }

    pub fn max_doc_rowid(&self) -> i64 {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row("SELECT COALESCE(MAX(id), 0) FROM docs", [], |r| r.get(0))
            .unwrap_or(0)
    }

    pub fn get_meta(&self, key: &str) -> Option<Value> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let raw: Option<String> = c
            .query_row(
                "SELECT value_json FROM corpus_meta WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .ok();
        raw.and_then(|s| serde_json::from_str(&s).ok())
    }

    pub fn set_meta(&self, key: &str, value: &Value) -> Result<()> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            "INSERT OR REPLACE INTO corpus_meta(key, value_json, updated_at) VALUES (?1, ?2, ?3)",
            params![key, value.to_string(), utc_now_iso()],
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Profiles, Visual Slices, Snapshots & Rollback
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_profile(
        &self,
        profile_id: &str,
        display_name: &str,
        kind: &str,
        hub: Option<&str>,
        description: &str,
        extends: &[String],
        modalities: &[String],
        channels: &[String],
        brand_aliases: &[String],
        routing_keywords: &[String],
        tokens: &Value,
        guardrails: &[String],
        router: &Value,
        taste_md: &str,
        active_snapshot: Option<&str>,
    ) -> Result<()> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            r#"
            INSERT OR REPLACE INTO profiles(
                profile_id, display_name, kind, hub, description, extends_json, modalities_json,
                channels_json, brand_aliases_json, routing_keywords_json, tokens_json,
                guardrails_json, router_json, taste_md, active_snapshot, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
            "#,
            params![
                profile_id,
                display_name,
                kind,
                hub,
                description,
                serde_json::to_string(extends)?,
                serde_json::to_string(modalities)?,
                serde_json::to_string(channels)?,
                serde_json::to_string(brand_aliases)?,
                serde_json::to_string(routing_keywords)?,
                tokens.to_string(),
                serde_json::to_string(guardrails)?,
                router.to_string(),
                taste_md,
                active_snapshot,
                utc_now_iso(),
            ],
        )?;
        drop(c);
        self.log_change(
            &format!("profile:{profile_id}"),
            "upsert_profile",
            json!({"display_name": display_name, "kind": kind}),
            "system",
            "",
        );
        Ok(())
    }

    fn row_to_profile(r: &rusqlite::Row<'_>) -> rusqlite::Result<ProfileRecord> {
        let j_vec = |idx: usize| -> Vec<String> {
            r.get::<_, String>(idx)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        };
        let j_val = |idx: usize, def: Value| -> Value {
            r.get::<_, String>(idx)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or(def)
        };
        Ok(ProfileRecord {
            profile_id: r.get(0)?,
            display_name: r.get(1)?,
            kind: r.get(2)?,
            hub: r.get(3)?,
            description: r.get(4)?,
            extends: j_vec(5),
            modalities: j_vec(6),
            channels: j_vec(7),
            brand_aliases: j_vec(8),
            routing_keywords: j_vec(9),
            tokens: j_val(10, json!({})),
            guardrails: j_vec(11),
            router: j_val(12, json!({"schema_version": "1.0", "routing_rules": []})),
            taste_md: r.get(13)?,
            active_snapshot: r.get(14)?,
            updated_at: r.get(15)?,
        })
    }

    pub fn get_profile(&self, profile_id: &str) -> Option<ProfileRecord> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row(
            "SELECT profile_id, display_name, kind, hub, description, extends_json, modalities_json, channels_json, brand_aliases_json, routing_keywords_json, tokens_json, guardrails_json, router_json, taste_md, active_snapshot, updated_at FROM profiles WHERE profile_id = ?1",
            params![profile_id],
            Self::row_to_profile,
        )
        .ok()
    }

    pub fn list_profiles(&self, hub: Option<&str>) -> Vec<ProfileRecord> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sql = if hub.is_some() {
            "SELECT profile_id, display_name, kind, hub, description, extends_json, modalities_json, channels_json, brand_aliases_json, routing_keywords_json, tokens_json, guardrails_json, router_json, taste_md, active_snapshot, updated_at FROM profiles WHERE hub IS NULL OR hub = ?1 ORDER BY profile_id ASC"
        } else {
            "SELECT profile_id, display_name, kind, hub, description, extends_json, modalities_json, channels_json, brand_aliases_json, routing_keywords_json, tokens_json, guardrails_json, router_json, taste_md, active_snapshot, updated_at FROM profiles ORDER BY profile_id ASC"
        };
        let mut stmt = match c.prepare(sql) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = if let Some(h) = hub {
            stmt.query_map(params![h], Self::row_to_profile)
        } else {
            stmt.query_map([], Self::row_to_profile)
        };
        rows.map(|it| it.filter_map(|r| r.ok()).collect())
            .unwrap_or_default()
    }

    pub fn resolve_profile_lineage(&self, profile_id: &str, compose: &[String]) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut order = Vec::new();
        let visit = |pid: &str, seen: &mut HashSet<String>, order: &mut Vec<String>| {
            fn dfs(
                store: &UnifiedMemoryStore,
                pid: &str,
                seen: &mut HashSet<String>,
                order: &mut Vec<String>,
            ) {
                if !seen.insert(pid.to_string()) {
                    return;
                }
                if let Some(p) = store.get_profile(pid) {
                    for parent in &p.extends {
                        dfs(store, parent, seen, order);
                    }
                    order.push(pid.to_string());
                }
            }
            dfs(self, pid, seen, order);
        };
        visit(profile_id, &mut seen, &mut order);
        for extra in compose {
            visit(extra, &mut seen, &mut order);
        }
        order
    }

    pub fn load_effective_profile(&self, profile_id: &str, compose: &[String]) -> Option<Value> {
        let lineage = self.resolve_profile_lineage(profile_id, compose);
        if lineage.is_empty() {
            return None;
        }
        let mut tokens = json!({});
        let mut guardrails: Vec<String> = Vec::new();
        let mut seen_g = HashSet::new();
        let mut rules: Vec<Value> = Vec::new();
        let mut taste_sections: Vec<String> = Vec::new();

        for pid in &lineage {
            if let Some(p) = self.get_profile(pid) {
                tokens = deep_merge_json(&tokens, &p.tokens);
                for g in p.guardrails {
                    if seen_g.insert(g.clone()) {
                        guardrails.push(g);
                    }
                }
                if let Some(arr) = p.router.get("routing_rules").and_then(|x| x.as_array()) {
                    rules.extend(arr.iter().cloned());
                }
                if !p.taste_md.trim().is_empty() {
                    taste_sections.push(format!(
                        "<!-- profile:{} -->\n{}",
                        p.profile_id,
                        p.taste_md.trim()
                    ));
                }
            }
        }
        Some(json!({
            "primary_profile": profile_id,
            "lineage": lineage,
            "compose": compose,
            "tokens": tokens,
            "guardrails": guardrails,
            "routing_rules": rules,
            "taste_md": taste_sections.join("\n\n"),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_visual_item(
        &self,
        item_id: &str,
        profile_id: &str,
        hub: Option<&str>,
        modality: &str,
        domain: &str,
        kind: &str,
        verdict: &str,
        note: &str,
        path: &str,
        date_ymd: &str,
        source: &str,
        active: bool,
        superseded: bool,
        superseded_by: Option<&str>,
        supersession_reason: Option<&str>,
        blob_ref: Option<&str>,
        tags: &[String],
        provenance: &Value,
    ) -> Result<()> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sup_at = if superseded {
            Some(utc_now_iso())
        } else {
            None
        };
        c.execute(
            r#"
            INSERT OR REPLACE INTO visual_items(
                id, profile_id, hub, modality, domain, kind, verdict, note, path, date_ymd,
                source, active, superseded, superseded_at, superseded_by, supersession_reason,
                md5, blob_ref, tags_json, provenance_json
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, '', ?17, ?18, ?19)
            "#,
            params![
                item_id,
                profile_id,
                hub,
                modality,
                domain,
                kind,
                verdict,
                scrub_secrets(note),
                path,
                date_ymd,
                source,
                if active { 1 } else { 0 },
                if superseded { 1 } else { 0 },
                sup_at,
                superseded_by,
                supersession_reason,
                blob_ref,
                serde_json::to_string(tags)?,
                provenance.to_string(),
            ],
        )?;
        Ok(())
    }

    pub fn snapshot_profile(&self, profile_id: &str, name: &str, note: &str) -> Result<Value> {
        let prof = self
            .get_profile(profile_id)
            .ok_or_else(|| anyhow!("Profile '{profile_id}' not found"))?;
        let visuals: Vec<Value> = {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = c.prepare(
                "SELECT id, profile_id, hub, modality, domain, kind, verdict, note, path, date_ymd, source, active, superseded, superseded_by, supersession_reason, blob_ref, tags_json, provenance_json FROM visual_items WHERE profile_id = ?1",
            )?;
            let mapped = stmt.query_map(params![profile_id], |r| {
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "profile_id": r.get::<_, String>(1)?,
                    "hub": r.get::<_, Option<String>>(2)?,
                    "modality": r.get::<_, String>(3)?,
                    "domain": r.get::<_, String>(4)?,
                    "kind": r.get::<_, String>(5)?,
                    "verdict": r.get::<_, String>(6)?,
                    "note": r.get::<_, String>(7)?,
                    "path": r.get::<_, String>(8)?,
                    "date_ymd": r.get::<_, String>(9)?,
                    "source": r.get::<_, String>(10)?,
                    "active": r.get::<_, i64>(11)? != 0,
                    "superseded": r.get::<_, i64>(12)? != 0,
                    "superseded_by": r.get::<_, Option<String>>(13)?,
                    "supersession_reason": r.get::<_, Option<String>>(14)?,
                    "blob_ref": r.get::<_, Option<String>>(15)?,
                    "tags": serde_json::from_str::<Vec<String>>(&r.get::<_, String>(16)?).unwrap_or_default(),
                    "provenance": serde_json::from_str::<Value>(&r.get::<_, String>(17)?).unwrap_or_else(|_| json!({})),
                }))
            })?;
            mapped.filter_map(|x| x.ok()).collect()
        };
        let payload = json!({"profile": prof, "visual_items": visuals});
        let now = utc_now_iso();
        {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute(
                "INSERT OR REPLACE INTO snapshots(profile_id, name, note, payload_json, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![profile_id, name, note, payload.to_string(), now],
            )?;
            c.execute(
                "UPDATE profiles SET active_snapshot = ?1 WHERE profile_id = ?2",
                params![name, profile_id],
            )?;
        }
        self.log_change(
            &format!("profile:{profile_id}"),
            "snapshot",
            json!({"name": name, "note": note}),
            "system",
            "",
        );
        Ok(json!({"profile_id": profile_id, "name": name, "created_at": now}))
    }

    pub fn rollback_profile(&self, profile_id: &str, name: &str) -> Result<()> {
        let raw: String = {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.query_row(
                "SELECT payload_json FROM snapshots WHERE profile_id = ?1 AND name = ?2",
                params![profile_id, name],
                |r| r.get(0),
            )
            .with_context(|| format!("Snapshot '{name}' not found for '{profile_id}'"))?
        };
        let payload: Value = serde_json::from_str(&raw)?;
        let prof: ProfileRecord = serde_json::from_value(payload["profile"].clone())?;
        self.upsert_profile(
            &prof.profile_id,
            &prof.display_name,
            &prof.kind,
            prof.hub.as_deref(),
            &prof.description,
            &prof.extends,
            &prof.modalities,
            &prof.channels,
            &prof.brand_aliases,
            &prof.routing_keywords,
            &prof.tokens,
            &prof.guardrails,
            &prof.router,
            &prof.taste_md,
            Some(name),
        )?;
        {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute(
                "DELETE FROM visual_items WHERE profile_id = ?1",
                params![profile_id],
            )?;
        }
        if let Some(items) = payload["visual_items"].as_array() {
            for v in items {
                let tags: Vec<String> =
                    serde_json::from_value(v["tags"].clone()).unwrap_or_default();
                self.upsert_visual_item(
                    v["id"].as_str().unwrap_or(""),
                    profile_id,
                    v["hub"].as_str(),
                    v["modality"].as_str().unwrap_or("image"),
                    v["domain"].as_str().unwrap_or(""),
                    v["kind"].as_str().unwrap_or("style_anchor"),
                    v["verdict"].as_str().unwrap_or("APPROVED"),
                    v["note"].as_str().unwrap_or(""),
                    v["path"].as_str().unwrap_or(""),
                    v["date_ymd"].as_str().unwrap_or(""),
                    v["source"].as_str().unwrap_or("rollback"),
                    v["active"].as_bool().unwrap_or(true),
                    v["superseded"].as_bool().unwrap_or(false),
                    v["superseded_by"].as_str(),
                    v["supersession_reason"].as_str(),
                    v["blob_ref"].as_str(),
                    &tags,
                    &v["provenance"],
                )?;
            }
        }
        self.log_change(
            &format!("profile:{profile_id}"),
            "rollback",
            json!({"target": name}),
            "system",
            "",
        );
        Ok(())
    }

    // ------------------------------------------------------------------
    // Documents, Chunks (with int8 vectors), & Entity-Graph Links
    // ------------------------------------------------------------------

    pub fn add_doc(
        &self,
        doc: &DocInput,
        create_chunks: bool,
        chunk_vectors: Option<&[(Vec<u8>, f64, String)]>,
    ) -> Result<Value> {
        let clean = scrub_secrets(&doc.content);
        let clean_title = scrub_secrets(&doc.title);
        let sig = hex::encode(Sha1::digest(
            format!("{}|{}|{}", doc.doc_id, clean_title, clean).as_bytes(),
        ));
        let now = utc_now_ts();

        let doc_rowid: i64 = {
            let mut c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tx = c.transaction()?;
            tx.execute(
                r#"
                INSERT INTO docs(
                    doc_id, profile_id, hub, source_type, channel, title, doc_date, author,
                    n_chars, content, metadata_json, sig, blob_ref, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                ON CONFLICT(doc_id) DO UPDATE SET
                    profile_id=excluded.profile_id, hub=excluded.hub, source_type=excluded.source_type,
                    channel=excluded.channel, title=excluded.title, doc_date=excluded.doc_date,
                    author=excluded.author, n_chars=excluded.n_chars, content=excluded.content,
                    metadata_json=excluded.metadata_json, sig=excluded.sig, blob_ref=excluded.blob_ref
                "#,
                params![
                    doc.doc_id,
                    doc.profile_id,
                    doc.hub,
                    doc.source_type,
                    doc.channel,
                    clean_title,
                    doc.doc_date,
                    doc.author,
                    clean.chars().count() as i64,
                    clean,
                    doc.meta.to_string(),
                    sig,
                    doc.blob_ref,
                    now,
                ],
            )?;
            let rowid: i64 = tx.query_row(
                "SELECT id FROM docs WHERE doc_id = ?1",
                params![doc.doc_id],
                |r| r.get(0),
            )?;

            // Index entity tokens into doc_entities for 1-hop graph lane
            tx.execute(
                "DELETE FROM doc_entities WHERE doc_id = ?1",
                params![doc.doc_id],
            )?;
            let mut keys = HashSet::new();
            let combined = format!("{clean_title}\n{clean}");
            for m in ENTITY_TOKEN_RE.find_iter(&combined) {
                keys.insert(m.as_str().to_ascii_lowercase());
            }
            if !doc.channel.is_empty() {
                keys.insert(format!("ch:{}", doc.channel.to_ascii_lowercase()));
            }
            if !doc.author.is_empty() {
                keys.insert(format!("author:{}", doc.author.to_ascii_lowercase()));
            }
            for k in keys {
                tx.execute(
                    "INSERT OR IGNORE INTO doc_entities(entity_key, doc_id, kind) VALUES (?1, ?2, 'identifier')",
                    params![k, doc.doc_id],
                )?;
            }

            if create_chunks {
                tx.execute("DELETE FROM chunks WHERE doc_id = ?1", params![doc.doc_id])?;
                let chunks = chunk_text_markdown(&clean_title, &clean, CHUNK_CHARS);
                for (i, ch) in chunks.iter().enumerate() {
                    let vec_tuple = chunk_vectors.and_then(|v| v.get(i));
                    let model_name = vec_tuple.map(|t| t.2.as_str()).unwrap_or("none");
                    let hash = hex::encode(Sha1::digest(
                        format!("{model_name}\n{}", ch.text).as_bytes(),
                    ));
                    tx.execute(
                        r#"
                        INSERT INTO chunks(
                            chunk_id, doc_rowid, doc_id, profile_id, hub, source_type, path,
                            line_start, line_end, title, heading, snippet, text, hash, doc_date,
                            vec_int8, vec_norm, vec_model
                        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
                        "#,
                        params![
                            format!("{}#c{i}", doc.doc_id),
                            rowid,
                            doc.doc_id,
                            doc.profile_id,
                            doc.hub,
                            doc.source_type,
                            ch.line_start,
                            ch.line_end,
                            ch.title,
                            ch.heading,
                            ch.snippet,
                            ch.text,
                            hash,
                            doc.doc_date,
                            vec_tuple.map(|t| t.0.as_slice()),
                            vec_tuple.map(|t| t.1),
                            vec_tuple.map(|t| t.2.as_str()),
                        ],
                    )?;
                }
            }
            tx.commit()?;
            rowid
        };

        Ok(json!({"doc_id": doc.doc_id, "rowid": doc_rowid, "sig": sig}))
    }

    /// Ultra-fast single-transaction batch ingest (for LongMemEval-S / LoCoMo zero-LLM indexing).
    pub fn add_docs_batch(&self, docs: &[DocInput], create_chunks: bool) -> Result<usize> {
        let now = utc_now_ts();
        let mut c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = c.transaction()?;
        {
            let mut stmt_doc = tx.prepare_cached(
                r#"
                INSERT INTO docs(
                    doc_id, profile_id, hub, source_type, channel, title, doc_date, author,
                    n_chars, content, metadata_json, sig, blob_ref, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                ON CONFLICT(doc_id) DO UPDATE SET
                    profile_id=excluded.profile_id, hub=excluded.hub, source_type=excluded.source_type,
                    channel=excluded.channel, title=excluded.title, doc_date=excluded.doc_date,
                    author=excluded.author, n_chars=excluded.n_chars, content=excluded.content,
                    metadata_json=excluded.metadata_json, sig=excluded.sig, blob_ref=excluded.blob_ref
                "#,
            )?;
            let mut stmt_id = tx.prepare_cached("SELECT id FROM docs WHERE doc_id = ?1")?;
            let mut stmt_ent = tx.prepare_cached(
                "INSERT OR IGNORE INTO doc_entities(entity_key, doc_id, kind) VALUES (?1, ?2, 'identifier')",
            )?;
            let mut stmt_ch = tx.prepare_cached(
                r#"
                INSERT OR REPLACE INTO chunks(
                    chunk_id, doc_rowid, doc_id, profile_id, hub, source_type, path,
                    line_start, line_end, title, heading, snippet, text, hash, doc_date
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                "#,
            )?;

            for doc in docs {
                let clean = scrub_secrets(&doc.content);
                let clean_title = scrub_secrets(&doc.title);
                let sig = hex::encode(Sha1::digest(
                    format!("{}|{}", doc.doc_id, clean.len()).as_bytes(),
                ));
                stmt_doc.execute(params![
                    doc.doc_id,
                    doc.profile_id,
                    doc.hub,
                    doc.source_type,
                    doc.channel,
                    clean_title,
                    doc.doc_date,
                    doc.author,
                    clean.chars().count() as i64,
                    clean,
                    doc.meta.to_string(),
                    sig,
                    doc.blob_ref,
                    now,
                ])?;
                let rowid: i64 = stmt_id.query_row(params![doc.doc_id], |r| r.get(0))?;
                for m in ENTITY_TOKEN_RE.find_iter(&clean) {
                    let _ = stmt_ent.execute(params![m.as_str().to_ascii_lowercase(), doc.doc_id]);
                }
                if create_chunks {
                    for (i, ch) in chunk_text_markdown(&clean_title, &clean, CHUNK_CHARS)
                        .iter()
                        .enumerate()
                    {
                        let hash = hex::encode(Sha1::digest(ch.text.as_bytes()));
                        stmt_ch.execute(params![
                            format!("{}#c{i}", doc.doc_id),
                            rowid,
                            doc.doc_id,
                            doc.profile_id,
                            doc.hub,
                            doc.source_type,
                            ch.line_start,
                            ch.line_end,
                            ch.title,
                            ch.heading,
                            ch.snippet,
                            ch.text,
                            hash,
                            doc.doc_date,
                        ])?;
                    }
                }
            }
        }
        tx.commit()?;
        Ok(docs.len())
    }

    // ------------------------------------------------------------------
    // Site Memory (`site_pages`: Current <= 40, History <= 100 + tombstones)
    // ------------------------------------------------------------------

    pub fn normalize_host(url_or_host: &str) -> String {
        let mut s = url_or_host.trim().to_ascii_lowercase();
        if let Some(rest) = s
            .strip_prefix("https://")
            .or_else(|| s.strip_prefix("http://"))
        {
            s = rest.to_string();
        }
        if let Some((host, _)) = s.split_once('/') {
            s = host.to_string();
        }
        if let Some((host, _)) = s.split_once(':') {
            s = host.to_string();
        }
        s.trim_start_matches("www.").to_string()
    }

    pub fn upsert_site_note(
        &self,
        url_or_host: &str,
        note_text: &str,
        hub: Option<&str>,
        profile_id: &str,
        source: &str,
    ) -> Result<Value> {
        let text = note_text.trim();
        if text.is_empty() {
            return Ok(json!({"ok": false, "reason": "empty"}));
        }
        if contains_secret(text) {
            return Ok(json!({"ok": false, "reason": "secret-redacted"}));
        }
        if CSS_SELECTOR_RE.is_match(text) {
            return Ok(json!({"ok": false, "reason": "css-selector-rejected"}));
        }
        let host = Self::normalize_host(url_or_host);
        if host.is_empty() {
            return Ok(json!({"ok": false, "reason": "empty-host"}));
        }

        let now = utc_now_iso();
        let today = utc_today_ymd();
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev: Option<(String, String)> = c
            .query_row(
                "SELECT current_json, history_json FROM site_pages WHERE host = ?1",
                params![host],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        let mut current: Vec<Value> = prev
            .as_ref()
            .and_then(|(s, _)| serde_json::from_str(s).ok())
            .unwrap_or_default();
        let mut history: Vec<Value> = prev
            .as_ref()
            .and_then(|(_, s)| serde_json::from_str(s).ok())
            .unwrap_or_default();

        // Exact dedupe on normalized text
        let low = text.to_ascii_lowercase();
        if let Some(existing) = current
            .iter()
            .find(|n| n["text"].as_str().unwrap_or("").to_ascii_lowercase() == low)
        {
            return Ok(json!({"ok": true, "deduped": true, "host": host, "id": existing["id"]}));
        }

        let note_id = format!(
            "n{}",
            &hex::encode(Sha1::digest(format!("{host}|{low}").as_bytes()))[..8]
        );
        current.push(json!({"id": note_id, "text": text, "date": today, "source": source}));
        if current.len() > MAX_CURRENT_PER_SITE {
            let overflow = current.drain(..current.len() - MAX_CURRENT_PER_SITE);
            for old in overflow {
                history.push(json!({
                    "date": today,
                    "note": format!("Archived from Current [{}]: {}", old["id"].as_str().unwrap_or(""), old["text"].as_str().unwrap_or("")),
                }));
            }
        }
        if history.len() > MAX_HISTORY_PER_SITE {
            history.drain(..history.len() - MAX_HISTORY_PER_SITE);
        }

        c.execute(
            r#"
            INSERT OR REPLACE INTO site_pages(host, hub, profile_id, aliases_json, match_globs_json, current_json, history_json, updated_at)
            VALUES (?1, ?2, ?3, '[]', '[]', ?4, ?5, ?6)
            "#,
            params![host, hub, profile_id, serde_json::to_string(&current)?, serde_json::to_string(&history)?, now],
        )?;
        drop(c);
        self.log_change(
            &format!("site:{host}"),
            "upsert_note",
            json!({"id": note_id, "text": text}),
            source,
            "",
        );
        Ok(json!({"ok": true, "host": host, "id": note_id}))
    }

    pub fn forget_site_note(&self, url_or_host: &str, note_id: Option<&str>) -> bool {
        let host = Self::normalize_host(url_or_host);
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev: Option<(String, String)> = c
            .query_row(
                "SELECT current_json, history_json FROM site_pages WHERE host = ?1",
                params![host],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        let Some((cj, hj)) = prev else {
            return false;
        };
        let mut current: Vec<Value> = serde_json::from_str(&cj).unwrap_or_default();
        let mut history: Vec<Value> = serde_json::from_str(&hj).unwrap_or_default();
        let today = utc_today_ymd();
        let mut removed = false;
        if let Some(nid) = note_id {
            current.retain(|n| {
                let keep = n["id"].as_str() != Some(nid);
                if !keep {
                    removed = true;
                    history.push(json!({
                        "date": today,
                        "note": format!("Removed from Current [{nid}]: {}", n["text"].as_str().unwrap_or("")),
                    }));
                }
                keep
            });
        } else {
            removed = !current.is_empty();
            for n in current.drain(..) {
                history.push(json!({
                    "date": today,
                    "note": format!("Removed from Current [{}]: {}", n["id"].as_str().unwrap_or(""), n["text"].as_str().unwrap_or("")),
                }));
            }
        }
        if history.len() > MAX_HISTORY_PER_SITE {
            history.drain(..history.len() - MAX_HISTORY_PER_SITE);
        }
        let _ = c.execute(
            "UPDATE site_pages SET current_json = ?1, history_json = ?2, updated_at = ?3 WHERE host = ?4",
            params![
                serde_json::to_string(&current).unwrap_or_default(),
                serde_json::to_string(&history).unwrap_or_default(),
                utc_now_iso(),
                host
            ],
        );
        removed
    }

    pub fn get_site_brief(&self, url_or_host: &str) -> String {
        let host = Self::normalize_host(url_or_host);
        if host.is_empty() {
            return String::new();
        }
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cj: Option<String> = c
            .query_row(
                "SELECT current_json FROM site_pages WHERE host = ?1",
                params![host],
                |r| r.get(0),
            )
            .ok();
        let Some(cj) = cj else {
            return String::new();
        };
        let current: Vec<Value> = serde_json::from_str(&cj).unwrap_or_default();
        if current.is_empty() {
            return String::new();
        }
        let lines: Vec<String> = current
            .iter()
            .map(|n| {
                format!(
                    "- [{}] {}",
                    n["id"].as_str().unwrap_or(""),
                    n["text"].as_str().unwrap_or("")
                )
            })
            .collect();
        format!("Site {host}:\n{}", lines.join("\n"))
    }

    // ------------------------------------------------------------------
    // Precedents & Tickets
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn add_precedent(
        &self,
        prec_id: &str,
        rule: &str,
        context: &str,
        choice: &str,
        hub: Option<&str>,
        profile_id: &str,
        folder: &str,
        tags: &[String],
        author: &str,
    ) -> Result<Value> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let clean_rule = scrub_secrets(rule);
        c.execute(
            r#"
            INSERT OR REPLACE INTO precedents(
                id, hub, profile_id, folder, kind, rule, context, choice, tags_json, author, source_ref, ts, status
            ) VALUES (?1, ?2, ?3, ?4, 'precedent', ?5, ?6, ?7, ?8, ?9, '', ?10, 'active')
            "#,
            params![
                prec_id,
                hub,
                profile_id,
                folder,
                clean_rule,
                scrub_secrets(context),
                scrub_secrets(choice),
                serde_json::to_string(tags)?,
                author,
                utc_now_ts(),
            ],
        )?;
        Ok(json!({"id": prec_id, "rule": clean_rule, "status": "active"}))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_ticket(
        &self,
        ticket_id: &str,
        title: &str,
        state: &str,
        owner: &str,
        profile_id: &str,
        hub: Option<&str>,
        folder: &str,
        priority: &str,
        version: &str,
        eta: &str,
        deliverable_refs: &[String],
        notes: &str,
    ) -> Result<Value> {
        let now = utc_now_iso();
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            r#"
            INSERT OR REPLACE INTO tickets(
                id, hub, profile_id, folder, title, state, owner, priority, version, eta,
                deliverable_refs_json, notes, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            "#,
            params![
                ticket_id,
                hub,
                profile_id,
                folder,
                scrub_secrets(title),
                state,
                owner,
                priority,
                version,
                eta,
                serde_json::to_string(deliverable_refs)?,
                scrub_secrets(notes),
                now,
            ],
        )?;
        Ok(
            json!({"id": ticket_id, "title": title, "state": state, "owner": owner, "updated_at": now}),
        )
    }

    // ------------------------------------------------------------------
    // Read-Only SQL Sandbox with Dynamic Hub/Profile TEMP VIEW Walls
    // ------------------------------------------------------------------

    /// Run one `SELECT`/`WITH` query on a separate read-only connection.
    ///
    /// With `hub` or `allowed_profiles` set, only [`WALLED_TABLES`] are readable, each through a `TEMP VIEW` holding
    /// the permitted rows; every other table, including raw transcripts, is denied by the SQLite authorizer.
    pub fn run_readonly_sql(
        &self,
        query: &str,
        hub: Option<&str>,
        allowed_profiles: Option<&[String]>,
        max_rows: usize,
        max_bytes: usize,
        timeout_ms: u64,
    ) -> SqlResult {
        self.query_walled(
            query,
            hub,
            allowed_profiles,
            max_rows,
            max_bytes,
            timeout_ms,
        )
        .unwrap_or_else(|e| SqlResult {
            ok: false,
            error: Some(e.to_string()),
            columns: vec![],
            rows: vec![],
            row_count: 0,
            truncated: false,
        })
    }

    fn query_walled(
        &self,
        query: &str,
        hub: Option<&str>,
        allowed_profiles: Option<&[String]>,
        max_rows: usize,
        max_bytes: usize,
        timeout_ms: u64,
    ) -> Result<SqlResult> {
        let q = query.trim().trim_end_matches(';').trim();
        if q.is_empty() {
            anyhow::bail!("empty query");
        }
        let first = q
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if first != "SELECT" && first != "WITH" {
            anyhow::bail!("only SELECT and WITH queries are allowed");
        }
        if FORBIDDEN_SQL_RE.is_match(q) {
            anyhow::bail!("forbidden SQL keyword in read-only sandbox");
        }
        let restricted = hub.is_some() || allowed_profiles.is_some();
        if let Err(reason) = reject_wall_bypass_syntax(q, restricted) {
            anyhow::bail!("{reason}");
        }

        let mut ro = Connection::open_with_flags(&self.db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        ro.busy_timeout(Duration::from_secs(2))?;
        apply_pre_wall_pragmas(&ro)?;
        // The nonce keeps the name a view reads `main` under distinct from any CTE name in the query.
        let mut inner_prefix = String::new();
        if restricted {
            let nonce: String =
                ro.query_row("SELECT lower(hex(randomblob(16)))", [], |r| r.get(0))?;
            inner_prefix = format!("_w{nonce}_");
            let quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
            let mut clauses = Vec::new();
            if let Some(h) = hub {
                clauses.push(format!("(hub IS NULL OR hub = {})", quote(h)));
            }
            if let Some(profiles) = allowed_profiles {
                // `IN ()` would drop the column read the authorizer needs to see; `IN (NULL)` matches no row.
                let list = if profiles.is_empty() {
                    "NULL".to_string()
                } else {
                    profiles
                        .iter()
                        .map(|p| quote(p))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                clauses.push(format!("profile_id IN ({list})"));
            }
            let where_sql = clauses.join(" AND ");
            for table in WALLED_TABLES {
                ro.execute_batch(&format!(
                    "CREATE TEMP VIEW {inner_prefix}{table} AS SELECT * FROM main.{table} WHERE {where_sql};
                     CREATE TEMP VIEW {table} AS SELECT * FROM {inner_prefix}{table};"
                ))?;
            }
        }
        let names = SchemaNames::load(&ro)?;
        apply_readonly_limits(&ro)?;
        ro.pragma_update(None, "query_only", true)?;
        let cap = Arc::new(AtomicI32::new(MAX_VALUE_BYTES));
        let seen_cap = Arc::clone(&cap);
        ro.authorizer(Some(move |ctx: AuthContext<'_>| match ctx.action {
            AuthAction::Select | AuthAction::Recursive => Authorization::Allow,
            AuthAction::Function { function_name } => {
                if !is_function_allowed(function_name) {
                    return Authorization::Deny;
                }
                if let Some(limit) = costly_function_cap(function_name) {
                    seen_cap.fetch_min(limit, Ordering::Relaxed);
                }
                Authorization::Allow
            }
            AuthAction::Read {
                table_name,
                column_name,
            } if is_json_table(table_name)
                || names.is_query_local(&ctx, table_name, column_name) =>
            {
                Authorization::Allow
            }
            AuthAction::Read { table_name, .. } if restricted => {
                let allowed = match table_name.strip_prefix(inner_prefix.as_str()) {
                    Some(table) => ctx.database_name == Some("temp") && ctx.accessor == Some(table),
                    None if !WALLED_TABLES.contains(&table_name) => false,
                    None if ctx.database_name == Some("temp") => true,
                    None => {
                        ctx.accessor
                            .and_then(|a| a.strip_prefix(inner_prefix.as_str()))
                            == Some(table_name)
                    }
                };
                if allowed {
                    Authorization::Allow
                } else {
                    Authorization::Deny
                }
            }
            AuthAction::Read { .. } => Authorization::Allow,
            // FTS5 checks the database version through this pragma.
            AuthAction::Pragma {
                pragma_name: "data_version",
                ..
            } if !restricted => Authorization::Allow,
            _ => Authorization::Deny,
        }))?;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        ro.progress_handler(1, Some(move || Instant::now() > deadline))?;

        let mut stmt = ro.prepare(q)?;
        if stmt.is_explain() != 0 || !stmt.readonly() {
            anyhow::bail!("only read-only SELECT/WITH statements are allowed");
        }
        let effective_limit = compute_value_limit(&ro, q, cap.load(Ordering::Relaxed))?;
        ro.set_limit(Limit::SQLITE_LIMIT_LENGTH, effective_limit)?;
        let columns: Vec<String> = stmt.column_names().map(str::to_string).collect();
        let mut rows = Vec::new();
        let mut total_bytes = 0usize;
        let mut truncated = false;
        let mut cursor = stmt.query([])?;
        'rows: while let Some(row) = cursor.next()? {
            if rows.len() >= max_rows {
                truncated = true;
                break;
            }
            let mut m = Map::new();
            let mut row_bytes = 2usize;
            for (i, column) in columns.iter().enumerate() {
                let raw_ref = row.get_ref(i)?;
                let cell_est = column.len()
                    + 5
                    + match raw_ref {
                        ValueRef::Text(t) => t.len() + 2,
                        ValueRef::Blob(_) => 24,
                        _ => 24,
                    };
                if total_bytes
                    .saturating_add(row_bytes)
                    .saturating_add(cell_est)
                    > max_bytes
                {
                    truncated = true;
                    break 'rows;
                }
                let value = match raw_ref {
                    ValueRef::Null => Value::Null,
                    ValueRef::Integer(n) => json!(n),
                    ValueRef::Real(f) => json!(f),
                    ValueRef::Text(t) => json!(scrub_secrets(&String::from_utf8_lossy(t))),
                    ValueRef::Blob(b) => json!(format!("<bytes:{}>", b.len())),
                };
                let v_len = match &value {
                    Value::String(st) => st.len() + 2,
                    other => other.to_string().len(),
                };
                row_bytes = row_bytes.saturating_add(column.len() + 4 + v_len);
                if total_bytes.saturating_add(row_bytes) > max_bytes {
                    truncated = true;
                    break 'rows;
                }
                m.insert(column.clone(), value);
            }
            total_bytes = total_bytes.saturating_add(row_bytes);
            rows.push(m);
        }
        let row_count = rows.len();
        Ok(SqlResult {
            ok: true,
            error: None,
            columns,
            rows,
            row_count,
            truncated,
        })
    }

    // ------------------------------------------------------------------
    // Persistent Usage Ledger & Daily Budget Kill-Switch
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn record_usage(
        &self,
        operation: &str,
        backend: &str,
        model: &str,
        prompt_tokens: i64,
        completion_tokens: i64,
        cost_usd: f64,
        elapsed_ms: f64,
        hub: Option<&str>,
        session_id: &str,
        profile_id: &str,
        error: Option<&str>,
    ) -> Result<Value> {
        let now = utc_now_ts();
        let ymd = DateTime::from_timestamp(now as i64, 0)
            .unwrap_or_else(Utc::now)
            .format("%Y-%m-%d")
            .to_string();
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            r#"
            INSERT INTO usage_events(
                ts, date_ymd, hub, session_id, profile_id, operation, backend, model,
                prompt_tokens, completion_tokens, cost_usd, elapsed_ms, error
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            "#,
            params![
                now,
                ymd,
                hub,
                session_id,
                profile_id,
                operation,
                backend,
                model,
                prompt_tokens,
                completion_tokens,
                cost_usd,
                elapsed_ms,
                error,
            ],
        )?;
        let id = c.last_insert_rowid();
        Ok(json!({"id": id, "date_ymd": ymd, "cost_usd": (cost_usd * 1e6).round() / 1e6}))
    }

    pub fn daily_spend_usd(&self, date_ymd: Option<&str>, hub: Option<&str>) -> f64 {
        let ymd = date_ymd.map(str::to_string).unwrap_or_else(utc_today_ymd);
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let val: f64 = if let Some(h) = hub {
            c.query_row(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM usage_events WHERE date_ymd = ?1 AND (hub IS NULL OR hub = ?2)",
                params![ymd, h],
                |r| r.get(0),
            )
            .unwrap_or(0.0)
        } else {
            c.query_row(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM usage_events WHERE date_ymd = ?1",
                params![ymd],
                |r| r.get(0),
            )
            .unwrap_or(0.0)
        };
        (val * 1e6).round() / 1e6
    }

    pub fn budget_status(&self, daily_cap_usd: Option<f64>, hub: Option<&str>) -> Value {
        let cap = daily_cap_usd.or_else(|| {
            crate::env::var("DAILY_BUDGET_USD")
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
        });
        let spent = self.daily_spend_usd(None, hub);
        let exceeded = cap.map(|c| spent >= c).unwrap_or(false);
        let remaining = cap.map(|c| ((c - spent).max(0.0) * 1e6).round() / 1e6);
        json!({
            "date_ymd": utc_today_ymd(),
            "hub": hub,
            "daily_spend_usd": spent,
            "daily_cap_usd": cap,
            "remaining_usd": remaining,
            "budget_exceeded": exceeded,
        })
    }

    pub fn usage_summary(&self, days: i64, hub: Option<&str>, session_id: Option<&str>) -> Value {
        let cutoff = utc_now_ts() - (days.max(1) as f64) * 86400.0;
        let mut clauses = vec!["ts >= ?1".to_string()];
        let mut pvals: Vec<rusqlite::types::Value> = vec![rusqlite::types::Value::Real(cutoff)];
        if let Some(h) = hub {
            pvals.push(rusqlite::types::Value::Text(h.to_string()));
            clauses.push(format!("(hub IS NULL OR hub = ?{})", pvals.len()));
        }
        if let Some(s) = session_id.filter(|x| !x.is_empty()) {
            pvals.push(rusqlite::types::Value::Text(s.to_string()));
            clauses.push(format!("session_id = ?{}", pvals.len()));
        }
        let where_sql = clauses.join(" AND ");
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let totals = c
            .query_row(
                &format!(
                    "SELECT COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), COALESCE(SUM(cost_usd),0.0), SUM(CASE WHEN error IS NOT NULL AND error != '' THEN 1 ELSE 0 END) FROM usage_events WHERE {where_sql}"
                ),
                params_from_iter(pvals.iter()),
                |r| {
                    let calls: i64 = r.get(0)?;
                    let pt: i64 = r.get(1)?;
                    let ct: i64 = r.get(2)?;
                    let cost: f64 = r.get(3)?;
                    let errs: Option<i64> = r.get(4)?;
                    Ok(json!({
                        "calls": calls,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cost_usd": (cost * 1e6).round() / 1e6,
                        "errors": errs.unwrap_or(0),
                    }))
                },
            )
            .unwrap_or_else(|_| json!({"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "errors": 0}));

        let group_by = |col: &str| -> Vec<Value> {
            let q = format!(
                "SELECT COALESCE({col}, 'global'), COUNT(*), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0), ROUND(COALESCE(SUM(cost_usd),0.0), 6) FROM usage_events WHERE {where_sql} GROUP BY COALESCE({col}, 'global') ORDER BY 5 DESC, 2 DESC LIMIT 30"
            );
            let mut stmt = match c.prepare(&q) {
                Ok(s) => s,
                Err(_) => return vec![],
            };
            stmt.query_map(params_from_iter(pvals.iter()), |r| {
                Ok(json!({
                    "grp": r.get::<_, String>(0)?,
                    "calls": r.get::<_, i64>(1)?,
                    "prompt_tokens": r.get::<_, i64>(2)?,
                    "completion_tokens": r.get::<_, i64>(3)?,
                    "cost_usd": r.get::<_, f64>(4)?,
                }))
            })
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
        };

        let by_hub = group_by("hub");
        let by_session = group_by("session_id");
        let by_operation = group_by("operation");
        let by_model = group_by("model");
        let by_day = group_by("date_ymd");
        drop(c);

        json!({
            "window_days": days.max(1),
            "hub_filter": hub,
            "session_filter": session_id,
            "totals": totals,
            "budget": self.budget_status(None, hub),
            "by_hub": by_hub,
            "by_session": by_session,
            "by_operation": by_operation,
            "by_model": by_model,
            "by_day": by_day,
        })
    }

    // ------------------------------------------------------------------
    // Storage-Agnostic Media Assets (Option 1 Pluggable MediaAdapter)
    // ------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn register_media(
        &self,
        asset_id: Option<&str>,
        primary_uri: Option<&str>,
        local_path: Option<&Path>,
        raw_bytes: Option<&[u8]>,
        ingest_to_blob: bool,
        thumb_uri: &str,
        mirrors: &[String],
        hub: Option<&str>,
        profile_id: &str,
        modality: &str,
        mime_type: &str,
        width: Option<i64>,
        height: Option<i64>,
        duration_ms: Option<i64>,
        provenance: &str,
        metadata: &Value,
        visual_item_id: Option<&str>,
    ) -> Result<MediaAsset> {
        let mut sha = String::new();
        let mut n_bytes: i64 = 0;
        let mut mirror_list: Vec<String> = mirrors
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut uri = primary_uri.unwrap_or("").trim().to_string();

        if let Some(bytes) = raw_bytes {
            sha = hex::encode(Sha256::digest(bytes));
            n_bytes = bytes.len() as i64;
            let bref = self.blobs.put_bytes(bytes)?;
            if uri.is_empty() {
                uri = bref;
            } else if bref != uri && !mirror_list.contains(&bref) {
                mirror_list.push(bref);
            }
        } else if let Some(p) = local_path {
            if p.exists() && p.is_file() {
                let bytes = fs::read(p)?;
                sha = hex::encode(Sha256::digest(&bytes));
                n_bytes = bytes.len() as i64;
                if ingest_to_blob || uri.is_empty() {
                    let bref = self.blobs.put_bytes(&bytes)?;
                    if uri.is_empty() {
                        uri = bref;
                    } else if bref != uri && !mirror_list.contains(&bref) {
                        mirror_list.push(bref);
                    }
                } else {
                    let furi = format!(
                        "file://{}",
                        p.canonicalize()
                            .unwrap_or_else(|_| p.to_path_buf())
                            .display()
                    );
                    if furi != uri && !mirror_list.contains(&furi) {
                        mirror_list.push(furi);
                    }
                }
            } else if uri.is_empty() {
                uri = format!("file://{}", p.display());
            }
        }

        if uri.is_empty() {
            return Err(anyhow!(
                "register_media requires primary_uri, local_path, or raw_bytes"
            ));
        }
        if sha.is_empty()
            && let Some(h) = uri.strip_prefix("blob:sha256:")
        {
            sha = h.trim().to_string();
        }
        let aid = asset_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if sha.len() >= 16 {
                    format!("media:{}", &sha[..16])
                } else {
                    format!("media:{}", &hex::encode(Sha1::digest(uri.as_bytes()))[..16])
                }
            });
        let backend = detect_storage_backend(&uri).to_string();
        let now = utc_now_iso();

        {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let prev: Option<(String, String)> = c
                .query_row(
                    "SELECT created_at, mirrors_json FROM media_assets WHERE asset_id = ?1",
                    params![aid],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .ok();
            let created = prev
                .as_ref()
                .map(|(x, _)| x.clone())
                .unwrap_or_else(|| now.clone());
            if let Some((_, mj)) = prev
                && let Ok(pm) = serde_json::from_str::<Vec<String>>(&mj)
            {
                for m in pm {
                    if m != uri && !mirror_list.contains(&m) {
                        mirror_list.push(m);
                    }
                }
            }
            c.execute(
                r#"
                INSERT OR REPLACE INTO media_assets(
                    asset_id, sha256, hub, profile_id, modality, mime_type, bytes,
                    width, height, duration_ms, storage_backend, primary_uri, thumb_uri,
                    mirrors_json, provenance, metadata_json, created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
                "#,
                params![
                    aid,
                    sha,
                    hub,
                    profile_id,
                    modality,
                    mime_type,
                    n_bytes,
                    width,
                    height,
                    duration_ms,
                    backend,
                    uri,
                    thumb_uri,
                    serde_json::to_string(&mirror_list)?,
                    provenance,
                    metadata.to_string(),
                    created,
                    now,
                ],
            )?;
            if let Some(vid) = visual_item_id {
                c.execute(
                    "UPDATE visual_items SET blob_ref = ?1 WHERE id = ?2",
                    params![format!("asset:{aid}"), vid],
                )?;
            }
        }
        self.log_change(
            &format!("media:{aid}"),
            "register",
            json!({"backend": backend, "primary_uri": uri}),
            "system",
            "",
        );
        self.get_media(&aid)
            .ok_or_else(|| anyhow!("failed reading registered media"))
    }

    pub fn attach_media_mirror(
        &self,
        asset_id: Option<&str>,
        sha256: Option<&str>,
        uri: &str,
        promote_primary: bool,
        thumb_uri: Option<&str>,
    ) -> Result<MediaAsset> {
        let new_uri = uri.trim();
        if new_uri.is_empty() {
            return Err(anyhow!("uri is required"));
        }
        let existing = if let Some(aid) = asset_id.filter(|s| !s.is_empty()) {
            self.get_media(aid)
        } else if let Some(sha) = sha256.filter(|s| !s.is_empty()) {
            self.list_media(None, None, None, Some(sha), 1)
                .into_iter()
                .next()
        } else {
            return Err(anyhow!("asset_id or sha256 is required"));
        }
        .ok_or_else(|| anyhow!("media asset not found"))?;

        let mut mirrors = existing.mirrors.clone();
        let (new_primary, new_backend) = if promote_primary {
            if !existing.primary_uri.is_empty()
                && existing.primary_uri != new_uri
                && !mirrors.contains(&existing.primary_uri)
            {
                mirrors.insert(0, existing.primary_uri.clone());
            }
            mirrors.retain(|m| m != new_uri);
            (
                new_uri.to_string(),
                detect_storage_backend(new_uri).to_string(),
            )
        } else {
            if new_uri != existing.primary_uri && !mirrors.contains(&new_uri.to_string()) {
                mirrors.push(new_uri.to_string());
            }
            (
                existing.primary_uri.clone(),
                existing.storage_backend.clone(),
            )
        };
        let new_thumb = thumb_uri.unwrap_or(&existing.thumb_uri).to_string();
        {
            let c = self
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute(
                "UPDATE media_assets SET storage_backend=?1, primary_uri=?2, thumb_uri=?3, mirrors_json=?4, updated_at=?5 WHERE asset_id=?6",
                params![new_backend, new_primary, new_thumb, serde_json::to_string(&mirrors)?, utc_now_iso(), existing.asset_id],
            )?;
        }
        self.log_change(
            &format!("media:{}", existing.asset_id),
            "attach_mirror",
            json!({"uri": new_uri, "promote_primary": promote_primary}),
            "system",
            "",
        );
        self.get_media(&existing.asset_id)
            .ok_or_else(|| anyhow!("media vanished"))
    }

    fn row_to_media(r: &rusqlite::Row<'_>) -> rusqlite::Result<MediaAsset> {
        Ok(MediaAsset {
            asset_id: r.get(0)?,
            sha256: r.get(1)?,
            hub: r.get(2)?,
            profile_id: r.get(3)?,
            modality: r.get(4)?,
            mime_type: r.get(5)?,
            bytes: r.get(6)?,
            width: r.get(7)?,
            height: r.get(8)?,
            duration_ms: r.get(9)?,
            storage_backend: r.get(10)?,
            primary_uri: r.get(11)?,
            thumb_uri: r.get(12)?,
            mirrors: serde_json::from_str(&r.get::<_, String>(13)?).unwrap_or_default(),
            provenance: r.get(14)?,
            metadata: serde_json::from_str(&r.get::<_, String>(15)?).unwrap_or_else(|_| json!({})),
            created_at: r.get(16)?,
            updated_at: r.get(17)?,
        })
    }

    pub fn get_media(&self, asset_id: &str) -> Option<MediaAsset> {
        let aid = asset_id.strip_prefix("asset:").unwrap_or(asset_id);
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row(
            "SELECT asset_id, sha256, hub, profile_id, modality, mime_type, bytes, width, height, duration_ms, storage_backend, primary_uri, thumb_uri, mirrors_json, provenance, metadata_json, created_at, updated_at FROM media_assets WHERE asset_id = ?1",
            params![aid],
            Self::row_to_media,
        )
        .ok()
    }

    pub fn list_media(
        &self,
        hub: Option<&str>,
        profile_id: Option<&str>,
        modality: Option<&str>,
        sha256: Option<&str>,
        limit: usize,
    ) -> Vec<MediaAsset> {
        let mut clauses = vec!["1=1".to_string()];
        let mut pvals: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(h) = hub {
            pvals.push(rusqlite::types::Value::Text(h.to_string()));
            clauses.push(format!("(hub IS NULL OR hub = ?{})", pvals.len()));
        }
        if let Some(p) = profile_id.filter(|s| !s.is_empty()) {
            pvals.push(rusqlite::types::Value::Text(p.to_string()));
            clauses.push(format!("profile_id = ?{}", pvals.len()));
        }
        if let Some(m) = modality.filter(|s| !s.is_empty()) {
            pvals.push(rusqlite::types::Value::Text(m.to_string()));
            clauses.push(format!("modality = ?{}", pvals.len()));
        }
        if let Some(s) = sha256.filter(|s| !s.is_empty()) {
            pvals.push(rusqlite::types::Value::Text(s.to_string()));
            clauses.push(format!("sha256 = ?{}", pvals.len()));
        }
        pvals.push(rusqlite::types::Value::Integer(limit.clamp(1, 500) as i64));
        let sql = format!(
            "SELECT asset_id, sha256, hub, profile_id, modality, mime_type, bytes, width, height, duration_ms, storage_backend, primary_uri, thumb_uri, mirrors_json, provenance, metadata_json, created_at, updated_at FROM media_assets WHERE {} ORDER BY updated_at DESC LIMIT ?{}",
            clauses.join(" AND "),
            pvals.len()
        );
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = match c.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        stmt.query_map(params_from_iter(pvals.iter()), Self::row_to_media)
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }

    pub fn resolve_media(&self, asset_id: &str, server_base_url: &str) -> Option<ResolvedMedia> {
        let asset = self.get_media(asset_id)?;
        let mut cands = vec![asset.primary_uri.clone()];
        cands.extend(asset.mirrors.iter().cloned());
        let resolved_all: Vec<ResolvedUri> = cands
            .into_iter()
            .filter(|u| !u.is_empty())
            .map(|u| resolve_uri(&u, server_base_url, |r| self.blobs.resolve_path(r)))
            .collect();
        let best = resolved_all
            .iter()
            .find(|r| r.reachable)
            .cloned()
            .or_else(|| resolved_all.first().cloned());
        let thumb = if asset.thumb_uri.is_empty() {
            None
        } else {
            Some(resolve_uri(&asset.thumb_uri, server_base_url, |r| {
                self.blobs.resolve_path(r)
            }))
        };
        Some(ResolvedMedia {
            asset,
            best,
            thumb,
            all_candidates: resolved_all,
        })
    }

    /// Permanently delete a document and its indexed chunks and entity links.
    /// SQLite triggers keep `docs_fts` and `docs_trigram` synchronized automatically.
    pub fn delete_doc(&self, doc_id: &str) -> Result<bool> {
        let mut c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tx = c.transaction()?;
        tx.execute("DELETE FROM chunks WHERE doc_id = ?1", params![doc_id])?;
        tx.execute("DELETE FROM doc_entities WHERE doc_id = ?1", params![doc_id])?;
        let deleted = tx.execute("DELETE FROM docs WHERE doc_id = ?1", params![doc_id])?;
        tx.commit()?;
        Ok(deleted > 0)
    }

    pub fn get_doc(&self, doc_id: &str) -> Option<Value> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row(
            "SELECT id, doc_id, profile_id, hub, source_type, channel, title, doc_date, author, n_chars, content, metadata_json, sig, blob_ref, created_at FROM docs WHERE doc_id = ?1",
            params![doc_id],
            |r| {
                let meta_str: String = r.get(11)?;
                let meta: Value = serde_json::from_str(&meta_str).unwrap_or_else(|_| json!({}));
                Ok(json!({
                    "id": r.get::<_, i64>(0)?,
                    "doc_id": r.get::<_, String>(1)?,
                    "profile_id": r.get::<_, String>(2)?,
                    "hub": r.get::<_, Option<String>>(3)?,
                    "source_type": r.get::<_, String>(4)?,
                    "channel": r.get::<_, String>(5)?,
                    "title": r.get::<_, String>(6)?,
                    "doc_date": r.get::<_, Option<String>>(7)?,
                    "author": r.get::<_, String>(8)?,
                    "n_chars": r.get::<_, i64>(9)?,
                    "content": r.get::<_, String>(10)?,
                    "metadata": meta,
                    "sig": r.get::<_, String>(12)?,
                    "blob_ref": r.get::<_, Option<String>>(13)?,
                    "created_at": r.get::<_, f64>(14)?,
                }))
            },
        )
        .ok()
    }

    pub fn list_visual_items(&self, profile_id: &str, include_superseded: bool) -> Vec<Value> {
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sql = if include_superseded {
            "SELECT id, profile_id, modality, domain, path, blob_ref, verdict, note, date_ymd, active, superseded, superseded_at, superseded_by, supersession_reason, provenance_json, tags_json FROM visual_items WHERE profile_id = ?1 ORDER BY date_ymd DESC, id ASC"
        } else {
            "SELECT id, profile_id, modality, domain, path, blob_ref, verdict, note, date_ymd, active, superseded, superseded_at, superseded_by, supersession_reason, provenance_json, tags_json FROM visual_items WHERE profile_id = ?1 AND active = 1 ORDER BY date_ymd DESC, id ASC"
        };
        let rows = query_rows(&c, sql, params![profile_id], |r| {
            let prov: Value =
                serde_json::from_str(&r.get::<_, String>(14)?).unwrap_or_else(|_| json!({}));
            let tags: Value =
                serde_json::from_str(&r.get::<_, String>(15)?).unwrap_or_else(|_| json!([]));
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "profile_id": r.get::<_, String>(1)?,
                "modality": r.get::<_, String>(2)?,
                "domain": r.get::<_, String>(3)?,
                "path": r.get::<_, String>(4)?,
                "blob_ref": r.get::<_, Option<String>>(5)?,
                "verdict": r.get::<_, String>(6)?,
                "note": r.get::<_, String>(7)?,
                "date": r.get::<_, String>(8)?,
                "active": r.get::<_, i64>(9)? != 0,
                "superseded": r.get::<_, i64>(10)? != 0,
                "superseded_at": r.get::<_, Option<String>>(11)?,
                "superseded_by": r.get::<_, Option<String>>(12)?,
                "supersession_reason": r.get::<_, Option<String>>(13)?,
                "provenance": prov,
                "tags": tags,
            }))
        });
        rows_or_empty("list_visual_items", rows)
    }

    pub fn list_tickets(
        &self,
        hub: Option<&str>,
        profile_id: Option<&str>,
        folder: Option<&str>,
        state: Option<&str>,
        limit: usize,
    ) -> Vec<Value> {
        let mut clauses = vec!["1=1".to_string()];
        let mut dyn_params: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(h) = hub {
            clauses.push(format!("(hub IS NULL OR hub = ?{})", dyn_params.len() + 1));
            dyn_params.push(Box::new(h.to_string()));
        }
        if let Some(p) = profile_id
            && !p.is_empty()
            && p != "global"
        {
            clauses.push(format!(
                "(profile_id = ?{} OR profile_id = 'global')",
                dyn_params.len() + 1
            ));
            dyn_params.push(Box::new(p.to_string()));
        }
        if let Some(f) = folder
            && !f.is_empty()
        {
            clauses.push(format!(
                "(folder = '' OR folder = ?{})",
                dyn_params.len() + 1
            ));
            dyn_params.push(Box::new(f.to_string()));
        }
        if let Some(s) = state
            && !s.is_empty()
        {
            clauses.push(format!("state = ?{}", dyn_params.len() + 1));
            dyn_params.push(Box::new(s.to_string()));
        }
        let lim_idx = dyn_params.len() + 1;
        dyn_params.push(Box::new(limit as i64));
        let sql = format!(
            "SELECT id, profile_id, hub, folder, title, state, owner, version, eta, deliverable_refs_json, notes, updated_at FROM tickets WHERE {} ORDER BY updated_at DESC LIMIT ?{}",
            clauses.join(" AND "),
            lim_idx
        );
        let refs: Vec<&dyn rusqlite::ToSql> = dyn_params.iter().map(|b| b.as_ref()).collect();
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rows = query_rows(&c, &sql, params_from_iter(refs), |r| {
            let refs_str: String = r.get(9)?;
            let dels: Value = serde_json::from_str(&refs_str).unwrap_or_else(|_| json!([]));
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "profile_id": r.get::<_, String>(1)?,
                "hub": r.get::<_, Option<String>>(2)?,
                "folder": r.get::<_, String>(3)?,
                "title": r.get::<_, String>(4)?,
                "state": r.get::<_, String>(5)?,
                "owner": r.get::<_, String>(6)?,
                "version": r.get::<_, String>(7)?,
                "eta": r.get::<_, String>(8)?,
                "deliverable_refs_json": refs_str,
                "deliverable_refs": dels,
                "notes": r.get::<_, String>(10)?,
                "updated_at": r.get::<_, String>(11)?,
            }))
        });
        rows_or_empty("list_tickets", rows)
    }

    pub fn list_precedents(
        &self,
        hub: Option<&str>,
        profile_id: Option<&str>,
        limit: usize,
    ) -> Vec<Value> {
        let mut clauses = vec!["status = 'active'".to_string()];
        let mut dyn_params: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(h) = hub {
            clauses.push(format!("(hub IS NULL OR hub = ?{})", dyn_params.len() + 1));
            dyn_params.push(Box::new(h.to_string()));
        }
        if let Some(p) = profile_id
            && !p.is_empty()
            && p != "global"
        {
            clauses.push(format!(
                "(profile_id = ?{} OR profile_id = 'global' OR profile_id = 'owner-core')",
                dyn_params.len() + 1
            ));
            dyn_params.push(Box::new(p.to_string()));
        }
        let lim_idx = dyn_params.len() + 1;
        dyn_params.push(Box::new(limit as i64));
        let sql = format!(
            "SELECT id, profile_id, hub, folder, kind, author, rule, context, choice, tags_json, source_ref, status, ts FROM precedents WHERE {} ORDER BY ts DESC LIMIT ?{}",
            clauses.join(" AND "),
            lim_idx
        );
        let refs: Vec<&dyn rusqlite::ToSql> = dyn_params.iter().map(|b| b.as_ref()).collect();
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rows = query_rows(&c, &sql, params_from_iter(refs), |r| {
            let tags_s: String = r.get(9)?;
            let tags: Value = serde_json::from_str(&tags_s).unwrap_or_else(|_| json!([]));
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "profile_id": r.get::<_, String>(1)?,
                "hub": r.get::<_, Option<String>>(2)?,
                "folder": r.get::<_, String>(3)?,
                "kind": r.get::<_, String>(4)?,
                "author": r.get::<_, String>(5)?,
                "rule": r.get::<_, String>(6)?,
                "context": r.get::<_, String>(7)?,
                "choice": r.get::<_, String>(8)?,
                "tags_json": tags_s,
                "tags": tags,
                "source_ref": r.get::<_, String>(10)?,
                "status": r.get::<_, String>(11)?,
                "ts": r.get::<_, f64>(12)?,
            }))
        });
        rows_or_empty("list_precedents", rows)
    }

    pub fn stats(&self) -> HashMap<String, i64> {
        let tables = [
            "profiles",
            "docs",
            "chunks",
            "entities",
            "entity_aliases",
            "entity_facts",
            "doc_entities",
            "site_pages",
            "precedents",
            "visual_items",
            "media_assets",
            "tickets",
            "snapshots",
            "changelog",
            "usage_events",
        ];
        let c = self
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = HashMap::new();
        for t in tables {
            let cnt: i64 = c
                .query_row(&format!("SELECT COUNT(*) FROM {t}"), [], |r| r.get(0))
                .unwrap_or(0);
            out.insert(t.to_string(), cnt);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::{TempDir, tempdir};

    fn walled_store() -> Result<(TempDir, UnifiedMemoryStore)> {
        let td = tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        for (id, profile, hub) in [
            ("a", "p-a", Some("hub-a")),
            ("b", "p-b", Some("hub-b")),
            ("shared", "global", None),
        ] {
            store.add_doc(
                &DocInput {
                    doc_id: id.to_string(),
                    content: format!("walnut note for {id}"),
                    title: format!("Doc {id}"),
                    profile_id: profile.to_string(),
                    hub: hub.map(str::to_string),
                    source_type: "note".to_string(),
                    channel: String::new(),
                    doc_date: None,
                    author: String::new(),
                    meta: json!({}),
                    blob_ref: None,
                },
                true,
                None,
            )?;
        }
        store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .execute_batch(
                "INSERT INTO entries(session_id, entry_id, seq, ts, role, kind, text)
                 VALUES ('s', 'e', 1, 1, 'user', 'text', 'private transcript walnut');",
            )?;
        Ok((td, store))
    }

    fn sql(
        store: &UnifiedMemoryStore,
        query: &str,
        hub: Option<&str>,
        profiles: Option<&[String]>,
    ) -> SqlResult {
        store.run_readonly_sql(query, hub, profiles, 100, 100_000, 5_000)
    }

    fn column(result: &SqlResult, name: &str) -> Vec<String> {
        assert!(result.ok, "{:?}", result.error);
        result
            .rows
            .iter()
            .filter_map(|row| row.get(name)?.as_str().map(str::to_string))
            .collect()
    }

    #[test]
    fn restricted_sql_sees_only_permitted_rows() -> Result<()> {
        let (_td, store) = walled_store()?;
        let q = "SELECT doc_id FROM docs ORDER BY doc_id";
        assert_eq!(
            column(&sql(&store, q, Some("hub-a"), None), "doc_id"),
            ["a", "shared"]
        );
        let only_b = ["p-b".to_string()];
        assert_eq!(
            column(&sql(&store, q, None, Some(&only_b)), "doc_id"),
            ["b"]
        );
        assert!(column(&sql(&store, q, Some("hub-a"), Some(&only_b)), "doc_id").is_empty());
        assert!(column(&sql(&store, q, None, Some(&[])), "doc_id").is_empty());
        // A quote in the hub name stays data.
        assert_eq!(
            column(&sql(&store, q, Some("x' OR '1'='1"), None), "doc_id"),
            ["shared"]
        );
        // Aliases, joins, subqueries and ordinary CTEs go through the same views.
        let joined = "WITH mine AS (SELECT doc_id FROM docs) SELECT DISTINCT m.doc_id AS doc_id \
                      FROM mine m JOIN chunks c ON c.doc_id = m.doc_id \
                      WHERE m.doc_id IN (SELECT doc_id FROM docs) ORDER BY 1";
        assert_eq!(
            column(&sql(&store, joined, Some("hub-a"), None), "doc_id"),
            ["a", "shared"]
        );
        for table in WALLED_TABLES {
            let r = sql(
                &store,
                &format!("SELECT COUNT(*) AS n FROM {table}"),
                Some("hub-a"),
                Some(&only_b),
            );
            assert!(r.ok, "{table}: {:?}", r.error);
        }
        Ok(())
    }

    #[test]
    fn using_and_natural_joins_cannot_probe_hidden_profiles() -> anyhow::Result<()> {
        let (_dir, store) = walled_store()?;
        store.add_doc(
            &DocInput {
                doc_id: "d-sec".to_string(),
                content: "walnut merger price is 42".to_string(),
                title: "Secret B".to_string(),
                profile_id: "p-b".to_string(),
                hub: None,
                source_type: "note".to_string(),
                channel: String::new(),
                doc_date: None,
                author: String::new(),
                meta: json!({}),
                blob_ref: None,
            },
            true,
            None,
        )?;
        let scope = vec!["p-a".to_string()];
        for probe in [
            "WITH RECURSIVE i(x) AS (SELECT 0 UNION ALL SELECT x+1 FROM i WHERE x<100), g(content,x) AS (SELECT 'walnut merger price is '||x, x FROM i) SELECT x FROM g JOIN main.docs USING(content)",
            "SELECT * FROM docs NATURAL JOIN main.docs",
            "SELECT * FROM docs JOIN \"main\".docs USING(content)",
            "SELECT * FROM main.docs",
        ] {
            let res = store.run_readonly_sql(probe, None, Some(&scope), 50, 50_000, 1000);
            assert!(!res.ok, "probe must fail closed: {probe} -> {res:?}");
        }
        let ok = store.run_readonly_sql(
            "SELECT 'using natural main.docs' AS txt",
            None,
            Some(&scope),
            10,
            50_000,
            1000,
        );
        assert!(ok.ok, "literal text query must succeed: {ok:?}");
        Ok(())
    }

    #[test]
    fn costly_sql_functions_fail_fast_within_limits() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let started = Instant::now();
        let r1 = store.run_readonly_sql(
            "SELECT instr(zeroblob(3000000), zeroblob(1500000)||x'01')",
            None,
            None,
            10,
            50_000,
            1000,
        );
        assert!(!r1.ok, "large instr must be rejected: {r1:?}");
        let r2 = store.run_readonly_sql(
            "SELECT length(hex(zeroblob(400000000)))",
            None,
            None,
            10,
            50_000,
            1000,
        );
        assert!(!r2.ok, "large hex(zeroblob) must be rejected: {r2:?}");
        // Round 2 gatekeeper probes: jsonb_group_array, 100 wide columns, and 1,400 instr calls
        let r3 = store.run_readonly_sql(
            "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t WHERE x<200) SELECT length(jsonb_group_array(zeroblob(10000))) FROM t",
            None,
            None,
            10,
            50_000,
            1000,
        );
        assert!(!r3.ok, "jsonb_group_array must be refused: {r3:?}");
        let wide_cols = (0..100)
            .map(|k| format!("hex(zeroblob(10000)) AS c{k}"))
            .collect::<Vec<_>>()
            .join(",");
        let r4 =
            store.run_readonly_sql(&format!("SELECT {wide_cols}"), None, None, 10, 50_000, 1000);
        assert!(
            !r4.ok,
            "100 wide columns must exceed column/budget limit: {r4:?}"
        );
        let many_instr = (0..120)
            .map(|_| "instr('abcdef', 'z')")
            .collect::<Vec<_>>()
            .join("+");
        let r5 = store.run_readonly_sql(
            &format!("SELECT {many_instr}"),
            None,
            None,
            10,
            50_000,
            1000,
        );
        assert!(
            !r5.ok,
            "excessive costly instr calls must be refused: {r5:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "costly DoS probes must fail fast, took {:?}",
            started.elapsed()
        );
        Ok(())
    }

    #[test]
    fn empty_profile_list_yields_zero_rows_not_an_error() -> Result<()> {
        let (_td, store) = walled_store()?;
        for hub in [None, Some("hub-a")] {
            for table in WALLED_TABLES {
                let r = sql(
                    &store,
                    &format!("SELECT count(*) AS n FROM {table}"),
                    hub,
                    Some(&[]),
                );
                assert!(r.ok, "{table}: {:?}", r.error);
                assert_eq!(r.rows[0]["n"], 0, "{table}");
            }
            let r = sql(&store, "SELECT * FROM docs", hub, Some(&[]));
            assert!(r.ok, "{:?}", r.error);
            assert_eq!(r.row_count, 0);
        }
        Ok(())
    }

    #[test]
    fn json_table_functions_work_with_and_without_a_wall() -> Result<()> {
        let (_td, store) = walled_store()?;
        for hub in [None, Some("hub-a")] {
            for function in ["json_each", "json_tree"] {
                let q = format!(
                    "SELECT value AS v FROM {function}('[\"x\",\"y\"]') WHERE atom IS NOT NULL"
                );
                assert_eq!(column(&sql(&store, &q, hub, None), "v"), ["x", "y"]);
                let q = format!("SELECT count(*) AS n FROM {function}('[]')");
                assert!(sql(&store, &q, hub, None).ok);
            }
        }
        let q = "WITH json_each AS (SELECT * FROM main.docs) SELECT * FROM json_each";
        assert!(!sql(&store, q, Some("hub-a"), None).ok);
        Ok(())
    }

    #[test]
    fn restricted_sql_denies_everything_outside_the_wall() -> Result<()> {
        let (_td, store) = walled_store()?;
        let profiles = ["p-a".to_string()];
        for query in [
            "SELECT text FROM entries",
            "SELECT COUNT(*) FROM entries",
            "SELECT 1 FROM entries",
            "SELECT * FROM sessions",
            "SELECT * FROM segments",
            "SELECT * FROM entries_fts WHERE entries_fts MATCH 'walnut'",
            "SELECT * FROM docs_fts WHERE docs_fts MATCH 'walnut'",
            "SELECT * FROM profiles",
            "SELECT * FROM sqlite_master",
            "SELECT * FROM temp.sqlite_master",
            "SELECT * FROM sqlite_temp_master",
            "SELECT * FROM pragma_table_info('docs')",
            "SELECT * FROM main.docs",
            "SELECT COUNT(*) FROM main.docs",
            "SELECT * FROM \"main\".\"docs\"",
            "SELECT doc_id FROM docs UNION SELECT doc_id FROM main.docs",
            "SELECT (SELECT text FROM entries) FROM docs",
            "WITH docs AS (SELECT * FROM main.docs) SELECT * FROM docs",
            "WITH x AS (SELECT * FROM main.docs) SELECT * FROM x",
            "WITH docs AS (SELECT * FROM entries) SELECT * FROM docs",
            "WITH entries AS (SELECT * FROM main.entries) SELECT * FROM entries",
        ] {
            for (hub, allowed) in [
                (Some("hub-a"), None),
                (None, Some(profiles.as_slice())),
                (Some("hub-a"), Some(profiles.as_slice())),
            ] {
                let r = sql(&store, query, hub, allowed);
                assert!(!r.ok, "allowed: {query}");
                assert!(r.rows.is_empty(), "leaked rows: {query}");
                let error = r.error.unwrap_or_default();
                assert!(
                    error.contains("prohibited")
                        || error.contains("not authorized")
                        // FTS5 is denied while it opens its own shadow tables.
                        || (query.contains("_fts") && error.contains("vtable constructor failed")),
                    "{query} failed for another reason: {error}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn unrestricted_sql_reads_plain_tables_and_fts_but_never_writes() -> Result<()> {
        let (_td, store) = walled_store()?;
        let plain = sql(
            &store,
            "SELECT doc_id FROM docs ORDER BY doc_id;",
            None,
            None,
        );
        assert_eq!(column(&plain, "doc_id"), ["a", "b", "shared"]);
        let fts = "SELECT d.doc_id AS doc_id FROM docs_fts JOIN docs d ON d.id = docs_fts.rowid \
                   WHERE docs_fts MATCH 'walnut' ORDER BY 1";
        assert_eq!(
            column(&sql(&store, fts, None, None), "doc_id"),
            ["a", "b", "shared"]
        );
        for query in [
            "DELETE FROM docs",
            "WITH x AS (SELECT 1) DELETE FROM docs",
            "PRAGMA table_info(docs)",
            "SELECT 1; DROP TABLE docs",
            "",
        ] {
            assert!(!sql(&store, query, None, None).ok, "allowed: {query}");
        }
        assert_eq!(store.stats()["docs"], 3);
        Ok(())
    }

    #[test]
    fn runaway_recursive_cte_is_stopped_by_the_timeout() -> Result<()> {
        let (_td, store) = walled_store()?;
        // The wall refuses `COUNT(*)` over a CTE, so read a column.
        let q =
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT MAX(x) FROM n";
        for hub in [None, Some("hub-a")] {
            let started = Instant::now();
            let r = store.run_readonly_sql(q, hub, None, 10, 10_000, 100);
            assert!(!r.ok);
            assert!(
                r.error.as_deref().unwrap_or("").contains("interrupted"),
                "{:?}",
                r.error
            );
            assert!(started.elapsed() < Duration::from_secs(5));
        }
        Ok(())
    }

    #[test]
    fn readonly_sql_interrupts_like_loop_within_deadline() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let sql = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n LIMIT 1000000), a(x) AS MATERIALIZED (SELECT group_concat('a','') FROM (SELECT i FROM n LIMIT 400000)) SELECT sum((x LIKE '%aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab')+i) FROM a,n";
        let started = Instant::now();
        let res = store.run_readonly_sql(sql, None, Some(&["p-a".into()]), 200, 256 * 1024, 500);
        let elapsed = started.elapsed();
        assert!(!res.ok, "LIKE loop must be interrupted or rejected");
        assert!(
            elapsed < Duration::from_millis(2000),
            "LIKE loop overran 500ms deadline: {:?}",
            elapsed
        );
        Ok(())
    }
}
