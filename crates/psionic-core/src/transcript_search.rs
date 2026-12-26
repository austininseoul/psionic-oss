use crate::error::{Error, Result};
use crate::sql_wall::{
    MAX_VALUE_BYTES, SchemaNames, apply_pre_wall_pragmas, apply_readonly_limits,
    compute_value_limit, costly_function_cap, is_function_allowed, is_json_table,
    reject_wall_bypass_syntax,
};
use crate::transcript_chain::{LINE_MAX, read_line_capped};
use crate::transcript_text::{fts_query, fts_words, parse_iso_ms, scrub_secrets, snippet_of};
use regex::Regex;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::limits::Limit;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, TransactionBehavior, params, types::ValueRef,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant, UNIX_EPOCH};

const ENTRY_TEXT_MAX_BYTES: usize = 32 * 1024;
const TOOL_ARGS_MAX_CHARS: usize = 4_000;
const BASE64_SKIP_MIN_BYTES: usize = 4 * 1024;
const SQL_DEFAULT_TIMEOUT_MS: u64 = 2_000;
const SQL_MAX_TIMEOUT_MS: u64 = 5_000;
const SQL_DEFAULT_MAX_ROWS: usize = 200;
const SQL_MAX_ROWS: usize = 200;
const SQL_MAX_PAYLOAD_BYTES: usize = 128 * 1024;
const DEFAULT_MAX_BYTES_PER_TICK: u64 = 8 * 1024 * 1024;

use crate::rx::re;

static SESSION_FILE_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"_([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.jsonl$")
});
static BLOB_REF_RE: LazyLock<Regex> = LazyLock::new(|| re(r"blob:sha256:([0-9a-f]{64})"));
static BASE64_RUN_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z0-9+/=]{4096,}"));
static RESTRICTED_SQL_QUALIFIER_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)\b(?:main|temp|ro)\s*\.|\b_allowed\b"));

pub fn transcript_search_db_path(state_dir: &Path) -> PathBuf {
    state_dir.join("psionic.db")
}

/// Default hot retention window on local edge nodes (7 days).
pub const EDGE_DEFAULT_RETENTION_DAYS: u32 = 7;
/// Default entry text clip limit on local edge nodes (4 KiB vs 32 KiB on archive-index).
pub const EDGE_ENTRY_TEXT_MAX_BYTES: usize = 4 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptSearchConfig {
    /// Build and maintain the `entries_trigram` FTS5 table (~60% of DB bytes and ~80% of write IOPS).
    pub enable_trigram: bool,
    /// Optional rolling retention window in days; older entries/segments are skipped and prunable.
    pub retention_days: Option<u32>,
    /// Maximum entry text bytes stored in `entries.text`.
    pub max_entry_bytes: usize,
}

impl Default for TranscriptSearchConfig {
    fn default() -> Self {
        Self {
            enable_trigram: true,
            retention_days: None,
            max_entry_bytes: ENTRY_TEXT_MAX_BYTES,
        }
    }
}

impl TranscriptSearchConfig {
    /// Laptop/edge configuration: 7-day rolling FTS5 window, no trigram table, 4 KiB text clip.
    pub fn edge_default() -> Self {
        Self {
            enable_trigram: false,
            retention_days: Some(EDGE_DEFAULT_RETENTION_DAYS),
            max_entry_bytes: EDGE_ENTRY_TEXT_MAX_BYTES,
        }
    }

    /// Remote archive-index configuration: full history + trigram index.
    pub fn archive_default() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptScanCounts {
    pub files_seen: usize,
    pub files_updated: usize,
    pub segments_archived: usize,
    pub entries_added: usize,
    #[serde(default)]
    pub dirs_skipped: usize,
    /// Files that could not be read; the next scan tries them again.
    #[serde(default)]
    pub failed: Vec<ScanFailure>,
}

/// A transcript file or archived segment that [`TranscriptSearchDb::scan_dirs`] could not read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanFailure {
    pub path: String,
    pub error: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptPruneCounts {
    pub entries_deleted: usize,
    pub segments_deleted: usize,
    pub sessions_deleted: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptSearchRequest {
    pub query: String,
    pub mode: String,
    pub captain: Option<String>,
    pub cwd: Option<String>,
    pub since_ms: Option<i64>,
    pub role: Option<String>,
    pub kind: Option<String>,
    pub tool: Option<String>,
    pub session_id: Option<String>,
    pub include_subagents: bool,
    pub limit: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSearchHit {
    pub key: String,
    pub host: String,
    pub session_id: String,
    pub parent_session: Option<String>,
    pub captain: String,
    pub title: String,
    pub cwd: String,
    pub seq: i64,
    pub entry_id: String,
    pub ts: i64,
    pub role: String,
    pub kind: String,
    pub tool: String,
    pub snippet: String,
    pub blob_ref: Option<String>,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSearchResponse {
    pub mode_used: String,
    pub total_entries: i64,
    pub hits: Vec<TranscriptSearchHit>,
    #[serde(default)]
    pub hidden: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionWallRow {
    pub id: String,
    pub host: String,
    pub cwd: String,
    pub parent_session: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptReadEntry {
    pub seq: i64,
    pub entry_id: String,
    pub ts: i64,
    pub role: String,
    pub kind: String,
    pub tool: String,
    pub text: String,
    pub blob_ref: Option<String>,
    pub segment_idx: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptReadResponse {
    pub session_id: String,
    pub host: String,
    pub title: String,
    pub captain: String,
    pub cwd: String,
    pub parent_session: Option<String>,
    pub total_entries: i64,
    pub entries: Vec<TranscriptReadEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSqlResponse {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub truncated: bool,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone)]
struct SegmentCursor {
    path: String,
    session_id: String,
    segment_idx: i64,
    inode: i64,
    byte_offset: i64,
    size: i64,
    mtime: i64,
    finalized: i64,
}

#[derive(Debug, Default)]
struct ActiveHeader {
    id: Option<String>,
    cwd: String,
    title: String,
    started: i64,
    segment: i64,
    prev_segment: Option<String>,
    parent_session: Option<String>,
}

struct ExtractedEntry {
    entry_id: String,
    ts: i64,
    role: String,
    kind: String,
    tool: String,
    text: String,
    blob_ref: Option<String>,
    title_update: Option<String>,
    cwd_update: Option<String>,
    started_update: Option<i64>,
}

pub struct TranscriptSearchDb {
    conn: Connection,
    config: TranscriptSearchConfig,
}

impl TranscriptSearchDb {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_config(path, TranscriptSearchConfig::default())
    }

    pub fn open_with_config(path: &Path, config: TranscriptSearchConfig) -> Result<Self> {
        create_private_db(path)?;
        let conn = Connection::open(path)?;
        Self::setup(conn, config)
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::open_in_memory_with_config(TranscriptSearchConfig::default())
    }

    pub fn open_in_memory_with_config(config: TranscriptSearchConfig) -> Result<Self> {
        Self::setup(Connection::open_in_memory()?, config)
    }

    pub fn config(&self) -> &TranscriptSearchConfig {
        &self.config
    }

    fn setup(conn: Connection, config: TranscriptSearchConfig) -> Result<Self> {
        conn.busy_timeout(Duration::from_secs(5))?;
        let has_entries: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'entries'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        if has_entries == 0 {
            let _ = conn.pragma_update(None, "auto_vacuum", "INCREMENTAL");
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let _ = conn.pragma_update(None, "temp_store", "MEMORY");
        let _ = conn.pragma_update(None, "cache_size", -16384i64);
        let _ = conn.pragma_update(None, "mmap_size", 67_108_864i64);
        let _ = conn.pragma_update(None, "wal_autocheckpoint", 2000i64);

        apply_transcript_schema(&conn, config.enable_trigram)?;
        Ok(Self { conn, config })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn total_entries(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM entries", [], |r| r.get(0))?)
    }

    pub fn update_session_metadata(
        &mut self,
        session_id: &str,
        captain: Option<&str>,
        folder: Option<&str>,
    ) -> Result<()> {
        if let Some(c) = captain {
            self.conn.execute(
                "UPDATE sessions SET captain = ?1 WHERE id = ?2",
                params![c, session_id],
            )?;
        }
        if let Some(f) = folder {
            self.conn.execute(
                "UPDATE sessions SET folder = ?1 WHERE id = ?2",
                params![f, session_id],
            )?;
        }
        Ok(())
    }

    /// Prune entries, segments, and empty sessions older than `cutoff_ms` and reclaim free pages.
    pub fn prune_older_than(&mut self, cutoff_ms: i64) -> Result<TranscriptPruneCounts> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let entries_deleted =
            tx.execute("DELETE FROM entries WHERE ts > 0 AND ts < ?1", [cutoff_ms])?;
        let segments_deleted = tx.execute(
            "DELETE FROM segments WHERE mtime > 0 AND mtime < ?1 AND finalized = 1",
            [cutoff_ms],
        )?;
        let sessions_deleted = tx.execute(
            "DELETE FROM sessions
             WHERE updated > 0 AND updated < ?1
               AND NOT EXISTS (SELECT 1 FROM entries e WHERE e.session_id = sessions.id)",
            [cutoff_ms],
        )?;
        tx.commit()?;
        if entries_deleted > 0 {
            // FTS5 deletes append tombstones to *_data until merged or rebuilt.
            let fts_cmd = if entries_deleted >= 100 {
                "rebuild"
            } else {
                "optimize"
            };
            let _ = self.conn.execute(
                &format!("INSERT INTO entries_fts(entries_fts) VALUES('{fts_cmd}')"),
                [],
            );
            if self.config.enable_trigram {
                let _ = self.conn.execute(
                    &format!("INSERT INTO entries_trigram(entries_trigram) VALUES('{fts_cmd}')"),
                    [],
                );
            }
        }
        if entries_deleted > 0 || segments_deleted > 0 || sessions_deleted > 0 {
            let _ = self.conn.execute_batch("PRAGMA incremental_vacuum(1024);");
            let _ = self
                .conn
                .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |_| Ok(()));
        }
        Ok(TranscriptPruneCounts {
            entries_deleted,
            segments_deleted,
            sessions_deleted,
        })
    }

    /// Ingest a compressed `.jsonl.zst` archive directly from bytes (used by `--role archive-index`).
    pub fn ingest_zst_bytes(
        &mut self,
        zst_bytes: &[u8],
        session_id: &str,
        seg_idx: i64,
        host: &str,
        source_key: &str,
        mtime: i64,
    ) -> Result<usize> {
        let decoder = zstd::stream::read::Decoder::new(zst_bytes)?;
        let (extracted, pos) = extract_archived_entries(decoder, 0, self.config.max_entry_bytes)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let added = write_extracted_entries(
            &tx,
            session_id,
            host,
            source_key,
            None,
            &ActiveHeader::default(),
            seg_idx,
            mtime,
            &extracted,
        )?;
        tx.execute(
            "INSERT INTO segments (path, session_id, segment_idx, inode, byte_offset, size, mtime, finalized)
             VALUES (?1, ?2, ?3, 0, ?4, ?5, ?6, 1)
             ON CONFLICT(path) DO UPDATE SET
               session_id = excluded.session_id, segment_idx = excluded.segment_idx,
               byte_offset = excluded.byte_offset, size = excluded.size,
               mtime = excluded.mtime, finalized = 1",
            params![
                source_key,
                session_id,
                seg_idx,
                i64::try_from(pos).unwrap_or(i64::MAX),
                i64::try_from(zst_bytes.len()).unwrap_or(i64::MAX),
                mtime,
            ],
        )?;
        tx.commit()?;
        Ok(added)
    }

    fn load_dir_mtimes(&self) -> Result<HashMap<String, i64>> {
        let mut stmt = self
            .conn
            .prepare("SELECT dir_path, mtime FROM dir_mtimes")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        let mut out = HashMap::new();
        for row in rows {
            let (k, v) = row?;
            out.insert(k, v);
        }
        Ok(out)
    }

    fn save_dir_mtimes(&self, updated: &[(String, i64)]) -> Result<()> {
        if updated.is_empty() {
            return Ok(());
        }
        let mut stmt = self.conn.prepare(
            "INSERT INTO dir_mtimes (dir_path, mtime) VALUES (?1, ?2)
             ON CONFLICT(dir_path) DO UPDATE SET mtime = excluded.mtime",
        )?;
        for (dir_path, mtime) in updated {
            stmt.execute(params![dir_path, mtime])?;
        }
        Ok(())
    }

    /// Index new transcript data below `session_dirs`. A file that cannot be read is listed in
    /// [`TranscriptScanCounts::failed`] and tried again by the next scan; a database error ends the scan.
    pub fn scan_dirs(
        &mut self,
        session_dirs: &[PathBuf],
        host: &str,
        max_bytes_per_file: Option<u64>,
    ) -> Result<TranscriptScanCounts> {
        let mut counts = TranscriptScanCounts::default();
        let known = self.load_segments()?;
        let cached_dirs = self.load_dir_mtimes()?;
        let retention_cutoff_ms = self.config.retention_days.map(|days| {
            let now = std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|d| i64::try_from(d.as_millis()).ok())
                .unwrap_or(0);
            now.saturating_sub(i64::from(days).saturating_mul(86_400_000))
        });

        let (discovered, dirs_skipped, mut dirty_dirs) =
            discover_transcript_files_cached(session_dirs, &cached_dirs, &known);
        counts.files_seen = discovered.len();
        counts.dirs_skipped = dirs_skipped;

        for item in discovered {
            let Ok(meta) = std::fs::metadata(&item.path) else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let path_str = item.path.to_string_lossy().into_owned();
            let mtime = mtime_ms(&meta);
            if let Some(cutoff) = retention_cutoff_ms
                && mtime > 0
                && mtime < cutoff
            {
                continue;
            }
            let size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
            let inode = file_inode(&meta);
            let prior = known.get(&path_str);

            // On OSes without native inode identity (`inode == 0`), never skip on `0 == 0`
            // alone; re-verify the active session header below before treating the file as unchanged.
            if let Some(p) = prior
                && inode != 0
                && p.mtime == mtime
                && p.size == size
                && p.inode == inode
                && p.byte_offset >= size
            {
                continue;
            }

            let header = read_active_header(&item.path);
            let session_id = header.id.clone().unwrap_or_else(|| item.session_id.clone());
            let parent_session = item
                .parent_session
                .clone()
                .or_else(|| header.parent_session.clone());

            let rotated = prior.is_some_and(|p| {
                header.segment > p.segment_idx
                    || (p.inode != 0 && inode != 0 && inode != p.inode)
                    || size < p.byte_offset
            });

            let mut segment_failed = false;
            let seg_dir = segments_dir_for(&item.path);
            if seg_dir.is_dir() {
                let seg_files = list_zst_segments(&seg_dir);
                for (seg_idx, seg_path) in seg_files {
                    let seg_key = seg_path.to_string_lossy().into_owned();
                    if known.get(&seg_key).is_some_and(|s| s.finalized != 0) {
                        continue;
                    }
                    let resume_offset = prior
                        .filter(|p| rotated && p.segment_idx == seg_idx - 1)
                        .and_then(|p| u64::try_from(p.byte_offset).ok())
                        .unwrap_or(0);
                    match self.ingest_zst_segment(
                        &seg_path,
                        &seg_key,
                        &session_id,
                        seg_idx,
                        resume_offset,
                        host,
                        &item.path,
                        parent_session.as_deref(),
                    ) {
                        Ok(added) => {
                            counts.segments_archived += 1;
                            counts.entries_added += added;
                        }
                        Err(Error::Io(e)) => {
                            segment_failed = true;
                            counts.failed.push(ScanFailure {
                                path: seg_key,
                                error: e.to_string(),
                            });
                        }
                        Err(e) => return Err(e),
                    }
                }
            }

            let start_offset = if rotated {
                0u64
            } else {
                prior
                    .and_then(|p| u64::try_from(p.byte_offset).ok())
                    .unwrap_or(0)
            };

            // Archived segments are only visited through their active file, so a failed one keeps that file's
            // cursor stale (mtime 0) for the next scan to come back to it.
            let cursor_mtime = if segment_failed { 0 } else { mtime };
            match self.ingest_active_file(
                &item.path,
                &path_str,
                &session_id,
                &header,
                start_offset,
                max_bytes_per_file,
                inode,
                size,
                mtime,
                cursor_mtime,
                host,
                parent_session.as_deref(),
            ) {
                Ok(added) => {
                    counts.files_updated += 1;
                    counts.entries_added += added;
                }
                Err(Error::Io(e)) => {
                    // The file may have no cursor yet, so its directories must be walked again.
                    dirty_dirs.retain(|(dir, _)| !item.path.starts_with(dir));
                    counts.failed.push(ScanFailure {
                        path: path_str,
                        error: e.to_string(),
                    });
                }
                Err(e) => return Err(e),
            }
        }

        if max_bytes_per_file.is_none() || counts.files_updated == 0 {
            let _ = self.save_dir_mtimes(&dirty_dirs);
        }

        Ok(counts)
    }

    pub fn scan_dirs_background(
        &mut self,
        session_dirs: &[PathBuf],
        host: &str,
    ) -> Result<TranscriptScanCounts> {
        self.scan_dirs(session_dirs, host, Some(DEFAULT_MAX_BYTES_PER_TICK))
    }

    fn load_segments(&self) -> Result<HashMap<String, SegmentCursor>> {
        let mut stmt = self.conn.prepare(
            "SELECT path, session_id, segment_idx, inode, byte_offset, size, mtime, finalized FROM segments",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(SegmentCursor {
                path: r.get(0)?,
                session_id: r.get(1)?,
                segment_idx: r.get(2)?,
                inode: r.get(3)?,
                byte_offset: r.get(4)?,
                size: r.get(5)?,
                mtime: r.get(6)?,
                finalized: r.get(7)?,
            })
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let seg = row?;
            out.insert(seg.path.clone(), seg);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_zst_segment(
        &mut self,
        seg_path: &Path,
        seg_key: &str,
        session_id: &str,
        seg_idx: i64,
        resume_offset: u64,
        host: &str,
        active_file: &Path,
        parent_session: Option<&str>,
    ) -> Result<usize> {
        let f = File::open(seg_path)?;
        let meta = f.metadata()?;
        let seg_size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
        let seg_mtime = mtime_ms(&meta);
        let seg_inode = file_inode(&meta);
        let decoder = zstd::stream::read::Decoder::new(f)?;
        let (extracted, pos) =
            extract_archived_entries(decoder, resume_offset, self.config.max_entry_bytes)?;

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let added = write_extracted_entries(
            &tx,
            session_id,
            host,
            &active_file.to_string_lossy(),
            parent_session,
            &ActiveHeader::default(),
            seg_idx,
            seg_mtime,
            &extracted,
        )?;
        tx.execute(
            "INSERT INTO segments (path, session_id, segment_idx, inode, byte_offset, size, mtime, finalized)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1)
             ON CONFLICT(path) DO UPDATE SET
               session_id = excluded.session_id, segment_idx = excluded.segment_idx,
               inode = excluded.inode, byte_offset = excluded.byte_offset,
               size = excluded.size, mtime = excluded.mtime, finalized = 1",
            params![
                seg_key,
                session_id,
                seg_idx,
                seg_inode,
                i64::try_from(pos).unwrap_or(i64::MAX),
                seg_size,
                seg_mtime,
            ],
        )?;
        tx.commit()?;
        Ok(added)
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_active_file(
        &mut self,
        file: &Path,
        path_str: &str,
        session_id: &str,
        header: &ActiveHeader,
        start_offset: u64,
        max_bytes: Option<u64>,
        inode: i64,
        size: i64,
        mtime: i64,
        cursor_mtime: i64,
        host: &str,
        parent_session: Option<&str>,
    ) -> Result<usize> {
        let mut f = File::open(file)?;
        if start_offset > 0 {
            f.seek(SeekFrom::Start(start_offset))?;
        }
        let mut reader = BufReader::with_capacity(64 * 1024, f);
        let mut pos = start_offset;
        let mut bytes_read = 0u64;
        let mut raw = Vec::new();
        let mut extracted: Vec<(u64, ExtractedEntry)> = Vec::new();

        loop {
            if let Some(cap) = max_bytes
                && bytes_read >= cap
                && !extracted.is_empty()
            {
                break;
            }
            raw.clear();
            let n = reader.read_until(b'\n', &mut raw)?;
            if n == 0 {
                break;
            }
            if raw.last() != Some(&b'\n') {
                break;
            }
            let line_offset = pos;
            pos += n as u64;
            bytes_read += n as u64;
            while matches!(raw.last(), Some(b'\n' | b'\r')) {
                raw.pop();
            }
            if let Some(mut entry) = parse_transcript_entry(&raw, line_offset) {
                clip_entry_text(&mut entry.text, self.config.max_entry_bytes);
                extracted.push((line_offset, entry));
            }
        }

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let added = write_extracted_entries(
            &tx,
            session_id,
            host,
            path_str,
            parent_session,
            header,
            header.segment,
            mtime,
            &extracted,
        )?;
        tx.execute(
            "INSERT INTO segments (path, session_id, segment_idx, inode, byte_offset, size, mtime, finalized)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0)
             ON CONFLICT(path) DO UPDATE SET
               session_id = excluded.session_id, segment_idx = excluded.segment_idx,
               inode = excluded.inode, byte_offset = excluded.byte_offset,
               size = excluded.size, mtime = excluded.mtime, finalized = 0",
            params![
                path_str,
                session_id,
                header.segment,
                inode,
                i64::try_from(pos).unwrap_or(i64::MAX),
                size,
                cursor_mtime,
            ],
        )?;
        tx.commit()?;
        Ok(added)
    }

    /// Return session metadata needed by callers to build the privacy wall's allowed-session set
    /// (`server/transcriptSearch.ts:378`).
    pub fn list_session_wall_rows(&self) -> Result<Vec<SessionWallRow>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, host, cwd, parent_session FROM sessions")?;
        let rows = stmt.query_map([], |r| {
            Ok(SessionWallRow {
                id: r.get(0)?,
                host: r.get(1)?,
                cwd: r.get(2)?,
                parent_session: r.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Return session metadata for one indexed session (`server/transcriptSearch.ts:283`).
    pub fn get_session_wall_row(&self, session_id: &str) -> Result<Option<SessionWallRow>> {
        self.conn
            .query_row(
                "SELECT id, host, cwd, parent_session FROM sessions WHERE id = ?1",
                [session_id],
                |r| {
                    Ok(SessionWallRow {
                        id: r.get(0)?,
                        host: r.get(1)?,
                        cwd: r.get(2)?,
                        parent_session: r.get(3)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn search(
        &self,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
    ) -> Result<TranscriptSearchResponse> {
        let query = req.query.trim();
        let limit = req.limit.clamp(1, 50);
        let total_entries = self.total_entries()?;
        if query.is_empty() {
            return Ok(TranscriptSearchResponse {
                mode_used: "empty".to_owned(),
                total_entries,
                hits: Vec::new(),
                hidden: 0,
            });
        }

        let mode = match req.mode.to_lowercase().as_str() {
            "fts" => "fts",
            "substring" | "trigram" | "exact" => "substring",
            _ => "auto",
        };

        let prefer_trigram = mode == "substring"
            || (mode == "auto"
                && looks_like_code_or_substring(query)
                && query.chars().count() >= 3);

        let mut mode_used = if prefer_trigram { "trigram" } else { "fts" };

        let (hits, hidden) = if !prefer_trigram {
            let mut found = self.search_fts(query, req, allowed_sessions, limit)?;
            if found.0.is_empty() && mode == "auto" && query.chars().count() >= 3 {
                let fb = self.search_trigram(query, req, allowed_sessions, limit)?;
                if !fb.0.is_empty() {
                    found = fb;
                    mode_used = "trigram-fallback";
                }
            }
            found
        } else if query.chars().count() >= 3 {
            let mut found = self.search_trigram(query, req, allowed_sessions, limit)?;
            if found.0.is_empty() && mode == "auto" {
                let fb = self.search_fts(query, req, allowed_sessions, limit)?;
                if !fb.0.is_empty() {
                    found = fb;
                    mode_used = "fts-fallback";
                }
            }
            found
        } else {
            mode_used = "fts";
            self.search_fts(query, req, allowed_sessions, limit)?
        };

        Ok(TranscriptSearchResponse {
            mode_used: mode_used.to_owned(),
            total_entries,
            hits,
            hidden,
        })
    }

    /// Rank stored entry vectors by cosine similarity to `query_vec`, under the same filters as [`Self::search`].
    /// `hidden` counts better-ranked entries of sessions outside `allowed_sessions`.
    pub fn search_semantic(
        &self,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
        query_vec: &[f32],
        model: &str,
    ) -> Result<TranscriptSearchResponse> {
        let limit = req.limit.clamp(1, 100);
        let norm = query_vec
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        let mut scan = self.conn.prepare(
            "SELECT v.entry_id, v.vec, e.session_id
             FROM entry_vecs v
             JOIN entries e ON e.id = v.entry_id
             JOIN sessions s ON s.id = e.session_id
             WHERE v.model = ?1 AND v.dim = ?2
               AND (?3 IS NULL OR lower(s.captain) LIKE '%' || lower(?3) || '%' OR lower(s.folder) LIKE '%' || lower(?3) || '%')
               AND (?4 IS NULL OR lower(s.cwd) LIKE '%' || lower(?4) || '%')
               AND (?5 IS NULL OR e.ts >= ?5)
               AND (?6 IS NULL OR lower(e.role) = lower(?6))
               AND (?7 IS NULL OR lower(e.kind) = lower(?7))
               AND (?8 IS NULL OR lower(e.tool) LIKE '%' || lower(?8) || '%')
               AND (?9 IS NULL OR e.session_id = ?9)
               AND (?10 = 1 OR s.parent_session IS NULL)",
        )?;
        let mut rows = scan.query(params![
            model,
            i64::try_from(query_vec.len()).unwrap_or(i64::MAX),
            req.captain.as_deref(),
            req.cwd.as_deref(),
            req.since_ms,
            req.role.as_deref(),
            req.kind.as_deref(),
            req.tool.as_deref(),
            req.session_id.as_deref(),
            i64::from(req.include_subagents),
        ])?;
        let mut scored: Vec<(f64, i64, bool)> = Vec::new();
        while let Some(row) = rows.next()? {
            let score = crate::entry_vectors::cosine(
                row.get_ref(1)?.as_blob().unwrap_or(&[]),
                query_vec,
                norm,
            );
            if score <= 0.0 {
                continue;
            }
            let visible = match allowed_sessions {
                Some(allowed) => allowed.contains(row.get_ref(2)?.as_str().unwrap_or("")),
                None => true,
            };
            scored.push((score, row.get(0)?, visible));
        }
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));

        let words = fts_words(&req.query, 12);
        let mut fetch = self.conn.prepare(
            "SELECT e.session_id, s.host, s.parent_session, s.captain, s.title, s.cwd,
                    e.seq, e.entry_id, e.ts, e.role, e.kind, e.tool, e.text, e.blob_ref
             FROM entries e JOIN sessions s ON s.id = e.session_id WHERE e.id = ?1",
        )?;
        let mut hits = Vec::with_capacity(limit);
        let mut hidden = 0usize;
        for (score, id, visible) in scored {
            if !visible {
                hidden += 1;
                continue;
            }
            hits.push(fetch.query_row([id], |r| {
                let session_id: String = r.get(0)?;
                let host: String = r.get(1)?;
                let text: String = r.get(12)?;
                let mut snippet = snippet_of(&text, &words, 110);
                if snippet.is_empty() {
                    snippet = text.chars().take(220).collect();
                }
                Ok(TranscriptSearchHit {
                    key: format!("{host}:{session_id}"),
                    host,
                    session_id,
                    parent_session: r.get(2)?,
                    captain: r.get(3)?,
                    title: scrub_secrets(&r.get::<_, String>(4)?),
                    cwd: r.get(5)?,
                    seq: r.get(6)?,
                    entry_id: r.get(7)?,
                    ts: r.get(8)?,
                    role: r.get(9)?,
                    kind: r.get(10)?,
                    tool: r.get(11)?,
                    snippet: scrub_secrets(&snippet),
                    blob_ref: r.get(13)?,
                    score,
                })
            })?);
            if hits.len() >= limit {
                break;
            }
        }
        Ok(TranscriptSearchResponse {
            mode_used: "semantic".to_owned(),
            total_entries: self.total_entries()?,
            hits,
            hidden,
        })
    }

    fn search_fts(
        &self,
        query: &str,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
        limit: usize,
    ) -> Result<(Vec<TranscriptSearchHit>, usize)> {
        let Some(and_match) = fts_query(query, false) else {
            return Ok((Vec::new(), 0));
        };
        let mut rows = self.run_fts_table(
            "entries_fts",
            &and_match,
            query,
            req,
            allowed_sessions,
            limit,
            false,
        )?;
        if rows.0.is_empty()
            && let Some(or_match) = fts_query(query, true)
            && or_match != and_match
        {
            let or_rows = self.run_fts_table(
                "entries_fts",
                &or_match,
                query,
                req,
                allowed_sessions,
                limit,
                false,
            )?;
            if !or_rows.0.is_empty() || rows.1 == 0 {
                rows = or_rows;
            }
        }
        Ok(rows)
    }

    fn search_trigram(
        &self,
        query: &str,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
        limit: usize,
    ) -> Result<(Vec<TranscriptSearchHit>, usize)> {
        if query.chars().count() < 3 {
            return Ok((Vec::new(), 0));
        }
        if !self.config.enable_trigram {
            return self.search_substring_scan(query, req, allowed_sessions, limit);
        }
        let escaped = query.replace('"', "\"\"");
        let trigram_match = format!("\"{escaped}\"");
        self.run_fts_table(
            "entries_trigram",
            &trigram_match,
            query,
            req,
            allowed_sessions,
            limit,
            true,
        )
    }

    fn search_substring_scan(
        &self,
        raw_query: &str,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
        limit: usize,
    ) -> Result<(Vec<TranscriptSearchHit>, usize)> {
        let fetch_limit = i64::try_from((limit * 6).clamp(limit, 300)).unwrap_or(300);
        let q_lower = raw_query.to_lowercase();
        let sql = "SELECT e.session_id, s.host, s.parent_session, s.captain, s.title, s.cwd,
                          e.seq, e.entry_id, e.ts, e.role, e.kind, e.tool, e.text, e.blob_ref,
                          0.0 AS score
                   FROM entries e
                   JOIN sessions s ON s.id = e.session_id
                   WHERE (INSTR(lower(e.text), ?1) > 0 OR INSTR(lower(e.tool), ?1) > 0)
                     AND (?2 IS NULL OR lower(s.captain) LIKE '%' || lower(?2) || '%' OR lower(s.folder) LIKE '%' || lower(?2) || '%')
                     AND (?3 IS NULL OR lower(s.cwd) LIKE '%' || lower(?3) || '%')
                     AND (?4 IS NULL OR e.ts >= ?4)
                     AND (?5 IS NULL OR lower(e.role) = lower(?5))
                     AND (?6 IS NULL OR lower(e.kind) = lower(?6))
                     AND (?7 IS NULL OR lower(e.tool) LIKE '%' || lower(?7) || '%')
                     AND (?8 IS NULL OR e.session_id = ?8)
                     AND (?9 = 1 OR s.parent_session IS NULL)
                   ORDER BY e.ts DESC
                   LIMIT ?10";
        let mut stmt = self.conn.prepare(sql)?;
        let subagents_flag: i64 = if req.include_subagents { 1 } else { 0 };
        let rows = stmt.query_map(
            params![
                q_lower,
                req.captain.as_deref(),
                req.cwd.as_deref(),
                req.since_ms,
                req.role.as_deref(),
                req.kind.as_deref(),
                req.tool.as_deref(),
                req.session_id.as_deref(),
                subagents_flag,
                fetch_limit,
            ],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, i64>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, String>(10)?,
                    r.get::<_, String>(11)?,
                    r.get::<_, String>(12)?,
                    r.get::<_, Option<String>>(13)?,
                    r.get::<_, f64>(14)?,
                ))
            },
        )?;
        let mut out = Vec::new();
        let mut hidden = 0usize;
        for row in rows {
            let (
                session_id,
                host,
                parent_session,
                captain,
                title,
                cwd,
                seq,
                entry_id,
                ts,
                role,
                kind,
                tool,
                text,
                blob_ref,
                score,
            ) = row?;
            if let Some(allowed) = allowed_sessions
                && !allowed.contains(&session_id)
            {
                hidden += 1;
                continue;
            }
            let snippet_raw = substring_snippet(&text, raw_query, 110);
            out.push(TranscriptSearchHit {
                key: format!("{host}:{session_id}"),
                host,
                session_id,
                parent_session,
                captain,
                title: scrub_secrets(&title),
                cwd,
                seq,
                entry_id,
                ts,
                role,
                kind,
                tool,
                snippet: scrub_secrets(&snippet_raw),
                blob_ref,
                score,
            });
            if out.len() >= limit {
                break;
            }
        }
        Ok((out, hidden))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fts_table(
        &self,
        fts_table: &str,
        match_expr: &str,
        raw_query: &str,
        req: &TranscriptSearchRequest,
        allowed_sessions: Option<&HashSet<String>>,
        limit: usize,
        substring_mode: bool,
    ) -> Result<(Vec<TranscriptSearchHit>, usize)> {
        let fetch_limit = i64::try_from((limit * 6).clamp(limit, 300)).unwrap_or(300);
        let sql = format!(
            "SELECT e.session_id, s.host, s.parent_session, s.captain, s.title, s.cwd,
                    e.seq, e.entry_id, e.ts, e.role, e.kind, e.tool, e.text, e.blob_ref,
                    bm25({fts_table}, 1.0, 2.0) AS score
             FROM {fts_table}
             JOIN entries e ON e.id = {fts_table}.rowid
             JOIN sessions s ON s.id = e.session_id
             WHERE {fts_table} MATCH ?1
               AND (?2 IS NULL OR lower(s.captain) LIKE '%' || lower(?2) || '%' OR lower(s.folder) LIKE '%' || lower(?2) || '%')
               AND (?3 IS NULL OR lower(s.cwd) LIKE '%' || lower(?3) || '%')
               AND (?4 IS NULL OR e.ts >= ?4)
               AND (?5 IS NULL OR lower(e.role) = lower(?5))
               AND (?6 IS NULL OR lower(e.kind) = lower(?6))
               AND (?7 IS NULL OR lower(e.tool) LIKE '%' || lower(?7) || '%')
               AND (?8 IS NULL OR e.session_id = ?8)
               AND (?9 = 1 OR s.parent_session IS NULL)
             ORDER BY score ASC, e.ts DESC
             LIMIT ?10"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let words = fts_words(raw_query, 12);
        let subagents_flag: i64 = if req.include_subagents { 1 } else { 0 };
        let rows = stmt.query_map(
            params![
                match_expr,
                req.captain.as_deref(),
                req.cwd.as_deref(),
                req.since_ms,
                req.role.as_deref(),
                req.kind.as_deref(),
                req.tool.as_deref(),
                req.session_id.as_deref(),
                subagents_flag,
                fetch_limit,
            ],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, i64>(8)?,
                    r.get::<_, String>(9)?,
                    r.get::<_, String>(10)?,
                    r.get::<_, String>(11)?,
                    r.get::<_, String>(12)?,
                    r.get::<_, Option<String>>(13)?,
                    r.get::<_, f64>(14)?,
                ))
            },
        )?;

        let mut out = Vec::new();
        let mut hidden = 0usize;
        for row in rows {
            let (
                session_id,
                host,
                parent_session,
                captain,
                title,
                cwd,
                seq,
                entry_id,
                ts,
                role,
                kind,
                tool,
                text,
                blob_ref,
                score,
            ) = row?;
            if let Some(allowed) = allowed_sessions
                && !allowed.contains(&session_id)
            {
                hidden += 1;
                continue;
            }
            let snippet_raw = if substring_mode {
                substring_snippet(&text, raw_query, 110)
            } else {
                let s = snippet_of(&text, &words, 110);
                if s.is_empty() {
                    substring_snippet(&text, raw_query, 110)
                } else {
                    s
                }
            };
            out.push(TranscriptSearchHit {
                key: format!("{host}:{session_id}"),
                host,
                session_id,
                parent_session,
                captain,
                title: scrub_secrets(&title),
                cwd,
                seq,
                entry_id,
                ts,
                role,
                kind,
                tool,
                snippet: scrub_secrets(&snippet_raw),
                blob_ref,
                score,
            });
            if out.len() >= limit {
                break;
            }
        }
        Ok((out, hidden))
    }

    pub fn read_window(
        &self,
        session_id: &str,
        seq: Option<i64>,
        context: i64,
        include_tool_io: bool,
        hydrate_blobs_from: Option<&Path>,
    ) -> Result<Option<TranscriptReadResponse>> {
        let session = self
            .conn
            .query_row(
                "SELECT host, title, captain, cwd, parent_session FROM sessions WHERE id = ?1",
                [session_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Option<String>>(4)?,
                    ))
                },
            )
            .optional()?;
        let Some((host, title, captain, cwd, parent_session)) = session else {
            return Ok(None);
        };
        let total_entries: i64 = self.conn.query_row(
            "SELECT count(*) FROM entries WHERE session_id = ?1",
            [session_id],
            |r| r.get(0),
        )?;
        let ctx = context.clamp(0, 50);
        let (low, high) = match seq {
            Some(center) => (
                center.saturating_sub(ctx).max(1),
                center.saturating_add(ctx),
            ),
            None => {
                let max_seq: i64 = self.conn.query_row(
                    "SELECT coalesce(max(seq), 0) FROM entries WHERE session_id = ?1",
                    [session_id],
                    |r| r.get(0),
                )?;
                let span = (ctx * 2 + 1).max(20);
                ((max_seq - span + 1).max(1), max_seq)
            }
        };

        let mut stmt = self.conn.prepare(
            "SELECT seq, entry_id, ts, role, kind, tool, text, blob_ref, segment_idx
             FROM entries
             WHERE session_id = ?1 AND seq BETWEEN ?2 AND ?3
               AND (?4 = 1 OR kind != 'tool_result')
             ORDER BY seq ASC
             LIMIT 120",
        )?;
        let tool_flag: i64 = if include_tool_io { 1 } else { 0 };
        let rows = stmt.query_map(params![session_id, low, high, tool_flag], |r| {
            Ok(TranscriptReadEntry {
                seq: r.get(0)?,
                entry_id: r.get(1)?,
                ts: r.get(2)?,
                role: r.get(3)?,
                kind: r.get(4)?,
                tool: r.get(5)?,
                text: r.get(6)?,
                blob_ref: r.get(7)?,
                segment_idx: r.get(8)?,
            })
        })?;
        let mut entries = Vec::new();
        for row in rows {
            let mut e = row?;
            if let (Some(blobs_dir), Some(bref)) = (hydrate_blobs_from, e.blob_ref.as_deref())
                && let Some(hydrated) = read_blob_text(blobs_dir, bref, 32 * 1024)
            {
                e.text = hydrated;
            }
            e.text = scrub_secrets(&e.text);
            entries.push(e);
        }

        Ok(Some(TranscriptReadResponse {
            session_id: session_id.to_owned(),
            host,
            title: scrub_secrets(&title),
            captain,
            cwd,
            parent_session,
            total_entries,
            entries,
        }))
    }
}

/// Create the transcript tables, their FTS indexes and sync triggers on `conn`.
fn apply_transcript_schema(conn: &Connection, enable_trigram: bool) -> Result<()> {
    conn.execute_batch(crate::schema::TRANSCRIPT_SCHEMA_SQL)?;

    let had_trigram = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entries_trigram')",
        [],
        |r| r.get::<_, bool>(0),
    )?;
    if enable_trigram {
        conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS entries_trigram USING fts5(
                text, tool,
                content='entries', content_rowid='id',
                tokenize='trigram'
             );
             DROP TRIGGER IF EXISTS entries_ai;
             DROP TRIGGER IF EXISTS entries_ad;
             CREATE TRIGGER entries_ai AFTER INSERT ON entries BEGIN
                INSERT INTO entries_fts(rowid, text, tool) VALUES (new.id, new.text, new.tool);
                INSERT INTO entries_trigram(rowid, text, tool) VALUES (new.id, new.text, new.tool);
             END;
             CREATE TRIGGER entries_ad AFTER DELETE ON entries BEGIN
                INSERT INTO entries_fts(entries_fts, rowid, text, tool) VALUES ('delete', old.id, old.text, old.tool);
                INSERT INTO entries_trigram(entries_trigram, rowid, text, tool) VALUES ('delete', old.id, old.text, old.tool);
             END;",
        )?;
        if !had_trigram {
            // Entries stored while the index was off would otherwise be missing from it.
            conn.execute_batch("INSERT INTO entries_trigram(entries_trigram) VALUES ('rebuild');")?;
        }
    } else {
        conn.execute_batch(
            "DROP TRIGGER IF EXISTS entries_ai;
             DROP TRIGGER IF EXISTS entries_ad;
             DROP TABLE IF EXISTS entries_trigram;
             CREATE TRIGGER entries_ai AFTER INSERT ON entries BEGIN
                INSERT INTO entries_fts(rowid, text, tool) VALUES (new.id, new.text, new.tool);
             END;
             CREATE TRIGGER entries_ad AFTER DELETE ON entries BEGIN
                INSERT INTO entries_fts(entries_fts, rowid, text, tool) VALUES ('delete', old.id, old.text, old.tool);
             END;",
        )?;
        if had_trigram {
            let _ = conn.execute_batch("PRAGMA incremental_vacuum(2048);");
        }
    }
    Ok(())
}

/// Give a store's connection the transcript tables. An existing index configuration is kept, because
/// [`TranscriptSearchConfig`] decides whether a node carries the trigram index.
pub(crate) fn ensure_transcript_schema(conn: &Connection, enable_trigram: bool) -> Result<()> {
    let configured = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = 'entries_ai')",
        [],
        |r| r.get::<_, bool>(0),
    )?;
    if configured {
        conn.execute_batch(crate::schema::TRANSCRIPT_SCHEMA_SQL)?;
        return Ok(());
    }
    apply_transcript_schema(conn, enable_trigram)
}

pub fn query_sql(
    db_path: &Path,
    sql: &str,
    allowed_sessions: Option<&HashSet<String>>,
    timeout_ms: Option<u64>,
    max_rows: Option<usize>,
) -> Result<TranscriptSqlResponse> {
    let trimmed = sql.trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "SQL query is empty",
        )));
    }
    let upper_prefix: String = trimmed.chars().take(16).collect::<String>().to_uppercase();
    if !(upper_prefix.starts_with("SELECT ")
        || upper_prefix.starts_with("SELECT\n")
        || upper_prefix.starts_with("SELECT\t")
        || upper_prefix.starts_with("WITH ")
        || upper_prefix.starts_with("WITH\n")
        || upper_prefix.starts_with("WITH\t"))
    {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "Only read-only SELECT / WITH queries are allowed",
        )));
    }
    if contains_extra_statement(trimmed) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "Multiple SQL statements are not allowed",
        )));
    }

    if allowed_sessions.is_some()
        && RESTRICTED_SQL_QUALIFIER_RE.is_match(&strip_sql_single_quoted_literals(trimmed))
    {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "schema qualifiers and internal filter tables are not allowed in restricted SQL",
        )));
    }

    let timeout = Duration::from_millis(
        timeout_ms
            .unwrap_or(SQL_DEFAULT_TIMEOUT_MS)
            .clamp(100, SQL_MAX_TIMEOUT_MS),
    );
    let row_cap = max_rows
        .unwrap_or(SQL_DEFAULT_MAX_ROWS)
        .clamp(1, SQL_MAX_ROWS);

    let mut conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_secs(2))?;
    apply_pre_wall_pragmas(&conn)?;
    conn.pragma_update(None, "query_only", "ON")?;

    let restricted = allowed_sessions.is_some();
    if let Err(reason) = reject_wall_bypass_syntax(trimmed, restricted) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            reason,
        )));
    }
    let mut inner_sessions = String::new();
    let mut inner_entries = String::new();
    if let Some(allowed) = allowed_sessions {
        let nonce: String =
            conn.query_row("SELECT lower(hex(randomblob(16)))", [], |row| row.get(0))?;
        inner_sessions = format!("_w{nonce}_s");
        inner_entries = format!("_w{nonce}_e");
        conn.pragma_update(None, "query_only", "OFF")?;
        // Per-connection unguessable inner views keep SQLite's view-expansion accessor distinct
        // from caller-chosen CTE names (`entries` / `sessions`). Outer `temp.sessions` and
        // `temp.entries` read from these inner views; the authorizer grants `main` and `_allowed`
        // reads only when the accessor is one of these two per-connection view names.
        conn.execute_batch(&format!(
            "CREATE TEMP TABLE _allowed (id TEXT PRIMARY KEY);
             CREATE TEMP VIEW {inner_sessions} AS
               SELECT * FROM main.sessions WHERE id IN (SELECT id FROM _allowed);
             CREATE TEMP VIEW {inner_entries} AS
               SELECT e.* FROM main.entries e
               WHERE e.session_id IN (SELECT id FROM _allowed);
             CREATE TEMP VIEW sessions AS SELECT * FROM {inner_sessions};
             CREATE TEMP VIEW entries AS SELECT * FROM {inner_entries};"
        ))?;
        {
            let mut ins = conn.prepare("INSERT OR IGNORE INTO temp._allowed (id) VALUES (?1)")?;
            for id in allowed {
                ins.execute([id.as_str()])?;
            }
        }
        conn.pragma_update(None, "query_only", "ON")?;
    }

    let names = SchemaNames::load(&conn)?;
    apply_readonly_limits(&conn)?;
    let cap = Arc::new(AtomicI32::new(MAX_VALUE_BYTES));
    let seen_cap = Arc::clone(&cap);
    conn.authorizer(Some(move |ctx: AuthContext<'_>| match ctx.action {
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
        } if is_json_table(table_name) || names.is_query_local(&ctx, table_name, column_name) => {
            Authorization::Allow
        }
        // FTS5 checks the database version through this pragma.
        AuthAction::Pragma {
            pragma_name: "data_version",
            ..
        } if !restricted => Authorization::Allow,
        AuthAction::Read { table_name, .. } => {
            if restricted {
                match (ctx.database_name, ctx.accessor) {
                    (Some("temp"), _) if matches!(table_name, "sessions" | "entries") => {
                        Authorization::Allow
                    }
                    (Some("temp"), Some("sessions")) if table_name == inner_sessions => {
                        Authorization::Allow
                    }
                    (Some("temp"), Some("entries")) if table_name == inner_entries => {
                        Authorization::Allow
                    }
                    (Some("temp"), Some(acc))
                        if table_name == "_allowed"
                            && (acc == inner_sessions || acc == inner_entries) =>
                    {
                        Authorization::Allow
                    }
                    (Some("main"), Some(acc))
                        if (table_name == "sessions" && acc == inner_sessions)
                            || (table_name == "entries" && acc == inner_entries) =>
                    {
                        Authorization::Allow
                    }
                    _ => Authorization::Deny,
                }
            } else if matches!(
                table_name,
                "sessions"
                    | "entries"
                    | "entries_fts"
                    | "entries_fts_config"
                    | "entries_fts_data"
                    | "entries_fts_docsize"
                    | "entries_fts_idx"
                    | "entries_trigram"
                    | "entries_trigram_config"
                    | "entries_trigram_data"
                    | "entries_trigram_docsize"
                    | "entries_trigram_idx"
                    | "segments"
                    | "sqlite_master"
                    | "sqlite_schema"
            ) {
                Authorization::Allow
            } else {
                Authorization::Deny
            }
        }
        _ => Authorization::Deny,
    }))?;

    let started = Instant::now();
    conn.progress_handler(1, Some(move || started.elapsed() >= timeout))?;

    let mut stmt = conn.prepare(trimmed)?;
    if stmt.is_explain() != 0 || !stmt.readonly() {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "only read-only SELECT/WITH statements are allowed",
        )));
    }
    let effective_limit = compute_value_limit(&conn, trimmed, cap.load(Ordering::Relaxed))?;
    conn.set_limit(Limit::SQLITE_LIMIT_LENGTH, effective_limit)?;
    let columns: Vec<String> = stmt.column_names().map(str::to_owned).collect();
    let col_count = columns.len();
    let mut rows_out: Vec<Vec<Value>> = Vec::new();
    let mut truncated = false;
    let mut payload_bytes = 0usize;

    let mut qrows = stmt.query([])?;
    while let Some(row) = qrows.next()? {
        if rows_out.len() >= row_cap || payload_bytes >= SQL_MAX_PAYLOAD_BYTES {
            truncated = true;
            break;
        }
        let mut vals = Vec::with_capacity(col_count);
        let mut row_exceeded = false;
        for i in 0..col_count {
            let raw_ref = row.get_ref(i)?;
            if let ValueRef::Text(b) = raw_ref
                && payload_bytes.saturating_add(b.len()) > SQL_MAX_PAYLOAD_BYTES
            {
                truncated = true;
                row_exceeded = true;
                break;
            }
            let v = match raw_ref {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(n) => json!(n),
                ValueRef::Real(f) => json!(f),
                ValueRef::Text(b) => {
                    let s = scrub_secrets(&String::from_utf8_lossy(b));
                    payload_bytes = payload_bytes.saturating_add(s.len());
                    Value::String(s)
                }
                ValueRef::Blob(b) => Value::String(format!("<blob {} bytes>", b.len())),
            };
            vals.push(v);
        }
        if row_exceeded {
            break;
        }
        rows_out.push(vals);
    }

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(TranscriptSqlResponse {
        columns,
        rows: rows_out,
        truncated,
        elapsed_ms,
    })
}

fn strip_sql_single_quoted_literals(sql: &str) -> String {
    let mut out = String::with_capacity(sql.len());
    let mut in_single = false;
    let mut chars = sql.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' {
            if in_single {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                } else {
                    in_single = false;
                    out.push('\'');
                }
            } else {
                in_single = true;
                out.push('\'');
            }
        } else if !in_single {
            out.push(c);
        }
    }
    out
}

fn contains_extra_statement(sql: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = sql.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' if !in_double => {
                if in_single && chars.peek() == Some(&'\'') {
                    chars.next();
                } else {
                    in_single = !in_single;
                }
            }
            '"' if !in_single => {
                if in_double && chars.peek() == Some(&'"') {
                    chars.next();
                } else {
                    in_double = !in_double;
                }
            }
            ';' if !in_single && !in_double => return true,
            _ => {}
        }
    }
    false
}

struct DiscoveredTranscript {
    path: PathBuf,
    session_id: String,
    parent_session: Option<String>,
}

fn clip_entry_text(text: &mut String, max_bytes: usize) {
    if text.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text.push_str("\n… [clipped]");
}

fn discover_transcript_files_cached(
    session_dirs: &[PathBuf],
    cached_dirs: &HashMap<String, i64>,
    known: &HashMap<String, SegmentCursor>,
) -> (Vec<DiscoveredTranscript>, usize, Vec<(String, i64)>) {
    let mut active_dirs_to_walk: Vec<PathBuf> = Vec::new();
    let mut dirs_skipped = 0usize;
    let mut dirty_dirs: Vec<(String, i64)> = Vec::new();

    // Map each workspace dir to its known top-level segments, and remember any subagent dirs
    // nested inside that workspace so a new/edited subagent file never gets masked by a cached ws mtime.
    let mut known_by_ws: HashMap<PathBuf, Vec<&SegmentCursor>> = HashMap::new();
    let mut subdirs_by_ws: HashMap<PathBuf, HashSet<PathBuf>> = HashMap::new();
    for seg in known.values() {
        let p = Path::new(&seg.path);
        let Some(parent) = p.parent() else {
            continue;
        };
        if let Some(grand) = parent.parent()
            && session_dirs
                .iter()
                .any(|root| grand.parent() == Some(root.as_path()))
        {
            known_by_ws
                .entry(grand.to_path_buf())
                .or_default()
                .push(seg);
            subdirs_by_ws
                .entry(grand.to_path_buf())
                .or_default()
                .insert(parent.to_path_buf());
        } else {
            known_by_ws
                .entry(parent.to_path_buf())
                .or_default()
                .push(seg);
        }
    }

    let mut items_from_skipped: Vec<DiscoveredTranscript> = Vec::new();
    for sessions_dir in session_dirs {
        let Ok(workspaces) = std::fs::read_dir(sessions_dir) else {
            continue;
        };
        for ws in workspaces.flatten() {
            let ws_path = ws.path();
            let Ok(ws_meta) = std::fs::metadata(&ws_path) else {
                continue;
            };
            if !ws_meta.is_dir() {
                continue;
            }
            let ws_key = ws_path.to_string_lossy().into_owned();
            let ws_mtime = mtime_ms(&ws_meta);
            let ws_unchanged = cached_dirs.get(&ws_key).copied() == Some(ws_mtime) && ws_mtime > 0;
            let subdirs_unchanged = subdirs_by_ws
                .get(&ws_path)
                .map(|subs| {
                    subs.iter().all(|sub_dir| {
                        let Ok(sm) = std::fs::metadata(sub_dir) else {
                            return false;
                        };
                        let sm_ms = mtime_ms(&sm);
                        let sub_key = sub_dir.to_string_lossy().into_owned();
                        cached_dirs.get(&sub_key).copied() == Some(sm_ms) && sm_ms > 0
                    })
                })
                .unwrap_or(true);

            if ws_unchanged
                && subdirs_unchanged
                && let Some(segs) = known_by_ws.get(&ws_path)
            {
                let mut any_missing = false;
                for seg in segs {
                    if seg.finalized != 0 {
                        continue;
                    }
                    let p = Path::new(&seg.path);
                    let Ok(m) = std::fs::metadata(p) else {
                        any_missing = true;
                        break;
                    };
                    let size = i64::try_from(m.len()).unwrap_or(i64::MAX);
                    if mtime_ms(&m) != seg.mtime || size != seg.size || seg.byte_offset < size {
                        let parent_session = p
                            .parent()
                            .filter(|par| *par != ws_path.as_path())
                            .and_then(|par| par.file_name())
                            .and_then(|n| n.to_str())
                            .and_then(|name| {
                                SESSION_FILE_RE
                                    .captures(&format!("{name}.jsonl"))
                                    .and_then(|c| c.get(1).map(|m| m.as_str().to_owned()))
                            });
                        items_from_skipped.push(DiscoveredTranscript {
                            path: p.to_path_buf(),
                            session_id: seg.session_id.clone(),
                            parent_session,
                        });
                    }
                }
                if !any_missing {
                    dirs_skipped += 1;
                    continue;
                }
            }
            dirty_dirs.push((ws_key, ws_mtime));
            active_dirs_to_walk.push(ws_path);
        }
    }

    let mut discovered = items_from_skipped;
    if !active_dirs_to_walk.is_empty() {
        let (walked, walked_subdirs) = discover_workspace_dirs(&active_dirs_to_walk);
        discovered.extend(walked);
        dirty_dirs.extend(walked_subdirs);
    }
    (discovered, dirs_skipped, dirty_dirs)
}

fn discover_workspace_dirs(
    workspace_dirs: &[PathBuf],
) -> (Vec<DiscoveredTranscript>, Vec<(String, i64)>) {
    let mut newest_top: BTreeMap<String, (PathBuf, i64)> = BTreeMap::new();
    let mut subagents: Vec<DiscoveredTranscript> = Vec::new();
    let mut sub_dir_mtimes: Vec<(String, i64)> = Vec::new();
    for ws_path in workspace_dirs {
        let Ok(entries) = std::fs::read_dir(ws_path) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if path.is_file() {
                if let Some(caps) = SESSION_FILE_RE.captures(&name)
                    && let Some(id) = caps.get(1).map(|m| m.as_str().to_owned())
                    && let Ok(meta) = std::fs::metadata(&path)
                {
                    let mtime = mtime_ms(&meta);
                    match newest_top.get(&id) {
                        Some((_, prev)) if mtime <= *prev => {}
                        _ => {
                            newest_top.insert(id, (path, mtime));
                        }
                    }
                }
            } else if path.is_dir() {
                if let Ok(dm) = std::fs::metadata(&path) {
                    sub_dir_mtimes.push((path.to_string_lossy().into_owned(), mtime_ms(&dm)));
                }
                let parent_id = SESSION_FILE_RE
                    .captures(&format!("{name}.jsonl"))
                    .and_then(|c| c.get(1).map(|m| m.as_str().to_owned()));
                let Ok(sub_entries) = std::fs::read_dir(&path) else {
                    continue;
                };
                for sub in sub_entries.flatten() {
                    let sub_path = sub.path();
                    if !sub_path.is_file() {
                        continue;
                    }
                    let Ok(sub_name) = sub.file_name().into_string() else {
                        continue;
                    };
                    if !sub_name.ends_with(".jsonl") {
                        continue;
                    }
                    let sub_id = SESSION_FILE_RE
                        .captures(&sub_name)
                        .and_then(|c| c.get(1).map(|m| m.as_str().to_owned()))
                        .unwrap_or_else(|| {
                            format!(
                                "{}:{}",
                                parent_id.as_deref().unwrap_or(&name),
                                sub_name.trim_end_matches(".jsonl")
                            )
                        });
                    subagents.push(DiscoveredTranscript {
                        path: sub_path,
                        session_id: sub_id,
                        parent_session: parent_id.clone(),
                    });
                }
            }
        }
    }
    let mut out: Vec<DiscoveredTranscript> = newest_top
        .into_iter()
        .map(|(session_id, (path, _))| DiscoveredTranscript {
            path,
            session_id,
            parent_session: None,
        })
        .collect();
    out.extend(subagents);
    (out, sub_dir_mtimes)
}

pub fn segments_dir_for(active_jsonl: &Path) -> PathBuf {
    active_jsonl.with_extension("").join("segments")
}

pub fn list_zst_segments(seg_dir: &Path) -> Vec<(i64, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(seg_dir) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if let Some(stem) = name.strip_suffix(".jsonl.zst")
            && let Ok(idx) = stem.parse::<i64>()
        {
            items.push((idx, p));
        }
    }
    items.sort_by_key(|(idx, _)| *idx);
    items
}

fn read_active_header(file: &Path) -> ActiveHeader {
    let mut header = ActiveHeader::default();
    if let Ok(mut f) = File::open(file) {
        let mut buf = vec![0u8; 16 * 1024];
        if let Ok(n) = f.read(&mut buf) {
            buf.truncate(n);
            let s = String::from_utf8_lossy(&buf);
            for line in s.split('\n').take(4) {
                let line = line.trim_end_matches('\r');
                if !line.starts_with('{') {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                match v.get("type").and_then(Value::as_str) {
                    Some("title") => {
                        if let Some(t) = v.get("title").and_then(Value::as_str) {
                            header.title = t.to_owned();
                        }
                    }
                    Some("session") => {
                        if let Some(id) = v.get("id").and_then(Value::as_str)
                            && !id.is_empty()
                        {
                            header.id = Some(id.to_owned());
                        }
                        if let Some(cwd) = v.get("cwd").and_then(Value::as_str) {
                            header.cwd = cwd.to_owned();
                        }
                        let ts = v
                            .get("started")
                            .and_then(Value::as_str)
                            .or_else(|| v.get("timestamp").and_then(Value::as_str));
                        if let Some(ts) = ts {
                            header.started = parse_iso_ms(ts).unwrap_or(0);
                        }
                        if let Some(seg) = v.get("segment").and_then(Value::as_i64) {
                            header.segment = seg.max(0);
                        }
                        if let Some(prev) = v.get("prevSegment").and_then(Value::as_str)
                            && !prev.is_empty()
                        {
                            header.prev_segment = Some(prev.to_owned());
                        }
                        if let Some(parent) = v.get("parentSession").and_then(Value::as_str)
                            && !parent.is_empty()
                        {
                            header.parent_session = Some(parent.to_owned());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if header.title.is_empty() && file.extension().and_then(|e| e.to_str()) == Some("jsonl") {
        let sidecar = file.with_extension("title.json");
        if let Ok(raw) = std::fs::read_to_string(&sidecar)
            && let Ok(v) = serde_json::from_str::<Value>(&raw)
            && let Some(t) = v.get("title").and_then(Value::as_str)
            && !t.is_empty()
        {
            header.title = t.to_owned();
        }
    }
    header
}

fn parse_transcript_entry(raw: &[u8], line_offset: u64) -> Option<ExtractedEntry> {
    if raw.first() != Some(&b'{') {
        return None;
    }
    let line = std::str::from_utf8(raw).ok()?;
    let v: Value = serde_json::from_str(line).ok()?;
    let kind_raw = v.get("type").and_then(Value::as_str).unwrap_or("");
    let entry_id = v
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("off-{line_offset}"));
    let ts = v
        .get("timestamp")
        .and_then(Value::as_str)
        .and_then(parse_iso_ms)
        .or_else(|| {
            v.get("message")
                .and_then(|m| m.get("timestamp"))
                .and_then(Value::as_i64)
        })
        .unwrap_or(0);

    match kind_raw {
        "title" | "title_change" => {
            let t = v.get("title").and_then(Value::as_str)?.trim();
            if t.is_empty() {
                return None;
            }
            Some(ExtractedEntry {
                entry_id,
                ts,
                role: "system".to_owned(),
                kind: "meta".to_owned(),
                tool: String::new(),
                text: String::new(),
                blob_ref: None,
                title_update: Some(t.to_owned()),
                cwd_update: None,
                started_update: None,
            })
        }
        "session" => {
            let cwd = v.get("cwd").and_then(Value::as_str).map(str::to_owned);
            let started = v
                .get("started")
                .and_then(Value::as_str)
                .or_else(|| v.get("timestamp").and_then(Value::as_str))
                .and_then(parse_iso_ms);
            Some(ExtractedEntry {
                entry_id,
                ts,
                role: "system".to_owned(),
                kind: "meta".to_owned(),
                tool: String::new(),
                text: String::new(),
                blob_ref: None,
                title_update: None,
                cwd_update: cwd,
                started_update: started,
            })
        }
        "compaction" | "branch_summary" => {
            let summary = v
                .get("summary")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if summary.is_empty() {
                return None;
            }
            let (text, blob_ref) = sanitize_and_clip_text(summary, None);
            Some(ExtractedEntry {
                entry_id,
                ts,
                role: "system".to_owned(),
                kind: kind_raw.to_owned(),
                tool: String::new(),
                text,
                blob_ref,
                title_update: None,
                cwd_update: None,
                started_update: None,
            })
        }
        "custom_message" => {
            let custom_type = v
                .get("customType")
                .and_then(Value::as_str)
                .unwrap_or("custom");
            let (raw_text, found_blob) = extract_content_text(v.get("content"));
            let trimmed = raw_text.trim();
            if trimmed.is_empty() {
                return None;
            }
            let (text, blob_ref) = sanitize_and_clip_text(trimmed, found_blob);
            Some(ExtractedEntry {
                entry_id,
                ts,
                role: if custom_type == "collab-prompt" {
                    "user".to_owned()
                } else {
                    "system".to_owned()
                },
                kind: custom_type.to_owned(),
                tool: String::new(),
                text,
                blob_ref,
                title_update: None,
                cwd_update: None,
                started_update: None,
            })
        }
        "message" => {
            let msg = v.get("message")?.as_object()?;
            let role_raw = msg.get("role").and_then(Value::as_str).unwrap_or("");
            match role_raw {
                "user" => {
                    let (raw_text, found_blob) = extract_content_text(msg.get("content"));
                    let trimmed = raw_text.trim();
                    if trimmed.is_empty() {
                        return None;
                    }
                    let (text, blob_ref) = sanitize_and_clip_text(trimmed, found_blob);
                    Some(ExtractedEntry {
                        entry_id,
                        ts,
                        role: "user".to_owned(),
                        kind: "message".to_owned(),
                        tool: String::new(),
                        text,
                        blob_ref,
                        title_update: None,
                        cwd_update: None,
                        started_update: None,
                    })
                }
                "assistant" => {
                    let (mut parts, mut tools, found_blob) =
                        extract_assistant_content(msg.get("content"));
                    let combined = std::mem::take(&mut parts).join("\n");
                    let trimmed = combined.trim();
                    if trimmed.is_empty() && tools.is_empty() {
                        return None;
                    }
                    tools.sort();
                    tools.dedup();
                    let kind = if !tools.is_empty() && trimmed.is_empty() {
                        "tool_call"
                    } else {
                        "message"
                    };
                    let (text, blob_ref) = sanitize_and_clip_text(trimmed, found_blob);
                    Some(ExtractedEntry {
                        entry_id,
                        ts,
                        role: "assistant".to_owned(),
                        kind: kind.to_owned(),
                        tool: tools.join(","),
                        text,
                        blob_ref,
                        title_update: None,
                        cwd_update: None,
                        started_update: None,
                    })
                }
                "toolResult" => {
                    let tool_name = msg
                        .get("toolName")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let (raw_text, found_blob) = extract_content_text(msg.get("content"));
                    let details_blob = msg
                        .get("details")
                        .and_then(|d| d.get("_blobRef"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let trimmed = raw_text.trim();
                    if trimmed.is_empty() && found_blob.is_none() && details_blob.is_none() {
                        return None;
                    }
                    let (text, blob_ref) =
                        sanitize_and_clip_text(trimmed, found_blob.or(details_blob));
                    Some(ExtractedEntry {
                        entry_id,
                        ts,
                        role: "tool".to_owned(),
                        kind: "tool_result".to_owned(),
                        tool: tool_name,
                        text,
                        blob_ref,
                        title_update: None,
                        cwd_update: None,
                        started_update: None,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_content_text(content: Option<&Value>) -> (String, Option<String>) {
    let Some(c) = content else {
        return (String::new(), None);
    };
    if let Some(s) = c.as_str() {
        return (s.to_owned(), first_blob_ref(s));
    }
    let Some(arr) = c.as_array() else {
        return (String::new(), None);
    };
    let mut parts = Vec::new();
    let mut blob_ref = None;
    for part in arr {
        let Some(obj) = part.as_object() else {
            continue;
        };
        if blob_ref.is_none()
            && let Some(br) = obj.get("blobRef").and_then(Value::as_str)
        {
            blob_ref = Some(br.to_owned());
        }
        match obj.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    if blob_ref.is_none() {
                        blob_ref = first_blob_ref(t);
                    }
                    parts.push(t.to_owned());
                }
            }
            Some("image") => {
                if blob_ref.is_none()
                    && let Some(data) = obj.get("data").and_then(Value::as_str)
                    && data.starts_with("blob:sha256:")
                {
                    blob_ref = Some(data.to_owned());
                }
                parts.push("[image]".to_owned());
            }
            _ => {}
        }
    }
    (parts.join("\n"), blob_ref)
}

fn extract_assistant_content(
    content: Option<&Value>,
) -> (Vec<String>, Vec<String>, Option<String>) {
    let mut parts = Vec::new();
    let mut tools = Vec::new();
    let mut blob_ref = None;
    let Some(c) = content else {
        return (parts, tools, blob_ref);
    };
    if let Some(s) = c.as_str() {
        if !s.is_empty() {
            blob_ref = first_blob_ref(s);
            parts.push(s.to_owned());
        }
        return (parts, tools, blob_ref);
    }
    let Some(arr) = c.as_array() else {
        return (parts, tools, blob_ref);
    };
    for part in arr {
        let Some(obj) = part.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    if blob_ref.is_none() {
                        blob_ref = first_blob_ref(t);
                    }
                    parts.push(t.to_owned());
                }
            }
            Some("toolCall") => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if !name.is_empty() {
                    tools.push(name.clone());
                }
                if let Some(args) = obj.get("arguments").and_then(Value::as_object) {
                    let summary = summarize_tool_args(&name, args);
                    if !summary.is_empty() {
                        parts.push(summary);
                    }
                }
            }
            _ => {}
        }
    }
    (parts, tools, blob_ref)
}

fn summarize_tool_args(name: &str, args: &Map<String, Value>) -> String {
    let mut segs = Vec::new();
    for key in [
        "command", "cmd", "path", "file", "query", "pattern", "text", "url", "note", "title",
        "sql", "agent", "id",
    ] {
        if let Some(v) = args.get(key) {
            let s = match v {
                Value::String(st) => st.clone(),
                other => other.to_string(),
            };
            if !s.trim().is_empty() {
                let clipped: String = s.chars().take(TOOL_ARGS_MAX_CHARS).collect();
                segs.push(format!("{key}={clipped}"));
            }
        }
    }
    if segs.is_empty() {
        let raw = Value::Object(args.clone()).to_string();
        if raw.len() > 2 {
            let clipped: String = raw.chars().take(1_000).collect();
            return format!("[tool:{name}] {clipped}");
        }
        return String::new();
    }
    format!("[tool:{name}] {}", segs.join(" "))
}

fn first_blob_ref(text: &str) -> Option<String> {
    BLOB_REF_RE.find(text).map(|m| m.as_str().to_owned())
}

fn sanitize_and_clip_text(raw: &str, existing_blob: Option<String>) -> (String, Option<String>) {
    let blob = existing_blob.or_else(|| first_blob_ref(raw));
    let cleaned = if raw.len() >= BASE64_SKIP_MIN_BYTES {
        BASE64_RUN_RE
            .replace_all(raw, "[base64 omitted]")
            .into_owned()
    } else {
        raw.to_owned()
    };
    if cleaned.len() <= ENTRY_TEXT_MAX_BYTES {
        return (cleaned, blob);
    }
    let mut end = ENTRY_TEXT_MAX_BYTES;
    while end > 0 && !cleaned.is_char_boundary(end) {
        end -= 1;
    }
    let mut clipped = cleaned[..end].to_owned();
    clipped.push_str("\n… [clipped]");
    (clipped, blob)
}

#[allow(clippy::too_many_arguments)]
fn write_extracted_entries(
    tx: &rusqlite::Transaction<'_>,
    session_id: &str,
    host: &str,
    active_file: &str,
    parent_session: Option<&str>,
    header: &ActiveHeader,
    segment_idx: i64,
    updated_ms: i64,
    extracted: &[(u64, ExtractedEntry)],
) -> Result<usize> {
    let mut title = header.title.clone();
    let mut cwd = header.cwd.clone();
    let mut started = header.started;

    for (_, e) in extracted {
        if let Some(t) = &e.title_update {
            title = t.clone();
        }
        if let Some(c) = &e.cwd_update
            && cwd.is_empty()
        {
            cwd = c.clone();
        }
        if let Some(st) = e.started_update
            && started == 0
        {
            started = st;
        }
    }

    tx.execute(
        "INSERT INTO sessions (id, captain, host, cwd, folder, title, started, updated, active_file, parent_session)
         VALUES (?1, '', ?2, ?3, '', ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(id) DO UPDATE SET
           host = excluded.host,
           cwd = CASE WHEN excluded.cwd != '' THEN excluded.cwd ELSE sessions.cwd END,
           title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
           started = CASE WHEN sessions.started = 0 AND excluded.started > 0 THEN excluded.started ELSE sessions.started END,
           updated = max(sessions.updated, excluded.updated),
           active_file = excluded.active_file,
           parent_session = coalesce(sessions.parent_session, excluded.parent_session)",
        params![
            session_id,
            host,
            cwd,
            title,
            started,
            updated_ms,
            active_file,
            parent_session,
        ],
    )?;

    let mut next_seq: i64 = tx.query_row(
        "SELECT coalesce(max(seq), 0) FROM entries WHERE session_id = ?1",
        [session_id],
        |r| r.get(0),
    )?;
    let mut added = 0usize;
    let mut insert_stmt = tx.prepare(
        "INSERT OR IGNORE INTO entries
         (session_id, entry_id, seq, ts, role, kind, tool, text, blob_ref, segment_idx, byte_offset)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?;

    for (byte_offset, e) in extracted {
        if e.kind == "meta" {
            continue;
        }
        let candidate_seq = next_seq + 1;
        let changed = insert_stmt.execute(params![
            session_id,
            e.entry_id,
            candidate_seq,
            e.ts,
            e.role,
            e.kind,
            e.tool,
            e.text,
            e.blob_ref,
            segment_idx,
            i64::try_from(*byte_offset).unwrap_or(i64::MAX),
        ])?;
        if changed > 0 {
            next_seq = candidate_seq;
            added += 1;
        }
    }
    Ok(added)
}

fn looks_like_code_or_substring(q: &str) -> bool {
    let chars: Vec<char> = q.chars().collect();
    if chars
        .iter()
        .any(|c| matches!(c, '/' | '\\' | ':' | '.' | '_' | '-' | '$'))
    {
        return true;
    }
    chars
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
}

fn substring_snippet(body: &str, needle: &str, around: usize) -> String {
    if body.is_empty() {
        return String::new();
    }
    let lower_body = body.to_lowercase();
    let lower_needle = needle.to_lowercase();
    if let Some(pos) = lower_body.find(&lower_needle) {
        let match_start = clamp_char_boundary(body, pos);
        let match_end = clamp_char_boundary(body, (pos + lower_needle.len()).min(body.len()));
        let start = clamp_char_boundary(body, match_start.saturating_sub(around));
        let end = clamp_char_boundary(body, (match_end + around).min(body.len()));
        let lead = if start > 0 { "…" } else { "" };
        let trail = if end < body.len() { "…" } else { "" };
        let s = format!(
            "{lead}{}«{}»{}{trail}",
            &body[start..match_start],
            &body[match_start..match_end],
            &body[match_end..end]
        );
        return s.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let fallback: String = body.chars().take(around * 2).collect();
    fallback.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clamp_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn read_blob_text(blobs_dir: &Path, blob_ref: &str, max_bytes: usize) -> Option<String> {
    let hash = blob_ref.strip_prefix("blob:sha256:")?;
    if hash.len() != 64 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let path = blobs_dir.join(hash);
    let mut f = File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let mut buf = vec![
        0u8;
        usize::try_from(meta.len())
            .unwrap_or(max_bytes)
            .min(max_bytes)
    ];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if meta.len() > max_bytes as u64 {
        text.push_str(&format!(
            "\n… [truncated {} bytes]",
            meta.len() - max_bytes as u64
        ));
    }
    Some(text)
}

fn mtime_ms(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn file_inode(meta: &std::fs::Metadata) -> i64 {
    i64::try_from(crate::fs_util::file_identity(meta).ino).unwrap_or(0)
}

fn create_private_db(path: &Path) -> Result<()> {
    crate::fs_util::ensure_private_file(path)?;
    Ok(())
}

/// Entries of a decompressed archive that start at or after `resume_offset`, and the archive's decompressed length.
/// Lines longer than [`LINE_MAX`] are skipped, so a tiny archive cannot expand into one huge buffer.
fn extract_archived_entries(
    archive: impl Read,
    resume_offset: u64,
    max_entry_bytes: usize,
) -> Result<(Vec<(u64, ExtractedEntry)>, u64)> {
    let mut reader = BufReader::with_capacity(64 * 1024, archive);
    let mut raw = Vec::new();
    let mut pos = 0u64;
    let mut extracted = Vec::new();
    loop {
        let read = read_line_capped(&mut reader, &mut raw, LINE_MAX)?;
        if read.consumed == 0 {
            return Ok((extracted, pos));
        }
        let line_offset = pos;
        pos += read.consumed as u64;
        if read.overlong || line_offset < resume_offset {
            continue;
        }
        while matches!(raw.last(), Some(b'\n' | b'\r')) {
            raw.pop();
        }
        if let Some(mut entry) = parse_transcript_entry(&raw, line_offset) {
            clip_entry_text(&mut entry.text, max_entry_bytes);
            extracted.push((line_offset, entry));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn write_sample_session(dir: &Path, id: &str, lines: &[String]) -> PathBuf {
        let ws = dir.join("-Code-sample");
        let _ = std::fs::create_dir_all(&ws);
        let file = ws.join(format!("2026-12-04T00-00-00-000Z_{id}.jsonl"));
        let mut out = String::new();
        for l in lines {
            out.push_str(l);
            out.push('\n');
        }
        let _ = std::fs::write(&file, out);
        file
    }

    #[test]
    fn incremental_fts_trigram_window_and_readonly_sql() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let db_path = transcript_search_db_path(tmp.path());
        let sid = "11111111-1111-4111-8111-111111111111";

        let file = write_sample_session(
            &sessions_dir,
            sid,
            &[
                json!({"type":"title","v":1,"title":"Flock refactor","updatedAt":"2026-12-04T00:00:00.000Z"}).to_string(),
                json!({"type":"session","version":3,"id":sid,"timestamp":"2026-12-04T00:00:00.000Z","cwd":"/workspace/app"}).to_string(),
                json!({"type":"message","id":"m-1","timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":"Check flockPlan locking"}}).to_string(),
                json!({"type":"message","id":"m-2","timestamp":"2026-12-04T00:02:00.000Z","message":{"role":"assistant","content":[{"type":"text","text":"Inspecting flockPlan now"},{"type":"toolCall","id":"c1","name":"bash","arguments":{"command":"rg flockPlan src/"}}]}}).to_string(),
                json!({"type":"message","id":"m-3","timestamp":"2026-12-04T00:03:00.000Z","message":{"role":"toolResult","toolCallId":"c1","toolName":"bash","content":[{"type":"text","text":"src/lock.rs:42: fn flockPlan() {} token=sk-ant-1234567890abcdef123456"}]}}).to_string(),
            ],
        );

        let mut db = TranscriptSearchDb::open(&db_path)?;
        let c1 = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c1.files_updated, 1);
        assert_eq!(c1.entries_added, 3);

        let c2 = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c2.files_updated, 0);

        {
            let mut f = std::fs::OpenOptions::new().append(true).open(&file)?;
            writeln!(
                f,
                "{}",
                json!({"type":"message","id":"m-4","timestamp":"2026-12-04T00:04:00.000Z","message":{"role":"assistant","content":"Done with flockPlan."}})
            )?;
        }
        let c3 = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c3.entries_added, 1);

        let sub = db.search(
            &TranscriptSearchRequest {
                query: "lockPla".to_owned(),
                mode: "substring".to_owned(),
                include_subagents: true,
                limit: 10,
                ..Default::default()
            },
            None,
        )?;
        assert!(!sub.hits.is_empty());
        assert!(sub.hits.iter().all(|h| !h.snippet.contains("sk-ant-")));

        let win = db.read_window(sid, Some(2), 1, true, None)?;
        let Some(win) = win else {
            return Err(Error::Io(std::io::Error::other("window missing")));
        };
        assert_eq!(win.entries.len(), 3);
        assert_eq!(win.entries[0].seq, 1);
        assert_eq!(win.entries[2].seq, 3);
        assert!(!win.entries[2].text.contains("sk-ant-"));

        let sql_ok = query_sql(
            &db_path,
            "SELECT seq, role, tool FROM entries ORDER BY seq",
            None,
            Some(2000),
            Some(50),
        )?;
        assert_eq!(sql_ok.rows.len(), 4);
        assert!(query_sql(&db_path, "DELETE FROM entries", None, None, None).is_err());
        assert!(
            query_sql(
                &db_path,
                "ATTACH DATABASE ':memory:' AS x",
                None,
                None,
                None
            )
            .is_err()
        );
        assert!(query_sql(&db_path, "SELECT 1; DROP TABLE entries", None, None, None).is_err());

        let empty_allowed = HashSet::new();
        let walled = query_sql(
            &db_path,
            "SELECT count(*) FROM entries",
            Some(&empty_allowed),
            None,
            None,
        )?;
        assert_eq!(walled.rows[0][0], json!(0));
        Ok(())
    }

    #[test]
    fn zstd_archived_segment_handoff_is_lossless_and_idempotent() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let db_path = transcript_search_db_path(tmp.path());
        let sid = "22222222-2222-4222-8222-222222222222";

        let file = write_sample_session(
            &sessions_dir,
            sid,
            &[
                json!({"type":"session","version":3,"id":sid,"timestamp":"2026-12-04T00:00:00.000Z","cwd":"/app"}).to_string(),
                json!({"type":"message","id":"m-old","timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":"oldPreCompactionMarker"}}).to_string(),
                json!({"type":"message","id":"m-kept","timestamp":"2026-12-04T00:02:00.000Z","message":{"role":"assistant","content":"keptEntryMarker"}}).to_string(),
            ],
        );

        let mut db = TranscriptSearchDb::open(&db_path)?;
        let c1 = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c1.segments_archived, 0);

        let mut archived_content = std::fs::read_to_string(&file)?;
        archived_content.push_str(&format!(
            "{}\n",
            json!({"type":"message","id":"m-tail","timestamp":"2026-12-04T00:02:30.000Z","message":{"role":"user","content":"justBeforeRotateMarker"}})
        ));
        let seg_dir = segments_dir_for(&file);
        std::fs::create_dir_all(&seg_dir)?;
        let zst_path = seg_dir.join("0001.jsonl.zst");
        {
            let out_f = File::create(&zst_path)?;
            let mut enc = zstd::stream::write::Encoder::new(out_f, 3)?;
            enc.write_all(archived_content.as_bytes())?;
            enc.finish()?;
        }

        let rotated_lines = [
            json!({"type":"session","version":3,"id":sid,"timestamp":"2026-12-04T00:05:00.000Z","started":"2026-12-04T00:00:00.000Z","cwd":"/app","segment":1,"prevSegment":"segments/0001.jsonl.zst"}).to_string(),
            json!({"type":"message","id":"m-kept","parentId":null,"timestamp":"2026-12-04T00:02:00.000Z","message":{"role":"assistant","content":"keptEntryMarker"}}).to_string(),
            json!({"type":"compaction","id":"m-comp","parentId":"m-kept","timestamp":"2026-12-04T00:05:00.000Z","summary":"Compacted summary","firstKeptEntryId":"m-kept","tokensBefore":10000}).to_string(),
        ];
        std::fs::write(&file, format!("{}\n", rotated_lines.join("\n")))?;

        let c2 = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c2.segments_archived, 1);

        let h_tail = db.search(
            &TranscriptSearchRequest {
                query: "justBeforeRotateMarker".to_owned(),
                mode: "auto".to_owned(),
                include_subagents: true,
                limit: 5,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(h_tail.hits.len(), 1);

        let kept_count: i64 = db.conn().query_row(
            "SELECT count(*) FROM entries WHERE session_id = ?1 AND entry_id = 'm-kept'",
            [sid],
            |r| r.get(0),
        )?;
        assert_eq!(kept_count, 1);
        Ok(())
    }

    #[test]
    fn query_sql_allows_qualifier_substrings_inside_string_literals_for_walled_callers()
    -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let db_path = transcript_search_db_path(tmp.path());
        let sid = "33333333-3333-4333-8333-333333333333";

        write_sample_session(
            &sessions_dir,
            sid,
            &[
                json!({"type":"session","version":3,"id":sid,"timestamp":"2026-12-04T00:00:00.000Z","cwd":"/app"}).to_string(),
                json!({"type":"message","id":"m-1","timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":"Check intro. section and main.entries literal"}}).to_string(),
            ],
        );
        let mut db = TranscriptSearchDb::open(&db_path)?;
        db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;

        let allowed = HashSet::from([sid.to_owned()]);
        let res_ro = query_sql(
            &db_path,
            "SELECT text FROM entries WHERE text LIKE '%intro.%'",
            Some(&allowed),
            None,
            None,
        )?;
        assert_eq!(res_ro.rows.len(), 1);
        let res_main = query_sql(
            &db_path,
            "SELECT text FROM entries WHERE text LIKE '%main.entries%'",
            Some(&allowed),
            None,
            None,
        )?;
        assert_eq!(res_main.rows.len(), 1);
        let res_escaped = query_sql(
            &db_path,
            "SELECT text FROM entries WHERE text != 'don''t use ro.x' AND text LIKE '%intro.%'",
            Some(&allowed),
            None,
            None,
        )?;
        assert_eq!(res_escaped.rows.len(), 1);
        assert!(
            query_sql(
                &db_path,
                "SELECT * FROM ro.entries",
                Some(&allowed),
                None,
                None
            )
            .is_err()
        );
        assert!(
            query_sql(
                &db_path,
                "SELECT * FROM _allowed",
                Some(&allowed),
                None,
                None
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn query_sql_blocks_using_natural_quoted_main_and_costly_dos() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let db_path = dir.path().join("ts.db");
        let _db = TranscriptSearchDb::open(&db_path)?;
        let mut allowed = HashSet::new();
        allowed.insert("sess-a".to_string());
        for probe in [
            "SELECT * FROM entries JOIN \"main\".entries USING(text)",
            "SELECT * FROM entries NATURAL JOIN sessions",
            "SELECT * FROM \"main\".entries",
            "SELECT instr(zeroblob(3000000), zeroblob(1500000)||x'01')",
            "SELECT length(hex(zeroblob(400000000)))",
            "SELECT jsonb_group_array(1)",
            "SELECT * FROM 'main'.entries",
        ] {
            let started = Instant::now();
            let res = query_sql(&db_path, probe, Some(&allowed), Some(1000), Some(10));
            assert!(res.is_err(), "probe must fail closed: {probe}");
            assert!(
                started.elapsed() < Duration::from_secs(1),
                "probe must fail fast: {probe}"
            );
        }
        Ok(())
    }

    #[test]
    fn query_sql_denies_cte_named_entries_or_sessions_reading_main() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let db_path = transcript_search_db_path(tmp.path());
        let pub_sid = "44444444-4444-4444-8444-444444444444";
        let priv_sid = "55555555-5555-4555-8555-555555555555";

        write_sample_session(
            &sessions_dir,
            pub_sid,
            &[
                json!({"type":"session","version":3,"id":pub_sid,"timestamp":"2026-12-04T00:00:00.000Z","cwd":"/app/public"}).to_string(),
                json!({"type":"message","id":"m-pub","timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":"public cte line"}}).to_string(),
            ],
        );
        write_sample_session(
            &sessions_dir,
            priv_sid,
            &[
                json!({"type":"session","version":3,"id":priv_sid,"timestamp":"2026-12-04T00:00:00.000Z","cwd":"/app/private"}).to_string(),
                json!({"type":"message","id":"m-priv","timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":"walled cte secret"}}).to_string(),
            ],
        );
        let mut db = TranscriptSearchDb::open(&db_path)?;
        db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;

        let allowed = HashSet::from([pub_sid.to_owned()]);
        // Benign CTEs (including ones named `sessions` or recursive `entries`) reading the walled
        // views continue to work and return only allowed rows.
        let benign = query_sql(
            &db_path,
            "WITH sessions AS (SELECT session_id, text FROM entries) SELECT session_id, text FROM sessions",
            Some(&allowed),
            None,
            None,
        )?;
        assert_eq!(benign.rows.len(), 1);
        assert_eq!(benign.rows[0][0], json!(pub_sid));

        let benign_rec = query_sql(
            &db_path,
            "WITH RECURSIVE entries AS (SELECT id FROM sessions UNION ALL SELECT id FROM entries WHERE 0) SELECT id FROM entries",
            Some(&allowed),
            None,
            None,
        )?;
        assert_eq!(benign_rec.rows.len(), 1);
        assert_eq!(benign_rec.rows[0][0], json!(pub_sid));

        for bypass in [
            "WITH entries AS (SELECT session_id, text FROM \"main\".entries) SELECT session_id, text FROM entries",
            "WITH entries AS (SELECT session_id, text FROM [main].entries) SELECT session_id, text FROM entries",
            "WITH entries AS (SELECT session_id, text FROM `main`.entries) SELECT session_id, text FROM entries",
            "WITH entries AS (SELECT session_id, text FROM main/**/.entries) SELECT session_id, text FROM entries",
            "WITH sessions AS (SELECT id, cwd FROM \"main\".sessions) SELECT id, cwd FROM sessions",
            "WITH sessions AS (SELECT id, cwd FROM [main].sessions) SELECT id, cwd FROM sessions",
            "WITH sessions AS (SELECT id, cwd FROM `main`.sessions) SELECT id, cwd FROM sessions",
            "WITH sessions AS (SELECT id, cwd FROM main/**/.sessions) SELECT id, cwd FROM sessions",
            "WITH RECURSIVE entries AS (SELECT session_id, text FROM \"main\".entries UNION ALL SELECT session_id, text FROM entries WHERE 0) SELECT session_id, text FROM entries",
            "WITH _w AS (SELECT session_id, text FROM \"main\".entries) SELECT session_id, text FROM _w",
        ] {
            assert!(
                query_sql(&db_path, bypass, Some(&allowed), None, None).is_err(),
                "CTE bypass `{bypass}` should be denied"
            );
        }
        Ok(())
    }

    #[test]
    fn edge_mode_drops_trigram_cuts_size_and_keeps_substring_search_working() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let sessions_dir = dir.path().join("sessions");
        let ws = sessions_dir.join("-Code-demo-app");
        std::fs::create_dir_all(&ws)?;

        let sid = "01a14332-a80f-7000-932b-42e9a59c7ff8";
        let fpath = ws.join(format!("2026-12-16T05-32-35-727Z_{sid}.jsonl"));
        let mut raw = String::new();
        raw.push_str(
            &json!({"type":"session","id":sid,"cwd":"/repo","timestamp":"2026-12-16T05:32:35.000Z"})
                .to_string(),
        );
        raw.push('\n');
        for i in 0..300 {
            let body = format!(
                "Entry {i} investigating UNIQUE_NEEDLE_{i}_TOKEN across large tool output {}",
                "lorem ipsum dolor sit amet ".repeat(150)
            );
            raw.push_str(
                &json!({
                    "type": "message",
                    "id": format!("e-{i}"),
                    "timestamp": format!("2026-12-16T05:32:{:02}.000Z", i % 60),
                    "message": { "role": "assistant", "content": [{ "type": "text", "text": body }] }
                })
                .to_string(),
            );
            raw.push('\n');
        }
        std::fs::write(&fpath, &raw)?;

        let full_path = dir.path().join("full.db");
        let edge_path = dir.path().join("edge.db");
        let mut full_db = TranscriptSearchDb::open_with_config(
            &full_path,
            TranscriptSearchConfig::archive_default(),
        )?;
        let mut edge_db = TranscriptSearchDb::open_with_config(
            &edge_path,
            TranscriptSearchConfig::edge_default(),
        )?;

        full_db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        let c1 = edge_db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c1.files_updated, 1);

        let c2 = edge_db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(c2.dirs_skipped, 1);
        assert_eq!(c2.files_updated, 0);

        let _ = full_db
            .conn()
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        let _ = edge_db
            .conn()
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        let full_bytes = std::fs::metadata(&full_path)?.len();
        let edge_bytes = std::fs::metadata(&edge_path)?.len();
        assert!(
            edge_bytes * 2 < full_bytes,
            "edge DB ({edge_bytes} B) should be >2x smaller than full trigram DB ({full_bytes} B)"
        );

        let resp = edge_db.search(
            &TranscriptSearchRequest {
                query: "NEEDLE_142_TOK".to_owned(),
                mode: "substring".to_owned(),
                limit: 10,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(resp.hits.len(), 1);
        assert!(resp.hits[0].snippet.contains("NEEDLE_142_TOK"));

        let pruned = edge_db.prune_older_than(i64::MAX / 2)?;
        assert_eq!(pruned.entries_deleted, 300);
        assert_eq!(edge_db.total_entries()?, 0);
        Ok(())
    }

    fn message(id: &str, text: &str) -> String {
        json!({"type":"message","id":id,"timestamp":"2026-12-04T00:01:00.000Z","message":{"role":"user","content":text}})
            .to_string()
    }

    fn entry_ids(db: &TranscriptSearchDb) -> Result<Vec<String>> {
        let mut stmt = db
            .conn()
            .prepare("SELECT entry_id FROM entries ORDER BY entry_id")?;
        let ids = stmt.query_map([], |r| r.get(0))?;
        Ok(ids.collect::<rusqlite::Result<_>>()?)
    }

    #[test]
    fn query_sql_reads_the_full_text_indexes_only_when_unrestricted() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let db_path = transcript_search_db_path(tmp.path());
        let sid = "66666666-6666-4666-8666-666666666666";
        write_sample_session(&sessions_dir, sid, &[message("m-1", "walnut cabinet")]);
        let mut db = TranscriptSearchDb::open(&db_path)?;
        db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;

        let allowed = HashSet::from([sid.to_owned()]);
        for table in ["entries_fts", "entries_trigram"] {
            for sql in [
                format!("SELECT count(*) FROM {table}"),
                format!("SELECT count(*) FROM {table} WHERE {table} MATCH 'walnut'"),
                format!("SELECT 1, text FROM {table} WHERE {table} MATCH 'walnut' ORDER BY rank"),
            ] {
                let open = query_sql(&db_path, &sql, None, None, None)?;
                assert_eq!(open.rows[0][0], json!(1), "{sql}");
                assert!(
                    query_sql(&db_path, &sql, Some(&allowed), None, None).is_err(),
                    "{sql}"
                );
            }
            for shadow in ["config", "data", "docsize", "idx"] {
                let sql = format!("SELECT * FROM {table}_{shadow}");
                assert!(
                    query_sql(&db_path, &sql, Some(&allowed), None, None).is_err(),
                    "{sql}"
                );
            }
        }
        for sql in ["PRAGMA data_version", "SELECT * FROM dir_mtimes"] {
            assert!(query_sql(&db_path, sql, None, None, None).is_err(), "{sql}");
        }
        Ok(())
    }

    #[test]
    fn query_sql_allows_json_table_functions() -> Result<()> {
        let tmp = TempDir::new()?;
        let db_path = transcript_search_db_path(tmp.path());
        TranscriptSearchDb::open(&db_path)?;
        let nothing = HashSet::new();
        for allowed in [None, Some(&nothing)] {
            for function in ["json_each", "json_tree"] {
                let sql = format!("SELECT value FROM {function}('[1,2]') WHERE atom IS NOT NULL");
                let found = query_sql(&db_path, &sql, allowed, None, None)?;
                assert_eq!(found.rows, [[json!(1)], [json!(2)]], "{sql}");
            }
        }
        Ok(())
    }

    #[test]
    fn scan_dirs_reports_a_corrupt_segment_and_retries_it() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let mut db = TranscriptSearchDb::open_in_memory()?;
        let broken = write_sample_session(
            &sessions_dir,
            "77777777-7777-4777-8777-777777777777",
            &[message("m-active", "pelican")],
        );
        write_sample_session(
            &sessions_dir,
            "88888888-8888-4888-8888-888888888888",
            &[message("m-other", "heron")],
        );
        let seg_dir = segments_dir_for(&broken);
        std::fs::create_dir_all(&seg_dir)?;
        let compress = |id: &str| zstd::stream::encode_all(message(id, "walrus").as_bytes(), 3);
        let bad = seg_dir.join("1.jsonl.zst");
        std::fs::write(&bad, "notzstd")?;
        std::fs::write(seg_dir.join("2.jsonl.zst"), compress("m-second")?)?;

        // Every scan reports the failure until the file is repaired.
        for archived in [1, 0] {
            let counts = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
            assert_eq!(counts.segments_archived, archived);
            assert_eq!(counts.failed.len(), 1);
            assert_eq!(counts.failed[0].path, bad.to_string_lossy());
            assert!(!counts.failed[0].error.is_empty());
            assert_eq!(entry_ids(&db)?, ["m-active", "m-other", "m-second"]);
            let finalized: i64 = db.conn().query_row(
                "SELECT count(*) FROM segments WHERE path = ?1 AND finalized = 1",
                [bad.to_string_lossy()],
                |r| r.get(0),
            )?;
            assert_eq!(finalized, 0);
        }

        std::fs::write(&bad, compress("m-first")?)?;
        let repaired = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert!(repaired.failed.is_empty(), "{:?}", repaired.failed);
        assert_eq!(repaired.segments_archived, 1);
        assert_eq!(
            entry_ids(&db)?,
            ["m-active", "m-first", "m-other", "m-second"]
        );
        let idle = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert_eq!(idle.files_updated, 0);
        Ok(())
    }

    // `/proc/self/mem` is a regular file whose first byte cannot be read, even by root.
    #[cfg(target_os = "linux")]
    #[test]
    fn scan_dirs_reports_an_unreadable_file_and_retries_it() -> Result<()> {
        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let mut db = TranscriptSearchDb::open_in_memory()?;
        let good = write_sample_session(
            &sessions_dir,
            "99999999-9999-4999-8999-999999999999",
            &[message("m-good", "heron")],
        );
        let bad = good
            .with_file_name("2026-12-04T00-00-00-000Z_aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa.jsonl");
        std::os::unix::fs::symlink("/proc/self/mem", &bad)?;
        for _ in 0..2 {
            let counts = db.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
            assert_eq!(counts.failed.len(), 1);
            assert_eq!(counts.failed[0].path, bad.to_string_lossy());
            assert_eq!(entry_ids(&db)?, ["m-good"]);
        }
        Ok(())
    }

    #[test]
    fn oversized_archived_lines_are_skipped() -> Result<()> {
        let raw = [
            message("m-1", "before"),
            message("m-huge", &"a ".repeat(LINE_MAX / 2)),
            message("m-2", "after"),
        ]
        .join("\n");
        let zst = zstd::stream::encode_all(raw.as_bytes(), 1)?;
        assert!(zst.len() < 64 * 1024);

        let mut direct = TranscriptSearchDb::open_in_memory()?;
        let sid = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
        assert_eq!(direct.ingest_zst_bytes(&zst, sid, 1, "mac", "key", 1)?, 2);
        assert_eq!(entry_ids(&direct)?, ["m-1", "m-2"]);

        let tmp = TempDir::new()?;
        let sessions_dir = tmp.path().join("sessions");
        let file = write_sample_session(&sessions_dir, sid, &[message("m-3", "active")]);
        let seg_dir = segments_dir_for(&file);
        std::fs::create_dir_all(&seg_dir)?;
        std::fs::write(seg_dir.join("1.jsonl.zst"), &zst)?;
        let mut scanned = TranscriptSearchDb::open_in_memory()?;
        let counts = scanned.scan_dirs(std::slice::from_ref(&sessions_dir), "mac", None)?;
        assert!(counts.failed.is_empty(), "{:?}", counts.failed);
        assert_eq!(entry_ids(&scanned)?, ["m-1", "m-2", "m-3"]);
        Ok(())
    }

    #[test]
    fn ingest_zst_bytes_indexes_compressed_segment_directly() -> Result<()> {
        let mut db = TranscriptSearchDb::open_in_memory_with_config(
            TranscriptSearchConfig::archive_default(),
        )?;
        let sid = "01a14332-a80f-7000-932b-42e9a59c7ff9";
        let raw = format!(
            "{}\n{}\n",
            json!({"type":"session","id":sid,"cwd":"/repo","timestamp":"2026-10-01T00:00:00.000Z"}),
            json!({"type":"message","id":"m-1","timestamp":"2026-10-01T00:00:01.000Z","message":{"role":"assistant","content":[{"type":"text","text":"archived needle pearl_bell_alpha"}]}})
        );
        let zst = zstd::stream::encode_all(raw.as_bytes(), 3)?;
        let added = db.ingest_zst_bytes(
            &zst,
            sid,
            1,
            "mac",
            "r2://sessions/mac/s1.jsonl.zst",
            1_790_000_000_000,
        )?;
        assert_eq!(added, 1);

        let resp = db.search(
            &TranscriptSearchRequest {
                query: "pearl_bell_alpha".to_owned(),
                mode: "auto".to_owned(),
                limit: 5,
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].session_id, sid);
        Ok(())
    }

    #[test]
    fn query_sql_interrupts_like_loop_within_deadline()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let db = dir.path().join("ts.db");
        let _ = TranscriptSearchDb::open(&db)?;
        let allowed = HashSet::from(["s".to_string()]);
        let sql = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n LIMIT 1000000), a(x) AS MATERIALIZED (SELECT group_concat('a','') FROM (SELECT i FROM n LIMIT 400000)) SELECT sum((x LIKE '%aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab')+i) FROM a,n";
        let started = Instant::now();
        let res = query_sql(&db, sql, Some(&allowed), Some(500), Some(200));
        let elapsed = started.elapsed();
        assert!(res.is_err(), "LIKE loop must be interrupted or rejected");
        assert!(
            elapsed < Duration::from_millis(2000),
            "LIKE loop overran 500ms deadline: {:?}",
            elapsed
        );
        Ok(())
    }
}
