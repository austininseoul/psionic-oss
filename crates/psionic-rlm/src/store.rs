//! Owner of the writable memory database.
//!
//! Text is scrubbed before it is stored: a query can slice or encode a stored secret into a
//! form that output scrubbing cannot recognise.

use std::{path::Path, time::Duration};

use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Result, RlmError,
    scrub::scrub,
    search::{Embedder, HashEmbedder},
};

/// Longest accepted strategy field, in characters.
const MAX_STRATEGY_CHARS: usize = 8_000;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS entries(
    id INTEGER PRIMARY KEY, scope TEXT NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
    ts TEXT NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, blob TEXT NULL,
    UNIQUE(scope, session_id, seq));
CREATE TABLE IF NOT EXISTS docs(
    id INTEGER PRIMARY KEY, scope TEXT NOT NULL, path TEXT NOT NULL, title TEXT NOT NULL,
    ts TEXT NOT NULL, text TEXT NOT NULL, UNIQUE(scope, path));
CREATE TABLE IF NOT EXISTS blobs(
    sha256 TEXT NOT NULL, scope TEXT NOT NULL, data BLOB NOT NULL, PRIMARY KEY(scope, sha256));
CREATE TABLE IF NOT EXISTS ingested(
    scope TEXT NOT NULL, source TEXT NOT NULL, entry_id INTEGER NOT NULL,
    PRIMARY KEY(scope, source, entry_id));
CREATE TABLE IF NOT EXISTS vectors(
    kind TEXT NOT NULL, item_id INTEGER NOT NULL, scope TEXT NOT NULL, v BLOB NOT NULL,
    PRIMARY KEY(kind, item_id));
CREATE TABLE IF NOT EXISTS retrieval_strategies(
    id INTEGER PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL, when_text TEXT NOT NULL,
    recipe TEXT NOT NULL, verified_by_session TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(scope, name));

CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text, content='entries', content_rowid='id', tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS entries_tri USING fts5(
    text, content='entries', content_rowid='id', tokenize='trigram');
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    title, text, content='docs', content_rowid='id', tokenize='porter unicode61');
CREATE VIRTUAL TABLE IF NOT EXISTS docs_tri USING fts5(
    title, text, content='docs', content_rowid='id', tokenize='trigram');

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
    INSERT INTO entries_tri(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO entries_tri(entries_tri, rowid, text) VALUES ('delete', old.id, old.text);
    DELETE FROM vectors WHERE kind = 'entry' AND item_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO entries_tri(entries_tri, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
    INSERT INTO entries_tri(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
    INSERT INTO docs_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
    INSERT INTO docs_tri(rowid, title, text) VALUES (new.id, new.title, new.text);
END;
CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, text) VALUES ('delete', old.id, old.title, old.text);
    INSERT INTO docs_tri(docs_tri, rowid, title, text) VALUES ('delete', old.id, old.title, old.text);
    DELETE FROM vectors WHERE kind = 'doc' AND item_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, text) VALUES ('delete', old.id, old.title, old.text);
    INSERT INTO docs_tri(docs_tri, rowid, title, text) VALUES ('delete', old.id, old.title, old.text);
    INSERT INTO docs_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
    INSERT INTO docs_tri(rowid, title, text) VALUES (new.id, new.title, new.text);
END;
";

/// A retrieval recipe verified by an earlier session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Strategy {
    pub name: String,
    pub when: String,
    pub recipe: String,
    pub verified_by_session: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NewEntry {
    pub session_id: String,
    pub seq: i64,
    pub ts: String,
    pub role: String,
    pub kind: String,
    pub text: String,
    /// `blob:sha256:<hex>` reference returned by [`Store::put_blob`].
    pub blob: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NewDoc {
    pub path: String,
    pub title: String,
    pub ts: String,
    pub text: String,
}

impl Strategy {
    /// Rejects empty, oversized or secret-bearing fields.
    pub fn validate(&self) -> Result<()> {
        for (field, value) in [
            ("name", &self.name),
            ("when", &self.when),
            ("recipe", &self.recipe),
            ("verifiedBySession", &self.verified_by_session),
        ] {
            if value.trim().is_empty() {
                return Err(RlmError::Invalid(format!("strategy {field} is empty")));
            }
            if value.chars().nth(MAX_STRATEGY_CHARS).is_some() {
                return Err(RlmError::Invalid(format!(
                    "strategy {field} exceeds {MAX_STRATEGY_CHARS} characters"
                )));
            }
            if scrub(value) != value.as_str() {
                return Err(RlmError::Invalid(format!(
                    "strategy {field} contains a secret"
                )));
            }
        }
        Ok(())
    }
}

pub struct Store {
    conn: Connection,
}

impl Store {
    /// Opens or creates the database in WAL mode. Safe to call repeatedly.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.query_row("PRAGMA journal_mode = WAL", [], |_| Ok(()))?;
        conn.execute_batch("PRAGMA synchronous = NORMAL;")?;
        conn.execute_batch(&format!("BEGIN IMMEDIATE;{SCHEMA}COMMIT;"))?;
        Ok(Self { conn })
    }

    /// Upserts by `(scope, session_id, seq)` in one transaction; identical rows are untouched.
    pub fn insert_entries(&mut self, scope: &str, entries: &[NewEntry]) -> Result<()> {
        let tx = self.write_tx()?;
        {
            let mut upsert = tx.prepare(
                "INSERT INTO entries(scope, session_id, seq, ts, role, kind, text, blob)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(scope, session_id, seq) DO UPDATE SET
                    ts = excluded.ts, role = excluded.role, kind = excluded.kind,
                    text = excluded.text, blob = excluded.blob
                 WHERE ts IS NOT excluded.ts OR role IS NOT excluded.role
                    OR kind IS NOT excluded.kind OR text IS NOT excluded.text
                    OR blob IS NOT excluded.blob
                 RETURNING id",
            )?;
            for e in entries {
                let text = scrub(&e.text);
                let id: Option<i64> = upsert
                    .query_row(
                        params![
                            scope,
                            scrub(&e.session_id),
                            e.seq,
                            scrub(&e.ts),
                            scrub(&e.role),
                            scrub(&e.kind),
                            text,
                            e.blob.as_deref().map(scrub)
                        ],
                        |r| r.get(0),
                    )
                    .optional()?;
                if let Some(id) = id {
                    put_vector(&tx, "entry", id, scope, &text)?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Appends what `source` (a transcript file) has not contributed to one session before and
    /// returns how many messages were added. Never changes a stored row. Known messages are a
    /// run this source already holds, a start of `entries` repeating the end of what it holds,
    /// or the common prefix of an edited file; the same text from another source is new.
    /// `ingested` tracks the source's latest version, so an edit is appended only once.
    pub fn append_entries(
        &mut self,
        scope: &str,
        source: &str,
        session_id: &str,
        entries: &[NewEntry],
    ) -> Result<usize> {
        // Compared in the form they are stored in.
        let clean = |s: &str| scrub(s).into_owned();
        let (source, session) = (clean(source), clean(session_id));
        let rows: Vec<[Option<String>; 5]> = entries
            .iter()
            .map(|e| {
                [
                    Some(clean(&e.ts)),
                    Some(clean(&e.role)),
                    Some(clean(&e.kind)),
                    Some(clean(&e.text)),
                    e.blob.as_deref().map(clean),
                ]
            })
            .collect();
        // Read and written in one transaction, so concurrent ingests cannot pick the same seq.
        let tx = self.write_tx()?;
        let added = {
            let (ids, held): (Vec<i64>, Vec<[Option<String>; 5]>) = tx
                .prepare(
                    "SELECT e.id, e.ts, e.role, e.kind, e.text, e.blob
                     FROM ingested i JOIN entries e ON e.id = i.entry_id
                     WHERE i.scope = ?1 AND i.source = ?2 AND e.session_id = ?3 ORDER BY e.seq",
                )?
                .query_map(params![scope, source, session], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        [r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?],
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            let known = if rows.is_empty() || held.windows(rows.len()).any(|w| w == rows) {
                rows.len()
            } else {
                // A single repeated message is too weak a sign unless it is all that is held.
                let tail = (1..=held.len().min(rows.len()))
                    .rev()
                    .find(|&k| (k > 1 || k == held.len()) && held.ends_with(&rows[..k]))
                    .unwrap_or(0);
                let prefix = held.iter().zip(&rows).take_while(|(a, b)| a == b).count();
                if prefix > tail {
                    for id in &ids[prefix..] {
                        tx.execute(
                            "DELETE FROM ingested
                             WHERE scope = ?1 AND source = ?2 AND entry_id = ?3",
                            params![scope, source, id],
                        )?;
                    }
                }
                prefix.max(tail)
            };
            let next: i64 = tx.query_row(
                "SELECT coalesce(max(seq) + 1, 0) FROM entries WHERE scope = ?1 AND session_id = ?2",
                params![scope, session],
                |r| r.get(0),
            )?;
            for (seq, row) in (next..).zip(&rows[known..]) {
                let [ts, role, kind, text, blob] = row;
                tx.execute(
                    "INSERT INTO entries(scope, session_id, seq, ts, role, kind, text, blob)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![scope, session, seq, ts, role, kind, text, blob],
                )?;
                let id = tx.last_insert_rowid();
                tx.execute(
                    "INSERT OR REPLACE INTO ingested(scope, source, entry_id) VALUES (?1, ?2, ?3)",
                    params![scope, source, id],
                )?;
                put_vector(&tx, "entry", id, scope, text.as_deref().unwrap_or_default())?;
            }
            rows.len() - known
        };
        tx.commit()?;
        Ok(added)
    }

    /// Adds a document without replacing one: different content under a taken path is stored
    /// as `path~2`, `path~3`, …. Returns false when the content is already stored.
    pub fn add_doc(&mut self, scope: &str, doc: &NewDoc) -> Result<bool> {
        let (path, title) = (scrub(&doc.path), scrub(&doc.title));
        let (ts, text) = (scrub(&doc.ts), scrub(&doc.text));
        let tx = self.write_tx()?;
        let mut name = path.to_string();
        let mut n = 1;
        loop {
            let held: Option<String> = tx
                .query_row(
                    "SELECT text FROM docs WHERE scope = ?1 AND path = ?2",
                    params![scope, name],
                    |r| r.get(0),
                )
                .optional()?;
            match held {
                None => break,
                Some(held) if held == text.as_ref() => return Ok(false),
                Some(_) => {
                    n += 1;
                    name = format!("{path}~{n}");
                }
            }
        }
        tx.execute(
            "INSERT INTO docs(scope, path, title, ts, text) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![scope, name, title, ts, text],
        )?;
        let id = tx.last_insert_rowid();
        put_vector(&tx, "doc", id, scope, &format!("{title}\n{text}"))?;
        tx.commit()?;
        Ok(true)
    }

    /// Whether the file at `path` holds this schema (`true`) or nothing at all (`false`);
    /// any other database is an error. Writes nothing.
    pub fn inspect(path: impl AsRef<Path>) -> Result<bool> {
        let path = path.as_ref();
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        let (tables, ours): (i64, i64) = conn.query_row(
            "SELECT count(*),
                    count(*) FILTER (WHERE name IN ('entries', 'docs', 'retrieval_strategies'))
             FROM sqlite_master WHERE type = 'table'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        match (tables, ours) {
            (0, _) => Ok(false),
            (_, 3) => Ok(true),
            _ => Err(RlmError::Invalid(format!(
                "{} is not a memory database",
                path.display()
            ))),
        }
    }

    /// Makes `scope` known even if nothing was stored for it: a marker row no entry joins.
    pub fn register_scope(&mut self, scope: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO ingested(scope, source, entry_id) VALUES (?1, '', 0)",
            [scope],
        )?;
        Ok(())
    }

    /// Whether anything at all, or anything of `scope`, is stored or registered.
    pub fn has_data(&self, scope: Option<&str>) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM entries WHERE ?1 IS NULL OR scope = ?1)
                 OR EXISTS(SELECT 1 FROM docs WHERE ?1 IS NULL OR scope = ?1)
                 OR EXISTS(SELECT 1 FROM retrieval_strategies WHERE ?1 IS NULL OR scope = ?1)
                 OR EXISTS(SELECT 1 FROM ingested WHERE scope = ?1)",
            params![scope],
            |r| r.get(0),
        )?)
    }

    /// Upserts by `(scope, path)`.
    pub fn insert_doc(&mut self, scope: &str, doc: &NewDoc) -> Result<()> {
        let (title, text) = (scrub(&doc.title), scrub(&doc.text));
        let tx = self.write_tx()?;
        let id: Option<i64> = tx
            .query_row(
                "INSERT INTO docs(scope, path, title, ts, text) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(scope, path) DO UPDATE SET
                    title = excluded.title, ts = excluded.ts, text = excluded.text
                 WHERE title IS NOT excluded.title OR ts IS NOT excluded.ts
                    OR text IS NOT excluded.text
                 RETURNING id",
                params![scope, scrub(&doc.path), title, scrub(&doc.ts), text],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = id {
            let text = format!("{title}\n{text}");
            put_vector(&tx, "doc", id, scope, &text)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// The reference names the stored bytes, which differ from `data` if it held a secret.
    pub fn put_blob(&mut self, scope: &str, data: &[u8]) -> Result<String> {
        let clean = std::str::from_utf8(data).map(scrub);
        let data = clean.as_ref().map_or(data, |text| text.as_bytes());
        let sha: String = Sha256::digest(data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        self.conn.execute(
            "INSERT OR IGNORE INTO blobs(sha256, scope, data) VALUES (?1, ?2, ?3)",
            params![sha, scope, data],
        )?;
        Ok(format!("blob:sha256:{sha}"))
    }

    /// Upserts by name. Rejects empty, oversized or secret-bearing fields.
    pub fn save_strategy(&mut self, scope: &str, strategy: &Strategy) -> Result<()> {
        strategy.validate()?;
        self.conn.execute(
            "INSERT INTO retrieval_strategies(
                scope, name, when_text, recipe, verified_by_session, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5,
                strftime('%Y-%m-%dT%H:%M:%fZ','now'), strftime('%Y-%m-%dT%H:%M:%fZ','now'))
             ON CONFLICT(scope, name) DO UPDATE SET
                when_text = excluded.when_text, recipe = excluded.recipe,
                verified_by_session = excluded.verified_by_session,
                updated_at = excluded.updated_at",
            params![
                scope,
                strategy.name,
                strategy.when,
                strategy.recipe,
                strategy.verified_by_session
            ],
        )?;
        Ok(())
    }

    /// Strategies of one scope, ordered by name.
    pub fn list_strategies(&self, scope: &str) -> Result<Vec<Strategy>> {
        let mut stmt = self.conn.prepare(
            "SELECT name, when_text, recipe, verified_by_session
             FROM retrieval_strategies WHERE scope = ?1 ORDER BY name",
        )?;
        let rows = stmt.query_map([scope], |r| {
            Ok(Strategy {
                name: r.get(0)?,
                when: r.get(1)?,
                recipe: r.get(2)?,
                verified_by_session: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    // IMMEDIATE: a deferred transaction can fail with SQLITE_BUSY_SNAPSHOT without
    // honouring the busy timeout.
    fn write_tx(&mut self) -> Result<Transaction<'_>> {
        Ok(self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?)
    }
}

fn put_vector(tx: &Transaction<'_>, kind: &str, id: i64, scope: &str, text: &str) -> Result<()> {
    let bytes: Vec<u8> = HashEmbedder
        .embed(text)
        .into_iter()
        .map(|x| x.to_ne_bytes()[0])
        .collect();
    tx.prepare_cached(
        "INSERT OR REPLACE INTO vectors(kind, item_id, scope, v) VALUES (?1,?2,?3,?4)",
    )?
    .execute(params![kind, id, scope, bytes])?;
    Ok(())
}
