use std::path::Path;

use rusqlite::{Connection, OptionalExtension, Row, params};

use crate::strategies::{Phrased, topic_key};
use crate::types::{Entry, Error, Result, Scope};

/// Searches per scope whose phrasings wait for `learn` to verify them.
const REMEMBERED: i64 = 256;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS entries(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, profile TEXT NOT NULL, project TEXT NOT NULL,
  session_id TEXT NOT NULL, seq INTEGER NOT NULL, ts INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS entries_scope ON entries(user_id, profile, ts, id);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
  text, content='entries', content_rowid='id', tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS entry_vecs(
  entry_id INTEGER PRIMARY KEY REFERENCES entries(id), user_id TEXT NOT NULL, profile TEXT NOT NULL, vec BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS retrieval_strategies(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, profile TEXT NOT NULL, name TEXT NOT NULL, topic TEXT,
  when_text TEXT NOT NULL, sql TEXT NOT NULL, temporal TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN ('candidate','promoted','retired')), score REAL NOT NULL,
  wins INTEGER NOT NULL, losses INTEGER NOT NULL, created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL,
  UNIQUE(user_id, profile, name));
CREATE TABLE IF NOT EXISTS strategy_outcomes(
  arrival INTEGER PRIMARY KEY, strategy_id INTEGER NOT NULL REFERENCES retrieval_strategies(id),
  session_id TEXT NOT NULL, success INTEGER NOT NULL, ts INTEGER NOT NULL, UNIQUE(strategy_id, session_id, ts));
CREATE TABLE IF NOT EXISTS strategy_phrasings(
  id INTEGER PRIMARY KEY, strategy_id INTEGER NOT NULL REFERENCES retrieval_strategies(id), text TEXT NOT NULL,
  ts INTEGER NOT NULL, UNIQUE(strategy_id, text));
CREATE TABLE IF NOT EXISTS tried_phrasings(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, profile TEXT NOT NULL, topic TEXT NOT NULL, ts INTEGER NOT NULL,
  phrased TEXT NOT NULL, UNIQUE(user_id, profile, topic, ts));
";

pub struct Store {
    pub(crate) conn: Connection,
}

/// An entry with its quantised vector.
#[derive(Debug, Clone)]
pub struct Row8 {
    pub entry: Entry,
    pub vec: Vec<i8>,
}

fn entry_from(row: &Row<'_>) -> rusqlite::Result<Entry> {
    Ok(Entry {
        id: row.get(0)?,
        project: row.get(1)?,
        session_id: row.get(2)?,
        seq: row.get(3)?,
        ts: row.get(4)?,
        role: row.get(5)?,
        text: row.get(6)?,
    })
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        Self::init(Connection::open(path)?)
    }

    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.query_row("PRAGMA journal_mode=WAL", [], |_| Ok(()))?;
        conn.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;")?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self { conn })
    }

    pub fn ingest(&mut self, scope: &Scope, e: &Entry, vec: &[i8]) -> Result<()> {
        if !matches!(e.role.as_str(), "user" | "assistant" | "tool") {
            return Err(Error::Invalid("role must be user, assistant or tool"));
        }
        let tx = self.conn.transaction()?;
        let added = tx
            .prepare_cached("INSERT OR IGNORE INTO entries VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)")?
            .execute(params![
                e.id,
                scope.user,
                scope.profile,
                e.project,
                e.session_id,
                e.seq,
                e.ts,
                e.role,
                e.text
            ])?;
        if added == 0 {
            return Err(Error::Invalid("entry id already used"));
        }
        tx.prepare_cached("INSERT INTO entries_fts(rowid, text) VALUES(?1, ?2)")?
            .execute(params![e.id, e.text])?;
        let blob: Vec<u8> = vec.iter().map(|x| *x as u8).collect();
        tx.prepare_cached("INSERT INTO entry_vecs VALUES(?1,?2,?3,?4)")?
            .execute(params![e.id, scope.user, scope.profile, blob])?;
        tx.commit()?;
        Ok(())
    }

    /// Entries of the scope with `ts <= until`, oldest first.
    pub fn entries(&self, scope: &Scope, until: i64) -> Result<Vec<Entry>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT id, project, session_id, seq, ts, role, text FROM entries
             WHERE user_id=?1 AND profile=?2 AND ts<=?3 ORDER BY ts, id",
        )?;
        let rows = stmt.query_map(params![scope.user, scope.profile, until], entry_from)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// As [`Store::entries`], with vectors.
    pub fn rows(&self, scope: &Scope, until: i64) -> Result<Vec<Row8>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT e.id, e.project, e.session_id, e.seq, e.ts, e.role, e.text, v.vec
             FROM entries e JOIN entry_vecs v ON v.entry_id=e.id AND v.user_id=e.user_id AND v.profile=e.profile
             WHERE e.user_id=?1 AND e.profile=?2 AND e.ts<=?3 ORDER BY e.ts, e.id",
        )?;
        let rows = stmt.query_map(params![scope.user, scope.profile, until], |row| {
            let blob: Vec<u8> = row.get(7)?;
            Ok(Row8 {
                entry: entry_from(row)?,
                vec: blob.into_iter().map(|b| b as i8).collect(),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// `(entry id, term frequency)` of one alphanumeric term inside the scope. Callers derive BM25 statistics from
    /// this list, never from the FTS5 `bm25()` function, whose document counts span every user.
    /// `CROSS JOIN` makes SQLite read the FTS index first; otherwise it probes FTS once per row of the scope.
    ///
    /// Frequencies are read from the index, because `highlight()` takes time quadratic in the matches of one row.
    /// The index holds stems, so a scratch table with the same tokeniser turns the term into its stem first.
    pub fn term_hits(&self, scope: &Scope, until: i64, term: &str) -> Result<Vec<(i64, u32)>> {
        if term.is_empty() || !term.chars().all(char::is_alphanumeric) {
            return Ok(Vec::new());
        }
        self.conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.asked USING fts5(text, content='', tokenize='porter unicode61');
             CREATE VIRTUAL TABLE IF NOT EXISTS temp.asked_terms USING fts5vocab(temp, asked, instance);
             CREATE VIRTUAL TABLE IF NOT EXISTS temp.entry_terms USING fts5vocab(main, entries_fts, instance);
             INSERT INTO temp.asked(asked) VALUES('delete-all');",
        )?;
        self.conn
            .prepare_cached("INSERT INTO temp.asked(rowid, text) VALUES(1, ?1)")?
            .execute([term])?;
        let stems: Vec<String> = self
            .conn
            .prepare_cached("SELECT term FROM temp.asked_terms ORDER BY offset")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        if let [stem] = stems.as_slice() {
            let mut stmt = self.conn.prepare_cached(
                "SELECT e.id, t.n FROM (SELECT doc, count(*) AS n FROM temp.entry_terms WHERE term=?1 GROUP BY doc) t
                 CROSS JOIN entries e ON e.id=t.doc
                 WHERE e.user_id=?2 AND e.profile=?3 AND e.ts<=?4 ORDER BY e.id",
            )?;
            let rows = stmt.query_map(params![stem, scope.user, scope.profile, until], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?;
            return Ok(rows.collect::<rusqlite::Result<_>>()?);
        }
        // The tokeniser splits a few scripts inside what Rust calls one word; that is a phrase, not a term.
        let mut stmt = self.conn.prepare_cached(
            "SELECT e.id, e.text FROM entries_fts CROSS JOIN entries e ON e.id=entries_fts.rowid
             WHERE entries_fts MATCH ?1 AND e.user_id=?2 AND e.profile=?3 AND e.ts<=?4 ORDER BY e.id",
        )?;
        let rows = stmt.query_map(
            params![format!("\"{term}\""), scope.user, scope.profile, until],
            |row| {
                let count = row.get::<_, String>(1)?.matches(term).count();
                Ok((row.get(0)?, u32::try_from(count).unwrap_or(u32::MAX).max(1)))
            },
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Keeps what a search tried until [`Store::forget_tried`]; the scope's oldest searches make room.
    pub(crate) fn remember_tried(
        &self,
        scope: &Scope,
        query: &str,
        ts: i64,
        phrased: &[Phrased],
    ) -> Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO tried_phrasings(user_id, profile, topic, ts, phrased) VALUES(?1,?2,?3,?4,?5)",
            params![
                scope.user,
                scope.profile,
                topic_key(query),
                ts,
                serde_json::to_string(phrased)?
            ],
        )?;
        tx.execute(
            "DELETE FROM tried_phrasings WHERE id IN (SELECT id FROM tried_phrasings
             WHERE user_id=?1 AND profile=?2 ORDER BY id DESC LIMIT -1 OFFSET ?3)",
            params![scope.user, scope.profile, REMEMBERED],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Phrasings that searches for `query` tried at or before `until`, oldest first.
    pub(crate) fn tried(&self, scope: &Scope, query: &str, until: i64) -> Result<Vec<Phrased>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT phrased FROM tried_phrasings WHERE user_id=?1 AND profile=?2 AND topic=?3 AND ts<=?4 ORDER BY ts",
        )?;
        let mut rows = stmt.query(params![scope.user, scope.profile, topic_key(query), until])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.extend(serde_json::from_str::<Vec<Phrased>>(
                &row.get::<_, String>(0)?,
            )?);
        }
        Ok(out)
    }

    pub(crate) fn forget_tried(&self, scope: &Scope, query: &str, until: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM tried_phrasings WHERE user_id=?1 AND profile=?2 AND topic=?3 AND ts<=?4",
            params![scope.user, scope.profile, topic_key(query), until],
        )?;
        Ok(())
    }

    pub(crate) fn strategy_id(&self, scope: &Scope, name: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .prepare_cached(
                "SELECT id FROM retrieval_strategies WHERE user_id=?1 AND profile=?2 AND name=?3",
            )?
            .query_row(params![scope.user, scope.profile, name], |r| r.get(0))
            .optional()?)
    }
}
