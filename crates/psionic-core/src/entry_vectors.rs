//! Int8 vectors over raw transcript entries (`entry_vecs`).

use crate::error::{Error, Result};
use crate::hooks::TextEmbedder;
use crate::store::{UnifiedMemoryStore, pack_int8_vec, unpack_int8_cosine};
use rusqlite::{Connection, params};

/// Entries that have no vector from `model` yet, newest first.
pub fn pending(conn: &Connection, model: &str, limit: usize) -> Result<Vec<(i64, String)>> {
    let mut stmt = conn.prepare(
        "SELECT e.id, e.text FROM entries e
         LEFT JOIN entry_vecs v ON v.entry_id = e.id AND v.model = ?1
         WHERE v.entry_id IS NULL AND length(trim(e.text)) > 0
         ORDER BY e.id DESC LIMIT ?2",
    )?;
    let rows = stmt.query_map(
        params![model, i64::try_from(limit).unwrap_or(i64::MAX)],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Store one vector per entry in a single transaction, replacing vectors from another model.
/// Entries deleted since they were read are skipped. Returns the number stored.
pub fn upsert(conn: &Connection, model: &str, vectors: &[(i64, Vec<f32>)]) -> Result<usize> {
    let now = chrono::Utc::now().timestamp_millis();
    let tx = conn.unchecked_transaction()?;
    let mut stored = 0;
    {
        let mut stmt = tx.prepare_cached(
            "INSERT INTO entry_vecs (entry_id, dim, scale, vec, model, updated_at)
             SELECT ?1, ?2, ?3, ?4, ?5, ?6 WHERE EXISTS (SELECT 1 FROM entries WHERE id = ?1)
             ON CONFLICT(entry_id) DO UPDATE SET dim = excluded.dim, scale = excluded.scale,
                 vec = excluded.vec, model = excluded.model, updated_at = excluded.updated_at",
        )?;
        for (entry_id, vector) in vectors {
            let (packed, scale) = pack_int8_vec(vector);
            let dim = i64::try_from(packed.len()).unwrap_or(i64::MAX);
            stored += stmt.execute(params![entry_id, dim, scale, packed, model, now])?;
        }
    }
    tx.commit()?;
    Ok(stored)
}

/// Embed up to `limit` pending entries. Returns the number stored; 0 means the index is current.
pub fn embed_pending(
    conn: &Connection,
    embedder: &dyn TextEmbedder,
    limit: usize,
) -> Result<usize> {
    let (ids, texts): (Vec<i64>, Vec<String>) = pending(conn, embedder.model_id(), limit)?
        .into_iter()
        .unzip();
    if ids.is_empty() {
        return Ok(0);
    }
    let vectors = embedder
        .embed_documents(&texts)
        .map_err(|e| Error::Io(std::io::Error::other(format!("{e:#}"))))?;
    if vectors.len() != ids.len() {
        return Err(Error::Io(std::io::Error::other(format!(
            "embedder returned {} vectors for {} entries",
            vectors.len(),
            ids.len()
        ))));
    }
    let rows: Vec<(i64, Vec<f32>)> = ids.into_iter().zip(vectors).collect();
    upsert(conn, embedder.model_id(), &rows)
}

/// Embed every pending entry of a shared store in batches, releasing its connection during inference.
/// Returns the number stored.
pub fn embed_store(
    store: &UnifiedMemoryStore,
    embedder: &dyn TextEmbedder,
    batch: usize,
) -> anyhow::Result<usize> {
    let model = embedder.model_id();
    let conn = || {
        store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    };
    let mut total = 0;
    loop {
        let entries = pending(&conn(), model, batch.max(1))?;
        if entries.is_empty() {
            return Ok(total);
        }
        let (ids, texts): (Vec<i64>, Vec<String>) = entries.into_iter().unzip();
        let vectors = embedder.embed_documents(&texts)?;
        anyhow::ensure!(
            vectors.len() == ids.len(),
            "embedder returned {} vectors for {} entries",
            vectors.len(),
            ids.len()
        );
        let rows: Vec<(i64, Vec<f32>)> = ids.into_iter().zip(vectors).collect();
        total += upsert(&conn(), model, &rows)?;
    }
}

/// Cosine similarity of a stored vector and a query with L2 norm `query_norm`.
pub(crate) fn cosine(packed: &[u8], query: &[f32], query_norm: f64) -> f64 {
    unpack_int8_cosine(packed, query, Some(query_norm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::UnifiedMemoryStore;
    use crate::transcript_search::{
        TranscriptSearchConfig, TranscriptSearchDb, TranscriptSearchRequest, query_sql,
    };
    use std::collections::HashSet;

    fn seed(conn: &Connection) -> anyhow::Result<Vec<i64>> {
        let mut ids = Vec::new();
        for (session, text) in [("a", "alpha"), ("b", "beta")] {
            conn.execute(
                "INSERT INTO sessions (id, active_file) VALUES (?1, '')",
                [session],
            )?;
            conn.execute(
                "INSERT INTO entries (session_id, entry_id, seq, ts, role, kind, text)
                 VALUES (?1, 'e', 1, 0, 'user', 'message', ?2)",
                [session, text],
            )?;
            ids.push(conn.last_insert_rowid());
        }
        Ok(ids)
    }

    /// Embeds a text as `[its length, 1]`, dropping the last `short` vectors of each batch.
    struct LengthEmbedder {
        short: usize,
        batches: std::sync::Mutex<Vec<usize>>,
    }

    impl LengthEmbedder {
        fn new(short: usize) -> Self {
            Self {
                short,
                batches: std::sync::Mutex::default(),
            }
        }
    }

    impl TextEmbedder for LengthEmbedder {
        fn model_id(&self) -> &str {
            "length"
        }

        fn dim(&self) -> usize {
            2
        }

        fn embed_documents(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            self.batches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(texts.len());
            texts
                .iter()
                .take(texts.len().saturating_sub(self.short))
                .map(|t| self.embed_query(t))
                .collect()
        }

        fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
            Ok(vec![f32::from(u8::try_from(query.len())?), 1.0])
        }

        fn embed_timeout(
            &self,
            text: &str,
            _is_query: bool,
            _timeout: std::time::Duration,
        ) -> anyhow::Result<Vec<f32>> {
            self.embed_query(text)
        }
    }

    #[test]
    fn embed_store_drains_batches_and_rejects_a_wrong_vector_count() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let conn = || {
            store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        for seq in 1..=5usize {
            conn().execute(
                "INSERT INTO entries (session_id, entry_id, seq, ts, role, kind, text)
                 VALUES ('s', ?1, ?2, 0, 'user', 'message', ?3)",
                params![format!("e{seq}"), i64::try_from(seq)?, "x".repeat(seq)],
            )?;
        }
        let stored = || -> rusqlite::Result<i64> {
            conn().query_row("SELECT count(*) FROM entry_vecs", [], |r| r.get(0))
        };

        let Err(error) = embed_store(&store, &LengthEmbedder::new(1), 2) else {
            panic!("a missing vector must be an error");
        };
        assert!(
            error.to_string().contains("1 vectors for 2 entries"),
            "{error}"
        );
        assert_eq!(stored()?, 0);

        let embedder = LengthEmbedder::new(0);
        assert_eq!(embed_store(&store, &embedder, 2)?, 5);
        assert_eq!(stored()?, 5);
        // Each vector belongs to its own entry.
        for len in 1..=5usize {
            let text = "x".repeat(len);
            let packed: Vec<u8> = conn().query_row(
                "SELECT v.vec FROM entries e JOIN entry_vecs v ON v.entry_id = e.id
                 WHERE v.model = 'length' AND e.text = ?1",
                [&text],
                |r| r.get(0),
            )?;
            assert_eq!(packed, pack_int8_vec(&embedder.embed_query(&text)?).0);
        }

        assert_eq!(embed_store(&store, &embedder, 2)?, 0);
        let batches = embedder
            .batches
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(batches, [2, 2, 1]);
        Ok(())
    }

    #[test]
    fn round_trip_ranking_hiding_and_delete() -> anyhow::Result<()> {
        let db = TranscriptSearchDb::open_in_memory()?;
        let ids = seed(db.conn())?;
        assert_eq!(pending(db.conn(), "m", 10)?.len(), 2);
        let vectors = [(ids[0], vec![1.0, 0.0]), (ids[1], vec![0.6, 0.8])];
        assert_eq!(upsert(db.conn(), "m", &vectors)?, 2);
        assert!(pending(db.conn(), "m", 10)?.is_empty());

        let request = TranscriptSearchRequest {
            query: "x".to_owned(),
            limit: 10,
            ..Default::default()
        };
        let all = db.search_semantic(&request, None, &[1.0, 0.0], "m")?;
        let order: Vec<&str> = all.hits.iter().map(|h| h.session_id.as_str()).collect();
        assert_eq!(order, ["a", "b"]);
        let allowed = HashSet::from(["b".to_owned()]);
        let walled = db.search_semantic(&request, Some(&allowed), &[1.0, 0.0], "m")?;
        assert_eq!(walled.hits.len(), 1);
        assert_eq!(walled.hits[0].session_id, "b");
        assert_eq!(walled.hidden, 1);

        db.conn().execute("DELETE FROM entries", [])?;
        let left: i64 = db
            .conn()
            .query_row("SELECT count(*) FROM entry_vecs", [], |r| r.get(0))?;
        assert_eq!(left, 0);
        assert_eq!(upsert(db.conn(), "m", &vectors)?, 0);
        Ok(())
    }

    #[test]
    fn store_and_search_db_share_a_file_in_both_orders() -> anyhow::Result<()> {
        for trigram in [true, false] {
            for store_first in [true, false] {
                let dir = tempfile::tempdir()?;
                let path = dir.path().join("psionic.db");
                let config = TranscriptSearchConfig {
                    enable_trigram: trigram,
                    ..Default::default()
                };
                if store_first {
                    UnifiedMemoryStore::open(dir.path(), trigram)?;
                }
                let db = TranscriptSearchDb::open_with_config(&path, config)?;
                UnifiedMemoryStore::open(dir.path(), trigram)?;
                seed(db.conn())?;
                let has_trigram: bool = db.conn().query_row(
                    "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE name = 'entries_trigram')",
                    [],
                    |r| r.get(0),
                )?;
                assert_eq!(has_trigram, trigram, "store_first={store_first}");

                let nothing = HashSet::new();
                for table in ["entry_vecs", "retrieval_strategies"] {
                    let sql = format!("SELECT * FROM {table}");
                    assert!(query_sql(&path, &sql, Some(&nothing), None, None).is_err());
                }
            }
        }
        Ok(())
    }
}
