//! Saved retrieval strategies: short recipes that already found an answer once, offered again for similar questions.

use crate::error::{Error, Result};
use crate::transcript_text::scrub_secrets;
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

const COLUMNS: &str = "id, scope, profile_id, name, when_to_use, recipe, verified_session, hit_count, created_at, updated_at";
const MAX_CANDIDATES: usize = 2_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalStrategy {
    pub id: String,
    pub scope: String,
    pub profile_id: Option<String>,
    pub name: String,
    pub when_to_use: String,
    pub recipe: String,
    pub verified_session: Option<String>,
    pub hit_count: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrategyInput {
    pub scope: String,
    #[serde(default)]
    pub profile_id: Option<String>,
    pub name: String,
    pub when_to_use: String,
    pub recipe: String,
    #[serde(default)]
    pub verified_session: Option<String>,
}

/// Save a strategy. The same scope, profile and name update the existing row and keep its hit count.
pub fn save(conn: &Connection, input: &StrategyInput) -> Result<RetrievalStrategy> {
    let scope = input.scope.trim();
    let name = input.name.trim();
    let when_to_use = scrub_secrets(input.when_to_use.trim());
    let recipe = scrub_secrets(input.recipe.trim());
    for (field, value) in [
        ("scope", scope),
        ("name", name),
        ("when_to_use", when_to_use.as_str()),
        ("recipe", recipe.as_str()),
    ] {
        if value.is_empty() {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("strategy {field} is required"),
            )));
        }
    }
    let profile_id = non_empty(input.profile_id.as_deref());
    let id = strategy_id(scope, profile_id, name);
    let now = chrono::Utc::now().timestamp_millis();
    conn.execute(
        "INSERT INTO retrieval_strategies
             (id, scope, profile_id, name, when_to_use, recipe, verified_session, hit_count, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, ?8, ?8)
         ON CONFLICT(id) DO UPDATE SET
             when_to_use = excluded.when_to_use,
             recipe = excluded.recipe,
             verified_session = coalesce(excluded.verified_session, verified_session),
             updated_at = excluded.updated_at",
        params![
            id,
            scope,
            profile_id,
            scrub_secrets(name),
            when_to_use,
            recipe,
            non_empty(input.verified_session.as_deref()),
            now
        ],
    )?;
    Ok(conn.query_row(
        &format!("SELECT {COLUMNS} FROM retrieval_strategies WHERE id = ?1"),
        [&id],
        from_row,
    )?)
}

pub fn get(conn: &Connection, id: &str) -> Result<Option<RetrievalStrategy>> {
    Ok(conn
        .query_row(
            &format!("SELECT {COLUMNS} FROM retrieval_strategies WHERE id = ?1"),
            [id],
            from_row,
        )
        .optional()?)
}

/// Strategies visible to `profile_id`, most used first. A profile sees its own rows and the shared ones;
/// `None` sees shared rows only.
pub fn list(
    conn: &Connection,
    scope: Option<&str>,
    profile_id: Option<&str>,
    limit: usize,
) -> Result<Vec<RetrievalStrategy>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM retrieval_strategies
         WHERE (?1 IS NULL OR scope = ?1) AND (profile_id IS NULL OR profile_id = ?2)
         ORDER BY hit_count DESC, updated_at DESC, id LIMIT ?3"
    ))?;
    let rows = stmt.query_map(
        params![
            scope,
            non_empty(profile_id),
            i64::try_from(limit).unwrap_or(i64::MAX)
        ],
        from_row,
    )?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Visible strategies that share words with `query`, best overlap first; hit count breaks ties.
pub fn find(
    conn: &Connection,
    query: &str,
    scope: Option<&str>,
    profile_id: Option<&str>,
    limit: usize,
) -> Result<Vec<RetrievalStrategy>> {
    let wanted = words(query);
    let mut scored: Vec<(usize, RetrievalStrategy)> =
        list(conn, scope, profile_id, MAX_CANDIDATES)?
            .into_iter()
            .filter_map(|strategy| {
                let title = words(&strategy.name);
                let body = words(&strategy.when_to_use);
                let score = wanted
                    .iter()
                    .map(|w| 2 * usize::from(title.contains(w)) + usize::from(body.contains(w)))
                    .sum();
                (score > 0).then_some((score, strategy))
            })
            .collect();
    scored.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    scored.truncate(limit);
    Ok(scored.into_iter().map(|(_, strategy)| strategy).collect())
}

/// Count one successful use; `false` when the strategy no longer exists.
pub fn record_hit(conn: &Connection, id: &str) -> Result<bool> {
    Ok(conn.execute(
        "UPDATE retrieval_strategies SET hit_count = hit_count + 1 WHERE id = ?1",
        [id],
    )? > 0)
}

pub fn delete(conn: &Connection, id: &str) -> Result<bool> {
    Ok(conn.execute("DELETE FROM retrieval_strategies WHERE id = ?1", [id])? > 0)
}

fn strategy_id(scope: &str, profile_id: Option<&str>, name: &str) -> String {
    let key = serde_json::json!([scope, profile_id, name]).to_string();
    let mut id = hex::encode(Sha256::digest(key.as_bytes()));
    id.truncate(24);
    id
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

fn words(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(str::to_lowercase)
        .collect()
}

fn from_row(row: &Row<'_>) -> rusqlite::Result<RetrievalStrategy> {
    Ok(RetrievalStrategy {
        id: row.get(0)?,
        scope: row.get(1)?,
        profile_id: row.get(2)?,
        name: row.get(3)?,
        when_to_use: row.get(4)?,
        recipe: row.get(5)?,
        verified_session: row.get(6)?,
        hit_count: row.get(7)?,
        created_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_find_hit_delete_and_profile_isolation() -> anyhow::Result<()> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(crate::schema::TRANSCRIPT_SCHEMA_SQL)?;
        let mut input = StrategyInput {
            scope: "repo".to_owned(),
            profile_id: Some("p1".to_owned()),
            name: "deploy logs".to_owned(),
            when_to_use: "finding deploy failures".to_owned(),
            recipe: "search deploy".to_owned(),
            verified_session: None,
        };
        let saved = save(&conn, &input)?;
        assert!(record_hit(&conn, &saved.id)?);
        input.recipe = "search deploy errors".to_owned();
        let updated = save(&conn, &input)?;
        assert_eq!(
            (updated.id.as_str(), updated.hit_count),
            (saved.id.as_str(), 1)
        );
        assert_eq!(get(&conn, &saved.id)?, Some(updated.clone()));

        assert_eq!(
            list(&conn, None, Some("p1"), 10)?,
            std::slice::from_ref(&updated)
        );
        assert!(list(&conn, None, Some("p2"), 10)?.is_empty());
        assert!(list(&conn, None, None, 10)?.is_empty());
        assert_eq!(find(&conn, "deploy", None, Some("p1"), 10)?, [updated]);
        assert!(find(&conn, "deploy", None, Some("p2"), 10)?.is_empty());

        assert!(delete(&conn, &saved.id)?);
        assert!(!record_hit(&conn, &saved.id)?);
        assert_eq!(get(&conn, &saved.id)?, None);
        Ok(())
    }
}
