//! WWAD #708 Entity Dossiers & Automatic Per-Turn / Tool Context Tracker.
//!
//! Preserves every safety invariant:
//! - 6 kinds (`person`, `company`, `vendor`, `client`, `project`, `system`)
//! - 4 autonomy levels (`full_auto`, `ask_first`, `notify_only`, `do_not_contact`)
//! - Owner `locked_fields_json` protection
//! - One-way `do_not_contact` latch (only `by_owner=true` can lift)
//! - Monotonic timestamp guard on fact supersession + `entity_as_of(ts)` replay
//! - Server-side verbatim user-quote check on every entity fact
//! - Deterministic 1..6-word n-gram alias matcher with ambiguity refusal & hub wall
//! - `EntityContextTracker` (`TURN_ENTITIES=6`, `TOOL_ENTITIES=3`, `RESEND_TURNS=12`, `fresh=true` compaction reset)

use crate::facts_gate::{
    make_fact_handle, neutralize_frame_markers, quote_supported, scrub_secrets,
};
use crate::store::{
    UnifiedMemoryStore, deep_merge_json, query_rows, rows_or_empty, utc_now_ts, utc_today_ymd,
};
use anyhow::{Result, anyhow};
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha1::{Digest, Sha1};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

pub const TURN_ENTITIES: usize = 6;
pub const TOOL_ENTITIES: usize = 3;
pub const RESEND_TURNS: usize = 12;
pub const BRIEF_CHAR_CAP: usize = 1_600;
pub const TEAM_BRIEF_CHAR_CAP: usize = 1_200;

static WORD_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[a-z0-9@._'-]+"));

pub fn normalize_alias(s: &str) -> String {
    WORD_RE
        .find_iter(&s.to_ascii_lowercase())
        .map(|m| {
            m.as_str()
                .trim_matches(|c| c == '\'' || c == '.' || c == '-')
        })
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityRecord {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub hub: Option<String>,
    pub profile_id: Option<String>,
    pub autonomy_level: Option<String>,
    pub status: String,
    pub doc: Value,
    pub brief_md: String,
    pub locked_fields: Vec<String>,
    pub updated_at: f64,
}

#[derive(Clone)]
pub struct EntityDossierEngine {
    pub store: UnifiedMemoryStore,
}

impl EntityDossierEngine {
    pub fn new(store: UnifiedMemoryStore) -> Self {
        Self { store }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_entity(
        &self,
        entity_id: &str,
        kind: &str,
        name: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
        autonomy_level: Option<&str>,
        doc_patch: Option<&Value>,
        aliases: &[(String, String, f64)],
        by_owner: bool,
    ) -> Result<Value> {
        let existing = self.get_entity(entity_id);
        let mut locked: HashSet<String> = existing
            .as_ref()
            .map(|e| e.locked_fields.iter().cloned().collect())
            .unwrap_or_default();
        let mut blocked = Vec::new();

        // One-way do_not_contact safety latch
        let mut eff_autonomy = existing.as_ref().and_then(|e| e.autonomy_level.clone());
        if let Some(new_auto) = autonomy_level {
            if eff_autonomy.as_deref() == Some("do_not_contact")
                && new_auto != "do_not_contact"
                && !by_owner
            {
                blocked.push("autonomy_level(do_not_contact_latch)".to_string());
            } else if locked.contains("autonomy_level") && !by_owner {
                blocked.push("autonomy_level".to_string());
            } else {
                eff_autonomy = Some(new_auto.to_string());
                if by_owner {
                    locked.insert("autonomy_level".to_string());
                }
            }
        }

        let mut cur_doc = existing
            .as_ref()
            .map(|e| e.doc.clone())
            .unwrap_or_else(|| json!({}));
        if let Some(Value::Object(patch_map)) = doc_patch {
            let mut filtered = Map::new();
            for (k, v) in patch_map {
                let lock_key = format!("doc.{k}");
                if locked.contains(&lock_key) && !by_owner {
                    blocked.push(lock_key);
                } else {
                    filtered.insert(k.clone(), v.clone());
                    if by_owner {
                        locked.insert(lock_key);
                    }
                }
            }
            cur_doc = deep_merge_json(&cur_doc, &Value::Object(filtered));
        }

        let mut locked_vec: Vec<String> = locked.into_iter().collect();
        locked_vec.sort();
        let now = utc_now_ts();
        let eff_hub = hub
            .map(str::to_string)
            .or_else(|| existing.as_ref().and_then(|e| e.hub.clone()));
        let eff_pid = profile_id
            .map(str::to_string)
            .or_else(|| existing.as_ref().and_then(|e| e.profile_id.clone()));

        {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.execute(
                r#"
                INSERT INTO entities(id, kind, name, hub, profile_id, autonomy_level, status, doc_json, brief_md, locked_fields_json, updated_at, consolidated_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'active', ?7, '', ?8, ?9, 0)
                ON CONFLICT(id) DO UPDATE SET
                    kind=excluded.kind, name=excluded.name, hub=excluded.hub, profile_id=excluded.profile_id,
                    autonomy_level=excluded.autonomy_level, doc_json=excluded.doc_json,
                    locked_fields_json=excluded.locked_fields_json, updated_at=excluded.updated_at
                "#,
                params![
                    entity_id,
                    kind,
                    name,
                    eff_hub,
                    eff_pid,
                    eff_autonomy,
                    cur_doc.to_string(),
                    serde_json::to_string(&locked_vec)?,
                    now,
                ],
            )?;

            // Register primary name + explicit aliases
            let norm_name = normalize_alias(name);
            if !norm_name.is_empty() {
                c.execute(
                    "INSERT OR REPLACE INTO entity_aliases(alias_norm, entity_id, kind, confidence) VALUES (?1, ?2, 'name', 1.0)",
                    params![norm_name, entity_id],
                )?;
            }
            for (al, akind, conf) in aliases {
                let na = normalize_alias(al);
                if !na.is_empty() {
                    c.execute(
                        "INSERT OR REPLACE INTO entity_aliases(alias_norm, entity_id, kind, confidence) VALUES (?1, ?2, ?3, ?4)",
                        params![na, entity_id, akind, conf],
                    )?;
                }
            }
        }
        let brief = self.recompile_brief(entity_id)?;
        Ok(json!({
            "ok": true,
            "entity_id": entity_id,
            "autonomy_level": eff_autonomy,
            "locked_blocked": blocked,
            "brief_chars": brief.len(),
        }))
    }

    pub fn get_entity(&self, entity_id: &str) -> Option<EntityRecord> {
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.query_row(
            "SELECT id, kind, name, hub, profile_id, autonomy_level, status, doc_json, brief_md, locked_fields_json, updated_at FROM entities WHERE id = ?1",
            params![entity_id],
            |r| {
                Ok(EntityRecord {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    name: r.get(2)?,
                    hub: r.get(3)?,
                    profile_id: r.get(4)?,
                    autonomy_level: r.get(5)?,
                    status: r.get(6)?,
                    doc: serde_json::from_str(&r.get::<_, String>(7)?).unwrap_or_else(|_| json!({})),
                    brief_md: r.get(8)?,
                    locked_fields: serde_json::from_str(&r.get::<_, String>(9)?).unwrap_or_default(),
                    updated_at: r.get(10)?,
                })
            },
        )
        .ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_fact(
        &self,
        entity_id: Option<&str>,
        category: &str,
        text: &str,
        quote: &str,
        source_text: &str,
        fact_kind: &str,
        priority: &str,
        hub: Option<&str>,
        profile_id: &str,
        ts: Option<f64>,
        date_ymd: Option<&str>,
        supersedes: Option<&str>,
    ) -> Result<Value> {
        if !source_text.is_empty() && !quote_supported(quote, source_text, 10) {
            return Ok(json!({"ok": false, "reason": "quote-not-found"}));
        }
        let now_ts = ts.unwrap_or_else(utc_now_ts);
        let ymd = date_ymd.map(str::to_string).unwrap_or_else(utc_today_ymd);
        let clean_text = scrub_secrets(text);
        let clean_quote = scrub_secrets(quote);
        let fid = format!(
            "ef-{}",
            &hex::encode(Sha1::digest(
                format!("{:?}|{}|{}", entity_id, clean_text, now_ts).as_bytes()
            ))[..12]
        );
        let handle = make_fact_handle(&fid);

        let mut superseded_ids: Vec<String> = Vec::new();
        {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(sup_id) = supersedes {
                let prev_row: Option<(f64, String)> = c
                    .query_row(
                        "SELECT ts, status FROM entity_facts WHERE id = ?1 AND entity_id IS ?2",
                        params![sup_id, entity_id],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .ok();
                if let Some((pts, prev_status)) = prev_row {
                    if now_ts < pts {
                        return Ok(json!({"ok": false, "reason": "monotonic-ts-violation"}));
                    }
                    if prev_status == "active" {
                        let changed = c.execute(
                            "UPDATE entity_facts SET status = 'superseded', superseded_by = ?1 WHERE id = ?2 AND status = 'active' AND entity_id IS ?3",
                            params![fid, sup_id, entity_id],
                        )?;
                        if changed > 0 {
                            superseded_ids.push(sup_id.to_string());
                        }
                    }
                }
            }
            c.execute(
                r#"
                INSERT INTO entity_facts(
                    id, handle, entity_id, profile_id, hub, fact_kind, category, priority,
                    text, quote, source_ref, source_doc_id, status, superseded_by, ts, date_ymd
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, '', NULL, 'active', NULL, ?11, ?12)
                "#,
                params![fid, handle, entity_id, profile_id, hub, fact_kind, category, priority, clean_text, clean_quote, now_ts, ymd],
            )?;
        }
        if let Some(eid) = entity_id {
            let _ = self.recompile_brief(eid);
        }
        Ok(json!({"ok": true, "fact_id": fid, "handle": handle, "superseded": superseded_ids}))
    }

    pub fn list_facts(&self, entity_id: &str, include_superseded: bool) -> Vec<Value> {
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sql = if include_superseded {
            "SELECT id, handle, entity_id, profile_id, hub, fact_kind, category, priority, text, quote, status, superseded_by, ts, date_ymd FROM entity_facts WHERE entity_id = ?1 ORDER BY ts ASC, id ASC"
        } else {
            "SELECT id, handle, entity_id, profile_id, hub, fact_kind, category, priority, text, quote, status, superseded_by, ts, date_ymd FROM entity_facts WHERE entity_id = ?1 AND status = 'active' ORDER BY ts ASC, id ASC"
        };
        let rows = query_rows(&c, sql, params![entity_id], |r| {
            Ok(json!({
                "id": r.get::<_, String>(0)?,
                "handle": r.get::<_, String>(1)?,
                "entity_id": r.get::<_, Option<String>>(2)?,
                "profile_id": r.get::<_, String>(3)?,
                "hub": r.get::<_, Option<String>>(4)?,
                "fact_kind": r.get::<_, String>(5)?,
                "category": r.get::<_, String>(6)?,
                "priority": r.get::<_, String>(7)?,
                "text": r.get::<_, String>(8)?,
                "quote": r.get::<_, String>(9)?,
                "status": r.get::<_, String>(10)?,
                "superseded_by": r.get::<_, Option<String>>(11)?,
                "ts": r.get::<_, f64>(12)?,
                "date_ymd": r.get::<_, String>(13)?,
            }))
        });
        rows_or_empty("list_facts", rows)
    }

    pub fn recompile_brief(&self, entity_id: &str) -> Result<String> {
        let ent = self
            .get_entity(entity_id)
            .ok_or_else(|| anyhow!("entity not found"))?;
        let facts: Vec<(String, String, String)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut stmt = c.prepare(
                "SELECT handle, date_ymd, text FROM entity_facts WHERE entity_id = ?1 AND status = 'active' ORDER BY ts DESC LIMIT 12",
            )?;
            let rows = stmt.query_map(params![entity_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?;
            rows.filter_map(|x| x.ok()).collect()
        };

        let mut lines = vec![format!(
            "### {} ({}{})",
            neutralize_frame_markers(&ent.name),
            ent.kind,
            ent.autonomy_level
                .as_deref()
                .map(|a| format!(", autonomy={a}"))
                .unwrap_or_default()
        )];
        if ent.autonomy_level.as_deref() == Some("do_not_contact") {
            lines.push("HARD GUARDRAIL: DO NOT CONTACT (owner-locked safety latch).".to_string());
        }
        if let Value::Object(map) = &ent.doc {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                lines.push(format!(
                    "- {k}: {}",
                    neutralize_frame_markers(&map[k].to_string())
                ));
            }
        }
        for (h, dt, txt) in facts {
            lines.push(format!("- #{h} [{dt}] {}", neutralize_frame_markers(&txt)));
        }
        let mut brief = lines.join("\n");
        if brief.len() > BRIEF_CHAR_CAP {
            brief = brief.chars().take(BRIEF_CHAR_CAP).collect();
        }
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        c.execute(
            "UPDATE entities SET brief_md = ?1 WHERE id = ?2",
            params![brief, entity_id],
        )?;
        Ok(brief)
    }

    pub fn entity_as_of(&self, entity_id: &str, as_of_ts: f64) -> Value {
        let ent = self.get_entity(entity_id);
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut read_error = None;
        let all: Vec<FactAt> = query_rows(
            &c,
            "SELECT id, handle, category, text, superseded_by, ts, date_ymd FROM entity_facts WHERE entity_id = ?1 AND ts <= ?2 ORDER BY ts ASC, id ASC",
            params![entity_id, as_of_ts],
            |r| {
                Ok(FactAt {
                    id: r.get(0)?,
                    handle: r.get(1)?,
                    category: r.get(2)?,
                    text: r.get(3)?,
                    superseded_by: r.get(4)?,
                    ts: r.get(5)?,
                    date_ymd: r.get(6)?,
                })
            },
        )
        .unwrap_or_else(|e| {
            read_error = Some(e.to_string());
            Vec::new()
        });
        let present_ids: HashSet<&str> = all.iter().map(|f| f.id.as_str()).collect();
        let active: Vec<Value> = all
            .iter()
            .filter(|f| {
                // Active at as_of_ts iff no superseding fact existed yet at <= as_of_ts
                match &f.superseded_by {
                    Some(sup_id) => !present_ids.contains(sup_id.as_str()),
                    None => true,
                }
            })
            .map(|f| json!({"id": f.id, "handle": f.handle, "category": f.category, "text": f.text, "ts": f.ts, "date_ymd": f.date_ymd}))
            .collect();
        let mut out = json!({
            "entity_id": entity_id,
            "as_of_ts": as_of_ts,
            "entity": ent,
            "active_facts": active,
        });
        if let Some(e) = read_error {
            out["error"] = json!(e);
        }
        out
    }

    /// Single-pass 1..6-word n-gram alias matcher with ambiguity refusal & hub privacy wall.
    pub fn match_text(
        &self,
        text: &str,
        hub: Option<&str>,
        _profile_id: Option<&str>,
    ) -> Vec<EntityRecord> {
        let tokens: Vec<String> = WORD_RE
            .find_iter(&text.to_ascii_lowercase())
            .map(|m| {
                m.as_str()
                    .trim_matches(|c| c == '\'' || c == '.' || c == '-')
                    .to_string()
            })
            .filter(|w| !w.is_empty())
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut grams = HashSet::new();
        for i in 0..tokens.len() {
            let max_l = (tokens.len() - i).min(6);
            for l in 1..=max_l {
                grams.insert(tokens[i..i + l].join(" "));
            }
        }
        let alias_map: HashMap<String, Vec<String>> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = if hub.is_some() {
                "SELECT ea.alias_norm, ea.entity_id FROM entity_aliases ea JOIN entities e ON e.id = ea.entity_id WHERE e.status != 'archived' AND (e.hub IS NULL OR e.hub = ?1)"
            } else {
                "SELECT ea.alias_norm, ea.entity_id FROM entity_aliases ea JOIN entities e ON e.id = ea.entity_id WHERE e.status != 'archived'"
            };
            let mut m: HashMap<String, Vec<String>> = HashMap::new();
            let map_row =
                |r: &rusqlite::Row<'_>| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?));
            let rows = match hub {
                Some(h) => query_rows(&c, sql, params![h], map_row),
                None => query_rows(&c, sql, [], map_row),
            };
            for (al, eid) in rows_or_empty("match_text", rows) {
                let entry = m.entry(al).or_default();
                if !entry.contains(&eid) {
                    entry.push(eid);
                }
            }
            m
        };

        let mut matched_ids = Vec::new();
        let mut seen = HashSet::new();
        // Sort longest n-grams first for deterministic matching
        let mut sorted_grams: Vec<String> = grams.into_iter().collect();
        sorted_grams.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        for g in sorted_grams {
            if let Some(eids) = alias_map.get(&g) {
                // Ambiguity refusal: refuse alias shared by >1 active entities in scope
                if eids.len() == 1 && seen.insert(eids[0].clone()) {
                    matched_ids.push(eids[0].clone());
                }
            }
        }
        matched_ids
            .into_iter()
            .filter_map(|id| self.get_entity(&id))
            .collect()
    }
}

/// One fact row as read by `entity_as_of`.
struct FactAt {
    id: String,
    handle: String,
    category: String,
    text: String,
    superseded_by: Option<String>,
    ts: f64,
    date_ymd: String,
}

#[derive(Default)]
struct SessionTrackerState {
    turn: usize,
    sent: HashMap<String, (String, usize)>,
}

#[derive(Clone)]
pub struct EntityContextTracker {
    pub entities: EntityDossierEngine,
    state: Arc<Mutex<HashMap<String, SessionTrackerState>>>,
}

impl EntityContextTracker {
    pub fn new(entities: EntityDossierEngine) -> Self {
        Self {
            entities,
            state: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn for_turn(
        &self,
        session_id: &str,
        text: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
        team_entity_id: Option<&str>,
        fresh: bool,
    ) -> String {
        self.render_delta(
            session_id,
            text,
            hub,
            profile_id,
            team_entity_id,
            fresh,
            TURN_ENTITIES,
            false,
        )
    }

    pub fn for_tool_result(
        &self,
        session_id: &str,
        text: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
    ) -> String {
        self.render_delta(
            session_id,
            text,
            hub,
            profile_id,
            None,
            false,
            TOOL_ENTITIES,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_delta(
        &self,
        session_id: &str,
        text: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
        team_entity_id: Option<&str>,
        fresh: bool,
        cap: usize,
        is_tool: bool,
    ) -> String {
        let mut matched = self.entities.match_text(text, hub, profile_id);
        if let Some(tid) = team_entity_id
            && !matched.iter().any(|e| e.id == tid)
            && let Some(te) = self.entities.get_entity(tid)
        {
            matched.insert(0, te);
        }
        let mut st_map = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = st_map.entry(session_id.to_string()).or_default();
        if fresh {
            st.sent.clear();
            st.turn = 0;
        }
        if !is_tool {
            st.turn += 1;
        }
        let mut blocks = Vec::new();
        for ent in matched.into_iter().take(cap) {
            let brief = if ent.brief_md.is_empty() {
                self.entities.recompile_brief(&ent.id).unwrap_or_default()
            } else {
                ent.brief_md.clone()
            };
            let hash = hex::encode(Sha1::digest(brief.as_bytes()));
            let should_send = match st.sent.get(&ent.id) {
                None => true,
                Some((prev_h, prev_turn)) => {
                    prev_h != &hash || st.turn.saturating_sub(*prev_turn) >= RESEND_TURNS
                }
            };
            if should_send && !brief.is_empty() {
                st.sent.insert(ent.id.clone(), (hash, st.turn));
                let lim = if team_entity_id == Some(ent.id.as_str()) {
                    TEAM_BRIEF_CHAR_CAP
                } else {
                    BRIEF_CHAR_CAP
                };
                let clipped: String = brief.chars().take(lim).collect();
                blocks.push(clipped);
            }
        }
        if blocks.is_empty() {
            String::new()
        } else {
            format!(
                "<entity_context>\n{}\n</entity_context>",
                blocks.join("\n\n")
            )
        }
    }
}
