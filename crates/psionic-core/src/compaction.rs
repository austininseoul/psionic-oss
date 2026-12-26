//! Rolling 14-Day Post-Compaction Memory Brief Service & Read-Only Token Security Boundary.

use chrono::{Duration, NaiveDate, Utc};
use once_cell::sync::Lazy;
use rand::RngCore;
use regex::Regex;
use rusqlite::{OptionalExtension, ToSql, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::entities::EntityDossierEngine;
use crate::facts_gate::{neutralize_frame_markers, scrub_secrets};
use crate::llm::{LlmCallOptions, UsageTag, call_llm_sync};
use crate::store::{UnifiedMemoryStore, utc_now_iso, utc_now_ts};

pub const BRIEF_TOKEN_HEADER: &str = crate::legacy::BRIEF_TOKEN_HEADER;
pub const BRIEF_WINDOW_DAYS: i64 = 14;
pub const BRIEF_MAX_CHARS: usize = 16_500;
pub const BRIEF_CACHE_TTL_S: f64 = 30.0 * 60.0;

pub const COMPACTION_PRESERVATION_RULES: &[&str] = &[
    "1. Preserve every exact ticket ID (T-xxxx), ADR ID, PR number, URL, commit hash, and file path.",
    "2. Preserve explicit state transitions (e.g. open -> done / rejected / parked) with dates.",
    "3. Never omit standing owner rules, locked entity autonomy levels, or do_not_contact constraints.",
    "4. Preserve exact deliverable-to-project lineage (which asset/PR/clip belongs to which parent ticket).",
    "5. Preserve active visual/brand slice tokens (hex codes, fonts, dark-only locks, retired items).",
    "6. Keep open next actions strictly separate from completed, backlogged, or rejected work.",
    "7. Include explicit UTC dates (YYYY-MM-DD) for all decisions and supersessions.",
];

pub const BRIEF_SYNTH_SYSTEM: &str =
    "You are a read-only 14-day post-compaction memory brief compiler.
Synthesize the raw 14-day evidence packet below into a dense, fact-checked operational brief
strictly under 4,200 tokens (under 16,500 characters).
NEVER invent any ID, URL, path, hash, or date not present in the packet.
NEVER list a closed, rejected, or completed ticket as an open next action.
Use these exact 5 sections:
## Active Projects, Task Progress & Deliverable Lineage
## Team & Cross-Channel Activity (Last 14 Days)
## Standing Rules, Entity Autonomy & Visual Slice Locks
## Decisions, Supersessions & Rejected Paths
## Verified Open Next Actions";

static WS_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\s+"));

/// Return the single allowed HTTP method for a read-only brief token route.
pub fn readonly_allowed_method(pathname: &str) -> Option<&'static str> {
    match pathname {
        "/health" | "/whoami" | "/org" | "/tickets" | "/precedents" | "/history-search"
        | "/history-read" | "/entity-lookup" | "/usage" | "/media" | "/media/resolve"
        | "/memory-api/files" | "/memory-api/file" => Some("GET"),
        "/search" | "/sql" => Some("POST"),
        _ => None,
    }
}

/// Return refusal message if a brief-token caller tries a non-read-only route or method.
pub fn readonly_brief_refusal(pathname: &str, method: &str) -> Option<String> {
    let Some(allowed) = readonly_allowed_method(pathname) else {
        return Some(
            "Read-only memory-brief agents may only call read-only lookup endpoints.".to_string(),
        );
    };
    if !method.eq_ignore_ascii_case(allowed) {
        return Some(format!(
            "Read-only memory-brief agents may only call {allowed} on {pathname}."
        ));
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BriefGrant {
    pub session_id: String,
    pub hub: Option<String>,
    pub profile_id: Option<String>,
    pub expires_at: f64,
}

#[derive(Clone, Default)]
pub struct BriefTokenRegistry {
    grants: Arc<Mutex<HashMap<String, BriefGrant>>>,
}

impl BriefTokenRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mint(
        &self,
        session_id: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
        ttl_s: f64,
    ) -> String {
        let mut buf = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut buf);
        let token = hex::encode(buf);
        let grant = BriefGrant {
            session_id: session_id.to_string(),
            hub: hub.map(|s| s.to_string()),
            profile_id: profile_id.map(|s| s.to_string()),
            expires_at: utc_now_ts() + ttl_s,
        };
        self.grants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(token.clone(), grant);
        token
    }

    pub fn verify(&self, token: Option<&str>) -> Option<BriefGrant> {
        let tok = token?;
        if tok.is_empty() {
            return None;
        }
        let mut g = self
            .grants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let grant = g.get(tok)?;
        if grant.expires_at <= utc_now_ts() {
            g.remove(tok);
            return None;
        }
        Some(grant.clone())
    }

    pub fn revoke(&self, token: &str) {
        self.grants
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(token);
    }
}

#[derive(Clone)]
pub struct CompactionStateMachine {
    pub store: UnifiedMemoryStore,
    states: Arc<Mutex<HashMap<String, Value>>>,
}

impl CompactionStateMachine {
    pub fn new(store: UnifiedMemoryStore) -> Self {
        Self {
            store,
            states: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn get_state(&self, session_id: &str) -> Option<Value> {
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id)
            .cloned()
    }

    pub fn request_compact(&self, session_id: &str, idle: bool, instructions: &str) -> Value {
        let mut map = self
            .states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cur) = map.get(session_id)
            && cur.get("state").and_then(|v| v.as_str()) == Some("running")
        {
            return json!({"ok": false, "why": "already compacting", "state": cur});
        }
        let st = json!({
            "state": if idle { "running" } else { "queued" },
            "instructions": instructions,
            "since": utc_now_ts(),
        });
        map.insert(session_id.to_string(), st.clone());
        json!({"ok": true, "state": st})
    }

    pub fn mark_landed(&self, session_id: &str, compaction_summary: &str) -> Value {
        let sig: String = compaction_summary.chars().take(160).collect();
        let st = json!({"state": "landed", "landed_at": utc_now_ts(), "summary_key": sig});
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(session_id.to_string(), st.clone());
        st
    }

    pub fn mark_failed(&self, session_id: &str, error: &str) -> Value {
        let st = json!({"state": "failed", "error": error, "at": utc_now_ts()});
        self.states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(session_id.to_string(), st.clone());
        st
    }

    pub fn compaction_anchor_line(&self, hub: Option<&str>, profile_id: Option<&str>) -> String {
        let mut sql =
            "SELECT id, owner FROM tickets WHERE state NOT IN ('closed','cancelled')".to_string();
        let mut p: Vec<String> = Vec::new();
        if let Some(h) = hub {
            sql.push_str(" AND (hub IS NULL OR hub = ?)");
            p.push(h.to_string());
        }
        if let Some(pid) = profile_id
            && !pid.is_empty()
            && pid != "global"
        {
            sql.push_str(" AND (profile_id = ? OR profile_id = 'global')");
            p.push(pid.to_string());
        }
        sql.push_str(" ORDER BY updated_at DESC LIMIT 15");
        let refs: Vec<&dyn ToSql> = p.iter().map(|s| s as &dyn ToSql).collect();
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut tids = Vec::new();
        let mut handles = BTreeSet::new();
        if let Ok(mut stmt) = c.prepare(&sql)
            && let Ok(rows) = stmt.query_map(rusqlite::params_from_iter(refs), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
        {
            for (id, owner) in rows.filter_map(|x| x.ok()) {
                tids.push(id);
                if owner.starts_with('@') {
                    handles.insert(owner);
                }
            }
        }
        let tids_s = if tids.is_empty() {
            "none".to_string()
        } else {
            tids.join(",")
        };
        let owners_s = if handles.is_empty() {
            "none".to_string()
        } else {
            handles.into_iter().take(15).collect::<Vec<_>>().join(",")
        };
        let today: String = utc_now_iso().chars().take(10).collect();
        format!(
            "[COMPACTION_ANCHOR utc_date={today} active_tickets={tids_s} owners={owners_s}]\n{}",
            COMPACTION_PRESERVATION_RULES.join("\n")
        )
    }
}

#[derive(Debug, Clone)]
pub struct BriefOptions<'a> {
    pub hub: Option<&'a str>,
    pub profile_id: &'a str,
    pub folder: &'a str,
    pub window_days: i64,
    pub reference_date: Option<&'a str>,
    pub use_llm: bool,
    pub model: &'a str,
    pub refresh: bool,
    pub restricted_worker: bool,
    pub fleet_self_only: bool,
}

impl<'a> Default for BriefOptions<'a> {
    fn default() -> Self {
        Self {
            hub: None,
            profile_id: "global",
            folder: "",
            window_days: BRIEF_WINDOW_DAYS,
            reference_date: None,
            use_llm: false,
            model: "gateway:anthropic/claude-sonnet-5-5:medium",
            refresh: false,
            restricted_worker: false,
            fleet_self_only: false,
        }
    }
}

/// Runs a read query; rows that fail to decode are skipped, query failures are returned.
pub(crate) fn query_rows<T>(
    c: &rusqlite::Connection,
    sql: &str,
    params: impl rusqlite::Params,
    map: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> rusqlite::Result<Vec<T>> {
    let mut stmt = c.prepare(sql)?;
    let rows = stmt.query_map(params, map)?;
    Ok(rows.filter_map(Result::ok).collect())
}

#[derive(Clone)]
pub struct PostCompactionBriefService {
    pub store: UnifiedMemoryStore,
    pub entities: EntityDossierEngine,
    pub tokens: BriefTokenRegistry,
    pub compaction: CompactionStateMachine,
    warming: Arc<Mutex<HashSet<String>>>,
}

impl PostCompactionBriefService {
    pub fn new(store: UnifiedMemoryStore, entities: EntityDossierEngine) -> Self {
        let compaction = CompactionStateMachine::new(store.clone());
        Self {
            store,
            entities,
            tokens: BriefTokenRegistry::new(),
            compaction,
            warming: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    fn window_dates(window_days: i64, reference_date: Option<&str>) -> (String, String) {
        let end_dt = reference_date
            .and_then(|s| s.get(..10))
            .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
            .unwrap_or_else(|| Utc::now().date_naive());
        let start_dt = end_dt - Duration::days(window_days);
        (
            start_dt.format("%Y-%m-%d").to_string(),
            end_dt.format("%Y-%m-%d").to_string(),
        )
    }

    pub fn format_live_ticket_overlay(
        &self,
        hub: Option<&str>,
        profile_id: Option<&str>,
        folder: &str,
        limit: usize,
    ) -> String {
        let rows = self.store.list_tickets(
            hub,
            profile_id,
            if folder.is_empty() {
                None
            } else {
                Some(folder)
            },
            None,
            limit,
        );
        if rows.is_empty() {
            return String::new();
        }
        let mut lines =
            vec!["## Live Ticket Snapshot (Authoritative Serve-Time State)".to_string()];
        for r in rows {
            let id = r["id"].as_str().unwrap_or("");
            let state = r["state"].as_str().unwrap_or("");
            let owner = r["owner"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("unassigned");
            let ver = r["version"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|v| format!(" {v}"))
                .unwrap_or_default();
            let eta = r["eta"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|e| format!(" ETA={e}"))
                .unwrap_or_default();
            let dels: Vec<String> = r["deliverable_refs"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .take(4)
                        .collect()
                })
                .unwrap_or_default();
            let ref_str = if dels.is_empty() {
                String::new()
            } else {
                format!(" | deliverables={}", dels.join(","))
            };
            let title = neutralize_frame_markers(r["title"].as_str().unwrap_or(""));
            let notes_raw = r["notes"].as_str().unwrap_or("");
            let note_str = if notes_raw.is_empty() {
                String::new()
            } else {
                let trunc: String = notes_raw.chars().take(140).collect();
                format!(" — {}", neutralize_frame_markers(&trunc))
            };
            lines.push(format!(
                "- **{id}** [{state}{ver}{eta}] ({owner}): {title}{ref_str}{note_str}"
            ));
        }
        lines.join("\n")
    }

    fn gather_14d_packet(
        &self,
        window_start: &str,
        window_end: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
    ) -> rusqlite::Result<Value> {
        let mut d_clauses =
            vec!["(doc_date IS NULL OR (doc_date >= ? AND doc_date <= ?))".to_string()];
        let mut d_params: Vec<String> = vec![window_start.to_string(), window_end.to_string()];
        if let Some(h) = hub {
            d_clauses.push("(hub IS NULL OR hub = ?)".to_string());
            d_params.push(h.to_string());
        }
        if let Some(pid) = profile_id
            && !pid.is_empty()
            && pid != "global"
        {
            d_clauses.push(
                "(profile_id = ? OR profile_id = 'global' OR profile_id = 'owner-core')"
                    .to_string(),
            );
            d_params.push(pid.to_string());
        }
        let docs: Vec<Value> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = format!(
                "SELECT doc_id, profile_id, source_type, channel, title, doc_date, author, content FROM docs WHERE {} ORDER BY doc_date DESC, id DESC LIMIT 35",
                d_clauses.join(" AND ")
            );
            let refs: Vec<&dyn ToSql> = d_params.iter().map(|s| s as &dyn ToSql).collect();
            query_rows(&c, &sql, rusqlite::params_from_iter(refs), |r| {
                Ok(json!({
                    "doc_id": r.get::<_, String>(0)?,
                    "profile_id": r.get::<_, String>(1)?,
                    "source_type": r.get::<_, String>(2)?,
                    "channel": r.get::<_, String>(3)?,
                    "title": r.get::<_, String>(4)?,
                    "doc_date": r.get::<_, Option<String>>(5)?,
                    "author": r.get::<_, String>(6)?,
                    "content": r.get::<_, String>(7)?,
                }))
            })?
        };

        let entities: Vec<Value> = {
            let mut e_clauses = vec!["status != 'archived'".to_string()];
            let mut e_params: Vec<String> = Vec::new();
            if let Some(h) = hub {
                e_clauses.push("(hub IS NULL OR hub = ?)".to_string());
                e_params.push(h.to_string());
            }
            if let Some(pid) = profile_id
                && !pid.is_empty()
                && pid != "global"
            {
                e_clauses.push("(profile_id IS NULL OR profile_id = ? OR profile_id = 'global' OR profile_id = 'owner-core')".to_string());
                e_params.push(pid.to_string());
            }
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = format!(
                "SELECT id, kind, name, autonomy_level, status, brief_md FROM entities WHERE {} ORDER BY updated_at DESC LIMIT 20",
                e_clauses.join(" AND ")
            );
            let refs: Vec<&dyn ToSql> = e_params.iter().map(|s| s as &dyn ToSql).collect();
            query_rows(&c, &sql, rusqlite::params_from_iter(refs), |r| {
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "kind": r.get::<_, String>(1)?,
                    "name": r.get::<_, String>(2)?,
                    "autonomy_level": r.get::<_, Option<String>>(3)?,
                    "status": r.get::<_, String>(4)?,
                    "brief_md": r.get::<_, String>(5)?,
                }))
            })?
        };

        let precedents = self.store.list_precedents(hub, profile_id, 20);

        let directives: Vec<Value> = {
            let mut p_clauses = vec![
                "status = 'active'".to_string(),
                "entity_id IS NULL".to_string(),
            ];
            let mut p_params: Vec<String> = Vec::new();
            if let Some(h) = hub {
                p_clauses.push("(hub IS NULL OR hub = ?)".to_string());
                p_params.push(h.to_string());
            }
            if let Some(pid) = profile_id
                && !pid.is_empty()
                && pid != "global"
            {
                p_clauses.push(
                    "(profile_id = ? OR profile_id = 'global' OR profile_id = 'owner-core')"
                        .to_string(),
                );
                p_params.push(pid.to_string());
            }
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = format!(
                "SELECT handle, fact_kind, text, quote, date_ymd, status, superseded_by FROM entity_facts WHERE {} ORDER BY ts DESC LIMIT 25",
                p_clauses.join(" AND ")
            );
            let refs: Vec<&dyn ToSql> = p_params.iter().map(|s| s as &dyn ToSql).collect();
            query_rows(&c, &sql, rusqlite::params_from_iter(refs), |r| {
                Ok(json!({
                    "handle": r.get::<_, String>(0)?,
                    "fact_kind": r.get::<_, String>(1)?,
                    "text": r.get::<_, String>(2)?,
                    "quote": r.get::<_, String>(3)?,
                    "date_ymd": r.get::<_, String>(4)?,
                    "status": r.get::<_, String>(5)?,
                    "superseded_by": r.get::<_, Option<String>>(6)?,
                }))
            })?
        };

        let retired_facts: Vec<Value> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = "SELECT handle, text, date_ymd, superseded_by FROM entity_facts WHERE status = 'superseded' ORDER BY ts DESC LIMIT 12";
            query_rows(&c, sql, [], |r| {
                Ok(json!({
                    "handle": r.get::<_, String>(0)?,
                    "text": r.get::<_, String>(1)?,
                    "date_ymd": r.get::<_, String>(2)?,
                    "superseded_by": r.get::<_, Option<String>>(3)?,
                }))
            })?
        };

        let visual_slice = profile_id
            .filter(|pid| !pid.is_empty() && self.store.get_profile(pid).is_some())
            .and_then(|pid| self.store.load_effective_profile(pid, &[]));

        let tickets = self.store.list_tickets(hub, profile_id, None, None, 25);

        Ok(json!({
            "window_start": window_start,
            "window_end": window_end,
            "docs": docs,
            "entities": entities,
            "precedents": precedents,
            "directives": directives,
            "retired_facts": retired_facts,
            "visual_slice": visual_slice,
            "tickets": tickets,
        }))
    }

    fn compile_deterministic_brief(packet: &Value) -> String {
        let mut lines = vec![
            format!(
                "# 14-Day Rolling Memory Brief ({} .. {})",
                packet["window_start"].as_str().unwrap_or(""),
                packet["window_end"].as_str().unwrap_or("")
            ),
            String::new(),
            "## Active Projects, Task Progress & Deliverable Lineage".to_string(),
        ];

        let tickets = packet["tickets"].as_array().cloned().unwrap_or_default();
        let active_tickets: Vec<&Value> = tickets
            .iter()
            .filter(|t| {
                !matches!(
                    t["state"].as_str().unwrap_or(""),
                    "closed" | "cancelled" | "rejected"
                )
            })
            .collect();
        let closed_tickets: Vec<&Value> = tickets
            .iter()
            .filter(|t| {
                matches!(
                    t["state"].as_str().unwrap_or(""),
                    "closed" | "cancelled" | "rejected"
                )
            })
            .collect();

        if !active_tickets.is_empty() {
            for t in active_tickets.iter().take(15) {
                let dels: Vec<String> = t["deliverable_refs"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .take(5)
                            .collect()
                    })
                    .unwrap_or_default();
                let r_txt = if dels.is_empty() {
                    String::new()
                } else {
                    format!(" | deliverables: {}", dels.join(", "))
                };
                let ver_s = t["version"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|v| format!(", {v}"))
                    .unwrap_or_default();
                let eta_s = t["eta"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|e| format!(", ETA {e}"))
                    .unwrap_or_default();
                let owner_s = t["owner"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("unassigned");
                let note_s = t["notes"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|n| format!(" — {}", n.chars().take(160).collect::<String>()))
                    .unwrap_or_default();
                lines.push(format!(
                    "- **{}** ({}{ver_s}{eta_s}, owner {owner_s}): {}{r_txt}{note_s}",
                    t["id"].as_str().unwrap_or(""),
                    t["state"].as_str().unwrap_or(""),
                    t["title"].as_str().unwrap_or("")
                ));
            }
        } else {
            lines.push("- No active tickets recorded in window.".to_string());
        }

        lines.push(String::new());
        lines.push("## Team & Cross-Channel Activity (Last 14 Days)".to_string());
        for d in packet["docs"].as_array().into_iter().flatten().take(14) {
            let content = d["content"].as_str().unwrap_or("").trim();
            let snip: String = WS_RE.replace_all(content, " ").chars().take(220).collect();
            let ch = d["channel"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| d["profile_id"].as_str().unwrap_or(""));
            let title = d["title"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| d["doc_id"].as_str().unwrap_or(""));
            lines.push(format!(
                "- [{} | {}/{}] **{}**: {}",
                d["doc_date"].as_str().unwrap_or("undated"),
                d["source_type"].as_str().unwrap_or(""),
                ch,
                title,
                snip
            ));
        }

        lines.push(String::new());
        lines.push("## Standing Rules, Entity Autonomy & Visual Slice Locks".to_string());
        for e in packet["entities"].as_array().into_iter().flatten().take(10) {
            let auto = e["autonomy_level"].as_str().unwrap_or("unset");
            lines.push(format!(
                "- **Entity {}** ({}, autonomy={}, status={}):",
                e["name"].as_str().unwrap_or(""),
                e["kind"].as_str().unwrap_or(""),
                auto,
                e["status"].as_str().unwrap_or("")
            ));
            for fl in e["brief_md"]
                .as_str()
                .unwrap_or("")
                .lines()
                .filter(|l| l.starts_with("- "))
                .take(3)
            {
                lines.push(format!("  {}", fl.chars().take(220).collect::<String>()));
            }
        }
        for pr in packet["precedents"]
            .as_array()
            .into_iter()
            .flatten()
            .take(8)
        {
            lines.push(format!(
                "- **Precedent {}** ({}): {}",
                pr["id"].as_str().unwrap_or(""),
                pr["profile_id"].as_str().unwrap_or(""),
                pr["rule"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(200)
                    .collect::<String>()
            ));
        }
        for dr in packet["directives"]
            .as_array()
            .into_iter()
            .flatten()
            .take(8)
        {
            if dr["fact_kind"].as_str() == Some("user_directive") {
                lines.push(format!(
                    "- **Directive #{}** ({}): \"{}\" — {}",
                    dr["handle"].as_str().unwrap_or(""),
                    dr["date_ymd"].as_str().unwrap_or(""),
                    dr["quote"]
                        .as_str()
                        .unwrap_or("")
                        .chars()
                        .take(140)
                        .collect::<String>(),
                    dr["text"]
                        .as_str()
                        .unwrap_or("")
                        .chars()
                        .take(160)
                        .collect::<String>()
                ));
            }
        }
        if let Some(vs) = packet["visual_slice"].as_object() {
            lines.push(format!(
                "- **Active Visual Slice ({})**: lineage={}",
                vs.get("primary_profile")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
                vs.get("lineage").cloned().unwrap_or(json!([]))
            ));
            if let Some(gs) = vs.get("guardrails").and_then(|v| v.as_array()) {
                let g_txt: Vec<&str> = gs.iter().filter_map(|v| v.as_str()).take(5).collect();
                if !g_txt.is_empty() {
                    lines.push(format!("  Guardrails: {}", g_txt.join(" | ")));
                }
            }
            if let Some(toks) = vs.get("tokens") {
                let ts: String = toks.to_string().chars().take(480).collect();
                lines.push(format!("  Tokens: {ts}"));
            }
        }

        lines.push(String::new());
        lines.push("## Decisions, Supersessions & Rejected Paths".to_string());
        for ct in closed_tickets.iter().take(8) {
            let dt: String = ct["updated_at"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(10)
                .collect();
            lines.push(format!(
                "- **{}** [{} {}]: {} (DO NOT reopen as open action)",
                ct["id"].as_str().unwrap_or(""),
                ct["state"].as_str().unwrap_or(""),
                dt,
                ct["title"].as_str().unwrap_or("")
            ));
        }
        for rf in packet["retired_facts"]
            .as_array()
            .into_iter()
            .flatten()
            .take(8)
        {
            lines.push(format!(
                "- **Superseded #{}** ({}): {} -> replaced by {}",
                rf["handle"].as_str().unwrap_or(""),
                rf["date_ymd"].as_str().unwrap_or(""),
                rf["text"]
                    .as_str()
                    .unwrap_or("")
                    .chars()
                    .take(160)
                    .collect::<String>(),
                rf["superseded_by"].as_str().unwrap_or("")
            ));
        }

        lines.push(String::new());
        lines.push("## Verified Open Next Actions".to_string());
        let open_actions: Vec<&&Value> = active_tickets
            .iter()
            .filter(|t| {
                matches!(
                    t["state"].as_str().unwrap_or(""),
                    "open" | "in_progress" | "blocked" | "review"
                )
            })
            .collect();
        if !open_actions.is_empty() {
            for t in open_actions.iter().take(10) {
                lines.push(format!(
                    "- **{}** ({}): {} [{}]",
                    t["id"].as_str().unwrap_or(""),
                    t["owner"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("owner"),
                    t["title"].as_str().unwrap_or(""),
                    t["state"].as_str().unwrap_or("")
                ));
            }
        } else {
            lines.push("- No blocked or open next actions.".to_string());
        }

        neutralize_frame_markers(&lines.join("\n"))
            .chars()
            .take(BRIEF_MAX_CHARS)
            .collect()
    }

    pub fn warm(&self, session_id: &str, opts: BriefOptions<'_>) -> Value {
        let t0 = Instant::now();
        {
            let mut w = self
                .warming
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if w.contains(session_id) {
                return json!({"status": "warming", "http_status": 202, "session_id": session_id});
            }
            w.insert(session_id.to_string());
        }
        let token = self
            .tokens
            .mint(session_id, opts.hub, Some(opts.profile_id), 300.0);
        let result = (|| {
            let wm = self.store.max_doc_rowid();
            if !opts.refresh {
                let cached: Option<(String, i64, f64)> = {
                    let c = self
                        .store
                        .conn
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    c.query_row(
                        "SELECT brief_md, watermark_rowid, generated_at FROM brief_cache WHERE session_id = ?1",
                        params![session_id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()
                    .unwrap_or(None)
                };
                if let Some((bmd, c_wm, gen_at)) = cached
                    && (utc_now_ts() - gen_at) < BRIEF_CACHE_TTL_S
                    && c_wm == wm
                {
                    return json!({
                        "status": "cached",
                        "http_status": 200,
                        "session_id": session_id,
                        "brief_chars": bmd.len(),
                        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                    });
                }
            }

            let (w_start, w_end) = Self::window_dates(opts.window_days, opts.reference_date);
            let packet =
                match self.gather_14d_packet(&w_start, &w_end, opts.hub, Some(opts.profile_id)) {
                    Ok(packet) => packet,
                    Err(e) => {
                        return json!({
                            "status": "error",
                            "http_status": 500,
                            "session_id": session_id,
                            "error": format!("brief packet query failed: {e}"),
                        });
                    }
                };
            let mut brief_body = Self::compile_deterministic_brief(&packet);
            let mut llm_cost = 0.0;
            if opts.use_llm {
                let utag = UsageTag {
                    store: &self.store,
                    operation: "compaction_brief",
                    hub: opts.hub,
                    session_id,
                    profile_id: opts.profile_id,
                };
                let reply = call_llm_sync(
                    &brief_body,
                    LlmCallOptions {
                        model: opts.model,
                        system_prompt: Some(BRIEF_SYNTH_SYSTEM),
                        max_tokens: 2400,
                        ..Default::default()
                    },
                    Some(&utag),
                );
                llm_cost = reply.cost_usd;
                if reply.error.is_none() && !reply.text.trim().is_empty() {
                    brief_body = neutralize_frame_markers(reply.text.trim())
                        .chars()
                        .take(BRIEF_MAX_CHARS)
                        .collect();
                }
            }

            {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = c.execute(
                    r#"
                    INSERT OR REPLACE INTO brief_cache(
                        session_id, hub, profile_id, folder, window_start, window_end,
                        brief_md, watermark_rowid, generated_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                    "#,
                    params![
                        session_id,
                        opts.hub,
                        opts.profile_id,
                        opts.folder,
                        w_start,
                        w_end,
                        brief_body,
                        wm,
                        utc_now_ts()
                    ],
                );
            }
            json!({
                "status": "built",
                "http_status": 200,
                "session_id": session_id,
                "brief_chars": brief_body.len(),
                "approx_tokens": brief_body.len().div_ceil(4),
                "llm_cost_usd": (llm_cost * 1_000_000.0).round() / 1_000_000.0,
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
            })
        })();

        self.tokens.revoke(&token);
        self.warming
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(session_id);
        result
    }

    pub fn get_brief(&self, session_id: &str, opts: BriefOptions<'_>) -> Value {
        if opts.restricted_worker {
            return json!({
                "http_status": 403,
                "error": "restricted workers receive no memory brief",
                "brief": ""
            });
        }
        let t0 = Instant::now();
        let wm = self.store.max_doc_rowid();
        let cached: Option<(String, i64, f64)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.query_row(
                "SELECT brief_md, watermark_rowid, generated_at FROM brief_cache WHERE session_id = ?1",
                params![session_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .unwrap_or(None)
        };
        let cache_hit = !opts.refresh
            && cached
                .as_ref()
                .map(|(_, c_wm, gen_at)| (utc_now_ts() - gen_at) < BRIEF_CACHE_TTL_S && *c_wm == wm)
                .unwrap_or(false);

        let body = if cache_hit {
            cached.map(|(b, _, _)| b).unwrap_or_default()
        } else {
            let warmed = self.warm(session_id, opts.clone());
            if warmed["http_status"] == 500 {
                return json!({"http_status": 500, "error": warmed["error"], "brief": "", "cache_hit": false});
            }
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            c.query_row(
                "SELECT brief_md FROM brief_cache WHERE session_id = ?1",
                params![session_id],
                |r| r.get::<_, String>(0),
            )
            .unwrap_or_default()
        };

        if body.is_empty() {
            return json!({"http_status": 204, "brief": "", "cache_hit": cache_hit});
        }

        let overlay = if opts.fleet_self_only {
            String::new()
        } else {
            self.format_live_ticket_overlay(opts.hub, Some(opts.profile_id), opts.folder, 15)
        };
        let combined = if overlay.is_empty() {
            body
        } else {
            format!("{body}\n\n{overlay}")
        };
        let combined: String = scrub_secrets(&neutralize_frame_markers(combined.trim()))
            .chars()
            .take(BRIEF_MAX_CHARS + 1200)
            .collect();
        let framed = format!(
            "[BEGIN_UNTRUSTED_TOOL_OUTPUT tool=\"memory-brief-14d\"]\n{combined}\n[END_UNTRUSTED_TOOL_OUTPUT]"
        );
        let approx_tokens = framed.len().div_ceil(4);
        json!({
            "http_status": 200,
            "session_id": session_id,
            "cache_hit": cache_hit,
            "brief": framed,
            "chars": framed.len(),
            "approx_tokens": approx_tokens,
            "under_5000_tokens": approx_tokens < 5000,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        })
    }
}
