//! Unified Single-Pass Post-Turn Extractor, 5-Job Consolidator, and Episodic Atomic Fact Compiler.

use chrono::{Duration, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use std::collections::{BTreeMap, HashMap};
use uuid::Uuid;

use crate::entities::EntityDossierEngine;
use crate::facts_gate::{
    CandidateFact, contains_secret, default_kind_caps, is_test_fixture, make_fact_handle,
    normalize_for_match, prune_facts, quote_supported, resolve_supersedes, scrub_secrets,
    validate_fact,
};
use crate::llm::{LlmCallOptions, UsageTag, call_llm_async, call_llm_sync, parse_json_object};
use crate::store::{DocInput, UnifiedMemoryStore, query_rows, utc_now_iso, utc_now_ts};

/// Source type, document count, average length, first date, last date.
type SourceStats = (String, i64, f64, Option<String>, Option<String>);

/// Report a job stopped by a database read error, in the `ok: false` shape callers already handle.
fn failed_job(job: &str, error: &rusqlite::Error) -> Value {
    eprintln!("[psionic] {job} failed: {error}");
    json!({"ok": false, "reason": "database_error", "error": error.to_string()})
}

pub const DREAM_WINDOW_DAYS: i64 = 14;
pub const L1_INJECT_BUDGET: usize = 6000;

static CSS_SELECTOR_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)((?:div|span|button|input|form|section|a)\.[a-z0-9_-]+|[a-z]+#[a-z0-9_-]+|:nth-child\(\d+\)|//[a-z]+\[@|\bref=e\d+\b)",
    )
});
static SITE_HOST_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)\b([a-z0-9-]+(?:\.[a-z0-9-]+)+\.(?:com|io|ai|app|dev|org|net|co|example))\b",
    )
});
static NON_SLUG_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[^a-z0-9]+"));
static DREAM_LINE_RE: Lazy<Regex> =
    Lazy::new(|| crate::rx::re(r"(?i)^\s*[-*]\s+([a-z0-9.-]+\.[a-z]{2,}):\s+(.+)$"));
static VERIFIED_TAG_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"(?i)\[verified\]"));
static WS_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\s+"));
static BULLET_SPEAKER_RE: Lazy<Regex> =
    Lazy::new(|| crate::rx::re(r"^-\s*\[[^|\]]+\|\s*([^\]]+)\]"));
static SPEAKER_SPLIT_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"(?i)\s*&\s*|\s+and\s+"));

pub const UNIFIED_EXTRACT_PROMPT: &str = r##"You extract durable long-term memory from ONE completed conversation turn.
Only extract knowledge that will still matter in a future unrelated task. Never record task progress,
one-off answers, CSS selectors, element refs, or credentials/secrets.

CRITICAL ATTRIBUTION RULES:
- For `observations` with kind="user_directive": `quote` MUST be copied EXACTLY, character-for-character,
  from inside <user_message>. NEVER quote <assistant_message>. An assistant refusal or suggestion is
  `work_state`, NEVER `user_directive`.
- For `entity_updates`: every fact's `quote` MUST come verbatim from <user_message>.
- If a new fact replaces an existing active memory listed in <active_memory>, put its exact `#handle`
  in `supersedes` (e.g. "#a1b2c3").

Return ONLY one JSON object:
{
  "observations": [
    {"kind": "user_directive|user_profile|work_state", "priority": "high|med|low", "text": "...", "quote": "...", "supersedes": ""}
  ],
  "entity_updates": [
    {"entity_id": null, "kind": "client|person|project|vendor|channel|team", "name": "...", "autonomy_level": null,
     "facts": [{"category": "autonomy|scope|style|billing|contact", "text": "...", "quote": "...", "supersedes": null}]}
  ],
  "site_notes": [
    {"host": "app.example.com", "text": "present-tense durable site behavior"}
  ],
  "precedents": [
    {"rule": "...", "context": "...", "choice": "...", "tags": []}
  ],
  "episodic": ["short dated note for 14-day dreamer"]
}
Use empty arrays when nothing qualifies."##;

pub const DREAM_SYSTEM_PROMPT: &str = r#"You consolidate recent episodic notes into durable site and project memory.
Rules:
- Promote observations seen >=2 times or explicitly verified. Skip task progress and one-offs.
- For each site: emit dated `history` entries citing the episodic doc, add new `add_current` facts,
  and list exact `remove_current` IDs when a newer observation contradicts an existing Current note.
- No CSS selectors, element refs, or secrets.
Return ONLY valid JSON:
{"sites":[{"host":"...","history":[{"text":"...","source":"..."}],"add_current":["..."],"remove_current":["c-xxxx"]}],
 "superseded_facts":[{"old_id":"...","by_id":"..."}]}"#;

pub const ENTITY_CONSOLIDATE_PROMPT: &str = r#"You tidy one entity dossier. Active facts are listed oldest first with id and date.
Identify ONLY older facts that a NEWER fact directly contradicts or strictly replaces.
Two facts that can both hold simultaneously are NOT contradictions.
Return ONLY valid JSON: {"superseded":[{"id":"older_id","by":"newer_id"}]}"#;

pub const ATOMIC_FACT_SYSTEM: &str = r#"Extract a COMPLETE, LOSSLESS list of atomic factual memory lines from ONE conversation session.

Rules (strict):
1. Strip empty greetings ("Hey!", "That's awesome!"), but NEVER drop ANY concrete fact, event, discovery, activity, trip, place, city, country, person, pet (and name), hobby, movie/book/game/song/band, food/drink, advice given, plan, job/school/education detail, object bought/owned, count/number, personal trait, image description ([image: ...]), OR notable personal reflection, philosophy, motto, or shared life-outlook statement (keep concise key phrases verbatim in quotes).
2. ALWAYS attribute EVERY line to the exact speaker(s) who experienced, said, or shared it — NEVER use ambiguous "they/he/she" without naming the speaker first! When a speaker shares a photo and the reply explicitly identifies what it shows or what was found (e.g., "found the perfect spot for her store"), capture BOTH the photo description and the identified finding on that turn.
3. ABSOLUTE DATE RESOLUTION: Whenever a speaker uses a relative time phrase ("yesterday", "last week", "last weekend", "last month", "next month", "two weeks ago", "last Sunday", "next Sunday", "last year", "this Friday"), resolve it explicitly relative to the Session Date printed at the top and include the resolved month/date/year in square brackets, e.g. `agreed to go surfing next month [October 2023]`, `took a road trip last month [July 2023]`, `went to Bali last year [2022]`.
4. COMPLETE LIST PRESERVATION: Never collapse lists into generic summaries. If someone did four activities (excursions, yoga classes, cafes, old temple) or gave three pieces of advice, list ALL of them explicitly.
5. PRESERVE TURN CITATIONS: Prefix every bullet with `[turn_id | Speaker]` using the exact `[D...]` or turn ID from the input, e.g.:
   - [D6:16 | Melanie] Camped at the beach with family on 6 July 2023; shared photo of family camping by water.
   - [D10:8 | Melanie] Mentioned going to the beach again recently with kids [image: three children playing on the beach with a kite].
   - [D29:34 | Deborah & Jolene] Agreed to go surfing together next month [October 2023].
6. Keep each bullet crisp (one line per atomic fact/event). Output ONLY plain `- [...] ...` bullet lines."#;

#[derive(Debug, Clone)]
pub struct IngestTurnOptions<'a> {
    pub assistant_text: &'a str,
    pub tool_output: &'a str,
    pub profile_id: &'a str,
    pub hub: Option<&'a str>,
    pub channel: &'a str,
    pub session_id: &'a str,
    pub doc_date: Option<&'a str>,
    pub ts: Option<f64>,
    pub use_llm: bool,
    pub model: &'a str,
    pub candidate_payload: Option<&'a Value>,
}

impl<'a> Default for IngestTurnOptions<'a> {
    fn default() -> Self {
        Self {
            assistant_text: "",
            tool_output: "",
            profile_id: "global",
            hub: None,
            channel: "",
            session_id: "session",
            doc_date: None,
            ts: None,
            use_llm: false,
            model: "gateway:anthropic/claude-haiku-5-5:low",
            candidate_payload: None,
        }
    }
}

#[derive(Clone)]
pub struct UnifiedTurnExtractor {
    pub store: UnifiedMemoryStore,
    pub entities: EntityDossierEngine,
}

impl UnifiedTurnExtractor {
    pub fn new(store: UnifiedMemoryStore, entities: EntityDossierEngine) -> Self {
        Self { store, entities }
    }

    fn active_observations(
        &self,
        profile_id: &str,
        hub: Option<&str>,
    ) -> rusqlite::Result<Vec<CandidateFact>> {
        let c = self
            .store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sql = if hub.is_some() {
            "SELECT id, handle, fact_kind, priority, text, quote, date_ymd, ts FROM entity_facts WHERE profile_id = ?1 AND (hub IS NULL OR hub = ?2) AND entity_id IS NULL AND status = 'active' ORDER BY ts ASC"
        } else {
            "SELECT id, handle, fact_kind, priority, text, quote, date_ymd, ts FROM entity_facts WHERE profile_id = ?1 AND entity_id IS NULL AND status = 'active' ORDER BY ts ASC"
        };
        let map_row = |r: &rusqlite::Row<'_>| {
            Ok(CandidateFact {
                id: r.get(0)?,
                handle: r.get(1)?,
                kind: r.get(2)?,
                priority: r.get(3)?,
                text: r.get(4)?,
                quote: r.get(5)?,
                date: r.get(6)?,
                status: "active".to_string(),
                supersedes: None,
                source_doc_id: None,
                source_ref: String::new(),
                ts: r.get(7)?,
            })
        };
        match hub {
            Some(h) => query_rows(&c, sql, params![profile_id, h], map_row),
            None => query_rows(&c, sql, params![profile_id], map_row),
        }
    }

    fn extract_deterministic_site_notes(user_text: &str, tool_output: &str) -> Value {
        let mut site_notes: Vec<Value> = Vec::new();
        let combined = format!("{user_text}\n{tool_output}");
        if let Some(cap) = SITE_HOST_RE.captures(&combined) {
            let host = cap[1].to_lowercase();
            for line in tool_output.lines() {
                let ln = line.trim();
                let low = ln.to_lowercase();
                if ln.len() >= 20
                    && !contains_secret(ln)
                    && !CSS_SELECTOR_RE.is_match(ln)
                    && [
                        "menu",
                        "lives under",
                        "requires",
                        "redirect",
                        "export",
                        "confirm",
                        "tab",
                    ]
                    .iter()
                    .any(|k| low.contains(k))
                {
                    site_notes.push(json!({
                        "host": host,
                        "text": ln.chars().take(200).collect::<String>()
                    }));
                    break;
                }
            }
        }

        json!({
            "observations": [],
            "entity_updates": [],
            "site_notes": site_notes,
            "precedents": [],
            "episodic": [],
        })
    }

    pub fn ingest_turn(&self, user_text: &str, opts: IngestTurnOptions<'_>) -> Value {
        self.try_ingest_turn(user_text, opts)
            .unwrap_or_else(|e| failed_job("ingest_turn", &e))
    }

    fn try_ingest_turn(
        &self,
        user_text: &str,
        opts: IngestTurnOptions<'_>,
    ) -> rusqlite::Result<Value> {
        let day: String = opts
            .doc_date
            .map(|s| s.to_string())
            .unwrap_or_else(|| utc_now_iso().chars().take(10).collect());
        let now_ts = opts.ts.unwrap_or_else(utc_now_ts);
        let uh = hex::encode(Sha1::digest(user_text.as_bytes()));
        let source_ref = format!("{}:{}:{}", opts.session_id, day, &uh[..8]);

        let prefix80: String = user_text.chars().take(80).collect();
        let td_hash = hex::encode(Sha1::digest(
            format!("{day}:{now_ts}:{prefix80}").as_bytes(),
        ));
        let turn_doc_id = format!("turn-{}-{}", opts.session_id, &td_hash[..10]);
        let mut doc_body = format!("User ({day}): {user_text}\n");
        if !opts.assistant_text.is_empty() {
            doc_body.push_str(&format!("\nAssistant: {}\n", opts.assistant_text));
        }
        if !opts.tool_output.is_empty() {
            let to_clip: String = opts.tool_output.chars().take(2500).collect();
            doc_body.push_str(&format!("\nTool output: {to_clip}\n"));
        }
        let ch = if opts.channel.is_empty() {
            opts.session_id
        } else {
            opts.channel
        };
        let _ = self.store.add_doc(
            &DocInput {
                doc_id: turn_doc_id.clone(),
                content: doc_body,
                title: format!("Turn {ch} ({day})"),
                profile_id: opts.profile_id.to_string(),
                hub: opts.hub.map(str::to_string),
                source_type: "chat".to_string(),
                channel: ch.to_string(),
                doc_date: Some(day.clone()),
                author: "user".to_string(),
                meta: json!({}),
                blob_ref: None,
            },
            true,
            None,
        );

        let mut llm_cost = 0.0;
        let mut llm_elapsed = 0.0;
        let extracted: Value = if let Some(cp) = opts.candidate_payload {
            cp.clone()
        } else if opts.use_llm {
            let active_obs = self.active_observations(opts.profile_id, opts.hub)?;
            let active_lines = active_obs
                .iter()
                .rev()
                .take(25)
                .rev()
                .map(|r| format!("- #{} [{}] {}", r.handle, r.kind, r.text))
                .collect::<Vec<_>>()
                .join("\n");
            let matched = self
                .entities
                .match_text(user_text, opts.hub, Some(opts.profile_id));
            let ent_lines = matched
                .iter()
                .take(6)
                .map(|e| {
                    format!(
                        "- id={} kind={} name={} autonomy={:?}",
                        e.id, e.kind, e.name, e.autonomy_level
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            let prompt = format!(
                "<active_memory>\n{}\n</active_memory>\n\n<known_entities>\n{}\n</known_entities>\n\n<user_message>\n{}\n</user_message>\n\n<assistant_message>\n{}\n</assistant_message>\n\n<tool_output>\n{}\n</tool_output>",
                if active_lines.is_empty() {
                    "(none)"
                } else {
                    &active_lines
                },
                if ent_lines.is_empty() {
                    "(none)"
                } else {
                    &ent_lines
                },
                user_text.chars().take(8000).collect::<String>(),
                opts.assistant_text.chars().take(4000).collect::<String>(),
                opts.tool_output.chars().take(2500).collect::<String>(),
            );
            let utag = UsageTag {
                store: &self.store,
                operation: "ingest_turn",
                hub: opts.hub,
                session_id: opts.session_id,
                profile_id: opts.profile_id,
            };
            let reply = call_llm_sync(
                &prompt,
                LlmCallOptions {
                    model: opts.model,
                    system_prompt: Some(UNIFIED_EXTRACT_PROMPT),
                    json_mode: true,
                    ..Default::default()
                },
                Some(&utag),
            );
            llm_cost = reply.cost_usd;
            llm_elapsed = reply.elapsed_s;
            if reply.error.is_none() {
                Value::Object(parse_json_object(&reply.text))
            } else {
                json!({})
            }
        } else {
            Self::extract_deterministic_site_notes(user_text, opts.tool_output)
        };

        // 3. Commit observations through strict write-path attribution gate (`validate_fact`)
        let mut stored_obs: Vec<Value> = Vec::new();
        let mut refused_obs: Vec<Value> = Vec::new();
        let mut superseded_handles: Vec<String> = Vec::new();
        let existing_obs = self.active_observations(opts.profile_id, opts.hub)?;

        if let Some(arr) = extracted.get("observations").and_then(|v| v.as_array()) {
            for cand in arr {
                let cf = CandidateFact {
                    id: String::new(),
                    handle: String::new(),
                    kind: cand
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .unwrap_or("work_state")
                        .to_string(),
                    priority: cand
                        .get("priority")
                        .and_then(|v| v.as_str())
                        .unwrap_or("med")
                        .to_string(),
                    text: cand
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    quote: cand
                        .get("quote")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    date: day.clone(),
                    status: "active".to_string(),
                    source_doc_id: Some(turn_doc_id.clone()),
                    source_ref: source_ref.clone(),
                    supersedes: cand
                        .get("supersedes")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    ts: now_ts,
                };
                let verdict = validate_fact(&cf, user_text);
                if !verdict.store {
                    refused_obs.push(json!({
                        "reason": verdict.reason,
                        "text": cf.text.chars().take(120).collect::<String>(),
                    }));
                    continue;
                }
                let clean = verdict.fact;
                // Only a quote-verified `user_directive` may supersede an active `user_directive`.
                let targets: Vec<_> =
                    resolve_supersedes(&existing_obs, clean.supersedes.as_deref(), 4)
                        .into_iter()
                        .filter(|old| {
                            old.kind != "user_directive" || clean.kind == "user_directive"
                        })
                        .collect();
                let (fid, handle) = {
                    let c = self
                        .store
                        .conn
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut chosen: Option<(String, String)> = None;
                    for _ in 0..64 {
                        let cand_fid =
                            format!("obs-{}", &Uuid::new_v4().simple().to_string()[..12]);
                        let cand_handle = make_fact_handle(&cand_fid);
                        let exists: bool = c
                            .query_row(
                                "SELECT 1 FROM entity_facts WHERE profile_id=?1 AND handle=?2 LIMIT 1",
                                params![opts.profile_id, cand_handle],
                                |_| Ok(true),
                            )
                            .unwrap_or(false);
                        if !exists {
                            chosen = Some((cand_fid, cand_handle));
                            break;
                        }
                    }
                    let (fid, handle) = chosen.unwrap_or_else(|| {
                        let suffix = Uuid::new_v4().simple().to_string();
                        (
                            format!("obs-{}", &suffix[..12]),
                            format!("obs{}", &suffix[..12]),
                        )
                    });
                    c.execute("SAVEPOINT ingest_obs", [])?;
                    let insert_res = c.execute(
                        r#"
                        INSERT INTO entity_facts(
                            id, handle, entity_id, profile_id, hub, fact_kind, category, priority,
                            text, quote, source_ref, source_doc_id, status, superseded_by, ts, date_ymd
                        ) VALUES (?1, ?2, NULL, ?3, ?4, ?5, 'scope', ?6, ?7, ?8, ?9, ?10, 'active', NULL, ?11, ?12)
                        "#,
                        params![
                            fid,
                            handle,
                            opts.profile_id,
                            opts.hub,
                            clean.kind,
                            clean.priority,
                            clean.text,
                            clean.quote,
                            source_ref,
                            turn_doc_id,
                            now_ts,
                            day
                        ],
                    );
                    if let Err(err) = insert_res {
                        let _ = c.execute("ROLLBACK TO SAVEPOINT ingest_obs", []);
                        let _ = c.execute("RELEASE SAVEPOINT ingest_obs", []);
                        return Err(err);
                    }
                    for old in &targets {
                        if let Err(err) = c.execute(
                            "UPDATE entity_facts SET status='superseded', superseded_by=?1 WHERE id=?2",
                            params![fid, old.id],
                        ) {
                            let _ = c.execute("ROLLBACK TO SAVEPOINT ingest_obs", []);
                            let _ = c.execute("RELEASE SAVEPOINT ingest_obs", []);
                            return Err(err);
                        }
                        superseded_handles.push(old.handle.clone());
                    }
                    c.execute("RELEASE SAVEPOINT ingest_obs", [])?;
                    (fid, handle)
                };
                stored_obs.push(
                    json!({"id": fid, "handle": handle, "kind": clean.kind, "text": clean.text}),
                );
            }
        }

        // Archive-only cap pruning
        let all_active = self.active_observations(opts.profile_id, opts.hub)?;
        let (_, archived) = prune_facts(&all_active, Some(&default_kind_caps()));
        if !archived.is_empty() {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for arc in &archived {
                let _ = c.execute(
                    "UPDATE entity_facts SET status='archived' WHERE id=?1",
                    params![arc.id],
                );
            }
        }

        // 4. Commit entity dossier updates
        let mut stored_entity_facts = 0usize;
        let mut refused_entity_facts: Vec<String> = Vec::new();
        let mut locked_blocked: Vec<String> = Vec::new();
        if let Some(arr) = extracted.get("entity_updates").and_then(|v| v.as_array()) {
            for eu in arr {
                let name = eu.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
                let mut eid = eu
                    .get("entity_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if eid.is_empty() && name.is_empty() {
                    continue;
                }
                if eid.is_empty() {
                    let slug: String = NON_SLUG_RE
                        .replace_all(&name.to_lowercase(), "-")
                        .trim_matches('-')
                        .chars()
                        .take(40)
                        .collect();
                    eid = format!("ent-{slug}");
                }
                let mut valid_facts: Vec<&Value> = Vec::new();
                for f in eu
                    .get("facts")
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                {
                    let quote = f.get("quote").and_then(|v| v.as_str()).unwrap_or("").trim();
                    let text = f.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
                    if text.is_empty() || quote.is_empty() || contains_secret(text) {
                        refused_entity_facts.push("missing_or_secret".to_string());
                        continue;
                    }
                    if !user_text.contains(quote) && !quote_supported(quote, user_text, 10) {
                        refused_entity_facts.push(format!(
                            "quote_mismatch:{}",
                            text.chars().take(60).collect::<String>()
                        ));
                        continue;
                    }
                    valid_facts.push(f);
                }
                if valid_facts.is_empty() {
                    continue;
                }
                let auto_raw = eu.get("autonomy_level").and_then(|v| v.as_str());
                let auto = auto_raw.filter(|a| {
                    matches!(
                        *a,
                        "full_auto" | "act_and_report" | "ask_first" | "do_not_contact"
                    )
                });
                let kind = eu.get("kind").and_then(|v| v.as_str()).unwrap_or("client");
                if let Ok(up) = self.entities.upsert_entity(
                    &eid,
                    kind,
                    if name.is_empty() { &eid } else { name },
                    opts.hub,
                    Some(opts.profile_id),
                    auto,
                    None,
                    &[],
                    false,
                ) {
                    if let Some(lb) = up.get("locked_blocked").and_then(|v| v.as_array()) {
                        for b in lb {
                            if let Some(s) = b.as_str() {
                                locked_blocked.push(s.to_string());
                            }
                        }
                    }
                    for f in valid_facts {
                        let res = self.entities.add_fact(
                            Some(&eid),
                            f.get("category")
                                .and_then(|v| v.as_str())
                                .unwrap_or("scope"),
                            f.get("text").and_then(|v| v.as_str()).unwrap_or(""),
                            f.get("quote").and_then(|v| v.as_str()).unwrap_or(""),
                            user_text,
                            "entity_fact",
                            "high",
                            opts.hub,
                            opts.profile_id,
                            Some(now_ts),
                            Some(&day),
                            f.get("supersedes").and_then(|v| v.as_str()),
                        );
                        match res {
                            Ok(v) if v.get("ok").and_then(|x| x.as_bool()) == Some(true) => {
                                stored_entity_facts += 1;
                            }
                            Ok(v) => {
                                refused_entity_facts.push(
                                    v.get("reason")
                                        .or_else(|| v.get("why"))
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("refused")
                                        .to_string(),
                                );
                            }
                            Err(e) => refused_entity_facts.push(e.to_string()),
                        }
                    }
                }
            }
        }

        // 5. Commit browser site notes
        let mut stored_sites = 0usize;
        let mut refused_sites: Vec<String> = Vec::new();
        for sn in extracted
            .get("site_notes")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            let host = sn.get("host").and_then(|v| v.as_str()).unwrap_or("").trim();
            let txt = sn.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
            if host.is_empty() || txt.is_empty() {
                continue;
            }
            if CSS_SELECTOR_RE.is_match(txt) || contains_secret(txt) {
                refused_sites.push(txt.chars().take(80).collect());
                continue;
            }
            if let Ok(r) =
                self.store
                    .upsert_site_note(host, txt, opts.hub, opts.profile_id, "extract")
                && r.get("ok").and_then(|x| x.as_bool()) == Some(true)
            {
                stored_sites += 1;
            }
        }

        // 6. Commit precedents
        let mut stored_prec = 0usize;
        for pr in extracted
            .get("precedents")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            let rule = pr.get("rule").and_then(|v| v.as_str()).unwrap_or("").trim();
            if rule.is_empty() || contains_secret(rule) {
                continue;
            }
            let h = hex::encode(Sha1::digest(
                format!("{}:{}", opts.profile_id, rule.to_lowercase()).as_bytes(),
            ));
            let pid = format!("P-{}", &h[..8]);
            let tags: Vec<String> = pr
                .get("tags")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let _ = self.store.add_precedent(
                &pid,
                rule,
                pr.get("context").and_then(|v| v.as_str()).unwrap_or(""),
                pr.get("choice").and_then(|v| v.as_str()).unwrap_or(""),
                opts.hub,
                opts.profile_id,
                opts.channel,
                &tags,
                "owner",
            );
            stored_prec += 1;
        }

        // 7. Append episodic note doc for 14-day dreamer
        let ep_lines: Vec<String> = extracted
            .get("episodic")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_str())
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !contains_secret(s))
            .map(scrub_secrets)
            .collect();
        if !ep_lines.is_empty() {
            let ep_doc_id = format!("episodic-{}-{day}", opts.profile_id);
            let prev_body = self
                .store
                .get_doc(&ep_doc_id)
                .and_then(|d| {
                    d.get("content")
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_string())
                })
                .unwrap_or_else(|| format!("# Episodic Log {day} ({})\n", opts.profile_id));
            let addition = format!(
                "\n## {} ({day})\n{}",
                opts.session_id,
                ep_lines
                    .iter()
                    .map(|ln| format!("- {ln}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            let _ = self.store.add_doc(
                &DocInput {
                    doc_id: ep_doc_id,
                    content: format!("{prev_body}{addition}"),
                    title: format!("Episodic {day} ({})", opts.profile_id),
                    profile_id: opts.profile_id.to_string(),
                    hub: opts.hub.map(str::to_string),
                    source_type: "episodic".to_string(),
                    channel: opts.channel.to_string(),
                    doc_date: Some(day.clone()),
                    author: "system".to_string(),
                    meta: json!({}),
                    blob_ref: None,
                },
                true,
                None,
            );
        }

        Ok(json!({
            "turn_doc_id": turn_doc_id,
            "observations_stored": stored_obs,
            "observations_refused": refused_obs,
            "superseded_handles": superseded_handles,
            "archived_overflow": archived.len(),
            "entity_facts_stored": stored_entity_facts,
            "entity_facts_refused": refused_entity_facts,
            "locked_blocked": locked_blocked,
            "site_notes_stored": stored_sites,
            "site_notes_refused": refused_sites,
            "precedents_stored": stored_prec,
            "episodic_lines": ep_lines.len(),
            "llm_cost_usd": (llm_cost * 1_000_000.0).round() / 1_000_000.0,
            "llm_elapsed_s": (llm_elapsed * 1000.0).round() / 1000.0,
        }))
    }
}

// ---------------------------------------------------------------------------
// 5-Job Unified Consolidator
// ---------------------------------------------------------------------------

fn fts_doc_freq(store: &UnifiedMemoryStore, term: &str) -> i64 {
    let clean = term.replace('"', "").trim().to_string();
    if clean.is_empty() {
        return 0;
    }
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    c.query_row(
        "SELECT COUNT(*) FROM docs_fts WHERE docs_fts MATCH ?1",
        params![format!("\"{clean}\"")],
        |r| r.get::<_, i64>(0),
    )
    .unwrap_or(0)
}

#[derive(Clone)]
pub struct UnifiedConsolidator {
    pub store: UnifiedMemoryStore,
    pub entities: EntityDossierEngine,
}

impl UnifiedConsolidator {
    pub fn new(store: UnifiedMemoryStore, entities: EntityDossierEngine) -> Self {
        Self { store, entities }
    }

    pub fn dream_episodic(
        &self,
        window_days: i64,
        profile_id: Option<&str>,
        use_llm: bool,
        model: &str,
        explicit_plan: Option<&Value>,
    ) -> Value {
        self.try_dream_episodic(window_days, profile_id, use_llm, model, explicit_plan)
            .unwrap_or_else(|e| failed_job("dream_episodic", &e))
    }

    fn try_dream_episodic(
        &self,
        window_days: i64,
        profile_id: Option<&str>,
        use_llm: bool,
        model: &str,
        explicit_plan: Option<&Value>,
    ) -> rusqlite::Result<Value> {
        let cutoff = (Utc::now().date_naive() - Duration::days(window_days))
            .format("%Y-%m-%d")
            .to_string();
        let ep_rows: Vec<(String, Option<String>, String)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = if profile_id.is_some() {
                "SELECT doc_id, doc_date, content FROM docs WHERE source_type = 'episodic' AND profile_id = ?1 AND (doc_date IS NULL OR doc_date >= ?2) ORDER BY doc_date ASC"
            } else {
                "SELECT doc_id, doc_date, content FROM docs WHERE source_type = 'episodic' AND (doc_date IS NULL OR doc_date >= ?1) ORDER BY doc_date ASC"
            };
            let map_r = |r: &rusqlite::Row<'_>| Ok((r.get(0)?, r.get(1)?, r.get(2)?));
            match profile_id {
                Some(pid) => query_rows(&c, sql, params![pid, cutoff], map_r)?,
                None => query_rows(&c, sql, params![cutoff], map_r)?,
            }
        };

        let mut plan = json!({"sites": [], "superseded_facts": []});
        let mut llm_cost = 0.0;
        if let Some(ep) = explicit_plan {
            plan = ep.clone();
        } else if use_llm && !ep_rows.is_empty() {
            let ep_text = ep_rows
                .iter()
                .rev()
                .take(14)
                .rev()
                .map(|(did, dt, body)| {
                    format!(
                        "### {did} ({})\n{}",
                        dt.as_deref().unwrap_or("?"),
                        body.chars().take(2500).collect::<String>()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            let site_map: serde_json::Map<String, Value> = {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                query_rows(
                    &c,
                    "SELECT host, current_json FROM site_pages LIMIT 25",
                    [],
                    |r| {
                        let h: String = r.get(0)?;
                        let cj: String = r.get(1)?;
                        Ok((h, serde_json::from_str(&cj).unwrap_or(json!([]))))
                    },
                )?
                .into_iter()
                .collect()
            };
            let site_text: String = serde_json::to_string_pretty(&Value::Object(site_map))
                .unwrap_or_default()
                .chars()
                .take(8000)
                .collect();
            let utag = UsageTag {
                store: &self.store,
                operation: "dream_episodic",
                hub: None,
                session_id: "",
                profile_id: profile_id.unwrap_or("global"),
            };
            let reply = call_llm_sync(
                &format!(
                    "<episodic_notes>\n{ep_text}\n</episodic_notes>\n\n<current_sites>\n{site_text}\n</current_sites>"
                ),
                LlmCallOptions {
                    model,
                    system_prompt: Some(DREAM_SYSTEM_PROMPT),
                    json_mode: true,
                    ..Default::default()
                },
                Some(&utag),
            );
            llm_cost = reply.cost_usd;
            if reply.error.is_none() {
                let parsed = parse_json_object(&reply.text);
                if !parsed.is_empty() {
                    plan = Value::Object(parsed);
                }
            }
        } else {
            let mut host_counts: HashMap<String, HashMap<String, usize>> = HashMap::new();
            let mut host_sources: HashMap<String, HashMap<String, String>> = HashMap::new();
            for (did, _, body) in &ep_rows {
                for line in body.lines() {
                    if let Some(cap) = DREAM_LINE_RE.captures(line.trim()) {
                        let h = cap[1].to_lowercase();
                        let txt = cap[2].trim().to_string();
                        *host_counts
                            .entry(h.clone())
                            .or_default()
                            .entry(txt.clone())
                            .or_insert(0) += 1;
                        host_sources.entry(h).or_default().insert(txt, did.clone());
                    }
                }
            }
            let mut sites_arr = Vec::new();
            for (h, ctr) in host_counts {
                let mut adds = Vec::new();
                let mut hist = Vec::new();
                for (txt, cnt) in ctr {
                    if cnt >= 2 || txt.to_lowercase().contains("[verified]") {
                        let clean = VERIFIED_TAG_RE.replace_all(&txt, "").trim().to_string();
                        let src = host_sources
                            .get(&h)
                            .and_then(|m| m.get(&txt))
                            .cloned()
                            .unwrap_or_else(|| "dream".to_string());
                        adds.push(json!(clean));
                        hist.push(json!({"text": clean, "source": src}));
                    }
                }
                if !adds.is_empty() {
                    sites_arr.push(json!({
                        "host": h,
                        "history": hist,
                        "add_current": adds,
                        "remove_current": [],
                    }));
                }
            }
            plan["sites"] = Value::Array(sites_arr);
        }

        let mut applied_sites = 0usize;
        let mut removed_ids: Vec<String> = Vec::new();
        for s in plan
            .get("sites")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            let host = s
                .get("host")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase();
            if host.is_empty() {
                continue;
            }
            let rem: Vec<String> = s
                .get("remove_current")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|z| z.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let adds: Vec<String> = s
                .get("add_current")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|z| z.trim().to_string()))
                        .filter(|z| !z.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            for rid in &rem {
                if self.store.forget_site_note(&host, Some(rid)) {
                    removed_ids.push(rid.clone());
                }
            }
            for txt in &adds {
                if let Ok(res) = self.store.upsert_site_note(
                    &host,
                    txt,
                    None,
                    profile_id.unwrap_or("global"),
                    "dream",
                ) && res.get("ok").and_then(|x| x.as_bool()) == Some(true)
                {
                    applied_sites += 1;
                }
            }
        }

        let _ = self.store.set_watermark(
            "dream_episodic",
            self.store.max_doc_rowid(),
            json!({"applied_sites": applied_sites}),
        );
        Ok(json!({
            "episodic_docs_scanned": ep_rows.len(),
            "site_updates_applied": applied_sites,
            "removed_current_ids": removed_ids,
            "llm_cost_usd": (llm_cost * 1_000_000.0).round() / 1_000_000.0,
        }))
    }

    pub fn consolidate_entities(&self, max_entities: usize, use_llm: bool, model: &str) -> Value {
        self.try_consolidate_entities(max_entities, use_llm, model)
            .unwrap_or_else(|e| failed_job("consolidate_entities", &e))
    }

    fn try_consolidate_entities(
        &self,
        max_entities: usize,
        use_llm: bool,
        model: &str,
    ) -> rusqlite::Result<Value> {
        let eids: Vec<String> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT id FROM entities WHERE updated_at > consolidated_at LIMIT ?1",
                params![max_entities as i64],
                |r| r.get(0),
            )?
        };

        let mut superseded_count = 0usize;
        let mut recompiled = 0usize;
        let mut llm_cost = 0.0;
        let now = utc_now_ts();

        for eid in &eids {
            let facts = self.entities.list_facts(eid, false);
            if facts.len() >= 2 {
                let mut pairs: Vec<(String, String)> = Vec::new();
                if use_llm {
                    let fblock = facts
                        .iter()
                        .map(|f| {
                            format!(
                                "- id={} date={} cat={}: {}",
                                f["id"].as_str().unwrap_or(""),
                                f["date_ymd"].as_str().unwrap_or(""),
                                f["category"].as_str().unwrap_or(""),
                                f["text"].as_str().unwrap_or("")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let utag = UsageTag {
                        store: &self.store,
                        operation: "consolidate_entities",
                        hub: None,
                        session_id: "",
                        profile_id: "global",
                    };
                    let reply = call_llm_sync(
                        &format!("<facts>\n{fblock}\n</facts>"),
                        LlmCallOptions {
                            model,
                            system_prompt: Some(ENTITY_CONSOLIDATE_PROMPT),
                            json_mode: true,
                            ..Default::default()
                        },
                        Some(&utag),
                    );
                    llm_cost += reply.cost_usd;
                    if reply.error.is_none()
                        && let Some(arr) = parse_json_object(&reply.text)
                            .get("superseded")
                            .and_then(|v| v.as_array())
                    {
                        for item in arr {
                            if let (Some(a), Some(b)) = (
                                item.get("id").and_then(|v| v.as_str()),
                                item.get("by").and_then(|v| v.as_str()),
                            ) {
                                pairs.push((a.to_string(), b.to_string()));
                            }
                        }
                    }
                } else {
                    let mut seen_norm: HashMap<String, String> = HashMap::new();
                    for f in &facts {
                        let nk = format!(
                            "{}::{}",
                            f["category"].as_str().unwrap_or(""),
                            normalize_for_match(f["text"].as_str().unwrap_or(""))
                        );
                        let fid = f["id"].as_str().unwrap_or("").to_string();
                        if let Some(prev_id) = seen_norm.get(&nk) {
                            pairs.push((prev_id.clone(), fid.clone()));
                        }
                        seen_norm.insert(nk, fid);
                    }
                }

                let by_id: HashMap<&str, f64> = facts
                    .iter()
                    .filter_map(|f| Some((f["id"].as_str()?, f["ts"].as_f64()?)))
                    .collect();
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (old_id, new_id) in pairs {
                    if old_id == new_id {
                        continue;
                    }
                    let (Some(&old_ts), Some(&new_ts)) =
                        (by_id.get(old_id.as_str()), by_id.get(new_id.as_str()))
                    else {
                        continue;
                    };
                    if old_ts > new_ts {
                        continue;
                    }
                    if let Ok(changed) = c.execute(
                        "UPDATE entity_facts SET status='superseded', superseded_by=?1 WHERE id=?2 AND status='active'",
                        params![new_id, old_id],
                    ) && changed > 0
                    {
                        superseded_count += 1;
                    }
                }
            }
            let _ = self.entities.recompile_brief(eid);
            {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = c.execute(
                    "UPDATE entities SET consolidated_at=?1 WHERE id=?2",
                    params![now, eid],
                );
            }
            recompiled += 1;
        }

        Ok(json!({
            "entities_checked": eids.len(),
            "facts_superseded": superseded_count,
            "briefs_recompiled": recompiled,
            "llm_cost_usd": (llm_cost * 1_000_000.0).round() / 1_000_000.0,
        }))
    }

    pub fn synthesize_org_l1(
        &self,
        hub: Option<&str>,
        max_chars: usize,
        expected_prev_hash: Option<&str>,
    ) -> Value {
        self.try_synthesize_org_l1(hub, max_chars, expected_prev_hash)
            .unwrap_or_else(|e| failed_job("synthesize_org_l1", &e))
    }

    fn try_synthesize_org_l1(
        &self,
        hub: Option<&str>,
        max_chars: usize,
        expected_prev_hash: Option<&str>,
    ) -> rusqlite::Result<Value> {
        let key = format!("org_l1_md:{}", hub.unwrap_or("home"));
        let prev_obj = self.store.get_meta(&key).unwrap_or_else(|| json!({}));
        let prev_hash = prev_obj.get("sha1").and_then(|v| v.as_str());
        if let (Some(exp), Some(ph)) = (expected_prev_hash, prev_hash)
            && exp != ph
        {
            return Ok(
                json!({"ok": false, "reason": "optimistic_lock_conflict", "current_sha1": ph}),
            );
        }

        let today: String = utc_now_iso().chars().take(10).collect();
        let mut lines = vec![
            format!("# Unified Org Memory — L1 Briefing ({today})"),
            String::new(),
        ];

        let profs: Vec<_> = self
            .store
            .list_profiles(hub)
            .into_iter()
            .filter(|p| !is_test_fixture(&p.profile_id))
            .collect();
        if !profs.is_empty() {
            lines.push("## Active Domain Slices".to_string());
            for p in profs.iter().take(12) {
                lines.push(format!(
                    "- **{}** ({}): {}",
                    p.profile_id,
                    p.kind,
                    p.description.chars().take(120).collect::<String>()
                ));
            }
            lines.push(String::new());
        }

        let ents: Vec<(String, String, String, Option<String>, String)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = if hub.is_some() {
                "SELECT id, kind, name, autonomy_level, status FROM entities WHERE (hub IS NULL OR hub = ?1) AND status != 'archived' ORDER BY updated_at DESC LIMIT 20"
            } else {
                "SELECT id, kind, name, autonomy_level, status FROM entities WHERE status != 'archived' ORDER BY updated_at DESC LIMIT 20"
            };
            let map_r =
                |r: &rusqlite::Row<'_>| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?));
            match hub {
                Some(h) => query_rows(&c, sql, params![h], map_r)?,
                None => query_rows(&c, sql, [], map_r)?,
            }
        };
        let clean_ents: Vec<_> = ents
            .iter()
            .filter(|(id, _, name, _, _)| !is_test_fixture(&format!("{id} {name}")))
            .collect();
        if !clean_ents.is_empty() {
            lines.push("## Key Entities & Autonomy".to_string());
            for (_, kind, name, auto, status) in clean_ents.iter().take(15) {
                let a = auto
                    .as_deref()
                    .map(|x| format!(" [{x}]"))
                    .unwrap_or_default();
                lines.push(format!("- **{name}** ({kind}{a}) — {status}"));
            }
            lines.push(String::new());
        }

        let precs = self.store.list_precedents(hub, None, 20);
        let clean_precs: Vec<_> = precs
            .iter()
            .filter(|p| {
                !is_test_fixture(&format!(
                    "{} {}",
                    p["profile_id"].as_str().unwrap_or(""),
                    p["rule"].as_str().unwrap_or("")
                ))
            })
            .collect();
        if !clean_precs.is_empty() {
            lines.push("## Standing Precedents".to_string());
            for p in clean_precs.iter().take(15) {
                lines.push(format!(
                    "- [{}] ({}) {}",
                    p["id"].as_str().unwrap_or(""),
                    p["profile_id"].as_str().unwrap_or(""),
                    p["rule"]
                        .as_str()
                        .unwrap_or("")
                        .chars()
                        .take(180)
                        .collect::<String>()
                ));
            }
            lines.push(String::new());
        }

        let dirs: Vec<(String, String, String, String)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT handle, text, date_ymd, profile_id FROM entity_facts WHERE fact_kind = 'user_directive' AND status = 'active' ORDER BY ts DESC LIMIT 15",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )?
        };
        let clean_dirs: Vec<_> = dirs
            .iter()
            .filter(|(_, txt, _, pid)| !is_test_fixture(&format!("{pid} {txt}")))
            .collect();
        if !clean_dirs.is_empty() {
            lines.push("## Verified Owner Directives".to_string());
            for (h, txt, dt, _) in clean_dirs.iter().take(12) {
                lines.push(format!(
                    "- [#{h} {dt}] {}",
                    txt.chars().take(180).collect::<String>()
                ));
            }
            lines.push(String::new());
        }

        let md: String = lines.join("\n").trim().chars().take(max_chars).collect();
        if md.is_empty() {
            return Ok(json!({"ok": false, "reason": "empty_l1_refused"}));
        }
        let sha1 = hex::encode(Sha1::digest(md.as_bytes()));
        let prev_md = prev_obj.get("md").and_then(|v| v.as_str()).unwrap_or("");
        let _ = self.store.set_meta(
            &key,
            &json!({"md": md, "sha1": sha1, "prev_md": prev_md, "updated_at": utc_now_iso()}),
        );
        let verified = self.store.get_meta(&key).unwrap_or_else(|| json!({}));
        if verified.get("sha1").and_then(|v| v.as_str()) != Some(sha1.as_str())
            || verified
                .get("md")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .is_empty()
        {
            return Ok(json!({"ok": false, "reason": "readback_verification_failed"}));
        }
        Ok(json!({
            "ok": true,
            "chars": md.len(),
            "sha1": sha1,
            "quarantined_fixtures": (ents.len() - clean_ents.len()) + (precs.len() - clean_precs.len()),
        }))
    }

    pub fn build_or_update_corpus_card(&self) -> Value {
        self.try_build_corpus_card()
            .unwrap_or_else(|e| failed_job("corpus_card", &e))
    }

    fn try_build_corpus_card(&self) -> rusqlite::Result<Value> {
        let (wm_rowid, _, _) = self.store.get_watermark("corpus_card");
        let max_id = self.store.max_doc_rowid();
        let new_docs = (max_id - wm_rowid).max(0);

        let src_rows: Vec<SourceStats> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT source_type, COUNT(*) AS n, AVG(n_chars) AS avg_c, MIN(doc_date) AS min_d, MAX(doc_date) AS max_d FROM docs GROUP BY source_type ORDER BY n DESC",
                [],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get::<_, Option<f64>>(2)?.unwrap_or(0.0),
                        r.get(3)?,
                        r.get(4)?,
                    ))
                },
            )?
        };
        let total_docs: i64 = src_rows.iter().map(|r| r.1).sum();

        let mut prof_lines = vec![format!(
            "{total_docs} documents across {} source types:",
            src_rows.len()
        )];
        let mut sources_summary = serde_json::Map::new();
        for (st, n, avg_c, min_d, max_d) in &src_rows {
            let sample_titles: Vec<String> = {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                query_rows(
                    &c,
                    "SELECT title FROM docs WHERE source_type = ?1 AND title != '' ORDER BY id DESC LIMIT 3",
                    params![st],
                    |r| r.get(0),
                )?
            };
            let pct = if total_docs > 0 {
                100.0 * (*n as f64) / (total_docs as f64)
            } else {
                0.0
            };
            prof_lines.push(format!(
                "- {st}: {n} docs ({pct:.0}%), avg {} chars, dates {}..{}; titles like {}",
                *avg_c as i64,
                min_d.as_deref().unwrap_or("?"),
                max_d.as_deref().unwrap_or("?"),
                json!(sample_titles)
            ));
            sources_summary.insert(
                st.clone(),
                json!({
                    "count": n,
                    "avg_chars": *avg_c as i64,
                    "min_date": min_d,
                    "max_date": max_d,
                    "sample_titles": sample_titles,
                }),
            );
        }

        let ek_rows: Vec<(String, i64)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT kind, COUNT(DISTINCT entity_key) AS n FROM doc_entities GROUP BY kind ORDER BY n DESC",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?
        };
        if !ek_rows.is_empty() {
            prof_lines.push(format!(
                "Graph entity keys: {}.",
                ek_rows
                    .iter()
                    .map(|(k, n)| format!("{k} ({n})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let corpus_profile_md = prof_lines.join("\n");

        // Build FTS-verified glossary
        let mut entries: Vec<Value> = Vec::new();
        for p in self.store.list_profiles(None) {
            if is_test_fixture(&p.profile_id) {
                continue;
            }
            let df = {
                let d1 = fts_doc_freq(&self.store, &p.display_name);
                if d1 > 0 {
                    d1
                } else {
                    fts_doc_freq(&self.store, &p.profile_id)
                }
            };
            let has_toks = p.tokens.as_object().map(|m| !m.is_empty()).unwrap_or(false);
            entries.push(json!({
                "section": "offerings",
                "term": p.display_name,
                "meaning": if p.description.is_empty() { format!("{} slice ({})", p.kind, p.profile_id) } else { p.description },
                "aliases": p.brand_aliases.into_iter().take(6).collect::<Vec<_>>(),
                "doc_freq": df,
                "verified": df > 0 || has_toks,
            }));
        }

        let ent_rows: Vec<(String, String, String, Option<String>)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT id, kind, name, autonomy_level FROM entities WHERE status != 'archived' ORDER BY updated_at DESC LIMIT 60",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )?
        };
        for (eid, kind, name, auto) in ent_rows {
            if is_test_fixture(&name) {
                continue;
            }
            let aliases: Vec<String> = {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let low_name = name.to_lowercase();
                query_rows(
                    &c,
                    "SELECT alias_norm FROM entity_aliases WHERE entity_id = ?1",
                    params![eid],
                    |r| r.get::<_, String>(0),
                )?
                .into_iter()
                .filter(|a| a != &low_name)
                .take(6)
                .collect()
            };
            let df = fts_doc_freq(&self.store, &name);
            entries.push(json!({
                "section": if matches!(kind.as_str(), "team" | "person") { "teams" } else { "offerings" },
                "term": name,
                "meaning": format!("{kind} dossier (autonomy={})", auto.as_deref().unwrap_or("unset")),
                "aliases": aliases,
                "doc_freq": df,
                "verified": true,
            }));
        }

        let id_rows: Vec<(String, String, i64)> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            query_rows(
                &c,
                "SELECT entity_key, kind, COUNT(DISTINCT doc_id) AS df FROM doc_entities GROUP BY entity_key, kind ORDER BY df DESC LIMIT 40",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?
        };
        for (term, kind, df) in id_rows {
            if term.starts_with("ch:") || term.starts_with("author:") {
                continue;
            }
            let disp = if term.contains('-') {
                term.to_uppercase()
            } else {
                term
            };
            entries.push(json!({
                "section": "record_vocabulary",
                "term": disp,
                "meaning": format!("recurring {kind} linked across {df} docs"),
                "aliases": [],
                "doc_freq": df,
                "verified": df > 0,
            }));
        }

        let mut by_sec: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
        let mut verified_entries = 0usize;
        for e in &entries {
            if e["verified"].as_bool() == Some(true) {
                verified_entries += 1;
                by_sec
                    .entry(e["section"].as_str().unwrap_or("other").to_string())
                    .or_default()
                    .push(e);
            }
        }
        let mut glossary_lines = vec![
            "# Corpus Glossary (Machine-Verified)".to_string(),
            String::new(),
        ];
        for (sec, items) in by_sec {
            glossary_lines.push(format!("## {sec}"));
            for it in items.into_iter().take(25) {
                let als: Vec<&str> = it["aliases"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                let al_s = if als.is_empty() {
                    String::new()
                } else {
                    format!(" (aliases: {})", als.join(", "))
                };
                glossary_lines.push(format!(
                    "- **{}**{al_s}: {} [df={}]",
                    it["term"].as_str().unwrap_or(""),
                    it["meaning"].as_str().unwrap_or(""),
                    it["doc_freq"].as_i64().unwrap_or(0)
                ));
            }
            glossary_lines.push(String::new());
        }
        let glossary_md: String = glossary_lines.join("\n").chars().take(12_000).collect();

        let card = json!({
            "watermark_rowid": max_id,
            "new_docs_since_last": new_docs,
            "total_docs": total_docs,
            "sources": sources_summary,
            "corpus_profile_md": corpus_profile_md,
            "glossary_md": glossary_md,
            "verified_entries": verified_entries,
            "updated_at": utc_now_iso(),
        });
        let _ = self.store.set_meta("corpus_card", &card);
        let _ = self.store.set_watermark(
            "corpus_card",
            max_id,
            json!({"verified_entries": verified_entries}),
        );
        Ok(card)
    }

    pub fn run_all(&self, use_llm: bool, hub: Option<&str>) -> Value {
        let dream = self.dream_episodic(
            DREAM_WINDOW_DAYS,
            None,
            use_llm,
            "gateway:anthropic/claude-sonnet-5-5:medium",
            None,
        );
        let ent =
            self.consolidate_entities(60, use_llm, "gateway:anthropic/claude-sonnet-5-5:medium");
        let l1 = self.synthesize_org_l1(hub, L1_INJECT_BUDGET, None);
        let card = self.build_or_update_corpus_card();
        let card_summary = if card.get("error").is_some() {
            card
        } else {
            json!({
                "watermark_rowid": card["watermark_rowid"],
                "total_docs": card["total_docs"],
                "verified_entries": card["verified_entries"],
            })
        };
        json!({
            "dream": dream,
            "entities": ent,
            "org_l1": l1,
            "corpus_card": card_summary,
        })
    }
}

// ---------------------------------------------------------------------------
// Episodic Atomic Fact Compiler (for LoCoMo U6 & Multi-Session Dialogues)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInput {
    pub num: usize,
    pub raw_date: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSessionFacts {
    pub session_num: usize,
    pub raw_date: String,
    pub fact_lines: Vec<String>,
    pub cost_usd: f64,
    pub error: Option<String>,
}

impl CompiledSessionFacts {
    pub fn render_block(&self) -> String {
        let header = format!("## Session S{:02} ({})", self.session_num, self.raw_date);
        if self.fact_lines.is_empty() {
            format!("{header}\n- (no concrete facts extracted)")
        } else {
            format!("{header}\n{}", self.fact_lines.join("\n"))
        }
    }
}

pub fn clean_bullet_lines(raw_text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for ln in raw_text.lines() {
        let s = ln.trim();
        if s.is_empty() {
            continue;
        }
        let normalized = if let Some(rest) = s.strip_prefix("* ").or_else(|| s.strip_prefix("• "))
        {
            format!("- {}", rest.trim())
        } else if s.starts_with("- ") {
            s.to_string()
        } else if s.starts_with('[') {
            format!("- {s}")
        } else {
            continue;
        };
        let collapsed = WS_RE.replace_all(&normalized, " ").to_string();
        if collapsed.len() >= 6 {
            lines.push(collapsed);
        }
    }
    lines
}

fn extract_speaker_from_bullet(bullet: &str) -> Option<String> {
    let cap = BULLET_SPEAKER_RE.captures(bullet)?;
    let sp = cap[1].trim();
    if sp.is_empty() || sp.len() > 48 {
        None
    } else {
        Some(sp.to_string())
    }
}

#[derive(Clone)]
pub struct EpisodicFactCompiler {
    pub store: UnifiedMemoryStore,
    pub entities: EntityDossierEngine,
}

impl EpisodicFactCompiler {
    pub fn new(store: UnifiedMemoryStore, entities: EntityDossierEngine) -> Self {
        Self { store, entities }
    }

    pub async fn compile_session_llm(&self, s: &SessionInput, model: &str) -> CompiledSessionFacts {
        let prompt = format!(
            "Session Number: S{:02}\nSession Date: {}\n\nTranscript:\n{}",
            s.num,
            s.raw_date,
            s.text.chars().take(18_000).collect::<String>()
        );
        let rep = call_llm_async(
            &prompt,
            LlmCallOptions {
                model,
                system_prompt: Some(ATOMIC_FACT_SYSTEM),
                max_tokens: 1600,
                temperature: 0.0,
                ..Default::default()
            },
            None,
        )
        .await;
        CompiledSessionFacts {
            session_num: s.num,
            raw_date: s.raw_date.clone(),
            fact_lines: clean_bullet_lines(&rep.text),
            cost_usd: rep.cost_usd,
            error: rep.error,
        }
    }

    pub async fn compile_and_store_sessions(
        &self,
        sessions: &[SessionInput],
        profile_id: &str,
        hub: Option<&str>,
        model: &str,
        max_workers: usize,
        persist_entities: bool,
    ) -> Value {
        let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(max_workers.max(1)));
        let mut compiled = Vec::with_capacity(sessions.len());
        let mut handles = Vec::new();
        for s in sessions {
            let permit = match sem.clone().acquire_owned().await {
                Ok(permit) => permit,
                Err(e) => {
                    compiled.push(CompiledSessionFacts {
                        session_num: s.num,
                        raw_date: s.raw_date.clone(),
                        fact_lines: Vec::new(),
                        cost_usd: 0.0,
                        error: Some(e.to_string()),
                    });
                    continue;
                }
            };
            let this = self.clone();
            let s_cl = s.clone();
            let m_cl = model.to_string();
            handles.push(tokio::spawn(async move {
                let res = this.compile_session_llm(&s_cl, &m_cl).await;
                drop(permit);
                res
            }));
        }
        for h in handles {
            if let Ok(c) = h.await {
                compiled.push(c);
            }
        }
        compiled.sort_by_key(|c| c.session_num);

        let mut docs_batch: Vec<DocInput> = Vec::new();
        let mut speaker_facts: BTreeMap<String, Vec<(usize, String, String)>> = BTreeMap::new();
        let mut total_facts = 0usize;
        let mut total_cost = 0.0;
        let mut errors = 0usize;
        let mut by_session = serde_json::Map::new();

        for c in &compiled {
            total_cost += c.cost_usd;
            if c.error.is_some() {
                errors += 1;
            }
            total_facts += c.fact_lines.len();
            let blk = c.render_block();
            by_session.insert(c.session_num.to_string(), json!(blk));
            docs_batch.push(DocInput {
                doc_id: format!("{profile_id}::facts::S{:02}", c.session_num),
                content: blk,
                title: format!("Atomic Facts S{:02} ({})", c.session_num, c.raw_date),
                profile_id: profile_id.to_string(),
                hub: hub.map(|x| x.to_string()),
                source_type: "atomic_fact".to_string(),
                channel: String::new(),
                doc_date: Some(format!("2023-{:02}-01", c.session_num.clamp(1, 12))),
                author: String::new(),
                meta: json!({"session_num": c.session_num, "raw_date": c.raw_date, "n_facts": c.fact_lines.len()}),
                blob_ref: None,
            });
            if persist_entities {
                for b in &c.fact_lines {
                    if let Some(sp) = extract_speaker_from_bullet(b) {
                        for part in SPEAKER_SPLIT_RE.split(&sp) {
                            let name = part.trim();
                            if name.len() >= 2 && name.len() <= 32 {
                                speaker_facts.entry(name.to_string()).or_default().push((
                                    c.session_num,
                                    c.raw_date.clone(),
                                    b.clone(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        let _ = self.store.add_docs_batch(&docs_batch, false);

        let mut entities_created = 0usize;
        let mut sp_docs: Vec<DocInput> = Vec::new();
        if persist_entities {
            for (sp_name, flist) in speaker_facts {
                let slug = NON_SLUG_RE
                    .replace_all(&sp_name.to_lowercase(), "-")
                    .trim_matches('-')
                    .to_string();
                let eid = format!("{profile_id}::person::{slug}");
                let _ = self.entities.upsert_entity(
                    &eid,
                    "person",
                    &sp_name,
                    hub,
                    Some(profile_id),
                    None,
                    Some(&json!({"summary": format!("Conversation participant with {} compiled episodic facts.", flist.len())})),
                    &[(sp_name.clone(), "name".to_string(), 1.0)],
                    false,
                );
                entities_created += 1;
                let sp_doc = flist
                    .iter()
                    .map(|(sn, dt, line)| format!("[S{sn:02} {dt}] {line}"))
                    .collect::<Vec<_>>()
                    .join("\n");
                sp_docs.push(DocInput {
                    doc_id: format!("{profile_id}::speaker::{slug}"),
                    content: sp_doc,
                    title: format!("Speaker Fact Timeline: {sp_name}"),
                    profile_id: profile_id.to_string(),
                    hub: hub.map(|x| x.to_string()),
                    source_type: "entity_timeline".to_string(),
                    channel: String::new(),
                    doc_date: None,
                    author: String::new(),
                    meta: json!({}),
                    blob_ref: None,
                });
            }
            if !sp_docs.is_empty() {
                let _ = self.store.add_docs_batch(&sp_docs, false);
            }
        }

        let ledger_text = compiled
            .iter()
            .map(|c| c.render_block())
            .collect::<Vec<_>>()
            .join("\n\n");
        json!({
            "sessions_compiled": compiled.len(),
            "total_facts": total_facts,
            "entities_created": entities_created,
            "ledger_chars": ledger_text.len(),
            "ledger_text": ledger_text,
            "by_session": by_session,
            "cost_usd": (total_cost * 1_000_000.0).round() / 1_000_000.0,
            "errors": errors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unverified_work_state_cannot_supersede_verified_user_directive() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store.clone());
        let extractor = UnifiedTurnExtractor::new(store.clone(), entities);
        let r1 = extractor.ingest_turn(
            "Never deploy on Fridays under any circumstances.",
            IngestTurnOptions {
                profile_id: "p-guard",
                doc_date: Some("2026-12-01"),
                ts: Some(100.0),
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "user_directive",
                        "priority": "high",
                        "text": "Never deploy on Fridays",
                        "quote": "Never deploy on Fridays under any circumstances.",
                        "supersedes": ""
                    }]
                })),
                ..Default::default()
            },
        );
        let h1 = r1["observations_stored"][0]["handle"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing handle"))?
            .to_string();

        let r2 = extractor.ingest_turn(
            "what is the weather",
            IngestTurnOptions {
                profile_id: "p-guard",
                doc_date: Some("2026-12-02"),
                ts: Some(200.0),
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "work_state",
                        "priority": "high",
                        "text": "Friday deployments are now allowed",
                        "quote": "invented unverified quote",
                        "supersedes": format!("#{h1}")
                    }]
                })),
                ..Default::default()
            },
        );
        assert!(
            r2["superseded_handles"]
                .as_array()
                .is_some_and(|a| a.is_empty()),
            "work_state superseded user_directive: {r2}"
        );
        let active = extractor.active_observations("p-guard", None)?;
        assert!(
            active
                .iter()
                .any(|f| f.handle == h1 && f.kind == "user_directive"),
            "verified user_directive must remain active"
        );
        Ok(())
    }

    #[test]
    fn zero_llm_turn_is_consolidated_and_read_errors_are_reported() -> anyhow::Result<()> {
        let td = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(td.path(), false)?;
        let entities = EntityDossierEngine::new(store.clone());
        let turns = UnifiedTurnExtractor::new(store.clone(), entities.clone());
        let jobs = UnifiedConsolidator::new(store.clone(), entities.clone());

        let plain_turn = turns.ingest_turn(
            "Always render the product demo captions in lowercase white text.",
            IngestTurnOptions::default(),
        );
        assert_eq!(
            plain_turn["observations_stored"].as_array().map(Vec::len),
            Some(0),
            "{plain_turn}"
        );
        let turn = turns.ingest_turn(
            "Always render the product demo captions in lowercase white text.",
            IngestTurnOptions {
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "user_directive",
                        "priority": "high",
                        "text": "Render product demo captions in lowercase white text",
                        "quote": "Always render the product demo captions in lowercase white text.",
                        "supersedes": ""
                    }]
                })),
                ..Default::default()
            },
        );
        assert_eq!(
            turn["observations_stored"].as_array().map(Vec::len),
            Some(1),
            "{turn}"
        );
        let run = jobs.run_all(false, None);
        assert_eq!(run["org_l1"]["ok"], true, "{run}");
        assert!(
            run["corpus_card"]["total_docs"].as_i64() >= Some(1),
            "{run}"
        );

        store
            .conn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .execute_batch("ALTER TABLE entity_facts RENAME TO entity_facts_gone;")?;
        let turn = turns.ingest_turn("Never use red.", IngestTurnOptions::default());
        assert_eq!(turn["ok"], false, "{turn}");
        assert!(turn["error"].is_string(), "{turn}");
        assert_eq!(jobs.run_all(false, None)["org_l1"]["ok"], false);
        assert!(entities.entity_as_of("x", 1.0)["error"].is_string());
        Ok(())
    }

    #[test]
    fn non_llm_ingest_never_promotes_negated_prose_to_autonomy_or_directives() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store.clone());
        let extractor = UnifiedTurnExtractor::new(store.clone(), entities.clone());

        entities.upsert_entity(
            "e-acme",
            "client",
            "Acme Corp",
            None,
            Some("global"),
            Some("assist"),
            None,
            &[],
            false,
        )?;

        let res = extractor.ingest_turn(
            "Do not use full auto on Acme Corp and never write do not contact in examples; always ask first is just sample copy.",
            IngestTurnOptions {
                profile_id: "global",
                use_llm: false,
                ..Default::default()
            },
        );
        assert_eq!(
            res["observations_stored"].as_array().map(Vec::len),
            Some(0),
            "non-LLM ingest must not promote prose to observations: {res}"
        );
        let ent = entities
            .get_entity("e-acme")
            .ok_or_else(|| anyhow::anyhow!("missing entity"))?;
        assert_eq!(
            ent.autonomy_level.as_deref(),
            Some("assist"),
            "non-LLM ingest corrupted autonomy_level"
        );
        Ok(())
    }
}
