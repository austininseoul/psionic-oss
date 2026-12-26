//! UnifiedMemoryEngine Facade, Zero-Oracle Profile Router, 3-Speed Retrieval Ladder, and DeepResearchEngine.

use anyhow::Result;
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::{ToSql, params};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::compaction::{BriefOptions, PostCompactionBriefService, query_rows};
use crate::entities::{EntityContextTracker, EntityDossierEngine};
use crate::facts_gate::{CandidateFact, render_observation_block, scrub_secrets};
use crate::hooks::MediaRecall;
use crate::ingest::{
    EpisodicFactCompiler, IngestTurnOptions, UnifiedConsolidator, UnifiedTurnExtractor,
};
use crate::llm::{LlmCallOptions, UsageTag, call_llm_sync, parse_json_object};
use crate::modality::{ModalityRequest, ModalityRoute, ModalityRouter, TagModalityRouter};
use crate::search::{HybridSearchEngine, SearchOptions, sanitize_fts_terms};
use crate::store::{ProfileRecord, UnifiedMemoryStore};

pub const RECALL_CHAR_CAP: usize = 8_000;

static HEX6_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"#[0-9a-f]{6}"));
static WORD3_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[a-z0-9]{3,}"));
static TICKET_ID_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\bT-\d{1,6}\b"));

pub fn phrase_matches(query_l: &str, phrase: &str) -> bool {
    let p = phrase.trim().to_lowercase();
    if p.is_empty() {
        return false;
    }
    if p.contains(' ')
        || p.contains('-')
        || p.contains('.')
        || p.contains('@')
        || p.contains('#')
        || p.contains(':')
    {
        return query_l.contains(&p);
    }
    let bytes = query_l.as_bytes();
    let plen = p.len();
    for (idx, _) in query_l.match_indices(&p) {
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_';
        let right_idx = idx + plen;
        let right_ok = right_idx >= bytes.len()
            || (!bytes[right_idx].is_ascii_alphanumeric() && bytes[right_idx] != b'_');
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Minimum score to leave the global profile; one undeclared word is not enough.
const MIN_ROUTE_SCORE: f64 = 1.0;
const DECLARED_WORD_WEIGHT: f64 = 1.2;
const TEXT_WORD_WEIGHT: f64 = 0.6;

/// Lowercase ASCII word without a trailing plural `s`.
fn word_stem(word: &str) -> &str {
    match word.strip_suffix('s') {
        Some(w) if w.len() >= 3 && !w.ends_with('s') => w,
        _ => word,
    }
}

fn add_stems(text: &str, out: &mut HashSet<String>) {
    let low = text.to_lowercase();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.len() >= 3 {
            let w = word_stem(tok);
            if !out.contains(w) {
                out.insert(w.to_string());
            }
        }
    }
}

/// 1.0 when owned by one candidate profile, 0.0 when shared by all candidates.
fn rarity(owners: usize, candidates: usize) -> f64 {
    if candidates < 2 {
        return 1.0;
    }
    (candidates as f64 / owners as f64).ln() / (candidates as f64).ln()
}

/// Routing evidence extracted strictly from one profile record.
struct RouteTerms<'a> {
    names: Vec<&'a str>,
    keywords: Vec<&'a str>,
    branches: Vec<(&'a str, &'a str, Vec<&'a str>)>,
    tokens: String,
    declared_words: HashSet<String>,
    text_words: HashSet<String>,
}

impl<'a> RouteTerms<'a> {
    fn new(p: &'a ProfileRecord) -> Self {
        let mut names: Vec<&str> = Vec::new();
        for a in [&p.profile_id, &p.display_name]
            .into_iter()
            .chain(&p.brand_aliases)
        {
            if !names.contains(&a.as_str()) {
                names.push(a);
            }
        }
        let keywords: Vec<&str> = p.routing_keywords.iter().map(String::as_str).collect();
        let mut branches = Vec::new();
        for rule in p.router["routing_rules"].as_array().into_iter().flatten() {
            let axis = rule["axis"].as_str().unwrap_or("");
            for (name, policy) in rule["branches"].as_object().into_iter().flatten() {
                let kws: Vec<&str> = policy["match_keywords"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                branches.push((axis, name.as_str(), kws));
            }
        }
        let tokens = p.tokens.to_string().to_lowercase();
        let mut declared_words = HashSet::new();
        for t in names
            .iter()
            .chain(&keywords)
            .chain(branches.iter().flat_map(|b| &b.2))
        {
            add_stems(t, &mut declared_words);
        }
        let mut text_words = HashSet::new();
        add_stems(&tokens, &mut text_words);
        add_stems(&p.router.to_string(), &mut text_words);
        add_stems(&p.description, &mut text_words);
        add_stems(&p.taste_md, &mut text_words);
        for g in &p.guardrails {
            add_stems(g, &mut text_words);
        }
        Self {
            names,
            keywords,
            branches,
            tokens,
            declared_words,
            text_words,
        }
    }

    fn declares(&self, phrase: &str) -> bool {
        self.names
            .iter()
            .chain(&self.keywords)
            .chain(self.branches.iter().flat_map(|b| &b.2))
            .any(|t| t.trim().eq_ignore_ascii_case(phrase.trim()))
    }
}

fn compose_compatible(k1: &str, k2: &str) -> bool {
    let mut pair = [k1, k2];
    pair.sort();
    matches!(
        pair,
        ["video_content", "web_product"]
            | ["brand_editorial", "video_content"]
            | ["client", "video_content"]
    )
}

// ---------------------------------------------------------------------------
// DeepResearchEngine (Speed-2 Escalation)
// ---------------------------------------------------------------------------

const CLAUSE_DECOMPOSE_PROMPT: &str = r#"Decompose the question into 2-8 atomic verifiable qualifiers/clauses. Return ONLY JSON: {"clauses": ["clause 1", "clause 2", ...]}"#;
const SELECT_SCORE_PROMPT: &str = r#"Score each candidate document 0-3 against every clause (0=contradicts/absent, 1=weak, 2=fits, 3=exact explicit match). Return ONLY JSON: {"scores": [{"doc_id": "...", "clause_scores": [0, 3, ...]}]}"#;
const LOSSLESS_COMPARE_PROMPT: &str = r#"Compare two grounded answers to the same question.
Classify as:
- "compatible": both reach the same core conclusion/entity/value (even if one includes extra supported details)
- "conflict": they disagree on the core conclusion, entity, number, or whether information exists
Return ONLY JSON: {"verdict": "compatible|conflict", "missing_from_a": ["specific supported fact in B not already in A"]}"#;
const ADJUDICATE_PROMPT: &str = r#"Two research arms disagreed. Read the full source documents below and write the single accurate, complete answer directly from the documents.
If multiple records equally fit every qualifier as written, answer for each under its own heading without blending facts.
If the documents do not contain the answer, state plainly that the information is not present.
No document IDs in the answer text."#;
const GROUNDED_ANSWER_SYSTEM: &str = r#"You are a precision memory research analyst. Answer the question using ONLY the provided chronologically ordered memory evidence.
Rules:
1. Respect temporal order and supersessions strictly: if a user or record updates a fact, preference, budget, location, or status at a later date, the NEWER statement governs (mention the change briefly if asked).
2. Perform date arithmetic carefully using the exact dates printed on each session/document and the question date.
3. For counting or multi-session synthesis questions, list every matching item from the evidence before giving the final total.
4. If the evidence genuinely does NOT contain the answer to what is asked (for example, asking about an entity, preference, or event never mentioned — even if a related thing was mentioned), abstain plainly: say the information was not mentioned.
5. Lead with the exact concise answer, then include all relevant specific details (dates, exact numbers, names, quotes). Do not hedge."#;

#[derive(Clone)]
pub struct DeepResearchEngine {
    pub store: UnifiedMemoryStore,
    pub search: HybridSearchEngine,
}

impl DeepResearchEngine {
    pub fn new(store: UnifiedMemoryStore, search: HybridSearchEngine) -> Self {
        Self { store, search }
    }

    pub fn select_record(
        &self,
        question: &str,
        candidate_docs: &[Value],
        fast_model: &str,
        batch_size: usize,
    ) -> Vec<Value> {
        if candidate_docs.len() <= 1 {
            return candidate_docs.to_vec();
        }
        let c_rep = call_llm_sync(
            &format!("Question: {question}"),
            LlmCallOptions {
                model: fast_model,
                system_prompt: Some(CLAUSE_DECOMPOSE_PROMPT),
                json_mode: true,
                ..Default::default()
            },
            None,
        );
        let clauses: Vec<String> = parse_json_object(&c_rep.text)
            .get("clauses")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .take(8)
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| vec![question.to_string()]);

        let mut score_map: HashMap<String, Vec<i64>> = HashMap::new();
        for batch in candidate_docs.chunks(batch_size.max(1)) {
            let doc_txt = batch
                .iter()
                .map(|d| {
                    let body = d["content"]
                        .as_str()
                        .or_else(|| d["snippet"].as_str())
                        .unwrap_or("");
                    format!(
                        "=== doc_id={} ({}) {} ===\n{}",
                        d["doc_id"].as_str().unwrap_or(""),
                        d["doc_date"].as_str().unwrap_or("?"),
                        d["title"].as_str().unwrap_or(""),
                        body.chars().take(3500).collect::<String>()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            let cl_txt = clauses
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{}. {c}", i + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let prompt =
                format!("Question: {question}\nClauses:\n{cl_txt}\n\nCandidates:\n{doc_txt}");
            let rep = call_llm_sync(
                &prompt,
                LlmCallOptions {
                    model: fast_model,
                    system_prompt: Some(SELECT_SCORE_PROMPT),
                    json_mode: true,
                    ..Default::default()
                },
                None,
            );
            if let Some(arr) = parse_json_object(&rep.text)
                .get("scores")
                .and_then(|v| v.as_array())
            {
                for item in arr {
                    let did = item["doc_id"].as_str().unwrap_or("").to_string();
                    let sc: Vec<i64> = item["clause_scores"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                        .unwrap_or_default();
                    if !did.is_empty() && !sc.is_empty() {
                        score_map.insert(did, sc);
                    }
                }
            }
        }

        let mut ranked = candidate_docs.to_vec();
        ranked.sort_by(|a, b| {
            let key = |d: &Value| -> (usize, i64, i64) {
                let sc = score_map
                    .get(d["doc_id"].as_str().unwrap_or(""))
                    .cloned()
                    .unwrap_or_else(|| vec![0]);
                let met = sc.iter().filter(|&&x| x >= 2).count();
                let mn = sc.iter().copied().min().unwrap_or(0);
                let sm: i64 = sc.iter().sum();
                (met, mn, sm)
            };
            key(b).cmp(&key(a))
        });
        for d in &mut ranked {
            if let Some(obj) = d.as_object_mut() {
                let sc = score_map
                    .get(obj.get("doc_id").and_then(|v| v.as_str()).unwrap_or(""))
                    .cloned()
                    .unwrap_or_default();
                obj.insert("clause_scores".to_string(), json!(sc));
            }
        }
        ranked
    }

    pub fn lossless_delta_merge(
        &self,
        question: &str,
        answer_a: &str,
        answer_b: &str,
        evidence_docs: &[Value],
        model: &str,
    ) -> Value {
        let cmp_rep = call_llm_sync(
            &format!("Question: {question}\n\nAnswer A:\n{answer_a}\n\nAnswer B:\n{answer_b}"),
            LlmCallOptions {
                model,
                system_prompt: Some(LOSSLESS_COMPARE_PROMPT),
                json_mode: true,
                ..Default::default()
            },
            None,
        );
        let obj = parse_json_object(&cmp_rep.text);
        let verdict = obj
            .get("verdict")
            .and_then(|v| v.as_str())
            .unwrap_or("compatible");
        if verdict != "conflict" {
            let missing: Vec<String> = obj
                .get("missing_from_a")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let mut merged = if !missing.is_empty() {
                format!(
                    "{}\n\nAdditional verified details:\n{}",
                    answer_a.trim_end(),
                    missing
                        .iter()
                        .map(|m| format!("- {m}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                )
            } else {
                answer_a.to_string()
            };
            if merged.len() < answer_a.len() {
                merged = answer_a.to_string();
            }
            return json!({
                "mode": "lossless_union",
                "answer": merged,
                "appended_count": missing.len(),
                "cost_usd": cmp_rep.cost_usd,
            });
        }
        let ev_text = evidence_docs
            .iter()
            .take(12)
            .map(|d| {
                format!(
                    "=== {} ({}) {} ===\n{}",
                    d["doc_id"].as_str().unwrap_or(""),
                    d["doc_date"].as_str().unwrap_or("?"),
                    d["title"].as_str().unwrap_or(""),
                    d["content"]
                        .as_str()
                        .unwrap_or("")
                        .chars()
                        .take(14_000)
                        .collect::<String>()
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let adj_rep = call_llm_sync(
            &format!(
                "Question: {question}\n\nArm A:\n{answer_a}\n\nArm B:\n{answer_b}\n\nSource Documents:\n{ev_text}"
            ),
            LlmCallOptions {
                model,
                system_prompt: Some(ADJUDICATE_PROMPT),
                max_tokens: 2048,
                ..Default::default()
            },
            None,
        );
        json!({
            "mode": "adjudicated",
            "answer": if adj_rep.text.is_empty() { answer_a } else { &adj_rep.text },
            "appended_count": 0,
            "cost_usd": cmp_rep.cost_usd + adj_rep.cost_usd,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn answer_question(
        &self,
        question: &str,
        question_date: Option<&str>,
        hub: Option<&str>,
        profile_ids: Option<&[String]>,
        top_k: usize,
        answer_model: &str,
        query_expand_model: Option<&str>,
        include_federated_argus: bool,
        max_context_chars: usize,
    ) -> Value {
        let t0 = Instant::now();
        let mut extra_qs: Vec<String> = Vec::new();
        let mut expand_cost = 0.0;
        let utag = UsageTag {
            store: &self.store,
            operation: "speed2_deep_research",
            hub,
            session_id: "",
            profile_id: profile_ids
                .and_then(|p| p.first())
                .map(|s| s.as_str())
                .unwrap_or("global"),
        };

        if let Some(em) = query_expand_model
            && !em.is_empty()
        {
            let q_rep = call_llm_sync(
                &format!(
                    "Generate 2 concise alternative search queries (synonyms, entity names, dates, paraphrases) for:\n{question}\nReturn ONLY JSON: {{\"queries\": [\"...\", \"...\"]}}"
                ),
                LlmCallOptions {
                    model: em,
                    json_mode: true,
                    max_tokens: 1024,
                    ..Default::default()
                },
                Some(&utag),
            );
            expand_cost = q_rep.cost_usd;
            if let Some(arr) = parse_json_object(&q_rep.text)
                .get("queries")
                .and_then(|v| v.as_array())
            {
                extra_qs = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .take(2)
                    .collect();
            }
        }

        let sr = self.search.search(
            question,
            SearchOptions {
                extra_queries: &extra_qs,
                hub,
                profile_ids,
                top_k,
                include_federated_argus,
                ..Default::default()
            },
        );

        let mut docs: Vec<Value> = Vec::new();
        for h in &sr.hits {
            if let Some(d) = self.store.get_doc(&h.doc_id) {
                docs.push(d);
            }
        }
        docs.sort_by(|a, b| {
            let ka = (
                a["doc_date"].as_str().unwrap_or("0000-00-00").to_string(),
                a["id"].as_i64().unwrap_or(0),
            );
            let kb = (
                b["doc_date"].as_str().unwrap_or("0000-00-00").to_string(),
                b["id"].as_i64().unwrap_or(0),
            );
            ka.cmp(&kb)
        });

        let mut blocks = Vec::new();
        let mut used = 0usize;
        let mut cited_ids = Vec::new();
        let per_doc_cap = (max_context_chars / docs.len().max(1)).max(3000);
        for d in &docs {
            let body: String = d["content"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(per_doc_cap)
                .collect();
            let title = d["title"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| d["doc_id"].as_str().unwrap_or(""));
            let blk = format!(
                "### [{} | {} | {}]\n{body}",
                d["doc_date"].as_str().unwrap_or("undated"),
                d["source_type"].as_str().unwrap_or(""),
                title
            );
            if used + blk.len() > max_context_chars {
                break;
            }
            used += blk.len();
            cited_ids.push(d["doc_id"].as_str().unwrap_or("").to_string());
            blocks.push(blk);
        }

        let q_head = question_date
            .map(|d| format!("Question Date: {d}\n"))
            .unwrap_or_default();
        let prompt = format!(
            "{q_head}Question: {question}\n\nChronological Memory Evidence ({} records):\n\n{}",
            blocks.len(),
            blocks.join("\n\n")
        );
        let ans = call_llm_sync(
            &prompt,
            LlmCallOptions {
                model: answer_model,
                system_prompt: Some(GROUNDED_ANSWER_SYSTEM),
                max_tokens: 1024,
                ..Default::default()
            },
            Some(&utag),
        );
        json!({
            "question": question,
            "answer": ans.text,
            "cited_doc_ids": cited_ids,
            "retrieved_count": blocks.len(),
            "context_chars": used,
            "search_ms": sr.elapsed_ms,
            "total_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
            "cost_usd": ((expand_cost + ans.cost_usd) * 1_000_000.0).round() / 1_000_000.0,
            "error": ans.error,
        })
    }
}

// ---------------------------------------------------------------------------
// UnifiedMemoryEngine Facade
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RecallOptions<'a> {
    pub linked_precedents: &'a [Value],
    pub url: Option<&'a str>,
    pub hub: Option<&'a str>,
    pub workspace_profile: Option<&'a str>,
    /// Explicit modality tags of the workspace, e.g. `video` or `ui`.
    pub workspace_tags: &'a [String],
    pub team_entity_id: Option<&'a str>,
    pub folder: &'a str,
    pub after_compaction: bool,
    pub reference_date: Option<&'a str>,
    pub top_k: usize,
    pub deadline_ms: u64,
    pub delta_only: bool,
}

impl<'a> Default for RecallOptions<'a> {
    fn default() -> Self {
        Self {
            url: None,
            hub: None,
            linked_precedents: &[],
            workspace_profile: None,
            workspace_tags: &[],
            team_entity_id: None,
            folder: "",
            after_compaction: false,
            reference_date: None,
            top_k: 6,
            deadline_ms: 1500,
            delta_only: false,
        }
    }
}

#[derive(Clone)]
pub struct UnifiedMemoryEngine {
    pub root: PathBuf,
    pub store: UnifiedMemoryStore,
    pub entities: EntityDossierEngine,
    pub entity_context: EntityContextTracker,
    pub extractor: UnifiedTurnExtractor,
    pub fact_compiler: EpisodicFactCompiler,
    pub consolidator: UnifiedConsolidator,
    pub compaction: PostCompactionBriefService,
    pub search: HybridSearchEngine,
    pub deep: DeepResearchEngine,
    delta_state: Arc<Mutex<HashMap<String, HashMap<String, String>>>>,
    media: Option<Arc<dyn MediaRecall>>,
    modality: Arc<dyn ModalityRouter>,
}

impl UnifiedMemoryEngine {
    pub fn open(
        root: impl AsRef<Path>,
        argus_url: Option<String>,
        enable_trigram: bool,
    ) -> Result<Self> {
        let root_pb = root.as_ref().to_path_buf();
        let store = UnifiedMemoryStore::open(&root_pb, enable_trigram)?;
        let entities = EntityDossierEngine::new(store.clone());
        let entity_context = EntityContextTracker::new(entities.clone());
        let extractor = UnifiedTurnExtractor::new(store.clone(), entities.clone());
        let fact_compiler = EpisodicFactCompiler::new(store.clone(), entities.clone());
        let consolidator = UnifiedConsolidator::new(store.clone(), entities.clone());
        let compaction = PostCompactionBriefService::new(store.clone(), entities.clone());
        let search = HybridSearchEngine::new(store.clone(), argus_url);
        let deep = DeepResearchEngine::new(store.clone(), search.clone());
        Ok(Self {
            root: root_pb,
            store,
            entities,
            entity_context,
            extractor,
            fact_compiler,
            consolidator,
            compaction,
            search,
            deep,
            delta_state: Arc::new(Mutex::new(HashMap::new())),
            media: None,
            modality: Arc::new(TagModalityRouter),
        })
    }

    #[must_use]
    pub fn with_modality_router(mut self, router: Arc<dyn ModalityRouter>) -> Self {
        self.modality = router;
        self
    }

    /// Rank media references semantically during recall.
    #[must_use]
    pub fn with_media_recall(mut self, media: Arc<dyn MediaRecall>) -> Self {
        self.media = Some(media);
        self
    }

    pub fn route_profile(
        &self,
        query_text: &str,
        hub: Option<&str>,
        workspace_profile: Option<&str>,
        workspace_tags: &[String],
    ) -> Value {
        if let Some(wp) = workspace_profile
            && !wp.is_empty()
            && self.store.get_profile(wp).is_some()
        {
            return json!({
                "primary_profile": wp,
                "compose": [],
                "method": "workspace_scoped",
                "scores": [],
            });
        }
        let candidates: Vec<_> = self
            .store
            .list_profiles(hub)
            .into_iter()
            .filter(|p| p.kind != "core")
            .collect();
        if candidates.is_empty() {
            return json!({
                "primary_profile": "global",
                "compose": [],
                "method": "fallback_global",
                "scores": [],
            });
        }

        let ql = query_text.to_lowercase();
        let ModalityRoute {
            video: has_video,
            ui: has_ui,
        } = self.modality.route(
            &candidates,
            &ModalityRequest {
                profile_id: workspace_profile,
                workspace_tags,
            },
        );

        let terms: Vec<RouteTerms<'_>> = candidates.iter().map(RouteTerms::new).collect();
        let n = terms.len();
        let phrase_rarity =
            |phrase: &str| rarity(terms.iter().filter(|t| t.declares(phrase)).count(), n);
        let query_words: BTreeSet<String> = sanitize_fts_terms(&ql)
            .iter()
            .filter(|w| w.len() >= 3 && w.bytes().any(|b| b.is_ascii_alphabetic()))
            .map(|w| word_stem(w).to_string())
            .collect();

        let mut scored: Vec<(f64, String, String, Vec<String>, usize)> = Vec::new();
        for (p, t) in candidates.iter().zip(&terms) {
            let mut sc: f64 = 0.0;
            let mut hits: Vec<String> = Vec::new();
            let mut matched_words = HashSet::new();
            let mut add = |weight: f64, label: String| {
                if weight > 0.0 {
                    sc += weight;
                    hits.push(label);
                }
            };
            for a in t.names.iter().filter(|a| phrase_matches(&ql, a)) {
                let weight = if a.len() >= 4 { 4.5 } else { 3.0 };
                add(weight * phrase_rarity(a), format!("brand:{a}"));
                add_stems(a, &mut matched_words);
            }
            for kw in t.keywords.iter().filter(|kw| phrase_matches(&ql, kw)) {
                let weight = if kw.contains(' ') || kw.len() >= 7 {
                    2.2
                } else {
                    1.5
                };
                add(weight * phrase_rarity(kw), format!("kw:{kw}"));
                add_stems(kw, &mut matched_words);
            }
            for (axis, branch, kws) in &t.branches {
                let mut best: f64 = 0.0;
                for kw in kws.iter().filter(|kw| phrase_matches(&ql, kw)) {
                    best = best.max(phrase_rarity(kw));
                    add_stems(kw, &mut matched_words);
                }
                add(2.0 * best, format!("rule:{axis}:{branch}"));
            }
            for m in HEX6_RE.find_iter(&ql) {
                let hx = m.as_str();
                if t.tokens.contains(hx) {
                    let owners = terms.iter().filter(|o| o.tokens.contains(hx)).count();
                    add(3.5 * rarity(owners, n), format!("hex:{hx}"));
                }
            }
            let phrase_hits = hits.len();
            for w in query_words.iter().filter(|w| !matched_words.contains(*w)) {
                let declared = t.declared_words.contains(w);
                if declared || t.text_words.contains(w) {
                    let owners = terms
                        .iter()
                        .filter(|o| o.declared_words.contains(w) || o.text_words.contains(w))
                        .count();
                    let base = if declared {
                        DECLARED_WORD_WEIGHT
                    } else {
                        TEXT_WORD_WEIGHT
                    };
                    let weight = base * rarity(owners, n);
                    if weight > 0.0 {
                        sc += weight;
                        hits.push(format!("word:{w}"));
                    }
                }
            }
            if has_video && !has_ui {
                if p.kind == "video_content" {
                    sc += 3.5;
                } else if matches!(p.kind.as_str(), "web_product" | "brand_editorial") {
                    sc = (sc - 2.0).max(0.0);
                }
            } else if has_ui && !has_video {
                if matches!(p.kind.as_str(), "web_product" | "brand_editorial") {
                    sc += 1.5;
                } else if p.kind == "video_content" {
                    sc = (sc - 1.5).max(0.0);
                }
            }
            sc = (sc * 1000.0).round() / 1000.0;
            scored.push((sc, p.profile_id.clone(), p.kind.clone(), hits, phrase_hits));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let top1 = &scored[0];
        let mut compose: Vec<String> = Vec::new();
        if top1.0 >= MIN_ROUTE_SCORE {
            for cand in &scored[1..] {
                if compose_compatible(&top1.2, &cand.2) && cand.0 >= 3.5 && cand.4 >= 2 {
                    compose.push(cand.1.clone());
                    break;
                }
            }
        }
        let scores_json: Vec<Value> = scored
            .iter()
            .take(4)
            .map(|(sc, pid, kind, hits, _)| json!({"profile_id": pid, "kind": kind, "score": sc, "hits": hits}))
            .collect();
        json!({
            "primary_profile": if top1.0 >= MIN_ROUTE_SCORE { top1.1.as_str() } else { "global" },
            "compose": compose,
            "method": "sqlite_lexical",
            "scores": scores_json,
        })
    }

    fn lookup_precedents(
        &self,
        query: &str,
        hub: Option<&str>,
        profile_id: Option<&str>,
        folder: &str,
        linked: &[Value],
        limit: usize,
    ) -> Vec<Value> {
        let mut rows = self.store.list_precedents(hub, profile_id, 200);
        rows.extend_from_slice(linked);
        Self::rank_precedents(rows, query, folder, limit)
    }

    pub fn linked_rules_block(rows: Vec<Value>, query: &str) -> String {
        let rules = Self::rank_precedents(rows, query, "", 4);
        scrub_secrets(&Self::format_precedents(&rules))
    }

    fn format_precedents(precs: &[Value]) -> String {
        if precs.is_empty() {
            return String::new();
        }
        let lines = precs
            .iter()
            .map(|p| {
                format!(
                    "- [{}] {}",
                    p["id"].as_str().unwrap_or(""),
                    p["rule"].as_str().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("[precedents]\n{lines}")
    }

    fn rank_precedents(rows: Vec<Value>, query: &str, folder: &str, limit: usize) -> Vec<Value> {
        let ql = query.to_lowercase();
        let q_words: HashSet<&str> = WORD3_RE.find_iter(&ql).map(|m| m.as_str()).collect();
        let mut scored: Vec<(f64, Value)> = Vec::new();
        for r in rows {
            let tags: Vec<String> = r["tags"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                        .collect()
                })
                .unwrap_or_default();
            let text_l = format!(
                "{} {} {}",
                r["rule"].as_str().unwrap_or(""),
                r["context"].as_str().unwrap_or(""),
                r["choice"].as_str().unwrap_or("")
            )
            .to_lowercase();
            let mut sc: f64 = 0.0;
            for w in &q_words {
                if tags.iter().any(|t| t == w) {
                    sc += 3.0;
                } else if text_l.contains(w) {
                    sc += 2.0;
                } else if w.len() >= 5 && text_l.contains(&w[..5]) {
                    sc += 1.0;
                }
            }
            if r["kind"].as_str() == Some("precedent") {
                sc *= 1.5;
            }
            if r["author"].as_str() == Some("owner") {
                sc *= 1.5;
            }
            if !folder.is_empty() && r["folder"].as_str() == Some(folder) {
                sc += 1.0;
            }
            if sc > 0.0 {
                scored.push((sc, r));
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.into_iter().take(limit).map(|(_, r)| r).collect()
    }

    pub fn speed_0_hot_context(
        &self,
        session_id: &str,
        prompt: &str,
        opts: &RecallOptions<'_>,
    ) -> Value {
        let t0 = Instant::now();
        let route = self.route_profile(
            prompt,
            opts.hub,
            opts.workspace_profile,
            opts.workspace_tags,
        );
        let pid = route["primary_profile"].as_str().unwrap_or("global");
        let compose: Vec<String> = route["compose"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let visual_slice = if pid != "global" {
            self.store.load_effective_profile(pid, &compose)
        } else {
            None
        };

        let entity_block = self.entity_context.for_turn(
            session_id,
            prompt,
            opts.hub,
            if pid != "global" { Some(pid) } else { None },
            opts.team_entity_id,
            opts.after_compaction,
        );

        let mut query_errors: Vec<String> = Vec::new();
        let obs_facts: Vec<CandidateFact> = {
            let c = self
                .store
                .conn
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sql = "SELECT id, handle, fact_kind, priority, text, quote, date_ymd, ts FROM entity_facts WHERE entity_id IS NULL AND status = 'active' AND (profile_id = ?1 OR profile_id = 'global' OR profile_id = 'owner-core') ORDER BY ts ASC";
            query_rows(&c, sql, params![pid], |r| {
                Ok(CandidateFact {
                    id: r.get(0)?,
                    handle: r.get(1)?,
                    kind: r.get(2)?,
                    priority: r.get(3)?,
                    text: r.get(4)?,
                    quote: r.get(5)?,
                    date: r.get(6)?,
                    status: "active".to_string(),
                    source_doc_id: None,
                    source_ref: String::new(),
                    supersedes: None,
                    ts: r.get(7)?,
                })
            })
            .unwrap_or_else(|e| {
                query_errors.push(format!("observation query failed: {e}"));
                Vec::new()
            })
        };
        let obs_block = render_observation_block(&obs_facts);

        let brief_md = if opts.after_compaction {
            let b = self.compaction.get_brief(
                session_id,
                BriefOptions {
                    hub: opts.hub,
                    profile_id: pid,
                    folder: opts.folder,
                    reference_date: opts.reference_date,
                    ..Default::default()
                },
            );
            b["brief"].as_str().unwrap_or("").to_string()
        } else {
            String::new()
        };

        let mut hot = json!({
            "speed_tier": 0,
            "routing": route,
            "visual_slice": visual_slice,
            "entity_context_block": entity_block,
            "observations_block": obs_block,
            "post_compaction_brief": brief_md,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        });
        if !query_errors.is_empty() {
            hot["errors"] = json!(query_errors);
        }
        hot
    }

    pub fn speed_1_turn_recall(
        &self,
        session_id: &str,
        prompt: &str,
        opts: RecallOptions<'_>,
    ) -> Value {
        let t0 = Instant::now();
        let hot = self.speed_0_hot_context(session_id, prompt, &opts);
        let mut query_errors = hot["errors"].as_array().cloned().unwrap_or_default();
        let pid = hot["routing"]["primary_profile"]
            .as_str()
            .unwrap_or("global");
        let allowed_pids: Option<Vec<String>> = hot["visual_slice"]
            .get("lineage")
            .and_then(|v| v.as_array())
            .map(|a| {
                let mut seen = HashSet::new();
                let mut out = Vec::new();
                for s in a
                    .iter()
                    .filter_map(|x| x.as_str())
                    .chain(["global", "owner-core"])
                {
                    if seen.insert(s.to_string()) {
                        out.push(s.to_string());
                    }
                }
                out
            });

        let site_brief = opts
            .url
            .map(|u| self.store.get_site_brief(u))
            .unwrap_or_default();
        let search_res = self.search.search(
            prompt,
            SearchOptions {
                hub: opts.hub,
                profile_ids: allowed_pids.as_deref(),
                folder_hint: if opts.folder.is_empty() {
                    None
                } else {
                    Some(opts.folder)
                },
                reference_date: opts.reference_date,
                top_k: opts.top_k,
                deadline_ms: opts.deadline_ms,
                ..Default::default()
            },
        );
        let precs = self.lookup_precedents(
            prompt,
            opts.hub,
            Some(pid),
            opts.folder,
            opts.linked_precedents,
            4,
        );
        let mut live_tickets =
            self.compaction
                .format_live_ticket_overlay(opts.hub, Some(pid), opts.folder, 5);

        let explicit_tids: Vec<String> = TICKET_ID_RE
            .find_iter(prompt)
            .map(|m| m.as_str().to_string())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !explicit_tids.is_empty() {
            let qs = vec!["?"; explicit_tids.len()].join(",");
            let sql = if opts.hub.is_some() {
                format!(
                    "SELECT id, state, version, eta, owner, title, notes FROM tickets WHERE id IN ({qs}) AND (hub IS NULL OR hub = ?)"
                )
            } else {
                format!(
                    "SELECT id, state, version, eta, owner, title, notes FROM tickets WHERE id IN ({qs})"
                )
            };
            let mut params_vec: Vec<String> = explicit_tids.clone();
            if let Some(h) = opts.hub {
                params_vec.push(h.to_string());
            }
            let refs: Vec<&dyn ToSql> = params_vec.iter().map(|s| s as &dyn ToSql).collect();
            let extra_lines: Vec<String> = {
                let c = self
                    .store
                    .conn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                query_rows(&c, &sql, rusqlite::params_from_iter(refs), |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                    ))
                })
                .unwrap_or_else(|e| {
                    query_errors.push(json!(format!("ticket query failed: {e}")));
                    Vec::new()
                })
                .into_iter()
                .filter(|(id, ..)| !live_tickets.contains(id.as_str()))
                .map(|(id, state, ver, eta, owner, title, notes)| {
                    let vs = if ver.is_empty() {
                        String::new()
                    } else {
                        format!(" {ver}")
                    };
                    let es = if eta.is_empty() {
                        String::new()
                    } else {
                        format!(" ETA={eta}")
                    };
                    let os = if owner.is_empty() {
                        "unassigned"
                    } else {
                        owner.as_str()
                    };
                    let ns = if notes.is_empty() {
                        String::new()
                    } else {
                        format!(" — {}", notes.chars().take(140).collect::<String>())
                    };
                    format!("- **{id}** [{state}{vs}{es}] ({os}): {title}{ns}")
                })
                .collect()
            };
            if !extra_lines.is_empty() {
                if live_tickets.is_empty() {
                    live_tickets = format!(
                        "## Live Ticket Snapshot (Authoritative Serve-Time State)\n{}",
                        extra_lines.join("\n")
                    );
                } else {
                    live_tickets.push('\n');
                    live_tickets.push_str(&extra_lines.join("\n"));
                }
            }
        }

        let media_refs = if pid != "global" {
            self.store.list_media(opts.hub, Some(pid), None, None, 16)
        } else {
            Vec::new()
        };
        let visual_items_all = if pid != "global" {
            self.store.list_visual_items(pid, true)
        } else {
            Vec::new()
        };

        let slice_block = if let Some(vs) = hot["visual_slice"].as_object() {
            let lineage: Vec<&str> = vs
                .get("lineage")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            let guardrails: Vec<Value> = vs
                .get("guardrails")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().take(6).cloned().collect())
                .unwrap_or_default();
            let toks_s: String = vs
                .get("tokens")
                .map(|t| {
                    // Sorted keys make the cut below independent of insertion order.
                    let mut sorted = t.clone();
                    sorted.sort_all_objects();
                    sorted.to_string()
                })
                .unwrap_or_else(|| "{}".to_string())
                .chars()
                .take(1500)
                .collect();
            let image_refs: Vec<String> = media_refs
                .iter()
                .filter(|m| m.modality != "audio")
                .take(6)
                .map(|m| {
                    let th = if m.thumb_uri.is_empty() {
                        String::new()
                    } else {
                        format!(" (thumb:{})", m.thumb_uri)
                    };
                    format!("{}={}{th}", m.asset_id, m.primary_uri)
                })
                .collect();
            let media_line = if !image_refs.is_empty() {
                format!("\nMediaRefs: {}", json!(image_refs))
            } else {
                String::new()
            };

            // Rank active audio refs semantically (neural vec_int8 + DSP + lexical) when query is present
            let ranked_audio = self.media.as_ref().map_or(Value::Null, |media| {
                media.search_media(&self.store, prompt, Some(pid), Some("audio"), false, 8, 180)
            });
            let mut active_audio_refs: Vec<String> = Vec::new();
            let mut banned_audio_refs: Vec<String> = Vec::new();
            if let Some(hits) = ranked_audio["hits"].as_array() {
                for hit in hits {
                    let iid = hit["id"].as_str().unwrap_or("");
                    if iid.is_empty() {
                        continue;
                    }
                    let am = &hit["audio"];
                    let dur = am["duration_label"]
                        .as_str()
                        .map(str::to_string)
                        .or_else(|| {
                            am["duration_ms"]
                                .as_i64()
                                .map(|ms| crate::media::format_duration_label(Some(ms)))
                        })
                        .unwrap_or_else(|| "audio".to_string());
                    let cat = am["category"].as_str().unwrap_or("sfx");
                    let gain = am["gain_db"]
                        .as_f64()
                        .map(|g| format!(", {g:.1} dB"))
                        .unwrap_or_default();
                    let sim_part = hit["semantic_sim"]
                        .as_f64()
                        .map(|s| format!(", sim={s:.2}"))
                        .unwrap_or_default();
                    let trig = am["trigger"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|t| format!(" trigger='{t}'"))
                        .unwrap_or_default();
                    let acoustic = am["understanding"]["sonic_description"]
                        .as_str()
                        .or_else(|| am["acoustic_summary"].as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            let short: String = s.chars().take(90).collect();
                            format!(" sound='{short}'")
                        })
                        .unwrap_or_default();
                    let url_part = hit["media_url"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|u| format!(" url={u}"))
                        .unwrap_or_default();
                    let path_part = hit["local_path"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|p| format!(" path={p}"))
                        .unwrap_or_default();
                    active_audio_refs.push(format!(
                        "{iid} ({cat}, {dur}{gain}{sim_part}){trig}{acoustic}{path_part}{url_part}"
                    ));
                }
            }
            for it in &visual_items_all {
                if it["modality"].as_str() != Some("audio") {
                    continue;
                }
                let iid = it["id"].as_str().unwrap_or("");
                let active = it["active"].as_bool().unwrap_or(true);
                let verdict = it["verdict"].as_str().unwrap_or("APPROVED");
                if !active || verdict == "REJECTED" || verdict == "SUPERSEDED" {
                    let rep = it["superseded_by"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|s| format!(" -> use {s}"))
                        .unwrap_or_default();
                    let note_short: String =
                        it["note"].as_str().unwrap_or("").chars().take(90).collect();
                    banned_audio_refs.push(format!("{iid} ({verdict}{rep}): {note_short}"));
                }
            }
            let audio_line = if !active_audio_refs.is_empty() {
                format!("\nAudioRefs: {}", json!(active_audio_refs))
            } else {
                String::new()
            };
            let banned_audio_line = if !banned_audio_refs.is_empty() {
                format!("\nBannedAudio: {}", json!(banned_audio_refs))
            } else {
                String::new()
            };

            format!(
                "<visual_slice profile=\"{}\" lineage=\"{}\">\nGuardrails: {}\nTokens: {toks_s}{media_line}{audio_line}{banned_audio_line}\n</visual_slice>",
                vs.get("primary_profile")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
                lineage.join(","),
                Value::Array(guardrails)
            )
        } else {
            String::new()
        };

        let obs_raw = hot["observations_block"].as_str().unwrap_or("");
        let obs_block = if obs_raw.is_empty() {
            String::new()
        } else {
            format!("<observations>\n{obs_raw}\n</observations>")
        };
        let site_block = if site_brief.is_empty() {
            String::new()
        } else {
            format!("[site memory]\n{site_brief}")
        };

        let frozen_parts: Vec<&str> = [obs_block.as_str(), slice_block.as_str()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let frozen_system_block = scrub_secrets(&frozen_parts.join("\n\n"));

        let mut deduped_sections: Vec<String> = Vec::new();
        let (emit_site, emit_obs, emit_slice, emit_tickets) = if opts.delta_only {
            let mut ds = self
                .delta_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = ds.entry(session_id.to_string()).or_default();
            if opts.after_compaction {
                st.clear();
            }
            let mut keep = |key: &str, text: &str| -> String {
                if text.is_empty() {
                    return String::new();
                }
                let h = hex::encode(Sha1::digest(text.as_bytes()));
                if st.get(key).map(|x| x.as_str()) == Some(h.as_str()) {
                    deduped_sections.push(key.to_string());
                    return String::new();
                }
                st.insert(key.to_string(), h);
                text.to_string()
            };
            (
                keep("site_memory", &site_block),
                keep("observations", &obs_block),
                keep("visual_slice", &slice_block),
                keep("live_tickets", &live_tickets),
            )
        } else {
            (site_block, obs_block, slice_block, live_tickets)
        };

        let mut parts: Vec<String> = Vec::new();
        if !emit_site.is_empty() {
            parts.push(emit_site);
        }
        let ent_ctx = hot["entity_context_block"].as_str().unwrap_or("");
        if !ent_ctx.is_empty() {
            parts.push(ent_ctx.to_string());
        }
        if !emit_obs.is_empty() {
            parts.push(emit_obs);
        }
        if !emit_slice.is_empty() {
            parts.push(emit_slice);
        }
        if !precs.is_empty() {
            parts.push(Self::format_precedents(&precs));
        }
        if !search_res.hits.is_empty() {
            let hl = search_res
                .hits
                .iter()
                .map(|h| {
                    format!(
                        "- [{} | {}] {}: {}",
                        h.doc_date.as_deref().unwrap_or("?"),
                        h.source_type,
                        h.title,
                        h.snippet.chars().take(220).collect::<String>()
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            parts.push(format!("[recalled records]\n{hl}"));
        }
        if !emit_tickets.is_empty() {
            parts.push(emit_tickets);
        }
        let pcb = hot["post_compaction_brief"].as_str().unwrap_or("");
        if !pcb.is_empty() {
            parts.push(pcb.to_string());
        }

        let mut combined = scrub_secrets(&parts.join("\n\n"));
        if combined.len() > RECALL_CHAR_CAP && !opts.after_compaction {
            combined = format!(
                "{}…",
                combined.chars().take(RECALL_CHAR_CAP).collect::<String>()
            );
        }
        let approx_tokens = combined.len().div_ceil(4);

        json!({
            "speed_tier": 1,
            "errors": query_errors,
            "routing": hot["routing"],
            "recall_block": combined,
            "delta_only": opts.delta_only,
            "deduped_sections": deduped_sections,
            "cache_tiers": {
                "frozen_system_block": frozen_system_block,
                "compaction_brief_block": pcb,
                "turn_delta_block": combined,
            },
            "media_refs": media_refs,
            "search_hits": search_res.hits,
            "precedents": precs,
            "site_brief": site_brief,
            "entity_context_block": ent_ctx,
            "visual_slice": hot["visual_slice"],
            "post_compaction_brief": pcb,
            "chars": combined.len(),
            "approx_tokens": approx_tokens,
            "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn speed_2_deep_research(
        &self,
        question: &str,
        question_date: Option<&str>,
        hub: Option<&str>,
        workspace_profile: Option<&str>,
        top_k: usize,
        answer_model: &str,
        query_expand_model: Option<&str>,
        include_federated_argus: bool,
    ) -> Value {
        let route = self.route_profile(question, hub, workspace_profile, &[]);
        let pid = route["primary_profile"].as_str().unwrap_or("global");
        let compose: Vec<String> = route["compose"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let pids: Option<Vec<String>> = if workspace_profile.is_some() && pid != "global" {
            let mut lin = self.store.resolve_profile_lineage(pid, &compose);
            for extra in ["global", "owner-core"] {
                if !lin.iter().any(|x| x == extra) {
                    lin.push(extra.to_string());
                }
            }
            Some(lin)
        } else {
            None
        };
        let mut res = self.deep.answer_question(
            question,
            question_date,
            hub,
            pids.as_deref(),
            top_k,
            answer_model,
            query_expand_model,
            include_federated_argus,
            60_000,
        );
        if let Some(obj) = res.as_object_mut() {
            obj.insert("speed_tier".to_string(), json!(2));
            obj.insert("routing".to_string(), route);
        }
        res
    }

    pub fn on_turn_end(&self, user_text: &str, mut opts: IngestTurnOptions<'_>) -> Value {
        let mut budget_fallback = false;
        if opts.use_llm
            && self.store.budget_status(None, opts.hub)["budget_exceeded"].as_bool() == Some(true)
        {
            opts.use_llm = false;
            budget_fallback = true;
        }
        let mut res = self.extractor.ingest_turn(user_text, opts);
        if budget_fallback && let Some(obj) = res.as_object_mut() {
            obj.insert("budget_fallback".to_string(), json!(true));
        }
        res
    }

    pub fn on_compaction(&self, session_id: &str, opts: BriefOptions<'_>) -> Value {
        self.delta_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(session_id);
        self.compaction.compaction.mark_landed(session_id, "");
        self.compaction.get_brief(session_id, opts)
    }

    pub fn consolidate(&self, mut use_llm: bool, hub: Option<&str>) -> Value {
        let mut budget_fallback = false;
        if use_llm && self.store.budget_status(None, hub)["budget_exceeded"].as_bool() == Some(true)
        {
            use_llm = false;
            budget_fallback = true;
        }
        let mut res = self.consolidator.run_all(use_llm, hub);
        if budget_fallback && let Some(obj) = res.as_object_mut() {
            obj.insert("budget_fallback".to_string(), json!(true));
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::ProfileRecord;

    fn engine() -> Result<(tempfile::TempDir, UnifiedMemoryEngine)> {
        let dir = tempfile::tempdir()?;
        let engine = UnifiedMemoryEngine::open(dir.path(), None, false)?;
        for (id, kind) in [("clips", "video_content"), ("shop", "web_product")] {
            engine.store.upsert_profile(
                id,
                id,
                kind,
                None,
                "",
                &[],
                &[],
                &[],
                &[],
                &["launch".to_string()],
                &json!({}),
                &[],
                &json!({}),
                "",
                None,
            )?;
        }
        Ok((dir, engine))
    }

    fn primary(engine: &UnifiedMemoryEngine, prompt: &str, tags: &[&str]) -> Value {
        let tags: Vec<String> = tags.iter().map(|t| t.to_string()).collect();
        engine.route_profile(prompt, None, None, &tags)
    }

    #[test]
    fn long_design_tokens_are_cut_in_sorted_key_order() -> Result<()> {
        let (_dir, engine) = engine()?;
        let tokens = json!({
            "zeta": "Z".repeat(300),
            "colors": {"b": 1, "a": [{"d": 1, "c": 2}]},
            "mid": "M".repeat(2500),
            "alpha": "KEEPME",
        });
        engine.store.upsert_profile(
            "big",
            "big",
            "brand",
            None,
            "",
            &[],
            &[],
            &[],
            &[],
            &["bigbrand".to_string()],
            &tokens,
            &[],
            &json!({}),
            "",
            None,
        )?;
        let recall = engine.speed_1_turn_recall("s", "bigbrand style", RecallOptions::default());
        let block = recall["recall_block"].as_str().unwrap_or_default();
        assert!(
            block.contains(
                r#"Tokens: {"alpha":"KEEPME","colors":{"a":[{"c":2,"d":1}],"b":1},"mid":"MMM"#
            ),
            "{block}"
        );
        assert!(!block.contains("zeta"), "{block}");
        Ok(())
    }

    #[test]
    fn prompt_words_alone_do_not_change_the_route() -> Result<()> {
        let (_dir, engine) = engine()?;
        let plain = primary(&engine, "plan the launch", &[]);
        for word in ["video", "dashboard"] {
            let worded = primary(&engine, &format!("plan the launch {word}"), &[]);
            assert_eq!(worded["primary_profile"], plain["primary_profile"]);
            assert_eq!(worded["compose"], plain["compose"]);
            assert_eq!(worded["scores"], plain["scores"]);
        }
        Ok(())
    }

    #[test]
    fn workspace_tags_change_the_route() -> Result<()> {
        let (_dir, engine) = engine()?;
        assert_eq!(
            primary(&engine, "plan the launch", &["video"])["primary_profile"],
            "clips"
        );
        assert_eq!(
            primary(&engine, "plan the launch", &["modality:ui"])["primary_profile"],
            "shop"
        );
        Ok(())
    }

    #[test]
    fn custom_modality_router_is_honoured() -> Result<()> {
        struct Always(ModalityRoute);
        impl ModalityRouter for Always {
            fn route(&self, _: &[ProfileRecord], _: &ModalityRequest<'_>) -> ModalityRoute {
                self.0
            }
        }
        let (_dir, engine) = engine()?;
        for (route, expected) in [
            (
                ModalityRoute {
                    video: true,
                    ui: false,
                },
                "clips",
            ),
            (
                ModalityRoute {
                    video: false,
                    ui: true,
                },
                "shop",
            ),
        ] {
            let engine = engine.clone().with_modality_router(Arc::new(Always(route)));
            assert_eq!(
                primary(&engine, "plan the launch", &[])["primary_profile"],
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn routing_ignores_shared_terms_and_follows_owned_ones() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let eng = UnifiedMemoryEngine::open(dir.path(), None, false)?;
        for (id, kws) in [
            ("alpha", ["video", "granite"]),
            ("bravo", ["video", "orchid"]),
        ] {
            let kws: Vec<String> = kws.into_iter().map(String::from).collect();
            eng.store.upsert_profile(
                id,
                id,
                "client",
                None,
                "",
                &[],
                &[],
                &[],
                &[],
                &kws,
                &json!({}),
                &[],
                &json!({}),
                "",
                None,
            )?;
        }
        assert_eq!(
            primary(&eng, "edit the video", &[])["primary_profile"],
            "global"
        );
        assert_eq!(
            primary(&eng, "edit the orchid video", &[])["primary_profile"],
            "bravo"
        );
        assert_eq!(
            primary(&eng, "two granites on a table", &[])["primary_profile"],
            "alpha"
        );
        Ok(())
    }
}
