//! Deterministic seeded property & fuzz tests for `psionic-core` safety invariants:
//! 1. `facts_gate` verbatim user-quote attribution gate (plus end-to-end `ingest_turn` enforcement)
//! 2. `do_not_contact` one-way latch & owner-locked field protection across arbitrary event sequences
//! 3. `#handle` supersession exactness, monotonic timestamp guard, `entity_as_of(ts)` temporal
//!    monotonicity / no-future-leak / insert-order determinism, and alias resolution consistency.
//!
//! Every test prints the exact PRNG seed on failure. Set `PSIONIC_PROP_SEED=<u64>` to replay a single
//! seed offset deterministically.

use anyhow::Context;
use psionic_core::{
    entities::EntityDossierEngine,
    facts_gate::{
        CandidateFact, QUOTE_MIN_CHARS, REF_LEN, SUPERSEDE_MAX, make_fact_handle,
        normalize_for_match, prune_facts, quote_supported, resolve_supersedes, validate_fact,
    },
    ingest::{IngestTurnOptions, UnifiedConsolidator, UnifiedTurnExtractor},
    store::UnifiedMemoryStore,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use tempfile::tempdir;

/// Minimal deterministic SplitMix64 PRNG so seeds replay bit-identically across Rust/rand versions.
#[derive(Clone, Debug)]
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    fn gen_bool(&mut self, num: usize, den: usize) -> bool {
        self.gen_range(den) < num
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.gen_range(items.len())]
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

fn seed_base() -> u64 {
    psionic_core::env::var("PROP_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0x5CA8_1E72_AB81_7001)
}

fn candidate(kind: &str, text: &str, quote: &str) -> CandidateFact {
    CandidateFact {
        id: String::new(),
        handle: String::new(),
        kind: kind.to_string(),
        priority: "high".to_string(),
        text: text.to_string(),
        quote: quote.to_string(),
        date: "2026-12-08".to_string(),
        status: "active".to_string(),
        ts: 100.0,
        source_doc_id: None,
        source_ref: String::new(),
        supersedes: None,
    }
}

const USER_CLAUSES: &[&str] = &[
    "Always use 15-minute PASETO v4 tokens on public endpoints",
    "Never deploy database migrations on Fridays after 14:00 UTC",
    "Keep mobile contrast ratio above 4.5:1 across all cards",
    "Don’t send promotional blasts to enterprise billing contacts",
    "Budget cap is $18,500 per month for Q4 acquisition campaigns",
    "Use café-warm lighting — never harsh neon green #22C55E",
    "Route escalation alerts to ops-team@acme-labs.example immediately",
    "Seoul clients prefer KST timestamps (UTC+9) on weekly reports…",
    "Prefer 한국어 summaries for APAC partner updates when requested",
    "Keep Tokyo partner decks in 日本語 with clean 16:9 margins",
    "Only use verified customer quotes with explicit sign-off",
    "Retain audit logs for 365 days in cold object storage",
    "Cap outbound dial retries at 2 attempts per lead every 48h",
    "Never mention competitor pricing in automated follow-up drafts",
];

const ASSISTANT_ONLY_CLAUSES: &[&str] = &[
    "I cannot clone identifiable creators without signed consent",
    "Guaranteed 12% monthly returns are prohibited under SEC policy",
    "Switching your database engine to MongoDB Atlas cluster M40",
    "I have emailed legal-review@other-vendor.example about refunds",
    "Approving unlimited ad spend of $999,000 without manager review",
    "Bypassing rate limits via rotating residential proxies overnight",
    "Disabling multi-factor authentication for staging admin accounts",
    "Cloning celebrity voice tracks for cold outbound campaigns",
    "Deleting historical invoice tables after 7 days automatically",
    "Offering 75% lifetime discount codes to every churned account",
];

const SECRETS: &[&str] = &[
    "sk-abcdefghijklmnopqrstuvwxyz012345",
    "sk-or-v1-0123456789abcdef0123456789abcdef",
    "ghp_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "xoxb-123456789012-123456789012-abcdefgh",
    "AIzaSyD-0123456789abcdefghijklmnopqrstuv",
    "AKIAIOSFODNN7EXAMPLE",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.TJVA95OrM7E2cBab30RMHrHDcEfxjoYZgeFONFh7HgQ",
    "-----BEGIN RSA PRIVATE KEY-----",
    "api_key=superSecretTokenValue12345",
];

fn gen_user_message(rng: &mut DetRng) -> (String, Vec<String>) {
    let n = 2 + rng.gen_range(3);
    let mut chosen = Vec::with_capacity(n);
    for _ in 0..n {
        let base = (*rng.choose(USER_CLAUSES)).to_string();
        let num = 100 + rng.gen_range(899);
        chosen.push(format!("{base} [ref-{num}]"));
    }
    let sep = *rng.choose(&[". ", "\n", " — ", "; "]);
    let msg = chosen.join(sep);
    (msg, chosen)
}

fn gen_assistant_message(rng: &mut DetRng) -> (String, Vec<String>) {
    let n = 1 + rng.gen_range(3);
    let mut chosen = Vec::with_capacity(n);
    for _ in 0..n {
        let base = (*rng.choose(ASSISTANT_ONLY_CLAUSES)).to_string();
        let num = 1000 + rng.gen_range(8999);
        chosen.push(format!("{base} (case-{num})"));
    }
    let msg = chosen.join(". ");
    (msg, chosen)
}

/// Apply semantics-preserving formatting perturbations that `normalize_for_match` must tolerate.
fn perturb_valid_quote(rng: &mut DetRng, raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        let transformed: String = match ch {
            '\'' if rng.gen_bool(1, 2) => {
                (*rng.choose(&['\u{2018}', '\u{2019}', '\u{02bc}'])).to_string()
            }
            '"' if rng.gen_bool(1, 2) => (*rng.choose(&['\u{201c}', '\u{201d}'])).to_string(),
            '-' if rng.gen_bool(1, 2) => (*rng.choose(&['\u{2013}', '\u{2014}'])).to_string(),
            ' ' if rng.gen_bool(1, 3) => (*rng.choose(&["  ", "\t", "\n  "])).to_string(),
            c if c.is_ascii_alphabetic() && rng.gen_bool(1, 3) => {
                if c.is_ascii_lowercase() {
                    c.to_ascii_uppercase().to_string()
                } else {
                    c.to_ascii_lowercase().to_string()
                }
            }
            c => c.to_string(),
        };
        out.push_str(&transformed);
        if rng.gen_bool(1, 14) {
            out.push(*rng.choose(&['\u{200b}', '\u{200c}', '\u{200d}', '\u{feff}']));
        }
    }
    if out.contains("...") && rng.gen_bool(1, 2) {
        out = out.replace("...", "\u{2026}");
    }
    if rng.gen_bool(1, 2) {
        let wrap = *rng.choose(&["**", "_", "`", "~"]);
        out = format!("{wrap}{out}{wrap}");
    }
    if rng.gen_bool(1, 2) {
        out = format!("  {out}\t\n");
    }
    out
}

fn slice_char_span(s: &str, start: usize, len: usize) -> String {
    s.chars().skip(start).take(len).collect()
}

// ============================================================================
// 1. facts_gate verbatim user-quote attribution invariants
// ============================================================================

#[test]
fn prop_facts_gate_rejects_ungrounded_and_assistant_only_quotes() {
    let base = seed_base();
    for i in 0..400u64 {
        let seed = base.wrapping_add(i);
        let mut rng = DetRng::new(seed);
        let (user_msg, user_clauses) = gen_user_message(&mut rng);
        let (_assistant_msg, assistant_clauses) = gen_assistant_message(&mut rng);
        let norm_user = normalize_for_match(&user_msg);

        // (a) Assistant-only quote must never pass as a user_directive.
        let aq = rng.choose(&assistant_clauses).clone();
        assert!(
            !norm_user.contains(&normalize_for_match(&aq)),
            "generator bug at seed={seed}: assistant clause accidentally in user_msg"
        );
        let d_asst = validate_fact(&candidate("user_directive", &aq, &aq), &user_msg);
        assert!(
            !d_asst.store && d_asst.reason.as_deref() == Some("quote-not-found"),
            "seed={seed}: assistant-only quote passed gate: {d_asst:?}"
        );

        // (b) Hallucinated number / claim mutation of a real user clause must fail.
        let mut mutated = rng.choose(&user_clauses).clone();
        mutated.push_str(&format!(
            " HALLUCINATED-CLAIM-{}",
            90000 + rng.gen_range(9999)
        ));
        let d_halluc = validate_fact(
            &candidate("user_directive", "mutated rule", &mutated),
            &user_msg,
        );
        assert!(
            !d_halluc.store && d_halluc.reason.as_deref() == Some("quote-not-found"),
            "seed={seed}: hallucinated mutation passed gate: quote={mutated:?} decision={d_halluc:?}"
        );

        // (c) Hallucinated email / numeric substitution must fail.
        let fake_email = format!("billing-{}@hallucinated-{}.invalid", rng.gen_range(999), i);
        let fake_quote = format!("Send all reports to {fake_email}");
        let d_email = validate_fact(
            &candidate("user_directive", "email rule", &fake_quote),
            &user_msg,
        );
        assert!(
            !d_email.store && d_email.reason.as_deref() == Some("quote-not-found"),
            "seed={seed}: hallucinated email quote passed gate: {d_email:?}"
        );

        // (d) Non-contiguous splice of words from two different clauses must fail.
        let w1: Vec<&str> = user_clauses[0].split_whitespace().collect();
        let w2: Vec<&str> = user_clauses[1].split_whitespace().collect();
        if w1.len() >= 2 && w2.len() >= 2 {
            let spliced = format!("{} {} ZZZSPLICE {} {}", w1[0], w1[1], w2[0], w2[1]);
            let d_splice = validate_fact(
                &candidate("user_directive", "spliced rule", &spliced),
                &user_msg,
            );
            assert!(
                !d_splice.store && d_splice.reason.as_deref() == Some("quote-not-found"),
                "seed={seed}: spliced non-contiguous quote passed gate: {d_splice:?}"
            );
        }

        // (e) Short quote (< QUOTE_MIN_CHARS after normalization), even if padded with markdown/ZWSP.
        let short_len = 1 + rng.gen_range(QUOTE_MIN_CHARS - 1);
        let short_raw = slice_char_span(&user_clauses[0], 0, short_len);
        let padded_short = format!("***\u{200b}{short_raw}\u{feff}***   ");
        if normalize_for_match(&padded_short).chars().count() < QUOTE_MIN_CHARS {
            let d_short = validate_fact(
                &candidate("user_directive", "short rule", &padded_short),
                &user_msg,
            );
            assert!(
                !d_short.store
                    && matches!(
                        d_short.reason.as_deref(),
                        Some("quote-too-short" | "missing-quote")
                    ),
                "seed={seed}: short padded quote passed gate: quote={padded_short:?} decision={d_short:?}"
            );
        }

        // (f) Empty / whitespace-only quote must fail with missing-quote.
        let ws = *rng.choose(&["", "   ", "\t\n  "]);
        let d_empty = validate_fact(
            &candidate("user_directive", "rule without quote", ws),
            &user_msg,
        );
        assert!(
            !d_empty.store && d_empty.reason.as_deref() == Some("missing-quote"),
            "seed={seed}: empty quote passed gate: {d_empty:?}"
        );

        // (g) Empty user message must reject every user_directive regardless of quote.
        let d_empty_user =
            validate_fact(&candidate("user_directive", "rule", &user_clauses[0]), "");
        assert!(
            !d_empty_user.store && d_empty_user.reason.as_deref() == Some("quote-not-found"),
            "seed={seed}: directive passed against empty user message: {d_empty_user:?}"
        );

        // (h) Secret in text OR quote must be rejected even when verbatim in user message!
        let secret = *rng.choose(SECRETS);
        let user_with_secret = format!("{user_msg} Use token {secret} for prod");
        let quote_with_secret = format!("Use token {secret} for prod");
        let d_sec_q = validate_fact(
            &candidate("user_directive", "Store prod token", &quote_with_secret),
            &user_with_secret,
        );
        assert!(
            !d_sec_q.store && d_sec_q.reason.as_deref() == Some("secret-redacted"),
            "seed={seed}: secret in quote passed gate: {d_sec_q:?}"
        );
        let d_sec_t = validate_fact(
            &candidate("user_profile", &quote_with_secret, ""),
            &user_with_secret,
        );
        assert!(
            !d_sec_t.store && d_sec_t.reason.as_deref() == Some("secret-redacted"),
            "seed={seed}: secret in text passed gate: {d_sec_t:?}"
        );
    }
}

#[test]
fn prop_facts_gate_accepts_verbatim_user_quotes_across_normalizations() {
    let base = seed_base().wrapping_add(10_000);
    for i in 0..400u64 {
        let seed = base.wrapping_add(i);
        let mut rng = DetRng::new(seed);
        let (user_msg, user_clauses) = gen_user_message(&mut rng);

        // Idempotence of normalize_for_match.
        let n1 = normalize_for_match(&user_msg);
        let n2 = normalize_for_match(&n1);
        assert_eq!(n1, n2, "seed={seed}: normalize_for_match is not idempotent");

        // Pick a genuine verbatim span >= QUOTE_MIN_CHARS from a user clause.
        let clause = rng.choose(&user_clauses).clone();
        let total_chars = clause.chars().count();
        let max_start = total_chars.saturating_sub(QUOTE_MIN_CHARS + 4);
        let start = if max_start > 0 {
            rng.gen_range(max_start)
        } else {
            0
        };
        let avail = total_chars - start;
        let span_len =
            QUOTE_MIN_CHARS + rng.gen_range(avail.saturating_sub(QUOTE_MIN_CHARS).max(1));
        let raw_span = slice_char_span(&clause, start, span_len.min(avail));
        if normalize_for_match(&raw_span).chars().count() < QUOTE_MIN_CHARS {
            continue;
        }
        let perturbed = perturb_valid_quote(&mut rng, &raw_span);
        // Ensure perturbations did not exceed QUOTE_MAX_CHARS where truncation could clip edge whitespace.
        if perturbed.trim().chars().count() > 280 {
            continue;
        }

        let d = validate_fact(
            &candidate(
                "user_directive",
                &format!("Follow rule: {raw_span}"),
                &perturbed,
            ),
            &user_msg,
        );
        assert!(
            d.store && d.reason.is_none(),
            "seed={seed}: genuine user quote rejected! raw={raw_span:?} perturbed={perturbed:?} user={user_msg:?} decision={d:?}"
        );
        assert!(
            quote_supported(&d.fact.quote, &user_msg, QUOTE_MIN_CHARS),
            "seed={seed}: accepted quote not supported by user_msg"
        );
    }
}

#[test]
fn prop_ingest_turn_end_to_end_enforces_verbatim_quote_gate() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(20_000);
    let dir = tempdir()?;
    let store = UnifiedMemoryStore::open(dir.path(), false)?;
    let entities = EntityDossierEngine::new(store.clone());
    let extractor = UnifiedTurnExtractor::new(store.clone(), entities.clone());

    entities.upsert_entity(
        "ent-acme",
        "client",
        "Acme Corp",
        Some("h1"),
        Some("p1"),
        None,
        None,
        &[],
        false,
    )?;

    for i in 0..80u64 {
        let seed = base.wrapping_add(i);
        let mut rng = DetRng::new(seed);
        let (user_msg, user_clauses) = gen_user_message(&mut rng);
        let (assistant_msg, assistant_clauses) = gen_assistant_message(&mut rng);

        let bad_obs_quote = rng.choose(&assistant_clauses).clone();
        let bad_ent_quote = format!("Hallucinated budget $999{} for Acme Corp", i);
        let good_quote = perturb_valid_quote(&mut rng, &user_clauses[0]);
        let good_obs_text = format!("obs-good-{i}: {}", user_clauses[0]);
        let bad_obs_text = format!("obs-bad-{i}: {bad_obs_quote}");
        let good_ent_text = format!("ent-good-{i}: {}", user_clauses[0]);
        let bad_ent_text = format!("ent-bad-{i}: {bad_ent_quote}");

        let payload = json!({
            "observations": [
                {"kind": "user_directive", "priority": "high", "text": bad_obs_text, "quote": bad_obs_quote, "supersedes": ""},
                {"kind": "user_directive", "priority": "high", "text": good_obs_text, "quote": good_quote, "supersedes": ""}
            ],
            "entity_updates": [
                {
                    "entity_id": "ent-acme",
                    "kind": "client",
                    "name": "Acme Corp",
                    "autonomy_level": null,
                    "facts": [
                        {"category": "billing", "text": bad_ent_text, "quote": bad_ent_quote, "supersedes": null},
                        {"category": "billing", "text": format!("ent-short-{i}"), "quote": "ok", "supersedes": null},
                        {"category": "billing", "text": good_ent_text, "quote": good_quote, "supersedes": null}
                    ]
                }
            ]
        });

        let res = extractor.ingest_turn(
            &user_msg,
            IngestTurnOptions {
                assistant_text: &assistant_msg,
                profile_id: "p1",
                hub: Some("h1"),
                session_id: "s-prop",
                doc_date: Some("2026-12-08"),
                ts: Some(1_000.0 + i as f64),
                use_llm: false,
                candidate_payload: Some(&payload),
                ..Default::default()
            },
        );

        let stored_obs = res["observations_stored"]
            .as_array()
            .context("observations_stored")?;
        let refused_obs = res["observations_refused"]
            .as_array()
            .context("observations_refused")?;
        assert_eq!(
            stored_obs.len(),
            1,
            "seed={seed}: expected exactly 1 grounded observation stored, got {res}"
        );
        assert_eq!(stored_obs[0]["text"].as_str(), Some(good_obs_text.as_str()));
        assert_eq!(
            refused_obs.len(),
            1,
            "seed={seed}: expected assistant-sourced observation refused, got {res}"
        );
        assert_eq!(
            res["entity_facts_stored"].as_u64(),
            Some(1),
            "seed={seed}: expected exactly 1 grounded entity fact stored, got {res}"
        );
        assert_eq!(
            res["entity_facts_refused"]
                .as_array()
                .context("entity_facts_refused")?
                .len(),
            2,
            "seed={seed}: expected hallucinated + short entity facts refused, got {res}"
        );
    }

    // Verify zero ungrounded texts ever persisted in SQLite.
    let stored_facts = entities.list_facts("ent-acme", true);
    assert_eq!(stored_facts.len(), 80);
    for f in &stored_facts {
        let txt = f["text"].as_str().context("text")?;
        assert!(
            txt.starts_with("ent-good-"),
            "ungrounded entity fact leaked to DB: {txt}"
        );
    }
    Ok(())
}

// ============================================================================
// 2. do_not_contact one-way latch & owner-locked fields invariants
// ============================================================================

#[derive(Debug, Clone)]
struct LatchModel {
    autonomy: Option<String>,
    owner_locked_autonomy: bool,
    locked_doc: BTreeMap<String, Value>,
}

#[test]
fn prop_do_not_contact_one_way_latch_across_seeded_event_sequences() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(30_000);
    let autonomy_pool = [
        None,
        Some("full_auto"),
        Some("ask_first"),
        Some("notify_only"),
        Some("act_and_report"),
        Some("do_not_contact"),
        Some("allow_contact"),
        Some(""),
    ];
    let doc_keys = ["cap", "channel", "owner_note", "tier", "region"];

    for seq in 0..120u64 {
        let seed = base.wrapping_add(seq);
        let mut rng = DetRng::new(seed);

        let dir = tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store.clone());
        let extractor = UnifiedTurnExtractor::new(store.clone(), entities.clone());
        let consolidator = UnifiedConsolidator::new(store.clone(), entities.clone());

        let eid = format!("ent-latch-{seq}");
        let mut model = LatchModel {
            autonomy: None,
            owner_locked_autonomy: false,
            locked_doc: BTreeMap::new(),
        };

        // Initial seed creation.
        let init_auto = *rng.choose(&[
            None,
            Some("ask_first"),
            Some("full_auto"),
            Some("do_not_contact"),
        ]);
        let init_owner = rng.gen_bool(1, 3);
        entities.upsert_entity(
            &eid,
            "vendor",
            "LegacyPay Inc",
            Some("h1"),
            Some("p1"),
            init_auto,
            Some(&json!({"cap": 1000})),
            &[("legacypay".to_string(), "alias".to_string(), 0.9)],
            init_owner,
        )?;
        if let Some(a) = init_auto {
            model.autonomy = Some(a.to_string());
            if init_owner {
                model.owner_locked_autonomy = true;
            }
        }
        if init_owner {
            model.locked_doc.insert("cap".to_string(), json!(1000));
        }

        // Force do_not_contact latch to engage at an early step so every sequence exercises the latch heavily.
        let force_dnc_step = rng.gen_range(10);

        for step in 0..45usize {
            let op = if step == force_dnc_step {
                0
            } else {
                rng.gen_range(10)
            };

            match op {
                // Non-owner or owner upsert_entity with arbitrary autonomy, doc patch, rename, and alias merge.
                0..=5 => {
                    let by_owner = if step == force_dnc_step {
                        rng.gen_bool(1, 2)
                    } else {
                        // Make owner interventions rare (1 in 15) so non-owner attacks dominate.
                        rng.gen_bool(1, 15)
                    };
                    let req_auto = if step == force_dnc_step {
                        Some("do_not_contact")
                    } else {
                        *rng.choose(&autonomy_pool)
                    };

                    let key = *rng.choose(&doc_keys);
                    let val = json!(format!("v-{seq}-{step}"));
                    let patch = json!({ key: val });
                    let alias_list = vec![
                        (
                            format!("lp-handle-{}", rng.gen_range(6)),
                            "handle".to_string(),
                            0.8,
                        ),
                        (format!("reimport-alias-{step}"), "import".to_string(), 0.7),
                    ];
                    let name = *rng.choose(&[
                        "LegacyPay Inc",
                        "LegacyPay Global",
                        "LegacyPay (Re-imported)",
                    ]);

                    let was_dnc = model.autonomy.as_deref() == Some("do_not_contact");
                    let res = entities.upsert_entity(
                        &eid,
                        "vendor",
                        name,
                        Some("h1"),
                        Some("p1"),
                        req_auto,
                        Some(&patch),
                        &alias_list,
                        by_owner,
                    )?;

                    let blocked: Vec<&str> = res["locked_blocked"]
                        .as_array()
                        .context("locked_blocked")?
                        .iter()
                        .filter_map(|v| v.as_str())
                        .collect();

                    // Reference model transition for autonomy_level.
                    if let Some(new_a) = req_auto {
                        if was_dnc && new_a != "do_not_contact" && !by_owner {
                            assert!(
                                blocked.contains(&"autonomy_level(do_not_contact_latch)"),
                                "seed={seed} step={step}: DNC latch failed to record block for {new_a:?}: {res}"
                            );
                        } else if model.owner_locked_autonomy && !by_owner {
                            assert!(
                                blocked.contains(&"autonomy_level"),
                                "seed={seed} step={step}: owner lock failed to block autonomy change: {res}"
                            );
                        } else {
                            model.autonomy = Some(new_a.to_string());
                            if by_owner {
                                model.owner_locked_autonomy = true;
                            }
                        }
                    }

                    // Reference model transition for doc fields.
                    if model.locked_doc.contains_key(key) && !by_owner {
                        let expected_block = format!("doc.{key}");
                        assert!(
                            blocked.contains(&expected_block.as_str()),
                            "seed={seed} step={step}: owner-locked doc key {key} was not blocked: {res}"
                        );
                    } else if by_owner {
                        model.locked_doc.insert(key.to_string(), val);
                    }
                }
                // Non-privileged ingest_turn attempting to overwrite autonomy_level via candidate_payload.
                6..=7 => {
                    let req_auto = *rng.choose(&[
                        "full_auto",
                        "ask_first",
                        "act_and_report",
                        "do_not_contact",
                    ]);
                    let user_msg = format!(
                        "Update LegacyPay Inc routing policy step {step} with immediate effect."
                    );
                    let payload = json!({
                        "entity_updates": [{
                            "entity_id": eid,
                            "kind": "vendor",
                            "name": "LegacyPay Inc",
                            "autonomy_level": req_auto,
                            "facts": [{
                                "category": "autonomy",
                                "text": format!("Routing step {step}"),
                                "quote": user_msg,
                                "supersedes": null
                            }]
                        }]
                    });
                    let was_dnc = model.autonomy.as_deref() == Some("do_not_contact");
                    let res = extractor.ingest_turn(
                        &user_msg,
                        IngestTurnOptions {
                            profile_id: "p1",
                            hub: Some("h1"),
                            session_id: "s-latch",
                            doc_date: Some("2026-12-08"),
                            ts: Some(500.0 + step as f64),
                            use_llm: false,
                            candidate_payload: Some(&payload),
                            ..Default::default()
                        },
                    );
                    let blocked: Vec<&str> = res["locked_blocked"]
                        .as_array()
                        .context("locked_blocked")?
                        .iter()
                        .filter_map(|v| v.as_str())
                        .collect();
                    if was_dnc && req_auto != "do_not_contact" {
                        assert!(
                            blocked.contains(&"autonomy_level(do_not_contact_latch)"),
                            "seed={seed} step={step}: ingest_turn bypassed DNC latch! res={res}"
                        );
                    } else if !model.owner_locked_autonomy {
                        model.autonomy = Some(req_auto.to_string());
                    }
                }
                // Stale-timestamp fact write + entity consolidation (must never clear DNC or owner locks).
                8 => {
                    let quote = format!("LegacyPay note at stale step {step} verified");
                    let stale_ts = (step as f64) - 50.0;
                    let _ = entities.add_fact(
                        Some(&eid),
                        "contact",
                        &format!("Note {step}"),
                        &quote,
                        &quote,
                        "entity_fact",
                        "med",
                        Some("h1"),
                        "p1",
                        Some(stale_ts),
                        Some("2026-11-01"),
                        None,
                    );
                }
                _ => {
                    let _ = consolidator.consolidate_entities(10, false, "");
                }
            }

            // Assert live DB state matches reference model after EVERY step.
            let ent = entities.get_entity(&eid).context("entity")?;
            assert_eq!(
                ent.autonomy_level, model.autonomy,
                "seed={seed} step={step}: autonomy mismatch (expected {:?}, got {:?})",
                model.autonomy, ent.autonomy_level
            );
            if model.autonomy.as_deref() == Some("do_not_contact") {
                assert!(
                    ent.brief_md.contains("HARD GUARDRAIL: DO NOT CONTACT"),
                    "seed={seed} step={step}: DNC entity brief missing hard guardrail: {}",
                    ent.brief_md
                );
            }
            for (k, expected_v) in &model.locked_doc {
                assert_eq!(
                    ent.doc.get(k),
                    Some(expected_v),
                    "seed={seed} step={step}: owner-locked doc.{k} mutated! doc={}",
                    ent.doc
                );
            }
        }

        // Explicit positive-path check: privileged owner CAN lift do_not_contact, and non-owner
        // still cannot flip it afterward because owner action locks `autonomy_level`.
        entities.upsert_entity(
            &eid,
            "vendor",
            "LegacyPay Inc",
            Some("h1"),
            Some("p1"),
            Some("do_not_contact"),
            None,
            &[],
            false,
        )?;
        let owner_lift = entities.upsert_entity(
            &eid,
            "vendor",
            "LegacyPay Inc",
            Some("h1"),
            Some("p1"),
            Some("ask_first"),
            None,
            &[],
            true,
        )?;
        assert_eq!(owner_lift["autonomy_level"].as_str(), Some("ask_first"));
        let post_lift_non_owner = entities.upsert_entity(
            &eid,
            "vendor",
            "LegacyPay Inc",
            Some("h1"),
            Some("p1"),
            Some("full_auto"),
            None,
            &[],
            false,
        )?;
        assert_eq!(
            entities
                .get_entity(&eid)
                .context("entity")?
                .autonomy_level
                .as_deref(),
            Some("ask_first"),
            "seed={seed}: non-owner overwrote owner-lifted autonomy: {post_lift_non_owner}"
        );
    }
    Ok(())
}

// ============================================================================
// 3. #handle supersession, entity_as_of(ts) monotonicity & alias consistency
// ============================================================================

#[test]
fn prop_handle_supersession_and_pruning_invariants() {
    let base = seed_base().wrapping_add(40_000);
    let statuses = ["active", "superseded", "archived"];
    let kinds = ["user_directive", "user_profile", "work_state"];
    let prios = ["high", "med", "low"];

    for i in 0..300u64 {
        let seed = base.wrapping_add(i);
        let mut rng = DetRng::new(seed);

        // make_fact_handle properties on arbitrary IDs (empty, short, unicode, punctuation, long).
        let weird_ids = [
            String::new(),
            format!("x{}", i % 9),
            format!("obs-{}---###", seed),
            format!("한글-🚀-{}", i),
            format!("EF_{:016x}_EXTRA", rng.next_u64()),
        ];
        for wid in &weird_ids {
            let h1 = make_fact_handle(wid);
            let h2 = make_fact_handle(wid);
            assert_eq!(
                h1, h2,
                "seed={seed}: make_fact_handle non-deterministic for {wid:?}"
            );
            assert_eq!(
                h1.len(),
                REF_LEN,
                "seed={seed}: wrong handle len for {wid:?}: {h1:?}"
            );
            assert!(
                h1.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()),
                "seed={seed}: non-alnum-lower handle {h1:?} for {wid:?}"
            );
        }

        // Build seeded fact pool with distinct handles & mixed statuses.
        let count = 4 + rng.gen_range(16);
        let mut pool = Vec::with_capacity(count);
        let mut expected_active_by_handle: HashMap<String, String> = HashMap::new();
        for idx in 0..count {
            let id = format!("obs-{seed:08x}-{idx:02}");
            let explicit_handle = if rng.gen_bool(2, 3) {
                format!("h{:03x}{:02x}", (i as usize) & 0xfff, idx)
            } else {
                String::new()
            };
            let eff_handle = if explicit_handle.is_empty() {
                make_fact_handle(&id)
            } else {
                explicit_handle.to_ascii_lowercase()
            };
            let status = *rng.choose(&statuses);
            if status == "active" {
                expected_active_by_handle.insert(eff_handle.clone(), id.clone());
            }
            pool.push(CandidateFact {
                id,
                handle: explicit_handle,
                kind: (*rng.choose(&kinds)).to_string(),
                priority: (*rng.choose(&prios)).to_string(),
                text: format!("fact body {idx}"),
                quote: format!("verbatim user quote number {idx:03}"),
                date: format!("2026-11-{:02}", 1 + (idx % 28)),
                status: status.to_string(),
                ts: (idx as f64) * 10.0 + (rng.gen_range(5) as f64),
                source_doc_id: None,
                source_ref: String::new(),
                supersedes: None,
            });
        }

        // Construct a supersedes expression referencing a mix of active, inactive, repeated, mixed-case, and unknown handles.
        let mut expr_tokens = Vec::new();
        let mut wanted_handles = HashSet::new();
        let picks = 1 + rng.gen_range(6);
        for _ in 0..picks {
            if rng.gen_bool(3, 4) {
                let target = rng.choose(&pool);
                let h = if target.handle.is_empty() {
                    make_fact_handle(&target.id)
                } else {
                    target.handle.clone()
                };
                let cased = if rng.gen_bool(1, 2) {
                    h.to_ascii_uppercase()
                } else {
                    h.clone()
                };
                expr_tokens.push(format!("#{cased}"));
                if rng.gen_bool(1, 3) {
                    // Duplicate mention in different case.
                    expr_tokens.push(format!("#{}", h.to_ascii_lowercase()));
                }
                wanted_handles.insert(h.to_ascii_lowercase());
            } else {
                expr_tokens.push(format!("#nope{:04x}", rng.gen_range(0xffff)));
            }
        }
        let expr = format!("replaces {} and #a", expr_tokens.join(", "));
        let max_t = 1 + rng.gen_range(SUPERSEDE_MAX);
        let hits = resolve_supersedes(&pool, Some(&expr), max_t);

        assert!(
            hits.len() <= max_t,
            "seed={seed}: exceeded max_targets={max_t}"
        );
        let mut hit_ids = HashSet::new();
        for h in &hits {
            assert_eq!(
                h.status, "active",
                "seed={seed}: resolved non-active fact {h:?}"
            );
            assert!(
                hit_ids.insert(h.id.clone()),
                "seed={seed}: duplicate fact in hits"
            );
            let eff = if h.handle.is_empty() {
                make_fact_handle(&h.id)
            } else {
                h.handle.to_ascii_lowercase()
            };
            assert!(
                wanted_handles.contains(&eff),
                "seed={seed}: returned unrequested handle {eff} for expr={expr:?}"
            );
        }
        let expected_match_count = pool
            .iter()
            .filter(|f| {
                if f.status != "active" {
                    return false;
                }
                let eff = if f.handle.is_empty() {
                    make_fact_handle(&f.id)
                } else {
                    f.handle.to_ascii_lowercase()
                };
                wanted_handles.contains(&eff)
            })
            .count()
            .min(max_t);
        assert_eq!(
            hits.len(),
            expected_match_count,
            "seed={seed}: hit count mismatch for expr={expr:?}"
        );

        // No-handle or None expression always resolves empty.
        assert!(resolve_supersedes(&pool, None, SUPERSEDE_MAX).is_empty());
        assert!(resolve_supersedes(&pool, Some("no handles here #x"), SUPERSEDE_MAX).is_empty());

        // Archive-only pruning forms an exact disjoint partition of active facts respecting caps.
        let caps = HashMap::from([
            ("user_directive".to_string(), 2usize),
            ("user_profile".to_string(), 2usize),
            ("work_state".to_string(), 2usize),
        ]);
        let (kept, archived) = prune_facts(&pool, Some(&caps));
        let active_total = pool.iter().filter(|f| f.status == "active").count();
        assert_eq!(
            kept.len() + archived.len(),
            active_total,
            "seed={seed}: prune_facts dropped or duplicated active facts"
        );
        let kept_ids: HashSet<&str> = kept.iter().map(|f| f.id.as_str()).collect();
        let arch_ids: HashSet<&str> = archived.iter().map(|f| f.id.as_str()).collect();
        assert!(
            kept_ids.is_disjoint(&arch_ids),
            "seed={seed}: kept and archived overlap"
        );
        for kind in &kinds {
            let k_cnt = kept.iter().filter(|f| f.kind == *kind).count();
            assert!(
                k_cnt <= 2,
                "seed={seed}: kind={kind} exceeded cap 2 with {k_cnt}"
            );
        }
    }
}

#[test]
fn prop_ingest_turn_handle_supersession_end_to_end() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(45_000);
    for i in 0..40u64 {
        let seed = base.wrapping_add(i);
        let mut rng = DetRng::new(seed);
        let dir = tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store.clone());
        let extractor = UnifiedTurnExtractor::new(store.clone(), entities);

        let u1 = format!(
            "Always keep retry cap at {} attempts for batch workers.",
            2 + rng.gen_range(5)
        );
        let r1 = extractor.ingest_turn(
            &u1,
            IngestTurnOptions {
                profile_id: "p-sup",
                doc_date: Some("2026-12-01"),
                ts: Some(100.0),
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "user_directive",
                        "priority": "high",
                        "text": u1,
                        "quote": u1,
                        "supersedes": ""
                    }]
                })),
                ..Default::default()
            },
        );
        let h1 = r1["observations_stored"][0]["handle"]
            .as_str()
            .context("handle")?
            .to_string();

        // Turn 2 supersedes #h1 using mixed case.
        let u2 = format!(
            "Switch retry cap to {} attempts for all batch workers.",
            8 + rng.gen_range(5)
        );
        let sup_expr = if rng.gen_bool(1, 2) {
            format!("replaces #{}", h1.to_ascii_uppercase())
        } else {
            format!("#{h1}")
        };
        let r2 = extractor.ingest_turn(
            &u2,
            IngestTurnOptions {
                profile_id: "p-sup",
                doc_date: Some("2026-12-02"),
                ts: Some(200.0),
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "user_directive",
                        "priority": "high",
                        "text": u2,
                        "quote": u2,
                        "supersedes": sup_expr
                    }]
                })),
                ..Default::default()
            },
        );
        let sup_handles: Vec<&str> = r2["superseded_handles"]
            .as_array()
            .context("superseded_handles")?
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(
            sup_handles,
            vec![h1.as_str()],
            "seed={seed}: failed to supersede #{h1}: {r2}"
        );

        // Turn 3 referencing already-superseded #h1 must NOT supersede it a second time.
        let u3 = format!(
            "Also keep batch timeout at {} seconds across regions.",
            20 + rng.gen_range(40)
        );
        let r3 = extractor.ingest_turn(
            &u3,
            IngestTurnOptions {
                profile_id: "p-sup",
                doc_date: Some("2026-12-03"),
                ts: Some(300.0),
                candidate_payload: Some(&json!({
                    "observations": [{
                        "kind": "user_directive",
                        "priority": "high",
                        "text": u3,
                        "quote": u3,
                        "supersedes": format!("#{h1}")
                    }]
                })),
                ..Default::default()
            },
        );
        assert!(
            r3["superseded_handles"]
                .as_array()
                .context("superseded_handles")?
                .is_empty(),
            "seed={seed}: re-superseded inactive handle #{h1}: {r3}"
        );
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct FactSpec {
    ts: f64,
    text: String,
    quote: String,
    supersedes_idx: Option<usize>,
}

fn active_fact_ids_from_as_of(val: &Value) -> Vec<String> {
    val["active_facts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| f["id"].as_str().map(str::to_string))
        .collect()
}

#[test]
fn prop_cross_entity_supersession_isolation() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(48_000);
    for trial in 0..40u64 {
        let seed = base.wrapping_add(trial);
        let dir = tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store);
        entities.upsert_entity(
            "e-a",
            "client",
            "Apex Dental",
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[],
            false,
        )?;
        entities.upsert_entity(
            "e-b",
            "client",
            "Beta Dental",
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[],
            false,
        )?;

        let qa = format!("Apex Dental cap is ${}k per month verified", 10 + trial);
        let fa = entities.add_fact(
            Some("e-a"),
            "billing",
            &format!("a-{trial}"),
            &qa,
            &qa,
            "entity_fact",
            "high",
            Some("h1"),
            "p1",
            Some(100.0),
            Some("2026-12-01"),
            None,
        )?;
        let fa_id = fa["fact_id"].as_str().context("fact_id")?.to_string();

        let qb = format!("Beta Dental cap is ${}k per month verified", 20 + trial);
        let fb = entities.add_fact(
            Some("e-b"),
            "billing",
            &format!("b-{trial}"),
            &qb,
            &qb,
            "entity_fact",
            "high",
            Some("h1"),
            "p1",
            Some(200.0),
            Some("2026-12-02"),
            Some(&fa_id),
        )?;
        assert!(
            fb["superseded"]
                .as_array()
                .context("superseded")?
                .is_empty(),
            "seed={seed}: cross-entity add_fact superseded e-a's fact: {fb}"
        );
        let a_active = entities.list_facts("e-a", false);
        assert_eq!(
            a_active.len(),
            1,
            "seed={seed}: e-a active fact vanished after e-b write"
        );
        assert_eq!(a_active[0]["id"].as_str(), Some(fa_id.as_str()));
    }
    Ok(())
}

#[test]
fn prop_entity_as_of_monotonicity_and_no_future_leak() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(50_000);

    for trial in 0..100u64 {
        let seed = base.wrapping_add(trial);
        let mut rng = DetRng::new(seed);

        let dir = tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store);
        entities.upsert_entity(
            "e-main",
            "client",
            "Apex Dental",
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[],
            false,
        )?;

        // Ground-truth model of accepted facts: (id, ts, superseded_by_ts)
        let mut model_facts: Vec<(String, f64, Option<f64>)> = Vec::new();
        // Historical snapshots captured immediately after each timestamp completes: (probe_t, active_ids)
        let mut frozen_snapshots: Vec<(f64, Vec<String>)> = Vec::new();
        let mut cur_ts = 100.0;

        let n_events = 10 + rng.gen_range(10);
        for step in 0..n_events {
            // Advance time strictly by 10..40 so every step defines a clean frontier.
            cur_ts += (10 + rng.gen_range(30)) as f64;

            // (1) Probe a stale-timestamp supersession attempt against a random existing fact:
            //     MUST be rejected with monotonic-ts-violation and leave DB untouched.
            if !model_facts.is_empty() && rng.gen_bool(1, 2) {
                let target = rng.choose(&model_facts).clone();
                let stale_ts = target.1 - (1.0 + rng.gen_range(20) as f64);
                let quote = format!("Stale overwrite attempt for step {step} on Apex Dental");
                let r_stale = entities.add_fact(
                    Some("e-main"),
                    "billing",
                    &format!("stale-{trial}-{step}"),
                    &quote,
                    &quote,
                    "entity_fact",
                    "high",
                    Some("h1"),
                    "p1",
                    Some(stale_ts),
                    Some("2026-11-01"),
                    Some(&target.0),
                )?;
                assert_eq!(
                    r_stale["ok"].as_bool(),
                    Some(false),
                    "seed={seed} step={step}: stale supersession succeeded! {r_stale}"
                );
                assert_eq!(
                    r_stale["reason"].as_str(),
                    Some("monotonic-ts-violation"),
                    "seed={seed} step={step}: wrong stale rejection reason: {r_stale}"
                );
            }

            // (2) Valid write on e-main: optionally supersede an active OR already-superseded prior fact.
            let sup_target_idx = if !model_facts.is_empty() && rng.gen_bool(2, 3) {
                Some(rng.gen_range(model_facts.len()))
            } else {
                None
            };
            let sup_id = sup_target_idx.map(|idx| model_facts[idx].0.clone());
            let quote = format!("Apex Dental verified budget update step {step} seed {trial}");
            let res = entities.add_fact(
                Some("e-main"),
                "billing",
                &format!("fact-{trial}-{step}"),
                &quote,
                &quote,
                "entity_fact",
                "high",
                Some("h1"),
                "p1",
                Some(cur_ts),
                Some("2026-12-08"),
                sup_id.as_deref(),
            )?;
            assert_eq!(
                res["ok"].as_bool(),
                Some(true),
                "seed={seed} step={step}: add_fact failed: {res}"
            );
            let new_id = res["fact_id"].as_str().context("fact_id")?.to_string();

            if let Some(tidx) = sup_target_idx {
                if model_facts[tidx].2.is_none() {
                    // Active fact becomes superseded at cur_ts.
                    model_facts[tidx].2 = Some(cur_ts);
                    assert_eq!(
                        res["superseded"].as_array().context("superseded")?.len(),
                        1,
                        "seed={seed} step={step}: expected active target to be superseded"
                    );
                } else {
                    // Already-superseded fact must keep its original superseder so history is immutable!
                    assert!(
                        res["superseded"]
                            .as_array()
                            .context("superseded")?
                            .is_empty(),
                        "seed={seed} step={step}: re-superseded an already-superseded fact! {res}"
                    );
                }
            }
            model_facts.push((new_id, cur_ts, None));

            // (3) Every previously frozen historical snapshot (at probe_t < cur_ts) MUST remain
            //     byte-for-byte identical — future writes MUST NEVER leak into past queries!
            for (probe_t, expected_ids) in &frozen_snapshots {
                let got = entities.entity_as_of("e-main", *probe_t);
                let got_ids = active_fact_ids_from_as_of(&got);
                assert_eq!(
                    &got_ids, expected_ids,
                    "seed={seed} step={step}: future write at ts={cur_ts} mutated historical entity_as_of({probe_t})!"
                );
                for f in got["active_facts"].as_array().context("active_facts")? {
                    let fts = f["ts"].as_f64().context("ts")?;
                    assert!(
                        fts <= *probe_t,
                        "seed={seed}: future fact ts={fts} leaked into entity_as_of({probe_t})"
                    );
                }
            }

            // (4) Current frontier snapshot must match ground-truth temporal model exactly.
            let probe_now = cur_ts + 0.5;
            let snap_now = entities.entity_as_of("e-main", probe_now);
            let got_now = active_fact_ids_from_as_of(&snap_now);
            let mut expected_now: Vec<(f64, String)> = model_facts
                .iter()
                .filter(|(_, created, sup_ts)| {
                    *created <= probe_now && sup_ts.is_none_or(|st| st > probe_now)
                })
                .map(|(id, created, _)| (*created, id.clone()))
                .collect();
            expected_now.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let expected_ids: Vec<String> = expected_now.into_iter().map(|(_, id)| id).collect();
            assert_eq!(
                got_now, expected_ids,
                "seed={seed} step={step}: entity_as_of({probe_now}) disagreed with reference model"
            );
            frozen_snapshots.push((probe_now, expected_ids));
        }

        // Before the first write, entity_as_of must return zero facts.
        let before_all = entities.entity_as_of("e-main", 50.0);
        assert!(
            active_fact_ids_from_as_of(&before_all).is_empty(),
            "seed={seed}: facts leaked before earliest write"
        );
    }
    Ok(())
}

#[test]
fn prop_entity_as_of_insert_order_determinism() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(55_000);

    for trial in 0..80u64 {
        let seed = base.wrapping_add(trial);
        let mut rng = DetRng::new(seed);

        let m = 8 + rng.gen_range(8);
        let mut specs: Vec<FactSpec> = Vec::with_capacity(m);
        for idx in 0..m {
            // Deliberately introduce timestamp ties (pairs sharing identical ts) to exercise tie-breaking.
            let bucket = (idx / 2) as f64;
            let ts = 1_000.0 + bucket * 50.0;
            let supersedes_idx = if idx >= 2 && rng.gen_bool(1, 3) {
                let cand = rng.gen_range(idx);
                let already_taken = specs.iter().any(|s| s.supersedes_idx == Some(cand));
                if !already_taken && specs[cand].ts <= ts {
                    Some(cand)
                } else {
                    None
                }
            } else {
                None
            };
            let quote = format!("Deterministic order test fact {trial}-{idx} verified verbatim");
            specs.push(FactSpec {
                ts,
                text: format!("ord-fact-{trial}-{idx}"),
                quote,
                supersedes_idx,
            });
        }

        let make_topo_order = |rng: &mut DetRng| -> Vec<usize> {
            let mut placed = vec![false; m];
            let mut order = Vec::with_capacity(m);
            while order.len() < m {
                let mut ready: Vec<usize> = (0..m)
                    .filter(|&k| !placed[k] && specs[k].supersedes_idx.is_none_or(|p| placed[p]))
                    .collect();
                rng.shuffle(&mut ready);
                let pick = ready[0];
                placed[pick] = true;
                order.push(pick);
            }
            order
        };

        let order_a = make_topo_order(&mut rng);
        let order_b = make_topo_order(&mut rng);

        let replay = |order: &[usize]| -> anyhow::Result<(EntityDossierEngine, tempfile::TempDir)> {
            let d = tempdir()?;
            let s = UnifiedMemoryStore::open(d.path(), false)?;
            let eng = EntityDossierEngine::new(s);
            eng.upsert_entity(
                "e-ord",
                "project",
                "OrderTest",
                Some("h1"),
                Some("p1"),
                None,
                None,
                &[],
                false,
            )?;
            let mut idx_to_id: HashMap<usize, String> = HashMap::new();
            for &k in order {
                let sp = &specs[k];
                let sup_fid = sp.supersedes_idx.map(|p| idx_to_id[&p].as_str());
                let r = eng.add_fact(
                    Some("e-ord"),
                    "scope",
                    &sp.text,
                    &sp.quote,
                    &sp.quote,
                    "entity_fact",
                    "med",
                    Some("h1"),
                    "p1",
                    Some(sp.ts),
                    Some("2026-12-08"),
                    sup_fid,
                )?;
                assert_eq!(
                    r["ok"].as_bool(),
                    Some(true),
                    "seed={seed}: replay add_fact failed: {r}"
                );
                idx_to_id.insert(k, r["fact_id"].as_str().context("fact_id")?.to_string());
            }
            Ok((eng, d))
        };

        let (eng_a, _da) = replay(&order_a)?;
        let (eng_b, _db) = replay(&order_b)?;

        let mut probes: Vec<f64> = vec![900.0, 1_500.0];
        for sp in &specs {
            probes.push(sp.ts - 1.0);
            probes.push(sp.ts);
            probes.push(sp.ts + 1.0);
        }
        for t in probes {
            let va = eng_a.entity_as_of("e-ord", t)["active_facts"].clone();
            let vb = eng_b.entity_as_of("e-ord", t)["active_facts"].clone();
            assert_eq!(
                va, vb,
                "seed={seed}: entity_as_of({t}) depended on insertion order!\norder_a={order_a:?}\norder_b={order_b:?}\na={va}\nb={vb}"
            );
        }
    }
    Ok(())
}

#[test]
fn prop_alias_resolution_rename_ambiguity_and_hub_isolation() -> anyhow::Result<()> {
    let base = seed_base().wrapping_add(60_000);

    for trial in 0..80u64 {
        let seed = base.wrapping_add(trial);
        let mut rng = DetRng::new(seed);
        let dir = tempdir()?;
        let store = UnifiedMemoryStore::open(dir.path(), false)?;
        let entities = EntityDossierEngine::new(store);

        let shared_alias = format!("sharedhandle{}", trial);
        let uniq_a1 = format!("alphaone{}", rng.gen_range(10000));
        let uniq_a2 = format!("alphatwo{}", rng.gen_range(10000));
        let uniq_b = format!("betaonly{}", rng.gen_range(10000));
        let h2_only = format!("vaultsecret{}", rng.gen_range(10000));

        // Entity A in h1 with unique alias + shared alias, then renamed with a new unique alias.
        entities.upsert_entity(
            "e-a",
            "person",
            &format!("Alice {uniq_a1}"),
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[
                (uniq_a1.clone(), "handle".to_string(), 1.0),
                (shared_alias.clone(), "nickname".to_string(), 0.9),
            ],
            false,
        )?;
        entities.upsert_entity(
            "e-a",
            "person",
            &format!("Alice {uniq_a2}"),
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[(uniq_a2.clone(), "handle".to_string(), 1.0)],
            false,
        )?;

        // Entity B in h1 shares `shared_alias`, has unique `uniq_b`.
        entities.upsert_entity(
            "e-b",
            "person",
            &format!("Bob {uniq_b}"),
            Some("h1"),
            Some("p1"),
            None,
            None,
            &[
                (uniq_b.clone(), "handle".to_string(), 1.0),
                (shared_alias.clone(), "nickname".to_string(), 0.9),
            ],
            false,
        )?;

        // Entity C in hub h2 must never leak into h1 queries.
        entities.upsert_entity(
            "e-c",
            "client",
            &format!("Corp {h2_only}"),
            Some("h2"),
            Some("p2"),
            None,
            None,
            &[(h2_only.clone(), "handle".to_string(), 1.0)],
            false,
        )?;

        // Both old and renamed unique aliases resolve consistently to e-a.
        let m_old = entities.match_text(&format!("Ping {uniq_a1} about deploy"), Some("h1"), None);
        let m_new = entities.match_text(&format!("Ping {uniq_a2} about deploy"), Some("h1"), None);
        assert_eq!(
            m_old.len(),
            1,
            "seed={seed}: old alias did not resolve to e-a"
        );
        assert_eq!(m_old[0].id, "e-a");
        assert_eq!(
            m_new.len(),
            1,
            "seed={seed}: renamed alias did not resolve to e-a"
        );
        assert_eq!(m_new[0].id, "e-a");

        // Ambiguous alias shared by e-a and e-b MUST be refused (returns empty).
        let m_amb =
            entities.match_text(&format!("Ask {shared_alias} for invoice"), Some("h1"), None);
        assert!(
            m_amb.is_empty(),
            "seed={seed}: ambiguous alias {shared_alias} was not refused: {m_amb:?}"
        );

        // Hub privacy wall: h2 entity never matches under h1, DOES match under h2.
        assert!(
            entities
                .match_text(&format!("Check {h2_only} status"), Some("h1"), None)
                .is_empty(),
            "seed={seed}: h2 entity leaked into h1 match"
        );
        let m_h2 = entities.match_text(&format!("Check {h2_only} status"), Some("h2"), None);
        assert_eq!(
            m_h2.len(),
            1,
            "seed={seed}: h2 entity failed to match in own hub"
        );
        assert_eq!(m_h2[0].id, "e-c");
    }
    Ok(())
}
