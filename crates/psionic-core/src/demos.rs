//! Pure-Rust Synthetic Company Demo Builders (Kestrel Systems & SignalCraft Creative).

use anyhow::Result;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

use crate::compaction::BriefOptions;
use crate::hooks::DemoArtifacts;
use crate::ingest::IngestTurnOptions;
use crate::retrieval::{RecallOptions, UnifiedMemoryEngine};
use crate::store::DocInput;

fn sorted_files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some(ext))
        .collect();
    files.sort();
    files
}

fn str_vec(v: Option<&Value>) -> Vec<String> {
    v.and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str().map(|z| z.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// Build the Kestrel Systems (Coding Company) unified `psionic.db` from `examples/coding_company/`.
pub fn build_coding_company(
    example_root: &Path,
    vault_dir: &Path,
    artifacts: &dyn DemoArtifacts,
) -> Result<Value> {
    let eng = UnifiedMemoryEngine::open(vault_dir, None, true)?;

    // 1. Shared owner-core profile
    eng.store.upsert_profile(
        "owner-core",
        "Kestrel Engineering Core",
        "core",
        None,
        "Universal engineering security, provenance, and reliability guardrails.",
        &[],
        &[],
        &[],
        &[],
        &[],
        &json!({}),
        &[
            "Never commit secrets, API keys, or customer PII.".to_string(),
            "Official postmortems in incidents/ govern incident counts; chat threads do not."
                .to_string(),
            "Newer accepted ADRs supersede older ADRs; never delete historical decisions."
                .to_string(),
        ],
        &json!({"schema_version": "1.0", "routing_rules": []}),
        "",
        None,
    )?;

    // 2. Load 3 isolated design/product/video slices
    for jf in sorted_files(&example_root.join("design_system"), "json") {
        let d: Value = serde_json::from_str(&fs::read_to_string(&jf)?)?;
        let pid = d["profile_id"].as_str().unwrap_or("");
        let name = d["display_name"].as_str().unwrap_or(pid);
        let kind = d["kind"].as_str().unwrap_or("web_product");
        let desc = d["description"].as_str().unwrap_or("");
        eng.store.upsert_profile(
            pid,
            name,
            kind,
            None,
            desc,
            &["owner-core".to_string()],
            &[],
            &[],
            &str_vec(d.get("brand_aliases")),
            &str_vec(d.get("routing_keywords")),
            d.get("tokens").unwrap_or(&json!({})),
            &str_vec(d.get("guardrails")),
            &json!({"schema_version": "1.0", "routing_rules": d.get("routing_rules").cloned().unwrap_or(json!([]))}),
            &format!("# {name}\n{desc}"),
            None,
        )?;
    }

    // 3. Ingest team charter, taxonomy, ADRs, and look-alike SEV postmortems
    for (sub, stype) in [
        ("memory", "taxonomy"),
        ("team", "charter"),
        ("adrs", "adr"),
        ("incidents", "postmortem"),
    ] {
        for md in sorted_files(&example_root.join(sub), "md") {
            let txt = fs::read_to_string(&md)?;
            let mut doc_date = "2026-11-15".to_string();
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("- **Date:**") {
                    let s: String = rest.trim().chars().take(10).collect();
                    if !s.is_empty() {
                        doc_date = s;
                    }
                }
            }
            let stem = md.file_stem().and_then(|s| s.to_str()).unwrap_or("doc");
            eng.store.add_doc(
                &DocInput {
                    doc_id: format!("{stype}-{stem}"),
                    content: txt,
                    title: stem.to_string(),
                    profile_id: "kestrel-console".to_string(),
                    hub: None,
                    source_type: stype.to_string(),
                    channel: sub.to_string(),
                    doc_date: Some(doc_date),
                    author: String::new(),
                    meta: json!({}),
                    blob_ref: None,
                },
                true,
                None,
            )?;
        }
    }

    // 4. Site memory pages
    for sm in sorted_files(&example_root.join("site_memory"), "md") {
        let host = sm.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        for line in fs::read_to_string(&sm)?.lines() {
            if let Some(rest) = line.trim().strip_prefix("- ") {
                eng.store
                    .upsert_site_note(host, rest, None, "kestrel-console", "seed")?;
            }
        }
    }

    // 5. Seed owner-locked Entity Dossiers
    let charter_txt = fs::read_to_string(example_root.join("team/CHARTER.md"))?;
    eng.entities.upsert_entity(
        "ent-helios-bank",
        "client",
        "Helios Bank",
        None,
        Some("kestrel-console"),
        Some("ask_first"),
        Some(&json!({"sla_p99_ms": 120, "region": "eu-west-1", "blocked_actions": ["unapproved_flag_flip"]})),
        &[
            ("helios".to_string(), "org".to_string(), 0.9),
            ("heliosbank.com".to_string(), "domain".to_string(), 1.0),
        ],
        true,
    )?;
    eng.entities.add_fact(
        Some("ent-helios-bank"),
        "autonomy",
        "Helios Bank requires explicit VP approval before toggling any production feature flag.",
        "Helios Bank requires ask_first before any config or feature flag change",
        &charter_txt,
        "entity_fact",
        "high",
        None,
        "kestrel-console",
        None,
        Some("2026-11-01"),
        None,
    )?;

    eng.entities.upsert_entity(
        "ent-legacypay",
        "vendor",
        "LegacyPay",
        None,
        Some("kestrel-console"),
        Some("do_not_contact"),
        Some(&json!({"reason": "active contract dispute"})),
        &[("legacypay.io".to_string(), "domain".to_string(), 1.0)],
        true,
    )?;
    eng.entities.add_fact(
        Some("ent-legacypay"),
        "autonomy",
        "Never contact LegacyPay due to active legal contract dispute.",
        "Former billing vendor `LegacyPay` is strictly `do_not_contact` due to active contract dispute",
        &charter_txt,
        "entity_fact",
        "high",
        None,
        "kestrel-console",
        None,
        Some("2026-11-01"),
        None,
    )?;

    eng.entities.upsert_entity(
        "ent-core-platform",
        "team",
        "Core Platform",
        None,
        Some("kestrel-console"),
        Some("act_and_report"),
        None,
        &[
            ("@maya".to_string(), "handle".to_string(), 0.95),
            ("@devon".to_string(), "handle".to_string(), 0.95),
        ],
        true,
    )?;

    // 6. Seed live tickets
    eng.store.upsert_ticket(
        "T-801",
        "PASETO v4.local migration & Helios Bank canary",
        "in_progress",
        "@maya",
        "kestrel-console",
        None,
        "",
        "p1",
        "v3b",
        "2026-12-12",
        &["ADR-014".to_string(), "PR #1490".to_string()],
        "Staging passing; awaiting Helios Bank approval",
    )?;
    eng.store.upsert_ticket(
        "T-814",
        "SEV-209 CoreDNS NodeLocal DNSCache rollout",
        "done",
        "@carlos",
        "kestrel-console",
        None,
        "",
        "p1",
        "v1",
        "",
        &["SEV-209".to_string()],
        "p99 back to 38ms on eu-west-1",
    )?;
    eng.store.upsert_ticket(
        "T-822",
        "SEV-211 Webhook decorrelated jitter + DLQ breaker",
        "done",
        "@devon",
        "kestrel-console",
        None,
        "",
        "p1",
        "PR #1482",
        "",
        &["SEV-211".to_string(), "PR #1482".to_string()],
        "",
    )?;
    eng.store.upsert_ticket(
        "T-830",
        "Legacy RS256 migration blog post",
        "cancelled",
        "@priya",
        "kestrel-docs",
        None,
        "",
        "p2",
        "",
        "",
        &[],
        "Cancelled after ADR-014 hard cutoff decision",
    )?;
    eng.store.upsert_ticket(
        "T-835",
        "16:9 PASETO + Console Launch Video",
        "open",
        "@priya",
        "kestrel-launch-video",
        None,
        "",
        "p2",
        "",
        "2026-12-14",
        &[
            "kestrel-console".to_string(),
            "kestrel-launch-video".to_string(),
        ],
        "",
    )?;

    // 7. Replay 30-day engineering timeline
    let raw_turns = fs::read_to_string(example_root.join("channels/eng-timeline-30d.jsonl"))?;
    for (idx, line) in raw_turns
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        let t: Value = serde_json::from_str(line)?;
        eng.on_turn_end(
            t["user"].as_str().unwrap_or(""),
            IngestTurnOptions {
                assistant_text: t["assistant"].as_str().unwrap_or(""),
                profile_id: t["profile"].as_str().unwrap_or("kestrel-console"),
                channel: t["channel"].as_str().unwrap_or(""),
                session_id: &format!("eng-{idx:02}"),
                doc_date: t["date"].as_str(),
                ..Default::default()
            },
        );
    }

    // 8. Consolidate & materialize 14-day brief + Whiteboard HTML
    let consol = eng.consolidate(false, None);
    let brief = eng.compaction.get_brief(
        "eng-lead-session",
        BriefOptions {
            profile_id: "kestrel-console",
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    fs::write(
        vault_dir.join("14d-brief.md"),
        brief["brief"].as_str().unwrap_or(""),
    )?;
    let cloud_path = vault_dir.join("kestrel-memory-cloud.html");
    artifacts.render_whiteboard(
        &eng.store,
        &cloud_path,
        "Kestrel Systems (Coding Co) — Visual Memory Whiteboard",
    )?;

    let r_console = eng.speed_1_turn_recall(
        "demo-1",
        "Build a billing modal for Helios Bank in kestrel console",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let r_docs = eng.speed_1_turn_recall(
        "demo-2",
        "Update PASETO curl guide on kestrel docs portal",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let r_compose = eng.speed_1_turn_recall(
        "demo-3",
        "Edit 16:9 launch film showing the kestrel console dashboard billing modal",
        RecallOptions {
            workspace_tags: &["video".to_string(), "ui".to_string()],
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );

    Ok(json!({
        "company": "Kestrel Systems (Coding Company)",
        "vault_dir": vault_dir.to_string_lossy(),
        "db_stats": eng.store.stats(),
        "consolidation": consol,
        "brief_chars": brief["chars"],
        "brief_under_5000_tokens": brief["under_5000_tokens"],
        "brief_elapsed_ms": brief["elapsed_ms"],
        "routing_checks": {
            "console_prompt": r_console["routing"]["primary_profile"],
            "docs_prompt": r_docs["routing"]["primary_profile"],
            "compose_prompt": {
                "primary": r_compose["routing"]["primary_profile"],
                "compose": r_compose["routing"]["compose"],
            },
        },
        "cloud_html": cloud_path.to_string_lossy(),
    }))
}

/// Build the SignalCraft Creative (Ad Agency) unified `psionic.db` from `examples/marketing_agency/`.
pub fn build_marketing_agency(
    example_root: &Path,
    vault_dir: &Path,
    artifacts: &dyn DemoArtifacts,
) -> Result<Value> {
    let eng = UnifiedMemoryEngine::open(vault_dir, None, true)?;

    // 1. Agency core
    let guardrails: Vec<String> =
        fs::read_to_string(example_root.join("agency_core/GUARDRAILS.md"))?
            .lines()
            .filter_map(|ln| ln.trim().strip_prefix("- ").map(|s| s.to_string()))
            .collect();
    eng.store.upsert_profile(
        "owner-core",
        "SignalCraft Agency Core",
        "core",
        None,
        "Universal creative performance, contrast, loudness, and real-face provenance standards.",
        &[],
        &[],
        &[],
        &[],
        &[],
        &json!({}),
        &guardrails,
        &json!({"schema_version": "1.0", "routing_rules": []}),
        "",
        None,
    )?;
    eng.store.add_doc(
        &DocInput {
            doc_id: "agency-taxonomy".to_string(),
            content: fs::read_to_string(example_root.join("agency_core/TAXONOMY.md"))?,
            title: "SignalCraft Agency Memory Taxonomy".to_string(),
            profile_id: "owner-core".to_string(),
            hub: None,
            source_type: "taxonomy".to_string(),
            channel: String::new(),
            doc_date: Some("2026-11-01".to_string()),
            author: String::new(),
            meta: json!({}),
            blob_ref: None,
        },
        true,
        None,
    )?;

    // 2. Load 4 isolated client workspaces
    for slug in [
        "apex-dental",
        "volt-athletics",
        "harbor-wealth",
        "nova-skincare",
    ] {
        let cdir = example_root.join("clients").join(slug);
        let vt: Value =
            serde_json::from_str(&fs::read_to_string(cdir.join("visual_tokens.json"))?)?;
        let offer_md = fs::read_to_string(cdir.join("OFFER.md"))?;
        let pid = vt["profile_id"].as_str().unwrap_or(slug);
        let name = vt["display_name"].as_str().unwrap_or(slug);
        let kind = vt["kind"].as_str().unwrap_or("client");
        let desc = vt["description"].as_str().unwrap_or("");
        eng.store.upsert_profile(
            pid,
            name,
            kind,
            None,
            desc,
            &["owner-core".to_string()],
            &[],
            &[],
            &str_vec(vt.get("brand_aliases")),
            &str_vec(vt.get("routing_keywords")),
            vt.get("tokens").unwrap_or(&json!({})),
            &str_vec(vt.get("guardrails")),
            &json!({"schema_version": "1.0", "routing_rules": vt.get("routing_rules").cloned().unwrap_or(json!([]))}),
            &offer_md,
            None,
        )?;
        eng.store.add_doc(
            &DocInput {
                doc_id: format!("offer-{slug}"),
                content: offer_md,
                title: format!("{name} — OFFER.md"),
                profile_id: slug.to_string(),
                hub: None,
                source_type: "offer".to_string(),
                channel: slug.to_string(),
                doc_date: Some("2026-11-01".to_string()),
                author: String::new(),
                meta: json!({}),
                blob_ref: None,
            },
            true,
            None,
        )?;
    }

    // 3. Retired vs active visual items
    eng.store.upsert_visual_item(
        "volt-v1-green",
        "volt-athletics",
        None,
        "image",
        "static_ad",
        "reference",
        "REJECTED",
        "RETIRED neon green #22C55E Volt ad layout (superseded by crimson #E11D48 on 2026-11-20).",
        "",
        "2026-11-15",
        "seed",
        false,
        true,
        Some("volt-v2-crimson"),
        Some("Brand shifted Q4/2027 palette from neon green #22C55E to crimson #E11D48."),
        None,
        &[],
        &json!({}),
    )?;
    eng.store.upsert_visual_item(
        "volt-v2-crimson",
        "volt-athletics",
        None,
        "image",
        "static_ad",
        "reference",
        "APPROVED",
        "Active Volt Athletics obsidian #09090B + crimson #E11D48 dimensional electrolyte static poster.",
        "",
        "2026-11-20",
        "seed",
        true,
        false,
        None,
        None,
        None,
        &[],
        &json!({}),
    )?;
    eng.store.upsert_visual_item(
        "apex-v1-teal-static",
        "apex-dental",
        None,
        "image",
        "static_ad",
        "reference",
        "APPROVED",
        "Active Apex Dental light clinical #F8FAFC + teal #0D9488 4:5 implant consultation static with disclaimer.",
        "",
        "2026-11-18",
        "seed",
        true,
        false,
        None,
        None,
        None,
        &[],
        &json!({}),
    )?;
    eng.store.upsert_visual_item(
        "nova-v1-real-ugc",
        "nova-skincare",
        None,
        "face_anchor",
        "ugc_reel",
        "reference",
        "APPROVED",
        "Verified real creator bathroom-mirror iPhone footage for Nova Ceramide Serum (zero AI smoothing).",
        "",
        "2026-12-01",
        "seed",
        true,
        false,
        None,
        None,
        None,
        &[],
        &json!({"camera_frame_source": "real_iphone", "ai_generated": false}),
    )?;

    // 4. Owner-locked Client & Vendor Dossiers
    let apex_offer = fs::read_to_string(example_root.join("clients/apex-dental/OFFER.md"))?;
    eng.entities.upsert_entity(
        "ent-apex-dental",
        "client",
        "Apex Dental Group",
        None,
        Some("apex-dental"),
        Some("ask_first"),
        Some(&json!({"monthly_cap_usd": 28000, "compliance": "HIPAA"})),
        &[
            ("apex dental".to_string(), "org".to_string(), 1.0),
            ("apexdental.example".to_string(), "domain".to_string(), 1.0),
        ],
        true,
    )?;
    let r_old = eng.entities.add_fact(
        Some("ent-apex-dental"),
        "billing",
        "Apex Dental monthly spend cap is $18,000/mo.",
        "Updated 2026-11-24 from $18,000/mo",
        &apex_offer,
        "entity_fact",
        "high",
        None,
        "apex-dental",
        Some(1762732800.0),
        Some("2026-11-10"),
        None,
    )?;
    eng.entities.add_fact(
        Some("ent-apex-dental"),
        "billing",
        "Apex Dental monthly spend cap increased to $28,000/mo after Q4 CPL hit $34.",
        "to **$28,000/mo** after Q4 implant CPL hit $34",
        &apex_offer,
        "entity_fact",
        "high",
        None,
        "apex-dental",
        Some(1763942400.0),
        Some("2026-11-24"),
        r_old["fact_id"].as_str(),
    )?;

    eng.entities.upsert_entity(
        "ent-volt-athletics",
        "client",
        "Volt Athletics",
        None,
        Some("volt-athletics"),
        Some("full_auto"),
        Some(&json!({"daily_test_cap_usd": 600})),
        &[
            ("volt".to_string(), "org".to_string(), 0.9),
            (
                "voltathletics.example".to_string(),
                "domain".to_string(),
                1.0,
            ),
        ],
        true,
    )?;

    let harbor_offer = fs::read_to_string(example_root.join("clients/harbor-wealth/OFFER.md"))?;
    eng.entities.upsert_entity(
        "ent-harbor-wealth",
        "client",
        "Harbor Wealth Advisory",
        None,
        Some("harbor-wealth"),
        Some("ask_first"),
        Some(&json!({"compliance": "SEC Marketing Rule"})),
        &[("harbor wealth".to_string(), "org".to_string(), 1.0)],
        true,
    )?;
    eng.entities.upsert_entity(
        "ent-vanguardmedia",
        "vendor",
        "VanguardMedia",
        None,
        Some("harbor-wealth"),
        Some("do_not_contact"),
        None,
        &[(
            "vanguardmedia.example".to_string(),
            "domain".to_string(),
            1.0,
        )],
        true,
    )?;
    eng.entities.add_fact(
        Some("ent-vanguardmedia"),
        "autonomy",
        "Former media buying contractor VanguardMedia is strictly do_not_contact.",
        "Former media buying contractor `VanguardMedia` is strictly `do_not_contact`",
        &harbor_offer,
        "entity_fact",
        "high",
        None,
        "harbor-wealth",
        None,
        Some("2026-11-01"),
        None,
    )?;

    eng.entities.upsert_entity(
        "ent-nova-skincare",
        "client",
        "Nova Skincare",
        None,
        Some("nova-skincare"),
        Some("act_and_report"),
        None,
        &[("nova skincare".to_string(), "org".to_string(), 1.0)],
        true,
    )?;

    // 5. Ad Platform site memory
    for sm in sorted_files(&example_root.join("creative_ops/site_memory"), "md") {
        let host = sm.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        for line in fs::read_to_string(&sm)?.lines() {
            if let Some(rest) = line.trim().strip_prefix("- ") {
                eng.store
                    .upsert_site_note(host, rest, None, "owner-core", "seed")?;
            }
        }
    }

    // 6. Seed creative production tickets
    eng.store.upsert_ticket(
        "T-402",
        "Volt Athletics Crimson 9:16 Reels Batch v3",
        "done",
        "@alex",
        "volt-athletics",
        None,
        "",
        "p1",
        "v3",
        "",
        &["volt-v2-crimson".to_string(), "CBO-600".to_string()],
        "Live in Meta testing CBO at $600/day",
    )?;
    eng.store.upsert_ticket(
        "T-405",
        "Volt Athletics Legacy Neon-Green Static Pack",
        "rejected",
        "@alex",
        "volt-athletics",
        None,
        "",
        "p2",
        "",
        "",
        &[],
        "Rejected: neon green #22C55E retired 2026-11-20",
    )?;
    eng.store.upsert_ticket(
        "T-406",
        "Apex Dental Q1 4:5 Implant Consultation Statics",
        "review",
        "@elena",
        "apex-dental",
        None,
        "",
        "p1",
        "v2",
        "2026-12-09",
        &["apex-v1-teal-static".to_string()],
        "Awaiting clinic director HIPAA approval",
    )?;
    eng.store.upsert_ticket(
        "T-408",
        "Nova Skincare TikTok Real-Creator UGC Batch #12",
        "in_progress",
        "@sam",
        "nova-skincare",
        None,
        "",
        "p1",
        "v1",
        "2026-12-10",
        &["nova-v1-real-ugc".to_string()],
        "3 real iPhone creators verified; editing captions",
    )?;

    // 7. Replay 30-day multi-client feedback log
    let raw_turns =
        fs::read_to_string(example_root.join("creative_ops/client-feedback-30d.jsonl"))?;
    for (idx, line) in raw_turns
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        let t: Value = serde_json::from_str(line)?;
        eng.on_turn_end(
            t["user"].as_str().unwrap_or(""),
            IngestTurnOptions {
                assistant_text: t["assistant"].as_str().unwrap_or(""),
                profile_id: t["profile"].as_str().unwrap_or("owner-core"),
                channel: t["channel"].as_str().unwrap_or(""),
                session_id: &format!("agency-{idx:02}"),
                doc_date: t["date"].as_str(),
                ..Default::default()
            },
        );
    }

    // 8. Consolidate, materialize briefs & Whiteboard HTML
    let consol = eng.consolidate(false, None);
    let brief = eng.compaction.get_brief(
        "creative-director-session",
        BriefOptions {
            profile_id: "global",
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let apex_brief = eng.compaction.get_brief(
        "apex-account-session",
        BriefOptions {
            profile_id: "apex-dental",
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    fs::write(
        vault_dir.join("14d-brief.md"),
        brief["brief"].as_str().unwrap_or(""),
    )?;
    fs::write(
        vault_dir.join("14d-brief-apex-isolated.md"),
        apex_brief["brief"].as_str().unwrap_or(""),
    )?;
    let cloud_path = vault_dir.join("signalcraft-memory-cloud.html");
    artifacts.render_whiteboard(
        &eng.store,
        &cloud_path,
        "SignalCraft Creative (Ad Agency) — Visual Memory Whiteboard",
    )?;

    let r_apex = eng.speed_1_turn_recall(
        "ag-1",
        "Design a 4:5 Meta static for Apex Dental implants",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let r_volt = eng.speed_1_turn_recall(
        "ag-2",
        "Cut a 9:16 kinetic endurance reel for Volt Athletics",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let r_harbor = eng.speed_1_turn_recall(
        "ag-3",
        "Create LinkedIn editorial tax ad for Harbor Wealth",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );
    let r_nova = eng.speed_1_turn_recall(
        "ag-4",
        "Edit real creator TikTok UGC for Nova Skincare serum",
        RecallOptions {
            reference_date: Some("2026-12-07"),
            ..Default::default()
        },
    );

    let walls = artifacts.conflict_walls(&eng.store);

    Ok(json!({
        "company": "SignalCraft Creative (Marketing Agency)",
        "vault_dir": vault_dir.to_string_lossy(),
        "db_stats": eng.store.stats(),
        "consolidation": consol,
        "conflict_walls_discovered": walls,
        "brief_chars": brief["chars"],
        "brief_under_5000_tokens": brief["under_5000_tokens"],
        "brief_elapsed_ms": brief["elapsed_ms"],
        "routing_checks": {
            "apex": r_apex["routing"]["primary_profile"],
            "volt": r_volt["routing"]["primary_profile"],
            "harbor": r_harbor["routing"]["primary_profile"],
            "nova": r_nova["routing"]["primary_profile"],
        },
        "cloud_html": cloud_path.to_string_lossy(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::overrides;
    use crate::store::UnifiedMemoryStore;

    struct TestArtifacts;

    impl DemoArtifacts for TestArtifacts {
        fn render_whiteboard(
            &self,
            store: &UnifiedMemoryStore,
            out: &Path,
            title: &str,
        ) -> Result<()> {
            fs::write(out, format!("{title}: {}", store.list_profiles(None).len()))?;
            Ok(())
        }

        fn conflict_walls(&self, store: &UnifiedMemoryStore) -> usize {
            store.list_profiles(None).len()
        }
    }

    fn examples() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
    }

    #[test]
    fn builds_coding_company() -> Result<()> {
        let _model = overrides::set("LLM_MODEL", None);
        let vault = tempfile::tempdir()?;
        let out = build_coding_company(
            &examples().join("coding_company"),
            vault.path(),
            &TestArtifacts,
        )?;
        let routing = &out["routing_checks"];
        assert_eq!(routing["console_prompt"], "kestrel-console");
        assert_eq!(routing["docs_prompt"], "kestrel-docs");
        assert_eq!(routing["compose_prompt"]["primary"], "kestrel-console");
        assert_eq!(
            routing["compose_prompt"]["compose"],
            json!(["kestrel-launch-video"])
        );
        assert_eq!(out["brief_under_5000_tokens"], true);
        let html = fs::read_to_string(vault.path().join("kestrel-memory-cloud.html"))?;
        assert!(html.ends_with(": 4"), "{html}");
        assert!(!fs::read_to_string(vault.path().join("14d-brief.md"))?.is_empty());
        Ok(())
    }

    #[test]
    fn builds_marketing_agency() -> Result<()> {
        let _model = overrides::set("LLM_MODEL", None);
        let vault = tempfile::tempdir()?;
        let out = build_marketing_agency(
            &examples().join("marketing_agency"),
            vault.path(),
            &TestArtifacts,
        )?;
        let routing = &out["routing_checks"];
        assert_eq!(routing["apex"], "apex-dental");
        assert_eq!(routing["volt"], "volt-athletics");
        assert_eq!(routing["harbor"], "harbor-wealth");
        assert_eq!(routing["nova"], "nova-skincare");
        assert_eq!(out["conflict_walls_discovered"], 5);
        assert!(vault.path().join("signalcraft-memory-cloud.html").exists());
        assert!(!fs::read_to_string(vault.path().join("14d-brief-apex-isolated.md"))?.is_empty());
        Ok(())
    }
}
