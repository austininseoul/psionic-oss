#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::{Duration, Instant};

use psionic_rlm::{
    Limits,
    scopewall::ScopeWall,
    search::{Hit, SearchKind, SearchOpts, Searcher, Weights},
    store::{NewDoc, NewEntry, Store, Strategy},
};
use tempfile::TempDir;

fn entry(session: &str, seq: i64, ts: &str, role: &str, text: &str) -> NewEntry {
    NewEntry {
        session_id: session.into(),
        seq,
        ts: ts.into(),
        role: role.into(),
        kind: "message".into(),
        text: text.into(),
        blob: None,
    }
}

fn doc(path: &str, ts: &str, text: &str) -> NewDoc {
    NewDoc {
        path: path.into(),
        title: path.into(),
        ts: ts.into(),
        text: text.into(),
    }
}

fn searcher(dir: &TempDir, scopes: &[&str]) -> Searcher {
    let scopes: Vec<String> = scopes.iter().map(|s| (*s).to_owned()).collect();
    Searcher::open(
        dir.path().join("m.db"),
        &scopes,
        &Limits::default(),
        Weights::default(),
    )
    .unwrap()
}

fn store(dir: &TempDir) -> Store {
    Store::open(dir.path().join("m.db")).unwrap()
}

fn texts(hits: &[Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.text.as_str()).collect()
}

fn corpus(dir: &TempDir) -> Store {
    let mut s = store(dir);
    s.insert_entries(
        "a",
        &[
            entry(
                "s1",
                0,
                "2024-01-10T09:00:00Z",
                "user",
                "we deployed the kubernetes cluster on friday",
            ),
            entry(
                "s1",
                1,
                "2024-02-15T09:00:00Z",
                "assistant",
                "the database migration plan is ready",
            ),
            entry(
                "s2",
                0,
                "2024-03-20T09:00:00Z",
                "user",
                "plan the garden; the database of seeds needs migration later, ready or not",
            ),
            entry(
                "s2",
                1,
                "2024-03-31T23:00:00Z",
                "user",
                "ship it 🚀 tonight, café naïve Ünïcode",
            ),
        ],
    )
    .unwrap();
    s.insert_doc(
        "a",
        &doc("notes/db.md", "2024-02-01", "database migration checklist"),
    )
    .unwrap();
    s
}

#[test]
fn strategies_survive_reopen_and_upsert() {
    let dir = TempDir::new().unwrap();
    let mut strategy = Strategy {
        name: "dates".into(),
        when: "temporal questions".into(),
        recipe: "filter by ts".into(),
        verified_by_session: "s1".into(),
    };
    store(&dir).save_strategy("a", &strategy).unwrap();
    strategy.recipe = "filter by ts, then read neighbours".into();
    let mut s = store(&dir);
    s.save_strategy("a", &strategy).unwrap();
    drop(s);
    let mut s = store(&dir);
    assert_eq!(s.list_strategies("a").unwrap(), vec![strategy.clone()]);
    assert!(s.list_strategies("b").unwrap().is_empty());
    strategy.when = "  ".into();
    assert!(s.save_strategy("a", &strategy).is_err());
    strategy.when = "x".repeat(8_001);
    assert!(s.save_strategy("a", &strategy).is_err());
}

#[test]
fn every_leg_is_scoped() {
    let dir = TempDir::new().unwrap();
    let mut s = corpus(&dir);
    s.insert_entries(
        "b",
        &[entry(
            "s9",
            0,
            "2025-01-01",
            "user",
            "zebra quantum lattice 🦓",
        )],
    )
    .unwrap();
    s.insert_doc("b", &doc("z.md", "2025-01-01", "zebra quantum lattice"))
        .unwrap();
    let a = searcher(&dir, &["a"]);
    // Each leg alone, so a leak in one cannot hide behind another.
    for leg in 0..4 {
        let mut w = Weights {
            fts: 0.0,
            trigram: 0.0,
            vector: 0.0,
            phrase: 0.0,
            recency: 0.0,
            ..Weights::default()
        };
        match leg {
            0 => w.fts = 1.0,
            1 => w.trigram = 1.0,
            2 => w.vector = 1.0,
            _ => w.phrase = 1.0,
        }
        let only = Searcher::open(
            dir.path().join("m.db"),
            &["a".to_owned()],
            &Limits::default(),
            w,
        )
        .unwrap();
        for q in ["zebra quantum lattice", "🦓"] {
            let hits = only.search(q, &SearchOpts::default()).unwrap();
            assert!(
                hits.iter().all(|h| !h.text.contains("zebra")),
                "leg {leg}: {hits:?}"
            );
        }
    }
    assert!(
        a.search("zebra 🦓", &SearchOpts::default())
            .unwrap()
            .iter()
            .all(|h| !h.text.contains("zebra"))
    );
    assert_eq!(
        searcher(&dir, &["b"])
            .search("zebra", &SearchOpts::default())
            .unwrap()
            .len(),
        2
    );
    assert!(
        searcher(&dir, &[])
            .search("zebra", &SearchOpts::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn hostile_and_odd_queries_are_inert() {
    let dir = TempDir::new().unwrap();
    let _s = corpus(&dir);
    let q = searcher(&dir, &["a"]);
    let opts = SearchOpts::default();
    for query in [
        "\"",
        "\"unterminated",
        "database\" OR scope:b --",
        "NEAR(database migration, 2)",
        "text:database AND NOT *",
        "'); DROP TABLE entries; --",
        "^database*",
        "a\0b",
        &"word ".repeat(10_000),
    ] {
        q.search(query, &opts).unwrap();
    }
    for query in ["", "   ", "?!.,;:-()\"'*^"] {
        assert!(q.search(query, &opts).unwrap().is_empty(), "{query:?}");
    }
    assert!(q.search("🚀", &opts).unwrap()[0].text.contains('🚀'));
    assert!(
        q.search("ünïcode café", &opts).unwrap()[0]
            .text
            .contains("café")
    );
    assert!(!q.search("database", &opts).unwrap().is_empty());
    assert!(serde_json::from_str::<SearchOpts>(r#"{"scope":"b"}"#).is_err());
}

#[test]
fn filters_apply_to_all_legs() {
    let dir = TempDir::new().unwrap();
    let _s = corpus(&dir);
    let q = searcher(&dir, &["a"]);
    let run = |opts: SearchOpts| q.search("database migration ready", &opts).unwrap();

    let march = run(SearchOpts {
        after: Some("2024-03".into()),
        before: Some("2024-03-20".into()),
        ..SearchOpts::default()
    });
    assert_eq!(march.len(), 1);
    assert!(march[0].text.contains("garden"));
    assert!(
        run(SearchOpts {
            role: Some("assistant".into()),
            ..SearchOpts::default()
        })
        .iter()
        .all(|h| h.role.as_deref() == Some("assistant"))
    );
    let session = run(SearchOpts {
        session_id: Some("s2".into()),
        ..SearchOpts::default()
    });
    assert!(
        !session.is_empty()
            && session
                .iter()
                .all(|h| h.session_id.as_deref() == Some("s2"))
    );
    let docs = run(SearchOpts {
        kind: SearchKind::Docs,
        ..SearchOpts::default()
    });
    assert!(docs.len() == 1 && docs[0].kind == "doc");
    let entries = run(SearchOpts {
        kind: SearchKind::Entries,
        ..SearchOpts::default()
    });
    assert!(!entries.is_empty() && entries.iter().all(|h| h.kind == "entry"));
    assert_eq!(
        run(SearchOpts {
            limit: 1,
            ..SearchOpts::default()
        })
        .len(),
        1
    );
}

#[test]
fn ranking_is_sane() {
    let dir = TempDir::new().unwrap();
    let _s = corpus(&dir);
    let q = searcher(&dir, &["a"]);
    let entries = SearchOpts {
        kind: SearchKind::Entries,
        ..SearchOpts::default()
    };
    let hits = q.search("database migration plan", &entries).unwrap();
    assert!(
        hits[0].text.starts_with("the database migration plan"),
        "{:?}",
        texts(&hits)
    );
    let typo = q.search("kubernets clster", &entries).unwrap();
    assert!(typo[0].text.contains("kubernetes"), "{:?}", texts(&typo));
}

#[test]
fn reingest_is_idempotent_and_updates_refresh_indexes() {
    let dir = TempDir::new().unwrap();
    let mut s = corpus(&dir);
    drop(corpus(&dir));
    let q = searcher(&dir, &["a"]);
    let db = rusqlite::Connection::open(dir.path().join("m.db")).unwrap();
    for (table, expected) in [("entries", 4), ("docs", 1), ("vectors", 5)] {
        let n: i64 = db
            .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, expected, "{table}");
    }
    let mentions = |query: &str| {
        let hits = q.search(query, &SearchOpts::default()).unwrap();
        hits.iter().filter(|h| h.text.contains(query)).count()
    };
    assert_eq!(mentions("kubernetes"), 1);
    // The open searcher must notice the write and reload its vectors.
    s.insert_entries(
        "a",
        &[entry(
            "s1",
            0,
            "2024-01-10T09:00:00Z",
            "user",
            "terraform apply finished",
        )],
    )
    .unwrap();
    assert_eq!(mentions("kubernetes"), 0);
    assert_eq!(mentions("terraform"), 1);
    let reference = s.put_blob("a", b"payload").unwrap();
    assert_eq!(reference, s.put_blob("a", b"payload").unwrap());
    assert!(reference.starts_with("blob:sha256:"));
}

#[test]
fn five_thousand_entries_are_fast() {
    let dir = TempDir::new().unwrap();
    let vocabulary = [
        "alpha", "budget", "cluster", "deploy", "error", "feature", "garden", "handler", "index",
        "journal", "kernel", "latency", "memory", "network", "object", "planner", "query",
        "release", "schema", "token", "update", "vector", "worker",
    ];
    let entries: Vec<NewEntry> = (0..5_000usize)
        .map(|i| {
            let text: Vec<&str> = (0..30)
                .map(|j| vocabulary[(i * 7 + j * j + i / 11 * j) % vocabulary.len()])
                .collect();
            entry(
                "big",
                i as i64,
                "2024-05-01",
                "user",
                &format!("note {i} {}", text.join(" ")),
            )
        })
        .collect();
    let mut s = store(&dir);
    let started = Instant::now();
    s.insert_entries("a", &entries).unwrap();
    let ingest = started.elapsed();
    let q = searcher(&dir, &["a"]);
    let query = "memory latency in the query planner";
    q.search(query, &SearchOpts::default()).unwrap();
    let started = Instant::now();
    let hits = q.search(query, &SearchOpts::default()).unwrap();
    let search = started.elapsed();
    println!("ingest 5000: {ingest:?}; warm search: {search:?}");
    assert_eq!(hits.len(), 10);
    // Loose bounds: the release target is 100 ms, debug builds run the Rust side unoptimised.
    assert!(ingest < Duration::from_secs(if cfg!(debug_assertions) { 90 } else { 15 }));
    assert!(search < Duration::from_millis(if cfg!(debug_assertions) { 1_500 } else { 300 }));
}

#[test]
fn secrets_never_reach_the_database() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir);
    let secret = "sk-proj-Ab3dEf6hIj9kLmNoPqRsTuVw";
    let text = format!("key {secret} end");
    let blob = s.put_blob("a", text.as_bytes()).unwrap();
    assert_eq!(blob, s.put_blob("a", b"key [REDACTED:openai] end").unwrap());
    s.put_blob("a", &[0xff, 0x00]).unwrap();
    let mut row = entry(secret, 0, "2024-01-01", secret, &text);
    row.kind = secret.into();
    row.blob = Some(blob);
    s.insert_entries("a", &[row]).unwrap();
    let mut page = doc(secret, "2024-01-01", &text);
    page.ts = secret.into();
    s.insert_doc("a", &page).unwrap();
    let strategy = Strategy {
        name: "n".into(),
        when: "w".into(),
        recipe: text.clone(),
        verified_by_session: "s".into(),
    };
    assert!(s.save_strategy("a", &strategy).is_err());

    let wall = ScopeWall::open(dir.path().join("m.db"), &["a".into()], &Limits::default()).unwrap();
    let sliced = wall
        .query(
            "SELECT substr(text,1,10) a, substr(text,11) b, hex(text) c FROM docs",
            &[],
        )
        .unwrap();
    assert_eq!(sliced.rows[0]["a"], "key [REDAC");
    let read = wall.read("[REDACTED:openai]", 0, 0, 0, true).unwrap();
    assert_eq!(read[0]["blob_text"], "key [REDACTED:openai] end");
    drop((s, wall));
    for file in std::fs::read_dir(dir.path()).unwrap() {
        let bytes = std::fs::read(file.unwrap().path()).unwrap();
        for part in ["Ab3dEf6h", "ab3def6h"] {
            assert!(!bytes.windows(8).any(|w| w == part.as_bytes()));
        }
    }
}

#[test]
fn snippets_fold_unicode_case() {
    let dir = TempDir::new().unwrap();
    let mut s = store(&dir);
    // İ and ẞ change byte length when lowercased.
    let pad = "İẞ x ".repeat(200);
    let text = format!("Отчёт: {pad}Привет ΟΔΟΣ {pad}");
    s.insert_doc("a", &doc("d", "2024-01-01", &text)).unwrap();
    let q = searcher(&dir, &["a"]);
    let opts = SearchOpts {
        snippet_chars: 40,
        ..SearchOpts::default()
    };
    for (query, expected) in [("привет", "Привет"), ("οδος", "ΟΔΟΣ")] {
        let hits = q.search(query, &opts).unwrap();
        assert!(hits[0].text.contains(expected), "{:?}", hits[0].text);
    }
}

#[test]
fn huge_queries_are_cheap() {
    let dir = TempDir::new().unwrap();
    let _s = corpus(&dir);
    let q = searcher(&dir, &["a"]);
    for unit in ["a", "é", "🚀"] {
        let query = unit.repeat(8_000_000 / unit.len());
        let started = Instant::now();
        q.search(&query, &SearchOpts::default()).unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "{:?}",
            started.elapsed()
        );
    }
}
