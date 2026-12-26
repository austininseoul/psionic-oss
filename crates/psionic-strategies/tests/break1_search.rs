#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Failures of the first break round that belong to search, the SQL guard and `voice::content_words`.
use std::cell::RefCell;
use std::time::{Duration, Instant};

use psionic_strategies::search::{Request, SearchMode};
use psionic_strategies::strategies::{Draft, Temporal};
use psionic_strategies::submodel::{NoModel, SubModel};
use psionic_strategies::types::{Entry, Scope};
use psionic_strategies::{Engine, voice};

const DAY: i64 = 86_400;
const LIMIT: Duration = Duration::from_secs(2);

/// Writes one phrasing, then judges the first candidate best; records the prompts.
#[derive(Default)]
struct Script(RefCell<Vec<String>>);

impl SubModel for Script {
    fn ask(&self, prompt: &str, _: u32) -> Option<String> {
        self.0.borrow_mut().push(prompt.to_owned());
        let first = self.0.borrow().len() % 2 == 1;
        Some(
            if first {
                r#"{"queries":["changelog bullets first"]}"#
            } else {
                r#"{"ids":[1]}"#
            }
            .to_owned(),
        )
    }
}

fn me() -> Scope {
    Scope::new("ann", "work")
}

fn put(e: &mut Engine, id: i64, ts: i64, text: &str) {
    let entry = Entry {
        id,
        project: "web".into(),
        session_id: format!("s{id}"),
        seq: 0,
        ts,
        role: "user".into(),
        text: text.into(),
    };
    e.ingest(&me(), &entry).unwrap();
}

fn engine(mode: SearchMode) -> Engine {
    let mut e = Engine::open(None, mode).unwrap();
    put(&mut e, 1, DAY, "no, put the changelog bullets first");
    put(&mut e, 2, DAY + 1, "skip the screenshots in the summary");
    e
}

fn save(e: &mut Engine, name: &str, when: &str, sql: &str) {
    let draft = Draft {
        name: name.into(),
        when: when.into(),
        sql: sql.into(),
        phrasings: vec![],
        temporal: Temporal::default(),
    };
    e.save_strategy(&me(), &draft, "s", 2 * DAY).unwrap();
}

fn find(e: &Engine, query: &str, ts: i64, model: &dyn SubModel) -> Vec<i64> {
    let request = Request {
        query,
        project: "api",
        ts,
        k: 5,
    };
    e.search_with(&me(), &request, model).unwrap()
}

fn prompts(e: &Engine, ts: i64) -> Vec<String> {
    let script = Script::default();
    find(e, "finish the PR", ts, &script);
    script.0.into_inner()
}

#[test]
fn a_strategy_that_fails_now_steers_no_prompt() {
    let mut e = engine(SearchMode::Rlm);
    let sql =
        "SELECT CASE WHEN (SELECT count(*) FROM my_entries)>2 THEN 'x' ELSE id END FROM my_entries";
    save(&mut e, "bad", "WHEN_BAD", sql);
    save(&mut e, "good", "WHEN_GOOD", "SELECT id FROM my_entries");
    put(&mut e, 3, 2 * DAY + 1, "ok ship it");
    let asked = prompts(&e, 3 * DAY);
    assert_eq!(asked.len(), 2);
    assert!(
        asked
            .iter()
            .all(|p| p.contains("WHEN_GOOD") && !p.contains("WHEN_BAD"))
    );
}

#[test]
fn a_cte_may_be_used_without_its_columns() {
    let mut e = engine(SearchMode::Full);
    for sql in [
        "WITH r AS (SELECT session_id FROM my_entries GROUP BY session_id) \
         SELECT id FROM my_entries WHERE (SELECT count(*) FROM r)>1",
        "WITH x AS MATERIALIZED (SELECT id FROM my_entries) SELECT id FROM my_entries WHERE EXISTS(SELECT 1 FROM x)",
    ] {
        save(&mut e, sql, "finish", sql);
        assert_eq!(
            e.run_strategy(&me(), sql, "api", "", 3 * DAY)
                .unwrap()
                .len(),
            2
        );
    }
    for sql in [
        "SELECT count(*) FROM sqlite_master",
        "SELECT count(*) FROM SQLITE_SCHEMA",
        "SELECT count(*) FROM pragma_table_info('my_entries')",
        "SELECT count(*) FROM pragma_module_list",
        "SELECT count(*) FROM json_each('[1]')",
        "SELECT count(*) FROM entries",
    ] {
        let draft = Draft {
            name: "bad".into(),
            when: "x".into(),
            sql: sql.into(),
            phrasings: vec![],
            temporal: Temporal::default(),
        };
        assert!(
            e.save_strategy(&me(), &draft, "s", 2 * DAY).is_err(),
            "accepted: {sql}"
        );
    }
}

#[test]
fn a_cue_name_is_not_reserved() {
    let mut e = engine(SearchMode::Rlm);
    save(&mut e, "cue:mine", "WHEN_CUE", "SELECT id FROM my_entries");
    assert!(prompts(&e, 3 * DAY).iter().all(|p| p.contains("WHEN_CUE")));
}

#[test]
fn slow_strategies_share_one_deadline() {
    let mut e = engine(SearchMode::Full);
    let slow = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<(SELECT CASE WHEN count(*)>2 \
        THEN 1000000000 ELSE 2 END FROM my_entries)) SELECT id FROM my_entries WHERE (SELECT max(i) FROM n)>0";
    for i in 0..4 {
        save(&mut e, &format!("cue:{i}"), "finish the PR", slow);
    }
    put(&mut e, 3, DAY + 2, "ok");
    let start = Instant::now();
    find(&e, "finish the PR", 3 * DAY, &NoModel);
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "{:?}",
        start.elapsed()
    );
}

#[test]
fn a_later_vote_neither_hides_hints_nor_reorders_an_earlier_search() {
    for mode in [SearchMode::Full, SearchMode::Rlm] {
        let mut e = engine(mode);
        save(
            &mut e,
            "s",
            "WHEN_OK",
            "SELECT id FROM my_entries WHERE id=2",
        );
        let before = (
            find(&e, "finish the PR", 3 * DAY, &NoModel),
            prompts(&e, 3 * DAY),
        );
        e.outcome(&me(), "s", "late", false, 9 * DAY).unwrap();
        let after = (
            find(&e, "finish the PR", 3 * DAY, &NoModel),
            prompts(&e, 3 * DAY),
        );
        assert_eq!(before, after);
        assert!(mode == SearchMode::Full || after.1.iter().all(|p| p.contains("WHEN_OK")));
    }
}

/// Times are held only with optimisation; a debug run checks that the searches work on fewer rows.
#[test]
fn fifty_thousand_rows_are_searched_in_time() {
    let n = if cfg!(debug_assertions) {
        2_000
    } else {
        50_000
    };
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("db");
    let mut e = Engine::open(Some(&db), SearchMode::Fts).unwrap();
    for i in 0..n {
        // Letters spelled from the row number: every text differs.
        let word = |m: i64| {
            (0..5)
                .map(|p| char::from(b'a' + (i * m / 7i64.pow(p) % 26) as u8))
                .collect::<String>()
        };
        let text = format!("drop {} {} {} {}", word(1), word(17), word(101), word(977));
        let entry = Entry {
            id: i + 1,
            project: "web".into(),
            session_id: format!("s{}", i / 10),
            seq: i,
            ts: i,
            role: if i % 2 == 0 { "assistant" } else { "user" }.into(),
            text,
        };
        e.ingest(&me(), &entry).unwrap();
    }
    drop(e);
    for mode in [
        SearchMode::Fts,
        SearchMode::Vector,
        SearchMode::Hybrid,
        SearchMode::Full,
        SearchMode::Rlm,
    ] {
        let e = Engine::open(Some(&db), mode).unwrap();
        let start = Instant::now();
        assert_eq!(
            find(&e, "drop the draft and finish the PR", DAY, &NoModel).len(),
            5
        );
        assert!(
            cfg!(debug_assertions) || start.elapsed() < LIMIT,
            "{mode:?} {:?}",
            start.elapsed()
        );
    }
}

#[test]
fn extreme_times_do_not_overflow() {
    for mode in [SearchMode::Full, SearchMode::Rlm] {
        let mut e = Engine::open(None, mode).unwrap();
        put(&mut e, 1, i64::MIN, "the pr title is fine");
        put(&mut e, 2, i64::MAX, "the pr title is fine");
        assert_eq!(find(&e, "pr title", i64::MAX, &NoModel), [2, 1]);
    }
}

#[test]
fn content_words_of_a_long_turn_are_quick() {
    let text: String = (0..150_000).map(|i| format!("w{i} ")).collect();
    let start = Instant::now();
    assert_eq!(voice::content_words(&text).len(), 150_000);
    assert!(start.elapsed() < LIMIT);
    assert_eq!(
        voice::content_words("Title the PR title, a PR"),
        ["title", "pr"]
    );
}

#[test]
fn a_long_repetitive_turn_is_searched_in_time() {
    let mut e = Engine::open(None, SearchMode::Fts).unwrap();
    put(&mut e, 1, 1, &"drop the changelog pr ".repeat(96_000));
    put(&mut e, 2, 2, "titles");
    let start = Instant::now();
    assert_eq!(
        find(&e, "pr title", DAY, &NoModel).len(),
        2,
        "terms match by stem"
    );
    assert!(start.elapsed() < LIMIT, "{:?}", start.elapsed());
}
