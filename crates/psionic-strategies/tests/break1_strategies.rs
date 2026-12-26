#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One regression test per reproduced life-cycle (`case_*`) and scope (`scope_f*`) failure.
use std::cell::RefCell;

use psionic_strategies::Engine;
use psionic_strategies::search::{Request, SearchMode};
use psionic_strategies::strategies::{Draft, State, Strategy, Temporal};
use psionic_strategies::submodel::SubModel;
use psionic_strategies::types::{Entry, Scope};

const D: i64 = 86_400;
const T: i64 = 1_700_000_000;
const Q: &str = "finish the PR";
const ALL: &str = "SELECT id FROM my_entries";
const PHRASE: &str = "changelog bullets first pls";

/// Writes one fixed phrasing, picks candidate 1, records the prompts.
struct Model(&'static str, RefCell<Vec<String>>);

impl SubModel for Model {
    fn ask(&self, prompt: &str, _: u32) -> Option<String> {
        self.1.borrow_mut().push(prompt.to_owned());
        Some(format!("{{\"queries\":[\"{}\"],\"ids\":[1]}}", self.0))
    }
}

fn model() -> Model {
    Model(PHRASE, RefCell::default())
}

fn me() -> Scope {
    Scope::new("u", "p")
}

fn put(e: &mut Engine, s: &Scope, id: i64, ts: i64, text: &str) {
    let entry = Entry {
        id,
        project: "a".into(),
        session_id: format!("h{id}"),
        seq: id,
        ts,
        role: "user".into(),
        text: text.into(),
    };
    e.ingest(s, &entry).unwrap();
}

fn base(mode: SearchMode) -> Engine {
    let mut e = Engine::open(None, mode).unwrap();
    put(&mut e, &me(), 1, T, "no, put the changelog bullets first");
    put(
        &mut e,
        &me(),
        2,
        T + 1,
        "skip the screenshots in the summary",
    );
    e
}

fn save(
    e: &mut Engine,
    session: &str,
    ts: i64,
    sql: &str,
    since_days: Option<i64>,
) -> Result<State, String> {
    let draft = Draft {
        name: "x".into(),
        when: Q.into(),
        sql: sql.into(),
        phrasings: vec![],
        temporal: Temporal { since_days },
    };
    e.save_strategy(&me(), &draft, session, ts)
        .map_err(|e| e.to_string())
}

fn vote(e: &mut Engine, session: &str, success: bool, ts: i64) -> State {
    e.outcome(&me(), "x", session, success, ts).unwrap()
}

fn find(e: &Engine, s: &Scope, q: &str, ts: i64, m: &Model) -> Vec<i64> {
    let request = Request {
        query: q,
        project: "a",
        ts,
        k: 20,
    };
    e.search_with(s, &request, m).unwrap()
}

fn topics(e: &Engine) -> Vec<Strategy> {
    let mut all = e.strategies(&me()).unwrap();
    all.retain(|s| s.name.starts_with("topic:"));
    all
}

fn knows(e: &Engine, phrase: &str) -> bool {
    topics(e)
        .iter()
        .any(|s| s.phrasings.iter().any(|p| p == phrase))
}

#[test]
fn case_1_and_scope_f5_new_evidence_never_erases_a_topic() {
    let mut e = base(SearchMode::Full);
    for (i, gold) in [vec![1], vec![1], vec![1], vec![1, 2]].iter().enumerate() {
        e.learn(&me(), &format!("s{i}"), Q, T + D + i as i64, gold)
            .unwrap();
    }
    let t = topics(&e);
    assert_eq!((t.len(), t[0].wins, t[0].state), (2, 4, State::Promoted));
    assert_eq!(t[1].phrasings, ["skip the screenshots in the summary"]);
    for (i, tail) in ["alpha", "zeta"].iter().enumerate() {
        let q = format!("finish PR billing service python repo {tail}");
        e.learn(&me(), "z", &q, T + 2 * D + i as i64, &[1]).unwrap();
    }
    assert_eq!(topics(&e).len(), 4);
}

#[test]
fn case_2_a_future_vote_does_not_block_promotion() {
    let mut e = base(SearchMode::Full);
    save(&mut e, "s1", T + D, ALL, None).unwrap();
    vote(&mut e, "s2", true, T + 36_500 * D);
    let states: Vec<State> = (3..9)
        .map(|i| vote(&mut e, &format!("s{i}"), true, T + i * D))
        .collect();
    assert_eq!(states.last(), Some(&State::Promoted));
}

#[test]
fn case_3_votes_in_one_second_count_in_arrival_order() {
    for w in ["a", "z"] {
        let mut e = base(SearchMode::Full);
        save(&mut e, &format!("{w}1"), T + D, ALL, None).unwrap();
        vote(&mut e, &format!("{w}2"), true, T + D);
        let states: Vec<State> = (0..3)
            .map(|i| vote(&mut e, &format!("m{i}"), false, T + D))
            .collect();
        assert_eq!(states[2], State::Retired);
    }
}

#[test]
fn case_4_a_repeated_vote_changes_nothing() {
    let mut e = base(SearchMode::Full);
    save(&mut e, "s1", T + D, ALL, None).unwrap();
    vote(&mut e, "s2", true, T + D + 1);
    let before = format!("{:?}", e.strategies(&me()).unwrap());
    assert_eq!(vote(&mut e, "s2", true, T + 400 * D), State::Promoted);
    assert_eq!(format!("{:?}", e.strategies(&me()).unwrap()), before);
}

#[test]
fn case_5_and_scope_f4_later_votes_keep_earlier_prompts() {
    let mut e = base(SearchMode::Rlm);
    e.learn(&me(), "l1", Q, T + D, &[1]).unwrap();
    let ask = |e: &Engine| {
        let m = model();
        find(e, &me(), "finish the PR on Y", T + 2 * D, &m);
        m.1.into_inner()
    };
    let before = ask(&e);
    e.learn(&me(), "l2", Q, T + 90 * D, &[1]).unwrap();
    let name = topics(&e)[0].name.clone();
    e.outcome(&me(), &name, "l3", false, T + 91 * D).unwrap();
    assert_eq!(ask(&e), before);
}

#[test]
fn case_6_a_long_token_does_not_stop_learning() {
    let mut e = base(SearchMode::Full);
    put(
        &mut e,
        &me(),
        3,
        T + 2,
        &format!("no, use this key {}", "a".repeat(17_000)),
    );
    e.learn(&me(), "s", Q, T + D, &[1, 3]).unwrap();
    let ids = e
        .run_strategy(&me(), &topics(&e)[0].name, "a", Q, T + D)
        .unwrap();
    assert!(ids.contains(&1) && ids.contains(&3));
}

#[test]
fn case_7_tried_phrasings_survive_restart_and_useless_gold() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("x.db");
    {
        let mut e = Engine::open(Some(&db), SearchMode::Rlm).unwrap();
        put(&mut e, &me(), 1, T, "no, put the changelog bullets first");
        find(&e, &me(), Q, T + D, &model());
    }
    let mut e = Engine::open(Some(&db), SearchMode::Rlm).unwrap();
    assert_eq!(e.learn(&me(), "s", Q, T + D, &[777]).unwrap(), 0);
    e.learn(&me(), "s", Q, T + D, &[1]).unwrap();
    assert!(knows(&e, PHRASE));
}

#[test]
fn case_8_evidence_behind_the_row_cap_is_learned() {
    for text in ["changelog again", "no, put the changelog bullets first"] {
        let mut e = base(SearchMode::Full);
        for i in 10..215 {
            put(&mut e, &me(), i, T + i, text);
        }
        e.learn(&me(), "s", Q, T + D, &[1]).unwrap();
        let ids = e
            .run_strategy(&me(), &topics(&e)[0].name, "a", Q, T + D)
            .unwrap();
        assert!(ids.contains(&1), "{text}");
    }
}

#[test]
fn case_10_cosmetic_edits_do_not_revive_a_retired_strategy() {
    let mut e = base(SearchMode::Full);
    save(&mut e, "s1", T + D, ALL, None).unwrap();
    for i in 0..3 {
        vote(&mut e, &format!("f{i}"), false, T + D + i + 1);
    }
    for sql in [
        "SELECT id FROM my_entries ",
        "select id /* x */ from my_entries; -- y",
    ] {
        assert!(save(&mut e, "s9", T + 2 * D, sql, None).is_err(), "{sql}");
    }
    let other = "SELECT id FROM my_entries WHERE text<>'A'";
    assert_eq!(
        save(&mut e, "s9", T + 2 * D, other, None),
        Ok(State::Candidate)
    );
}

#[test]
fn case_11_another_time_filter_starts_from_zero() {
    let mut e = base(SearchMode::Full);
    let sql = "SELECT id FROM my_entries WHERE ts>=:since";
    save(&mut e, "s1", T + D, sql, None).unwrap();
    assert_eq!(vote(&mut e, "s2", true, T + D), State::Promoted);
    assert_eq!(
        save(&mut e, "s1", T + D, sql, Some(0)),
        Ok(State::Candidate)
    );
    assert_eq!(e.strategies(&me()).unwrap()[0].wins, 1);
}

#[test]
fn case_13_capitalised_non_ascii_evidence_is_learned() {
    let mut e = base(SearchMode::Full);
    put(
        &mut e,
        &me(),
        3,
        T + 2,
        "Überschriften Änderungen Übersicht",
    );
    assert_eq!(e.learn(&me(), "s", "german", T + D, &[3]).unwrap(), 1);
}

#[test]
fn scope_f1_other_users_do_not_evict_tried_phrasings() {
    let mut e = base(SearchMode::Rlm);
    let bob = Scope::new("z", "p");
    put(&mut e, &bob, 9, T, "no, changelog bullets last");
    find(&e, &me(), Q, T + D, &model());
    for i in 0..257 {
        find(&e, &bob, &format!("query {i}"), T + D, &model());
    }
    e.learn(&me(), "s", Q, T + D, &[1]).unwrap();
    assert!(knows(&e, PHRASE));
}

#[test]
fn scope_f2_a_later_searchs_phrasing_is_not_learned_early() {
    let mut e = base(SearchMode::Rlm);
    find(&e, &me(), Q, T + 60 * D, &model());
    e.learn(&me(), "s", Q, T + 20 * D, &[1]).unwrap();
    assert!(!knows(&e, PHRASE));
    e.learn(&me(), "s2", Q, T + 61 * D, &[1]).unwrap();
    assert!(knows(&e, PHRASE));
}

#[test]
fn scope_f3_later_learning_keeps_earlier_rankings() {
    let mut e = base(SearchMode::Full);
    e.learn(&me(), "l1", Q, T + D, &[1]).unwrap();
    let before = find(&e, &me(), Q, T + 40 * D, &model());
    put(
        &mut e,
        &me(),
        3,
        T + 50 * D,
        "no, skip changelog screenshots",
    );
    e.learn(&me(), "l2", Q, T + 60 * D, &[1, 2, 3]).unwrap();
    assert_eq!(find(&e, &me(), Q, T + 40 * D, &model()), before);
}
