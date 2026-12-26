#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use psionic_strategies::Engine;
use psionic_strategies::search::{Request, SearchMode};
use psionic_strategies::strategies::{Draft, State, Temporal};
use psionic_strategies::types::{Entry, Scope};

const DAY: i64 = 86_400;
const NOW: i64 = 100 * DAY;

fn scope(user: &str) -> Scope {
    Scope::new(user, "work")
}

fn engine(mode: SearchMode) -> Engine {
    Engine::open(None, mode).unwrap()
}

/// `session` is `project/name`.
fn put(e: &mut Engine, s: &Scope, id: i64, session: &str, day: i64, role: &str, text: &str) {
    let project = session.split('/').next().unwrap().to_owned();
    let entry = Entry {
        id,
        project,
        session_id: session.into(),
        seq: id,
        ts: day * DAY + id,
        role: role.into(),
        text: text.into(),
    };
    e.ingest(s, &entry).unwrap();
}

fn find(e: &Engine, s: &Scope, query: &str, ts: i64) -> Vec<i64> {
    let request = Request {
        query,
        project: "api",
        ts,
        k: 5,
    };
    e.search(s, &request).unwrap()
}

fn draft(name: &str, sql: &str) -> Draft {
    Draft {
        name: name.into(),
        when: "finishing a PR".into(),
        sql: sql.into(),
        phrasings: vec![],
        temporal: Temporal::default(),
    }
}

const ALL: &str = "SELECT id FROM my_entries ORDER BY id";
const MODES: [SearchMode; 4] = [
    SearchMode::Fts,
    SearchMode::Vector,
    SearchMode::Hybrid,
    SearchMode::Full,
];
const QUERY: &str = "About to finish the PR on the billing service";

/// Two reversals of one habit, an exception, chatter and an ignored proposal.
fn seed(e: &mut Engine, s: &Scope, base: i64) {
    let turns = [
        (
            "web/a",
            10,
            "assistant",
            "PR is up. I wrote a short two line description.",
        ),
        (
            "web/a",
            10,
            "user",
            "no, put the full background and test plan in the PR description",
        ),
        (
            "web/b",
            20,
            "user",
            "why does the billing service return 502 on staging?",
        ),
        (
            "web/b",
            20,
            "assistant",
            "The upstream pool is exhausted. I could add a PR template too.",
        ),
        (
            "web/c",
            50,
            "assistant",
            "PR is up with full background and a test plan in the description.",
        ),
        (
            "web/c",
            50,
            "user",
            "nah cut the PR description, drop the background, two lines is plenty",
        ),
        (
            "api/d",
            60,
            "assistant",
            "Added redis caching to the billing service.",
        ),
        (
            "api/d",
            60,
            "user",
            "thanks, now look at the invoice rounding",
        ),
    ];
    for (i, (session, day, role, text)) in turns.into_iter().enumerate() {
        put(e, s, base + i as i64, session, day, role, text);
    }
}

#[test]
fn invariant_1_other_scopes_never_change_results() {
    for mode in MODES {
        let mut alone = engine(mode);
        seed(&mut alone, &scope("ann"), 100);
        let mut shared = engine(mode);
        seed(&mut shared, &scope("ann"), 100);
        for other in [scope("bob"), Scope::new("ann", "home")] {
            let base = if other.user == "bob" { 1000 } else { 2000 };
            for i in 0..30 {
                put(
                    &mut shared,
                    &other,
                    base + i,
                    "api/z",
                    5,
                    "user",
                    "billing service PR finish secretword",
                );
            }
            shared.learn(&other, "z", QUERY, NOW, &[base]).unwrap();
        }
        let ann = scope("ann");
        assert_eq!(
            find(&alone, &ann, QUERY, NOW),
            find(&shared, &ann, QUERY, NOW)
        );
        let probe = "secretword billing";
        assert_eq!(
            find(&alone, &ann, probe, NOW),
            find(&shared, &ann, probe, NOW)
        );
        assert!(shared.strategies(&ann).unwrap().is_empty());
        assert!(find(&shared, &scope("nobody"), QUERY, NOW).is_empty());
    }
}

#[test]
fn invariant_2_strategy_sql_is_confined() {
    let mut e = engine(SearchMode::Full);
    let ann = scope("ann");
    seed(&mut e, &ann, 100);
    put(&mut e, &scope("bob"), 900, "api/z", 5, "user", "bob");
    for bad in [
        "",
        "SELECT 1; SELECT 2",
        "SELECT id FROM entries",
        "SELECT entry_id FROM entry_vecs",
        "SELECT rowid FROM sqlite_master",
        "WITH my_entries AS (SELECT * FROM entries) SELECT id FROM my_entries",
        "DELETE FROM my_entries",
        "UPDATE my_entries SET text='x' RETURNING id",
        "DROP TABLE my_entries",
        "CREATE TABLE t(x)",
        "PRAGMA table_info(my_entries)",
        "SELECT cid FROM pragma_table_info('my_entries')",
        "ATTACH ':memory:' AS x",
        "SELECT load_extension('x')",
        "SELECT id FROM my_entries WHERE ts < strftime('%s','now')",
        "SELECT id FROM my_entries ORDER BY random()",
        "EXPLAIN SELECT id FROM my_entries",
        "BEGIN",
        "SELECT id FROM my_entries WHERE text=:user",
        "SELECT id FROM my_entries WHERE id=?1",
        "SELECT text FROM my_entries",
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT max(i) FROM n",
    ] {
        assert!(
            e.save_strategy(&ann, &draft("bad", bad), "s", NOW).is_err(),
            "accepted: {bad}"
        );
    }
    assert!(e.strategies(&ann).unwrap().is_empty());

    e.save_strategy(
        &ann,
        &draft("foreign", "SELECT 900 UNION ALL SELECT 101"),
        "s",
        NOW,
    )
    .unwrap();
    assert_eq!(
        e.run_strategy(&ann, "foreign", "api", "", NOW).unwrap(),
        [101]
    );
    let bound = "SELECT id FROM my_entries WHERE project=:project AND ts BETWEEN :since AND :until AND :query='q'";
    e.save_strategy(&ann, &draft("bound", bound), "s", NOW)
        .unwrap();
    assert_eq!(
        e.run_strategy(&ann, "bound", "api", "q", NOW).unwrap(),
        [106, 107]
    );

    for id in 3000..3300 {
        put(&mut e, &ann, id, "web/many", 70, "tool", "row");
    }
    e.save_strategy(&ann, &draft("all", ALL), "s", NOW).unwrap();
    assert_eq!(
        e.run_strategy(&ann, "all", "api", "", NOW).unwrap().len(),
        200
    );
}

#[test]
fn invariant_3_lifecycle_needs_distinct_sessions_and_decays() {
    let mut e = engine(SearchMode::Hybrid);
    let ann = scope("ann");
    seed(&mut e, &ann, 100);
    assert!(e.save_strategy(&ann, &draft("s", ALL), "", NOW).is_err());
    e.save_strategy(&ann, &draft("s", ALL), "s1", NOW).unwrap();
    assert_eq!(
        e.outcome(&ann, "s", "s1", true, NOW + 1).unwrap(),
        State::Candidate
    );
    assert_eq!(e.strategies(&ann).unwrap()[0].wins, 1);
    assert_eq!(
        e.outcome(&ann, "s", "s2", true, NOW + 2).unwrap(),
        State::Promoted
    );
    let high = e.strategies(&ann).unwrap()[0].score;
    e.outcome(&ann, "s", "s3", false, NOW + 3).unwrap();
    assert!(e.strategies(&ann).unwrap()[0].score < high);
    assert_eq!(
        e.outcome(&ann, "s", "s4", false, NOW + 4).unwrap(),
        State::Candidate
    );
    assert_eq!(
        e.outcome(&ann, "s", "s5", false, NOW + 5).unwrap(),
        State::Retired
    );
    assert!(e.run_strategy(&ann, "s", "api", "", NOW + 6).is_err());

    e.save_strategy(&ann, &draft("old", ALL), "s1", NOW)
        .unwrap();
    let late = e.outcome(&ann, "old", "s2", true, NOW + 720 * DAY).unwrap();
    assert_eq!(
        late,
        State::Candidate,
        "a win from two years ago is not fresh evidence"
    );
}

#[test]
fn invariant_4_output_is_repeatable_and_ties_break_on_id() {
    for mode in MODES {
        let build = || {
            let mut e = engine(mode);
            seed(&mut e, &scope("ann"), 100);
            e.learn(
                &scope("ann"),
                "web/c",
                "writing up a change",
                70 * DAY,
                &[105],
            )
            .unwrap();
            find(&e, &scope("ann"), QUERY, NOW)
        };
        assert_eq!(build(), build());
    }
    let mut e = engine(SearchMode::Fts);
    for id in [9, 7, 8] {
        put(&mut e, &scope("ann"), id, "api/a", 1, "user", "same words");
    }
    assert_eq!(find(&e, &scope("ann"), "same", NOW), [7, 8, 9]);
}

#[test]
fn invariant_5_future_entries_are_invisible() {
    for mode in MODES {
        let mut e = engine(mode);
        let ann = scope("ann");
        seed(&mut e, &ann, 100);
        let before = find(&e, &ann, QUERY, 55 * DAY);
        assert!(!before.is_empty() && before.iter().all(|id| *id < 106));
        put(
            &mut e,
            &ann,
            200,
            "api/f",
            80,
            "user",
            "no, finish the PR on the billing service with a long summary",
        );
        assert_eq!(before, find(&e, &ann, QUERY, 55 * DAY));
    }
}

#[test]
fn invariant_6_learning_transfers_between_projects() {
    let mut e = engine(SearchMode::Full);
    let ann = scope("ann");
    seed(&mut e, &ann, 100);
    assert!(e.learn(&ann, "web/c", QUERY, 70 * DAY, &[105]).unwrap() >= 2);
    let cue = e
        .run_strategy(&ann, "cue:nah", "api", "anything", NOW)
        .unwrap();
    assert_eq!(cue, [105]);
}

#[test]
fn current_correction_leads_and_replaced_one_trails() {
    let mut e = engine(SearchMode::Full);
    let ann = scope("ann");
    seed(&mut e, &ann, 100);
    put(
        &mut e,
        &ann,
        300,
        "api/g",
        80,
        "user",
        "just this once put the full background in the PR description",
    );
    let ids = find(&e, &ann, QUERY, NOW);
    assert_eq!(ids[0], 105, "{ids:?}");
    let place = |id| ids.iter().position(|x| *x == id).unwrap_or(usize::MAX);
    assert!(place(101) > place(105));
}
