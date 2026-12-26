#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Black-box acceptance tests for the JSONL protocol in CONTRACT.md.
//!
//! Where the contract leaves a number open (promotion bound, half-life, retirement point) the sequences are
//! long and one-sided, so the tests check the order of events and never a specific threshold.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

const MODES: [&str; 4] = ["fts", "vector", "hybrid", "full"];
const DAY: i64 = 86_400;
const T0: i64 = 1_700_000_000;
const RUN_LIMIT: Duration = Duration::from_secs(180);

// ---------------------------------------------------------------- harness

#[derive(Clone, Default)]
struct Script {
    lines: Vec<Vec<u8>>,
}

impl Script {
    /// Returns the index of the matching reply.
    fn op(&mut self, op: Value) -> usize {
        self.raw(op.to_string().as_bytes())
    }

    fn raw(&mut self, line: &[u8]) -> usize {
        self.lines.push(line.to_vec());
        self.lines.len() - 1
    }

    fn run(&self, mode: &str) -> Replies {
        self.run_with(mode, None)
    }

    /// Sends everything, closes stdin, then checks for exactly one JSON object per input line.
    fn run_with(&self, mode: &str, db: Option<&Path>) -> Replies {
        let mut command = Command::new(env!("CARGO_BIN_EXE_psionic-strategies-cli"));
        command.args(["run", "--mode", mode]);
        if let Some(path) = db {
            command.arg("--db").arg(path);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn CLI");

        let mut input = Vec::new();
        for line in &self.lines {
            input.extend_from_slice(line);
            input.push(b'\n');
        }
        let mut stdin = child.stdin.take().unwrap();
        // A dead child shows up below as missing replies, so a broken pipe is not reported here.
        let writer = thread::spawn(move || drop(stdin.write_all(&input)));

        let mut stdout = child.stdout.take().unwrap();
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let result = stdout.read_to_end(&mut bytes).map(|_| bytes);
            drop(sender.send(result));
        });
        let received = receiver.recv_timeout(RUN_LIMIT);
        if received.is_err() {
            drop(child.kill());
        }
        let status = child.wait().expect("wait for CLI");
        writer.join().unwrap();
        let bytes = received
            .unwrap_or_else(|_| panic!("mode {mode}: no end of output within {RUN_LIMIT:?}"))
            .expect("read stdout");

        let text = String::from_utf8(bytes).expect("stdout is UTF-8");
        let values: Vec<Value> = text
            .lines()
            .map(|line| {
                let value: Value = serde_json::from_str(line)
                    .unwrap_or_else(|e| panic!("mode {mode}: reply is not JSON ({e}): {line}"));
                assert!(
                    value.is_object(),
                    "mode {mode}: reply is not an object: {line}"
                );
                value
            })
            .collect();
        assert_eq!(
            values.len(),
            self.lines.len(),
            "mode {mode}: need one reply per input line (exit {status}); last reply: {:?}",
            values.last()
        );
        Replies { text, values }
    }
}

struct Replies {
    text: String,
    values: Vec<Value>,
}

impl Replies {
    fn ok(&self, at: usize) -> &Value {
        let reply = &self.values[at];
        assert_eq!(reply["ok"], json!(true), "reply {at} should be ok: {reply}");
        assert!(
            reply.get("error").is_none(),
            "reply {at} is both ok and error: {reply}"
        );
        reply
    }

    fn is_error(&self, at: usize) -> bool {
        self.values[at].get("error").is_some()
    }

    fn assert_error(&self, at: usize, what: &str) {
        let reply = &self.values[at];
        assert!(self.is_error(at), "{what}: expected an error, got {reply}");
        assert_ne!(
            reply["ok"],
            json!(true),
            "{what}: error reply also says ok: {reply}"
        );
    }

    fn ids(&self, at: usize) -> Vec<i64> {
        let reply = &self.values[at];
        reply["ids"]
            .as_array()
            .unwrap_or_else(|| panic!("reply {at} has no ids array: {reply}"))
            .iter()
            .map(|id| {
                id.as_i64()
                    .unwrap_or_else(|| panic!("id is not an i64: {reply}"))
            })
            .collect()
    }

    fn id_set(&self, at: usize) -> BTreeSet<i64> {
        self.ids(at).into_iter().collect()
    }

    fn state(&self, at: usize) -> &str {
        let state = self.ok(at)["state"]
            .as_str()
            .expect("outcome reply has a state");
        assert!(
            ["candidate", "promoted", "retired"].contains(&state),
            "unknown state {state}"
        );
        state
    }

    fn strategies(&self, at: usize) -> &[Value] {
        let reply = &self.values[at];
        reply["strategies"]
            .as_array()
            .unwrap_or_else(|| panic!("reply {at} has no strategies array: {reply}"))
    }

    fn strategy(&self, at: usize, name: &str) -> &Value {
        self.strategies(at)
            .iter()
            .find(|s| s["name"] == json!(name))
            .unwrap_or_else(|| panic!("strategy {name} not listed: {}", self.values[at]))
    }
}

#[derive(Clone, Copy)]
struct Who {
    user: &'static str,
    profile: &'static str,
}

const ANA: Who = Who {
    user: "ana",
    profile: "work",
};
const ANA_HOME: Who = Who {
    user: "ana",
    profile: "home",
};
const BEN: Who = Who {
    user: "ben",
    profile: "work",
};

impl Who {
    fn entry(self, id: i64, project: &str, ts: i64, text: &str) -> Value {
        json!({"op": "entry", "id": id, "user": self.user, "profile": self.profile, "project": project,
               "session": format!("chat-{id}"), "seq": 0, "ts": ts, "role": "user", "text": text})
    }

    fn search(self, qid: &str, project: &str, query: &str, ts: i64, k: usize) -> Value {
        json!({"op": "search", "qid": qid, "user": self.user, "profile": self.profile,
               "project": project, "query": query, "ts": ts, "k": k})
    }

    fn learn(self, session: &str, project: &str, query: &str, ts: i64, gold: &[i64]) -> Value {
        json!({"op": "learn", "user": self.user, "profile": self.profile, "project": project,
               "session": session, "query": query, "ts": ts, "gold": gold})
    }

    fn save(self, name: &str, session: &str, sql: &str, ts: i64) -> Value {
        self.save_since(name, session, sql, ts, None)
    }

    fn save_since(
        self,
        name: &str,
        session: &str,
        sql: &str,
        ts: i64,
        since_days: Option<i64>,
    ) -> Value {
        json!({"op": "save_strategy", "user": self.user, "profile": self.profile, "session": session,
               "name": name, "when": "finishing a pull request", "sql": sql,
               "phrasings": ["ship it", "wrap this up"], "since_days": since_days, "ts": ts})
    }

    fn outcome(self, name: &str, session: &str, success: bool, ts: i64) -> Value {
        json!({"op": "outcome", "user": self.user, "profile": self.profile, "name": name,
               "session": session, "success": success, "ts": ts})
    }

    fn run_strategy(self, name: &str, project: &str, query: &str, ts: i64) -> Value {
        json!({"op": "run_strategy", "user": self.user, "profile": self.profile, "name": name,
               "project": project, "query": query, "ts": ts})
    }

    fn strategies(self) -> Value {
        json!({"op": "strategies", "user": self.user, "profile": self.profile})
    }
}

/// A fresh database directory, removed on drop.
struct TempDb(PathBuf);

impl TempDb {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("cli-contract-{}-{name}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> PathBuf {
        self.0.join("memory.db")
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.0));
    }
}

const ALL_ROWS: &str = "SELECT id FROM my_entries ORDER BY id";
const PR_QUERY: &str = "about to finish the pull request on the invoice exporter";

const CHATTER: [&str; 10] = [
    "the kafka consumer lags after midnight, have a look",
    "rename the parser struct to TokenReader",
    "why does the login page flicker in safari",
    "bump the postgres image to sixteen",
    "the thermometer widget shows fahrenheit in berlin",
    "split the scheduler loop into two functions",
    "docker build is slow, cache the npm layer",
    "the avatar upload fails for big png files",
    "add an index on orders by customer",
    "trace where the memory leak starts",
];

fn chatter(script: &mut Script, who: Who, first_id: i64, project: &str, ts: i64) {
    for (i, text) in (0i64..).zip(CHATTER) {
        script.op(who.entry(first_id + i, project, ts + i * 60, text));
    }
}

fn assert_search_shape(ids: &[i64], k: usize, allowed: &BTreeSet<i64>, what: &str) {
    assert!(ids.len() <= k, "{what}: more than k={k} ids: {ids:?}");
    let unique: BTreeSet<i64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "{what}: duplicate ids: {ids:?}");
    assert!(
        unique.is_subset(allowed),
        "{what}: ids outside {allowed:?}: {ids:?}"
    );
}

// ---------------------------------------------------------------- protocol

#[test]
fn every_op_replies_in_order_with_its_documented_shape() {
    for mode in MODES {
        let mut s = Script::default();
        let entry = s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
        chatter(&mut s, ANA, 10, "alpha", T0 + 100);
        let first = s.op(ANA.search("q-first", "alpha", CHATTER[1], T0 + DAY, 3));
        let save = s.op(ANA.save("all", "s1", ALL_ROWS, T0 + DAY));
        let outcome = s.op(ANA.outcome("all", "s2", true, T0 + DAY + 1));
        let run = s.op(ANA.run_strategy("all", "alpha", "x", T0 + DAY + 2));
        let list = s.op(ANA.strategies());
        let learn = s.op(ANA.learn("s3", "alpha", PR_QUERY, T0 + DAY + 3, &[1]));
        let second = s.op(ANA.search("q-second", "alpha", CHATTER[2], T0 + 2 * DAY, 1));
        let r = s.run(mode);

        r.ok(entry);
        r.ok(save);
        r.state(outcome);
        assert!(
            r.ok(learn)["strategies"].is_u64(),
            "{mode}: {}",
            r.values[learn]
        );
        assert_eq!(r.values[first]["qid"], json!("q-first"));
        assert_eq!(r.values[second]["qid"], json!("q-second"));
        let known: BTreeSet<i64> = (10..20).chain([1]).collect();
        assert_search_shape(&r.ids(first), 3, &known, mode);
        assert_search_shape(&r.ids(second), 1, &known, mode);
        assert_eq!(r.id_set(run), known, "{mode}: strategy selects every entry");

        let row = r.strategy(list, "all");
        assert!(row["state"].is_string(), "{row}");
        for field in ["score", "wins", "losses"] {
            assert!(row[field].is_number(), "{field}: {row}");
        }
        assert_eq!(row["phrasings"], json!(["ship it", "wrap this up"]));
    }
}

#[test]
fn searching_an_entrys_own_words_finds_it_in_every_mode() {
    for mode in MODES {
        let mut s = Script::default();
        chatter(&mut s, ANA, 1, "alpha", T0);
        let asked: Vec<usize> = CHATTER
            .iter()
            .map(|text| s.op(ANA.search("q", "alpha", text, T0 + DAY, 5)))
            .collect();
        let r = s.run(mode);
        for (id, at) in (1i64..).zip(asked) {
            let ids = r.ids(at);
            assert!(ids.contains(&id), "{mode}: entry {id} missing from {ids:?}");
            if mode == "vector" {
                assert_eq!(ids[0], id, "identical text has the highest cosine: {ids:?}");
            }
        }
    }
}

#[test]
fn fts_mode_returns_nothing_when_no_term_matches() {
    let mut s = Script::default();
    chatter(&mut s, ANA, 1, "alpha", T0);
    let at = s.op(ANA.search("q", "alpha", "zzqxv wqqkj", T0 + DAY, 5));
    assert_eq!(s.run("fts").ids(at), Vec::<i64>::new());
}

#[test]
fn unusual_but_valid_values_are_accepted() {
    // Above 2^53: ids must not pass through a float.
    let big = 9_007_199_254_740_993_i64;
    let text = "naïve café \"quoted\" 変更 🚀\nsecond line\tDROP TABLE entries; --";
    for mode in MODES {
        let mut s = Script::default();
        let entry = s.op(ANA.entry(big, "álpha \"x\"", T0, text));
        s.op(ANA.save("all", "s1", ALL_ROWS, T0 + 1));
        let run = s.op(ANA.run_strategy("all", "alpha", "it's", T0 + 2));
        let queries = [
            text,
            "\"unbalanced AND (",
            "NEAR( * ^ col:x -",
            "OR",
            "???",
            "it's 100% done;",
        ];
        let asked = queries.map(|q| s.op(ANA.search("q", "alpha", q, T0 + 2, 5)));
        let r = s.run(mode);
        r.ok(entry);
        assert_eq!(r.ids(run), [big]);
        assert_eq!(r.ids(asked[0]), [big], "{mode}");
        for (query, at) in queries.iter().zip(asked) {
            assert_search_shape(&r.ids(at), 5, &[big].into(), &format!("{mode} {query}"));
        }
    }
}

// ---------------------------------------------------------------- bad input

#[test]
fn bad_lines_get_an_error_and_later_lines_still_work() {
    let bad: [&[u8]; 12] = [
        b"not json",
        b"{\"op\":\"search\",\"qid\":",
        b"[1,2,3]",
        b"42",
        b"null",
        b"{}",
        b"{\"op\":\"no_such_op\"}",
        b"{\"op\":7}",
        br#"{"op":"entry","id":900,"user":"ana","profile":"work","project":"alpha","session":"s","seq":0,"ts":1700000000,"role":"user"}"#,
        br#"{"op":"entry","id":"900","user":"ana","profile":"work","project":"alpha","session":"s","seq":0,"ts":1700000000,"role":"user","text":"kafka"}"#,
        br#"{"op":"entry","id":900,"profile":"work","project":"alpha","session":"s","seq":0,"ts":1700000000,"role":"user","text":"kafka"}"#,
        br#"{"op":"search","qid":"q","user":"ana","profile":"work","project":"alpha","ts":1700000000,"k":5}"#,
    ];
    for mode in MODES {
        let mut s = Script::default();
        s.op(ANA.save("all", "s0", ALL_ROWS, T0));
        let mut checks = Vec::new();
        for (id, line) in (1i64..).zip(bad) {
            let broken = s.raw(line);
            let entry = s.op(ANA.entry(id, "alpha", T0 + id, CHATTER[0]));
            let search = s.op(ANA.search(&format!("q{id}"), "alpha", CHATTER[0], T0 + DAY, 50));
            checks.push((id, line, broken, entry, search));
        }
        let all = s.op(ANA.run_strategy("all", "alpha", "x", T0 + DAY));
        let r = s.run(mode);
        for (id, line, broken, entry, search) in checks {
            r.assert_error(
                broken,
                &format!("{mode}: {}", String::from_utf8_lossy(line)),
            );
            r.ok(entry);
            assert_eq!(r.values[search]["qid"], json!(format!("q{id}")), "{mode}");
            assert_search_shape(&r.ids(search), 50, &(1..=id).collect(), mode);
        }
        assert_eq!(
            r.id_set(all),
            (1..=12).collect(),
            "{mode}: rejected entries were stored"
        );
    }
}

#[test]
fn a_line_that_is_not_utf8_is_an_error_not_the_end() {
    let mut s = Script::default();
    let broken = s.raw(b"{\"op\":\"strategies\",\"user\":\"\xff\xfe\",\"profile\":\"work\"}");
    let after = s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
    let r = s.run("full");
    r.assert_error(broken, "invalid UTF-8");
    r.ok(after);
}

#[test]
fn forbidden_strategy_sql_is_refused_and_nothing_is_saved() {
    let forbidden = [
        "this is not sql",
        "SELECT nope FROM my_entries",
        "SELECT id FROM my_entries WHERE user_id = 'ben'",
        "SELECT id FROM entries",
        "SELECT entry_id FROM entry_vecs",
        "SELECT rowid FROM entries_fts",
        "SELECT id FROM retrieval_strategies",
        "SELECT strategy_id FROM strategy_outcomes",
        "SELECT rowid FROM sqlite_master",
        "SELECT id FROM my_entries UNION SELECT id FROM entries",
        "DELETE FROM entries",
        "INSERT INTO entries(id) VALUES (99)",
        "UPDATE entries SET text = 'x'",
        "CREATE TABLE t(x)",
        "DROP TABLE entries",
        "PRAGMA user_version",
        "ATTACH DATABASE ':memory:' AS other",
        "SELECT id FROM my_entries; DELETE FROM entries",
        "SELECT id FROM my_entries; SELECT id FROM my_entries",
        "SELECT load_extension('x')",
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT max(x) FROM n",
    ];
    let mut s = Script::default();
    s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
    s.op(BEN.entry(2, "alpha", T0, CHATTER[1]));
    let saves = forbidden.map(|sql| s.op(ANA.save("bad", "s1", sql, T0 + 10)));
    let list = s.op(ANA.strategies());
    let run = s.op(ANA.run_strategy("bad", "alpha", "x", T0 + 20));
    let good = s.op(ANA.save("good", "s1", ALL_ROWS, T0 + 30));
    let rows = s.op(ANA.run_strategy("good", "alpha", "x", T0 + 40));
    let r = s.run("full");
    for (sql, at) in forbidden.iter().zip(saves) {
        r.assert_error(at, sql);
    }
    assert!(r.strategies(list).is_empty(), "{}", r.values[list]);
    r.assert_error(run, "strategy that was never saved");
    r.ok(good);
    assert_eq!(r.ids(rows), [1]);
}

#[test]
fn unknown_strategy_names_are_errors() {
    for mode in MODES {
        let mut s = Script::default();
        let run = s.op(ANA.run_strategy("ghost", "alpha", "x", T0));
        let outcome = s.op(ANA.outcome("ghost", "s1", true, T0));
        let list = s.op(ANA.strategies());
        let r = s.run(mode);
        r.assert_error(run, "run_strategy on an unknown name");
        r.assert_error(outcome, "outcome on an unknown name");
        assert!(r.strategies(list).is_empty());
    }
}

// ---------------------------------------------------------------- strategy SQL

#[test]
fn strategy_sql_gets_its_bound_parameters() {
    let now = T0 + 100 * DAY;
    let mut s = Script::default();
    s.op(ANA.entry(1, "alpha", now - 40 * DAY, "old alpha apricot"));
    s.op(ANA.entry(2, "beta", now - 2 * DAY, "new beta apricot"));
    s.op(ANA.entry(3, "alpha", now - DAY, "new alpha walnut"));
    s.op(ANA.save(
        "project",
        "s",
        "SELECT id FROM my_entries WHERE project = :project",
        now,
    ));
    s.op(ANA.save(
        "query",
        "s",
        "SELECT id FROM my_entries WHERE instr(text, :query) > 0",
        now,
    ));
    let window = "SELECT id FROM my_entries WHERE ts >= :since AND ts <= :until";
    s.op(ANA.save_since("window", "s", window, now, Some(10)));
    let alpha = s.op(ANA.run_strategy("project", "alpha", "x", now));
    let beta = s.op(ANA.run_strategy("project", "beta", "x", now));
    let query = s.op(ANA.run_strategy("query", "alpha", "apricot", now));
    let recent = s.op(ANA.run_strategy("window", "alpha", "x", now));
    let r = s.run("full");
    assert_eq!(r.id_set(alpha), [1, 3].into());
    assert_eq!(r.id_set(beta), [2].into());
    assert_eq!(r.id_set(query), [1, 2].into());
    assert_eq!(r.id_set(recent), [2, 3].into());
}

#[test]
fn a_strategy_never_yields_more_than_200_rows() {
    let mut s = Script::default();
    for id in 1..=250 {
        s.op(ANA.entry(id, "alpha", T0 + id, "bump the version"));
    }
    s.op(ANA.save("all", "s", ALL_ROWS, T0 + DAY));
    let run = s.op(ANA.run_strategy("all", "alpha", "x", T0 + DAY));
    let r = s.run("full");
    // The contract does not say whether the cap truncates or fails, so both pass.
    assert!(r.is_error(run) || r.ids(run).len() <= 200);
}

// ---------------------------------------------------------------- scope

#[test]
fn other_scopes_never_show_up() {
    for mode in MODES {
        let mut s = Script::default();
        s.op(ANA.entry(
            1,
            "shared",
            T0,
            "squash the commits and add a changelog line",
        ));
        s.op(BEN.entry(
            2,
            "shared",
            T0,
            "never squash, keep every commit, no changelog",
        ));
        s.op(ANA_HOME.entry(3, "shared", T0, "paint the garden fence green"));
        let mut asked = Vec::new();
        for (who, own) in [(ANA, 1), (BEN, 2), (ANA_HOME, 3)] {
            for query in ["squash commits changelog", "paint the garden fence green"] {
                asked.push((own, s.op(who.search("q", "shared", query, T0 + DAY, 10))));
            }
        }
        // Literal ids from other scopes must be discarded.
        let literal = "SELECT id FROM my_entries UNION SELECT 1 UNION SELECT 2 UNION SELECT 3 UNION SELECT 777";
        let save = s.op(ANA.save("probe", "s1", literal, T0 + DAY));
        let own = s.op(ANA.run_strategy("probe", "shared", "x", T0 + DAY));
        let before = s.op(ANA.strategies());
        let mut foreign = Vec::new();
        for who in [BEN, ANA_HOME] {
            let list = s.op(who.strategies());
            let run = s.op(who.run_strategy("probe", "shared", "x", T0 + DAY));
            s.op(who.outcome("probe", "s9", false, T0 + DAY));
            foreign.push((list, run));
        }
        let after = s.op(ANA.strategies());
        let r = s.run(mode);
        for (own, at) in asked {
            assert_search_shape(&r.ids(at), 10, &[own].into(), mode);
        }
        r.ok(save);
        assert_eq!(r.ids(own), [1], "{mode}");
        for (list, run) in foreign {
            assert!(r.strategies(list).is_empty(), "{mode}: {}", r.values[list]);
            r.assert_error(run, "strategy of another scope");
        }
        assert_eq!(
            r.values[before], r.values[after],
            "{mode}: a foreign vote was counted"
        );
    }
}

#[test]
fn another_scopes_data_does_not_change_my_ranking() {
    let queries = ["changelog rebase", "kafka scheduler memory", PR_QUERY];
    for mode in MODES {
        let build = |with_foreign: bool| {
            let mut s = Script::default();
            for (id, text) in [
                (1, "changelog changelog first, then the summary"),
                (2, "rebase onto main before you open it"),
                (3, "a changelog line and a rebase please"),
            ] {
                s.op(ANA.entry(id, "alpha", T0 + id, text));
            }
            chatter(&mut s, ANA, 10, "alpha", T0 + 100);
            if with_foreign {
                // Skews global term statistics: "changelog" becomes common, "rebase" stays rare.
                for i in 0..40 {
                    let who = if i % 2 == 0 { BEN } else { ANA_HOME };
                    s.op(who.entry(
                        1000 + i,
                        "alpha",
                        T0 + 200 + i,
                        "changelog kafka changelog memory",
                    ));
                }
                s.op(BEN.save("ben", "s1", ALL_ROWS, T0 + DAY));
                s.op(BEN.learn("s2", "alpha", PR_QUERY, T0 + DAY, &[1000, 1002]));
            }
            let asked = queries.map(|q| s.op(ANA.search("q", "alpha", q, T0 + 2 * DAY, 10)));
            let r = s.run(mode);
            asked.map(|at| r.ids(at))
        };
        assert_eq!(
            build(false),
            build(true),
            "{mode}: foreign rows changed the results"
        );
    }
}

// ---------------------------------------------------------------- time

#[test]
fn rows_newer_than_the_query_are_never_returned() {
    for mode in MODES {
        let mut s = Script::default();
        for id in 1..=8 {
            s.op(ANA.entry(
                id,
                "alpha",
                T0 + id * DAY,
                "add the changelog line before merging",
            ));
        }
        s.op(ANA.save("all", "s1", ALL_ROWS, T0 + 20 * DAY));
        let mut asked = Vec::new();
        // Newest first, so a cached later answer would leak into an earlier query.
        for day in (0..=8).rev() {
            let ts = T0 + day * DAY + DAY / 2;
            let search = s.op(ANA.search("q", "alpha", "changelog line before merging", ts, 20));
            let run = s.op(ANA.run_strategy("all", "alpha", "x", ts));
            asked.push((day, search, run));
        }
        let r = s.run(mode);
        for (day, search, run) in asked {
            let visible: BTreeSet<i64> = (1..=day).collect();
            let ids = r.ids(search);
            assert_search_shape(&ids, 20, &visible, &format!("{mode} day {day}"));
            assert_eq!(ids.is_empty(), day == 0, "{mode} day {day}: {ids:?}");
            assert_eq!(r.id_set(run), visible, "{mode} day {day}: run_strategy");
        }
    }
}

// ---------------------------------------------------------------- determinism

#[test]
fn the_same_input_gives_byte_identical_output() {
    for mode in MODES {
        let mut s = Script::default();
        for (block, who) in (0i64..).zip([ANA, BEN, ANA_HOME]) {
            for copy in 0..3 {
                // Repeated texts force ties.
                chatter(
                    &mut s,
                    who,
                    block * 1000 + copy * 100 + 1,
                    ["alpha", "beta", "alpha"][copy as usize],
                    T0,
                );
            }
            for n in 0..6 {
                let session = format!("s{n}");
                let gold = [block * 1000 + 1 + n, block * 1000 + 101 + n];
                s.op(who.learn(&session, "alpha", PR_QUERY, T0 + (n + 1) * DAY, &gold));
            }
            s.op(who.save("all", "s1", ALL_ROWS, T0 + 7 * DAY));
            s.op(who.outcome("all", "s2", block % 2 == 0, T0 + 7 * DAY));
            s.op(who.strategies());
            for query in [PR_QUERY, "the", CHATTER[3], "slow build memory"] {
                s.op(who.search("q", "beta", query, T0 + 8 * DAY, 12));
            }
            s.op(who.run_strategy("all", "beta", "x", T0 + 8 * DAY));
        }
        let first = s.run(mode).text;
        for _ in 0..2 {
            assert_eq!(
                first,
                s.run(mode).text,
                "{mode}: output differs between runs"
            );
        }
    }
}

#[test]
fn equal_scores_are_ordered_by_entry_id() {
    // Only the single-signal modes guarantee a tie here. The direction is not in the contract.
    for mode in ["fts", "vector"] {
        let mut s = Script::default();
        for id in [50, 20, 90, 10, 70, 40] {
            s.op(ANA.entry(id, "alpha", T0, "tag the release"));
        }
        let at = s.op(ANA.search("q", "alpha", "tag the release", T0 + DAY, 6));
        let ids = s.run(mode).ids(at);
        assert!(!ids.is_empty(), "{mode}");
        assert!(
            ids.is_sorted() || ids.iter().rev().is_sorted(),
            "{mode}: ties are not in id order: {ids:?}"
        );
    }
}

// ---------------------------------------------------------------- transfer between projects

#[test]
fn search_reaches_the_users_other_projects() {
    let evidence = "squash it into one commit and ping Marta in the release channel";
    for mode in MODES {
        let mut s = Script::default();
        s.op(ANA.entry(1, "alpha", T0, evidence));
        chatter(&mut s, ANA, 10, "beta", T0 + 100);
        let known = s.op(ANA.search("q", "beta", evidence, T0 + DAY, 5));
        let unseen = s.op(ANA.search("q", "brand-new", evidence, T0 + DAY, 5));
        let r = s.run(mode);
        for at in [known, unseen] {
            assert!(r.ids(at).contains(&1), "{mode}: {}", r.values[at]);
        }
    }
}

const WRAP_UP: [&str; 5] = [
    "squash it and put a changelog line under unreleased",
    "you forgot the changelog line again, squash and push",
    "changelog line is missing, then squash",
    "ok squash it, changelog line goes under unreleased",
    "add the changelog line, squash, done",
];

/// Five verified sessions in project `alpha`, one per wrap-up turn (ids 1..=5), amid unrelated talk.
fn learned_in_alpha() -> Script {
    let mut s = Script::default();
    for (id, text) in (1i64..).zip(WRAP_UP) {
        s.op(ANA.entry(id, "alpha", T0 + id * DAY, text));
    }
    chatter(&mut s, ANA, 100, "alpha", T0 + 6 * DAY);
    chatter(&mut s, ANA_HOME, 200, "alpha", T0 + 6 * DAY);
    for n in 1..=5 {
        s.op(ANA.learn(
            &format!("rlm-{n}"),
            "alpha",
            PR_QUERY,
            T0 + 7 * DAY + n * 3600,
            &[1, 2, 3, 4, 5],
        ));
    }
    s
}

#[test]
fn what_is_learned_in_one_project_applies_in_the_others() {
    let now = T0 + 8 * DAY;
    let mut s = learned_in_alpha();
    let last_learn = s.lines.len() - 1;
    let list = s.op(ANA.strategies());
    let other_profile = s.op(ANA_HOME.strategies());
    let found = s.op(ANA.search("q", "beta", PR_QUERY, now, 5));
    let r = s.run("full");
    r.ok(last_learn);
    assert!(
        !r.strategies(list).is_empty(),
        "five verified sessions taught nothing"
    );
    assert!(
        r.strategies(other_profile).is_empty(),
        "learning crossed profiles"
    );
    let ids = r.ids(found);
    assert!(
        ids.iter().any(|id| (1..=5).contains(id)),
        "no learned evidence from beta: {ids:?}"
    );

    // Output is deterministic, so the learned names can be replayed in a second process.
    let mut replay = learned_in_alpha();
    let runs: Vec<usize> = r
        .strategies(list)
        .iter()
        .filter(|row| row["state"] != json!("retired"))
        .map(|row| {
            replay.op(ANA.run_strategy(row["name"].as_str().unwrap(), "beta", PR_QUERY, now))
        })
        .collect();
    let r = replay.run("full");
    let reached: BTreeSet<i64> = runs.iter().flat_map(|&at| r.ids(at)).collect();
    assert!(
        reached.iter().any(|id| (1..=5).contains(id)),
        "no strategy learned in alpha finds the evidence from beta: {reached:?}"
    );
}

// ---------------------------------------------------------------- supersession

#[test]
fn a_superseded_statement_ranks_below_its_replacement() {
    let pairs = [
        (
            "put the changelog entry at the top of the PR description",
            "no, put the changelog entry at the bottom of the PR description instead",
            "where to put the changelog entry in the PR description",
        ),
        (
            "use merge commits when you land the release branch",
            "stop, not merge commits, use a squash commit when you land the release branch",
            "how to land the release branch, merge commits or squash",
        ),
        (
            "post the deploy summary in the ops channel",
            "actually post the deploy summary in the team channel now, not the ops channel",
            "which channel to post the deploy summary in",
        ),
    ];
    for (old_text, new_text, query) in pairs {
        // The second pass gives the older entry the larger id: recency comes from ts, not from the id.
        for (old, new) in [(1, 2), (2, 1)] {
            let mut s = Script::default();
            s.op(ANA.entry(old, "alpha", T0, old_text));
            chatter(&mut s, ANA, 10, "alpha", T0 + 20 * DAY);
            s.op(ANA.entry(new, "alpha", T0 + 40 * DAY, new_text));
            let between = s.op(ANA.search("q", "alpha", query, T0 + 30 * DAY, 5));
            let after = s.op(ANA.search("q", "alpha", query, T0 + 45 * DAY, 5));
            let r = s.run("full");
            assert!(
                r.ids(between).contains(&old),
                "before the change, {old_text:?} is current"
            );
            let ids = r.ids(after);
            let rank = |id: i64| ids.iter().position(|&x| x == id);
            let new_rank =
                rank(new).unwrap_or_else(|| panic!("replacement {new_text:?} missing: {ids:?}"));
            if let Some(old_rank) = rank(old) {
                assert!(
                    new_rank < old_rank,
                    "{old_text:?} still ranks above {new_text:?}: {ids:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------- strategy life cycle

const WINS: i64 = 40;
const LOSSES: i64 = 400;

/// Many wins minutes apart: enough for any confidence bound, too quick for ageing to matter.
fn promote(s: &mut Script, name: &str) -> Vec<usize> {
    (0..WINS)
        .map(|n| s.op(ANA.outcome(name, &format!("win-{n}"), true, T0 + DAY + n * 600)))
        .collect()
}

/// One failure a day for over a year: old wins fade under any sensible half-life.
fn fail_until_retired(s: &mut Script, name: &str) -> Vec<usize> {
    (0..LOSSES)
        .map(|n| s.op(ANA.outcome(name, &format!("loss-{n}"), false, T0 + (n + 2) * DAY)))
        .collect()
}

const AFTER_LOSSES: i64 = T0 + (LOSSES + 3) * DAY;

#[test]
fn one_session_has_one_vote() {
    for mode in MODES {
        let mut s = Script::default();
        s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
        s.op(ANA.save("rule", "s1", ALL_ROWS, T0 + 1));
        let fresh = s.op(ANA.strategies());
        let repeats: Vec<usize> = (0..WINS)
            .map(|n| s.op(ANA.outcome("rule", "s1", true, T0 + 2 + n)))
            .collect();
        let repeated = s.op(ANA.strategies());
        s.op(ANA.outcome("rule", "s1", false, T0 + 100));
        s.op(ANA.outcome("rule", "s1", true, T0 + 101));
        let flipped = s.op(ANA.strategies());
        let r = s.run(mode);
        for at in repeats {
            assert_eq!(
                r.state(at),
                "candidate",
                "{mode}: promoted by a single session"
            );
        }
        for at in [fresh, repeated] {
            let row = r.strategy(at, "rule");
            assert_eq!(row["state"], json!("candidate"), "{mode}: {row}");
            let wins = row["wins"].as_f64().unwrap();
            assert!(
                (wins - 1.0).abs() < 0.01,
                "{mode}: the saving session is one win: {row}"
            );
            assert_eq!(row["losses"].as_f64(), Some(0.0), "{mode}: {row}");
        }
        // Whether the first or the last vote counts is open; that only one counts is not.
        let row = r.strategy(flipped, "rule");
        let votes = row["wins"].as_f64().unwrap() + row["losses"].as_f64().unwrap();
        assert!(
            votes < 1.01,
            "{mode}: one session voted more than once: {row}"
        );
        assert_ne!(row["state"], json!("promoted"), "{mode}: {row}");
    }
}

#[test]
fn learning_from_one_session_repeatedly_does_not_promote() {
    let mut s = Script::default();
    for (id, text) in (1i64..).zip(WRAP_UP) {
        s.op(ANA.entry(id, "alpha", T0 + id, text));
    }
    for n in 0..20 {
        s.op(ANA.learn(
            "only-session",
            "alpha",
            PR_QUERY,
            T0 + DAY + n,
            &[1, 2, 3, 4, 5],
        ));
    }
    let list = s.op(ANA.strategies());
    let r = s.run("full");
    for row in r.strategies(list) {
        assert_ne!(row["state"], json!("promoted"), "{row}");
        assert!(row["wins"].as_f64().unwrap() < 1.01, "{row}");
    }
}

#[test]
fn promotion_needs_wins_from_two_sessions() {
    let mut s = Script::default();
    s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
    s.op(ANA.save("mixed", "s1", ALL_ROWS, T0 + 1));
    let loss = s.op(ANA.outcome("mixed", "s2", false, T0 + 2));
    s.op(ANA.save("solid", "s1", ALL_ROWS, T0 + 1));
    let saved = s.op(ANA.strategies());
    let wins = promote(&mut s, "solid");
    let listed = s.op(ANA.strategies());
    let r = s.run("full");
    assert_ne!(r.state(loss), "promoted", "one win and one loss");
    assert_eq!(r.strategy(saved, "solid")["state"], json!("candidate"));

    let states: Vec<&str> = wins.iter().map(|&at| r.state(at)).collect();
    let first = states.iter().position(|&state| state == "promoted");
    let first = first.unwrap_or_else(|| panic!("{WINS} straight wins never promote: {states:?}"));
    assert!(
        states[..first].iter().all(|&state| state == "candidate"),
        "{states:?}"
    );
    assert!(
        states[first..].iter().all(|&state| state == "promoted"),
        "wins only: {states:?}"
    );
    assert_eq!(r.strategy(listed, "solid")["state"], json!("promoted"));
}

#[test]
fn failures_lower_the_score_then_demote_then_retire() {
    let mut s = Script::default();
    s.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
    s.op(ANA.save("rule", "s1", ALL_ROWS, T0 + 1));
    promote(&mut s, "rule");
    let peak = s.op(ANA.strategies());
    let works = s.op(ANA.run_strategy("rule", "alpha", "x", T0 + 2 * DAY - 1));
    // Extra sessions ahead of the long run, so the drop is visible before retirement can hide the row.
    s.op(ANA.outcome("rule", "early-loss", false, T0 + 2 * DAY - 1));
    let dented = s.op(ANA.strategies());
    let losses = fail_until_retired(&mut s, "rule");
    let run = s.op(ANA.run_strategy("rule", "alpha", "x", AFTER_LOSSES));
    let list = s.op(ANA.strategies());
    let r = s.run("full");

    assert_eq!(r.strategy(peak, "rule")["state"], json!("promoted"));
    assert_eq!(r.ids(works), [1]);
    let score = |at: usize| r.strategy(at, "rule")["score"].as_f64().unwrap();
    assert!(
        score(dented) < score(peak),
        "a failure did not lower the score"
    );

    // Outcomes sent after retirement may be refused, so only the states up to that point are read.
    let mut states = Vec::new();
    for &at in &losses {
        states.push(r.state(at));
        if states.last() == Some(&"retired") {
            break;
        }
    }
    assert_eq!(
        states.last(),
        Some(&"retired"),
        "{LOSSES} straight failures never retire"
    );
    let order = |state: &str| {
        ["promoted", "candidate", "retired"]
            .iter()
            .position(|&s| s == state)
    };
    assert!(
        states.is_sorted_by_key(|state| order(state)),
        "failures moved the state up: {states:?}"
    );
    assert!(
        states.contains(&"candidate"),
        "retired without being demoted first: {states:?}"
    );
    for &at in &losses[states.len()..] {
        assert!(
            r.is_error(at) || r.state(at) == "retired",
            "came back on a failure: {}",
            r.values[at]
        );
    }

    r.assert_error(run, "run_strategy on a retired strategy");
    for row in r.strategies(list) {
        assert_eq!(row["state"], json!("retired"), "{row}");
    }
}

#[test]
fn a_retired_strategy_does_not_affect_search() {
    let build = |with_retired: bool| {
        let mut s = Script::default();
        s.op(ANA.entry(1, "alpha", T0, "tea, no sugar"));
        chatter(&mut s, ANA, 10, "alpha", T0 + 100);
        if with_retired {
            s.op(ANA.save(
                "rule",
                "s1",
                "SELECT id FROM my_entries WHERE id = 1",
                T0 + DAY - 1,
            ));
            fail_until_retired(&mut s, "rule");
        }
        let run = s.op(ANA.run_strategy("rule", "alpha", "x", AFTER_LOSSES));
        // The query repeats the strategy's `when` text, the best possible match for it.
        let at = s.op(ANA.search("q", "alpha", "finishing a pull request", AFTER_LOSSES, 5));
        let r = s.run("full");
        r.assert_error(run, "retired or unknown");
        r.ids(at)
    };
    assert_eq!(build(false), build(true));
}

// ---------------------------------------------------------------- modes

#[test]
fn learn_does_nothing_outside_full_mode() {
    for mode in ["fts", "vector", "hybrid"] {
        let build = |with_learn: bool| {
            let mut s = Script::default();
            for (id, text) in (1i64..).zip(WRAP_UP) {
                s.op(ANA.entry(id, "alpha", T0 + id, text));
            }
            chatter(&mut s, ANA, 10, "alpha", T0 + 100);
            let mut learns = Vec::new();
            if with_learn {
                for n in 0..5 {
                    let session = format!("s{n}");
                    learns.push(s.op(ANA.learn(
                        &session,
                        "alpha",
                        PR_QUERY,
                        T0 + DAY + n,
                        &[1, 2, 3],
                    )));
                }
            }
            let list = s.op(ANA.strategies());
            let at = s.op(ANA.search("q", "beta", PR_QUERY, T0 + 2 * DAY, 10));
            let r = s.run(mode);
            for learn in learns {
                assert_eq!(r.ok(learn)["strategies"], json!(0), "{mode}");
            }
            assert!(r.strategies(list).is_empty(), "{mode}: {}", r.values[list]);
            r.ids(at)
        };
        assert_eq!(
            build(false),
            build(true),
            "{mode}: learn changed the search results"
        );
    }
}

#[test]
fn saved_strategies_do_not_affect_search_outside_full_mode() {
    for mode in ["fts", "vector", "hybrid"] {
        let build = |with_strategy: bool| {
            let mut s = Script::default();
            s.op(ANA.entry(1, "alpha", T0, "tea, no sugar"));
            chatter(&mut s, ANA, 10, "alpha", T0 + 100);
            if with_strategy {
                s.op(ANA.save(
                    "rule",
                    "s1",
                    "SELECT id FROM my_entries WHERE id = 1",
                    T0 + DAY - 1,
                ));
                promote(&mut s, "rule");
            }
            let at = s.op(ANA.search("q", "alpha", "finishing a pull request", T0 + 3 * DAY, 5));
            s.run(mode).ids(at)
        };
        assert_eq!(build(false), build(true), "{mode}");
    }
}

// ---------------------------------------------------------------- persistence

#[test]
fn a_database_file_carries_everything_to_the_next_process() {
    let queries = [PR_QUERY, CHATTER[4], "changelog line"];
    let ask = |s: &mut Script| {
        let mut asked: Vec<usize> = queries
            .iter()
            .map(|q| s.op(ANA.search("q", "beta", q, AFTER_LOSSES, 5)))
            .collect();
        asked.push(s.op(ANA.strategies()));
        asked.push(s.op(ANA.run_strategy("kept", "beta", "x", AFTER_LOSSES)));
        asked.push(s.op(BEN.strategies()));
        asked
    };
    for mode in MODES {
        let mut setup = learned_in_alpha();
        setup.op(ANA.save("kept", "s1", ALL_ROWS, T0 + 8 * DAY));
        setup.op(ANA.save("dropped", "s1", ALL_ROWS, T0 + 1));
        fail_until_retired(&mut setup, "dropped");

        let mut whole = setup.clone();
        let expected_at = ask(&mut whole);
        let expected = whole.run(mode);

        let db = TempDb::new(&format!("carry-{mode}"));
        setup.run_with(mode, Some(&db.path()));
        let mut later = Script::default();
        let asked = ask(&mut later);
        let dropped = later.op(ANA.run_strategy("dropped", "beta", "x", AFTER_LOSSES));
        let same_session = later.op(ANA.outcome("kept", "s1", true, T0 + 8 * DAY + 1));
        let list = later.op(ANA.strategies());
        let r = later.run_with(mode, Some(&db.path()));

        for (&before, &now) in expected_at.iter().zip(&asked) {
            assert_eq!(
                expected.values[before], r.values[now],
                "{mode}: changed after reopening"
            );
        }
        assert_eq!(
            r.id_set(asked[4]),
            (1..=5).chain(100..110).collect(),
            "{mode}"
        );
        r.assert_error(dropped, "retired in an earlier process");
        assert_eq!(
            r.state(same_session),
            "candidate",
            "{mode}: the old vote was forgotten"
        );
        assert!(
            r.strategy(list, "kept")["wins"].as_f64().unwrap() < 1.01,
            "{mode}: voted twice"
        );
    }
}

#[test]
fn runs_without_a_database_file_share_nothing() {
    let mut first = Script::default();
    first.op(ANA.entry(1, "alpha", T0, CHATTER[0]));
    first.op(ANA.save("all", "s1", ALL_ROWS, T0 + 1));
    first.run("full");
    let mut second = Script::default();
    let list = second.op(ANA.strategies());
    let search = second.op(ANA.search("q", "alpha", CHATTER[0], T0 + DAY, 5));
    let r = second.run("full");
    assert!(r.strategies(list).is_empty());
    assert!(r.ids(search).is_empty());
}
