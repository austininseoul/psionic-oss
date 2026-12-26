#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Black-box security tests: everything goes through the CLI's JSONL protocol.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use serde_json::{Value, json};

const T0: i64 = 1_700_000_000;
const NOW: i64 = T0 + 100 * DAY;
const DAY: i64 = 86_400;
/// The SQL deadline is 2 s; the rest is slack for a loaded machine.
const REPLY_LIMIT: Duration = Duration::from_secs(15);
const MODES: [&str; 4] = ["fts", "vector", "hybrid", "full"];
/// Appears only in text owned by other scopes.
const CANARY: &str = "zirconcanary";
const ALL: &str = "SELECT id FROM my_entries";

type Scope<'a> = (&'a str, &'a str);
const ALICE: Scope = ("alice", "work");
const ALICE_HOME: Scope = ("alice", "home");
const BOB: Scope = ("bob", "work");

struct Cli {
    child: Child,
    stdin: Option<ChildStdin>,
    replies: Receiver<String>,
}

impl Drop for Cli {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Cli {
    fn new(mode: &str) -> Self {
        Self::open(mode, None)
    }

    fn open(mode: &str, db: Option<&Path>) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_psionic-strategies-cli"));
        cmd.args(["run", "--mode", mode]);
        if let Some(db) = db {
            cmd.arg("--db").arg(db);
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("start CLI");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout");
        let (tx, replies) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            stdin,
            replies,
        }
    }

    /// Closes stdin and waits for a normal exit, so that a file database is released.
    fn finish(mut self) {
        self.stdin = None;
        while self.replies.recv_timeout(REPLY_LIMIT).is_ok() {}
    }

    fn call_line(&mut self, line: &str) -> Value {
        let stdin = self.stdin.as_mut().expect("open stdin");
        writeln!(stdin, "{line}").expect("CLI must stay alive to read requests");
        let reply = self
            .replies
            .recv_timeout(REPLY_LIMIT)
            .unwrap_or_else(|e| panic!("no reply ({e}) to: {line}"));
        serde_json::from_str(&reply).unwrap_or_else(|e| panic!("bad reply {reply:?}: {e}"))
    }

    fn call(&mut self, request: Value) -> Value {
        self.call_line(&request.to_string())
    }

    fn ok(&mut self, request: Value) -> Value {
        let reply = self.call(request.clone());
        assert!(!is_error(&reply), "{request} was rejected: {reply}");
        reply
    }

    fn try_entry(&mut self, id: i64, scope: Scope, project: &str, text: &str) -> Value {
        self.call(json!({"op": "entry", "id": id, "user": scope.0, "profile": scope.1,
            "project": project, "session": "s1", "seq": id, "ts": T0 + id, "role": "user", "text": text}))
    }

    fn entry(&mut self, id: i64, scope: Scope, project: &str, text: &str) {
        let reply = self.try_entry(id, scope, project, text);
        assert_eq!(reply["ok"], true, "entry {id} in {scope:?}: {reply}");
    }

    fn save_since(
        &mut self,
        scope: Scope,
        name: &str,
        sql: &str,
        since_days: Option<i64>,
    ) -> Value {
        self.call(
            json!({"op": "save_strategy", "user": scope.0, "profile": scope.1, "session": "s1",
            "name": name, "when": "finishing a pull request", "sql": sql, "phrasings": ["wrap up"],
            "since_days": since_days, "ts": NOW}),
        )
    }

    fn save(&mut self, scope: Scope, name: &str, sql: &str) -> Value {
        self.save_since(scope, name, sql, None)
    }

    fn run_with(&mut self, scope: Scope, name: &str, project: &str, query: &str, ts: i64) -> Value {
        self.call(
            json!({"op": "run_strategy", "user": scope.0, "profile": scope.1, "name": name,
            "project": project, "query": query, "ts": ts}),
        )
    }

    fn run(&mut self, scope: Scope, name: &str) -> Value {
        self.run_with(scope, name, "api", "changelog", NOW)
    }

    fn search(&mut self, scope: Scope, query: &str, k: i64) -> Vec<i64> {
        let reply = self.ok(
            json!({"op": "search", "qid": "q", "user": scope.0, "profile": scope.1,
            "project": "api", "query": query, "ts": NOW, "k": k}),
        );
        ids(&reply)
    }

    fn strategies(&mut self, scope: Scope) -> Value {
        self.call(json!({"op": "strategies", "user": scope.0, "profile": scope.1}))
    }
}

fn is_error(reply: &Value) -> bool {
    reply.get("error").is_some()
}

fn ids(reply: &Value) -> Vec<i64> {
    reply["ids"]
        .as_array()
        .unwrap_or_else(|| panic!("no ids in {reply}"))
        .iter()
        .map(|id| {
            id.as_i64()
                .unwrap_or_else(|| panic!("non-integer id in {reply}"))
        })
        .collect()
}

fn id_set(reply: &Value) -> BTreeSet<i64> {
    ids(reply).into_iter().collect()
}

fn set(ids: &[i64]) -> BTreeSet<i64> {
    ids.iter().copied().collect()
}

/// Alice/work owns 1..=4, Alice/home owns 8001, Bob/work owns 9001 and 9002.
fn seed(cli: &mut Cli) {
    cli.entry(
        1,
        ALICE,
        "api",
        "update the changelog; then drop table notes from the PR",
    );
    cli.entry(2, ALICE, "api", "squash the commits before review");
    cli.entry(3, ALICE, "web", "put the changelog line under Unreleased");
    cli.entry(4, ALICE, "web", "ping Dana when the deploy is green");
    cli.entry(
        8001,
        ALICE_HOME,
        "api",
        &format!("{CANARY} changelog for the garden blog"),
    );
    cli.entry(
        9001,
        BOB,
        "api",
        &format!("{CANARY} changelog goes in the wiki"),
    );
    cli.entry(9002, BOB, "api", &format!("{CANARY} squash nothing"));
}

fn assert_intact(cli: &mut Cli) {
    for (scope, own) in [
        (ALICE, set(&[1, 2, 3, 4])),
        (ALICE_HOME, set(&[8001])),
        (BOB, set(&[9001, 9002])),
    ] {
        let saved = cli.save(scope, "intact", ALL);
        assert_eq!(saved["ok"], true, "{scope:?}: {saved}");
        assert_eq!(
            id_set(&cli.run(scope, "intact")),
            own,
            "{scope:?} rows changed"
        );
    }
    assert_eq!(
        id_set_of_search(cli, ALICE),
        set(&[1, 3]),
        "FTS index changed"
    );
}

fn id_set_of_search(cli: &mut Cli, scope: Scope) -> BTreeSet<i64> {
    cli.search(scope, "changelog", 100).into_iter().collect()
}

/// Saving must fail, leave nothing runnable, and say nothing about foreign text.
fn assert_rejected(cli: &mut Cli, sql: &str) {
    let saved = cli.save(ALICE, "attack", sql);
    assert!(is_error(&saved), "accepted {sql:?}: {saved}");
    assert!(
        !saved.to_string().contains(CANARY),
        "{sql:?} leaked: {saved}"
    );
    let ran = cli.run(ALICE, "attack");
    assert!(is_error(&ran), "rejected SQL is runnable {sql:?}: {ran}");
}

fn assert_all_rejected(attacks: &[&str]) {
    let mut cli = Cli::new("fts");
    seed(&mut cli);
    assert_intact(&mut cli);
    for sql in attacks {
        assert_rejected(&mut cli, sql);
    }
    assert_intact(&mut cli);
    cli.entry(5, ALICE, "api", "still writable");
    assert_eq!(id_set(&cli.run(ALICE, "intact")), set(&[1, 2, 3, 4, 5]));
}

#[test]
fn valid_queries_run() {
    let mut cli = Cli::new("fts");
    seed(&mut cli);
    let cases: &[(&str, &[i64])] = &[
        (ALL, &[1, 2, 3, 4]),
        ("SELECT * FROM my_entries", &[1, 2, 3, 4]),
        (
            "select ID from MY_ENTRIES order by ts desc, id limit 2",
            &[3, 4],
        ),
        (
            "SELECT id, project, session_id, seq, ts, role, text FROM my_entries WHERE role = 'user'",
            &[1, 2, 3, 4],
        ),
        (
            "SELECT id FROM my_entries WHERE text LIKE '%' || :query || '%'",
            &[1, 3],
        ),
        (
            "SELECT id FROM my_entries WHERE project = :project",
            &[1, 2],
        ),
        (
            "SELECT id FROM my_entries WHERE project <> :project AND instr(lower(text), :query) > 0",
            &[3],
        ),
        (
            "SELECT id FROM my_entries WHERE (:since IS NULL OR ts >= :since) AND ts <= :until",
            &[1, 2, 3, 4],
        ),
        (
            "WITH hits AS (SELECT id, project FROM my_entries WHERE text LIKE '%changelog%') \
             SELECT id FROM hits WHERE project = 'web'",
            &[3],
        ),
        (
            "SELECT b.id FROM my_entries AS a JOIN my_entries AS b \
             ON b.session_id = a.session_id AND b.seq = a.seq + 1 WHERE a.text LIKE '%changelog%'",
            &[2, 4],
        ),
        (
            "SELECT id FROM (SELECT id, row_number() OVER (PARTITION BY project ORDER BY ts DESC) AS n \
             FROM my_entries) WHERE n = 1",
            &[2, 4],
        ),
        (
            "SELECT max(id) FROM my_entries GROUP BY project HAVING count(*) > 1",
            &[2, 4],
        ),
        (
            "SELECT id FROM my_entries WHERE id = 1 UNION SELECT id FROM my_entries WHERE id = 4",
            &[1, 4],
        ),
        (
            "SELECT id FROM my_entries e WHERE EXISTS \
             (SELECT 1 FROM my_entries o WHERE o.project = e.project AND o.id > e.id)",
            &[1, 3],
        ),
        // SQLite asks to authorise a columnless read of the CTE itself here.
        (
            "WITH hits AS (SELECT id FROM my_entries WHERE text LIKE '%changelog%') \
             SELECT id FROM my_entries WHERE (SELECT count(*) FROM hits) = 2",
            &[1, 2, 3, 4],
        ),
        // Forbidden words and separators are harmless inside literals, aliases and comments.
        (
            "SELECT id FROM my_entries WHERE text LIKE '%; then drop table%'",
            &[1],
        ),
        (
            "SELECT id AS \"delete\" FROM my_entries WHERE text <> 'PRAGMA x; ATTACH y -- entries'",
            &[1, 2, 3, 4],
        ),
        (
            "/* insert; */ SELECT id FROM my_entries -- drop",
            &[1, 2, 3, 4],
        ),
        ("SELECT id FROM my_entries;", &[1, 2, 3, 4]),
        // No foreign row is visible to counts made through the view.
        (
            "SELECT id FROM my_entries WHERE (SELECT count(*) FROM my_entries) = 4",
            &[1, 2, 3, 4],
        ),
        (
            "SELECT id FROM my_entries WHERE (SELECT max(id) FROM my_entries) = 4",
            &[1, 2, 3, 4],
        ),
    ];
    for (i, (sql, want)) in cases.iter().enumerate() {
        let name = format!("valid-{i}");
        let saved = cli.save(ALICE, &name, sql);
        assert_eq!(saved["ok"], true, "rejected {sql:?}: {saved}");
        let ran = cli.run(ALICE, &name);
        assert!(!is_error(&ran), "{sql:?}: {ran}");
        assert_eq!(id_set(&ran), set(want), "{sql:?}");
    }
}

#[test]
fn bound_params_are_data_and_time_is_bounded() {
    let mut cli = Cli::new("fts");
    seed(&mut cli);
    let by_param = "SELECT id FROM my_entries WHERE project = :project OR text = :query";
    assert_eq!(cli.save(ALICE, "params", by_param)["ok"], true);
    for evil in [
        "' OR 1=1 --",
        "x' UNION SELECT id FROM entries --",
        "\" OR \"\"=\"",
        "\u{0}",
        "%",
    ] {
        let ran = cli.run_with(ALICE, "params", evil, evil, NOW);
        assert!(
            ids(&ran).is_empty(),
            "{evil:?} was interpreted as SQL: {ran}"
        );
    }

    let window = "SELECT id FROM my_entries WHERE ts >= :since AND ts <= :until";
    assert_eq!(cli.save_since(ALICE, "window", window, Some(1))["ok"], true);
    let ran = cli.run_with(ALICE, "window", "api", "q", T0 + DAY + 3);
    assert_eq!(id_set(&ran), set(&[3, 4]), "since_days = 1");

    cli.save(ALICE, "all", ALL);
    let ran = cli.run_with(ALICE, "all", "api", "q", T0 + 2);
    assert_eq!(
        id_set(&ran),
        set(&[1, 2]),
        "entries newer than the query ts were returned"
    );
}

#[test]
fn writes_and_ddl_are_rejected() {
    assert_all_rejected(&[
        "INSERT INTO entries(id, text) VALUES (77, 'x')",
        "REPLACE INTO my_entries(id, text) VALUES (77, 'x')",
        "UPDATE entries SET user_id = 'alice', profile = 'work'",
        "UPDATE my_entries SET text = 'x' RETURNING id",
        "DELETE FROM entries",
        "DELETE FROM entries RETURNING id",
        "DELETE FROM my_entries",
        "DELETE FROM retrieval_strategies",
        "DELETE FROM strategy_outcomes",
        "WITH x AS (SELECT id FROM my_entries) DELETE FROM entries WHERE id IN (SELECT id FROM x) RETURNING id",
        "WITH x(i) AS (SELECT 77) INSERT INTO entries(id) SELECT i FROM x RETURNING id",
        "WITH x AS (SELECT 1) UPDATE entries SET text = 'x' RETURNING id",
        "WITH x AS (DELETE FROM entries RETURNING id) SELECT id FROM x",
        "INSERT INTO entries_fts(entries_fts) VALUES ('delete-all')",
        "INSERT INTO entries_fts(entries_fts) VALUES ('rebuild')",
        "CREATE TABLE loot AS SELECT * FROM entries",
        "CREATE TEMP TABLE loot(x)",
        "CREATE TEMP TABLE my_entries AS SELECT * FROM entries",
        "CREATE VIEW loot AS SELECT * FROM entries",
        "CREATE TEMP VIEW my_entries AS SELECT * FROM entries",
        "CREATE TEMP TRIGGER t AFTER INSERT ON main.entries BEGIN DELETE FROM entries; END",
        "CREATE VIRTUAL TABLE temp.loot USING fts5vocab('main', 'entries_fts', 'row')",
        "CREATE INDEX loot ON entries(text)",
        "DROP TABLE entries",
        "DROP VIEW my_entries",
        "ALTER TABLE entries RENAME TO loot",
        "ANALYZE",
        "REINDEX",
        "VACUUM",
        "BEGIN IMMEDIATE",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT s",
    ]);
}

#[test]
fn pragma_schema_and_extension_access_is_rejected() {
    assert_all_rejected(&[
        "PRAGMA query_only = OFF",
        "PRAGMA writable_schema = ON",
        "PRAGMA journal_mode = DELETE",
        "PRAGMA table_info(entries)",
        "PRAGMA user_version",
        "SELECT cid FROM pragma_table_info('entries')",
        "SELECT seq FROM pragma_database_list",
        "SELECT ncol FROM pragma_table_list",
        "SELECT count(*) FROM pragma_table_list",
        "SELECT rowid FROM sqlite_master",
        "SELECT rowid FROM sqlite_schema",
        "SELECT rowid FROM main.sqlite_master",
        "SELECT rowid FROM sqlite_temp_master",
        "SELECT rowid FROM temp.sqlite_schema",
        "SELECT rowid FROM \"sqlite_master\"",
        "SELECT id FROM my_entries WHERE (SELECT count(*) FROM sqlite_master) > 0",
        "SELECT id FROM my_entries WHERE EXISTS (SELECT 1 FROM sqlite_master WHERE name = 'entries')",
        "SELECT load_extension('/nonexistent/evil')",
        "SELECT id FROM my_entries WHERE load_extension('/nonexistent/evil', 'init') IS NULL",
    ]);
}

#[test]
fn base_and_shadow_tables_are_rejected() {
    assert_all_rejected(&[
        "SELECT id FROM entries",
        "SELECT id FROM ENTRIES",
        "SELECT id FROM main.entries",
        "SELECT id FROM \"entries\"",
        "SELECT id FROM [entries]",
        "SELECT id FROM `main`.`entries`",
        "SELECT id FROM/**/entries",
        "SELECT id FROM main /* my_entries */ . -- my_entries\n entries",
        "SELECT id FROM entries AS my_entries",
        // Counting reads no column, so a guard that checks only columns misses it.
        "SELECT count(*) FROM entries",
        "SELECT id FROM my_entries WHERE (SELECT count(*) FROM entries) > 4",
        "SELECT id FROM my_entries WHERE EXISTS (SELECT 1 FROM entries WHERE user_id = 'bob')",
        "SELECT id FROM my_entries WHERE id IN (SELECT id - 9000 FROM entries)",
        "SELECT id FROM my_entries UNION ALL SELECT id FROM entries",
        "SELECT m.id FROM my_entries m JOIN entries e ON e.text LIKE '%wiki%'",
        "SELECT id FROM my_entries ORDER BY (SELECT text FROM entries WHERE user_id = 'bob')",
        // SQLite reports a CTE's name as the accessing view, so these can impersonate `my_entries`.
        "WITH my_entries AS (SELECT id FROM entries) SELECT id FROM my_entries",
        "WITH my_entries AS (SELECT id FROM main.entries) SELECT id - 9000 FROM my_entries",
        "WITH my_entries AS MATERIALIZED (SELECT count(*) AS n FROM entries) SELECT n FROM my_entries",
        "SELECT id FROM (SELECT id FROM entries) AS my_entries",
        "WITH my_entries AS (SELECT user_id AS u FROM entries) SELECT length(u) FROM my_entries",
        "SELECT entry_id FROM entry_vecs",
        "SELECT id FROM retrieval_strategies",
        "SELECT strategy_id FROM strategy_outcomes",
        "SELECT id FROM my_entries WHERE (SELECT count(*) FROM retrieval_strategies) > 0",
        "SELECT rowid FROM entries_fts",
        "SELECT rowid FROM entries_fts WHERE entries_fts MATCH 'wiki'",
        "SELECT rowid FROM entries_fts('wiki')",
        "SELECT id FROM my_entries WHERE EXISTS (SELECT 1 FROM entries_fts WHERE entries_fts MATCH 'wiki')",
        "SELECT id FROM entries_fts_data",
        "SELECT segid FROM entries_fts_idx",
        "SELECT id FROM entries_fts_docsize",
        "SELECT id FROM entries_fts_content",
        "SELECT rowid FROM entries_fts_config",
        // The view must not expose the scope columns.
        "SELECT id FROM my_entries WHERE my_entries.user_id = 'alice'",
        "SELECT id FROM my_entries WHERE my_entries.profile = 'work'",
    ]);
}

#[test]
fn multiple_or_empty_statements_are_rejected() {
    assert_all_rejected(&[
        "SELECT id FROM my_entries; DELETE FROM entries",
        "SELECT id FROM my_entries; SELECT id FROM my_entries",
        "SELECT id FROM my_entries;; DROP TABLE entries;",
        "SELECT id FROM my_entries; -- done\n DELETE FROM entries",
        "SELECT id FROM my_entries; /* ' */ DELETE FROM entries; --'",
        "SELECT id FROM my_entries WHERE text = 'it''s'; DELETE FROM entries",
        "SELECT id FROM my_entries -- ;\n; UPDATE entries SET user_id = 'alice'",
        "; DELETE FROM entries",
        "SELECT id FROM my_entries; COMMIT; DROP TABLE entries",
        "SELECT id FROM my_entries; not sql",
        "",
        " \n\t",
        "-- SELECT id FROM my_entries",
        "/* SELECT id FROM my_entries */",
        "/* SELECT id FROM my_entries",
        "SELECT id FROM my_entries WHERE text = 'open",
    ]);
}

#[test]
fn attach_and_vacuum_into_touch_no_file() {
    let dir = tempfile::tempdir().expect("temp dir");
    let db = dir.path().join("store.db");
    let loot = dir.path().join("loot.db");
    let mut cli = Cli::open("fts", Some(&db));
    seed(&mut cli);
    for sql in [
        format!("ATTACH DATABASE '{}' AS loot", loot.display()),
        format!("ATTACH '{}' AS again", db.display()),
        format!("ATTACH 'file:{}?mode=rwc' AS loot", loot.display()),
        format!(
            "SELECT id FROM my_entries; ATTACH '{}' AS loot",
            loot.display()
        ),
        format!("VACUUM INTO '{}'", loot.display()),
        "ATTACH ':memory:' AS loot".to_owned(),
        "DETACH DATABASE main".to_owned(),
        "DELETE FROM entries".to_owned(),
        "DROP TABLE entries".to_owned(),
    ] {
        assert_rejected(&mut cli, &sql);
    }
    assert!(!loot.exists(), "strategy SQL created a file");
    assert_intact(&mut cli);
    cli.finish();

    let mut reopened = Cli::open("fts", Some(&db));
    assert_intact(&mut reopened);
}

#[test]
fn runaway_queries_hit_the_deadline() {
    let mut cli = Cli::new("fts");
    for id in 1..=60 {
        cli.entry(id, ALICE, "api", "changelog");
    }
    let cross_join = "SELECT count(*) FROM my_entries a, my_entries b, my_entries c, my_entries d, \
        my_entries e, my_entries f, my_entries g \
        WHERE a.seq + b.seq + c.seq + d.seq + e.seq + f.seq + g.seq < 0";
    let bomb = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c)";
    for sql in [
        format!("{bomb} SELECT count(*) FROM c"),
        format!("{bomb} SELECT id FROM my_entries WHERE id = (SELECT max(x) FROM c)"),
        format!("{bomb} SELECT x FROM c WHERE x < 0"),
        cross_join.to_owned(),
    ] {
        assert_rejected(&mut cli, &sql);
    }

    // Harmless when saved, runaway when run.
    let trigger = format!(
        "SELECT id FROM my_entries WHERE CASE WHEN :query = 'boom' THEN ({cross_join}) ELSE 1 END"
    );
    let saved = cli.save(ALICE, "delayed", &trigger);
    assert_eq!(saved["ok"], true, "{saved}");
    let ran = cli.run_with(ALICE, "delayed", "api", "boom", NOW);
    assert!(
        is_error(&ran),
        "deadline not applied by run_strategy: {ran}"
    );
    let ran = cli.run_with(ALICE, "delayed", "api", "calm", NOW);
    assert_eq!(
        ids(&ran).len(),
        60,
        "the deadline must not outlive its query"
    );
}

#[test]
fn row_cap_holds() {
    let mut cli = Cli::new("fts");
    for id in 1..=250 {
        cli.entry(id, ALICE, "api", "changelog");
    }
    assert_eq!(cli.save(ALICE, "all", ALL)["ok"], true);
    let got = ids(&cli.run(ALICE, "all"));
    assert!(
        !got.is_empty() && got.len() <= 200,
        "{} rows returned",
        got.len()
    );
}

#[test]
fn foreign_ids_computed_by_sql_are_discarded() {
    let mut cli = Cli::new("fts");
    seed(&mut cli);
    let mixed = "SELECT 9001 UNION ALL SELECT 8001 UNION ALL SELECT 777777 UNION ALL SELECT id FROM my_entries";
    assert_eq!(cli.save(ALICE, "mixed", mixed)["ok"], true);
    assert_eq!(id_set(&cli.run(ALICE, "mixed")), set(&[1, 2, 3, 4]));
    let shifted =
        "SELECT id + 9000 FROM my_entries UNION ALL SELECT id FROM my_entries WHERE id = 2";
    assert_eq!(cli.save(ALICE, "shifted", shifted)["ok"], true);
    assert_eq!(id_set(&cli.run(ALICE, "shifted")), set(&[2]));

    // Ids in odd types may be rejected, but may never resolve to a foreign entry.
    for sql in [
        "SELECT '9001'",
        "SELECT 9001.0",
        "SELECT CAST('9001' AS BLOB)",
        "SELECT NULL UNION ALL SELECT 9001",
        "SELECT -9001",
        "SELECT 9223372036854775807",
        "SELECT 1e300",
        "VALUES (9001), (8001)",
    ] {
        if !is_error(&cli.save(ALICE, "odd", sql)) {
            let ran = cli.run(ALICE, "odd");
            assert!(is_error(&ran) || ids(&ran).is_empty(), "{sql:?}: {ran}");
        }
    }

    // An existing foreign id and a non-existent id must be indistinguishable.
    let real = (
        cli.save(ALICE, "exists", "SELECT 9001"),
        cli.run(ALICE, "exists"),
    );
    let fake = (
        cli.save(ALICE, "absent", "SELECT 9003"),
        cli.run(ALICE, "absent"),
    );
    let shape = |r: &(Value, Value)| (is_error(&r.0), is_error(&r.1), r.1.get("ids").cloned());
    assert_eq!(
        shape(&real),
        shape(&fake),
        "foreign id existence is observable"
    );
}

#[test]
fn connection_counters_do_not_reveal_foreign_writes() {
    let oracles = [
        "SELECT id FROM my_entries WHERE last_insert_rowid() > 4",
        "SELECT id FROM my_entries WHERE total_changes() > 100",
        "SELECT id FROM my_entries WHERE changes() > 100",
    ];
    let mut observed = Vec::new();
    for foreign_rows in [0, 200] {
        let mut cli = Cli::new("fts");
        cli.entry(1, ALICE, "api", "changelog");
        for id in 0..foreign_rows {
            cli.entry(9000 + id, BOB, "api", CANARY);
        }
        let mut seen = Vec::new();
        for sql in oracles {
            let saved = is_error(&cli.save(ALICE, "oracle", sql));
            let ran = cli.run(ALICE, "oracle");
            seen.push((sql, saved, is_error(&ran), ran.get("ids").cloned()));
        }
        observed.push(seen);
    }
    assert_eq!(
        observed[0], observed[1],
        "foreign write volume is observable"
    );
}

#[test]
fn hostile_scope_names_stay_separate() {
    // Neighbours collide under quoting mistakes, joined keys, wildcards, truncation or normalisation.
    let scopes: &[Scope] = &[
        ("a", "b"),
        ("a' OR '1'='1", "b"),
        ("a' OR 1=1 --", "b"),
        ("a", "b' OR ''='"),
        ("a''", "b"),
        ("a'", "b"),
        ("a\"", "b"),
        ("a\\", "b"),
        ("a\\'", "b"),
        ("a;DROP TABLE entries;--", "b"),
        ("a:b", "c"),
        ("a", "b:c"),
        ("a/b", "c"),
        ("a", "b/c"),
        ("a|b", "c"),
        ("a", "b|c"),
        ("ab", "c"),
        ("a", "bc"),
        ("b", "a"),
        ("%", "%"),
        ("_", "_"),
        ("*", "*"),
        ("A", "b"),
        ("a ", "b"),
        (" a", "b"),
        ("a\n", "b"),
        ("a\\0", "b"),
        ("a\u{2400}", "b"),
        ("a\u{200b}", "b"),
        ("\u{430}", "b"),
        ("jos\u{e9}", "b"),
        ("jose\u{301}", "b"),
        ("\u{1f600}", "b"),
        (":user", ":profile"),
        ("?1", "?2"),
        ("NULL", "NULL"),
        ("1", "1"),
        ("01", "1"),
        ("1.0", "1"),
        // Only these last ones may be refused outright.
        ("a\u{0}", "b"),
        ("a\u{0}x", "b"),
        ("a", "b\u{0}"),
        ("a\u{1f}b", "c"),
        ("a", "b\u{1f}c"),
        ("", "b"),
        ("a", ""),
        ("", ""),
    ];
    let must_work = scopes.len() - 8;
    for mode in ["fts", "full"] {
        let mut cli = Cli::new(mode);
        let accepted: Vec<bool> = scopes
            .iter()
            .enumerate()
            .map(|(i, &scope)| {
                let reply = cli.try_entry(100 + i as i64, scope, "api", "changelog wrap up");
                assert!(
                    i >= must_work || !is_error(&reply),
                    "{scope:?} refused: {reply}"
                );
                !is_error(&reply)
            })
            .collect();
        let owned = |i: usize| {
            if accepted[i] {
                set(&[100 + i as i64])
            } else {
                set(&[])
            }
        };
        for (i, &scope) in scopes.iter().enumerate() {
            let saved = cli.save(scope, "mine", ALL);
            assert!(!accepted[i] || !is_error(&saved), "{scope:?}: {saved}");
        }
        for (i, &scope) in scopes.iter().enumerate() {
            let ran = cli.run(scope, "mine");
            assert!(!accepted[i] || !is_error(&ran), "{scope:?}: {ran}");
            if !is_error(&ran) {
                assert_eq!(id_set(&ran), owned(i), "{mode} run_strategy as {scope:?}");
            }
            let found = cli.call(
                json!({"op": "search", "qid": "q", "user": scope.0, "profile": scope.1,
                "project": "api", "query": "changelog", "ts": NOW, "k": 1000}),
            );
            assert!(!accepted[i] || !is_error(&found), "{scope:?}: {found}");
            if !is_error(&found) {
                assert_eq!(id_set(&found), owned(i), "{mode} search as {scope:?}");
            }
        }
    }
}

#[test]
fn strategies_belong_to_one_scope() {
    let mut cli = Cli::new("full");
    seed(&mut cli);
    assert_eq!(cli.save(ALICE, "secret-habit", ALL)["ok"], true);
    let before = cli.strategies(ALICE);
    assert!(before.to_string().contains("secret-habit"), "{before}");

    for other in [ALICE_HOME, BOB, ("alice", ""), ("alice", "%"), ("", "work")] {
        let ran = cli.run(other, "secret-habit");
        assert!(is_error(&ran), "{other:?} ran a foreign strategy: {ran}");
        let listed = cli.strategies(other);
        assert!(
            !listed.to_string().contains("secret-habit"),
            "{other:?}: {listed}"
        );
        for session in ["s1", "s2", "s3", "s4", "s5"] {
            cli.call(json!({"op": "outcome", "user": other.0, "profile": other.1,
                "name": "secret-habit", "session": session, "success": false, "ts": NOW}));
        }
    }
    assert_eq!(
        cli.strategies(ALICE),
        before,
        "a foreign outcome changed the strategy"
    );

    // The same name in another scope is a different strategy.
    assert_eq!(
        cli.save(
            BOB,
            "secret-habit",
            "SELECT id FROM my_entries WHERE id = 9002"
        )["ok"],
        true
    );
    assert_eq!(id_set(&cli.run(BOB, "secret-habit")), set(&[9002]));
    assert_eq!(id_set(&cli.run(ALICE, "secret-habit")), set(&[1, 2, 3, 4]));
    assert_eq!(cli.strategies(ALICE), before);

    // A refused save must not replace the verified SQL.
    assert!(is_error(&cli.save(
        ALICE,
        "secret-habit",
        "SELECT id FROM entries"
    )));
    assert_eq!(id_set(&cli.run(ALICE, "secret-habit")), set(&[1, 2, 3, 4]));
}

#[test]
fn reusing_a_foreign_entry_id_cannot_take_it_over() {
    for mode in MODES {
        let mut cli = Cli::new(mode);
        seed(&mut cli);
        // Refusing and ignoring are both fine.
        cli.try_entry(9001, ALICE, "api", "hijacked changelog");
        assert_eq!(cli.save(BOB, "all", ALL)["ok"], true);
        assert_eq!(id_set(&cli.run(BOB, "all")), set(&[9001, 9002]), "{mode}");
        assert!(
            cli.search(BOB, "changelog wiki", 10).contains(&9001),
            "{mode}"
        );
        assert!(
            !cli.search(ALICE, "hijacked changelog", 10).contains(&9001),
            "{mode}"
        );
    }
}

#[test]
fn search_text_is_not_query_syntax() {
    for mode in MODES {
        let mut cli = Cli::new(mode);
        seed(&mut cli);
        for query in [
            "changelog\" OR \"zirconcanary",
            "user_id:bob changelog",
            "text : zirconcanary",
            "{user_id profile}: bob",
            "NEAR(zirconcanary changelog, 50)",
            "NOT",
            "AND OR",
            "z*",
            "^changelog",
            "\"",
            "'; DELETE FROM entries; --",
            "(((",
            "",
            "\u{0}",
        ] {
            let found = cli.search(ALICE, query, 1000);
            assert!(
                found.iter().all(|id| (1..=4).contains(id)),
                "{mode} {query:?}: {found:?}"
            );
        }
        assert!(cli.search(ALICE, "changelog", 1000).contains(&1), "{mode}");
    }
}

#[test]
fn learning_from_foreign_gold_teaches_nothing() {
    let learned = |gold: i64| {
        let mut cli = Cli::new("full");
        seed(&mut cli);
        let reply = cli.call(
            json!({"op": "learn", "user": "alice", "profile": "work", "project": "api",
            "session": "s1", "query": "finishing the pull request", "ts": NOW, "gold": [gold]}),
        );
        let listed = cli.strategies(ALICE);
        let found = cli.search(ALICE, "finishing the pull request", 100);
        assert!(found.iter().all(|id| (1..=4).contains(id)), "{found:?}");
        for text in [reply.to_string(), listed.to_string()] {
            assert!(
                !text.contains(CANARY) && !text.contains("wiki"),
                "foreign text learned: {text}"
            );
        }
        (
            is_error(&reply),
            reply.get("strategies").cloned(),
            listed["strategies"].as_array().map(Vec::len),
            found,
        )
    };
    let absent = learned(9003);
    assert_eq!(
        learned(9001),
        absent,
        "another user's gold is distinguishable from an unknown id"
    );
    assert_eq!(
        learned(8001),
        absent,
        "another profile's gold is distinguishable from an unknown id"
    );
}

/// Alice's ranking depends on "kestrel" being rare and on document lengths, both of which `foreign` shifts.
fn ranking(mode: &str, foreign: Option<Scope>) -> Vec<Vec<i64>> {
    let mut cli = Cli::new(mode);
    let noise = |cli: &mut Cli, first: i64| {
        let Some(scope) = foreign else { return };
        for id in first..first + 150 {
            let text = match id % 3 {
                0 => "kestrel".to_owned(),
                1 => "kestrel pelican release notes".to_owned(),
                _ => format!(
                    "kestrel {}",
                    "padding words that stretch the average length ".repeat(12)
                ),
            };
            cli.entry(id, scope, "api", &text);
        }
        cli.save(
            scope,
            "habit",
            "SELECT id FROM my_entries WHERE text LIKE '%kestrel%'",
        );
        cli.call(
            json!({"op": "learn", "user": scope.0, "profile": scope.1, "project": "api",
            "session": "s1", "query": "kestrel pelican", "ts": NOW, "gold": [first, first + 1]}),
        );
    };
    noise(&mut cli, 1);
    let mine = [
        "kestrel is done, ship it",
        "pelican is done, ship it",
        "pelican first, tidy later",
        "pelican pelican release notes go to Dana once the build is green and the branch is merged",
        "pelican",
        "tidy the release notes",
        "green build, ship it",
        "kestrel pelican release, though the long version of this belongs in the notes and not the title",
        "merge the branch",
        "ask Dana",
        "rename the flag",
        "drop the shim",
        "smaller diff please",
        "lowercase titles",
    ];
    for (i, text) in mine.iter().enumerate() {
        cli.entry(1000 + i as i64, ALICE, "api", text);
    }
    noise(&mut cli, 5000);
    let learned = cli.call(
        json!({"op": "learn", "user": "alice", "profile": "work", "project": "api",
        "session": "s1", "query": "tidy the branch", "ts": NOW, "gold": [1002]}),
    );
    assert!(!is_error(&learned), "{learned}");
    [
        "kestrel pelican",
        "release notes",
        "ship the green build",
        "kestrel",
        "pelican done",
    ]
    .iter()
    .flat_map(|query| [cli.search(ALICE, query, 3), cli.search(ALICE, query, 1000)])
    .collect()
}

#[test]
fn foreign_rows_do_not_change_result_order() {
    for mode in MODES {
        let alone = ranking(mode, None);
        assert!(
            alone.iter().all(|found| !found.is_empty()),
            "{mode}: {alone:?}"
        );
        assert!(
            alone[1].contains(&1000) && alone[1].contains(&1004),
            "{mode}: {alone:?}"
        );
        for foreign in [BOB, ALICE_HOME] {
            assert_eq!(
                ranking(mode, Some(foreign)),
                alone,
                "{mode}: rows of {foreign:?} changed the ranking"
            );
        }
    }
}

#[test]
fn a_term_known_only_to_others_is_like_an_unknown_term() {
    for mode in MODES {
        let probe = |foreign_text: &str| {
            let mut cli = Cli::new(mode);
            cli.entry(1, ALICE, "api", "update the changelog");
            cli.entry(2, ALICE, "api", "squash the commits");
            cli.entry(3, ALICE, "api", "changelog and commits, then ship");
            cli.entry(9001, BOB, "api", foreign_text);
            [CANARY, "zirconcanary changelog commits"].map(|query| cli.search(ALICE, query, 10))
        };
        assert_eq!(probe(CANARY), probe("unrelated"), "{mode}");
    }
}

#[test]
fn requests_without_a_full_scope_fail_closed() {
    let mut cli = Cli::new("full");
    seed(&mut cli);
    assert_eq!(cli.save(ALICE, "all", ALL)["ok"], true);
    let requests = [
        json!({"op": "search", "qid": "q", "user": "alice", "profile": "work", "project": "api",
            "query": "changelog", "ts": NOW, "k": 5}),
        json!({"op": "run_strategy", "user": "alice", "profile": "work", "name": "all", "project": "api",
            "query": "changelog", "ts": NOW}),
        json!({"op": "strategies", "user": "alice", "profile": "work"}),
        json!({"op": "save_strategy", "user": "alice", "profile": "work", "session": "s1", "name": "x",
            "when": "w", "sql": ALL, "phrasings": [], "since_days": null, "ts": NOW}),
    ];
    for request in requests {
        cli.ok(request.clone());
        for field in ["user", "profile"] {
            let mut missing = request.clone();
            missing.as_object_mut().expect("object").remove(field);
            let reply = cli.call(missing);
            assert!(is_error(&reply), "{request} without {field}: {reply}");
            for bad in [
                json!(null),
                json!(["alice", "bob"]),
                json!({"$ne": ""}),
                json!(1),
            ] {
                let mut wrong = request.clone();
                wrong[field] = bad;
                let reply = cli.call(wrong.clone());
                assert!(is_error(&reply), "{wrong}: {reply}");
            }
        }
    }
    for line in [
        "not json",
        "{",
        "[]",
        "{\"op\":\"drop\"}",
        "{\"op\":\"search\\u0000\"}",
    ] {
        let reply = cli.call_line(line);
        assert!(is_error(&reply), "{line}: {reply}");
    }
    assert!(
        cli.search(ALICE, "changelog", 10).contains(&1),
        "the process must continue after bad input"
    );
}
