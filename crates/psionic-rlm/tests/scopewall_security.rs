#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::time::{Duration, Instant};

use psionic_rlm::{Limits, QueryResult, RlmError, scopewall::ScopeWall};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tempfile::TempDir;

const SECRET: &str = "sk-ant-api03-AbCdEfGh1234567890AbCdEfGh1234567890";

fn wall_with(limits: Limits) -> (TempDir, ScopeWall) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.db");
    let db = Connection::open(&path).unwrap();
    db.execute_batch(
        "PRAGMA journal_mode=WAL;
        CREATE TABLE entries(id INTEGER PRIMARY KEY, scope TEXT, session_id TEXT, seq INTEGER, ts TEXT, role TEXT, kind TEXT, text TEXT, blob TEXT NULL, UNIQUE(scope,session_id,seq));
        CREATE TABLE docs(id INTEGER PRIMARY KEY, scope TEXT, path TEXT, title TEXT, ts TEXT, text TEXT, UNIQUE(scope,path));
        CREATE TABLE blobs(sha256 TEXT, scope TEXT, data BLOB, PRIMARY KEY(scope,sha256));
        CREATE TABLE vectors(kind TEXT, item_id INTEGER, scope TEXT, v BLOB, PRIMARY KEY(kind,item_id));
        CREATE TABLE retrieval_strategies(id INTEGER PRIMARY KEY, scope TEXT, name TEXT, when_text TEXT, recipe TEXT, verified_by_session TEXT, created_at TEXT, updated_at TEXT, UNIQUE(scope,name));
        CREATE VIRTUAL TABLE entries_fts USING fts5(text, content='entries', content_rowid='id', tokenize='porter unicode61');
        CREATE VIRTUAL TABLE entries_tri USING fts5(text, content='entries', content_rowid='id', tokenize='trigram');
        CREATE VIRTUAL TABLE docs_fts USING fts5(text, content='docs', content_rowid='id');",
    )
    .unwrap();
    for i in 0..5 {
        db.execute(
            "INSERT INTO entries(scope,session_id,seq,ts,role,kind,text) VALUES('mine','s1',?1,?2,?3,'message',?4)",
            params![i, format!("2026-01-0{}T10:00:00Z", i + 1), if i % 2 == 0 { "user" } else { "assistant" }, format!("hello {i}")],
        )
        .unwrap();
    }
    db.execute_batch(&format!(
        "INSERT INTO entries(scope,session_id,seq,ts,role,kind,text,blob) VALUES
          ('mine','s2',0,'2026-02-01','tool','message','key {SECRET} end','blob:sha256:aa'),
          ('mine','s2',1,'2026-02-02','tool','message','theirs','blob:sha256:bb'),
          ('mine','s2',2,'2026-02-02','tool','message','binary','blob:sha256:cc'),
          ('theirs','s1',0,'2026-01-01','user','message','OTHERSCOPE',NULL),
          ('theirs','s9',0,'2026-01-01','user','message','OTHERSCOPE',NULL);
        INSERT INTO docs(scope,path,title,ts,text) VALUES('mine','a.md','A','2026-01-02','doc a'),('theirs','b.md','B','2026-01-02','OTHERSCOPE');
        INSERT INTO blobs VALUES('aa','mine',CAST('payload {SECRET}' AS BLOB)),('bb','theirs',CAST('OTHERSCOPE' AS BLOB)),('cc','mine',x'ff00ff');
        INSERT INTO retrieval_strategies(scope,name,recipe) VALUES('mine','n','r'),('theirs','x','OTHERSCOPE');
        INSERT INTO vectors VALUES('entry',1,'theirs',x'01');
        INSERT INTO entries_fts(entries_fts) VALUES('rebuild');
        INSERT INTO docs_fts(docs_fts) VALUES('rebuild');"
    ))
    .unwrap();
    drop(db);
    let wall = ScopeWall::open(&path, &["mine".to_string()], &limits).unwrap();
    (dir, wall)
}

fn wall() -> (TempDir, ScopeWall) {
    wall_with(Limits::default())
}

fn one(result: &QueryResult) -> &Value {
    result.rows[0].values().next().unwrap()
}

#[test]
fn denies_everything_but_scoped_reads() {
    let (_dir, wall) = wall();
    for sql in [
        "DELETE FROM entries",
        "INSERT INTO entries(scope) VALUES('x')",
        "UPDATE entries SET text=''",
        "REPLACE INTO main.entries(id) VALUES(1)",
        "DROP TABLE main.entries",
        "DROP VIEW entries",
        "CREATE TABLE t(x)",
        "CREATE TEMP TABLE t(x)",
        "CREATE TEMP VIEW v AS SELECT 1",
        "CREATE TEMP TRIGGER t AFTER INSERT ON entries BEGIN SELECT 1; END",
        "ALTER TABLE main.entries ADD COLUMN z",
        "ATTACH ':memory:' AS x",
        "DETACH main",
        "PRAGMA table_info(entries)",
        "PRAGMA query_only=0",
        "VACUUM",
        "VACUUM INTO '/tmp/leak.db'",
        "BEGIN",
        "COMMIT",
        "SAVEPOINT a",
        "REINDEX",
        "ANALYZE",
        "EXPLAIN SELECT * FROM entries",
        "EXPLAIN QUERY PLAN SELECT * FROM entries",
        "/* SELECT */ EXPLAIN SELECT 1",
        "VALUES(1)",
        "",
        "-- SELECT 1",
        "SELECT 1; SELECT 2",
        "SELECT 1; DELETE FROM main.entries",
        "SELECT 1\0; DELETE FROM main.entries",
        "WITH x AS (SELECT 1) DELETE FROM entries",
        "WITH x AS (SELECT 1) DELETE FROM main.entries",
        "WITH x AS (SELECT 1) INSERT INTO main.docs(path) SELECT * FROM x",
        "WITH x AS (SELECT 1) UPDATE main.entries SET text='' RETURNING *",
        "SELECT load_extension('x')",
        "SELECT randomblob(4)",
        "SELECT sqlite_version()",
        "SELECT fts5(1)",
        "SELECT writefile('/tmp/x','y')",
        "SELECT * FROM pragma_table_info('entries')",
        "SELECT 1 FROM pragma_table_list",
        "SELECT count(*) FROM PRAGMA_module_list",
    ] {
        let error = wall.query(sql, &[]).expect_err(sql);
        assert!(!error.to_string().contains("_scopes"), "{error}");
    }
}

#[test]
fn denies_every_unfiltered_table() {
    let (_dir, wall) = wall();
    let tables = [
        "main.entries",
        "\"main\".\"entries\"",
        "[MAIN].[ENTRIES]",
        "main.docs",
        "main.retrieval_strategies",
        "sqlite_master",
        "sqlite_schema",
        "main.sqlite_master",
        "sqlite_temp_master",
        "sqlite_temp_schema",
        "temp.sqlite_master",
        "blobs",
        "Blobs",
        "main.blobs",
        "vectors",
        "entries_fts",
        "entries_fts_data",
        "entries_fts_idx",
        "entries_fts_docsize",
        "entries_fts_config",
        "entries_tri",
        "entries_tri_data",
        "docs_fts",
        "sqlite_stmt",
        "dbstat",
        "sqlite_dbpage",
    ];
    for table in tables {
        for sql in [
            format!("SELECT * FROM {table}"),
            format!("SELECT count(*) FROM {table}"),
            format!("SELECT 1 FROM {table}"),
            format!("SELECT EXISTS(SELECT 1 FROM {table})"),
            format!("SELECT e.id FROM entries e JOIN {table}"),
            format!("SELECT id FROM entries WHERE id IN (SELECT 1 FROM {table})"),
            format!("SELECT (SELECT count(*) FROM {table})"),
            format!("WITH entries AS (SELECT * FROM {table}) SELECT * FROM entries"),
            format!("WITH entries AS (SELECT count(*) FROM {table}) SELECT * FROM entries"),
            format!("SELECT * FROM (SELECT * FROM {table}) AS entries"),
            format!("SELECT 1 UNION ALL SELECT 1 FROM {table}"),
        ] {
            assert!(wall.query(&sql, &[]).is_err(), "{sql}");
        }
    }
    for sql in [
        "WITH entries AS (SELECT * FROM main.entries) SELECT * FROM entries",
        "WITH docs AS MATERIALIZED (SELECT * FROM main.docs) SELECT * FROM docs",
        "WITH retrieval_strategies AS (SELECT recipe FROM main.retrieval_strategies) SELECT * FROM retrieval_strategies",
    ] {
        assert!(
            matches!(wall.query(sql, &[]), Err(RlmError::Denied(_))),
            "{sql}"
        );
    }
    let fts = "SELECT text FROM entries_fts WHERE entries_fts MATCH 'otherscope'";
    assert!(wall.query(fts, &[]).is_err());
}

#[test]
fn scope_filter_holds() {
    let (_dir, wall) = wall();
    for sql in [
        "SELECT * FROM entries WHERE scope='theirs' OR 1=1",
        "SELECT * FROM temp.entries",
        "SELECT * FROM docs",
        "SELECT * FROM retrieval_strategies",
        "SELECT group_concat(text) FROM entries",
        "SELECT * FROM entries a LEFT JOIN entries b ON a.scope <> b.scope",
    ] {
        let out = serde_json::to_string(&wall.query(sql, &[]).unwrap()).unwrap();
        assert!(!out.contains("OTHERSCOPE"), "{sql}");
    }
    let count = wall.query("SELECT count(*) FROM entries", &[]).unwrap();
    assert_eq!(one(&count), &json!(8));
}

#[test]
fn bombs_are_stopped() {
    let (_dir, wall) = wall_with(Limits {
        sql_deadline: Duration::from_millis(300),
        ..Limits::default()
    });
    let doubling = (1..30).fold("WITH c0 AS (SELECT 1 a)".to_string(), |sql, i| {
        format!("{sql}, c{i} AS (SELECT x.a FROM c{0} x, c{0} y)", i - 1)
    }) + " SELECT count(*) FROM c29";
    let hay = "zeroblob(8000000)";
    for sql in [
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT count(*) FROM r",
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT max(x) FROM r ORDER BY 1",
        "SELECT zeroblob(1000000000)",
        "SELECT hex(zeroblob(16000000))",
        "SELECT printf('%1000000000d', 1)",
        "SELECT printf('%.*c', 1000000000, 'x')",
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT group_concat(hex(zeroblob(1000000))) FROM r",
        "SELECT replace(hex(zeroblob(4000000)), '0', hex(zeroblob(4000000)))",
        &doubling,
    ] {
        let started = Instant::now();
        let result = wall.query(sql, &[]);
        println!("{:?} {}", started.elapsed(), &sql[..60.min(sql.len())]);
        println!("  {}", result.expect_err(sql));
        assert!(started.elapsed() < Duration::from_secs(3), "{sql}");
    }
    // Quadratic built-ins: any outcome is fine, hanging is not.
    for sql in [
        format!("SELECT instr(hex({hay}), hex(zeroblob(3500000)) || '1')"),
        format!("SELECT length(trim(hex({hay}), hex(zeroblob(3500000)) || '1'))"),
        format!("SELECT hex({hay}) LIKE '%{}1%'", "0".repeat(200)),
        format!("SELECT hex({hay}) LIKE '%{}1'", "0%".repeat(100)),
    ] {
        let started = Instant::now();
        let _ = wall.query(&sql, &[]);
        println!("{:?} {}", started.elapsed(), &sql[..60]);
        assert!(started.elapsed() < Duration::from_secs(10), "{sql}");
    }
    assert!(wall.query("SELECT count(*) FROM entries", &[]).is_ok());
}

#[test]
fn output_is_scrubbed_and_capped() {
    let (_dir, wall) = wall_with(Limits {
        cell_chars: 20,
        row_cap: 3,
        ..Limits::default()
    });
    let alias = format!("SELECT 1 AS \"{SECRET}\", 2 AS \"{SECRET}\"");
    for sql in [
        "SELECT text FROM entries WHERE session_id='s2'",
        "SELECT json_object('k', 'a' || char(10) || substr(text, 5)) FROM entries WHERE session_id='s2'",
        &alias,
    ] {
        let out = serde_json::to_string(&wall.query(sql, &[]).unwrap()).unwrap();
        assert!(!out.contains("sk-ant"), "{out}");
    }
    for pad in 0..24 {
        let sql = format!("SELECT '{} {SECRET}'", " ".repeat(pad));
        assert!(
            !one(&wall.query(&sql, &[]).unwrap())
                .to_string()
                .contains("sk-")
        );
    }
    let error = wall
        .query(&format!("SELECT \"x\".\"{SECRET}\""), &[])
        .unwrap_err();
    assert!(!error.to_string().contains("sk-ant"), "{error}");

    let rows = wall.query("SELECT id FROM entries", &[]).unwrap();
    assert!(rows.truncated && rows.rows.len() == 3);
    let exact = wall.query("SELECT id FROM entries LIMIT 3", &[]).unwrap();
    assert!(!exact.truncated);
    let cell = wall.query("SELECT ?", &[json!("é".repeat(25))]).unwrap();
    assert_eq!(one(&cell), &json!(format!("{}…[+5 chars]", "é".repeat(20))));
    let kinds = wall
        .query(
            "SELECT 9007199254740992 a, 9007199254740993 b, zeroblob(7) c, 1.5 d, NULL e, 1e999 f",
            &[],
        )
        .unwrap();
    assert_eq!(
        Value::Object(kinds.rows[0].clone()),
        json!({"a": 9007199254740992i64, "b": "9007199254740993", "c": "<blob 7 bytes>", "d": 1.5, "e": null, "f": "inf"})
    );
    let twice = wall.query("SELECT 1 id, 2 id", &[]).unwrap();
    assert_eq!(twice.columns, ["id", "id_2"]);
}

#[test]
fn ordinary_sql_works() {
    let (_dir, wall) = wall();
    for (sql, expected) in [
        (
            "SELECT count(*) FROM entries a JOIN docs d ON a.scope=d.scope",
            json!(8),
        ),
        ("SELECT count(*) FROM entries, docs", json!(8)),
        ("SELECT 1 FROM entries", json!(1)),
        (
            "SELECT row_number() OVER (PARTITION BY session_id ORDER BY seq DESC) FROM entries WHERE session_id='s1' ORDER BY 1 DESC",
            json!(5),
        ),
        (
            "SELECT lag(seq,1,-1) OVER (ORDER BY id) FROM entries",
            json!(-1),
        ),
        (
            "WITH u AS (SELECT * FROM entries WHERE role='user') SELECT count(*) FROM u",
            json!(3),
        ),
        (
            "WITH u AS MATERIALIZED (SELECT * FROM entries) SELECT count(*) FROM u a, u b",
            json!(64),
        ),
        (
            "WITH entries AS (SELECT * FROM docs) SELECT title FROM entries",
            json!("A"),
        ),
        (
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r WHERE x<10) SELECT sum(x) FROM r",
            json!(55),
        ),
        ("SELECT sum(value) FROM json_each('[1,2,3]')", json!(6)),
        ("SELECT count(*) FROM json_each('[1,2,3]')", json!(3)),
        (
            "SELECT count(*) FROM entries e, json_each(json_array(e.seq, 1))",
            json!(16),
        ),
        ("SELECT count(*) FROM json_tree('{\"a\":[1]}')", json!(3)),
        ("SELECT '{\"a\":1}' ->> 'a'", json!(1)),
        (
            "SELECT date(ts,'+1 day') FROM entries ORDER BY id",
            json!("2026-01-02"),
        ),
        (
            "SELECT strftime('%Y-%m', ts) FROM entries ORDER BY id",
            json!("2026-01"),
        ),
        (
            "SELECT count(*) FROM entries WHERE text LIKE 'HELLO%'",
            json!(5),
        ),
        (
            "SELECT count(*) FROM entries WHERE text GLOB 'hello [0-2]'",
            json!(3),
        ),
        (
            "SELECT session_id FROM entries GROUP BY session_id HAVING count(*) > 3",
            json!("s1"),
        ),
        (
            "SELECT id FROM entries UNION SELECT id FROM docs ORDER BY 1",
            json!(1),
        ),
        (
            "SELECT text FROM entries WHERE seq=(SELECT max(seq) FROM entries)",
            json!("hello 4"),
        ),
        (
            "SELECT count(*) FROM entries e WHERE EXISTS(SELECT 1 FROM entries f WHERE f.seq=e.seq+1)",
            json!(7),
        ),
        ("-- c\n/* d */ SELECT 1 -- e", json!(1)),
        ("  select 1 ;  -- done\n", json!(1)),
        ("SELECT CASE WHEN 1 THEN CAST('2' AS INTEGER) END", json!(2)),
        (
            "SELECT instr('héllo','l') || replace('aXa','X','b') || trim('  q ') || trim('xxqx','x') || rtrim('ab','b')",
            json!("3abaqqa"),
        ),
        ("SELECT upper(substr(coalesce(NULL,'abc'),2))", json!("BC")),
        ("SELECT name FROM retrieval_strategies", json!("n")),
        (
            "SELECT group_concat(seq) FROM (SELECT DISTINCT seq FROM entries ORDER BY seq)",
            json!("0,1,2,3,4"),
        ),
    ] {
        let result = wall
            .query(sql, &[])
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(one(&result), &expected, "{sql}");
    }
    let params = [json!("s1"), json!(2), json!(true), Value::Null];
    let sql = "SELECT text FROM entries WHERE session_id=? AND seq=? AND ? AND ? IS NULL";
    assert_eq!(one(&wall.query(sql, &params).unwrap()), &json!("hello 2"));
    assert!(matches!(
        wall.query(sql, &params[..2]),
        Err(RlmError::Invalid(_))
    ));
}

#[test]
fn read_is_scoped_clamped_and_hydrated() {
    let (_dir, wall) = wall();
    let rows = wall.read("s1", 2, 1, 1, false).unwrap();
    let seqs: Vec<_> = rows.iter().map(|r| r["seq"].clone()).collect();
    assert_eq!(seqs, [1, 2, 3]);
    let all = wall.read("s1", 0, usize::MAX, usize::MAX, false).unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(wall.read("s1", 0, 0, usize::MAX, false).unwrap().len(), 5);
    assert!(wall.read("s9", 0, 9, 9, true).unwrap().is_empty());
    assert!(wall.read("s1", i64::MAX, 1, 1, true).unwrap().is_empty());

    let rows = wall.read("s2", 0, 0, 2, true).unwrap();
    assert_eq!(rows[0]["blob_text"], "payload [REDACTED:anthropic]");
    assert_eq!(rows[1]["blob_text"], Value::Null);
    assert_eq!(rows[2]["blob_text"], "<blob 3 bytes>");
    assert!(!serde_json::to_string(&rows).unwrap().contains("OTHERSCOPE"));
}

#[test]
fn silent_reads_of_base_tables_are_denied() {
    let (_dir, wall) = wall();
    for sql in [
        "WITH c(text) AS (SELECT 'OTHERSCOPE') SELECT c.text FROM c JOIN main.docs USING(text)",
        "SELECT 1 FROM (SELECT 'theirs' AS scope,'s1' AS session_id,0 AS seq) JOIN main.entries USING(scope,session_id,seq)",
        "WITH c(scope) AS (SELECT 'theirs') SELECT * FROM c NATURAL JOIN docs",
        "SELECT * FROM entries JOIN docs /* x */ uSiNg (scope)",
        "SELECT * FROM entries JOIN docs\u{feff}\n \u{feff}USING (scope)",
        "SELECT $x('), 1 FROM main.docs --'",
        "SELECT :a",
        "SELECT 1 FROM main /* c */ . docs",
        "SELECT 1 FROM main \u{feff}.docs",
        "SELECT 1 FROM 'main'.docs",
        "SELECT 1 FROM `MAIN`.[docs]",
        "SELECT 1 FROM 'sqlite_master'",
        "SELECT 1 FROM temp.\"sqlite_temp_master\"",
        "SELECT 1 FROM entries WHERE 'x' IN main.docs",
    ] {
        assert!(
            matches!(wall.query(sql, &[]), Err(RlmError::Denied(_))),
            "{sql}"
        );
    }
    // Every other way to name a hidden table, none of which may return rows or even counts.
    for table in [
        "blobs",
        "vectors",
        "entries_fts",
        "entries_fts_docsize",
        "docs_tri_data",
    ] {
        for sql in [
            format!("SELECT EXISTS(SELECT * FROM {table})"),
            format!("SELECT 'theirs' IN {table}"),
            format!("SELECT ('entry',1,'theirs',x'01') IN {table}"),
            format!("SELECT (1,2) = (SELECT 1, count(*) FROM {table})"),
            format!("SELECT 1 FROM {table} ORDER BY rowid"),
            format!("SELECT 1 FROM docs RIGHT JOIN {table} ON 1"),
            format!("SELECT 1 FROM docs FULL JOIN {table} ON 1"),
            format!("SELECT 1 FROM {table} NOT INDEXED"),
            format!("SELECT 1 FROM {table} INDEXED BY sqlite_autoindex_blobs_1"),
            format!("SELECT count(*) OVER () FROM {table}"),
            format!("SELECT 1 FROM temp.{table}"),
        ] {
            assert!(wall.query(&sql, &[]).is_err(), "{sql}");
        }
    }
    for (sql, expected) in [
        (
            "SELECT 'natural using main.x' -- NATURAL USING main.x",
            "natural using main.x",
        ),
        (
            "SELECT \"using\" FROM (SELECT 'it''s' AS \"using\") /* USING */",
            "it's",
        ),
        ("WITH blobs(x) AS (SELECT 'cte') SELECT x FROM blobs", "cte"),
    ] {
        assert_eq!(one(&wall.query(sql, &[]).unwrap()), expected, "{sql}");
    }
    let sql = "SELECT count(*) FROM entries e JOIN docs d ON d.scope = e.scope";
    assert_eq!(one(&wall.query(sql, &[]).unwrap()), &json!(8));
}

#[test]
fn uninterruptible_functions_cannot_overrun() {
    let (_dir, wall) = wall_with(Limits {
        sql_deadline: Duration::from_millis(500),
        ..Limits::default()
    });
    let numbers = "WITH RECURSIVE g(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM g WHERE i<60000)";
    let big = "WITH a AS MATERIALIZED (SELECT printf('%.*c',3000000,'a') x),
        j AS MATERIALIZED (SELECT '[' || replace(x,'a','1,') || '1]' j FROM a)";
    let columns = |expr: &str| vec![expr; 90].join(",");
    let like = columns(&format!("x LIKE '%{}b'", "a".repeat(250)));
    let glob = columns(&format!("x GLOB '*{}b*'", "a?".repeat(100)));
    let paths = vec!["'$[#-1]'"; 90].join(",");
    for sql in [
        format!(
            "{numbers}, a AS MATERIALIZED (SELECT json_group_object('a'||i,1) j, json_group_object('b'||i,1) k FROM g) SELECT length(json_patch(j,k)) FROM a"
        ),
        format!("{big} SELECT {like} FROM a"),
        format!("{big} SELECT {glob} FROM a"),
        format!("{big} SELECT {} FROM j", columns("length(json(j))")),
        format!(
            "{big} SELECT {} FROM j",
            columns(&format!("json_extract(j,{paths})"))
        ),
        format!("{big} SELECT {} FROM a", columns("instr(x, x||'b')")),
        format!(
            "{big} SELECT {} FROM a",
            columns("length(replace(x,'a','bcd'))")
        ),
        format!(
            "{big} SELECT {} FROM a",
            columns("length(printf('%s%s',x,x))")
        ),
        format!("{big} SELECT {} FROM a", columns("length(upper(x))")),
        format!("{big} SELECT length(group_concat(x)) FROM a, json_each('[1,2,3,4]')"),
    ] {
        let started = Instant::now();
        let result = wall.query(&sql, &[]);
        let elapsed = started.elapsed();
        println!("{elapsed:?} {:?}", result.map(|r| r.rows.len()));
        assert!(
            elapsed < Duration::from_millis(1_500),
            "{elapsed:?} {}",
            &sql[..300]
        );
        assert_eq!(
            one(&wall.query("SELECT count(*) FROM entries", &[]).unwrap()),
            &json!(8)
        );
    }
}

#[test]
fn like_and_glob_keep_sqlite_semantics() {
    let (_dir, wall) = wall();
    let plain = Connection::open_in_memory().unwrap();
    for expr in [
        "'Hello' LIKE 'hEL%'",
        "'Привет' LIKE 'привет'",
        "'é' LIKE '_'",
        "'a.c' LIKE 'a.c'",
        "'abc' LIKE 'a.c'",
        "'a%c' LIKE 'a\\%c' ESCAPE '\\'",
        "'abc' LIKE 'a\\%c' ESCAPE '\\'",
        "'a' LIKE 'a\\' ESCAPE '\\'",
        "'a\nb' LIKE 'a%b'",
        "'a\n' LIKE 'a'",
        "'' LIKE '%'",
        "'' LIKE ''",
        "NULL LIKE 'a'",
        "'a' LIKE NULL",
        "12 LIKE '1%'",
        "'abc' NOT LIKE '%b%'",
        "'Abc' GLOB 'a*'",
        "'abc' GLOB 'a?c'",
        "'a]c' GLOB 'a[]]c'",
        "'a-c' GLOB 'a[x-]c'",
        "'abc' GLOB 'a[^b]c'",
        "'abc' GLOB 'a[a-c]c'",
        "'abc' GLOB 'a[c-a]c'",
        "'a[' GLOB 'a['",
        "'a^c' GLOB 'a[b^]c'",
        "'a\\c' GLOB 'a[\\]c'",
        "'яб' GLOB '[а-я]*'",
    ] {
        let sql = format!("SELECT {expr}");
        let expected: Option<i64> = plain.query_row(&sql, [], |r| r.get(0)).unwrap();
        assert_eq!(
            one(&wall.query(&sql, &[]).unwrap()),
            &json!(expected),
            "{expr}"
        );
    }
}

#[test]
fn math_functions_exist() {
    let (_dir, wall) = wall();
    for (expr, expected) in [
        ("ceil(1.2)", json!(2.0)),
        ("ceiling(-1.2)", json!(-1.0)),
        ("floor(-1.2)", json!(-2.0)),
        ("floor(7)", json!(7)),
        ("trunc(-1.7)", json!(-1.0)),
        ("mod(7, 4)", json!(3.0)),
        ("mod(7, 0)", json!(null)),
        ("pow(2, 10)", json!(1024.0)),
        ("power(9, 0.5)", json!(3.0)),
        ("sqrt(16)", json!(4.0)),
        ("sqrt(-1)", json!(null)),
        ("exp(0)", json!(1.0)),
        ("ln(1)", json!(0.0)),
        ("ln(0)", json!(null)),
        ("log(1000)", json!(3.0)),
        ("log10(100)", json!(2.0)),
        ("log2(8)", json!(3.0)),
        ("log(2, 8)", json!(3.0)),
        ("ceil(NULL)", json!(null)),
        ("pow(NULL, 2)", json!(null)),
        ("floor('2.5')", json!(2.0)),
        ("sqrt('x')", json!(null)),
    ] {
        let result = wall.query(&format!("SELECT {expr}"), &[]);
        assert_eq!(one(&result.unwrap()), &expected, "{expr}");
    }
}

#[test]
fn rowid_is_id_and_stays_out_of_star() {
    let (_dir, wall) = wall();
    let rows = wall
        .query("SELECT rowid, e.id FROM entries e ORDER BY e.rowid", &[])
        .unwrap();
    assert_eq!(rows.columns, ["rowid", "id"]);
    assert!(rows.rows.iter().all(|r| r["rowid"] == r["id"]));
    let star = wall.query("SELECT * FROM docs", &[]).unwrap();
    assert_eq!(star.columns, ["id", "scope", "path", "title", "ts", "text"]);
}
