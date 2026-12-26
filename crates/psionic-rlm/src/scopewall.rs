//! Read-only, scope-filtered SQL: the only path model-authored SQL can take.
//!
//! SQLite reports a CTE's name as the authorizer "accessor" exactly as it does a view's, so
//! `WITH entries AS (SELECT * FROM main.entries) ...` forges any accessor whose name is known.
//! The public views therefore delegate to inner views with a random per-connection prefix, and
//! only that prefix unlocks base tables. The prefix must never reach a caller.
//!
//! The authorizer is not told about every read (`JOIN main.docs USING(text)` is silent), so
//! base tables must also be unnameable: `check_statement` rejects `main.` and `sqlite_*`, and
//! an empty TEMP view shadows every other table.
//!
//! The progress handler runs between opcodes only, and one built-in call can take seconds, so
//! statements run on a worker thread that is abandoned when it overruns.
use std::{
    borrow::Cow,
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use regex::Regex;
use rusqlite::{
    Connection, ErrorCode, OpenFlags,
    functions::{Context, FunctionFlags},
    hooks::{AuthAction, AuthContext, Authorization},
    limits::Limit,
    types::{ToSqlOutput, Value as SqlValue, ValueRef},
};
use serde_json::{Map, Value};

use crate::{Limits, QueryResult, Result, RlmError, scrub::scrub};

/// Largest string, blob or row SQLite may build.
const MAX_LENGTH: usize = 16 * 1024 * 1024;
const MAX_LIKE_PATTERN: usize = 256;
/// How long a worker may overrun `sql_deadline` before it is abandoned.
const GRACE: Duration = Duration::from_millis(250);
const MAX_READ_ENTRIES: usize = 50;
const MAX_HYDRATED_BYTES: usize = 256 * 1024;
/// JSON bytes one result may hold. Any single row the cell and column caps allow fits.
pub(crate) const MAX_RESULT_BYTES: usize = 8 * 1024 * 1024;
const MAX_SAFE_INTEGER: u64 = 1 << 53;

const PUBLIC_VIEWS: [(&str, &str); 3] = [
    (
        "entries",
        "id, scope, session_id, seq, ts, role, kind, text, blob",
    ),
    ("docs", "id, scope, path, title, ts, text"),
    (
        "retrieval_strategies",
        "id, scope, name, when_text, recipe, verified_by_session, created_at, updated_at",
    ),
];

#[rustfmt::skip]
const FUNCTIONS: &[&str] = &[
    // scalar
    "abs", "char", "coalesce", "concat", "concat_ws", "format", "glob", "hex", "if", "ifnull",
    "iif", "instr", "length", "like", "likely", "lower", "ltrim", "max", "min", "nullif",
    "octet_length", "printf", "quote", "random", "replace", "round", "rtrim", "sign", "substr",
    "substring", "trim", "typeof", "unhex", "unicode", "unlikely", "upper", "zeroblob",
    // math
    "ceil", "ceiling", "exp", "floor", "ln", "log", "log10", "log2", "mod", "pow", "power",
    "sqrt", "trunc",
    // aggregate and window
    "avg", "count", "group_concat", "string_agg", "sum", "total", "cume_dist", "dense_rank",
    "first_value", "lag", "last_value", "lead", "nth_value", "ntile", "percent_rank", "rank",
    "row_number",
    // date
    "current_date", "current_time", "current_timestamp", "date", "datetime", "julianday",
    "strftime", "time", "timediff", "unixepoch",
    // json
    "->", "->>", "json", "json_array", "json_array_length", "json_each", "json_error_position",
    "json_extract", "json_group_array", "json_group_object", "json_insert", "json_object",
    "json_quote", "json_remove", "json_replace", "json_set",
    "json_tree", "json_type", "json_valid",
];

type Job = Box<dyn FnOnce(&Wall) + Send>;

pub struct ScopeWall {
    path: PathBuf,
    scopes: Vec<String>,
    limits: Limits,
    worker: Mutex<Option<Sender<Job>>>,
}

impl ScopeWall {
    pub fn open(db_path: impl AsRef<Path>, scopes: &[String], limits: &Limits) -> Result<Self> {
        let wall = Self {
            path: db_path.as_ref().to_owned(),
            scopes: scopes.to_vec(),
            limits: limits.clone(),
            worker: Mutex::new(None),
        };
        *wall.worker.lock().unwrap_or_else(PoisonError::into_inner) = Some(wall.spawn()?);
        Ok(wall)
    }

    /// Runs one model-authored `SELECT`/`WITH`.
    pub fn query(&self, sql: &str, params: &[Value]) -> Result<QueryResult> {
        check_statement(sql)?;
        let (sql, params) = (sql.to_owned(), params.to_vec());
        self.on_worker(move |wall| wall.run(&sql, &params, wall.limits.row_cap))
    }

    /// Entries of one session around `seq`. `before + after + 1` is clamped to 50, `before`
    /// first. With `hydrate`, entries carrying a blob gain a `blob_text` key.
    pub fn read(
        &self,
        session_id: &str,
        seq: i64,
        before: usize,
        after: usize,
        hydrate: bool,
    ) -> Result<Vec<Map<String, Value>>> {
        let session_id = session_id.to_owned();
        self.on_worker(move |wall| wall.read(&session_id, seq, before, after, hydrate))
    }

    /// The worker ends when its sender is dropped and its current job returns.
    fn spawn(&self) -> Result<Sender<Job>> {
        let wall = Wall::open(&self.path, &self.scopes, &self.limits)?;
        let (sender, jobs) = mpsc::channel::<Job>();
        thread::Builder::new()
            .name("scopewall".into())
            .spawn(move || jobs.into_iter().for_each(|job| job(&wall)))
            .map_err(|e| RlmError::Invalid(format!("cannot start the SQL worker: {e}")))?;
        Ok(sender)
    }

    fn on_worker<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Wall) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let mut slot = self.worker.lock().unwrap_or_else(PoisonError::into_inner);
        let worker = match slot.take() {
            Some(worker) => worker,
            None => self.spawn()?,
        };
        let (reply, answer) = mpsc::channel();
        let job: Job = Box::new(move |wall| {
            wall.arm();
            // The receiver is gone when this job was abandoned.
            let _ = reply.send(work(wall));
        });
        let stopped = || RlmError::Invalid("the SQL worker stopped".into());
        worker.send(job).map_err(|_| stopped())?;
        match answer.recv_timeout(self.limits.sql_deadline + GRACE) {
            Ok(result) => {
                *slot = Some(worker);
                result
            }
            Err(RecvTimeoutError::Timeout) => Err(timed_out(&self.limits)),
            Err(RecvTimeoutError::Disconnected) => Err(stopped()),
        }
    }
}

struct Wall {
    conn: Connection,
    limits: Limits,
    /// Random name prefix of the inner views.
    prefix: String,
    epoch: Instant,
    /// Nanoseconds after `epoch` at which the progress handler interrupts.
    deadline: Arc<AtomicU64>,
}

impl Wall {
    fn open(db_path: &Path, scopes: &[String], limits: &Limits) -> Result<Self> {
        let mut conn = Connection::open_with_flags(
            db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(limits.sql_deadline)?;
        let prefix: String =
            conn.query_row("SELECT 'w' || lower(hex(randomblob(16))) || '_'", [], |r| {
                r.get(0)
            })?;
        install_views(&conn, &prefix, scopes)?;
        install_linear_functions(&conn)?;
        install_math_functions(&conn)?;
        let reserved = reserved_names(&conn)?;
        shadow_tables(&conn, &reserved)?;
        conn.pragma_update(None, "query_only", true)?;

        for (limit, value) in [
            (Limit::SQLITE_LIMIT_LENGTH, MAX_LENGTH as i32),
            (Limit::SQLITE_LIMIT_SQL_LENGTH, 64 * 1024),
            (Limit::SQLITE_LIMIT_COLUMN, 100),
            (Limit::SQLITE_LIMIT_EXPR_DEPTH, 200),
            (Limit::SQLITE_LIMIT_COMPOUND_SELECT, 50),
            (Limit::SQLITE_LIMIT_ATTACHED, 0),
            (Limit::SQLITE_LIMIT_WORKER_THREADS, 0),
        ] {
            conn.set_limit(limit, value)?;
        }

        let epoch = Instant::now();
        let deadline = Arc::new(AtomicU64::new(u64::MAX));
        let shared = Arc::clone(&deadline);
        conn.progress_handler(
            50,
            Some(move || nanos(epoch.elapsed()) >= shared.load(Ordering::Relaxed)),
        )?;
        let auth_prefix = prefix.clone();
        conn.authorizer(Some(move |ctx: AuthContext<'_>| {
            authorize(&ctx, &auth_prefix, &reserved)
        }))?;
        Ok(Self {
            conn,
            limits: limits.clone(),
            prefix,
            epoch,
            deadline,
        })
    }

    fn read(
        &self,
        session_id: &str,
        seq: i64,
        before: usize,
        after: usize,
        hydrate: bool,
    ) -> Result<Vec<Map<String, Value>>> {
        let before = before.min(MAX_READ_ENTRIES - 1);
        let after = after.min(MAX_READ_ENTRIES - 1 - before);
        let result = self.run(
            "SELECT id, scope, session_id, seq, ts, role, kind, text, blob FROM entries \
                 WHERE session_id = ? AND seq BETWEEN ? AND ? ORDER BY seq, scope",
            &[
                session_id.into(),
                seq.saturating_sub(before as i64).into(),
                seq.saturating_add(after as i64).into(),
            ],
            MAX_READ_ENTRIES,
        )?;
        let mut rows = result.rows;
        if result.truncated {
            mark_truncated(&mut rows);
        }
        if hydrate {
            let mut bytes: usize = rows.iter().map(row_bytes).sum();
            for row in &mut rows {
                if row.get("blob").is_some_and(Value::is_string)
                    && let Some(id) = row.get("id").and_then(Value::as_i64)
                {
                    let mut text = self.hydrate(id)?.map_or(Value::Null, Value::String);
                    if bytes + json_bytes(&text) > MAX_RESULT_BYTES {
                        text = "<blob omitted: the result is too large; read fewer entries>".into();
                    }
                    bytes += json_bytes(&text);
                    row.insert("blob_text".into(), text);
                }
            }
        }
        Ok(rows)
    }

    fn hydrate(&self, entry_id: i64) -> Result<Option<String>> {
        let from = format!(
            "FROM entries e JOIN {}blobs b \
             ON b.scope = e.scope AND e.blob = 'blob:sha256:' || b.sha256 WHERE e.id = ?",
            self.prefix
        );
        // length() does not load the blob, so an oversized one never hits MAX_LENGTH.
        let size =
            match self
                .conn
                .query_row(&format!("SELECT length(b.data) {from}"), [entry_id], |r| {
                    r.get::<_, i64>(0)
                }) {
                Ok(size) => size,
                Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
                Err(e) => return Err(self.error(e)),
            };
        let placeholder = Some(format!("<blob {size} bytes>"));
        if size >= MAX_LENGTH as i64 {
            return Ok(placeholder);
        }
        let data: Vec<u8> = self
            .conn
            .query_row(
                &format!("SELECT CAST(b.data AS BLOB) {from}"),
                [entry_id],
                |r| r.get(0),
            )
            .map_err(|e| self.error(e))?;
        let Ok(text) = String::from_utf8(data) else {
            return Ok(placeholder);
        };
        let clean = scrub(&text);
        let mut cut = clean.len().min(MAX_HYDRATED_BYTES);
        while !clean.is_char_boundary(cut) {
            cut -= 1;
        }
        Ok(Some(mark_cut(&clean, cut)))
    }

    fn arm(&self) {
        let at = nanos(self.epoch.elapsed() + self.limits.sql_deadline);
        self.deadline.store(at, Ordering::Relaxed);
    }

    fn run(&self, sql: &str, params: &[Value], row_cap: usize) -> Result<QueryResult> {
        let started = Instant::now();
        let mut stmt = self.conn.prepare(sql).map_err(|e| self.error(e))?;
        if !stmt.readonly() {
            return Err(RlmError::Denied("statement is not read-only".into()));
        }
        if stmt.parameter_count() != params.len() {
            return Err(RlmError::Invalid(format!(
                "statement has {} parameters, {} given",
                stmt.parameter_count(),
                params.len()
            )));
        }
        // `SELECT *` should not repeat `id` as the views' `rowid` alias.
        let hide_rowid = !sql.to_ascii_lowercase().contains("rowid");
        let shown: Vec<usize> = (0..stmt.column_count())
            .filter(|i| !(hide_rowid && stmt.column_name(*i).is_ok_and(|name| name == "rowid")))
            .collect();
        let columns = unique_names(shown.iter().filter_map(|i| stmt.column_name(*i).ok()));
        let params = params.iter().map(to_sql).collect::<Result<Vec<_>>>()?;
        let mut rows = stmt
            .query(rusqlite::params_from_iter(params))
            .map_err(|e| self.error(e))?;
        let mut result = QueryResult::default();
        let mut bytes = 0;
        while let Some(row) = rows.next().map_err(|e| self.error(e))? {
            if result.rows.len() == row_cap {
                result.truncated = true;
                break;
            }
            let mut map = Map::with_capacity(columns.len());
            for (i, name) in shown.iter().zip(&columns) {
                // Rust-side scrubbing is outside the progress handler.
                if started.elapsed() >= self.limits.sql_deadline {
                    return Err(timed_out(&self.limits));
                }
                let cell = row.get_ref(*i).map_err(|e| self.error(e))?;
                map.insert(name.clone(), to_json(cell, self.limits.cell_chars));
            }
            bytes += row_bytes(&map);
            if bytes > MAX_RESULT_BYTES {
                result.truncated = true;
                break;
            }
            result.rows.push(map);
        }
        drop(rows);
        result.columns = columns;
        result.elapsed_ms = started.elapsed().as_millis() as u64;
        Ok(result)
    }

    /// SQLite messages can quote cell data and inner view names, so none pass through raw.
    fn error(&self, error: rusqlite::Error) -> RlmError {
        let code = error.sqlite_error_code();
        let message = match error {
            rusqlite::Error::SqlInputError { msg, .. } => msg,
            rusqlite::Error::MultipleStatement => {
                return RlmError::Denied("only one statement is allowed".into());
            }
            other => other.to_string(),
        };
        let message = scrub(&message.replace(&self.prefix, "")).into_owned();
        if code == Some(ErrorCode::OperationInterrupted) {
            timed_out(&self.limits)
        } else if code == Some(ErrorCode::AuthorizationForStatementDenied)
            || message.starts_with("not authorized")
        {
            RlmError::Denied(message)
        } else {
            RlmError::Invalid(message)
        }
    }
}

/// Upper bound of the serialized size; control characters take six bytes.
fn text_bytes(text: &str) -> usize {
    text.bytes().fold(3, |sum, byte| {
        sum + match byte {
            0..0x20 => 6,
            b'"' | b'\\' => 2,
            _ => 1,
        }
    })
}

fn json_bytes(value: &Value) -> usize {
    match value {
        Value::String(text) => text_bytes(text),
        Value::Array(items) => 3 + items.iter().map(json_bytes).sum::<usize>(),
        Value::Object(map) => row_bytes(map),
        Value::Null | Value::Bool(_) | Value::Number(_) => 25,
    }
}

fn row_bytes(row: &Map<String, Value>) -> usize {
    3 + row
        .iter()
        .map(|(key, value)| text_bytes(key) + json_bytes(value))
        .sum::<usize>()
}

/// Drops the rows past the byte budget. True when it dropped any.
pub(crate) fn keep_within_budget(rows: &mut Vec<Map<String, Value>>) -> bool {
    let mut bytes = 0;
    let keep = rows
        .iter()
        .take_while(|row| {
            bytes += row_bytes(row);
            bytes <= MAX_RESULT_BYTES
        })
        .count();
    let dropped = keep < rows.len();
    rows.truncate(keep);
    dropped
}

/// Results that are bare arrays carry the flag on their last row.
pub(crate) fn mark_truncated(rows: &mut Vec<Map<String, Value>>) {
    if rows.is_empty() {
        rows.push(Map::new());
    }
    if let Some(last) = rows.last_mut() {
        last.insert("truncated".into(), true.into());
    }
}

fn timed_out(limits: &Limits) -> RlmError {
    RlmError::Deadline(format!("SQL exceeded {:?}", limits.sql_deadline))
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

fn install_views(conn: &Connection, prefix: &str, scopes: &[String]) -> Result<()> {
    conn.execute_batch(&format!(
        "CREATE TEMP TABLE {prefix}scopes(scope TEXT PRIMARY KEY) WITHOUT ROWID"
    ))?;
    for scope in scopes {
        conn.execute(
            &format!("INSERT OR IGNORE INTO temp.{prefix}scopes VALUES (?)"),
            [scope],
        )?;
    }
    for (table, columns) in PUBLIC_VIEWS
        .map(|(table, columns)| (table, format!("{columns}, id AS rowid")))
        .into_iter()
        .chain([("blobs", "scope, sha256, data".to_owned())])
    {
        conn.execute_batch(&format!(
            "CREATE TEMP VIEW {prefix}{table} AS SELECT {columns} FROM main.{table} \
             WHERE scope IN (SELECT scope FROM temp.{prefix}scopes)"
        ))?;
    }
    for (table, columns) in PUBLIC_VIEWS {
        conn.execute_batch(&format!(
            "CREATE TEMP VIEW {table} AS SELECT {columns}, rowid FROM temp.{prefix}{table}"
        ))?;
    }
    Ok(())
}

/// Unqualified names resolve to TEMP first, so these empty views hide the real tables.
/// `sqlite_*` names cannot be shadowed; `check_statement` rejects them.
fn shadow_tables(conn: &Connection, names: &HashSet<String>) -> Result<()> {
    for name in names.iter().filter(|name| !is_internal(name)) {
        let name = name.replace('"', "\"\"");
        conn.execute_batch(&format!(
            "CREATE TEMP VIEW \"{name}\" AS SELECT NULL AS hidden WHERE 0"
        ))?;
    }
    Ok(())
}

fn is_internal(name: &str) -> bool {
    ["sqlite_", "pragma_"].iter().any(|prefix| {
        name.get(..prefix.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(prefix))
    })
}

/// Lowercased names of every real table and virtual-table module. SQLite reports a table whose
/// columns are never used (`SELECT 1 FROM blobs`) with no database name, like a CTE; this set
/// tells the two apart.
fn reserved_names(conn: &Connection) -> Result<HashSet<String>> {
    let mut names: HashSet<String> = HashSet::new();
    for sql in [
        "SELECT lower(name) FROM main.sqlite_master",
        "SELECT lower(name) FROM pragma_module_list",
    ] {
        let mut stmt = conn.prepare(sql)?;
        for name in stmt.query_map([], |r| r.get(0))? {
            names.insert(name?);
        }
    }
    for (view, _) in PUBLIC_VIEWS {
        names.remove(view);
    }
    names.retain(|name| !is_json_table(name));
    Ok(names)
}

fn is_json_table(name: &str) -> bool {
    name.eq_ignore_ascii_case("json_each") || name.eq_ignore_ascii_case("json_tree")
}

fn authorize(ctx: &AuthContext<'_>, prefix: &str, reserved: &HashSet<String>) -> Authorization {
    let allowed = match ctx.action {
        AuthAction::Select | AuthAction::Recursive => true,
        AuthAction::Function { function_name } => FUNCTIONS
            .iter()
            .any(|name| name.eq_ignore_ascii_case(function_name)),
        AuthAction::Read {
            table_name,
            column_name,
        } => {
            let public = PUBLIC_VIEWS
                .iter()
                .any(|(view, _)| view.eq_ignore_ascii_case(table_name));
            let inner = ctx.accessor.and_then(|a| a.strip_prefix(prefix));
            match ctx.database_name.map(str::to_ascii_lowercase).as_deref() {
                Some("temp") => match table_name.strip_prefix(prefix) {
                    Some("scopes") => inner.is_some(),
                    Some(_) => true,
                    None => public,
                },
                Some("main") => is_json_table(table_name) || inner == Some(table_name),
                Some(_) => false,
                None => {
                    let name = table_name.to_ascii_lowercase();
                    column_name.is_empty() && !is_internal(&name) && !reserved.contains(&name)
                }
            }
        }
        _ => false,
    };
    if allowed {
        Authorization::Allow
    } else {
        Authorization::Deny
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
    /// Keyword, identifier or number.
    Word(&'a str),
    /// `"x"`, `[x]` or `` `x` ``, without the quotes.
    Quoted(&'a str),
    /// `'x'`, which SQLite also accepts as a table or schema name.
    Str(&'a str),
    Symbol(char),
}

/// First token of `sql` and the rest, skipping whitespace and comments as SQLite does.
fn next_token(mut sql: &str) -> Option<(Token<'_>, &str)> {
    loop {
        sql = sql.trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\u{feff}');
        sql = if let Some(comment) = sql.strip_prefix("--") {
            comment.split_once('\n').map_or("", |(_, rest)| rest)
        } else if let Some(comment) = sql.strip_prefix("/*") {
            comment.split_once("*/").map_or("", |(_, rest)| rest)
        } else {
            break;
        };
    }
    let first = sql.chars().next()?;
    let body = &sql[first.len_utf8()..];
    if let '\'' | '"' | '`' | '[' = first {
        let close = if first == '[' { ']' } else { first };
        let mut end = 0;
        loop {
            // Unterminated: SQLite reports the error.
            end += body[end..].find(close).unwrap_or(body.len() - end);
            if first == '[' || body[end..].chars().nth(1) != Some(close) {
                break;
            }
            end += 2;
        }
        let rest = body.get(end + 1..).unwrap_or("");
        let text = &body[..end];
        let token = if first == '\'' {
            Token::Str(text)
        } else {
            Token::Quoted(text)
        };
        return Some((token, rest));
    }
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$' || !c.is_ascii();
    if word(first) && first != '$' {
        let end = sql.find(|c| !word(c)).unwrap_or(sql.len());
        return Some((Token::Word(&sql[..end]), &sql[end..]));
    }
    Some((Token::Symbol(first), body))
}

/// Rejects what the authorizer cannot see: `EXPLAIN` (read-only, but prints inner names),
/// implicit join columns, and any way to name a base table.
fn check_statement(sql: &str) -> Result<()> {
    let denied = |message: &str| Err(RlmError::Denied(message.into()));
    if sql.contains('\0') {
        return denied("NUL in SQL");
    }
    let mut rest = sql;
    let mut previous = None;
    while let Some((token, tail)) = next_token(rest) {
        rest = tail;
        let is = |word: &str| matches!(token, Token::Word(w) if w.eq_ignore_ascii_case(word));
        if previous.is_none() && !is("select") && !is("with") {
            break;
        }
        if is("using") || is("natural") {
            return denied("USING and NATURAL joins are not allowed; join with ON a.x = b.x");
        }
        match token {
            // SQLite reads `$x(')` as one token, which would desynchronise this tokenizer.
            Token::Symbol('$' | '@' | '#' | ':') => {
                return denied("only positional ? parameters are allowed");
            }
            Token::Symbol('.') => {
                if let Some(Token::Word(name) | Token::Quoted(name) | Token::Str(name)) = previous
                    && name.eq_ignore_ascii_case("main")
                {
                    return denied(
                        "main.* is not accessible; use entries, docs or retrieval_strategies",
                    );
                }
            }
            Token::Word(name) | Token::Quoted(name) if is_internal(name) => {
                return denied("sqlite_* and pragma_* names are not accessible");
            }
            Token::Str(name)
                if is_internal(name)
                    && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') =>
            {
                return denied("pass sqlite_* and pragma_* strings as ? parameters");
            }
            _ => {}
        }
        previous = Some(token);
    }
    if previous.is_none() {
        return denied("only a single SELECT or WITH statement is allowed");
    }
    Ok(())
}

/// Scrubbed names, with `_2`, `_3`… on repeats because rows are keyed by name.
fn unique_names<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut seen = HashSet::new();
    names
        .map(|name| {
            let base = scrub(name).into_owned();
            let mut unique = base.clone();
            let mut n = 2;
            while !seen.insert(unique.clone()) {
                unique = format!("{base}_{n}");
                n += 1;
            }
            unique
        })
        .collect()
}

fn to_sql(value: &Value) -> Result<ToSqlOutput<'_>> {
    Ok(ToSqlOutput::Owned(match value {
        Value::Null => SqlValue::Null,
        Value::Bool(b) => SqlValue::Integer(i64::from(*b)),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => SqlValue::Integer(i),
            (None, Some(f)) => SqlValue::Real(f),
            (None, None) => return Err(RlmError::Invalid(format!("number parameter {n}"))),
        },
        Value::String(s) => return Ok(ToSqlOutput::Borrowed(ValueRef::Text(s.as_bytes()))),
        Value::Array(_) | Value::Object(_) => SqlValue::Text(value.to_string()),
    }))
}

fn to_json(cell: ValueRef<'_>, max_chars: usize) -> Value {
    match cell {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) if i.unsigned_abs() > MAX_SAFE_INTEGER => i.to_string().into(),
        ValueRef::Integer(i) => i.into(),
        // Infinity has no JSON number.
        ValueRef::Real(f) if !f.is_finite() => f.to_string().into(),
        ValueRef::Real(f) => f.into(),
        ValueRef::Text(bytes) => {
            let text = String::from_utf8_lossy(bytes);
            let clean = scrub(&text);
            let cut = clean
                .char_indices()
                .nth(max_chars)
                .map_or(clean.len(), |(at, _)| at);
            mark_cut(&clean, cut).into()
        }
        ValueRef::Blob(bytes) => format!("<blob {} bytes>", bytes.len()).into(),
    }
}

fn mark_cut(text: &str, cut: usize) -> String {
    match text[cut..].chars().count() {
        0 => text.to_owned(),
        more => format!("{}…[+{more} chars]", &text[..cut]),
    }
}

/// SQLite's own `instr`, `replace`, `trim`, `LIKE` and `GLOB` are quadratic within a single opcode, where the
/// progress handler cannot interrupt. These replacements are linear.
fn install_linear_functions(conn: &Connection) -> Result<()> {
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    conn.create_scalar_function("instr", 2, flags, |ctx| {
        let (Some(text), Some(needle)) = (text_arg(ctx, 0), text_arg(ctx, 1)) else {
            return Ok(None);
        };
        Ok(Some(
            text.find(&*needle)
                .map_or(0, |at| text[..at].chars().count() as i64 + 1),
        ))
    })?;
    conn.create_scalar_function("replace", 3, flags, |ctx| {
        let (Some(text), Some(from), Some(to)) =
            (text_arg(ctx, 0), text_arg(ctx, 1), text_arg(ctx, 2))
        else {
            return Ok(None);
        };
        if from.is_empty() {
            return Ok(Some(text.into_owned()));
        }
        // Sized before allocating: the output can be the product of the inputs.
        let hits = text.matches(&*from).count();
        if text.len() - hits * from.len() + hits.saturating_mul(to.len()) > MAX_LENGTH {
            return Err(rusqlite::Error::UserFunctionError(
                "string or blob too big".into(),
            ));
        }
        Ok(Some(text.replace(&*from, &to)))
    })?;
    for (name, left, right) in [
        ("trim", true, true),
        ("ltrim", true, false),
        ("rtrim", false, true),
    ] {
        conn.create_scalar_function(name, 2, flags, move |ctx| {
            let (Some(text), Some(chars)) = (text_arg(ctx, 0), text_arg(ctx, 1)) else {
                return Ok(None);
            };
            let set: HashSet<char> = chars.chars().collect();
            let mut out: &str = &text;
            if left {
                out = out.trim_start_matches(|c| set.contains(&c));
            }
            if right {
                out = out.trim_end_matches(|c| set.contains(&c));
            }
            Ok(Some(out.to_owned()))
        })?;
    }
    for (name, args) in [("like", 2), ("like", 3), ("glob", 2)] {
        conn.create_scalar_function(name, args, flags, move |ctx| {
            let Some(text) = text_arg(ctx, 1) else {
                return Ok(None);
            };
            let escape = if args == 3 {
                let Some(escape) = text_arg(ctx, 2) else {
                    return Ok(None);
                };
                let mut chars = escape.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => Some(c),
                    _ => return Err(user_error("ESCAPE expression must be a single character")),
                }
            } else {
                None
            };
            let Some(pattern) = text_arg(ctx, 0) else {
                return Ok(None);
            };
            let compile = || Matcher::new(&pattern, name == "glob", escape);
            // Cached while the pattern is constant; the escape may still vary.
            let cached = ctx.get_or_create_aux(0, |_| compile())?;
            Ok(Some(if cached.escape == escape {
                cached.matches(&text)
            } else {
                compile()?.matches(&text)
            }))
        })?;
    }
    Ok(())
}

fn user_error(message: &str) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(message.into())
}

/// A LIKE or GLOB pattern as a linear-time regex; `None` never matches.
struct Matcher {
    escape: Option<char>,
    regex: Option<Regex>,
}

impl Matcher {
    fn new(pattern: &str, glob: bool, escape: Option<char>) -> rusqlite::Result<Self> {
        if pattern.len() > MAX_LIKE_PATTERN {
            return Err(user_error("LIKE or GLOB pattern too complex"));
        }
        let source = if glob {
            glob_source(pattern)
        } else {
            like_source(pattern, escape)
        };
        let regex = source
            .map(|source| Regex::new(&format!(r"(?s)\A{source}\z")))
            .transpose()
            .map_err(|_| user_error("LIKE or GLOB pattern too complex"))?;
        Ok(Self { escape, regex })
    }

    fn matches(&self, text: &str) -> bool {
        self.regex
            .as_ref()
            .is_some_and(|regex| regex.is_match(text))
    }
}

/// LIKE folds ASCII case only.
fn like_source(pattern: &str, escape: Option<char>) -> Option<String> {
    let mut out = String::new();
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        let literal = if Some(c) == escape {
            chars.next()?
        } else if c == '%' {
            out.push_str(".*");
            continue;
        } else if c == '_' {
            out.push('.');
            continue;
        } else {
            c
        };
        if literal.is_ascii_alphabetic() {
            out.extend([
                '[',
                literal.to_ascii_lowercase(),
                literal.to_ascii_uppercase(),
                ']',
            ]);
        } else {
            out.push_str(&regex::escape(literal.encode_utf8(&mut [0; 4])));
        }
    }
    Some(out)
}

/// `None` for an unterminated or empty set, which matches nothing.
fn glob_source(pattern: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '[' => {
                let negated = chars.next_if_eq(&'^').is_some();
                let mut set = String::new();
                let mut first = true;
                loop {
                    let low = chars.next()?;
                    if low == ']' && !first {
                        break;
                    }
                    first = false;
                    let mut high = low;
                    let mut ahead = chars.clone();
                    if ahead.next() == Some('-')
                        && let Some(end) = ahead.next().filter(|c| *c != ']')
                    {
                        high = end;
                        chars = ahead;
                    }
                    if low <= high {
                        set.push_str(&format!(
                            r"\x{{{:x}}}-\x{{{:x}}}",
                            u32::from(low),
                            u32::from(high)
                        ));
                    }
                }
                match (set.is_empty(), negated) {
                    (true, true) => out.push('.'),
                    (true, false) => return None,
                    (false, true) => out.push_str(&format!("[^{set}]")),
                    (false, false) => out.push_str(&format!("[{set}]")),
                }
            }
            c => out.push_str(&regex::escape(c.encode_utf8(&mut [0; 4]))),
        }
    }
    Some(out)
}

/// The bundled SQLite is built without its math functions. As there, NULL, non-numeric input
/// and domain errors give NULL.
fn install_math_functions(conn: &Connection) -> Result<()> {
    type Unary = fn(f64) -> f64;
    type Binary = fn(f64, f64) -> f64;
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC;
    let finite_log = |x: f64, log: Unary| if x > 0.0 { Some(log(x)) } else { None };
    for (name, function) in [
        ("ceil", f64::ceil as Unary),
        ("ceiling", f64::ceil),
        ("floor", f64::floor),
        ("trunc", f64::trunc),
    ] {
        conn.create_scalar_function(name, 1, flags, move |ctx| {
            Ok(match ctx.get_raw(0) {
                ValueRef::Integer(i) => SqlValue::Integer(i),
                _ => number_arg(ctx, 0).map_or(SqlValue::Null, |x| SqlValue::Real(function(x))),
            })
        })?;
    }
    for (name, function) in [("exp", f64::exp as Unary), ("sqrt", f64::sqrt)] {
        conn.create_scalar_function(name, 1, flags, move |ctx| {
            Ok(number_arg(ctx, 0).map(function).filter(|x| !x.is_nan()))
        })?;
    }
    for (name, function) in [
        ("ln", f64::ln as Unary),
        ("log", f64::log10),
        ("log10", f64::log10),
        ("log2", f64::log2),
    ] {
        conn.create_scalar_function(name, 1, flags, move |ctx| {
            Ok(number_arg(ctx, 0).and_then(|x| finite_log(x, function)))
        })?;
    }
    for (name, function) in [
        ("mod", (|x, y| x % y) as Binary),
        ("pow", f64::powf),
        ("power", f64::powf),
        ("log", |base, x| {
            if base > 0.0 && base != 1.0 && x > 0.0 {
                x.ln() / base.ln()
            } else {
                f64::NAN
            }
        }),
    ] {
        conn.create_scalar_function(name, 2, flags, move |ctx| {
            let (Some(x), Some(y)) = (number_arg(ctx, 0), number_arg(ctx, 1)) else {
                return Ok(None);
            };
            Ok(Some(function(x, y)).filter(|x| !x.is_nan()))
        })?;
    }
    Ok(())
}

fn number_arg(ctx: &Context<'_>, index: usize) -> Option<f64> {
    match ctx.get_raw(index) {
        ValueRef::Integer(i) => Some(i as f64),
        ValueRef::Real(f) => Some(f),
        ValueRef::Text(bytes) => std::str::from_utf8(bytes)
            .ok()?
            .trim()
            .parse()
            .ok()
            .filter(|x: &f64| x.is_finite()),
        ValueRef::Null | ValueRef::Blob(_) => None,
    }
}

fn text_arg<'a>(ctx: &'a Context<'_>, index: usize) -> Option<Cow<'a, str>> {
    match ctx.get_raw(index) {
        ValueRef::Null => None,
        ValueRef::Integer(i) => Some(i.to_string().into()),
        ValueRef::Real(f) => Some(format!("{f:?}").into()),
        ValueRef::Text(bytes) | ValueRef::Blob(bytes) => Some(String::from_utf8_lossy(bytes)),
    }
}
