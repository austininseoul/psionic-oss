use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use rusqlite::fallible_iterator::FallibleIterator;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Batch, Connection, params};

use crate::types::{Entry, Error, Result};

pub const DEADLINE: Duration = Duration::from_secs(2);
pub const MAX_ROWS: usize = 200;
const PROGRESS_OPS: i32 = 1;
const MAX_SQL_BYTES: usize = 16 * 1024;

/// Deterministic functions with output no larger than their input.
const FUNCTIONS: &[&str] = &[
    "abs",
    "avg",
    "coalesce",
    "count",
    "dense_rank",
    "first_value",
    "glob",
    "ifnull",
    "iif",
    "instr",
    "lag",
    "last_value",
    "lead",
    "length",
    "like",
    "lower",
    "ltrim",
    "max",
    "min",
    "nullif",
    "rank",
    "round",
    "row_number",
    "rtrim",
    "sign",
    "substr",
    "substring",
    "sum",
    "total",
    "trim",
    "unicode",
    "upper",
];

#[derive(Debug, Clone, Copy)]
pub struct Bindings<'a> {
    pub query: &'a str,
    pub project: &'a str,
    pub since: i64,
    pub until: i64,
}

/// Runs strategy SQL in a private in-memory database that physically holds one scope's rows and nothing else, so
/// even a hole in the authorizer cannot reach another user.
pub struct Sandbox {
    conn: Connection,
    ids: BTreeSet<i64>,
    /// What all further runs may take together; `None` gives each run the whole [`DEADLINE`].
    budget: Option<Duration>,
}

/// SQLite reports a table of which no column is used as a read of column "". That is the only report a CTE ever
/// causes, under the CTE's name. The sandbox holds no table but `my_entries`, so any other name is a CTE unless
/// it is a schema table or a built-in virtual table: `modules`, lower case, or one SQLite registers on first use.
fn is_cte(modules: &BTreeSet<String>, table: &str, column: &str) -> bool {
    let table = table.to_ascii_lowercase();
    let built_in = ["sqlite_", "pragma_", "json"]
        .iter()
        .any(|p| table.starts_with(p))
        || modules.contains(&table);
    column.is_empty() && !built_in
}

fn authorize(modules: &BTreeSet<String>, ctx: &AuthContext<'_>) -> Authorization {
    let allowed = match ctx.action {
        AuthAction::Select | AuthAction::Recursive => true,
        AuthAction::Read {
            table_name,
            column_name,
        } => table_name == "my_entries" || is_cte(modules, table_name, column_name),
        AuthAction::Function { function_name } => {
            FUNCTIONS.contains(&function_name.to_ascii_lowercase().as_str())
        }
        _ => false,
    };
    if allowed {
        Authorization::Allow
    } else {
        Authorization::Deny
    }
}

fn rejected(e: rusqlite::Error) -> Error {
    Error::Sql(e.to_string())
}

impl Sandbox {
    /// `entries` must already be limited to one scope and to the query's time.
    pub fn new<'a>(entries: impl IntoIterator<Item = &'a Entry>) -> Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE my_entries(id INTEGER PRIMARY KEY, project TEXT, session_id TEXT, seq INTEGER,
             ts INTEGER, role TEXT, text TEXT)",
        )?;
        let mut ids = BTreeSet::new();
        let tx = conn.transaction()?;
        {
            let mut insert = tx.prepare("INSERT INTO my_entries VALUES(?1,?2,?3,?4,?5,?6,?7)")?;
            for e in entries {
                insert.execute(params![
                    e.id,
                    e.project,
                    e.session_id,
                    e.seq,
                    e.ts,
                    e.role,
                    e.text
                ])?;
                ids.insert(e.id);
            }
        }
        tx.commit()?;
        conn.execute_batch("PRAGMA query_only=ON")?;
        let modules: BTreeSet<String> = conn
            .prepare("SELECT lower(name) FROM pragma_module_list")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        conn.authorizer(Some(move |ctx: AuthContext<'_>| authorize(&modules, &ctx)))?;
        Ok(Self {
            conn,
            ids,
            budget: None,
        })
    }

    /// From now on all runs together share one [`DEADLINE`].
    pub fn share_deadline(mut self) -> Self {
        self.budget = Some(DEADLINE);
        self
    }

    /// Entry ids in result order, without duplicates.
    pub fn run(&mut self, sql: &str, bind: &Bindings<'_>) -> Result<Vec<i64>> {
        let start = Instant::now();
        let limit = self.budget.unwrap_or(DEADLINE);
        if limit.is_zero() {
            return Err(Error::Sql("no time left".into()));
        }
        let out = self.run_until(sql, bind, start, limit);
        if let Some(left) = &mut self.budget {
            *left = left.saturating_sub(start.elapsed());
        }
        out
    }

    fn run_until(
        &mut self,
        sql: &str,
        bind: &Bindings<'_>,
        start: Instant,
        limit: Duration,
    ) -> Result<Vec<i64>> {
        if sql.len() > MAX_SQL_BYTES || sql.contains('\0') {
            return Err(Error::Sql("too long or contains NUL".into()));
        }
        self.conn
            .progress_handler(PROGRESS_OPS, Some(move || start.elapsed() >= limit))?;
        let mut batch = Batch::new(&self.conn, sql);
        let mut stmt = batch
            .next()
            .map_err(rejected)?
            .ok_or_else(|| Error::Sql("no statement".into()))?;
        if batch.next().map_err(rejected)?.is_some() {
            return Err(Error::Sql("more than one statement".into()));
        }
        if !stmt.readonly() || stmt.is_explain() != 0 || stmt.column_count() == 0 {
            return Err(Error::Sql("not a read-only query".into()));
        }
        for i in 1..=stmt.parameter_count() {
            let name = stmt.parameter_name(i).map(str::to_owned);
            match name.as_deref() {
                Some(":query") => stmt.raw_bind_parameter(i, bind.query)?,
                Some(":project") => stmt.raw_bind_parameter(i, bind.project)?,
                Some(":since") => stmt.raw_bind_parameter(i, bind.since)?,
                Some(":until") => stmt.raw_bind_parameter(i, bind.until)?,
                _ => return Err(Error::Sql("unknown parameter".into())),
            }
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        let mut rows = stmt.raw_query();
        for _ in 0..MAX_ROWS {
            let Some(row) = rows.next().map_err(rejected)? else {
                break;
            };
            let id = row
                .get::<_, Option<i64>>(0)
                .map_err(|_| Error::Sql("column 1 must be an entry id".into()))?;
            if let Some(id) = id
                && self.ids.contains(&id)
                && seen.insert(id)
            {
                out.push(id);
            }
        }
        Ok(out)
    }
}
