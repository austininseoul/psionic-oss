//! Shared helper of the read-only SQL walls.

use rusqlite::Connection;
use rusqlite::hooks::AuthContext;
use rusqlite::limits::Limit;
use std::collections::HashSet;

/// Whole 8 MiB documents plus row overhead.
pub(crate) const MAX_VALUE_BYTES: i32 = 8 * 1024 * 1024 + 4096;
/// Ceiling for JSON scalar functions that allocate intermediate buffers.
pub(crate) const MAX_JSON_BYTES: i32 = 1024 * 1024;
/// Minimum value cap for costly functions divided across many calls.
const MIN_COSTLY_BYTES: i32 = 512;
/// Maximum total memory a single query's live bytecode registers and temp buffers may occupy.
const MEMORY_BUDGET: usize = 64 * 1024 * 1024;
const BUFFER_BYTES: usize = 2 * 1024 * 1024;
const MAX_BUFFERS: usize = 24;
const MAX_LIVE_VALUES: usize = 512;
const MAX_COSTLY_CALLS: i32 = 64;

/// Single native SQLite function calls do not invoke the progress handler, so
/// high-cost or memory-amplifying functions reduce `SQLITE_LIMIT_LENGTH`.
const COSTLY_FUNCS: &[(&str, i32)] = &[
    ("unhex", 8 * 1024),
    ("json_patch", 32 * 1024),
    ("instr", 64 * 1024),
    ("replace", 64 * 1024),
    ("trim", 64 * 1024),
    ("ltrim", 64 * 1024),
    ("rtrim", 64 * 1024),
    ("hex", 64 * 1024),
    ("zeroblob", 64 * 1024),
    ("randomblob", 64 * 1024),
    ("like", 512 * 1024),
    ("glob", 512 * 1024),
];

/// Explicit allowlist of read-only SQL functions.
/// Excludes `format`, `printf`, `json_group_array`, `json_group_object`,
/// `jsonb_group_array`, `jsonb_group_object`, `load_extension`, and any other
/// unbounded memory-amplifying or host-inspecting functions.
const ALLOWED_FUNCS: &str = " count sum total avg min max group_concat string_agg substr substring \
    lower upper length octet_length like glob instr replace trim ltrim rtrim concat concat_ws \
    hex unhex quote char unicode typeof coalesce ifnull nullif iif if abs round sign ceil ceiling \
    floor trunc mod pow power sqrt exp ln log log10 log2 random date time datetime julianday \
    unixepoch strftime timediff current_date current_time current_timestamp \
    json json_array json_array_length json_extract json_object json_quote json_type json_valid \
    json_set json_patch soundex -> ->> row_number rank dense_rank percent_rank cume_dist ntile \
    lag lead first_value last_value nth_value likely unlikely bm25 snippet highlight matchinfo match \
    zeroblob randomblob ";

/// Whether `table` is one of the JSON table functions, which read only their argument.
pub(crate) fn is_json_table(table: &str) -> bool {
    matches!(table, "json_each" | "json_tree")
}

/// Whether `function_name` is permitted by the read-only SQL authorizer.
pub(crate) fn is_function_allowed(function_name: &str) -> bool {
    let lower = function_name.to_ascii_lowercase();
    ALLOWED_FUNCS.split_whitespace().any(|f| f == lower)
}

/// Optional tighter `SQLITE_LIMIT_LENGTH` required when `function_name` appears in a statement.
pub(crate) fn costly_function_cap(function_name: &str) -> Option<i32> {
    let lower = function_name.to_ascii_lowercase();
    if let Some((_, cap)) = COSTLY_FUNCS.iter().find(|(f, _)| *f == lower) {
        return Some(*cap);
    }
    if lower.starts_with("json") || lower.starts_with("->") {
        return Some(MAX_JSON_BYTES);
    }
    None
}

/// Apply connection pragmas that must run BEFORE creating TEMP views (`temp_store` resets temp db).
pub(crate) fn apply_pre_wall_pragmas(conn: &Connection) -> rusqlite::Result<()> {
    conn.pragma_update(None, "temp_store", "FILE")?;
    conn.pragma_update(None, "trusted_schema", false)?;
    conn.pragma_update(None, "soft_heap_limit", 64 * 1024 * 1024)?;
    Ok(())
}

/// Apply strict read-only memory, complexity, and attachment limits before preparing caller SQL.
pub(crate) fn apply_readonly_limits(conn: &Connection) -> rusqlite::Result<()> {
    for (limit, value) in [
        (Limit::SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES),
        (Limit::SQLITE_LIMIT_SQL_LENGTH, 64 * 1024),
        (Limit::SQLITE_LIMIT_COLUMN, 64),
        (Limit::SQLITE_LIMIT_EXPR_DEPTH, 100),
        (Limit::SQLITE_LIMIT_COMPOUND_SELECT, 50),
        (Limit::SQLITE_LIMIT_FUNCTION_ARG, 32),
        (Limit::SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 96),
        (Limit::SQLITE_LIMIT_ATTACHED, 0),
    ] {
        conn.set_limit(limit, value)?;
    }
    Ok(())
}

/// Compute the largest per-value byte limit so that all live bytecode registers and
/// costly scalar calls in `sql` stay inside `MEMORY_BUDGET` and time bounds.
pub(crate) fn compute_value_limit(conn: &Connection, sql: &str, cap: i32) -> rusqlite::Result<i32> {
    let (mut values, mut buffers, mut calls) = (4usize, 0usize, 0i32);
    let mut stmt = conn.prepare(&format!("EXPLAIN {sql}"))?;
    let mut ops = stmt.query([])?;
    while let Some(op) = ops.next()? {
        let opcode = op.get_ref("opcode")?.as_str().unwrap_or_default();
        calls += i32::from(matches!(opcode, "Function" | "PureFunc"));
        match opcode {
            "Column" | "Concat" | "Function" | "PureFunc" | "MakeRecord" | "AggStep"
            | "AggInverse" | "AggValue" | "AggFinal" | "RowData" | "SorterData" => values += 1,
            "Copy" => values += 1 + usize::try_from(op.get::<_, i64>("p3")?).unwrap_or(0),
            "OpenEphemeral" | "OpenAutoindex" | "SorterOpen" => buffers += 1,
            _ => {}
        }
    }
    if values > MAX_LIVE_VALUES
        || buffers > MAX_BUFFERS
        || (cap < MAX_VALUE_BYTES && calls > MAX_COSTLY_CALLS)
    {
        let code = rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_TOOBIG);
        return Err(rusqlite::Error::SqliteFailure(code, None));
    }
    let avail = MEMORY_BUDGET.saturating_sub(buffers.saturating_mul(BUFFER_BYTES));
    let share = (avail / values.max(1)).max(1024);
    let effective_cap = if cap < MAX_VALUE_BYTES {
        (cap / calls.max(1)).max(MIN_COSTLY_BYTES)
    } else {
        cap
    };
    Ok(i32::try_from(share).unwrap_or(i32::MAX).min(effective_cap))
}

/// Reject SQL syntax that bypasses SQLite authorizer read checks (`USING`, `NATURAL`,
/// `EXPLAIN`, multiple statements, and quoted or unquoted `main.*` qualifiers when restricted).
/// Skips single-quoted string literals (except `'main'.` qualifier syntax) and SQL comments.
pub(crate) fn reject_wall_bypass_syntax(sql: &str, restricted: bool) -> Result<(), &'static str> {
    let bytes = sql.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut prev_ident_is_main = false;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        if b == b'\'' {
            let start = i + 1;
            i += 1;
            while i < len {
                if bytes[i] == b'\'' {
                    if i + 1 < len && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            let inner = &sql[start..i.min(len)];
            if i < len {
                i += 1;
            }
            // Track `'main'` so `'main'.docs` qualifier is refused too, while `'main'` alone is fine.
            prev_ident_is_main = inner.eq_ignore_ascii_case("main");
            continue;
        }
        if b == b'"' || b == b'`' || b == b'[' {
            let end_ch = if b == b'[' { b']' } else { b };
            let start = i + 1;
            i += 1;
            while i < len {
                if bytes[i] == end_ch {
                    if end_ch != b']' && i + 1 < len && bytes[i + 1] == end_ch {
                        i += 2;
                        continue;
                    }
                    break;
                }
                i += 1;
            }
            let ident = &sql[start..i.min(len)];
            if i < len {
                i += 1;
            }
            prev_ident_is_main = ident.eq_ignore_ascii_case("main");
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &sql[start..i];
            if word.eq_ignore_ascii_case("USING") {
                return Err("USING joins are prohibited in read-only sandbox; use explicit ON");
            }
            if word.eq_ignore_ascii_case("NATURAL") {
                return Err("NATURAL joins are prohibited in read-only sandbox; use explicit ON");
            }
            if word.eq_ignore_ascii_case("EXPLAIN") {
                return Err("EXPLAIN is not permitted in read-only sandbox");
            }
            prev_ident_is_main = word.eq_ignore_ascii_case("main");
            continue;
        }
        if b == b'.' {
            if restricted && prev_ident_is_main {
                return Err("access to main.* is prohibited inside a restricted SQL wall");
            }
            prev_ident_is_main = false;
            i += 1;
            continue;
        }
        if b == b';' {
            return Err("multiple SQL statements are not permitted");
        }
        prev_ident_is_main = false;
        i += 1;
    }
    Ok(())
}

/// Every table, view and virtual-table module a query on this connection could name.
pub(crate) struct SchemaNames(HashSet<String>);

impl SchemaNames {
    /// Load the names; call after creating temp objects and before installing the authorizer.
    pub(crate) fn load(conn: &Connection) -> rusqlite::Result<Self> {
        let mut stmt = conn.prepare(
            "SELECT lower(name) FROM main.sqlite_master
             UNION SELECT lower(name) FROM temp.sqlite_master
             UNION SELECT lower(name) FROM pragma_module_list",
        )?;
        let names = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Self(names))
    }

    /// Whether a read that touches no column refers to a name defined by the query itself.
    pub(crate) fn is_query_local(&self, ctx: &AuthContext<'_>, table: &str, column: &str) -> bool {
        let table = table.to_lowercase();
        column.is_empty()
            && ctx.database_name.is_none()
            && !table.starts_with("sqlite_")
            && !table.starts_with("pragma_")
            && !self.0.contains(&table)
    }
}
