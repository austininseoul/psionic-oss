use std::collections::{BTreeMap, HashMap, HashSet};

use rusqlite::{OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

use crate::embed::{Embedder, dot};
use crate::sql_guard::{Bindings, MAX_ROWS, Sandbox};
use crate::store::Store;
use crate::types::{Entry, Error, Result, Scope};
use crate::voice;

const DAY: i64 = 86_400;
const HALF_LIFE_DAYS: f64 = 90.0;
/// One-sided 90% normal quantile for the Wilson lower bound.
const CONFIDENCE_Z: f64 = 1.28;
const PROMOTE_BOUND: f64 = 0.45;
const DEMOTE_BOUND: f64 = 0.30;
const PROMOTE_SESSIONS: i64 = 2;
const FAILURE_DECAY: f64 = 0.7;
const DEMOTE_STREAK: usize = 2;
const RETIRE_STREAK: usize = 3;
const MAX_PHRASINGS: usize = 16;
const MAX_PHRASING_CHARS: usize = 240;
const WORDS_PER_ENTRY: usize = 6;
const MAX_PATTERN_WORDS: usize = 12;
/// Longer tokens are keys or blobs, not vocabulary.
const MAX_WORD_CHARS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Candidate,
    Promoted,
    Retired,
}

impl State {
    fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Promoted => "promoted",
            Self::Retired => "retired",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        match s {
            "candidate" => Ok(Self::Candidate),
            "promoted" => Ok(Self::Promoted),
            "retired" => Ok(Self::Retired),
            _ => Err(Error::Invalid("unknown strategy state")),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Temporal {
    pub since_days: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct Draft {
    pub name: String,
    pub when: String,
    pub sql: String,
    pub phrasings: Vec<String>,
    pub temporal: Temporal,
}

#[derive(Debug, Clone, Serialize)]
pub struct Strategy {
    #[serde(skip)]
    pub id: i64,
    pub name: String,
    /// Normalised query it answers; `None` for an opening-cue strategy, which serves every topic.
    #[serde(skip)]
    pub topic: Option<String>,
    #[serde(rename = "when")]
    pub when_text: String,
    pub sql: String,
    pub phrasings: Vec<String>,
    pub temporal: Temporal,
    pub state: State,
    pub score: f64,
    pub wins: i64,
    pub losses: i64,
    pub created_ts: i64,
    pub updated_ts: i64,
}

/// A strategy that applies to a query, with its similarity and its evidence score aged to the query time.
#[derive(Debug, Clone)]
pub struct Matched {
    pub strategy: Strategy,
    pub similarity: f32,
    pub score: f64,
}

/// A phrasing the sub-model wrote for a query, with the entries it ranked first.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phrased {
    pub text: String,
    pub hits: Vec<i64>,
}

struct Vote {
    session: String,
    success: bool,
    ts: i64,
}

/// Result of replaying votes up to some time.
struct Standing {
    state: State,
    score: f64,
    wins: i64,
    losses: i64,
}

const COLUMNS: &str =
    "id, name, topic, when_text, sql, temporal, state, score, wins, losses, created_ts, updated_ts";

/// Phrasings are left empty; see [`phrasings`].
fn read(row: &Row<'_>) -> Result<Strategy> {
    Ok(Strategy {
        id: row.get(0)?,
        name: row.get(1)?,
        topic: row.get(2)?,
        when_text: row.get(3)?,
        sql: row.get(4)?,
        phrasings: Vec::new(),
        temporal: serde_json::from_str(&row.get::<_, String>(5)?)?,
        state: State::parse(&row.get::<_, String>(6)?)?,
        score: row.get(7)?,
        wins: row.get(8)?,
        losses: row.get(9)?,
        created_ts: row.get(10)?,
        updated_ts: row.get(11)?,
    })
}

/// Queries that differ only in case or spacing are one topic.
pub(crate) fn topic_key(query: &str) -> String {
    let words: Vec<&str> = query.split_whitespace().collect();
    words.join(" ").to_lowercase()
}

/// The SQL without comments, spacing, letter case outside quotes and trailing `;`.
fn canonical_sql(sql: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut rest = sql;
    while let Some(c) = rest.chars().next() {
        let quoted = |close: char| rest[1..].find(close).map_or(rest.len(), |i| i + 2);
        let word =
            |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | ':') || !c.is_ascii();
        let (len, keep) = match c {
            _ if c.is_ascii_whitespace() => (1, false),
            _ if rest.starts_with("--") => (rest.find('\n').unwrap_or(rest.len()), false),
            _ if rest.starts_with("/*") => {
                (rest[2..].find("*/").map_or(rest.len(), |i| i + 4), false)
            }
            '\'' | '"' | '`' => (quoted(c), true),
            '[' => (quoted(']'), true),
            _ if word(c) => (rest.find(|c| !word(c)).unwrap_or(rest.len()), true),
            _ => (1, true),
        };
        let (token, tail) = rest.split_at(len);
        if keep {
            let literal = matches!(c, '\'' | '"' | '`' | '[');
            tokens.push(if literal {
                token.to_owned()
            } else {
                token.to_ascii_lowercase()
            });
        }
        rest = tail;
    }
    while tokens.last().is_some_and(|t| t == ";") {
        tokens.pop();
    }
    tokens.join(" ")
}

fn decay(from: i64, to: i64) -> f64 {
    let age = to.saturating_sub(from).max(0) as f64 / DAY as f64;
    0.5f64.powf(age / HALF_LIFE_DAYS)
}

/// Wilson lower bound over age-weighted votes, cut further by the current run of failures.
fn bound(wins: f64, total: f64, streak: usize) -> f64 {
    if total <= 0.0 {
        return 0.0;
    }
    let (p, z2) = ((wins / total).clamp(0.0, 1.0), CONFIDENCE_Z * CONFIDENCE_Z);
    let centre = p + z2 / (2.0 * total);
    let margin = CONFIDENCE_Z * (p * (1.0 - p) / total + z2 / (4.0 * total * total)).sqrt();
    let bound = ((centre - margin) / (1.0 + z2 / total)).max(0.0);
    bound * FAILURE_DECAY.powi(streak.min(1_000) as i32)
}

/// Replays `votes`, ordered by `(ts, arrival)`; every step weighs them at that vote's time, the final score at `now`.
/// A session's later vote replaces its earlier one from that moment on. The weights decay as running sums, so the
/// replay is linear in the votes.
fn replay(votes: &[Vote], now: i64) -> Standing {
    let mut latest: HashMap<&str, usize> = HashMap::new();
    let mut standing: BTreeMap<usize, bool> = BTreeMap::new();
    let streak =
        |standing: &BTreeMap<usize, bool>| standing.values().rev().take_while(|won| !**won).count();
    let (mut wins, mut total, mut winners, mut at) = (0.0f64, 0.0f64, 0i64, i64::MIN);
    let mut state = State::Candidate;
    for (i, v) in votes.iter().enumerate() {
        let fade = decay(at, v.ts);
        (wins, total, at) = (wins * fade, total * fade, v.ts);
        if let Some(old) = latest.insert(&v.session, i) {
            standing.remove(&old);
            let weight = decay(votes[old].ts, v.ts);
            total = (total - weight).max(0.0);
            if votes[old].success {
                wins = (wins - weight).max(0.0);
                winners -= 1;
            }
        }
        standing.insert(i, v.success);
        total += 1.0;
        if v.success {
            wins += 1.0;
            winners += 1;
        }
        if state == State::Retired {
            continue;
        }
        let streak = streak(&standing);
        let score = bound(wins, total, streak);
        state = match state {
            State::Promoted if streak >= DEMOTE_STREAK || score < DEMOTE_BOUND => State::Candidate,
            State::Candidate if streak >= RETIRE_STREAK => State::Retired,
            State::Candidate
                if streak == 0 && winners >= PROMOTE_SESSIONS && score >= PROMOTE_BOUND =>
            {
                State::Promoted
            }
            unchanged => unchanged,
        };
    }
    let fade = decay(at, now);
    Standing {
        state,
        score: bound(wins * fade, total * fade, streak(&standing)),
        wins: winners,
        losses: standing.len() as i64 - winners,
    }
}

fn votes(store: &Store, id: i64, until: i64) -> Result<Vec<Vote>> {
    let mut stmt = store.conn.prepare_cached(
        "SELECT session_id, success, ts FROM strategy_outcomes WHERE strategy_id=?1 AND ts<=?2
         ORDER BY ts, arrival",
    )?;
    let rows = stmt.query_map(params![id, until], |r| {
        Ok(Vote {
            session: r.get(0)?,
            success: r.get(1)?,
            ts: r.get(2)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// The newest phrasings learned at or before `until`, oldest first.
fn phrasings(store: &Store, id: i64, until: i64) -> Result<Vec<String>> {
    let mut stmt = store.conn.prepare_cached(
        "SELECT text FROM strategy_phrasings WHERE strategy_id=?1 AND ts<=?2 ORDER BY ts DESC, id DESC LIMIT ?3",
    )?;
    let rows = stmt.query_map(params![id, until, MAX_PHRASINGS as i64], |r| r.get(0))?;
    let mut out = rows.collect::<rusqlite::Result<Vec<String>>>()?;
    out.reverse();
    Ok(out)
}

pub fn get(store: &Store, scope: &Scope, name: &str) -> Result<Strategy> {
    let mut stmt = store.conn.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM retrieval_strategies WHERE user_id=?1 AND profile=?2 AND name=?3"
    ))?;
    let mut rows = stmt.query(params![scope.user, scope.profile, name])?;
    let mut s = rows.next()?.map_or(Err(Error::UnknownStrategy), read)?;
    s.phrasings = phrasings(store, s.id, i64::MAX)?;
    Ok(s)
}

/// Every strategy of the scope, without phrasings.
fn all(store: &Store, scope: &Scope) -> Result<Vec<Strategy>> {
    let mut stmt = store.conn.prepare_cached(&format!(
        "SELECT {COLUMNS} FROM retrieval_strategies WHERE user_id=?1 AND profile=?2 ORDER BY id"
    ))?;
    let mut rows = stmt.query(params![scope.user, scope.profile])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        out.push(read(row)?);
    }
    Ok(out)
}

pub fn list(store: &Store, scope: &Scope) -> Result<Vec<Strategy>> {
    let mut out = all(store, scope)?;
    for s in &mut out {
        s.phrasings = phrasings(store, s.id, i64::MAX)?;
    }
    Ok(out)
}

fn bindings<'a>(temporal: &Temporal, query: &'a str, project: &'a str, ts: i64) -> Bindings<'a> {
    let since = temporal
        .since_days
        .map_or(i64::MIN, |d| ts.saturating_sub(d.saturating_mul(DAY)));
    Bindings {
        query,
        project,
        since,
        until: ts,
    }
}

pub fn execute(
    sandbox: &mut Sandbox,
    s: &Strategy,
    query: &str,
    project: &str,
    ts: i64,
) -> Result<Vec<i64>> {
    if s.state == State::Retired {
        return Err(Error::Retired);
    }
    sandbox.run(&s.sql, &bindings(&s.temporal, query, project, ts))
}

/// Runs the SQL, stores the strategy and counts `session` as a win. Other SQL or another time filter under an old
/// name starts from zero.
pub fn save(
    store: &mut Store,
    scope: &Scope,
    draft: &Draft,
    session: &str,
    ts: i64,
) -> Result<State> {
    if draft.name.is_empty() || session.is_empty() {
        return Err(Error::Invalid(
            "strategy needs a name and a verifying session",
        ));
    }
    if draft.temporal.since_days.is_some_and(|d| d < 0) {
        return Err(Error::Invalid("since_days must not be negative"));
    }
    let entries = store.entries(scope, ts)?;
    Sandbox::new(&entries)?.run(&draft.sql, &bindings(&draft.temporal, &draft.when, "", ts))?;

    let tx = store.conn.unchecked_transaction()?;
    let state = put(
        store,
        scope,
        draft,
        Some(&topic_key(&draft.when)),
        session,
        ts,
    )?;
    tx.commit()?;
    Ok(state)
}

/// Stores a draft whose SQL has run, inside the caller's transaction.
fn put(
    store: &Store,
    scope: &Scope,
    draft: &Draft,
    topic: Option<&str>,
    session: &str,
    ts: i64,
) -> Result<State> {
    let mut previous = match get(store, scope, &draft.name) {
        Ok(s) => Some(s),
        Err(Error::UnknownStrategy) => None,
        Err(e) => return Err(e),
    };
    if let Some(p) = &previous {
        let same_sql = canonical_sql(&p.sql) == canonical_sql(&draft.sql);
        if same_sql && p.state == State::Retired {
            return Err(Error::Retired);
        }
        if !same_sql || p.temporal != draft.temporal {
            for table in ["strategy_outcomes", "strategy_phrasings"] {
                store
                    .conn
                    .execute(&format!("DELETE FROM {table} WHERE strategy_id=?1"), [p.id])?;
            }
            store
                .conn
                .execute("DELETE FROM retrieval_strategies WHERE id=?1", [p.id])?;
            previous = None;
        }
    }
    let id = if let Some(p) = previous {
        store.conn.execute(
            "UPDATE retrieval_strategies SET when_text=?2, topic=?3 WHERE id=?1",
            params![p.id, draft.when, topic],
        )?;
        p.id
    } else {
        store.conn.execute(
            "INSERT INTO retrieval_strategies(user_id, profile, name, topic, when_text, sql, temporal, state, score,
               wins, losses, created_ts, updated_ts) VALUES(?1,?2,?3,?4,?5,?6,?7,'candidate',0,0,0,?8,?8)",
            params![
                scope.user,
                scope.profile,
                draft.name,
                topic,
                draft.when,
                draft.sql,
                serde_json::to_string(&draft.temporal)?,
                ts
            ],
        )?;
        store.conn.last_insert_rowid()
    };
    let (state, counted) = vote(store, id, session, true, ts)?;
    if counted {
        store.conn.execute(
            "UPDATE retrieval_strategies SET created_ts=min(created_ts, ?2) WHERE id=?1",
            params![id, ts],
        )?;
    }
    add_phrasings(store, id, draft.phrasings.iter().map(String::as_str), ts)?;
    Ok(state)
}

/// Nothing is dropped here: a query in the past must still see what it saw then. [`phrasings`] bounds the reads.
fn add_phrasings<'a>(
    store: &Store,
    id: i64,
    texts: impl IntoIterator<Item = &'a str>,
    ts: i64,
) -> Result<()> {
    let mut stmt = store.conn.prepare_cached(
        "INSERT INTO strategy_phrasings(strategy_id, text, ts) VALUES(?1,?2,?3)
         ON CONFLICT(strategy_id, text) DO UPDATE SET ts=min(ts, excluded.ts)",
    )?;
    for text in texts {
        let text: String = text.chars().take(MAX_PHRASING_CHARS).collect();
        if !text.trim().is_empty() {
            stmt.execute(params![id, text, ts])?;
        }
    }
    Ok(())
}

pub fn record_outcome(
    store: &mut Store,
    scope: &Scope,
    name: &str,
    session: &str,
    success: bool,
    ts: i64,
) -> Result<State> {
    if session.is_empty() {
        return Err(Error::Invalid("outcome needs a session"));
    }
    let tx = store.conn.unchecked_transaction()?;
    let id = store
        .strategy_id(scope, name)?
        .ok_or(Error::UnknownStrategy)?;
    let (state, _) = vote(store, id, session, success, ts)?;
    tx.commit()?;
    Ok(state)
}

/// Records a vote and refreshes the stored standing; tells whether anything changed. Repeating a session's vote
/// changes nothing. A changed vote replaces that session's votes from `ts` on and leaves its earlier ones to the past.
fn vote(store: &Store, id: i64, session: &str, success: bool, ts: i64) -> Result<(State, bool)> {
    let last: Option<bool> = store
        .conn
        .prepare_cached(
            "SELECT success FROM strategy_outcomes WHERE strategy_id=?1 AND session_id=?2 ORDER BY arrival DESC LIMIT 1",
        )?
        .query_row(params![id, session], |r| r.get(0))
        .optional()?;
    if last == Some(success) {
        let state: String = store
            .conn
            .prepare_cached("SELECT state FROM retrieval_strategies WHERE id=?1")?
            .query_row([id], |r| r.get(0))?;
        return Ok((State::parse(&state)?, false));
    }
    store.conn.execute(
        "DELETE FROM strategy_outcomes WHERE strategy_id=?1 AND session_id=?2 AND ts>=?3",
        params![id, session, ts],
    )?;
    store.conn.execute(
        "INSERT INTO strategy_outcomes(strategy_id, session_id, success, ts) VALUES(?1,?2,?3,?4)",
        params![id, session, success, ts],
    )?;
    let votes = votes(store, id, i64::MAX)?;
    let newest = votes.last().map_or(ts, |v| v.ts);
    let now = replay(&votes, newest);
    store.conn.execute(
        "UPDATE retrieval_strategies SET state=?2, score=?3, wins=?4, losses=?5, updated_ts=?6 WHERE id=?1",
        params![id, now.state.as_str(), now.score, now.wins, now.losses, newest],
    )?;
    Ok((now.state, true))
}

/// Live strategies known at `ts` with their standing at `ts`, best first. Applies across projects: nothing here
/// filters on project. Only retirement reaches back in time.
pub fn matching(
    store: &Store,
    scope: &Scope,
    embedder: &dyn Embedder,
    query: &[i8],
    ts: i64,
) -> Result<Vec<Matched>> {
    let mut out = Vec::new();
    for mut strategy in all(store, scope)? {
        if strategy.state == State::Retired || strategy.created_ts > ts {
            continue;
        }
        let votes = votes(store, strategy.id, ts)?;
        let then = replay(&votes, ts);
        strategy.phrasings = phrasings(store, strategy.id, ts)?;
        strategy.updated_ts = votes.last().map_or(strategy.created_ts, |v| v.ts);
        (strategy.state, strategy.wins, strategy.losses) = (then.state, then.wins, then.losses);
        strategy.score = then.score;
        out.push(Matched {
            similarity: dot(query, &embedder.embed_i8(&strategy.when_text)).max(0.0),
            strategy,
            score: then.score,
        });
    }
    out.sort_by(|a, b| {
        let key = |m: &Matched| f64::from(m.similarity) * m.score;
        key(b)
            .total_cmp(&key(a))
            .then(a.strategy.id.cmp(&b.strategy.id))
    });
    Ok(out)
}

/// Up to `limit` distinct words that carry a topic, in text order.
fn topic_words(text: &str, limit: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in voice::words(text) {
        let fits = (2..=MAX_WORD_CHARS).contains(&w.chars().count());
        if fits && !voice::is_stop(&w) && !voice::is_cue(&w) && !out.contains(&w) {
            out.push(w);
            if out.len() == limit {
                break;
            }
        }
    }
    out
}

/// SQLite folds case for ASCII only, so other words are spelled out in lower, title and upper case.
fn contains_word(word: &str) -> String {
    let mut spellings = vec![word.to_owned()];
    if !word.is_ascii() {
        let mut chars = word.chars();
        let title: String = chars
            .next()
            .into_iter()
            .flat_map(char::to_uppercase)
            .chain(chars)
            .collect();
        spellings.extend([title, word.to_uppercase()]);
        spellings.dedup();
    }
    let tests: Vec<String> = spellings
        .iter()
        .map(|s| format!("text LIKE '%{s}%'"))
        .collect();
    format!("({})", tests.join(" OR "))
}

/// User turns sharing the most `words` first. `pinned` entries always lead: the pattern alone cannot reach them.
fn topic_sql(words: &[String], pinned: &[i64]) -> String {
    let mut tests: Vec<String> = words.iter().map(|w| contains_word(w)).collect();
    let mut order = Vec::new();
    if !tests.is_empty() {
        order.push(format!("{} DESC", tests.join(" + ")));
    }
    if !pinned.is_empty() {
        let ids: Vec<String> = pinned.iter().map(i64::to_string).collect();
        let test = format!("id IN ({})", ids.join(","));
        order.insert(0, format!("{test} DESC"));
        tests.push(test);
    }
    order.push("ts DESC, id".into());
    format!(
        "SELECT id FROM my_entries WHERE role='user' AND ts>=:since AND ts<=:until AND ({}) ORDER BY {}",
        tests.join(" OR "),
        order.join(", ")
    )
}

fn cue_sql(cue: &str) -> String {
    let apostrophe = if cue == "dont" {
        " OR text LIKE 'don''t%'"
    } else {
        ""
    };
    format!(
        "SELECT id FROM my_entries WHERE role='user' AND ts>=:since AND ts<=:until AND (text LIKE '{cue}%'{apostrophe})
         ORDER BY ts DESC, id"
    )
}

fn fresh_name(store: &Store, scope: &Scope, base: &str) -> Result<String> {
    let mut name = base.to_owned();
    let mut n = 1;
    while store.strategy_id(scope, &name)?.is_some() {
        n += 1;
        name = format!("{base}~{n}");
    }
    Ok(name)
}

/// Ids the SQL returns; none when it fails.
fn found(sandbox: &mut Sandbox, sql: &str, bind: &Bindings<'_>) -> Result<HashSet<i64>> {
    match sandbox.run(sql, bind) {
        Ok(ids) => Ok(ids.into_iter().collect()),
        Err(Error::Sql(_)) => Ok(HashSet::new()),
        Err(e) => Err(e),
    }
}

/// Phrasings that ranked some of `evidence`, then the evidence itself.
fn proven<'a>(tried: &'a [Phrased], evidence: &[&'a Entry]) -> Vec<&'a str> {
    let ids: HashSet<i64> = evidence.iter().map(|e| e.id).collect();
    tried
        .iter()
        .filter(|p| p.hits.iter().any(|id| ids.contains(id)))
        .map(|p| p.text.as_str())
        .chain(evidence.iter().map(|e| e.text.as_str()))
        .collect()
}

/// Turns one verified session into strategies. Known strategies of the topic that find the evidence get the win;
/// evidence none of them finds makes a new one. Each opening cue the user corrects with has a strategy of its own,
/// shared by all topics, so it is the one that gathers wins from several sessions.
/// `tried` are phrasings of earlier searches for this query; those that found the evidence are kept.
pub fn learn(
    store: &mut Store,
    scope: &Scope,
    session: &str,
    query: &str,
    ts: i64,
    gold: &[i64],
    tried: &[Phrased],
) -> Result<usize> {
    if session.is_empty() {
        return Err(Error::Invalid("learning needs a verifying session"));
    }
    let entries = store.entries(scope, ts)?;
    let gold: HashSet<i64> = gold.iter().copied().collect();
    let evidence: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.role == "user" && gold.contains(&e.id))
        .collect();
    if evidence.is_empty() {
        return Ok(0);
    }
    let topic = topic_key(query);
    let known = all(store, scope)?;
    let mut sandbox = Sandbox::new(&entries)?;
    let tx = store.conn.unchecked_transaction()?;
    let mut saved = 0;

    let mut open = evidence.clone();
    for s in known.iter().filter(|s| {
        s.topic.as_ref() == Some(&topic) && s.state != State::Retired && s.created_ts <= ts
    }) {
        let hits = found(&mut sandbox, &s.sql, &bindings(&s.temporal, query, "", ts))?;
        let confirmed: Vec<&Entry> = evidence
            .iter()
            .copied()
            .filter(|e| hits.contains(&e.id))
            .collect();
        if !confirmed.is_empty() {
            vote(store, s.id, session, true, ts)?;
            add_phrasings(store, s.id, proven(tried, &confirmed), ts)?;
            open.retain(|e| !hits.contains(&e.id));
            saved += 1;
        }
    }

    let bind = bindings(&Temporal::default(), query, "", ts);
    let draft = |name: String, sql: String, evidence: &[&Entry]| Draft {
        name,
        when: query.to_owned(),
        sql,
        phrasings: proven(tried, evidence)
            .into_iter()
            .map(str::to_owned)
            .collect(),
        temporal: Temporal::default(),
    };
    for part in open.chunks(MAX_ROWS) {
        let mut words: Vec<String> = Vec::new();
        for w in part
            .iter()
            .flat_map(|e| topic_words(&e.text, WORDS_PER_ENTRY))
        {
            if words.len() < MAX_PATTERN_WORDS && !words.contains(&w) {
                words.push(w);
            }
        }
        let missed = |hits: &HashSet<i64>| -> Vec<i64> {
            part.iter()
                .map(|e| e.id)
                .filter(|id| !hits.contains(id))
                .collect()
        };
        let mut sql = topic_sql(&words, &missed(&HashSet::new()));
        if !words.is_empty() {
            let pattern = topic_sql(&words, &[]);
            let pinned = missed(&found(&mut sandbox, &pattern, &bind)?);
            sql = topic_sql(&words, &pinned);
            if !pinned.is_empty() && !missed(&found(&mut sandbox, &sql, &bind)?).is_empty() {
                sql = topic_sql(&[], &missed(&HashSet::new()));
            }
        }
        // Learning must not bring a retired pattern back under another name.
        let retired = known
            .iter()
            .any(|s| s.state == State::Retired && s.topic.as_ref() == Some(&topic) && s.sql == sql);
        if retired {
            continue;
        }
        let slug = topic_words(query, WORDS_PER_ENTRY).join("-");
        let name = fresh_name(store, scope, &format!("topic:{slug}"))?;
        put(
            store,
            scope,
            &draft(name, sql, part),
            Some(&topic),
            session,
            ts,
        )?;
        saved += 1;
    }

    let mut cues: BTreeMap<String, Vec<&Entry>> = BTreeMap::new();
    for e in &evidence {
        if let Some(cue) = voice::opening_cue(&e.text) {
            cues.entry(cue).or_default().push(e);
        }
    }
    for (cue, turns) in cues {
        let sql = cue_sql(&cue);
        let hits = found(&mut sandbox, &sql, &bind)?;
        if !turns.iter().any(|e| hits.contains(&e.id)) {
            continue;
        }
        match known.iter().find(|s| s.topic.is_none() && s.sql == sql) {
            Some(s) if s.state == State::Retired => continue,
            Some(s) if s.created_ts <= ts => {
                vote(store, s.id, session, true, ts)?;
                add_phrasings(store, s.id, proven(&[], &turns), ts)?;
            }
            Some(s) => {
                put(
                    store,
                    scope,
                    &draft(s.name.clone(), sql, &turns),
                    None,
                    session,
                    ts,
                )?;
            }
            None => {
                let name = fresh_name(store, scope, &format!("cue:{cue}"))?;
                put(store, scope, &draft(name, sql, &turns), None, session, ts)?;
            }
        }
        saved += 1;
    }
    tx.commit()?;
    Ok(saved)
}
