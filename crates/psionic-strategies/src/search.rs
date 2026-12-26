use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::embed::{Embedder, dot, quantise};
use crate::sql_guard::Sandbox;
use crate::store::{Row8, Store};
use crate::strategies::{self, Phrased, State, Strategy};
use crate::submodel::{Budget, MAX_ANSWER_TOKENS, MAX_PROMPT_CHARS, SubModel, answer_list};
use crate::tuning::*;
use crate::types::{Error, Result, Scope};
use crate::voice::{self, Candidate, Hint, PhrasingModel, Place, VoiceProfile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Fts,
    Vector,
    Hybrid,
    Full,
    Rlm,
}

impl std::str::FromStr for SearchMode {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fts" => Ok(Self::Fts),
            "vector" => Ok(Self::Vector),
            "hybrid" => Ok(Self::Hybrid),
            "full" => Ok(Self::Full),
            "rlm" => Ok(Self::Rlm),
            _ => Err(Error::Invalid(
                "mode must be fts, vector, hybrid, full or rlm",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub query: &'a str,
    pub project: &'a str,
    pub ts: i64,
    pub k: usize,
}

/// Software vocabulary by subject. A query naming one member also looks for its siblings.
const CONCEPTS: &[&[&str]] = &[
    &[
        "pr",
        "merge",
        "finish",
        "wrap",
        "ship",
        "land",
        "description",
        "summary",
        "changelog",
        "title",
        "bullets",
        "squash",
        "draft",
        "reviewer",
        "ping",
        "ticket",
        "recap",
    ],
    &[
        "commit", "commits", "message", "squash", "amend", "rebase", "branch", "push", "subject",
    ],
    &[
        "test",
        "tests",
        "testing",
        "coverage",
        "mock",
        "mocks",
        "fixture",
        "snapshot",
        "integration",
        "unit",
        "suite",
    ],
    &[
        "dependency",
        "dependencies",
        "library",
        "package",
        "stdlib",
        "version",
        "bump",
        "pin",
        "install",
        "vendor",
    ],
    &[
        "error", "errors", "retry", "catch", "fallback", "failure", "raise", "panic", "handling",
        "timeout",
    ],
    &[
        "log",
        "logs",
        "logging",
        "print",
        "debug",
        "metric",
        "metrics",
        "trace",
        "structured",
    ],
    &[
        "config", "env", "flag", "setting", "settings", "yaml", "toml", "default", "constant",
    ],
    &[
        "database",
        "db",
        "migration",
        "schema",
        "sql",
        "orm",
        "table",
        "column",
        "index",
    ],
    &[
        "naming",
        "name",
        "names",
        "style",
        "format",
        "lint",
        "refactor",
        "helper",
        "abstraction",
        "inline",
        "types",
    ],
    &[
        "comment",
        "comments",
        "docs",
        "docstring",
        "readme",
        "documentation",
        "explain",
    ],
    &[
        "deploy", "release", "rollout", "staging", "canary", "tag", "prod", "rollback",
    ],
    &[
        "api", "endpoint", "route", "handler", "request", "response", "payload", "json",
    ],
    &[
        "report", "update", "status", "slack", "message", "notify", "channel", "team",
    ],
];

fn expand(query: &str) -> Vec<String> {
    let asked = voice::words(query);
    let mut out: Vec<String> = Vec::new();
    for group in CONCEPTS {
        if asked.iter().any(|w| group.contains(&w.as_str())) {
            for w in *group {
                if !asked.iter().any(|a| a == w) && !out.iter().any(|o| o == w) {
                    out.push((*w).to_owned());
                }
            }
        }
    }
    out
}

/// Row lookup and length statistics shared by every BM25 query of one search.
struct Corpus {
    place: HashMap<i64, usize>,
    lens: Vec<f64>,
    mean: f64,
    /// Term hits already read; the phrasings of one search share many words.
    hits: RefCell<HashMap<String, Vec<(i64, u32)>>>,
}

impl Corpus {
    fn new(rows: &[Row8]) -> Self {
        let lens: Vec<f64> = rows
            .iter()
            .map(|r| voice::words(&r.entry.text).len() as f64)
            .collect();
        Self {
            place: rows
                .iter()
                .enumerate()
                .map(|(i, r)| (r.entry.id, i))
                .collect(),
            mean: (lens.iter().sum::<f64>() / rows.len().max(1) as f64).max(1.0),
            lens,
            hits: RefCell::default(),
        }
    }
}

/// BM25 whose statistics come only from `rows`.
fn bm25(
    store: &Store,
    scope: &Scope,
    ts: i64,
    rows: &[Row8],
    corpus: &Corpus,
    terms: &[String],
) -> Result<Vec<f64>> {
    let mut scores = vec![0.0; rows.len()];
    if rows.is_empty() {
        return Ok(scores);
    }
    let Corpus {
        place,
        lens,
        mean,
        hits: cache,
    } = corpus;
    let n = rows.len() as f64;
    let distinct: BTreeSet<&String> = terms.iter().collect();
    let mut cache = cache.borrow_mut();
    for term in distinct {
        if !cache.contains_key(term) {
            cache.insert(term.clone(), store.term_hits(scope, ts, term)?);
        }
        let hits = &cache[term];
        let df = hits.len() as f64;
        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
        for &(id, tf) in hits {
            if let Some(&i) = place.get(&id) {
                let tf = f64::from(tf);
                scores[i] += idf * tf * (BM25_K1 + 1.0)
                    / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * lens[i] / *mean));
            }
        }
    }
    Ok(scores)
}

/// Indices with a positive score, best first, ties by id.
fn ranked(rows: &[Row8], scores: &[f64]) -> Vec<usize> {
    best(rows, scores, rows.len())
}

/// The first `n` of [`ranked`], without sorting the rest.
fn best(rows: &[Row8], scores: &[f64], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rows.len()).filter(|&i| scores[i] > 0.0).collect();
    let by_score = |a: &usize, b: &usize| {
        scores[*b]
            .total_cmp(&scores[*a])
            .then(rows[*a].entry.id.cmp(&rows[*b].entry.id))
    };
    if n < order.len() {
        order.select_nth_unstable_by(n, by_score);
        order.truncate(n);
    }
    order.sort_unstable_by(by_score);
    order
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let top = v.iter().copied().fold(0.0, f64::max);
    if top > 0.0 {
        v.iter_mut().for_each(|x| *x = (*x / top).max(0.0));
    }
    v
}

fn cosines(rows: &[Row8], q: &[i8]) -> Vec<f64> {
    rows.iter().map(|r| f64::from(dot(&r.vec, q))).collect()
}

/// Neighbouring turns of the same session, by index.
struct Session {
    prev: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
}

fn neighbours(rows: &[Row8]) -> Session {
    let mut groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        groups
            .entry((&r.entry.project, &r.entry.session_id))
            .or_default()
            .push(i);
    }
    let mut s = Session {
        prev: vec![None; rows.len()],
        next: vec![None; rows.len()],
    };
    for mut members in groups.into_values() {
        members.sort_by_key(|&i| (rows[i].entry.seq, rows[i].entry.id));
        for pair in members.windows(2) {
            s.next[pair[0]] = Some(pair[1]);
            s.prev[pair[1]] = Some(pair[0]);
        }
    }
    s
}

/// A short correction rarely names its subject; the agent turns around it do.
fn context_vector(rows: &[Row8], near: &Session, i: usize) -> Vec<i8> {
    let mut sum: Vec<f32> = rows[i].vec.iter().map(|x| f32::from(*x)).collect();
    for (other, weight) in [(near.prev[i], PREV_WEIGHT), (near.next[i], NEXT_WEIGHT)] {
        if let Some(j) = other.filter(|&j| rows[j].entry.role == "assistant") {
            sum.iter_mut()
                .zip(&rows[j].vec)
                .for_each(|(s, x)| *s += weight * f32::from(*x));
        }
    }
    let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.0);
    sum.iter_mut().for_each(|x| *x /= norm);
    quantise(&sum)
}

/// Per user turn, in the order of `users`: how many other sessions hold a similar turn, up to `REPEAT_CAP`.
/// Only the newest `REPEAT_POOL` user turns count as the other side, so time stays linear in rows.
fn repeats(rows: &[Row8], users: &[usize]) -> Vec<usize> {
    let pool = &users[users.len().saturating_sub(REPEAT_POOL)..];
    let count = |&i: &usize| {
        let a = &rows[i];
        let mut sessions: Vec<&str> = Vec::with_capacity(REPEAT_CAP);
        for b in pool.iter().map(|&j| &rows[j]) {
            let session = b.entry.session_id.as_str();
            if session != a.entry.session_id
                && !sessions.contains(&session)
                && dot(&a.vec, &b.vec) >= REPEAT_SIM
            {
                sessions.push(session);
                if sessions.len() == REPEAT_CAP {
                    break;
                }
            }
        }
        sessions.len()
    };
    users.iter().map(count).collect()
}

/// A strategy whose SQL works on the rows of this search.
struct Steer {
    strategy: Strategy,
    similarity: f64,
    trust: f64,
    found: Vec<usize>,
    /// Finds turns by how they open, whatever their topic.
    opening: bool,
}

/// Whether all turns found begin with the same letters. The name of a strategy says nothing about this.
fn is_opening(rows: &[Row8], found: &[usize]) -> bool {
    let mut starts = found.iter().map(|&i| {
        let letters = rows[i].entry.text.chars().flat_map(char::to_lowercase);
        letters.take(OPENING_CHARS).collect::<String>()
    });
    starts.next().is_some_and(|first| {
        voice::opening_cue(&rows[found[0]].entry.text).is_some() && starts.all(|s| s == first)
    })
}

pub struct Searcher<'a> {
    pub store: &'a Store,
    pub embedder: &'a dyn Embedder,
    pub phrasing: &'a dyn PhrasingModel,
    pub model: &'a dyn SubModel,
}

/// Entry ids best first, and the sub-model phrasings that were tried on the way.
#[derive(Debug, Default)]
pub struct Found {
    pub ids: Vec<i64>,
    pub phrased: Vec<Phrased>,
}

impl Searcher<'_> {
    pub fn search(&self, scope: &Scope, mode: SearchMode, req: &Request<'_>) -> Result<Found> {
        let rows = self.store.rows(scope, req.ts)?;
        if rows.is_empty() || req.k == 0 {
            return Ok(Found::default());
        }
        let corpus = Corpus::new(&rows);
        let mut phrased = Vec::new();
        let q = self.embedder.embed_i8(req.query);
        let lexical = || {
            bm25(
                self.store,
                scope,
                req.ts,
                &rows,
                &corpus,
                &voice::words(req.query),
            )
        };
        let mut order = match mode {
            SearchMode::Fts => ranked(&rows, &lexical()?),
            SearchMode::Vector => ranked(&rows, &cosines(&rows, &q)),
            SearchMode::Hybrid => {
                let mut fused = vec![0.0; rows.len()];
                for list in [
                    ranked(&rows, &lexical()?),
                    ranked(&rows, &cosines(&rows, &q)),
                ] {
                    for (rank, i) in list.into_iter().enumerate() {
                        fused[i] += 1.0 / (RRF_K + rank as f64 + 1.0);
                    }
                }
                ranked(&rows, &fused)
            }
            SearchMode::Full => {
                let steers = self.steers(scope, req, &rows, &corpus, &q)?;
                self.full(scope, req, &rows, &corpus, &q, &steers)?
            }
            SearchMode::Rlm => self.rlm(scope, req, &rows, &corpus, &q, &mut phrased)?,
        };
        order.truncate(req.k);
        Ok(Found {
            ids: order.into_iter().map(|i| rows[i].entry.id).collect(),
            phrased,
        })
    }

    /// Runs the best matching strategies. One that fails now, or finds no time left, steers nothing.
    fn steers(
        &self,
        scope: &Scope,
        req: &Request<'_>,
        rows: &[Row8],
        corpus: &Corpus,
        q: &[i8],
    ) -> Result<Vec<Steer>> {
        let matched = strategies::matching(self.store, scope, self.embedder, q, req.ts)?;
        if matched.is_empty() {
            return Ok(Vec::new());
        }
        let mut sandbox = Sandbox::new(rows.iter().map(|r| &r.entry))?.share_deadline();
        let mut out = Vec::new();
        for m in matched.into_iter().take(STRATEGY_RUNS) {
            let ids = match strategies::execute(
                &mut sandbox,
                &m.strategy,
                req.query,
                req.project,
                req.ts,
            ) {
                Ok(ids) => ids,
                Err(Error::Sql(_)) => continue,
                Err(e) => return Err(e),
            };
            let found: Vec<usize> = ids
                .iter()
                .filter_map(|id| corpus.place.get(id).copied())
                .collect();
            out.push(Steer {
                similarity: f64::from(m.similarity),
                trust: if m.strategy.state == State::Promoted {
                    1.0
                } else {
                    0.6
                } * m.score,
                opening: is_opening(rows, &found),
                strategy: m.strategy,
                found,
            });
        }
        Ok(out)
    }

    fn full(
        &self,
        scope: &Scope,
        req: &Request<'_>,
        rows: &[Row8],
        corpus: &Corpus,
        q: &[i8],
        steers: &[Steer],
    ) -> Result<Vec<usize>> {
        let lex = bm25(
            self.store,
            scope,
            req.ts,
            rows,
            corpus,
            &voice::words(req.query),
        )?;
        let near = neighbours(rows);
        let users: Vec<usize> = (0..rows.len())
            .filter(|&i| rows[i].entry.role == "user")
            .collect();
        let contexts: BTreeMap<usize, Vec<i8>> = users
            .iter()
            .map(|&i| (i, context_vector(rows, &near, i)))
            .collect();

        let mut queries: Vec<(Vec<i8>, f64)> = Vec::new();
        let mut strategic = vec![0.0; rows.len()];
        let mut learned = vec![0.0; rows.len()];
        for s in steers.iter().filter(|s| s.opening) {
            for &i in &s.found {
                learned[i] = f64::max(learned[i], s.trust);
            }
        }
        for s in steers.iter().filter(|s| !s.opening).take(STRATEGY_LIMIT) {
            let weight = s.trust * s.similarity;
            for &i in &s.found {
                strategic[i] = f64::max(strategic[i], weight);
            }
            if s.similarity >= f64::from(PHRASING_MIN_SIM) {
                for p in &s.strategy.phrasings {
                    queries.push((self.embedder.embed_i8(p), weight));
                }
            }
        }

        let mut prior = vec![0.0; rows.len()];
        for (&i, repeats) in users.iter().zip(repeats(rows, &users)) {
            let place = Place {
                reply: near.prev[i].is_some_and(|j| rows[j].entry.role == "assistant"),
                first: near.prev[i].is_none(),
                repeats,
                learned: learned[i],
            };
            prior[i] = voice::directive_prior(&rows[i].entry.text, place);
        }

        let profile = VoiceProfile::learn(users.iter().map(|&i| (&rows[i].entry, prior[i])));
        for p in self.phrasing.phrase(&profile, req.query) {
            queries.push((self.embedder.embed_i8(&p), 1.0));
        }

        let siblings = expand(req.query);
        let concept_q = self.embedder.embed_i8(&siblings.join(" "));
        let with_neighbour = |own: &[f64]| -> Vec<f64> {
            (0..rows.len())
                .map(|i| {
                    let side = |j: Option<usize>, w: f32| j.map_or(0.0, |j| f64::from(w) * own[j]);
                    own[i] + side(near.prev[i], PREV_WEIGHT) + side(near.next[i], NEXT_WEIGHT)
                })
                .collect()
        };
        let lex_context = unit(with_neighbour(&lex));
        let lex = unit(lex);
        let concept_lex = unit(with_neighbour(&bm25(
            self.store, scope, req.ts, rows, corpus, &siblings,
        )?));
        let per_user = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut v = vec![0.0; rows.len()];
            users.iter().for_each(|&i| v[i] = f(i));
            unit(v)
        };
        let own = per_user(&|i| f64::from(dot(&rows[i].vec, q)));
        let context = per_user(&|i| f64::from(dot(&contexts[&i], q)));
        let concept = per_user(&|i| f64::from(dot(&contexts[&i], &concept_q)));
        let voiced = per_user(&|i| {
            queries
                .iter()
                .map(|(v, w)| w * f64::from(dot(&contexts[&i], v)))
                .fold(0.0, f64::max)
        });
        let strategic = unit(strategic);

        // In `f64`, because the difference of two `i64` may not fit one.
        let newest = rows.last().map_or(0.0, |r| r.entry.ts as f64);
        let oldest = rows.first().map_or(0.0, |r| r.entry.ts as f64);
        let span = (newest - oldest).max(1.0);
        let mut score = vec![0.0; rows.len()];
        for &i in &users {
            let relevance = W_BM25 * lex[i]
                + W_BM25_CONTEXT * lex_context[i]
                + W_VECTOR * own[i]
                + W_CONTEXT * context[i]
                + W_CONCEPT * 0.5 * (concept[i] + concept_lex[i])
                + W_VOICE * voiced[i]
                + W_STRATEGY * strategic[i];
            let fresh = (rows[i].entry.ts as f64 - oldest) / span;
            score[i] =
                (relevance + W_RECENCY * fresh) * (PRIOR_FLOOR + (1.0 - PRIOR_FLOOR) * prior[i]);
        }
        supersede(rows, &contexts, &prior, &mut score);
        Ok(ranked(rows, &score))
    }

    /// Phrase, search, judge. The two asks see a bounded number of rows however large the scope is.
    fn rlm(
        &self,
        scope: &Scope,
        req: &Request<'_>,
        rows: &[Row8],
        corpus: &Corpus,
        q: &[i8],
        phrased: &mut Vec<Phrased>,
    ) -> Result<Vec<usize>> {
        let model = Budget::new(self.model);
        let users: Vec<usize> = (0..rows.len())
            .filter(|&i| rows[i].entry.role == "user")
            .collect();
        let steers = self.steers(scope, req, rows, corpus, q)?;
        if users.is_empty() {
            return self.full(scope, req, rows, corpus, q, &steers);
        }
        let near = neighbours(rows);
        let advice = advice(&steers);
        let hints: Vec<Hint<'_>> = advice
            .iter()
            .map(|s| Hint {
                when: &s.strategy.when_text,
                phrasings: &s.strategy.phrasings,
            })
            .collect();

        let samples = samples(rows, &users, &near);
        let prompt = voice::phrasing_prompt(
            samples.iter().map(|&i| &rows[i].entry),
            &hints,
            req.query,
            req.project,
        );
        let written = model
            .ask(&prompt, MAX_ANSWER_TOKENS)
            .and_then(|a| answer_list(&a, "queries"))
            .map_or_else(Vec::new, |items| voice::clean_queries(&items));

        let is_full = written.is_empty();
        let pool = if is_full {
            self.full(scope, req, rows, corpus, q, &steers)?
        } else {
            let contexts: Vec<Vec<i8>> = users
                .iter()
                .map(|&i| context_vector(rows, &near, i))
                .collect();
            let mut lists = Vec::new();
            for text in written {
                let list =
                    self.hybrid_users(scope, req.ts, rows, corpus, &users, &contexts, &text)?;
                phrased.push(Phrased {
                    hits: list
                        .iter()
                        .take(PHRASED_HITS)
                        .map(|&i| rows[i].entry.id)
                        .collect(),
                    text,
                });
                lists.push(list);
            }
            let learned = advice
                .iter()
                .filter(|s| s.similarity >= f64::from(PHRASING_MIN_SIM))
                .flat_map(|s| s.strategy.phrasings.iter().rev().take(HINT_PHRASINGS));
            for text in learned.map(String::as_str).chain([req.query]) {
                lists
                    .push(self.hybrid_users(scope, req.ts, rows, corpus, &users, &contexts, text)?);
            }
            interleave(rows, &lists)
        };

        let mut size = pool.len().min(JUDGE_POOL);
        let (offered, prompt) = loop {
            let mut offered = pool[..size].to_vec();
            offered.sort_by_key(|&i| (rows[i].entry.ts, rows[i].entry.id));
            let candidates: Vec<Candidate<'_>> = offered
                .iter()
                .map(|&i| Candidate {
                    entry: &rows[i].entry,
                    before: near.prev[i].map(|j| &rows[j].entry),
                    after: near.next[i].map(|j| &rows[j].entry),
                })
                .collect();
            let prompt = voice::judge_prompt(&candidates, &hints, req.query, req.project, req.ts);
            if size == 0 || prompt.chars().count() <= MAX_PROMPT_CHARS {
                break (offered, prompt);
            }
            size = size * 3 / 4;
        };
        let mut order: Vec<usize> = Vec::new();
        if let Some(items) = model
            .ask(&prompt, MAX_ANSWER_TOKENS)
            .and_then(|a| answer_list(&a, "ids"))
        {
            for n in items.iter().filter_map(serde_json::Value::as_u64) {
                let pick = usize::try_from(n)
                    .ok()
                    .and_then(|n| offered.get(n.checked_sub(1)?));
                if let Some(&i) = pick.filter(|i| !order.contains(i)) {
                    order.push(i);
                }
            }
        }
        if order.is_empty() {
            phrased.clear();
            return if is_full {
                Ok(pool)
            } else {
                self.full(scope, req, rows, corpus, q, &steers)
            };
        }
        let rest: Vec<usize> = pool.into_iter().filter(|i| !order.contains(i)).collect();
        order.extend(rest);
        Ok(order)
    }

    /// User turns for one phrasing: BM25, the turn's own vector and its contextual vector, rank fused.
    #[allow(clippy::too_many_arguments)]
    fn hybrid_users(
        &self,
        scope: &Scope,
        ts: i64,
        rows: &[Row8],
        corpus: &Corpus,
        users: &[usize],
        contexts: &[Vec<i8>],
        text: &str,
    ) -> Result<Vec<usize>> {
        let q = self.embedder.embed_i8(text);
        let mut lex = bm25(
            self.store,
            scope,
            ts,
            rows,
            corpus,
            &voice::content_words(text),
        )?;
        let (mut own, mut context) = (vec![0.0; rows.len()], vec![0.0; rows.len()]);
        for (&i, c) in users.iter().zip(contexts) {
            own[i] = f64::from(dot(&rows[i].vec, &q));
            context[i] = f64::from(dot(c, &q));
        }
        lex.iter_mut().zip(rows).for_each(|(x, r)| {
            if r.entry.role != "user" {
                *x = 0.0;
            }
        });
        let mut fused = vec![0.0; rows.len()];
        for list in [lex, own, context] {
            for (rank, i) in best(rows, &list, LIST_DEPTH).into_iter().enumerate() {
                fused[i] += 1.0 / (RRF_K + rank as f64 + 1.0);
            }
        }
        Ok(ranked(rows, &fused))
    }
}

/// The strategies the prompts show: those about a topic before those about an opening, none that only repeats
/// what another one already says about the same situation.
fn advice(steers: &[Steer]) -> Vec<&Steer> {
    let mut out: Vec<&Steer> = Vec::new();
    let (openings, topics): (Vec<_>, Vec<_>) = steers.iter().partition(|s| s.opening);
    for s in topics.into_iter().chain(openings) {
        let known = |p: &String| out.iter().any(|o| o.strategy.phrasings.contains(p));
        let same = out
            .iter()
            .any(|o| o.strategy.when_text == s.strategy.when_text);
        if !(same && s.strategy.phrasings.iter().all(known)) {
            out.push(s);
        }
    }
    out.truncate(STRATEGY_LIMIT);
    out
}

/// Best rank in any list first, so each phrasing places its top hits; summed reciprocal ranks order the rest.
fn interleave(rows: &[Row8], lists: &[Vec<usize>]) -> Vec<usize> {
    let mut score = vec![0.0; rows.len()];
    let mut best = vec![usize::MAX; rows.len()];
    for list in lists {
        for (rank, &i) in list.iter().enumerate() {
            score[i] += 1.0 / (RRF_K + rank as f64 + 1.0);
            best[i] = best[i].min(rank);
        }
    }
    let mut order = ranked(rows, &score);
    order.sort_by_key(|&i| best[i]);
    order
}

/// Turns that show the user's voice: the likeliest corrections, plus an even spread over time. Oldest first.
fn samples(rows: &[Row8], users: &[usize], near: &Session) -> Vec<usize> {
    let mut prior = vec![0.0; rows.len()];
    for &i in users {
        let place = Place {
            reply: near.prev[i].is_some_and(|j| rows[j].entry.role == "assistant"),
            first: near.prev[i].is_none(),
            ..Place::default()
        };
        prior[i] = voice::directive_prior(&rows[i].entry.text, place);
    }
    let mut out: BTreeSet<usize> = best(rows, &prior, SAMPLE_DIRECTIVE).into_iter().collect();
    out.extend(users.iter().step_by(users.len().div_ceil(SAMPLE_SPREAD)));
    out.into_iter().collect()
}

/// When two directives share a subject, the newer takes the better score and the older drops below it.
/// Oldest first, so a chain of reversals settles on its last member. One-off exceptions replace nothing.
fn supersede(rows: &[Row8], contexts: &BTreeMap<usize, Vec<i8>>, prior: &[f64], score: &mut [f64]) {
    let mut pool = best(rows, score, POOL);
    pool.retain(|&i| prior[i] >= SUPERSEDE_PRIOR && !voice::is_one_off(&rows[i].entry.text));
    pool.sort_by_key(|&i| (rows[i].entry.ts, rows[i].entry.id));
    for (at, &old) in pool.iter().enumerate() {
        let newer = pool[at + 1..].iter().copied().find(|&new| {
            rows[new].entry.session_id != rows[old].entry.session_id
                && (dot(&rows[old].vec, &rows[new].vec) >= SUPERSEDE_OWN
                    || dot(&contexts[&old], &contexts[&new]) >= SUPERSEDE_CONTEXT)
        });
        if let Some(new) = newer {
            score[new] = score[new].max(score[old]);
            score[old] = score[old].min(score[new]) * SUPERSEDE_DROP;
        }
    }
}
