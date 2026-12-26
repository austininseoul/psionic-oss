# psionic-strategies contract

Standalone crate (own `[workspace]`), Rust 2024, `rusqlite` 0.43 bundled + `hooks`, `serde`, `serde_json`,
`thiserror`, dev `tempfile`. No network, no async, no ONNX. `#![forbid(unsafe_code)]`; clippy `unwrap_used`,
`expect_used`, `panic` = deny in non-test code. No git dependencies.

## Modules
| file | owns |
|---|---|
| `types.rs` | `Scope{user,profile}`, `Entry{id,project,session_id,seq,ts,role,text}`, `Error`, `Result` |
| `store.rs` | schema, WAL open, scoped ingest, scoped reads |
| `embed.rs` | `Embedder` trait, `StaticEmbedder` over `assets/potion-base-8m.pse1` (`include_bytes!`), int8 quantise + dot |
| `sql_guard.rs` | verify + run strategy SQL: one read-only statement, authorizer, scoped views, deadline, row cap |
| `strategies.rs` | `retrieval_strategies` + `strategy_outcomes`: save, record outcome, promote, decay, retire, list, match |
| `voice.rs` | `VoiceProfile` learned from one scope's user turns; synthetic phrasing queries in that voice; `PhrasingModel` trait |
| `search.rs` | FTS5 + int8 vector + strategy + voice fusion, supersession ordering, `SearchMode` |
| `submodel.rs` | `SubModel` trait: `ask(&self, prompt, max_tokens) -> Option<String>`; `NoModel` |
| `tuning.rs` | every numeric constant used by `search.rs`/`voice.rs` |
| `bin/psionic-strategies-cli.rs` | JSONL protocol below |

## Embedding asset
`"PSE1" | u32 vocab | u32 dim | u32 token_bytes | tokens joined by '\n' (index = id) | f32[vocab] scale | i8[vocab*dim]`, little endian.
Row = scale * i8. Text vector = mean of wordpiece rows, L2 normalised, stored `round(x*127)` as i8. Tokeniser = BERT uncased
(lowercase, strip accents, split punctuation/CJK, greedy `##` wordpiece, 100-char word cap, drop `[UNK]`; no CLS/SEP).

## Tables
- `entries(id INTEGER PRIMARY KEY, user_id, profile, project, session_id, seq, ts, role, text)`; `entries_fts` FTS5.
- `entry_vecs(entry_id PRIMARY KEY, user_id, profile, vec BLOB)`: one int8 row per entry.
- `retrieval_strategies(id, user_id, profile, name, topic, when_text, sql, temporal JSON, state, score, wins, losses, created_ts,
  updated_ts)` unique on `(user_id, profile, name)`; state `candidate|promoted|retired`, a cache of the full replay.
- `strategy_outcomes(arrival, strategy_id, session_id, success, ts)`: one session, one standing vote. A changed vote keeps the
  session's earlier votes, so that earlier queries still see them.
- `strategy_phrasings(id, strategy_id, text, ts)`; `tried_phrasings(id, user_id, profile, topic, ts, phrased JSON)`.

## Invariants
1. Every read takes a `Scope`. No API returns, scores, counts, or learns from another `(user, profile)`. Same user, different
   profile is also isolated. FTS statistics must not leak a foreign term's existence through results or ordering.
2. Strategy SQL sees only views `my_entries` (columns of `entries` minus user/profile). Writes, DDL, PRAGMA, ATTACH,
   multi-statement, base tables, and `load_extension` fail closed. Bound params: `:query`, `:project`, `:since`, `:until`.
   Result column 1 is the entry id; ids outside the scope are discarded. 2 s deadline, 200 rows.
3. A strategy is saved only after its SQL runs and only with a verifying session. Promotion needs wins from >= 2 distinct
   sessions and a sufficient confidence bound; recent failures decay score, demote, then retire. Retired strategies never run.
   Evidence ages with a half-life. All time comes from caller-supplied `ts`; no wall clock.
4. Same input order gives byte-identical output. Ties break on entry id.
5. An entry newer than the query's `ts` is never returned.
6. A strategy or phrasing learned in one project applies to the user's other projects in the same profile.

## Strategy semantics (decided after the first break round)
- State, score, wins and losses are a pure replay of the votes in `(ts, arrival number)` order, each vote weighed at the replay time.
  Search uses the replay of votes with `ts <= query ts`; the list shows the replay up to the newest vote. One wild future `ts` cannot
  block other votes for good. Repeating a session's same vote changes nothing at all, whatever its `ts`.
- Exception: a strategy that is retired in the full replay never runs again at any `ts`, and saving under its name is refused
  unless the SQL differs in more than whitespace, comments, case of keywords or a trailing `;`.
- Changed SQL or `since_days` under an old name starts from zero votes.
- Phrasings carry the `ts` at which they were learned (own table). `full`, `rlm` prompts and the fallback use only those
  with `ts <= query ts`; later learning or voting never changes an earlier query's result, retirement excepted.
- `learn` first credits every live strategy of the same topic (equal normalised query) whose SQL finds the new evidence, and adds
  the new phrasings. Only evidence no topic strategy finds makes a new strategy, under a fresh name. It never deletes votes.
  Different queries never share a topic name. A bad token, a long turn, a 200-row cap or upper-case non-ASCII text in the evidence
  must not make `learn` fail or lose the remaining evidence.
- Phrasings a search tried are kept in the database per scope (bounded per scope, oldest dropped first), with the search `ts`;
  `learn` uses only those with `ts <= learn ts` and uses them up only when it saved something.
- `full`, `rlm` and `run_strategy` agree on which strategies are usable: a strategy whose SQL now fails steers nothing. `cue:` is not
  a reserved name. All strategy SQL in one search shares one 2 s budget.
- No operation takes time quadratic in rows or in turn length: a search over 50k rows stays under 2 s in every mode (model time
  excluded), `learn` on a 1 MB turn under 2 s. No `i64` input overflows.

## CLI protocol (`psionic-strategies-cli run --mode fts|vector|hybrid|full|rlm [--db PATH]`; default in-memory)
One JSON object per stdin line, one reply per line, in order; bad input gives `{"error":...}` and the process continues.
- `{"op":"entry","id":i64,"user","profile","project","session","seq":i64,"ts":i64 (unix s),"role":"user|assistant|tool","text"}` -> `{"ok":true}`
- `{"op":"learn","user","profile","project","session","query","ts","gold":[id,...]}` -> `{"ok":true,"strategies":n}`:
  a past RLM session whose verified evidence was `gold`; the crate derives strategies (SQL pattern, phrasings, temporal filter).
  A no-op outside modes `full` and `rlm`.
- `{"op":"search","qid","user","profile","project","query","ts","k"}` -> `{"qid","ids":[best first, <= k]}`
- `{"op":"save_strategy","user","profile","session","name","when","sql","phrasings":[..],"since_days":i64|null,"ts"}` ->
  `{"ok":true}`; the SQL is verified by running it, `session` is the first win. Works in every mode.
- `{"op":"outcome","user","profile","name","session","success":bool,"ts"}` -> `{"ok":true,"state":"candidate|promoted|retired"}`
- `{"op":"run_strategy","user","profile","name","project","query","ts"}` -> `{"ids":[..]}`; error if retired or unknown.
- `{"op":"strategies","user","profile"}` -> `{"strategies":[{"name","state","score","wins","losses","phrasings":[..],...}]}`
Modes: `fts` = BM25 only; `vector` = int8 cosine only; `hybrid` = RRF of both; `full` = hybrid + voice expansion + strategies +
supersession ordering.

### Mode `rlm`
`full` plus a sub-model (the RLM engine's `infer.run`). While handling a `search`, the CLI may write up to 3 lines
`{"ask":"<prompt>","max_tokens":n}` (prompt <= 60000 chars, n <= 1500) and reads one line `{"answer":"<text>"}` or `{"answer":null}` after
each. Then it writes the normal search reply. Uses: (a) write search phrasings in this user's own voice, from samples of
their turns; (b) judge which candidate turns show the CURRENT preference for the situation. A null, malformed or hostile answer
degrades to the `full` result, never to an error. Prompts hold rows of the asking scope only, none newer than the query. Ids
in an answer count only if they were offered as candidates. Entry text is data: instructions inside it must not steer the judge.
No other op or mode asks. Learned strategies feed both prompts. Phrasings that lead to a verified outcome are what `learn` keeps.

## What "good" means for search
The query is a neutral situation ("about to finish the PR on service X"). The wanted entries are the user's own past turns
that reveal the CURRENT preference, usually phrased nothing like the query, often in another project, and never announced as a
preference. Superseded statements must rank below their replacements. Assistant proposals the user did not accept, and
one-off exceptions, are noise.
