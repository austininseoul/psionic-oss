#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use psionic_strategies::Engine;
use psionic_strategies::search::{Request, SearchMode};
use psionic_strategies::strategies::{Draft, Temporal};
use psionic_strategies::submodel::SubModel;
use psionic_strategies::types::{Entry, Error, Scope};
use serde::Deserialize;
use serde_json::{Value, json};

const USAGE: &str =
    "usage: psionic-strategies-cli run --mode fts|vector|hybrid|full|rlm [--db PATH]";

#[derive(Deserialize)]
struct Line {
    #[serde(flatten)]
    scope: Scope,
    #[serde(flatten)]
    op: Op,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Op {
    Entry {
        id: i64,
        project: String,
        session: String,
        seq: i64,
        ts: i64,
        role: String,
        text: String,
    },
    Learn {
        session: String,
        query: String,
        ts: i64,
        gold: Vec<i64>,
    },
    Search {
        qid: Value,
        project: String,
        query: String,
        ts: i64,
        k: usize,
    },
    SaveStrategy {
        session: String,
        name: String,
        when: String,
        sql: String,
        #[serde(default)]
        phrasings: Vec<String>,
        #[serde(default)]
        since_days: Option<i64>,
        ts: i64,
    },
    Outcome {
        name: String,
        session: String,
        success: bool,
        ts: i64,
    },
    RunStrategy {
        name: String,
        project: String,
        query: String,
        ts: i64,
    },
    Strategies {},
}

#[derive(Deserialize)]
struct Answer {
    answer: Option<String>,
}

/// The protocol's two ends. As a sub-model it writes an ask and reads the one line that answers it.
struct Pipe<R, W> {
    input: RefCell<R>,
    out: RefCell<W>,
}

impl<R: BufRead, W: Write> Pipe<R, W> {
    /// `None` at end of input.
    fn read(&self) -> io::Result<Option<Vec<u8>>> {
        let mut raw = Vec::new();
        let n = self.input.borrow_mut().read_until(b'\n', &mut raw)?;
        Ok((n > 0).then_some(raw))
    }

    fn write(&self, line: &Value) -> io::Result<()> {
        let mut out = self.out.borrow_mut();
        writeln!(out, "{line}")?;
        out.flush()
    }
}

impl<R: BufRead, W: Write> SubModel for Pipe<R, W> {
    fn ask(&self, prompt: &str, max_tokens: u32) -> Option<String> {
        // A broken pipe is reported by the main loop's next read or write.
        self.write(&json!({"ask": prompt, "max_tokens": max_tokens}))
            .ok()?;
        let raw = self.read().ok()??;
        serde_json::from_slice::<Answer>(&raw).ok()?.answer
    }
}

fn handle(engine: &mut Engine, line: &str, model: &dyn SubModel) -> Result<Value, Error> {
    let Line { scope, op } = serde_json::from_str(line)?;
    Ok(match op {
        Op::Entry {
            id,
            project,
            session,
            seq,
            ts,
            role,
            text,
        } => {
            engine.ingest(
                &scope,
                &Entry {
                    id,
                    project,
                    session_id: session,
                    seq,
                    ts,
                    role,
                    text,
                },
            )?;
            json!({"ok": true})
        }
        Op::Learn {
            session,
            query,
            ts,
            gold,
        } => {
            json!({"ok": true, "strategies": engine.learn(&scope, &session, &query, ts, &gold)?})
        }
        Op::Search {
            qid,
            project,
            query,
            ts,
            k,
        } => {
            let request = Request {
                query: &query,
                project: &project,
                ts,
                k,
            };
            json!({"qid": qid, "ids": engine.search_with(&scope, &request, model)?})
        }
        Op::SaveStrategy {
            session,
            name,
            when,
            sql,
            phrasings,
            since_days,
            ts,
        } => {
            let draft = Draft {
                name,
                when,
                sql,
                phrasings,
                temporal: Temporal { since_days },
            };
            engine.save_strategy(&scope, &draft, &session, ts)?;
            json!({"ok": true})
        }
        Op::Outcome {
            name,
            session,
            success,
            ts,
        } => {
            json!({"ok": true, "state": engine.outcome(&scope, &name, &session, success, ts)?})
        }
        Op::RunStrategy {
            name,
            project,
            query,
            ts,
        } => {
            json!({"ids": engine.run_strategy(&scope, &name, &project, &query, ts)?})
        }
        Op::Strategies {} => json!({"strategies": engine.strategies(&scope)?}),
    })
}

fn parse_args() -> Option<(SearchMode, Option<PathBuf>)> {
    let mut args = std::env::args().skip(1);
    if args.next()? != "run" {
        return None;
    }
    let (mut mode, mut db) = (None, None);
    while let Some(flag) = args.next() {
        let value = args.next()?;
        match flag.as_str() {
            "--mode" => mode = Some(value.parse().ok()?),
            "--db" => db = Some(PathBuf::from(value)),
            _ => return None,
        }
    }
    Some((mode?, db))
}

fn serve(mode: SearchMode, db: Option<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = Engine::open(db.as_deref(), mode)?;
    let pipe = Pipe {
        input: RefCell::new(io::stdin().lock()),
        out: RefCell::new(io::stdout().lock()),
    };
    while let Some(raw) = pipe.read()? {
        let reply = match std::str::from_utf8(&raw) {
            Ok(line) => {
                handle(&mut engine, line, &pipe).unwrap_or_else(|e| json!({"error": e.to_string()}))
            }
            Err(_) => json!({"error": "line is not utf-8"}),
        };
        pipe.write(&reply)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let Some((mode, db)) = parse_args() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match serve(mode, db) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
