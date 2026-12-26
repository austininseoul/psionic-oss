use std::fs;
use std::io::{ErrorKind, Write, stderr, stdout};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use psionic_sota::report::Tier;
use psionic_sota::scan::{Questions, decode_submission};
use psionic_sota::seal::seal;
use psionic_sota::verify::{Op, Outcome, Verdict, verify};

/// Seal, verify and gate benchmark reports.
///
/// Exit codes: 0 success, 1 integrity failure, scan match or error, 2 unmet gates.
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Hash every report and the gates into manifest.json and extend ledger.jsonl.
    Seal {
        #[arg(long)]
        results: PathBuf,
        /// Defaults to RESULTS/../sota_harness/gates.json.
        #[arg(long)]
        gates: Option<PathBuf>,
    },
    /// Check integrity, then judge every gate.
    Verify {
        #[arg(long)]
        results: PathBuf,
        #[arg(long)]
        gates: PathBuf,
    },
    /// Fail if a submission file contains benchmark ids or text.
    Scan {
        #[arg(long, required = true, num_args = 1..)]
        submission: Vec<PathBuf>,
        #[arg(long, required = true, num_args = 1..)]
        questions: Vec<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            // clap exits with 2 on usage errors, which here means "unmet gates".
            let _ = e.print();
            return ExitCode::from(u8::from(e.use_stderr()));
        }
    };
    match run(cli.command).and_then(|(code, text)| print(&text).map(|()| code)) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            // Unlike eprintln!, does not panic when stderr is closed.
            let _ = writeln!(stderr(), "error: {e:#}");
            ExitCode::from(1)
        }
    }
}

/// Unlike println!, does not panic when the reader closed the pipe; the exit code still counts.
fn print(text: &str) -> Result<()> {
    match stdout().write_all(text.as_bytes()) {
        Err(e) if e.kind() != ErrorKind::BrokenPipe => Err(e).context("writing to stdout"),
        _ => Ok(()),
    }
}

/// Returns the exit code and the text for stdout.
fn run(command: Command) -> Result<(u8, String)> {
    match command {
        Command::Seal { results, gates } => {
            let gates = gates.unwrap_or_else(|| results.join("../sota_harness/gates.json"));
            let entry = seal(&results, &gates)?;
            let text = format!(
                "sealed seq {} manifest {}\n",
                entry.seq, entry.manifest_sha256
            );
            Ok((0, text))
        }
        Command::Verify { results, gates } => {
            let outcome = verify(&results, &gates)?;
            Ok((outcome.exit_code(), render(&outcome)))
        }
        Command::Scan {
            submission,
            questions,
        } => scan(&submission, &questions),
    }
}

fn render(outcome: &Outcome) -> String {
    let mut out = String::new();
    if !outcome.integrity_errors.is_empty() {
        for error in &outcome.integrity_errors {
            out += &format!("INTEGRITY {error}\n");
        }
        return out;
    }
    out += &format!(
        "{:<30} {:>7} {:>9}  {:<14} VERDICT\n",
        "SUITE", "SCORE", "TARGET", "TIER"
    );
    for g in &outcome.gates {
        let score = g.score_pct.map_or("-".into(), |s| format!("{s:.2}"));
        let op = match g.op {
            Op::AtLeast => ">=",
            Op::Above => ">",
        };
        let target = format!("{op}{:.2}", g.target_pct);
        let tier = g.tier.map_or("-", |t| match t {
            Tier::Live => "live",
            Tier::Recomputed => "recomputed",
            Tier::ReferenceOnly => "reference_only",
        });
        let verdict = match g.verdict {
            Verdict::Met => "MET",
            Verdict::BelowTarget => "BELOW_TARGET",
            Verdict::NotComparable => "NOT_COMPARABLE",
            Verdict::Incomplete => "INCOMPLETE",
            Verdict::NotRerun => "NOT_RERUN",
            Verdict::NoEvidence => "NO_EVIDENCE",
        };
        out += &format!(
            "{:<30} {score:>7} {target:>9}  {tier:<14} {verdict}\n",
            g.suite
        );
    }
    for suite in &outcome.ungated {
        out += &format!("{suite}: no gate\n");
    }
    out
}

fn scan(submission: &[PathBuf], question_files: &[PathBuf]) -> Result<(u8, String)> {
    let read = |path: &Path| fs::read(path).with_context(|| format!("reading {}", path.display()));
    let mut questions = Questions::default();
    for path in question_files {
        let text = String::from_utf8(read(path)?).with_context(|| path.display().to_string())?;
        questions
            .add_jsonl(&text)
            .with_context(|| path.display().to_string())?;
    }
    let mut out = String::new();
    let mut matches = 0;
    for path in submission {
        let text = decode_submission(read(path)?).with_context(|| path.display().to_string())?;
        for (line, kind) in questions.scan(&text) {
            out += &format!("{}:{line}: {kind}\n", path.display());
            matches += 1;
        }
    }
    out += &format!(
        "{matches} matches in {} files; {} benchmark texts too short to scan for\n",
        submission.len(),
        questions.unscannable
    );
    Ok((u8::from(matches > 0), out))
}
