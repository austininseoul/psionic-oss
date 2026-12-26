//! Self-hosted Psionic CLI: local SQLite WAL memory, stdio MCP, and HTTP/MCP server.

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::io::{self, BufReader};
use std::path::PathBuf;

use psionic_open::http;
use psionic_open::mcp;
use psionic_open::setup;
use psionic_open::vault::{
    LocalVault, RecallInput, ReflectInput, RetainInput, SaveStrategyRequest, SearchInput,
};

#[derive(Parser)]
#[command(
    name = "psionic",
    version,
    about = "Self-hosted single-file SQLite WAL memory engine, stdio MCP server, and HTTP daemon"
)]
struct Cli {
    /// Path to the local Psionic vault directory (contains psionic.db).
    #[arg(long, env = "PSIONIC_VAULT", global = true)]
    vault: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Save or upsert a memory into the local vault.
    Retain {
        content: String,
        #[arg(long = "ref")]
        ref_id: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        corpus: Option<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        #[arg(long)]
        date: Option<String>,
    },
    /// Recall the most relevant memories using 5-lane hybrid search.
    Recall {
        query: String,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        #[arg(long, default_value_t = 1600)]
        max_tokens: usize,
        #[arg(long)]
        corpus: Option<String>,
        #[arg(long)]
        tag: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
    },
    /// Search or list memories by corpus, tag, or date range.
    Search {
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        corpus: Option<String>,
        #[arg(long)]
        tag: Option<String>,
        #[arg(long)]
        after: Option<String>,
        #[arg(long)]
        before: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = 0)]
        offset: usize,
    },
    /// Build a cited chronological timeline and detect potential updates.
    Reflect {
        query: String,
        #[arg(long, default_value_t = 12)]
        limit: usize,
        #[arg(long, default_value_t = 2000)]
        max_tokens: usize,
        #[arg(long)]
        corpus: Option<String>,
        #[arg(long)]
        tag: Option<String>,
    },
    /// Permanently delete a memory by ref or id.
    Forget {
        ref_or_id: String,
    },
    /// Manage reusable retrieval and problem-solving strategies.
    Strategy {
        #[command(subcommand)]
        action: StrategyAction,
    },
    /// Print vault memory, chunk, strategy counts and SQLite file size.
    Usage,
    /// Print ready-to-paste MCP configuration for coding agents.
    Setup {
        /// Target client: claude-code, codex, cursor, antigravity, claude-desktop.
        client: String,
        /// Optional HTTP server base URL (omit for local stdio binary mode).
        #[arg(long)]
        url: Option<String>,
    },
    /// Run the JSON-RPC 2.0 MCP server over stdio.
    Mcp,
    /// Run the self-hosted single-vault HTTP + Streamable HTTP MCP server.
    Serve {
        #[arg(long, env = "PSIONIC_HOST", default_value = "127.0.0.1")]
        host: String,
        #[arg(long, env = "PSIONIC_PORT", default_value_t = 8791)]
        port: u16,
        /// Optional Bearer API key required on /mcp and /v1/* endpoints (required on non-loopback hosts).
        #[arg(long, env = "PSIONIC_SERVER_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Explicitly allow unauthenticated non-loopback binding (unsafe on public networks).
        #[arg(long, env = "PSIONIC_ALLOW_UNAUTHENTICATED", default_value_t = false)]
        allow_unauthenticated: bool,
    },
}

#[derive(Subcommand)]
enum StrategyAction {
    Save {
        #[arg(long)]
        name: String,
        #[arg(long)]
        when_to_use: String,
        #[arg(long)]
        recipe: String,
        #[arg(long)]
        scope: Option<String>,
    },
    List {
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    Hit {
        id: String,
    },
}

fn default_vault_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".psionic")
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let vault_dir = cli.vault.unwrap_or_else(default_vault_dir);

    if let Command::Setup { client, url } = cli.command {
        let abs_vault = if vault_dir.is_absolute() {
            vault_dir.clone()
        } else {
            std::env::current_dir()?.join(&vault_dir)
        };
        let out = setup::render_client_setup(
            &client,
            &abs_vault.to_string_lossy(),
            url.as_deref(),
        )?;
        println!("{out}");
        return Ok(());
    }

    let vault = LocalVault::open(&vault_dir)?;

    match cli.command {
        Command::Retain {
            content,
            ref_id,
            title,
            corpus,
            tags,
            date,
        } => {
            let out = vault.retain(RetainInput {
                content,
                ref_id,
                title,
                corpus,
                tags,
                date,
                metadata: None,
            })?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Recall {
            query,
            limit,
            max_tokens,
            corpus,
            tag,
            after,
            before,
        } => {
            let out = vault.recall(RecallInput {
                query,
                limit: Some(limit),
                max_tokens: Some(max_tokens),
                corpus,
                tag,
                after,
                before,
            })?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Search {
            query,
            corpus,
            tag,
            after,
            before,
            limit,
            offset,
        } => {
            let out = vault.search(SearchInput {
                query,
                corpus,
                tag,
                after,
                before,
                limit: Some(limit),
                offset: Some(offset),
            })?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Reflect {
            query,
            limit,
            max_tokens,
            corpus,
            tag,
        } => {
            let out = vault.reflect(ReflectInput {
                query,
                limit: Some(limit),
                max_tokens: Some(max_tokens),
                corpus,
                tag,
            })?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Forget { ref_or_id } => {
            let out = vault.forget(&ref_or_id)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Strategy { action } => match action {
            StrategyAction::Save {
                name,
                when_to_use,
                recipe,
                scope,
            } => {
                let out = vault.strategy_save(SaveStrategyRequest {
                    name,
                    when_to_use,
                    recipe,
                    scope,
                })?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
            StrategyAction::List { limit } => {
                let out = vault.strategy_list(limit)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
            StrategyAction::Hit { id } => {
                let recorded = vault.strategy_hit(&id)?;
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "id": id, "recorded": recorded }))?);
            }
        },
        Command::Usage => {
            let out = vault.usage()?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Command::Mcp => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            mcp::run_stdio_streams(&vault, BufReader::new(stdin.lock()), stdout.lock())?;
        }
        Command::Serve {
            host,
            port,
            api_key,
            allow_unauthenticated,
        } => {
            tracing_subscriber::fmt()
                .with_env_filter(
                    tracing_subscriber::EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
                )
                .init();
            http::serve(vault, &host, port, api_key, allow_unauthenticated).await?;
        }
        Command::Setup { .. } => unreachable!(),
    }

    Ok(())
}
