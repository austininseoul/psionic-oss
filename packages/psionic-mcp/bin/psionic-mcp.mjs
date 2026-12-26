#!/usr/bin/env node
import { spawn } from "node:child_process";
import { buildClientConfig, DEFAULT_CLOUD_URL, PKG_VERSION, runDoctor, runStdioBridge } from "../src/bridge.mjs";

const args = process.argv.slice(2);
const cmd = args[0];

function flagValue(name) {
  const idx = args.indexOf(name);
  if (idx === -1) return undefined;
  const val = args[idx + 1];
  if (!val || val.startsWith("--")) {
    throw new Error(`Flag ${name} requires a value`);
  }
  return val;
}

function usage() {
  console.log(`psionic-mcp v${PKG_VERSION} — MCP server for Psionic long-term AI agent memory

Usage:
  psionic-mcp                           Run stdio MCP bridge to Psionic Cloud (uses PSIONIC_API_KEY)
  psionic-mcp --local [--vault <dir>]   Delegate stdio MCP to local \`psionic\` binary on PATH
  psionic-mcp --local-bin <bin> [--vault <dir>]
                                        Delegate stdio MCP to a specific local psionic Rust binary
  psionic-mcp doctor [--url <origin>]   Verify /health, server-card, and live MCP auth
  psionic-mcp config <client> [--stdio | --local --vault <dir>] [--url <origin>]
                                        Print copy-paste config for:
                                        claude-code | cursor | codex | antigravity | claude-desktop
  psionic-mcp --version                 Print package version
  psionic-mcp --help                    Print this help

Environment:
  PSIONIC_API_KEY    Psionic Cloud API key (psn_live_...)
  PSIONIC_API_URL    Optional custom Cloud or self-hosted HTTP origin (default: ${DEFAULT_CLOUD_URL})
  PSIONIC_LOCAL_BIN  Optional path to local \`psionic\` Rust binary`);
}

if (cmd === "--help" || cmd === "-h" || cmd === "help") {
  usage();
  process.exit(0);
}

if (cmd === "--version" || cmd === "-v") {
  console.log(PKG_VERSION);
  process.exit(0);
}

if (cmd === "config") {
  const client = args[1];
  if (!client) {
    console.error("Missing client name. Choose: claude-code, cursor, codex, antigravity, claude-desktop.");
    process.exit(2);
  }
  console.log(
    buildClientConfig(client, {
      stdio: args.includes("--stdio"),
      local: args.includes("--local"),
      vault: flagValue("--vault"),
      localBin: flagValue("--local-bin"),
      baseUrl: flagValue("--url"),
    }),
  );
  process.exit(0);
}

if (cmd === "doctor") {
  const report = await runDoctor({ baseUrl: flagValue("--url") });
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.errors.length === 0 && report.health?.ok && report.serverCard?.ok ? 0 : 1);
}

const localBin = flagValue("--local-bin") || (args.includes("--local") ? "psionic" : process.env.PSIONIC_LOCAL_BIN);
if (localBin) {
  const vault = flagValue("--vault");
  const vaultArgs = vault ? ["--vault", vault] : [];
  const child = spawn(localBin, [...vaultArgs, "mcp"], { stdio: "inherit" });
  child.on("error", (err) => {
    console.error(`Failed to launch local psionic binary "${localBin}": ${err.message}`);
    process.exit(1);
  });
  child.on("exit", (code) => process.exit(code ?? 1));
} else {
  await runStdioBridge({ baseUrl: flagValue("--url") });
}
