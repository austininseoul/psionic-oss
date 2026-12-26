export const DEFAULT_CLOUD_URL = "https://cloud.psionic.sh";
export const PKG_VERSION = "0.2.0";
const MAX_BUFFER_BYTES = 4 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS = 30_000;

function envGet(key) {
  return typeof process !== "undefined" && process.env ? process.env[key] : undefined;
}

function rpcError(id, code, message, data) {
  return {
    jsonrpc: "2.0",
    id: id === undefined ? null : id,
    error: data === undefined ? { code, message } : { code, message, data },
  };
}

export function buildClientConfig(client, options = {}) {
  const baseUrl = (options.baseUrl ?? DEFAULT_CLOUD_URL).replace(/\/+$/, "");
  const mcpUrl = `${baseUrl}/mcp`;
  const stdio = Boolean(options.stdio);
  const local = Boolean(options.local);
  const vault = options.vault || "~/.psionic";
  const localBin = options.localBin || "psionic";

  const shQuote = (s) => (/^[A-Za-z0-9/.~_:-]+$/.test(s) ? s : `'${String(s).replace(/'/g, `'"'"'`)}'`);
  if (local) {
    switch (client) {
      case "claude-code":
        return `claude mcp add psionic -- ${shQuote(localBin)} --vault ${shQuote(vault)} mcp`;
      case "codex":
        return `codex mcp add psionic -- ${shQuote(localBin)} --vault ${shQuote(vault)} mcp`;
      case "cursor":
      case "antigravity":
      case "claude-desktop":
        return JSON.stringify(
          { mcpServers: { psionic: { command: localBin, args: ["--vault", vault, "mcp"] } } },
          null,
          2,
        );
      default:
        throw new Error(`Unsupported client "${client}". Choose: claude-code, cursor, codex, antigravity, claude-desktop.`);
    }
  }

  if (stdio) {
    const server = {
      command: "npx",
      args: ["-y", "psionic-mcp"],
      env: { PSIONIC_API_KEY: "${env:PSIONIC_API_KEY}" },
    };
    if (client === "claude-desktop") {
      return JSON.stringify(
        { mcpServers: { psionic: { command: "npx", args: ["-y", "psionic-mcp"], env: { PSIONIC_API_KEY: "psn_live_YOUR_KEY" } } } },
        null,
        2,
      );
    }
    return JSON.stringify({ mcpServers: { psionic: server } }, null, 2);
  }

  switch (client) {
    case "claude-code":
      return `claude mcp add --transport http psionic ${shQuote(mcpUrl)} --header "Authorization: Bearer $PSIONIC_API_KEY"`;
    case "codex":
      return `codex mcp add psionic --url ${shQuote(mcpUrl)} --bearer-token-env-var PSIONIC_API_KEY`;
    case "cursor":
      return JSON.stringify(
        { mcpServers: { psionic: { url: mcpUrl, headers: { Authorization: "Bearer ${env:PSIONIC_API_KEY}" } } } },
        null,
        2,
      );
    case "antigravity":
      return JSON.stringify(
        { mcpServers: { psionic: { serverUrl: mcpUrl, headers: { Authorization: "Bearer psn_live_YOUR_KEY" } } } },
        null,
        2,
      );
    case "claude-desktop":
      return JSON.stringify(
        { mcpServers: { psionic: { command: "npx", args: ["-y", "psionic-mcp"], env: { PSIONIC_API_KEY: "psn_live_YOUR_KEY" } } } },
        null,
        2,
      );
    default:
      throw new Error(`Unsupported client "${client}". Choose: claude-code, cursor, codex, antigravity, claude-desktop.`);
  }
}

export async function forwardMcpMessage(message, options = {}) {
  const apiKey = (options.apiKey ?? envGet("PSIONIC_API_KEY") ?? "").trim();
  const baseUrl = (options.baseUrl ?? envGet("PSIONIC_API_URL") ?? DEFAULT_CLOUD_URL).replace(/\/+$/, "");
  const fetchImpl = options.fetch ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const isNotification =
    message && typeof message === "object" && !Array.isArray(message) && !Object.hasOwn(message, "id");

  if (!apiKey) {
    if (isNotification) return null;
    return rpcError(
      message?.id,
      -32001,
      "Missing PSIONIC_API_KEY. Set PSIONIC_API_KEY=psn_live_... after creating a free key at https://cloud.psionic.sh (docs: https://psionic.sh/docs/)",
    );
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res;
  let text;
  try {
    res = await fetchImpl(`${baseUrl}/mcp`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${apiKey}`,
        "content-type": "application/json",
        accept: "application/json, text/event-stream",
        "mcp-protocol-version": options.protocolVersion ?? "2025-06-18",
      },
      body: JSON.stringify(message),
      signal: controller.signal,
    });
    if (res.status === 202) return null;
    text = await res.text();
  } catch (err) {
    if (isNotification) return null;
    return rpcError(message?.id, -32002, `Could not connect to ${baseUrl}/mcp: ${err?.message ?? String(err)}`);
  } finally {
    clearTimeout(timer);
  }

  if (!text.trim()) {
    return isNotification ? null : rpcError(message?.id, -32603, `Empty HTTP ${res.status} response from ${baseUrl}/mcp`);
  }

  try {
    const parsed = JSON.parse(text);
    const isObj = parsed !== null && typeof parsed === "object" && !Array.isArray(parsed);
    const isJsonRpc =
      isObj &&
      parsed.jsonrpc === "2.0" &&
      (Object.hasOwn(parsed, "error") || Object.hasOwn(parsed, "result"));
    if (isJsonRpc) return parsed;
    if (!res.ok) {
      const msg =
        isObj && parsed.error && typeof parsed.error === "object" && typeof parsed.error.message === "string"
          ? parsed.error.message
          : `HTTP ${res.status} from ${baseUrl}/mcp`;
      return isNotification ? null : rpcError(message?.id, -32001, msg, parsed);
    }
    return isNotification ? null : rpcError(message?.id, -32603, `Invalid JSON-RPC response from ${baseUrl}/mcp`, parsed);
  } catch {
    return isNotification ? null : rpcError(message?.id, -32603, `Non-JSON HTTP ${res.status} from ${baseUrl}/mcp`);
  }
}

export async function runDoctor(options = {}) {
  const baseUrl = (options.baseUrl ?? envGet("PSIONIC_API_URL") ?? DEFAULT_CLOUD_URL).replace(/\/+$/, "");
  const apiKey = (options.apiKey ?? envGet("PSIONIC_API_KEY") ?? "").trim();
  const fetchImpl = options.fetch ?? globalThis.fetch;

  const report = {
    baseUrl,
    health: null,
    serverCard: null,
    authenticated: false,
    protocolVersion: null,
    tools: [],
    prompts: [],
    resources: [],
    warnings: [],
    errors: [],
  };

  try {
    const h = await fetchImpl(`${baseUrl}/health`, { signal: AbortSignal.timeout(15_000) });
    report.health = { status: h.status, ok: h.ok, body: await h.json() };
    if (!h.ok) report.errors.push(`health returned HTTP ${h.status}`);
  } catch (err) {
    report.errors.push(`health check failed: ${err?.message ?? String(err)}`);
  }

  try {
    const c = await fetchImpl(`${baseUrl}/.well-known/mcp/server-card.json`, { signal: AbortSignal.timeout(15_000) });
    const body = await c.json();
    report.serverCard = {
      status: c.status,
      ok: c.ok,
      server: body?.serverInfo ?? null,
      toolCount: Array.isArray(body?.tools) ? body.tools.length : 0,
      promptCount: Array.isArray(body?.prompts) ? body.prompts.length : 0,
      resourceCount: Array.isArray(body?.resources) ? body.resources.length : 0,
    };
    if (!c.ok) report.errors.push(`server-card returned HTTP ${c.status}`);
  } catch (err) {
    report.errors.push(`server-card check failed: ${err?.message ?? String(err)}`);
  }

  if (!apiKey) {
    report.warnings.push("PSIONIC_API_KEY is unset; skipped authenticated initialize/tools checks.");
    return report;
  }

  const init = await forwardMcpMessage(
    { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18" } },
    { apiKey, baseUrl, fetch: fetchImpl },
  );
  if (init?.error) {
    report.errors.push(`initialize failed: ${init.error.message}`);
    return report;
  }
  const proto = typeof init?.result?.protocolVersion === "string" ? init.result.protocolVersion : "2025-06-18";
  report.authenticated = true;
  report.protocolVersion = proto;

  const list = await forwardMcpMessage(
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    { apiKey, baseUrl, fetch: fetchImpl, protocolVersion: proto },
  );
  if (list?.error) report.errors.push(`tools/list failed: ${list.error.message}`);
  else report.tools = Array.isArray(list?.result?.tools) ? list.result.tools.map((t) => t.name) : [];

  const prompts = await forwardMcpMessage(
    { jsonrpc: "2.0", id: 3, method: "prompts/list", params: {} },
    { apiKey, baseUrl, fetch: fetchImpl, protocolVersion: proto },
  );
  if (prompts?.error) report.errors.push(`prompts/list failed: ${prompts.error.message}`);
  else report.prompts = Array.isArray(prompts?.result?.prompts) ? prompts.result.prompts.map((p) => p.name) : [];

  const resources = await forwardMcpMessage(
    { jsonrpc: "2.0", id: 4, method: "resources/list", params: {} },
    { apiKey, baseUrl, fetch: fetchImpl, protocolVersion: proto },
  );
  if (resources?.error) report.errors.push(`resources/list failed: ${resources.error.message}`);
  else report.resources = Array.isArray(resources?.result?.resources) ? resources.result.resources.map((r) => r.uri) : [];

  return report;
}

export function runStdioBridge({ input = process.stdin, output = process.stdout, ...options } = {}) {
  let buffer = "";
  let discarding = false;
  let chain = Promise.resolve();
  let negotiatedProtocolVersion = options.protocolVersion ?? "2025-06-18";

  const safeWrite = (payload) => {
    try {
      output.write(`${JSON.stringify(payload)}\n`);
    } catch {
      // Avoid poisoning the promise chain if stdout closes (e.g. EPIPE)
    }
  };

  const handleLine = async (rawLine) => {
    const line = rawLine.trim();
    if (!line) return;
    let message;
    try {
      message = JSON.parse(line);
    } catch {
      safeWrite(rpcError(null, -32700, "Parse error"));
      return;
    }
    const reply = await forwardMcpMessage(message, { ...options, protocolVersion: negotiatedProtocolVersion });
    if (message?.method === "initialize" && typeof reply?.result?.protocolVersion === "string") {
      negotiatedProtocolVersion = reply.result.protocolVersion;
    }
    if (reply !== null) safeWrite(reply);
  };

  input.setEncoding("utf8");
  input.on("data", (chunk) => {
    buffer += chunk;
    while (true) {
      const nl = buffer.indexOf("\n");
      if (nl === -1) {
        if (buffer.length > MAX_BUFFER_BYTES) {
          buffer = "";
          if (!discarding) {
            discarding = true;
            safeWrite(rpcError(null, -32600, "Message exceeds 4 MB line limit"));
          }
        }
        break;
      }
      const line = buffer.slice(0, nl);
      buffer = buffer.slice(nl + 1);
      if (discarding) {
        discarding = false;
        continue;
      }
      if (line.length > MAX_BUFFER_BYTES) {
        safeWrite(rpcError(null, -32600, "Message exceeds 4 MB line limit"));
        continue;
      }
      chain = chain.then(() => handleLine(line)).catch(() => {});
    }
  });

  return new Promise((resolve) => {
    input.on("end", async () => {
      if (!discarding && buffer.trim()) {
        const last = buffer;
        buffer = "";
        chain = chain.then(() => handleLine(last)).catch(() => {});
      }
      await chain;
      resolve();
    });
  });
}
