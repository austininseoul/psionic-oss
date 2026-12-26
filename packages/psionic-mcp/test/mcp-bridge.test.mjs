import assert from "node:assert/strict";
import http from "node:http";
import { PassThrough } from "node:stream";
import { describe, test } from "node:test";
import { buildClientConfig, forwardMcpMessage, runDoctor, runStdioBridge } from "../src/bridge.mjs";

async function withMockCloud(fn) {
  const seen = [];
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const raw = Buffer.concat(chunks).toString("utf8");
    const body = raw ? JSON.parse(raw) : null;
    seen.push({ method: req.method, url: req.url, headers: req.headers, body });

    if (req.url === "/health") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ status: "ok" }));
      return;
    }
    if (req.url === "/.well-known/mcp/server-card.json") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          serverInfo: { name: "psionic-cloud", version: "0.2.0" },
          tools: [{ name: "psionic_recall" }],
          prompts: [{ name: "recall_before_answer" }],
          resources: [{ uri: "psionic://vault/usage" }],
        }),
      );
      return;
    }
    if (req.url === "/mcp") {
      if (req.headers.authorization !== "Bearer psn_test_ok") {
        res.writeHead(401, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { code: "unauthorized", message: "bad key" } }));
        return;
      }
      if (!Object.hasOwn(body, "id")) {
        res.writeHead(202);
        res.end();
        return;
      }
      if (body.method === "initialize") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { protocolVersion: "2025-06-18" } }));
        return;
      }
      if (body.method === "tools/list") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { tools: [{ name: "psionic_retain" }, { name: "psionic_recall" }] } }));
        return;
      }
      if (body.method === "prompts/list") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { prompts: [{ name: "recall_before_answer" }] } }));
        return;
      }
      if (body.method === "resources/list") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { resources: [{ uri: "psionic://vault/usage" }] } }));
        return;
      }
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    await fn(`http://127.0.0.1:${port}`, seen);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

describe("psionic-mcp", () => {
  test("generates configs for all five clients", () => {
    assert.match(buildClientConfig("claude-code"), /claude mcp add --transport http psionic/);
    assert.match(buildClientConfig("codex"), /codex mcp add psionic/);
    assert.match(buildClientConfig("cursor"), /mcpServers/);
    assert.match(buildClientConfig("antigravity"), /serverUrl/);
    assert.match(buildClientConfig("claude-desktop"), /psionic-mcp/);
    assert.match(buildClientConfig("cursor", { stdio: true }), /psionic-mcp/);
    assert.match(buildClientConfig("claude-code", { local: true, vault: "/tmp/v" }), /psionic --vault \/tmp\/v mcp/);
    assert.match(buildClientConfig("codex", { local: true, vault: "/tmp/v" }), /psionic --vault \/tmp\/v mcp/);
    assert.match(buildClientConfig("cursor", { local: true, vault: "/tmp/v" }), /"command": "psionic"/);
  });

  test("returns actionable JSON-RPC error when API key is missing", async () => {
    const reply = await forwardMcpMessage({ jsonrpc: "2.0", id: 7, method: "initialize" }, { apiKey: "" });
    assert.equal(reply.id, 7);
    assert.equal(reply.error.code, -32001);
    assert.match(reply.error.message, /PSIONIC_API_KEY/);
  });

  test("proxies stdio requests, ignores 202 notifications, and passes doctor", async () => {
    await withMockCloud(async (baseUrl, seen) => {
      const input = new PassThrough();
      const output = new PassThrough();
      let outText = "";
      output.on("data", (chunk) => {
        outText += chunk.toString("utf8");
      });

      const done = runStdioBridge({ input, output, apiKey: "psn_test_ok", baseUrl });
      input.write(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }) + "\n");
      input.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
      input.write(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} }) + "\n");
      input.write("not-json\n");
      input.end();
      await done;

      const lines = outText.trim().split("\n").map((l) => JSON.parse(l));
      assert.equal(lines.length, 3);
      assert.equal(lines[0].result.protocolVersion, "2025-06-18");
      assert.equal(lines[1].result.tools.length, 2);
      assert.equal(lines[2].error.code, -32700);

      const doctor = await runDoctor({ apiKey: "psn_test_ok", baseUrl });
      assert.equal(doctor.health.ok, true);
      assert.equal(doctor.serverCard.ok, true);
      assert.equal(doctor.authenticated, true);
      assert.deepEqual(doctor.tools, ["psionic_retain", "psionic_recall"]);
      assert.equal(doctor.errors.length, 0);
      const mcpPost = seen.find((s) => s.url === "/mcp");
      assert.match(mcpPost.headers.accept || "", /text\/event-stream/);
    });
  });

  test("wraps non-JSON-RPC HTTP 401, 400, and JSON null error responses into JSON-RPC errors and caps 4 MB lines", async () => {
    const fakeFetch = (status, body) => async () =>
      new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

    const r401 = await forwardMcpMessage(
      { jsonrpc: "2.0", id: 41, method: "initialize" },
      { apiKey: "bad", fetch: fakeFetch(401, { error: { code: "unauthorized", message: "Invalid key." } }) },
    );
    assert.equal(r401.jsonrpc, "2.0");
    assert.equal(r401.id, 41);
    assert.equal(r401.error.code, -32001);
    assert.equal(r401.error.message, "Invalid key.");

    const r400 = await forwardMcpMessage(
      { jsonrpc: "2.0", id: 42, method: "ping" },
      { apiKey: "ok", fetch: fakeFetch(400, { error: { code: "unsupported_protocol_version", message: "Unsupported version" } }) },
    );
    assert.equal(r400.jsonrpc, "2.0");
    assert.equal(r400.id, 42);
    assert.equal(r400.error.code, -32001);
    assert.equal(r400.error.message, "Unsupported version");

    const rNull = await forwardMcpMessage(
      { jsonrpc: "2.0", id: 43, method: "ping" },
      { apiKey: "ok", fetch: fakeFetch(500, null) },
    );
    assert.equal(rNull.jsonrpc, "2.0");
    assert.equal(rNull.id, 43);
    assert.equal(rNull.error.code, -32001);
    assert.match(rNull.error.message, /HTTP 500/);

    const input = new PassThrough();
    const output = new PassThrough();
    let outText = "";
    output.on("data", (c) => (outText += c.toString("utf8")));
    const done = runStdioBridge({ input, output, apiKey: "ok", fetch: fakeFetch(200, { jsonrpc: "2.0", id: 1, result: {} }) });
    input.write("x".repeat(4 * 1024 * 1024 + 32) + "\n");
    input.end();
    await done;
    const msg = JSON.parse(outText.trim());
    assert.equal(msg.error.code, -32600);
    assert.match(msg.error.message, /4 MB/);

    const inputEof = new PassThrough();
    const outputEof = new PassThrough();
    let eofOut = "";
    outputEof.on("data", (c) => (eofOut += c.toString("utf8")));
    const doneEof = runStdioBridge({ input: inputEof, output: outputEof, apiKey: "ok", fetch: fakeFetch(200, { jsonrpc: "2.0", id: 1, result: {} }) });
    inputEof.write("a".repeat(4 * 1024 * 1024 + 10));
    inputEof.write("trailing-without-newline");
    inputEof.end();
    await doneEof;
    const eofLines = eofOut.trim().split("\n").map((l) => JSON.parse(l));
    assert.equal(eofLines.length, 1);
    assert.equal(eofLines[0].error.code, -32600);
  });
});
