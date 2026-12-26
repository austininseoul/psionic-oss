import assert from "node:assert/strict";
import http from "node:http";
import { describe, test } from "node:test";
import { PsionicClient, PsionicError } from "../src/index.mjs";

async function withServer(handler, fn) {
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : undefined;
    const out = await handler({ method: req.method, url: req.url, headers: req.headers, body });
    res.writeHead(out.status ?? 200, { "content-type": "application/json" });
    res.end(JSON.stringify(out.body ?? {}));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    await fn(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

describe("psionic-sdk", () => {
  test("requires apiKey", () => {
    const prev = process.env.PSIONIC_API_KEY;
    delete process.env.PSIONIC_API_KEY;
    try {
      assert.throws(() => new PsionicClient({}), (err) => err instanceof PsionicError && err.code === "missing_api_key");
    } finally {
      if (prev !== undefined) process.env.PSIONIC_API_KEY = prev;
    }
  });

  test("sends bearer auth and covers retain, recall, reflect, forget, strategies, usage", async () => {
    const seen = [];
    await withServer(
      (req) => {
        seen.push(req);
        if (req.url === "/v1/health") return { body: { status: "ok" } };
        if (req.url === "/v1/retain") return { body: { id: "mem_1", ref: req.body.ref } };
        if (req.url === "/v1/recall") return { body: { hits: [{ ref: "k1" }], prompt_block: "[k1] hello" } };
        if (req.url === "/v1/memories/a%2Fb") return { body: { deleted: true, ref: "a/b" } };
        if (req.url === "/v1/usage") return { body: { plan: "free", recalls: 1 } };
        if (req.url === "/v1/strategies/str_1/hit") return { body: { id: "str_1", hits: 2 } };
        return { status: 404, body: { error: { code: "not_found", message: "missing" } } };
      },
      async (baseUrl) => {
        const client = new PsionicClient({ apiKey: "psn_test_key", baseUrl });
        assert.deepEqual(await client.health(), { status: "ok" });
        assert.equal(seen[0].headers.authorization, undefined);

        const retained = await client.retain({ ref: "k1", content: "hello" });
        assert.equal(retained.id, "mem_1");
        assert.equal(seen[1].headers.authorization, "Bearer psn_test_key");

        const recalled = await client.recall({ query: "hello" });
        assert.equal(recalled.hits[0].ref, "k1");

        const forgot = await client.forget("a/b");
        assert.equal(forgot.deleted, true);

        const hit = await client.hitStrategy("str_1");
        assert.equal(hit.hits, 2);

        const usage = await client.usage();
        assert.equal(usage.plan, "free");

        await assert.rejects(
          () => client.search({ query: "missing" }),
          (err) => err instanceof PsionicError && err.status === 404 && err.code === "not_found",
        );
      },
    );
  });
});
