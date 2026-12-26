export const DEFAULT_BASE_URL = "https://cloud.psionic.sh";

function envGet(key) {
  return typeof process !== "undefined" && process.env ? process.env[key] : undefined;
}

export class PsionicError extends Error {
  constructor(status, code, message, details = {}) {
    super(message);
    this.name = "PsionicError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export class PsionicClient {
  #apiKey;
  #baseUrl;
  #fetch;
  #timeoutMs;

  constructor(options = {}) {
    const apiKey = options.apiKey ?? envGet("PSIONIC_API_KEY") ?? "";
    if (typeof apiKey !== "string" || !apiKey.trim()) {
      throw new PsionicError(
        401,
        "missing_api_key",
        "Set PSIONIC_API_KEY or pass { apiKey } to new PsionicClient(). Get a free key at https://cloud.psionic.sh (docs: https://psionic.sh/docs/)",
      );
    }
    this.#apiKey = apiKey.trim();
    this.#baseUrl = (options.baseUrl ?? envGet("PSIONIC_API_URL") ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.#fetch = options.fetch ?? globalThis.fetch;
    this.#timeoutMs = options.timeoutMs ?? 30_000;
  }

  get baseUrl() {
    return this.#baseUrl;
  }

  async #request(method, path, { body, query, auth = true } = {}) {
    const url = new URL(`${this.#baseUrl}${path}`);
    if (query) {
      for (const [k, v] of Object.entries(query)) {
        if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
      }
    }
    const headers = { accept: "application/json" };
    if (auth) headers.authorization = `Bearer ${this.#apiKey}`;
    if (body !== undefined) headers["content-type"] = "application/json";

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.#timeoutMs);
    let res;
    let raw;
    try {
      res = await this.#fetch(url.toString(), {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
      });
      raw = await res.text();
    } catch (err) {
      throw new PsionicError(0, "network_error", `Failed to reach ${url.origin}: ${err?.message ?? String(err)}`);
    } finally {
      clearTimeout(timer);
    }

    let parsed;
    try {
      parsed = raw ? JSON.parse(raw) : null;
    } catch {
      parsed = raw;
    }
    if (!res.ok) {
      const errObj =
        parsed && typeof parsed === "object" && parsed.error && typeof parsed.error === "object" ? parsed.error : {};
      throw new PsionicError(
        res.status,
        typeof errObj.code === "string" ? errObj.code : `http_${res.status}`,
        typeof errObj.message === "string"
          ? errObj.message
          : typeof parsed === "string" && parsed
            ? parsed
            : `HTTP ${res.status}`,
        errObj,
      );
    }
    return parsed;
  }

  health() {
    return this.#request("GET", "/v1/health", { auth: false });
  }

  serverCard() {
    return this.#request("GET", "/.well-known/mcp/server-card.json", { auth: false });
  }

  retain(input) {
    return this.#request("POST", "/v1/retain", { body: input });
  }

  recall(input) {
    return this.#request("POST", "/v1/recall", { body: input });
  }

  search(input = {}) {
    return this.#request("POST", "/v1/search", { body: input });
  }

  listMemories(filters = {}) {
    return this.#request("GET", "/v1/memories", { query: filters });
  }

  reflect(input) {
    return this.#request("POST", "/v1/reflect", { body: input });
  }

  forget(ref) {
    return this.#request("DELETE", `/v1/memories/${encodeURIComponent(ref)}`);
  }

  saveStrategy(input) {
    return this.#request("POST", "/v1/strategies", { body: input });
  }

  listStrategies() {
    return this.#request("GET", "/v1/strategies");
  }

  hitStrategy(id) {
    return this.#request("POST", `/v1/strategies/${encodeURIComponent(id)}/hit`);
  }

  usage() {
    return this.#request("GET", "/v1/usage");
  }
}

export function createClient(options) {
  return new PsionicClient(options);
}
