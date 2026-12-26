// Built-in helper library, evaluated once at session start.
globalThis.lib = (() => {
  const session = (r) => r.sessionId ?? r.session_id;

  // Runs every phrasing, merges duplicates, ranks rows found by several phrasings first.
  function multiSearch(queries, opts = {}) {
    const found = new Map();
    for (const query of [].concat(queries)) {
      for (const hit of memory.search(query, opts)) {
        const key = `${hit.kind}:${hit.id}`;
        const seen = found.get(key);
        if (seen) {
          seen.score += hit.score;
          seen.matched += 1;
        } else {
          found.set(key, { ...hit, matched: 1 });
        }
      }
    }
    return [...found.values()].sort((a, b) => b.score - a.score);
  }

  // Newest `limit` messages containing `term` literally, returned oldest first.
  function timeline(term, { limit = 100 } = {}) {
    const like = `%${String(term).replace(/[\\%_]/g, "\\$&")}%`;
    const { rows } = memory.query(
      "SELECT id, session_id AS sessionId, seq, ts, role, text FROM entries " +
        "WHERE text LIKE ? ESCAPE '\\' ORDER BY ts DESC, session_id DESC, seq DESC LIMIT ?",
      { params: [like, limit] },
    );
    return rows.reverse();
  }

  // Message hits plus their neighbours, deduplicated, in conversation order. Doc hits are skipped.
  function context(hits, { before = 2, after = 2 } = {}) {
    const found = new Map();
    for (const hit of hits) {
      const id = session(hit);
      if (id == null || hit.seq == null) continue;
      for (const row of memory.read(id, hit.seq, { before, after })) {
        found.set(JSON.stringify([id, row.seq]), { ...row, sessionId: id });
      }
    }
    const order = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
    return [...found.values()].sort(
      (a, b) => order(a.ts, b.ts) || order(a.sessionId, b.sessionId) || a.seq - b.seq,
    );
  }

  // One `[ts session#seq] text` line per row.
  function compact(rows, maxChars = 600) {
    return rows
      .map((r) => {
        const where = session(r) == null ? r.path : `${session(r)}#${r.seq}`;
        const text = String(r.text ?? "").replace(/\s+/g, " ").trim();
        const cut = text.length > maxChars ? `${text.slice(0, maxChars)}…` : text;
        return `[${r.ts ?? ""} ${where}] ${cut}`;
      })
      .join("\n");
  }

  return Object.freeze({ multiSearch, timeline, context, compact });
})();
