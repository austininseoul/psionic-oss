// Evaluated once per VM, before any other code. Turns share this realm and may rewrite every
// prototype, so nothing below may look up a builtin after setup. `native` and the returned
// object stay inside this closure and the host.
(native) => {
  "use strict";
  const { stringify } = JSON;
  const { freeze, create, getPrototypeOf } = Object;
  const { defineProperty } = Reflect;
  const PromiseCtor = Promise;
  const ErrorCtor = Error;
  const StringCtor = String;
  const MapCtor = Map;
  const SetCtor = Set;
  const objectProto = Object.prototype;
  const arrayProto = Array.prototype;
  const uncurry = (method) => Function.prototype.call.bind(method);
  const wellFormed = uncurry(String.prototype.toWellFormed);
  const trimEnd = uncurry(String.prototype.trimEnd);
  const push = uncurry(arrayProto.push);
  const mapForEach = uncurry(Map.prototype.forEach);
  const setForEach = uncurry(Set.prototype.forEach);
  const { call, print } = native;
  const invoke = (op, ...args) => call(op, stringify(args));

  // Turns must not compile code, nor schedule callbacks from the garbage collector.
  for (const fn of [() => {}, async () => {}, function* () {}, async function* () {}]) {
    delete getPrototypeOf(fn).constructor;
  }
  for (const name of ["eval", "Function", "FinalizationRegistry", "WeakRef"]) {
    delete globalThis[name];
  }
  // It would hand turns the functions of this closure through call sites.
  defineProperty(ErrorCtor, "prepareStackTrace", {
    value: undefined,
    writable: false,
    configurable: false,
  });
  // `toJSON` on a shared prototype would rewrite host arguments. The setter keeps ordinary
  // assignment on other objects working. The vendored QuickJS ignores a shared `then`.
  for (const proto of [objectProto, arrayProto]) {
    defineProperty(proto, "toJSON", {
      get: () => undefined,
      set(value) {
        if (this === objectProto || this === arrayProto) return;
        defineProperty(this, "toJSON", {
          __proto__: null,
          value,
          writable: true,
          enumerable: true,
          configurable: true,
        });
      },
      configurable: false,
    });
  }

  // JSON, plus the values JSON drops: Map, Set, BigInt, Error and cycles.
  const toText = (root) => {
    let open = null;
    return stringify(root, function (_key, value) {
      if (typeof value === "bigint") return StringCtor(value) + "n";
      if (typeof value !== "object" || value === null) return value;
      while (open && open.holder !== this) open = open.parent;
      for (let node = open; node; node = node.parent) {
        if (node.source === value) return "[Circular]";
      }
      let holder = value;
      if (value instanceof MapCtor) {
        const entries = [];
        mapForEach(value, (item, key) => push(entries, [key, item]));
        holder = { Map: entries };
      } else if (value instanceof SetCtor) {
        const items = [];
        setForEach(value, (item) => push(items, item));
        holder = { Set: items };
      } else if (value instanceof ErrorCtor) {
        return StringCtor(value);
      }
      open = { __proto__: null, source: value, holder, parent: open };
      return holder;
    });
  };

  const formatRaw = (value) => {
    if (typeof value === "string") return value;
    if (typeof value !== "object" || value === null) return StringCtor(value);
    try {
      if (value instanceof ErrorCtor) {
        const stack = value.stack ? "\n" + trimEnd(StringCtor(value.stack)) : "";
        return StringCtor(value) + stack;
      }
      return toText(value) ?? StringCtor(value);
    } catch (error) {
      return "[unprintable: " + StringCtor(error) + "]";
    }
  };
  const format = (value) => wellFormed(formatRaw(value));

  let nextId = 0;
  let pending = create(null);
  const expose = (name, methods) => {
    for (const key in methods) freeze(methods[key]);
    defineProperty(globalThis, name, { value: freeze(methods), enumerable: true });
  };

  expose("memory", {
    query: (sql, opts) => invoke("query", sql, opts),
    search: (query, opts) => invoke("search", query, opts),
    read: (sessionId, seq, opts) => invoke("read", sessionId, seq, opts),
  });
  expose("infer", {
    run: (prompt, opts) =>
      new PromiseCtor((resolve, reject) => {
        const id = nextId++;
        invoke("infer", id, prompt, opts);
        pending[id] = { __proto__: null, resolve, reject };
      }),
    remaining: () => invoke("remaining"),
  });
  expose("strategies", {
    save: (strategy) => invoke("save", strategy),
    list: () => invoke("list"),
  });
  const log = (...args) => {
    let line = "";
    for (let i = 0; i < args.length; i++) line += (i ? " " : "") + format(args[i]);
    print(line);
  };
  expose("console", { log, info: log, debug: log, warn: log, error: log, table: log });
  globalThis.state = {};

  return {
    __proto__: null,
    main: undefined,
    format,
    settle: (id, ok, value) => {
      const entry = pending[id];
      delete pending[id];
      if (entry) ok ? entry.resolve(value) : entry.reject(new ErrorCtor(value));
    },
    reset: () => {
      pending = create(null);
    },
  };
};
