#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};

use futures::future::BoxFuture;
use psionic_rlm::{
    Limits, Result, RlmError, SubModelProvider, SubModelReply, SubModelRequest, TurnOutput, Usage,
    assets::Assets,
    engine::{RlmSession, SessionConfig},
};
use serde_json::json;

#[derive(Default)]
struct Fake {
    delay: Duration,
    calls: AtomicUsize,
    live: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

struct Live(Arc<AtomicUsize>);
impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

impl SubModelProvider for Fake {
    fn run(&self, request: SubModelRequest) -> BoxFuture<'static, Result<SubModelReply>> {
        self.calls.fetch_add(1, SeqCst);
        let (delay, live, peak) = (self.delay, self.live.clone(), self.peak.clone());
        Box::pin(async move {
            peak.fetch_max(live.fetch_add(1, SeqCst) + 1, SeqCst);
            let _live = Live(live);
            tokio::time::sleep(delay).await;
            match request.prompt.as_str() {
                "fail" => return Err(RlmError::Infer("upstream said no".into())),
                "panic" => panic!("provider bug"),
                _ => {}
            }
            Ok(SubModelReply {
                json: (request.json || request.schema.is_some()).then(|| json!({"ok": true})),
                text: format!("re:{}", request.prompt),
                usage: Usage {
                    input_tokens: 1,
                    output_tokens: 2,
                    ..Usage::default()
                },
            })
        })
    }
}

struct Rig {
    session: RlmSession,
    fake: Arc<Fake>,
    _dir: tempfile::TempDir,
}

impl Rig {
    fn new(limits: Limits, delay_ms: u64) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let fake = Arc::new(Fake {
            delay: Duration::from_millis(delay_ms),
            ..Fake::default()
        });
        let assets = Assets::load(
            std::env::var_os("PSIONIC_RLM_ASSETS")
                .as_deref()
                .map(Path::new),
        )
        .unwrap();
        let session = RlmSession::new(SessionConfig {
            db_path: dir.path().join("m.db"),
            scopes: vec!["s".into()],
            write_scope: "s".into(),
            session_id: "sess".into(),
            limits,
            weights: Default::default(),
            provider: fake.clone(),
            helpers_js: assets.helpers_js,
            archive: None,
        })
        .unwrap();
        Self {
            session,
            fake,
            _dir: dir,
        }
    }

    async fn run(&mut self, code: &str) -> TurnOutput {
        self.session.eval(code).await
    }

    async fn ok(&mut self, code: &str) -> String {
        let out = self.run(code).await;
        assert_eq!(out.error, None, "{code}");
        out.output
    }

    async fn err(&mut self, code: &str) -> String {
        self.run(code)
            .await
            .error
            .unwrap_or_else(|| panic!("no error: {code}"))
    }
}

fn short() -> Limits {
    Limits {
        turn_timeout: Duration::from_millis(300),
        total_timeout: Duration::from_secs(3),
        ..Limits::default()
    }
}

#[test]
fn default_limits() {
    let limits = Limits::default();
    assert_eq!(limits.heap_bytes, 64 * 1024 * 1024);
    assert_eq!(limits.turn_timeout, Duration::from_secs(15));
    assert_eq!(limits.total_timeout, Duration::from_secs(60));
}

#[tokio::test]
async fn output_and_helpers() {
    let mut rig = Rig::new(Limits::default(), 0);
    assert_eq!(
        rig.ok("console.log('a', {b: 1}); return [1, 'x'] // tail")
            .await,
        "a {\"b\":1}\n[1,\"x\"]"
    );
    assert_eq!(rig.ok("return 'raw'").await, "raw");
    assert_eq!(rig.ok("1").await, "");
    assert_eq!(
        rig.ok("return await Promise.resolve(typeof lib)").await,
        "object"
    );
    assert!(
        rig.err("throw new TypeError('boom')")
            .await
            .contains("TypeError: boom")
    );
    assert!(rig.err("return (").await.contains("SyntaxError"));
    let out = rig
        .ok("for (let i = 0; i < 100; i++) console.log('y'.repeat(1e5))")
        .await;
    assert!(out.chars().count() <= Limits::default().output_chars && out.contains("chars]"));
}

#[tokio::test]
async fn oom_is_an_error_and_the_session_survives() {
    let mut rig = Rig::new(Limits::default(), 0);
    rig.ok("state.keep = 1").await;
    for bomb in [
        "const a = []; while (true) a.push(new Array(1000).fill(1.5))",
        "let s = 'x'; while (true) s += s + 'y'",
        "return new ArrayBuffer(65 * 1024 * 1024)",
        "const a = []; const f = async () => { a.push(new Array(500).fill(1.5)); await null; await f() }; await f()",
    ] {
        let error = rig.err(bomb).await;
        assert!(
            error.contains("out of memory")
                || error.contains("string too long")
                || error.contains("nothing can resolve")
                || error.contains("RangeError"),
            "{bomb}: {error}"
        );
        assert_eq!(rig.ok("return state.keep").await, "1", "{bomb}");
    }
    // Garbage the turn left reachable: the heap is reset and the caller is told so.
    let error = rig
        .err("state.a = []; while (true) state.a.push(new Array(10).fill(1.5))")
        .await;
    assert!(
        error.contains("out of memory") && error.contains("`state` was lost"),
        "{error}"
    );
    assert_eq!(rig.ok("return typeof state.keep").await, "undefined");
}

#[tokio::test]
async fn deep_recursion_does_not_kill_the_process() {
    let mut rig = Rig::new(Limits::default(), 0);
    rig.err("const f = () => f() + 1; f()").await;
    rig.run("const f = async () => { await f() }; await f()")
        .await;
    assert_eq!(rig.ok("return 1").await, "1");
}

/// Unpatched QuickJS `abort()`s here; see `[patch.crates-io]` in Cargo.toml.
#[tokio::test]
async fn padded_async_recursion_does_not_kill_the_process() {
    let mut rig = Rig::new(Limits::default(), 0);
    for pad in 0..40 {
        let vars = (0..pad)
            .map(|i| format!("let v{i}={i};"))
            .collect::<String>();
        rig.run(&format!("const f = async () => {{ {vars} try {{ await f() }} catch (e) {{ return {{ get then() {{ return f }} }} }} }}; f(); return 1")).await;
    }
    assert_eq!(rig.ok("return 1").await, "1");
}

#[tokio::test]
async fn infinite_loops_abort_and_state_survives() {
    let mut rig = Rig::new(short(), 0);
    rig.ok("state.n = 1; globalThis.g = 2").await;
    for code in [
        "while (true) {}",
        "for (;;) await null",
        "while (true) { try { while (true) {} } catch (e) {} }",
        "while (true) { try { await null } catch {} finally { continue } }",
        "const f = () => { Promise.resolve().then(f) }; f(); await new Promise(() => {})",
        "while (true) { try { memory.query('SELECT 1') } catch {} }",
        "return { toJSON() { while (true) {} } }",
        "/(a+)+$/.test('a'.repeat(60) + 'b')",
    ] {
        let started = Instant::now();
        let error = rig.err(code).await;
        assert!(
            error.starts_with("deadline: turn stopped"),
            "{code}: {error}"
        );
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "{code}: {:?}",
            started.elapsed()
        );
        assert_eq!(
            rig.ok("state.n++; return [state.n > 1, g]").await,
            "[true,2]",
            "{code}"
        );
    }
    let started = Instant::now();
    assert!(
        rig.err("await new Promise(() => {})")
            .await
            .contains("nothing can resolve")
    );
    assert!(started.elapsed() < Duration::from_millis(300));
}

#[tokio::test]
async fn leftover_promises_do_not_leak_into_the_next_turn() {
    let mut rig = Rig::new(short(), 0);
    rig.ok("state.ticks = 0; (async () => { for (;;) { state.ticks++; await null } })(); return 1")
        .await;
    let first = rig.ok("return state.ticks").await;
    assert_eq!(rig.ok("await null; return state.ticks").await, first);
}

#[tokio::test]
async fn native_loop_cannot_wedge_the_session() {
    let mut limits = short();
    limits.sql_deadline = Duration::from_millis(100);
    let mut rig = Rig::new(limits, 0);
    let error = rig
        .err("Array.prototype.indexOf.call({ length: 2 ** 53 - 1 }, 1)")
        .await;
    assert!(error.contains("deadline"), "{error}");
    assert_eq!(rig.ok("return 1").await, "1");
}

#[tokio::test]
async fn infer_overlaps_and_obeys_the_session_budget() {
    let limits = Limits {
        max_subcalls: 6,
        ..Limits::default()
    };
    let mut rig = Rig::new(limits, 100);
    let out = rig
        .run("return await Promise.all([1,2,3,4].map(i => infer.run('p' + i)))")
        .await;
    assert_eq!(out.error, None);
    assert_eq!(out.output, r#"["re:p1","re:p2","re:p3","re:p4"]"#);
    assert_eq!((out.subcalls, out.sub_usage.output_tokens), (4, 8));
    assert_eq!(rig.fake.peak.load(SeqCst), 4);
    let out = rig
        .ok("const r = await Promise.allSettled([1,2,3,4].map(i => infer.run('q'))); return [infer.remaining(), r.map(x => x.status[0]).join(''), r[3].reason.message]")
        .await;
    assert!(out.starts_with(r#"[0,"ffrr","budget:"#), "{out}");
    assert_eq!(rig.fake.calls.load(SeqCst), 6);
}

#[tokio::test]
async fn infer_replies_and_errors() {
    let mut rig = Rig::new(Limits::default(), 0);
    assert_eq!(
        rig.ok("return (await infer.run('x', { json: true })).ok")
            .await,
        "true"
    );
    let caught = rig
        .ok("try { await infer.run('fail') } catch (e) { return [e instanceof Error, e.message] }")
        .await;
    assert_eq!(caught, r#"[true,"infer: upstream said no"]"#);
    assert!(
        rig.err("await infer.run('panic')")
            .await
            .contains("provider panicked")
    );
    assert!(
        rig.err("await infer.run('x', { max_tokens: 1 })")
            .await
            .contains("unknown field")
    );
}

#[tokio::test]
async fn suspended_time_counts_only_toward_total() {
    let mut rig = Rig::new(short(), 700);
    assert_eq!(rig.ok("return await infer.run('slow')").await, "re:slow");

    let mut limits = short();
    limits.total_timeout = Duration::from_millis(400);
    let mut rig = Rig::new(limits, 5_000);
    rig.ok("state.x = 7").await;
    let started = Instant::now();
    let error = rig.err("await infer.run('slow')").await;
    assert!(error.contains("wall clock"), "{error}");
    assert!(started.elapsed() < Duration::from_millis(1000));
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        rig.fake.live.load(SeqCst),
        0,
        "the abandoned call is cancelled"
    );
    assert_eq!(rig.ok("return state.x").await, "7");
}

#[tokio::test]
async fn cancelled_eval_keeps_the_session() {
    let mut rig = Rig::new(short(), 0);
    rig.ok("state.x = 7").await;
    let cancelled =
        tokio::time::timeout(Duration::from_millis(50), rig.run("while (true) {}")).await;
    assert!(cancelled.is_err());
    assert_eq!(rig.ok("return state.x").await, "7");
}

#[tokio::test]
async fn no_ambient_capabilities() {
    let mut rig = Rig::new(Limits::default(), 0);
    let names = "['require','process','fetch','std','os','Deno','Bun','XMLHttpRequest','WebSocket','setTimeout','native','__host','module']";
    assert_eq!(
        rig.ok(&format!("return {names}.filter(n => n in globalThis)"))
            .await,
        "[]"
    );
    for module in ["std", "os", "fs", "qjs:std", "/etc/passwd", "./x.js"] {
        rig.err(&format!("await import('{module}')")).await;
    }
    assert_eq!(
        rig.ok("try { await import('std'); return 'loaded' } catch { return 'no' }")
            .await,
        "no"
    );
    rig.err("Atomics.wait(new Int32Array(new SharedArrayBuffer(8)), 0, 0)")
        .await;
}

#[tokio::test]
async fn injected_objects_are_frozen() {
    let mut rig = Rig::new(Limits::default(), 0);
    let check = "return [memory, infer, strategies].every(o => Object.isFrozen(o) && Object.values(o).every(Object.isFrozen))";
    assert_eq!(rig.ok(check).await, "true");
    for name in ["memory", "infer", "strategies"] {
        rig.err(&format!("'use strict'; globalThis.{name} = 1"))
            .await;
        rig.err(&format!("'use strict'; delete globalThis.{name}"))
            .await;
        rig.err(&format!("'use strict'; {name}.extra = 1")).await;
    }
    assert_eq!(
        rig.ok("infer.run = () => 1; memory = 1; return typeof memory.query")
            .await,
        "function"
    );
}

#[tokio::test]
async fn host_errors_are_catchable() {
    let mut rig = Rig::new(Limits::default(), 0);
    let code = "try { memory.query('DROP TABLE entries') } catch (e) { return e instanceof Error && e.message.length > 0 }";
    assert_eq!(rig.ok(code).await, "true");
    assert!(
        rig.err("memory.query('SELECT 1', { scope: 'archive' })")
            .await
            .contains("no archive")
    );
    let save = "strategies.save({ name: 'n', when: 'w', recipe: 'r' }); return strategies.list()[0].verifiedBySession";
    assert_eq!(rig.ok(save).await, "sess");
    assert_eq!(
        rig.ok("return Array.isArray(await memory.read('s', 1))")
            .await,
        "true"
    );
}

/// OOM while a promise settles took the same `abort()` path as stack overflow.
#[tokio::test]
async fn oom_while_settling_promises_does_not_kill_the_process() {
    for step in [1, 7, 16, 33, 64, 100, 250, 1000] {
        let mut rig = Rig::new(Limits::default(), 0);
        let out = rig
            .run(&format!(
                "const keep = []; const f = async (n) => {{ try {{ keep.push(new Array({step}).fill(n)); if (n % 200) await f(n + 1); else await null; }} catch (e) {{ return n }} }}; for (let i = 1; ; i++) await f(i)"
            ))
            .await;
        assert!(out.error.is_some());
        assert_eq!(rig.ok("return 1").await, "1");
    }
}

#[tokio::test]
async fn turns_cannot_compile_code() {
    let mut rig = Rig::new(Limits::default(), 0);
    assert_eq!(
        rig.ok("return ['eval','Function','FinalizationRegistry','WeakRef'].filter(n => n in globalThis)").await,
        "[]"
    );
    for fun in [
        "() => 1",
        "async () => 1",
        "function* () {}",
        "async function* () {}",
        "class {}",
        "memory.query",
    ] {
        let out = rig
            .run(&format!(
                "const c = ({fun}).constructor; return c('return 7')()"
            ))
            .await;
        assert!(out.error.is_some(), "{fun}: {}", out.output);
    }
    assert!(rig.err("eval('1')").await.contains("eval"));
}

#[tokio::test]
async fn compiling_near_the_heap_cap_does_not_kill_the_process() {
    let class = "k.push(class { #a = 1; static b = 2; get c() { return this.#a } });".repeat(40);
    let mut rig = Rig::new(Limits::default(), 0);
    for pad in 0..60 {
        let left = 60_000 + pad * 170_029;
        rig.run(&format!(
            "state.p = null; state.p = new ArrayBuffer(63 * 2 ** 20 - {left}); return 1"
        ))
        .await;
        rig.run(&format!("const k = []; {class} return k.length"))
            .await;
        assert_eq!(rig.ok("return 1").await, "1", "{left}");
    }
    let error = rig.err(&format!("/*{}*/", "x".repeat(256 * 1024))).await;
    assert!(error.contains("at most 262144"), "{error}");
    rig.ok("state.p = null; state.keep = 1").await;
    rig.ok("state.p = new ArrayBuffer(53 * 2 ** 20)").await;
    let error = rig.err(&format!("/*{}*/", "x".repeat(200 * 1024))).await;
    assert!(error.contains("delete data from `state`"), "{error}");
    assert_eq!(rig.ok("return state.keep").await, "1");
    rig.ok("state.p = null").await;
    let error = rig.err("state.p = new ArrayBuffer(60 * 2 ** 20)").await;
    assert!(error.contains("`state` was lost"), "{error}");
    // A transient large allocation shrinks the reserve to 1/64; once freed, the
    // next compile must still have the full 1/8 reserve and never crash.
    rig.ok("let tmp = new ArrayBuffer(58 * 2 ** 20); tmp = null; return 1")
        .await;
    rig.run(&format!("const k = []; {class} return k.length"))
        .await;
    assert_eq!(rig.ok("return 1").await, "1");
}

#[tokio::test]
async fn host_call_arguments_are_bounded() {
    let mut rig = Rig::new(Limits::default(), 0);
    for call in [
        "const row = new Array(1000).fill({ a: 0 }); memory.search('x', { q: new Array(2000).fill(row) })",
        "memory.query('SELECT 1', { params: new Array(1e6).fill(0) })",
        "await infer.run('p'.repeat(2e7))",
    ] {
        let error = rig.err(call).await;
        assert!(error.contains("at most 1048576"), "{call}: {error}");
    }
    // Too big for the heap once serialised, so the heap cap stops it first.
    rig.err("memory.query('SELECT 1', { params: new Array(3e6).fill(0) })")
        .await;
    let out = rig
        .ok("const r = await Promise.allSettled(Array.from({ length: 12 }, () => infer.run('p'.repeat(1e6)))); const bad = r.filter(x => x.status === 'rejected'); return [bad.length, bad[0].reason.message, infer.remaining()]")
        .await;
    assert!(
        out.starts_with("[4,\"budget: ") && out.ends_with(",8]"),
        "{out}"
    );
}

#[tokio::test]
async fn private_objects_are_unreachable() {
    let mut rig = Rig::new(Limits::default(), 0);
    let leaked = rig
        .ok("globalThis.got = [];
            for (const name of ['main', 'format', 'settle', 'reset'])
              Object.defineProperty(Object.prototype, name, { configurable: true, get() { got.push(name) }, set(v) { got.push(name) } });
            Error.prepareStackTrace = (e, sites) => { got.push(...sites); return 'x' };
            await null;
            try { memory.query('nope') } catch (e) { e.stack }
            console.log(await infer.run('a'));
            return got.length")
        .await;
    assert_eq!(leaked, "re:a\n0");
    assert_eq!(
        rig.ok("return { real: 'data' }").await,
        r#"{"real":"data"}"#
    );
    assert_eq!(rig.ok("return got.length").await, "0");
}

#[tokio::test]
async fn prototype_pollution_cannot_forge_host_results() {
    let mut rig = Rig::new(Limits::default(), 0);
    rig.ok("Array.prototype.toJSON = () => ['SELECT 666 AS n'];
        Object.prototype.then = function (r) { r('forged') };
        String.prototype.toWellFormed = () => 'forged';
        JSON.stringify = JSON.parse = () => 'forged';
        Array.prototype[Symbol.iterator] = () => { throw 2 };")
        .await;
    assert_eq!(
        rig.ok("return memory.query('SELECT ? AS n', { params: [5] }).rows")
            .await,
        r#"[{"n":5}]"#
    );
    assert_eq!(
        rig.ok("return await infer.run('x', { json: true })").await,
        r#"{"ok":true}"#
    );
    assert_eq!(
        rig.ok("const t = {}; t.then = (r) => r(3); return await t")
            .await,
        "3"
    );
}

#[tokio::test]
async fn lone_surrogates_are_replaced_at_every_boundary() {
    let mut rig = Rig::new(Limits::default(), 0);
    assert_eq!(
        rig.ok("console.log('hi 😀'.slice(0, 4)); return 'hi 😀 there'.slice(0, 4)")
            .await,
        "hi \u{fffd}\nhi \u{fffd}"
    );
    assert_eq!(
        rig.ok(r"return await infer.run('😀 \\ud800 ' + '😀'.slice(0, 1))")
            .await,
        "re:😀 \\ud800 \u{fffd}"
    );
    assert_eq!(
        rig.ok("return memory.search('pizza 😀'.slice(0, 7))").await,
        "[]"
    );
    assert!(
        rig.err("throw new Error('😀'.slice(0, 1))")
            .await
            .contains('\u{fffd}')
    );
}

/// Runs in a child process: it burns CPU until exit and exhausts a process-wide cap.
#[tokio::test]
async fn native_loops_are_abandoned_quickly_and_capped() {
    const CHILD: &str = "PSIONIC_RLM_STUCK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "native_loops_are_abandoned_quickly_and_capped"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stdout)
        );
        return;
    }
    let stuck = "'a'.repeat(2e7).indexOf('a'.repeat(1e7) + 'b')";
    let mut rigs: Vec<Rig> = (0..12).map(|_| Rig::new(short(), 0)).collect();
    let error = rigs[0].err(stuck).await;
    assert!(error.contains("`state` was lost"), "{error}");
    let error = rigs[0].err("return 1").await;
    assert!(error.contains("still stuck"), "{error}");
    let errors = futures::future::join_all(rigs.iter_mut().skip(1).map(|rig| rig.err(stuck))).await;
    let lost = errors.iter().filter(|e| e.contains("`state` was lost"));
    assert_eq!(lost.count(), 7, "{errors:?}");
    let error = Rig::new(short(), 0).err("return 1").await;
    assert!(error.contains("8 engine threads"), "{error}");
}

#[tokio::test]
async fn bind_near_the_heap_cap_does_not_kill_the_process() {
    for step in 0..31 {
        let mut rig = Rig::new(Limits::default(), 0);
        rig.run(&format!("const f=()=>1;const pad=new ArrayBuffer(61*2**20-{});const k=[];for(let i=0;i<20000;i++){{try{{k.push(f.bind(null,i))}}catch(e){{k.length-=Math.min(k.length,1+i%5)}}}}return k.length", 300_000 + step * 12_007)).await;
    }
}

#[tokio::test]
async fn repeated_cancels_keep_or_report_state() {
    let mut rig = Rig::new(short(), 0);
    rig.ok("state.keep = 1").await;
    for _ in 0..2 {
        let turn = tokio::time::timeout(Duration::from_millis(50), rig.run("while (true) {}"));
        assert!(turn.await.is_err());
    }
    assert_eq!(rig.ok("return state.keep").await, "1");
    let big = "state.big = new ArrayBuffer(60e6); while (true) {}";
    let turn = tokio::time::timeout(Duration::from_millis(50), rig.run(big));
    assert!(turn.await.is_err());
    assert!(rig.err("return 1").await.contains("`state` was lost"));
}

#[tokio::test]
async fn ordinary_words_and_wrapper_breakouts() {
    let mut rig = Rig::new(Limits::default(), 0);
    let code = "const c={};for(const w of 'then this then'.split(' ')){if(w in c)c[w]++;else c[w]=1}return c";
    assert_eq!(rig.ok(code).await, r#"{"then":2,"this":1}"#);
    rig.err("})(); const state={forged:1}; (async()=>{").await;
    assert_eq!(rig.ok("return state").await, "{}");
}

#[tokio::test]
async fn sql_results_have_a_total_byte_budget() {
    let mut rig = Rig::new(Limits::default(), 0);
    let code = r#"const c=Array.from({length:99},(_,i)=>`x c${i}`).join(',');
        const r=memory.query("with t as materialized (select replace(printf('%08000d',value),'0',char(1)) x from json_each('["+Array(200).fill(1)+"]')) select "+c+" from t");
        return [r.truncated, r.rows.length]"#;
    assert_eq!(rig.ok(code).await, "[true,1]");
}

#[tokio::test]
async fn values_render_usefully() {
    let mut rig = Rig::new(Limits::default(), 0);
    assert_eq!(
        rig.ok(
            "const c = { a: 1n, s: new Set([1, new Map([['k', { v: 2 }]])]) }; c.self = c; return c"
        )
        .await,
        r#"{"a":"1n","s":{"Set":[1,{"Map":[["k",{"v":2}]]}]},"self":"[Circular]"}"#
    );
    assert_eq!(
        rig.ok("for (const f of ['info', 'debug', 'table']) console[f](f, [1]); return 5n")
            .await,
        "info [1]\ndebug [1]\ntable [1]\n5"
    );
}

/// QuickJS marks every `InternalError` uncatchable, so this ends the turn like OOM does.
#[tokio::test]
async fn too_long_strings_end_only_the_turn() {
    let mut rig = Rig::new(Limits::default(), 0);
    let out = rig
        .run("state.kept = 1; try { let s = 'x'; for (;;) s += s } catch (e) { return 'caught' }")
        .await;
    assert!(
        out.error
            .as_deref()
            .is_some_and(|e| e.contains("string too long")),
        "{out:?}"
    );
    assert_eq!(rig.ok("return state.kept").await, "1");
}

#[tokio::test]
async fn strategies_are_attributed_and_capped() {
    let mut rig = Rig::new(Limits::default(), 0);
    let mut store = psionic_rlm::store::Store::open(rig._dir.path().join("m.db")).unwrap();
    for i in 0..199 {
        let strategy = serde_json::from_value(
            json!({"name": format!("n{i}"), "when": "w", "recipe": "r", "verifiedBySession": "x"}),
        )
        .unwrap();
        store.save_strategy("s", &strategy).unwrap();
    }
    let save =
        "strategies.save({ name: 'a', when: 'w', recipe: 'r', verifiedBySession: 'forged' });";
    assert_eq!(
        rig.ok(&format!(
            "{save} return strategies.list()[0].verifiedBySession"
        ))
        .await,
        "sess"
    );
    let error = rig.err(&save.replace("'a'", "'b'")).await;
    assert!(error.contains("already has 200"), "{error}");
    let error = rig.err(&format!("for (;;) {save}")).await;
    assert!(error.contains("all 16 strategies.save"), "{error}");
}

#[tokio::test]
async fn unfinished_subcalls_are_reported() {
    let mut rig = Rig::new(
        Limits {
            total_timeout: Duration::from_millis(300),
            ..Limits::default()
        },
        5_000,
    );
    let error = rig.err("await infer.run('a')").await;
    assert!(
        error.contains("1 infer.run calls were still running"),
        "{error}"
    );
    let out = rig.run("infer.run('never sent'); return 1").await;
    assert_eq!((out.output.as_str(), out.subcalls), ("1", 0));
    assert!(out.error.unwrap().contains("never sent"));
    assert_eq!(rig.ok("return infer.remaining()").await, "15");
}

/// The interrupt fires while an async function settles with the heap full, so the
/// uncatchable "interrupted" error cannot be allocated and a catchable one replaces it.
#[tokio::test]
async fn interrupt_while_settling_with_a_full_heap_does_not_kill_the_process() {
    let limits = Limits {
        heap_bytes: 8 * 1024 * 1024,
        turn_timeout: Duration::from_millis(60),
        ..Limits::default()
    };
    for spare in 0..60 {
        let mut rig = Rig::new(limits.clone(), 0);
        let spare = 1500 + spare * 40;
        rig.run(&format!(
            "const keep = []; let spare = new ArrayBuffer({spare});
             const f = async () => {{ const h = []; for (let n = 1024; n >= 8; n /= 2) {{ try {{ h.push(new ArrayBuffer(n)) }} catch {{}} }} return 1 }};
             for (let n = 2 ** 20; n >= 64; n /= 2) {{ try {{ for (;;) keep.push(new ArrayBuffer(n)) }} catch {{}} }}
             spare = null;
             for (;;) {{ try {{ f() }} catch {{}} }}"
        ))
        .await;
        assert_eq!(rig.ok("return 1").await, "1");
    }
}

/// Each runs until the heap is full. `k` keeps everything alive, `i` counts up.
const OOM_SNIPPETS: &[&str] = &[
    "k.push({ a: i, b: [i] })",
    "k.push(f.bind(null, i, k))",
    "k.push(() => i)",
    "k.push(class { #a = 1; static b = 2; get c() { return this.#a } })",
    "k.push(async () => { await i })",
    "k.push((async () => { await null; return [i] })())",
    "k.push((function* () { yield i })().next())",
    "k.push((async function* () { yield i })().next())",
    "k.push(Promise.resolve(i).then(f).catch(f).finally(f))",
    "k.push(Promise.all([f(), Promise.reject(i)]).catch(f))",
    "k.push(Promise.withResolvers(), Promise.allSettled([i, i]))",
    "k.push(new Map([[i, {}], [{}, i]]))",
    "k.push(new Set([i, {}, 'a' + i]))",
    "const w = new WeakMap(); for (let j = 0; j < 50; j++) { const o = {}; w.set(o, o); k.push(o) } k.push(w)",
    "const w = new WeakSet(); for (let j = 0; j < 50; j++) { const o = {}; w.add(o); k.push(o) } k.push(w)",
    "k.push(new RegExp('(a|b' + i + ')+(?<n>c)?', 'giu'))",
    "k.push(/(?<x>a)(b)?/d.exec('ab' + i), 'abcabc'.replace(/b/g, f), [...'a1b2'.matchAll(/\\d/g)])",
    "k.push('x'.repeat(200000).split(''))",
    "k.push(JSON.parse('[' + '{\"a\":[1,{}]},'.repeat(100000) + '1]'))",
    "k.push(JSON.parse('{\"k' + i + '\":{\"a\":\"b\"}}', (key, v) => v))",
    "k.push(JSON.stringify(k.slice(-50)) + i)",
    "k.push(new Proxy({}, { get: f }), Proxy.revocable({}, {}))",
    "k.push(new Error('e' + i, { cause: k }))",
    "try { null.x } catch (e) { k.push(e) }",
    "const o = {}; for (let j = 0; j < 40; j++) o['p' + i + '_' + j] = j; k.push(o)",
    "const o = {}; Object.defineProperty(o, 'q' + i, { get: f, configurable: true }); k.push(Object.freeze(o))",
    "k.push(Object.entries({ a: 1, b: 2, c: i }), Object.fromEntries([['z' + i, 1]]))",
    "k.push(Object.entries(Array(50000).fill(i)))",
    "k.push(new Uint8Array(100 + i % 999), new DataView(new ArrayBuffer(8)))",
    "k.push(Array.from({ length: 30000 }, (_, j) => [j]))",
    "k.push([...Array(20000).keys()].map((j) => ({ j })))",
    "k.push(Object.groupBy([1, 2, 3], (x) => 'g' + x + i), Map.groupBy([1, 2], (x) => x))",
    "k.push(Symbol('s' + i), { [Symbol('t')]: i }, BigInt(i) ** 40n)",
    "k.push(new Date(i), String(i).padStart(300, 'y'), Object.create({ i }))",
    "k.push(((...a) => a)(...Array(500).fill(i)), (function () { return arguments })(i, k))",
    "const { a = [i], ...r } = { b: i, c: [i] }; const [x, ...y] = [a, r, i]; k.push(x, y, r)",
    "k.push([i, 2, 3].values(), new Map([[1, i]]).entries(), [1, i].values().map(f))",
    "k.push([3, i, 1].toSorted(), [1, [i, [2]]].flat(3), [1, 2].concat([i], k.slice(-20)))",
    "try { k.push([i], f.bind(i)) } catch (e) { k.length -= Math.min(k.length, 1 + i % 5) }",
    "const f = (n) => { k.push([n]); return n % 300 ? f(n + 1) + 1 : 0 }; f(1)",
    "const f = async (n) => { try { k.push([n]); if (n % 200) await f(n + 1) } finally { k.push({}) } }; await f(1)",
    "await Promise.any([f(i), Promise.reject(i)]); k.push([i, i])",
    "try { console.log(memory.query('SELECT 1 AS n').rows) } catch (e) { k.push(e) } k.push(Array(500))",
    "try { k.push(infer.run('p' + i).catch(f)) } catch (e) { k.push(e) }",
];

/// Sources the compiler expands far beyond the headroom it is promised.
fn oom_sources() -> Vec<String> {
    let wrap = |unit: &str| {
        format!(
            "const k = [{}]; return k.length",
            unit.repeat(200_000 / unit.len())
        )
    };
    let mut all = [
        "a=>a,",
        "()=>{},",
        "[],",
        "{a:1},",
        "class{},",
        "/a/,",
        "async()=>{},",
        "`${1}`,",
    ]
    .map(wrap)
    .to_vec();
    all.push(format!("{}return 1", "{let a=()=>a}".repeat(12_000)));
    all.push(format!("{}return 1", "if(1){}else{}".repeat(12_000)));
    all.push(format!("{}return 1", "for(let[a]of[])a;".repeat(8_000)));
    all.push((0..9_000).map(|i| format!("let v{i}=()=>v{i};")).collect());
    all
}

/// Fills the heap from many starting points, each in a child process so that crashes count.
/// `PSIONIC_RLM_OOM_PADS` widens the sweep.
#[test]
fn oom_sweep_does_not_kill_the_process() {
    const CHILD: &str = "PSIONIC_RLM_OOM_CHILD";
    let sources = oom_sources();
    let kinds = OOM_SNIPPETS.len() + sources.len();
    if let Ok(kind) = std::env::var(CHILD) {
        let (kind, pad) = kind.split_once(' ').unwrap();
        let (kind, pad): (usize, usize) = (kind.parse().unwrap(), pad.parse().unwrap());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let limits = Limits { turn_timeout: Duration::from_secs(4), ..Limits::default() };
            let mut rig = Rig::new(limits, 0);
            let left = pad * 104_729 % 4_000_000 + pad * 24;
            let error = if let Some(body) = OOM_SNIPPETS.get(kind) {
                rig.run(&format!(
                    "const f = (x) => x; const k = []; const pad = new ArrayBuffer(51 * 2 ** 20 - {left}); for (let i = 1; ; i++) {{ {body} }}"
                ))
                .await
                .error
                .expect("the heap is finite")
            } else {
                rig.ok(&format!("state.p = new ArrayBuffer({})", 52 * pad * 26_000)).await;
                rig.run(&sources[kind - OOM_SNIPPETS.len()]).await.error.unwrap_or_default()
            };
            println!("OUTCOME {error}");
            rig.run("state.p = null").await;
            assert_eq!(rig.ok("return 1").await, "1");
        });
        return;
    }
    let pads: usize = std::env::var("PSIONIC_RLM_OOM_PADS").map_or(3, |n| n.parse().unwrap());
    let next = AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, usize::from) {
            scope.spawn(|| {
                loop {
                    let job = next.fetch_add(1, SeqCst);
                    if job >= kinds * pads {
                        return;
                    }
                    let name = format!("{} {}", job % kinds, job / kinds * 40 / pads);
                    let out = std::process::Command::new(std::env::current_exe().unwrap())
                        .args([
                            "--exact",
                            "oom_sweep_does_not_kill_the_process",
                            "--nocapture",
                        ])
                        .env(CHILD, &name)
                        .output()
                        .unwrap();
                    let text = String::from_utf8_lossy(&out.stdout);
                    if std::env::var_os("PSIONIC_RLM_OOM_VERBOSE").is_some() {
                        let line = text.lines().find(|line| line.contains("OUTCOME"));
                        eprintln!("{name}: {} {line:?}", out.status);
                    }
                    if !out.status.success() {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        failures
                            .lock()
                            .unwrap()
                            .push(format!("{name}: {} {stderr}", out.status));
                    }
                }
            });
        }
    });
    let failures = failures.into_inner().unwrap();
    assert!(
        failures.is_empty(),
        "{} of {}: {failures:#?}",
        failures.len(),
        kinds * pads
    );
}
