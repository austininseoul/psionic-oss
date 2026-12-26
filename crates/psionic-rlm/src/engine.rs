//! Stateful JavaScript sessions over QuickJS.
//!
//! Every slice of JavaScript runs on its own OS thread that owns the VM. The host therefore
//! never blocks a tokio worker, counts only real execution against `turn_timeout`, and can
//! abandon a VM stuck in a native QuickJS loop that never polls the interrupt handler.
//!
//! When a turn ends, `infer.run` calls it did not await are cancelled and leftover microtasks
//! get a short grace period before they are interrupted.
use std::{
    panic::AssertUnwindSafe,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use futures::FutureExt;
use rquickjs::{
    CatchResultExt, CaughtError, Context, Ctx, Exception, Function, Object, Promise, Runtime,
    String as JsString, Value as JsValue, context::EvalOptions, promise::PromiseState,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::{
    sync::{Semaphore, SemaphorePermit, oneshot},
    task::JoinSet,
};

use crate::{
    Limits, QueryResult, Result, RlmError, SharedProvider, SubModelReply, SubModelRequest,
    TurnOutput,
    scopewall::{ScopeWall, keep_within_budget, mark_truncated},
    scrub::scrub,
    search::{SearchOpts, Searcher, Weights},
    store::{Store, Strategy},
};

/// Larger caps crashed on plain recursion: do not raise it untested.
const JS_STACK: usize = 1024 * 1024;
/// Reserved, not committed. Some QuickJS recursion skips its own overflow check.
const THREAD_STACK: usize = 1024 * 1024 * 1024;
/// Leftover microtasks of a finished turn may run this long before they are interrupted.
const DRAIN_GRACE: Duration = Duration::from_millis(50);
const DRAIN_LIMIT: Duration = Duration::from_millis(500);
const ARCHIVE_TIMEOUT: Duration = Duration::from_secs(5);
const ERROR_CHARS: usize = 4_000;
/// A turn must leave this much heap free, or the next one could not even start. The vendored
/// QuickJS ends any turn that keeps more than 7/8 of the cap in use, so this is a bit more.
const HEAP_RESERVE: usize = 9 * 1024 * 1024;
/// Heap the compiler may need: a fixed part plus this many bytes per source byte.
const COMPILE_BASE: usize = 1024 * 1024;
const COMPILE_FACTOR: usize = 64;
const MAX_SOURCE_BYTES: usize = 256 * 1024;
/// Host memory is outside the QuickJS heap cap, so everything that crosses is bounded.
const MAX_ARGUMENT_BYTES: usize = 1024 * 1024;
const MAX_IN_FLIGHT_BYTES: usize = 8 * 1024 * 1024;
/// A VM that ignores the interrupt this long is abandoned with its thread.
const STUCK_GRACE: Duration = Duration::from_secs(1);
const STUCK_POLL: Duration = Duration::from_millis(50);
const MAX_ABANDONED: usize = 8;
const MAX_STRATEGIES: usize = 200;
const MAX_SAVES: usize = 16;

/// Threads of this process still stuck in an abandoned VM.
static ABANDONED: AtomicUsize = AtomicUsize::new(0);
/// Every engine thread holds a permit until it ends, so stuck ones can never exceed the cap.
static THREADS: Semaphore = Semaphore::const_new(MAX_ABANDONED);

const BOOTSTRAP: &str = include_str!("engine_bootstrap.js");

#[derive(Clone)]
pub struct ArchiveConfig {
    pub url: String,
    pub token: String,
}

pub struct SessionConfig {
    pub db_path: PathBuf,
    pub scopes: Vec<String>,
    pub write_scope: String,
    pub session_id: String,
    pub limits: Limits,
    pub weights: Weights,
    pub provider: SharedProvider,
    pub helpers_js: String,
    pub archive: Option<ArchiveConfig>,
}

pub struct RlmSession {
    host: Arc<Host>,
    provider: SharedProvider,
    helpers_js: String,
    vm: Option<Vm>,
    /// Set while a slice runs, so a cancelled `eval` can recover the VM.
    running: Option<Running>,
    /// Alive while the latest engine thread executes JavaScript.
    thread: Weak<()>,
    /// The latest turn; a cancelled one may still hold unsent `infer.run` calls.
    turn: Option<Arc<Turn>>,
    /// Why a cancelled turn lost the VM, until a turn reports it.
    lost: Option<String>,
}

struct Running {
    receive: oneshot::Receiver<(Vm, Step)>,
    clock: Arc<Clock>,
    /// True once either side gave up: the thread finished or the session abandoned it.
    left: Arc<Mutex<bool>>,
}

impl Running {
    /// The VM, or why it is gone.
    async fn wait(&mut self) -> Result<(Vm, Step)> {
        loop {
            match tokio::time::timeout(STUCK_POLL, &mut self.receive).await {
                Ok(Ok(done)) => return Ok(done),
                Ok(Err(_)) => {
                    return Err(RlmError::Js(
                        "the engine thread died; the heap was reset and `state` was lost".into(),
                    ));
                }
                Err(_) if !self.clock.stuck() => {}
                Err(_) => {
                    let mut left = lock(&self.left);
                    if !*left {
                        *left = true;
                        ABANDONED.fetch_add(1, Ordering::SeqCst);
                    }
                    return Err(RlmError::Deadline(
                        "a native loop could not be interrupted; the heap was reset and `state` \
                         was lost"
                            .into(),
                    ));
                }
            }
        }
    }
}

impl RlmSession {
    /// Synchronous: opens the database and evaluates `helpers_js` on the calling thread.
    pub fn new(config: SessionConfig) -> Result<Self> {
        // The store creates the schema the read-only connections depend on.
        let store = Store::open(&config.db_path)?;
        let wall = ScopeWall::open(&config.db_path, &config.scopes, &config.limits)?;
        let searcher = Searcher::open(
            &config.db_path,
            &config.scopes,
            &config.limits,
            config.weights,
        )?;
        let max_subcalls = config.limits.max_subcalls;
        let host = Arc::new(Host {
            wall: Mutex::new(wall),
            searcher: Mutex::new(searcher),
            store: Mutex::new(store),
            scopes: config.scopes,
            write_scope: config.write_scope,
            session_id: config.session_id,
            limits: config.limits,
            archive: config.archive,
            subcalls_left: Mutex::new(max_subcalls),
            saves_left: Mutex::new(MAX_SAVES),
        });
        let vm = Vm::new(&host, &config.helpers_js)?;
        Ok(Self {
            host,
            provider: config.provider,
            helpers_js: config.helpers_js,
            vm: Some(vm),
            running: None,
            thread: Weak::new(),
            turn: None,
            lost: None,
        })
    }

    /// Runs one turn. Must be called inside a tokio runtime with timers enabled.
    pub async fn eval(&mut self, code: &str) -> TurnOutput {
        let started = Instant::now();
        let mut out = TurnOutput::default();
        let result = self.turn(code, started, &mut out).await;
        if let Err(error) = result {
            out.error = Some(cap(&error.to_string(), ERROR_CHARS));
        }
        if let Some(lost) = self.lost.take() {
            let error = out.error.take().map_or(String::new(), |e| format!("; {e}"));
            out.error = Some(format!("the previous turn was cancelled: {lost}{error}"));
        }
        out.elapsed_ms = millis(started.elapsed());
        out
    }

    async fn turn(&mut self, code: &str, started: Instant, out: &mut TurnOutput) -> Result<()> {
        if code.len() > MAX_SOURCE_BYTES {
            return Err(RlmError::Invalid(format!(
                "the source is {} bytes; one turn may send at most {MAX_SOURCE_BYTES}",
                code.len()
            )));
        }
        let limits = self.host.limits.clone();
        // Stays in `self` while awaited: this turn may be cancelled as well.
        if let Some(running) = &mut self.running {
            let ended = running.wait().await;
            self.running = None;
            match ended {
                Ok((vm, Step { lost: None, .. })) => self.vm = Some(vm),
                Ok((_, Step { lost, .. })) => {
                    self.lost =
                        lost.map(|lost| format!("{lost}; the heap was reset and `state` was lost"));
                }
                Err(error) => self.lost = Some(error.to_string()),
            }
        }
        if let Some(turn) = self.turn.take() {
            self.refund_unsent(&turn);
        }
        if self.thread.strong_count() > 0 {
            return Err(RlmError::Denied(
                "an earlier turn of this session is still stuck in a native loop; no new turn \
                 can start until it ends"
                    .into(),
            ));
        }
        let vm = match self.vm.take() {
            Some(vm) => vm,
            None => Vm::new(&self.host, &self.helpers_js)?,
        };
        let turn = Arc::new(Turn::new(limits.output_chars));
        *lock(&vm.turn) = Arc::clone(&turn);
        self.vm = Some(vm);
        self.turn = Some(Arc::clone(&turn));

        let mut calls: JoinSet<(u64, usize, Result<SubModelReply>)> = JoinSet::new();
        let mut executed = Duration::ZERO;
        let mut input = Input::Start(code.to_owned());
        let result = loop {
            let permit = match engine_permit(started + limits.total_timeout).await {
                Ok(permit) => permit,
                Err(error) => break Err(error),
            };
            let left = limits
                .turn_timeout
                .saturating_sub(executed)
                .min(limits.total_timeout.saturating_sub(started.elapsed()));
            let step = match self.slice(permit, input, left, calls.len()).await {
                Ok(step) => step,
                Err(error) => break Err(error),
            };
            executed += step.spent;
            let outcome = match step.outcome {
                Outcome::Done(value) => {
                    if let Some(value) = value {
                        turn.print(&value);
                    }
                    Some(Ok(()))
                }
                Outcome::Failed(error) => Some(Err(error)),
                Outcome::Suspended => None,
            };
            if let Some(lost) = step.lost {
                let reason = match outcome {
                    Some(Err(error)) => format!("{error}; "),
                    _ => String::new(),
                };
                break Err(RlmError::Js(format!(
                    "{reason}{lost}; the heap was reset and `state` was lost"
                )));
            }
            if let Some(result) = outcome {
                break result;
            }
            for (id, bytes, request) in std::mem::take(&mut *lock(&turn.launches)) {
                out.subcalls += 1;
                let provider = Arc::clone(&self.provider);
                calls.spawn(async move {
                    let call = AssertUnwindSafe(async move { provider.run(request).await });
                    let reply = call.catch_unwind().await.unwrap_or_else(|_| {
                        Err(RlmError::Infer("sub-model provider panicked".into()))
                    });
                    (id, bytes, reply)
                });
            }
            let left = limits.total_timeout.saturating_sub(started.elapsed());
            let Ok(Some(Ok(first))) = tokio::time::timeout(left, calls.join_next()).await else {
                let permit = match engine_permit(Instant::now() + STUCK_GRACE).await {
                    Ok(permit) => permit,
                    Err(error) => break Err(error),
                };
                break match self.slice(permit, Input::Abort, Duration::ZERO, 0).await {
                    Ok(Step {
                        lost: Some(lost), ..
                    }) => Err(RlmError::Js(format!(
                        "{}; {lost}; the heap was reset and `state` was lost",
                        total_timeout(&limits)
                    ))),
                    Ok(_) => Err(total_timeout(&limits)),
                    Err(error) => Err(error),
                };
            };
            let mut settled = vec![first];
            while let Some(Ok(next)) = calls.try_join_next() {
                settled.push(next);
            }
            let mut replies = Vec::with_capacity(settled.len());
            for (id, bytes, reply) in settled {
                turn.in_flight_bytes.fetch_sub(bytes, Ordering::Relaxed);
                if let Ok(reply) = &reply {
                    out.sub_usage.add(&reply.usage);
                }
                replies.push((id, reply));
            }
            input = Input::Settle(replies);
        };
        out.output = turn.output();

        while let Some(done) = calls.try_join_next() {
            if let Ok((_, _, Ok(reply))) = done {
                out.sub_usage.add(&reply.usage);
            }
        }
        let cancelled = calls.len();
        let unsent = self.refund_unsent(&turn);
        let mut notes = Vec::new();
        if cancelled > 0 {
            notes.push(format!(
                "{cancelled} infer.run calls were still running when the turn ended and were \
                 cancelled"
            ));
        }
        if unsent > 0 {
            notes.push(format!(
                "{unsent} infer.run calls were not awaited and never sent"
            ));
        }
        if notes.is_empty() {
            return result;
        }
        let notes = notes.join("; ");
        Err(match result {
            Ok(()) => RlmError::Infer(notes),
            // Already labelled; formatting it again would repeat the prefix.
            Err(RlmError::Js(message)) => RlmError::Js(format!("{message}; {notes}")),
            Err(error) => RlmError::Js(format!("{error}; {notes}")),
        })
    }

    fn refund_unsent(&self, turn: &Turn) -> usize {
        let unsent = std::mem::take(&mut *lock(&turn.launches)).len();
        *lock(&self.host.subcalls_left) += unsent;
        unsent
    }

    async fn slice(
        &mut self,
        permit: SemaphorePermit<'static>,
        input: Input,
        left: Duration,
        in_flight: usize,
    ) -> Result<Step> {
        let Some(vm) = self.vm.take() else {
            return Err(RlmError::Js("session has no VM".into()));
        };
        // Armed before the thread exists so `stuck` never sees the previous deadline.
        vm.clock.arm(Instant::now() + left);
        let (send, receive) = oneshot::channel();
        let finished = Arc::new(Mutex::new(false));
        let alive = Arc::new(());
        self.thread = Arc::downgrade(&alive);
        let running = self.running.insert(Running {
            receive,
            clock: Arc::clone(&vm.clock),
            left: Arc::clone(&finished),
        });
        thread::Builder::new()
            .name("rlm-js".into())
            .stack_size(THREAD_STACK)
            .spawn(move || {
                let step = vm.run(input, left, in_flight);
                {
                    let mut finished = lock(&finished);
                    if *finished {
                        ABANDONED.fetch_sub(1, Ordering::SeqCst);
                    }
                    *finished = true;
                }
                // Before the reply, so the session's next slice finds both released.
                drop((alive, permit));
                // A dropped receiver means the session is gone; the VM is freed here.
                let _ = send.send((vm, step));
            })?;
        let received = running.wait().await;
        self.running = None;
        let (vm, step) = received?;
        if step.lost.is_none() {
            self.vm = Some(vm);
        }
        Ok(step)
    }
}

async fn engine_permit(until: Instant) -> Result<SemaphorePermit<'static>> {
    loop {
        if let Ok(Ok(permit)) = tokio::time::timeout(STUCK_POLL, THREADS.acquire()).await {
            return Ok(permit);
        }
        let stuck = ABANDONED.load(Ordering::SeqCst);
        if stuck >= MAX_ABANDONED {
            return Err(RlmError::Denied(format!(
                "{MAX_ABANDONED} engine threads of this process are stuck in native loops; \
                 no new turn can start until one ends or the process restarts"
            )));
        }
        if Instant::now() >= until {
            return Err(RlmError::Deadline(format!(
                "no engine thread became free; {stuck} of {MAX_ABANDONED} are stuck"
            )));
        }
    }
}

fn total_timeout(limits: &Limits) -> RlmError {
    RlmError::Deadline(format!(
        "turn exceeded {:?} of wall clock including sub-model calls",
        limits.total_timeout
    ))
}

enum Input {
    Start(String),
    Settle(Vec<(u64, Result<SubModelReply>)>),
    Abort,
}

enum Outcome {
    Suspended,
    Done(Option<String>),
    Failed(RlmError),
}

struct Step {
    outcome: Outcome,
    spent: Duration,
    /// Why the VM cannot run another turn.
    lost: Option<String>,
}

/// Per-turn output and queued sub-model calls.
struct Turn {
    launches: Mutex<Vec<(u64, usize, SubModelRequest)>>,
    in_flight_bytes: AtomicUsize,
    console: Mutex<(String, usize)>,
    cap: usize,
}

impl Turn {
    fn new(cap: usize) -> Self {
        Self {
            launches: Mutex::default(),
            in_flight_bytes: AtomicUsize::new(0),
            console: Mutex::default(),
            cap,
        }
    }

    /// Bounded here because this buffer lives outside the QuickJS heap cap.
    fn print(&self, line: &str) {
        let mut console = lock(&self.console);
        let (text, total) = &mut *console;
        let newline = usize::from(*total > 0);
        let room = self.cap.saturating_sub(*total);
        let line_chars = line.chars().count();
        if newline == 1 && room > 0 {
            text.push('\n');
        }
        text.extend(line.chars().take(room.saturating_sub(newline)));
        *total += newline + line_chars;
    }

    fn output(&self) -> String {
        let console = lock(&self.console);
        let (text, total) = &*console;
        if *total <= self.cap {
            return text.clone();
        }
        let marker = format!("…[+{} chars]", total - self.cap);
        let keep = self.cap.saturating_sub(marker.chars().count());
        text.chars()
            .take(keep)
            .chain(marker.chars())
            .take(self.cap)
            .collect()
    }
}

struct Clock {
    deadline: Mutex<Instant>,
    fired: AtomicBool,
    /// Host calls may legitimately outlive the deadline; they have their own.
    in_host: AtomicBool,
    host_left: Mutex<Instant>,
}

impl Clock {
    fn arm(&self, deadline: Instant) {
        *lock(&self.deadline) = deadline;
        self.fired.store(false, Ordering::Relaxed);
    }

    fn expired(&self) -> bool {
        let expired = Instant::now() >= *lock(&self.deadline);
        if expired {
            self.fired.store(true, Ordering::Relaxed);
        }
        expired
    }

    fn host_call<T>(&self, call: impl FnOnce() -> T) -> T {
        self.in_host.store(true, Ordering::SeqCst);
        let value = call();
        *lock(&self.host_left) = Instant::now();
        self.in_host.store(false, Ordering::SeqCst);
        value
    }

    fn stuck(&self) -> bool {
        let since = (*lock(&self.deadline)).max(*lock(&self.host_left));
        !self.in_host.load(Ordering::SeqCst) && Instant::now() >= since + STUCK_GRACE
    }
}

/// The bootstrap's private object is kept as runtime userdata, and the running turn's
/// promise as its `main` property, because `Persistent` cannot cross threads.
struct Vm {
    context: Context,
    runtime: Runtime,
    clock: Arc<Clock>,
    turn: Arc<Mutex<Arc<Turn>>>,
    limits: Limits,
}

impl Vm {
    fn new(host: &Arc<Host>, helpers: &str) -> Result<Self> {
        let limits = host.limits.clone();
        let runtime = Runtime::new().map_err(js_setup)?;
        runtime.set_memory_limit(limits.heap_bytes);
        runtime.set_max_stack_size(JS_STACK);
        let now = Instant::now();
        let clock = Arc::new(Clock {
            deadline: Mutex::new(now + limits.turn_timeout),
            fired: AtomicBool::new(false),
            in_host: AtomicBool::new(false),
            host_left: Mutex::new(now),
        });
        let interrupt = Arc::clone(&clock);
        runtime.set_interrupt_handler(Some(Box::new(move || interrupt.expired())));
        let context = Context::full(&runtime).map_err(js_setup)?;
        let turn = Arc::new(Mutex::new(Arc::new(Turn::new(limits.output_chars))));
        context.with(|ctx| {
            install(&ctx, host, &turn, &clock, helpers)
                .catch(&ctx)
                .map_err(|error| RlmError::Js(format!("session setup: {error}")))
        })?;
        Ok(Self {
            context,
            runtime,
            clock,
            turn,
            limits,
        })
    }

    fn run(&self, input: Input, left: Duration, in_flight: usize) -> Step {
        let started = Instant::now();
        self.clock.arm(started + left);
        let aborting = matches!(input, Input::Abort);
        let mut outcome = if aborting {
            Outcome::Failed(RlmError::Deadline("aborted".into()))
        } else if let Err(error) = self.check_headroom(&input) {
            Outcome::Failed(error)
        } else {
            self.context
                .with(|ctx| self.advance(&ctx, input, in_flight))
        };
        // Also catches native code that ran past the deadline without polling the interrupt.
        let timed_out = self.clock.expired();
        if timed_out && !aborting {
            outcome = Outcome::Failed(RlmError::Deadline(format!(
                "turn stopped after exhausting its time budget ({:?} of execution, {:?} in total)",
                self.limits.turn_timeout, self.limits.total_timeout
            )));
        }
        let spent = started.elapsed();
        if matches!(outcome, Outcome::Suspended) {
            return Step {
                outcome,
                spent,
                lost: None,
            };
        }
        let grace = if timed_out || aborting {
            Duration::ZERO
        } else {
            DRAIN_GRACE
        };
        let drained = self.drain(grace);
        self.runtime.run_gc();
        let reserve = HEAP_RESERVE.min(self.limits.heap_bytes / 4);
        let free = self.free_heap();
        let lost = if !drained {
            Some("leftover promises could not be stopped".into())
        } else if free < reserve {
            Some(format!(
                "the turn left {free} bytes of heap free and the next one needs {reserve}"
            ))
        } else {
            None
        };
        Step {
            outcome,
            spent,
            lost,
        }
    }

    /// Running out of heap inside the compiler is the least tested path in QuickJS.
    fn check_headroom(&self, input: &Input) -> Result<()> {
        let Input::Start(code) = input else {
            return Ok(());
        };
        let needed = COMPILE_BASE.min(self.limits.heap_bytes / 8) + code.len() * COMPILE_FACTOR;
        if self.free_heap() < needed {
            self.runtime.run_gc();
        }
        let free = self.free_heap();
        if free < needed {
            return Err(RlmError::OutOfMemory(format!(
                "compiling {} bytes of source needs {needed} bytes of heap and {free} are free; \
                 send less code or delete data from `state`",
                code.len()
            )));
        }
        Ok(())
    }

    /// Takes the runtime lock: never call it inside `Context::with`.
    fn free_heap(&self) -> usize {
        let used = usize::try_from(self.runtime.memory_usage().malloc_size).unwrap_or(usize::MAX);
        self.limits.heap_bytes.saturating_sub(used)
    }

    fn advance(&self, ctx: &Ctx<'_>, input: Input, in_flight: usize) -> Outcome {
        match self.try_advance(ctx, input, in_flight).catch(ctx) {
            Ok(outcome) => outcome,
            Err(error) => Outcome::Failed(self.describe(ctx, error)),
        }
    }

    fn try_advance<'js>(
        &self,
        ctx: &Ctx<'js>,
        input: Input,
        in_flight: usize,
    ) -> rquickjs::Result<Outcome> {
        let api = private_api(ctx)?;
        match input {
            Input::Start(code) => {
                let options = || {
                    let mut options = EvalOptions::default();
                    options.strict = false;
                    options.filename = Some("turn.js".into());
                    options
                };
                // Only creates the function. Source that closes the wrapper below early cannot
                // also close this one, so no turn escapes into the global scope.
                ctx.eval_with_options::<JsValue, _>(format!("[async()=>{{{code}\n}}]"), options())?;
                let main: Promise =
                    ctx.eval_with_options(format!("(async()=>{{{code}\n}})()"), options())?;
                api.set("main", main)?;
            }
            Input::Settle(replies) => {
                let settle: Function = api.get("settle")?;
                for (id, reply) in replies {
                    match reply {
                        Ok(SubModelReply {
                            json: Some(json), ..
                        }) => {
                            settle.call::<_, ()>((id as f64, true, to_js(ctx, &json)?))?;
                        }
                        Ok(reply) => settle.call::<_, ()>((id as f64, true, reply.text))?,
                        Err(error) => {
                            settle.call::<_, ()>((id as f64, false, error.to_string()))?
                        }
                    }
                }
            }
            Input::Abort => {}
        }
        let main: Promise = api.get("main")?;
        let value = loop {
            match main.finish::<JsValue>() {
                Ok(value) => break value,
                Err(rquickjs::Error::WouldBlock) => {
                    let queued = lock(&lock(&self.turn).launches).len();
                    if in_flight + queued == 0 {
                        return Ok(Outcome::Failed(RlmError::Deadline(
                            "the turn awaits a promise that nothing can resolve".into(),
                        )));
                    }
                    return Ok(Outcome::Suspended);
                }
                Err(error) if main.state() == PromiseState::Rejected => return Err(error),
                Err(_) if self.clock.fired.load(Ordering::Relaxed) => {
                    return Ok(Outcome::Suspended);
                }
                // An unrelated microtask threw; the turn itself is still running.
                Err(_) => {
                    let text = Self::format(ctx, ctx.catch());
                    lock(&self.turn).print(&format!("Uncaught in microtask: {text}"));
                }
            }
        };
        if value.is_undefined() {
            return Ok(Outcome::Done(None));
        }
        let format: Function = api.get("format")?;
        let text: JsString = format.call((value,))?;
        Ok(Outcome::Done(Some(text.to_string_lossy()?)))
    }

    fn format<'js>(ctx: &Ctx<'js>, value: JsValue<'js>) -> String {
        let text = private_api(ctx).and_then(|api| {
            let format: Function = api.get("format")?;
            format.call::<_, JsString>((value,))?.to_string_lossy()
        });
        text.catch(ctx)
            .unwrap_or_else(|error| format!("unprintable error ({error})"))
    }

    fn describe<'js>(&self, ctx: &Ctx<'js>, error: CaughtError<'js>) -> RlmError {
        let text = match error {
            // QuickJS throws null when it cannot even allocate the error object.
            CaughtError::Value(value) if value.is_null() => {
                return RlmError::OutOfMemory(format!(
                    "or `null` was thrown; the heap cap is {} bytes",
                    self.limits.heap_bytes
                ));
            }
            CaughtError::Value(value) => format!("uncaught {}", Self::format(ctx, value)),
            CaughtError::Exception(exception) => {
                if exception.message().as_deref() == Some("out of memory") {
                    return RlmError::OutOfMemory(format!(
                        "the turn exceeded the {} byte heap",
                        self.limits.heap_bytes
                    ));
                }
                Self::format(ctx, exception.into_object().into_value())
            }
            CaughtError::Error(error) => error.to_string(),
        };
        RlmError::Js(text)
    }

    /// Empties the job queue so nothing from this turn runs in the next. False when it cannot.
    fn drain(&self, grace: Duration) -> bool {
        let started = Instant::now();
        self.clock.arm(started + grace);
        self.context.with(|ctx| {
            if let Ok(api) = private_api(&ctx)
                && let Ok(reset) = api.get::<_, Function>("reset")
            {
                let _ = reset.call::<_, ()>(()).catch(&ctx);
            }
            while started.elapsed() < DRAIN_LIMIT {
                match ctx.drain_jobs() {
                    Ok(()) => return true,
                    Err(error) => drop(error.into_value(&ctx)),
                }
            }
            false
        })
    }
}

fn install<'js>(
    ctx: &Ctx<'js>,
    host: &Arc<Host>,
    turn: &Arc<Mutex<Arc<Turn>>>,
    clock: &Arc<Clock>,
    helpers: &str,
) -> rquickjs::Result<()> {
    let native = Object::new(ctx.clone())?;
    let (h, t, c) = (Arc::clone(host), Arc::clone(turn), Arc::clone(clock));
    native.set(
        "call",
        Function::new(
            ctx.clone(),
            move |ctx: Ctx<'js>, op: String, args: JsString<'js>| {
                // The interrupt handler is polled rarely; without this a loop of slow
                // host calls would run far past the deadline.
                if c.expired() {
                    return Err(Exception::throw_message(
                        &ctx,
                        "deadline: turn time is over",
                    ));
                }
                let args = args.to_cstring().map_err(|_| text_too_large(&ctx))?;
                let result = c.host_call(|| {
                    let args = parse_arguments(args.as_bytes())?;
                    h.call(&op, args, &lock(&t))
                });
                match result {
                    Ok(value) => to_js(&ctx, &value),
                    Err(error) => Err(Exception::throw_message(&ctx, &error.to_string())),
                }
            },
        )?,
    )?;
    let t = Arc::clone(turn);
    native.set(
        "print",
        Function::new(ctx.clone(), move |ctx: Ctx<'js>, line: JsString<'js>| {
            let line = line.to_cstring().map_err(|_| text_too_large(&ctx))?;
            lock(&t).print(&String::from_utf8_lossy(line.as_bytes()));
            rquickjs::Result::Ok(())
        })?,
    )?;
    let bootstrap: Function = ctx.eval(BOOTSTRAP)?;
    let api: Object = bootstrap.call((native,))?;
    let mut options = EvalOptions::default();
    options.strict = false;
    options.filename = Some("helpers.js".into());
    ctx.eval_with_options::<(), _>(helpers, options)?;
    if let Err(error) = ctx.drain_jobs() {
        let value = error.into_value(ctx)?;
        return Err(ctx.throw(value));
    }
    ctx.store_userdata(api)
        .map_err(|_| Exception::throw_message(ctx, "userdata is in use"))?;
    Ok(())
}

fn text_too_large(ctx: &Ctx<'_>) -> rquickjs::Error {
    Exception::throw_message(
        ctx,
        "the text is too large for the free heap; use a shorter one",
    )
}

fn private_api<'js>(ctx: &Ctx<'js>) -> rquickjs::Result<Object<'js>> {
    ctx.userdata::<Object<'js>>()
        .map(|api| api.clone())
        .ok_or_else(|| Exception::throw_message(ctx, "session is not set up"))
}

fn to_js<'js>(ctx: &Ctx<'js>, value: &Value) -> rquickjs::Result<JsValue<'js>> {
    ctx.json_parse(value.to_string())
}

struct Arguments {
    json: Value,
    bytes: usize,
}

fn parse_arguments(raw: &[u8]) -> Result<Arguments> {
    let bytes = raw.len();
    if bytes > MAX_ARGUMENT_BYTES {
        return Err(RlmError::Invalid(format!(
            "the arguments are {bytes} bytes of JSON; one call may pass at most \
             {MAX_ARGUMENT_BYTES}"
        )));
    }
    let json = serde_json::from_str(&replace_lone_surrogates(&String::from_utf8_lossy(raw)))?;
    Ok(Arguments { json, bytes })
}

/// `JSON.stringify` writes paired surrogates as text, so any `\ud8xx`..`\udfxx` escape is a
/// lone one, which serde rejects.
fn replace_lone_surrogates(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    let mut rest = json;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        let escape = &rest.as_bytes()[at..];
        let lone = matches!(escape, [_, b'u', b'd', b'8'..=b'9' | b'a'..=b'f', _, _, ..]);
        let len = if lone { 6 } else { 2 };
        out.push_str(if lone {
            "\u{fffd}"
        } else {
            &rest[at..at + len]
        });
        rest = &rest[at + len..];
    }
    out.push_str(rest);
    out
}

struct Host {
    wall: Mutex<ScopeWall>,
    searcher: Mutex<Searcher>,
    store: Mutex<Store>,
    scopes: Vec<String>,
    write_scope: String,
    session_id: String,
    limits: Limits,
    archive: Option<ArchiveConfig>,
    /// `infer.run` calls the session may still make.
    subcalls_left: Mutex<usize>,
    saves_left: Mutex<usize>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct QueryOpts {
    params: Vec<Value>,
    scope: QueryScope,
}

#[derive(Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum QueryScope {
    #[default]
    Local,
    Archive,
    All,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ReadOpts {
    before: u32,
    after: u32,
    hydrate: bool,
}

impl Default for ReadOpts {
    fn default() -> Self {
        Self {
            before: 3,
            after: 3,
            hydrate: false,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
struct InferOpts {
    model: Option<String>,
    system: Option<String>,
    schema: Option<Value>,
    json: bool,
    max_tokens: Option<u32>,
}

impl Host {
    fn call(&self, op: &str, args: Arguments, turn: &Turn) -> Result<Value> {
        let Arguments { json: args, bytes } = args;
        match op {
            "query" => {
                let (sql, opts): (String, Option<QueryOpts>) = parse(args)?;
                Ok(serde_json::to_value(
                    self.query(&sql, &opts.unwrap_or_default())?,
                )?)
            }
            "search" => {
                let (query, opts): (String, Option<Value>) = parse(args)?;
                let opts: SearchOpts = parse(opts.unwrap_or_else(|| json!({})))?;
                bounded(&lock(&self.searcher).search(&query, &opts)?)
            }
            "read" => {
                let (session, seq, opts): (String, i64, Option<ReadOpts>) = parse(args)?;
                let opts = opts.unwrap_or_default();
                let rows = lock(&self.wall).read(
                    &session,
                    seq,
                    opts.before as _,
                    opts.after as _,
                    opts.hydrate,
                )?;
                Ok(serde_json::to_value(rows)?)
            }
            "save" => {
                let (mut strategy,): (Map<String, Value>,) = parse(args)?;
                strategy.insert("verifiedBySession".into(), json!(self.session_id));
                let strategy: Strategy = parse(Value::Object(strategy))?;
                let mut left = lock(&self.saves_left);
                if *left == 0 {
                    return Err(RlmError::Budget(format!(
                        "all {MAX_SAVES} strategies.save calls of this session are used"
                    )));
                }
                let mut store = lock(&self.store);
                let saved = store.list_strategies(&self.write_scope)?;
                if saved.len() >= MAX_STRATEGIES && saved.iter().all(|s| s.name != strategy.name) {
                    return Err(RlmError::Budget(format!(
                        "the scope already has {MAX_STRATEGIES} strategies; reuse a name to \
                         replace one"
                    )));
                }
                store.save_strategy(&self.write_scope, &strategy)?;
                *left -= 1;
                Ok(Value::Null)
            }
            "list" => {
                let store = lock(&self.store);
                let mut all = store.list_strategies(&self.write_scope)?;
                for scope in self.scopes.iter().filter(|s| **s != self.write_scope) {
                    all.extend(store.list_strategies(scope)?);
                }
                bounded(&all)
            }
            "remaining" => Ok(json!(*lock(&self.subcalls_left))),
            "infer" => {
                let (id, prompt, opts): (u64, String, Option<InferOpts>) = parse(args)?;
                let opts = opts.unwrap_or_default();
                let in_flight = turn.in_flight_bytes.load(Ordering::Relaxed);
                if in_flight + bytes > MAX_IN_FLIGHT_BYTES {
                    return Err(RlmError::Budget(format!(
                        "{in_flight} bytes of infer.run requests are in flight; await some before \
                         sending {bytes} more (at most {MAX_IN_FLIGHT_BYTES})"
                    )));
                }
                let mut left = lock(&self.subcalls_left);
                *left = left.checked_sub(1).ok_or_else(|| {
                    RlmError::Budget(format!(
                        "all {} infer.run calls of this session are used",
                        self.limits.max_subcalls
                    ))
                })?;
                let request = SubModelRequest {
                    prompt,
                    system: opts.system,
                    model: opts.model,
                    max_tokens: opts.max_tokens,
                    schema: opts.schema,
                    json: opts.json,
                };
                turn.in_flight_bytes.fetch_add(bytes, Ordering::Relaxed);
                lock(&turn.launches).push((id, bytes, request));
                Ok(Value::Null)
            }
            _ => Err(RlmError::Invalid(format!("unknown host call {op}"))),
        }
    }

    fn query(&self, sql: &str, opts: &QueryOpts) -> Result<QueryResult> {
        let archive = match (&opts.scope, &self.archive) {
            (QueryScope::Local, _) => None,
            (_, Some(archive)) => Some(archive),
            (_, None) => {
                return Err(RlmError::Invalid(
                    "no archive is configured for this session".into(),
                ));
            }
        };
        // The archive only ever sees SQL the local wall has already accepted.
        let local = lock(&self.wall).query(sql, &opts.params)?;
        let Some(archive) = archive else {
            return Ok(local);
        };
        let mut remote = self.recap(archive_query(archive, sql, &opts.params, &self.scopes)?);
        if opts.scope == QueryScope::Archive {
            remote.truncated |= keep_within_budget(&mut remote.rows);
            return Ok(remote);
        }
        let mut columns = local.columns;
        for column in remote.columns {
            if !columns.contains(&column) {
                columns.push(column);
            }
        }
        if !columns.iter().any(|column| column == "_source") {
            columns.push("_source".into());
        }
        let tag = |rows: Vec<Map<String, Value>>, source: &'static str| {
            rows.into_iter().map(move |mut row| {
                row.insert("_source".into(), json!(source));
                row
            })
        };
        let mut rows = tag(local.rows, "local")
            .chain(tag(remote.rows, "archive"))
            .collect();
        let cut = keep_within_budget(&mut rows);
        Ok(QueryResult {
            columns,
            rows,
            truncated: cut || local.truncated || remote.truncated,
            elapsed_ms: local.elapsed_ms + remote.elapsed_ms,
        })
    }

    fn recap(&self, mut result: QueryResult) -> QueryResult {
        result.truncated |= result.rows.len() > self.limits.row_cap;
        result.rows.truncate(self.limits.row_cap);
        for column in &mut result.columns {
            *column = scrub(column).into_owned();
        }
        for row in &mut result.rows {
            *row = std::mem::take(row)
                .into_iter()
                .map(|(key, cell)| (scrub(&key).into_owned(), self.recap_cell(cell)))
                .collect();
        }
        result
    }

    fn recap_cell(&self, cell: Value) -> Value {
        let text = match cell {
            Value::String(text) => text,
            // SQL cells are scalars; anything nested is flattened so it cannot dodge the scrub.
            Value::Array(_) | Value::Object(_) => cell.to_string(),
            scalar => return scalar,
        };
        let clean = scrub(&text);
        let extra = clean.chars().count().saturating_sub(self.limits.cell_chars);
        if extra == 0 {
            return Value::String(clean.into_owned());
        }
        let kept: String = clean.chars().take(self.limits.cell_chars).collect();
        Value::String(format!("{kept}…[+{extra} chars]"))
    }
}

/// A list of objects as JSON, within the byte budget for host results.
fn bounded(items: &impl serde::Serialize) -> Result<Value> {
    let mut rows: Vec<Map<String, Value>> = serde_json::from_value(serde_json::to_value(items)?)?;
    if keep_within_budget(&mut rows) {
        mark_truncated(&mut rows);
    }
    Ok(serde_json::to_value(rows)?)
}

fn archive_query(
    archive: &ArchiveConfig,
    sql: &str,
    params: &[Value],
    scopes: &[String],
) -> Result<QueryResult> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(ARCHIVE_TIMEOUT))
        .max_redirects(0)
        .build()
        .into();
    let failed = |error: ureq::Error| RlmError::Invalid(format!("archive: {error}"));
    agent
        .post(format!("{}/archive/sql", archive.url.trim_end_matches('/')))
        .header("Authorization", format!("Bearer {}", archive.token))
        .send_json(json!({"sql": sql, "params": params, "scopes": scopes}))
        .map_err(failed)?
        .body_mut()
        .read_json()
        .map_err(failed)
}

fn parse<T: serde::de::DeserializeOwned>(value: Value) -> Result<T> {
    serde_json::from_value(value).map_err(|error| RlmError::Invalid(format!("arguments: {error}")))
}

fn js_setup(error: rquickjs::Error) -> RlmError {
    RlmError::Js(format!("session setup: {error}"))
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn cap(text: &str, max: usize) -> String {
    let extra = text.chars().count().saturating_sub(max);
    if extra == 0 {
        return text.to_owned();
    }
    let kept: String = text.chars().take(max).collect();
    format!("{kept}…[+{extra} chars]")
}
