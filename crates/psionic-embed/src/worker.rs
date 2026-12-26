//! One OS thread that owns the model, started on demand and stopped when idle to free its memory.

use anyhow::{Context, Result, anyhow};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::Duration;

pub(crate) trait Engine {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

type Loader = dyn Fn() -> Result<Box<dyn Engine>> + Send + Sync;
type Reply = Result<Vec<Vec<f32>>>;

struct Job {
    texts: Vec<String>,
    reply: mpsc::Sender<Reply>,
}

/// The only sender to the running thread: jobs are sent and the idle exit is decided under this lock,
/// so a job can never land in the queue of a thread that is about to stop.
type Slot = Mutex<Option<mpsc::Sender<Job>>>;

pub(crate) struct Worker {
    slot: Arc<Slot>,
    loader: Arc<Loader>,
    idle: Duration,
}

impl Worker {
    pub(crate) fn new(
        idle: Duration,
        loader: impl Fn() -> Result<Box<dyn Engine>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            slot: Arc::default(),
            loader: Arc::new(loader),
            idle,
        }
    }

    /// Embed `texts` on the worker thread and block until it answers.
    pub(crate) fn embed(&self, texts: Vec<String>) -> Reply {
        let (reply, answer) = mpsc::channel();
        self.submit(Job { texts, reply })?;
        // A panic in the worker drops `reply`, which ends this wait.
        answer
            .recv()
            .map_err(|_| anyhow!("embedding worker stopped before answering"))?
    }

    fn submit(&self, job: Job) -> Result<()> {
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let job = match slot.as_ref() {
            Some(sender) => match sender.send(job) {
                Ok(()) => return Ok(()),
                // The thread panicked; start another.
                Err(mpsc::SendError(job)) => job,
            },
            None => job,
        };
        let (sender, jobs) = mpsc::channel();
        sender
            .send(job)
            .map_err(|_| anyhow!("embedding worker queue closed"))?;
        let (shared, loader, idle) = (self.slot.clone(), self.loader.clone(), self.idle);
        std::thread::Builder::new()
            .name("psionic-embed".to_owned())
            .spawn(move || run(&shared, &*loader, idle, &jobs))
            .context("start embedding worker")?;
        *slot = Some(sender);
        Ok(())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the queue stops the thread without waiting for the idle timeout.
        self.slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
    }
}

fn run(slot: &Slot, loader: &Loader, idle: Duration, jobs: &mpsc::Receiver<Job>) {
    let mut engine: Option<Box<dyn Engine>> = None;
    loop {
        let job = match jobs.recv_timeout(idle) {
            Ok(job) => job,
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
                match jobs.try_recv() {
                    Ok(job) => job,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                    Err(mpsc::TryRecvError::Empty) => {
                        *slot = None;
                        return;
                    }
                }
            }
        };
        let result = match &mut engine {
            Some(engine) => engine.embed(&job.texts),
            None => loader().and_then(|loaded| engine.insert(loaded).embed(&job.texts)),
        };
        // The caller may have gone away; nothing is left to tell it.
        let _ = job.reply.send(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{bail, ensure};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::time::Instant;

    #[derive(Default)]
    struct Counts {
        loaded: AtomicUsize,
        dropped: AtomicUsize,
    }

    struct Fake(Arc<Counts>);

    impl Engine for Fake {
        fn embed(&mut self, texts: &[String]) -> Reply {
            assert!(texts[0] != "panic", "engine panic requested by the test");
            Ok(texts.iter().map(|t| vec![t.len() as f32]).collect())
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            self.0.dropped.fetch_add(1, SeqCst);
        }
    }

    fn worker(idle: Duration) -> (Worker, Arc<Counts>) {
        let counts = Arc::new(Counts::default());
        let shared = counts.clone();
        let worker = Worker::new(idle, move || {
            shared.loaded.fetch_add(1, SeqCst);
            Ok(Box::new(Fake(shared.clone())))
        });
        (worker, counts)
    }

    fn wait_for_drops(counts: &Counts, expected: usize) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        while counts.dropped.load(SeqCst) < expected {
            ensure!(Instant::now() < deadline, "engine was never unloaded");
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }

    #[test]
    fn unloads_when_idle_and_reloads_on_demand() -> Result<()> {
        let (worker, counts) = worker(Duration::from_millis(200));
        assert_eq!(counts.loaded.load(SeqCst), 0);
        assert_eq!(worker.embed(vec!["ab".into()])?, vec![vec![2.0]]);
        worker.embed(vec!["abc".into()])?;
        assert_eq!(counts.loaded.load(SeqCst), 1);
        wait_for_drops(&counts, 1)?;
        assert_eq!(worker.embed(vec!["abcd".into()])?, vec![vec![4.0]]);
        assert_eq!(counts.loaded.load(SeqCst), 2);
        Ok(())
    }

    #[test]
    fn no_job_is_lost_while_the_worker_is_stopping() -> Result<()> {
        let (worker, _) = worker(Duration::from_micros(50));
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        for i in 0..300 {
                            worker.embed(vec!["x".into()])?;
                            std::thread::sleep(Duration::from_micros(i % 120));
                        }
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                match handle.join() {
                    Ok(result) => result?,
                    Err(_) => bail!("caller thread panicked"),
                }
            }
            Ok(())
        })
    }

    #[test]
    fn dropping_the_worker_unloads_at_once() -> Result<()> {
        let (worker, counts) = worker(Duration::from_secs(3600));
        worker.embed(vec!["x".into()])?;
        drop(worker);
        wait_for_drops(&counts, 1)
    }

    #[test]
    fn load_errors_reach_the_caller_and_are_retried() -> Result<()> {
        let attempts = AtomicUsize::new(0);
        let worker = Worker::new(Duration::from_secs(60), move || {
            if attempts.fetch_add(1, SeqCst) == 0 {
                bail!("no model");
            }
            Ok(Box::new(Fake(Arc::default())))
        });
        let Err(error) = worker.embed(vec!["x".into()]) else {
            panic!("the first load must fail");
        };
        assert_eq!(error.to_string(), "no model");
        worker.embed(vec!["x".into()])?;
        Ok(())
    }

    #[test]
    fn a_panicking_engine_is_an_error_and_is_replaced() -> Result<()> {
        let (worker, counts) = worker(Duration::from_secs(60));
        assert!(worker.embed(vec!["panic".into()]).is_err());
        wait_for_drops(&counts, 1)?;
        // The queue closes just after the engine drops, so one more call may still hit the dying thread.
        if worker.embed(vec!["ab".into()]).is_err() {
            worker.embed(vec!["ab".into()])?;
        }
        assert_eq!(counts.loaded.load(SeqCst), 2);
        Ok(())
    }
}
