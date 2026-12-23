//! The queue thread. Submissions and presents run on it in order, so the
//! application does not wait for them. The thread starts with the first job
//! and stays until the device is destroyed. With `A5VK_ASYNC_SUBMIT=0`, only
//! submissions that wait for a later host signal use it.

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

type Work = Box<dyn FnOnce() + Send + 'static>;

#[derive(Default)]
struct Pending {
    jobs: VecDeque<Work>,
    active: bool,
    stop: bool,
    generation: u64,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    pending: Mutex<Pending>,
    idle: Condvar,
    /// A new job, or the request to stop.
    work: Condvar,
}

#[derive(Clone, Default)]
pub(crate) struct QueueExecutor {
    shared: Arc<Shared>,
}

impl QueueExecutor {
    pub(crate) fn busy(&self) -> bool {
        self.shared.pending.lock().unwrap().active
    }

    /// Publish work only after the drain thread has been started successfully.
    /// The mutex prevents the new thread from observing an empty queue before
    /// its first job is published. A thread/queue allocation failure consumes
    /// no Vulkan synchronization objects.
    pub(crate) fn enqueue(&self, work: Work) -> io::Result<()> {
        let mut pending = self.shared.pending.lock().unwrap();
        pending.jobs.try_reserve(1).map_err(io::Error::other)?;
        if pending.thread.is_none() {
            let shared = self.shared.clone();
            pending.thread = Some(std::thread::Builder::new().name("a5vk-queue".into())
                .spawn(move || drain(&shared))?);
        }
        pending.active = true;
        pending.jobs.push_back(work);
        self.shared.work.notify_one();
        Ok(())
    }

    pub(crate) fn wait_idle(&self) {
        let mut pending = self.shared.pending.lock().unwrap();
        while pending.active {
            pending = self.shared.idle.wait(pending).unwrap();
        }
    }

    /// Complete all jobs and end the thread, so that it cannot survive the
    /// device or an unload of the driver.
    pub(crate) fn shutdown(&self) {
        self.wait_idle();
        let thread = {
            let mut pending = self.shared.pending.lock().unwrap();
            pending.stop = true;
            self.shared.work.notify_all();
            pending.thread.take()
        };
        if let Some(thread) = thread {
            let _ = thread.join();
        }
        self.shared.pending.lock().unwrap().stop = false;
    }

    pub(crate) fn generation(&self) -> u64 {
        self.shared.pending.lock().unwrap().generation
    }

    pub(crate) fn notify_progress(&self) {
        let mut pending = self.shared.pending.lock().unwrap();
        pending.generation = pending.generation.wrapping_add(1);
        self.shared.idle.notify_all();
    }

    /// Wait for an intermediate result (e.g. an occlusion query) or completion
    /// of the queue. The caller must inspect that result again after waking.
    pub(crate) fn wait_for_progress(&self, observed: u64) -> Option<u64> {
        let mut pending = self.shared.pending.lock().unwrap();
        while pending.active && pending.generation == observed {
            pending = self.shared.idle.wait(pending).unwrap();
        }
        (pending.generation != observed).then_some(pending.generation)
    }

    /// The same, for `timeout` or less.
    pub(crate) fn wait_for_progress_timeout(&self, observed: u64, timeout: Duration) {
        let pending = self.shared.pending.lock().unwrap();
        let _ = self.shared.idle.wait_timeout_while(pending, timeout, |pending| {
            pending.active && pending.generation == observed
        });
    }
}

fn drain(shared: &Shared) {
    loop {
        let job = {
            let mut pending = shared.pending.lock().unwrap();
            loop {
                if let Some(job) = pending.jobs.pop_front() {
                    break job;
                }
                if pending.active {
                    pending.active = false;
                    pending.generation = pending.generation.wrapping_add(1);
                    shared.idle.notify_all();
                }
                if pending.stop {
                    return;
                }
                pending = shared.work.wait(pending).unwrap();
            }
        };
        // A queued submission catches execution panics and marks its device
        // lost. Keep the queue's idle condition live even if that callback
        // unexpectedly panics while reporting the error.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut pending = shared.pending.lock().unwrap();
        pending.generation = pending.generation.wrapping_add(1);
        shared.idle.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::SyncState;
    use ash::vk;

    #[test]
    fn host_event_can_be_signaled_after_enqueue_and_jobs_stay_ordered() {
        let executor = QueueExecutor::default();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        sync.insert_fence(2, false).unwrap();
        sync.insert_fence(3, false).unwrap();
        let first = sync.clone();
        executor.enqueue(Box::new(move || {
            assert_eq!(first.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
            first.signal_fence(2).unwrap();
        })).unwrap();
        let second = sync.clone();
        executor.enqueue(Box::new(move || {
            assert_eq!(second.fence_status(2), vk::Result::SUCCESS);
            second.signal_fence(3).unwrap();
        })).unwrap();
        assert!(executor.busy());
        assert_eq!(sync.wait_fences(&[3], true, 0), vk::Result::TIMEOUT);
        sync.set_event(1).unwrap();
        assert_eq!(sync.wait_fences(&[3], true, 1_000_000_000), vk::Result::SUCCESS);
        executor.wait_idle();
        assert!(!executor.busy());
        executor.shutdown();
        assert!(executor.shared.pending.lock().unwrap().thread.is_none());
    }

    #[test]
    fn one_thread_runs_all_jobs_until_shutdown() {
        let executor = QueueExecutor::default();
        let ids = Arc::new(Mutex::new(Vec::new()));
        let run = |executor: &QueueExecutor| {
            let ids = ids.clone();
            executor.enqueue(Box::new(move || ids.lock().unwrap().push(std::thread::current().id()))).unwrap();
            executor.wait_idle();
        };
        run(&executor);
        run(&executor);
        executor.shutdown();
        // The queue also works again after a shutdown.
        run(&executor);
        executor.shutdown();
        let ids = ids.lock().unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[0], ids[1]);
    }

    #[test]
    fn a_progress_wait_has_a_time_limit() {
        let executor = QueueExecutor::default();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        let worker = sync.clone();
        let observed = executor.generation();
        executor.enqueue(Box::new(move || {
            assert_eq!(worker.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
        })).unwrap();
        executor.wait_for_progress_timeout(observed, Duration::from_millis(1));
        assert!(executor.busy());
        sync.set_event(1).unwrap();
        executor.wait_for_progress_timeout(observed, Duration::from_secs(10));
        assert_ne!(executor.generation(), observed);
        executor.shutdown();
    }

    #[test]
    fn device_loss_releases_queue_wait_and_idle() {
        let executor = QueueExecutor::default();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        sync.insert_fence(2, false).unwrap();
        let worker = sync.clone();
        executor.enqueue(Box::new(move || {
            assert_eq!(worker.wait_events(&[1], u64::MAX), vk::Result::ERROR_DEVICE_LOST);
        })).unwrap();
        sync.mark_lost();
        executor.wait_idle();
        assert_eq!(sync.wait_fences(&[2], true, 1_000_000_000), vk::Result::ERROR_DEVICE_LOST);
    }

    #[test]
    fn intermediate_progress_wakes_waiter_before_queue_idle() {
        let executor = QueueExecutor::default();
        let worker = executor.clone();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        let worker_sync = sync.clone();
        let observed = executor.generation();
        executor.enqueue(Box::new(move || {
            worker.notify_progress();
            assert_eq!(worker_sync.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
        })).unwrap();
        assert!(executor.wait_for_progress(observed).is_some());
        assert!(executor.busy());
        sync.set_event(1).unwrap();
        executor.wait_idle();
    }
}
