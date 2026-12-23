//! The threads of the queue. The first one prepares and submits, so the
//! application does not wait for that. The second one waits for the GPU, then
//! signals fences and presents, so the first one can prepare the next frame.
//! Each thread does its jobs in order. It starts with its first job and stays
//! until the device is destroyed. With `A5VK_ASYNC_SUBMIT=0`, only submissions
//! that wait for a later host signal use the first thread.

use std::collections::VecDeque;
use std::io;
use crate::boundary::lock;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

type Work = Box<dyn FnOnce() + Send + 'static>;

/// The thread that does a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Submit,
    Complete,
}

#[derive(Default)]
struct LaneState {
    jobs: VecDeque<Work>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Jobs that wait or run.
    unfinished: usize,
}

#[derive(Default)]
struct Pending {
    lanes: [LaneState; 2],
    stop: bool,
    generation: u64,
}

impl Pending {
    fn active(&self) -> bool {
        self.lanes.iter().any(|lane| lane.unfinished > 0)
    }
}

#[derive(Default)]
struct Shared {
    pending: Mutex<Pending>,
    idle: Condvar,
    /// For each lane: a new job, or the request to stop.
    work: [Condvar; 2],
}

#[derive(Clone, Default)]
pub(crate) struct QueueExecutor {
    shared: Arc<Shared>,
}

impl QueueExecutor {
    pub(crate) fn busy(&self) -> bool {
        lock(&self.shared.pending).active()
    }

    /// The second thread has work: the GPU, or a present after it.
    pub(crate) fn completing(&self) -> bool {
        lock(&self.shared.pending).lanes[Lane::Complete as usize].unfinished > 0
    }

    /// Publish work only after the drain thread has been started successfully.
    /// The mutex prevents the new thread from observing an empty queue before
    /// its first job is published. A thread/queue allocation failure consumes
    /// no Vulkan synchronization objects.
    pub(crate) fn enqueue(&self, lane: Lane, work: Work) -> io::Result<()> {
        let mut pending = lock(&self.shared.pending);
        let state = &mut pending.lanes[lane as usize];
        state.jobs.try_reserve(1).map_err(io::Error::other)?;
        if state.thread.is_none() {
            let shared = self.shared.clone();
            let name = match lane {
                Lane::Submit => "a5vk-queue",
                Lane::Complete => "a5vk-complete",
            };
            state.thread = Some(std::thread::Builder::new().name(name.into())
                .spawn(move || drain(&shared, lane))?);
        }
        state.jobs.push_back(work);
        state.unfinished += 1;
        self.shared.work[lane as usize].notify_one();
        Ok(())
    }

    pub(crate) fn wait_idle(&self) {
        let mut pending = lock(&self.shared.pending);
        while pending.active() {
            pending = self.shared.idle.wait(pending).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Complete all jobs and end the threads, so that they cannot survive the
    /// device or an unload of the driver.
    pub(crate) fn shutdown(&self) {
        self.wait_idle();
        let threads = {
            let mut pending = lock(&self.shared.pending);
            pending.stop = true;
            self.shared.work.iter().for_each(Condvar::notify_all);
            pending.lanes.each_mut().map(|lane| lane.thread.take())
        };
        for thread in threads.into_iter().flatten() {
            let _ = thread.join();
        }
        lock(&self.shared.pending).stop = false;
    }

    pub(crate) fn generation(&self) -> u64 {
        lock(&self.shared.pending).generation
    }

    pub(crate) fn notify_progress(&self) {
        let mut pending = lock(&self.shared.pending);
        pending.generation = pending.generation.wrapping_add(1);
        self.shared.idle.notify_all();
    }

    /// Wait for an intermediate result (e.g. an occlusion query) or completion
    /// of the queue. The caller must inspect that result again after waking.
    pub(crate) fn wait_for_progress(&self, observed: u64) -> Option<u64> {
        let mut pending = lock(&self.shared.pending);
        while pending.active() && pending.generation == observed {
            pending = self.shared.idle.wait(pending).unwrap_or_else(PoisonError::into_inner);
        }
        (pending.generation != observed).then_some(pending.generation)
    }

    /// The same, for `timeout` or less.
    pub(crate) fn wait_for_progress_timeout(&self, observed: u64, timeout: Duration) {
        let pending = lock(&self.shared.pending);
        let _ = self.shared.idle.wait_timeout_while(pending, timeout, |pending| {
            pending.active() && pending.generation == observed
        });
    }
}

fn drain(shared: &Shared, lane: Lane) {
    let mut pending = lock(&shared.pending);
    loop {
        let Some(job) = pending.lanes[lane as usize].jobs.pop_front() else {
            if pending.stop {
                return;
            }
            pending = shared.work[lane as usize].wait(pending).unwrap_or_else(PoisonError::into_inner);
            continue;
        };
        drop(pending);
        // A queued submission catches execution panics and marks its device
        // lost. Keep the queue's idle condition live even if that callback
        // unexpectedly panics while reporting the error.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        pending = lock(&shared.pending);
        pending.lanes[lane as usize].unfinished -= 1;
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
        executor.enqueue(Lane::Submit, Box::new(move || {
            assert_eq!(first.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
            first.signal_fence(2).unwrap();
        })).unwrap();
        let second = sync.clone();
        executor.enqueue(Lane::Submit, Box::new(move || {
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
        assert!(executor.shared.pending.lock().unwrap().lanes.iter().all(|lane| lane.thread.is_none()));
    }

    #[test]
    fn one_thread_runs_all_jobs_until_shutdown() {
        let executor = QueueExecutor::default();
        let ids = Arc::new(Mutex::new(Vec::new()));
        let run = |executor: &QueueExecutor| {
            let ids = ids.clone();
            executor.enqueue(Lane::Submit, Box::new(move || ids.lock().unwrap().push(std::thread::current().id()))).unwrap();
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
    fn a_completion_does_not_stop_the_next_submission() {
        let executor = QueueExecutor::default();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        sync.insert_fence(2, false).unwrap();
        sync.insert_fence(3, false).unwrap();
        let (gpu, submit) = (sync.clone(), sync.clone());
        executor.enqueue(Lane::Complete, Box::new(move || {
            assert_eq!(gpu.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
            gpu.signal_fence(2).unwrap();
        })).unwrap();
        executor.enqueue(Lane::Submit, Box::new(move || submit.signal_fence(3).unwrap())).unwrap();
        assert_eq!(sync.wait_fences(&[3], true, 1_000_000_000), vk::Result::SUCCESS);
        // The queue is idle only when both lanes are.
        assert!(executor.busy());
        assert_eq!(sync.fence_status(2), vk::Result::NOT_READY);
        sync.set_event(1).unwrap();
        executor.wait_idle();
        assert_eq!(sync.fence_status(2), vk::Result::SUCCESS);
        executor.shutdown();
    }

    #[test]
    fn a_progress_wait_has_a_time_limit() {
        let executor = QueueExecutor::default();
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        let worker = sync.clone();
        let observed = executor.generation();
        executor.enqueue(Lane::Submit, Box::new(move || {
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
        executor.enqueue(Lane::Submit, Box::new(move || {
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
        executor.enqueue(Lane::Submit, Box::new(move || {
            worker.notify_progress();
            assert_eq!(worker_sync.wait_events(&[1], u64::MAX), vk::Result::SUCCESS);
        })).unwrap();
        assert!(executor.wait_for_progress(observed).is_some());
        assert!(executor.busy());
        sync.set_event(1).unwrap();
        executor.wait_idle();
    }
}
