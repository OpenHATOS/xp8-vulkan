//! CPU-side Vulkan fence, semaphore and event state for both submission paths.
//!
//! Keep this mutex independent of the device's GPU submission mutex. A host
//! waiter must be able to time out while another thread is waiting on a GPU
//! fence. Signal only after the associated work and cache operations complete.
//! Deferred queue execution uses the same condition variables for host waits.
//! A timeline semaphore is a counter here: a queue or host wait compares it and
//! does not consume it, and a queue signal comes after the GPU has completed
//! the batch. Kernel sync objects remain separate work.

use crate::events::EventSet;
use ash::vk;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type SyncResult<T> = Result<T, vk::Result>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Semaphore {
    Binary(bool),
    Timeline(u64),
}

#[derive(Default)]
struct State {
    fences: HashMap<u64, bool>,
    semaphores: HashMap<u64, Semaphore>,
    events: EventSet,
    lost: bool,
}

/// The semaphores of one batch of a queue submission. A timeline semaphore has
/// the value to wait for or to signal.
#[derive(Debug, Default)]
pub(crate) struct BatchSemaphores {
    pub(crate) waits: Vec<u64>,
    pub(crate) timeline_waits: Vec<(u64, u64)>,
    pub(crate) signals: Vec<u64>,
    pub(crate) timeline_signals: Vec<(u64, u64)>,
}

/// Device-owned synchronization state. Handles are allocated by the ICD.
#[derive(Default)]
pub struct SyncState {
    state: Mutex<State>,
    changed: Condvar,
    /// Outside the mutex: every command reads it.
    lost_by_panic: AtomicBool,
    /// Waits of the queue threads, not of the application.
    queue_waits: AtomicUsize,
}

impl SyncState {
    fn lock(&self) -> SyncResult<MutexGuard<'_, State>> {
        let state = self
            .state
            .lock()
            .map_err(|_| vk::Result::ERROR_DEVICE_LOST)?;
        if state.lost {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        Ok(state)
    }

    /// Do a wait on a queue thread, so that [`queue_waits`](Self::queue_waits)
    /// shows it.
    pub(crate) fn wait_on_queue(&self, wait: impl FnOnce(&Self) -> vk::Result) -> vk::Result {
        self.queue_waits.fetch_add(1, Ordering::AcqRel);
        let result = wait(self);
        self.queue_waits.fetch_sub(1, Ordering::AcqRel);
        result
    }

    /// A queue thread waits for a semaphore or an event.
    pub(crate) fn queue_waits(&self) -> bool {
        self.queue_waits.load(Ordering::Acquire) > 0
    }

    pub(crate) fn lost_by_panic(&self) -> bool {
        self.lost_by_panic.load(Ordering::Acquire)
    }

    /// [`mark_lost`](Self::mark_lost) after a panic in the driver.
    pub(crate) fn mark_lost_by_panic(&self) {
        self.lost_by_panic.store(true, Ordering::Release);
        self.mark_lost();
    }

    /// Mark loss permanently and wake any host or queue waiters.
    pub fn mark_lost(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.lost = true;
        self.changed.notify_all();
    }

    pub fn insert_fence(&self, id: u64, signaled: bool) -> SyncResult<()> {
        let mut state = self.lock()?;
        insert(&mut state.fences, id, signaled)
    }

    pub fn remove_fence(&self, id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.fences.remove(&id);
        self.changed.notify_all();
    }

    pub fn reset_fences(&self, ids: &[u64]) -> SyncResult<()> {
        let mut state = self.lock()?;
        // Validate the entire set before mutating any of it.
        for id in ids {
            if !state.fences.contains_key(id) {
                return Err(vk::Result::ERROR_UNKNOWN);
            }
        }
        for id in ids {
            state.fences.insert(*id, false);
        }
        Ok(())
    }

    pub fn fence_status(&self, id: u64) -> vk::Result {
        let state = match self.lock() {
            Ok(state) => state,
            Err(e) => return e,
        };
        match state.fences.get(&id) {
            Some(true) => vk::Result::SUCCESS,
            Some(false) => vk::Result::NOT_READY,
            None => vk::Result::ERROR_UNKNOWN,
        }
    }

    pub fn signal_fence(&self, id: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        *state.fences.get_mut(&id).ok_or(vk::Result::ERROR_UNKNOWN)? = true;
        self.changed.notify_all();
        Ok(())
    }

    pub fn wait_fences(&self, ids: &[u64], wait_all: bool, timeout_ns: u64) -> vk::Result {
        if ids.is_empty() {
            return vk::Result::ERROR_UNKNOWN;
        }
        self.wait(timeout_ns, |state| {
            ready(ids.iter().map(|id| state.fences.get(id).copied()), wait_all)
        })
    }

    pub fn insert_event(&self, id: u64) -> SyncResult<()> {
        self.lock()?.events.insert(id)
    }

    pub fn remove_event(&self, id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.events.remove(id);
        self.changed.notify_all();
    }

    pub fn set_event(&self, id: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        state.events.set(id, true)?;
        self.changed.notify_all();
        Ok(())
    }

    pub fn reset_event(&self, id: u64) -> SyncResult<()> {
        self.lock()?.events.set(id, false)
    }

    pub fn event_status(&self, id: u64) -> vk::Result {
        let state = match self.lock() {
            Ok(state) => state,
            Err(e) => return e,
        };
        match state.events.is_set(id) {
            Some(true) => vk::Result::EVENT_SET,
            Some(false) => vk::Result::EVENT_RESET,
            None => vk::Result::ERROR_UNKNOWN,
        }
    }

    /// A VkCmdWaitEvents batch waits for all events without resetting them.
    /// The call site applies the recorded memory barriers after success.
    pub fn wait_events(&self, ids: &[u64], timeout_ns: u64) -> vk::Result {
        if ids.is_empty() {
            return vk::Result::ERROR_UNKNOWN;
        }
        self.wait(timeout_ns, |state| {
            ready(ids.iter().map(|id| state.events.is_set(*id)), true)
        })
    }

    pub fn insert_binary(&self, id: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        insert(&mut state.semaphores, id, Semaphore::Binary(false))
    }

    pub fn insert_timeline(&self, id: u64, initial_value: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        insert(
            &mut state.semaphores,
            id,
            Semaphore::Timeline(initial_value),
        )
    }

    pub fn remove_semaphore(&self, id: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.semaphores.remove(&id);
        self.changed.notify_all();
    }

    pub fn signal_binary(&self, id: u64) -> SyncResult<()> {
        self.signal_binaries(&[id])
    }

    /// Publish an acquired image's semaphore and fence as a single transaction.
    /// Validate both before changing either one so a failed acquire has no
    /// observable partial signal.
    pub(crate) fn signal_acquire(&self, semaphore: u64, fence: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        if semaphore != 0 && state.semaphores.get(&semaphore) != Some(&Semaphore::Binary(false)) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        if fence != 0 && state.fences.get(&fence) != Some(&false) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        if semaphore != 0 {
            state.semaphores.insert(semaphore, Semaphore::Binary(true));
        }
        if fence != 0 {
            state.fences.insert(fence, true);
        }
        self.changed.notify_all();
        Ok(())
    }

    /// Signal all semaphores in a completed submission together.
    pub fn signal_binaries(&self, ids: &[u64]) -> SyncResult<()> {
        let mut state = self.lock()?;
        let mut seen = HashSet::with_capacity(ids.len());
        for id in ids {
            if !seen.insert(*id) || state.semaphores.get(id) != Some(&Semaphore::Binary(false)) {
                return Err(vk::Result::ERROR_UNKNOWN);
            }
        }
        for id in ids {
            state.semaphores.insert(*id, Semaphore::Binary(true));
        }
        self.changed.notify_all();
        Ok(())
    }

    /// A submission needs a fence that is not signalled, or none.
    pub(crate) fn validate_fence(&self, fence: u64) -> SyncResult<()> {
        let state = self.lock()?;
        if fence != 0 && state.fences.get(&fence) != Some(&false) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(())
    }

    /// Sort the semaphores of a batch by type, before the submission consumes
    /// or signals one. A future queue operation may change signal states, so
    /// only types, values and uniqueness are errors here. The values belong to
    /// the semaphores by position, and only a timeline semaphore uses its one.
    ///
    /// The flag is false if a wait must still happen. Such a batch belongs on
    /// the deferred queue, so that the submitting host can signal it.
    pub(crate) fn batch(
        &self,
        mut waits: Vec<u64>,
        wait_values: &[u64],
        mut signals: Vec<u64>,
        signal_values: &[u64],
    ) -> SyncResult<(BatchSemaphores, bool)> {
        let state = self.lock()?;
        let timeline_waits = take_timelines(&state.semaphores, &mut waits, wait_values)?;
        let timeline_signals = take_timelines(&state.semaphores, &mut signals, signal_values)?;
        let ready = waits.iter().all(|id| state.semaphores.get(id) == Some(&Semaphore::Binary(true)))
            && timeline_waits.iter().all(|(id, requested)| {
                matches!(state.semaphores.get(id), Some(Semaphore::Timeline(value)) if value >= requested)
            });
        Ok((BatchSemaphores { waits, timeline_waits, signals, timeline_signals }, ready))
    }

    /// A present and an acquire take only binary semaphores.
    pub(crate) fn all_binary(&self, ids: &[u64]) -> SyncResult<()> {
        let state = self.lock()?;
        if ids.iter().all(|id| matches!(state.semaphores.get(id), Some(Semaphore::Binary(_)))) {
            Ok(())
        } else {
            Err(vk::Result::ERROR_UNKNOWN)
        }
    }

    /// Wait for all input binary semaphores and consume them together. A
    /// timeout or an invalid handle leaves all signal states unchanged.
    pub fn consume_binary(&self, ids: &[u64], timeout_ns: u64) -> vk::Result {
        self.consume_waits(ids, &[], timeout_ns)
    }

    /// The same for all waits of a batch. Timeline values stay.
    pub(crate) fn consume_waits(&self, binary: &[u64], timeline: &[(u64, u64)], timeout_ns: u64) -> vk::Result {
        self.wait(timeout_ns, |state| {
            let binary_ready = ready(
                binary.iter().map(|id| match state.semaphores.get(id) {
                    Some(Semaphore::Binary(signaled)) => Some(*signaled),
                    _ => None,
                }),
                true,
            )?;
            let all_ready = timeline_ready(&state.semaphores, timeline, true)? && binary_ready;
            if all_ready {
                for id in binary {
                    state.semaphores.insert(*id, Semaphore::Binary(false));
                }
            }
            Ok(all_ready)
        })
    }

    /// The timeline signals of a completed batch. A signal that does not
    /// increase the value is invalid use; the value never decreases.
    pub(crate) fn signal_timelines(&self, points: &[(u64, u64)]) -> SyncResult<()> {
        let mut state = self.lock()?;
        for (id, value) in points {
            match state.semaphores.get_mut(id) {
                Some(Semaphore::Timeline(current)) => *current = (*current).max(*value),
                _ => return Err(vk::Result::ERROR_UNKNOWN),
            }
        }
        self.changed.notify_all();
        Ok(())
    }

    pub fn counter_value(&self, id: u64) -> SyncResult<u64> {
        let state = self.lock()?;
        match state.semaphores.get(&id) {
            Some(Semaphore::Timeline(value)) => Ok(*value),
            _ => Err(vk::Result::ERROR_UNKNOWN),
        }
    }

    pub fn signal_timeline(&self, id: u64, value: u64) -> SyncResult<()> {
        let mut state = self.lock()?;
        match state.semaphores.get_mut(&id) {
            Some(Semaphore::Timeline(current)) if value > *current => *current = value,
            _ => return Err(vk::Result::ERROR_UNKNOWN),
        }
        self.changed.notify_all();
        Ok(())
    }

    /// Timeline waits are non-consuming and compare each counter to its
    /// requested value.
    pub fn wait_timeline(
        &self,
        requests: &[(u64, u64)],
        wait_all: bool,
        timeout_ns: u64,
    ) -> vk::Result {
        if requests.is_empty() {
            return vk::Result::ERROR_UNKNOWN;
        }
        self.wait(timeout_ns, |state| timeline_ready(&state.semaphores, requests, wait_all))
    }

    fn wait(
        &self,
        timeout_ns: u64,
        mut condition: impl FnMut(&mut State) -> SyncResult<bool>,
    ) -> vk::Result {
        let start = Instant::now();
        let timeout = Duration::from_nanos(timeout_ns);
        let mut state = match self.lock() {
            Ok(state) => state,
            Err(e) => return e,
        };
        loop {
            if state.lost {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            match condition(&mut state) {
                Ok(true) => return vk::Result::SUCCESS,
                Err(e) => return e,
                Ok(false) => {}
            }
            if timeout_ns == u64::MAX {
                state = match self.changed.wait(state) {
                    Ok(state) => state,
                    Err(_) => return vk::Result::ERROR_DEVICE_LOST,
                };
            } else {
                let remaining = timeout.saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    return vk::Result::TIMEOUT;
                }
                state = match self.changed.wait_timeout(state, remaining) {
                    Ok((state, _)) => state,
                    Err(_) => return vk::Result::ERROR_DEVICE_LOST,
                };
            }
        }
    }
}

/// Move the timeline semaphores of `ids` to the result, each with its value.
fn take_timelines(
    semaphores: &HashMap<u64, Semaphore>,
    ids: &mut Vec<u64>,
    values: &[u64],
) -> SyncResult<Vec<(u64, u64)>> {
    let mut binary = HashSet::with_capacity(ids.len());
    let mut timelines = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        match semaphores.get(id) {
            Some(Semaphore::Binary(_)) if binary.insert(*id) => {}
            Some(Semaphore::Timeline(_)) if values.len() == ids.len() => timelines.push((*id, values[i])),
            _ => return Err(vk::Result::ERROR_UNKNOWN),
        }
    }
    if !timelines.is_empty() {
        ids.retain(|id| binary.contains(id));
    }
    Ok(timelines)
}

fn timeline_ready(
    semaphores: &HashMap<u64, Semaphore>,
    requests: &[(u64, u64)],
    wait_all: bool,
) -> SyncResult<bool> {
    ready(
        requests.iter().map(|(id, requested)| match semaphores.get(id) {
            Some(Semaphore::Timeline(value)) => Some(value >= requested),
            _ => None,
        }),
        wait_all,
    )
}

fn insert<T>(map: &mut HashMap<u64, T>, id: u64, value: T) -> SyncResult<()> {
    if id == 0 {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    match map.entry(id) {
        Entry::Vacant(entry) => {
            entry.insert(value);
            Ok(())
        }
        Entry::Occupied(_) => Err(vk::Result::ERROR_UNKNOWN),
    }
}

fn ready(states: impl Iterator<Item = Option<bool>>, wait_all: bool) -> SyncResult<bool> {
    let mut result = wait_all;
    for state in states {
        let signaled = state.ok_or(vk::Result::ERROR_UNKNOWN)?;
        result = if wait_all {
            result && signaled
        } else {
            result || signaled
        };
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};
    use std::thread;

    #[test]
    fn submission_prevalidation_does_not_consume_waits_or_fence() {
        let sync = SyncState::default();
        sync.insert_binary(1).unwrap();
        sync.insert_binary(2).unwrap();
        sync.insert_fence(3, false).unwrap();
        sync.signal_binary(1).unwrap();
        let batch = |waits: &[u64], signals: &[u64]| {
            sync.batch(waits.to_vec(), &[], signals.to_vec(), &[]).map(|(_, ready)| ready)
        };
        assert!(batch(&[1], &[999]).is_err());
        assert!(batch(&[1, 1], &[2]).is_err());
        assert_eq!(batch(&[1], &[2]), Ok(true));
        assert_eq!(batch(&[2], &[]), Ok(false));
        assert_eq!(sync.fence_status(3), vk::Result::NOT_READY);
        assert!(sync.validate_fence(3).is_ok());
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::SUCCESS);
        assert_eq!(batch(&[1], &[]), Ok(false));
    }

    #[test]
    fn a_batch_sorts_its_semaphores_by_type() {
        let sync = SyncState::default();
        sync.insert_binary(1).unwrap();
        sync.insert_timeline(2, 5).unwrap();
        sync.signal_binary(1).unwrap();
        let (batch, ready) = sync.batch(vec![2, 1, 2], &[5, 9, 3], vec![2], &[8]).unwrap();
        assert!(ready);
        assert_eq!((batch.waits, batch.timeline_waits), (vec![1], vec![(2, 5), (2, 3)]));
        assert_eq!((batch.signals, batch.timeline_signals), (vec![], vec![(2, 8)]));
        assert!(!sync.batch(vec![2], &[6], vec![], &[]).unwrap().1);
        assert!(sync.batch(vec![2], &[], vec![], &[]).is_err());
        assert!(sync.all_binary(&[1]).is_ok());
        assert!(sync.all_binary(&[1, 2]).is_err());
        assert!(sync.signal_acquire(2, 0).is_err());
        // The binary semaphore stays signalled until the timeline value is there.
        assert_eq!(sync.consume_waits(&[1], &[(2, 6)], 0), vk::Result::TIMEOUT);
        sync.signal_timelines(&[(2, 7), (2, 6)]).unwrap();
        assert_eq!(sync.counter_value(2), Ok(7));
        assert_eq!(sync.consume_waits(&[1], &[(2, 6)], 0), vk::Result::SUCCESS);
    }

    #[test]
    fn fence_status_wait_any_all_and_reset() {
        let sync = SyncState::default();
        sync.insert_fence(1, false).unwrap();
        sync.insert_fence(2, true).unwrap();
        assert_eq!(sync.fence_status(1), vk::Result::NOT_READY);
        assert_eq!(sync.wait_fences(&[1, 2], false, 0), vk::Result::SUCCESS);
        assert_eq!(sync.wait_fences(&[1, 2], true, 0), vk::Result::TIMEOUT);
        sync.signal_fence(1).unwrap();
        assert_eq!(sync.wait_fences(&[1, 2], true, 0), vk::Result::SUCCESS);
        assert!(sync.reset_fences(&[1, 999]).is_err());
        assert_eq!(sync.fence_status(1), vk::Result::SUCCESS);
        sync.reset_fences(&[1, 2]).unwrap();
        assert_eq!(sync.wait_fences(&[1, 2], false, 0), vk::Result::TIMEOUT);
        sync.remove_fence(1);
        assert_eq!(sync.fence_status(1), vk::Result::ERROR_UNKNOWN);
    }

    #[test]
    fn fence_timeout_and_cross_thread_signal() {
        let sync = Arc::new(SyncState::default());
        sync.insert_fence(1, false).unwrap();
        let start = Instant::now();
        assert_eq!(sync.wait_fences(&[1], true, 5_000_000), vk::Result::TIMEOUT);
        assert!(start.elapsed() >= Duration::from_millis(5));

        let (sender, receiver) = mpsc::channel();
        let waiter = Arc::clone(&sync);
        let thread = thread::spawn(move || {
            sender
                .send(waiter.wait_fences(&[1], true, u64::MAX))
                .unwrap();
        });
        assert_eq!(
            receiver.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        sync.signal_fence(1).unwrap();
        assert_eq!(
            receiver.recv_timeout(Duration::from_secs(2)).unwrap(),
            vk::Result::SUCCESS
        );
        thread.join().unwrap();
    }

    #[test]
    fn binary_wait_consumes_all_or_none() {
        let sync = SyncState::default();
        sync.insert_binary(1).unwrap();
        sync.insert_binary(2).unwrap();
        assert!(sync.signal_binaries(&[1, 999]).is_err());
        assert!(sync.signal_binaries(&[1, 1]).is_err());
        sync.signal_binary(1).unwrap();
        assert!(sync.signal_binary(1).is_err());
        assert_eq!(sync.consume_binary(&[1, 2], 0), vk::Result::TIMEOUT);
        assert_eq!(sync.consume_binary(&[1, 999], 0), vk::Result::ERROR_UNKNOWN);
        sync.signal_binary(2).unwrap();
        assert_eq!(sync.consume_binary(&[1, 2], 0), vk::Result::SUCCESS);
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::TIMEOUT);
        assert_eq!(sync.consume_binary(&[], 0), vk::Result::SUCCESS);
        sync.signal_binary(1).unwrap();
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::SUCCESS);
    }

    #[test]
    fn timeline_waits_do_not_consume_values() {
        let sync = SyncState::default();
        sync.insert_timeline(1, 4).unwrap();
        sync.insert_timeline(2, 0).unwrap();
        assert_eq!(
            sync.wait_timeline(&[(1, 4), (2, 1)], false, 0),
            vk::Result::SUCCESS
        );
        assert_eq!(
            sync.wait_timeline(&[(1, 4), (2, 1)], true, 0),
            vk::Result::TIMEOUT
        );
        assert!(sync.signal_timeline(1, 4).is_err());
        sync.signal_timeline(2, 1).unwrap();
        assert_eq!(
            sync.wait_timeline(&[(1, 4), (2, 1)], true, 0),
            vk::Result::SUCCESS
        );
        assert_eq!(sync.counter_value(1), Ok(4));
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::ERROR_UNKNOWN);
    }

    #[test]
    fn event_waits_are_non_consuming_and_wake_on_other_thread() {
        let sync = Arc::new(SyncState::default());
        sync.insert_event(1).unwrap();
        sync.insert_event(2).unwrap();
        sync.set_event(1).unwrap();
        assert_eq!(sync.event_status(1), vk::Result::EVENT_SET);
        assert_eq!(sync.event_status(2), vk::Result::EVENT_RESET);
        assert_eq!(sync.wait_events(&[1, 2], 0), vk::Result::TIMEOUT);
        let (sender, receiver) = mpsc::channel();
        let waiter = Arc::clone(&sync);
        let thread = thread::spawn(move || {
            sender.send(waiter.wait_events(&[1, 2], u64::MAX)).unwrap();
        });
        assert_eq!(
            receiver.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        sync.set_event(2).unwrap();
        assert_eq!(
            receiver.recv_timeout(Duration::from_secs(2)).unwrap(),
            vk::Result::SUCCESS
        );
        thread.join().unwrap();
        assert_eq!(sync.wait_events(&[1, 2], 0), vk::Result::SUCCESS);
        sync.reset_event(1).unwrap();
        assert_eq!(sync.wait_events(&[1, 2], 0), vk::Result::TIMEOUT);
        sync.mark_lost();
        assert_eq!(sync.wait_events(&[2], 0), vk::Result::ERROR_DEVICE_LOST);
    }

    #[test]
    fn timeline_wait_any_wakes_on_another_thread() {
        let sync = Arc::new(SyncState::default());
        sync.insert_timeline(1, 0).unwrap();
        sync.insert_timeline(2, 0).unwrap();
        let (sender, receiver) = mpsc::channel();
        let waiter = Arc::clone(&sync);
        let thread = thread::spawn(move || {
            sender
                .send(waiter.wait_timeline(&[(1, 1), (2, 2)], false, u64::MAX))
                .unwrap();
        });
        assert_eq!(
            receiver.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        sync.signal_timeline(2, 2).unwrap();
        assert_eq!(
            receiver.recv_timeout(Duration::from_secs(2)).unwrap(),
            vk::Result::SUCCESS
        );
        thread.join().unwrap();
        assert_eq!(sync.counter_value(2), Ok(2));
    }

    #[test]
    fn device_loss_wakes_waiters_and_is_sticky() {
        let sync = Arc::new(SyncState::default());
        sync.insert_fence(1, false).unwrap();
        sync.insert_fence(2, true).unwrap();
        sync.insert_timeline(3, 0).unwrap();
        let (sender, receiver) = mpsc::channel();
        let fence_waiter = Arc::clone(&sync);
        let fence_sender = sender.clone();
        let fence = thread::spawn(move || {
            fence_sender
                .send(fence_waiter.wait_fences(&[1], true, u64::MAX))
                .unwrap();
        });
        let timeline_waiter = Arc::clone(&sync);
        let timeline = thread::spawn(move || {
            sender
                .send(timeline_waiter.wait_timeline(&[(3, 1)], true, u64::MAX))
                .unwrap();
        });
        assert_eq!(
            receiver.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        );
        sync.mark_lost();
        for _ in 0..2 {
            assert_eq!(
                receiver.recv_timeout(Duration::from_secs(2)).unwrap(),
                vk::Result::ERROR_DEVICE_LOST
            );
        }
        fence.join().unwrap();
        timeline.join().unwrap();
        assert_eq!(sync.fence_status(2), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(
            sync.wait_fences(&[2], true, 0),
            vk::Result::ERROR_DEVICE_LOST
        );
        assert_eq!(
            sync.signal_timeline(3, 1),
            Err(vk::Result::ERROR_DEVICE_LOST)
        );
    }
}
