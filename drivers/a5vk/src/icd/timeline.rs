//! Timeline semaphores (`VK_KHR_timeline_semaphore`): the host commands and
//! the values of a submission. `sync.rs` has the counters.

use super::device_from_handle;
use crate::trace;
use ash::vk::{self, Handle as _};

/// The initial value of a timeline semaphore, or `None` for a binary one.
pub(super) unsafe fn initial_value(info: &vk::SemaphoreCreateInfo<'_>) -> Option<u64> {
    let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = next.as_ref() {
        if base.s_type == vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO {
            let info = &*next.cast::<vk::SemaphoreTypeCreateInfo<'_>>();
            return (info.semaphore_type == vk::SemaphoreType::TIMELINE).then_some(info.initial_value);
        }
        next = base.p_next;
    }
    None
}

/// An array of a Vulkan structure; empty if there is none.
unsafe fn array<'a, T>(pointer: *const T, count: u32) -> &'a [T] {
    if pointer.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(pointer, count as usize)
    }
}

/// The wait and signal values of a batch, empty without the structure.
pub(super) unsafe fn submit_values<'a>(submit: &'a vk::SubmitInfo<'_>) -> (&'a [u64], &'a [u64]) {
    let mut next = submit.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = next.as_ref() {
        if base.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
            let info = &*next.cast::<vk::TimelineSemaphoreSubmitInfo<'_>>();
            return (
                array(info.p_wait_semaphore_values, info.wait_semaphore_value_count),
                array(info.p_signal_semaphore_values, info.signal_semaphore_value_count),
            );
        }
        next = base.p_next;
    }
    (&[], &[])
}

pub(super) unsafe extern "system-unwind" fn vkGetSemaphoreCounterValueKHR(
    device: vk::Device,
    semaphore: vk::Semaphore,
    p_value: *mut u64,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_value.is_null() {
        return vk::Result::ERROR_UNKNOWN;
    }
    match device.sync.counter_value(semaphore.as_raw()) {
        Ok(value) => {
            *p_value = value;
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}

pub(super) unsafe extern "system-unwind" fn vkWaitSemaphoresKHR(
    device: vk::Device,
    p_wait_info: *const vk::SemaphoreWaitInfo<'_>,
    timeout: u64,
) -> vk::Result {
    let _entry_span = trace::span("vk:WaitSemaphores");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let Some(info) = p_wait_info.as_ref() else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let semaphores = array(info.p_semaphores, info.semaphore_count);
    let values = array(info.p_values, info.semaphore_count);
    if semaphores.len() != values.len() {
        return vk::Result::ERROR_UNKNOWN;
    }
    let requests: Vec<(u64, u64)> =
        semaphores.iter().map(|semaphore| semaphore.as_raw()).zip(values.iter().copied()).collect();
    let wait_all = !info.flags.contains(vk::SemaphoreWaitFlags::ANY);
    device.sync.wait_timeline(&requests, wait_all, timeout)
}

pub(super) unsafe extern "system-unwind" fn vkSignalSemaphoreKHR(
    device: vk::Device,
    p_signal_info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(info) = p_signal_info.as_ref() else {
        return vk::Result::ERROR_UNKNOWN;
    };
    match device.sync.signal_timeline(info.semaphore.as_raw(), info.value) {
        // This command cannot report a lost device. The waits report it.
        Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => vk::Result::SUCCESS,
        Err(result) => result,
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::super::*;
    use crate::queue::Lane;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// A defect must fail a test, not hang it.
    const BOUND: Duration = Duration::from_secs(10);
    const BOUND_NS: u64 = BOUND.as_nanos() as u64;
    /// How long a test looks for something that must not happen.
    const PAUSE: Duration = Duration::from_millis(20);

    fn proc<F: Copy>(name: &CStr) -> F {
        let function = unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), name.as_ptr()) }
            .unwrap_or_else(|| panic!("no command {name:?}"));
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of_val(&function));
        unsafe { std::mem::transmute_copy(&function) }
    }

    /// Run `work` on another thread. Fail if it does not return.
    fn bounded<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
        let (sender, receiver) = mpsc::channel();
        let thread = thread::spawn(move || sender.send(work()));
        let result = receiver.recv_timeout(BOUND).expect("the call did not return");
        thread.join().unwrap().unwrap();
        result
    }

    #[derive(Clone, Copy)]
    struct Fixture {
        device: vk::Device,
        queue: vk::Queue,
    }

    impl Fixture {
        fn new() -> Self {
            let device = timeline_device_without_gpu();
            let mut queue = vk::Queue::null();
            unsafe { proc::<vk::PFN_vkGetDeviceQueue>(c"vkGetDeviceQueue")(device, 0, 0, &mut queue) };
            Fixture { device, queue }
        }

        fn create(self, kind: vk::SemaphoreType, initial: u64) -> Result<vk::Semaphore, vk::Result> {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(kind).initial_value(initial);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
            let mut semaphore = vk::Semaphore::null();
            let create = proc::<vk::PFN_vkCreateSemaphore>(c"vkCreateSemaphore");
            unsafe { create(self.device, &info, ptr::null(), &mut semaphore) }.result().map(|()| semaphore)
        }

        fn timeline(self, initial: u64) -> vk::Semaphore {
            self.create(vk::SemaphoreType::TIMELINE, initial).unwrap()
        }

        fn binary(self) -> vk::Semaphore {
            self.create(vk::SemaphoreType::BINARY, 0).unwrap()
        }

        fn fence(self) -> vk::Fence {
            let mut fence = vk::Fence::null();
            let create = proc::<vk::PFN_vkCreateFence>(c"vkCreateFence");
            let info = vk::FenceCreateInfo::default();
            assert_eq!(unsafe { create(self.device, &info, ptr::null(), &mut fence) }, vk::Result::SUCCESS);
            fence
        }

        fn wait_fence(self, fence: vk::Fence, timeout: u64) -> vk::Result {
            let wait = proc::<vk::PFN_vkWaitForFences>(c"vkWaitForFences");
            unsafe { wait(self.device, 1, &fence, vk::TRUE, timeout) }
        }

        fn signal(self, semaphore: vk::Semaphore, value: u64) -> vk::Result {
            let info = vk::SemaphoreSignalInfo::default().semaphore(semaphore).value(value);
            let signal = proc::<vk::PFN_vkSignalSemaphore>(c"vkSignalSemaphoreKHR");
            unsafe { signal(self.device, &info) }
        }

        fn value(self, semaphore: vk::Semaphore) -> Result<u64, vk::Result> {
            let get = proc::<vk::PFN_vkGetSemaphoreCounterValue>(c"vkGetSemaphoreCounterValueKHR");
            let mut value = u64::MAX;
            unsafe { get(self.device, semaphore, &mut value) }.result().map(|()| value)
        }

        fn wait(self, points: &[(vk::Semaphore, u64)], any: bool, timeout: u64) -> vk::Result {
            let semaphores: Vec<_> = points.iter().map(|point| point.0).collect();
            let values: Vec<_> = points.iter().map(|point| point.1).collect();
            let flags = if any { vk::SemaphoreWaitFlags::ANY } else { vk::SemaphoreWaitFlags::empty() };
            let info = vk::SemaphoreWaitInfo::default().flags(flags).semaphores(&semaphores).values(&values);
            let wait = proc::<vk::PFN_vkWaitSemaphores>(c"vkWaitSemaphoresKHR");
            unsafe { wait(self.device, &info, timeout) }
        }

        /// One batch without command buffers. `values` adds the timeline
        /// structure.
        fn submit_raw(
            self,
            waits: &[vk::Semaphore],
            signals: &[vk::Semaphore],
            values: Option<(&[u64], &[u64])>,
            fence: vk::Fence,
        ) -> vk::Result {
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let mut info = vk::SubmitInfo::default()
                .wait_semaphores(waits)
                .wait_dst_stage_mask(&stages)
                .signal_semaphores(signals);
            let mut timeline;
            if let Some((wait_values, signal_values)) = values {
                timeline = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(wait_values)
                    .signal_semaphore_values(signal_values);
                info = info.push_next(&mut timeline);
            }
            let submit = proc::<vk::PFN_vkQueueSubmit>(c"vkQueueSubmit");
            unsafe { submit(self.queue, 1, &info, fence) }
        }

        /// Submit timeline waits and signals. It must not block.
        fn submit(
            self,
            waits: &[(vk::Semaphore, u64)],
            signals: &[(vk::Semaphore, u64)],
            fence: vk::Fence,
        ) {
            let (waits, signals) = (waits.to_vec(), signals.to_vec());
            let result = bounded(move || {
                let split = |points: &[(vk::Semaphore, u64)]| -> (Vec<vk::Semaphore>, Vec<u64>) {
                    points.iter().copied().unzip()
                };
                let ((waits, wait_values), (signals, signal_values)) = (split(&waits), split(&signals));
                self.submit_raw(&waits, &signals, Some((&wait_values, &signal_values)), fence)
            });
            assert_eq!(result, vk::Result::SUCCESS);
        }

        fn wait_idle(self) -> vk::Result {
            bounded(move || unsafe { proc::<vk::PFN_vkDeviceWaitIdle>(c"vkDeviceWaitIdle")(self.device) })
        }

        fn lose(self) {
            let device = device_from_handle(self.device).unwrap();
            let _ = device.state.lock_state().mark_device_lost("test", "lost on request");
        }

        fn destroy(self) {
            bounded(move || unsafe {
                proc::<vk::PFN_vkDestroyDevice>(c"vkDestroyDevice")(self.device, ptr::null())
            });
        }
    }

    #[test]
    fn a_present_does_not_wait_for_a_signal_of_the_application() {
        let f = Fixture::new();
        let gate = f.timeline(0);
        let fence = f.fence();
        f.submit(&[(gate, 1)], &[], fence);
        // The last present is behind the submission. This thread signals later.
        bounded(move || drop(wait_for_present_turn(device_from_handle(f.device).unwrap(), |_| true)));
        assert_eq!(f.wait_fence(fence, 0), vk::Result::TIMEOUT);
        assert_eq!(f.signal(gate, 1), vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, 10_000_000_000), vk::Result::SUCCESS);
        f.destroy();
    }

    #[test]
    fn a_present_waits_while_the_gpu_can_continue_the_queue() {
        let f = Fixture::new();
        let device = device_from_handle(f.device).unwrap();
        // The event is the GPU: its job sends the signal that the queue needs.
        device.sync.insert_event(u64::MAX).unwrap();
        let gate = f.timeline(0);
        let sync = device.sync.clone();
        device.executor.enqueue(crate::queue::Lane::Complete, Box::new(move || {
            assert_eq!(sync.wait_events(&[u64::MAX], u64::MAX), vk::Result::SUCCESS);
            sync.signal_timeline(gate.as_raw(), 1).unwrap();
        })).unwrap();
        f.submit(&[(gate, 1)], &[], vk::Fence::null());
        let (check, checks) = std::sync::mpsc::channel();
        let present = std::thread::spawn(move || {
            drop(wait_for_present_turn(device_from_handle(f.device).unwrap(), |_| check.send(()).is_ok()));
        });
        // Each new check is a wait that ended without a decision to return.
        for _ in 0..5 {
            checks.recv_timeout(std::time::Duration::from_secs(10)).expect("the present still waits");
        }
        device.sync.set_event(u64::MAX).unwrap();
        bounded(move || {
            present.join().unwrap();
            drop(checks);
        });
        f.destroy();
    }

    #[test]
    fn a_queue_wait_before_signal_is_released_by_the_host() {
        let f = Fixture::new();
        let (input, output, fence) = (f.timeline(0), f.timeline(5), f.fence());
        f.submit(&[(input, 3)], &[(output, 6)], fence);
        assert_eq!(f.wait_fence(fence, PAUSE.as_nanos() as u64), vk::Result::TIMEOUT);
        assert_eq!(f.value(output), Ok(5));
        assert_eq!(f.signal(input, 2), vk::Result::SUCCESS);
        assert_eq!(f.wait(&[(output, 6)], false, PAUSE.as_nanos() as u64), vk::Result::TIMEOUT);
        assert_eq!(f.signal(input, 4), vk::Result::SUCCESS);
        assert_eq!(f.wait(&[(output, 6)], false, BOUND_NS), vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        // A wait does not consume: the value stays and a second wait passes.
        assert_eq!(f.value(input), Ok(4));
        f.submit(&[(input, 4)], &[(output, 7)], vk::Fence::null());
        assert_eq!(f.wait(&[(output, 7)], false, BOUND_NS), vk::Result::SUCCESS);
        assert_eq!(f.wait_idle(), vk::Result::SUCCESS);
        f.destroy();
    }

    #[test]
    fn one_batch_mixes_binary_and_timeline_semaphores() {
        let f = Fixture::new();
        let (first, second) = (f.binary(), f.binary());
        let (input, output, fence) = (f.timeline(0), f.timeline(0), f.fence());
        // Without timeline semaphores the structure can have no values.
        assert_eq!(f.submit_raw(&[], &[first], Some((&[], &[])), vk::Fence::null()), vk::Result::SUCCESS);
        // The values of binary semaphores are ignored.
        let result = bounded(move || {
            f.submit_raw(&[first, input], &[second, output], Some((&[77, 1], &[88, 2])), vk::Fence::null())
        });
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(f.value(output), Ok(0));
        assert_eq!(f.signal(input, 1), vk::Result::SUCCESS);
        assert_eq!(f.wait(&[(output, 2)], false, BOUND_NS), vk::Result::SUCCESS);
        // The binary signal of the batch is there.
        let result = bounded(move || f.submit_raw(&[second], &[], None, fence));
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        f.destroy();
    }

    #[test]
    fn a_batch_can_wait_for_the_signal_of_the_batch_before_it() {
        let f = Fixture::new();
        let (step, done, fence) = (f.timeline(0), f.timeline(0), f.fence());
        let result = bounded(move || {
            let (one, semaphores, ends) = ([1], [step], [done]);
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut first = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&one);
            let mut second = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&one)
                .signal_semaphore_values(&one);
            let batches = [
                vk::SubmitInfo::default().signal_semaphores(&semaphores).push_next(&mut first),
                vk::SubmitInfo::default()
                    .wait_semaphores(&semaphores)
                    .wait_dst_stage_mask(&stages)
                    .signal_semaphores(&ends)
                    .push_next(&mut second),
            ];
            let submit = proc::<vk::PFN_vkQueueSubmit>(c"vkQueueSubmit");
            unsafe { submit(f.queue, 2, batches.as_ptr(), fence) }
        });
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        // The fence is after all signals.
        assert_eq!((f.value(step), f.value(done)), (Ok(1), Ok(1)));
        f.destroy();
    }

    #[test]
    fn later_submissions_stay_behind_a_blocked_one() {
        let f = Fixture::new();
        let (gate, order) = (f.timeline(0), f.timeline(0));
        let (binary, fence) = (f.binary(), f.fence());
        f.submit(&[(gate, 1)], &[(order, 1)], vk::Fence::null());
        f.submit(&[], &[(order, 2)], vk::Fence::null());
        assert_eq!(f.submit_raw(&[], &[binary], None, fence), vk::Result::SUCCESS);
        thread::sleep(PAUSE);
        assert_eq!(f.value(order), Ok(0));
        assert_eq!(f.wait_fence(fence, 0), vk::Result::TIMEOUT);
        assert_eq!(f.signal(gate, 1), vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        assert_eq!(f.value(order), Ok(2));
        f.destroy();
    }

    #[test]
    fn a_signal_waits_for_the_completions_before_it() {
        if !settings::get().overlaps_submits() {
            return; // Each batch waits for the GPU on the thread that submits.
        }
        let f = Fixture::new();
        let device = device_from_handle(f.device).unwrap();
        let (semaphore, fence) = (f.timeline(0), f.fence());
        // As a completion of GPU work that still runs.
        let (release, running) = mpsc::channel::<()>();
        device.executor.enqueue(Lane::Complete, Box::new(move || {
            let _ = running.recv_timeout(BOUND);
        })).unwrap();
        f.submit(&[], &[(semaphore, 1)], fence);
        thread::sleep(PAUSE);
        assert_eq!(f.value(semaphore), Ok(0));
        assert_eq!(f.wait_fence(fence, 0), vk::Result::TIMEOUT);
        release.send(()).unwrap();
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        assert_eq!(f.value(semaphore), Ok(1));
        f.destroy();
    }

    #[test]
    fn a_submission_without_the_values_of_a_timeline_semaphore_is_an_error() {
        let f = Fixture::new();
        let (timeline, binary, fence) = (f.timeline(1), f.binary(), f.fence());
        assert_eq!(f.submit_raw(&[], &[binary], None, vk::Fence::null()), vk::Result::SUCCESS);
        type Values = Option<(&'static [u64], &'static [u64])>;
        let cases: [(&[vk::Semaphore], &[vk::Semaphore], Values); 4] = [
            (&[timeline], &[], None),
            (&[], &[timeline], None),
            (&[binary, timeline], &[], Some((&[0], &[]))),
            (&[], &[timeline], Some((&[2], &[]))),
        ];
        for (waits, signals, values) in cases {
            assert_eq!(f.submit_raw(waits, signals, values, fence), vk::Result::ERROR_UNKNOWN);
        }
        assert_eq!(f.value(timeline), Ok(1));
        assert_eq!(f.wait_fence(fence, 0), vk::Result::TIMEOUT);
        // Nothing consumed the binary semaphore.
        assert_eq!(f.submit_raw(&[binary], &[], None, fence), vk::Result::SUCCESS);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::SUCCESS);
        f.destroy();
    }

    #[test]
    fn the_host_waits_for_any_or_all_with_each_kind_of_timeout() {
        let f = Fixture::new();
        let (one, two) = (f.timeline(4), f.timeline(0));
        let points = [(one, 4), (two, 1)];
        assert_eq!(f.wait(&points, true, 0), vk::Result::SUCCESS);
        assert_eq!(f.wait(&points, false, 0), vk::Result::TIMEOUT);
        assert_eq!(f.wait(&points, false, 1_000_000), vk::Result::TIMEOUT);
        for (any, timeout) in [(false, u64::MAX), (true, BOUND_NS)] {
            let target = f.value(two).unwrap() + 1;
            let (sender, receiver) = mpsc::channel();
            let points = if any { vec![(one, 100), (two, target)] } else { vec![(one, 4), (two, target)] };
            let waiter = thread::spawn(move || sender.send(f.wait(&points, any, timeout)));
            assert!(receiver.recv_timeout(PAUSE).is_err());
            // The wait holds no lock that the signal needs.
            assert_eq!(bounded(move || f.signal(two, target)), vk::Result::SUCCESS);
            assert_eq!(receiver.recv_timeout(BOUND), Ok(vk::Result::SUCCESS));
            waiter.join().unwrap().unwrap();
        }
        // A value can only increase.
        assert_eq!(f.signal(one, 4), vk::Result::ERROR_UNKNOWN);
        assert_eq!(f.signal(one, u64::MAX), vk::Result::SUCCESS);
        assert_eq!(f.value(one), Ok(u64::MAX));
        assert!(f.value(f.binary()).is_err());
        f.destroy();
    }

    /// A queue wait and a host wait that only `lose` can end.
    fn loss_wakes_all(lose: impl FnOnce(Fixture)) {
        let f = Fixture::new();
        let (gate, done, fence) = (f.timeline(0), f.timeline(0), f.fence());
        f.submit(&[(gate, 1)], &[(done, 1)], fence);
        let (sender, receiver) = mpsc::channel();
        let waiter = thread::spawn(move || sender.send(f.wait(&[(gate, 1)], false, u64::MAX)));
        assert!(receiver.recv_timeout(PAUSE).is_err());
        lose(f);
        assert_eq!(receiver.recv_timeout(BOUND), Ok(vk::Result::ERROR_DEVICE_LOST));
        waiter.join().unwrap().unwrap();
        assert_eq!(f.wait_idle(), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(f.wait_fence(fence, BOUND_NS), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(f.wait(&[(done, 1)], false, u64::MAX), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(f.value(done), Err(vk::Result::ERROR_DEVICE_LOST));
        f.destroy();
    }

    #[test]
    fn a_lost_device_wakes_all_waiters() {
        loss_wakes_all(|f| {
            f.lose();
            // vkSignalSemaphore cannot report the loss.
            assert_eq!(f.signal(vk::Semaphore::from_raw(1), 1), vk::Result::SUCCESS);
        });
    }

    #[test]
    fn a_driver_panic_wakes_all_waiters() {
        loss_wakes_all(|f| {
            panic_in("vkCreateSemaphore");
            assert_eq!(f.create(vk::SemaphoreType::BINARY, 0), Err(vk::Result::ERROR_UNKNOWN));
        });
    }

    #[test]
    fn a_panic_on_the_queue_thread_wakes_a_host_wait() {
        let f = Fixture::new();
        let semaphore = f.timeline(0);
        let (sender, receiver) = mpsc::channel();
        let waiter = thread::spawn(move || sender.send(f.wait(&[(semaphore, 1)], false, u64::MAX)));
        panic_on_queue_thread(f.device);
        assert_eq!(receiver.recv_timeout(BOUND), Ok(vk::Result::ERROR_DEVICE_LOST));
        waiter.join().unwrap().unwrap();
        assert_eq!(f.wait_idle(), vk::Result::ERROR_DEVICE_LOST);
        f.destroy();
    }

    #[test]
    fn destroying_a_device_ends_a_blocked_queue_wait() {
        let f = Fixture::new();
        let gate = f.timeline(0);
        f.submit(&[(gate, 1)], &[], vk::Fence::null());
        f.destroy();
    }

    #[test]
    fn timeline_semaphores_need_the_feature() {
        let device = device_without_gpu();
        let f = Fixture { device, queue: vk::Queue::null() };
        assert_eq!(f.create(vk::SemaphoreType::TIMELINE, 0), Err(vk::Result::ERROR_FEATURE_NOT_PRESENT));
        assert!(f.create(vk::SemaphoreType::BINARY, 0).is_ok());
        f.destroy();
    }

    #[test]
    fn a_present_cannot_wait_for_a_timeline_semaphore() {
        let f = Fixture::new();
        let semaphore = f.timeline(0);
        let (waits, swapchains, indices) = ([semaphore], [vk::SwapchainKHR::null()], [0]);
        let mut results = [vk::Result::SUCCESS];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices)
            .results(&mut results);
        let present = proc::<vk::PFN_vkQueuePresentKHR>(c"vkQueuePresentKHR");
        assert_eq!(unsafe { present(f.queue, &info) }, vk::Result::ERROR_UNKNOWN);
        assert_eq!(results, [vk::Result::SUCCESS], "no swapchain was examined");
        f.destroy();
    }

    #[test]
    fn the_device_reports_the_feature_and_the_property() {
        let mut feature = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut feature);
        unsafe { vkGetPhysicalDeviceFeatures2(vk::PhysicalDevice::null(), &mut features) };
        assert_eq!(feature.timeline_semaphore, vk::TRUE);
        let mut property = vk::PhysicalDeviceTimelineSemaphoreProperties::default();
        fill_properties2_chain((&mut property as *mut vk::PhysicalDeviceTimelineSemaphoreProperties<'_>).cast(), 0);
        assert_eq!(property.max_timeline_semaphore_value_difference, u64::MAX);
        // A timeline semaphore has no external handle type.
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
            .push_next(&mut kind);
        let mut external = vk::ExternalSemaphoreProperties::default()
            .external_semaphore_features(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
        let query = proc::<vk::PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
            c"vkGetPhysicalDeviceExternalSemaphoreProperties",
        );
        unsafe { query(vk::PhysicalDevice::null(), &info, &mut external) };
        assert!(external.external_semaphore_features.is_empty());
        assert!(external.compatible_handle_types.is_empty());
    }

    /// The settings are read once per process, so each switch needs its own.
    #[test]
    fn the_timeline_tests_pass_with_each_submit_switch_off() {
        let switches = ["A5VK_ASYNC_SUBMIT", "A5VK_OVERLAP_SUBMITS"];
        if switches.iter().any(|name| std::env::var_os(name).is_some()) {
            return; // This is one of the processes below.
        }
        for switch in switches {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["icd::timeline::tests::", "--test-threads=4"])
                .env(switch, "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{switch}=0:\n{text}");
            assert!(!text.contains("running 0 tests"), "{text}");
        }
    }
}
