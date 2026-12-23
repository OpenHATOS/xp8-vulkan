//! Optional `XP8_QUEUE_EVENT=1` harness for issue #75: a queue submission that
//! waits on a `VkEvent` must not block the submitting host thread.
//!
//! Part 1: record `vkCmdWaitEvents(HOST -> TRANSFER)` + `vkCmdFillBuffer`,
//! submit with a fence, and prove `vkQueueSubmit` returned before
//! `vkSetEvent` (same thread), that a finite fence wait times out, that the
//! buffer is untouched, then `vkSetEvent` lets the fence signal and the marker
//! land exactly.
//!
//! Part 2: queue order. A second, empty submission with its own fence is made
//! after a waiting submission; it must not complete before the first.
//!
//! Part 3: fence waits across threads. One thread waits without a timeout. In
//! the first case the fence is not submitted yet when the wait starts, and
//! another thread submits it. In the second case the submission waits on the
//! event, and another thread sets the event.
//!
//! A watchdog exits with status 2 if `vkQueueSubmit` has not returned after
//! 8 s. A second, process-wide watchdog covers the whole run including failure
//! cleanup (and the caller's `vkQueueWaitIdle`): after 30 s it exits with
//! status 2. On any error the event is signalled first so a still-waiting
//! submission can finish before cleanup, instead of blocking the idle wait.

use super::*;
use ash::vk::Handle;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MARKER: u32 = 0xC0FF_EE01;
const FILL_BYTES: u64 = 6 * 1024 * 1024;
const BUFFER_BYTES: u64 = FILL_BYTES + 8;
/// Raw handle of the event under test, so the error path can signal it.
static EVENT: AtomicU64 = AtomicU64::new(0);

struct Watchdog(Arc<AtomicBool>);

impl Watchdog {
    fn arm(what: &'static str) -> Watchdog {
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        std::thread::spawn(move || {
            for _ in 0..80 {
                std::thread::sleep(Duration::from_millis(100));
                if flag.load(Ordering::Acquire) {
                    return;
                }
            }
            eprintln!("xp8-vktransfer: {what} blocked for 8 s: queue submission waits on the host (#75)");
            std::process::exit(2);
        });
        Watchdog(done)
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn record_wait_fill(
    ctx: &Ctx,
    cb: vk::CommandBuffer,
    event: vk::Event,
    buffer: vk::Buffer,
    fill_size: Option<u64>,
) -> Result<(), String> {
    unsafe {
        ctx.device
            .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
            .map_err(|e| format!("begin: {e:?}"))?;
        if let Some(size) = fill_size {
            let barrier = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::HOST_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                ..Default::default()
            };
            ctx.device.cmd_wait_events(
                cb,
                &[event],
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                &[barrier],
                &[],
                &[],
            );
            ctx.device.cmd_fill_buffer(cb, buffer, 4, size, MARKER);
            let host_read = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            ctx.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_read],
                &[],
                &[],
            );
        }
        ctx.device
            .end_command_buffer(cb)
            .map_err(|e| format!("end: {e:?}"))
    }
}

fn submit(ctx: &Ctx, cb: vk::CommandBuffer, fence: vk::Fence, what: &'static str) -> Result<Duration, String> {
    let info = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: &cb,
        ..Default::default()
    };
    let wd = Watchdog::arm(what);
    let t = Instant::now();
    let r = unsafe { ctx.device.queue_submit(ctx.queue, &[info], fence) };
    let took = t.elapsed();
    drop(wd);
    r.map_err(|e| format!("{what}: queue_submit {e:?}"))?;
    Ok(took)
}

fn expect_timeout(ctx: &Ctx, fence: vk::Fence, what: &str) -> Result<(), String> {
    match unsafe { ctx.device.wait_for_fences(&[fence], true, 1_000_000) } {
        Err(vk::Result::TIMEOUT) => Ok(()),
        Ok(()) => Err(format!("{what}: fence signalled before vkSetEvent (wait ignored the event)")),
        Err(e) => Err(format!("{what}: wait_for_fences returned {e:?}, want TIMEOUT")),
    }
}

/// Wait for `fence` in a second thread, without a timeout, and call `release`
/// in this thread while that wait is blocked. Returns the time from the end of
/// `release` to the end of the wait. If the wait never ends, the watchdog of
/// the process reports it.
fn wait_in_thread(
    ctx: &Ctx,
    fence: vk::Fence,
    what: &str,
    release: impl FnOnce() -> Result<(), String>,
) -> Result<Duration, String> {
    let device = &ctx.device;
    let (started, on_start) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let waiter = scope.spawn(move || {
            let _ = started.send(());
            let result = unsafe { device.wait_for_fences(&[fence], true, u64::MAX) };
            (result, Instant::now())
        });
        on_start.recv().map_err(|e| format!("{what}: waiting thread: {e}"))?;
        std::thread::sleep(Duration::from_millis(50));
        let early = waiter.is_finished();
        release()?;
        let released = Instant::now();
        let (result, ended) = waiter.join().map_err(|_| format!("{what}: the waiting thread panicked"))?;
        result.map_err(|e| format!("{what}: wait_for_fences returned {e:?}"))?;
        if early {
            return Err(format!("{what}: the wait ended before the fence could signal"));
        }
        Ok(ended.saturating_duration_since(released))
    })
}

pub fn run(ctx: &mut Ctx) -> Result<(), String> {
    // Never disarmed: if the process is still alive 30 s after this point (a hung
    // idle wait or cleanup after a failure), fail instead of hanging forever.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(30));
        eprintln!("xp8-vktransfer: queue_event still running or cleaning up after 30 s (#75)");
        std::process::exit(2);
    });
    let result = run_inner(ctx);
    if result.is_err() {
        let raw = EVENT.load(Ordering::Acquire);
        if raw != 0 {
            // Release any submission still waiting so cleanup cannot deadlock.
            let _ = unsafe { ctx.device.set_event(vk::Event::from_raw(raw)) };
        }
    }
    result
}

fn run_inner(ctx: &mut Ctx) -> Result<(), String> {
    let buffer = ctx.create_buffer(BUFFER_BYTES, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(buffer.memory, buffer.size)?;
    let check = |middle, last, phase| {
        // SAFETY: The app owns the mapping. Call only before releasing the
        // event or after the submit fences have signalled.
        let words = unsafe {
            std::slice::from_raw_parts(mapped.cast::<u32>(), (BUFFER_BYTES / 4) as usize)
        };
        for (i, &word) in words.iter().enumerate() {
            let expected = if i == 0 { 0 } else if i == words.len() - 1 { last } else { middle };
            if word != expected {
                return Err(format!("{phase}: dword {i} = {word:#010x}, want {expected:#010x}"));
            }
        }
        Ok(())
    };
    unsafe { std::ptr::write_bytes(mapped, 0, BUFFER_BYTES as usize) };
    let event = unsafe { ctx.device.create_event(&vk::EventCreateInfo::default(), None) }
        .map_err(|e| format!("create event: {e:?}"))?;
    EVENT.store(event.as_raw(), Ordering::Release);
    let fence = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| format!("create fence: {e:?}"))?;
    let status = unsafe { ctx.device.get_event_status(event) };
    if status != Ok(false) {
        return Err(format!("new event is not reset: {status:?}"));
    }

    // ---- Part 1 ----
    let cb = ctx.command_buffer;
    unsafe {
        ctx.device
            .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            .map_err(|e| format!("reset: {e:?}"))?;
    }
    record_wait_fill(ctx, cb, event, buffer.buffer, Some(FILL_BYTES))?;
    let took = submit(ctx, cb, fence, "submit waiting on event")?;
    println!("queue_event: vkQueueSubmit returned in {took:?} before vkSetEvent");
    expect_timeout(ctx, fence, "part 1")?;
    check(0, 0, "before event")?;
    unsafe { ctx.device.set_event(event) }.map_err(|e| format!("set event: {e:?}"))?;
    match unsafe { ctx.device.wait_for_fences(&[fence], true, 5_000_000_000) } {
        Ok(()) => {}
        Err(e) => return Err(format!("part 1: fence after vkSetEvent: {e:?} (submission never resumed)")),
    }
    check(MARKER, 0, "after explicit fill")?;
    println!("queue_event: part 1 OK (6 MiB patterned fill, untouched guards)");

    // ---- Part 2: queue order ----
    unsafe {
        ctx.device.reset_event(event).map_err(|e| format!("reset event: {e:?}"))?;
        ctx.device
            .reset_fences(&[fence])
            .map_err(|e| format!("reset fence: {e:?}"))?;
        std::ptr::write_bytes(mapped, 0, BUFFER_BYTES as usize);
    }
    let alloc = vk::CommandBufferAllocateInfo {
        command_pool: ctx.command_pool,
        level: vk::CommandBufferLevel::PRIMARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    let cb_empty = unsafe { ctx.device.allocate_command_buffers(&alloc) }
        .map_err(|e| format!("alloc: {e:?}"))?[0];
    let fence2 = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }
        .map_err(|e| format!("create fence2: {e:?}"))?;
    unsafe {
        ctx.device
            .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            .map_err(|e| format!("reset: {e:?}"))?;
    }
    record_wait_fill(ctx, cb, event, buffer.buffer, Some(vk::WHOLE_SIZE))?;
    record_wait_fill(ctx, cb_empty, event, buffer.buffer, None)?;
    submit(ctx, cb, fence, "part 2 waiting submit")?;
    submit(ctx, cb_empty, fence2, "part 2 empty submit")?;
    expect_timeout(ctx, fence, "part 2 first")?;
    expect_timeout(ctx, fence2, "part 2 second (empty submission overtook the waiting one)")?;
    unsafe { ctx.device.set_event(event) }.map_err(|e| format!("set event: {e:?}"))?;
    unsafe { ctx.device.wait_for_fences(&[fence, fence2], true, 5_000_000_000) }
        .map_err(|e| format!("part 2: fences after vkSetEvent: {e:?}"))?;
    check(MARKER, MARKER, "after whole-size fill")?;
    println!("queue_event: part 2 OK (empty submission ordered after the waiting one)");

    // ---- Part 3: fence waits across threads ----
    unsafe {
        ctx.device
            .reset_fences(&[fence, fence2])
            .map_err(|e| format!("reset fences: {e:?}"))?;
        ctx.device.reset_event(event).map_err(|e| format!("reset event: {e:?}"))?;
        std::ptr::write_bytes(mapped, 0, BUFFER_BYTES as usize);
    }
    let took = wait_in_thread(ctx, fence2, "part 3 submit", || {
        submit(ctx, cb_empty, fence2, "part 3 empty submit").map(|_| ())
    })?;
    println!("queue_event: a fence submitted by another thread ended the wait after {took:?}");
    submit(ctx, cb, fence, "part 3 waiting submit")?;
    let took = wait_in_thread(ctx, fence, "part 3 event", || {
        check(0, 0, "part 3 before event")?;
        unsafe { ctx.device.set_event(event) }.map_err(|e| format!("set event: {e:?}"))
    })?;
    println!("queue_event: an event set by another thread ended the wait after {took:?}");
    check(MARKER, MARKER, "part 3 after fill")?;
    println!("queue_event: part 3 OK (fence waits across threads)");

    unsafe {
        let _ = ctx.device.queue_wait_idle(ctx.queue);
        ctx.device.free_command_buffers(ctx.command_pool, &[cb_empty]);
        ctx.device.destroy_fence(fence2, None);
        ctx.device.destroy_fence(fence, None);
        ctx.device.destroy_event(event, None);
    }
    EVENT.store(0, Ordering::Release);
    ctx.destroy_buffer(buffer);
    println!("queue_event: all cases OK");
    Ok(())
}
