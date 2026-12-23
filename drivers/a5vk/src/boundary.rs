//! No panic leaves the driver. Every function that the loader or a C library
//! can call catches it here. A panic in a command loses its device, and the
//! device then refuses the commands that would use its state.

use crate::entrypoints::DEVICE_LOST_COMMANDS;
use ash::vk;
use std::io::Write as _;
use std::mem::transmute;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The first argument of a command: how to find the device that it uses.
pub(crate) trait FirstArgument: Copy {
    /// Whether a panic lost the device.
    ///
    /// # Safety
    /// The handle must be live.
    unsafe fn lost_by_panic(self) -> bool {
        false
    }

    /// Lose the device after a panic in `command`.
    ///
    /// # Safety
    /// The handle must be live.
    unsafe fn lose(self, _command: &'static str) {}
}

impl<T> FirstArgument for *const T {}
impl<T> FirstArgument for *mut T {}

/// What a command returns after a panic.
pub(crate) trait Failure {
    /// Whether the command can report an error.
    const IS_RESULT: bool = false;
    fn failure(command: &str) -> Self;
}

impl Failure for vk::Result {
    const IS_RESULT: bool = true;

    fn failure(command: &str) -> Self {
        if DEVICE_LOST_COMMANDS.contains(&command) {
            vk::Result::ERROR_DEVICE_LOST
        } else {
            // The specification permits this from every command.
            vk::Result::ERROR_UNKNOWN
        }
    }
}

impl Failure for () {
    fn failure(_: &str) {}
}

impl Failure for vk::Bool32 {
    fn failure(_: &str) -> Self {
        vk::FALSE
    }
}

impl Failure for vk::PFN_vkVoidFunction {
    fn failure(_: &str) -> Self {
        None
    }
}

/// A lost device still does these: they use only what a panic cannot leave
/// half done, or they must run to set their outputs.
const NOT_REFUSED: &[&str] = &[
    // They wait for the queue threads, then report the loss.
    "vkDeviceWaitIdle",
    "vkQueueWaitIdle",
    // It reports a result, but it is teardown.
    "vkFreeDescriptorSets",
    // On failure they must set their output handles to null, and they check
    // for the loss after they do that.
    "vkAllocateCommandBuffers",
    "vkAllocateDescriptorSets",
    "vkCreateComputePipelines",
    "vkCreateGraphicsPipelines",
];

/// Whether the command records into a command buffer. Call it in a `const`
/// block: a command must not compare names when it runs.
pub(crate) const fn records(name: &str) -> bool {
    matches!(name.as_bytes(), [b'v', b'k', b'C', b'm', b'd', ..])
}

/// Run one command. `name` is its Vulkan name, and `records` is
/// [`records`] of it.
#[inline]
pub(crate) fn boundary<A: FirstArgument, R: Failure>(
    name: &'static str,
    records: bool,
    first: A,
    body: impl FnOnce() -> R,
) -> R {
    // Refuse what would use the state of a device that a panic lost: every
    // command that can report that, and recording. Destroy and free commands
    // and queries without a result still run, so teardown completes.
    // SAFETY: the loader calls a command only with a live handle.
    if (R::IS_RESULT || records)
        && unsafe { first.lost_by_panic() }
        && !NOT_REFUSED.contains(&name)
    {
        return R::failure(name);
    }
    match catch_unwind(AssertUnwindSafe(|| {
        #[cfg(any(test, feature = "panic-injection"))]
        inject::hit(name);
        body()
    })) {
        Ok(result) => result,
        Err(payload) => {
            caught(name, payload);
            // vkDestroyDevice frees the device while it unwinds.
            if name != "vkDestroyDevice" {
                // SAFETY: the other commands do not free their first handle.
                contain(name, || unsafe { first.lose(name) });
            }
            R::failure(name)
        }
    }
}

/// Run a callback that a C library calls.
pub(crate) fn callback(name: &'static str, body: impl FnOnce()) {
    contain(name, body);
}

fn contain(name: &str, body: impl FnOnce()) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(body)) {
        caught(name, payload);
    }
}

#[cold]
pub(crate) fn caught(name: &str, payload: Box<dyn std::any::Any + Send>) {
    // The panic hook has printed the message. `eprintln!` can panic.
    let _ = writeln!(std::io::stderr(), "a5vk: caught a panic in {name}");
    // Its destructor could panic.
    std::mem::forget(payload);
    #[cfg(test)]
    inject::CAUGHT.set(inject::CAUGHT.get() + 1);
}

/// Lock a mutex that stays consistent when a thread panics with it locked.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A command with a panic boundary. Only [`Guard::guarded`] makes one, so the
/// command tables cannot hand out a function without it.
///
/// A command function is `extern "system-unwind"`: a panic in an
/// `extern "system"` function ends the process before a caller can catch it.
/// [`Guard`] accepts only that ABI, so a command cannot have the wrong one.
#[derive(Clone, Copy)]
pub(crate) struct Guarded(unsafe extern "system" fn());

impl Guarded {
    pub(crate) fn pointer(self) -> unsafe extern "system" fn() {
        self.0
    }
}

pub(crate) trait Command {
    const NAME: &'static str;
    /// The function without the boundary.
    fn function() -> *const ();
}

pub(crate) trait Guard<C: Command> {
    fn guarded(self) -> Guarded;
}

/// The wrapper for each number of arguments after the first.
macro_rules! guard {
    ($($argument:ident: $type:ident),*) => {
        impl<C: Command, A: FirstArgument, $($type,)* R: Failure> Guard<C>
            for unsafe extern "system-unwind" fn(A, $($type),*) -> R
        {
            fn guarded(self) -> Guarded {
                #[allow(clippy::too_many_arguments)]
                unsafe extern "system" fn wrapper<C: Command, A: FirstArgument, $($type,)* R: Failure>(
                    first: A, $($argument: $type),*
                ) -> R {
                    // SAFETY: `C` was made with this function's signature.
                    let function = unsafe {
                        transmute::<*const (), unsafe extern "system-unwind" fn(A, $($type),*) -> R>(C::function())
                    };
                    boundary(C::NAME, const { records(C::NAME) }, first, || unsafe {
                        function(first, $($argument),*)
                    })
                }
                let wrapper = wrapper::<C, A, $($type,)* R> as *const ();
                // SAFETY: a command pointer of any signature; the caller casts
                // it back.
                Guarded(unsafe { transmute::<*const (), unsafe extern "system" fn()>(wrapper) })
            }
        }
    };
}

guard!();
guard!(b: B);
guard!(b: B, c: C2);
guard!(b: B, c: C2, d: D);
guard!(b: B, c: C2, d: D, e: E);
guard!(b: B, c: C2, d: D, e: E, f: F);
guard!(b: B, c: C2, d: D, e: E, f: F, g: G);
guard!(b: B, c: C2, d: D, e: E, f: F, g: G, h: H);
guard!(b: B, c: C2, d: D, e: E, f: F, g: G, h: H, i: I);
guard!(b: B, c: C2, d: D, e: E, f: F, g: G, h: H, i: I, j: J);
guard!(b: B, c: C2, d: D, e: E, f: F, g: G, h: H, i: I, j: J, k: K);

/// The command `$function`, named `$name`, with its boundary. `$function` must
/// be a function item or a constant.
macro_rules! guarded {
    ($name:expr, $function:expr, $signature:ty) => {{
        struct Entry;
        impl $crate::boundary::Command for Entry {
            const NAME: &'static str = $name;
            fn function() -> *const () {
                let function: $signature = $function;
                function as *const ()
            }
        }
        let function: $signature = $function;
        $crate::boundary::Guard::<Entry>::guarded(function)
    }};
}
pub(crate) use guarded;

/// Panics on request, for the tests. A shipped build does not have this.
#[cfg(any(test, feature = "panic-injection"))]
pub(crate) mod inject {
    use std::cell::Cell;

    /// Panic when this thread next takes the device lock.
    pub(crate) const LOCK_HELD: &str = "lock";

    thread_local! {
        static ARMED: Cell<Option<&'static str>> = const { Cell::new(None) };
        /// The panics that a boundary of this thread caught.
        #[cfg(test)]
        pub(crate) static CAUGHT: Cell<usize> = const { Cell::new(0) };
    }

    /// Panic once, when this thread next reaches `site`: a command name or
    /// [`LOCK_HELD`].
    pub(crate) fn arm(site: &'static str) {
        ARMED.set(Some(site));
    }

    pub(crate) fn hit(site: &str) {
        if ARMED.get() == Some(site) {
            ARMED.set(None);
            panic!("injected panic at {site}");
        }
    }
}
