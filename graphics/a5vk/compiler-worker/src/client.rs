//! Out-of-process compiler client using `Command::new` (`exec`, never `fork` of
//! a multithreaded Vulkan client), nonblocking `poll` I/O, bounded frames,
//! and strict timeout/reaping.
//!
//! Bounds (#79, #80):
//! * The worker leads its own process group. On timeout or any error the whole
//!   group is sent SIGKILL and the worker is reaped, so a descendant that
//!   inherited the pipes cannot keep them open.
//! * Pipe/socket I/O runs entirely on the caller's thread with `O_NONBLOCK` and
//!   `poll(2)`. Zero helper threads are spawned or detached, so a descendant
//!   that left the group (for example with `setsid`) can neither stall the
//!   caller nor leak a blocked reader/writer thread.
//! * Worker stdin uses an `AF_UNIX` `SOCK_STREAM | SOCK_CLOEXEC` `socketpair`
//!   and `send(MSG_NOSIGNAL)` so a worker exiting between `POLLOUT` and write
//!   cannot deliver `SIGPIPE` into an embedding C host process whose `SIGPIPE`
//!   disposition is `SIG_DFL`. No global signal disposition is altered.
//! * Nonblocking setup is fallible. A failure returns
//!   `WorkerError::SpawnFailed` and the already-started worker is killed and
//!   reaped by `WorkerChild`, never leaked and never a panic across the Vulkan
//!   entry points.
//! * The call returns within `timeout` plus a documented cleanup bound: the
//!   200 ms exit grace after a response, or the time to reap a SIGKILLed child.

use std::ffi::{c_void, OsStr};
use std::io::{self, Read};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use super::protocol::{
    CompileRequest, CompileResponse, CompiledShaderBlob, ProtocolError, MAGIC,
    MAX_RESPONSE_BYTES, PROTOCOL_VERSION,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

extern "C" {
    // Declared directly so the worker crate stays free of a libc dependency;
    // this file is also mounted into the ICD, which links libc anyway.
    fn kill(pid: i32, sig: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    fn socketpair(domain: i32, ty: i32, protocol: i32, sv: *mut i32) -> i32;
    fn send(fd: i32, buf: *const c_void, len: usize, flags: i32) -> isize;
}

const SIGKILL: i32 = 9;

// Linux asm-generic / socket constants (identical on x86_64 and aarch64).
const F_GETFL: i32 = 3;
const F_SETFL: i32 = 4;
const O_NONBLOCK: i32 = 1 << 11;

const AF_UNIX: i32 = 1;
const SOCK_STREAM: i32 = 1;
const SOCK_CLOEXEC: i32 = 0o2000000;
const MSG_NOSIGNAL: i32 = 0x4000;

const POLLIN: i16 = 0x0001;
const POLLOUT: i16 = 0x0004;
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;

const FRAME_HEADER_LEN: usize = 12;

#[derive(Debug, PartialEq, Eq)]
pub enum WorkerError {
    InvalidRequest(ProtocolError),
    SpawnFailed(String),
    Timeout,
    Crashed { status: Option<i32> },
    CompileFailed { code: i32, message: String },
    InvalidResponse(ProtocolError),
}

/// Which worker I/O endpoint a setup hook is configuring.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipeEnd {
    Stdin,
    Stdout,
}

/// Nonblocking endpoint setup hook. Production code calls `fcntl(O_NONBLOCK)`;
/// tests inject failures to verify worker teardown and error reporting.
#[doc(hidden)]
pub type PipeSetup<'a> = &'a mut dyn FnMut(PipeEnd, RawFd) -> io::Result<()>;

fn set_nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: plain fcntl queries/updates file status flags on an open fd.
    let flags = unsafe { fcntl(fd, F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if flags & O_NONBLOCK != 0 {
        return Ok(());
    }
    let rc = unsafe { fcntl(fd, F_SETFL, flags | O_NONBLOCK) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn create_stdin_socketpair() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element i32 array; SOCK_CLOEXEC avoids leaking
    // the parent endpoint into the exec'd worker.
    let rc = unsafe { socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds.as_mut_ptr()) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `socketpair` returned 0, so both descriptors are newly owned.
    let parent = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let child = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((parent, child))
}

fn send_nosignal(fd: RawFd, buf: &[u8]) -> io::Result<usize> {
    // SAFETY: `buf` is valid for `buf.len()` bytes; MSG_NOSIGNAL prevents SIGPIPE
    // without touching the host process signal disposition.
    let rc = unsafe { send(fd, buf.as_ptr().cast::<c_void>(), buf.len(), MSG_NOSIGNAL) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(rc as usize)
}

/// A spawned worker that is always killed (as a process group) and reaped
/// unless it was already reaped. Covers early returns and panics.
struct WorkerChild {
    child: Child,
    reaped: bool,
}

impl WorkerChild {
    fn new(child: Child) -> Self {
        Self {
            child,
            reaped: false,
        }
    }

    fn kill_group(&mut self) {
        if self.reaped {
            return;
        }
        // The group exists as long as the unreaped child (its leader) does, so
        // the id cannot have been recycled yet.
        if let Ok(pid) = i32::try_from(self.child.id()) {
            // SAFETY: plain syscall; a negative pid targets the process group.
            unsafe { kill(-pid, SIGKILL) };
        }
        let _ = self.child.kill();
    }

    fn terminate(&mut self) -> Option<ExitStatus> {
        self.kill_group();
        let status = self.child.wait().ok();
        self.reaped = true;
        status
    }

    fn reap_with_deadline(&mut self, grace: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + grace;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => {
                    self.reaped = true;
                    return Some(status);
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        return self.terminate();
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => return self.terminate(),
            }
        }
    }
}

impl Drop for WorkerChild {
    fn drop(&mut self) {
        if !self.reaped {
            self.terminate();
        }
    }
}

enum ReadOutcome {
    Pending,
    TimedOut,
    Done(Result<Vec<u8>, ProtocolError>),
}

enum ReadState {
    Header { buf: [u8; FRAME_HEADER_LEN], filled: usize },
    Payload { buf: Vec<u8>, filled: usize },
}

impl ReadState {
    fn new() -> Self {
        Self::Header {
            buf: [0u8; FRAME_HEADER_LEN],
            filled: 0,
        }
    }

    /// Drive nonblocking reads until `WouldBlock`, `deadline`, EOF/error, or a full frame.
    fn drive<R: Read>(&mut self, reader: &mut R, deadline: Instant) -> ReadOutcome {
        loop {
            if Instant::now() >= deadline {
                return ReadOutcome::TimedOut;
            }
            match self {
                Self::Header { buf, filled } => match reader.read(&mut buf[*filled..]) {
                    Ok(0) => {
                        return ReadOutcome::Done(Err(ProtocolError::Io(
                            io::Error::from(io::ErrorKind::UnexpectedEof).to_string(),
                        )));
                    }
                    Ok(n) => {
                        *filled += n;
                        if *filled < FRAME_HEADER_LEN {
                            continue;
                        }
                        if buf[0..4] != MAGIC {
                            return ReadOutcome::Done(Err(ProtocolError::InvalidFormat(
                                "bad frame magic",
                            )));
                        }
                        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
                        if version != PROTOCOL_VERSION {
                            return ReadOutcome::Done(Err(ProtocolError::InvalidFormat(
                                "unsupported protocol version",
                            )));
                        }
                        let len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
                        if len == 0 || len > MAX_RESPONSE_BYTES {
                            return ReadOutcome::Done(Err(ProtocolError::TooLarge(
                                "frame payload length out of bounds",
                            )));
                        }
                        let mut payload = Vec::new();
                        if payload.try_reserve_exact(len).is_err() {
                            return ReadOutcome::Done(Err(ProtocolError::TooLarge(
                                "out of memory allocating response frame",
                            )));
                        }
                        payload.resize(len, 0);
                        *self = Self::Payload {
                            buf: payload,
                            filled: 0,
                        };
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return ReadOutcome::Pending,
                    Err(e) => return ReadOutcome::Done(Err(ProtocolError::Io(e.to_string()))),
                },
                Self::Payload { buf, filled } => match reader.read(&mut buf[*filled..]) {
                    Ok(0) => {
                        return ReadOutcome::Done(Err(ProtocolError::Io(
                            io::Error::from(io::ErrorKind::UnexpectedEof).to_string(),
                        )));
                    }
                    Ok(n) => {
                        *filled += n;
                        if *filled == buf.len() {
                            let done = std::mem::take(buf);
                            return ReadOutcome::Done(Ok(done));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return ReadOutcome::Pending,
                    Err(e) => return ReadOutcome::Done(Err(ProtocolError::Io(e.to_string()))),
                },
            }
        }
    }
}

enum WriteOutcome {
    Pending,
    Close,
    TimedOut,
}

/// Drive SIGPIPE-safe nonblocking writes of `[header][payload]` without copying
/// `payload`. Checks `deadline` each iteration to bound `EINTR`/ready bursts.
fn drive_write(
    fd: RawFd,
    header: &[u8; FRAME_HEADER_LEN],
    payload: &[u8],
    pos: &mut usize,
    deadline: Instant,
) -> WriteOutcome {
    let total = FRAME_HEADER_LEN + payload.len();
    while *pos < total {
        if Instant::now() >= deadline {
            return WriteOutcome::TimedOut;
        }
        let chunk = if *pos < FRAME_HEADER_LEN {
            &header[*pos..]
        } else {
            &payload[*pos - FRAME_HEADER_LEN..]
        };
        match send_nosignal(fd, chunk) {
            Ok(0) => return WriteOutcome::Close,
            Ok(n) => *pos += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return WriteOutcome::Pending,
            // A worker that exits/crashes before reading the full request
            // triggers EPIPE/ECONNRESET; close stdin and let stdout/wait decide.
            Err(_) => return WriteOutcome::Close,
        }
    }
    WriteOutcome::Close
}

fn poll_timeout_ms(remaining: Duration) -> i32 {
    let ms = remaining.as_millis();
    if ms == 0 {
        1
    } else if ms > i32::MAX as u128 {
        i32::MAX
    } else {
        ms as i32
    }
}

/// Spawn a fresh worker process (`exec`), send one bounded `CompileRequest`,
/// wait up to `timeout` for a validated `CompiledShaderBlob`, and always reap
/// the child process on completion, error, or timeout.
pub fn compile_in_worker<S: AsRef<OsStr>>(
    worker_exe: &Path,
    extra_args: &[S],
    request: &CompileRequest,
    timeout: Duration,
) -> Result<CompiledShaderBlob, WorkerError> {
    compile_in_worker_with_setup(
        worker_exe,
        extra_args,
        request,
        timeout,
        &mut |_end, fd| set_nonblocking(fd),
    )
}

/// `compile_in_worker` with an injectable nonblocking setup hook (test seam).
#[doc(hidden)]
pub fn compile_in_worker_with_setup<S: AsRef<OsStr>>(
    worker_exe: &Path,
    extra_args: &[S],
    request: &CompileRequest,
    timeout: Duration,
    setup: PipeSetup<'_>,
) -> Result<CompiledShaderBlob, WorkerError> {
    let payload = request.encode().map_err(WorkerError::InvalidRequest)?;
    let frame_len = u32::try_from(payload.len())
        .map_err(|_| WorkerError::InvalidRequest(ProtocolError::TooLarge("frame length overflow")))?;
    let mut header = [0u8; FRAME_HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..8].copy_from_slice(&PROTOCOL_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&frame_len.to_le_bytes());
    let expected_stage = request.stage;

    let (stdin_parent, stdin_child) =
        create_stdin_socketpair().map_err(|e| WorkerError::SpawnFailed(e.to_string()))?;

    let mut child = WorkerChild::new(
        Command::new(worker_exe)
            .args(extra_args)
            .stdin(Stdio::from(stdin_child))
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            // Own process group so a timeout can kill every descendant.
            .process_group(0)
            .spawn()
            .map_err(|e| WorkerError::SpawnFailed(e.to_string()))?,
    );

    let mut stdin = Some(stdin_parent);
    let mut stdout = child
        .child
        .stdout
        .take()
        .ok_or_else(|| WorkerError::SpawnFailed("missing worker stdout".into()))?;

    setup(PipeEnd::Stdin, stdin.as_ref().unwrap().as_raw_fd())
        .map_err(|e| WorkerError::SpawnFailed(format!("worker stdin nonblocking: {e}")))?;
    setup(PipeEnd::Stdout, stdout.as_raw_fd())
        .map_err(|e| WorkerError::SpawnFailed(format!("worker stdout nonblocking: {e}")))?;

    let deadline = Instant::now() + timeout;
    let mut write_pos = 0usize;
    let mut read_state = ReadState::new();
    let frame_result = loop {
        let now = Instant::now();
        if now >= deadline {
            child.terminate();
            return Err(WorkerError::Timeout);
        }

        let mut fds = [
            PollFd {
                fd: -1,
                events: 0,
                revents: 0,
            },
            PollFd {
                fd: -1,
                events: 0,
                revents: 0,
            },
        ];
        let mut nfds = 0usize;
        let stdin_slot = if let Some(ref s) = stdin {
            let slot = nfds;
            fds[slot] = PollFd {
                fd: s.as_raw_fd(),
                events: POLLOUT,
                revents: 0,
            };
            nfds += 1;
            Some(slot)
        } else {
            None
        };
        let stdout_slot = nfds;
        fds[stdout_slot] = PollFd {
            fd: stdout.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        nfds += 1;

        let wait_ms = poll_timeout_ms(deadline - now);
        // SAFETY: `fds` holds `nfds` initialized PollFd entries.
        let rc = unsafe { poll(fds.as_mut_ptr(), nfds, wait_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            child.terminate();
            return Err(WorkerError::SpawnFailed(format!("poll worker pipes: {err}")));
        }
        if rc == 0 {
            continue;
        }

        if let Some(slot) = stdin_slot {
            let revents = fds[slot].revents;
            if revents & (POLLERR | POLLHUP | POLLNVAL) != 0 {
                stdin = None;
            } else if revents & POLLOUT != 0 {
                let outcome = if let Some(ref s) = stdin {
                    drive_write(s.as_raw_fd(), &header, &payload, &mut write_pos, deadline)
                } else {
                    WriteOutcome::Close
                };
                match outcome {
                    WriteOutcome::Pending => {}
                    WriteOutcome::Close => stdin = None,
                    WriteOutcome::TimedOut => {
                        child.terminate();
                        return Err(WorkerError::Timeout);
                    }
                }
            }
        }

        let revents = fds[stdout_slot].revents;
        if revents & POLLNVAL != 0 {
            break Err(ProtocolError::Io(
                io::Error::new(io::ErrorKind::InvalidInput, "invalid worker stdout fd").to_string(),
            ));
        }
        if revents & (POLLIN | POLLHUP | POLLERR) != 0 {
            match read_state.drive(&mut stdout, deadline) {
                ReadOutcome::Pending => {}
                ReadOutcome::TimedOut => {
                    child.terminate();
                    return Err(WorkerError::Timeout);
                }
                ReadOutcome::Done(result) => break result,
            }
        }
    };

    drop(stdin);
    drop(stdout);

    let status = child.reap_with_deadline(Duration::from_millis(200));

    match status {
        Some(exit) if exit.success() => {}
        other => {
            return Err(WorkerError::Crashed {
                status: other.and_then(|s| s.code()),
            });
        }
    }

    let raw = frame_result.map_err(WorkerError::InvalidResponse)?;
    let response = CompileResponse::decode(&raw).map_err(WorkerError::InvalidResponse)?;
    match response {
        CompileResponse::Ok(blob) => {
            blob.validate(expected_stage)
                .map_err(WorkerError::InvalidResponse)?;
            Ok(*blob)
        }
        CompileResponse::Err { code, message } => Err(WorkerError::CompileFailed { code, message }),
    }
}
