//! Regression tests for #79 (inherited pipes must not extend the timeout and
//! no helper threads are detached) and #80 (fallible nonblocking pipe setup,
//! no orphan worker). Host only; uses `/bin/sh` as a stand-in worker.

use std::io;
use std::os::unix::io::RawFd;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use a5vk_compiler_worker::client::{
    compile_in_worker, compile_in_worker_with_setup, PipeEnd, WorkerError,
};
use a5vk_compiler_worker::protocol::{
    BindingMap, CompileRequest, EXPECTED_ABI_VERSION, STAGE_COMPUTE,
};

const SH: &str = "/bin/sh";

fn request() -> CompileRequest {
    CompileRequest {
        abi_version: EXPECTED_ABI_VERSION,
        stage: STAGE_COMPUTE,
        entry_point: "main".into(),
        spirv: vec![0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x01, 0x00],
        bindings: vec![BindingMap {
            set: 0,
            binding: 0,
            flat_slot: 0,
            kind: 1,
            sampler_slot: 0,
        }],
        spec_constants: vec![],
        robust_buffer_access: false,
    }
}

/// Run `f` on a thread and fail the test if it does not finish by `deadline`,
/// independently of the code under test.
fn within<T: Send + 'static>(deadline: Duration, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(deadline)
        .unwrap_or_else(|_| panic!("call did not return within {deadline:?}"))
}

/// A unique token usable as `sleep` seconds, so a test can find its own
/// processes in /proc without a pid file.
fn unique_sleep_token() -> String {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    format!("600.{:06}{:03}", std::process::id() % 1_000_000, n % 1000)
}

fn processes_with(token: &str) -> Vec<String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir("/proc").unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(cmd) = std::fs::read(entry.path().join("cmdline")) {
            if String::from_utf8_lossy(&cmd).contains(token) {
                found.push(name);
            }
        }
    }
    found
}

fn have(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .output()
        .map(|_| true)
        .unwrap_or(false)
}

#[test]
fn inherited_stdout_descendant_does_not_extend_the_timeout() {
    // `sh` exits at once; its background `sleep` inherits stdout and keeps the
    // pipe open for 3 s. Without nonblocking poll the caller could block for ~3 s.
    let started = Instant::now();
    let result = within(Duration::from_secs(2), || {
        compile_in_worker(
            Path::new(SH),
            &["-c", "sleep 3 & exit 0"],
            &request(),
            Duration::from_millis(50),
        )
    });
    let elapsed = started.elapsed();
    assert_eq!(result.unwrap_err(), WorkerError::Timeout);
    assert!(
        elapsed < Duration::from_secs(1),
        "timeout call took {elapsed:?}"
    );
}

#[test]
fn descendant_that_leaves_the_process_group_is_still_bounded() {
    if !have("setsid") {
        eprintln!("skipping: setsid not available");
        return;
    }
    let token = unique_sleep_token();
    let script = format!("setsid sleep {token} & exit 0");
    let started = Instant::now();
    let result = within(Duration::from_secs(2), move || {
        compile_in_worker(
            Path::new(SH),
            &["-c", script.as_str()],
            &request(),
            Duration::from_millis(50),
        )
    });
    let elapsed = started.elapsed();
    // Clean up the escaped sleeper this test created.
    let _ = Command::new("pkill").args(["-f", &format!("sleep {token}")]).status();
    assert_eq!(result.unwrap_err(), WorkerError::Timeout);
    assert!(
        elapsed < Duration::from_secs(1),
        "timeout call took {elapsed:?}"
    );
}

#[test]
fn timeout_kills_the_worker_and_leaves_no_process() {
    let token = unique_sleep_token();
    let script = format!("exec sleep {token}");
    let err = within(Duration::from_secs(2), {
        let script = script.clone();
        move || {
            compile_in_worker(
                Path::new(SH),
                &["-c", script.as_str()],
                &request(),
                Duration::from_millis(100),
            )
            .unwrap_err()
        }
    });
    assert_eq!(err, WorkerError::Timeout);
    assert_eq!(processes_with(&token), Vec::<String>::new());
}

#[test]
fn large_request_does_not_deadlock_when_worker_exits_early() {
    // Larger than the default 64 KiB Linux pipe buffer; verifies EPIPE/WouldBlock
    // handling in the nonblocking poll loop without hanging.
    let mut req = request();
    req.spirv = vec![0u8; 256 * 1024];
    let started = Instant::now();
    let err = within(Duration::from_secs(2), move || {
        compile_in_worker(
            Path::new(SH),
            &["-c", "exit 7"],
            &req,
            Duration::from_secs(1),
        )
        .unwrap_err()
    });
    assert_eq!(err, WorkerError::Crashed { status: Some(7) });
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[test]
fn sigpipe_default_disposition_child() {
    if std::env::var_os("A5VK_TEST_SIGPIPE_CHILD").is_none() {
        return;
    }
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    const SIGPIPE: i32 = 13;
    const SIG_DFL: usize = 0;
    // SAFETY: runs inside an isolated child test binary spawned specifically
    // to verify `send(MSG_NOSIGNAL)` never delivers SIGPIPE with SIG_DFL.
    unsafe { signal(SIGPIPE, SIG_DFL) };
    let mut req = request();
    req.spirv = vec![0u8; 256 * 1024];
    let err = compile_in_worker(
        Path::new(SH),
        &["-c", "exit 7"],
        &req,
        Duration::from_secs(1),
    )
    .unwrap_err();
    assert_eq!(err, WorkerError::Crashed { status: Some(7) });
}

#[test]
fn sigpipe_default_disposition_does_not_kill_caller() {
    let exe = std::env::current_exe().expect("current_exe");
    let status = Command::new(exe)
        .args(["--exact", "sigpipe_default_disposition_child", "--nocapture"])
        .env("A5VK_TEST_SIGPIPE_CHILD", "1")
        .status()
        .expect("spawn sigpipe child");
    assert!(
        status.success(),
        "caller subprocess was killed or failed under SIGPIPE=SIG_DFL: {status:?}"
    );
}

fn failing_setup(fail: PipeEnd) -> impl FnMut(PipeEnd, RawFd) -> io::Result<()> {
    move |end, _fd| {
        if end == fail {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "injected"));
        }
        Ok(())
    }
}

fn setup_failure_case(fail: PipeEnd, expect: &str) {
    let token = unique_sleep_token();
    let script = format!("exec sleep {token}");
    let mut setup = failing_setup(fail);
    let started = Instant::now();
    let err = compile_in_worker_with_setup(
        Path::new(SH),
        &["-c", script.as_str()],
        &request(),
        Duration::from_secs(5),
        &mut setup,
    )
    .unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(2));
    match err {
        WorkerError::SpawnFailed(msg) => {
            assert!(msg.contains(expect), "unexpected message: {msg}");
            assert!(msg.contains("injected"), "unexpected message: {msg}");
        }
        other => panic!("expected SpawnFailed, got {other:?}"),
    }
    assert_eq!(
        processes_with(&token),
        Vec::<String>::new(),
        "worker was left running after a {fail:?} nonblocking setup failure"
    );
}

#[test]
fn stdin_nonblocking_setup_failure_is_a_structured_error_and_reaps_the_worker() {
    setup_failure_case(PipeEnd::Stdin, "stdin");
}

#[test]
fn stdout_nonblocking_setup_failure_is_a_structured_error_and_reaps_the_worker() {
    setup_failure_case(PipeEnd::Stdout, "stdout");
}

#[test]
fn missing_worker_binary_is_a_spawn_error() {
    let err = compile_in_worker(
        Path::new("/nonexistent/a5vk-worker"),
        &[] as &[&str],
        &request(),
        Duration::from_millis(100),
    )
    .unwrap_err();
    assert!(matches!(err, WorkerError::SpawnFailed(_)), "{err:?}");
}
