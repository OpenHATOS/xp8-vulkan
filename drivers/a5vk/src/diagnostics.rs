//! Host- and device-side diagnostics for `a5vk`.
//!
//! This module deliberately has no dependency on the OTel client: the ICD
//! writes a small structured stderr report and, when requested, raw PM4
//! command streams.  The phone test harness owns telemetry.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static DUMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

static SUBMIT_COUNT: AtomicU64 = AtomicU64::new(0);
static SUBMIT_NANOS: AtomicU64 = AtomicU64::new(0);
static WAIT_NANOS: AtomicU64 = AtomicU64::new(0);
static ACQUIRE_COUNT: AtomicU64 = AtomicU64::new(0);
static ACQUIRE_NANOS: AtomicU64 = AtomicU64::new(0);
static ACQUIRE_MAX: AtomicU64 = AtomicU64::new(0);

/// True when `A5VK_PROFILE` is set: submit/wait timings are accumulated and a
/// running average is printed every 200 submissions.
pub fn submit_profile_enabled() -> bool {
    std::env::var_os("A5VK_PROFILE").is_some()
}

/// Record one swapchain acquire. `nanos` is the wall-clock duration of
/// `vkAcquireNextImageKHR`, including any wait for a released `wl_buffer`.
pub fn record_acquire(nanos: u64) {
    let count = ACQUIRE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    ACQUIRE_NANOS.fetch_add(nanos, Ordering::Relaxed);
    ACQUIRE_MAX.fetch_max(nanos, Ordering::Relaxed);
    if count % 20 == 0 {
        let acquire = ACQUIRE_NANOS.load(Ordering::Relaxed);
        let max = ACQUIRE_MAX.load(Ordering::Relaxed);
        eprintln!("a5vk: profile acquires={count} acquire_avg={}us acquire_max={}us", acquire / count / 1000, max / 1000);
    }
}

/// Record one MSM submit + fence-wait pair. `submit_nanos` and `wait_nanos`
/// are the wall-clock durations of the two ioctls respectively.
pub fn record_submit(submit_nanos: u64, wait_nanos: u64) {
    let count = SUBMIT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    SUBMIT_NANOS.fetch_add(submit_nanos, Ordering::Relaxed);
    WAIT_NANOS.fetch_add(wait_nanos, Ordering::Relaxed);
    if count % 200 == 0 {
        let submit = SUBMIT_NANOS.load(Ordering::Relaxed);
        let wait = WAIT_NANOS.load(Ordering::Relaxed);
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        eprintln!(
            "a5vk: profile t={secs} submits={count} submit_avg={}us wait_avg={}us",
            submit / count / 1000,
            wait / count / 1000,
        );
    }
}

/// `A5VK_OP_PROFILE=1`: attribute wall time per frame to named spans (Vulkan
/// entry points, executed command ops, MSM submit and fence wait by stage).
/// A report is printed to stderr every `A5VK_OP_PROFILE_FRAMES` presents
/// (default 30). Spans nest, so entry-point totals include the op spans.
pub fn op_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("A5VK_OP_PROFILE").is_some())
}

struct OpProfile {
    window_start: Instant,
    frames: u64,
    spans: std::collections::BTreeMap<&'static str, (u64, u64)>,
    counters: std::collections::BTreeMap<&'static str, u64>,
}

static OP_PROFILE: Mutex<Option<OpProfile>> = Mutex::new(None);

fn with_op_profile(f: impl FnOnce(&mut OpProfile)) {
    let Ok(mut guard) = OP_PROFILE.lock() else { return; };
    let profile = guard.get_or_insert_with(|| OpProfile {
        window_start: Instant::now(),
        frames: 0,
        spans: Default::default(),
        counters: Default::default(),
    });
    f(profile);
}

/// Times a scope when op profiling is enabled; free otherwise.
pub struct Span(Option<(&'static str, Instant)>);

pub fn span(name: &'static str) -> Span {
    Span(op_profile_enabled().then(|| (name, Instant::now())))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((name, start)) = self.0.take() {
            let nanos = start.elapsed().as_nanos() as u64;
            with_op_profile(|profile| {
                let entry = profile.spans.entry(name).or_insert((0, 0));
                entry.0 += 1;
                entry.1 += nanos;
            });
        }
    }
}

/// Add to a named per-window counter (for example bytes copied).
pub fn op_count(name: &'static str, amount: u64) {
    if op_profile_enabled() {
        with_op_profile(|profile| *profile.counters.entry(name).or_insert(0) += amount);
    }
}

fn note_is_new(seen: &mut std::collections::BTreeSet<String>, key: &str) -> bool {
    seen.insert(key.to_owned())
}

/// Print `a5vk: opprofile note <line>` the first time `key` is seen while
/// op profiling is enabled (for example one line per distinct render pass).
pub fn op_note_once(key: String, line: impl FnOnce() -> String) {
    if !op_profile_enabled() {
        return;
    }
    static SEEN: Mutex<std::collections::BTreeSet<String>> = Mutex::new(std::collections::BTreeSet::new());
    let Ok(mut seen) = SEEN.lock() else { return; };
    if note_is_new(&mut seen, &key) {
        eprintln!("a5vk: opprofile note {}", line());
    }
}

/// Mark the end of a frame (one successful present) and print the window
/// report when it is full.
pub fn op_profile_frame() {
    if !op_profile_enabled() {
        return;
    }
    static WINDOW: OnceLock<u64> = OnceLock::new();
    let window = *WINDOW.get_or_init(|| {
        std::env::var("A5VK_OP_PROFILE_FRAMES").ok().and_then(|v| v.parse().ok()).filter(|v| *v > 0).unwrap_or(30)
    });
    with_op_profile(|profile| {
        profile.frames += 1;
        if profile.frames < window {
            return;
        }
        let frames = profile.frames as f64;
        let wall_ms = profile.window_start.elapsed().as_secs_f64() * 1000.0;
        let mut out = format!(
            "a5vk: opprofile frames={} wall_ms_per_frame={:.2}\n",
            profile.frames, wall_ms / frames,
        );
        for (name, (count, nanos)) in &profile.spans {
            out.push_str(&format!(
                "a5vk: opprofile span {name} n_per_frame={:.2} ms_per_frame={:.3} us_each={:.1}\n",
                *count as f64 / frames,
                *nanos as f64 / 1e6 / frames,
                *nanos as f64 / 1e3 / (*count).max(1) as f64,
            ));
        }
        for (name, amount) in &profile.counters {
            out.push_str(&format!(
                "a5vk: opprofile count {name} per_frame={:.1}\n", *amount as f64 / frames,
            ));
        }
        eprint!("{out}");
        profile.frames = 0;
        profile.spans.clear();
        profile.counters.clear();
        profile.window_start = Instant::now();
    });
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Devcoredump {
    pub path: PathBuf,
    pub size: u64,
}

fn dump_from_path(path: PathBuf) -> Devcoredump {
    let size = fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    Devcoredump { path, size }
}

/// Find `devcd*/data` entries below a `/sys/class/devcoredump`-style root.
///
/// Both a class directory (containing `devcdN/data`) and the device directory
/// itself (containing `data`) are accepted, which keeps the helper testable on
/// a normal filesystem.
pub fn find_devcoredumps_in(root: &Path) -> Vec<Devcoredump> {
    let direct = root.join("data");
    if direct.is_file() {
        return vec![dump_from_path(direct)];
    }
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dumps = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path().join("data");
        if path.is_file() {
            dumps.push(dump_from_path(path));
        }
    }
    dumps.sort_by(|a, b| a.path.cmp(&b.path));
    dumps
}

pub fn devcoredump_root() -> PathBuf {
    std::env::var_os("A5VK_DEVCOREDUMP_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/sys/class/devcoredump"))
}

pub fn format_device_lost(stage: &str, detail: &str, dumps: &[Devcoredump]) -> String {
    let mut out = format!("a5vk: device lost stage={stage} detail={detail}");
    if dumps.is_empty() {
        out.push_str("\na5vk: devcoredump none found");
    } else {
        for dump in dumps {
            out.push_str(&format!(
                "\na5vk: devcoredump path={} size={} (copy within 5 min; echo 1 > data releases it)",
                dump.path.display(),
                dump.size
            ));
        }
    }
    out
}

/// Emit one structured device-lost report.  The device-state caller is
/// responsible for reporting only the first loss so repeated submissions do
/// not flood the log.
pub fn report_device_lost(stage: &str, detail: &str) {
    let dumps = find_devcoredumps_in(&devcoredump_root());
    eprintln!("{}", format_device_lost(stage, detail, &dumps));
}

fn sanitize_stage(stage: &str) -> String {
    let cleaned: String = stage
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "stream".to_string()
    } else {
        cleaned
    }
}

/// Write raw little-endian PM4 dwords to `dir`, returning the new path.
pub fn write_command_stream_to(
    dir: &Path,
    stage: &str,
    dwords: &[u32],
) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let seq = DUMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(
        "{}-{}-{seq}.pm4",
        sanitize_stage(stage),
        std::process::id()
    ));
    let mut bytes = Vec::with_capacity(dwords.len().saturating_mul(4));
    for word in dwords {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    fs::write(&path, bytes)?;
    Ok(path)
}

/// Dump a submitted command stream when `A5VK_DUMP_DIR` is set.
///
/// No allocation happens when the environment variable is absent.
pub fn dump_command_stream(stage: &str, dwords: &[u32]) -> Option<PathBuf> {
    let dir = std::env::var_os("A5VK_DUMP_DIR")?;
    write_command_stream_to(Path::new(&dir), stage, dwords).ok()
}

/// Optional application-side present timing. The timestamp is after the
/// Wayland submission, not a compositor scanout or video decode timestamp.
struct FrameLog {
    file: fs::File,
    origin: Instant,
}

impl FrameLog {
    fn open(path: &Path) -> io::Result<Self> {
        let mut file = fs::OpenOptions::new().create(true).append(true).open(path)?;
        if file.metadata()?.len() == 0 {
            file.write_all(b"pid,swapchain,elapsed_us,present_us\n")?;
        }
        Ok(Self { file, origin: Instant::now() })
    }

    fn record(&mut self, swapchain: u64, start: Instant, end: Instant) -> io::Result<()> {
        let line = format!("{},{},{},{}\n", std::process::id(), swapchain,
            end.saturating_duration_since(self.origin).as_micros(),
            end.saturating_duration_since(start).as_micros());
        self.file.write_all(line.as_bytes())
    }
}

static FRAME_LOG: OnceLock<Option<Mutex<Option<FrameLog>>>> = OnceLock::new();

fn frame_log() -> Option<&'static Mutex<Option<FrameLog>>> {
    FRAME_LOG.get_or_init(|| {
        let log = std::env::var_os("XP8_ICED_FRAME_LOG").and_then(|path| {
            match FrameLog::open(Path::new(&path)) {
                Ok(log) => Some(log),
                Err(err) => { eprintln!("a5vk: frame log open failed: {err}"); None }
            }
        });
        log.map(|log| Mutex::new(Some(log)))
    }).as_ref()
}

pub fn present_start() -> Option<Instant> {
    frame_log()?.lock().ok()?.as_ref()?;
    Some(Instant::now())
}

pub fn record_present(swapchain: u64, start: Option<Instant>) {
    let Some(start) = start else { return; };
    let end = Instant::now();
    let Some(log) = frame_log() else { return; };
    let Ok(mut guard) = log.lock() else { return; };
    if let Some(log) = guard.as_mut() {
        if let Err(err) = log.record(swapchain, start, end) {
            eprintln!("a5vk: frame log write failed: {err}");
            *guard = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_once_reports_each_key_a_single_time() {
        let mut seen = std::collections::BTreeSet::new();
        assert!(note_is_new(&mut seen, "pass:rgba8:d32:1080x1920"));
        assert!(!note_is_new(&mut seen, "pass:rgba8:d32:1080x1920"));
        assert!(note_is_new(&mut seen, "pass:rgba8:none:1080x1920"));
    }

    fn temp_dir(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "a5vk-diag-{name}-{}-{}",
            std::process::id(),
            DUMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    #[test]
    fn frame_log_records_monotonic_times_and_one_header() {
        let root = temp_dir("frames");
        let path = root.join("frames.csv");
        let mut log = FrameLog::open(&path).unwrap();
        let start = log.origin;
        let end = start + std::time::Duration::from_micros(16000);
        log.record(7, start, end).unwrap();
        drop(log);
        let mut reopened = FrameLog::open(&path).unwrap();
        let start = reopened.origin;
        reopened.record(8, start, start).unwrap();
        let data = fs::read_to_string(&path).unwrap();
        assert_eq!(data.matches("pid,swapchain,elapsed_us,present_us").count(), 1);
        assert!(data.contains(",7,16000,16000\n"));
        assert!(data.contains(",8,0,0\n"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn finds_devcd_data_and_formats_report() {
        let root = temp_dir("dumps");
        let first = root.join("devcd0");
        let second = root.join("devcd1");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fs::write(first.join("data"), [1u8, 2, 3, 4]).unwrap();
        fs::write(second.join("data"), [5u8; 8]).unwrap();

        let dumps = find_devcoredumps_in(&root);
        assert_eq!(dumps.len(), 2);
        assert_eq!(dumps[0].path, first.join("data"));
        assert_eq!(dumps[0].size, 4);
        assert_eq!(dumps[1].size, 8);

        let report = format_device_lost("draw.wait_fence", "timeout", &dumps);
        assert!(report.contains("stage=draw.wait_fence"));
        assert!(report.contains("devcd0/data"));
        assert!(report.contains("size=4"));
        assert!(report.contains("echo 1 > data"));
        let empty = format_device_lost("submit", "eio", &[]);
        assert!(empty.contains("none found"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn command_stream_is_little_endian_pm4() {
        let root = temp_dir("stream");
        let path = write_command_stream_to(&root, "draw/1", &[0xdead_beef, 0x1234_5678]).unwrap();
        assert!(path.file_name().unwrap().to_string_lossy().starts_with("draw_1-"));
        assert!(path.extension().is_some_and(|ext| ext == "pm4"));
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes, [0xef, 0xbe, 0xad, 0xde, 0x78, 0x56, 0x34, 0x12]);
        let _ = fs::remove_dir_all(&root);
    }
}
