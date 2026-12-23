//! CPU span times per frame.
//!
//! Each thread writes to its own buffer. The thread that presents collects
//! the buffers at the end of a frame, so a span takes only a lock that no
//! other thread uses at that moment. With tracing off, a span costs one
//! relaxed atomic read.
//!
//! The driver has no telemetry or network code. It writes one compact record
//! for each frame to a file or a local datagram socket; another program can
//! read and send them. `docs/a5vk-debugging.md` describes the record.

use crate::gpu_time::Pass;
use crate::settings;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixDatagram;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Bucket 0 is below 1 us. Bucket `i` is from `2^(i-1)` us to below `2^i` us.
/// The last bucket has no upper limit.
const BUCKETS: usize = 24;

/// A trace file does not grow past this size. On the phone it is usually in
/// memory (`/tmp`).
const MAX_FILE_BYTES: u64 = 64 << 20;

/// Render passes in one record. The rest of a frame has no pass times.
const MAX_PASSES: usize = 256;

/// Nodes in the span tree of one thread. Later nodes of the frame are lost.
const MAX_NODES: usize = 256;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Stats {
    count: u64,
    total: u64,
    /// `total` without the time in nested spans.
    own: u64,
    max: u64,
    buckets: [u32; BUCKETS],
}

fn bucket(nanos: u64) -> usize {
    let micros = nanos / 1000;
    ((u64::BITS - micros.leading_zeros()) as usize).min(BUCKETS - 1)
}

impl Stats {
    fn add(&mut self, total: u64, own: u64) {
        self.count += 1;
        self.total += total;
        self.own += own;
        self.max = self.max.max(total);
        self.buckets[bucket(total)] += 1;
    }

    fn merge(&mut self, other: &Stats) {
        self.count += other.count;
        self.total += other.total;
        self.own += other.own;
        self.max = self.max.max(other.max);
        for (to, from) in self.buckets.iter_mut().zip(other.buckets) {
            *to += from;
        }
    }

    /// The upper limit of the bucket that has the 95th percentile, in us.
    fn p95_micros(&self) -> f64 {
        let wanted = (self.count * 95).div_ceil(100);
        let mut seen = 0;
        for (index, count) in self.buckets.iter().enumerate().take(BUCKETS - 1) {
            seen += u64::from(*count);
            if seen >= wanted {
                return ((1u64 << index) as f64).min(self.max as f64 / 1e3);
            }
        }
        self.max as f64 / 1e3
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Totals {
    spans: BTreeMap<&'static str, Stats>,
    counters: BTreeMap<&'static str, u64>,
    /// The GPU time of each render pass, in the order in which they ran.
    passes: Vec<(Pass, u64)>,
    /// Only with `A5VK_TRACE_SLOW_MS`: the span tree of each thread.
    trees: Vec<Vec<Node>>,
}

/// All spans of a frame that have the same name and the same parent. A frame
/// can have hundreds of equal draws, so they are one node.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Node {
    /// Index of the parent, which is always before this node.
    parent: Option<usize>,
    name: &'static str,
    /// Start of the first span and end of the last one.
    start: u64,
    end: u64,
    /// 0 if the span is still open and only spans inside it have ended.
    count: u64,
    total: u64,
    max: u64,
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
    index: BTreeMap<(Option<usize>, &'static str), usize>,
}

impl Tree {
    fn node(&mut self, parent: Option<usize>, name: &'static str, start: u64, end: u64) -> Option<usize> {
        if let Some(&index) = self.index.get(&(parent, name)) {
            self.nodes[index].end = end;
            return Some(index);
        }
        if self.nodes.len() >= MAX_NODES {
            return None;
        }
        let index = self.nodes.len();
        self.nodes.push(Node { parent, name, start, end, count: 0, total: 0, max: 0 });
        self.index.insert((parent, name), index);
        Some(index)
    }

    /// Add a span that ended inside the `open` spans.
    fn add(&mut self, open: &[Open], span: &Open, end: u64) {
        let mut parent = None;
        for outer in open {
            parent = self.node(parent, outer.name, outer.start, end);
            if parent.is_none() {
                return;
            }
        }
        if let Some(index) = self.node(parent, span.name, span.start, end) {
            let node = &mut self.nodes[index];
            let total = end.saturating_sub(span.start);
            node.count += 1;
            node.total += total;
            node.max = node.max.max(total);
        }
    }
}

impl Totals {
    fn merge(&mut self, other: &Totals) {
        for (name, stats) in &other.spans {
            self.spans.entry(name).or_default().merge(stats);
        }
        for (name, amount) in &other.counters {
            *self.counters.entry(name).or_insert(0) += amount;
        }
        self.passes.extend(&other.passes);
        self.passes.truncate(MAX_PASSES);
        self.trees.extend(other.trees.iter().cloned());
    }

    fn add_gpu(&mut self, name: &'static str, pass: Option<Pass>, nanos: u64) {
        self.spans.entry(name).or_default().add(nanos, nanos);
        let Some(pass) = pass else { return; };
        // A pass can run in more than one submit.
        if let Some((_, total)) = self.passes.last_mut().filter(|(last, _)| *last == pass) {
            *total += nanos;
        } else if self.passes.len() < MAX_PASSES {
            self.passes.push((pass, nanos));
        }
    }
}

struct Open {
    serial: u64,
    name: &'static str,
    start: u64,
    nested: u64,
}

#[derive(Default)]
struct ThreadTrace {
    open: Vec<Open>,
    next_serial: u64,
    totals: Totals,
    /// `None` when no span trees are wanted.
    tree: Option<Tree>,
}

impl ThreadTrace {
    fn enter(&mut self, name: &'static str, now: u64) -> u64 {
        let serial = self.next_serial;
        self.next_serial += 1;
        self.open.push(Open { serial, name, start: now, nested: 0 });
        serial
    }

    /// Close a span. Spans normally close in reverse order. If an outer span
    /// closes first, the spans inside it end at the same time.
    fn exit(&mut self, serial: u64, now: u64) {
        if !self.open.iter().any(|open| open.serial == serial) {
            return;
        }
        while let Some(span) = self.open.pop() {
            let total = now.saturating_sub(span.start);
            let own = total.saturating_sub(span.nested);
            self.totals.spans.entry(span.name).or_default().add(total, own);
            if let Some(tree) = &mut self.tree {
                tree.add(&self.open, &span, now);
            }
            if let Some(parent) = self.open.last_mut() {
                parent.nested += total;
            }
            if span.serial == serial {
                break;
            }
        }
    }
}

type SharedTrace = Arc<Mutex<ThreadTrace>>;

static THREADS: Mutex<Vec<SharedTrace>> = Mutex::new(Vec::new());

thread_local! {
    static CURRENT: RefCell<Option<SharedTrace>> = const { RefCell::new(None) };
}

/// Run `f` on the buffer of this thread. Does nothing while the thread ends.
fn with_thread<R>(f: impl FnOnce(&mut ThreadTrace) -> R) -> Option<R> {
    CURRENT.try_with(|current| {
        let mut current = current.try_borrow_mut().ok()?;
        let shared = current.get_or_insert_with(|| {
            let settings = settings::get();
            let wanted = settings.trace.is_some() && settings.trace_slow_ms.is_some();
            let shared = SharedTrace::new(Mutex::new(ThreadTrace {
                tree: wanted.then(Tree::default), ..Default::default()
            }));
            if let Ok(mut threads) = THREADS.lock() {
                threads.push(shared.clone());
            }
            shared
        });
        let mut trace = shared.lock().ok()?;
        Some(f(&mut trace))
    }).ok().flatten()
}

/// Take the finished spans of all threads and forget threads that ended.
fn collect(threads: &mut Vec<SharedTrace>) -> Totals {
    let mut all = Totals::default();
    threads.retain(|shared| {
        // Read the owner count first: a thread that ends after this keeps its
        // buffer in the list until the next frame.
        let alive = Arc::strong_count(shared) > 1;
        if let Ok(mut trace) = shared.lock() {
            all.merge(&std::mem::take(&mut trace.totals));
            let nodes = trace.tree.as_mut().map(|tree| std::mem::take(tree).nodes);
            all.trees.extend(nodes.filter(|nodes| !nodes.is_empty()));
        }
        alive
    });
    all
}

fn now() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// True when `A5VK_OP_PROFILE` or `A5VK_TRACE` is set.
#[inline]
pub fn enabled() -> bool {
    const UNKNOWN: u8 = 0;
    const OFF: u8 = 1;
    const ON: u8 = 2;
    static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);
    match STATE.load(Ordering::Relaxed) {
        OFF => false,
        ON => true,
        _ => {
            let settings = settings::get();
            let on = settings.op_profile || settings.trace.is_some();
            STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

/// Times a scope on this thread. It must end on the thread that started it.
pub struct Span {
    serial: Option<u64>,
    _same_thread: PhantomData<*const ()>,
}

/// Start a span. Names have the form `group:name`.
#[inline]
pub fn span(name: &'static str) -> Span {
    let serial = if enabled() {
        with_thread(|trace| trace.enter(name, now()))
    } else {
        None
    };
    Span { serial, _same_thread: PhantomData }
}

impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if let Some(serial) = self.serial {
            with_thread(|trace| trace.exit(serial, now()));
        }
    }
}

/// Add to a named counter of the frame (for example bytes copied).
#[inline]
pub fn count(name: &'static str, amount: u64) {
    if enabled() {
        with_thread(|trace| *trace.totals.counters.entry(name).or_insert(0) += amount);
    }
}

/// Add GPU time that the command stream measured. `pass` is `None` for work
/// that is not in a render pass.
pub(crate) fn gpu(name: &'static str, pass: Option<Pass>, nanos: u64) {
    if enabled() {
        with_thread(|trace| trace.totals.add_gpu(name, pass, nanos));
    }
}

/// One JSON object on one line. Names are literals of this crate and need no
/// escape.
fn record_line(
    pid: u32, frame: u64, end_unix_us: u64, frame_start: u64, duration_us: u64, totals: &Totals,
) -> String {
    let mut out = format!(
        "{{\"v\":1,\"pid\":{pid},\"frame\":{frame},\"end_unix_us\":{end_unix_us},\"dur_us\":{duration_us},\"spans\":{{"
    );
    for (index, (name, stats)) in totals.spans.iter().enumerate() {
        let comma = if index == 0 { "" } else { "," };
        let _ = write!(out, "{comma}\"{name}\":[{},{},{},{},{{", stats.count, stats.total, stats.own, stats.max);
        let filled = stats.buckets.iter().enumerate().filter(|(_, count)| **count != 0);
        for (position, (bucket, count)) in filled.enumerate() {
            let comma = if position == 0 { "" } else { "," };
            let _ = write!(out, "{comma}\"{bucket}\":{count}");
        }
        out.push_str("}]");
    }
    out.push_str("},\"counts\":{");
    for (index, (name, amount)) in totals.counters.iter().enumerate() {
        let comma = if index == 0 { "" } else { "," };
        let _ = write!(out, "{comma}\"{name}\":{amount}");
    }
    out.push_str("},\"gpu_passes\":[");
    for (index, (pass, nanos)) in totals.passes.iter().enumerate() {
        let comma = if index == 0 { "" } else { "," };
        let _ = write!(out, "{comma}[{},{},{nanos}]", pass.width, pass.height);
    }
    out.push(']');
    if !totals.trees.is_empty() {
        write_trees(&mut out, &totals.trees, frame_start);
    }
    out.push_str("}\n");
    out
}

/// The trees of all threads in one list. Times are relative to the frame.
fn write_trees(out: &mut String, trees: &[Vec<Node>], frame_start: u64) {
    let micros = |time: u64| (time as i64 - frame_start as i64).div_euclid(1000);
    out.push_str(",\"tree\":[");
    let mut base = 0;
    for nodes in trees {
        for (index, node) in nodes.iter().enumerate() {
            let comma = if base + index == 0 { "" } else { "," };
            let parent = node.parent.map_or(-1, |parent| (base + parent) as i64);
            let _ = write!(out, "{comma}[{parent},\"{}\",{},{},{},{},{}]", node.name,
                micros(node.start), micros(node.end), node.count, node.total, node.max);
        }
        base += nodes.len();
    }
    out.push(']');
}

enum Sink {
    File { file: fs::File, written: u64, limit: u64 },
    Socket(UnixDatagram),
}

impl Sink {
    /// `unix:PATH` is a datagram socket that a reader made. Other values are
    /// a file.
    fn open(target: &Path, limit: u64) -> io::Result<Self> {
        if let Some(path) = target.as_os_str().as_bytes().strip_prefix(b"unix:") {
            let socket = UnixDatagram::unbound()?;
            socket.set_nonblocking(true)?;
            socket.connect(Path::new(std::ffi::OsStr::from_bytes(path)))?;
            return Ok(Self::Socket(socket));
        }
        // Do not block on a FIFO that has no reader.
        let file = fs::OpenOptions::new().create(true).append(true)
            .custom_flags(libc::O_NONBLOCK).open(target)?;
        let written = file.metadata()?.len();
        Ok(Self::File { file, written, limit })
    }

    /// Returns false when no more records can be written.
    fn write(&mut self, line: &str) -> io::Result<bool> {
        match self {
            Self::File { file, written, limit } => {
                if *written + line.len() as u64 > *limit {
                    return Ok(false);
                }
                file.write_all(line.as_bytes())?;
                *written += line.len() as u64;
                Ok(true)
            }
            // A slow reader loses records. The application must not wait.
            Self::Socket(socket) => match socket.send(line.as_bytes()) {
                Err(error) if error.kind() != io::ErrorKind::WouldBlock => Err(error),
                _ => Ok(true),
            },
        }
    }
}

struct Frames {
    sink: Option<Sink>,
    number: u64,
    frame_start: u64,
    window_start: u64,
    window_frames: u64,
    window: Totals,
}

static FRAMES: Mutex<Option<Frames>> = Mutex::new(None);

fn report(window: &Totals, frames: u64, wall_nanos: u64) -> String {
    let count = frames as f64;
    let mut out = format!(
        "a5vk: opprofile frames={frames} wall_ms_per_frame={:.2}\n", wall_nanos as f64 / 1e6 / count,
    );
    for (name, stats) in &window.spans {
        let _ = writeln!(
            out,
            "a5vk: opprofile span {name} n_per_frame={:.2} ms_per_frame={:.3} us_each={:.1} self_ms_per_frame={:.3} p95_us={:.1} max_us={:.1}",
            stats.count as f64 / count,
            stats.total as f64 / 1e6 / count,
            stats.total as f64 / 1e3 / stats.count.max(1) as f64,
            stats.own as f64 / 1e6 / count,
            stats.p95_micros(),
            stats.max as f64 / 1e3,
        );
    }
    for (name, amount) in &window.counters {
        let _ = writeln!(out, "a5vk: opprofile count {name} per_frame={:.1}", *amount as f64 / count);
    }
    out
}

/// End a frame (one successful present): write its record, and print the
/// report when the window is full. Open spans count in the next frame.
pub fn end_frame() {
    if !enabled() {
        return;
    }
    let settings = settings::get();
    let end = now();
    let mut totals = match THREADS.lock() {
        Ok(mut threads) => collect(&mut threads),
        Err(_) => return,
    };
    let Ok(mut guard) = FRAMES.lock() else { return; };
    let frames = guard.get_or_insert_with(|| Frames {
        sink: settings.trace.as_deref().and_then(|target| {
            Sink::open(target, MAX_FILE_BYTES)
                .map_err(|error| eprintln!("a5vk: trace open failed: {error}")).ok()
        }),
        number: 0,
        frame_start: 0,
        window_start: 0,
        window_frames: 0,
        window: Totals::default(),
    });
    frames.number += 1;
    let duration_us = end.saturating_sub(frames.frame_start) / 1000;
    if settings.trace_slow_ms.is_none_or(|limit| duration_us < limit.saturating_mul(1000)) {
        totals.trees.clear();
    }
    if let Some(sink) = &mut frames.sink {
        let unix_us = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |time| time.as_micros() as u64);
        let line = record_line(std::process::id(), frames.number, unix_us,
            frames.frame_start, duration_us, &totals);
        totals.trees.clear();
        match sink.write(&line) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("a5vk: trace stopped: the file has {} MiB", MAX_FILE_BYTES >> 20);
                frames.sink = None;
            }
            Err(error) => {
                eprintln!("a5vk: trace stopped: {error}");
                frames.sink = None;
            }
        }
    }
    frames.frame_start = end;
    if settings.op_profile {
        frames.window.merge(&totals);
        frames.window_frames += 1;
        if frames.window_frames >= settings.op_profile_frames {
            eprint!("{}", report(&frames.window, frames.window_frames,
                end.saturating_sub(frames.window_start)));
            frames.window = Totals::default();
            frames.window_frames = 0;
            frames.window_start = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(trace: &ThreadTrace, name: &str) -> (u64, u64, u64, u64) {
        let stats = &trace.totals.spans[name];
        (stats.count, stats.total, stats.own, stats.max)
    }

    #[test]
    fn nested_time_is_not_counted_twice() {
        let mut trace = ThreadTrace::default();
        let outer = trace.enter("vk:QueueSubmit", 0);
        let first = trace.enter("op:Draw", 10);
        let inner = trace.enter("msm_wait:graphics", 20);
        trace.exit(inner, 50);
        trace.exit(first, 60);
        let second = trace.enter("op:Draw", 70);
        trace.exit(second, 90);
        trace.exit(outer, 100);
        assert_eq!(stats(&trace, "vk:QueueSubmit"), (1, 100, 30, 100));
        assert_eq!(stats(&trace, "op:Draw"), (2, 70, 40, 50));
        assert_eq!(stats(&trace, "msm_wait:graphics"), (1, 30, 30, 30));
        // The self times add up to the time of the outer span.
        assert_eq!(trace.totals.spans.values().map(|stats| stats.own).sum::<u64>(), 100);
    }

    #[test]
    fn an_outer_span_that_closes_first_closes_the_inner_ones() {
        let mut trace = ThreadTrace::default();
        let outer = trace.enter("a:outer", 0);
        let inner = trace.enter("a:inner", 10);
        trace.exit(outer, 40);
        let next = trace.enter("a:next", 50);
        trace.exit(inner, 60);
        trace.exit(next, 70);
        assert_eq!(stats(&trace, "a:outer"), (1, 40, 10, 40));
        assert_eq!(stats(&trace, "a:inner"), (1, 30, 30, 30));
        assert_eq!(stats(&trace, "a:next"), (1, 20, 20, 20));
        assert!(trace.open.is_empty());
    }

    #[test]
    fn bucket_limits_and_percentile() {
        for (nanos, expected) in [(0, 0), (999, 0), (1000, 1), (1999, 1), (2000, 2), (4000, 3), (u64::MAX, BUCKETS - 1)] {
            assert_eq!(bucket(nanos), expected, "{nanos}");
        }
        let mut stats = Stats::default();
        for _ in 0..95 {
            stats.add(1500, 1500);
        }
        for _ in 0..5 {
            stats.add(900_000, 900_000);
        }
        assert_eq!(stats.p95_micros(), 2.0);
        stats.add(900_000, 900_000);
        assert_eq!(stats.p95_micros(), 900.0);
    }

    #[test]
    fn collect_takes_all_threads_and_forgets_ended_ones() {
        let alive = SharedTrace::default();
        let ended = SharedTrace::default();
        for shared in [&alive, &ended] {
            let mut trace = shared.lock().unwrap();
            let serial = trace.enter("op:Draw", 0);
            trace.exit(serial, 5000);
        }
        let open = alive.lock().unwrap().enter("vk:QueuePresent", 0);
        let mut threads = vec![alive.clone(), ended];
        let totals = collect(&mut threads);
        assert_eq!(totals.spans["op:Draw"].count, 2);
        assert!(!totals.spans.contains_key("vk:QueuePresent"));
        assert_eq!(threads.len(), 1);
        // The open span is still there and counts in the next frame.
        alive.lock().unwrap().exit(open, 7000);
        assert_eq!(collect(&mut threads).spans["vk:QueuePresent"].total, 7000);
        assert_eq!(collect(&mut threads), Totals::default());
    }

    fn sample() -> Totals {
        let mut totals = Totals::default();
        totals.spans.entry("op:Draw").or_default().add(3000, 1000);
        totals.spans.entry("op:Draw").or_default().add(500, 500);
        totals.spans.entry("vk:QueueSubmit").or_default().add(9000, 5500);
        totals.counters.insert("passes", 2);
        let pass = |serial, width, height| Some(Pass { serial, width, height });
        totals.add_gpu("gpu:graphics", pass(1, 2048, 2048), 1500);
        totals.add_gpu("gpu:graphics", pass(2, 720, 1280), 4000);
        totals.add_gpu("gpu:graphics", pass(2, 720, 1280), 1000);
        totals.add_gpu("gpu:graphics", None, 0);
        totals
    }

    #[test]
    fn documented_record_matches() {
        let mut totals = sample();
        let line = record_line(7, 2, 1_000_000, 0, 16_000, &totals);
        assert_eq!(line.matches('\n').count(), 1);
        let document = include_str!("../../../docs/a5vk-debugging.md");
        assert!(document.contains(line.trim_end()), "docs/a5vk-debugging.md must show: {line}");
        // The same record with a tree has only that field more.
        totals.trees = vec![sample_tree(), sample_tree()];
        let slow = record_line(7, 2, 1_000_000, 5_000_000, 16_000, &totals);
        let tree = slow.strip_prefix(line.trim_end().strip_suffix('}').unwrap()).unwrap()
            .trim_start_matches(',').trim_end().strip_suffix('}').unwrap();
        assert!(document.contains(tree), "docs/a5vk-debugging.md must show: {tree}");
    }

    /// Two draws in a submit, then the present, which is still open.
    fn sample_tree() -> Vec<Node> {
        let mut trace = ThreadTrace { tree: Some(Tree::default()), ..Default::default() };
        let submit = trace.enter("vk:QueueSubmit", 5_001_000);
        for start in [5_002_000, 5_006_000] {
            let draw = trace.enter("op:Draw", start);
            trace.exit(draw, start + 3000);
        }
        trace.exit(submit, 5_010_000);
        trace.enter("vk:QueuePresent", 5_012_000);
        let wait = trace.enter("msm_wait:other", 5_013_000);
        trace.exit(wait, 5_015_000);
        trace.tree.unwrap().nodes
    }

    #[test]
    fn a_tree_has_one_node_for_equal_spans() {
        let nodes = sample_tree();
        let short: Vec<_> = nodes.iter().map(|n| (n.parent, n.name, n.start, n.end, n.count, n.total)).collect();
        assert_eq!(short, [
            (None, "vk:QueueSubmit", 5_001_000, 5_010_000, 1, 9000),
            (Some(0), "op:Draw", 5_002_000, 5_009_000, 2, 6000),
            (None, "vk:QueuePresent", 5_012_000, 5_015_000, 0, 0),
            (Some(2), "msm_wait:other", 5_013_000, 5_015_000, 1, 2000),
        ]);
    }

    #[test]
    fn a_tree_has_a_limit() {
        let names: Vec<&'static str> = (0..MAX_NODES + 10).map(|i| &*format!("t:{i}").leak()).collect();
        let mut trace = ThreadTrace { tree: Some(Tree::default()), ..Default::default() };
        for name in &names {
            let span = trace.enter(name, 0);
            trace.exit(span, 1);
        }
        assert_eq!(trace.tree.unwrap().nodes.len(), MAX_NODES);
        assert_eq!(trace.totals.spans.len(), names.len());
    }

    #[test]
    fn a_new_frame_starts_a_new_tree() {
        let shared = SharedTrace::new(Mutex::new(ThreadTrace { tree: Some(Tree::default()), ..Default::default() }));
        let present = shared.lock().unwrap().enter("vk:QueuePresent", 0);
        let mut threads = vec![shared.clone()];
        assert!(collect(&mut threads).trees.is_empty());
        shared.lock().unwrap().exit(present, 7000);
        let trees = collect(&mut threads).trees;
        assert_eq!((trees.len(), trees[0].len(), trees[0][0].total), (1, 1, 7000));
        assert!(collect(&mut threads).trees.is_empty());
    }

    #[test]
    fn report_keeps_the_old_fields_first() {
        let text = report(&sample(), 2, 32_000_000);
        assert!(text.starts_with("a5vk: opprofile frames=2 wall_ms_per_frame=16.00\n"));
        assert!(text.contains("span op:Draw n_per_frame=1.00 ms_per_frame=0.002 us_each=1.8 self_ms_per_frame=0.001 p95_us=3.0 max_us=3.0\n"), "{text}");
        assert!(text.ends_with("a5vk: opprofile count passes per_frame=1.0\n"));
    }

    #[test]
    fn file_sink_appends_and_stops_at_the_limit() {
        let path = std::env::temp_dir().join(format!("a5vk-trace-{}.jsonl", std::process::id()));
        let _ = fs::remove_file(&path);
        assert!(Sink::open(&path, 10).unwrap().write("12345\n").unwrap());
        let mut again = Sink::open(&path, 10).unwrap();
        assert!(!again.write("12345\n").unwrap());
        assert!(again.write("123\n").unwrap());
        assert_eq!(fs::read_to_string(&path).unwrap(), "12345\n123\n");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn socket_sink_sends_records_and_never_blocks() {
        let path = std::env::temp_dir().join(format!("a5vk-trace-{}.sock", std::process::id()));
        let _ = fs::remove_file(&path);
        let reader = UnixDatagram::bind(&path).unwrap();
        let mut target = std::ffi::OsString::from("unix:");
        target.push(&path);
        let mut sink = Sink::open(Path::new(&target), 0).unwrap();
        // More than a socket queue holds: the rest is lost, without an error.
        for _ in 0..5000 {
            assert!(sink.write("record\n").unwrap());
        }
        let mut data = [0u8; 64];
        let size = reader.recv(&mut data).unwrap();
        assert_eq!(&data[..size], b"record\n");
        drop(reader);
        // Another test starts a process. Until that process runs its program it
        // has a copy of the reader, so the socket can stay open for a moment.
        let closed = (0..500).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            sink.write("record\n").is_err()
        });
        assert!(closed);
        fs::remove_file(&path).unwrap();
    }

    /// Reads the literals in the source, so a new span cannot break the form.
    #[test]
    fn span_names_have_one_form() {
        let source = include_str!("icd.rs");
        let names: Vec<&str> = source.split("trace::span(\"").skip(1)
            .map(|rest| rest.split('"').next().unwrap()).collect();
        assert!(names.len() > 25, "found {}", names.len());
        for name in names {
            let (group, rest) = name.split_once(':').unwrap_or_else(|| panic!("{name} has no group"));
            assert!(["vk", "rec", "draw", "flush", "clear"].contains(&group), "{name}: new group");
            assert!(!rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'), "{name}");
        }
    }
}
