//! Adds frame records and writes them as OTLP metrics in JSON. The slowest
//! frame that has a span tree also becomes an OTLP trace.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// The histogram buckets of the record: below 1 us, then powers of two.
const BUCKETS: usize = 24;

/// Limit for the different processes and names of one window. The socket is
/// open to every local program that can write to its path.
const MAX_SERIES: usize = 4096;

#[derive(Default)]
struct Histogram {
    count: u64,
    sum_us: f64,
    max_us: f64,
    buckets: [u64; BUCKETS],
}

impl Histogram {
    fn add_one(&mut self, micros: u64) {
        self.count += 1;
        self.sum_us += micros as f64;
        self.max_us = self.max_us.max(micros as f64);
        self.buckets[((u64::BITS - micros.leading_zeros()) as usize).min(BUCKETS - 1)] += 1;
    }
}

#[derive(Default)]
struct Process {
    start_us: u64,
    end_us: u64,
    frames: Histogram,
    spans: BTreeMap<String, (Histogram, f64)>,
    counts: BTreeMap<String, u64>,
}

struct Span {
    name: String,
    count: u64,
    total: u64,
    own: u64,
    max: u64,
    buckets: Vec<(usize, u64)>,
}

struct Record {
    pid: u64,
    end_us: u64,
    duration_us: u64,
    spans: Vec<Span>,
    counts: Vec<(String, u64)>,
    slow: Option<SlowFrame>,
}

struct Node {
    parent: Option<usize>,
    name: String,
    /// Relative to the start of the frame. Negative: it started earlier.
    start_us: i64,
    end_us: i64,
    count: u64,
    total: u64,
    max: u64,
}

struct SlowFrame {
    pid: u64,
    number: u64,
    end_us: u64,
    duration_us: u64,
    /// Width, height and nanoseconds.
    passes: Vec<[u64; 3]>,
    tree: Vec<Node>,
}

fn parse_node(index: usize, value: &Value) -> Option<Node> {
    let [parent, name, start, end, count, total, max] = value.as_array()?.as_slice() else { return None };
    let parent = match parent.as_i64()? {
        -1 => None,
        // A parent is always before its nodes.
        parent => Some(usize::try_from(parent).ok().filter(|parent| *parent < index)?),
    };
    Some(Node { parent, name: name.as_str()?.to_owned(), start_us: start.as_i64()?, end_us: end.as_i64()?,
        count: count.as_u64()?, total: total.as_u64()?, max: max.as_u64()? })
}

fn parse_pass(value: &Value) -> Option<[u64; 3]> {
    let [width, height, nanos] = value.as_array()?.as_slice() else { return None };
    Some([width.as_u64()?, height.as_u64()?, nanos.as_u64()?])
}

fn parse(data: &[u8]) -> Option<Record> {
    let value: Value = serde_json::from_slice(data).ok()?;
    let number = |name: &str| value.get(name)?.as_u64();
    if number("v")? != 1 {
        return None;
    }
    let object = |name: &str| -> Option<&Map<String, Value>> { value.get(name)?.as_object() };
    let mut spans = Vec::new();
    for (name, fields) in object("spans")? {
        let [count, total, own, max, buckets] = fields.as_array()?.as_slice() else { return None };
        let buckets = buckets.as_object()?.iter()
            .map(|(index, count)| Some((index.parse().ok().filter(|index| *index < BUCKETS)?, count.as_u64()?)))
            .collect::<Option<Vec<_>>>()?;
        let count = count.as_u64()?;
        // A collector rejects a histogram if these are different.
        if buckets.iter().try_fold(0u64, |sum, (_, n)| sum.checked_add(*n)) != Some(count) {
            return None;
        }
        spans.push(Span { name: name.clone(), count, total: total.as_u64()?, own: own.as_u64()?, max: max.as_u64()?, buckets });
    }
    let counts = object("counts")?.iter()
        .map(|(name, amount)| Some((name.clone(), amount.as_u64()?))).collect::<Option<_>>()?;
    let (pid, end_us, duration_us) = (number("pid")?, number("end_unix_us")?, number("dur_us")?);
    let slow = match value.get("tree") {
        None => None,
        Some(tree) => Some(SlowFrame {
            pid, number: number("frame")?, end_us, duration_us,
            passes: value.get("gpu_passes")?.as_array()?.iter().map(parse_pass).collect::<Option<_>>()?,
            tree: tree.as_array()?.iter().enumerate()
                .map(|(index, node)| parse_node(index, node)).collect::<Option<_>>()?,
        }),
    };
    Some(Record { pid, end_us, duration_us, spans, counts, slow })
}

#[derive(Default)]
pub struct Window {
    processes: BTreeMap<u64, Process>,
    series: usize,
    /// The slowest frame that has a span tree.
    slowest: Option<SlowFrame>,
    pub rejected: u64,
}

impl Window {
    /// Add one record. A record that is not valid is counted and not used.
    pub fn add(&mut self, data: &[u8]) {
        let Some(record) = parse(data) else {
            self.rejected += 1;
            return;
        };
        let known = self.processes.get(&record.pid);
        let new = usize::from(known.is_none())
            + record.spans.iter().filter(|span| known.is_none_or(|p| !p.spans.contains_key(&span.name))).count()
            + record.counts.iter().filter(|(name, _)| known.is_none_or(|p| !p.counts.contains_key(name))).count();
        if self.series + new > MAX_SERIES {
            self.rejected += 1;
            return;
        }
        self.series += new;
        if let Some(slow) = record.slow {
            if self.slowest.as_ref().is_none_or(|slowest| slow.duration_us > slowest.duration_us) {
                self.slowest = Some(slow);
            }
        }
        let process = self.processes.entry(record.pid).or_default();
        let start = record.end_us.saturating_sub(record.duration_us);
        process.start_us = if process.frames.count == 0 { start } else { process.start_us.min(start) };
        process.end_us = process.end_us.max(record.end_us);
        process.frames.add_one(record.duration_us);
        for span in record.spans {
            let (histogram, own_us) = process.spans.entry(span.name).or_default();
            histogram.count = histogram.count.saturating_add(span.count);
            histogram.sum_us += span.total as f64 / 1e3;
            histogram.max_us = histogram.max_us.max(span.max as f64 / 1e3);
            for (index, count) in span.buckets {
                histogram.buckets[index] = histogram.buckets[index].saturating_add(count);
            }
            *own_us += span.own as f64 / 1e3;
        }
        for (name, amount) in record.counts {
            let sum = process.counts.entry(name).or_default();
            *sum = sum.saturating_add(amount);
        }
    }

    /// The body of an OTLP metrics request, or nothing without records.
    pub fn to_otlp(&self) -> Option<Value> {
        if self.processes.is_empty() {
            return None;
        }
        let bounds: Vec<u64> = (0..BUCKETS - 1).map(|index| 1 << index).collect();
        let (mut frames, mut spans, mut own, mut counts) = (vec![], vec![], vec![], vec![]);
        for (pid, process) in &self.processes {
            // OTLP writes 64-bit integers as strings.
            let point = |name: Option<(&str, &str)>, fields: Value| {
                let mut attributes = vec![json!({"key": "process.pid", "value": {"intValue": pid.to_string()}})];
                if let Some((key, value)) = name {
                    attributes.push(json!({"key": key, "value": {"stringValue": value}}));
                }
                let mut point = json!({
                    "attributes": attributes,
                    "startTimeUnixNano": process.start_us.saturating_mul(1000).to_string(),
                    "timeUnixNano": process.end_us.saturating_mul(1000).to_string(),
                });
                if let (Value::Object(point), Value::Object(fields)) = (&mut point, fields) {
                    point.extend(fields);
                }
                point
            };
            let histogram = |h: &Histogram| json!({
                "count": h.count.to_string(), "sum": h.sum_us, "max": h.max_us, "explicitBounds": bounds,
                "bucketCounts": h.buckets.iter().map(u64::to_string).collect::<Vec<_>>(),
            });
            frames.push(point(None, histogram(&process.frames)));
            for (name, (h, own_us)) in &process.spans {
                spans.push(point(Some(("span.name", name)), histogram(h)));
                own.push(point(Some(("span.name", name)), json!({"asDouble": own_us})));
            }
            for (name, amount) in &process.counts {
                counts.push(point(Some(("counter.name", name)), json!({"asInt": amount.to_string()})));
            }
        }
        // Temporality 1 is delta: each window has only its own data.
        let histogram = |name: &str, points: Vec<Value>| json!({
            "name": name, "unit": "us", "histogram": {"aggregationTemporality": 1, "dataPoints": points},
        });
        let sum = |name: &str, unit: &str, points: Vec<Value>| json!({
            "name": name, "unit": unit, "sum": {"aggregationTemporality": 1, "isMonotonic": true, "dataPoints": points},
        });
        let mut metrics = vec![histogram("a5vk.frame.duration", frames)];
        if !spans.is_empty() {
            metrics.push(histogram("a5vk.span.duration", spans));
            metrics.push(sum("a5vk.span.self_time", "us", own));
        }
        if !counts.is_empty() {
            metrics.push(sum("a5vk.counter", "1", counts));
        }
        Some(json!({"resourceMetrics": [{
            "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "a5vk"}}]},
            "scopeMetrics": [{"scope": {"name": "a5vk-trace-export"}, "metrics": metrics}],
        }]}))
    }

    /// The body of an OTLP trace request for the slowest frame.
    pub fn to_otlp_trace(&self) -> Option<Value> {
        let frame = self.slowest.as_ref()?;
        let start_us = frame.end_us.saturating_sub(frame.duration_us);
        // Different for each frame of each process.
        let trace_id = format!("{:08x}{:08x}{:016x}", frame.pid as u32, frame.number as u32, frame.end_us.max(1));
        let id = |index: usize| format!("{:016x}", index + 1);
        let nanos = |micros: u64| micros.saturating_mul(1000).to_string();
        let int = |key: &str, value: u64| json!({"key": key, "value": {"intValue": value.to_string()}});
        let micros = |key: &str, nanos: u64| json!({"key": key, "value": {"doubleValue": nanos as f64 / 1e3}});
        let passes: Vec<Value> = frame.passes.iter().map(|[width, height, nanos]| {
            json!({"stringValue": format!("{width}x{height} {:.3} ms", *nanos as f64 / 1e6)})
        }).collect();
        let mut spans = vec![json!({
            "traceId": trace_id, "spanId": id(0), "name": "frame", "kind": 1,
            "startTimeUnixNano": nanos(start_us), "endTimeUnixNano": nanos(frame.end_us),
            "attributes": [int("process.pid", frame.pid), int("a5vk.frame", frame.number),
                {"key": "a5vk.gpu_passes", "value": {"arrayValue": {"values": passes}}}],
        })];
        for (index, node) in frame.tree.iter().enumerate() {
            let start = start_us.saturating_add_signed(node.start_us);
            spans.push(json!({
                "traceId": trace_id, "spanId": id(index + 1), "name": node.name, "kind": 1,
                "parentSpanId": id(node.parent.map_or(0, |parent| parent + 1)),
                "startTimeUnixNano": nanos(start),
                "endTimeUnixNano": nanos(start_us.saturating_add_signed(node.end_us).max(start)),
                "attributes": [int("a5vk.count", node.count), micros("a5vk.total_us", node.total),
                    micros("a5vk.max_us", node.max)],
            }));
        }
        Some(json!({"resourceSpans": [{
            "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "a5vk"}}]},
            "scopeSpans": [{"scope": {"name": "a5vk-trace-export"}, "spans": spans}],
        }]}))
    }
}

/// The record in the document, so a change of the format fails a test here.
#[cfg(test)]
pub const RECORD: &str = r#"{"v":1,"pid":7,"frame":2,"end_unix_us":1000000,"dur_us":16000,"spans":{"gpu:graphics":[4,6500,6500,4000,{"0":1,"1":2,"3":1}],"op:Draw":[2,3500,1500,3000,{"0":1,"2":1}],"vk:QueueSubmit":[1,9000,5500,9000,{"4":1}]},"counts":{"passes":2},"gpu_passes":[[2048,2048,1500],[720,1280,5000]]}"#;

/// The span tree in the document.
#[cfg(test)]
pub const TREE: &str = r#""tree":[[-1,"vk:QueueSubmit",1,10,1,9000,9000],[0,"op:Draw",2,9,2,6000,3000],[-1,"vk:QueuePresent",12,15,0,0,0],[2,"msm_wait:other",13,15,1,2000,2000],[-1,"vk:QueueSubmit",1,10,1,9000,9000],[4,"op:Draw",2,9,2,6000,3000],[-1,"vk:QueuePresent",12,15,0,0,0],[6,"msm_wait:other",13,15,1,2000,2000]]"#;

/// The record of a slow frame.
#[cfg(test)]
pub fn slow_record() -> String {
    format!("{},{TREE}}}", RECORD.strip_suffix('}').unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slowest_frame_becomes_a_trace() {
        let mut window = Window::default();
        window.add(RECORD.as_bytes());
        assert!(window.to_otlp_trace().is_none());
        window.add(slow_record().as_bytes());
        window.add(slow_record().replace("16000", "18000").replace("\"frame\":2", "\"frame\":3").as_bytes());
        window.add(slow_record().replace("16000", "17000").as_bytes());
        assert_eq!(window.rejected, 0);
        let body = window.to_otlp_trace().unwrap();
        let spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"].as_array().unwrap();
        assert_eq!(spans.len(), 9);
        assert_eq!((&spans[0]["name"], &spans[0]["startTimeUnixNano"], &spans[0]["endTimeUnixNano"]),
            (&json!("frame"), &json!("982000000"), &json!("1000000000")));
        assert_eq!(spans[0]["attributes"][1]["value"]["intValue"], "3");
        assert_eq!(spans[0]["attributes"][2]["value"]["arrayValue"]["values"][1]["stringValue"], "720x1280 0.005 ms");
        // The draws are in the submit, which is in the frame.
        assert_eq!((&spans[2]["name"], &spans[2]["parentSpanId"]), (&json!("op:Draw"), &spans[1]["spanId"]));
        assert_eq!(spans[1]["parentSpanId"], spans[0]["spanId"]);
        assert_eq!((&spans[2]["startTimeUnixNano"], &spans[2]["endTimeUnixNano"]), (&json!("982002000"), &json!("982009000")));
        assert_eq!(spans[2]["attributes"][0]["value"]["intValue"], "2");
        // The second thread has its own nodes.
        assert_eq!(spans[6]["parentSpanId"], spans[5]["spanId"]);
        for span in spans {
            assert_eq!((span["traceId"].as_str().unwrap().len(), span["spanId"].as_str().unwrap().len()), (32, 16));
        }
    }

    #[test]
    fn bad_trees_are_not_used() {
        let mut window = Window::default();
        for (from, to) in [("[0,\"op:Draw\"", "[1,\"op:Draw\""), ("[0,\"op:Draw\"", "[-2,\"op:Draw\""),
            (",1,2000,2000]", ",1,2000]"), ("\"tree\":[", "\"tree\":[7,")] {
            assert!(slow_record().contains(from));
            window.add(slow_record().replace(from, to).as_bytes());
        }
        assert_eq!(window.rejected, 4);
        // A span from the frame before starts before the frame. No overflow.
        window.add(slow_record().replace("\"op:Draw\",2,", "\"op:Draw\",-9223372036854775808,").as_bytes());
        assert_eq!(window.rejected, 4);
        let body = window.to_otlp_trace().unwrap();
        assert_eq!(body["resourceSpans"][0]["scopeSpans"][0]["spans"][2]["startTimeUnixNano"], "0");
    }

    #[test]
    fn the_test_record_is_the_documented_one() {
        assert!(include_str!("../../../docs/a5vk-debugging.md").contains(RECORD));
        assert!(include_str!("../../../docs/a5vk-debugging.md").contains(TREE));
    }

    #[test]
    fn two_frames_add_up() {
        let mut window = Window::default();
        window.add(RECORD.as_bytes());
        window.add(RECORD.replace("1000000", "1016000").as_bytes());
        let body = window.to_otlp().unwrap();
        let metrics = &body["resourceMetrics"][0]["scopeMetrics"][0]["metrics"];
        let frame = &metrics[0]["histogram"]["dataPoints"][0];
        assert_eq!((frame["count"].as_str(), frame["sum"].as_f64()), (Some("2"), Some(32000.0)));
        assert_eq!(frame["startTimeUnixNano"], "984000000");
        assert_eq!(frame["timeUnixNano"], "1016000000");
        let draw = &metrics[1]["histogram"]["dataPoints"][1];
        assert_eq!(draw["attributes"][1]["value"]["stringValue"], "op:Draw");
        assert_eq!((draw["count"].as_str(), draw["sum"].as_f64(), draw["max"].as_f64()), (Some("4"), Some(7.0), Some(3.0)));
        // OTLP needs one more count than bounds.
        assert_eq!(draw["bucketCounts"].as_array().unwrap().len(), draw["explicitBounds"].as_array().unwrap().len() + 1);
        assert_eq!(draw["bucketCounts"][2], "2");
        assert_eq!(metrics[2]["sum"]["dataPoints"][1]["asDouble"], 3.0);
        assert_eq!(metrics[3]["sum"]["dataPoints"][0]["asInt"], "4");
    }

    #[test]
    fn processes_stay_separate() {
        let mut window = Window::default();
        window.add(RECORD.as_bytes());
        window.add(RECORD.replace("\"pid\":7", "\"pid\":8").as_bytes());
        let body = window.to_otlp().unwrap();
        assert_eq!(body["resourceMetrics"][0]["scopeMetrics"][0]["metrics"][0]["histogram"]["dataPoints"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn bad_records_are_not_used() {
        let mut window = Window::default();
        for (from, to) in [("\"v\":1", "\"v\":2"), ("\"4\":1", "\"24\":1"), ("\"4\":1", "\"4\":2"), ("\"pid\":7", "\"pid\":-7"), ("]]}", "]]")] {
            assert!(RECORD.contains(from));
            window.add(RECORD.replace(from, to).as_bytes());
        }
        assert_eq!(window.rejected, 5);
        assert!(window.to_otlp().is_none());
    }

    #[test]
    fn the_number_of_series_has_a_limit() {
        let mut window = Window::default();
        for pid in 0..2000 {
            window.add(RECORD.replace("\"pid\":7", &format!("\"pid\":{pid}")).as_bytes());
        }
        // Each process has itself, three spans and one counter.
        assert_eq!(window.processes.len(), MAX_SERIES / 5);
        assert_eq!(window.rejected, 2000 - MAX_SERIES as u64 / 5);
    }
}
