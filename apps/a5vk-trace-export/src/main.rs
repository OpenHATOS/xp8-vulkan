//! Reads the frame records of the a5vk driver (`A5VK_TRACE`) and sends them as
//! OTLP metrics to a collector, and the slowest frame as an OTLP trace. `docs/a5vk-debugging.md` describes the record.

mod metrics;

use metrics::Window;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::UnixDatagram;
use std::path::Path;
use std::time::{Duration, Instant};

const USAGE: &str = "Usage: a5vk-trace-export socket PATH [HOST:PORT] [SECONDS]
       a5vk-trace-export file PATH [HOST:PORT]

socket  Make a datagram socket at PATH and send a summary every SECONDS (10).
        Start the application with A5VK_TRACE=unix:PATH.
file    Send one summary of a record file.
The default collector is 127.0.0.1:4318 (OTLP over HTTP, without TLS).";

const DEFAULT_COLLECTOR: &str = "127.0.0.1:4318";
const NETWORK_TIMEOUT: Duration = Duration::from_secs(3);

/// Send one request and return an error if the status is not 2xx.
fn post(collector: &str, path: &str, body: &str) -> io::Result<()> {
    let address = collector.to_socket_addrs()?.next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no address"))?;
    let mut stream = TcpStream::connect_timeout(&address, NETWORK_TIMEOUT)?;
    stream.set_read_timeout(Some(NETWORK_TIMEOUT))?;
    stream.set_write_timeout(Some(NETWORK_TIMEOUT))?;
    write!(stream, "POST {path} HTTP/1.1\r\nHost: {collector}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    let mut status = String::new();
    io::BufReader::new(stream.take(4096)).read_line(&mut status)?;
    match status.split_whitespace().nth(1) {
        Some(code) if code.len() == 3 && code.starts_with('2') => Ok(()),
        _ => Err(io::Error::other(format!("the collector answered {:?}", status.trim()))),
    }
}

/// Send the window and empty it. After a failure the data is lost, so a
/// collector that is down does not use more memory.
fn send(window: &mut Window, collector: &str) -> io::Result<()> {
    let window = std::mem::take(window);
    if window.rejected != 0 {
        eprintln!("a5vk-trace-export: {} records are not valid", window.rejected);
    }
    let requests = [("/v1/metrics", window.to_otlp()), ("/v1/traces", window.to_otlp_trace())];
    for (path, body) in requests {
        if let Some(body) = body {
            post(collector, path, &body.to_string())?;
        }
    }
    Ok(())
}

fn bind(path: &Path) -> io::Result<UnixDatagram> {
    // Replace a socket of an earlier run. Do not delete other files.
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_socket()) {
        std::fs::remove_file(path)?;
    }
    UnixDatagram::bind(path)
}

/// Receive records until `end`.
fn receive(socket: &UnixDatagram, window: &mut Window, end: Instant) -> io::Result<()> {
    let mut data = vec![0u8; 256 << 10];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        socket.set_read_timeout(Some(left.max(Duration::from_millis(1))))?;
        match socket.recv(&mut data) {
            Ok(size) => window.add(&data[..size]),
            Err(error) if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {}
            Err(error) => return Err(error),
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let text = |index: usize| args.get(index).map(String::as_str);
    let (Some(mode), Some(path)) = (text(0), text(1)) else {
        return Err(USAGE.into());
    };
    let collector = text(2).unwrap_or(DEFAULT_COLLECTOR);
    match (mode, args.len()) {
        ("file", 2..=3) => {
            let data = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
            let mut window = Window::default();
            data.split(|byte| *byte == b'\n').filter(|line| !line.is_empty()).for_each(|line| window.add(line));
            send(&mut window, collector).map_err(|error| format!("{collector}: {error}"))
        }
        ("socket", 2..=4) => {
            let seconds = text(3).map_or(Ok(10), str::parse::<u64>).ok()
                .filter(|seconds| (1..=3600).contains(seconds)).ok_or("SECONDS must be 1 to 3600")?;
            let socket = bind(Path::new(path)).map_err(|error| format!("{path}: {error}"))?;
            let mut window = Window::default();
            loop {
                let end = Instant::now() + Duration::from_secs(seconds);
                receive(&socket, &mut window, end).map_err(|error| format!("{path}: {error}"))?;
                if let Err(error) = send(&mut window, collector) {
                    eprintln!("a5vk-trace-export: {collector}: {error}");
                }
            }
        }
        _ => Err(USAGE.into()),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = run(&args) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// A collector for one request. Returns its address and the request.
    fn collector(answer: &'static str) -> (String, std::thread::JoinHandle<String>) {
        collector_for(1, answer)
    }

    /// A collector for `count` requests.
    fn collector_for(count: usize, answer: &'static str) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let thread = std::thread::spawn(move || (0..count).map(|_| {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = io::BufReader::new(stream.try_clone().unwrap());
            let (mut request, mut length) = (String::new(), 0);
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(value) = line.strip_prefix("Content-Length: ") {
                    length = value.trim().parse().unwrap();
                }
                request.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            stream.write_all(answer.as_bytes()).unwrap();
            request + &String::from_utf8(body).unwrap()
        }).collect());
        (address, thread)
    }

    #[test]
    fn records_from_a_socket_reach_the_collector() {
        let path = std::env::temp_dir().join(format!("a5vk-export-{}.sock", std::process::id()));
        let socket = bind(&path).unwrap();
        let driver = UnixDatagram::unbound().unwrap();
        driver.send_to(metrics::RECORD.as_bytes(), &path).unwrap();
        driver.send_to(b"not a record", &path).unwrap();
        let mut window = Window::default();
        receive(&socket, &mut window, Instant::now() + Duration::from_millis(50)).unwrap();
        assert_eq!(window.rejected, 1);
        let (address, thread) = collector("HTTP/1.1 200 OK\r\n\r\n{}");
        send(&mut window, &address).unwrap();
        let request = thread.join().unwrap();
        assert!(request.starts_with("POST /v1/metrics HTTP/1.1\r\n"));
        assert!(request.contains("a5vk.span.duration") && request.contains("vk:QueueSubmit"));
        // A second run replaces the socket.
        drop(socket);
        drop(bind(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_slow_frame_is_a_second_request() {
        let (address, thread) = collector_for(2, "HTTP/1.1 200 OK\r\n\r\n{}");
        let mut window = Window::default();
        window.add(metrics::slow_record().as_bytes());
        send(&mut window, &address).unwrap();
        let requests = thread.join().unwrap();
        let (metrics, trace) = requests.split_once("POST /v1/traces HTTP/1.1\r\n").unwrap();
        assert!(metrics.starts_with("POST /v1/metrics HTTP/1.1\r\n"));
        assert!(trace.contains("resourceSpans") && trace.contains("parentSpanId"));
    }

    #[test]
    fn an_error_answer_is_an_error_and_empties_the_window() {
        let (address, thread) = collector("HTTP/1.1 503 Service Unavailable\r\n\r\n");
        let mut window = Window::default();
        window.add(metrics::RECORD.as_bytes());
        assert!(send(&mut window, &address).unwrap_err().to_string().contains("503"));
        thread.join().unwrap();
        assert!(window.to_otlp().is_none());
    }

    #[test]
    fn bind_does_not_delete_a_file() {
        let path = std::env::temp_dir().join(format!("a5vk-export-{}.txt", std::process::id()));
        std::fs::write(&path, "keep").unwrap();
        assert!(bind(&path).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "keep");
        std::fs::remove_file(&path).unwrap();
    }
}
