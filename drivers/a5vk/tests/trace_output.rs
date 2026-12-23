//! The switches are read once per process, so this file has only one test.

use a5vk::trace;

#[test]
fn records_have_the_spans_of_all_threads() {
    let path = std::env::temp_dir().join(format!("a5vk-trace-output-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    std::env::set_var("A5VK_TRACE", &path);
    assert!(trace::enabled());

    let open = trace::span("vk:QueuePresent");
    std::thread::spawn(|| {
        let _outer = trace::span("vk:QueueSubmit");
        let _inner = trace::span("op:Draw");
        trace::count("passes", 3);
    }).join().unwrap();
    trace::end_frame();
    drop(open);
    trace::end_frame();

    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert!(lines[0].starts_with(&format!("{{\"v\":1,\"pid\":{},\"frame\":1,", std::process::id())), "{text}");
    assert!(lines[0].contains("\"op:Draw\":[1,") && lines[0].contains("\"vk:QueueSubmit\":[1,"), "{text}");
    assert!(lines[0].ends_with("\"counts\":{\"passes\":3},\"gpu_passes\":[]}"), "{text}");
    assert!(!lines[0].contains("vk:QueuePresent"), "{text}");
    assert!(lines[1].contains("\"frame\":2,") && lines[1].contains("\"vk:QueuePresent\":[1,"), "{text}");
    assert!(!lines[1].contains("op:Draw"), "{text}");
}
