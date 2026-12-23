//! This test has its own process, because other tests also load the compiler.

#[test]
fn the_compiler_is_loaded_before_the_first_pipeline() {
    let Some(path) = std::env::var_os("A5VK_COMPILER_LIB") else { return };
    let path = std::fs::canonicalize(path).unwrap();
    let is_loaded = || std::fs::read_to_string("/proc/self/maps").unwrap().contains(path.to_str().unwrap());
    assert!(!is_loaded());
    a5vk::compiler::preload();
    assert!(is_loaded());
}
