use std::path::Path;
use std::time::{Duration, Instant};

use a5vk_compiler_worker::client::{compile_in_worker, WorkerError};
use a5vk_compiler_worker::protocol::{
    BindingMap, CompileRequest, ProtocolError, EXPECTED_ABI_VERSION, MAX_SPIRV_BYTES, STAGE_COMPUTE,
};

fn worker_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_a5vk-compiler-worker"))
}

fn sample_request() -> CompileRequest {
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
        // Encoded as 4-word tuples: [constant_id, byte_size, low_word, high_word].
        spec_constants: vec![0, 4, 42, 0, 1, 8, 7, 0],
        robust_buffer_access: true,
    }
}

#[test]
fn valid_compile_round_trip_preserves_abi_v6_fields() {
    let blob = compile_in_worker(
        worker_bin(),
        &["--test-mode", "ok"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .expect("valid worker compile should succeed");
    assert_eq!(blob.abi_version, EXPECTED_ABI_VERSION);
    assert_eq!(blob.workgroup_size, [4, 2, 1]);
    assert_eq!(blob.code.len(), 4);
    assert_eq!(blob.const_values, vec![0x3f80_0000, 0, 0, 0]);
    assert_eq!(blob.consts_ubo_idx, -1);
    assert_eq!(blob.pvtmem_size, 512);
    assert_eq!(blob.shared_size, 256);
    assert_eq!(blob.ubo_ranges.len(), 1);
    assert_eq!(blob.inputs.len(), 1);
    assert_eq!(blob.outputs.len(), 1);
}

#[test]
fn clean_compile_error_propagates_code_and_message() {
    let err = compile_in_worker(
        worker_bin(),
        &["--test-mode", "compile-err"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .unwrap_err();
    assert_eq!(
        err,
        WorkerError::CompileFailed {
            code: -11,
            message: "unlowered resource intrinsic".into(),
        }
    );
}

#[test]
fn missing_shim_returns_structured_compile_error() {
    let err = compile_in_worker(
        worker_bin(),
        &["--shim", "/nonexistent/liba5vk_compiler.so"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .unwrap_err();
    match err {
        WorkerError::CompileFailed { code, message } => {
            assert_eq!(code, -100);
            assert!(
                message.contains("dlopen"),
                "expected dlopen diagnostic, got: {message}"
            );
        }
        other => panic!("expected CompileFailed(-100), got {other:?}"),
    }
}

#[test]
fn worker_abort_crash_is_contained_as_error() {
    let err = compile_in_worker(
        worker_bin(),
        &["--test-mode", "crash"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .unwrap_err();
    assert!(matches!(err, WorkerError::Crashed { .. }), "got {err:?}");
}

#[test]
fn worker_hang_is_killed_on_timeout() {
    let start = Instant::now();
    let err = compile_in_worker(
        worker_bin(),
        &["--test-mode", "hang"],
        &sample_request(),
        Duration::from_millis(120),
    )
    .unwrap_err();
    assert_eq!(err, WorkerError::Timeout);
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "timeout took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn worker_garbage_response_is_rejected() {
    let err = compile_in_worker(
        worker_bin(),
        &["--test-mode", "garbage"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            WorkerError::InvalidResponse(ProtocolError::InvalidFormat(_))
        ),
        "got {err:?}"
    );
}

#[test]
fn worker_truncated_constant_blob_is_rejected() {
    let err = compile_in_worker(
        worker_bin(),
        &["--test-mode", "truncated-const"],
        &sample_request(),
        Duration::from_secs(2),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            WorkerError::InvalidResponse(ProtocolError::InvalidMetadata(_))
        ),
        "got {err:?}"
    );
}

#[test]
fn malformed_spec_constants_rejected_before_spawn() {
    for bad in [
        vec![0, 4, 1],          // not a multiple of 4 words
        vec![0, 3, 1, 0],       // unsupported byte_size (expected 1/2/4/8)
        vec![0, 4, 1, 1],       // non-zero high_word for 4-byte constant
    ] {
        let mut req = sample_request();
        req.spec_constants = bad;
        let err = compile_in_worker(
            Path::new("/nonexistent/worker"),
            &["--test-mode", "ok"],
            &req,
            Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                WorkerError::InvalidRequest(ProtocolError::InvalidMetadata(_))
            ),
            "expected InvalidMetadata for malformed spec_constants, got {err:?}"
        );
    }
}

#[test]
fn oversized_request_rejected_before_spawn() {
    let mut req = sample_request();
    req.spirv = vec![0u8; MAX_SPIRV_BYTES + 4];
    let err = compile_in_worker(
        Path::new("/nonexistent/worker"),
        &["--test-mode", "ok"],
        &req,
        Duration::from_secs(1),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        WorkerError::InvalidRequest(ProtocolError::TooLarge(_))
    ));
}

#[cfg(unix)]
#[test]
fn dlopen_c_abi_v6_shim_round_trip_and_crash_containment() {
    use std::process::Command;

    let shim_include = Path::new(env!("CARGO_MANIFEST_DIR")).join("../compiler-shim");
    let unique = format!(
        "a5vk-worker-mock-shim-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let c_path = std::env::temp_dir().join(format!("{unique}.c"));
    let so_path = std::env::temp_dir().join(format!("{unique}.so"));

    let c_src = r#"
#include <stdlib.h>
#include <string.h>
#include "a5vk_compiler.h"

int a5vk_compile_spirv(const struct a5vk_compile_request *req,
                       struct a5vk_compiled_shader *out) {
    if (!req || !out || req->abi_version != A5VK_COMPILER_ABI_VERSION) {
        return -22;
    }
    if (req->spec_constant_count >= 4 && req->spec_constants[2] == 999u) {
        abort();
    }
    memset(out, 0, sizeof(*out));
    out->abi_version = A5VK_COMPILER_ABI_VERSION;
    out->code_dwords = 4;
    out->code = (uint32_t *)malloc(4 * sizeof(uint32_t));
    if (!out->code) return -12;
    out->code[0] = 0x11223344u;
    out->code[1] = req->binding_count;
    out->code[2] = req->spec_constant_count;
    out->code[3] = (uint32_t)req->spirv_size;
    out->workgroup_size[0] = 8;
    out->workgroup_size[1] = 4;
    out->workgroup_size[2] = 1;
    out->const_count = 2;
    out->const_values = (uint32_t *)malloc(2 * sizeof(uint32_t));
    if (!out->const_values) { free(out->code); out->code = NULL; return -12; }
    out->const_values[0] = 0xdeadbeefu;
    out->const_values[1] = 0xcafebabeu;
    out->pvtmem_size = 1024;
    out->shared_size = 512;
    out->info_size = 16;
    out->info_sizedwords = 4;
    out->consts_ubo_idx = -1;
    out->num_ubo_ranges = 1;
    out->ubo_ranges[0].block = 2;
    out->ubo_ranges[0].offset_bytes = 32;
    out->ubo_ranges[0].start_bytes = 0;
    out->ubo_ranges[0].size_bytes = 64;
    out->inputs_count = 1;
    out->inputs[0].slot = 3;
    out->inputs[0].regid = 7;
    out->inputs[0].compmask = 0xf;
    out->outputs_count = 1;
    out->outputs[0].slot = 1;
    out->outputs[0].regid = 2;
    out->ubo_extents[16] = req->robust_buffer_access ? 4096 : 0;
    out->texture_slots_used = 5;
    out->sampler_slots_used = 2;
    out->ssbo_slots_used = 9;
    return 0;
}

void a5vk_free_compiled_shader(struct a5vk_compiled_shader *shader) {
    if (!shader) return;
    free(shader->code);
    free(shader->const_values);
    shader->code = NULL;
    shader->const_values = NULL;
}

const char *a5vk_compiler_version(void) { return "mock-abi-v6"; }
"#;
    std::fs::write(&c_path, c_src).expect("write mock shim C source");
    let status = Command::new("cc")
        .arg("-shared")
        .arg("-fPIC")
        .arg("-I")
        .arg(&shim_include)
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .status()
        .expect("invoke host cc for mock ABI v7 shim");
    assert!(status.success(), "cc failed to build mock shim");

    let so_str = so_path.to_str().unwrap();
    let blob = compile_in_worker(
        worker_bin(),
        &["--shim", so_str],
        &sample_request(),
        Duration::from_secs(2),
    )
    .expect("dlopen C ABI v7 shim compile should succeed");
    assert_eq!(blob.abi_version, EXPECTED_ABI_VERSION);
    assert_eq!(blob.code, vec![0x1122_3344, 1, 8, 8]);
    assert_eq!(blob.workgroup_size, [8, 4, 1]);
    assert_eq!(blob.ubo_extents[15..], [0, 4096]);
    assert_eq!((blob.texture_slots_used, blob.sampler_slots_used, blob.ssbo_slots_used), (5, 2, 9));
    assert_eq!(blob.const_values, vec![0xdead_beef, 0xcafe_babe]);
    assert_eq!(blob.pvtmem_size, 1024);
    assert_eq!(blob.shared_size, 512);
    assert_eq!(blob.consts_ubo_idx, -1);
    assert_eq!(blob.ubo_ranges.len(), 1);
    assert_eq!(blob.ubo_ranges[0].block, 2);
    assert_eq!(blob.ubo_ranges[0].offset_bytes, 32);
    assert_eq!(blob.inputs.len(), 1);
    assert_eq!(blob.inputs[0].slot, 3);
    assert_eq!(blob.outputs.len(), 1);
    assert_eq!(blob.outputs[0].slot, 1);

    let mut crash_req = sample_request();
    crash_req.spec_constants = vec![0, 4, 999, 0];
    let err = compile_in_worker(
        worker_bin(),
        &["--shim", so_str],
        &crash_req,
        Duration::from_secs(2),
    )
    .unwrap_err();
    assert!(
        matches!(err, WorkerError::Crashed { .. }),
        "expected Crashed from aborting C shim, got {err:?}"
    );

    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&so_path);
}
