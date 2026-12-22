//! Opt-in isolated compiler-worker adapter (`A5VK_COMPILER_WORKER`, #71).
//!
//! Mounts the single-source-of-truth `protocol.rs` and `client.rs` modules from
//! `graphics/a5vk/compiler-worker/src/` so there is no duplicated framing,
//! decoding, or process-management code and no `Cargo.lock` dependency churn.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[allow(dead_code)]
#[path = "../../../graphics/a5vk/compiler-worker/src/protocol.rs"]
mod protocol;

#[allow(dead_code)]
#[path = "../../../graphics/a5vk/compiler-worker/src/client.rs"]
mod client;

use super::{
    CompiledShader, RawBindingMap, ShaderInput, ShaderOutput, Stage, UboRange, ABI_VERSION,
};
use client::{compile_in_worker, WorkerError};
use protocol::{BindingMap, CompileRequest, CompiledShaderBlob};
pub use protocol::StorageImageState;

const DEFAULT_TIMEOUT_MS: u64 = 10_000;
const MIN_TIMEOUT_MS: u64 = 100;
const MAX_TIMEOUT_MS: u64 = 300_000;

pub(super) fn worker_binary_path() -> Option<PathBuf> {
    let val = std::env::var_os("A5VK_COMPILER_WORKER")?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

pub(super) fn worker_timeout() -> Duration {
    parse_timeout_ms(std::env::var("A5VK_COMPILER_TIMEOUT_MS").ok().as_deref())
}

fn parse_timeout_ms(raw: Option<&str>) -> Duration {
    let ms = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|v| v.clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS))
        .unwrap_or(DEFAULT_TIMEOUT_MS);
    Duration::from_millis(ms)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_via_worker(
    worker_path: &Path,
    shim_path: &Path,
    spirv: &[u8],
    stage: Stage,
    bindings: &[RawBindingMap],
    entry_point: &str,
    spec_constants: &[u32],
    timeout: Duration,
) -> Result<CompiledShader, String> {
    compile_via_worker_with_args(
        worker_path,
        &[OsStr::new("--shim"), shim_path.as_os_str()],
        spirv,
        stage,
        bindings,
        entry_point,
        spec_constants,
        timeout,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_via_worker_with_args(
    worker_path: &Path,
    args: &[&OsStr],
    spirv: &[u8],
    stage: Stage,
    bindings: &[RawBindingMap],
    entry_point: &str,
    spec_constants: &[u32],
    timeout: Duration,
) -> Result<CompiledShader, String> {
    let request = CompileRequest {
        abi_version: ABI_VERSION,
        stage: stage as u32,
        entry_point: entry_point.to_string(),
        spirv: spirv.to_vec(),
        bindings: bindings
            .iter()
            .map(|b| BindingMap {
                set: b.set,
                binding: b.binding,
                flat_slot: b.flat_slot,
                kind: b.kind,
                sampler_slot: b.sampler_slot,
            })
            .collect(),
        spec_constants: spec_constants.to_vec(),
    };

    let blob = compile_in_worker(worker_path, args, &request, timeout).map_err(format_worker_err)?;
    Ok(blob_into_compiled_shader(blob))
}

fn format_worker_err(err: WorkerError) -> String {
    match err {
        WorkerError::InvalidRequest(p) => format!("invalid compiler worker request: {p:?}"),
        WorkerError::SpawnFailed(msg) => format!("failed to spawn compiler worker: {msg}"),
        WorkerError::Timeout => "compiler worker timed out".to_string(),
        WorkerError::Crashed { status } => {
            format!("compiler worker crashed or exited abnormally ({status:?})")
        }
        WorkerError::CompileFailed { code, message } => {
            format!("a5vk compiler worker failed ({code}): {message}")
        }
        WorkerError::InvalidResponse(p) => format!("invalid compiler worker response: {p:?}"),
    }
}

fn blob_into_compiled_shader(blob: CompiledShaderBlob) -> CompiledShader {
    CompiledShader {
        code: blob.code,
        workgroup_size: blob.workgroup_size,
        workgroup_size_variable: blob.workgroup_size_variable,
        const_base_vec4: blob.const_base_vec4,
        const_values: blob.const_values,
        constlen: blob.constlen,
        instrlen: blob.instrlen,
        max_reg: blob.max_reg,
        max_half_reg: blob.max_half_reg,
        double_threadsize: blob.double_threadsize,
        branchstack: blob.branchstack,
        local_invocation_regid: blob.local_invocation_regid,
        workgroup_regid: blob.workgroup_regid,
        num_ssbos: blob.num_ssbos,
        num_samplers: blob.num_samplers,
        num_textures: blob.num_textures,
        has_ssbo: blob.has_ssbo,
        bindless_ibo: blob.bindless_ibo,
        pvtmem_size: blob.pvtmem_size,
        shared_size: blob.shared_size,
        info_size: blob.info_size,
        info_constant_data_offset: blob.info_constant_data_offset,
        info_sizedwords: blob.info_sizedwords,
        num_driver_params: blob.num_driver_params,
        driver_params_offset_vec4: blob.driver_params_offset_vec4,
        driver_params_size_vec4: blob.driver_params_size_vec4,
        subgroup_size: blob.subgroup_size,
        num_ubos: blob.num_ubos,
        ubo_ptrs_offset_vec4: blob.ubo_ptrs_offset_vec4,
        ubo_ptrs_size_vec4: blob.ubo_ptrs_size_vec4,
        consts_ubo_idx: blob.consts_ubo_idx,
        ubo_ranges: blob
            .ubo_ranges
            .into_iter()
            .map(|r| UboRange {
                block: r.block,
                offset_bytes: r.offset_bytes,
                start_bytes: r.start_bytes,
                size_bytes: r.size_bytes,
            })
            .collect(),
        pos_regid: blob.pos_regid,
        psize_regid: blob.psize_regid,
        color0_regid: blob.color0_regid,
        vertex_id_regid: blob.vertex_id_regid,
        color0_mrt: blob.color0_mrt,
        writes_pos: blob.writes_pos,
        writes_psize: blob.writes_psize,
        frag_face: blob.frag_face,
        fragcoord_compmask: blob.fragcoord_compmask,
        need_pixlod: blob.need_pixlod,
        no_earlyz: blob.no_earlyz,
        has_kill: blob.has_kill,
        total_in: blob.total_in,
        inputs: blob
            .inputs
            .into_iter()
            .map(|i| ShaderInput {
                slot: i.slot,
                regid: i.regid,
                compmask: i.compmask,
                inloc: i.inloc,
                flags: i.flags,
            })
            .collect(),
        outputs: blob
            .outputs
            .into_iter()
            .map(|o| ShaderOutput {
                slot: o.slot,
                regid: o.regid,
                flags: o.flags,
            })
            .collect(),
        images: blob.images,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_parsing_defaults_and_clamps() {
        assert_eq!(parse_timeout_ms(None), Duration::from_millis(DEFAULT_TIMEOUT_MS));
        assert_eq!(
            parse_timeout_ms(Some("bogus")),
            Duration::from_millis(DEFAULT_TIMEOUT_MS)
        );
        assert_eq!(
            parse_timeout_ms(Some("5")),
            Duration::from_millis(MIN_TIMEOUT_MS)
        );
        assert_eq!(parse_timeout_ms(Some("2500")), Duration::from_millis(2500));
        assert_eq!(
            parse_timeout_ms(Some("9999999")),
            Duration::from_millis(MAX_TIMEOUT_MS)
        );
    }

    #[test]
    fn request_validation_rejects_malformed_spec_constants() {
        let spirv = [0x03, 0x02, 0x23, 0x07];
        for bad in [&[0, 4, 1][..], &[0, 3, 1, 0][..], &[0, 4, 1, 1][..]] {
            let err = compile_via_worker_with_args(
                Path::new("/nonexistent/worker"),
                &[],
                &spirv,
                Stage::Compute,
                &[],
                "main",
                bad,
                Duration::from_secs(1),
            )
            .unwrap_err();
            assert!(err.contains("invalid compiler worker request"), "got: {err}");
        }
    }

    #[test]
    fn compile_via_real_worker_binary_round_trip_and_containment() {
        let worker = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../graphics/a5vk/compiler-worker/target/debug/a5vk-compiler-worker");
        if !worker.is_file() {
            return;
        }
        let spirv = [0x03, 0x02, 0x23, 0x07, 0, 0, 1, 0];
        let bindings = [RawBindingMap {
            set: 0,
            binding: 0,
            flat_slot: 0,
            kind: 1,
            sampler_slot: 0,
        }];
        let shader = compile_via_worker_with_args(
            &worker,
            &[OsStr::new("--test-mode"), OsStr::new("ok")],
            &spirv,
            Stage::Compute,
            &bindings,
            "main",
            &[0, 4, 42, 0],
            Duration::from_secs(2),
        )
        .expect("worker --test-mode ok should decode into CompiledShader");
        assert_eq!(shader.workgroup_size, [4, 2, 1]);
        assert_eq!(shader.code.len(), 4);
        assert_eq!(shader.const_values, vec![0x3f80_0000, 0, 0, 0]);
        assert_eq!(shader.consts_ubo_idx, -1);
        assert_eq!(shader.pvtmem_size, 512);
        assert_eq!(shader.shared_size, 256);

        let crash_err = compile_via_worker_with_args(
            &worker,
            &[OsStr::new("--test-mode"), OsStr::new("crash")],
            &spirv,
            Stage::Compute,
            &bindings,
            "main",
            &[],
            Duration::from_secs(2),
        )
        .unwrap_err();
        assert!(crash_err.contains("crashed"), "got: {crash_err}");

        let hang_err = compile_via_worker_with_args(
            &worker,
            &[OsStr::new("--test-mode"), OsStr::new("hang")],
            &spirv,
            Stage::Compute,
            &bindings,
            "main",
            &[],
            Duration::from_millis(120),
        )
        .unwrap_err();
        assert!(hang_err.contains("timed out"), "got: {hang_err}");
    }
}
