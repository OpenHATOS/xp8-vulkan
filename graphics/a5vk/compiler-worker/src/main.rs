//! Isolated compiler worker binary (#71).
//!
//! Reads a single framed `CompileRequest` from stdin and writes one framed
//! `CompileResponse` to stdout.
//!
//! Modes:
//! - `--shim <path>` (or `A5VK_COMPILER_SHIM=<path>`): loads `liba5vk_compiler.so`
//!   (ABI v6) via `dlopen` and compiles SPIR-V in this isolated process.
//! - `--test-mode ok|crash|hang|garbage|truncated-const|compile-err`: deterministic
//!   containment test modes without requiring Mesa libraries on the host.

use std::io::{self, Write};
use std::path::Path;
use std::process;
use std::thread;
use std::time::Duration;

use a5vk_compiler_worker::protocol::{
    read_frame, write_frame, CompileRequest, CompileResponse, CompiledShaderBlob, ShaderInput,
    ShaderOutput, UboRange, EXPECTED_ABI_VERSION, MAX_REQUEST_BYTES,
};
use a5vk_compiler_worker::shim::CompilerShim;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut test_mode: Option<String> = None;
    let mut shim_path: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--test-mode" => test_mode = args.next(),
            "--shim" => shim_path = args.next(),
            _ => {}
        }
    }
    if test_mode.is_none() && shim_path.is_none() {
        if let Ok(env_shim) = std::env::var("A5VK_COMPILER_SHIM") {
            if !env_shim.is_empty() {
                shim_path = Some(env_shim);
            }
        }
    }

    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();

    let raw = match read_frame(&mut stdin, MAX_REQUEST_BYTES) {
        Ok(bytes) => bytes,
        Err(_) => process::exit(2),
    };
    let req = match CompileRequest::decode(&raw) {
        Ok(r) => r,
        Err(_) => process::exit(3),
    };

    if let Some(path) = shim_path {
        let resp = match CompilerShim::load(Path::new(&path)) {
            Ok(shim) => shim.compile(&req),
            Err(message) => CompileResponse::Err {
                code: -100,
                message,
            },
        };
        if let Ok(payload) = resp.encode() {
            let _ = write_frame(&mut stdout, &payload);
        }
        return;
    }

    let mode = test_mode.as_deref().unwrap_or("ok");
    match mode {
        "ok" => {
            let blob = CompiledShaderBlob {
                abi_version: EXPECTED_ABI_VERSION,
                stage: req.stage,
                code: vec![0xdead_beef, 0x0000_0001, 0x0000_0002, 0x0000_0003],
                workgroup_size: [4, 2, 1],
                const_base_vec4: 2,
                const_values: vec![0x3f80_0000, 0, 0, 0],
                constlen: 4,
                instrlen: 1,
                max_reg: 3,
                pvtmem_size: 512,
                shared_size: 256,
                info_size: 16,
                info_sizedwords: 4,
                subgroup_size: 32,
                num_ubos: 1,
                consts_ubo_idx: -1,
                ubo_ranges: vec![UboRange {
                    block: 0,
                    offset_bytes: 0,
                    start_bytes: 0,
                    size_bytes: 16,
                }],
                inputs: vec![ShaderInput {
                    slot: 0,
                    regid: 4,
                    compmask: 0xf,
                    inloc: 8,
                    flags: 1,
                }],
                outputs: vec![ShaderOutput {
                    slot: 0,
                    regid: 0,
                    flags: 0,
                }],
                ..CompiledShaderBlob::default()
            };
            let payload = CompileResponse::Ok(Box::new(blob)).encode().unwrap();
            let _ = write_frame(&mut stdout, &payload);
        }
        "compile-err" => {
            let payload = CompileResponse::Err {
                code: -11,
                message: "unlowered resource intrinsic".into(),
            }
            .encode()
            .unwrap();
            let _ = write_frame(&mut stdout, &payload);
        }
        "crash" => {
            // Simulate a fatal Mesa ir3 abort/segfault inside the worker.
            process::abort();
        }
        "hang" => loop {
            thread::sleep(Duration::from_secs(60));
        },
        "garbage" => {
            let _ = stdout.write_all(b"NOT_A_VALID_FRAME");
            let _ = stdout.flush();
        }
        "truncated-const" => {
            // Emulates an older shim whose info_size exceeds code_dwords * 4.
            let blob = CompiledShaderBlob {
                abi_version: EXPECTED_ABI_VERSION,
                stage: req.stage,
                workgroup_size: [1, 1, 1],
                info_size: 768,
                info_constant_data_offset: 640,
                code: vec![0; 160],
                ..CompiledShaderBlob::default()
            };
            let payload = CompileResponse::Ok(Box::new(blob)).encode().unwrap();
            let _ = write_frame(&mut stdout, &payload);
        }
        _ => process::exit(4),
    }
}
