//! Zero-dependency runtime loader for `liba5vk_compiler.so` (ABI v7).
//!
//! Runs strictly inside the isolated worker process so any fatal Mesa NIR/ir3
//! assertion or fault is contained to this process.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;

use crate::protocol::{
    CompileRequest, CompileResponse, CompiledShaderBlob, ShaderInput, ShaderOutput, StorageImageState, UboRange,
    EXPECTED_ABI_VERSION, MAX_CODE_DWORDS, MAX_CONST_VALUES, MAX_SHADER_INPUTS,
    MAX_UBO_EXTENTS,
    MAX_SHADER_OUTPUTS, MAX_UBO_RANGES,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct RawBindingMap {
    set: u32,
    binding: u32,
    flat_slot: u32,
    kind: u32,
    sampler_slot: u32,
}

#[repr(C)]
struct RawCompileRequest {
    abi_version: u32,
    spirv: *const u8,
    spirv_size: usize,
    stage: u32,
    bindings: *const RawBindingMap,
    binding_count: u32,
    spec_constants: *const u32,
    spec_constant_count: u32,
    entry_point: *const c_char,
    robust_buffer_access: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawUboRange {
    block: u32,
    offset_bytes: u32,
    start_bytes: u32,
    size_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawShaderInput {
    slot: u32,
    regid: u32,
    compmask: u32,
    inloc: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawShaderOutput {
    slot: u32,
    regid: u32,
    flags: u32,
}

#[repr(C)]
struct RawCompiledShader {
    abi_version: u32,
    code: *mut u32,
    code_dwords: u32,
    workgroup_size: [u32; 3],
    workgroup_size_variable: u32,
    const_base_vec4: u32,
    const_count: u32,
    const_values: *mut u32,
    constlen: u32,
    instrlen: u32,
    max_reg: u32,
    max_half_reg: u32,
    double_threadsize: u32,
    branchstack: u32,
    local_invocation_regid: u32,
    workgroup_regid: u32,
    num_ssbos: u32,
    num_samplers: u32,
    num_textures: u32,
    has_ssbo: u32,
    bindless_ibo: u32,
    pvtmem_size: u32,
    shared_size: u32,
    info_size: u32,
    info_constant_data_offset: u32,
    info_sizedwords: u32,
    num_driver_params: u32,
    driver_params_offset_vec4: u32,
    driver_params_size_vec4: u32,
    subgroup_size: u32,
    num_ubos: u32,
    ubo_ptrs_offset_vec4: u32,
    ubo_ptrs_size_vec4: u32,
    consts_ubo_idx: i32,
    num_ubo_ranges: u32,
    ubo_ranges: [RawUboRange; MAX_UBO_RANGES],
    pos_regid: u32,
    psize_regid: u32,
    color0_regid: u32,
    vertex_id_regid: u32,
    color0_mrt: u32,
    writes_pos: u32,
    writes_psize: u32,
    frag_face: u32,
    fragcoord_compmask: u32,
    need_pixlod: u32,
    no_earlyz: u32,
    has_kill: u32,
    total_in: u32,
    inputs_count: u32,
    inputs: [RawShaderInput; MAX_SHADER_INPUTS],
    outputs_count: u32,
    outputs: [RawShaderOutput; MAX_SHADER_OUTPUTS],
    images: StorageImageState,
    ubo_extents: [u32; MAX_UBO_EXTENTS],
    texture_slots_used: u32,
    sampler_slots_used: u32,
    ssbo_slots_used: u32,
}

impl Default for RawCompiledShader {
    fn default() -> Self {
        // SAFETY: All fields are integers, fixed arrays of integers, or raw pointers;
        // zero-initialization matches the C shim's empty state.
        unsafe { std::mem::zeroed() }
    }
}

type CompileFn = unsafe extern "C" fn(*const RawCompileRequest, *mut RawCompiledShader) -> c_int;
type FreeFn = unsafe extern "C" fn(*mut RawCompiledShader);

#[cfg(unix)]
const RTLD_NOW: c_int = 2;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

pub struct CompilerShim {
    handle: *mut c_void,
    compile_fn: CompileFn,
    free_fn: FreeFn,
}

impl Drop for CompilerShim {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is closed once here.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }
}

#[cfg(unix)]
fn last_dlerror() -> String {
    // SAFETY: `dlerror` returns either NULL or a NUL-terminated C string.
    let err = unsafe { dlerror() };
    if err.is_null() {
        "unknown dlopen/dlsym error".into()
    } else {
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

impl CompilerShim {
    #[cfg(unix)]
    pub fn load(path: &Path) -> Result<Self, String> {
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "shim path contains interior NUL".to_string())?;
        // SAFETY: `c_path` is a valid NUL-terminated path string.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("dlopen({}) failed: {}", path.display(), last_dlerror()));
        }
        let compile_sym = CString::new("a5vk_compile_spirv").unwrap();
        let free_sym = CString::new("a5vk_free_compiled_shader").unwrap();
        // SAFETY: `handle` is non-null and valid; symbol names are NUL-terminated.
        let compile_ptr = unsafe { dlsym(handle, compile_sym.as_ptr()) };
        if compile_ptr.is_null() {
            let err = last_dlerror();
            unsafe {
                let _ = dlclose(handle);
            }
            return Err(format!("missing a5vk_compile_spirv: {err}"));
        }
        let free_ptr = unsafe { dlsym(handle, free_sym.as_ptr()) };
        if free_ptr.is_null() {
            let err = last_dlerror();
            unsafe {
                let _ = dlclose(handle);
            }
            return Err(format!("missing a5vk_free_compiled_shader: {err}"));
        }
        // SAFETY: Symbols match `a5vk_compiler.h` ABI v7 signatures.
        let compile_fn: CompileFn = unsafe { std::mem::transmute(compile_ptr) };
        let free_fn: FreeFn = unsafe { std::mem::transmute(free_ptr) };
        Ok(Self {
            handle,
            compile_fn,
            free_fn,
        })
    }

    #[cfg(not(unix))]
    pub fn load(_path: &Path) -> Result<Self, String> {
        Err("dynamic compiler shim loading is only supported on Unix".into())
    }

    pub fn compile(&self, req: &CompileRequest) -> CompileResponse {
        let entry_c = match CString::new(req.entry_point.as_str()) {
            Ok(s) => s,
            Err(_) => {
                return CompileResponse::Err {
                    code: -22,
                    message: "entry_point contains interior NUL".into(),
                }
            }
        };
        let raw_bindings: Vec<RawBindingMap> = req
            .bindings
            .iter()
            .map(|b| RawBindingMap {
                set: b.set,
                binding: b.binding,
                flat_slot: b.flat_slot,
                kind: b.kind,
                sampler_slot: b.sampler_slot,
            })
            .collect();
        let raw_req = RawCompileRequest {
            abi_version: req.abi_version,
            spirv: req.spirv.as_ptr(),
            spirv_size: req.spirv.len(),
            stage: req.stage,
            bindings: if raw_bindings.is_empty() {
                ptr::null()
            } else {
                raw_bindings.as_ptr()
            },
            binding_count: raw_bindings.len() as u32,
            spec_constants: if req.spec_constants.is_empty() {
                ptr::null()
            } else {
                req.spec_constants.as_ptr()
            },
            spec_constant_count: req.spec_constants.len() as u32,
            entry_point: entry_c.as_ptr(),
            robust_buffer_access: u32::from(req.robust_buffer_access),
        };

        struct RawGuard {
            raw: RawCompiledShader,
            free_fn: FreeFn,
            should_free: bool,
        }
        impl Drop for RawGuard {
            fn drop(&mut self) {
                if self.should_free {
                    // SAFETY: `self.raw` was populated by `a5vk_compile_spirv`.
                    unsafe { (self.free_fn)(&mut self.raw) };
                }
            }
        }

        let mut guard = RawGuard {
            raw: RawCompiledShader::default(),
            free_fn: self.free_fn,
            should_free: false,
        };

        // SAFETY: All pointers in `raw_req` remain valid for the duration of the call,
        // and `guard.raw` is a valid writable `RawCompiledShader`.
        let rc = unsafe { (self.compile_fn)(&raw_req, &mut guard.raw) };
        if rc != 0 {
            return CompileResponse::Err {
                code: rc,
                message: format!("a5vk_compile_spirv returned {rc}"),
            };
        }
        guard.should_free = true;

        let raw = &guard.raw;
        if raw.abi_version != EXPECTED_ABI_VERSION {
            return CompileResponse::Err {
                code: -1,
                message: format!("shim returned ABI version {}", raw.abi_version),
            };
        }
        let code_len = raw.code_dwords as usize;
        if code_len == 0 || code_len > MAX_CODE_DWORDS || raw.code.is_null() {
            return CompileResponse::Err {
                code: -2,
                message: "shim returned invalid code buffer".into(),
            };
        }
        let const_len = raw.const_count as usize;
        if const_len > MAX_CONST_VALUES || (const_len > 0 && raw.const_values.is_null()) {
            return CompileResponse::Err {
                code: -3,
                message: "shim returned invalid const_values buffer".into(),
            };
        }
        let ubo_range_len = raw.num_ubo_ranges as usize;
        if ubo_range_len > MAX_UBO_RANGES {
            return CompileResponse::Err {
                code: -4,
                message: "shim returned out-of-range num_ubo_ranges".into(),
            };
        }
        let inputs_len = raw.inputs_count as usize;
        if inputs_len > MAX_SHADER_INPUTS {
            return CompileResponse::Err {
                code: -5,
                message: "shim returned out-of-range inputs_count".into(),
            };
        }
        let outputs_len = raw.outputs_count as usize;
        if outputs_len > MAX_SHADER_OUTPUTS {
            return CompileResponse::Err {
                code: -6,
                message: "shim returned out-of-range outputs_count".into(),
            };
        }

        // SAFETY: `raw.code` is non-null with `code_len` initialized `u32` elements
        // owned by `guard.raw` until `RawGuard::drop`.
        let code = unsafe { std::slice::from_raw_parts(raw.code, code_len) }.to_vec();
        let const_values = if const_len == 0 {
            Vec::new()
        } else {
            // SAFETY: `raw.const_values` is non-null with `const_len` initialized `u32` elements.
            unsafe { std::slice::from_raw_parts(raw.const_values, const_len) }.to_vec()
        };

        let ubo_ranges = raw.ubo_ranges[..ubo_range_len]
            .iter()
            .map(|r| UboRange {
                block: r.block,
                offset_bytes: r.offset_bytes,
                start_bytes: r.start_bytes,
                size_bytes: r.size_bytes,
            })
            .collect();
        let inputs = raw.inputs[..inputs_len]
            .iter()
            .map(|i| ShaderInput {
                slot: i.slot,
                regid: i.regid,
                compmask: i.compmask,
                inloc: i.inloc,
                flags: i.flags,
            })
            .collect();
        let outputs = raw.outputs[..outputs_len]
            .iter()
            .map(|o| ShaderOutput {
                slot: o.slot,
                regid: o.regid,
                flags: o.flags,
            })
            .collect();

        let blob = CompiledShaderBlob {
            abi_version: raw.abi_version,
            stage: req.stage,
            code,
            workgroup_size: raw.workgroup_size,
            workgroup_size_variable: raw.workgroup_size_variable != 0,
            const_base_vec4: raw.const_base_vec4,
            const_values,
            constlen: raw.constlen,
            instrlen: raw.instrlen,
            max_reg: raw.max_reg,
            max_half_reg: raw.max_half_reg,
            double_threadsize: raw.double_threadsize != 0,
            branchstack: raw.branchstack,
            local_invocation_regid: raw.local_invocation_regid,
            workgroup_regid: raw.workgroup_regid,
            num_ssbos: raw.num_ssbos,
            num_samplers: raw.num_samplers,
            num_textures: raw.num_textures,
            has_ssbo: raw.has_ssbo != 0,
            bindless_ibo: raw.bindless_ibo != 0,
            pvtmem_size: raw.pvtmem_size,
            shared_size: raw.shared_size,
            info_size: raw.info_size,
            info_constant_data_offset: raw.info_constant_data_offset,
            info_sizedwords: raw.info_sizedwords,
            num_driver_params: raw.num_driver_params,
            driver_params_offset_vec4: raw.driver_params_offset_vec4,
            driver_params_size_vec4: raw.driver_params_size_vec4,
            subgroup_size: raw.subgroup_size,
            num_ubos: raw.num_ubos,
            ubo_ptrs_offset_vec4: raw.ubo_ptrs_offset_vec4,
            ubo_ptrs_size_vec4: raw.ubo_ptrs_size_vec4,
            consts_ubo_idx: raw.consts_ubo_idx,
            ubo_ranges,
            pos_regid: raw.pos_regid,
            psize_regid: raw.psize_regid,
            color0_regid: raw.color0_regid,
            vertex_id_regid: raw.vertex_id_regid,
            color0_mrt: raw.color0_mrt,
            writes_pos: raw.writes_pos != 0,
            writes_psize: raw.writes_psize != 0,
            frag_face: raw.frag_face != 0,
            fragcoord_compmask: raw.fragcoord_compmask,
            need_pixlod: raw.need_pixlod != 0,
            no_earlyz: raw.no_earlyz != 0,
            has_kill: raw.has_kill != 0,
            total_in: raw.total_in,
            inputs,
            outputs,
            images: raw.images,
            ubo_extents: raw.ubo_extents,
            texture_slots_used: raw.texture_slots_used,
            sampler_slots_used: raw.sampler_slots_used,
            ssbo_slots_used: raw.ssbo_slots_used,
        };

        if let Err(err) = blob.validate(req.stage) {
            return CompileResponse::Err {
                code: -7,
                message: format!("shim output failed validation: {err:?}"),
            };
        }
        CompileResponse::Ok(Box::new(blob))
    }
}
