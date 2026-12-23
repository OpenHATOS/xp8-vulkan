//! FFI to the pinned Mesa NIR/ir3 compiler shim.
//!
//! The shim is loaded at runtime from the private ICD directory so the Rust
//! ICD remains loadable (and testable) when the compiler is not present.

use crate::settings;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::{Mutex, OnceLock};

#[path = "compiler_worker.rs"]
mod worker;

pub const ABI_VERSION: u32 = 9;
/// Reserved synthetic descriptor set and binding for push constants.
pub const PUSH_CONSTANT_SET: u32 = u32::MAX;
pub const PUSH_CONSTANT_BINDING: u32 = u32::MAX;
/// In the set of the push constants: the pipeline is for a multiview subpass.
pub const VIEW_INDEX_BINDING: u32 = u32::MAX - 1;
pub use worker::{StorageImageState, MAX_UBO_EXTENTS};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawBindingMap {
    pub set: u32,
    pub binding: u32,
    pub flat_slot: u32,
    pub kind: u32,
    pub sampler_slot: u32,
}

#[repr(C)]
pub struct RawCompileRequest {
    pub abi_version: u32,
    pub spirv: *const u8,
    pub spirv_size: usize,
    pub stage: u32,
    pub bindings: *const RawBindingMap,
    pub binding_count: u32,
    pub spec_constants: *const u32,
    pub spec_constant_count: u32,
    pub entry_point: *const c_char,
    pub robust_buffer_access: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawUboRange {
    pub block: u32,
    pub offset_bytes: u32,
    pub start_bytes: u32,
    pub size_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawShaderInput {
    pub slot: u32,
    pub regid: u32,
    pub compmask: u32,
    pub inloc: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawShaderOutput {
    pub slot: u32,
    pub regid: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct RawCompiledShader {
    pub abi_version: u32,
    pub code: *mut u32,
    pub code_dwords: u32,
    pub workgroup_size: [u32; 3],
    pub workgroup_size_variable: u32,
    pub const_base_vec4: u32,
    pub const_count: u32,
    pub const_values: *mut u32,
    pub constlen: u32,
    pub instrlen: u32,
    pub max_reg: u32,
    pub max_half_reg: u32,
    pub double_threadsize: u32,
    pub branchstack: u32,
    pub local_invocation_regid: u32,
    pub workgroup_regid: u32,
    pub num_ssbos: u32,
    pub num_samplers: u32,
    pub num_textures: u32,
    pub has_ssbo: u32,
    pub bindless_ibo: u32,
    pub pvtmem_size: u32,
    pub shared_size: u32,
    pub info_size: u32,
    pub info_constant_data_offset: u32,
    pub info_sizedwords: u32,
    pub num_driver_params: u32,
    pub driver_params_offset_vec4: u32,
    pub driver_params_size_vec4: u32,
    pub subgroup_size: u32,
    pub num_ubos: u32,
    pub ubo_ptrs_offset_vec4: u32,
    pub ubo_ptrs_size_vec4: u32,
    pub consts_ubo_idx: i32,
    pub num_ubo_ranges: u32,
    pub ubo_ranges: [RawUboRange; 16],
    pub pos_regid: u32,
    pub psize_regid: u32,
    pub color0_regid: u32,
    pub vertex_id_regid: u32,
    pub color0_mrt: u32,
    pub writes_pos: u32,
    pub writes_psize: u32,
    pub frag_face: u32,
    pub fragcoord_compmask: u32,
    pub need_pixlod: u32,
    pub no_earlyz: u32,
    pub has_kill: u32,
    pub total_in: u32,
    pub inputs_count: u32,
    pub inputs: [RawShaderInput; 32],
    pub outputs_count: u32,
    pub outputs: [RawShaderOutput; 32],
    pub images: StorageImageState,
    pub ubo_extents: [u32; MAX_UBO_EXTENTS],
    pub texture_slots_used: u32,
    pub sampler_slots_used: u32,
    pub ssbo_slots_used: u32,
}

impl Default for RawCompiledShader {
    fn default() -> Self {
        // All fields are integers and pointers; zero is the shim's empty state.
        unsafe { std::mem::zeroed() }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UboRange {
    pub block: u32,
    pub offset_bytes: u32,
    pub start_bytes: u32,
    pub size_bytes: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderInput {
    pub slot: u32,
    pub regid: u32,
    pub compmask: u32,
    pub inloc: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderOutput {
    pub slot: u32,
    pub regid: u32,
    pub flags: u32,
}

#[derive(Clone, Debug)]
pub struct CompiledShader {
    pub code: Vec<u32>,
    pub workgroup_size: [u32; 3],
    pub workgroup_size_variable: bool,
    pub const_base_vec4: u32,
    pub const_values: Vec<u32>,
    pub constlen: u32,
    pub instrlen: u32,
    pub max_reg: u32,
    pub max_half_reg: u32,
    pub double_threadsize: bool,
    pub branchstack: u32,
    pub local_invocation_regid: u32,
    pub workgroup_regid: u32,
    pub num_ssbos: u32,
    pub num_samplers: u32,
    pub num_textures: u32,
    pub has_ssbo: bool,
    pub bindless_ibo: bool,
    pub pvtmem_size: u32,
    pub shared_size: u32,
    pub info_size: u32,
    pub info_constant_data_offset: u32,
    pub info_sizedwords: u32,
    pub num_driver_params: u32,
    pub driver_params_offset_vec4: u32,
    pub driver_params_size_vec4: u32,
    pub subgroup_size: u32,
    pub num_ubos: u32,
    pub ubo_ptrs_offset_vec4: u32,
    pub ubo_ptrs_size_vec4: u32,
    pub consts_ubo_idx: i32,
    pub ubo_ranges: Vec<UboRange>,
    pub pos_regid: u32,
    pub psize_regid: u32,
    pub color0_regid: u32,
    pub vertex_id_regid: u32,
    pub color0_mrt: u32,
    pub writes_pos: bool,
    pub writes_psize: bool,
    pub frag_face: bool,
    pub fragcoord_compmask: u32,
    pub need_pixlod: bool,
    pub no_earlyz: bool,
    pub has_kill: bool,
    pub total_in: u32,
    pub inputs: Vec<ShaderInput>,
    pub outputs: Vec<ShaderOutput>,
    pub images: StorageImageState,
    /// With robust buffer access, the end of the bytes that the shader can read
    /// from each application UBO. A smaller descriptor needs a larger copy.
    pub ubo_extents: [u32; MAX_UBO_EXTENTS],
    /// One bit for each texture slot that the shader uses. A slot without its
    /// bit can have no descriptor.
    pub texture_slots_used: u32,
    pub sampler_slots_used: u32,
    pub ssbo_slots_used: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Ubo = 0,
    Ssbo = 1,
    SampledImage = 2,
    StorageImage = 3,
    Sampler = 4,
    CombinedImageSampler = 5,
}

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnCompile = unsafe extern "C" fn(
    *const RawCompileRequest,
    *mut RawCompiledShader,
) -> c_int;
type FnFree = unsafe extern "C" fn(*mut RawCompiledShader);

struct Compiler {
    // Keep the handle alive for the lifetime of the function pointers.
    _handle: *mut c_void,
    version: FnVersion,
    compile: FnCompile,
    free: FnFree,
}

unsafe impl Send for Compiler {}
unsafe impl Sync for Compiler {}

struct LoadedCompiler {
    compiler: Compiler,
}

impl Drop for Compiler {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self._handle);
        }
    }
}

static COMPILER: Mutex<Option<LoadedCompiler>> = Mutex::new(None);

fn compiler_path() -> PathBuf {
    settings::get().compiler_lib.clone()
        .unwrap_or_else(|| PathBuf::from("/usr/local/lib/xp8-vulkan/liba5vk_compiler.so"))
}

unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    let name = CString::new(name).map_err(|_| "symbol name contains NUL".to_string())?;
    let ptr = libc::dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        let err = CStr::from_ptr(libc::dlerror()).to_string_lossy().into_owned();
        return Err(err);
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn load_compiler() -> Result<(), String> {
    let mut guard = COMPILER.lock().map_err(|_| "compiler lock poisoned".to_string())?;
    if guard.is_some() {
        return Ok(());
    }
    let path = compiler_path();
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "compiler path has NUL".to_string())?;
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe { CStr::from_ptr(libc::dlerror()).to_string_lossy().into_owned() };
        return Err(format!("cannot load {}: {err}", path.display()));
    }
    let version = unsafe { symbol::<FnVersion>(handle, b"a5vk_compiler_version")? };
    let compile = unsafe { symbol::<FnCompile>(handle, b"a5vk_compile_spirv")? };
    let free = unsafe { symbol::<FnFree>(handle, b"a5vk_free_compiled_shader")? };
    let compiler = Compiler { _handle: handle, version, compile, free };
    *guard = Some(LoadedCompiler { compiler });
    Ok(())
}

/// Load the compiler now, not at the first pipeline. An install can replace the
/// file while the application runs, and the new compiler can have another ABI.
/// A failure has no effect here: it returns again when a pipeline is made.
pub fn preload() {
    if settings::get().compiler_worker.is_none() {
        let _ = load_compiler();
    }
}

pub fn compiler_version() -> Result<String, String> {
    load_compiler()?;
    let guard = COMPILER.lock().map_err(|_| "compiler lock poisoned".to_string())?;
    let compiler = &guard.as_ref().unwrap().compiler;
    let ptr = unsafe { (compiler.version)() };
    if ptr.is_null() {
        return Ok("unknown".to_string());
    }
    Ok(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
}

type FnDecodeBc = unsafe extern "C" fn(u32, *const u8, usize, u32, u32, *mut f32) -> c_int;

pub fn decode_bc_texel(format: u32, block: &[u8], x: u32, y: u32) -> Option<[f32; 4]> {
    static DECODER: OnceLock<FnDecodeBc> = OnceLock::new();
    let decode = match DECODER.get() {
        Some(decode) => *decode,
        None => {
            load_compiler().ok()?;
            let guard = COMPILER.lock().ok()?;
            let handle = guard.as_ref()?.compiler._handle;
            let decode = unsafe { symbol::<FnDecodeBc>(handle, b"a5vk_decode_bc_texel") }.ok()?;
            *DECODER.get_or_init(|| decode)
        }
    };
    let mut rgba = [0.0; 4];
    let result = unsafe { decode(format, block.as_ptr(), block.len(), x, y, rgba.as_mut_ptr()) };
    (result == 0).then_some(rgba)
}

/// Compile SPIR-V with the pinned Mesa bridge and copy the result out of the
/// C shim's allocation.
pub fn compile_spirv(
    spirv: &[u8],
    stage: Stage,
    bindings: &[RawBindingMap],
) -> Result<CompiledShader, String> {
    compile_spirv_entry(spirv, stage, bindings, "main")
}

/// Compile SPIR-V selecting a named entry point (wgpu/Naga uses `vs_main`,
/// `fs_main`, and so on rather than the GLSL default `main`).
pub fn compile_spirv_entry(
    spirv: &[u8],
    stage: Stage,
    bindings: &[RawBindingMap],
    entry_point: &str,
) -> Result<CompiledShader, String> {
    compile_spirv_specialized(spirv, stage, bindings, entry_point, &[], false)
}

/// Compile with Vulkan specialization constants encoded as four words each:
/// ID, byte size, low word, high word. With `robust_buffer_access`, no access
/// leaves its descriptor; see [`CompiledShader::ubo_extents`].
pub fn compile_spirv_specialized(
    spirv: &[u8],
    stage: Stage,
    bindings: &[RawBindingMap],
    entry_point: &str,
    spec_constants: &[u32],
    robust_buffer_access: bool,
) -> Result<CompiledShader, String> {
    if spirv.is_empty() || spirv.len() % 4 != 0 {
        return Err("SPIR-V byte length must be a non-zero multiple of four".to_string());
    }
    if spec_constants.len() % 4 != 0 || spec_constants.len() > u32::MAX as usize {
        return Err("invalid specialization constant word count".to_string());
    }
    if let Some(worker_path) = settings::get().compiler_worker.as_deref() {
        return worker::compile_via_worker(
            worker_path,
            &compiler_path(),
            spirv,
            stage,
            bindings,
            entry_point,
            spec_constants,
            robust_buffer_access,
            settings::get().compiler_timeout,
        );
    }
    load_compiler()?;
    let guard = COMPILER.lock().map_err(|_| "compiler lock poisoned".to_string())?;
    let compiler = &guard.as_ref().unwrap().compiler;

    let entry = CString::new(entry_point)
        .map_err(|_| "entry point name contains NUL".to_string())?;
    let request = RawCompileRequest {
        abi_version: ABI_VERSION,
        spirv: spirv.as_ptr(),
        spirv_size: spirv.len(),
        stage: stage as u32,
        bindings: bindings.as_ptr(),
        binding_count: bindings.len() as u32,
        spec_constants: if spec_constants.is_empty() {
            ptr::null()
        } else {
            spec_constants.as_ptr()
        },
        spec_constant_count: spec_constants.len() as u32,
        entry_point: entry.as_ptr(),
        robust_buffer_access: u32::from(robust_buffer_access),
    };
    let mut raw = RawCompiledShader::default();
    let rc = unsafe { (compiler.compile)(&request, &mut raw) };
    if rc != 0 {
        return Err(format!("a5vk compiler failed with status {rc}"));
    }
    if raw.abi_version != ABI_VERSION {
        let abi_version = raw.abi_version;
        unsafe { (compiler.free)(&mut raw) };
        return Err(format!("compiler ABI version {abi_version} != {ABI_VERSION}"));
    }
    if raw.info_constant_data_offset != 0
        && u64::from(raw.info_size) > u64::from(raw.code_dwords) * 4
    {
        unsafe { (compiler.free)(&mut raw) };
        return Err(
            "compiler shader blob omits its appended constant data; rebuild the matching shim".into(),
        );
    }

    let code = if raw.code.is_null() || raw.code_dwords == 0 {
        Vec::new()
    } else {
        let slice = unsafe { std::slice::from_raw_parts(raw.code, raw.code_dwords as usize) };
        slice.to_vec()
    };
    let const_values = if raw.const_values.is_null() || raw.const_count == 0 {
        Vec::new()
    } else {
        let slice =
            unsafe { std::slice::from_raw_parts(raw.const_values, raw.const_count as usize) };
        slice.to_vec()
    };
    let compiled = CompiledShader {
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
        ubo_ranges: raw.ubo_ranges[..(raw.num_ubo_ranges as usize).min(16)]
            .iter()
            .map(|r| UboRange {
                block: r.block,
                offset_bytes: r.offset_bytes,
                start_bytes: r.start_bytes,
                size_bytes: r.size_bytes,
            })
            .collect(),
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
        inputs: raw.inputs[..(raw.inputs_count as usize).min(32)]
            .iter()
            .map(|i| ShaderInput {
                slot: i.slot,
                regid: i.regid,
                compmask: i.compmask,
                inloc: i.inloc,
                flags: i.flags,
            })
            .collect(),
        outputs: raw.outputs[..(raw.outputs_count as usize).min(32)]
            .iter()
            .map(|o| ShaderOutput {
                slot: o.slot,
                regid: o.regid,
                flags: o.flags,
            })
            .collect(),
        images: raw.images,
        ubo_extents: raw.ubo_extents,
        texture_slots_used: raw.texture_slots_used,
        sampler_slots_used: raw.sampler_slots_used,
        ssbo_slots_used: raw.ssbo_slots_used,
    };
    unsafe { (compiler.free)(&mut raw) };
    Ok(compiled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_abi_structs_are_c_layout() {
        assert_eq!(std::mem::size_of::<RawBindingMap>(), 20);
        // AArch64 and x86-64 have the same 64-bit C layout for this struct.
        assert!(std::mem::size_of::<RawCompileRequest>() >= 64);
        assert!(std::mem::size_of::<RawCompiledShader>() >= 96);
    }
}
