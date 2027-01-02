//! A5xx compute command-stream emission.
//!
//! The sequence follows Mesa's A5xx computerator (`computerator/a5xx.cc`),
//! which is the smallest known-good path through `drm/msm` for an A508.  All
//! addresses are pre-bound IOVAs; the Rust driver owns the BO list.

use crate::a5xx::REG_A5XX_TPL1_TP_BORDER_COLOR_BASE_ADDR;
use crate::compiler::CompiledShader;
use crate::pm4::{
    emit_shader_object, Pm4Builder, Pm4Error, CP_EXEC_CS, CP_LOAD_STATE4,
};

const CP_SET_RENDER_MODE: u8 = 0x6c;
const CP_EVENT_WRITE: u8 = 0x46;
const CP_WAIT_REG_MEM: u8 = 0x3c;
const BYPASS: u32 = 1;
const WRITE_EQ: u32 = 3;
const POLL_MEMORY: u32 = 1;
const CACHE_FLUSH_TS: u32 = 4;

// A5xx state-block / state-type values from adreno_pm4.xml.
const SB4_CS_SHADER: u32 = 0x0d;
const SB4_CS_SSBO: u32 = 0x0f;
const SB4_CS_TEX: u32 = 0x5;
const ST4_SHADER: u32 = 0;
const ST4_CONSTANTS: u32 = 1;
const ST4_UBO: u32 = 2;
const SS4_DIRECT: u32 = 0;
const SS4_INDIRECT: u32 = 2;

const REG_UCHE_CACHE_INVALIDATE_MIN: u32 = 0x0e91;
const REG_RB_DBG_ECO_CNTL: u32 = 0x0cc4;
const REG_RB_MODE_CNTL: u32 = 0x0cc6;
const REG_PC_MODE_CNTL: u32 = 0x0d02;
const REG_HLSQ_TIMEOUT_THRESHOLD_0: u32 = 0x0e00;
const REG_HLSQ_MODE_CNTL: u32 = 0x0e06;
const REG_VPC_DBG_ECO_CNTL: u32 = 0x0e60;
const REG_VPC_MODE_CNTL: u32 = 0x0e62;
const REG_SP_DBG_ECO_CNTL: u32 = 0x0ec0;
const REG_SP_MODE_CNTL: u32 = 0x0ec2;
const REG_TPL1_MODE_CNTL: u32 = 0x0f02;
const REG_SP_SP_CNTL: u32 = 0xe580;
const REG_SP_CS_CONFIG: u32 = 0xe589;
const REG_SP_CS_CTRL_REG0: u32 = 0xe5f0;
const REG_SP_CS_OBJ_START: u32 = 0xe5f3;
const REG_TPL1_CS_TEX_COUNT: u32 = 0xe751;
const REG_HLSQ_CONTROL_0_REG: u32 = 0xe784;
const REG_HLSQ_UPDATE_CNTL: u32 = 0xe78a;
const REG_HLSQ_CS_CONFIG: u32 = 0xe790;
const REG_HLSQ_CS_CNTL: u32 = 0xe796;
const REG_HLSQ_CS_NDRANGE_0: u32 = 0xe7b0;
const REG_HLSQ_CS_CNTL_0: u32 = 0xe7b7;
const REG_HLSQ_CS_KERNEL_GROUP_X: u32 = 0xe7b9;
const REG_HLSQ_CS_CONSTLEN: u32 = 0xe7dc;

const TWO_QUADS: u32 = 0;
const FOUR_QUADS: u32 = 1;
const INVALID_REG: u32 = 252; // regid(63, 0)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsboBinding {
    pub addr: u64,
    pub size: u32,
}

#[derive(Clone, Debug)]
pub struct UboUpload {
    pub dst_offset_vec4: u32,
    pub data: UboData,
}

/// Where the constants of an upload come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UboData {
    /// In the command stream.
    Words(Vec<u32>),
    /// The GPU reads them from memory when it runs the stream.
    Memory { address: u64, vec4s: u32 },
}

/// Load the constants of one uniform range for the shader stage `block`.
pub(crate) fn emit_ubo_upload(b: &mut Pm4Builder, block: u32, upload: &UboUpload) -> Result<(), Pm4Error> {
    let header = |source: u32, vec4s: u32| {
        (upload.dst_offset_vec4 & 0x3fff) | ((source & 3) << 16) | ((block & 0xf) << 18) | ((vec4s & 0x3ff) << 22)
    };
    match &upload.data {
        UboData::Words(words) if words.is_empty() => Ok(()),
        UboData::Words(words) => {
            let vec4s = words.len().div_ceil(4);
            let mut payload = Vec::with_capacity(3 + vec4s * 4);
            payload.extend([header(SS4_DIRECT, vec4s as u32), ST4_CONSTANTS, 0]);
            payload.extend_from_slice(words);
            payload.resize(3 + vec4s * 4, 0);
            b.emit_pkt7(CP_LOAD_STATE4, &payload)
        }
        UboData::Memory { address, vec4s } => b.emit_pkt7(
            CP_LOAD_STATE4,
            &[header(SS4_INDIRECT, *vec4s), *address as u32 | ST4_CONSTANTS, (*address >> 32) as u32],
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageImageFormat {
    R32Uint,
    R32Sint,
    R32Sfloat,
    Typed { tfmt: u32, bytes_per_pixel: u32 },
    RawWords { words: u32 },
}

impl StorageImageFormat {
    fn tfmt(self) -> u32 {
        match self {
            Self::R32Uint | Self::RawWords { .. } => 0x4b,
            Self::R32Sint => 0x4c,
            Self::R32Sfloat => 0x4a,
            Self::Typed { tfmt, .. } => tfmt,
        }
    }

    fn width_multiplier(self) -> u32 {
        match self {
            Self::RawWords { words } => words,
            _ => 1,
        }
    }

    fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Typed { bytes_per_pixel, .. } => bytes_per_pixel,
            _ => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StorageImageBinding {
    pub slot: u32,
    pub format: StorageImageFormat,
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub pitch: u32,
    pub layer_pitch: u32,
    pub texture: Option<[u32; 12]>,
}

#[derive(Clone, Debug)]
pub struct ComputeJob<'a> {
    pub shader: &'a CompiledShader,
    pub code_addr: u64,
    pub grid: [u32; 3],
    pub ssbos: &'a [SsboBinding],
    pub ubo_uploads: &'a [UboUpload],
    pub ubo_ptrs: &'a [u64],
    pub control_addr: u64,
    pub seqno: u32,
    pub gpu_id: u32,
}

#[derive(Clone, Debug)]
pub struct CommandStream {
    pub dwords: Vec<u32>,
    pub code_addr: u64,
    pub code_len: u32,
    pub control_addr: u64,
    pub control_seqno: u32,
}

fn align(value: u32, alignment: u32) -> u32 {
    (value + alignment - 1) / alignment * alignment
}

fn emit_reg(b: &mut Pm4Builder, reg: u32, value: u32) -> Result<(), Pm4Error> {
    b.emit_pkt4(reg, &[value])
}

fn emit_cs_restore(b: &mut Pm4Builder, gpu_id: u32) -> Result<(), Pm4Error> {
    // CP_SET_RENDER_MODE: BYPASS, no GMEM/VSC addresses.
    b.emit_pkt7(CP_SET_RENDER_MODE, &[BYPASS, 0, 0, 0, 0])?;
    b.emit_pkt4(REG_UCHE_CACHE_INVALIDATE_MIN, &[0, 0, 0, 0, 0x12])?;
    b.emit_wait_for_idle()?;
    emit_reg(b, REG_HLSQ_UPDATE_CNTL, 0x000f_ffff)?;
    emit_reg(b, REG_RB_MODE_CNTL, 0x44)?;
    let rb_eco = 0x0010_0000
        | match gpu_id {
            505 | 506 | 508 | 509 | 512 => 1 << 9,
            _ => 0,
        };
    emit_reg(b, REG_RB_DBG_ECO_CNTL, rb_eco)?;
    emit_reg(b, REG_PC_MODE_CNTL, 0x1f)?;
    emit_reg(b, REG_SP_MODE_CNTL, 0x1e)?;
    emit_reg(b, REG_SP_DBG_ECO_CNTL, 0x4000_0800)?;
    emit_reg(b, REG_TPL1_MODE_CNTL, 0x544)?;
    b.emit_pkt4(REG_HLSQ_TIMEOUT_THRESHOLD_0, &[0x80, 0])?;
    let vpc_eco = 0x400
        | match gpu_id {
            505 | 506 | 508 | 509 | 512 | 540 => 1 << 23,
            _ => 0,
        };
    emit_reg(b, REG_VPC_DBG_ECO_CNTL, vpc_eco)?;
    emit_reg(b, REG_HLSQ_MODE_CNTL, 1)?;
    emit_reg(b, REG_VPC_MODE_CNTL, 0)?;
    Ok(())
}

fn emit_cs_program(
    b: &mut Pm4Builder,
    shader: &CompiledShader,
    code_addr: u64,
    private_addr: u64,
) -> Result<(), Pm4Error> {
    let thrsz = if shader.double_threadsize { FOUR_QUADS } else { TWO_QUADS };
    let instrlen = if shader.instrlen > 32 { 0 } else { shader.instrlen };
    emit_reg(b, REG_SP_SP_CNTL, 0)?;
    emit_reg(b, REG_HLSQ_CONTROL_0_REG, (TWO_QUADS) | (thrsz << 2) | 0x880)?;
    let max_half = if shader.max_half_reg == u32::MAX { 0 } else { shader.max_half_reg + 1 };
    let max_reg = if shader.max_reg == u32::MAX { 0 } else { shader.max_reg + 1 };
    let ctrl0 = (thrsz << 3)
        | ((max_half & 0x3f) << 4)
        | ((max_reg & 0x3f) << 10)
        | ((shader.branchstack & 0xff) << 24)
        | if instrlen != 0 { 0x4 } else { 0 }
        | 0x2;
    emit_reg(b, REG_SP_CS_CTRL_REG0, ctrl0)?;
    emit_reg(b, REG_HLSQ_CS_CONFIG, 1)?;
    emit_reg(
        b,
        REG_HLSQ_CS_CNTL,
        (instrlen << 1) | if shader.has_ssbo { 1 } else { 0 },
    )?;
    emit_reg(b, REG_SP_CS_CONFIG, 1)?;
    let constlen = align(shader.constlen, 4) / 4;
    b.emit_pkt4(REG_HLSQ_CS_CONSTLEN, &[constlen, instrlen])?;
    let tex_count = if shader.images.dims_mask | shader.images.texture_mask != 0 {
        u32::MAX // Mesa fd5_emit_cs_state enables the image texture table.
    } else {
        shader.num_samplers.max(shader.num_textures)
    };
    emit_reg(b, REG_TPL1_CS_TEX_COUNT, tex_count)?;

    emit_shader_object(b, REG_SP_CS_OBJ_START, code_addr, shader.pvtmem_size, private_addr)?;
    emit_reg(b, REG_HLSQ_UPDATE_CNTL, 0x01f0_0000)?;
    let wg = shader.workgroup_regid & 0xff;
    let local = shader.local_invocation_regid & 0xff;
    let cntl0 = wg
        | ((INVALID_REG & 0xff) << 8)
        | ((INVALID_REG & 0xff) << 16)
        | (local << 24);
    b.emit_pkt4(REG_HLSQ_CS_CNTL_0, &[cntl0, 0])?;
    if instrlen > 0 {
        let mut payload = Vec::with_capacity(3);
        payload.push(
            (0 & 0x3fff)
                | ((SS4_INDIRECT & 0x3) << 16)
                | ((SB4_CS_SHADER & 0xf) << 18)
                | ((instrlen & 0x3ff) << 22),
        );
        payload.push((code_addr as u32) | ST4_SHADER);
        payload.push((code_addr >> 32) as u32);
        b.emit_pkt7(CP_LOAD_STATE4, &payload)?;
    }
    Ok(())
}

fn emit_consts(b: &mut Pm4Builder, shader: &CompiledShader) -> Result<(), Pm4Error> {
    if shader.const_values.is_empty() {
        return Ok(());
    }
    let base = shader.const_base_vec4;
    let count = shader.const_values.len() as u32;
    let size = (count.div_ceil(4) + base).min(shader.constlen).saturating_sub(base);
    if size == 0 {
        return Ok(());
    }
    let dwords = size * 4;
    let constid = base * 4;
    let mut payload = Vec::with_capacity(3 + dwords as usize);
    payload.push(
        ((constid / 4) & 0x3fff)
            | ((SS4_DIRECT & 0x3) << 16)
            | ((SB4_CS_SHADER & 0xf) << 18)
            | ((dwords.div_ceil(4) & 0x3ff) << 22),
    );
    payload.push(ST4_CONSTANTS);
    payload.push(0);
    for i in 0..dwords as usize {
        payload.push(shader.const_values.get(i).copied().unwrap_or(0));
    }
    b.emit_pkt7(CP_LOAD_STATE4, &payload)
}

fn emit_const_user(
    b: &mut Pm4Builder,
    base_vec4: u32,
    values: &[u32],
) -> Result<(), Pm4Error> {
    if values.is_empty() {
        return Ok(());
    }
    let dwords = values.len() as u32;
    let units = dwords.div_ceil(4);
    let mut payload = Vec::with_capacity(3 + dwords as usize);
    payload.push(
        (base_vec4 & 0x3fff)
            | ((SS4_DIRECT & 0x3) << 16)
            | ((SB4_CS_SHADER & 0xf) << 18)
            | ((units & 0x3ff) << 22),
    );
    payload.push(ST4_CONSTANTS);
    payload.push(0);
    payload.extend_from_slice(values);
    b.emit_pkt7(CP_LOAD_STATE4, &payload)
}

fn emit_ubo_uploads(
    b: &mut Pm4Builder,
    uploads: &[UboUpload],
) -> Result<(), Pm4Error> {
    uploads.iter().try_for_each(|upload| emit_ubo_upload(b, SB4_CS_SHADER, upload))
}

fn emit_ubo_ptrs(
    b: &mut Pm4Builder,
    offset_vec4: u32,
    ptrs: &[u64],
) -> Result<(), Pm4Error> {
    if ptrs.is_empty() {
        return Ok(());
    }
    let units = ptrs.len().div_ceil(2) as u32;
    let mut payload = Vec::with_capacity(3 + units as usize * 4);
    payload.push(
        (offset_vec4 & 0x3fff)
            | ((SS4_DIRECT & 0x3) << 16)
            | ((SB4_CS_SHADER & 0xf) << 18)
            | ((units & 0x3ff) << 22),
    );
    payload.push(ST4_CONSTANTS);
    payload.push(0);
    for ptr in ptrs {
        payload.push(*ptr as u32);
        payload.push((*ptr >> 32) as u32);
    }
    if ptrs.len() % 2 != 0 {
        payload.push(0xffff_ffff);
        payload.push(0xffff_ffff);
    }
    b.emit_pkt7(CP_LOAD_STATE4, &payload)
}

fn emit_driver_params(
    b: &mut Pm4Builder,
    shader: &CompiledShader,
    grid: [u32; 3],
    base: [u32; 3],
) -> Result<(), Pm4Error> {
    // A5xx computes global invocation IDs from the driver-params constant
    // block (ir3_emit_cs_driver_params).  The compiler shim tells us whether
    // the shader needs this block and where it lives in the constant file.
    if shader.num_driver_params == 0
        || shader.driver_params_size_vec4 == 0
        || shader.driver_params_offset_vec4 >= shader.constlen
    {
        return Ok(());
    }
    let available_dwords = shader.constlen.saturating_sub(shader.driver_params_offset_vec4) * 4;
    let needed = shader.num_driver_params.min(available_dwords);
    if needed == 0 {
        return Ok(());
    }
    let size = align(needed, 16).min(available_dwords);
    let mut params = vec![0u32; size as usize];
    if params.len() > 0 {
        params[0] = grid[0];
    }
    if params.len() > 1 {
        params[1] = grid[1];
    }
    if params.len() > 2 {
        params[2] = grid[2];
    }
    if params.len() > 3 {
        params[3] = 3; // work_dim; Vulkan dispatch is always three-dimensional
    }
    // IR3's load_base_workgroup_id uses driver parameter dwords 4–6.
    for (index, value) in base.into_iter().enumerate() {
        if let Some(param) = params.get_mut(index + 4) {
            *param = value;
        }
    }
    if params.len() > 7 {
        params[7] = shader.subgroup_size;
    }
    if params.len() > 8 {
        params[8] = shader.workgroup_size[0];
    }
    if params.len() > 9 {
        params[9] = shader.workgroup_size[1];
    }
    if params.len() > 10 {
        params[10] = shader.workgroup_size[2];
    }
    if params.len() > 11 {
        params[11] = if shader.subgroup_size.is_power_of_two() {
            shader.subgroup_size.trailing_zeros()
        } else {
            0
        };
    }
    // workgroup_id_x/y/z stay zero; the register IDs are in HLSQ_CS_CNTL_0.
    emit_const_user(b, shader.driver_params_offset_vec4, &params)
}

fn emit_ssbos(b: &mut Pm4Builder, ssbos: &[SsboBinding]) -> Result<(), Pm4Error> {
    if ssbos.is_empty() {
        return Ok(());
    }
    let n = ssbos.len() as u32;
    let mut constants = Vec::with_capacity(3 + 2 * ssbos.len());
    constants.push(
        (0 & 0x3fff)
            | ((SS4_DIRECT & 0x3) << 16)
            | ((SB4_CS_SSBO & 0xf) << 18)
            | ((n & 0x3ff) << 22),
    );
    constants.push(ST4_CONSTANTS);
    constants.push(0);
    for s in ssbos {
        constants.push((s.size & 0xffff) << 16);
        constants.push((s.size >> 16) & 0xffff);
    }
    b.emit_pkt7(CP_LOAD_STATE4, &constants)?;

    let mut addrs = Vec::with_capacity(3 + 2 * ssbos.len());
    addrs.push(
        (0 & 0x3fff)
            | ((SS4_DIRECT & 0x3) << 16)
            | ((SB4_CS_SSBO & 0xf) << 18)
            | ((n & 0x3ff) << 22),
    );
    addrs.push(ST4_UBO);
    addrs.push(0);
    for s in ssbos {
        addrs.push(s.addr as u32);
        addrs.push((s.addr >> 32) as u32);
    }
    b.emit_pkt7(CP_LOAD_STATE4, &addrs)
}

fn emit_storage_images(
    b: &mut Pm4Builder,
    shader: &CompiledShader,
    images: &[StorageImageBinding],
) -> Result<(), Pm4Error> {
    let state = shader.images;
    let needed = state.dims_mask | state.texture_mask;
    let mut bound = 0u32;
    let mut dims = vec![0; state.dims_size_vec4 as usize * 4];
    for image in images {
        let width = image.width.checked_mul(image.format.width_multiplier())
            .ok_or_else(|| Pm4Error("storage image width overflow".into()))?;
        if image.slot >= state.dims_offsets.len() as u32 || width > u16::MAX.into()
            || image.height > u16::MAX.into() || image.depth > u16::MAX.into()
            || width == 0 || image.height == 0 || image.depth == 0 || image.addr == 0 {
            return Err(Pm4Error("invalid storage image binding".into()));
        }
        let mask = 1u32 << image.slot;
        if needed & mask == 0 {
            continue;
        }
        if bound & mask != 0 {
            return Err(Pm4Error("duplicate storage image binding".into()));
        }
        bound |= mask;
        let slot = image.slot as usize;
        // A5xx uses the same IBO table for buffers and typed images, with
        // images following the number of buffer slots present in the shader.
        let ibo = shader.num_ssbos + image.slot;
        let header = ibo | (SB4_CS_SSBO << 18) | (1 << 22);
        b.emit_pkt7(CP_LOAD_STATE4, &[
            header, ST4_CONSTANTS, 0,
            (image.format.tfmt() << 8) | (width << 16), image.height | (image.depth << 16),
        ])?;
        b.emit_pkt7(CP_LOAD_STATE4, &[
            header, ST4_UBO, 0, image.addr as u32, (image.addr >> 32) as u32,
        ])?;

        if state.dims_mask & mask != 0 {
            let offset = state.dims_offsets[slot] as usize;
            let range = dims.get_mut(offset..offset + 3)
                .ok_or_else(|| Pm4Error("storage image dimensions exceed allocation".into()))?;
            range.copy_from_slice(&[image.format.bytes_per_pixel(), image.pitch, image.layer_pitch]);
        }
        if state.texture_mask & mask != 0 {
            let texture = image.texture.as_ref()
                .ok_or_else(|| Pm4Error("missing storage image texture descriptor".into()))?;
            let mut packet = Vec::with_capacity(15);
            packet.extend_from_slice(&[state.texture_slots[slot] | (SB4_CS_TEX << 18) | (1 << 22), ST4_CONSTANTS, 0]);
            packet.extend_from_slice(texture);
            b.emit_pkt7(CP_LOAD_STATE4, &packet)?;
        }
    }
    if bound != needed {
        return Err(Pm4Error("missing storage image binding".into()));
    }
    if state.dims_mask != 0 {
        emit_const_user(b, state.dims_offset_vec4, &dims)?;
    }
    Ok(())
}

fn emit_grid(b: &mut Pm4Builder, shader: &CompiledShader, grid: [u32; 3]) -> Result<(), Pm4Error> {
    if grid.iter().any(|&v| v == 0) {
        return Ok(());
    }
    let local = shader.workgroup_size;
    let dim = grid.iter().filter(|&&v| v != 0).count() as u32;
    let ndrange0 = (dim & 0x3)
        | (((local[0].saturating_sub(1)) & 0x3ff) << 2)
        | (((local[1].saturating_sub(1)) & 0x3ff) << 12)
        | (((local[2].saturating_sub(1)) & 0x3ff) << 22);
    b.emit_pkt4(
        REG_HLSQ_CS_NDRANGE_0,
        &[
            ndrange0,
            local[0].saturating_mul(grid[0]),
            0,
            local[1].saturating_mul(grid[1]),
            0,
            local[2].saturating_mul(grid[2]),
            0,
        ],
    )?;
    b.emit_pkt4(REG_HLSQ_CS_KERNEL_GROUP_X, &[1, 1, 1])?;
    b.emit_pkt7(CP_EXEC_CS, &[0, grid[0], grid[1], grid[2]])
}

fn emit_cache_flush(b: &mut Pm4Builder, control_addr: u64, seqno: u32) -> Result<(), Pm4Error> {
    b.emit_pkt7(
        CP_EVENT_WRITE,
        &[CACHE_FLUSH_TS, control_addr as u32, (control_addr >> 32) as u32, seqno],
    )?;
    b.emit_pkt7(
        CP_WAIT_REG_MEM,
        &[
            WRITE_EQ | (POLL_MEMORY << 4),
            control_addr as u32,
            (control_addr >> 32) as u32,
            seqno,
            u32::MAX,
            16,
        ],
    )?;
    b.emit_wait_for_idle()?;
    Ok(())
}

pub fn emit_compute(job: &ComputeJob<'_>) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_base(job, [0; 3])
}

pub fn emit_compute_with_base(
    job: &ComputeJob<'_>,
    base: [u32; 3],
) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_private_memory(job, base, 0)
}

pub fn emit_compute_with_private_memory(
    job: &ComputeJob<'_>,
    base: [u32; 3],
    private_addr: u64,
) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_storage_images(job, base, private_addr, &[])
}

pub fn emit_compute_with_storage_images(
    job: &ComputeJob<'_>,
    base: [u32; 3],
    private_addr: u64,
    images: &[StorageImageBinding],
) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_textures(job, base, private_addr, images, &[])
}

pub fn emit_compute_with_textures(
    job: &ComputeJob<'_>,
    base: [u32; 3],
    private_addr: u64,
    images: &[StorageImageBinding],
    textures: &[[u32; 12]],
) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_descriptors(job, base, private_addr, images, textures, &[])
}

pub fn emit_compute_with_descriptors(
    job: &ComputeJob<'_>,
    base: [u32; 3],
    private_addr: u64,
    images: &[StorageImageBinding],
    textures: &[[u32; 12]],
    samplers: &[[u32; 4]],
) -> Result<CommandStream, Pm4Error> {
    emit_compute_with_descriptors_and_border(job, base, private_addr, images, textures, samplers, 0)
}

pub fn emit_compute_with_descriptors_and_border(
    job: &ComputeJob<'_>,
    base: [u32; 3],
    private_addr: u64,
    images: &[StorageImageBinding],
    textures: &[[u32; 12]],
    samplers: &[[u32; 4]],
    border_color_addr: u64,
) -> Result<CommandStream, Pm4Error> {
    if textures.len() != job.shader.num_textures as usize
        || samplers.len() != job.shader.num_samplers as usize
    {
        return Err(Pm4Error("missing compute texture or sampler descriptors".into()));
    }
    let mut b = Pm4Builder::new();
    emit_cs_restore(&mut b, job.gpu_id)?;
    emit_cs_program(&mut b, job.shader, job.code_addr, private_addr)?;
    emit_ubo_uploads(&mut b, job.ubo_uploads)?;
    emit_ubo_ptrs(&mut b, job.shader.ubo_ptrs_offset_vec4, job.ubo_ptrs)?;
    emit_consts(&mut b, job.shader)?;
    emit_driver_params(&mut b, job.shader, job.grid, base)?;
    emit_ssbos(&mut b, job.ssbos)?;
    if !samplers.is_empty() {
        if border_color_addr != 0 {
            b.emit_pkt4(
                REG_A5XX_TPL1_TP_BORDER_COLOR_BASE_ADDR,
                &[border_color_addr as u32, (border_color_addr >> 32) as u32],
            )?;
        }
        let mut packet = Vec::with_capacity(3 + samplers.len() * 4);
        packet.extend_from_slice(&[(SB4_CS_TEX << 18) | ((samplers.len() as u32) << 22), ST4_SHADER, 0]);
        for sampler in samplers {
            packet.extend_from_slice(sampler);
        }
        b.emit_pkt7(CP_LOAD_STATE4, &packet)?;
    }
    for (slot, texture) in textures.iter().enumerate() {
        let mut packet = Vec::with_capacity(15);
        packet.extend_from_slice(&[slot as u32 | (SB4_CS_TEX << 18) | (1 << 22), ST4_CONSTANTS, 0]);
        packet.extend_from_slice(texture);
        b.emit_pkt7(CP_LOAD_STATE4, &packet)?;
    }
    emit_storage_images(&mut b, job.shader, images)?;
    emit_grid(&mut b, job.shader, job.grid)?;
    emit_cache_flush(&mut b, job.control_addr, job.seqno)?;
    Ok(CommandStream {
        dwords: b.into_dwords(),
        code_addr: job.code_addr,
        code_len: job.shader.code.len() as u32 * 4,
        control_addr: job.control_addr,
        control_seqno: job.seqno,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn shader() -> CompiledShader {
        CompiledShader {
            code: vec![0; 32],
            workgroup_size: [1, 1, 1],
            workgroup_size_variable: false,
            const_base_vec4: 0,
            const_values: Vec::new(),
            constlen: 0,
            instrlen: 1,
            max_reg: 1,
            max_half_reg: 0,
            double_threadsize: false,
            branchstack: 0,
            local_invocation_regid: INVALID_REG,
            workgroup_regid: INVALID_REG,
            num_ssbos: 1,
            num_samplers: 0,
            num_textures: 0,
            has_ssbo: true,
            bindless_ibo: false,
            pvtmem_size: 0,
            shared_size: 0,
            info_size: 0,
            info_constant_data_offset: 0,
            info_sizedwords: 32,
            num_driver_params: 0,
            driver_params_offset_vec4: 0,
            driver_params_size_vec4: 0,
            subgroup_size: 1,
            num_ubos: 0,
            ubo_ptrs_offset_vec4: 0,
            ubo_ptrs_size_vec4: 0,
            consts_ubo_idx: -1,
            ubo_ranges: Vec::new(),
            pos_regid: 0,
            psize_regid: 0,
            color0_regid: 0,
            vertex_id_regid: 0,
            color0_mrt: 0,
            writes_pos: false,
            writes_psize: false,
            frag_face: false,
            fragcoord_compmask: 0,
            need_pixlod: false,
            no_earlyz: false,
            has_kill: false,
            total_in: 0,
            inputs: Vec::new(),
            outputs: Vec::new(),
            images: Default::default(),
            ubo_extents: Default::default(),
            texture_slots_used: 0,
            sampler_slots_used: 0,
            ssbo_slots_used: 0,
        }
    }

    #[test]
    fn a_uniform_upload_is_in_the_stream_or_in_memory() {
        let emit = |data| {
            let mut b = Pm4Builder::new();
            emit_ubo_upload(&mut b, SB4_CS_SHADER, &UboUpload { dst_offset_vec4: 4, data }).unwrap();
            b.into_dwords()
        };
        assert!(emit(UboData::Words(vec![])).is_empty());
        let words = emit(UboData::Words(vec![7, 8, 9, 10, 11]));
        assert_eq!(words[1], 4 | SS4_DIRECT << 16 | SB4_CS_SHADER << 18 | 2 << 22);
        assert_eq!(words[2..], [ST4_CONSTANTS, 0, 7, 8, 9, 10, 11, 0, 0, 0]);
        let memory = emit(UboData::Memory { address: 0x1_0000_0080, vec4s: 8 });
        assert_eq!(memory[1..], [4 | SS4_INDIRECT << 16 | SB4_CS_SHADER << 18 | 8 << 22, 0x80 | ST4_CONSTANTS, 1]);
    }

    #[test]
    fn emits_compute_grid_and_ssbo_state() {
        let s = shader();
        let ssbo = [SsboBinding { addr: 0x1234_5000, size: 4096 }];
        let stream = emit_compute(&ComputeJob {
            shader: &s,
            code_addr: 0x2000_0000,
            grid: [1, 1, 1],
            ssbos: &ssbo,
            ubo_uploads: &[],
            ubo_ptrs: &[],
            control_addr: 0x3000_0000,
            seqno: 7,
            gpu_id: 508,
        })
        .unwrap();
        let d = stream.dwords;
        // Last packet is WFI after the cache flush.
        assert!(!d.is_empty());
        assert_eq!(
            *d.last().unwrap(),
            crate::pm4::pkt7_hdr(crate::pm4::CP_WAIT_FOR_IDLE, 0).unwrap()
        );
        // The grid packet must carry one group in each dimension.
        assert!(d.windows(4).any(|w| w == [0, 1, 1, 1]));
        assert!(d.contains(&((4096u32 & 0xffff) << 16)));
    }

    #[test]
    fn spilled_compute_shader_requires_backing_and_encodes_address() {
        let mut s = shader();
        s.pvtmem_size = 512;
        let job = ComputeJob {
            shader: &s, code_addr: 0x2000_0000, grid: [1, 1, 1],
            ssbos: &[], ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000_0000,
            seqno: 1, gpu_id: 508,
        };
        assert!(emit_compute(&job).is_err());
        assert!(emit_compute_with_private_memory(&job, [0; 3], 1).is_err());
        let stream = emit_compute_with_private_memory(&job, [0; 3], 0x1_4000_0000).unwrap();
        let header = crate::pm4::pkt4_hdr(REG_SP_CS_OBJ_START, 6).unwrap();
        assert!(stream.dwords.windows(7).any(|w| w == [header, 0x2000_0000, 0,
            0x10001, 0x4000_0000, 1, 128]));
    }

    #[test]
    fn dispatch_base_uploads_group_offset_separately_from_grid() {
        let mut s = shader();
        s.constlen = 4;
        s.num_driver_params = 16;
        s.driver_params_size_vec4 = 4;
        let job = ComputeJob {
            shader: &s,
            code_addr: 0x2000_0000,
            grid: [2, 3, 4],
            ssbos: &[],
            ubo_uploads: &[],
            ubo_ptrs: &[],
            control_addr: 0x3000_0000,
            seqno: 7,
            gpu_id: 508,
        };
        let stream = emit_compute_with_base(&job, [10, 11, 12]).unwrap();
        assert!(stream.dwords.windows(7).any(|words| words == [2, 3, 4, 3, 10, 11, 12]));
        assert!(stream.dwords.windows(5).any(|words| {
            words == [crate::pm4::pkt7_hdr(CP_EXEC_CS, 4).unwrap(), 0, 2, 3, 4]
        }));
        assert_eq!(emit_compute(&job).unwrap().dwords, emit_compute_with_base(&job, [0; 3]).unwrap().dwords);
    }

    #[test]
    fn empty_grid_emits_no_exec_cs() {
        let s = shader();
        let stream = emit_compute(&ComputeJob {
            shader: &s,
            code_addr: 0x2000_0000,
            grid: [0, 1, 1],
            ssbos: &[],
            ubo_uploads: &[],
            ubo_ptrs: &[],
            control_addr: 0x3000_0000,
            seqno: 1,
            gpu_id: 508,
        })
        .unwrap();
        assert!(!stream.dwords.windows(2).any(|w| w[0] == crate::pm4::pkt7_hdr(CP_EXEC_CS, 4).unwrap()));
    }
}
