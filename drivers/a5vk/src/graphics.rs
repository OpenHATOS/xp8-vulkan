//! A5xx sysmem 3D draw emission.
//!
//! The initial M2 subset handled one RGBA8 linear target, one R32G32_SFLOAT
//! vertex attribute, and a position-only VS/FS pair.  This module now carries
//! the wgpu-facing graphics subset: multiple vertex attributes and formats,
//! VS/FS varying linkage, uniform-buffer constant uploads, pipeline
//! rasterization state, indexed and non-indexed draws, and dynamic
//! viewport/scissor state.  The register sequences follow Mesa 26.3.1
//! `fd5_program.c`, `fd5_emit.c`, `fd5_draw.c`, `fd5_rasterizer.c`, and
//! `fd5_blend.c`.

use crate::settings;
use crate::a5xx::*;
use crate::compiler::{CompiledShader, ShaderInput};
use crate::compute::{emit_ubo_upload, UboUpload};
use crate::pm4::{emit_shader_object, Pm4Builder, Pm4Error, CP_LOAD_STATE4};

const SS4_DIRECT: u32 = 0;
const SS4_INDIRECT: u32 = 2;
const SB4_VS_SHADER: u32 = 0x8;
const SB4_FS_SHADER: u32 = 0xc;
const SB4_VS_TEX: u32 = 0x0;
const SB4_FS_TEX: u32 = 0x4;
const ST4_SHADER: u32 = 0;
const ST4_CONSTANTS: u32 = 1;

const CP_DRAW_INDX_OFFSET: u8 = 56;
const CP_EVENT_WRITE: u8 = 0x46;
const CP_WAIT_REG_MEM: u8 = 0x3c;
const CP_WAIT_MEM_WRITES: u8 = 0x12;
const EVENT_CACHE_FLUSH_TS: u32 = 4;
const EVENT_ZPASS_DONE: u32 = 0x15;
const EVENT_PC_CCU_FLUSH_DEPTH_TS: u32 = 0x1c;
const EVENT_PC_CCU_FLUSH_COLOR_TS: u32 = 0x1d;
const EVENT_LRZ_FLUSH_INVALIDATE: u32 = 0x26;
/// A5xx depth format register encodings (a5xx.xml).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DepthFormat {
    D16Unorm = 1,
    D24UnormS8 = 2,
    D32Sfloat = 4,
}
/// `PC_CCU_INVALIDATE_DEPTH` event.
const EVENT_PC_CCU_INVALIDATE_DEPTH: u32 = 24;
const CP_SET_VISIBILITY_OVERRIDE: u8 = 0x64;
const CP_SET_RENDER_MODE: u8 = 108;

const DI_PT_TRILIST: u32 = 4;
const DI_SRC_SEL_DMA: u32 = 0;
const DI_SRC_SEL_AUTO_INDEX: u32 = 2;
const IGNORE_VISIBILITY: u32 = 0;
const INDEX4_SIZE_16_BIT: u32 = 1;
const INDEX4_SIZE_32_BIT: u32 = 2;
const INDEX_SIZE_IGN: u32 = 0;

const RB5_R8G8B8A8_UNORM: u32 = 0x30;
const TILE5_LINEAR: u32 = 0;
const COLOR_SWAP_WZYX: u32 = 0;
const COLOR_SWAP_WXYZ: u32 = 1;
const COLOR_SWAP_ZYXW: u32 = 2;
const ROP_COPY: u32 = 12;
const PC_DRAW_TRIANGLES: u32 = 2;
const TWO_QUADS: u32 = 0;
const FOUR_QUADS: u32 = 1;
const HALF_REG_ID: u32 = 0x100;

const INVALID_REG: u32 = 0xfc;
/// Fragment output slots of Mesa (`gl_frag_result`).
const FRAG_RESULT_DEPTH: u32 = 0;
const FRAG_RESULT_SAMPLE_MASK: u32 = 3;
const FRAG_RESULT_DATA0: u32 = 4;
const VERT_ATTRIB_GENERIC0: u32 = 15;
// Mesa 26.3.1 gl_system_value slots carried by the compiler ABI inputs.
const SYSTEM_VALUE_INSTANCE_ID: u32 = 10;
const SYSTEM_VALUE_VERTEX_ID_ZERO_BASE: u32 = 12;

const REG_SP_VS_OUT: u32 = 0xe593;
const REG_SP_VS_VPC_DST: u32 = 0xe5a3;
/// Mesa's `VARYING_SLOT_PNTC`, the point coordinate in a fragment shader.
const VARYING_SLOT_PNTC: u32 = 25;
const REG_VPC_VARYING_INTERP: u32 = 0xe282;
const REG_VPC_VARYING_PS_REPL: u32 = 0xe28a;
const REG_VPC_VAR_DISABLE: u32 = 0xe294;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexBinding {
    pub binding: u32,
    pub stride: u32,
    pub instanced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexFormat {
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    R8G8Unorm,
    R8G8Snorm,
    R8G8Uint,
    R8G8Sint,
    R8G8B8A8Unorm,
    B8G8R8A8Unorm,
    R8G8B8A8Snorm,
    R8G8B8A8Uint,
    R8G8B8A8Sint,
    A2B10G10R10Unorm,
    A2B10G10R10Uint,
    R16Unorm,
    R16Snorm,
    R16Sfloat,
    R16Uint,
    R16Sint,
    R16G16Unorm,
    R16G16Snorm,
    R16G16Sfloat,
    R16G16Uint,
    R16G16Sint,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R16G16B16A16Sfloat,
    R16G16B16A16Uint,
    R16G16B16A16Sint,
    R32Sfloat,
    R32Uint,
    R32Sint,
    R32G32Sfloat,
    R32G32Uint,
    R32G32Sint,
    R32G32B32Sfloat,
    R32G32B32Uint,
    R32G32B32Sint,
    R32G32B32A32Sfloat,
    R32G32B32A32Uint,
    R32G32B32A32Sint,
}

impl VertexFormat {
    pub fn vfmt(self) -> u32 {
        // A5xx `a5xx_vtx_fmt` encodings (matching Mesa fd5_format.c).
        match self {
            VertexFormat::R8Unorm => 0x03,
            VertexFormat::R8Snorm => 0x04,
            VertexFormat::R8Uint => 0x05,
            VertexFormat::R8Sint => 0x06,
            VertexFormat::R8G8Unorm => 0x0f,
            VertexFormat::R8G8Snorm => 0x10,
            VertexFormat::R8G8Uint => 0x11,
            VertexFormat::R8G8Sint => 0x12,
            VertexFormat::R16Unorm => 0x15,
            VertexFormat::R16Snorm => 0x16,
            VertexFormat::R16Sfloat => 0x17,
            VertexFormat::R16Uint => 0x18,
            VertexFormat::R16Sint => 0x19,
            VertexFormat::R8G8B8A8Unorm | VertexFormat::B8G8R8A8Unorm => 0x30,
            VertexFormat::R8G8B8A8Snorm => 0x32,
            VertexFormat::R8G8B8A8Uint => 0x33,
            VertexFormat::R8G8B8A8Sint => 0x34,
            VertexFormat::A2B10G10R10Unorm => 0x36,
            VertexFormat::A2B10G10R10Uint => 0x3a,
            VertexFormat::R16G16Unorm => 0x43,
            VertexFormat::R16G16Snorm => 0x44,
            VertexFormat::R16G16Sfloat => 0x45,
            VertexFormat::R16G16Uint => 0x46,
            VertexFormat::R16G16Sint => 0x47,
            VertexFormat::R32Sfloat => 0x4a,
            VertexFormat::R32Uint => 0x4b,
            VertexFormat::R32Sint => 0x4c,
            VertexFormat::R16G16B16A16Unorm => 0x60,
            VertexFormat::R16G16B16A16Snorm => 0x61,
            VertexFormat::R16G16B16A16Sfloat => 0x62,
            VertexFormat::R16G16B16A16Uint => 0x63,
            VertexFormat::R16G16B16A16Sint => 0x64,
            VertexFormat::R32G32Sfloat => 0x67,
            VertexFormat::R32G32Uint => 0x68,
            VertexFormat::R32G32Sint => 0x69,
            VertexFormat::R32G32B32Uint => 0x72,
            VertexFormat::R32G32B32Sint => 0x73,
            VertexFormat::R32G32B32Sfloat => 0x74,
            VertexFormat::R32G32B32A32Sfloat => 0x82,
            VertexFormat::R32G32B32A32Uint => 0x83,
            VertexFormat::R32G32B32A32Sint => 0x84,
        }
    }

    pub fn swap(self) -> u32 {
        match self {
            VertexFormat::B8G8R8A8Unorm => COLOR_SWAP_WXYZ,
            _ => COLOR_SWAP_WZYX,
        }
    }

    pub fn is_integer(self) -> bool {
        matches!(
            self,
            VertexFormat::R8Uint
                | VertexFormat::R8Sint
                | VertexFormat::R8G8Uint
                | VertexFormat::R8G8Sint
                | VertexFormat::R8G8B8A8Uint
                | VertexFormat::R8G8B8A8Sint
                | VertexFormat::A2B10G10R10Uint
                | VertexFormat::R16Uint
                | VertexFormat::R16Sint
                | VertexFormat::R16G16Uint
                | VertexFormat::R16G16Sint
                | VertexFormat::R16G16B16A16Uint
                | VertexFormat::R16G16B16A16Sint
                | VertexFormat::R32Uint
                | VertexFormat::R32Sint
                | VertexFormat::R32G32Uint
                | VertexFormat::R32G32Sint
                | VertexFormat::R32G32B32Uint
                | VertexFormat::R32G32B32Sint
                | VertexFormat::R32G32B32A32Uint
                | VertexFormat::R32G32B32A32Sint
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: VertexFormat,
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundVertexBuffer {
    pub binding: u32,
    pub addr: u64,
    pub size: u64,
    pub stride: u32,
    pub instanced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorFormat {
    Rgba8Unorm,
    Rgba8Uint,
    Rgba8Sint,
    R8Unorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Uint,
    Rg8Sint,
    B4g4r4a4Unorm,
    R5g6b5Unorm,
    A1r5g5b5Unorm,
    A2b10g10r10Unorm,
    A2b10g10r10Uint,
    R16Sfloat,
    R16Uint,
    R16Sint,
    Rg16Sfloat,
    Rg16Uint,
    Rg16Sint,
    Rgba16Sfloat,
    Rgba16Uint,
    Rgba16Sint,
    R32Sfloat,
    R32Uint,
    R32Sint,
    Rg32Sfloat,
    Rg32Uint,
    Rg32Sint,
    Rgba32Sfloat,
    Rgba32Uint,
    Rgba32Sint,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
}

impl ColorFormat {
    fn rb5(self) -> u32 {
        match self {
            Self::R8Unorm => 0x03,
            Self::R8Uint => 0x05,
            Self::R8Sint => 0x06,
            Self::B4g4r4a4Unorm => 0x08,
            Self::A1r5g5b5Unorm => 0x0a,
            Self::R5g6b5Unorm => 0x0e,
            Self::Rg8Unorm => 0x0f,
            Self::Rg8Uint => 0x11,
            Self::Rg8Sint => 0x12,
            Self::R16Sfloat => 0x17,
            Self::R16Uint => 0x18,
            Self::R16Sint => 0x19,
            Self::Rgba8Uint => 0x33,
            Self::Rgba8Sint => 0x34,
            Self::A2b10g10r10Unorm => 0x36,
            Self::A2b10g10r10Uint => 0x3a,
            Self::Rg16Sfloat => 0x45,
            Self::Rg16Uint => 0x46,
            Self::Rg16Sint => 0x47,
            Self::R32Sfloat => 0x4a,
            Self::R32Uint => 0x4b,
            Self::R32Sint => 0x4c,
            Self::Rgba16Sfloat => 0x62,
            Self::Rgba16Uint => 0x63,
            Self::Rgba16Sint => 0x64,
            Self::Rg32Sfloat => 0x67,
            Self::Rg32Uint => 0x68,
            Self::Rg32Sint => 0x69,
            Self::Rgba32Sfloat => 0x82,
            Self::Rgba32Uint => 0x83,
            Self::Rgba32Sint => 0x84,
            _ => RB5_R8G8B8A8_UNORM,
        }
    }

    fn fragment_integer_flags(self) -> u32 {
        match self {
            Self::R8Uint
            | Self::Rg8Uint
            | Self::Rgba8Uint
            | Self::A2b10g10r10Uint
            | Self::R16Uint
            | Self::Rg16Uint
            | Self::Rgba16Uint
            | Self::R32Uint
            | Self::Rg32Uint
            | Self::Rgba32Uint => A5XX_SP_FS_MRT_REG_COLOR_UINT,
            Self::R8Sint
            | Self::Rg8Sint
            | Self::Rgba8Sint
            | Self::R16Sint
            | Self::Rg16Sint
            | Self::Rgba16Sint
            | Self::R32Sint
            | Self::Rg32Sint
            | Self::Rgba32Sint => A5XX_SP_FS_MRT_REG_COLOR_SINT,
            _ => 0,
        }
    }

    fn swap(self) -> u32 {
        match self {
            ColorFormat::Bgra8Unorm
            | ColorFormat::Bgra8Srgb
            | ColorFormat::R5g6b5Unorm
            | ColorFormat::A1r5g5b5Unorm => COLOR_SWAP_WXYZ,
            ColorFormat::B4g4r4a4Unorm => COLOR_SWAP_ZYXW,
            _ => COLOR_SWAP_WZYX,
        }
    }

    fn srgb(self) -> bool {
        matches!(self, ColorFormat::Rgba8Srgb | ColorFormat::Bgra8Srgb)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendEquation {
    pub src_factor: u32,
    pub dst_factor: u32,
    pub op: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendState {
    pub enabled: bool,
    pub color: BlendEquation,
    pub alpha: BlendEquation,
}

/// `maxColorAttachments`.
pub const MAX_COLOR_TARGETS: usize = 4;

/// The blend state of the pipeline for one color attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorOutput {
    pub write_mask: u32,
    pub blend: BlendState,
}

impl Default for ColorOutput {
    fn default() -> Self {
        Self { write_mask: 0xf, blend: BlendState::default() }
    }
}

/// One color attachment of a draw.
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget {
    pub addr: u64,
    pub pitch: u32,
    pub format: ColorFormat,
    pub output: ColorOutput,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scissor {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexType {
    U16,
    U32,
}

impl IndexType {
    fn restart_index(self) -> u32 {
        match self {
            Self::U16 => 0xffff,
            Self::U32 => 0xffff_ffff,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedDraw {
    /// Absolute GPU address of the first index to fetch.
    pub addr: u64,
    pub index_type: IndexType,
    pub index_count: u32,
    pub max_indices: u32,
    pub base_vertex: i32,
    /// The largest value of the index type starts a new primitive.
    pub restart: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawParameters {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
    pub indexed: Option<IndexedDraw>,
}

/// A depth target bound for the draw (sysmem path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthTarget {
    pub addr: u64,
    pub pitch: u32,
    pub array_pitch: u32,
    pub format: DepthFormat,
}

/// Fixed-function depth state. `func` uses `VkCompareOp` numbering, which
/// matches the A5xx `adreno_compare_func` enum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthState {
    pub test: bool,
    pub write: bool,
    pub func: u32,
}

/// Compare and stencil operations use the Vulkan/A5xx enum encodings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilFaceState {
    pub compare: u32,
    pub fail: u32,
    pub pass: u32,
    pub depth_fail: u32,
    pub reference: u32,
    pub compare_mask: u32,
    pub write_mask: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthBias {
    pub enabled: bool,
    /// In units of the smallest difference that the depth format can have.
    pub constant: f32,
    /// The limit of the bias, or 0 for no limit.
    pub clamp: f32,
    pub slope: f32,
}

impl DepthBias {
    /// The bias for a draw: `self` has the values of the command buffer.
    pub fn for_pipeline(self, pipeline: Self, dynamic: bool) -> Self {
        if dynamic { Self { enabled: pipeline.enabled, ..self } } else { pipeline }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilState {
    pub enabled: bool,
    pub front: StencilFaceState,
    pub back: StencilFaceState,
}

fn emit_stencil_state(b: &mut Pm4Builder, stencil: StencilState) -> Result<(), Pm4Error> {
    let control = if stencil.enabled {
        let front = stencil.front;
        let back = stencil.back;
        A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE
            | A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF
            | A5XX_RB_STENCIL_CONTROL_STENCIL_READ
            | field(front.compare, A5XX_RB_STENCIL_CONTROL_FUNC__SHIFT, A5XX_RB_STENCIL_CONTROL_FUNC__MASK)
            | field(front.fail, A5XX_RB_STENCIL_CONTROL_FAIL__SHIFT, A5XX_RB_STENCIL_CONTROL_FAIL__MASK)
            | field(front.pass, A5XX_RB_STENCIL_CONTROL_ZPASS__SHIFT, A5XX_RB_STENCIL_CONTROL_ZPASS__MASK)
            | field(front.depth_fail, A5XX_RB_STENCIL_CONTROL_ZFAIL__SHIFT, A5XX_RB_STENCIL_CONTROL_ZFAIL__MASK)
            | field(back.compare, A5XX_RB_STENCIL_CONTROL_FUNC_BF__SHIFT, A5XX_RB_STENCIL_CONTROL_FUNC_BF__MASK)
            | field(back.fail, A5XX_RB_STENCIL_CONTROL_FAIL_BF__SHIFT, A5XX_RB_STENCIL_CONTROL_FAIL_BF__MASK)
            | field(back.pass, A5XX_RB_STENCIL_CONTROL_ZPASS_BF__SHIFT, A5XX_RB_STENCIL_CONTROL_ZPASS_BF__MASK)
            | field(back.depth_fail, A5XX_RB_STENCIL_CONTROL_ZFAIL_BF__SHIFT, A5XX_RB_STENCIL_CONTROL_ZFAIL_BF__MASK)
    } else {
        0
    };
    emit_reg(b, REG_A5XX_RB_STENCIL_CONTROL, control)?;
    let refmask = |face: StencilFaceState| {
        (face.reference & 0xff) | ((face.compare_mask & 0xff) << 8) | ((face.write_mask & 0xff) << 16)
    };
    if stencil.enabled {
        b.emit_pkt4(REG_A5XX_RB_STENCILREFMASK, &[refmask(stencil.front), refmask(stencil.back)])?;
    }
    Ok(())
}

/// The part of the multisample state that selects the samples to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage {
    /// The fixed mask of the pipeline. The shader can clear more bits.
    pub sample_mask: u16,
    pub alpha_to_coverage: bool,
}

impl Default for Coverage {
    fn default() -> Self {
        Self { sample_mask: 0xffff, alpha_to_coverage: false }
    }
}

#[derive(Clone, Debug)]
pub struct GraphicsJob<'a> {
    pub vs: &'a CompiledShader,
    pub fs: &'a CompiledShader,
    pub vs_code: u64,
    pub fs_code: u64,
    pub vs_ubos: &'a [UboUpload],
    pub fs_ubos: &'a [UboUpload],
    pub vs_ubo_ptrs: &'a [u64],
    pub fs_ubo_ptrs: &'a [u64],
    pub vs_textures: &'a [[u32; 12]],
    pub fs_textures: &'a [[u32; 12]],
    pub vs_samplers: &'a [[u32; 4]],
    pub fs_samplers: &'a [[u32; 4]],
    pub vertex_buffers: &'a [BoundVertexBuffer],
    pub attributes: &'a [VertexAttribute],
    pub topology: u32,
    pub cull_front: bool,
    pub cull_back: bool,
    pub front_cw: bool,
    pub coverage: Coverage,
    pub viewport: Viewport,
    pub scissor: Scissor,
    pub blend_constants: [f32; 4],
    /// One for each fragment output location. An unused attachment is `None`.
    pub color_targets: &'a [Option<ColorTarget>],
    pub render_width: u32,
    pub render_height: u32,
    pub samples: u32,
    pub depth_target: Option<DepthTarget>,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub depth_bias: DepthBias,
    pub draw: DrawParameters,
}

#[derive(Clone, Copy, Debug)]
struct LinkVar {
    regid: u32,
    compmask: u32,
    loc: u32,
}

struct Linkage {
    vars: Vec<LinkVar>,
    varmask: [u32; 4],
    max_loc: u32,
    pos_loc: u32,
    psize_loc: u32,
}

fn field(value: u32, shift: u32, mask: u32) -> u32 {
    (value << shift) & mask
}

fn bit(value: bool, mask: u32) -> u32 {
    if value { mask } else { 0 }
}

fn sysval_regid(shader: &CompiledShader, slot: u32) -> u32 {
    shader
        .inputs
        .iter()
        .find(|input| input.flags & 1 != 0 && input.slot == slot)
        .map(|input| input.regid)
        .unwrap_or(INVALID_REG)
}

fn emit_reg(b: &mut Pm4Builder, reg: u32, value: u32) -> Result<(), Pm4Error> {
    b.emit_pkt4(reg, &[value])
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let mantissa = (mantissa | 0x0080_0000) >> (1 - exp);
        return sign | ((mantissa + 0x1000) >> 13) as u16;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((exp as u32) << 10) as u16 | ((mantissa + 0x1000) >> 13) as u16
}

fn last_bit(mask: u32) -> u32 {
    if mask == 0 {
        0
    } else {
        32 - mask.leading_zeros()
    }
}

fn mark_var(varmask: &mut [u32; 4], loc: u32, bits: u32) {
    for j in 0..bits {
        let bit_index = loc + j;
        varmask[(bit_index / 32) as usize] |= 1u32 << (bit_index % 32);
    }
}

/// Whether a vertex shader writes `gl_Position`.
pub fn writes_position(vs: &CompiledShader) -> bool {
    vs.pos_regid != INVALID_REG && vs.pos_regid != 0x3f00
}

fn build_linkage(vs: &CompiledShader, fs: &CompiledShader) -> Result<Linkage, Pm4Error> {
    let mut vars = Vec::new();
    let mut varmask = [0u32; 4];
    let mut max_loc = 0u32;

    for input in &fs.inputs {
        if input.flags & 1 != 0 || input.flags & 2 == 0 || input.compmask == 0 {
            continue;
        }
        let bits = last_bit(input.compmask);
        let loc = input.inloc;
        let out_regid = vs
            .outputs
            .iter()
            .find(|o| o.slot == input.slot)
            .map(|o| o.regid)
            .unwrap_or(INVALID_REG);
        if out_regid != INVALID_REG {
            vars.push(LinkVar {
                regid: out_regid,
                compmask: input.compmask,
                loc,
            });
        }
        mark_var(&mut varmask, loc, bits);
        max_loc = max_loc.max(loc.saturating_add(bits));
    }

    if !writes_position(vs) {
        return Err(Pm4Error("vertex shader does not write a position".into()));
    }
    let pos_loc = max_loc;
    vars.push(LinkVar { regid: vs.pos_regid, compmask: 0xf, loc: pos_loc });
    mark_var(&mut varmask, pos_loc, 4);
    max_loc = max_loc.saturating_add(4);

    let psize_loc = if vs.psize_regid != INVALID_REG && vs.psize_regid != 0x3f00 {
        let loc = max_loc;
        vars.push(LinkVar { regid: vs.psize_regid, compmask: 0x1, loc });
        mark_var(&mut varmask, loc, 1);
        max_loc = max_loc.saturating_add(1);
        loc
    } else {
        0xff
    };

    if max_loc > 64 {
        return Err(Pm4Error("vertex shader outputs exceed VPC capacity".into()));
    }
    Ok(Linkage { vars, varmask, max_loc, pos_loc, psize_loc })
}

fn emit_load_shader(
    b: &mut Pm4Builder,
    block: u32,
    addr: u64,
    units: u32,
) -> Result<(), Pm4Error> {
    if units == 0 {
        return Ok(());
    }
    b.emit_pkt7(
        CP_LOAD_STATE4,
        &[
            ((SS4_INDIRECT & 3) << 16)
                | ((block & 0xf) << 18)
                | ((units & 0x3ff) << 22),
            (addr as u32) | ST4_SHADER,
            (addr >> 32) as u32,
        ],
    )
}

fn emit_const_user(
    b: &mut Pm4Builder,
    block: u32,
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
            | ((block & 0xf) << 18)
            | ((units & 0x3ff) << 22),
    );
    payload.push(ST4_CONSTANTS);
    payload.push(0);
    payload.extend_from_slice(values);
    b.emit_pkt7(CP_LOAD_STATE4, &payload)
}

fn emit_stage_consts(
    b: &mut Pm4Builder,
    block: u32,
    shader: &CompiledShader,
    ubos: &[UboUpload],
    ubo_ptrs: &[u64],
) -> Result<(), Pm4Error> {
    for upload in ubos {
        emit_ubo_upload(b, block, upload)?;
    }
    if !ubo_ptrs.is_empty() && shader.ubo_ptrs_size_vec4 != 0 {
        let units = ubo_ptrs.len().div_ceil(2) as u32;
        if units > shader.ubo_ptrs_size_vec4
            || shader.ubo_ptrs_offset_vec4.checked_add(units).is_none_or(|end| end > shader.constlen)
        {
            return Err(Pm4Error("graphics UBO pointer table exceeds shader constant allocation".into()));
        }
        let mut payload = Vec::with_capacity(3 + units as usize * 4);
        payload.push(
            (shader.ubo_ptrs_offset_vec4 & 0x3fff)
                | ((SS4_DIRECT & 0x3) << 16)
                | ((block & 0xf) << 18)
                | ((units & 0x3ff) << 22),
        );
        payload.push(ST4_CONSTANTS);
        payload.push(0);
        for ptr in ubo_ptrs {
            payload.push(*ptr as u32);
            payload.push((*ptr >> 32) as u32);
        }
        if ubo_ptrs.len() % 2 != 0 {
            payload.push(0xffff_ffff);
            payload.push(0xffff_ffff);
        }
        b.emit_pkt7(CP_LOAD_STATE4, &payload)?;
    }
    if !shader.const_values.is_empty() {
        let base = shader.const_base_vec4;
        let count = shader.const_values.len() as u32;
        let size = (count.div_ceil(4) + base)
            .min(shader.constlen)
            .saturating_sub(base);
        if size > 0 {
            let dwords = size * 4;
            let mut values = Vec::with_capacity(dwords as usize);
            for i in 0..dwords as usize {
                values.push(shader.const_values.get(i).copied().unwrap_or(0));
            }
            emit_const_user(b, block, base, &values)?;
        }
    }
    Ok(())
}

fn emit_vs_driver_params(
    b: &mut Pm4Builder,
    shader: &CompiledShader,
    draw: &DrawParameters,
) -> Result<(), Pm4Error> {
    // ir3_driver_params_vs: draw_id, vtxid_base, instid_base, vtxcnt_max,
    // is_indexed_draw, view_index, ucp[8][4].  gl_VertexIndex is lowered to
    // the hardware vertex id (zero based) plus vtxid_base.
    if shader.num_driver_params == 0
        || shader.driver_params_size_vec4 == 0
        || shader.driver_params_offset_vec4 >= shader.constlen
    {
        return Ok(());
    }
    let available = shader.constlen.saturating_sub(shader.driver_params_offset_vec4) * 4;
    let needed = shader.num_driver_params.min(available);
    if needed == 0 {
        return Ok(());
    }
    let size = needed.div_ceil(4) * 4;
    let mut params = vec![0u32; size.min(available) as usize];
    let (vtxid_base, indexed) = match draw.indexed {
        Some(indexed) => (indexed.base_vertex as u32, true),
        None => (draw.first_vertex, false),
    };
    if let Some(v) = params.get_mut(1) {
        *v = vtxid_base;
    }
    if let Some(v) = params.get_mut(2) {
        *v = draw.first_instance;
    }
    if let Some(v) = params.get_mut(4) {
        *v = if indexed { 0xffff_ffff } else { 0 };
    }
    emit_const_user(b, SB4_VS_SHADER, shader.driver_params_offset_vec4, &params)
}

fn emit_stage_textures(
    b: &mut Pm4Builder,
    block: u32,
    count_reg: u32,
    textures: &[[u32; 12]],
    samplers: &[[u32; 4]],
) -> Result<(), Pm4Error> {
    if !samplers.is_empty() {
        let mut payload = Vec::with_capacity(3 + samplers.len() * 4);
        payload.push(
            ((SS4_DIRECT & 0x3) << 16)
                | ((block & 0xf) << 18)
                | ((samplers.len() as u32 & 0x3ff) << 22),
        );
        payload.push(ST4_SHADER);
        payload.push(0);
        for words in samplers {
            payload.extend_from_slice(words);
        }
        b.emit_pkt7(CP_LOAD_STATE4, &payload)?;
    }
    if !textures.is_empty() {
        let mut payload = Vec::with_capacity(3 + textures.len() * 12);
        payload.push(
            ((SS4_DIRECT & 0x3) << 16)
                | ((block & 0xf) << 18)
                | ((textures.len() as u32 & 0x3ff) << 22),
        );
        payload.push(ST4_CONSTANTS);
        payload.push(0);
        for words in textures {
            payload.extend_from_slice(words);
        }
        b.emit_pkt7(CP_LOAD_STATE4, &payload)?;
    }
    let count = textures.len().max(samplers.len()) as u32;
    emit_reg(b, count_reg, count)
}

/// The buffer registers of one color target, zero for an unused attachment.
fn emit_color_buffer(b: &mut Pm4Builder, index: u32, target: Option<&ColorTarget>, height: u32) -> Result<(), Pm4Error> {
    let (buffer, shader) = match target {
        Some(target) => {
            let format = target.format;
            (
                [
                    field(format.rb5(), A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT__SHIFT, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT__MASK)
                        | field(TILE5_LINEAR, A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE__SHIFT, A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE__MASK)
                        | field(format.swap(), A5XX_RB_MRT_BUF_INFO_COLOR_SWAP__SHIFT, A5XX_RB_MRT_BUF_INFO_COLOR_SWAP__MASK)
                        | bit(format.srgb(), A5XX_RB_MRT_BUF_INFO_COLOR_SRGB),
                    target.pitch >> 6,
                    target.pitch.saturating_mul(height) >> 6,
                    target.addr as u32,
                    (target.addr >> 32) as u32,
                ],
                field(format.rb5(), A5XX_SP_FS_MRT_REG_COLOR_FORMAT__SHIFT, A5XX_SP_FS_MRT_REG_COLOR_FORMAT__MASK)
                    | format.fragment_integer_flags()
                    | bit(format.srgb(), A5XX_SP_FS_MRT_REG_COLOR_SRGB),
            )
        }
        None => ([0; 5], 0),
    };
    b.emit_pkt4(0xe152 + index * 7, &buffer)?; // REG_A5XX_RB_MRT_BUF_INFO(i)
    emit_reg(b, 0xe5d3 + index, shader)?; // REG_A5XX_SP_FS_MRT_REG(i)
    b.emit_pkt4(0xe243 + index * 4, &[0, 0, 0, 0]) // RB_MRT_FLAG_BUFFER(i), no UBWC
}

/// `RB_MRT_CONTROL` and `RB_MRT_BLEND_CONTROL` of one color target.
fn color_target_control(target: Option<&ColorTarget>, written: bool) -> [u32; 2] {
    let Some(target) = target else { return [0, 0] };
    let ColorOutput { write_mask, blend } = target.output;
    // An output that the shader does not have must not change the attachment.
    let components = if written { write_mask & 0xf } else { 0 };
    let mut control = field(ROP_COPY, A5XX_RB_MRT_CONTROL_ROP_CODE__SHIFT, A5XX_RB_MRT_CONTROL_ROP_CODE__MASK)
        | field(components, A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__SHIFT, A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK);
    if !blend.enabled {
        return [control, 0];
    }
    control |= A5XX_RB_MRT_CONTROL_BLEND | A5XX_RB_MRT_CONTROL_BLEND2;
    let factors = field(blend.color.src_factor, A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR__MASK)
        | field(blend.color.op, A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE__MASK)
        | field(blend.color.dst_factor, A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR__MASK)
        | field(blend.alpha.src_factor, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR__MASK)
        | field(blend.alpha.op, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE__MASK)
        | field(blend.alpha.dst_factor, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR__SHIFT, A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR__MASK);
    [control, factors]
}

/// The register of a fragment output location, with `HALF_REG_ID` if it is a
/// half register.
fn color_output_regid(fs: &CompiledShader, location: u32) -> u32 {
    if location == 0 {
        return fs.color0_regid;
    }
    fs.outputs.iter()
        .find(|output| output.slot == FRAG_RESULT_DATA0 + location)
        .map_or(INVALID_REG, |output| output.regid | if output.flags & 1 != 0 { HALF_REG_ID } else { 0 })
}

/// Alpha-to-coverage uses the alpha of location 0, also when that location has
/// no attachment. The hardware sees no alpha if block 0 is empty, so the block
/// gets the first used target or the depth buffer, with all writes off.
fn target_for_alpha(targets: &[Option<ColorTarget>], depth: Option<DepthTarget>) -> Option<ColorTarget> {
    let output = ColorOutput { write_mask: 0, blend: BlendState::default() };
    match targets.iter().flatten().next() {
        Some(target) => Some(ColorTarget { output, ..*target }),
        None => depth.map(|depth| ColorTarget {
            addr: depth.addr,
            pitch: depth.pitch,
            // Not larger than a depth texel, so the block stays in the buffer.
            format: if depth.format == DepthFormat::D16Unorm { ColorFormat::Rg8Unorm } else { ColorFormat::Rgba8Unorm },
            output,
        }),
    }
}

fn emit_framebuffer(
    b: &mut Pm4Builder,
    targets: &[Option<ColorTarget>],
    width: u32,
    height: u32,
    samples: u32,
    depth: Option<DepthTarget>,
) -> Result<(), Pm4Error> {
    // Without a target, block 0 is zero (Mesa fd5_gmem.c::emit_mrt). The
    // hardware does not use the blocks after the number of targets.
    for index in 0..targets.len().max(1) {
        emit_color_buffer(b, index as u32, targets.get(index).and_then(Option::as_ref), height)?;
    }

    if let Some(depth) = depth {
        let info = field(
            depth.format as u32,
            A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT__SHIFT,
            A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT__MASK,
        );
        b.emit_pkt4(
            REG_A5XX_RB_DEPTH_BUFFER_INFO,
            &[
                info,
                depth.addr as u32,
                (depth.addr >> 32) as u32,
                depth.pitch >> 6,
                depth.array_pitch >> 6,
            ],
        )?;
        emit_reg(b, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, info)?;
    } else {
        b.emit_pkt4(REG_A5XX_RB_DEPTH_BUFFER_INFO, &[0, 0, 0, 0, 0])?;
        emit_reg(b, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO, 0)?;
    }
    b.emit_pkt4(0xe1b7, &[0, 0, 0])?; // RB_DEPTH_FLAG_BUFFER_BASE
    emit_reg(b, REG_A5XX_RB_STENCIL_INFO, 0)?;

    let msaa = match samples {
        2 => 1,
        4 => 2,
        _ => 0,
    };
    let msaa_disable = u32::from(samples <= 1) * A5XX_TPL1_TP_DEST_MSAA_CNTL_MSAA_DISABLE;
    b.emit_pkt4(
        REG_A5XX_TPL1_TP_RAS_MSAA_CNTL,
        &[msaa, msaa | msaa_disable],
    )?;
    b.emit_pkt4(
        REG_A5XX_RB_RAS_MSAA_CNTL,
        &[msaa, msaa | A5XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE * u32::from(samples <= 1)],
    )?;
    b.emit_pkt4(
        REG_A5XX_GRAS_SC_RAS_MSAA_CNTL,
        &[msaa, msaa | A5XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE * u32::from(samples <= 1)],
    )?;

    let x1 = width.saturating_sub(1);
    let y1 = height.saturating_sub(1);
    b.emit_pkt4(
        REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL,
        &[
            0,
            field(x1, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X__SHIFT, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X__MASK)
                | field(y1, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y__SHIFT, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y__MASK),
        ],
    )?;
    b.emit_pkt4(
        REG_A5XX_RB_RESOLVE_CNTL_1,
        &[
            0,
            field(x1, A5XX_RB_RESOLVE_CNTL_2_X__SHIFT, A5XX_RB_RESOLVE_CNTL_2_X__MASK)
                | field(y1, A5XX_RB_RESOLVE_CNTL_2_Y__SHIFT, A5XX_RB_RESOLVE_CNTL_2_Y__MASK),
        ],
    )?;
    emit_reg(b, REG_A5XX_RB_WINDOW_OFFSET, 0)?;
    emit_reg(b, REG_A5XX_VPC_SO_OVERRIDE, 0)?;
    Ok(())
}

fn emit_vs_fs_program(
    b: &mut Pm4Builder,
    vs: &CompiledShader,
    fs: &CompiledShader,
    vs_code: u64,
    fs_code: u64,
    private_addrs: [u64; 2],
    linkage: &Linkage,
    mrt_count: u32,
) -> Result<(), Pm4Error> {
    let vs_constlen = (vs.constlen + 3) / 4;
    let fs_constlen = (fs.constlen + 3) / 4;
    // A5xx shares 64 instruction blocks between graphics stages. A zero
    // cached length selects external instruction fetch via SP_*_OBJ_START.
    // Keep the fragment shader resident when only one stage fits, as fd5 does.
    const CACHE_BLOCKS: u32 = 64;
    let (vs_instrlen, fs_instrlen) = if vs.instrlen + fs.instrlen <= CACHE_BLOCKS {
        (vs.instrlen, fs.instrlen)
    } else if fs.instrlen < CACHE_BLOCKS {
        (0, fs.instrlen)
    } else if vs.instrlen < CACHE_BLOCKS {
        (vs.instrlen, 0)
    } else {
        (0, 0)
    };
    let vs_instroff = 0;
    let fs_instroff = CACHE_BLOCKS - fs_instrlen;

    // HLSQ/SP stage configuration.
    b.emit_pkt4(
        REG_A5XX_HLSQ_VS_CONFIG,
        &[
            field(0, A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET__SHIFT, A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET__MASK)
                | field(vs_instroff, A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET__SHIFT, A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET__MASK)
                | A5XX_HLSQ_VS_CONFIG_ENABLED,
            field(vs_constlen, A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET__SHIFT, A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET__MASK)
                | field(fs_instroff, A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET__SHIFT, A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET__MASK)
                | A5XX_HLSQ_FS_CONFIG_ENABLED,
            0,
            0,
            0,
        ],
    )?;
    emit_reg(b, REG_A5XX_HLSQ_CS_CONFIG, 0)?;
    b.emit_pkt4(
        REG_A5XX_HLSQ_VS_CNTL,
        &[
            field(vs_instrlen, A5XX_HLSQ_VS_CNTL_INSTRLEN__SHIFT, A5XX_HLSQ_VS_CNTL_INSTRLEN__MASK)
                | bit(vs.has_ssbo, A5XX_HLSQ_VS_CNTL_SSBO_ENABLE),
            field(fs_instrlen, A5XX_HLSQ_FS_CNTL_INSTRLEN__SHIFT, A5XX_HLSQ_FS_CNTL_INSTRLEN__MASK)
                | bit(fs.has_ssbo, A5XX_HLSQ_FS_CNTL_SSBO_ENABLE),
            0,
            0,
            0,
        ],
    )?;
    b.emit_pkt4(
        REG_A5XX_SP_VS_CONFIG,
        &[
            field(0, A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET__SHIFT, A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET__MASK)
                | field(vs_instroff, A5XX_SP_VS_CONFIG_SHADEROBJOFFSET__SHIFT, A5XX_SP_VS_CONFIG_SHADEROBJOFFSET__MASK)
                | A5XX_SP_VS_CONFIG_ENABLED,
            field(vs_constlen, A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET__SHIFT, A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET__MASK)
                | field(fs_instroff, A5XX_SP_FS_CONFIG_SHADEROBJOFFSET__SHIFT, A5XX_SP_FS_CONFIG_SHADEROBJOFFSET__MASK)
                | A5XX_SP_FS_CONFIG_ENABLED,
            0,
            0,
            0,
        ],
    )?;
    emit_reg(b, REG_A5XX_SP_CS_CONFIG, 0)?;

    b.emit_pkt4(REG_A5XX_HLSQ_VS_CONSTLEN, &[vs_constlen, vs_instrlen])?;
    b.emit_pkt4(REG_A5XX_HLSQ_FS_CONSTLEN, &[fs_constlen, fs_instrlen])?;
    b.emit_pkt4(REG_A5XX_HLSQ_HS_CONSTLEN, &[0, 0])?;
    b.emit_pkt4(REG_A5XX_HLSQ_DS_CONSTLEN, &[0, 0])?;
    b.emit_pkt4(REG_A5XX_HLSQ_GS_CONSTLEN, &[0, 0])?;
    b.emit_pkt4(REG_A5XX_HLSQ_CS_CONSTLEN, &[0, 0])?;

    let vs_regs = vs.max_reg.min(63) + 1;
    let vs_half = if vs.max_half_reg == u32::MAX { 0 } else { vs.max_half_reg.min(63) + 1 };
    let fs_regs = fs.max_reg.min(63) + 1;
    let fs_half = if fs.max_half_reg == u32::MAX { 0 } else { fs.max_half_reg.min(63) + 1 };

    emit_reg(
        b,
        REG_A5XX_SP_VS_CTRL_REG0,
        field(vs_half, A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT__SHIFT, A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT__MASK)
            | field(vs_regs, A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT__SHIFT, A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT__MASK)
            | bit(vs_instrlen != 0, A5XX_SP_VS_CTRL_REG0_BUFFER)
            | 0x2
            | field(vs.branchstack, A5XX_SP_VS_CTRL_REG0_BRANCHSTACK__SHIFT, A5XX_SP_VS_CTRL_REG0_BRANCHSTACK__MASK)
            | bit(vs.need_pixlod, A5XX_SP_VS_CTRL_REG0_PIXLODENABLE),
    )?;

    // VPC_VAR_DISABLE: one bit per varying component.  Enable every location
    // that the FS varying linkage uses plus the position/point-size slots.
    b.emit_pkt4(
        REG_VPC_VAR_DISABLE,
        &[!linkage.varmask[0], !linkage.varmask[1], !linkage.varmask[2], !linkage.varmask[3]],
    )?;

    // SP_VS_OUT maps VS registers into VPC output locations, two entries per
    // register (16 registers cover the 32+2 possible outputs).
    for chunk in 0..16usize {
        let mut value = 0u32;
        if let Some(a) = linkage.vars.get(chunk * 2) {
            value |= field(a.regid, A5XX_SP_VS_OUT_REG_A_REGID__SHIFT, A5XX_SP_VS_OUT_REG_A_REGID__MASK)
                | field(a.compmask, A5XX_SP_VS_OUT_REG_A_COMPMASK__SHIFT, A5XX_SP_VS_OUT_REG_A_COMPMASK__MASK);
        } else {
            value |= field(INVALID_REG, A5XX_SP_VS_OUT_REG_A_REGID__SHIFT, A5XX_SP_VS_OUT_REG_A_REGID__MASK);
        }
        if let Some(bvar) = linkage.vars.get(chunk * 2 + 1) {
            value |= field(bvar.regid, A5XX_SP_VS_OUT_REG_B_REGID__SHIFT, A5XX_SP_VS_OUT_REG_B_REGID__MASK)
                | field(bvar.compmask, A5XX_SP_VS_OUT_REG_B_COMPMASK__SHIFT, A5XX_SP_VS_OUT_REG_B_COMPMASK__MASK);
        } else {
            value |= field(INVALID_REG, A5XX_SP_VS_OUT_REG_B_REGID__SHIFT, A5XX_SP_VS_OUT_REG_B_REGID__MASK);
        }
        emit_reg(b, REG_SP_VS_OUT + chunk as u32, value)?;
    }
    for chunk in 0..8usize {
        let mut value = 0u32;
        for slot in 0..4usize {
            if let Some(var) = linkage.vars.get(chunk * 4 + slot) {
                let (shift, mask) = match slot {
                    0 => (A5XX_SP_VS_VPC_DST_REG_OUTLOC0__SHIFT, A5XX_SP_VS_VPC_DST_REG_OUTLOC0__MASK),
                    1 => (A5XX_SP_VS_VPC_DST_REG_OUTLOC1__SHIFT, A5XX_SP_VS_VPC_DST_REG_OUTLOC1__MASK),
                    2 => (A5XX_SP_VS_VPC_DST_REG_OUTLOC2__SHIFT, A5XX_SP_VS_VPC_DST_REG_OUTLOC2__MASK),
                    _ => (A5XX_SP_VS_VPC_DST_REG_OUTLOC3__SHIFT, A5XX_SP_VS_VPC_DST_REG_OUTLOC3__MASK),
                };
                value |= field(var.loc, shift, mask);
            }
        }
        emit_reg(b, REG_SP_VS_VPC_DST + chunk as u32, value)?;
    }

    emit_shader_object(b, REG_A5XX_SP_VS_OBJ_START, vs_code, vs.pvtmem_size, private_addrs[0])?;
    emit_load_shader(b, SB4_VS_SHADER, vs_code, vs_instrlen)?;
    emit_shader_object(b, 0xe5c3, fs_code, fs.pvtmem_size, private_addrs[1])?;
    emit_load_shader(b, SB4_FS_SHADER, fs_code, fs_instrlen)?;

    emit_reg(
        b,
        REG_A5XX_PC_PRIM_VTX_CNTL,
        bit(vs.writes_psize, A5XX_PC_PRIM_VTX_CNTL_PSIZE),
    )?;
    emit_reg(
        b,
        REG_A5XX_SP_PRIMITIVE_CNTL,
        field(linkage.vars.len() as u32, A5XX_SP_PRIMITIVE_CNTL_VSOUT__SHIFT, A5XX_SP_PRIMITIVE_CNTL_VSOUT__MASK),
    )?;
    emit_reg(
        b,
        REG_A5XX_VPC_CNTL_0,
        field(linkage.max_loc, A5XX_VPC_CNTL_0_STRIDE_IN_VPC__SHIFT, A5XX_VPC_CNTL_0_STRIDE_IN_VPC__MASK)
            | bit(fs.total_in > 0, A5XX_VPC_CNTL_0_VARYING)
            | 0x10000,
    )?;

    // Fragment system values. Mesa's ir3 shader metadata uses the
    // SYSTEM_VALUE_* numbers as input slots for sysval inputs; the barycentric
    // slots 59..65 drive the IJ register setup used by varying interpolation.
    let face_regid = sysval_regid(fs, 27);
    let sample_id_regid = sysval_regid(fs, 29);
    let sample_mask_regid = sysval_regid(fs, 32);
    let coord_regid = sysval_regid(fs, 19);
    let zwcoord_regid = if coord_regid != INVALID_REG { coord_regid + 2 } else { INVALID_REG };
    let mut ij_regid = [INVALID_REG; 7];
    for (i, regid) in ij_regid.iter_mut().enumerate() {
        *regid = sysval_regid(fs, 59 + i as u32);
    }

    let hlsq_control_2 =
        field(face_regid, A5XX_HLSQ_CONTROL_2_REG_FACEREGID__SHIFT, A5XX_HLSQ_CONTROL_2_REG_FACEREGID__MASK)
            | field(sample_id_regid, A5XX_HLSQ_CONTROL_2_REG_SAMPLEID__SHIFT, A5XX_HLSQ_CONTROL_2_REG_SAMPLEID__MASK)
            | field(sample_mask_regid, A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK__SHIFT, A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK__MASK)
            | field(ij_regid[3], A5XX_HLSQ_CONTROL_2_REG_CENTERRHW__SHIFT, A5XX_HLSQ_CONTROL_2_REG_CENTERRHW__MASK);
    let hlsq_control_3 =
        field(ij_regid[0], A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL__SHIFT, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL__MASK)
            | field(ij_regid[4], A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL__SHIFT, A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL__MASK)
            | field(ij_regid[2], A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID__SHIFT, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID__MASK)
            | field(ij_regid[5], A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID__SHIFT, A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID__MASK);
    let hlsq_control_4 =
        field(ij_regid[1], A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE__SHIFT, A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE__MASK)
            | field(ij_regid[6], A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE__SHIFT, A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE__MASK)
            | field(coord_regid, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID__SHIFT, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID__MASK)
            | field(zwcoord_regid, A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID__SHIFT, A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID__MASK);

    let fs_threadsize = if fs.double_threadsize {
        FOUR_QUADS
    } else {
        TWO_QUADS
    };
    b.emit_pkt4(
        REG_A5XX_HLSQ_CONTROL_0_REG,
        &[
            field(fs_threadsize, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE__SHIFT, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE__MASK)
                | field(TWO_QUADS, A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE__SHIFT, A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE__MASK)
                | 0x0000_0880,
            field(63, A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD__SHIFT, A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD__MASK),
            hlsq_control_2,
            hlsq_control_3,
            hlsq_control_4,
        ],
    )?;
    emit_reg(
        b,
        REG_A5XX_SP_FS_CTRL_REG0,
        bit(fs.total_in > 0, A5XX_SP_FS_CTRL_REG0_VARYING)
            | 0x40002
            | bit(fs_instrlen != 0, A5XX_SP_FS_CTRL_REG0_BUFFER)
            | field(fs_threadsize, A5XX_SP_FS_CTRL_REG0_THREADSIZE__SHIFT, A5XX_SP_FS_CTRL_REG0_THREADSIZE__MASK)
            | field(fs_half, A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT__SHIFT, A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT__MASK)
            | field(fs_regs, A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT__SHIFT, A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT__MASK)
            | field(fs.branchstack, A5XX_SP_FS_CTRL_REG0_BRANCHSTACK__SHIFT, A5XX_SP_FS_CTRL_REG0_BRANCHSTACK__MASK)
            | bit(fs.need_pixlod, A5XX_SP_FS_CTRL_REG0_PIXLODENABLE),
    )?;
    let mut fs_outputs = [field(INVALID_REG, A5XX_SP_FS_OUTPUT_REG_REGID__SHIFT, A5XX_SP_FS_OUTPUT_REG_REGID__MASK); 8];
    for (location, output) in fs_outputs.iter_mut().enumerate().take(mrt_count as usize) {
        let regid = color_output_regid(fs, location as u32);
        *output = field(regid, A5XX_SP_FS_OUTPUT_REG_REGID__SHIFT, A5XX_SP_FS_OUTPUT_REG_REGID__MASK)
            | bit(regid & HALF_REG_ID != 0, A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION);
    }
    b.emit_pkt4(0xe5cb, &fs_outputs)?; // SP_FS_OUTPUT_REG(0..7)
    emit_reg(
        b,
        REG_A5XX_VPC_PACK,
        field(linkage.pos_loc, A5XX_VPC_PACK_NUMNONPOSVAR__SHIFT, A5XX_VPC_PACK_NUMNONPOSVAR__MASK)
            | field(linkage.psize_loc, A5XX_VPC_PACK_PSIZELOC__SHIFT, A5XX_VPC_PACK_PSIZELOC__MASK),
    )?;
    emit_reg(b, REG_A5XX_HLSQ_UPDATE_CNTL, 0x020f_ffff)?;
    emit_reg(b, REG_A5XX_VPC_GS_SIV_CNTL, 0x0000_ffff)?;
    emit_reg(b, REG_A5XX_SP_SP_CNTL, 0x0000_0010)?;
    let mut gras_cntl = 0u32;
    if ij_regid[0] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_PERSP_PIXEL; }
    if ij_regid[2] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_PERSP_CENTROID; }
    if ij_regid[1] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_PERSP_SAMPLE; }
    if ij_regid[4] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL; }
    if ij_regid[5] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_LINEAR_CENTROID; }
    if ij_regid[6] != INVALID_REG { gras_cntl |= A5XX_GRAS_CNTL_IJ_LINEAR_SAMPLE; }
    if fs.fragcoord_compmask != 0 {
        gras_cntl |= field(
            fs.fragcoord_compmask,
            A5XX_GRAS_CNTL_COORD_MASK__SHIFT,
            A5XX_GRAS_CNTL_COORD_MASK__MASK,
        ) | A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL;
    }
    if fs.frag_face || ij_regid[3] != INVALID_REG || ij_regid[4] != INVALID_REG {
        gras_cntl |= A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL;
    }
    emit_reg(b, REG_A5XX_GRAS_CNTL, gras_cntl)?;
    let mut render_control1 = 0u32;
    if sample_mask_regid != INVALID_REG {
        render_control1 |= A5XX_RB_RENDER_CONTROL1_SAMPLEMASK;
    }
    if fs.frag_face {
        render_control1 |= A5XX_RB_RENDER_CONTROL1_FACENESS;
    }
    if sample_id_regid != INVALID_REG {
        render_control1 |= A5XX_RB_RENDER_CONTROL1_SAMPLEID;
    }
    if ij_regid[3] != INVALID_REG {
        render_control1 |= A5XX_RB_RENDER_CONTROL1_CENTERRHW;
    }
    b.emit_pkt4(REG_A5XX_RB_RENDER_CONTROL0, &[gras_cntl, render_control1])?;
    let output_regid = |slot| fs.outputs.iter()
        .find(|output| output.slot == slot)
        .map_or(INVALID_REG, |output| output.regid & 0xff);
    let posz_regid = if fs.writes_pos { output_regid(FRAG_RESULT_DEPTH) } else { INVALID_REG };
    let sample_mask_out = output_regid(FRAG_RESULT_SAMPLE_MASK);
    emit_reg(
        b,
        REG_A5XX_RB_FS_OUTPUT_CNTL,
        field(mrt_count, A5XX_RB_FS_OUTPUT_CNTL_MRT__SHIFT, A5XX_RB_FS_OUTPUT_CNTL_MRT__MASK)
            | bit(fs.writes_pos, A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_Z)
            | bit(sample_mask_out != INVALID_REG, A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK),
    )?;
    emit_reg(
        b,
        REG_A5XX_SP_FS_OUTPUT_CNTL,
        field(mrt_count, A5XX_SP_FS_OUTPUT_CNTL_MRT__SHIFT, A5XX_SP_FS_OUTPUT_CNTL_MRT__MASK)
            | field(posz_regid, A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID__SHIFT, A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID__MASK)
            | field(sample_mask_out, A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID__SHIFT, A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID__MASK),
    )?;
    let _ = (vs.color0_regid, fs.color0_regid, vs.vertex_id_regid);
    Ok(())
}

fn emit_varying_modes(
    b: &mut Pm4Builder,
    fs: &CompiledShader,
) -> Result<(), Pm4Error> {
    let mut interp = [0u32; 8];
    let mut replace = [0u32; 8];
    for input in &fs.inputs {
        if input.flags & 1 != 0 || input.flags & 2 == 0 {
            continue;
        }
        if input.slot == VARYING_SLOT_PNTC {
            // The rasterizer writes S and T of the point coordinate.
            let used = (0..2).filter(|comp| input.compmask & (1 << comp) != 0);
            for (loc, comp) in (input.inloc..128).zip(used) {
                replace[(loc / 16) as usize] |= (comp + 1) << ((loc % 16) * 2);
            }
            continue;
        }
        // Flat/raster-flat inputs use mode 1 per component; smooth inputs
        // keep mode 0 (perspective interpolation).
        if input.flags & (4 | 16) == 0 {
            continue;
        }
        let mut loc = input.inloc;
        for comp in 0..4u32 {
            if input.compmask & (1 << comp) != 0 {
                if loc < 128 {
                    interp[(loc / 16) as usize] |= 1 << ((loc % 16) * 2);
                }
                loc += 1;
            }
        }
    }
    b.emit_pkt4(REG_VPC_VARYING_INTERP, &interp)?;
    b.emit_pkt4(REG_VPC_VARYING_PS_REPL, &replace)?;
    Ok(())
}

fn vs_input_location(input: &ShaderInput) -> Option<u32> {
    if input.flags & 1 != 0 || input.compmask == 0 {
        return None;
    }
    if input.slot >= VERT_ATTRIB_GENERIC0 {
        Some(input.slot - VERT_ATTRIB_GENERIC0)
    } else {
        Some(input.slot)
    }
}

fn emit_vertex_buffers(
    b: &mut Pm4Builder,
    job: &GraphicsJob<'_>,
) -> Result<(), Pm4Error> {
    let mut fetch_index = 0u32;
    for input in &job.vs.inputs {
        let Some(location) = vs_input_location(input) else {
            continue;
        };
        let Some(attribute) = job
            .attributes
            .iter()
            .find(|a| a.location == location)
        else {
            continue;
        };
        let Some(buffer) = job
            .vertex_buffers
            .iter()
            .find(|v| v.binding == attribute.binding)
        else {
            continue;
        };
        if attribute.offset as u64 >= buffer.size {
            continue;
        }
        let addr = buffer.addr.saturating_add(attribute.offset as u64);
        let size = buffer.size.saturating_sub(attribute.offset as u64).min(u32::MAX as u64) as u32;
        b.emit_pkt4(
            0xe40a + fetch_index * 4, // VFD_FETCH[j], 4 regs per entry
            &[addr as u32, (addr >> 32) as u32, size, buffer.stride],
        )?;
        let decode = field(fetch_index, A5XX_VFD_DECODE_INSTR_IDX__SHIFT, A5XX_VFD_DECODE_INSTR_IDX__MASK)
            | field(attribute.format.vfmt(), A5XX_VFD_DECODE_INSTR_FORMAT__SHIFT, A5XX_VFD_DECODE_INSTR_FORMAT__MASK)
            | field(attribute.format.swap(), A5XX_VFD_DECODE_INSTR_SWAP__SHIFT, A5XX_VFD_DECODE_INSTR_SWAP__MASK)
            | bit(buffer.instanced, A5XX_VFD_DECODE_INSTR_INSTANCED)
            | A5XX_VFD_DECODE_INSTR_UNK30
            | bit(!attribute.format.is_integer(), A5XX_VFD_DECODE_INSTR_FLOAT);
        b.emit_pkt4(0xe48a + fetch_index * 2, &[decode, 1])?; // VFD_DECODE[j], 2 regs per entry
        emit_reg(
            b,
            0xe4ca + fetch_index, // VFD_DEST_CNTL[j]
            field(input.compmask, A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK__SHIFT, A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK__MASK)
                | field(input.regid, A5XX_VFD_DEST_CNTL_INSTR_REGID__SHIFT, A5XX_VFD_DEST_CNTL_INSTR_REGID__MASK),
        )?;
        fetch_index += 1;
        if fetch_index >= 32 {
            break;
        }
    }
    emit_reg(
        b,
        REG_A5XX_VFD_CONTROL_0,
        field(fetch_index, A5XX_VFD_CONTROL_0_VTXCNT__SHIFT, A5XX_VFD_CONTROL_0_VTXCNT__MASK),
    )?;
    Ok(())
}

/// Emit a complete sysmem 3D draw stream for a graphics pipeline.
pub fn emit_graphics(job: &GraphicsJob<'_>) -> Result<Vec<u32>, Pm4Error> {
    emit_graphics_with_cache(job, true)
}

/// Emit a graphics draw stream with optional color-cache invalidation.
///
/// The caller controls `PC_CCU_INVALIDATE_COLOR` through the hazard tracker:
/// it must not invalidate dirty CCU lines for the same render target. The UCHE
/// invalidation remains in the stream because clients write mapped buffers and
/// images directly without recording a transfer command.
pub fn emit_graphics_with_cache(
    job: &GraphicsJob<'_>,
    invalidate_color: bool,
) -> Result<Vec<u32>, Pm4Error> {
    emit_graphics_with_private_memory(job, invalidate_color, [0; 2])
}

pub fn emit_graphics_with_private_memory(
    job: &GraphicsJob<'_>,
    invalidate_color: bool,
    private_addrs: [u64; 2],
) -> Result<Vec<u32>, Pm4Error> {
    emit_graphics_with_query(job, invalidate_color, private_addrs, None)
}

/// Standard Vulkan border color table (6 entries x 128 bytes = 768 bytes),
/// matching Mesa 26.3.1 `src/gallium/drivers/freedreno/a5xx/fd5_emit.c`
/// `struct bcolor_entry`. Indexed by `VkBorderColor` (0..=5) via
/// `A5XX_TEX_SAMP_2_BCOLOR_OFFSET(index * 0x80)`.
pub const BORDER_COLOR_ENTRY_BYTES: usize = 0x80;
pub const STANDARD_BORDER_COLOR_COUNT: usize = 6;

pub fn standard_border_color_table() -> Vec<u32> {
    let mut table = vec![0u8; STANDARD_BORDER_COLOR_COUNT * BORDER_COLOR_ENTRY_BYTES];
    let write_entry = |buf: &mut [u8], is_int: bool, rgb_one: bool, a_one: bool| {
        let ch = [rgb_one, rgb_one, rgb_one, a_one];
        for (c, &one) in ch.iter().enumerate() {
            if is_int {
                let v32: u32 = u32::from(one);
                let v16: u16 = u16::from(one);
                let v8: u8 = u8::from(one);
                buf[c * 4..c * 4 + 4].copy_from_slice(&v32.to_le_bytes()); // fp32
                buf[0x10 + c * 2..0x10 + c * 2 + 2].copy_from_slice(&v16.to_le_bytes()); // ui16
                buf[0x18 + c * 2..0x18 + c * 2 + 2].copy_from_slice(&v16.to_le_bytes()); // si16
                buf[0x20 + c * 2..0x20 + c * 2 + 2].copy_from_slice(&v16.to_le_bytes()); // fp16
                buf[0x30 + c] = v8; // ui8
                buf[0x34 + c] = v8; // si8
            } else {
                let f32_bits: u32 = if one { 1.0f32.to_bits() } else { 0 };
                let u16_val: u16 = if one { 0xffff } else { 0 };
                let s16_val: i16 = if one { 0x7fff } else { 0 };
                let f16_val: u16 = if one { 0x3c00 } else { 0 };
                let u8_val: u8 = if one { 0xff } else { 0 };
                let s8_val: u8 = if one { 0x7f } else { 0 };
                buf[c * 4..c * 4 + 4].copy_from_slice(&f32_bits.to_le_bytes()); // fp32
                buf[0x10 + c * 2..0x10 + c * 2 + 2].copy_from_slice(&u16_val.to_le_bytes()); // ui16
                buf[0x18 + c * 2..0x18 + c * 2 + 2].copy_from_slice(&s16_val.to_le_bytes()); // si16
                buf[0x20 + c * 2..0x20 + c * 2 + 2].copy_from_slice(&f16_val.to_le_bytes()); // fp16
                buf[0x30 + c] = u8_val; // ui8
                buf[0x34 + c] = s8_val; // si8
                buf[0x40 + c * 2..0x40 + c * 2 + 2].copy_from_slice(&f16_val.to_le_bytes()); // srgb
            }
        }
        if is_int {
            let z24: u32 = u32::from(rgb_one);
            buf[0x3c..0x40].copy_from_slice(&z24.to_le_bytes());
        } else {
            let rgb565: u16 = if rgb_one { 0xffff } else { 0 };
            let rgb5a1: u16 = (if rgb_one { 0x7fff } else { 0 }) | (if a_one { 0x8000 } else { 0 });
            let rgba4: u16 = (if rgb_one { 0x0fff } else { 0 }) | (if a_one { 0xf000 } else { 0 });
            let rgb10a2: u32 = (if rgb_one { 0x3fff_ffff } else { 0 }) | (if a_one { 0xc000_0000 } else { 0 });
            let z24: u32 = if rgb_one { 0x00ff_ffff } else { 0 };
            buf[0x28..0x2a].copy_from_slice(&rgb565.to_le_bytes());
            buf[0x2a..0x2c].copy_from_slice(&rgb5a1.to_le_bytes());
            buf[0x2c..0x2e].copy_from_slice(&rgba4.to_le_bytes());
            buf[0x38..0x3c].copy_from_slice(&rgb10a2.to_le_bytes());
            buf[0x3c..0x40].copy_from_slice(&z24.to_le_bytes());
        }
    };
    // 0: FLOAT_TRANSPARENT_BLACK, 1: INT_TRANSPARENT_BLACK (all zeros)
    write_entry(&mut table[2 * BORDER_COLOR_ENTRY_BYTES..3 * BORDER_COLOR_ENTRY_BYTES], false, false, true);
    write_entry(&mut table[3 * BORDER_COLOR_ENTRY_BYTES..4 * BORDER_COLOR_ENTRY_BYTES], true, false, true);
    write_entry(&mut table[4 * BORDER_COLOR_ENTRY_BYTES..5 * BORDER_COLOR_ENTRY_BYTES], false, true, true);
    write_entry(&mut table[5 * BORDER_COLOR_ENTRY_BYTES..6 * BORDER_COLOR_ENTRY_BYTES], true, true, true);
    table
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Emit a sysmem graphics draw, optionally bracketing it with A5xx `ZPASS_DONE`
/// sample-count snapshots at 16-byte-aligned `(start_addr, stop_addr)`.
pub fn emit_graphics_with_query(
    job: &GraphicsJob<'_>,
    invalidate_color: bool,
    private_addrs: [u64; 2],
    occlusion_query: Option<(u64, u64)>,
) -> Result<Vec<u32>, Pm4Error> {
    emit_graphics_with_query_and_border(job, invalidate_color, private_addrs, occlusion_query, 0)
}

/// Emit a sysmem graphics draw with optional occlusion query snapshots and
/// `TPL1_TP_BORDER_COLOR_BASE_ADDR` pointing to the 6-entry border-color table.
pub fn emit_graphics_with_query_and_border(
    job: &GraphicsJob<'_>,
    invalidate_color: bool,
    private_addrs: [u64; 2],
    occlusion_query: Option<(u64, u64)>,
    border_color_addr: u64,
) -> Result<Vec<u32>, Pm4Error> {
    if job.vs.num_ssbos != 0 || job.fs.num_ssbos != 0
        || job.vs.has_ssbo || job.fs.has_ssbo
        || job.vs.bindless_ibo || job.fs.bindless_ibo
    {
        return Err(Pm4Error("graphics shader still uses native IBO operations".into()));
    }
    if let Some((start_addr, stop_addr)) = occlusion_query {
        if start_addr == 0 || stop_addr == 0 || (start_addr & 0xf) != 0 || (stop_addr & 0xf) != 0 {
            return Err(Pm4Error(
                "RB_SAMPLE_COUNT_ADDR requires non-zero 16-byte aligned addresses".into(),
            ));
        }
    }
    let mut b = Pm4Builder::new();
    let linkage = build_linkage(job.vs, job.fs)?;
    let reset_lrz = settings::get().lrz_reset;

    // System-memory (BYPASS) render mode and A5xx mode controls.
    b.emit_pkt7(CP_SET_RENDER_MODE, &[1, 0, 0, 0, 0])?;
    b.emit_pkt4(0x0000_0e91, &[0, 0, 0, 0, 0x12])?; // UCHE_CACHE_INVALIDATE_MIN..INVALIDATE
    if invalidate_color {
        b.emit_pkt7(CP_EVENT_WRITE, &[25])?; // PC_CCU_INVALIDATE_COLOR
    }
    if job.depth_target.is_some() {
        b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_PC_CCU_INVALIDATE_DEPTH])?;
    }
    if reset_lrz {
        emit_lrz_reset(&mut b)?;
    }
    emit_reg(&mut b, REG_A5XX_RB_MODE_CNTL, 0x44)?;
    emit_reg(&mut b, REG_A5XX_RB_DBG_ECO_CNTL, 0x0010_0200)?;
    emit_reg(&mut b, REG_A5XX_VFD_MODE_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_PC_MODE_CNTL, 0x1f)?;
    emit_reg(&mut b, REG_A5XX_SP_MODE_CNTL, 0x1e)?;
    emit_reg(&mut b, REG_A5XX_SP_DBG_ECO_CNTL, 0x4000_0800)?;
    emit_reg(&mut b, REG_A5XX_TPL1_MODE_CNTL, 0x544)?;
    b.emit_pkt4(REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, &[0x80, 0])?;
    emit_reg(&mut b, REG_A5XX_VPC_DBG_ECO_CNTL, 0x0080_0400)?;
    emit_reg(&mut b, REG_A5XX_HLSQ_MODE_CNTL, 1)?;
    emit_reg(&mut b, REG_A5XX_VPC_MODE_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 0)?;
    emit_reg(&mut b, REG_A5XX_SP_FS_CONFIG_MAX_CONST, 0)?;
    emit_reg(&mut b, REG_A5XX_PC_RESTART_INDEX, 0xffff_ffff)?;
    // RB_CCU_CNTL = 0 lets the colour and depth CCU regions alias; at high GPU
    // clocks colour lines then land in the depth buffer and depth-dependent draws
    // fail intermittently (40% at 700 MHz). Bit 28 (Mesa's BYPASS value) breaks
    // A508 colour exactly, so use the vendor value without its high bits.
    // A5VK_CCU_CNTL=<hex> overrides it for bisecting.
    let ccu_cntl = settings::get().ccu_cntl;
    emit_reg(&mut b, REG_A5XX_RB_CCU_CNTL, ccu_cntl)?;
    emit_reg(
        &mut b,
        REG_A5XX_RB_CNTL,
        field(0, A5XX_RB_CNTL_WIDTH__SHIFT, A5XX_RB_CNTL_WIDTH__MASK)
            | field(0, A5XX_RB_CNTL_HEIGHT__SHIFT, A5XX_RB_CNTL_HEIGHT__MASK)
            | A5XX_RB_CNTL_BYPASS,
    )?;
    emit_reg(&mut b, REG_A5XX_PC_POWER_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_VFD_POWER_CNTL, 0)?;
    b.emit_pkt7(CP_SET_VISIBILITY_OVERRIDE, &[1])?;
    // The unused attachments after the last used one are not necessary.
    let target_count = job.color_targets.iter().rposition(Option::is_some).map_or(0, |last| last + 1);
    if target_count > MAX_COLOR_TARGETS {
        return Err(Pm4Error("too many color targets".into()));
    }
    let mut blocks = [None; MAX_COLOR_TARGETS];
    blocks[..target_count].copy_from_slice(&job.color_targets[..target_count]);
    if job.coverage.alpha_to_coverage && blocks[0].is_none() {
        blocks[0] = target_for_alpha(job.color_targets, job.depth_target);
    }
    let target_count = target_count.max(usize::from(blocks[0].is_some()));
    let color_targets = &blocks[..target_count];
    emit_framebuffer(&mut b, color_targets, job.render_width, job.render_height, job.samples, job.depth_target)?;
    emit_vs_fs_program(&mut b, job.vs, job.fs, job.vs_code, job.fs_code, private_addrs, &linkage, target_count as u32)?;
    // The program's HLSQ_UPDATE_CNTL discards unbound state loaded before it,
    // so load sampler/texture state after emit_vs_fs_program.
    if border_color_addr != 0 && (!job.vs_samplers.is_empty() || !job.fs_samplers.is_empty()) {
        b.emit_pkt4(
            REG_A5XX_TPL1_TP_BORDER_COLOR_BASE_ADDR,
            &[border_color_addr as u32, (border_color_addr >> 32) as u32],
        )?;
    }
    emit_stage_textures(
        &mut b,
        SB4_VS_TEX,
        REG_A5XX_TPL1_VS_TEX_COUNT,
        job.vs_textures,
        job.vs_samplers,
    )?;
    emit_stage_textures(
        &mut b,
        SB4_FS_TEX,
        REG_A5XX_TPL1_FS_TEX_COUNT,
        job.fs_textures,
        job.fs_samplers,
    )?;

    // Rasterizer and fixed-function defaults.
    // Default line width is 1.0f -> half-width 0.5f = 2 in 6.2 fixed-point
    // (bits 3..10, matching Mesa fd5_rasterizer.c). Leaving LINEHALFWIDTH=0
    // rasterizes zero-width LINE_LIST / LINE_STRIP primitives.
    let line_half_width = field(
        2,
        A5XX_GRAS_SU_CNTL_LINEHALFWIDTH__SHIFT,
        A5XX_GRAS_SU_CNTL_LINEHALFWIDTH__MASK,
    );
    let raster_cntl = A5XX_GRAS_SU_CNTL_CULL_FRONT * job.cull_front as u32
        | A5XX_GRAS_SU_CNTL_CULL_BACK * job.cull_back as u32
        | A5XX_GRAS_SU_CNTL_FRONT_CW * job.front_cw as u32
        | A5XX_GRAS_SU_CNTL_POLY_OFFSET * job.depth_bias.enabled as u32
        | line_half_width;
    emit_reg(&mut b, REG_A5XX_GRAS_SU_CNTL, raster_cntl)?;
    // Allow point primitives [1.0, 4092.0] with default 1.0 size (12.4 fixed-point,
    // matching Mesa fd5_emit.c) instead of clamping POINT_LIST draws to 0x0.
    b.emit_pkt4(REG_A5XX_GRAS_SU_POINT_MINMAX, &[0xffc0_0010, 0x0000_0010])?;
    let bias = if job.depth_bias.enabled { job.depth_bias } else { DepthBias::default() };
    // Scale, offset and clamp follow each other.
    b.emit_pkt4(
        REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE,
        &[bias.slope.to_bits(), bias.constant.to_bits(), bias.clamp.to_bits()],
    )?;
    emit_reg(
        &mut b,
        REG_A5XX_PC_RASTER_CNTL,
        field(PC_DRAW_TRIANGLES, A5XX_PC_RASTER_CNTL_POLYMODE_FRONT_PTYPE__SHIFT, A5XX_PC_RASTER_CNTL_POLYMODE_FRONT_PTYPE__MASK)
            | field(PC_DRAW_TRIANGLES, A5XX_PC_RASTER_CNTL_POLYMODE_BACK_PTYPE__SHIFT, A5XX_PC_RASTER_CNTL_POLYMODE_BACK_PTYPE__MASK),
    )?;
    emit_reg(&mut b, REG_A5XX_GRAS_CL_CNTL, A5XX_GRAS_CL_CNTL_ZERO_GB_SCALE_Z)?;
    let restart = job.draw.indexed.filter(|draw| draw.restart).map(|draw| draw.index_type.restart_index());
    emit_reg(
        &mut b,
        REG_A5XX_PC_PRIMITIVE_CNTL,
        field(linkage.max_loc, A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC__SHIFT, A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC__MASK)
            | if restart.is_some() { A5XX_PC_PRIMITIVE_CNTL_PRIMITIVE_RESTART } else { 0 },
    )?;
    emit_reg(&mut b, REG_A5XX_RB_ALPHA_CONTROL, 0)?;
    let stencil = if job.depth_target.is_some_and(|target| target.format == DepthFormat::D24UnormS8) {
        job.stencil_state
    } else {
        StencilState::default()
    };
    emit_stencil_state(&mut b, stencil)?;
    let mut depth_cntl = 0u32;
    if job.depth_target.is_some() && job.depth_state.test {
        depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_TEST_ENABLE
            | A5XX_RB_DEPTH_CNTL_Z_READ_ENABLE
            | field(
                job.depth_state.func & 7,
                A5XX_RB_DEPTH_CNTL_ZFUNC__SHIFT,
                A5XX_RB_DEPTH_CNTL_ZFUNC__MASK,
            );
    }
    if job.depth_target.is_some() && job.depth_state.test && job.depth_state.write {
        depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE;
    }
    emit_reg(&mut b, REG_A5XX_RB_DEPTH_CNTL, depth_cntl)?;
    // Force late-Z when the fragment shader discards, disables early-Z, or
    // writes gl_FragDepth, or while an occlusion query is active (Mesa fd5_emit.c).
    // Also when the shader selects samples: the others must keep their depth.
    let force_late_z = job.fs.no_earlyz
        || job.fs.has_kill
        || job.fs.writes_pos
        || job.fs.outputs.iter().any(|output| output.slot == FRAG_RESULT_SAMPLE_MASK)
        || job.coverage.alpha_to_coverage
        || occlusion_query.is_some();
    let rb_depth_plane = bit(force_late_z, A5XX_RB_DEPTH_PLANE_CNTL_FRAG_WRITES_Z)
        | bit(
            force_late_z && job.fs.fragcoord_compmask != 0,
            A5XX_RB_DEPTH_PLANE_CNTL_UNK1,
        );
    let gras_depth_plane = bit(force_late_z, A5XX_GRAS_SU_DEPTH_PLANE_CNTL_FRAG_WRITES_Z)
        | bit(
            force_late_z && job.fs.fragcoord_compmask != 0,
            A5XX_GRAS_SU_DEPTH_PLANE_CNTL_UNK1,
        );
    emit_reg(&mut b, REG_A5XX_RB_DEPTH_PLANE_CNTL, rb_depth_plane)?;
    emit_reg(&mut b, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, gras_depth_plane)?;
    let mut components = 0u32;
    let mut blend_enable_mask = 0u32;
    for index in 0..target_count.max(1) {
        let target = color_targets.get(index).and_then(Option::as_ref);
        let written = color_output_regid(job.fs, index as u32) & 0xff != INVALID_REG;
        let [control, blend_control] = color_target_control(target, written);
        if let Some(target) = target {
            components |= 0xf << (index * 4);
            blend_enable_mask |= u32::from(target.output.blend.enabled) << index;
        }
        emit_reg(&mut b, 0xe150 + index as u32 * 7, control)?; // REG_A5XX_RB_MRT_CONTROL(i)
        emit_reg(&mut b, 0xe151 + index as u32 * 7, blend_control)?; // RB_MRT_BLEND_CONTROL(i)
    }
    emit_reg(&mut b, REG_A5XX_RB_RENDER_COMPONENTS, components)?;
    let mut outputs = color_targets.iter().flatten().map(|target| target.output);
    let first_output = outputs.next();
    let independent_blend = outputs.any(|output| Some(output) != first_output);
    emit_reg(
        &mut b,
        REG_A5XX_SP_BLEND_CNTL,
        A5XX_SP_BLEND_CNTL_UNK8 | blend_enable_mask
            | bit(job.coverage.alpha_to_coverage, A5XX_SP_BLEND_CNTL_ALPHA_TO_COVERAGE),
    )?;
    emit_reg(
        &mut b,
        REG_A5XX_RB_BLEND_CNTL,
        blend_enable_mask
            | bit(independent_blend, A5XX_RB_BLEND_CNTL_INDEPENDENT_BLEND)
            | field(u32::from(job.coverage.sample_mask), A5XX_RB_BLEND_CNTL_SAMPLE_MASK__SHIFT, A5XX_RB_BLEND_CNTL_SAMPLE_MASK__MASK)
            | bit(job.coverage.alpha_to_coverage, A5XX_RB_BLEND_CNTL_ALPHA_TO_COVERAGE),
    )?;
    let mut blend_color_words = [0u32; 8];
    for (i, &channel) in job.blend_constants.iter().enumerate() {
        let clamped = channel.clamp(0.0, 1.0);
        let uint = (clamped * 255.0) as u32;
        let sint = (channel.clamp(-1.0, 1.0) * 127.0) as i32 as u32 & 0xff;
        let half = f32_to_f16_bits(channel) as u32;
        blend_color_words[i * 2] = uint | (sint << 8) | (half << 16);
        blend_color_words[i * 2 + 1] = channel.to_bits();
    }
    b.emit_pkt4(REG_A5XX_RB_BLEND_RED, &blend_color_words)?;

    emit_varying_modes(&mut b, job.fs)?;

    // Dynamic viewport and scissor.
    let min_x = job.scissor.x.max(0) as u32;
    let min_y = job.scissor.y.max(0) as u32;
    let max_x = (job.scissor.x + job.scissor.width as i32).max(1) as u32 - 1;
    let max_y = (job.scissor.y + job.scissor.height as i32).max(1) as u32 - 1;
    let scissor_tl = field(min_x, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X__SHIFT, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X__MASK)
        | field(min_y, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y__SHIFT, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y__MASK);
    let scissor_br = field(max_x, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X__SHIFT, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X__MASK)
        | field(max_y, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y__SHIFT, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y__MASK);
    b.emit_pkt4(REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, &[scissor_tl, scissor_br])?;
    b.emit_pkt4(REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, &[scissor_tl, scissor_br])?;
    let vp = job.viewport;
    let xoff = vp.x + vp.width / 2.0;
    let xscale = vp.width / 2.0;
    let yoff = vp.y + vp.height / 2.0;
    let yscale = vp.height / 2.0;
    // Vulkan clip space has z in [0, w]; the guardband z scale is zeroed and
    // the viewport maps z linearly onto [minDepth, maxDepth].
    let zoff = vp.min_depth;
    let zscale = vp.max_depth - vp.min_depth;
    b.emit_pkt4(
        REG_A5XX_GRAS_CL_VPORT_XOFFSET_0,
        &[
            xoff.to_bits(),
            xscale.to_bits(),
            yoff.to_bits(),
            yscale.to_bits(),
            zoff.to_bits(),
            zscale.to_bits(),
        ],
    )?;

    emit_vertex_buffers(&mut b, job)?;

    // Shader constants and UBO state must follow HLSQ_UPDATE_CNTL.
    emit_stage_consts(&mut b, SB4_VS_SHADER, job.vs, job.vs_ubos, job.vs_ubo_ptrs)?;
    emit_vs_driver_params(&mut b, job.vs, &job.draw)?;
    emit_stage_consts(&mut b, SB4_FS_SHADER, job.fs, job.fs_ubos, job.fs_ubo_ptrs)?;

    let vertex_regid = if job.vs.vertex_id_regid != INVALID_REG && job.vs.vertex_id_regid != 0x3f00 {
        job.vs.vertex_id_regid
    } else {
        sysval_regid(job.vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE)
    };
    let instance_regid = sysval_regid(job.vs, SYSTEM_VALUE_INSTANCE_ID);
    b.emit_pkt4(
        REG_A5XX_VFD_CONTROL_1,
        &[
            field(vertex_regid, A5XX_VFD_CONTROL_1_REGID4VTX__SHIFT, A5XX_VFD_CONTROL_1_REGID4VTX__MASK)
                | field(instance_regid, A5XX_VFD_CONTROL_1_REGID4INST__SHIFT, A5XX_VFD_CONTROL_1_REGID4INST__MASK)
                | 0x00fc_0000,
            0x0000_fcfc,
            0x0000_fcfc,
            0x0000_00fc,
            0,
        ],
    )?;
    emit_reg(&mut b, REG_A5XX_GRAS_VS_CL_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_VPC_CLIP_CNTL, 0x00ff_ff00)?;
    emit_reg(&mut b, REG_A5XX_PC_CLIP_CNTL, 0)?;

    // Draw packet.
    let rb_render_cntl = if occlusion_query.is_some() {
        0x8 | A5XX_RB_RENDER_CNTL_SAMPLES_PASSED
    } else {
        0x8
    };
    let gras_sc_cntl = if occlusion_query.is_some() {
        0x8 | A5XX_GRAS_SC_CNTL_SAMPLES_PASSED
    } else {
        0x8
    };
    emit_reg(&mut b, REG_A5XX_RB_RENDER_CNTL, rb_render_cntl)?;
    emit_reg(&mut b, REG_A5XX_GRAS_SC_CNTL, gras_sc_cntl)?;
    if let Some((start_addr, _)) = occlusion_query {
        emit_reg(&mut b, REG_A5XX_RB_SAMPLE_COUNT_CONTROL, A5XX_RB_SAMPLE_COUNT_CONTROL_COPY)?;
        b.emit_pkt4(
            REG_A5XX_RB_SAMPLE_COUNT_ADDR,
            &[start_addr as u32, (start_addr >> 32) as u32],
        )?;
        b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_ZPASS_DONE])?;
    }
    let draw = job.draw;
    let index_offset = if let Some(indexed) = draw.indexed {
        indexed.base_vertex as u32
    } else {
        draw.first_vertex
    };
    b.emit_pkt4(REG_A5XX_VFD_INDEX_OFFSET, &[index_offset, draw.first_instance])?;
    emit_reg(&mut b, REG_A5XX_PC_RESTART_INDEX, restart.unwrap_or(0xffff_ffff))?;
    if let Some(indexed) = draw.indexed {
        let src_sel = DI_SRC_SEL_DMA;
        let index_size = match indexed.index_type {
            IndexType::U16 => INDEX4_SIZE_16_BIT,
            IndexType::U32 => INDEX4_SIZE_32_BIT,
        };
        let draw0 = field(job.topology, 0, 0x3f)
            | field(src_sel, 6, 0xc0)
            | field(IGNORE_VISIBILITY, 8, 0x300)
            | field(index_size, 10, 0xc00);
        b.emit_pkt7(
            CP_DRAW_INDX_OFFSET,
            &[
                draw0,
                draw.instance_count,
                indexed.index_count,
                0,
                indexed.addr as u32,
                (indexed.addr >> 32) as u32,
                indexed.max_indices,
            ],
        )?;
    } else {
        let draw0 = field(job.topology, 0, 0x3f)
            | field(DI_SRC_SEL_AUTO_INDEX, 6, 0xc0)
            | field(IGNORE_VISIBILITY, 8, 0x300)
            | field(INDEX_SIZE_IGN, 10, 0xc00);
        b.emit_pkt7(CP_DRAW_INDX_OFFSET, &[draw0, draw.instance_count, draw.vertex_count])?;
    }
    if let Some((_, stop_addr)) = occlusion_query {
        // Match Mesa fd5_query.c::occlusion_pause: sentinel-fill `stop`,
        // snapshot ZPASS_DONE, and poll until the hardware overwrites it.
        b.emit_pkt7(
            crate::pm4::CP_MEM_WRITE,
            &[stop_addr as u32, (stop_addr >> 32) as u32, u32::MAX, u32::MAX],
        )?;
        b.emit_pkt7(CP_WAIT_MEM_WRITES, &[])?;
        emit_reg(&mut b, REG_A5XX_RB_SAMPLE_COUNT_CONTROL, A5XX_RB_SAMPLE_COUNT_CONTROL_COPY)?;
        b.emit_pkt4(
            REG_A5XX_RB_SAMPLE_COUNT_ADDR,
            &[stop_addr as u32, (stop_addr >> 32) as u32],
        )?;
        b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_ZPASS_DONE])?;
        // CP_WAIT_REG_MEM: NOT_EQUAL (4) | POLL_MEMORY (0x10) = 0x14.
        b.emit_pkt7(
            CP_WAIT_REG_MEM,
            &[0x14, stop_addr as u32, (stop_addr >> 32) as u32, u32::MAX, u32::MAX, 0x10],
        )?;
    }
    if reset_lrz {
        emit_lrz_flush(&mut b)?;
    }
    Ok(b.into_dwords())
}

/// Match Mesa's A5xx sysmem LRZ flush sequence. This driver does not allocate
/// an LRZ buffer, so leave LRZ disabled after invalidating its cache.
fn emit_lrz_flush(b: &mut Pm4Builder) -> Result<(), Pm4Error> {
    emit_reg(b, REG_A5XX_GRAS_LRZ_CNTL, A5XX_GRAS_LRZ_CNTL_ENABLE)?;
    b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_LRZ_FLUSH_INVALIDATE])?;
    emit_reg(b, REG_A5XX_GRAS_LRZ_CNTL, 0)
}

fn emit_lrz_reset(b: &mut Pm4Builder) -> Result<(), Pm4Error> {
    emit_lrz_flush(b)?;
    // No LRZ allocation: clear the base, pitch and fast-clear base, as in
    // Mesa's emit_zs for a depth resource without LRZ.
    b.emit_pkt4(REG_A5XX_GRAS_LRZ_BUFFER_BASE, &[0, 0, 0])?;
    b.emit_pkt4(REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, &[0, 0])
}

/// First value that a completion writes. The prelude of a draw uses 1.
pub(crate) const COMPLETION_SEQNO: u32 = 2;

/// The first value for draw `index` of a batch. All draws of a batch share one
/// completion buffer. With equal values, a wait would end on the write of an
/// earlier draw, before its own flush is in memory.
pub(crate) fn batch_completion_seqno(index: usize) -> u32 {
    COMPLETION_SEQNO + 3 * index as u32
}

/// Finish each DRM graphics job with no outstanding CCU writes. The kernel
/// may schedule another address space between jobs of one Vulkan submission.
/// Word zero of the flush BO is reserved for the draw's cache prelude; use
/// separate timestamp words for the three events so each can be polled.
pub(crate) fn emit_graphics_completion(
    b: &mut Pm4Builder,
    flush_addr: u64,
    first_seqno: u32,
    flush_every_submit: bool,
    has_depth: bool,
) -> Result<(), Pm4Error> {
    if flush_every_submit {
        for (index, event) in [
            EVENT_PC_CCU_FLUSH_COLOR_TS,
            EVENT_PC_CCU_FLUSH_DEPTH_TS,
            EVENT_CACHE_FLUSH_TS,
        ].into_iter().enumerate() {
            let address = flush_addr + 4 * (index as u64 + 1);
            let seqno = first_seqno + index as u32;
            b.emit_pkt7(CP_EVENT_WRITE, &[event, address as u32, (address >> 32) as u32, seqno])?;
            // CP_WAIT_REG_MEM: WRITE_EQ | POLL_MEMORY, as in the compute path.
            b.emit_pkt7(CP_WAIT_REG_MEM, &[0x13, address as u32, (address >> 32) as u32, seqno, u32::MAX, 16])?;
        }
        b.emit_wait_for_idle()?;
    } else if has_depth {
        // Legacy path for the hardware A/B test: color is deferred until
        // a separate hazard flush, and only depth is drained in this job.
        b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_PC_CCU_FLUSH_DEPTH_TS, flush_addr as u32, (flush_addr >> 32) as u32, first_seqno])?;
        b.emit_wait_for_idle()?;
    }
    Ok(())
}

/// Emit a complete minimal sysmem draw stream.
///
/// Kept as the M2 compatibility wrapper for `xp8-vktri` and host tests.
pub fn emit_draw_triangle(
    b: &mut Pm4Builder,
    vs: &CompiledShader,
    fs: &CompiledShader,
    vs_code: u64,
    fs_code: u64,
    vert_addr: u64,
    vert_size: u32,
    vert_stride: u32,
    render_addr: u64,
    render_width: u32,
    render_height: u32,
    render_pitch: u32,
) -> Result<(), Pm4Error> {
    let color_targets = [Some(ColorTarget {
        addr: render_addr,
        pitch: render_pitch,
        format: ColorFormat::Rgba8Unorm,
        output: ColorOutput::default(),
    })];
    let bindings = [BoundVertexBuffer {
        binding: 0,
        addr: vert_addr,
        size: vert_size as u64,
        stride: vert_stride,
        instanced: false,
    }];
    let attributes = [VertexAttribute {
        location: 0,
        binding: 0,
        format: VertexFormat::R32G32Sfloat,
        offset: 0,
    }];
    let job = GraphicsJob {
        vs,
        fs,
        vs_code,
        fs_code,
        vs_ubos: &[],
        fs_ubos: &[],
        vs_ubo_ptrs: &[],
        fs_ubo_ptrs: &[],
        vs_textures: &[],
        fs_textures: &[],
        vs_samplers: &[],
        fs_samplers: &[],
        vertex_buffers: &bindings,
        attributes: &attributes,
        topology: DI_PT_TRILIST,
        cull_front: false,
        cull_back: false,
        front_cw: false,
        coverage: Coverage::default(),
        viewport: Viewport {
            x: 0.0,
            y: 0.0,
            width: render_width as f32,
            height: render_height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Scissor { x: 0, y: 0, width: render_width, height: render_height },
        blend_constants: [0.0; 4],
        color_targets: &color_targets,
        render_width,
        render_height,
        samples: 1,
        depth_target: None,
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        depth_bias: DepthBias::default(),
        draw: DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        },
    };
    let stream = emit_graphics(&job)?;
    b.append_stream(&stream);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{ShaderInput, ShaderOutput};

    #[test]
    fn occlusion_query_brackets_draw_with_zpass_done_and_validates_alignment() {
        let vs = stage(Vec::new(), Vec::new(), 7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 6, 0);
        let job = minimal_job(
            &vs,
            &fs,
            DrawParameters {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                indexed: None,
            },
        );
        assert!(emit_graphics_with_query(&job, false, [0; 2], Some((0x2004, 0x2020))).is_err());
        assert!(emit_graphics_with_query(&job, false, [0; 2], Some((0x2010, 0x2028))).is_err());

        let words = emit_graphics_with_query(&job, false, [0; 2], Some((0x2010, 0x2020))).unwrap();
        let rb_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_RENDER_CNTL, 1).unwrap();
        let gras_hdr = crate::pm4::pkt4_hdr(REG_A5XX_GRAS_SC_CNTL, 1).unwrap();
        let addr_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_SAMPLE_COUNT_ADDR, 2).unwrap();
        let event_hdr = crate::pm4::pkt7_hdr(CP_EVENT_WRITE, 1).unwrap();
        let wait_hdr = crate::pm4::pkt7_hdr(CP_WAIT_REG_MEM, 6).unwrap();

        let rb_dp_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_DEPTH_PLANE_CNTL, 1).unwrap();
        let gras_dp_hdr = crate::pm4::pkt4_hdr(REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL, 1).unwrap();
        assert!(words.windows(2).any(|w| w == [rb_dp_hdr, A5XX_RB_DEPTH_PLANE_CNTL_FRAG_WRITES_Z]));
        assert!(words.windows(2).any(|w| w == [gras_dp_hdr, A5XX_GRAS_SU_DEPTH_PLANE_CNTL_FRAG_WRITES_Z]));

        // Late-Z must also be enabled for fragment shaders with has_kill / no_earlyz / writes_pos
        // even when no occlusion query is active, and remain 0 otherwise.
        let base_words = emit_graphics(&job).unwrap();
        assert!(base_words.windows(2).any(|w| w == [rb_dp_hdr, 0]));
        assert!(base_words.windows(2).any(|w| w == [gras_dp_hdr, 0]));

        let mut kill_fs = fs.clone();
        kill_fs.has_kill = true;
        kill_fs.fragcoord_compmask = 0xf;
        let kill_job = minimal_job(&vs, &kill_fs, job.draw);
        let kill_words = emit_graphics(&kill_job).unwrap();
        assert!(kill_words.windows(2).any(|w| w == [
            rb_dp_hdr,
            A5XX_RB_DEPTH_PLANE_CNTL_FRAG_WRITES_Z | A5XX_RB_DEPTH_PLANE_CNTL_UNK1,
        ]));
        assert!(kill_words.windows(2).any(|w| w == [
            gras_dp_hdr,
            A5XX_GRAS_SU_DEPTH_PLANE_CNTL_FRAG_WRITES_Z | A5XX_GRAS_SU_DEPTH_PLANE_CNTL_UNK1,
        ]));

        // Fragment shaders writing gl_FragDepth (FRAG_RESULT_DEPTH = slot 0)
        // must wire FRAG_WRITES_Z and DEPTH_REGID into RB/SP_FS_OUTPUT_CNTL.
        let mut depth_fs = fs.clone();
        depth_fs.writes_pos = true;
        depth_fs.outputs.push(crate::compiler::ShaderOutput { slot: 0, regid: 4, flags: 0 });
        let depth_job = minimal_job(&vs, &depth_fs, job.draw);
        let depth_words = emit_graphics(&depth_job).unwrap();
        let rb_fs_out_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_FS_OUTPUT_CNTL, 1).unwrap();
        let sp_fs_out_hdr = crate::pm4::pkt4_hdr(REG_A5XX_SP_FS_OUTPUT_CNTL, 1).unwrap();
        assert!(depth_words.windows(2).any(|w| w == [
            rb_fs_out_hdr,
            1 | A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_Z,
        ]));
        assert!(depth_words.windows(2).any(|w| w == [
            sp_fs_out_hdr,
            1 | (4 << A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID__SHIFT)
                | (INVALID_REG << A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID__SHIFT),
        ]));
        assert!(words.windows(2).any(|w| w == [rb_hdr, 0x8 | A5XX_RB_RENDER_CNTL_SAMPLES_PASSED]));
        assert!(words.windows(2).any(|w| w == [gras_hdr, 0x8 | A5XX_GRAS_SC_CNTL_SAMPLES_PASSED]));
        assert!(words.windows(3).any(|w| w == [addr_hdr, 0x2010, 0]));
        assert!(words.windows(3).any(|w| w == [addr_hdr, 0x2020, 0]));
        assert_eq!(words.windows(2).filter(|w| *w == [event_hdr, EVENT_ZPASS_DONE]).count(), 2);
        assert!(words.windows(7).any(|w| w == [wait_hdr, 0x14, 0x2020, 0, u32::MAX, u32::MAX, 0x10]));
    }

    #[test]
    fn standard_border_color_table_matches_mesa_bcolor_entry_layout() {
        let words = standard_border_color_table();
        assert_eq!(words.len(), STANDARD_BORDER_COLOR_COUNT * BORDER_COLOR_ENTRY_BYTES / 4);
        // Entry 0 (FLOAT_TRANSPARENT_BLACK) and Entry 1 (INT_TRANSPARENT_BLACK) are all zero.
        assert!(words[0..64].iter().all(|&w| w == 0));
        // Entry 2 (FLOAT_OPAQUE_BLACK): alpha = 1.0f / 0xffff / 0x3c00, rgb = 0.
        let e2 = &words[2 * 32..3 * 32];
        assert_eq!(&e2[0..4], &[0, 0, 0, 1.0f32.to_bits()]);
        assert_eq!(e2[14], 0xc000_0000); // rgb10a2
        assert_eq!(e2[15], 0); // z24
        // Entry 4 (FLOAT_OPAQUE_WHITE): all channels 1.0, z24 = 0x00ff_ffff.
        let e4 = &words[4 * 32..5 * 32];
        assert_eq!(&e4[0..4], &[1.0f32.to_bits(); 4]);
        assert_eq!(e4[14], 0xffff_ffff); // rgb10a2
        assert_eq!(e4[15], 0x00ff_ffff); // z24
        // Entry 5 (INT_OPAQUE_WHITE): all channels 1.
        let e5 = &words[5 * 32..6 * 32];
        assert_eq!(&e5[0..4], &[1, 1, 1, 1]);
        assert_eq!(e5[15], 1);

        // Graphics draw with samplers emits TPL1_TP_BORDER_COLOR_BASE_ADDR.
        let vs = stage(Vec::new(), Vec::new(), 7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, 0, INVALID_REG, 0);
        fs.num_textures = 1;
        fs.num_samplers = 1;
        let tex = [[0u32; 12]];
        let samp = [[0u32, 0, 4 << 7, 0]];
        let mut job = minimal_job(&vs, &fs, DrawParameters {
            vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed: None,
        });
        job.fs_textures = &tex;
        job.fs_samplers = &samp;
        let stream = emit_graphics_with_query_and_border(&job, false, [0; 2], None, 0x0001_0000_2000).unwrap();
        let hdr = crate::pm4::pkt4_hdr(REG_A5XX_TPL1_TP_BORDER_COLOR_BASE_ADDR, 2).unwrap();
        assert!(stream.windows(3).any(|w| w == [hdr, 0x0000_2000, 0x0001]));
    }

    #[test]
    fn stencil_control_encodes_independent_front_and_back_faces() {
        let mut b = Pm4Builder::new();
        let stencil = StencilState {
            enabled: true,
            front: StencilFaceState { compare: 2, fail: 1, pass: 3, depth_fail: 4,
                reference: 0x12, compare_mask: 0x34, write_mask: 0x56 },
            back: StencilFaceState { compare: 7, fail: 5, pass: 6, depth_fail: 7,
                reference: 0x78, compare_mask: 0x9a, write_mask: 0xbc },
        };
        emit_stencil_state(&mut b, stencil).unwrap();
        let words = b.into_dwords();
        assert_eq!(words, vec![
            crate::pm4::pkt4_hdr(REG_A5XX_RB_STENCIL_CONTROL, 1).unwrap(),
            7 | (2 << 8) | (1 << 11) | (3 << 14) | (4 << 17)
                | (7 << 20) | (5 << 23) | (6 << 26) | (7 << 29),
            crate::pm4::pkt4_hdr(REG_A5XX_RB_STENCILREFMASK, 2).unwrap(),
            0x563412, 0xbc9a78,
        ]);
    }

    #[test]
    fn depth_only_draw_emits_zero_mrt_and_keeps_occlusion_counting() {
        let vs = stage(Vec::new(), Vec::new(), 7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 6, 0);
        let mut job = minimal_job(
            &vs,
            &fs,
            DrawParameters {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                indexed: None,
            },
        );
        job.color_targets = &[];
        job.depth_target = Some(DepthTarget {
            addr: 0x4000,
            pitch: 256,
            array_pitch: 4096,
            format: DepthFormat::D16Unorm,
        });
        job.depth_state = DepthState { test: true, write: true, func: 1 };
        let words = emit_graphics_with_query(&job, false, [0; 2], Some((0x2010, 0x2020))).unwrap();
        let mrt_hdr = crate::pm4::pkt4_hdr(0xe152, 5).unwrap();
        let comp_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_RENDER_COMPONENTS, 1).unwrap();
        let rb_out_hdr = crate::pm4::pkt4_hdr(REG_A5XX_RB_FS_OUTPUT_CNTL, 1).unwrap();
        let mrt_ctl_hdr = crate::pm4::pkt4_hdr(0xe150, 1).unwrap();
        assert!(words.windows(6).any(|w| w == [mrt_hdr, 0, 0, 0, 0, 0]));
        assert!(words.windows(2).any(|w| w == [comp_hdr, 0]));
        assert!(words.windows(2).any(|w| w == [rb_out_hdr, 0]));
        assert!(words.windows(2).any(|w| w == [mrt_ctl_hdr, 0]));
    }

    #[test]
    fn fs_double_threadsize_and_half_precision_output_encode_in_pm4() {
        let vs = stage(Vec::new(), Vec::new(), 7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, HALF_REG_ID | 4, 0);
        fs.double_threadsize = true;
        let job = minimal_job(
            &vs,
            &fs,
            DrawParameters {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                indexed: None,
            },
        );
        let words = emit_graphics(&job).unwrap();
        let hlsq0_hdr = crate::pm4::pkt4_hdr(REG_A5XX_HLSQ_CONTROL_0_REG, 5).unwrap();
        let hlsq0 = words.windows(2).find(|w| w[0] == hlsq0_hdr).unwrap()[1];
        assert_eq!(
            (hlsq0 & A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE__MASK)
                >> A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE__SHIFT,
            FOUR_QUADS
        );
        let fs_ctrl_hdr = crate::pm4::pkt4_hdr(REG_A5XX_SP_FS_CTRL_REG0, 1).unwrap();
        let fs_ctrl = words.windows(2).find(|w| w[0] == fs_ctrl_hdr).unwrap()[1];
        assert_eq!(
            (fs_ctrl & A5XX_SP_FS_CTRL_REG0_THREADSIZE__MASK)
                >> A5XX_SP_FS_CTRL_REG0_THREADSIZE__SHIFT,
            FOUR_QUADS
        );
        let fs_out_hdr = crate::pm4::pkt4_hdr(0xe5cb, 8).unwrap();
        let fs_out0 = words.windows(2).find(|w| w[0] == fs_out_hdr).unwrap()[1];
        assert_eq!(fs_out0, 4 | A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION);
    }

    #[test]
    fn lrz_reset_invalidates_and_disables_unallocated_depth_cache() {
        let mut builder = Pm4Builder::new();
        emit_lrz_reset(&mut builder).unwrap();
        let register = |reg, count| crate::pm4::pkt4_hdr(reg, count).unwrap();
        let event = crate::pm4::pkt7_hdr(CP_EVENT_WRITE, 1).unwrap();
        assert_eq!(builder.into_dwords(), [
            register(REG_A5XX_GRAS_LRZ_CNTL, 1), A5XX_GRAS_LRZ_CNTL_ENABLE,
            event, EVENT_LRZ_FLUSH_INVALIDATE,
            register(REG_A5XX_GRAS_LRZ_CNTL, 1), 0,
            register(REG_A5XX_GRAS_LRZ_BUFFER_BASE, 3), 0, 0, 0,
            register(REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, 2), 0, 0,
        ]);
    }

    #[test]
    fn graphics_completion_drains_both_ccu_caches_in_color_only_job() {
        let address = 0x1234_5678_9000;
        let mut builder = Pm4Builder::new();
        emit_graphics_completion(&mut builder, address, COMPLETION_SEQNO, true, false).unwrap();
        let words = builder.into_dwords();
        let event_header = crate::pm4::pkt7_hdr(CP_EVENT_WRITE, 4).unwrap();
        let wait_header = crate::pm4::pkt7_hdr(CP_WAIT_REG_MEM, 6).unwrap();
        for (index, event) in [
            EVENT_PC_CCU_FLUSH_COLOR_TS,
            EVENT_PC_CCU_FLUSH_DEPTH_TS,
            EVENT_CACHE_FLUSH_TS,
        ].into_iter().enumerate() {
            let offset = index * 12;
            let timestamp_address = address + 4 * (index as u64 + 1);
            let seqno = index as u32 + 2;
            assert_eq!(&words[offset..offset + 5], &[
                event_header, event, timestamp_address as u32,
                (timestamp_address >> 32) as u32, seqno,
            ]);
            assert_eq!(&words[offset + 5..offset + 12], &[
                wait_header, 0x13, timestamp_address as u32,
                (timestamp_address >> 32) as u32, seqno, u32::MAX, 16,
            ]);
        }
        assert_eq!(words[36..], [crate::pm4::pkt7_hdr(crate::pm4::CP_WAIT_FOR_IDLE, 0).unwrap()]);
    }

    #[test]
    fn draws_of_a_batch_wait_for_their_own_flush() {
        let mut waits = std::collections::BTreeSet::new();
        let header = crate::pm4::pkt7_hdr(CP_WAIT_REG_MEM, 6).unwrap();
        for index in 0..=128 {
            let mut builder = Pm4Builder::new();
            emit_graphics_completion(&mut builder, 0x1000, batch_completion_seqno(index), true, true).unwrap();
            let words = builder.into_dwords();
            for at in (0..words.len()).filter(|at| words[*at] == header) {
                // Address and expected value.
                assert!(waits.insert((words[at + 2], words[at + 4])), "draw {index}");
            }
        }
        assert_eq!(waits.len(), 129 * 3);
        assert_eq!(batch_completion_seqno(0), COMPLETION_SEQNO);
    }

    #[test]
    fn graphics_completion_legacy_mode_preserves_previous_depth_only_flush() {
        let mut builder = Pm4Builder::new();
        emit_graphics_completion(&mut builder, 0x1000, COMPLETION_SEQNO, false, false).unwrap();
        assert!(builder.into_dwords().is_empty());

        let mut builder = Pm4Builder::new();
        emit_graphics_completion(&mut builder, 0x1000, COMPLETION_SEQNO, false, true).unwrap();
        assert_eq!(builder.into_dwords(), [
            crate::pm4::pkt7_hdr(CP_EVENT_WRITE, 4).unwrap(),
            EVENT_PC_CCU_FLUSH_DEPTH_TS, 0x1000, 0, 2,
            crate::pm4::pkt7_hdr(crate::pm4::CP_WAIT_FOR_IDLE, 0).unwrap(),
        ]);
    }

    fn stage(
        inputs: Vec<ShaderInput>,
        outputs: Vec<ShaderOutput>,
        pos_regid: u32,
        psize_regid: u32,
        color0_regid: u32,
        total_in: u32,
    ) -> CompiledShader {
        CompiledShader {
            code: vec![0; 4],
            workgroup_size: [1, 1, 1],
            workgroup_size_variable: false,
            const_base_vec4: 0,
            const_values: Vec::new(),
            constlen: 4,
            instrlen: 1,
            max_reg: 2,
            max_half_reg: 0,
            double_threadsize: false,
            branchstack: 0,
            local_invocation_regid: INVALID_REG,
            workgroup_regid: INVALID_REG,
            num_ssbos: 0,
            num_samplers: 0,
            num_textures: 0,
            has_ssbo: false,
            bindless_ibo: false,
            pvtmem_size: 0,
            shared_size: 0,
            info_size: 0,
            info_constant_data_offset: 0,
            info_sizedwords: 4,
            num_driver_params: 0,
            driver_params_offset_vec4: 0,
            driver_params_size_vec4: 0,
            subgroup_size: 1,
            num_ubos: 0,
            ubo_ptrs_offset_vec4: 0,
            ubo_ptrs_size_vec4: 0,
            consts_ubo_idx: -1,
            ubo_ranges: Vec::new(),
            pos_regid,
            psize_regid,
            color0_regid,
            vertex_id_regid: INVALID_REG,
            color0_mrt: 0,
            writes_pos: pos_regid != INVALID_REG,
            writes_psize: psize_regid != INVALID_REG,
            frag_face: false,
            fragcoord_compmask: 0,
            need_pixlod: false,
            no_earlyz: false,
            has_kill: false,
            total_in,
            inputs,
            outputs,
            images: Default::default(),
            ubo_extents: Default::default(),
            texture_slots_used: 0,
            sampler_slots_used: 0,
            ssbo_slots_used: 0,
        }
    }

    const TEST_TARGET: ColorTarget = ColorTarget {
        addr: 0x5000_0000,
        pitch: 64 * 4,
        format: ColorFormat::Bgra8Unorm,
        output: ColorOutput {
            write_mask: 0xf,
            blend: BlendState {
                enabled: false,
                color: BlendEquation { src_factor: 0, dst_factor: 0, op: 0 },
                alpha: BlendEquation { src_factor: 0, dst_factor: 0, op: 0 },
            },
        },
    };
    static TEST_TARGETS: [Option<ColorTarget>; 1] = [Some(TEST_TARGET)];

    fn minimal_job<'a>(
        vs: &'a CompiledShader,
        fs: &'a CompiledShader,
        draw: DrawParameters,
    ) -> GraphicsJob<'a> {
        GraphicsJob {
            vs,
            fs,
            vs_code: 0x2000_0000,
            fs_code: 0x3000_0000,
            vs_ubos: &[],
            fs_ubos: &[],
            vs_ubo_ptrs: &[],
            fs_ubo_ptrs: &[],
            vs_textures: &[],
            fs_textures: &[],
            vs_samplers: &[],
            fs_samplers: &[],
            vertex_buffers: &[],
            attributes: &[],
            topology: 4,
            cull_front: true,
            cull_back: false,
            front_cw: true,
            coverage: Coverage::default(),
            viewport: Viewport {
                x: 0.0,
                y: 64.0,
                width: 64.0,
                height: -64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Scissor { x: 0, y: 0, width: 64, height: 64 },
            blend_constants: [0.0; 4],
            color_targets: &TEST_TARGETS,
            render_width: 64,
            render_height: 64,
            samples: 1,
            depth_target: None,
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            depth_bias: DepthBias::default(),
            draw,
        }
    }

    #[test]
    fn graphics_fetches_shaders_externally_when_the_shared_cache_does_not_fit() {
        let mut vs = stage(vec![], vec![], 0, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(vec![], vec![], INVALID_REG, INVALID_REG, 0, 0);
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        };
        let vs_len = crate::pm4::pkt4_hdr(REG_A5XX_HLSQ_VS_CONSTLEN, 2).unwrap();
        let fs_len = crate::pm4::pkt4_hdr(REG_A5XX_HLSQ_FS_CONSTLEN, 2).unwrap();
        let load = crate::pm4::pkt7_hdr(CP_LOAD_STATE4, 3).unwrap();
        for (vs_blocks, fs_blocks, want_vs, want_fs) in [
            (7, 57, 7, 57),
            (7, 58, 0, 58),
            (7, 244, 7, 0),
            (64, 64, 0, 0),
        ] {
            vs.instrlen = vs_blocks;
            fs.instrlen = fs_blocks;
            let job = minimal_job(&vs, &fs, draw);
            let words = emit_graphics(&job).unwrap();
            for (header, address, want) in [
                (vs_len, job.vs_code, want_vs),
                (fs_len, job.fs_code, want_fs),
            ] {
                assert_eq!(words.windows(3).find(|w| w[0] == header).unwrap()[2], want);
                let preload = words.windows(4).find(|w| {
                    w[0] == load && w[2] == address as u32 && w[3] == (address >> 32) as u32
                });
                assert_eq!(preload.map(|w| w[1] >> 22), (want != 0).then_some(want));
            }
        }
    }

    #[test]
    fn graphics_rejects_unlowered_native_ssbo_operations() {
        let mut vs = stage(Vec::new(), Vec::new(), 7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 6, 0);
        vs.num_ssbos = 1;
        vs.has_ssbo = true;
        fs.num_ssbos = 2;
        fs.has_ssbo = true;
        let draw = DrawParameters {
            vertex_count: 3, instance_count: 1, first_vertex: 0,
            first_instance: 0, indexed: None,
        };
        assert!(emit_graphics(&minimal_job(&vs, &fs, draw)).is_err());
    }

    #[test]
    fn graphics_pointer_upload_covers_reserved_storage_slots() {
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 6, 0);
        fs.num_ubos = 19;
        fs.constlen = 16;
        fs.ubo_ptrs_offset_vec4 = 4;
        fs.ubo_ptrs_size_vec4 = 10;
        let mut pointers = vec![0; 19];
        pointers[0] = 0x2000_0040;
        pointers[18] = 0x1_3000_0100;
        let mut builder = Pm4Builder::new();
        emit_stage_consts(&mut builder, SB4_FS_SHADER, &fs, &[], &pointers).unwrap();
        let words = builder.into_dwords();
        assert_eq!(words[0], crate::pm4::pkt7_hdr(CP_LOAD_STATE4, 43).unwrap());
        assert_eq!(words[1], 4 | (SB4_FS_SHADER << 18) | (10 << 22));
        assert_eq!(&words[4..6], &[0x2000_0040, 0]);
        assert_eq!(&words[40..42], &[0x3000_0100, 1]);
        fs.ubo_ptrs_size_vec4 = 9;
        assert!(emit_stage_consts(&mut Pm4Builder::new(), SB4_FS_SHADER, &fs, &[], &pointers).is_err());
    }

    #[test]
    fn routes_instance_sysval_to_vertex_fetch() {
        let mut vs = stage(
            vec![
                ShaderInput { slot: SYSTEM_VALUE_INSTANCE_ID, regid: 9, compmask: 1, inloc: 0, flags: 1 },
                ShaderInput { slot: SYSTEM_VALUE_VERTEX_ID_ZERO_BASE, regid: 10, compmask: 1, inloc: 0, flags: 1 },
            ],
            Vec::new(),
            7,
            INVALID_REG,
            INVALID_REG,
            0,
        );
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 6, 0);
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 2,
            first_vertex: 0,
            first_instance: 3,
            indexed: None,
        };
        let header = crate::pm4::pkt4_hdr(REG_A5XX_VFD_CONTROL_1, 5).unwrap();
        let words = emit_graphics(&minimal_job(&vs, &fs, draw)).unwrap();
        let control = words.windows(6).find(|w| w[0] == header).unwrap()[1];
        assert_eq!(
            (control & A5XX_VFD_CONTROL_1_REGID4INST__MASK) >> A5XX_VFD_CONTROL_1_REGID4INST__SHIFT,
            9,
        );
        assert_eq!(
            (control & A5XX_VFD_CONTROL_1_REGID4VTX__MASK) >> A5XX_VFD_CONTROL_1_REGID4VTX__SHIFT,
            10,
        );
        vs.inputs.retain(|input| input.slot != SYSTEM_VALUE_INSTANCE_ID);
        let words = emit_graphics(&minimal_job(&vs, &fs, draw)).unwrap();
        let control = words.windows(6).find(|w| w[0] == header).unwrap()[1];
        assert_eq!(
            (control & A5XX_VFD_CONTROL_1_REGID4INST__MASK) >> A5XX_VFD_CONTROL_1_REGID4INST__SHIFT,
            INVALID_REG,
        );
    }

    #[test]
    fn builds_linkage_for_varying_and_point_size() {
        let vs = stage(
            Vec::new(),
            vec![ShaderOutput { slot: 32, regid: 2, flags: 0 }],
            0x7,
            0x6,
            INVALID_REG,
            0,
        );
        let fs = stage(
            vec![ShaderInput { slot: 32, regid: INVALID_REG, compmask: 0xf, inloc: 0, flags: 2 }],
            Vec::new(),
            INVALID_REG,
            INVALID_REG,
            0x6,
            4,
        );
        let linkage = build_linkage(&vs, &fs).unwrap();
        assert_eq!(linkage.pos_loc, 4);
        assert_eq!(linkage.psize_loc, 8);
        assert_eq!(linkage.max_loc, 9);
        assert_eq!(linkage.varmask[0] & 0x1ff, 0x1ff);
        assert_eq!(linkage.vars.len(), 3);
        assert_eq!(linkage.vars[0].regid, 2);
        assert_eq!(linkage.vars[0].loc, 0);
        assert_eq!(linkage.vars[1].loc, 4);
        assert_eq!(linkage.vars[2].loc, 8);
    }

    #[test]
    fn emits_barycentric_and_fragcoord_sysval_state() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(
            vec![
                ShaderInput { slot: 32, regid: 2, compmask: 0xf, inloc: 0, flags: 2 },
                ShaderInput { slot: 59, regid: 4, compmask: 0x3, inloc: 0, flags: 1 },
                ShaderInput { slot: 19, regid: 8, compmask: 0xf, inloc: 0, flags: 1 },
                ShaderInput { slot: 27, regid: 12, compmask: 0x1, inloc: 0, flags: 1 },
            ],
            Vec::new(),
            INVALID_REG,
            INVALID_REG,
            0x6,
            4,
        );
        fs.frag_face = true;
        fs.fragcoord_compmask = 0xf;
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        };
        let job = minimal_job(&vs, &fs, draw);
        let words = emit_graphics(&job).unwrap();

        let hlsq_cfg = words
            .windows(6)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_HLSQ_VS_CONFIG, 5).unwrap())
            .expect("HLSQ VS/FS config");
        assert_eq!(
            hlsq_cfg[1] & A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET__MASK,
            0
        );
        assert_eq!(
            (hlsq_cfg[2] & A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET__MASK)
                >> A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET__SHIFT,
            1
        );
        let sp_cfg = words
            .windows(6)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_SP_VS_CONFIG, 5).unwrap())
            .expect("SP VS/FS config");
        assert_eq!(
            sp_cfg[1] & A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET__MASK,
            0
        );
        assert_eq!(
            (sp_cfg[2] & A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET__MASK)
                >> A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET__SHIFT,
            1
        );
        let hlsq = words
            .windows(6)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_HLSQ_CONTROL_0_REG, 5).unwrap())
            .expect("HLSQ controls");
        assert_eq!(hlsq[3] & 0xff, 12); // FACEREGID
        assert_eq!((hlsq[3] >> 8) & 0xff, INVALID_REG); // SAMPLEID
        assert_eq!((hlsq[3] >> 16) & 0xff, INVALID_REG); // SAMPLEMASK
        assert_eq!((hlsq[3] >> 24) & 0xff, INVALID_REG); // CENTERRHW
        assert_eq!(hlsq[4] & 0xff, 4); // IJ_PERSP_PIXEL
        assert_eq!((hlsq[4] >> 8) & 0xff, INVALID_REG); // IJ_LINEAR_PIXEL
        assert_eq!((hlsq[4] >> 16) & 0xff, INVALID_REG); // IJ_PERSP_CENTROID
        assert_eq!((hlsq[4] >> 24) & 0xff, INVALID_REG); // IJ_LINEAR_CENTROID
        assert_eq!((hlsq[5] >> 16) & 0xff, 8); // XYCOORDREGID
        assert_eq!((hlsq[5] >> 24) & 0xff, 10); // ZWCOORDREGID = xy + 2
        let expected_gras = A5XX_GRAS_CNTL_IJ_PERSP_PIXEL
            | A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL
            | field(0xf, A5XX_GRAS_CNTL_COORD_MASK__SHIFT, A5XX_GRAS_CNTL_COORD_MASK__MASK);
        let gras = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_GRAS_CNTL, 1).unwrap())
            .unwrap();
        assert_eq!(gras[1], expected_gras);
        let render = words
            .windows(3)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_RB_RENDER_CONTROL0, 2).unwrap())
            .unwrap();
        assert_eq!(render[1], expected_gras);
        assert_eq!(render[2], A5XX_RB_RENDER_CONTROL1_FACENESS);
    }

    #[test]
    fn each_color_target_has_its_registers() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        // Location 2 is a half register. The shader does not write location 3.
        fs.outputs.push(crate::compiler::ShaderOutput { slot: FRAG_RESULT_DATA0 + 2, regid: 9, flags: 1 });
        let draw = DrawParameters { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed: None };
        let blend = BlendState {
            enabled: true,
            color: BlendEquation { src_factor: 6, dst_factor: 7, op: 0 },
            alpha: BlendEquation { src_factor: 1, dst_factor: 7, op: 0 },
        };
        let third = ColorTarget {
            addr: 0x1_6000_0000, pitch: 128 * 4, format: ColorFormat::Rgba8Uint,
            output: ColorOutput { write_mask: 0x3, blend },
        };
        // Location 1 is VK_ATTACHMENT_UNUSED.
        let targets = [Some(TEST_TARGET), None, Some(third), Some(TEST_TARGET)];
        let mut job = minimal_job(&vs, &fs, draw);
        job.color_targets = &targets;
        let words = emit_graphics(&job).unwrap();
        let block = |reg: u32, count: usize| {
            let header = crate::pm4::pkt4_hdr(reg, count).unwrap();
            let at = words.iter().position(|&w| w == header).unwrap_or_else(|| panic!("no write of {reg:#x}"));
            &words[at + 1..at + 1 + count]
        };
        assert_eq!(block(0xe152, 5)[3], 0x5000_0000);
        assert_eq!(block(0xe152 + 7, 5), [0; 5]);
        assert_eq!(block(0xe152 + 14, 5)[1..], [(128 * 4) >> 6, (128 * 4 * 64) >> 6, 0x6000_0000, 1]);
        assert_ne!(block(0xe5d3 + 2, 1)[0] & A5XX_SP_FS_MRT_REG_COLOR_UINT, 0);
        let components = |index: u32| {
            (block(0xe150 + 7 * index, 1)[0] & A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK) >> A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__SHIFT
        };
        assert_eq!([components(0), components(1), components(2), components(3)], [0xf, 0, 0x3, 0]);
        assert_eq!(block(REG_A5XX_RB_RENDER_COMPONENTS, 1), [0xff0f]);
        assert_eq!(block(0xe5cb, 8)[..4], [6, INVALID_REG, 9 | A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION, INVALID_REG]);
        for reg in [REG_A5XX_RB_FS_OUTPUT_CNTL, REG_A5XX_SP_FS_OUTPUT_CNTL] {
            assert_eq!(block(reg, 1)[0] & A5XX_RB_FS_OUTPUT_CNTL_MRT__MASK, 4);
        }
        assert_eq!(block(REG_A5XX_RB_BLEND_CNTL, 1)[0] & 0x1ff, 0b100 | A5XX_RB_BLEND_CNTL_INDEPENDENT_BLEND);
        assert_eq!(block(REG_A5XX_SP_BLEND_CNTL, 1)[0] & 0xff, 0b100);

        // Unused attachments at the end add nothing.
        let targets = [Some(TEST_TARGET), None, None, None];
        let mut padded = minimal_job(&vs, &fs, draw);
        padded.color_targets = &targets;
        assert_eq!(emit_graphics(&padded).unwrap(), emit_graphics(&minimal_job(&vs, &fs, draw)).unwrap());
    }

    #[test]
    fn emits_the_depth_bias() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters {
            vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed: None,
        };
        let state = |depth_bias: DepthBias| {
            let mut job = minimal_job(&vs, &fs, draw);
            job.depth_bias = depth_bias;
            let words = emit_graphics(&job).unwrap();
            let after = |register: u32, count: usize| {
                let header = crate::pm4::pkt4_hdr(register, count).unwrap();
                let at = words.iter().position(|word| *word == header).unwrap() + 1;
                words[at..at + count].to_vec()
            };
            (after(REG_A5XX_GRAS_SU_CNTL, 1)[0] & A5XX_GRAS_SU_CNTL_POLY_OFFSET != 0,
                after(REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE, 3).into_iter().map(f32::from_bits).collect::<Vec<_>>())
        };
        let bias = DepthBias { enabled: true, constant: -700.0, clamp: 0.25, slope: 1.5 };
        assert_eq!(state(bias), (true, vec![1.5, -700.0, 0.25]));
        assert_eq!(state(DepthBias { enabled: false, ..bias }), (false, vec![0.0; 3]));
    }

    #[test]
    fn emits_alpha_blend_state_and_constants() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        };
        let mut job = minimal_job(&vs, &fs, draw);
        let mut target = TEST_TARGET;
        target.output.blend = BlendState {
            enabled: true,
            color: BlendEquation { src_factor: 6, dst_factor: 7, op: 0 },
            alpha: BlendEquation { src_factor: 1, dst_factor: 7, op: 0 },
        };
        let targets = [Some(target)];
        job.color_targets = &targets;
        job.blend_constants = [0.25, 0.5, 0.75, 1.0];
        let words = emit_graphics(&job).unwrap();
        let mrt_control = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(0xe150, 1).unwrap())
            .expect("RB_MRT_CONTROL");
        assert_eq!(mrt_control[1] & (A5XX_RB_MRT_CONTROL_BLEND | A5XX_RB_MRT_CONTROL_BLEND2), 3);
        let blend_control = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(0xe151, 1).unwrap())
            .expect("RB_MRT_BLEND_CONTROL");
        let expected = (6u32 << 0) | (7u32 << 8) | (1u32 << 16) | (7u32 << 24);
        assert_eq!(blend_control[1], expected);
        let sp_blend = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_SP_BLEND_CNTL, 1).unwrap())
            .unwrap();
        assert_eq!(sp_blend[1], A5XX_SP_BLEND_CNTL_UNK8 | 1);
        let rb_blend = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_RB_BLEND_CNTL, 1).unwrap())
            .unwrap();
        assert_eq!(rb_blend[1], 0xffff_0001);
        let blend_red = words
            .windows(9)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_RB_BLEND_RED, 8).unwrap())
            .unwrap();
        assert_eq!(blend_red[2], 0.25f32.to_bits());
        assert_eq!(blend_red[4], 0.5f32.to_bits());
        assert_eq!(blend_red[6], 0.75f32.to_bits());
        assert_eq!(blend_red[8], 1.0f32.to_bits());
    }

    #[test]
    fn primitive_restart_uses_the_largest_index_of_the_type() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let state = |indexed: Option<IndexedDraw>| {
            let draw = DrawParameters { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed };
            let words = emit_graphics(&minimal_job(&vs, &fs, draw)).unwrap();
            let reg = |reg| {
                let header = crate::pm4::pkt4_hdr(reg, 1).unwrap();
                words.windows(2).rfind(|w| w[0] == header).unwrap()[1]
            };
            (reg(REG_A5XX_PC_PRIMITIVE_CNTL) & A5XX_PC_PRIMITIVE_CNTL_PRIMITIVE_RESTART != 0, reg(REG_A5XX_PC_RESTART_INDEX))
        };
        let indexed = |index_type, restart| {
            Some(IndexedDraw { addr: 0x1000_0040, index_type, index_count: 6, max_indices: 12, base_vertex: 0, restart })
        };
        assert_eq!(state(indexed(IndexType::U16, true)), (true, 0xffff));
        assert_eq!(state(indexed(IndexType::U32, true)), (true, 0xffff_ffff));
        assert_eq!(state(indexed(IndexType::U16, false)), (false, 0xffff_ffff));
        assert_eq!(state(None), (false, 0xffff_ffff));
    }

    #[test]
    fn emits_indexed_draw_with_negative_height_viewport_and_culling() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters {
            vertex_count: 0,
            instance_count: 2,
            first_vertex: 0,
            first_instance: 3,
            indexed: Some(IndexedDraw {
                addr: 0x1000_0040,
                index_type: IndexType::U16,
                index_count: 6,
                max_indices: 12,
                base_vertex: -1,
                restart: false,
            }),
        };
        let job = minimal_job(&vs, &fs, draw);
        let words = emit_graphics(&job).unwrap();

        // BGRA8 swap and sRGB=0 in RB_MRT_BUF_INFO.
        let mrt = words
            .windows(6)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(0xe152, 5).unwrap())
            .expect("MRT_BUF_INFO packet");
        assert_eq!((mrt[1] >> 13) & 0x3, COLOR_SWAP_WXYZ);
        assert_eq!(mrt[1] & A5XX_RB_MRT_BUF_INFO_COLOR_SRGB, 0);

        // Negative-height viewport: yoff=32, yscale=-32.
        let vp = words
            .windows(7)
            .find(|w| {
                w[0] == crate::pm4::pkt4_hdr(REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6).unwrap()
            })
            .expect("viewport packet");
        assert_eq!(vp[1], 32.0f32.to_bits());
        assert_eq!(vp[2], 32.0f32.to_bits());
        assert_eq!(vp[3], 32.0f32.to_bits());
        assert_eq!(vp[4], (-32.0f32).to_bits());

        // Cull front + clockwise front face + default 1.0px line half-width (2 in 6.2).
        let su = words
            .windows(2)
            .find(|w| w[0] == crate::pm4::pkt4_hdr(REG_A5XX_GRAS_SU_CNTL, 1).unwrap())
            .expect("rasterizer state");
        assert_eq!(
            su[1],
            A5XX_GRAS_SU_CNTL_CULL_FRONT
                | A5XX_GRAS_SU_CNTL_FRONT_CW
                | field(
                    2,
                    A5XX_GRAS_SU_CNTL_LINEHALFWIDTH__SHIFT,
                    A5XX_GRAS_SU_CNTL_LINEHALFWIDTH__MASK
                )
        );

        // Indexed draw packet, U16 indices, vertex offset -1, first instance 3.
        let idx = words
            .windows(8)
            .find(|w| w[0] == crate::pm4::pkt7_hdr(CP_DRAW_INDX_OFFSET, 7).unwrap())
            .expect("indexed draw packet");
        assert_eq!(idx[1], DI_PT_TRILIST | (DI_SRC_SEL_DMA << 6) | (INDEX4_SIZE_16_BIT << 10));
        assert_eq!(idx[2], 2);
        assert_eq!(idx[3], 6);
        assert_eq!(idx[4], 0);
        assert_eq!(idx[5], 0x1000_0040);
        assert_eq!(idx[6], 0);
        assert_eq!(idx[7], 12);
        assert!(words.windows(3).any(|w| {
            w[0] == crate::pm4::pkt4_hdr(REG_A5XX_VFD_INDEX_OFFSET, 2).unwrap()
                && w[1] == u32::MAX
                && w[2] == 3
        }));
    }

    #[test]
    fn alpha_to_coverage_uses_an_output_without_a_target() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed: None };
        let state = |targets: &[Option<ColorTarget>], alpha_to_coverage| {
            let mut job = minimal_job(&vs, &fs, draw);
            job.color_targets = targets;
            job.coverage = Coverage { sample_mask: 0xffff, alpha_to_coverage };
            let words = emit_graphics(&job).unwrap();
            let block = |reg, count: usize| {
                let header = crate::pm4::pkt4_hdr(reg, count).unwrap();
                let at = words.iter().position(|&w| w == header).unwrap();
                words[at + 1..at + 1 + count].to_vec()
            };
            let writes = block(0xe150, 1)[0] & A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK;
            (block(REG_A5XX_RB_RENDER_COMPONENTS, 1)[0], block(0xe152, 5)[3], writes)
        };
        let address = TEST_TARGET.addr as u32;
        // Block 0 has the address of the second target, but writes nothing.
        assert_eq!(state(&[None, Some(TEST_TARGET)], true), (0xff, address, 0));
        assert_eq!(state(&[None, Some(TEST_TARGET)], false), (0xf0, 0, 0));
        assert_ne!(state(&[Some(TEST_TARGET)], true).2, 0);
        assert_eq!(state(&[], true), (0, 0, 0));

        // With only a depth buffer, block 0 has its address and writes nothing.
        let depth = DepthTarget { addr: 0x40_0000, pitch: 256, array_pitch: 4096, format: DepthFormat::D16Unorm };
        assert_eq!(target_for_alpha(&[], None).map(|target| target.addr), None);
        for format in [DepthFormat::D16Unorm, DepthFormat::D24UnormS8, DepthFormat::D32Sfloat] {
            let mut job = minimal_job(&vs, &fs, draw);
            job.color_targets = &[];
            job.depth_target = Some(DepthTarget { format, ..depth });
            job.coverage = Coverage { sample_mask: 0xffff, alpha_to_coverage: true };
            let words = emit_graphics(&job).unwrap();
            let block = |reg, count: usize| {
                let header = crate::pm4::pkt4_hdr(reg, count).unwrap();
                let at = words.iter().position(|&w| w == header).unwrap();
                words[at + 1..at + 1 + count].to_vec()
            };
            assert_eq!(block(REG_A5XX_RB_RENDER_COMPONENTS, 1)[0], 0xf);
            assert_eq!(block(0xe152, 5)[3], depth.addr as u32);
            assert_eq!(block(0xe150, 1)[0] & A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK, 0);
        }
    }

    #[test]
    fn the_shader_and_the_pipeline_select_the_samples_to_write() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let mut mask_fs = fs.clone();
        mask_fs.outputs.push(crate::compiler::ShaderOutput { slot: 3, regid: 9, flags: 0 });
        let draw = DrawParameters { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0, indexed: None };
        let value = |words: &[u32], reg| {
            let header = crate::pm4::pkt4_hdr(reg, 1).unwrap();
            words.windows(2).find(|w| w[0] == header).unwrap()[1]
        };
        let plain = emit_graphics(&minimal_job(&vs, &fs, draw)).unwrap();
        assert_eq!(value(&plain, REG_A5XX_RB_FS_OUTPUT_CNTL) & A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK, 0);
        assert_eq!(value(&plain, REG_A5XX_RB_BLEND_CNTL), 0xffff_0000);
        assert_eq!(value(&plain, REG_A5XX_RB_DEPTH_PLANE_CNTL), 0);

        let mut job = minimal_job(&vs, &mask_fs, draw);
        job.coverage = Coverage { sample_mask: 0b0101, alpha_to_coverage: true };
        let words = emit_graphics(&job).unwrap();
        assert_ne!(value(&words, REG_A5XX_RB_FS_OUTPUT_CNTL) & A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK, 0);
        assert_eq!((value(&words, REG_A5XX_SP_FS_OUTPUT_CNTL) >> A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID__SHIFT) & 0xff, 9);
        assert_eq!(value(&words, REG_A5XX_RB_BLEND_CNTL), 0x0005_0000 | A5XX_RB_BLEND_CNTL_ALPHA_TO_COVERAGE);
        assert_ne!(value(&words, REG_A5XX_SP_BLEND_CNTL) & A5XX_SP_BLEND_CNTL_ALPHA_TO_COVERAGE, 0);
        assert_ne!(value(&words, REG_A5XX_RB_DEPTH_PLANE_CNTL) & A5XX_RB_DEPTH_PLANE_CNTL_FRAG_WRITES_Z, 0);
    }

    #[test]
    fn emits_msaa_state_and_reenables_msaa_for_single_sample() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        };
        let mut job = minimal_job(&vs, &fs, draw);
        job.samples = 4;
        let words = emit_graphics(&job).unwrap();
        for reg in [
            REG_A5XX_TPL1_TP_RAS_MSAA_CNTL,
            REG_A5XX_RB_RAS_MSAA_CNTL,
            REG_A5XX_GRAS_SC_RAS_MSAA_CNTL,
        ] {
            assert!(words.windows(3).any(|w| {
                w[0] == crate::pm4::pkt4_hdr(reg, 2).unwrap() && w[1] == 2 && w[2] == 2
            }));
        }
        let mut single = minimal_job(&vs, &fs, draw);
        single.samples = 1;
        let words = emit_graphics(&single).unwrap();
        for reg in [
            REG_A5XX_TPL1_TP_RAS_MSAA_CNTL,
            REG_A5XX_RB_RAS_MSAA_CNTL,
            REG_A5XX_GRAS_SC_RAS_MSAA_CNTL,
        ] {
            assert!(words.windows(3).any(|w| {
                w[0] == crate::pm4::pkt4_hdr(reg, 2).unwrap() && w[1] == 0 && w[2] == 4
            }));
        }
    }

    #[test]
    fn graphics_stages_receive_distinct_private_memory_addresses() {
        let mut vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let mut fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        vs.pvtmem_size = 512;
        fs.pvtmem_size = 1024;
        let job = minimal_job(&vs, &fs, DrawParameters { vertex_count: 3, instance_count: 1,
            first_vertex: 0, first_instance: 0, indexed: None });
        assert!(emit_graphics(&job).is_err());
        let stream = emit_graphics_with_private_memory(&job, true, [0x1_1000_0000, 0x1_2000_0000]).unwrap();
        let vs_header = crate::pm4::pkt4_hdr(REG_A5XX_SP_VS_OBJ_START, 6).unwrap();
        let fs_header = crate::pm4::pkt4_hdr(0xe5c3, 6).unwrap();
        assert!(stream.windows(7).any(|w| w[0] == vs_header && w[3..] == [0x10001, 0x1000_0000, 1, 128]));
        assert!(stream.windows(7).any(|w| w[0] == fs_header && w[3..] == [0x20002, 0x2000_0000, 1, 256]));
    }

    #[test]
    fn color_cache_invalidate_is_optional() {
        let vs = stage(Vec::new(), Vec::new(), 0x7, INVALID_REG, INVALID_REG, 0);
        let fs = stage(Vec::new(), Vec::new(), INVALID_REG, INVALID_REG, 0x6, 0);
        let draw = DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        };
        let job = minimal_job(&vs, &fs, draw);
        let with_invalidate = emit_graphics(&job).unwrap();
        let without_invalidate = emit_graphics_with_cache(&job, false).unwrap();
        let event = crate::pm4::pkt7_hdr(0x46, 1).unwrap();
        assert!(with_invalidate
            .windows(2)
            .any(|w| w[0] == event && w[1] == 25));
        assert!(!without_invalidate
            .windows(2)
            .any(|w| w[0] == event && w[1] == 25));
        // UCHE invalidation remains unconditional for mapped client writes.
        assert!(without_invalidate
            .windows(6)
            .any(|w| w[0] == crate::pm4::pkt4_hdr(0x0000_0e91, 5).unwrap()
                && w[5] == 0x12));
    }

    #[test]
    fn signed_pair_vertex_formats_use_a5xx_encodings() {
        assert_eq!(VertexFormat::R32G32Uint.vfmt(), 0x68);
        assert_eq!(VertexFormat::R32G32Sint.vfmt(), 0x69);
        assert!(VertexFormat::R32G32Uint.is_integer());
        assert!(VertexFormat::R32G32Sint.is_integer());
        assert_eq!(VertexFormat::B8G8R8A8Unorm.vfmt(), 0x30);
        assert_eq!(VertexFormat::B8G8R8A8Unorm.swap(), COLOR_SWAP_WXYZ);
        assert!(!VertexFormat::B8G8R8A8Unorm.is_integer());
        assert_eq!(VertexFormat::R8G8B8A8Unorm.swap(), COLOR_SWAP_WZYX);
        assert_eq!(VertexFormat::R32G32B32Uint.vfmt(), 0x72);
        assert_eq!(VertexFormat::R32G32B32Sint.vfmt(), 0x73);
        assert!(VertexFormat::R32G32B32Uint.is_integer());
        assert!(VertexFormat::R32G32B32Sint.is_integer());
        assert_eq!(VertexFormat::R16Sfloat.vfmt(), 0x17);
        assert!(!VertexFormat::R16Sfloat.is_integer());
    }
}
