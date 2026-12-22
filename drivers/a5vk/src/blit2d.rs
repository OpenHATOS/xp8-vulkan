//! A5xx `RB_2D` / `CP_BLIT` PM4 command stream builder for hardware 2D blits
//! and tiled depth untile/retile (`TILE5_LINEAR` <-> `TILE5_3`), matching
//! Mesa 26.3.1 `src/gallium/drivers/freedreno/a5xx/fd5_blitter.c`.

use crate::a5xx::*;
use crate::pm4::{Pm4Builder, Pm4Error};

const CP_WAIT_MEM_WRITES: u8 = 0x12;
const CP_SKIP_IB2_ENABLE_GLOBAL: u8 = 0x1d;
const CP_WAIT_FOR_IDLE: u8 = 0x26;
const CP_BLIT: u8 = 0x2c;
const CP_WAIT_REG_MEM: u8 = 0x3c;
const CP_SET_DRAW_STATE: u8 = 0x43;
const CP_EVENT_WRITE: u8 = 0x46;
const CP_SET_RENDER_MODE: u8 = 0x6c;

const RENDER_MODE_BYPASS: u32 = 1;
const RENDER_MODE_BLIT2D: u32 = 5;
const RENDER_MODE_END2D: u32 = 8;
const BLIT_OP_COPY: u32 = 1;
const DRAW_STATE_DISABLE_ALL_GROUPS: u32 = 1 << 18;

const EVENT_CACHE_FLUSH_TS: u32 = 4;
const EVENT_PC_CCU_INVALIDATE_DEPTH: u32 = 0x18;
const EVENT_PC_CCU_INVALIDATE_COLOR: u32 = 0x19;
const EVENT_PC_CCU_FLUSH_DEPTH_TS: u32 = 0x1c;
const EVENT_PC_CCU_FLUSH_COLOR_TS: u32 = 0x1d;
const REG_A5XX_UCHE_INVALIDATE0: u32 = 0x0e91;

/// A5xx `RB_2D` tile modes (`a5xx_tile_mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TileMode {
    Linear = 0,
    Tiled = 3, // TILE5_3 (macro-tiled, used by A5xx hardware depth)
}

/// Supported raw A5xx `RB5` formats for 2D untile/retile copies.
/// Matches Mesa `fd5_format.c`: `Z16_UNORM -> RB5_R16_UNORM (0x15)` and
/// `Z32_FLOAT -> RB5_R8G8B8A8_UNORM (0x30)` (raw 32-bit copy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Blit2dFormat {
    R16Unorm = 0x15, // Matches D16_UNORM raw 16-bit depth storage
    R32Float = 0x30, // Matches Mesa fd5_pipe2color(PIPE_FORMAT_Z32_FLOAT) = RB5_R8G8B8A8_UNORM
}

impl Blit2dFormat {
    pub fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::R16Unorm => 2,
            Self::R32Float => 4,
        }
    }
}

/// One 2D rectangle copy between two 64-byte-aligned A5xx surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blit2dRect {
    pub format: Blit2dFormat,
    pub src_addr: u64,
    pub src_pitch: u32,
    pub src_array_pitch: u32,
    pub src_tile: TileMode,
    pub dst_addr: u64,
    pub dst_pitch: u32,
    pub dst_array_pitch: u32,
    pub dst_tile: TileMode,
    pub sx: u32,
    pub sy: u32,
    pub dx: u32,
    pub dy: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Blit2dError {
    InvalidArgument,
    InvalidAlignment,
    OutOfBounds,
    Pm4(Pm4Error),
}

impl From<Pm4Error> for Blit2dError {
    fn from(err: Pm4Error) -> Self {
        Self::Pm4(err)
    }
}

fn validate_surface(addr: u64, pitch: u32, array_pitch: u32) -> Result<(u32, u32), Blit2dError> {
    if addr == 0 || (addr & 0x3f) != 0 || pitch == 0 || (pitch & 0x3f) != 0 || (array_pitch & 0x3f) != 0 {
        return Err(Blit2dError::InvalidAlignment);
    }
    let pitch_units = pitch >> 6;
    let array_units = array_pitch >> 6;
    if pitch_units > 0xffff || array_units > 0xffff {
        return Err(Blit2dError::OutOfBounds);
    }
    Ok((pitch_units, array_units))
}

fn validate_rect(rect: &Blit2dRect) -> Result<(u32, u32, u32, u32), Blit2dError> {
    if rect.width == 0 || rect.height == 0 {
        return Err(Blit2dError::InvalidArgument);
    }
    let (sp, sa) = validate_surface(rect.src_addr, rect.src_pitch, rect.src_array_pitch)?;
    let (dp, da) = validate_surface(rect.dst_addr, rect.dst_pitch, rect.dst_array_pitch)?;
    let sx2 = rect.sx.checked_add(rect.width - 1).ok_or(Blit2dError::OutOfBounds)?;
    let sy2 = rect.sy.checked_add(rect.height - 1).ok_or(Blit2dError::OutOfBounds)?;
    let dx2 = rect.dx.checked_add(rect.width - 1).ok_or(Blit2dError::OutOfBounds)?;
    let dy2 = rect.dy.checked_add(rect.height - 1).ok_or(Blit2dError::OutOfBounds)?;
    if sx2 > 0x3fff || sy2 > 0x3fff || dx2 > 0x3fff || dy2 > 0x3fff {
        return Err(Blit2dError::OutOfBounds);
    }
    let src_size = sp | (sa << A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH__SHIFT);
    let dst_size = dp | (da << A5XX_RB_2D_DST_SIZE_ARRAY_PITCH__SHIFT);
    Ok((src_size, dst_size, sx2 | (sy2 << 16), dx2 | (dy2 << 16)))
}

fn surf_info(format: Blit2dFormat, tile: TileMode) -> u32 {
    // Swap = WZYX (0) matches fd5_blitter.c when either surface is tiled.
    ((format as u32) << A5XX_RB_2D_SRC_INFO_COLOR_FORMAT__SHIFT)
        | ((tile as u32) << A5XX_RB_2D_SRC_INFO_TILE_MODE__SHIFT)
}

fn emit_reg(b: &mut Pm4Builder, reg: u32, value: u32) -> Result<(), Pm4Error> {
    b.emit_pkt4(reg, &[value])
}

/// Emits a complete A5xx `RB_2D` blit stream for `rects` followed by CCU/cache
/// flush timestamps targeting `flush_addr` (64-byte aligned, >= 24 bytes).
pub fn emit_blit2d(
    rects: &[Blit2dRect],
    flush_addr: u64,
    seqno: u32,
) -> Result<Vec<u32>, Blit2dError> {
    if rects.is_empty() {
        return Err(Blit2dError::InvalidArgument);
    }
    if flush_addr == 0 || (flush_addr & 0x3f) != 0 {
        return Err(Blit2dError::InvalidAlignment);
    }
    let mut validated = Vec::with_capacity(rects.len());
    for rect in rects {
        validated.push((rect, validate_rect(rect)?));
    }

    let mut b = Pm4Builder::new();
    // Mesa fd5_emit_restore + fd5_emit_sysmem_prep nondraw preamble:
    // enter BYPASS mode, invalidate caches, disable draw-state groups, and
    // configure RB_CCU_CNTL for non-draw 2D blits (0x10000000 per Mesa
    // fd5_gmem.c; overridable via A5VK_BLIT2D_CCU_CNTL for bench bisect).
    b.emit_pkt7(CP_SET_RENDER_MODE, &[RENDER_MODE_BYPASS, 0, 0, 0, 0])?;
    b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_PC_CCU_INVALIDATE_DEPTH])?;
    b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_PC_CCU_INVALIDATE_COLOR])?;
    b.emit_pkt4(REG_A5XX_UCHE_INVALIDATE0, &[0, 0, 0, 0, 0x12])?;
    emit_reg(&mut b, REG_A5XX_HLSQ_UPDATE_CNTL, 0x000f_ffff)?;
    emit_reg(&mut b, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_GRAS_SC_BIN_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_RB_DBG_ECO_CNTL, 0x0010_0200)?;
    emit_reg(&mut b, REG_A5XX_SP_DBG_ECO_CNTL, 0x4000_0800)?;
    b.emit_pkt4(REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, &[0x80, 0])?;
    emit_reg(&mut b, REG_A5XX_VPC_DBG_ECO_CNTL, 0x0080_0400)?;
    b.emit_pkt7(CP_SET_DRAW_STATE, &[DRAW_STATE_DISABLE_ALL_GROUPS, 0, 0])?;
    b.emit_pkt7(CP_SKIP_IB2_ENABLE_GLOBAL, &[0])?;
    emit_reg(&mut b, REG_A5XX_PC_POWER_CNTL, 0)?;
    emit_reg(&mut b, REG_A5XX_VFD_POWER_CNTL, 0)?;
    b.emit_wait_for_idle()?;

    let ccu_cntl = std::env::var("A5VK_BLIT2D_CCU_CNTL")
        .ok()
        .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x1000_0000);
    emit_reg(&mut b, REG_A5XX_RB_CCU_CNTL, ccu_cntl)?;

    // Exact Mesa fd5_blitter.c::emit_setup register state.
    emit_reg(&mut b, REG_A5XX_RB_RENDER_CNTL, 0x0000_0008)?;
    emit_reg(&mut b, REG_A5XX_RB_2D_BLIT_CNTL, 0x8600_0000)?;
    emit_reg(&mut b, REG_A5XX_GRAS_2D_BLIT_CNTL, 0x8600_0000)?;
    emit_reg(&mut b, REG_A5XX_UNKNOWN_2184, 0x0000_0009)?;
    emit_reg(&mut b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS)?;
    emit_reg(&mut b, REG_A5XX_RB_MODE_CNTL, 0x0000_0004)?;
    emit_reg(&mut b, REG_A5XX_SP_MODE_CNTL, 0x0000_000c)?;
    emit_reg(&mut b, REG_A5XX_TPL1_MODE_CNTL, 0x0000_0344)?;
    emit_reg(&mut b, REG_A5XX_HLSQ_MODE_CNTL, 0x0000_0002)?;
    emit_reg(&mut b, REG_A5XX_GRAS_CL_CNTL, 0x0000_0181)?;

    for (rect, (src_size, dst_size, src_xy2, dst_xy2)) in validated {
        let sinfo = surf_info(rect.format, rect.src_tile);
        let dinfo = surf_info(rect.format, rect.dst_tile);

        b.emit_pkt7(CP_SET_RENDER_MODE, &[RENDER_MODE_BLIT2D])?;
        b.emit_pkt4(
            REG_A5XX_RB_2D_SRC_INFO,
            &[
                sinfo,
                rect.src_addr as u32,
                (rect.src_addr >> 32) as u32,
                src_size,
                0,
                0,
                0,
                0,
                0,
            ],
        )?;
        emit_reg(&mut b, REG_A5XX_GRAS_2D_SRC_INFO, sinfo)?;

        b.emit_pkt4(
            REG_A5XX_RB_2D_DST_INFO,
            &[
                dinfo,
                rect.dst_addr as u32,
                (rect.dst_addr >> 32) as u32,
                dst_size,
                0,
                0,
                0,
                0,
                0,
            ],
        )?;
        emit_reg(&mut b, REG_A5XX_GRAS_2D_DST_INFO, dinfo)?;

        b.emit_pkt7(
            CP_BLIT,
            &[
                BLIT_OP_COPY,
                rect.sx | (rect.sy << 16),
                src_xy2,
                rect.dx | (rect.dy << 16),
                dst_xy2,
            ],
        )?;
        b.emit_pkt7(CP_SET_RENDER_MODE, &[RENDER_MODE_END2D])?;
        b.emit_pkt7(CP_WAIT_FOR_IDLE, &[])?;
    }

    b.emit_pkt7(CP_SET_RENDER_MODE, &[RENDER_MODE_BYPASS, 0, 0, 0, 0])?;

    // Drain color/depth CCU and UCHE to memory and explicitly wait on each
    // timestamp (matching graphics::emit_graphics_completion).
    for (index, event) in [
        EVENT_PC_CCU_FLUSH_COLOR_TS,
        EVENT_PC_CCU_FLUSH_DEPTH_TS,
        EVENT_CACHE_FLUSH_TS,
    ]
    .into_iter()
    .enumerate()
    {
        let ts_addr = flush_addr + 8 * index as u64;
        b.emit_pkt7(CP_EVENT_WRITE, &[event, ts_addr as u32, (ts_addr >> 32) as u32, seqno])?;
        b.emit_pkt7(
            CP_WAIT_REG_MEM,
            &[0x13, ts_addr as u32, (ts_addr >> 32) as u32, seqno, u32::MAX, 16],
        )?;
    }
    b.emit_pkt7(CP_WAIT_MEM_WRITES, &[])?;
    b.emit_pkt7(CP_WAIT_FOR_IDLE, &[])?;

    Ok(b.into_dwords())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::{pkt4_hdr, pkt7_hdr};

    fn sample_rect() -> Blit2dRect {
        Blit2dRect {
            format: Blit2dFormat::R16Unorm,
            src_addr: 0x1000_0000,
            src_pitch: 256,
            src_array_pitch: 4096,
            src_tile: TileMode::Linear,
            dst_addr: 0x2000_0000,
            dst_pitch: 256,
            dst_array_pitch: 4096,
            dst_tile: TileMode::Tiled,
            sx: 0,
            sy: 0,
            dx: 4,
            dy: 8,
            width: 32,
            height: 16,
        }
    }

    #[test]
    fn emits_mesa_setup_and_cp_blit_for_tiled_depth_retile() {
        let words = emit_blit2d(&[sample_rect()], 0x3000_0000, 7).unwrap();
        let mode_hdr = pkt7_hdr(CP_SET_RENDER_MODE, 1).unwrap();
        let blit_hdr = pkt7_hdr(CP_BLIT, 5).unwrap();
        let src_hdr = pkt4_hdr(REG_A5XX_RB_2D_SRC_INFO, 9).unwrap();
        let dst_hdr = pkt4_hdr(REG_A5XX_RB_2D_DST_INFO, 9).unwrap();

        assert!(words.windows(2).any(|w| w == [mode_hdr, RENDER_MODE_BLIT2D]));
        assert!(words.windows(2).any(|w| w == [mode_hdr, RENDER_MODE_END2D]));
        assert!(words.windows(5).any(|w| w == [
            src_hdr,
            0x15, // R16Unorm | Linear(0)
            0x1000_0000,
            0,
            (256 >> 6) | ((4096 >> 6) << 16),
        ]));
        assert!(words.windows(5).any(|w| w == [
            dst_hdr,
            0x15 | (3 << 8), // R16Unorm | Tiled(3)
            0x2000_0000,
            0,
            (256 >> 6) | ((4096 >> 6) << 16),
        ]));
        // Inclusive coordinates: src (0,0)-(31,15), dst (4,8)-(35,23).
        assert!(words.windows(6).any(|w| w == [
            blit_hdr,
            BLIT_OP_COPY,
            0,
            31 | (15 << 16),
            4 | (8 << 16),
            35 | (23 << 16),
        ]));

        // Invalidate prelude and explicit CP_WAIT_REG_MEM for all three flush timestamps.
        let ev1_hdr = pkt7_hdr(CP_EVENT_WRITE, 1).unwrap();
        let uche_hdr = pkt4_hdr(REG_A5XX_UCHE_INVALIDATE0, 5).unwrap();
        let wait_hdr = pkt7_hdr(CP_WAIT_REG_MEM, 6).unwrap();
        assert!(words.windows(2).any(|w| w == [ev1_hdr, EVENT_PC_CCU_INVALIDATE_DEPTH]));
        assert!(words.windows(2).any(|w| w == [ev1_hdr, EVENT_PC_CCU_INVALIDATE_COLOR]));
        assert!(words.windows(6).any(|w| w == [uche_hdr, 0, 0, 0, 0, 0x12]));
        for offset in [0u32, 8, 16] {
            assert!(words.windows(7).any(|w| w == [
                wait_hdr,
                0x13,
                0x3000_0000 + offset,
                0,
                7,
                u32::MAX,
                16,
            ]));
        }
    }

    #[test]
    fn rejects_unaligned_and_out_of_bounds_rects() {
        let mut bad_addr = sample_rect();
        bad_addr.src_addr = 0x1000_0020;
        assert_eq!(emit_blit2d(&[bad_addr], 0x3000_0000, 1), Err(Blit2dError::InvalidAlignment));

        let mut bad_pitch = sample_rect();
        bad_pitch.dst_pitch = 96;
        assert_eq!(emit_blit2d(&[bad_pitch], 0x3000_0000, 1), Err(Blit2dError::InvalidAlignment));

        let mut bad_extent = sample_rect();
        bad_extent.dx = 0x3ff0;
        bad_extent.width = 32;
        assert_eq!(emit_blit2d(&[bad_extent], 0x3000_0000, 1), Err(Blit2dError::OutOfBounds));

        assert_eq!(emit_blit2d(&[], 0x3000_0000, 1), Err(Blit2dError::InvalidArgument));
        assert_eq!(emit_blit2d(&[sample_rect()], 0x3000_0020, 1), Err(Blit2dError::InvalidAlignment));
    }
}
