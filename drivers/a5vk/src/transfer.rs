//! Host-testable linear-image transfer, blit, clear, and barrier planning.
//!
//! The A5xx sysmem path uses linear images with 256-byte row pitch.  These
//! routines validate and execute buffer/image copies, clears, and scaled blits
//! on a plain byte slice so the same logic can be exercised on the host and
//! used as the correctness fallback before the `RB_2D` blit path is enabled.

use std::collections::HashMap;
use std::fmt;

use ash::vk;

use crate::pm4::{Pm4Builder, Pm4Error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferError {
    InvalidArgument,
    UnsupportedFormat,
    OutOfBounds,
    OutOfHostMemory,
    MismatchedLayout,
}

impl fmt::Display for TransferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TransferError {}

pub const ROW_PITCH_ALIGN: u64 = 256;

/// These Vulkan packed formats use the same byte order as their unpacked
/// RGBA equivalents on the little-endian XP8.
pub fn canonical_color_format(format: vk::Format) -> vk::Format {
    match format {
        vk::Format::A8B8G8R8_UNORM_PACK32 => vk::Format::R8G8B8A8_UNORM,
        vk::Format::A8B8G8R8_SNORM_PACK32 => vk::Format::R8G8B8A8_SNORM,
        vk::Format::A8B8G8R8_UINT_PACK32 => vk::Format::R8G8B8A8_UINT,
        vk::Format::A8B8G8R8_SINT_PACK32 => vk::Format::R8G8B8A8_SINT,
        vk::Format::A8B8G8R8_SRGB_PACK32 => vk::Format::R8G8B8A8_SRGB,
        _ => format,
    }
}

pub fn bytes_per_pixel(format: vk::Format) -> Option<u32> {
    match canonical_color_format(format) {
        vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => Some(1),
        vk::Format::D16_UNORM | vk::Format::B4G4R4A4_UNORM_PACK16
        | vk::Format::R5G6B5_UNORM_PACK16 | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::R8G8_UNORM | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT | vk::Format::R16_UINT | vk::Format::R16_SINT => Some(2),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT => Some(4),
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => Some(8),
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some(16),
        _ => None,
    }
}

/// A BC image stores four-by-four texel blocks in 8 or 16 bytes.
pub fn bc_block_bytes(format: vk::Format) -> Option<u32> {
    match format {
        vk::Format::BC1_RGB_UNORM_BLOCK | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC1_RGBA_UNORM_BLOCK | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => Some(8),
        vk::Format::BC2_UNORM_BLOCK | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK | vk::Format::BC7_SRGB_BLOCK => Some(16),
        _ => None,
    }
}

pub fn format_block_bytes(format: vk::Format) -> Option<u32> {
    bytes_per_pixel(format).or_else(|| bc_block_bytes(format))
}

pub fn format_block_extent(format: vk::Format) -> u32 {
    if bc_block_bytes(format).is_some() { 4 } else { 1 }
}

pub fn is_uint_format(format: vk::Format) -> bool {
    matches!(
        canonical_color_format(format),
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32A32_UINT
    )
}

pub fn is_sint_format(format: vk::Format) -> bool {
    matches!(
        canonical_color_format(format),
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32A32_SINT
    )
}

pub fn is_integer_format(format: vk::Format) -> bool {
    is_uint_format(format) || is_sint_format(format)
}

pub fn is_depth_format(format: vk::Format) -> bool {
    matches!(format, vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT)
}

/// A508 TILE5_3 layout: 4KiB macrotiles contain a 4x4 array of 256-byte
/// microtiles. Each microtile starts with a Morton-ordered 4x4 texel block;
/// subsequent 4x4 blocks are horizontal. The bank index is XOR-swizzled.
/// If the pitch is a multiple of the memory bank size, the GPU also flips
/// address bits 13 to 15, so that tiles above each other are in other banks.
/// `bpp` is the size of all samples of a pixel.
/// Verified with D16 and D32 coordinate ramps with 1, 2 and 4 samples, at
/// pitches from 256 to 32768 bytes.
fn tiled_depth_offset(pitch: u64, bpp: u32, x: u32, y: u32) -> u64 {
    let macro_width = 256 / bpp;
    let micro_width = 64 / bpp;
    let macro_base = u64::from(y / 16) * pitch * 16
        + u64::from(x / macro_width) * 4096;
    let local_x = x % macro_width;
    let local_y = y % 16;
    let tile_x = local_x / micro_width;
    let tile_y = local_y / 4;
    let bank = (if tile_x & 1 != 0 { 7 } else { 0 })
        ^ (if tile_x & 2 == 0 { 0 } else if bpp < 16 { 10 } else { 8 })
        ^ (if tile_y & 1 != 0 { 6 } else { 0 })
        ^ (if tile_y & 2 != 0 { 3 } else { 0 });
    let ix = local_x % micro_width;
    let iy = local_y % 4;
    let within = (ix & 1) + (iy & 1) * 2 + (ix & 2) * 2
        + (iy & 2) * 4 + (ix & !3) * 4;
    let mut flip = 0;
    if bpp >= 4 && pitch.is_multiple_of(1024) {
        flip |= ((tile_x ^ tile_y) >> 1 & 1) << 13;
    }
    if pitch.is_multiple_of(2048) {
        flip |= (y >> 4 & 1) << 14;
    }
    if pitch.is_multiple_of(4096) {
        flip |= (y >> 5 & 1) << 15;
    }
    (macro_base + u64::from(bank * 256 + within * bpp)) ^ u64::from(flip)
}

fn depth_aspect_bytes(format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<u32> {
    match (format, aspect) {
        (vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH) => Some(2),
        (vk::Format::D32_SFLOAT | vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::DEPTH) => Some(4),
        (vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::STENCIL) => Some(1),
        _ => None,
    }
}

fn depth_aspect_valid(format: vk::Format, aspect: vk::ImageAspectFlags) -> bool {
    depth_aspect_bytes(format, aspect).is_some()
        || (format == vk::Format::D24_UNORM_S8_UINT
            && aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL))
}

/// Copy the aspects of one pixel, which can have more than one sample.
fn copy_depth_aspects(format: vk::Format, aspect: vk::ImageAspectFlags, src: &[u8], dst: &mut [u8]) {
    if format != vk::Format::D24_UNORM_S8_UINT {
        dst.copy_from_slice(src);
        return;
    }
    for (src, dst) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            dst[..3].copy_from_slice(&src[..3]);
        }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            dst[3] = src[3];
        }
    }
}

/// A5xx tiled depth surfaces use 16-row tiles for both two- and four-byte
/// depth formats. Their allocation must cover complete tiles.
fn storage_rows(format: vk::Format, height: u64) -> u64 {
    if is_depth_format(format) {
        (height + 15) & !15
    } else {
        height.div_ceil(u64::from(format_block_extent(format)))
    }
}

/// A5xx ARRAY_PITCH addresses array layers and volume slices in 4 KiB
/// units. Leave ordinary single-layer 2D geometry unchanged.
fn align_texture_layer(size: u64) -> Result<u64, TransferError> {
    size.checked_add(4095).map(|value| value & !4095)
        .ok_or(TransferError::OutOfBounds)
}

fn texture_slice_pitch(
    format: vk::Format,
    row_pitch: u64,
    height: u64,
    volume: bool,
) -> Result<u64, TransferError> {
    let size = row_pitch.checked_mul(storage_rows(format, height))
        .ok_or(TransferError::OutOfBounds)?;
    if volume { align_texture_layer(size) } else { Ok(size) }
}

pub fn image_pitch_alignment(format: vk::Format) -> u64 {
    bc_block_bytes(format).map_or(ROW_PITCH_ALIGN, |bytes| u64::from(bytes) * 64)
}

pub fn row_pitch_bytes(width: u32, bpp: u32) -> u64 {
    ((u64::from(width) * u64::from(bpp) + ROW_PITCH_ALIGN - 1)
        / ROW_PITCH_ALIGN
        * ROW_PITCH_ALIGN)
        .max(4)
}

/// Geometry for a linear image with all mip levels of each array layer packed
/// consecutively.  This matches `image_geometry` in `icd.rs`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageGeometry {
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    volume: bool,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub bpp: u32,
    pub row_pitch: u64,
    pub slice_pitch: u64,
    pub size: u64,
}

impl ImageGeometry {
    pub fn new(
        format: vk::Format,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
    ) -> Result<Self, TransferError> {
        Self::new_with_samples(format, width, height, mip_levels, array_layers, 1)
    }

    pub fn new_with_samples(
        format: vk::Format,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
    ) -> Result<Self, TransferError> {
        Self::new_layout(format, width, height, 1, mip_levels, array_layers, samples, false)
    }

    pub fn new_3d(
        format: vk::Format,
        width: u32,
        height: u32,
        depth: u32,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
    ) -> Result<Self, TransferError> {
        Self::new_layout(format, width, height, depth, mip_levels, array_layers, samples, true)
    }

    fn new_layout(
        format: vk::Format,
        width: u32,
        height: u32,
        depth: u32,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        volume: bool,
    ) -> Result<Self, TransferError> {
        let format = canonical_color_format(format);
        let bpp = format_block_bytes(format).ok_or(TransferError::UnsupportedFormat)?;
        if width == 0
            || height == 0
            || depth == 0
            || mip_levels == 0
            || array_layers == 0
            || !matches!(samples, 1 | 2 | 4)
            || (bc_block_bytes(format).is_some() && samples != 1)
            || (volume && (array_layers != 1 || samples != 1 || is_depth_format(format)))
        {
            return Err(TransferError::InvalidArgument);
        }
        let sample_bpp = bpp
            .checked_mul(samples)
            .ok_or(TransferError::OutOfBounds)?;
        let alignment = image_pitch_alignment(format);
        let raw_pitch = u64::from(width.div_ceil(format_block_extent(format))) * u64::from(sample_bpp);
        let row_pitch = raw_pitch.div_ceil(alignment) * alignment;
        let mut geometry = Self {
            format, width, height, depth, volume, mip_levels, array_layers,
            samples, bpp, row_pitch, slice_pitch: 0, size: 0,
        };
        geometry.slice_pitch = geometry.mip_slice_pitch(0)?;
        let mut layer_bytes = 0u64;
        for level in 0..mip_levels {
            let slice = geometry.mip_slice_pitch(level)?;
            let depth = u64::from(geometry.mip_depth(level)?);
            layer_bytes = layer_bytes.checked_add(slice.checked_mul(depth).ok_or(TransferError::OutOfBounds)?)
                .ok_or(TransferError::OutOfBounds)?;
        }
        // A5xx array/volume texture descriptors express layer spacing in 4KiB
        // units. Non-array 2D allocations need no additional inter-layer pad.
        if array_layers > 1 {
            layer_bytes = align_texture_layer(layer_bytes)?;
        }
        geometry.size = layer_bytes.checked_mul(u64::from(array_layers))
            .ok_or(TransferError::OutOfBounds)?;
        Ok(geometry)
    }

    pub fn mip_extent(&self, mip_level: u32) -> Result<(u32, u32, u64), TransferError> {
        if mip_level >= self.mip_levels {
            return Err(TransferError::OutOfBounds);
        }
        let shift = mip_level.min(31);
        let width = (self.width >> shift).max(1);
        let height = (self.height >> shift).max(1);
        // As in Mesa fdl_pitch, minify the actual level-zero pitch, then
        // round up to the descriptor's pitch alignment. Minifying width
        // independently would disagree for non-power-of-two padded widths.
        let minified_pitch = (self.row_pitch >> shift).max(1);
        let alignment = image_pitch_alignment(self.format);
        let pitch = minified_pitch.div_ceil(alignment) * alignment;
        Ok((width, height, pitch))
    }

    pub fn mip_depth(&self, mip_level: u32) -> Result<u32, TransferError> {
        if mip_level >= self.mip_levels {
            return Err(TransferError::OutOfBounds);
        }
        Ok((self.depth >> mip_level.min(31)).max(1))
    }

    pub fn mip_slice_pitch(&self, mip_level: u32) -> Result<u64, TransferError> {
        let (_, height, pitch) = self.mip_extent(mip_level)?;
        if !self.volume {
            return texture_slice_pitch(self.format, pitch, u64::from(height), false);
        }
        // A5xx stops minifying volume slice strides after level 1 once the
        // previous stride fits in TEX_CONST_3.MIN_LAYERSZ (15 pages).
        let mut size = 0;
        for level in 0..=mip_level {
            if level <= 1 || size > 0xf000 {
                let (_, h, row) = self.mip_extent(level)?;
                size = texture_slice_pitch(self.format, row, u64::from(h), true)?;
            }
        }
        Ok(size)
    }

    /// Byte offset of a mip level in a layer.  All layers have identical
    /// layout and layer 0 starts at offset zero.
    pub fn mip_offset(&self, mip_level: u32) -> Result<u64, TransferError> {
        if mip_level >= self.mip_levels {
            return Err(TransferError::OutOfBounds);
        }
        let mut offset = 0u64;
        for level in 0..mip_level {
            let slice = self.mip_slice_pitch(level)?;
            let depth = u64::from(self.mip_depth(level)?);
            offset = offset.checked_add(slice.checked_mul(depth).ok_or(TransferError::OutOfBounds)?)
                .ok_or(TransferError::OutOfBounds)?;
        }
        Ok(offset)
    }

    pub fn layer_stride(&self) -> u64 {
        self.size / u64::from(self.array_layers.max(1))
    }

    pub fn subresource_offset(&self, mip_level: u32, layer: u32) -> Result<u64, TransferError> {
        if layer >= self.array_layers {
            return Err(TransferError::OutOfBounds);
        }
        let layer_offset = self
            .layer_stride()
            .checked_mul(u64::from(layer))
            .ok_or(TransferError::OutOfBounds)?;
        layer_offset
            .checked_add(self.mip_offset(mip_level)?)
            .ok_or(TransferError::OutOfBounds)
    }

    pub fn subresource_slice_offset(
        &self,
        mip_level: u32,
        layer: u32,
        z: u32,
    ) -> Result<u64, TransferError> {
        let depth = self.mip_depth(mip_level)?;
        if z >= depth {
            return Err(TransferError::OutOfBounds);
        }
        let base = self.subresource_offset(mip_level, layer)?;
        let z_off = self
            .mip_slice_pitch(mip_level)?
            .checked_mul(u64::from(z))
            .ok_or(TransferError::OutOfBounds)?;
        base.checked_add(z_off).ok_or(TransferError::OutOfBounds)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageCopyRegion {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub aspect_mask: vk::ImageAspectFlags,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub image_offset: vk::Offset3D,
    pub image_extent: vk::Extent3D,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageBlitRegion {
    pub src_aspect_mask: vk::ImageAspectFlags,
    pub src_mip_level: u32,
    pub src_base_array_layer: u32,
    pub src_layer_count: u32,
    pub src_offsets: [vk::Offset3D; 2],
    pub dst_aspect_mask: vk::ImageAspectFlags,
    pub dst_mip_level: u32,
    pub dst_base_array_layer: u32,
    pub dst_layer_count: u32,
    pub dst_offsets: [vk::Offset3D; 2],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageImageCopy {
    pub src_aspect_mask: vk::ImageAspectFlags,
    pub src_mip_level: u32,
    pub src_base_array_layer: u32,
    pub src_layer_count: u32,
    pub src_offset: vk::Offset3D,
    pub dst_aspect_mask: vk::ImageAspectFlags,
    pub dst_mip_level: u32,
    pub dst_base_array_layer: u32,
    pub dst_layer_count: u32,
    pub dst_offset: vk::Offset3D,
    pub extent: vk::Extent3D,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SubresourceRange {
    pub aspect_mask: vk::ImageAspectFlags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlitFilter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheAction {
    pub flush_color: bool,
    pub invalidate_uche: bool,
    pub clean_cache: bool,
}

impl CacheAction {
    pub fn is_empty(self) -> bool {
        !self.flush_color && !self.invalidate_uche && !self.clean_cache
    }

    pub fn merge(&mut self, other: CacheAction) {
        self.flush_color |= other.flush_color;
        self.invalidate_uche |= other.invalidate_uche;
        self.clean_cache |= other.clean_cache;
    }
}

/// Cache work needed before a graphics draw and whether the color cache tags
/// must be invalidated first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawHazards {
    pub action: CacheAction,
    pub invalidate_color: bool,
}

/// Tracks pending RB_CCU color writes and GPU cache writes across commands.
///
/// A5xx color writes stay in the Color/Depth Cache Unit until a CCU flush.
/// The driver keeps them dirty while consecutive draws target the same
/// framebuffer, and flushes only when the target changes, a draw samples the
/// target, a CPU transfer accesses the image, or the queue submission ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HazardTracker {
    color_dirty: bool,
    /// Address and memory of each color target of the last draw.
    color_targets: Vec<(u64, u64)>,
    cache_dirty: bool,
    uche_stale: bool,
    color_invalidate_needed: bool,
    /// A deferred barrier needs the dirty color lines in memory before the
    /// next draw, also when that draw has the same target.
    color_flush_pending: bool,
}

impl Default for HazardTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl HazardTracker {
    pub fn new() -> Self {
        Self {
            color_dirty: false,
            color_targets: Vec::new(),
            cache_dirty: false,
            uche_stale: false,
            color_invalidate_needed: true,
            color_flush_pending: false,
        }
    }

    pub fn color_dirty(&self) -> bool {
        self.color_dirty
    }

    pub fn cache_dirty(&self) -> bool {
        self.cache_dirty
    }

    /// Plan the cache prelude for a draw into `targets` (address and memory of
    /// each color target), with `read_memories` listing the memory objects the
    /// draw reads (vertex/index buffers, UBOs, textures).
    pub fn before_draw(
        &mut self,
        targets: &[(u64, u64)],
        read_memories: &[u64],
    ) -> DrawHazards {
        let mut action = CacheAction::default();
        let target_changed = self.color_targets != targets;
        let reads_target_color = self.color_dirty
            && self.color_targets.iter().any(|(_, memory)| read_memories.contains(memory));
        let flush_color = self.color_dirty
            && (target_changed || reads_target_color || self.color_flush_pending);
        self.color_flush_pending = false;
        if flush_color {
            action.flush_color = true;
            action.clean_cache = true;
            self.color_dirty = false;
            self.color_targets.clear();
            self.color_invalidate_needed = true;
        }
        if self.cache_dirty {
            action.clean_cache = true;
            self.cache_dirty = false;
        }
        if self.uche_stale {
            action.invalidate_uche = true;
        }
        let invalidate_color = if self.color_dirty {
            // The dirty CCU lines belong to this same target; invalidating
            // them here would discard the previous draws.
            false
        } else {
            self.color_invalidate_needed || target_changed
        };
        if invalidate_color {
            self.color_invalidate_needed = false;
        }
        DrawHazards { action, invalidate_color }
    }

    /// Record that a draw wrote color for `targets` into the CCU.
    pub fn record_color_write(&mut self, targets: &[(u64, u64)]) {
        self.color_dirty = true;
        self.color_targets.clear();
        self.color_targets.extend_from_slice(targets);
        self.color_invalidate_needed = false;
    }

    /// Record a non-color GPU write that still needs a cache
    /// clean before another client observes it.
    pub fn record_gpu_write(&mut self) {
        self.cache_dirty = true;
    }

    /// Return the barrier needed to make all outstanding GPU writes visible to
    /// the host or to an external consumer, and clear those pending bits.
    pub fn pending_visible(&mut self) -> CacheAction {
        let mut action = CacheAction::default();
        self.color_flush_pending = false;
        if self.color_dirty {
            action.flush_color = true;
            action.clean_cache = true;
            self.color_dirty = false;
            self.color_targets.clear();
            self.color_invalidate_needed = true;
        }
        if self.cache_dirty {
            action.clean_cache = true;
            self.cache_dirty = false;
        }
        action
    }

    /// Return the barrier needed before a CPU transfer reads or writes mapped
    /// memory, and mark the CPU access on the tracker.
    pub fn before_cpu_access(&mut self, write: bool) -> CacheAction {
        let action = self.pending_visible();
        self.color_invalidate_needed = true;
        if write {
            self.uche_stale = true;
        }
        action
    }

    /// Record an application barrier without a submit.
    ///
    /// The tracker knows which writes are still in a cache, so only dirty
    /// color needs a note here. The other work of a barrier is already in the
    /// streams:
    /// - Each draw and dispatch starts with a UCHE invalidation. It comes
    ///   after the flush that `before_draw` asks for, so the order is always
    ///   flush, then invalidate.
    /// - Each dispatch ends with a cache flush. `cache_dirty` covers the other
    ///   GPU writes.
    /// - CPU operations and the end of a submission call `pending_visible`.
    pub fn defer_barrier(&mut self, action: CacheAction) {
        if self.color_dirty {
            self.color_flush_pending |= action.flush_color || action.invalidate_uche;
        } else {
            // Another client can have written the target.
            self.color_invalidate_needed = true;
        }
    }

    /// Consume pending state covered by an application-issued cache barrier.
    pub fn note_barrier(&mut self, action: CacheAction) {
        if action.flush_color {
            self.color_dirty = false;
            self.color_targets.clear();
            self.color_invalidate_needed = true;
            self.color_flush_pending = false;
        }
        if action.clean_cache {
            self.cache_dirty = false;
        }
        if action.invalidate_uche {
            self.uche_stale = false;
            self.cache_dirty = false;
        }
    }
}

/// Plan cache operations for a pipeline barrier.  GPU color writes need a CCU
/// flush before another client observes them; any stage that may read newly
/// uploaded or GPU-written memory needs a UCHE invalidation.  The A5xx path is
/// synchronous at submit, so this is a conservative superset that keeps the
/// command stream correct once draws become cached.
pub fn barrier_cache_action(
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> CacheAction {
    let color_write = (src_stage.intersects(
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::TRANSFER,
    ) && src_access.intersects(vk::AccessFlags::COLOR_ATTACHMENT_WRITE))
        || (src_stage.intersects(vk::PipelineStageFlags::TRANSFER)
            && src_access.intersects(vk::AccessFlags::TRANSFER_WRITE));
    let read_or_sample = dst_stage.intersects(
        vk::PipelineStageFlags::FRAGMENT_SHADER
            | vk::PipelineStageFlags::VERTEX_SHADER
            | vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
    ) && dst_access.intersects(
        vk::AccessFlags::SHADER_READ
            | vk::AccessFlags::TRANSFER_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::MEMORY_READ,
    );
    CacheAction {
        flush_color: color_write,
        invalidate_uche: read_or_sample,
        clean_cache: false,
    }
}

/// Emit the A5xx packets for a barrier cache operation.  `flush_color` uses
/// `PC_CCU_FLUSH_COLOR_TS` to drain color writes, and `invalidate_uche`
/// invalidates UCHE before any subsequent shader or transfer read.
pub fn emit_cache_barrier(
    action: CacheAction,
    control_addr: u64,
    seqno: u32,
) -> Result<Vec<u32>, Pm4Error> {
    if action.is_empty() {
        return Ok(Vec::new());
    }
    let mut b = Pm4Builder::new();
    if action.invalidate_uche {
        b.emit_pkt4(0x0e91, &[0, 0, 0, 0, 0x12])?;
    }
    if action.flush_color {
        b.emit_pkt7(
            0x46,
            &[0x1d, control_addr as u32, (control_addr >> 32) as u32, seqno],
        )?;
    }
    if action.invalidate_uche || action.clean_cache {
        b.emit_pkt7(
            0x46,
            &[4, control_addr as u32, (control_addr >> 32) as u32, seqno],
        )?;
    }
    b.emit_wait_for_idle()?;
    Ok(b.into_dwords())
}

/// Tracks the current `VkImageLayout` of each `(mip, layer)` subresource.
#[derive(Clone, Default)]
pub struct LayoutTracker {
    layouts: HashMap<(u32, u32), vk::ImageLayout>,
}

impl LayoutTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn layout(&self, mip_level: u32, layer: u32) -> vk::ImageLayout {
        self.layouts
            .get(&(mip_level, layer))
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED)
    }

    pub fn set(&mut self, mip_level: u32, layer: u32, layout: vk::ImageLayout) {
        self.layouts.insert((mip_level, layer), layout);
    }

    pub fn transition(
        &mut self,
        range: &SubresourceRange,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) -> Result<(), TransferError> {
        let level_end = if range.level_count == 0 {
            range.base_mip_level.saturating_add(1)
        } else {
            range.base_mip_level
                .checked_add(range.level_count)
                .ok_or(TransferError::InvalidArgument)?
        };
        let layer_end = if range.layer_count == 0 {
            range.base_array_layer.saturating_add(1)
        } else {
            range.base_array_layer
                .checked_add(range.layer_count)
                .ok_or(TransferError::InvalidArgument)?
        };
        if level_end <= range.base_mip_level || layer_end <= range.base_array_layer {
            return Err(TransferError::InvalidArgument);
        }
        for level in range.base_mip_level..level_end {
            for layer in range.base_array_layer..layer_end {
                let current = self.layout(level, layer);
                if old_layout != vk::ImageLayout::UNDEFINED && current != old_layout {
                    return Err(TransferError::MismatchedLayout);
                }
                self.set(level, layer, new_layout);
            }
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.layouts.clear();
    }
}

fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 255 {
        return sign | 0x7c00 | if mantissa != 0 { 0x0200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 31 {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x0080_0000;
        let shift = (14 - half_exponent) as u32;
        let rounded = (significand + (1 << (shift - 1)) - 1 + ((significand >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    // Round to nearest, ties to even. A mantissa carry advances the exponent.
    let rounded = (mantissa + 0x0fff + ((mantissa >> 13) & 1)) >> 13;
    sign | (((half_exponent as u16) << 10) + rounded as u16)
}

fn half_to_float(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

fn ufloat_to_f32(bits: u32, mant_bits: u32) -> f32 {
    let exp = (bits >> mant_bits) & 0x1f;
    let mant = bits & ((1 << mant_bits) - 1);
    if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            (mant as f32) * 2.0f32.powi(-14 - mant_bits as i32)
        }
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits(((exp + 127 - 15) << 23) | (mant << (23 - mant_bits)))
    }
}

fn f32_to_ufloat(value: f32, mant_bits: u32) -> u32 {
    if value.is_nan() {
        return (0x1f << mant_bits) | 1;
    }
    if value <= 0.0 {
        return 0;
    }
    if value.is_infinite() {
        return 0x1f << mant_bits;
    }
    let h = u32::from(float_to_half(value));
    let shift = 10 - mant_bits;
    (h >> shift) & ((1 << (5 + mant_bits)) - 1)
}

fn encode_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    const MAX_RGB9E5: f32 = (511.0 / 512.0) * 65536.0;
    let rc = r.clamp(0.0, MAX_RGB9E5);
    let gc = g.clamp(0.0, MAX_RGB9E5);
    let bc = b.clamp(0.0, MAX_RGB9E5);
    let max_c = rc.max(gc).max(bc);
    if max_c == 0.0 || max_c.is_nan() {
        return 0;
    }
    let mut exp_shared = ((max_c.log2().floor() as i32).max(-16) + 1 + 15).clamp(0, 31);
    let mut denom = 2.0f32.powi(exp_shared - 24);
    if (max_c / denom + 0.5).floor() >= 512.0 && exp_shared < 31 {
        exp_shared += 1;
        denom *= 2.0;
    }
    let rm = ((rc / denom + 0.5).floor() as u32).min(511);
    let gm = ((gc / denom + 0.5).floor() as u32).min(511);
    let bm = ((bc / denom + 0.5).floor() as u32).min(511);
    rm | (gm << 9) | (bm << 18) | ((exp_shared as u32) << 27)
}

pub fn clear_color_bytes(format: vk::Format, color: [f32; 4]) -> Option<[u8; 16]> {
    let format = canonical_color_format(format);
    let mut out = [0u8; 16];
    let clamp_u8 = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    match format {
        vk::Format::R8_UNORM => out[0] = clamp_u8(color[0]),
        vk::Format::R8G8_UNORM => {
            out[0] = clamp_u8(color[0]);
            out[1] = clamp_u8(color[1]);
        }
        vk::Format::R8_SNORM | vk::Format::R8G8_SNORM | vk::Format::R8G8B8A8_SNORM => {
            let count = bytes_per_pixel(format)? as usize;
            for (dst, value) in out[..count].iter_mut().zip(color) {
                *dst = ((value.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8;
            }
        }
        vk::Format::R16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16G16B16A16_SFLOAT => {
            let count = bytes_per_pixel(format)? as usize / 2;
            for (i, value) in color.into_iter().take(count).enumerate() {
                out[i*2..i*2+2].copy_from_slice(&float_to_half(value).to_le_bytes());
            }
        }
        vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT => {
            let count = bytes_per_pixel(format)? as usize / 4;
            for (i, value) in color.into_iter().take(count).enumerate() {
                out[i*4..i*4+4].copy_from_slice(&value.to_le_bytes());
            }
        }
        vk::Format::B4G4R4A4_UNORM_PACK16 | vk::Format::R5G6B5_UNORM_PACK16 |
        vk::Format::A1R5G5B5_UNORM_PACK16 | vk::Format::A2B10G10R10_UNORM_PACK32 => {
            let unorm = |channel: usize, max: u32| -> u32 {
                (color[channel].clamp(0.0, 1.0) * max as f32).round() as u32
            };
            let packed = match format {
                vk::Format::B4G4R4A4_UNORM_PACK16 =>
                    (unorm(2, 15) << 12) | (unorm(1, 15) << 8) | (unorm(0, 15) << 4) | unorm(3, 15),
                vk::Format::R5G6B5_UNORM_PACK16 =>
                    (unorm(0, 31) << 11) | (unorm(1, 63) << 5) | unorm(2, 31),
                vk::Format::A1R5G5B5_UNORM_PACK16 =>
                    (unorm(3, 1) << 15) | (unorm(0, 31) << 10) | (unorm(1, 31) << 5) | unorm(2, 31),
                _ => unorm(0, 1023) | (unorm(1, 1023) << 10) | (unorm(2, 1023) << 20) | (unorm(3, 3) << 30),
            };
            let count = bytes_per_pixel(format)? as usize;
            out[..count].copy_from_slice(&packed.to_le_bytes()[..count]);
        }
        vk::Format::B10G11R11_UFLOAT_PACK32 => {
            let packed = f32_to_ufloat(color[0], 6)
                | (f32_to_ufloat(color[1], 6) << 11)
                | (f32_to_ufloat(color[2], 5) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
        }
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => {
            let packed = encode_rgb9e5(color[0], color[1], color[2]);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
        }
        vk::Format::R8G8B8A8_UINT => {
            for (dst, value) in out.iter_mut().zip(color) {
                *dst = value.clamp(0.0, 255.0) as u8;
            }
        }
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            out[0] = clamp_u8(color[0]);
            out[1] = clamp_u8(color[1]);
            out[2] = clamp_u8(color[2]);
            out[3] = clamp_u8(color[3]);
        }
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            out[0] = clamp_u8(color[2]);
            out[1] = clamp_u8(color[1]);
            out[2] = clamp_u8(color[0]);
            out[3] = clamp_u8(color[3]);
        }
        vk::Format::R32G32B32A32_SFLOAT => {
            for (i, v) in color.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        vk::Format::R32G32B32A32_UINT => {
            for (i, v) in color.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&(v.clamp(0.0, u32::MAX as f32) as u32).to_le_bytes());
            }
        }
        vk::Format::R32G32B32A32_SINT => {
            for (i, v) in color.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&(*v as i32).to_le_bytes());
            }
        }
        vk::Format::D16_UNORM => {
            let value = (color[0].clamp(0.0, 1.0) * u16::MAX as f32).round() as u16;
            out[..2].copy_from_slice(&value.to_le_bytes());
        }
        vk::Format::D32_SFLOAT => out[0..4].copy_from_slice(&color[0].to_bits().to_le_bytes()),
        _ => return None,
    }
    Some(out)
}

/// The aspect a format's single plane is addressed with: depth for
/// depth formats, color for every other supported format. Only the uniform
/// clear uses this: A5xx stores depth in a tiled layout that the CPU copy
/// paths do not understand, so buffer/image copies of the depth aspect stay
/// unsupported rather than returning scrambled data.
fn plane_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if is_depth_format(format) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

fn validate_copy_geometry(
    geometry: &ImageGeometry,
    region: &ImageCopyRegion,
) -> Result<(u64, u64, u64, u64, u64), TransferError> {
    if geometry.samples != 1
        || !region.aspect_mask.contains(vk::ImageAspectFlags::COLOR)
        || region.image_extent.depth == 0
        || region.layer_count == 0
        || (region.image_extent.depth > 1 && region.layer_count != 1)
    {
        return Err(TransferError::UnsupportedFormat);
    }
    let (w, h, image_pitch) = geometry.mip_extent(region.mip_level)?;
    let d = geometry.mip_depth(region.mip_level)?;
    if region.image_offset.x < 0
        || region.image_offset.y < 0
        || region.image_offset.z < 0
        || region.image_extent.width == 0
        || region.image_extent.height == 0
        || region.image_offset.x as u64 + u64::from(region.image_extent.width) > u64::from(w)
        || region.image_offset.y as u64 + u64::from(region.image_extent.height) > u64::from(h)
        || region.image_offset.z as u64 + u64::from(region.image_extent.depth) > u64::from(d)
        || region.base_array_layer + region.layer_count > geometry.array_layers
    {
        return Err(TransferError::OutOfBounds);
    }
    let bpp = u64::from(geometry.bpp);
    let block = format_block_extent(geometry.format);
    if region.image_offset.x as u32 % block != 0 || region.image_offset.y as u32 % block != 0
        || (region.image_extent.width % block != 0 && region.image_offset.x as u32 + region.image_extent.width != w)
        || (region.image_extent.height % block != 0 && region.image_offset.y as u32 + region.image_extent.height != h)
        || region.buffer_row_length % block != 0 || region.buffer_image_height % block != 0
    {
        return Err(TransferError::InvalidArgument);
    }
    let width_bytes = u64::from(region.image_extent.width.div_ceil(block)) * bpp;
    let rows = region.image_extent.height.div_ceil(block);
    let buffer_row_pitch = if region.buffer_row_length == 0 {
        width_bytes
    } else {
        if u64::from(region.buffer_row_length / block) * bpp < width_bytes {
            return Err(TransferError::InvalidArgument);
        }
        u64::from(region.buffer_row_length / block) * bpp
    };
    let buffer_image_height = if region.buffer_image_height == 0 {
        rows
    } else {
        if region.buffer_image_height < region.image_extent.height {
            return Err(TransferError::InvalidArgument);
        }
        region.buffer_image_height / block
    };
    let layer_pitch = buffer_row_pitch
        .checked_mul(u64::from(buffer_image_height))
        .ok_or(TransferError::OutOfBounds)?;
    Ok((
        width_bytes,
        image_pitch,
        buffer_row_pitch,
        layer_pitch,
        u64::from(rows),
    ))
}

fn for_each_depth_buffer_texel(
    geometry: &ImageGeometry,
    regions: &[ImageCopyRegion],
    mut copy: impl FnMut(usize, usize, vk::ImageAspectFlags) -> Result<(), TransferError>,
) -> Result<(), TransferError> {
    if geometry.samples != 1 || geometry.volume || !is_depth_format(geometry.format) {
        return Err(TransferError::UnsupportedFormat);
    }
    for region in regions {
        let bytes = depth_aspect_bytes(geometry.format, region.aspect_mask)
            .ok_or(TransferError::UnsupportedFormat)?;
        let (width, height, pitch) = geometry.mip_extent(region.mip_level)?;
        let x = u32::try_from(region.image_offset.x).map_err(|_| TransferError::OutOfBounds)?;
        let y = u32::try_from(region.image_offset.y).map_err(|_| TransferError::OutOfBounds)?;
        let w = region.image_extent.width;
        let h = region.image_extent.height;
        if region.image_offset.z != 0 || region.image_extent.depth != 1
            || region.layer_count == 0 || w == 0 || h == 0
            || x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
            || region.base_array_layer.checked_add(region.layer_count).is_none_or(|end| end > geometry.array_layers)
        {
            return Err(TransferError::OutOfBounds);
        }
        let row_length = if region.buffer_row_length == 0 { w } else { region.buffer_row_length };
        let image_height = if region.buffer_image_height == 0 { h } else { region.buffer_image_height };
        if row_length < w || image_height < h {
            return Err(TransferError::InvalidArgument);
        }
        let row_stride = u64::from(row_length) * u64::from(bytes);
        let layer_stride = row_stride.checked_mul(u64::from(image_height)).ok_or(TransferError::OutOfBounds)?;
        for layer in 0..region.layer_count {
            let base = geometry.subresource_offset(region.mip_level, region.base_array_layer + layer)?;
            let buffer_base = region.buffer_offset.checked_add(
                layer_stride.checked_mul(u64::from(layer)).ok_or(TransferError::OutOfBounds)?
            ).ok_or(TransferError::OutOfBounds)?;
            for row in 0..h {
                let buffer_row = buffer_base.checked_add(row_stride * u64::from(row))
                    .ok_or(TransferError::OutOfBounds)?;
                for col in 0..w {
                    let buf = buffer_row.checked_add(u64::from(col) * u64::from(bytes))
                        .ok_or(TransferError::OutOfBounds)?;
                    let img = base + tiled_depth_offset(pitch, geometry.bpp, x + col, y + row);
                    copy(
                        usize::try_from(buf).map_err(|_| TransferError::OutOfBounds)?,
                        usize::try_from(img).map_err(|_| TransferError::OutOfBounds)?,
                        region.aspect_mask,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn copy_depth_buffer_to_image(
    buffer: &[u8], image: &mut [u8], geometry: &ImageGeometry, regions: &[ImageCopyRegion],
) -> Result<(), TransferError> {
    for_each_depth_buffer_texel(geometry, regions, |buf, img, aspect| {
        let bytes = depth_aspect_bytes(geometry.format, aspect).ok_or(TransferError::UnsupportedFormat)? as usize;
        let src = buffer.get(buf..buf.checked_add(bytes).ok_or(TransferError::OutOfBounds)?)
            .ok_or(TransferError::OutOfBounds)?;
        let bpp = geometry.bpp as usize;
        let dst = image.get_mut(img..img.checked_add(bpp).ok_or(TransferError::OutOfBounds)?)
            .ok_or(TransferError::OutOfBounds)?;
        if geometry.format != vk::Format::D24_UNORM_S8_UINT {
            dst.copy_from_slice(src);
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            dst[3] = src[0];
        } else {
            dst[..3].copy_from_slice(&src[..3]);
        }
        Ok(())
    })
}

fn copy_depth_image_to_buffer(
    image: &[u8], buffer: &mut [u8], geometry: &ImageGeometry, regions: &[ImageCopyRegion],
) -> Result<(), TransferError> {
    for_each_depth_buffer_texel(geometry, regions, |buf, img, aspect| {
        let bytes = depth_aspect_bytes(geometry.format, aspect).ok_or(TransferError::UnsupportedFormat)? as usize;
        let bpp = geometry.bpp as usize;
        let src = image.get(img..img.checked_add(bpp).ok_or(TransferError::OutOfBounds)?)
            .ok_or(TransferError::OutOfBounds)?;
        let dst = buffer.get_mut(buf..buf.checked_add(bytes).ok_or(TransferError::OutOfBounds)?)
            .ok_or(TransferError::OutOfBounds)?;
        if geometry.format != vk::Format::D24_UNORM_S8_UINT {
            dst.copy_from_slice(src);
        } else if aspect == vk::ImageAspectFlags::STENCIL {
            dst[0] = src[3];
        } else {
            dst[..3].copy_from_slice(&src[..3]);
            dst[3] = 0;
        }
        Ok(())
    })
}

pub fn copy_buffer_to_image(
    buffer: &[u8],
    image: &mut [u8],
    geometry: &ImageGeometry,
    regions: &[ImageCopyRegion],
) -> Result<(), TransferError> {
    if image.len() as u64 > geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    if is_depth_format(geometry.format) {
        return copy_depth_buffer_to_image(buffer, image, geometry, regions);
    }
    for region in regions {
        let (width_bytes, image_pitch, row_pitch, layer_pitch, height) =
            validate_copy_geometry(geometry, region)?;
        let z0 = region.image_offset.z as u32;
        let slice_count = region.layer_count.max(region.image_extent.depth);
        for slice in 0..slice_count {
            let (layer, z) = if region.image_extent.depth > 1 {
                (0, z0 + slice)
            } else {
                (slice, z0)
            };
            let src_layer = region
                .buffer_offset
                .checked_add(layer_pitch.checked_mul(u64::from(slice)).ok_or(TransferError::OutOfBounds)?)
                .ok_or(TransferError::OutOfBounds)?;
            let dst_layer = geometry.subresource_slice_offset(
                region.mip_level,
                region.base_array_layer + layer,
                z,
            )?;
            let block = format_block_extent(geometry.format);
            let dst_x = u64::from(region.image_offset.x as u32 / block) * u64::from(geometry.bpp);
            let dst_y = u64::from(region.image_offset.y as u32 / block);
            for y in 0..height {
                let src_offset = src_layer
                    .checked_add(row_pitch.checked_mul(y).ok_or(TransferError::OutOfBounds)?)
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_offset = dst_layer
                    .checked_add(image_pitch.checked_mul(dst_y + y).ok_or(TransferError::OutOfBounds)?)
                    .and_then(|v| v.checked_add(dst_x))
                    .ok_or(TransferError::OutOfBounds)?;
                let src_end = src_offset
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_end = dst_offset
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                if src_end > buffer.len() as u64 || dst_end > image.len() as u64 {
                    return Err(TransferError::OutOfBounds);
                }
                image[dst_offset as usize..dst_end as usize]
                    .copy_from_slice(&buffer[src_offset as usize..src_end as usize]);
            }
        }
    }
    Ok(())
}

pub fn copy_image_to_buffer(
    image: &[u8],
    buffer: &mut [u8],
    geometry: &ImageGeometry,
    regions: &[ImageCopyRegion],
) -> Result<(), TransferError> {
    if image.len() as u64 > geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    if is_depth_format(geometry.format) {
        return copy_depth_image_to_buffer(image, buffer, geometry, regions);
    }
    for region in regions {
        let (width_bytes, image_pitch, row_pitch, layer_pitch, height) =
            validate_copy_geometry(geometry, region)?;
        let z0 = region.image_offset.z as u32;
        let slice_count = region.layer_count.max(region.image_extent.depth);
        for slice in 0..slice_count {
            let (layer, z) = if region.image_extent.depth > 1 {
                (0, z0 + slice)
            } else {
                (slice, z0)
            };
            let dst_layer = region
                .buffer_offset
                .checked_add(layer_pitch.checked_mul(u64::from(slice)).ok_or(TransferError::OutOfBounds)?)
                .ok_or(TransferError::OutOfBounds)?;
            let src_layer = geometry.subresource_slice_offset(
                region.mip_level,
                region.base_array_layer + layer,
                z,
            )?;
            let block = format_block_extent(geometry.format);
            let src_x = u64::from(region.image_offset.x as u32 / block) * u64::from(geometry.bpp);
            let src_y = u64::from(region.image_offset.y as u32 / block);
            for y in 0..height {
                let src_offset = src_layer
                    .checked_add(image_pitch.checked_mul(src_y + y).ok_or(TransferError::OutOfBounds)?)
                    .and_then(|v| v.checked_add(src_x))
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_offset = dst_layer
                    .checked_add(row_pitch.checked_mul(y).ok_or(TransferError::OutOfBounds)?)
                    .ok_or(TransferError::OutOfBounds)?;
                let src_end = src_offset
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_end = dst_offset
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                if src_end > image.len() as u64 || dst_end > buffer.len() as u64 {
                    return Err(TransferError::OutOfBounds);
                }
                buffer[dst_offset as usize..dst_end as usize]
                    .copy_from_slice(&image[src_offset as usize..src_end as usize]);
            }
        }
    }
    Ok(())
}

pub fn copy_image(
    src: &[u8],
    dst: &mut [u8],
    src_geometry: &ImageGeometry,
    dst_geometry: &ImageGeometry,
    regions: &[ImageImageCopy],
) -> Result<(), TransferError> {
    if src.len() as u64 > src_geometry.size || dst.len() as u64 > dst_geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    let depth_copy = is_depth_format(src_geometry.format) || is_depth_format(dst_geometry.format);
    if src_geometry.bpp != dst_geometry.bpp || (depth_copy && src_geometry.format != dst_geometry.format) {
        return Err(TransferError::UnsupportedFormat);
    }
    if src_geometry.samples != dst_geometry.samples {
        return Err(TransferError::UnsupportedFormat);
    }
    // A5xx images store every sample of a pixel consecutively, also in tiles.
    let bpp = u64::from(src_geometry.bpp) * u64::from(src_geometry.samples);
    for region in regions {
        let aspects_valid = if depth_copy {
            region.src_aspect_mask == region.dst_aspect_mask
                && depth_aspect_valid(src_geometry.format, region.src_aspect_mask)
        } else {
            region.src_aspect_mask == vk::ImageAspectFlags::COLOR
                && region.dst_aspect_mask == vk::ImageAspectFlags::COLOR
        };
        // A copy between a 2D and a 3D image pairs the layers of the one with
        // the slices of the other. The 3D side has one layer, and its depth
        // is the number of slices.
        let depth = region.extent.depth;
        let src_depth = if region.src_layer_count == 1 { depth } else { 1 };
        let dst_depth = if region.dst_layer_count == 1 { depth } else { 1 };
        let slices = u64::from(region.src_layer_count) * u64::from(src_depth);
        if !aspects_valid || region.src_layer_count == 0
            || slices != u64::from(region.dst_layer_count) * u64::from(dst_depth)
            || region.extent.width == 0
            || region.extent.height == 0
            || depth == 0
            || (depth > 1 && region.src_layer_count != 1 && region.dst_layer_count != 1)
            || region.src_offset.x < 0
            || region.src_offset.y < 0
            || region.src_offset.z < 0
            || region.dst_offset.x < 0
            || region.dst_offset.y < 0
            || region.dst_offset.z < 0
        {
            return Err(TransferError::InvalidArgument);
        }
        let (sw, sh, src_pitch) = src_geometry.mip_extent(region.src_mip_level)?;
        let (dw, dh, dst_pitch) = dst_geometry.mip_extent(region.dst_mip_level)?;
        let sd = src_geometry.mip_depth(region.src_mip_level)?;
        let dd = dst_geometry.mip_depth(region.dst_mip_level)?;
        let src_x = u64::from(region.src_offset.x as u32);
        let src_y = u64::from(region.src_offset.y as u32);
        let src_z = region.src_offset.z as u32;
        let dst_x = u64::from(region.dst_offset.x as u32);
        let dst_y = u64::from(region.dst_offset.y as u32);
        let dst_z = region.dst_offset.z as u32;
        let width = u64::from(region.extent.width);
        let height = u64::from(region.extent.height);
        let src_block = u64::from(format_block_extent(src_geometry.format));
        let dst_block = u64::from(format_block_extent(dst_geometry.format));
        let width_blocks = width.div_ceil(src_block);
        let height_blocks = height.div_ceil(src_block);
        if src_x + width > u64::from(sw)
            || src_y + height > u64::from(sh)
            || u64::from(src_z) + u64::from(src_depth) > u64::from(sd)
            || dst_x / dst_block + width_blocks > u64::from(dw).div_ceil(dst_block)
            || dst_y / dst_block + height_blocks > u64::from(dh).div_ceil(dst_block)
            || u64::from(dst_z) + u64::from(dst_depth) > u64::from(dd)
            || region.src_base_array_layer + region.src_layer_count > src_geometry.array_layers
            || region.dst_base_array_layer + region.dst_layer_count > dst_geometry.array_layers
        {
            return Err(TransferError::OutOfBounds);
        }
        if src_x % src_block != 0 || src_y % src_block != 0
            || dst_x % dst_block != 0 || dst_y % dst_block != 0
            || (width % src_block != 0 && src_x + width != u64::from(sw))
            || (height % src_block != 0 && src_y + height != u64::from(sh))
            || (src_block == dst_block && (dst_x + width > u64::from(dw)
                || dst_y + height > u64::from(dh)
                || (width % dst_block != 0 && dst_x + width != u64::from(dw))
                || (height % dst_block != 0 && dst_y + height != u64::from(dh))))
        {
            return Err(TransferError::InvalidArgument);
        }
        let (src_x, src_y, dst_x, dst_y) = (src_x / src_block, src_y / src_block, dst_x / dst_block, dst_y / dst_block);
        let height = height_blocks;
        let width_bytes = width_blocks.checked_mul(bpp).ok_or(TransferError::OutOfBounds)?;
        for slice in 0..slices as u32 {
            let src_base = src_geometry.subresource_slice_offset(
                region.src_mip_level,
                region.src_base_array_layer + if src_depth > 1 { 0 } else { slice },
                src_z + if src_depth > 1 { slice } else { 0 },
            )?;
            let dst_base = dst_geometry.subresource_slice_offset(
                region.dst_mip_level,
                region.dst_base_array_layer + if dst_depth > 1 { 0 } else { slice },
                dst_z + if dst_depth > 1 { slice } else { 0 },
            )?;
            if depth_copy {
                for y in 0..height {
                    for x in 0..width_blocks {
                        let so = src_base + tiled_depth_offset(src_pitch, bpp as u32,
                            (src_x + x) as u32, (src_y + y) as u32);
                        let doff = dst_base + tiled_depth_offset(dst_pitch, bpp as u32,
                            (dst_x + x) as u32, (dst_y + y) as u32);
                        let source = src.get(so as usize..(so + bpp) as usize)
                            .ok_or(TransferError::OutOfBounds)?;
                        let dest = dst.get_mut(doff as usize..(doff + bpp) as usize)
                            .ok_or(TransferError::OutOfBounds)?;
                        copy_depth_aspects(src_geometry.format, region.src_aspect_mask, source, dest);
                    }
                }
                continue;
            }
            for y in 0..height {
                let src_off = src_base
                    .checked_add(src_pitch.checked_mul(src_y + y).ok_or(TransferError::OutOfBounds)?)
                    .and_then(|v| v.checked_add(src_x.checked_mul(bpp).ok_or(TransferError::OutOfBounds).ok()?))
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_off = dst_base
                    .checked_add(dst_pitch.checked_mul(dst_y + y).ok_or(TransferError::OutOfBounds)?)
                    .and_then(|v| v.checked_add(dst_x.checked_mul(bpp).ok_or(TransferError::OutOfBounds).ok()?))
                    .ok_or(TransferError::OutOfBounds)?;
                let src_end = src_off
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_end = dst_off
                    .checked_add(width_bytes)
                    .ok_or(TransferError::OutOfBounds)?;
                if src_end > src.len() as u64 || dst_end > dst.len() as u64 {
                    return Err(TransferError::OutOfBounds);
                }
                dst[dst_off as usize..dst_end as usize]
                    .copy_from_slice(&src[src_off as usize..src_end as usize]);
            }
        }
    }
    Ok(())
}

fn srgb_to_linear_u8(value: u8) -> f32 {
    let c = f32::from(value) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(value: f32) -> u8 {
    let c = value.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Resolve a multisampled source image into a single-sample destination.
///
/// The A5xx sysmem layout stores each pixel's samples consecutively
/// (`format_bpp * samples` per pixel), matching Freedreno's `fdl5` layout.
pub fn resolve_image(
    src: &[u8],
    dst: &mut [u8],
    src_geometry: &ImageGeometry,
    dst_geometry: &ImageGeometry,
    regions: &[ImageImageCopy],
) -> Result<(), TransferError> {
    if src.len() as u64 > src_geometry.size || dst.len() as u64 > dst_geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    if src_geometry.samples <= 1
        || dst_geometry.samples != 1
        || src_geometry.format != dst_geometry.format
    {
        return Err(TransferError::UnsupportedFormat);
    }
    let bpp = u64::from(src_geometry.bpp);
    for region in regions {
        if !region.src_aspect_mask.contains(vk::ImageAspectFlags::COLOR)
            || !region.dst_aspect_mask.contains(vk::ImageAspectFlags::COLOR)
            || region.src_layer_count == 0
            || region.src_layer_count != region.dst_layer_count
            || region.extent.width == 0
            || region.extent.height == 0
            || region.extent.depth != 1
            || region.src_offset.x < 0
            || region.src_offset.y < 0
            || region.dst_offset.x < 0
            || region.dst_offset.y < 0
            || region.dst_offset.z < 0
        {
            return Err(TransferError::InvalidArgument);
        }
        let (sw, sh, src_pitch) = src_geometry.mip_extent(region.src_mip_level)?;
        let (dw, dh, dst_pitch) = dst_geometry.mip_extent(region.dst_mip_level)?;
        let sx = u64::from(region.src_offset.x as u32);
        let sy = u64::from(region.src_offset.y as u32);
        let dx = u64::from(region.dst_offset.x as u32);
        let dy = u64::from(region.dst_offset.y as u32);
        let width = u64::from(region.extent.width);
        let height = u64::from(region.extent.height);
        if sx + width > u64::from(sw)
            || sy + height > u64::from(sh)
            || dx + width > u64::from(dw)
            || dy + height > u64::from(dh)
            || region.src_base_array_layer + region.src_layer_count > src_geometry.array_layers
            || (!dst_geometry.volume
                && region.dst_base_array_layer + region.dst_layer_count > dst_geometry.array_layers)
        {
            return Err(TransferError::OutOfBounds);
        }
        let src_pixel_bytes = bpp
            .checked_mul(u64::from(src_geometry.samples))
            .ok_or(TransferError::OutOfBounds)?;
        let samples = src_geometry.samples;
        for layer in 0..region.src_layer_count {
            let src_base = src_geometry
                .subresource_offset(region.src_mip_level, region.src_base_array_layer + layer)?;
            // The layers of a view of a 3D image are its depth slices.
            let dst_layer = region.dst_base_array_layer + layer;
            let dst_base = if dst_geometry.volume {
                dst_geometry.subresource_slice_offset(
                    region.dst_mip_level, 0, region.dst_offset.z as u32 + dst_layer)?
            } else {
                dst_geometry.subresource_offset(region.dst_mip_level, dst_layer)?
            };
            for y in 0..height {
                let src_row = src_base
                    .checked_add(src_pitch.checked_mul(sy + y).ok_or(TransferError::OutOfBounds)?)
                    .ok_or(TransferError::OutOfBounds)?;
                let dst_row = dst_base
                    .checked_add(dst_pitch.checked_mul(dy + y).ok_or(TransferError::OutOfBounds)?)
                    .ok_or(TransferError::OutOfBounds)?;
                for x in 0..width {
                    let src_pixel = src_row
                        .checked_add((sx + x).checked_mul(src_pixel_bytes).ok_or(TransferError::OutOfBounds)?)
                        .ok_or(TransferError::OutOfBounds)?;
                    let dst_pixel = dst_row
                        .checked_add((dx + x).checked_mul(bpp).ok_or(TransferError::OutOfBounds)?)
                        .ok_or(TransferError::OutOfBounds)?;
                    let src_end = src_pixel
                        .checked_add(src_pixel_bytes)
                        .ok_or(TransferError::OutOfBounds)?;
                    let dst_end = dst_pixel.checked_add(bpp).ok_or(TransferError::OutOfBounds)?;
                    if src_end > src.len() as u64 || dst_end > dst.len() as u64 {
                        return Err(TransferError::OutOfBounds);
                    }
                    let s = &src[src_pixel as usize..src_end as usize];
                    let d = &mut dst[dst_pixel as usize..dst_end as usize];
                    if is_integer_format(src_geometry.format) {
                        d.copy_from_slice(&s[..bpp as usize]);
                        continue;
                    }
                    match src_geometry.format {
                        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB => {
                            let mut sums = [0.0f32; 4];
                            for sample in 0..samples as usize {
                                let base = sample * 4;
                                for c in 0..3 {
                                    sums[c] += srgb_to_linear_u8(s[base + c]);
                                }
                                sums[3] += f32::from(s[base + 3]) / 255.0;
                            }
                            for c in 0..3 {
                                d[c] = linear_to_srgb_u8(sums[c] / samples as f32);
                            }
                            d[3] = ((sums[3] / samples as f32) * 255.0)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        }
                        vk::Format::R8_UNORM
                        | vk::Format::R8G8_UNORM
                        | vk::Format::R8G8B8A8_UNORM
                        | vk::Format::B8G8R8A8_UNORM => {
                            let channels = bpp as usize;
                            for c in 0..channels {
                                let mut sum = 0u32;
                                for sample in 0..samples as usize {
                                    sum += u32::from(s[sample * channels + c]);
                                }
                                d[c] = ((sum + samples / 2) / samples) as u8;
                            }
                        }
                        _ => {
                            let mut sums = [0.0f32; 4];
                            let stride = bpp as usize;
                            for sample in 0..samples as usize {
                                let px = decode_pixel(
                                    &s[sample * stride..(sample + 1) * stride],
                                    src_geometry.format,
                                )
                                .ok_or(TransferError::UnsupportedFormat)?;
                                for c in 0..4 {
                                    sums[c] += px[c];
                                }
                            }
                            for c in 0..4 {
                                sums[c] /= samples as f32;
                            }
                            if !encode_pixel(sums, src_geometry.format, d) {
                                return Err(TransferError::UnsupportedFormat);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The bytes of one pixel for a raw VkClearColorValue. Integer formats keep
/// their words and sRGB formats get the linear to sRGB conversion.
pub fn clear_words_bytes(format: vk::Format, value: [u32; 4]) -> Option<[u8; 16]> {
    let mut float_color = value.map(f32::from_bits);
    let mut pixel = [0u8; 16];
    match canonical_color_format(format) {
        vk::Format::R8_UINT | vk::Format::R8G8_UINT | vk::Format::R8G8B8A8_UINT => {
            for (dst, word) in pixel.iter_mut().zip(value) {
                *dst = word.min(255) as u8;
            }
        }
        vk::Format::R8_SINT | vk::Format::R8G8_SINT | vk::Format::R8G8B8A8_SINT => {
            for (dst, word) in pixel.iter_mut().zip(value) {
                *dst = ((word as i32).clamp(-128, 127) as i8) as u8;
            }
        }
        vk::Format::A2B10G10R10_UINT_PACK32 => {
            let packed = (value[0].min(1023))
                | (value[1].min(1023) << 10)
                | (value[2].min(1023) << 20)
                | (value[3].min(3) << 30);
            pixel[0..4].copy_from_slice(&packed.to_le_bytes());
        }
        vk::Format::R16_UINT | vk::Format::R16G16_UINT | vk::Format::R16G16B16A16_UINT => {
            for (word, bytes) in value.iter().zip(pixel.chunks_exact_mut(2)) {
                bytes.copy_from_slice(&((*word).min(u16::MAX as u32) as u16).to_le_bytes());
            }
        }
        vk::Format::R16_SINT | vk::Format::R16G16_SINT | vk::Format::R16G16B16A16_SINT => {
            for (word, bytes) in value.iter().zip(pixel.chunks_exact_mut(2)) {
                bytes.copy_from_slice(&(((*word as i32).clamp(i16::MIN as i32, i16::MAX as i32)) as i16).to_le_bytes());
            }
        }
        vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32A32_UINT => {
            for (word, bytes) in value.iter().zip(pixel.chunks_exact_mut(4)) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
        }
        vk::Format::R8_UNORM => pixel[0] = (float_color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB => {
            for channel in &mut float_color[..3] {
                let linear = channel.clamp(0.0, 1.0);
                *channel = if linear <= 0.0031308 { 12.92 * linear }
                    else { 1.055 * linear.powf(1.0 / 2.4) - 0.055 };
            }
            pixel = clear_color_bytes(format, float_color)?;
        }
        _ => pixel = clear_color_bytes(format, float_color)?,
    }
    Some(pixel)
}

pub fn clear_color_image(
    image: &mut [u8],
    geometry: &ImageGeometry,
    color: [f32; 4],
    ranges: &[SubresourceRange],
) -> Result<(), TransferError> {
    let pixel = clear_color_bytes(geometry.format, color).ok_or(TransferError::UnsupportedFormat)?;
    clear_color_image_pixel(image, geometry, pixel, ranges)
}

/// VkClearColorValue is a union: integer clears must preserve the raw words.
pub fn clear_color_image_words(
    image: &mut [u8],
    geometry: &ImageGeometry,
    color: [u32; 4],
    ranges: &[SubresourceRange],
) -> Result<(), TransferError> {
    if geometry.format == vk::Format::D24_UNORM_S8_UINT {
        for range in ranges {
            let level_count = if range.level_count == 0 {
                geometry.mip_levels.saturating_sub(range.base_mip_level)
            } else { range.level_count };
            let layer_count = if range.layer_count == 0 {
                geometry.array_layers.saturating_sub(range.base_array_layer)
            } else { range.layer_count };
            let level_end = range.base_mip_level.checked_add(level_count).ok_or(TransferError::OutOfBounds)?;
            if level_end > geometry.mip_levels || layer_count == 0 {
                return Err(TransferError::OutOfBounds);
            }
            for mip in range.base_mip_level..level_end {
                let (width, height, _) = geometry.mip_extent(mip)?;
                clear_attachment_rect(image, geometry, color, range.aspect_mask, mip, vk::ClearRect {
                    rect: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width, height } },
                    base_array_layer: range.base_array_layer, layer_count,
                })?;
            }
        }
        return Ok(());
    }
    let pixel = clear_words_bytes(geometry.format, color).ok_or(TransferError::UnsupportedFormat)?;
    clear_color_image_pixel(image, geometry, pixel, ranges)
}

fn clear_color_image_pixel(
    image: &mut [u8],
    geometry: &ImageGeometry,
    pixel: [u8; 16],
    ranges: &[SubresourceRange],
) -> Result<(), TransferError> {
    let bpp = geometry.bpp as usize;
    if image.len() as u64 > geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    for range in ranges {
        if !range.aspect_mask.contains(plane_aspect(geometry.format)) {
            continue;
        }
        let level_end = if range.level_count == 0 {
            geometry.mip_levels
        } else {
            range
                .base_mip_level
                .checked_add(range.level_count)
                .ok_or(TransferError::InvalidArgument)?
        };
        let layer_end = if range.layer_count == 0 {
            geometry.array_layers
        } else {
            range
                .base_array_layer
                .checked_add(range.layer_count)
                .ok_or(TransferError::InvalidArgument)?
        };
        if level_end > geometry.mip_levels || layer_end > geometry.array_layers {
            return Err(TransferError::OutOfBounds);
        }
        for level in range.base_mip_level..level_end {
            let (w, h, pitch) = geometry.mip_extent(level)?;
            let depth = geometry.mip_depth(level)?;
            let sample_bpp = u64::from(geometry.bpp) * u64::from(geometry.samples);
            let row_bytes = usize::try_from(u64::from(w) * sample_bpp)
                .map_err(|_| TransferError::OutOfBounds)?;
            for layer in range.base_array_layer..layer_end {
                for z in 0..depth {
                    let base = geometry.subresource_slice_offset(level, layer, z)?;
                    if is_depth_format(geometry.format) {
                        let byte_count = pitch.checked_mul(storage_rows(geometry.format, u64::from(h)))
                            .ok_or(TransferError::OutOfBounds)?;
                        let end = base.checked_add(byte_count).ok_or(TransferError::OutOfBounds)?;
                        let dst = image.get_mut(base as usize..end as usize)
                            .ok_or(TransferError::OutOfBounds)?;
                        for chunk in dst.chunks_exact_mut(bpp) {
                            chunk.copy_from_slice(&pixel[..bpp]);
                        }
                        continue;
                    }
                    for y in 0..h {
                        let row = base
                            .checked_add(pitch.checked_mul(u64::from(y)).ok_or(TransferError::OutOfBounds)?)
                            .ok_or(TransferError::OutOfBounds)?;
                        let end = row
                            .checked_add(row_bytes as u64)
                            .ok_or(TransferError::OutOfBounds)?;
                        if end > image.len() as u64 {
                            return Err(TransferError::OutOfBounds);
                        }
                        let dst = &mut image[row as usize..end as usize];
                        let sample_bpp = bpp * geometry.samples as usize;
                        for x in 0..w as usize {
                            let pixel_off = x * sample_bpp;
                            for sample in 0..geometry.samples as usize {
                                let off = pixel_off + sample * bpp;
                                dst[off..off + bpp].copy_from_slice(&pixel[..bpp]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Clear an exact rectangle in a linear color attachment. The value is the
/// raw VkClearColorValue union so integer formats retain all 32 bits.
pub fn clear_attachment_rect(
    image: &mut [u8],
    geometry: &ImageGeometry,
    value: [u32; 4],
    aspect: vk::ImageAspectFlags,
    mip_level: u32,
    rect: vk::ClearRect,
) -> Result<(), TransferError> {
    let depth = is_depth_format(geometry.format);
    if (if depth { !depth_aspect_valid(geometry.format, aspect) }
        else { aspect != vk::ImageAspectFlags::COLOR }) || rect.layer_count == 0 {
        return Err(TransferError::InvalidArgument);
    }
    let (width, height, pitch) = geometry.mip_extent(mip_level)?;
    let x = u32::try_from(rect.rect.offset.x).map_err(|_| TransferError::OutOfBounds)?;
    let y = u32::try_from(rect.rect.offset.y).map_err(|_| TransferError::OutOfBounds)?;
    let end_x = x.checked_add(rect.rect.extent.width).ok_or(TransferError::OutOfBounds)?;
    let end_y = y.checked_add(rect.rect.extent.height).ok_or(TransferError::OutOfBounds)?;
    let layer_end = rect.base_array_layer.checked_add(rect.layer_count)
        .ok_or(TransferError::OutOfBounds)?;
    let max_layers = if geometry.volume {
        geometry.mip_depth(mip_level)?
    } else {
        geometry.array_layers
    };
    if end_x > width || end_y > height || layer_end > max_layers {
        return Err(TransferError::OutOfBounds);
    }
    if end_x == x || end_y == y {
        return Ok(());
    }
    if depth {
        let depth_value = f32::from_bits(value[0]);
        if geometry.format != vk::Format::D24_UNORM_S8_UINT
            && x == 0 && y == 0 && end_x == width && end_y == height
        {
            return clear_color_image(image, geometry, [depth_value, 0.0, 0.0, 0.0],
                &[SubresourceRange { aspect_mask: aspect, base_mip_level: mip_level,
                    level_count: 1, base_array_layer: rect.base_array_layer,
                    layer_count: rect.layer_count }]);
        }
        let mut pixel = [0u8; 16];
        if geometry.format == vk::Format::D24_UNORM_S8_UINT {
            let depth_bits = (f64::from(depth_value.clamp(0.0, 1.0)) * 16_777_215.0).round() as u32;
            pixel[..4].copy_from_slice(&(depth_bits | ((value[1] & 0xff) << 24)).to_le_bytes());
        } else {
            pixel = clear_color_bytes(geometry.format, [depth_value, 0.0, 0.0, 0.0])
                .ok_or(TransferError::UnsupportedFormat)?;
        }
        for sample in 1..geometry.samples as usize {
            pixel.copy_within(..geometry.bpp as usize, sample * geometry.bpp as usize);
        }
        let bpp = u64::from(geometry.bpp) * u64::from(geometry.samples);
        for layer in rect.base_array_layer..layer_end {
            let base = geometry.subresource_offset(mip_level, layer)?;
            for py in y..end_y {
                for px in x..end_x {
                    let offset = base + tiled_depth_offset(pitch, bpp as u32, px, py);
                    let dst = image.get_mut(offset as usize..(offset + bpp) as usize)
                        .ok_or(TransferError::OutOfBounds)?;
                    copy_depth_aspects(geometry.format, aspect, &pixel[..bpp as usize], dst);
                }
            }
        }
        return Ok(());
    }
    let pixel = clear_words_bytes(geometry.format, value).ok_or(TransferError::UnsupportedFormat)?;
    let bpp = u64::from(geometry.bpp);
    let sample_bpp = bpp * u64::from(geometry.samples);
    for layer in rect.base_array_layer..layer_end {
        let base = if geometry.volume {
            geometry.subresource_slice_offset(mip_level, 0, layer)?
        } else {
            geometry.subresource_offset(mip_level, layer)?
        };
        for row in y..end_y {
            let start = base + pitch * u64::from(row) + sample_bpp * u64::from(x);
            let end = start + sample_bpp * u64::from(end_x - x);
            let dst = image.get_mut(start as usize..end as usize).ok_or(TransferError::OutOfBounds)?;
            for sample in dst.chunks_exact_mut(bpp as usize) {
                sample.copy_from_slice(&pixel[..bpp as usize]);
            }
        }
    }
    Ok(())
}

fn decode_pixel(bytes: &[u8], format: vk::Format) -> Option<[f32; 4]> {
    let snorm = |b: u8| -> f32 { ((b as i8) as f32 / 127.0).max(-1.0) };
    match canonical_color_format(format) {
        vk::Format::R8_UNORM => Some([bytes[0] as f32 / 255.0, 0.0, 0.0, 1.0]),
        vk::Format::R8_SNORM => Some([snorm(bytes[0]), 0.0, 0.0, 1.0]),
        vk::Format::R8G8_UNORM => Some([bytes[0] as f32 / 255.0, bytes[1] as f32 / 255.0, 0.0, 1.0]),
        vk::Format::R8G8_SNORM => Some([snorm(bytes[0]), snorm(bytes[1]), 0.0, 1.0]),
        vk::Format::R8G8B8A8_UNORM => Some([
            bytes[0] as f32 / 255.0,
            bytes[1] as f32 / 255.0,
            bytes[2] as f32 / 255.0,
            bytes[3] as f32 / 255.0,
        ]),
        vk::Format::R8G8B8A8_SRGB => Some([
            srgb_to_linear_u8(bytes[0]),
            srgb_to_linear_u8(bytes[1]),
            srgb_to_linear_u8(bytes[2]),
            bytes[3] as f32 / 255.0,
        ]),
        vk::Format::R8G8B8A8_SNORM => Some([
            snorm(bytes[0]),
            snorm(bytes[1]),
            snorm(bytes[2]),
            snorm(bytes[3]),
        ]),
        vk::Format::B8G8R8A8_UNORM => Some([
            bytes[2] as f32 / 255.0,
            bytes[1] as f32 / 255.0,
            bytes[0] as f32 / 255.0,
            bytes[3] as f32 / 255.0,
        ]),
        vk::Format::B8G8R8A8_SRGB => Some([
            srgb_to_linear_u8(bytes[2]),
            srgb_to_linear_u8(bytes[1]),
            srgb_to_linear_u8(bytes[0]),
            bytes[3] as f32 / 255.0,
        ]),
        vk::Format::B4G4R4A4_UNORM_PACK16 => {
            let v = u16::from_le_bytes(bytes[0..2].try_into().ok()?);
            Some([
                ((v >> 4) & 0xf) as f32 / 15.0,
                ((v >> 8) & 0xf) as f32 / 15.0,
                ((v >> 12) & 0xf) as f32 / 15.0,
                (v & 0xf) as f32 / 15.0,
            ])
        }
        vk::Format::R5G6B5_UNORM_PACK16 => {
            let v = u16::from_le_bytes(bytes[0..2].try_into().ok()?);
            Some([
                ((v >> 11) & 0x1f) as f32 / 31.0,
                ((v >> 5) & 0x3f) as f32 / 63.0,
                (v & 0x1f) as f32 / 31.0,
                1.0,
            ])
        }
        vk::Format::A1R5G5B5_UNORM_PACK16 => {
            let v = u16::from_le_bytes(bytes[0..2].try_into().ok()?);
            Some([
                ((v >> 10) & 0x1f) as f32 / 31.0,
                ((v >> 5) & 0x1f) as f32 / 31.0,
                (v & 0x1f) as f32 / 31.0,
                ((v >> 15) & 0x1) as f32,
            ])
        }
        vk::Format::A2B10G10R10_UNORM_PACK32 => {
            let v = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
            Some([
                (v & 0x3ff) as f32 / 1023.0,
                ((v >> 10) & 0x3ff) as f32 / 1023.0,
                ((v >> 20) & 0x3ff) as f32 / 1023.0,
                ((v >> 30) & 0x3) as f32 / 3.0,
            ])
        }
        vk::Format::B10G11R11_UFLOAT_PACK32 => {
            let v = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
            Some([
                ufloat_to_f32(v & 0x7ff, 6),
                ufloat_to_f32((v >> 11) & 0x7ff, 6),
                ufloat_to_f32((v >> 22) & 0x3ff, 5),
                1.0,
            ])
        }
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
            let scale = 2.0f32.powi(((v >> 27) & 0x1f) as i32 - 24);
            Some([
                (v & 0x1ff) as f32 * scale,
                ((v >> 9) & 0x1ff) as f32 * scale,
                ((v >> 18) & 0x1ff) as f32 * scale,
                1.0,
            ])
        }
        vk::Format::R16_SFLOAT => Some([
            half_to_float(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            0.0,
            0.0,
            1.0,
        ]),
        vk::Format::R16G16_SFLOAT => Some([
            half_to_float(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            half_to_float(u16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            0.0,
            1.0,
        ]),
        vk::Format::R16G16B16A16_SFLOAT => Some([
            half_to_float(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            half_to_float(u16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            half_to_float(u16::from_le_bytes(bytes[4..6].try_into().ok()?)),
            half_to_float(u16::from_le_bytes(bytes[6..8].try_into().ok()?)),
        ]),
        vk::Format::R32_SFLOAT => Some([
            f32::from_le_bytes(bytes[0..4].try_into().ok()?),
            0.0,
            0.0,
            1.0,
        ]),
        vk::Format::R32G32_SFLOAT => Some([
            f32::from_le_bytes(bytes[0..4].try_into().ok()?),
            f32::from_le_bytes(bytes[4..8].try_into().ok()?),
            0.0,
            1.0,
        ]),
        vk::Format::R32G32B32A32_SFLOAT => Some([
            f32::from_le_bytes(bytes[0..4].try_into().ok()?),
            f32::from_le_bytes(bytes[4..8].try_into().ok()?),
            f32::from_le_bytes(bytes[8..12].try_into().ok()?),
            f32::from_le_bytes(bytes[12..16].try_into().ok()?),
        ]),
        _ => None,
    }
}

fn encode_pixel(pixel: [f32; 4], format: vk::Format, out: &mut [u8]) -> bool {
    let clamp = |v: f32| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    let clamp_snorm = |v: f32| -> u8 { ((v.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8 };
    match canonical_color_format(format) {
        vk::Format::R8_UNORM => out[0] = clamp(pixel[0]),
        vk::Format::R8_SNORM => out[0] = clamp_snorm(pixel[0]),
        vk::Format::R8G8_UNORM => {
            out[0] = clamp(pixel[0]);
            out[1] = clamp(pixel[1]);
        }
        vk::Format::R8G8_SNORM => {
            out[0] = clamp_snorm(pixel[0]);
            out[1] = clamp_snorm(pixel[1]);
        }
        vk::Format::R8G8B8A8_UNORM => {
            out[0] = clamp(pixel[0]);
            out[1] = clamp(pixel[1]);
            out[2] = clamp(pixel[2]);
            out[3] = clamp(pixel[3]);
        }
        vk::Format::R8G8B8A8_SRGB => {
            out[0] = linear_to_srgb_u8(pixel[0]);
            out[1] = linear_to_srgb_u8(pixel[1]);
            out[2] = linear_to_srgb_u8(pixel[2]);
            out[3] = clamp(pixel[3]);
        }
        vk::Format::R8G8B8A8_SNORM => {
            for (dst, &v) in out[..4].iter_mut().zip(pixel.iter()) {
                *dst = clamp_snorm(v);
            }
        }
        vk::Format::B8G8R8A8_UNORM => {
            out[0] = clamp(pixel[2]);
            out[1] = clamp(pixel[1]);
            out[2] = clamp(pixel[0]);
            out[3] = clamp(pixel[3]);
        }
        vk::Format::B8G8R8A8_SRGB => {
            out[0] = linear_to_srgb_u8(pixel[2]);
            out[1] = linear_to_srgb_u8(pixel[1]);
            out[2] = linear_to_srgb_u8(pixel[0]);
            out[3] = clamp(pixel[3]);
        }
        vk::Format::B4G4R4A4_UNORM_PACK16
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A2B10G10R10_UNORM_PACK32 => {
            let Some(bytes) = clear_color_bytes(format, pixel) else {
                return false;
            };
            let Some(bpp) = bytes_per_pixel(format) else {
                return false;
            };
            out[..bpp as usize].copy_from_slice(&bytes[..bpp as usize]);
        }
        vk::Format::R16_SFLOAT => out[0..2].copy_from_slice(&float_to_half(pixel[0]).to_le_bytes()),
        vk::Format::R16G16_SFLOAT => {
            out[0..2].copy_from_slice(&float_to_half(pixel[0]).to_le_bytes());
            out[2..4].copy_from_slice(&float_to_half(pixel[1]).to_le_bytes());
        }
        vk::Format::R16G16B16A16_SFLOAT => {
            for (i, &v) in pixel.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&float_to_half(v).to_le_bytes());
            }
        }
        vk::Format::R32_SFLOAT => out[0..4].copy_from_slice(&pixel[0].to_le_bytes()),
        vk::Format::R32G32_SFLOAT => {
            out[0..4].copy_from_slice(&pixel[0].to_le_bytes());
            out[4..8].copy_from_slice(&pixel[1].to_le_bytes());
        }
        vk::Format::R32G32B32A32_SFLOAT => {
            for (i, v) in pixel.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        vk::Format::R32G32B32A32_UINT => {
            for (i, v) in pixel.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&(v.clamp(0.0, u32::MAX as f32) as u32).to_le_bytes());
            }
        }
        vk::Format::R32G32B32A32_SINT => {
            for (i, v) in pixel.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&(*v as i32).to_le_bytes());
            }
        }
        _ => return false,
    }
    true
}

fn decode_uint_pixel(bytes: &[u8], format: vk::Format) -> Option<[u64; 4]> {
    match canonical_color_format(format) {
        vk::Format::R8_UINT => Some([u64::from(bytes[0]), 0, 0, 1]),
        vk::Format::R8G8_UINT => Some([u64::from(bytes[0]), u64::from(bytes[1]), 0, 1]),
        vk::Format::R8G8B8A8_UINT => Some([
            u64::from(bytes[0]),
            u64::from(bytes[1]),
            u64::from(bytes[2]),
            u64::from(bytes[3]),
        ]),
        vk::Format::A2B10G10R10_UINT_PACK32 => {
            let v = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
            Some([
                u64::from(v & 0x3ff),
                u64::from((v >> 10) & 0x3ff),
                u64::from((v >> 20) & 0x3ff),
                u64::from((v >> 30) & 0x3),
            ])
        }
        vk::Format::R16_UINT => Some([
            u64::from(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            0,
            0,
            1,
        ]),
        vk::Format::R16G16_UINT => Some([
            u64::from(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            u64::from(u16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            0,
            1,
        ]),
        vk::Format::R16G16B16A16_UINT => Some([
            u64::from(u16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            u64::from(u16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            u64::from(u16::from_le_bytes(bytes[4..6].try_into().ok()?)),
            u64::from(u16::from_le_bytes(bytes[6..8].try_into().ok()?)),
        ]),
        vk::Format::R32_UINT => Some([
            u64::from(u32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            0,
            0,
            1,
        ]),
        vk::Format::R32G32_UINT => Some([
            u64::from(u32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            u64::from(u32::from_le_bytes(bytes[4..8].try_into().ok()?)),
            0,
            1,
        ]),
        vk::Format::R32G32B32A32_UINT => Some([
            u64::from(u32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            u64::from(u32::from_le_bytes(bytes[4..8].try_into().ok()?)),
            u64::from(u32::from_le_bytes(bytes[8..12].try_into().ok()?)),
            u64::from(u32::from_le_bytes(bytes[12..16].try_into().ok()?)),
        ]),
        _ => None,
    }
}

fn encode_uint_pixel(pixel: [u64; 4], format: vk::Format, out: &mut [u8]) -> bool {
    match canonical_color_format(format) {
        vk::Format::R8_UINT => out[0] = pixel[0].min(255) as u8,
        vk::Format::R8G8_UINT => {
            out[0] = pixel[0].min(255) as u8;
            out[1] = pixel[1].min(255) as u8;
        }
        vk::Format::R8G8B8A8_UINT => {
            for (d, &v) in out[..4].iter_mut().zip(pixel.iter()) {
                *d = v.min(255) as u8;
            }
        }
        vk::Format::A2B10G10R10_UINT_PACK32 => {
            let p = (pixel[0].min(1023) as u32)
                | ((pixel[1].min(1023) as u32) << 10)
                | ((pixel[2].min(1023) as u32) << 20)
                | ((pixel[3].min(3) as u32) << 30);
            out[0..4].copy_from_slice(&p.to_le_bytes());
        }
        vk::Format::R16_UINT => out[0..2].copy_from_slice(&(pixel[0].min(u16::MAX as u64) as u16).to_le_bytes()),
        vk::Format::R16G16_UINT => {
            out[0..2].copy_from_slice(&(pixel[0].min(u16::MAX as u64) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(pixel[1].min(u16::MAX as u64) as u16).to_le_bytes());
        }
        vk::Format::R16G16B16A16_UINT => {
            for (i, &v) in pixel.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&(v.min(u16::MAX as u64) as u16).to_le_bytes());
            }
        }
        vk::Format::R32_UINT => out[0..4].copy_from_slice(&(pixel[0].min(u32::MAX as u64) as u32).to_le_bytes()),
        vk::Format::R32G32_UINT => {
            out[0..4].copy_from_slice(&(pixel[0].min(u32::MAX as u64) as u32).to_le_bytes());
            out[4..8].copy_from_slice(&(pixel[1].min(u32::MAX as u64) as u32).to_le_bytes());
        }
        vk::Format::R32G32B32A32_UINT => {
            for (i, &v) in pixel.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&(v.min(u32::MAX as u64) as u32).to_le_bytes());
            }
        }
        _ => return false,
    }
    true
}

fn decode_sint_pixel(bytes: &[u8], format: vk::Format) -> Option<[i64; 4]> {
    match canonical_color_format(format) {
        vk::Format::R8_SINT => Some([i64::from(bytes[0] as i8), 0, 0, 1]),
        vk::Format::R8G8_SINT => Some([i64::from(bytes[0] as i8), i64::from(bytes[1] as i8), 0, 1]),
        vk::Format::R8G8B8A8_SINT => Some([
            i64::from(bytes[0] as i8),
            i64::from(bytes[1] as i8),
            i64::from(bytes[2] as i8),
            i64::from(bytes[3] as i8),
        ]),
        vk::Format::R16_SINT => Some([
            i64::from(i16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            0,
            0,
            1,
        ]),
        vk::Format::R16G16_SINT => Some([
            i64::from(i16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            i64::from(i16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            0,
            1,
        ]),
        vk::Format::R16G16B16A16_SINT => Some([
            i64::from(i16::from_le_bytes(bytes[0..2].try_into().ok()?)),
            i64::from(i16::from_le_bytes(bytes[2..4].try_into().ok()?)),
            i64::from(i16::from_le_bytes(bytes[4..6].try_into().ok()?)),
            i64::from(i16::from_le_bytes(bytes[6..8].try_into().ok()?)),
        ]),
        vk::Format::R32_SINT => Some([
            i64::from(i32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            0,
            0,
            1,
        ]),
        vk::Format::R32G32_SINT => Some([
            i64::from(i32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            i64::from(i32::from_le_bytes(bytes[4..8].try_into().ok()?)),
            0,
            1,
        ]),
        vk::Format::R32G32B32A32_SINT => Some([
            i64::from(i32::from_le_bytes(bytes[0..4].try_into().ok()?)),
            i64::from(i32::from_le_bytes(bytes[4..8].try_into().ok()?)),
            i64::from(i32::from_le_bytes(bytes[8..12].try_into().ok()?)),
            i64::from(i32::from_le_bytes(bytes[12..16].try_into().ok()?)),
        ]),
        _ => None,
    }
}

fn encode_sint_pixel(pixel: [i64; 4], format: vk::Format, out: &mut [u8]) -> bool {
    let c8 = |v: i64| v.clamp(i8::MIN as i64, i8::MAX as i64) as i8 as u8;
    let c16 = |v: i64| (v.clamp(i16::MIN as i64, i16::MAX as i64) as i16).to_le_bytes();
    let c32 = |v: i64| (v.clamp(i32::MIN as i64, i32::MAX as i64) as i32).to_le_bytes();
    match canonical_color_format(format) {
        vk::Format::R8_SINT => out[0] = c8(pixel[0]),
        vk::Format::R8G8_SINT => {
            out[0] = c8(pixel[0]);
            out[1] = c8(pixel[1]);
        }
        vk::Format::R8G8B8A8_SINT => {
            for (d, &v) in out[..4].iter_mut().zip(pixel.iter()) {
                *d = c8(v);
            }
        }
        vk::Format::R16_SINT => out[0..2].copy_from_slice(&c16(pixel[0])),
        vk::Format::R16G16_SINT => {
            out[0..2].copy_from_slice(&c16(pixel[0]));
            out[2..4].copy_from_slice(&c16(pixel[1]));
        }
        vk::Format::R16G16B16A16_SINT => {
            for (i, &v) in pixel.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&c16(v));
            }
        }
        vk::Format::R32_SINT => out[0..4].copy_from_slice(&c32(pixel[0])),
        vk::Format::R32G32_SINT => {
            out[0..4].copy_from_slice(&c32(pixel[0]));
            out[4..8].copy_from_slice(&c32(pixel[1]));
        }
        vk::Format::R32G32B32A32_SINT => {
            for (i, &v) in pixel.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&c32(v));
            }
        }
        _ => return false,
    }
    true
}

fn read_pixel(
    image: &[u8],
    geometry: &ImageGeometry,
    mip_level: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Result<[f32; 4], TransferError> {
    let (w, h, pitch) = geometry.mip_extent(mip_level)?;
    let z = z.clamp(0, geometry.mip_depth(mip_level)? as i32 - 1) as u32;
    let x = x.clamp(0, w as i32 - 1) as u64;
    let y = y.clamp(0, h as i32 - 1) as u64;
    let bpp = u64::from(geometry.bpp);
    let block = u64::from(format_block_extent(geometry.format));
    let offset = geometry
        .subresource_slice_offset(mip_level, layer, z)?
        .checked_add(pitch.checked_mul(y / block).ok_or(TransferError::OutOfBounds)?)
        .and_then(|v| v.checked_add((x / block).checked_mul(bpp)?))
        .ok_or(TransferError::OutOfBounds)?;
    let end = offset + bpp;
    if end > image.len() as u64 {
        return Err(TransferError::OutOfBounds);
    }
    let bytes = &image[offset as usize..end as usize];
    if block != 1 {
        crate::compiler::decode_bc_texel(geometry.format.as_raw() as u32, bytes,
            (x % block) as u32, (y % block) as u32)
            .ok_or(TransferError::UnsupportedFormat)
    } else {
        decode_pixel(bytes, geometry.format).ok_or(TransferError::UnsupportedFormat)
    }
}

/// First slice, end slice and mirroring of a blit's Z offsets. An image that
/// is not a volume has one slice; callers may give 0 or 1 as its end.
fn blit_slices(
    geometry: &ImageGeometry,
    mip_level: u32,
    offsets: &[vk::Offset3D; 2],
) -> Result<(i32, i32, bool), TransferError> {
    if !geometry.volume {
        return if offsets[0].z == 0 && matches!(offsets[1].z, 0 | 1) {
            Ok((0, 1, false))
        } else {
            Err(TransferError::UnsupportedFormat)
        };
    }
    let (first, end) = (offsets[0].z.min(offsets[1].z), offsets[0].z.max(offsets[1].z));
    if first < 0 || end <= first || end > geometry.mip_depth(mip_level)? as i32 {
        return Err(TransferError::OutOfBounds);
    }
    Ok((first, end, offsets[0].z > offsets[1].z))
}

pub fn blit_image(
    src: &[u8],
    dst: &mut [u8],
    src_geometry: &ImageGeometry,
    dst_geometry: &ImageGeometry,
    regions: &[ImageBlitRegion],
    filter: BlitFilter,
) -> Result<(), TransferError> {
    if src.len() as u64 > src_geometry.size || dst.len() as u64 > dst_geometry.size {
        return Err(TransferError::OutOfBounds);
    }
    if src_geometry.samples != 1 || dst_geometry.samples != 1
        || bc_block_bytes(dst_geometry.format).is_some()
    {
        return Err(TransferError::UnsupportedFormat);
    }
    let depth = is_depth_format(src_geometry.format) || is_depth_format(dst_geometry.format);
    if depth && (src_geometry.format != dst_geometry.format || filter != BlitFilter::Nearest) {
        return Err(TransferError::UnsupportedFormat);
    }
    for region in regions {
        let aspects_valid = if depth {
            region.src_aspect_mask == region.dst_aspect_mask
                && depth_aspect_valid(src_geometry.format, region.src_aspect_mask)
        } else {
            region.src_aspect_mask == vk::ImageAspectFlags::COLOR
                && region.dst_aspect_mask == vk::ImageAspectFlags::COLOR
        };
        if !aspects_valid || region.src_layer_count == 0
            || region.src_layer_count != region.dst_layer_count
        {
            return Err(TransferError::UnsupportedFormat);
        }
        let (src_z0, src_z1, src_mirror_z) = blit_slices(src_geometry, region.src_mip_level, &region.src_offsets)?;
        let (dst_z0, dst_z1, dst_mirror_z) = blit_slices(dst_geometry, region.dst_mip_level, &region.dst_offsets)?;
        let src_d = (src_z1 - src_z0) as f32;
        let dst_d = (dst_z1 - dst_z0) as u32;
        // Source position of the center of a destination slice, and that slice.
        let slice = |dz: u32| {
            let fz = (dz as f32 + 0.5) * src_d / dst_d as f32 + src_z0 as f32 - 0.5;
            let tz = if src_mirror_z ^ dst_mirror_z { dst_z1 - 1 - dz as i32 } else { dst_z0 + dz as i32 };
            (fz, tz as u32)
        };
        let src_x0 = region.src_offsets[0].x.min(region.src_offsets[1].x);
        let src_x1 = region.src_offsets[0].x.max(region.src_offsets[1].x);
        let src_y0 = region.src_offsets[0].y.min(region.src_offsets[1].y);
        let src_y1 = region.src_offsets[0].y.max(region.src_offsets[1].y);
        let dst_x0 = region.dst_offsets[0].x.min(region.dst_offsets[1].x);
        let dst_x1 = region.dst_offsets[0].x.max(region.dst_offsets[1].x);
        let dst_y0 = region.dst_offsets[0].y.min(region.dst_offsets[1].y);
        let dst_y1 = region.dst_offsets[0].y.max(region.dst_offsets[1].y);
        let (sw, sh, src_pitch) = src_geometry.mip_extent(region.src_mip_level)?;
        let (dw, dh, dst_pitch) = dst_geometry.mip_extent(region.dst_mip_level)?;
        if src_x0 < 0
            || src_y0 < 0
            || src_x1 > sw as i32
            || src_y1 > sh as i32
            || dst_x0 < 0
            || dst_y0 < 0
            || dst_x1 > dw as i32
            || dst_y1 > dh as i32
            || src_x1 <= src_x0
            || src_y1 <= src_y0
            || dst_x1 <= dst_x0
            || dst_y1 <= dst_y0
            || region.src_base_array_layer + region.src_layer_count > src_geometry.array_layers
            || region.dst_base_array_layer + region.dst_layer_count > dst_geometry.array_layers
        {
            return Err(TransferError::OutOfBounds);
        }
        let dst_w = (dst_x1 - dst_x0) as u32;
        let dst_h = (dst_y1 - dst_y0) as u32;
        let src_w = (src_x1 - src_x0) as f32;
        let src_h = (src_y1 - src_y0) as f32;
        let dst_bpp = u64::from(dst_geometry.bpp);
        let src_bpp = u64::from(src_geometry.bpp);
        let flip_x = (region.src_offsets[0].x > region.src_offsets[1].x)
            ^ (region.dst_offsets[0].x > region.dst_offsets[1].x);
        let flip_y = (region.src_offsets[0].y > region.src_offsets[1].y)
            ^ (region.dst_offsets[0].y > region.dst_offsets[1].y);
        if depth {
            for layer in 0..region.src_layer_count {
                let src_base = src_geometry.subresource_offset(region.src_mip_level, region.src_base_array_layer + layer)?;
                let dst_base = dst_geometry.subresource_offset(region.dst_mip_level, region.dst_base_array_layer + layer)?;
                for dy in 0..dst_h {
                    for dx in 0..dst_w {
                        let sx = (src_x0 as f64 + (dx as f64 + 0.5) * f64::from(src_w) / f64::from(dst_w)).floor() as u32;
                        let sy = (src_y0 as f64 + (dy as f64 + 0.5) * f64::from(src_h) / f64::from(dst_h)).floor() as u32;
                        let tx = if flip_x { dst_x1 - 1 - dx as i32 } else { dst_x0 + dx as i32 } as u32;
                        let ty = if flip_y { dst_y1 - 1 - dy as i32 } else { dst_y0 + dy as i32 } as u32;
                        let so = src_base + tiled_depth_offset(src_pitch, src_geometry.bpp, sx, sy);
                        let doff = dst_base + tiled_depth_offset(dst_pitch, dst_geometry.bpp, tx, ty);
                        let source = src.get(so as usize..(so + src_bpp) as usize).ok_or(TransferError::OutOfBounds)?;
                        let dest = dst.get_mut(doff as usize..(doff + dst_bpp) as usize).ok_or(TransferError::OutOfBounds)?;
                        copy_depth_aspects(src_geometry.format, region.src_aspect_mask, source, dest);
                    }
                }
            }
            continue;
        }
        if is_integer_format(src_geometry.format) || is_integer_format(dst_geometry.format) {
            let signed_match = (is_uint_format(src_geometry.format) && is_uint_format(dst_geometry.format))
                || (is_sint_format(src_geometry.format) && is_sint_format(dst_geometry.format));
            if !signed_match || filter != BlitFilter::Nearest {
                return Err(TransferError::UnsupportedFormat);
            }
            let (_, _, src_pitch) = src_geometry.mip_extent(region.src_mip_level)?;
            let is_uint = is_uint_format(src_geometry.format);
            let src_depth = src_geometry.mip_depth(region.src_mip_level)? as i32;
            for (layer, dz) in (0..region.src_layer_count).flat_map(|layer| (0..dst_d).map(move |dz| (layer, dz))) {
                let (fz, tz) = slice(dz);
                let src_base = src_geometry.subresource_slice_offset(
                    region.src_mip_level,
                    region.src_base_array_layer + layer,
                    (fz.round() as i32).clamp(0, src_depth - 1) as u32,
                )?;
                let dst_base = dst_geometry.subresource_slice_offset(
                    region.dst_mip_level,
                    region.dst_base_array_layer + layer,
                    tz,
                )?;
                for dy in 0..dst_h {
                    for dx in 0..dst_w {
                        let fx = (dx as f32 + 0.5) * src_w / dst_w as f32 + src_x0 as f32 - 0.5;
                        let fy = (dy as f32 + 0.5) * src_h / dst_h as f32 + src_y0 as f32 - 0.5;
                        let sx = (fx.round() as i32).clamp(0, sw as i32 - 1) as u64;
                        let sy = (fy.round() as i32).clamp(0, sh as i32 - 1) as u64;
                        let tx = if flip_x { dst_x1 - 1 - dx as i32 } else { dst_x0 + dx as i32 } as u64;
                        let ty = if flip_y { dst_y1 - 1 - dy as i32 } else { dst_y0 + dy as i32 } as u64;
                        let src_off = src_base + src_pitch * sy + src_bpp * sx;
                        let dst_off = dst_base + dst_pitch * ty + dst_bpp * tx;
                        let s = src.get(src_off as usize..(src_off + src_bpp) as usize)
                            .ok_or(TransferError::OutOfBounds)?;
                        let d = dst.get_mut(dst_off as usize..(dst_off + dst_bpp) as usize)
                            .ok_or(TransferError::OutOfBounds)?;
                        if is_uint {
                            let px = decode_uint_pixel(s, src_geometry.format)
                                .ok_or(TransferError::UnsupportedFormat)?;
                            if !encode_uint_pixel(px, dst_geometry.format, d) {
                                return Err(TransferError::UnsupportedFormat);
                            }
                        } else {
                            let px = decode_sint_pixel(s, src_geometry.format)
                                .ok_or(TransferError::UnsupportedFormat)?;
                            if !encode_sint_pixel(px, dst_geometry.format, d) {
                                return Err(TransferError::UnsupportedFormat);
                            }
                        }
                    }
                }
            }
            continue;
        }
        for (layer, dz) in (0..region.src_layer_count).flat_map(|layer| (0..dst_d).map(move |dz| (layer, dz))) {
            let src_layer = region.src_base_array_layer + layer;
            let dst_layer = region.dst_base_array_layer + layer;
            let (fz, dst_z) = slice(dz);
            let dst_base = dst_geometry.subresource_slice_offset(region.dst_mip_level, dst_layer, dst_z)?;
            let read = |x, y, z| read_pixel(src, src_geometry, region.src_mip_level, src_layer, x, y, z);
            for dy in 0..dst_h {
                for dx in 0..dst_w {
                    let fx = (dx as f32 + 0.5) * src_w / dst_w as f32 + src_x0 as f32 - 0.5;
                    let fy = (dy as f32 + 0.5) * src_h / dst_h as f32 + src_y0 as f32 - 0.5;
                    let pixel = match filter {
                        BlitFilter::Nearest => read(fx.round() as i32, fy.round() as i32, fz.round() as i32)?,
                        BlitFilter::Linear => {
                            let (x0, y0, z0) = (fx.floor() as i32, fy.floor() as i32, fz.floor() as i32);
                            let (tx, ty, tz) = (fx - x0 as f32, fy - y0 as f32, fz - z0 as f32);
                            let mut out = [0.0f32; 4];
                            for (dz, wz) in [(0, 1.0 - tz), (1, tz)] {
                                // Always the case for an image with one slice.
                                if wz == 0.0 {
                                    continue;
                                }
                                let p00 = read(x0, y0, z0 + dz)?;
                                let p10 = read(x0 + 1, y0, z0 + dz)?;
                                let p01 = read(x0, y0 + 1, z0 + dz)?;
                                let p11 = read(x0 + 1, y0 + 1, z0 + dz)?;
                                for c in 0..4 {
                                    out[c] += wz * ((p00[c] * (1.0 - tx) + p10[c] * tx) * (1.0 - ty)
                                        + (p01[c] * (1.0 - tx) + p11[c] * tx) * ty);
                                }
                            }
                            out
                        }
                    };
                    let x = if flip_x { dst_x1 - 1 - dx as i32 } else { dst_x0 + dx as i32 };
                    let y = if flip_y { dst_y1 - 1 - dy as i32 } else { dst_y0 + dy as i32 };
                    let offset = dst_base
                        .checked_add(dst_pitch.checked_mul(y as u64).ok_or(TransferError::OutOfBounds)?)
                        .and_then(|v| v.checked_add((x as u64).checked_mul(dst_bpp)?))
                        .ok_or(TransferError::OutOfBounds)?;
                    let end = offset + dst_bpp;
                    if end > dst.len() as u64 {
                        return Err(TransferError::OutOfBounds);
                    }
                    if !encode_pixel(pixel, dst_geometry.format, &mut dst[offset as usize..end as usize]) {
                        return Err(TransferError::UnsupportedFormat);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_format_clear_preserves_packed_channels_and_half_rounding() {
        let color = [1.0, 0.0, 0.5, 1.0];
        for (format, expected) in [
            (vk::Format::B4G4R4A4_UNORM_PACK16, 0x80ffu16),
            (vk::Format::R5G6B5_UNORM_PACK16, 0xf810),
            (vk::Format::A1R5G5B5_UNORM_PACK16, 0xfc10),
        ] {
            let pixel = clear_color_bytes(format, color).unwrap();
            assert_eq!(&pixel[..2], &expected.to_le_bytes());
        }
        assert_eq!(float_to_half(1.0 + 2.0f32.powi(-11)), 0x3c00);
        assert_eq!(float_to_half(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3c02);
        assert_eq!(float_to_half(2.0f32.powi(-24)), 1);
        assert_eq!(float_to_half(2.0f32.powi(-25)), 0);
        assert_eq!(float_to_half(f32::NEG_INFINITY), 0xfc00);
        let half_pixel = clear_color_bytes(vk::Format::R16G16_SFLOAT, [-1.0, 0.5, 0.0, 0.0]).unwrap();
        assert_eq!(&half_pixel[..4], &[0x00, 0xbc, 0x00, 0x38]);
    }

    #[test]
    fn packed_rgba8_alias_uses_identical_transfer_layout_and_clear() {
        let packed = ImageGeometry::new(vk::Format::A8B8G8R8_UINT_PACK32, 2, 2, 1, 1).unwrap();
        assert_eq!(packed.format.as_raw(), vk::Format::R8G8B8A8_UINT.as_raw());
        let mut image = vec![0; packed.size as usize];
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
        };
        clear_color_image_words(&mut image, &packed, [1, 127, 255, 300], &[range]).unwrap();
        assert_eq!(&image[..4], &[1, 127, 255, 255]);
        let color = [1.0, 0.5, 0.0, 1.0];
        assert_eq!(clear_color_bytes(vk::Format::A8B8G8R8_UNORM_PACK32, color),
            clear_color_bytes(vk::Format::R8G8B8A8_UNORM, color));
    }

    fn image_clear_pixel(format: vk::Format, words: [u32; 4]) -> Result<Vec<u8>, TransferError> {
        let geometry = ImageGeometry::new(format, 2, 2, 1, 1).unwrap();
        let mut image = vec![0u8; geometry.size as usize];
        clear_color_image_words(&mut image, &geometry, words, &[SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        }])?;
        Ok(image[..geometry.bpp as usize].to_vec())
    }

    #[test]
    fn image_clear_encodes_every_integer_format() {
        let minus_two = -2i32 as u32;
        for (format, words, expected) in [
            (vk::Format::R8_UINT, [7, 0, 0, 0], vec![7]),
            (vk::Format::R8_SINT, [minus_two, 0, 0, 0], vec![0xfe]),
            (vk::Format::R8G8_UINT, [1, 255, 0, 0], vec![1, 255]),
            (vk::Format::R8G8_SINT, [minus_two, 3, 0, 0], vec![0xfe, 3]),
            (vk::Format::R8G8B8A8_UINT, [1, 2, 3, 4], vec![1, 2, 3, 4]),
            (vk::Format::R8G8B8A8_SINT, [minus_two, 2, 3, 4], vec![0xfe, 2, 3, 4]),
            (vk::Format::R16_UINT, [0x1234, 0, 0, 0], vec![0x34, 0x12]),
            (vk::Format::R16_SINT, [minus_two, 0, 0, 0], vec![0xfe, 0xff]),
            (vk::Format::R16G16_UINT, [0x1234, 5, 0, 0], vec![0x34, 0x12, 5, 0]),
            (vk::Format::R16G16_SINT, [minus_two, 5, 0, 0], vec![0xfe, 0xff, 5, 0]),
            (vk::Format::R16G16B16A16_UINT, [1, 2, 3, 4], vec![1, 0, 2, 0, 3, 0, 4, 0]),
            (vk::Format::R16G16B16A16_SINT, [minus_two, 2, 3, 4], vec![0xfe, 0xff, 2, 0, 3, 0, 4, 0]),
            (vk::Format::R32G32_UINT, [u32::MAX, 2, 0, 0], vec![255, 255, 255, 255, 2, 0, 0, 0]),
            (vk::Format::R32G32_SINT, [minus_two, 2, 0, 0], vec![0xfe, 255, 255, 255, 2, 0, 0, 0]),
            (vk::Format::A2B10G10R10_UINT_PACK32, [1023, 0, 1, 3], 0xc010_03ffu32.to_le_bytes().to_vec()),
        ] {
            assert_eq!(image_clear_pixel(format, words), Ok(expected), "{}", format.as_raw());
        }
    }

    #[test]
    fn image_clear_converts_to_srgb_like_an_attachment_clear() {
        let words = [0.5f32, 0.0, 1.0, 0.5].map(f32::to_bits);
        // Linear 0.5 is 188 in sRGB. Alpha stays linear.
        assert_eq!(image_clear_pixel(vk::Format::R8G8B8A8_SRGB, words), Ok(vec![188, 0, 255, 128]));
        assert_eq!(image_clear_pixel(vk::Format::B8G8R8A8_SRGB, words), Ok(vec![255, 0, 188, 128]));
        assert_eq!(image_clear_pixel(vk::Format::R8G8B8A8_UNORM, words), Ok(vec![128, 0, 255, 128]));
    }

    #[test]
    fn clear_r32_uint_preserves_all_bits() {
        let geometry = ImageGeometry::new(vk::Format::R32_UINT, 2, 2, 1, 1).unwrap();
        let mut image = vec![0; geometry.size as usize];
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
        };
        let value = 0xfedc_ba98u32;
        clear_color_image_words(&mut image, &geometry, [value, 0, 0, 0], &[range]).unwrap();
        for offset in [0, 4, geometry.row_pitch as usize, geometry.row_pitch as usize + 4] {
            assert_eq!(&image[offset..offset + 4], &value.to_le_bytes());
        }
    }

    fn copy_region(x: i32, y: i32, width: u32, height: u32) -> ImageCopyRegion {
        ImageCopyRegion {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            image_offset: vk::Offset3D { x, y, z: 0 },
            image_extent: vk::Extent3D { width, height, depth: 1 },
        }
    }

    #[test]
    fn geometry_packs_rows_and_layers() {
        let g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 64, 64, 1, 2).unwrap();
        assert_eq!(g.bpp, 4);
        assert_eq!(g.row_pitch, 256);
        assert_eq!(g.slice_pitch, 64 * 256);
        assert_eq!(g.layer_stride(), 64 * 256);
        assert_eq!(g.size, 2 * 64 * 256);
        assert_eq!(g.subresource_offset(0, 1).unwrap(), 64 * 256);
    }

    #[test]
    fn copy_round_trip_with_padding_and_offset() {
        let g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 8, 4, 1, 1).unwrap();
        let mut image = vec![0u8; g.size as usize];
        let mut buffer = vec![0u8; 4 * 32 + 64];
        for (i, b) in buffer.iter_mut().enumerate() {
            *b = (i * 7) as u8;
        }
        let mut region = copy_region(2, 1, 4, 2);
        region.buffer_offset = 64;
        region.buffer_row_length = 8;
        region.buffer_image_height = 4;
        copy_buffer_to_image(&buffer, &mut image, &g, &[region]).unwrap();
        let mut out = vec![0u8; buffer.len()];
        copy_image_to_buffer(&image, &mut out, &g, &[region]).unwrap();
        for y in 0..2 {
            let src = 64 + y * 32;
            let dst = 64 + y * 32;
            assert_eq!(&out[dst..dst + 16], &buffer[src..src + 16]);
            assert_eq!(&out[dst + 16..dst + 32], &[0u8; 16]);
        }
        // Padding in the image must stay zero.
        assert_eq!(image[0], 0);
        assert_eq!(image[g.row_pitch as usize], 0);
    }

    #[test]
    fn tiled_depth_layout_matches_a508_ramp_offsets() {
        for (bpp, pitch, width, height) in [(2, 512, 129, 65), (4, 768, 129, 65),
                                          (2, 256, 64, 64), (4, 256, 33, 35)] {
            let mut used = std::collections::HashSet::new();
            for y in 0..height {
                for x in 0..width {
                    let offset = tiled_depth_offset(pitch, bpp, x, y);
                    assert!(offset + u64::from(bpp) <= pitch * u64::from(height).div_ceil(16) * 16);
                    assert!(used.insert(offset));
                }
            }
            assert_eq!(tiled_depth_offset(pitch, bpp, 0, 16), pitch * 16);
            assert_eq!(tiled_depth_offset(pitch, bpp, 0, 4), 0x600);
            assert_eq!(tiled_depth_offset(pitch, bpp, 0, 8), 0x300);
            assert_eq!(tiled_depth_offset(pitch, bpp, 64 / bpp, 0), 0x700);
        }
        assert_eq!(tiled_depth_offset(768, 4, 128, 64), 57344);
        assert_eq!(tiled_depth_offset(512, 2, 128, 64), 36864);
    }

    /// Offsets that the GPU used on the phone.
    #[test]
    fn tiled_depth_layout_swizzles_memory_banks() {
        for (bpp, pitch, pixels) in [
            (2, 512, [(163, 13, 0x120e), (251, 21, 0x3bce), (64, 40, 0x4900), (1, 95, 0xa516)]),
            (2, 2048, [(643, 13, 0x550e), (1019, 21, 0xbbce), (64, 40, 0x10900), (1, 95, 0x2c516)]),
            (2, 4096, [(1283, 13, 0xa50e), (2043, 21, 0x1bbce), (64, 40, 0x28900), (1, 95, 0x54516)]),
            (4, 1024, [(163, 13, 0x2f1c), (251, 21, 0x5b9c), (32, 40, 0x8900), (1, 95, 0x1652c)]),
            (4, 2048, [(323, 13, 0x751c), (507, 21, 0x9b9c), (32, 40, 0x10900), (1, 95, 0x2e52c)]),
            (4, 3072, [(483, 13, 0x7f1c), (763, 21, 0x15b9c), (32, 40, 0x18900), (1, 95, 0x3e52c)]),
            (4, 4096, [(643, 13, 0x851c), (1019, 21, 0x19b9c), (32, 40, 0x28900), (1, 95, 0x5652c)]),
            (8, 2048, [(163, 13, 0x7538), (251, 21, 0x9b38), (16, 40, 0x10900), (1, 95, 0x2e558)]),
            (8, 4096, [(323, 13, 0x8538), (507, 21, 0x19b38), (16, 40, 0x28900), (1, 95, 0x56558)]),
            (16, 256, [(13, 13, 0xa30), (11, 21, 0x1e70), (8, 40, 0x2b00), (1, 95, 0x55b0)]),
            (16, 4096, [(163, 13, 0x8570), (251, 21, 0x19e70), (8, 40, 0x28b00), (1, 95, 0x565b0)]),
        ] {
            for (x, y, offset) in pixels {
                assert_eq!(tiled_depth_offset(pitch, bpp, x, y), offset, "bpp {bpp} pitch {pitch} ({x}, {y})");
            }
        }
        for (bpp, pitch) in [(2, 4096), (4, 1024), (8, 2048), (16, 4096)] {
            let mut offsets: Vec<_> = (0..64)
                .flat_map(|y| (0..pitch as u32 / bpp).map(move |x| tiled_depth_offset(pitch, bpp, x, y)))
                .collect();
            offsets.sort_unstable();
            assert!(offsets.iter().enumerate().all(|(i, &offset)| offset == i as u64 * u64::from(bpp)));
        }
    }

    #[test]
    fn packed_depth_stencil_copy_clear_and_blit_preserve_other_aspect() {
        let geometry = ImageGeometry::new(vk::Format::D24_UNORM_S8_UINT, 33, 35, 1, 2).unwrap();
        let mut image = vec![0xaa; geometry.size as usize];
        let mut region = copy_region(15, 14, 2, 3);
        region.base_array_layer = 1;
        region.aspect_mask = vk::ImageAspectFlags::DEPTH;
        let values: Vec<u8> = (0..6u32).flat_map(|i| (0x00123400 + i).to_le_bytes()).collect();
        copy_buffer_to_image(&values, &mut image, &geometry, &[region]).unwrap();
        let mut depth_read = vec![0; values.len()];
        copy_image_to_buffer(&image, &mut depth_read, &geometry, &[region]).unwrap();
        assert_eq!(depth_read, values);
        region.aspect_mask = vk::ImageAspectFlags::STENCIL;
        let mut stencil_read = vec![0; 6];
        copy_image_to_buffer(&image, &mut stencil_read, &geometry, &[region]).unwrap();
        assert_eq!(stencil_read, [0xaa; 6]);
        copy_buffer_to_image(&[1, 2, 3, 4, 5, 6], &mut image, &geometry, &[region]).unwrap();
        let mut dst = vec![0x55; geometry.size as usize];
        let copy = ImageImageCopy {
            src_aspect_mask: region.aspect_mask, src_mip_level: 0, src_base_array_layer: 1,
            src_layer_count: 1, src_offset: region.image_offset,
            dst_aspect_mask: region.aspect_mask, dst_mip_level: 0, dst_base_array_layer: 1,
            dst_layer_count: 1, dst_offset: region.image_offset, extent: region.image_extent,
        };
        copy_image(&image, &mut dst, &geometry, &geometry, &[copy]).unwrap();
        copy_image_to_buffer(&dst, &mut stencil_read, &geometry, &[region]).unwrap();
        assert_eq!(stencil_read, [1, 2, 3, 4, 5, 6]);
        region.aspect_mask = vk::ImageAspectFlags::DEPTH;
        copy_image_to_buffer(&dst, &mut depth_read, &geometry, &[region]).unwrap();
        assert_eq!(depth_read, [0x55, 0x55, 0x55, 0].repeat(6));
        let rect = vk::ClearRect {
            rect: vk::Rect2D { offset: vk::Offset2D { x: 15, y: 14 }, extent: vk::Extent2D { width: 2, height: 3 } },
            base_array_layer: 1, layer_count: 1,
        };
        clear_attachment_rect(&mut dst, &geometry, [1.0f32.to_bits(), 0x22, 0, 0],
            vk::ImageAspectFlags::DEPTH, 0, rect).unwrap();
        copy_image_to_buffer(&dst, &mut depth_read, &geometry, &[region]).unwrap();
        assert_eq!(depth_read, [0xff, 0xff, 0xff, 0].repeat(6));
        let blit = ImageBlitRegion {
            src_aspect_mask: vk::ImageAspectFlags::STENCIL, src_mip_level: 0,
            src_base_array_layer: 1, src_layer_count: 1,
            src_offsets: [vk::Offset3D { x: 17, y: 14, z: 0 }, vk::Offset3D { x: 15, y: 17, z: 1 }],
            dst_aspect_mask: vk::ImageAspectFlags::STENCIL, dst_mip_level: 0,
            dst_base_array_layer: 1, dst_layer_count: 1,
            dst_offsets: [vk::Offset3D { x: 15, y: 14, z: 0 }, vk::Offset3D { x: 17, y: 17, z: 1 }],
        };
        blit_image(&image, &mut dst, &geometry, &geometry, &[blit], BlitFilter::Nearest).unwrap();
        region.aspect_mask = vk::ImageAspectFlags::STENCIL;
        copy_image_to_buffer(&dst, &mut stencil_read, &geometry, &[region]).unwrap();
        assert_eq!(stencil_read, [2, 1, 4, 3, 6, 5]);
        region.aspect_mask = vk::ImageAspectFlags::DEPTH;
        copy_image_to_buffer(&dst, &mut depth_read, &geometry, &[region]).unwrap();
        assert_eq!(depth_read, [0xff, 0xff, 0xff, 0].repeat(6));
    }

    #[test]
    fn bc_copy_round_trip_uses_blocks_and_partial_mip_edges() {
        let g = ImageGeometry::new(vk::Format::BC1_RGBA_UNORM_BLOCK, 13, 11, 2, 2).unwrap();
        assert_eq!(g.bpp, 8);
        assert_eq!(g.mip_slice_pitch(0).unwrap(), 3 * 512);
        assert_eq!(g.mip_slice_pitch(1).unwrap(), 2 * 512);
        assert_eq!(g.layer_stride(), 4096);
        let mut image = vec![0u8; g.size as usize];
        let mut region = copy_region(4, 4, 9, 7);
        region.base_array_layer = 1;
        let input: Vec<u8> = (0..48).collect();
        copy_buffer_to_image(&input, &mut image, &g, &[region]).unwrap();
        let start = 4096 + 512 + 8;
        assert_eq!(&image[start..start + 24], &input[..24]);
        assert_eq!(&image[start + 512..start + 536], &input[24..]);
        let mut output = vec![0; 48];
        copy_image_to_buffer(&image, &mut output, &g, &[region]).unwrap();
        assert_eq!(input, output);
        region.image_offset.x = 1;
        assert!(copy_buffer_to_image(&input, &mut image, &g, &[region]).is_err());
    }

    #[test]
    fn clear_handles_color_formats_and_mips() {
        let g = ImageGeometry::new(vk::Format::B8G8R8A8_UNORM, 4, 2, 1, 1).unwrap();
        let mut image = vec![0u8; g.size as usize];
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 0,
            base_array_layer: 0,
            layer_count: 0,
        };
        clear_color_image(&mut image, &g, [1.0, 0.0, 0.5, 1.0], &[range]).unwrap();
        assert_eq!(&image[0..4], &[128, 0, 255, 255]);
        assert_eq!(&image[g.row_pitch as usize..g.row_pitch as usize + 4], &[128, 0, 255, 255]);
    }

    #[test]
    fn attachment_rect_preserves_other_pixels_layers_padding_and_samples() {
        let g = ImageGeometry::new_with_samples(vk::Format::B8G8R8A8_UNORM, 4, 3, 1, 2, 4).unwrap();
        let mut image = vec![0x55; g.size as usize];
        let rect = vk::ClearRect { rect: vk::Rect2D {
            offset: vk::Offset2D { x: 1, y: 1 }, extent: vk::Extent2D { width: 2, height: 1 },
        }, base_array_layer: 1, layer_count: 1 };
        clear_attachment_rect(&mut image, &g, [1.0f32, 0.0, 0.5, 1.0].map(f32::to_bits),
            vk::ImageAspectFlags::COLOR, 0, rect).unwrap();
        let start = (g.subresource_offset(0, 1).unwrap() + g.row_pitch + 16) as usize;
        assert!(image[..start].iter().all(|&byte| byte == 0x55));
        assert_eq!(&image[start..start + 32], &[128, 0, 255, 255].repeat(8));
        assert!(image[start + 32..].iter().all(|&byte| byte == 0x55));
    }

    #[test]
    fn attachment_rect_preserves_integer_bits_and_partial_depth() {
        let g = ImageGeometry::new(vk::Format::R32G32B32A32_UINT, 2, 2, 1, 1).unwrap();
        let mut image = vec![0x55; g.size as usize];
        let rect = vk::ClearRect { rect: vk::Rect2D {
            offset: vk::Offset2D { x: 1, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 },
        }, base_array_layer: 0, layer_count: 1 };
        let value = [0xdeadbeef, 0xffffffff, 0x87654321, 0x12345678];
        clear_attachment_rect(&mut image, &g, value, vk::ImageAspectFlags::COLOR, 0, rect).unwrap();
        assert_eq!(&image[16..32], &value.map(u32::to_le_bytes).concat());
        let depth = ImageGeometry::new(vk::Format::D32_SFLOAT, 2, 2, 1, 1).unwrap();
        let mut image = vec![0x55; depth.size as usize];
        clear_attachment_rect(&mut image, &depth, [0; 4], vk::ImageAspectFlags::DEPTH, 0, rect).unwrap();
        assert_eq!(&image[4..8], &[0; 4]);
        assert!(image[..4].iter().chain(&image[8..]).all(|&byte| byte == 0x55));
    }

    #[test]
    fn blit_scales_and_mirrors_the_slices_of_a_volume() {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UINT] {
            let volume = |depth| ImageGeometry::new_3d(format, 2, 2, depth, 1, 1, 1).unwrap();
            let slices = |geometry: &ImageGeometry, image: &[u8]| -> Vec<u8> {
                (0..geometry.depth).map(|z| {
                    let base = geometry.subresource_slice_offset(0, 0, z).unwrap() as usize;
                    let value = image[base];
                    for (x, y) in [(1, 0), (0, 1), (1, 1)] {
                        assert_eq!(image[base + y * geometry.row_pitch as usize + 4 * x], value);
                    }
                    value
                }).collect()
            };
            let (src_g, dst_g) = (volume(2), volume(4));
            let mut src = vec![0u8; src_g.size as usize];
            for (z, value) in [(0, 40), (1, 80)] {
                let base = src_g.subresource_slice_offset(0, 0, z).unwrap() as usize;
                src[base..base + src_g.slice_pitch as usize].fill(value);
            }
            let color = vk::ImageAspectFlags::COLOR;
            let at = |x, y, z| vk::Offset3D { x, y, z };
            let region = |src_z: [i32; 2], dst_z: [i32; 2]| ImageBlitRegion {
                src_aspect_mask: color, src_mip_level: 0, src_base_array_layer: 0, src_layer_count: 1,
                src_offsets: [at(0, 0, src_z[0]), at(2, 2, src_z[1])],
                dst_aspect_mask: color, dst_mip_level: 0, dst_base_array_layer: 0, dst_layer_count: 1,
                dst_offsets: [at(0, 0, dst_z[0]), at(2, 2, dst_z[1])],
            };
            let blit = |src_z, dst_z, filter| {
                let mut dst = vec![0u8; dst_g.size as usize];
                blit_image(&src, &mut dst, &src_g, &dst_g, &[region(src_z, dst_z)], filter).map(|()| slices(&dst_g, &dst))
            };
            let nearest = BlitFilter::Nearest;
            assert_eq!(blit([0, 2], [0, 4], nearest).unwrap(), [40, 40, 80, 80]);
            assert_eq!(blit([2, 0], [0, 4], nearest).unwrap(), [80, 80, 40, 40]);
            assert_eq!(blit([0, 2], [4, 0], nearest).unwrap(), [80, 80, 40, 40]);
            assert_eq!(blit([2, 0], [4, 0], nearest).unwrap(), [40, 40, 80, 80]);
            assert_eq!(blit([1, 2], [1, 3], nearest).unwrap(), [0, 80, 80, 0]);
            assert!(blit([0, 3], [0, 4], nearest).is_err());
            assert!(blit([0, 2], [0, 5], nearest).is_err());
            assert!(blit([0, 2], [2, 2], nearest).is_err());
            if format == vk::Format::R8G8B8A8_UNORM {
                assert_eq!(blit([0, 2], [0, 4], BlitFilter::Linear).unwrap(), [40, 50, 70, 80]);
            }
            // One slice of the volume to a 2D image.
            let plane = ImageGeometry::new(format, 2, 2, 1, 1).unwrap();
            let mut dst = vec![0u8; plane.size as usize];
            blit_image(&src, &mut dst, &src_g, &plane, &[region([1, 2], [0, 1])], nearest).unwrap();
            assert_eq!(slices(&plane, &dst), [80]);
        }
    }

    #[test]
    fn blit_nearest_and_linear_scale() {
        let src_g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 2, 2, 1, 1).unwrap();
        let dst_g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 4, 4, 1, 1).unwrap();
        let mut src = vec![0u8; src_g.size as usize];
        for y in 0..2 {
            for x in 0..2 {
                let o = y * src_g.row_pitch as usize + x * 4;
                let v = (x + y * 2) as u8;
                src[o..o + 4].copy_from_slice(&[v * 64, 0, 0, 255]);
            }
        }
        let region = ImageBlitRegion {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 0,
            src_layer_count: 1,
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 2, y: 2, z: 0 }],
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 4, y: 4, z: 0 }],
        };
        let mut dst = vec![0u8; dst_g.size as usize];
        blit_image(&src, &mut dst, &src_g, &dst_g, &[region], BlitFilter::Nearest).unwrap();
        let px = |x: usize, y: usize| -> u8 {
            let o = y * dst_g.row_pitch as usize + x * 4;
            dst[o]
        };
        assert_eq!(px(0, 0), 0);
        assert_eq!(dst[3 * dst_g.row_pitch as usize + 3 * 4], 3 * 64);
        assert_eq!(px(1, 0), 0);
        assert_eq!(px(2, 0), 64);

        // Standard Vulkan 2D blit uses z = 0..1 on both src and dst.
        let mut vk_2d_region = region;
        vk_2d_region.src_offsets[1].z = 1;
        vk_2d_region.dst_offsets[1].z = 1;
        dst.fill(0);
        blit_image(&src, &mut dst, &src_g, &dst_g, &[vk_2d_region], BlitFilter::Nearest).unwrap();
        assert_eq!(dst[3 * dst_g.row_pitch as usize + 3 * 4], 3 * 64);

        // Half-float blit and MSAA resolve round-trip.
        let f16_src_g = ImageGeometry::new_with_samples(vk::Format::R16G16_SFLOAT, 1, 1, 1, 1, 2).unwrap();
        let f16_dst_g = ImageGeometry::new(vk::Format::R16G16_SFLOAT, 1, 1, 1, 1).unwrap();
        let mut f16_src = vec![0u8; f16_src_g.size as usize];
        let mut f16_dst = vec![0u8; f16_dst_g.size as usize];
        f16_src[0..2].copy_from_slice(&float_to_half(1.0).to_le_bytes());
        f16_src[2..4].copy_from_slice(&float_to_half(0.0).to_le_bytes());
        f16_src[4..6].copy_from_slice(&float_to_half(3.0).to_le_bytes());
        f16_src[6..8].copy_from_slice(&float_to_half(2.0).to_le_bytes());
        let res_region = ImageImageCopy {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 0,
            src_layer_count: 1,
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: 1, height: 1, depth: 1 },
        };
        resolve_image(&f16_src, &mut f16_dst, &f16_src_g, &f16_dst_g, &[res_region]).unwrap();
        assert_eq!(half_to_float(u16::from_le_bytes([f16_dst[0], f16_dst[1]])), 2.0);
        assert_eq!(half_to_float(u16::from_le_bytes([f16_dst[2], f16_dst[3]])), 1.0);

        // Packed16 and A2B10G10R10 encode/decode round-trip.
        for fmt in [
            vk::Format::B4G4R4A4_UNORM_PACK16,
            vk::Format::R5G6B5_UNORM_PACK16,
            vk::Format::A1R5G5B5_UNORM_PACK16,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        ] {
            let bpp = bytes_per_pixel(fmt).unwrap() as usize;
            let mut buf = [0u8; 4];
            assert!(encode_pixel([1.0, 0.0, 0.0, 1.0], fmt, &mut buf[..bpp]));
            let decoded = decode_pixel(&buf[..bpp], fmt).unwrap();
            assert!((decoded[0] - 1.0).abs() < 1e-3 && decoded[1] == 0.0 && decoded[2] == 0.0);
        }

        // Integer blit preserves exact raw bytes with nearest filter and rejects linear filter.
        let int_g = ImageGeometry::new(vk::Format::R16G16_SINT, 2, 2, 1, 1).unwrap();
        let mut int_src = vec![0u8; int_g.size as usize];
        let mut int_dst = vec![0u8; int_g.size as usize];
        int_src[0..4].copy_from_slice(&[0xff, 0x7f, 0x00, 0x80]); // (32767, -32768)
        let int_region = ImageBlitRegion {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 0,
            src_layer_count: 1,
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 2, y: 2, z: 1 }],
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 2, y: 2, z: 1 }],
        };
        blit_image(&int_src, &mut int_dst, &int_g, &int_g, &[int_region], BlitFilter::Nearest).unwrap();
        assert_eq!(&int_dst[0..4], &[0xff, 0x7f, 0x00, 0x80]);
        assert_eq!(
            blit_image(&int_src, &mut int_dst, &int_g, &int_g, &[int_region], BlitFilter::Linear),
            Err(TransferError::UnsupportedFormat)
        );

        // Cross-format signed integer blit clamps and fills default (0, 1) channels + src X flip.
        let int8_g = ImageGeometry::new(vk::Format::R8G8B8A8_SINT, 2, 2, 1, 1).unwrap();
        let mut int8_dst = vec![0u8; int8_g.size as usize];
        let mut flip_region = int_region;
        flip_region.src_offsets = [vk::Offset3D { x: 2, y: 0, z: 0 }, vk::Offset3D { x: 0, y: 2, z: 1 }];
        blit_image(&int_src, &mut int8_dst, &int_g, &int8_g, &[flip_region], BlitFilter::Nearest).unwrap();
        // Source x=0 flipped to dst x=1: (32767, -32768) -> (127, -128, 0, 1).
        assert_eq!(&int8_dst[4..8], &[127u8, (-128i8) as u8, 0, 1]);

        // sRGB blit converts through linear space.
        let srgb_g = ImageGeometry::new(vk::Format::R8G8B8A8_SRGB, 1, 1, 1, 1).unwrap();
        let unorm_g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 1, 1, 1, 1).unwrap();
        let mut srgb_src = vec![0u8; srgb_g.size as usize];
        let mut unorm_dst = vec![0u8; unorm_g.size as usize];
        srgb_src[0..4].copy_from_slice(&[188, 0, 0, 128]); // ~0.5 linear in sRGB
        let one_region = ImageBlitRegion {
            src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 1, y: 1, z: 1 }],
            dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 1, y: 1, z: 1 }],
            ..int_region
        };
        blit_image(&srgb_src, &mut unorm_dst, &srgb_g, &unorm_g, &[one_region], BlitFilter::Nearest).unwrap();
        assert!((unorm_dst[0] as i32 - 128).abs() <= 2 && unorm_dst[3] == 128);

        // B10G11R11_UFLOAT and E5B9G9R9_UFLOAT clear + BLIT_SRC decode to RGBA8_UNORM.
        for fmt in [vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::E5B9G9R9_UFLOAT_PACK32] {
            let pf_g = ImageGeometry::new(fmt, 1, 1, 1, 1).unwrap();
            let mut pf_src = vec![0u8; pf_g.size as usize];
            let range = SubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            clear_color_image(&mut pf_src, &pf_g, [1.0, 0.5, 0.25, 1.0], &[range]).unwrap();
            unorm_dst.fill(0);
            blit_image(&pf_src, &mut unorm_dst, &pf_g, &unorm_g, &[one_region], BlitFilter::Nearest).unwrap();
            assert_eq!(unorm_dst[0], 255);
            assert!((unorm_dst[1] as i32 - 128).abs() <= 2);
            assert!((unorm_dst[2] as i32 - 64).abs() <= 2);
            assert_eq!(unorm_dst[3], 255);
        }
    }

    #[test]
    fn layout_tracker_transitions_and_rejects_mismatch() {
        let mut tracker = LayoutTracker::new();
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 0,
            base_array_layer: 0,
            layer_count: 0,
        };
        tracker
            .transition(&range, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .unwrap();
        assert_eq!(tracker.layout(0, 0).as_raw(), vk::ImageLayout::TRANSFER_DST_OPTIMAL.as_raw());
        let err = tracker
            .transition(&range, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .unwrap_err();
        assert_eq!(err, TransferError::MismatchedLayout);
        tracker
            .transition(
                &range,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .unwrap();
        assert_eq!(tracker.layout(0, 0).as_raw(), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw());
    }

    #[test]
    fn cache_barrier_stream_contains_expected_packets() {
        let mut action = CacheAction::default();
        action.flush_color = true;
        action.invalidate_uche = true;
        let words = emit_cache_barrier(action, 0x1234_5000, 7).unwrap();
        assert!(words.contains(&crate::pm4::pkt4_hdr(0x0e91, 5).unwrap()));
        assert!(words.contains(&0x1234_5000));
        assert!(words.contains(&7));
        assert!(emit_cache_barrier(CacheAction::default(), 0, 0).unwrap().is_empty());
    }

    #[test]
    fn barrier_plan_flushes_color_and_invalidates_uche() {
        let action = barrier_cache_action(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::SHADER_READ,
        );
        assert!(action.flush_color);
        assert!(action.invalidate_uche);
        let action = barrier_cache_action(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );
        assert!(action.flush_color);
        assert!(action.invalidate_uche);
        let action = barrier_cache_action(
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        );
        assert!(action.is_empty());
    }

    #[test]
    fn dynamic_glyph_atlas_upload_stress_has_no_dropped_tiles() {
        const WIDTH: u32 = 256;
        const HEIGHT: u32 = 256;
        const TILE: u32 = 16;
        let atlas = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, WIDTH, HEIGHT, 1, 1).unwrap();
        let mut image = vec![0u8; atlas.size as usize];
        let mut staging = vec![0u8; (TILE * TILE * 4) as usize];
        let mut expected = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
        let mut seed = 0x1234_5678u32;
        let mut uploaded = 0usize;
        for tile_y in 0..(HEIGHT / TILE) {
            for tile_x in 0..(WIDTH / TILE) {
                for pixel in staging.chunks_exact_mut(4) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    pixel[0] = (seed >> 8) as u8;
                    pixel[1] = (seed >> 16) as u8;
                    pixel[2] = (seed >> 24) as u8;
                    pixel[3] = 255;
                }
                let region = copy_region((tile_x * TILE) as i32, (tile_y * TILE) as i32, TILE, TILE);
                copy_buffer_to_image(&staging, &mut image, &atlas, &[region]).unwrap();
                for y in 0..TILE {
                    for x in 0..TILE {
                        let so = ((y * TILE + x) * 4) as usize;
                        let eo = (((tile_y * TILE + y) * WIDTH + tile_x * TILE + x) * 4) as usize;
                        expected[eo..eo + 4].copy_from_slice(&staging[so..so + 4]);
                    }
                }
                uploaded += 1;
            }
        }
        assert_eq!(uploaded, 16 * 16);
        let mut readback = vec![0u8; expected.len()];
        let full = copy_region(0, 0, WIDTH, HEIGHT);
        copy_image_to_buffer(&image, &mut readback, &atlas, &[full]).unwrap();
        for y in 0..HEIGHT as usize {
            let row = y * WIDTH as usize * 4;
            let img_row = y * atlas.row_pitch as usize;
            assert_eq!(&readback[row..row + WIDTH as usize * 4], &expected[row..row + WIDTH as usize * 4]);
            assert_eq!(&image[img_row..img_row + WIDTH as usize * 4], &expected[row..row + WIDTH as usize * 4]);
        }
    }

    #[test]
    fn clean_cache_barrier_emits_flush_timestamp() {
        let action = CacheAction {
            flush_color: false,
            invalidate_uche: false,
            clean_cache: true,
        };
        let words = emit_cache_barrier(action, 0x1234_5000, 9).unwrap();
        assert!(words.contains(&crate::pm4::pkt7_hdr(0x46, 4).unwrap()));
        assert!(words.contains(&0x1234_5000));
        assert!(words.contains(&9));
        assert!(!words.contains(&crate::pm4::pkt4_hdr(0x0e91, 5).unwrap()));
    }

    #[test]
    fn reads_of_any_color_target_flush_the_color_cache() {
        let mut hazards = HazardTracker::new();
        let targets = [(0x1000, 1), (0x2000, 2)];
        hazards.before_draw(&targets, &[]);
        hazards.record_color_write(&targets);
        assert!(!hazards.before_draw(&targets, &[3]).action.flush_color);
        assert!(hazards.before_draw(&targets, &[2]).action.flush_color);
        // One target less is a different set.
        hazards.record_color_write(&targets);
        assert!(hazards.before_draw(&targets[..1], &[]).action.flush_color);
    }

    #[test]
    fn hazard_tracker_only_flushes_ccu_on_real_hazards() {
        let mut hazards = HazardTracker::new();
        let first = hazards.before_draw(&[(0x1000, 1)], &[]);
        assert!(first.action.is_empty());
        assert!(first.invalidate_color);
        hazards.record_color_write(&[(0x1000, 1)]);
        assert!(hazards.color_dirty());

        // Consecutive draws to the same target keep the CCU dirty.
        let same = hazards.before_draw(&[(0x1000, 1)], &[2, 3]);
        assert!(same.action.is_empty());
        assert!(!same.invalidate_color);
        assert!(hazards.color_dirty());

        // A draw that samples the rendered target flushes first.
        let sampling = hazards.before_draw(&[(0x1000, 1)], &[1]);
        assert!(sampling.action.flush_color);
        assert!(sampling.action.clean_cache);
        assert!(sampling.invalidate_color);

        hazards.record_color_write(&[(0x2000, 2)]);
        let switched = hazards.before_draw(&[(0x3000, 3)], &[]);
        assert!(switched.action.flush_color);
        assert!(switched.invalidate_color);

        hazards.record_color_write(&[(0x3000, 3)]);
        let pending = hazards.pending_visible();
        assert!(pending.flush_color);
        assert!(pending.clean_cache);
        assert!(!hazards.color_dirty());
        let after_flush = hazards.before_draw(&[(0x3000, 3)], &[]);
        assert!(after_flush.action.is_empty());
        assert!(after_flush.invalidate_color);
    }

    fn sample_after_render() -> CacheAction {
        CacheAction { flush_color: true, invalidate_uche: true, clean_cache: false }
    }

    #[test]
    fn deferred_barrier_flushes_dirty_color_in_the_next_draw() {
        let mut hazards = HazardTracker::new();
        hazards.before_draw(&[(0x1000, 1)], &[]);
        hazards.record_color_write(&[(0x1000, 1)]);
        hazards.defer_barrier(sample_after_render());
        // The color is still dirty: the barrier itself did nothing.
        assert!(hazards.color_dirty());
        let next = hazards.before_draw(&[(0x1000, 1)], &[]);
        assert!(next.action.flush_color && next.action.clean_cache);
        assert!(next.invalidate_color);
        // One barrier gives one flush.
        hazards.record_color_write(&[(0x1000, 1)]);
        let after = hazards.before_draw(&[(0x1000, 1)], &[]);
        assert!(after.action.is_empty() && !after.invalidate_color);
    }

    #[test]
    fn deferred_barrier_with_clean_caches_adds_no_flush() {
        let mut hazards = HazardTracker::new();
        hazards.before_draw(&[(0x1000, 1)], &[]);
        // As after a draw whose stream ends with all flushes.
        hazards.note_barrier(CacheAction { flush_color: true, clean_cache: true, invalidate_uche: false });
        hazards.defer_barrier(sample_after_render());
        let next = hazards.before_draw(&[(0x1000, 1)], &[1]);
        assert!(next.action.is_empty());
        assert!(next.invalidate_color);
    }

    #[test]
    fn cpu_access_after_a_deferred_barrier_sees_flushed_data() {
        for write in [false, true] {
            let mut hazards = HazardTracker::new();
            hazards.record_color_write(&[(0x1000, 1)]);
            hazards.record_gpu_write();
            hazards.defer_barrier(sample_after_render());
            let action = hazards.before_cpu_access(write);
            assert!(action.flush_color && action.clean_cache);
            assert!(!hazards.color_dirty() && !hazards.cache_dirty());
            // The flush answered the barrier. It does not come back later.
            hazards.record_color_write(&[(0x1000, 1)]);
            assert!(!hazards.before_draw(&[(0x1000, 1)], &[]).action.flush_color);
        }
    }

    #[test]
    fn a_deferred_barrier_never_loses_a_gpu_write() {
        let mut hazards = HazardTracker::new();
        hazards.record_gpu_write();
        hazards.defer_barrier(sample_after_render());
        assert!(hazards.cache_dirty());
        assert!(hazards.pending_visible().clean_cache);
    }

    #[test]
    fn hazard_tracker_handles_gpu_and_cpu_writes() {
        let mut hazards = HazardTracker::new();
        hazards.record_gpu_write();
        assert!(hazards.cache_dirty());
        let action = hazards.pending_visible();
        assert!(action.clean_cache);
        assert!(!action.flush_color);
        assert!(!hazards.cache_dirty());

        hazards.record_color_write(&[(0x4000, 4)]);
        let cpu_write = hazards.before_cpu_access(true);
        assert!(cpu_write.flush_color);
        assert!(cpu_write.clean_cache);
        let next = hazards.before_draw(&[(0x4000, 4)], &[]);
        assert!(next.action.invalidate_uche);
        assert!(next.invalidate_color);
        assert!(next.action.flush_color == false);
    }

    #[test]
    fn d16_clear_includes_padded_tiles() {
        let geometry = ImageGeometry::new(vk::Format::D16_UNORM, 129, 17, 1, 1).unwrap();
        assert_eq!(geometry.row_pitch, 512);
        assert_eq!(geometry.size, 512 * 32);
        let mut image = vec![0xabu8; geometry.size as usize];
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        clear_color_image(&mut image, &geometry, [0.5, 0.0, 0.0, 0.0], &[range]).unwrap();
        assert!(image.chunks_exact(2).all(|c| c == 0x8000u16.to_le_bytes()));
    }

    #[test]
    fn multisample_depth_clears_and_copies_all_samples_of_a_pixel() {
        let (depth, stencil) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL);
        for (format, samples) in [
            (vk::Format::D16_UNORM, 2), (vk::Format::D16_UNORM, 4), (vk::Format::D32_SFLOAT, 4),
            (vk::Format::D24_UNORM_S8_UINT, 2), (vk::Format::D24_UNORM_S8_UINT, 4),
        ] {
            let g = ImageGeometry::new_with_samples(format, 70, 20, 1, 1, samples).unwrap();
            let rect = |x, y, width, height| vk::ClearRect {
                rect: vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width, height } },
                base_array_layer: 0, layer_count: 1,
            };
            let changed = |image: &[u8]| image.iter().filter(|&&byte| byte != 0x55).count() as u32;
            let one = [1.0f32.to_bits(), 0xee, 0, 0];
            let mut image = vec![0x55u8; g.size as usize];
            clear_attachment_rect(&mut image, &g, one, depth, 0, rect(3, 5, 60, 13)).unwrap();
            let depth_bytes = if format == vk::Format::D24_UNORM_S8_UINT { 3 } else { g.bpp };
            assert_eq!(changed(&image), 60 * 13 * samples * depth_bytes);
            let mut copy = vec![0x55u8; g.size as usize];
            let region = |x, y| ImageImageCopy {
                src_aspect_mask: depth, src_mip_level: 0, src_base_array_layer: 0, src_layer_count: 1,
                src_offset: vk::Offset3D { x: 3, y: 5, z: 0 },
                dst_aspect_mask: depth, dst_mip_level: 0, dst_base_array_layer: 0, dst_layer_count: 1,
                dst_offset: vk::Offset3D { x, y, z: 0 }, extent: vk::Extent3D { width: 60, height: 13, depth: 1 },
            };
            copy_image(&image, &mut copy, &g, &g, &[region(3, 5)]).unwrap();
            assert!(copy == image);
            let mut moved = vec![0x55u8; g.size as usize];
            copy_image(&image, &mut moved, &g, &g, &[region(10, 0)]).unwrap();
            let mut expected = vec![0x55u8; g.size as usize];
            clear_attachment_rect(&mut expected, &g, one, depth, 0, rect(10, 0, 60, 13)).unwrap();
            assert!(moved == expected);
            if format == vk::Format::D24_UNORM_S8_UINT {
                clear_attachment_rect(&mut image, &g, one, stencil, 0, rect(3, 5, 60, 13)).unwrap();
                assert_eq!(image.iter().filter(|&&byte| byte == 0xee).count() as u32, 60 * 13 * samples);
            }
        }
    }

    #[test]
    fn full_d32_clear_fills_the_whole_allocation() {
        let g = ImageGeometry::new(vk::Format::D32_SFLOAT, 33, 17, 1, 1).unwrap();
        let mut image = vec![0xabu8; g.size as usize];
        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        clear_color_image(&mut image, &g, [0.5, 0.0, 0.0, 0.0], &[range]).unwrap();
        let want = 0.5f32.to_bits().to_le_bytes();
        assert!(image.chunks_exact(4).all(|c| c == want));
    }

    #[test]
    fn multisample_geometry_clear_and_resolve() {
        let msaa = ImageGeometry::new_with_samples(
            vk::Format::R8G8B8A8_UNORM,
            4,
            2,
            1,
            1,
            4,
        )
        .unwrap();
        assert_eq!(msaa.bpp, 4);
        assert_eq!(msaa.samples, 4);
        assert_eq!(msaa.row_pitch, 256);
        assert_eq!(msaa.size, 2 * 256);
        let full = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 0,
            base_array_layer: 0,
            layer_count: 0,
        };
        let mut src = vec![0u8; msaa.size as usize];
        clear_color_image(&mut src, &msaa, [1.0, 0.5, 0.25, 1.0], &[full]).unwrap();
        let pixel = [255u8, 128, 64, 255];
        for y in 0..2usize {
            for x in 0..4usize {
                for sample in 0..4usize {
                    let off = y * msaa.row_pitch as usize + x * 16 + sample * 4;
                    assert_eq!(&src[off..off + 4], &pixel);
                }
            }
        }

        // Every sample is resolved into one destination pixel.
        let dst_geometry =
            ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 4, 2, 1, 1).unwrap();
        let mut dst = vec![0u8; dst_geometry.size as usize];
        let region = ImageImageCopy {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 0,
            src_layer_count: 1,
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: 4, height: 2, depth: 1 },
        };
        // Write distinct sample values per pixel.
        for y in 0..2usize {
            for x in 0..4usize {
                let base = y * msaa.row_pitch as usize + x * 16;
                src[base..base + 4].copy_from_slice(&[0, 0, 0, 255]);
                for sample in 1..4usize {
                    let off = base + sample * 4;
                    src[off..off + 4].copy_from_slice(&[100, 50, 20, 255]);
                }
            }
        }
        resolve_image(&src, &mut dst, &msaa, &dst_geometry, &[region]).unwrap();
        let expected = [75u8, 38, 15, 255];
        for y in 0..2usize {
            for x in 0..4usize {
                let off = y * dst_geometry.row_pitch as usize + x * 4;
                assert_eq!(&dst[off..off + 4], &expected);
            }
        }
        // A render pass selects a slice of a 3D image as a layer, a resolve command as an offset.
        let volume = ImageGeometry::new_3d(vk::Format::R8G8B8A8_UNORM, 4, 2, 3, 1, 1, 1).unwrap();
        let slice_bytes = volume.mip_slice_pitch(0).unwrap() as usize;
        for (layer, z) in [(1, 0), (0, 1)] {
            let mut slices = vec![0u8; volume.size as usize];
            let mut to_slice = region;
            (to_slice.dst_base_array_layer, to_slice.dst_offset.z) = (layer, z);
            resolve_image(&src, &mut slices, &msaa, &volume, &[to_slice]).unwrap();
            assert_eq!(&slices[slice_bytes..slice_bytes + 4], &expected);
            assert!(slices[..slice_bytes].iter().chain(&slices[2 * slice_bytes..]).all(|&byte| byte == 0));
            to_slice.dst_offset.z += 2;
            assert_eq!(resolve_image(&src, &mut slices, &msaa, &volume, &[to_slice]), Err(TransferError::OutOfBounds));
        }
        let single = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 4, 2, 1, 1).unwrap();
        assert_eq!(
            resolve_image(&dst, &mut dst.clone(), &single, &dst_geometry, &[region]),
            Err(TransferError::UnsupportedFormat)
        );
        assert_eq!(
            copy_image(&src, &mut dst, &msaa, &dst_geometry, &[region]),
            Err(TransferError::UnsupportedFormat)
        );
    }

    #[test]
    fn multisample_copy_preserves_samples_and_unrelated_pixels() {
        for samples in [2, 4] {
            let geometry = ImageGeometry::new_with_samples(
                vk::Format::R8G8B8A8_UNORM, 4, 3, 1, 1, samples,
            ).unwrap();
            let pixel_bytes = (4 * samples) as usize;
            let pitch = geometry.row_pitch as usize;
            let mut src = vec![0; geometry.size as usize];
            let mut dst = vec![0xAD; geometry.size as usize];
            let start = pitch + pixel_bytes;
            for (index, byte) in src[start..start + 2 * pixel_bytes].iter_mut().enumerate() {
                *byte = index as u8;
            }
            let region = ImageImageCopy {
                src_aspect_mask: vk::ImageAspectFlags::COLOR,
                src_mip_level: 0, src_base_array_layer: 0, src_layer_count: 1,
                src_offset: vk::Offset3D { x: 1, y: 1, z: 0 },
                dst_aspect_mask: vk::ImageAspectFlags::COLOR,
                dst_mip_level: 0, dst_base_array_layer: 0, dst_layer_count: 1,
                dst_offset: vk::Offset3D { x: 2, y: 2, z: 0 },
                extent: vk::Extent3D { width: 2, height: 1, depth: 1 },
            };
            copy_image(&src, &mut dst, &geometry, &geometry, &[region]).unwrap();
            let dest = 2 * pitch + 2 * pixel_bytes;
            assert_eq!(&dst[dest..dest + 2 * pixel_bytes], &src[start..start + 2 * pixel_bytes]);
            assert!(dst[..dest].iter().chain(&dst[dest + 2 * pixel_bytes..]).all(|&b| b == 0xAD));
        }
    }

    #[test]
    fn image_to_image_copy_handles_offsets_and_layers() {
        let geometry = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 4, 4, 1, 2).unwrap();
        let mut src = vec![0u8; geometry.size as usize];
        let mut dst = vec![0u8; geometry.size as usize];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let region = ImageImageCopy {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 1,
            src_layer_count: 1,
            src_offset: vk::Offset3D { x: 1, y: 1, z: 0 },
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offset: vk::Offset3D { x: 0, y: 2, z: 0 },
            extent: vk::Extent3D { width: 2, height: 1, depth: 1 },
        };
        copy_image(&src, &mut dst, &geometry, &geometry, &[region]).unwrap();
        let src_base = geometry.subresource_offset(0, 1).unwrap() as usize;
        let dst_base = geometry.subresource_offset(0, 0).unwrap() as usize;
        let pitch = geometry.row_pitch as usize;
        for x in 0..2 {
            let so = src_base + pitch + x * 4 + 4;
            let do_ = dst_base + (2 * pitch) + x * 4;
            assert_eq!(&dst[do_..do_ + 4], &src[so..so + 4]);
        }
        let mut bad = region;
        bad.extent.width = 4;
        assert_eq!(
            copy_image(&src, &mut dst, &geometry, &geometry, &[bad]),
            Err(TransferError::OutOfBounds)
        );
    }

    #[test]
    fn image_copy_pairs_the_layers_of_a_2d_image_with_the_slices_of_a_3d_image() {
        let layers = ImageGeometry::new(vk::Format::R8G8B8A8_UINT, 4, 4, 1, 5).unwrap();
        let volume = ImageGeometry::new_3d(vk::Format::R8G8B8A8_UINT, 4, 4, 5, 1, 1, 1).unwrap();
        // Three layers from layer 2, three slices from slice 1.
        let to_volume = ImageImageCopy {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0, src_base_array_layer: 2, src_layer_count: 3,
            src_offset: vk::Offset3D { x: 1, y: 1, z: 0 },
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0, dst_base_array_layer: 0, dst_layer_count: 1,
            dst_offset: vk::Offset3D { x: 2, y: 0, z: 1 },
            extent: vk::Extent3D { width: 2, height: 1, depth: 3 },
        };
        let to_layers = ImageImageCopy {
            src_base_array_layer: 0, src_layer_count: 1, src_offset: to_volume.dst_offset,
            dst_base_array_layer: 2, dst_layer_count: 3, dst_offset: to_volume.src_offset,
            ..to_volume
        };
        let layer_at = |i: u32| layers.subresource_slice_offset(0, 2 + i, 0).unwrap() as usize + layers.row_pitch as usize + 4;
        let slice_at = |i: u32| volume.subresource_slice_offset(0, 0, 1 + i).unwrap() as usize + 8;

        let mut flat = vec![0u8; layers.size as usize];
        for i in 0..3 {
            flat[layer_at(i)..layer_at(i) + 8].fill(10 + i as u8);
        }
        let mut solid = vec![0u8; volume.size as usize];
        copy_image(&flat, &mut solid, &layers, &volume, &[to_volume]).unwrap();
        for i in 0..3 {
            assert_eq!(solid[slice_at(i)..slice_at(i) + 8], [10 + i as u8; 8]);
        }
        assert_eq!(solid.iter().filter(|&&byte| byte != 0).count(), 24);

        let mut back = vec![0u8; layers.size as usize];
        copy_image(&solid, &mut back, &volume, &layers, &[to_layers]).unwrap();
        assert_eq!(back, flat);

        let copy = |region| copy_image(&flat, &mut vec![0u8; volume.size as usize], &layers, &volume, &[region]);
        // The number of slices must be the number of layers.
        let mut bad = to_volume;
        bad.extent.depth = 2;
        assert_eq!(copy(bad), Err(TransferError::InvalidArgument));
        bad = to_volume;
        bad.src_layer_count = 2;
        assert_eq!(copy(bad), Err(TransferError::InvalidArgument));
        // Neither the layers nor the slices may go past the end.
        bad = to_volume;
        bad.src_base_array_layer = 3;
        assert_eq!(copy(bad), Err(TransferError::OutOfBounds));
        bad = to_volume;
        bad.dst_offset.z = 3;
        assert_eq!(copy(bad), Err(TransferError::OutOfBounds));
    }

    #[test]
    fn mip_pitch_minifies_padded_base_and_volume_stride_stops_at_minimum() {
        let image = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 129, 19, 4, 1).unwrap();
        assert_eq!(image.row_pitch, 768);
        assert_eq!(image.mip_extent(1).unwrap(), (64, 9, 512));
        assert_eq!(image.mip_extent(2).unwrap(), (32, 4, 256));
        assert_eq!(image.mip_offset(2).unwrap(), 768 * 19 + 512 * 9);

        let volume = ImageGeometry::new_3d(vk::Format::R8G8B8A8_UNORM, 128, 128, 8, 4, 1, 1).unwrap();
        assert_eq!(volume.mip_slice_pitch(0).unwrap(), 65536);
        assert_eq!(volume.mip_slice_pitch(1).unwrap(), 16384);
        assert_eq!(volume.mip_slice_pitch(2).unwrap(), 16384);
        assert_eq!(volume.mip_slice_pitch(3).unwrap(), 16384);
        assert_eq!(volume.mip_offset(3).unwrap(), 8 * 65536 + 6 * 16384);
    }

    #[test]
    fn three_d_geometry_copy_and_clear_handle_slices_and_mips() {
        let g = ImageGeometry::new_3d(vk::Format::R8G8B8A8_UNORM, 4, 2, 3, 2, 1, 1).unwrap();
        assert_eq!(g.row_pitch, 256);
        assert_eq!(g.slice_pitch, 4096);
        // Mip 0 has three aligned slices; mip 1 has one.
        assert_eq!(g.mip_offset(1).unwrap(), 3 * 4096);
        assert_eq!(g.size, 4 * 4096);
        assert_eq!(g.subresource_slice_offset(0, 0, 2).unwrap(), 2 * 4096);
        assert_eq!(
            g.subresource_slice_offset(0, 0, 3),
            Err(TransferError::OutOfBounds)
        );
        // Depth formats reject 3D depth > 1.
        assert_eq!(
            ImageGeometry::new_3d(vk::Format::D16_UNORM, 4, 4, 2, 1, 1, 1).err(),
            Some(TransferError::InvalidArgument)
        );

        let mut img = vec![0u8; g.size as usize];
        let mut staging = Vec::new();
        for z in 0..2u8 {
            for y in 0..2u8 {
                for x in 0..2u8 {
                    staging.extend_from_slice(&[x + 1, y + 10, z + 20, 255]);
                }
            }
        }
        let region = ImageCopyRegion {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            image_offset: vk::Offset3D { x: 1, y: 0, z: 1 },
            image_extent: vk::Extent3D { width: 2, height: 2, depth: 2 },
        };
        copy_buffer_to_image(&staging, &mut img, &g, &[region]).unwrap();
        let mut readback = vec![0u8; staging.len()];
        copy_image_to_buffer(&img, &mut readback, &g, &[region]).unwrap();
        assert_eq!(readback, staging);

        let mut dst = vec![0u8; g.size as usize];
        let copy_3d = ImageImageCopy {
            src_aspect_mask: vk::ImageAspectFlags::COLOR,
            src_mip_level: 0,
            src_base_array_layer: 0,
            src_layer_count: 1,
            src_offset: vk::Offset3D { x: 1, y: 0, z: 1 },
            dst_aspect_mask: vk::ImageAspectFlags::COLOR,
            dst_mip_level: 0,
            dst_base_array_layer: 0,
            dst_layer_count: 1,
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D { width: 2, height: 2, depth: 2 },
        };
        copy_image(&img, &mut dst, &g, &g, &[copy_3d]).unwrap();
        let mut dst_readback = vec![0u8; staging.len()];
        let dst_region = ImageCopyRegion {
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            ..region
        };
        copy_image_to_buffer(&dst, &mut dst_readback, &g, &[dst_region]).unwrap();
        assert_eq!(dst_readback, staging);

        let range = SubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 2,
            base_array_layer: 0,
            layer_count: 1,
        };
        clear_color_image(&mut dst, &g, [1.0, 0.0, 0.5, 1.0], &[range]).unwrap();
        let slice2 = g.subresource_slice_offset(0, 0, 2).unwrap() as usize;
        assert_eq!(&dst[slice2..slice2 + 4], &[255, 0, 128, 255]);
        let mip1 = g.subresource_slice_offset(1, 0, 0).unwrap() as usize;
        assert_eq!(&dst[mip1..mip1 + 4], &[255, 0, 128, 255]);

        // 2D-array-compatible attachment rect clear on a 3D volume indexes slices by layer.
        dst.fill(0x11);
        let clear_rect = vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: 4, height: 2 },
            },
            base_array_layer: 1,
            layer_count: 2,
        };
        let value = [0.0f32, 1.0, 0.0, 1.0].map(f32::to_bits);
        clear_attachment_rect(
            &mut dst,
            &g,
            value,
            vk::ImageAspectFlags::COLOR,
            0,
            clear_rect,
        )
        .unwrap();
        let s0 = g.subresource_slice_offset(0, 0, 0).unwrap() as usize;
        let s1 = g.subresource_slice_offset(0, 0, 1).unwrap() as usize;
        let s2 = g.subresource_slice_offset(0, 0, 2).unwrap() as usize;
        assert_eq!(&dst[s0..s0 + 4], &[0x11; 4]);
        assert_eq!(&dst[s1..s1 + 4], &[0, 255, 0, 255]);
        assert_eq!(&dst[s2..s2 + 4], &[0, 255, 0, 255]);
        let oob_rect = vk::ClearRect { base_array_layer: 2, layer_count: 2, ..clear_rect };
        assert_eq!(
            clear_attachment_rect(&mut dst, &g, value, vk::ImageAspectFlags::COLOR, 0, oob_rect),
            Err(TransferError::OutOfBounds)
        );
    }
}
