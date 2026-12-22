//! Decisions for clearing attachments with a GPU draw. Pure: no device state.
//!
//! A colour clear draws a fullscreen triangle whose fragment shader writes a
//! push constant. A depth clear pins the viewport depth range to the clear
//! value and writes with compare ALWAYS. A stencil clear replaces with the
//! stencil reference. No pipeline therefore depends on a clear value.

use ash::vk;

use crate::graphics::{DepthState, Scissor, StencilFaceState, StencilState, Viewport};

/// Which fragment shader output type a colour clear needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClearShaderKind { Float, Uint, Sint }

const COMPARE_ALWAYS: u32 = 7;
const STENCIL_REPLACE: u32 = 2;

/// The shader kind for a renderable colour format; `None` when the format
/// cannot be cleared by a draw. Mirrors the set `color_format_from_vk` accepts.
pub fn clear_shader_kind(format: vk::Format) -> Option<ClearShaderKind> {
    use vk::Format as F;
    match crate::transfer::canonical_color_format(format) {
        F::R8_UINT | F::R8G8_UINT | F::R8G8B8A8_UINT | F::A2B10G10R10_UINT_PACK32
        | F::R16_UINT | F::R16G16_UINT | F::R16G16B16A16_UINT
        | F::R32_UINT | F::R32G32_UINT | F::R32G32B32A32_UINT => Some(ClearShaderKind::Uint),
        F::R8_SINT | F::R8G8_SINT | F::R8G8B8A8_SINT
        | F::R16_SINT | F::R16G16_SINT | F::R16G16B16A16_SINT
        | F::R32_SINT | F::R32G32_SINT | F::R32G32B32A32_SINT => Some(ClearShaderKind::Sint),
        F::R8_UNORM | F::R8G8_UNORM | F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB
        | F::B4G4R4A4_UNORM_PACK16 | F::R5G6B5_UNORM_PACK16 | F::A1R5G5B5_UNORM_PACK16
        | F::A2B10G10R10_UNORM_PACK32
        | F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT
        | F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32A32_SFLOAT => Some(ClearShaderKind::Float),
        _ => None,
    }
}

/// The 16 push-constant bytes for a colour clear: the four value words, little-endian.
pub fn color_push_bytes(value: [u32; 4]) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(value) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Fixed-function state for a depth and/or stencil clear draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilClear {
    pub viewport: Viewport,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
}

/// `value` is `[depth f32 bits, stencil, 0, 0]`. `None` when the aspect has
/// neither DEPTH nor STENCIL, or the depth value is NaN.
pub fn depth_stencil_clear(
    aspect: vk::ImageAspectFlags, value: [u32; 4], width: u32, height: u32,
) -> Option<DepthStencilClear> {
    let clear_depth = aspect.contains(vk::ImageAspectFlags::DEPTH);
    let clear_stencil = aspect.contains(vk::ImageAspectFlags::STENCIL);
    if !clear_depth && !clear_stencil {
        return None;
    }
    let depth = f32::from_bits(value[0]);
    if clear_depth && depth.is_nan() {
        return None;
    }
    let depth = if clear_depth { depth.clamp(0.0, 1.0) } else { 0.0 };
    let face = StencilFaceState {
        compare: COMPARE_ALWAYS,
        fail: STENCIL_REPLACE,
        pass: STENCIL_REPLACE,
        depth_fail: STENCIL_REPLACE,
        reference: value[1] & 0xff,
        compare_mask: 0xff,
        write_mask: 0xff,
    };
    Some(DepthStencilClear {
        viewport: Viewport {
            x: 0.0, y: 0.0, width: width as f32, height: height as f32,
            min_depth: depth, max_depth: depth,
        },
        depth_state: DepthState { test: clear_depth, write: clear_depth, func: COMPARE_ALWAYS },
        stencil_state: if clear_stencil {
            StencilState { enabled: true, front: face, back: face }
        } else {
            StencilState::default()
        },
    })
}

/// The rect clipped to a `width` x `height` target, or `None` when nothing is left.
pub fn clip_rect(rect: vk::Rect2D, width: u32, height: u32) -> Option<Scissor> {
    let x0 = i64::from(rect.offset.x).max(0);
    let y0 = i64::from(rect.offset.y).max(0);
    let x1 = (i64::from(rect.offset.x) + i64::from(rect.extent.width)).min(i64::from(width));
    let y1 = (i64::from(rect.offset.y) + i64::from(rect.extent.height)).min(i64::from(height));
    (x1 > x0 && y1 > y0).then(|| Scissor {
        x: x0 as i32, y: y0 as i32, width: (x1 - x0) as u32, height: (y1 - y0) as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_formats_select_integer_shaders() {
        assert_eq!(clear_shader_kind(vk::Format::R8G8B8A8_UNORM), Some(ClearShaderKind::Float));
        assert_eq!(clear_shader_kind(vk::Format::B8G8R8A8_SRGB), Some(ClearShaderKind::Float));
        assert_eq!(clear_shader_kind(vk::Format::R16G16B16A16_SFLOAT), Some(ClearShaderKind::Float));
        assert_eq!(clear_shader_kind(vk::Format::R8G8B8A8_UINT), Some(ClearShaderKind::Uint));
        assert_eq!(clear_shader_kind(vk::Format::A8B8G8R8_UINT_PACK32), Some(ClearShaderKind::Uint));
        assert_eq!(clear_shader_kind(vk::Format::R16G16B16A16_SINT), Some(ClearShaderKind::Sint));
        assert_eq!(clear_shader_kind(vk::Format::D32_SFLOAT), None);
        assert_eq!(clear_shader_kind(vk::Format::BC1_RGB_UNORM_BLOCK), None);
    }

    #[test]
    fn colour_bytes_are_the_value_words_little_endian() {
        let bytes = color_push_bytes([1.0f32.to_bits(), 0, 0x1234_5678, u32::MAX]);
        assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[8..12], &[0x78, 0x56, 0x34, 0x12]);
        assert_eq!(&bytes[12..16], &[0xff; 4]);
    }

    #[test]
    fn depth_clear_pins_the_viewport_depth_range_and_writes_always() {
        let c = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [0.25f32.to_bits(), 9, 0, 0], 64, 32).unwrap();
        assert_eq!((c.viewport.min_depth, c.viewport.max_depth), (0.25, 0.25));
        assert_eq!((c.viewport.width, c.viewport.height), (64.0, 32.0));
        assert_eq!(c.depth_state, DepthState { test: true, write: true, func: 7 });
    }

    #[test]
    fn depth_only_clear_disables_stencil() {
        let c = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [1.0f32.to_bits(), 9, 0, 0], 8, 8).unwrap();
        assert!(!c.stencil_state.enabled);
    }

    #[test]
    fn stencil_only_clear_disables_depth() {
        let c = depth_stencil_clear(vk::ImageAspectFlags::STENCIL, [0, 0x1a5, 0, 0], 8, 8).unwrap();
        assert_eq!(c.depth_state, DepthState { test: false, write: false, func: 7 });
        assert!(c.stencil_state.enabled);
        for face in [c.stencil_state.front, c.stencil_state.back] {
            assert_eq!((face.compare, face.pass, face.fail, face.depth_fail), (7, 2, 2, 2));
            assert_eq!((face.reference, face.write_mask, face.compare_mask), (0xa5, 0xff, 0xff));
        }
    }

    #[test]
    fn depth_and_stencil_clear_enables_both() {
        let aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let c = depth_stencil_clear(aspect, [0.5f32.to_bits(), 3, 0, 0], 8, 8).unwrap();
        assert!(c.depth_state.write && c.stencil_state.enabled);
        assert_eq!(c.stencil_state.front.reference, 3);
    }

    #[test]
    fn depth_value_is_clamped_and_nan_is_rejected() {
        let hi = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [2.0f32.to_bits(), 0, 0, 0], 8, 8).unwrap();
        assert_eq!(hi.viewport.min_depth, 1.0);
        let lo = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [(-1.0f32).to_bits(), 0, 0, 0], 8, 8).unwrap();
        assert_eq!(lo.viewport.min_depth, 0.0);
        assert!(depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [f32::NAN.to_bits(), 0, 0, 0], 8, 8).is_none());
        assert!(depth_stencil_clear(vk::ImageAspectFlags::COLOR, [0; 4], 8, 8).is_none());
    }

    #[test]
    fn scissor_is_clipped_to_the_target() {
        let rect = |x, y, w, h| vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width: w, height: h } };
        assert_eq!(clip_rect(rect(-4, 2, 10, 100), 8, 8), Some(Scissor { x: 0, y: 2, width: 6, height: 6 }));
        assert_eq!(clip_rect(rect(8, 0, 4, 4), 8, 8), None);
        assert_eq!(clip_rect(rect(0, 0, 0, 4), 8, 8), None);
        assert_eq!(clip_rect(rect(i32::MAX, 0, u32::MAX, 4), 8, 8), None);
    }
}
