//! Audit of the reported capabilities, for host tests only.
//!
//! `KNOWN_GAPS` lists each Vulkan 1.0 and 1.1 requirement that the driver does
//! not meet. The test fails if a new gap appears, and also if a gap is closed
//! but still listed. The capability snapshot shows any other change.
//!
//! Limits are for the features and shader stages that the driver reports:
//! vertex, fragment and compute. The format table is the one in the Vulkan
//! specification, section "Required Format Support".

use crate::entrypoints::{Extension, DEVICE_EXTENSIONS, INSTANCE_EXTENSIONS};
use crate::icd::{
    fill_properties2_chain, format_properties, image_format_properties_for, physical_limits,
    supported_core_features,
};
use crate::features::clear_unsupported_features;
use ash::vk;
use std::fmt::Write;
use Bound::{AtLeast, AtMost, HasBits};

/// Requirements that are not met, with the issue.
const KNOWN_GAPS: &[(&str, &str)] = &[
    ("limit framebuffer_no_attachments_sample_counts", "#30"),
];

enum Bound {
    AtLeast(f64),
    AtMost(f64),
    HasBits(u32),
}

type Limit = (&'static str, fn(&vk::PhysicalDeviceLimits) -> f64, Bound);

#[rustfmt::skip]
const LIMITS: &[Limit] = &[
    ("max_image_dimension1_d", |l| l.max_image_dimension1_d as f64, AtLeast(4096.0)),
    ("max_image_dimension2_d", |l| l.max_image_dimension2_d as f64, AtLeast(4096.0)),
    ("max_image_dimension3_d", |l| l.max_image_dimension3_d as f64, AtLeast(256.0)),
    ("max_image_dimension_cube", |l| l.max_image_dimension_cube as f64, AtLeast(4096.0)),
    ("max_image_array_layers", |l| l.max_image_array_layers as f64, AtLeast(256.0)),
    ("max_texel_buffer_elements", |l| l.max_texel_buffer_elements as f64, AtLeast(65536.0)),
    ("max_uniform_buffer_range", |l| l.max_uniform_buffer_range as f64, AtLeast(16384.0)),
    ("max_storage_buffer_range", |l| l.max_storage_buffer_range as f64, AtLeast(134217728.0)),
    ("max_push_constants_size", |l| l.max_push_constants_size as f64, AtLeast(128.0)),
    ("max_memory_allocation_count", |l| l.max_memory_allocation_count as f64, AtLeast(4096.0)),
    ("max_sampler_allocation_count", |l| l.max_sampler_allocation_count as f64, AtLeast(4000.0)),
    ("max_bound_descriptor_sets", |l| l.max_bound_descriptor_sets as f64, AtLeast(4.0)),
    ("max_per_stage_descriptor_samplers", |l| l.max_per_stage_descriptor_samplers as f64, AtLeast(16.0)),
    ("max_per_stage_descriptor_uniform_buffers", |l| l.max_per_stage_descriptor_uniform_buffers as f64, AtLeast(12.0)),
    ("max_per_stage_descriptor_storage_buffers", |l| l.max_per_stage_descriptor_storage_buffers as f64, AtLeast(4.0)),
    ("max_per_stage_descriptor_sampled_images", |l| l.max_per_stage_descriptor_sampled_images as f64, AtLeast(16.0)),
    ("max_per_stage_descriptor_storage_images", |l| l.max_per_stage_descriptor_storage_images as f64, AtLeast(4.0)),
    ("max_per_stage_descriptor_input_attachments", |l| l.max_per_stage_descriptor_input_attachments as f64, AtLeast(4.0)),
    ("max_descriptor_set_samplers", |l| l.max_descriptor_set_samplers as f64, AtLeast(48.0)),
    ("max_descriptor_set_uniform_buffers", |l| l.max_descriptor_set_uniform_buffers as f64, AtLeast(36.0)),
    ("max_descriptor_set_uniform_buffers_dynamic", |l| l.max_descriptor_set_uniform_buffers_dynamic as f64, AtLeast(8.0)),
    ("max_descriptor_set_storage_buffers", |l| l.max_descriptor_set_storage_buffers as f64, AtLeast(12.0)),
    ("max_descriptor_set_storage_buffers_dynamic", |l| l.max_descriptor_set_storage_buffers_dynamic as f64, AtLeast(4.0)),
    ("max_descriptor_set_sampled_images", |l| l.max_descriptor_set_sampled_images as f64, AtLeast(48.0)),
    ("max_descriptor_set_storage_images", |l| l.max_descriptor_set_storage_images as f64, AtLeast(12.0)),
    ("max_descriptor_set_input_attachments", |l| l.max_descriptor_set_input_attachments as f64, AtLeast(4.0)),
    ("max_vertex_input_attributes", |l| l.max_vertex_input_attributes as f64, AtLeast(16.0)),
    ("max_vertex_input_bindings", |l| l.max_vertex_input_bindings as f64, AtLeast(16.0)),
    ("max_vertex_input_attribute_offset", |l| l.max_vertex_input_attribute_offset as f64, AtLeast(2047.0)),
    ("max_vertex_input_binding_stride", |l| l.max_vertex_input_binding_stride as f64, AtLeast(2048.0)),
    ("max_vertex_output_components", |l| l.max_vertex_output_components as f64, AtLeast(64.0)),
    ("max_fragment_input_components", |l| l.max_fragment_input_components as f64, AtLeast(64.0)),
    ("max_fragment_output_attachments", |l| l.max_fragment_output_attachments as f64, AtLeast(4.0)),
    ("max_fragment_combined_output_resources", |l| l.max_fragment_combined_output_resources as f64, AtLeast(4.0)),
    ("max_compute_shared_memory_size", |l| l.max_compute_shared_memory_size as f64, AtLeast(16384.0)),
    ("max_compute_work_group_count[0]", |l| l.max_compute_work_group_count[0] as f64, AtLeast(65535.0)),
    ("max_compute_work_group_count[1]", |l| l.max_compute_work_group_count[1] as f64, AtLeast(65535.0)),
    ("max_compute_work_group_count[2]", |l| l.max_compute_work_group_count[2] as f64, AtLeast(65535.0)),
    ("max_compute_work_group_invocations", |l| l.max_compute_work_group_invocations as f64, AtLeast(128.0)),
    ("max_compute_work_group_size[0]", |l| l.max_compute_work_group_size[0] as f64, AtLeast(128.0)),
    ("max_compute_work_group_size[1]", |l| l.max_compute_work_group_size[1] as f64, AtLeast(128.0)),
    ("max_compute_work_group_size[2]", |l| l.max_compute_work_group_size[2] as f64, AtLeast(64.0)),
    ("sub_pixel_precision_bits", |l| l.sub_pixel_precision_bits as f64, AtLeast(4.0)),
    ("sub_texel_precision_bits", |l| l.sub_texel_precision_bits as f64, AtLeast(4.0)),
    ("mipmap_precision_bits", |l| l.mipmap_precision_bits as f64, AtLeast(4.0)),
    ("max_draw_indexed_index_value", |l| l.max_draw_indexed_index_value as f64, AtLeast(16777215.0)),
    ("max_draw_indirect_count", |l| l.max_draw_indirect_count as f64, AtLeast(1.0)),
    ("max_sampler_lod_bias", |l| l.max_sampler_lod_bias as f64, AtLeast(2.0)),
    ("max_sampler_anisotropy", |l| l.max_sampler_anisotropy as f64, AtLeast(1.0)),
    ("max_viewports", |l| l.max_viewports as f64, AtLeast(1.0)),
    ("max_viewport_dimensions[0]", |l| l.max_viewport_dimensions[0] as f64, AtLeast(4096.0)),
    ("max_viewport_dimensions[1]", |l| l.max_viewport_dimensions[1] as f64, AtLeast(4096.0)),
    ("viewport_bounds_range[1]", |l| l.viewport_bounds_range[1] as f64, AtLeast(8191.0)),
    ("min_memory_map_alignment", |l| l.min_memory_map_alignment as f64, AtLeast(64.0)),
    ("max_texel_offset", |l| l.max_texel_offset as f64, AtLeast(7.0)),
    ("max_framebuffer_width", |l| l.max_framebuffer_width as f64, AtLeast(4096.0)),
    ("max_framebuffer_height", |l| l.max_framebuffer_height as f64, AtLeast(4096.0)),
    ("max_framebuffer_layers", |l| l.max_framebuffer_layers as f64, AtLeast(256.0)),
    ("max_color_attachments", |l| l.max_color_attachments as f64, AtLeast(4.0)),
    ("max_sample_mask_words", |l| l.max_sample_mask_words as f64, AtLeast(1.0)),
    ("discrete_queue_priorities", |l| l.discrete_queue_priorities as f64, AtLeast(2.0)),
    ("point_size_range[1]", |l| l.point_size_range[1] as f64, AtLeast(1.0)),
    ("line_width_range[1]", |l| l.line_width_range[1] as f64, AtLeast(1.0)),
    ("buffer_image_granularity", |l| l.buffer_image_granularity as f64, AtLeast(1.0)),
    ("min_texel_buffer_offset_alignment", |l| l.min_texel_buffer_offset_alignment as f64, AtLeast(1.0)),
    ("min_uniform_buffer_offset_alignment", |l| l.min_uniform_buffer_offset_alignment as f64, AtLeast(1.0)),
    ("min_storage_buffer_offset_alignment", |l| l.min_storage_buffer_offset_alignment as f64, AtLeast(1.0)),
    ("non_coherent_atom_size", |l| l.non_coherent_atom_size as f64, AtLeast(1.0)),
    ("viewport_bounds_range[0]", |l| l.viewport_bounds_range[0] as f64, AtMost(-8192.0)),
    ("min_texel_offset", |l| l.min_texel_offset as f64, AtMost(-8.0)),
    ("buffer_image_granularity", |l| l.buffer_image_granularity as f64, AtMost(131072.0)),
    ("min_texel_buffer_offset_alignment", |l| l.min_texel_buffer_offset_alignment as f64, AtMost(256.0)),
    ("min_uniform_buffer_offset_alignment", |l| l.min_uniform_buffer_offset_alignment as f64, AtMost(256.0)),
    ("min_storage_buffer_offset_alignment", |l| l.min_storage_buffer_offset_alignment as f64, AtMost(256.0)),
    ("non_coherent_atom_size", |l| l.non_coherent_atom_size as f64, AtMost(256.0)),
    ("point_size_range[0]", |l| l.point_size_range[0] as f64, AtMost(1.0)),
    ("line_width_range[0]", |l| l.line_width_range[0] as f64, AtMost(1.0)),
    ("point_size_granularity", |l| l.point_size_granularity as f64, AtMost(0.0)),
    ("line_width_granularity", |l| l.line_width_granularity as f64, AtMost(0.0)),
    ("framebuffer_color_sample_counts", |l| l.framebuffer_color_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("framebuffer_depth_sample_counts", |l| l.framebuffer_depth_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("framebuffer_stencil_sample_counts", |l| l.framebuffer_stencil_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("framebuffer_no_attachments_sample_counts", |l| l.framebuffer_no_attachments_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("sampled_image_color_sample_counts", |l| l.sampled_image_color_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("sampled_image_depth_sample_counts", |l| l.sampled_image_depth_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("sampled_image_stencil_sample_counts", |l| l.sampled_image_stencil_sample_counts.as_raw() as f64, HasBits(0b101)),
    ("sampled_image_integer_sample_counts", |l| l.sampled_image_integer_sample_counts.as_raw() as f64, HasBits(0b001)),
    ("storage_image_sample_counts", |l| l.storage_image_sample_counts.as_raw() as f64, HasBits(0b001)),
];

const SAIM: u32 = vk::FormatFeatureFlags::SAMPLED_IMAGE.as_raw();
const BLSR: u32 = vk::FormatFeatureFlags::BLIT_SRC.as_raw();
const SIFL: u32 = vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR.as_raw();
const COAT: u32 = vk::FormatFeatureFlags::COLOR_ATTACHMENT.as_raw();
const BLDS: u32 = vk::FormatFeatureFlags::BLIT_DST.as_raw();
const CABL: u32 = vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND.as_raw();
const STIM: u32 = vk::FormatFeatureFlags::STORAGE_IMAGE.as_raw();
const STIA: u32 = vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC.as_raw();
const DSAT: u32 = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT.as_raw();
const TRSR: u32 = vk::FormatFeatureFlags::TRANSFER_SRC.as_raw();
const TRDS: u32 = vk::FormatFeatureFlags::TRANSFER_DST.as_raw();
const VTXB: u32 = vk::FormatFeatureFlags::VERTEX_BUFFER.as_raw();
const UTXB: u32 = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER.as_raw();
const STXB: u32 = vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER.as_raw();
const STXA: u32 = vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER_ATOMIC.as_raw();

/// Format, required features of optimal tiling, required buffer features.
#[rustfmt::skip]
const FORMATS: &[(vk::Format, u32, u32)] = &[
    (vk::Format::B4G4R4A4_UNORM_PACK16, SAIM | BLSR | TRSR | TRDS | SIFL, 0),
    (vk::Format::R5G6B5_UNORM_PACK16, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, 0),
    (vk::Format::A1R5G5B5_UNORM_PACK16, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, 0),
    (vk::Format::R8_UNORM, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::R8_SNORM, SAIM | BLSR | TRSR | TRDS | SIFL, VTXB | UTXB),
    (vk::Format::R8_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R8_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R8G8_UNORM, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::R8G8_SNORM, SAIM | BLSR | TRSR | TRDS | SIFL, VTXB | UTXB),
    (vk::Format::R8G8_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R8G8_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R8G8B8A8_UNORM, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | STIM | CABL, VTXB | UTXB | STXB),
    (vk::Format::R8G8B8A8_SNORM, SAIM | BLSR | TRSR | TRDS | SIFL | STIM, VTXB | UTXB | STXB),
    (vk::Format::R8G8B8A8_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R8G8B8A8_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R8G8B8A8_SRGB, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, 0),
    (vk::Format::B8G8R8A8_UNORM, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::B8G8R8A8_SRGB, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, 0),
    (vk::Format::A8B8G8R8_UNORM_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB | STXB),
    (vk::Format::A8B8G8R8_SNORM_PACK32, SAIM | BLSR | TRSR | TRDS | SIFL, VTXB | UTXB | STXB),
    (vk::Format::A8B8G8R8_UINT_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB | STXB),
    (vk::Format::A8B8G8R8_SINT_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB | STXB),
    (vk::Format::A8B8G8R8_SRGB_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, 0),
    (vk::Format::A2B10G10R10_UNORM_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::A2B10G10R10_UINT_PACK32, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, UTXB),
    (vk::Format::R16_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R16_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R16_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::R16G16_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R16G16_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS, VTXB | UTXB),
    (vk::Format::R16G16_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | CABL, VTXB | UTXB),
    (vk::Format::R16G16B16A16_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R16G16B16A16_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R16G16B16A16_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | SIFL | STIM | CABL, VTXB | UTXB | STXB),
    (vk::Format::R32_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM | STIA, VTXB | UTXB | STXB | STXA),
    (vk::Format::R32_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM | STIA, VTXB | UTXB | STXB | STXA),
    (vk::Format::R32_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32B32A32_UINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32B32A32_SINT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::R32G32B32A32_SFLOAT, SAIM | BLSR | TRSR | TRDS | COAT | BLDS | STIM, VTXB | UTXB | STXB),
    (vk::Format::B10G11R11_UFLOAT_PACK32, SAIM | BLSR | TRSR | TRDS | SIFL, UTXB),
    (vk::Format::E5B9G9R9_UFLOAT_PACK32, SAIM | BLSR | TRSR | TRDS | SIFL, 0),
    (vk::Format::D16_UNORM, SAIM | BLSR | TRSR | TRDS | DSAT, 0),
    (vk::Format::R16_UNORM, 0, VTXB),
    (vk::Format::R16_SNORM, 0, VTXB),
    (vk::Format::R16G16_UNORM, 0, VTXB),
    (vk::Format::R16G16_SNORM, 0, VTXB),
    (vk::Format::R16G16B16A16_UNORM, 0, VTXB),
    (vk::Format::R16G16B16A16_SNORM, 0, VTXB),
    (vk::Format::R32G32B32_UINT, 0, VTXB),
    (vk::Format::R32G32B32_SINT, 0, VTXB),
    (vk::Format::R32G32B32_SFLOAT, 0, VTXB),
];

/// The chained 1.1 properties. The heap size is an example.
fn chained_properties() -> (
    vk::PhysicalDeviceMaintenance3Properties<'static>,
    vk::PhysicalDeviceSubgroupProperties<'static>,
    vk::PhysicalDeviceMultiviewProperties<'static>,
) {
    let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut multiview = vk::PhysicalDeviceMultiviewProperties::default();
    fill_properties2_chain((&mut maintenance3 as *mut vk::PhysicalDeviceMaintenance3Properties<'_>).cast(), 1 << 31);
    fill_properties2_chain((&mut subgroup as *mut vk::PhysicalDeviceSubgroupProperties<'_>).cast(), 0);
    fill_properties2_chain((&mut multiview as *mut vk::PhysicalDeviceMultiviewProperties<'_>).cast(), 0);
    (maintenance3, subgroup, multiview)
}

fn limit_gaps(limits: &vk::PhysicalDeviceLimits) -> Vec<String> {
    LIMITS
        .iter()
        .filter(|(_, read, bound)| {
            let value = read(limits);
            !match bound {
                AtLeast(least) => value >= *least,
                AtMost(most) => value <= *most,
                HasBits(bits) => value as u32 & bits == *bits,
            }
        })
        .map(|(name, _, _)| format!("limit {name}"))
        .collect()
}

fn gaps() -> Vec<String> {
    let mut gaps = limit_gaps(&physical_limits());
    let mut require = |met: bool, name: &str| {
        if !met {
            gaps.push(name.to_owned());
        }
    };
    for (format, image, buffer) in FORMATS {
        let found = format_properties(*format);
        let image = vk::FormatFeatureFlags::from_raw(*image) & !found.optimal_tiling_features;
        let buffer = vk::FormatFeatureFlags::from_raw(*buffer) & !found.buffer_features;
        require(image.is_empty(), &format!("format {format:?} image {image:?}"));
        require(buffer.is_empty(), &format!("format {format:?} buffer {buffer:?}"));
    }
    let depth = |formats: [vk::Format; 2]| {
        formats.iter().any(|format| {
            format_properties(*format).optimal_tiling_features.as_raw() & DSAT != 0
        })
    };
    require(depth([vk::Format::X8_D24_UNORM_PACK32, vk::Format::D32_SFLOAT]), "format 24 or 32 bit depth");
    require(depth([vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT]), "format combined depth and stencil");

    let features = supported_core_features();
    require(features.robust_buffer_access != 0, "feature robustBufferAccess");
    require(
        features.texture_compression_bc | features.texture_compression_etc2 | features.texture_compression_astc_ldr != 0,
        "feature one texture compression family",
    );
    let mut multiview_feature = vk::PhysicalDeviceMultiviewFeatures::default();
    // SAFETY: the pointer is to one live structure with an empty chain.
    unsafe {
        clear_unsupported_features((&mut multiview_feature as *mut vk::PhysicalDeviceMultiviewFeatures<'_>).cast())
    };
    require(multiview_feature.multiview != 0, "feature multiview");
    let limits = physical_limits();
    let per_stage = limits.max_per_stage_descriptor_uniform_buffers
        + limits.max_per_stage_descriptor_storage_buffers
        + limits.max_per_stage_descriptor_sampled_images
        + limits.max_per_stage_descriptor_storage_images
        + limits.max_per_stage_descriptor_input_attachments
        + limits.max_color_attachments;
    require(limits.max_per_stage_resources >= per_stage.min(128), "limit maxPerStageResources");

    let (maintenance3, subgroup, multiview) = chained_properties();
    require(maintenance3.max_per_set_descriptors >= 1024, "limit maxPerSetDescriptors");
    require(maintenance3.max_memory_allocation_size >= 1 << 30, "limit maxMemoryAllocationSize");
    require(subgroup.supported_stages.contains(vk::ShaderStageFlags::COMPUTE), "subgroup compute stage");
    require(subgroup.supported_operations.contains(vk::SubgroupFeatureFlags::BASIC), "subgroup basic operations");
    require(multiview.max_multiview_view_count >= 6, "limit maxMultiviewViewCount");
    require(multiview.max_multiview_instance_index >= (1 << 27) - 1, "limit maxMultiviewInstanceIndex");
    gaps
}

fn snapshot() -> String {
    let mut out = String::from("Capabilities that a5vk reports with the default switches.\n");
    let mut extensions = |title: &str, list: &[Extension]| {
        writeln!(out, "\n{title}:").unwrap();
        for extension in list {
            writeln!(out, "    {} {}", extension.name, extension.spec_version).unwrap();
        }
    };
    extensions("Instance extensions", INSTANCE_EXTENSIONS);
    extensions("Device extensions", DEVICE_EXTENSIONS);
    writeln!(out, "\n{:#?}", supported_core_features()).unwrap();
    writeln!(out, "\n{:#?}", physical_limits()).unwrap();
    let (maintenance3, subgroup, multiview) = chained_properties();
    writeln!(out, "\nmax_per_set_descriptors: {}", maintenance3.max_per_set_descriptors).unwrap();
    writeln!(
        out,
        "subgroup: size {}, stages {:?}, operations {:?}",
        subgroup.subgroup_size, subgroup.supported_stages, subgroup.supported_operations
    )
    .unwrap();
    writeln!(out, "max_multiview_view_count: {}", multiview.max_multiview_view_count).unwrap();
    let mut timeline_feature = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreProperties::default();
    // SAFETY: each pointer is to one live structure with an empty chain.
    unsafe {
        clear_unsupported_features((&mut timeline_feature as *mut vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>).cast())
    };
    fill_properties2_chain((&mut timeline as *mut vk::PhysicalDeviceTimelineSemaphoreProperties<'_>).cast(), 0);
    writeln!(out, "timeline_semaphore: {}", timeline_feature.timeline_semaphore).unwrap();
    writeln!(out, "max_timeline_semaphore_value_difference: {}", timeline.max_timeline_semaphore_value_difference).unwrap();
    writeln!(out, "\nFormats (linear, optimal, buffer):").unwrap();
    // The core 1.0 formats have the numbers 1 to 184.
    for format in (1..=184).map(vk::Format::from_raw) {
        let found = format_properties(format);
        let features = [found.linear_tiling_features, found.optimal_tiling_features, found.buffer_features];
        if features.iter().any(|features| !features.is_empty()) {
            writeln!(out, "    {format:?}").unwrap();
            for features in features {
                if features.is_empty() {
                    writeln!(out, "        none").unwrap();
                } else {
                    writeln!(out, "        {features:?}").unwrap();
                }
            }
        }
    }
    out
}

#[test]
fn requirement_gaps_are_the_known_ones() {
    let mut found = gaps();
    found.sort();
    let mut known: Vec<String> = KNOWN_GAPS.iter().map(|(name, _)| (*name).to_owned()).collect();
    known.sort();
    let new: Vec<_> = found.iter().filter(|gap| !known.contains(gap)).collect();
    let closed: Vec<_> = known.iter().filter(|gap| !found.contains(gap)).collect();
    assert!(new.is_empty() && closed.is_empty(), "new gaps: {new:#?}\nclosed gaps, remove them: {closed:#?}");
}

#[test]
fn limit_audit_finds_a_value_below_the_minimum() {
    let before = limit_gaps(&physical_limits());
    let mut limits = physical_limits();
    limits.max_push_constants_size = 127;
    limits.non_coherent_atom_size = 257;
    limits.storage_image_sample_counts = vk::SampleCountFlags::TYPE_4;
    let after = limit_gaps(&limits);
    let new: Vec<_> = after.iter().filter(|gap| !before.contains(gap)).collect();
    assert_eq!(
        new,
        ["limit max_push_constants_size", "limit non_coherent_atom_size", "limit storage_image_sample_counts"]
    );
}

#[test]
fn image_queries_agree_with_the_limits() {
    let limits = physical_limits();
    let query = |ty, usage, flags| {
        image_format_properties_for(vk::Format::R8G8B8A8_UNORM, ty, vk::ImageTiling::OPTIMAL, usage, flags)
    };
    let sampled = vk::ImageUsageFlags::SAMPLED;
    let none = vk::ImageCreateFlags::empty();
    for (ty, dimension, layers) in [
        (vk::ImageType::TYPE_1D, limits.max_image_dimension1_d, limits.max_image_array_layers),
        (vk::ImageType::TYPE_2D, limits.max_image_dimension2_d, limits.max_image_array_layers),
        (vk::ImageType::TYPE_3D, limits.max_image_dimension3_d, 1),
    ] {
        let found = query(ty, sampled, none).unwrap();
        assert_eq!((found.max_extent.width, found.max_array_layers), (dimension, layers));
        assert_eq!(found.max_mip_levels, dimension.ilog2() + 1);
    }
    let not_supported = vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    let two = vk::ImageType::TYPE_2D;
    assert_eq!(query(two, vk::ImageUsageFlags::empty(), none).err(), Some(not_supported));
    assert_eq!(query(two, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, none).err(), Some(not_supported));
    assert_eq!(query(two, sampled, vk::ImageCreateFlags::SPARSE_BINDING).err(), Some(not_supported));
    assert_eq!(query(vk::ImageType::TYPE_3D, sampled, vk::ImageCreateFlags::CUBE_COMPATIBLE).err(), Some(not_supported));
}

#[test]
fn capabilities_match_the_snapshot() {
    let found = snapshot();
    let saved = include_str!("../../../docs/evidence/a5vk-capabilities.txt");
    if found != saved {
        let changed: Vec<String> = found.lines().filter(|line| !saved.lines().any(|old| old == *line)).map(|line| format!("+{line}"))
            .chain(saved.lines().filter(|line| !found.lines().any(|new| new == *line)).map(|line| format!("-{line}")))
            .collect();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/a5vk-capabilities.txt");
        // The directory does not exist if Cargo builds in another place.
        std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/target")).unwrap();
        std::fs::write(path, &found).unwrap();
        panic!(
            "the reported capabilities changed:\n{}\nIf this is correct, copy {path} to docs/evidence/",
            changed.join("\n")
        );
    }
}
