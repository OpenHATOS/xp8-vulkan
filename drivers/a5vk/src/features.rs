//! Conservative Vulkan feature queries and enable checks for a5vk.
//!
//! The table below marks the few extension features that are true. Known
//! feature blocks must be initialized even when the caller's output storage
//! contains nonzero old values. Unknown pNext structures are ignored; the ICD
//! separately checks the enabled extension list and API version.

use ash::vk::{self, TaggedStructure};
use std::ffi::c_void;

/// Pack Vulkan 1.0 feature flags for an exact subset comparison. The field
/// list follows ash's VkPhysicalDeviceFeatures definition; no layout casts.
pub fn core_feature_bits(features: &vk::PhysicalDeviceFeatures) -> u64 {
    let fields = [
        features.robust_buffer_access,
        features.full_draw_index_uint32,
        features.image_cube_array,
        features.independent_blend,
        features.geometry_shader,
        features.tessellation_shader,
        features.sample_rate_shading,
        features.dual_src_blend,
        features.logic_op,
        features.multi_draw_indirect,
        features.draw_indirect_first_instance,
        features.depth_clamp,
        features.depth_bias_clamp,
        features.fill_mode_non_solid,
        features.depth_bounds,
        features.wide_lines,
        features.large_points,
        features.alpha_to_one,
        features.multi_viewport,
        features.sampler_anisotropy,
        features.texture_compression_etc2,
        features.texture_compression_astc_ldr,
        features.texture_compression_bc,
        features.occlusion_query_precise,
        features.pipeline_statistics_query,
        features.vertex_pipeline_stores_and_atomics,
        features.fragment_stores_and_atomics,
        features.shader_tessellation_and_geometry_point_size,
        features.shader_image_gather_extended,
        features.shader_storage_image_extended_formats,
        features.shader_storage_image_multisample,
        features.shader_storage_image_read_without_format,
        features.shader_storage_image_write_without_format,
        features.shader_uniform_buffer_array_dynamic_indexing,
        features.shader_sampled_image_array_dynamic_indexing,
        features.shader_storage_buffer_array_dynamic_indexing,
        features.shader_storage_image_array_dynamic_indexing,
        features.shader_clip_distance,
        features.shader_cull_distance,
        features.shader_float64,
        features.shader_int64,
        features.shader_int16,
        features.shader_resource_residency,
        features.shader_resource_min_lod,
        features.sparse_binding,
        features.sparse_residency_buffer,
        features.sparse_residency_image2_d,
        features.sparse_residency_image3_d,
        features.sparse_residency2_samples,
        features.sparse_residency4_samples,
        features.sparse_residency8_samples,
        features.sparse_residency16_samples,
        features.sparse_residency_aliased,
        features.variable_multisample_rate,
        features.inherited_queries,
    ];
    fields.iter().enumerate().fold(0, |bits, (index, flag)| {
        bits | (u64::from(*flag != vk::FALSE) << index)
    })
}

pub fn core_features_supported(
    requested: &vk::PhysicalDeviceFeatures,
    supported: &vk::PhysicalDeviceFeatures,
) -> bool {
    core_feature_bits(requested) & !core_feature_bits(supported) == 0
}

/// Whether a device asks for robust buffer access.
///
/// # Safety
/// As for `enabled_features_supported`.
pub unsafe fn robust_buffer_access_enabled(info: &vk::DeviceCreateInfo<'_>) -> bool {
    if let Some(features) = info.p_enabled_features.as_ref() {
        return features.robust_buffer_access != vk::FALSE;
    }
    let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = next.as_ref() {
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 {
            return (*next.cast::<vk::PhysicalDeviceFeatures2<'_>>()).features.robust_buffer_access != vk::FALSE;
        }
        next = base.p_next;
    }
    false
}

/// Whether a device asks for timeline semaphores.
///
/// # Safety
/// As for `enabled_features_supported`.
pub unsafe fn timeline_semaphore_enabled(info: &vk::DeviceCreateInfo<'_>) -> bool {
    let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = next.as_ref() {
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES {
            return (*next.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>()).timeline_semaphore != vk::FALSE;
        }
        next = base.p_next;
    }
    false
}

// The names after `+` are supported and report true.
// This table is shared by query and enable validation. All listed feature
// fields report false until their implementation is qualified. Set only the
// feature fields, leaving s_type, p_next and unrelated chain nodes untouched.
macro_rules! feature_nodes {
    ($( $ty:ident $(+ $on:ident)* { $($field:ident),* $(,)? } ),+ $(,)?) => {
        /// Initialize known unsupported output blocks in a Features2 chain.
        ///
        /// # Safety
        /// `next` must be null or a valid, writable Vulkan pNext chain with
        /// each tagged structure matching its s_type and live for this call.
        pub unsafe fn clear_unsupported_features(mut next: *mut c_void) {
            while !next.is_null() {
                let base = next.cast::<vk::BaseOutStructure<'_>>();
                let following = (*base).p_next.cast::<c_void>();
                match (*base).s_type {
                    <vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        let node = &mut *next.cast::<vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_>>();
                        node.pipeline_creation_cache_control = vk::TRUE;
                    }
                    <vk::PhysicalDeviceHostQueryResetFeatures<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        let node = &mut *next.cast::<vk::PhysicalDeviceHostQueryResetFeatures<'_>>();
                        node.host_query_reset = vk::TRUE;
                    }
                    $(<vk::$ty<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        let node = &mut *next.cast::<vk::$ty<'_>>();
                        $(node.$field = vk::FALSE;)*
                        $(node.$on = vk::TRUE;)*
                    },)+
                    _ => {}
                }
                next = following;
            }
        }

        /// Check core/known extension feature requests at device creation.
        ///
        /// # Safety
        /// `info` and its optional feature pointer and pNext chain must be
        /// valid Vulkan input structures live for the duration of the call.
        /// Check enabled extension names separately before accepting a device.
        pub unsafe fn enabled_features_supported(
            info: &vk::DeviceCreateInfo<'_>,
            supported: &vk::PhysicalDeviceFeatures,
        ) -> bool {
            let legacy = !info.p_enabled_features.is_null();
            if legacy && !core_features_supported(&*info.p_enabled_features, supported) {
                return false;
            }
            let mut next = info.p_next;
            while !next.is_null() {
                let base = &*next.cast::<vk::BaseInStructure<'_>>();
                let valid = match base.s_type {
                    vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => {
                        let node = &*next.cast::<vk::PhysicalDeviceFeatures2<'_>>();
                        !legacy && core_features_supported(&node.features, supported)
                    }
                    <vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        true
                    }
                    <vk::PhysicalDeviceHostQueryResetFeatures<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        true
                    }
                    $(<vk::$ty<'_> as TaggedStructure>::STRUCTURE_TYPE => {
                        let node = &*next.cast::<vk::$ty<'_>>();
                        let _ = node;
                        true $(&& node.$field == vk::FALSE)*
                    },)+
                    _ => true,
                };
                if !valid {
                    return false;
                }
                next = base.p_next.cast::<c_void>();
            }
            true
        }
    };
}

feature_nodes! {
    PhysicalDeviceVulkan11Features + multiview {
        storage_buffer16_bit_access,
        uniform_and_storage_buffer16_bit_access,
        storage_push_constant16,
        storage_input_output16,
        multiview_geometry_shader,
        multiview_tessellation_shader,
        variable_pointers_storage_buffer,
        variable_pointers,
        protected_memory,
        sampler_ycbcr_conversion,
        shader_draw_parameters,
    },
    PhysicalDeviceVulkan12Features {
        sampler_mirror_clamp_to_edge,
        draw_indirect_count,
        storage_buffer8_bit_access,
        uniform_and_storage_buffer8_bit_access,
        storage_push_constant8,
        shader_buffer_int64_atomics,
        shader_shared_int64_atomics,
        shader_float16,
        shader_int8,
        descriptor_indexing,
        shader_input_attachment_array_dynamic_indexing,
        shader_uniform_texel_buffer_array_dynamic_indexing,
        shader_storage_texel_buffer_array_dynamic_indexing,
        shader_uniform_buffer_array_non_uniform_indexing,
        shader_sampled_image_array_non_uniform_indexing,
        shader_storage_buffer_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing,
        shader_input_attachment_array_non_uniform_indexing,
        shader_uniform_texel_buffer_array_non_uniform_indexing,
        shader_storage_texel_buffer_array_non_uniform_indexing,
        descriptor_binding_uniform_buffer_update_after_bind,
        descriptor_binding_sampled_image_update_after_bind,
        descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_storage_buffer_update_after_bind,
        descriptor_binding_uniform_texel_buffer_update_after_bind,
        descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending,
        descriptor_binding_partially_bound,
        descriptor_binding_variable_descriptor_count,
        runtime_descriptor_array,
        sampler_filter_minmax,
        scalar_block_layout,
        imageless_framebuffer,
        uniform_buffer_standard_layout,
        shader_subgroup_extended_types,
        separate_depth_stencil_layouts,
        host_query_reset,
        timeline_semaphore,
        buffer_device_address,
        buffer_device_address_capture_replay,
        buffer_device_address_multi_device,
        vulkan_memory_model,
        vulkan_memory_model_device_scope,
        vulkan_memory_model_availability_visibility_chains,
        shader_output_viewport_index,
        shader_output_layer,
        subgroup_broadcast_dynamic_id,
    },
    PhysicalDeviceVulkan13Features {
        robust_image_access,
        inline_uniform_block,
        descriptor_binding_inline_uniform_block_update_after_bind,
        pipeline_creation_cache_control,
        private_data,
        shader_demote_to_helper_invocation,
        shader_terminate_invocation,
        subgroup_size_control,
        compute_full_subgroups,
        synchronization2,
        texture_compression_astc_hdr,
        shader_zero_initialize_workgroup_memory,
        dynamic_rendering,
        shader_integer_dot_product,
        maintenance4,
    },
    PhysicalDevice16BitStorageFeatures {
        storage_buffer16_bit_access,
        uniform_and_storage_buffer16_bit_access,
        storage_push_constant16,
        storage_input_output16,
    },
    PhysicalDeviceMultiviewFeatures + multiview {
        multiview_geometry_shader,
        multiview_tessellation_shader,
    },
    PhysicalDeviceVariablePointersFeatures {
        variable_pointers_storage_buffer,
        variable_pointers,
    },
    PhysicalDeviceProtectedMemoryFeatures { protected_memory },
    PhysicalDeviceSamplerYcbcrConversionFeatures { sampler_ycbcr_conversion },
    PhysicalDeviceShaderDrawParametersFeatures { shader_draw_parameters },
    PhysicalDevice8BitStorageFeatures {
        storage_buffer8_bit_access,
        uniform_and_storage_buffer8_bit_access,
        storage_push_constant8,
    },
    PhysicalDeviceTimelineSemaphoreFeatures + timeline_semaphore {},
    PhysicalDeviceDescriptorIndexingFeatures {
        shader_input_attachment_array_dynamic_indexing,
        shader_uniform_texel_buffer_array_dynamic_indexing,
        shader_storage_texel_buffer_array_dynamic_indexing,
        shader_uniform_buffer_array_non_uniform_indexing,
        shader_sampled_image_array_non_uniform_indexing,
        shader_storage_buffer_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing,
        shader_input_attachment_array_non_uniform_indexing,
        shader_uniform_texel_buffer_array_non_uniform_indexing,
        shader_storage_texel_buffer_array_non_uniform_indexing,
        descriptor_binding_uniform_buffer_update_after_bind,
        descriptor_binding_sampled_image_update_after_bind,
        descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_storage_buffer_update_after_bind,
        descriptor_binding_uniform_texel_buffer_update_after_bind,
        descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending,
        descriptor_binding_partially_bound,
        descriptor_binding_variable_descriptor_count,
        runtime_descriptor_array,
    },
    PhysicalDeviceBufferDeviceAddressFeatures {
        buffer_device_address,
        buffer_device_address_capture_replay,
        buffer_device_address_multi_device,
    },
    PhysicalDeviceBufferDeviceAddressFeaturesEXT {
        buffer_device_address,
        buffer_device_address_capture_replay,
        buffer_device_address_multi_device,
    },
    PhysicalDeviceScalarBlockLayoutFeatures { scalar_block_layout },
    PhysicalDeviceShaderFloat16Int8Features {
        shader_float16,
        shader_int8,
    },
    PhysicalDeviceUniformBufferStandardLayoutFeatures { uniform_buffer_standard_layout },
    PhysicalDeviceVulkanMemoryModelFeatures {
        vulkan_memory_model,
        vulkan_memory_model_device_scope,
        vulkan_memory_model_availability_visibility_chains,
    },
    PhysicalDeviceImagelessFramebufferFeatures { imageless_framebuffer },
    PhysicalDeviceShaderSubgroupExtendedTypesFeatures { shader_subgroup_extended_types },
    PhysicalDeviceSeparateDepthStencilLayoutsFeatures { separate_depth_stencil_layouts },
    PhysicalDeviceShaderAtomicInt64Features {
        shader_buffer_int64_atomics,
        shader_shared_int64_atomics,
    },
    PhysicalDeviceDynamicRenderingFeatures { dynamic_rendering },
    PhysicalDeviceSynchronization2Features { synchronization2 },
    PhysicalDeviceMaintenance4Features { maintenance4 },
    PhysicalDevicePrivateDataFeatures { private_data },
    PhysicalDeviceInlineUniformBlockFeatures {
        inline_uniform_block,
        descriptor_binding_inline_uniform_block_update_after_bind,
    },
    PhysicalDeviceShaderDemoteToHelperInvocationFeatures { shader_demote_to_helper_invocation },
    PhysicalDeviceShaderTerminateInvocationFeatures { shader_terminate_invocation },
    PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures { shader_zero_initialize_workgroup_memory },
    PhysicalDeviceImageRobustnessFeatures { robust_image_access },
    PhysicalDeviceSubgroupSizeControlFeatures {
        subgroup_size_control,
        compute_full_subgroups,
    },
    PhysicalDeviceShaderIntegerDotProductFeatures { shader_integer_dot_product },
    PhysicalDeviceRobustness2FeaturesEXT {
        robust_buffer_access2,
        robust_image_access2,
        null_descriptor,
    },
    PhysicalDeviceExtendedDynamicStateFeaturesEXT { extended_dynamic_state },
    PhysicalDeviceExtendedDynamicState2FeaturesEXT {
        extended_dynamic_state2,
        extended_dynamic_state2_logic_op,
        extended_dynamic_state2_patch_control_points,
    },
    PhysicalDeviceExtendedDynamicState3FeaturesEXT {
        extended_dynamic_state3_tessellation_domain_origin,
        extended_dynamic_state3_depth_clamp_enable,
        extended_dynamic_state3_polygon_mode,
        extended_dynamic_state3_rasterization_samples,
        extended_dynamic_state3_sample_mask,
        extended_dynamic_state3_alpha_to_coverage_enable,
        extended_dynamic_state3_alpha_to_one_enable,
        extended_dynamic_state3_logic_op_enable,
        extended_dynamic_state3_color_blend_enable,
        extended_dynamic_state3_color_blend_equation,
        extended_dynamic_state3_color_write_mask,
        extended_dynamic_state3_rasterization_stream,
        extended_dynamic_state3_conservative_rasterization_mode,
        extended_dynamic_state3_extra_primitive_overestimation_size,
        extended_dynamic_state3_depth_clip_enable,
        extended_dynamic_state3_sample_locations_enable,
        extended_dynamic_state3_color_blend_advanced,
        extended_dynamic_state3_provoking_vertex_mode,
        extended_dynamic_state3_line_rasterization_mode,
        extended_dynamic_state3_line_stipple_enable,
        extended_dynamic_state3_depth_clip_negative_one_to_one,
        extended_dynamic_state3_viewport_w_scaling_enable,
        extended_dynamic_state3_viewport_swizzle,
        extended_dynamic_state3_coverage_to_color_enable,
        extended_dynamic_state3_coverage_to_color_location,
        extended_dynamic_state3_coverage_modulation_mode,
        extended_dynamic_state3_coverage_modulation_table_enable,
        extended_dynamic_state3_coverage_modulation_table,
        extended_dynamic_state3_coverage_reduction_mode,
        extended_dynamic_state3_representative_fragment_test_enable,
        extended_dynamic_state3_shading_rate_image_enable,
    },
    PhysicalDeviceColorWriteEnableFeaturesEXT { color_write_enable },
    PhysicalDeviceVertexInputDynamicStateFeaturesEXT { vertex_input_dynamic_state },
    PhysicalDeviceDepthClipEnableFeaturesEXT { depth_clip_enable },
    PhysicalDeviceDepthClipControlFeaturesEXT { depth_clip_control },
    PhysicalDevicePipelineRobustnessFeaturesEXT { pipeline_robustness },
    PhysicalDeviceShaderModuleIdentifierFeaturesEXT { shader_module_identifier },
    PhysicalDeviceShaderObjectFeaturesEXT { shader_object },
    PhysicalDeviceMutableDescriptorTypeFeaturesEXT { mutable_descriptor_type },
    PhysicalDeviceMaintenance5FeaturesKHR { maintenance5 },
    PhysicalDeviceMaintenance6FeaturesKHR { maintenance6 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_features_compare_exact_subset() {
        let supported = vk::PhysicalDeviceFeatures::default().shader_int16(true);
        let default = vk::PhysicalDeviceFeatures::default();
        let requested = default.shader_int16(true);
        assert!(core_features_supported(&requested, &supported));
        assert!(!core_features_supported(
            &requested.robust_buffer_access(true),
            &supported
        ));
        assert!(core_features_supported(&default, &supported));
        assert_ne!(
            core_feature_bits(&requested),
            core_feature_bits(&default.inherited_queries(true))
        );
    }

    #[test]
    fn robust_buffer_access_is_found_in_both_feature_structures() {
        let on = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
        let enabled = |info: &vk::DeviceCreateInfo<'_>| unsafe { robust_buffer_access_enabled(info) };
        assert!(!enabled(&vk::DeviceCreateInfo::default()));
        assert!(enabled(&vk::DeviceCreateInfo::default().enabled_features(&on)));
        let mut features = vk::PhysicalDeviceFeatures2::default().features(on);
        let mut other = vk::PhysicalDeviceVulkan11Features::default();
        assert!(enabled(&vk::DeviceCreateInfo::default().push_next(&mut features).push_next(&mut other)));
        let mut off = vk::PhysicalDeviceFeatures2::default();
        assert!(!enabled(&vk::DeviceCreateInfo::default().push_next(&mut off)));
    }

    #[test]
    fn clears_known_output_features_without_changing_links() {
        let mut unsupported =
            vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
            .multiview(false)
            .shader_draw_parameters(true);
        let unsupported_ptr =
            (&mut unsupported as *mut vk::PhysicalDeviceSynchronization2Features<'_>).cast();
        features11.p_next = unsupported_ptr;
        let features11_ptr =
            (&mut features11 as *mut vk::PhysicalDeviceVulkan11Features<'_>).cast();
        unsafe { clear_unsupported_features(features11_ptr) };
        assert!(features11.s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        assert_eq!(features11.p_next, unsupported_ptr);
        assert_eq!(features11.multiview, vk::TRUE);
        assert_eq!(features11.shader_draw_parameters, vk::FALSE);
        assert_eq!(unsupported.synchronization2, vk::FALSE);
    }

    #[test]
    fn validates_legacy_and_features2_device_requests() {
        let supported = vk::PhysicalDeviceFeatures::default().shader_int16(true);
        let bad = vk::PhysicalDeviceFeatures::default().wide_lines(true);
        let legacy = vk::DeviceCreateInfo::default().enabled_features(&bad);
        assert!(!unsafe { enabled_features_supported(&legacy, &supported) });
        let legacy = vk::DeviceCreateInfo::default().enabled_features(&supported);
        assert!(unsafe { enabled_features_supported(&legacy, &supported) });
        let mut unsupported = vk::PhysicalDeviceSynchronization2Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(supported);
        features2.p_next =
            (&mut unsupported as *mut vk::PhysicalDeviceSynchronization2Features<'_>).cast();
        let info = vk::DeviceCreateInfo::default().push_next(&mut features2);
        assert!(unsafe { enabled_features_supported(&info, &supported) });
        let mixed = info.enabled_features(&supported);
        assert!(!unsafe { enabled_features_supported(&mixed, &supported) });
        unsupported.synchronization2 = vk::TRUE;
        assert_eq!(unsupported.synchronization2, vk::TRUE);
        assert!(!unsafe { enabled_features_supported(&info, &supported) });
    }

    #[test]
    fn unknown_nonfeature_chain_nodes_are_preserved() {
        let mut group = vk::DeviceGroupDeviceCreateInfo::default();
        let group_ptr = (&mut group as *mut vk::DeviceGroupDeviceCreateInfo<'_>).cast();
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default().protected_memory(true);
        let features11_ptr =
            (&mut features11 as *mut vk::PhysicalDeviceVulkan11Features<'_>).cast();
        group.p_next = features11_ptr;
        unsafe { clear_unsupported_features(group_ptr) };
        assert_eq!(group.p_next, features11_ptr);
        assert_eq!(features11.protected_memory, vk::FALSE);
        assert!(group.s_type == vk::StructureType::DEVICE_GROUP_DEVICE_CREATE_INFO);
    }

    #[test]
    fn pipeline_creation_cache_control_feature_is_advertised_and_accepted() {
        let mut cc = vk::PhysicalDevicePipelineCreationCacheControlFeatures::default()
            .pipeline_creation_cache_control(false);
        let cc_ptr =
            (&mut cc as *mut vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_>).cast();
        unsafe { clear_unsupported_features(cc_ptr) };
        assert_eq!(cc.pipeline_creation_cache_control, vk::TRUE);

        let supported = vk::PhysicalDeviceFeatures::default();
        let info = vk::DeviceCreateInfo::default().push_next(&mut cc);
        assert!(unsafe { enabled_features_supported(&info, &supported) });

        let mut unsupported =
            vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let info_bad = vk::DeviceCreateInfo::default()
            .push_next(&mut cc)
            .push_next(&mut unsupported);
        assert!(!unsafe { enabled_features_supported(&info_bad, &supported) });
    }

    #[test]
    fn timeline_semaphore_feature_is_advertised_and_accepted() {
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let ptr = (&mut timeline as *mut vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>).cast();
        unsafe { clear_unsupported_features(ptr) };
        assert_eq!(timeline.timeline_semaphore, vk::TRUE);
        let supported = vk::PhysicalDeviceFeatures::default();
        let info = vk::DeviceCreateInfo::default().push_next(&mut timeline);
        assert!(unsafe { enabled_features_supported(&info, &supported) });
        assert!(unsafe { timeline_semaphore_enabled(&info) });
        assert!(!unsafe { timeline_semaphore_enabled(&vk::DeviceCreateInfo::default()) });
        let mut off = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        assert!(!unsafe { timeline_semaphore_enabled(&vk::DeviceCreateInfo::default().push_next(&mut off)) });
    }

    #[test]
    fn host_query_reset_feature_is_advertised_and_accepted() {
        let mut hqr =
            vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(false);
        let hqr_ptr = (&mut hqr as *mut vk::PhysicalDeviceHostQueryResetFeatures<'_>).cast();
        unsafe { clear_unsupported_features(hqr_ptr) };
        assert_eq!(hqr.host_query_reset, vk::TRUE);

        let supported = vk::PhysicalDeviceFeatures::default();
        let info = vk::DeviceCreateInfo::default().push_next(&mut hqr);
        assert!(unsafe { enabled_features_supported(&info, &supported) });
    }
}
