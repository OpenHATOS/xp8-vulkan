//! Stateless core Vulkan hooks for capabilities the driver does not expose,
//! and queries with a fixed answer in the current single-device sysmem path.
//!
//! The required core entry point may exist even when its associated optional
//! capability is false. These hooks do not enable or emulate that capability.

use ash::vk;
use std::ffi::CStr;

unsafe extern "system" fn memory_commitment(
    _device: vk::Device,
    _memory: vk::DeviceMemory,
    bytes: *mut vk::DeviceSize,
) {
    // No lazily allocated memory type is exposed.
    if let Some(bytes) = bytes.as_mut() {
        *bytes = 0;
    }
}

unsafe extern "system" fn sparse_requirements(
    _device: vk::Device,
    _image: vk::Image,
    count: *mut u32,
    _requirements: *mut vk::SparseImageMemoryRequirements,
) {
    if let Some(count) = count.as_mut() {
        *count = 0;
    }
}

unsafe extern "system" fn sparse_requirements2(
    _device: vk::Device,
    _info: *const vk::ImageSparseMemoryRequirementsInfo2<'_>,
    count: *mut u32,
    _requirements: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    if let Some(count) = count.as_mut() {
        *count = 0;
    }
}

unsafe extern "system" fn queue_bind_sparse(
    _queue: vk::Queue,
    _count: u32,
    _info: *const vk::BindSparseInfo<'_>,
    _fence: vk::Fence,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

unsafe extern "system" fn render_area_granularity(
    _device: vk::Device,
    _pass: vk::RenderPass,
    granularity: *mut vk::Extent2D,
) {
    // Sysmem render passes allow pixel-aligned render areas.
    if let Some(granularity) = granularity.as_mut() {
        *granularity = vk::Extent2D {
            width: 1,
            height: 1,
        };
    }
}

unsafe extern "system" fn device_group_peer_memory(
    _device: vk::Device,
    _heap: u32,
    _local: u32,
    _remote: u32,
    features: *mut vk::PeerMemoryFeatureFlags,
) {
    // Only singleton physical device groups are supported.
    if let Some(features) = features.as_mut() {
        *features = vk::PeerMemoryFeatureFlags::empty();
    }
}

unsafe extern "system" fn set_device_mask(_command_buffer: vk::CommandBuffer, _mask: u32) {
    // The only valid nonzero mask for a singleton device group is 1.
}

unsafe extern "system" fn trim_command_pool(
    _device: vk::Device,
    _pool: vk::CommandPool,
    _flags: vk::CommandPoolTrimFlags,
) {
    // Command buffers use owned allocations; the pool retains no free buffers.
}

unsafe extern "system" fn external_buffer_properties(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalBufferInfo<'_>,
    properties: *mut vk::ExternalBufferProperties<'_>,
) {
    if let Some(properties) = properties.as_mut() {
        properties.external_memory_properties = vk::ExternalMemoryProperties::default();
    }
}

unsafe extern "system" fn external_fence_properties(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalFenceInfo<'_>,
    properties: *mut vk::ExternalFenceProperties<'_>,
) {
    if let Some(properties) = properties.as_mut() {
        properties.export_from_imported_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
        properties.compatible_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
        properties.external_fence_features = vk::ExternalFenceFeatureFlags::empty();
    }
}

unsafe extern "system" fn external_semaphore_properties(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    properties: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    if let Some(properties) = properties.as_mut() {
        properties.export_from_imported_handle_types =
            vk::ExternalSemaphoreHandleTypeFlags::empty();
        properties.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
        properties.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();
    }
}

unsafe extern "system" fn create_ycbcr_conversion(
    _device: vk::Device,
    _info: *const vk::SamplerYcbcrConversionCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    conversion: *mut vk::SamplerYcbcrConversion,
) -> vk::Result {
    if let Some(conversion) = conversion.as_mut() {
        *conversion = vk::SamplerYcbcrConversion::null();
    }
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

unsafe extern "system" fn destroy_ycbcr_conversion(
    _device: vk::Device,
    _conversion: vk::SamplerYcbcrConversion,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
}

/// Lookup for stateless core hooks. The explicit typed assignment checks each
/// function signature against ash before erasing the function-pointer type.
pub fn lookup_proc(name: &CStr) -> vk::PFN_vkVoidFunction {
    macro_rules! entry {
        ($ty:ident, $f:ident) => {{
            let function: vk::$ty = $f;
            Some(unsafe { std::mem::transmute::<vk::$ty, unsafe extern "system" fn()>(function) })
        }};
    }
    match name.to_bytes() {
        b"vkGetDeviceMemoryCommitment" => {
            entry!(PFN_vkGetDeviceMemoryCommitment, memory_commitment)
        }
        b"vkGetImageSparseMemoryRequirements" => {
            entry!(PFN_vkGetImageSparseMemoryRequirements, sparse_requirements)
        }
        b"vkGetImageSparseMemoryRequirements2" => entry!(
            PFN_vkGetImageSparseMemoryRequirements2,
            sparse_requirements2
        ),
        b"vkQueueBindSparse" => entry!(PFN_vkQueueBindSparse, queue_bind_sparse),
        b"vkGetRenderAreaGranularity" => {
            entry!(PFN_vkGetRenderAreaGranularity, render_area_granularity)
        }
        b"vkGetDeviceGroupPeerMemoryFeatures" => entry!(
            PFN_vkGetDeviceGroupPeerMemoryFeatures,
            device_group_peer_memory
        ),
        b"vkCmdSetDeviceMask" => entry!(PFN_vkCmdSetDeviceMask, set_device_mask),
        b"vkTrimCommandPool" => entry!(PFN_vkTrimCommandPool, trim_command_pool),
        b"vkGetPhysicalDeviceExternalBufferProperties" => entry!(
            PFN_vkGetPhysicalDeviceExternalBufferProperties,
            external_buffer_properties
        ),
        b"vkGetPhysicalDeviceExternalFenceProperties" => entry!(
            PFN_vkGetPhysicalDeviceExternalFenceProperties,
            external_fence_properties
        ),
        b"vkGetPhysicalDeviceExternalSemaphoreProperties" => entry!(
            PFN_vkGetPhysicalDeviceExternalSemaphoreProperties,
            external_semaphore_properties
        ),
        b"vkCreateSamplerYcbcrConversion" => {
            entry!(PFN_vkCreateSamplerYcbcrConversion, create_ycbcr_conversion)
        }
        b"vkDestroySamplerYcbcrConversion" => entry!(
            PFN_vkDestroySamplerYcbcrConversion,
            destroy_ycbcr_conversion
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_sparse_requirements_are_zero() {
        let mut count = 42;
        unsafe {
            sparse_requirements(
                vk::Device::null(),
                vk::Image::null(),
                &mut count,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(count, 0);
        count = 42;
        unsafe {
            sparse_requirements2(
                vk::Device::null(),
                std::ptr::null(),
                &mut count,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(count, 0);
    }

    #[test]
    fn external_query_does_not_report_handles_or_change_chain() {
        let mut properties = vk::ExternalFenceProperties::default()
            .external_fence_features(vk::ExternalFenceFeatureFlags::IMPORTABLE)
            .compatible_handle_types(vk::ExternalFenceHandleTypeFlags::OPAQUE_FD);
        let mut sentinel = vk::BaseOutStructure::default();
        properties.p_next = (&mut sentinel as *mut vk::BaseOutStructure<'_>).cast();
        let next = properties.p_next;
        unsafe {
            external_fence_properties(
                vk::PhysicalDevice::null(),
                std::ptr::null(),
                &mut properties,
            )
        };
        assert!(properties.external_fence_features.is_empty());
        assert!(properties.compatible_handle_types.is_empty());
        assert_eq!(properties.p_next, next);
    }

    #[test]
    fn dispatch_exposes_core_hooks() {
        let proc = lookup_proc(c"vkGetRenderAreaGranularity").unwrap();
        let query: vk::PFN_vkGetRenderAreaGranularity = unsafe { std::mem::transmute(proc) };
        let mut granularity = vk::Extent2D::default();
        unsafe { query(vk::Device::null(), vk::RenderPass::null(), &mut granularity) };
        assert_eq!((granularity.width, granularity.height), (1, 1));
        assert!(lookup_proc(c"vkNonexistent").is_none());
    }
}
