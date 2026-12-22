//! Vulkan descriptor update template layout and decoding (`VK_VERSION_1_1` /
//! `VK_KHR_push_descriptor`).
//!
//! Validates `VkDescriptorUpdateTemplateCreateInfo` entries (buffer and image
//! descriptors, checked byte offsets, strides, and array counts) and decodes
//! caller-supplied `pData` payloads into owned `DecodedDescriptorWrite` records
//! using unaligned reads so arbitrary valid byte offsets/strides never trigger
//! alignment UB.

use ash::vk;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryKind {
    Buffer,
    Image,
    Texel,
}

impl EntryKind {
    fn from_descriptor_type(ty: vk::DescriptorType) -> Option<Self> {
        match ty {
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => Some(Self::Buffer),
            vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => Some(Self::Image),
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => Some(Self::Texel),
            _ => None,
        }
    }

    fn element_size(self) -> usize {
        match self {
            Self::Buffer => std::mem::size_of::<vk::DescriptorBufferInfo>(),
            Self::Image => std::mem::size_of::<vk::DescriptorImageInfo>(),
            Self::Texel => std::mem::size_of::<vk::BufferView>(),
        }
    }
}

/// One validated `VkDescriptorUpdateTemplateEntry`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TemplateEntry {
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: vk::DescriptorType,
    kind: EntryKind,
    offset: usize,
    stride: usize,
}

/// Owned payload decoded from a template entry for `vkUpdateDescriptorSets` or
/// `vkCmdPushDescriptorSetKHR` integration.
#[derive(Clone)]
pub enum DecodedDescriptorPayload {
    Buffer(Vec<vk::DescriptorBufferInfo>),
    Image(Vec<vk::DescriptorImageInfo>),
    Texel(Vec<vk::BufferView>),
}

/// One decoded descriptor write produced by expanding a template against `pData`.
#[derive(Clone)]
pub struct DecodedDescriptorWrite {
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_type: vk::DescriptorType,
    pub payload: DecodedDescriptorPayload,
}

/// Validated, immutable descriptor update template definition.
#[derive(Clone)]
pub struct DescriptorUpdateTemplate {
    template_type: vk::DescriptorUpdateTemplateType,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_bind_point: vk::PipelineBindPoint,
    pipeline_layout: vk::PipelineLayout,
    set: u32,
    entries: Vec<TemplateEntry>,
    required_bytes: usize,
}

impl DescriptorUpdateTemplate {
    /// Validate a `VkDescriptorUpdateTemplateCreateInfo` and copy its entries.
    ///
    /// # Safety
    /// If `info.descriptor_update_entry_count > 0`, `info.p_descriptor_update_entries`
    /// must point to that many valid `VkDescriptorUpdateTemplateEntry` structs.
    pub unsafe fn from_create_info(
        info: &vk::DescriptorUpdateTemplateCreateInfo<'_>,
    ) -> Result<Self, vk::Result> {
        let count = info.descriptor_update_entry_count as usize;
        if count == 0 || info.p_descriptor_update_entries.is_null() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let raw_entries = std::slice::from_raw_parts(info.p_descriptor_update_entries, count);
        Self::new(
            info.template_type,
            info.descriptor_set_layout,
            info.pipeline_bind_point,
            info.pipeline_layout,
            info.set,
            raw_entries,
        )
    }

    /// Safe constructor for host tests and validated Rust callers.
    pub fn new(
        template_type: vk::DescriptorUpdateTemplateType,
        descriptor_set_layout: vk::DescriptorSetLayout,
        pipeline_bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        set: u32,
        raw_entries: &[vk::DescriptorUpdateTemplateEntry],
    ) -> Result<Self, vk::Result> {
        match template_type {
            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET => {
                if descriptor_set_layout == vk::DescriptorSetLayout::null() {
                    return Err(vk::Result::ERROR_UNKNOWN);
                }
            }
            vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR => {
                if pipeline_layout == vk::PipelineLayout::null() {
                    return Err(vk::Result::ERROR_UNKNOWN);
                }
            }
            _ => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        }
        if raw_entries.is_empty() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }

        let mut entries = Vec::with_capacity(raw_entries.len());
        let mut required_bytes = 0usize;
        for entry in raw_entries {
            if entry.descriptor_count == 0 {
                return Err(vk::Result::ERROR_UNKNOWN);
            }
            let kind = EntryKind::from_descriptor_type(entry.descriptor_type)
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let elem_size = kind.element_size();
            let count = entry.descriptor_count as usize;
            let stride = if count > 1 { entry.stride } else { 0 };
            let span = (count - 1)
                .checked_mul(stride)
                .and_then(|s| s.checked_add(elem_size))
                .ok_or(vk::Result::ERROR_UNKNOWN)?;
            let end = entry
                .offset
                .checked_add(span)
                .ok_or(vk::Result::ERROR_UNKNOWN)?;
            required_bytes = required_bytes.max(end);
            entries.push(TemplateEntry {
                dst_binding: entry.dst_binding,
                dst_array_element: entry.dst_array_element,
                descriptor_count: entry.descriptor_count,
                descriptor_type: entry.descriptor_type,
                kind,
                offset: entry.offset,
                stride,
            });
        }

        Ok(Self {
            template_type,
            descriptor_set_layout,
            pipeline_bind_point,
            pipeline_layout,
            set,
            entries,
            required_bytes,
        })
    }

    pub fn template_type(&self) -> vk::DescriptorUpdateTemplateType {
        self.template_type
    }

    pub fn descriptor_set_layout(&self) -> vk::DescriptorSetLayout {
        self.descriptor_set_layout
    }

    pub fn pipeline_bind_point(&self) -> vk::PipelineBindPoint {
        self.pipeline_bind_point
    }

    pub fn pipeline_layout(&self) -> vk::PipelineLayout {
        self.pipeline_layout
    }

    pub fn set(&self) -> u32 {
        self.set
    }

    /// Minimum readable byte length required in `pData` to expand all entries.
    pub fn required_bytes(&self) -> usize {
        self.required_bytes
    }

    /// Decode all template entries from a safe byte slice (unaligned reads).
    pub fn expand_from_bytes(&self, data: &[u8]) -> Result<Vec<DecodedDescriptorWrite>, vk::Result> {
        if data.len() < self.required_bytes {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        // SAFETY: `data.len() >= self.required_bytes` guarantees every entry's
        // `[offset + i * stride .. offset + i * stride + elem_size]` lies
        // within `data`, and `read_unaligned` has no alignment requirement.
        unsafe { self.expand_raw(data.as_ptr().cast::<c_void>()) }
    }

    /// Decode all template entries from a raw Vulkan `pData` pointer.
    ///
    /// # Safety
    /// `p_data` must be non-null and point to at least `self.required_bytes()`
    /// readable bytes initialized with valid `VkDescriptorBufferInfo` /
    /// `VkDescriptorImageInfo` payloads at the offsets and strides defined by
    /// this template.
    pub unsafe fn expand_raw(
        &self,
        p_data: *const c_void,
    ) -> Result<Vec<DecodedDescriptorWrite>, vk::Result> {
        if p_data.is_null() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let base = p_data.cast::<u8>();
        let mut writes = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let count = entry.descriptor_count as usize;
            let payload = match entry.kind {
                EntryKind::Buffer => {
                    let mut infos = Vec::with_capacity(count);
                    for i in 0..count {
                        let byte_offset = entry.offset + i * entry.stride;
                        let info = ptr::read_unaligned(
                            base.add(byte_offset).cast::<vk::DescriptorBufferInfo>(),
                        );
                        infos.push(info);
                    }
                    DecodedDescriptorPayload::Buffer(infos)
                }
                EntryKind::Image => {
                    let mut infos = Vec::with_capacity(count);
                    for i in 0..count {
                        let byte_offset = entry.offset + i * entry.stride;
                        let info = ptr::read_unaligned(
                            base.add(byte_offset).cast::<vk::DescriptorImageInfo>(),
                        );
                        infos.push(info);
                    }
                    DecodedDescriptorPayload::Image(infos)
                }
                EntryKind::Texel => {
                    let mut views = Vec::with_capacity(count);
                    for i in 0..count {
                        let byte_offset = entry.offset + i * entry.stride;
                        views.push(ptr::read_unaligned(base.add(byte_offset).cast::<vk::BufferView>()));
                    }
                    DecodedDescriptorPayload::Texel(views)
                }
            };
            writes.push(DecodedDescriptorWrite {
                dst_binding: entry.dst_binding,
                dst_array_element: entry.dst_array_element,
                descriptor_type: entry.descriptor_type,
                payload,
            });
        }
        Ok(writes)
    }
}

/// Handle-keyed table of live `VkDescriptorUpdateTemplate` objects for `DeviceState`.
#[derive(Default)]
pub struct DescriptorUpdateTemplates {
    templates: HashMap<u64, DescriptorUpdateTemplate>,
}

impl DescriptorUpdateTemplates {
    pub fn insert(&mut self, id: u64, template: DescriptorUpdateTemplate) -> Result<(), vk::Result> {
        if id == 0 || self.templates.contains_key(&id) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        self.templates.insert(id, template);
        Ok(())
    }

    pub fn get(&self, id: u64) -> Option<&DescriptorUpdateTemplate> {
        self.templates.get(&id)
    }

    pub fn remove(&mut self, id: u64) -> Option<DescriptorUpdateTemplate> {
        self.templates.remove(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn copy_struct_bytes<T: Copy>(dst: &mut [u8], offset: usize, value: T) {
        let size = std::mem::size_of::<T>();
        unsafe {
            ptr::copy_nonoverlapping(
                (&value as *const T).cast::<u8>(),
                dst.as_mut_ptr().add(offset),
                size,
            );
        }
    }

    #[test]
    fn decodes_unaligned_strided_buffer_and_image_arrays() {
        let buf_size = std::mem::size_of::<vk::DescriptorBufferInfo>();
        let img_size = std::mem::size_of::<vk::DescriptorImageInfo>();
        // Deliberately unaligned offsets (3, 101) and non-tight strides.
        let buf_stride = buf_size + 5;
        let img_stride = img_size + 7;
        let entries = [
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 0,
                dst_array_element: 1,
                descriptor_count: 2,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                offset: 3,
                stride: buf_stride,
            },
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 2,
                dst_array_element: 0,
                descriptor_count: 2,
                descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                offset: 101,
                stride: img_stride,
            },
        ];
        let tpl = DescriptorUpdateTemplate::new(
            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET,
            vk::DescriptorSetLayout::from_raw(7),
            vk::PipelineBindPoint::GRAPHICS,
            vk::PipelineLayout::null(),
            0,
            &entries,
        )
        .unwrap();
        assert_eq!(tpl.required_bytes(), 101 + img_stride + img_size);

        let mut payload = vec![0xaa; tpl.required_bytes()];
        let b0 = vk::DescriptorBufferInfo {
            buffer: vk::Buffer::from_raw(11),
            offset: 64,
            range: 256,
        };
        let b1 = vk::DescriptorBufferInfo {
            buffer: vk::Buffer::from_raw(12),
            offset: 128,
            range: vk::WHOLE_SIZE,
        };
        let i0 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::from_raw(21),
            image_view: vk::ImageView::from_raw(31),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let i1 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::from_raw(22),
            image_view: vk::ImageView::from_raw(32),
            image_layout: vk::ImageLayout::GENERAL,
        };
        copy_struct_bytes(&mut payload, 3, b0);
        copy_struct_bytes(&mut payload, 3 + buf_stride, b1);
        copy_struct_bytes(&mut payload, 101, i0);
        copy_struct_bytes(&mut payload, 101 + img_stride, i1);

        let writes = tpl.expand_from_bytes(&payload).unwrap();
        assert_eq!(writes.len(), 2);
        assert_eq!((writes[0].dst_binding, writes[0].dst_array_element), (0, 1));
        assert!(writes[0].descriptor_type == vk::DescriptorType::STORAGE_BUFFER);
        match &writes[0].payload {
            DecodedDescriptorPayload::Buffer(v) => {
                assert_eq!(v.len(), 2);
                assert_eq!((v[0].buffer, v[0].offset, v[0].range), (b0.buffer, 64, 256));
                assert_eq!(
                    (v[1].buffer, v[1].offset, v[1].range),
                    (b1.buffer, 128, vk::WHOLE_SIZE)
                );
            }
            _ => panic!("expected buffer payload"),
        }
        assert_eq!((writes[1].dst_binding, writes[1].dst_array_element), (2, 0));
        match &writes[1].payload {
            DecodedDescriptorPayload::Image(v) => {
                assert_eq!(v.len(), 2);
                assert_eq!(
                    (v[0].sampler, v[0].image_view, v[0].image_layout.as_raw()),
                    (i0.sampler, i0.image_view, i0.image_layout.as_raw())
                );
                assert_eq!(
                    (v[1].sampler, v[1].image_view, v[1].image_layout.as_raw()),
                    (i1.sampler, i1.image_view, i1.image_layout.as_raw())
                );
            }
            _ => panic!("expected image payload"),
        }

        // Short slice must be rejected cleanly.
        assert_eq!(
            tpl.expand_from_bytes(&payload[..tpl.required_bytes() - 1]).err(),
            Some(vk::Result::ERROR_UNKNOWN)
        );
    }

    #[test]
    fn single_descriptor_ignores_stride_and_push_template_checks_layout() {
        let entry = vk::DescriptorUpdateTemplateEntry {
            dst_binding: 4,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            offset: 8,
            // Spec ignores stride when descriptorCount == 1 (even huge values).
            stride: usize::MAX,
        };
        let tpl = DescriptorUpdateTemplate::new(
            vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR,
            vk::DescriptorSetLayout::null(),
            vk::PipelineBindPoint::COMPUTE,
            vk::PipelineLayout::from_raw(99),
            2,
            &[entry],
        )
        .unwrap();
        assert_eq!(tpl.set(), 2);
        assert_eq!(tpl.pipeline_layout(), vk::PipelineLayout::from_raw(99));
        assert_eq!(
            tpl.required_bytes(),
            8 + std::mem::size_of::<vk::DescriptorBufferInfo>()
        );
    }

    #[test]
    fn rejects_invalid_types_overflow_and_bad_handles() {
        let overflow = vk::DescriptorUpdateTemplateEntry {
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 3,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            offset: usize::MAX - 8,
            stride: 64,
        };
        assert_eq!(
            DescriptorUpdateTemplate::new(
                vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET,
                vk::DescriptorSetLayout::from_raw(1),
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineLayout::null(),
                0,
                &[overflow],
            )
            .err(),
            Some(vk::Result::ERROR_UNKNOWN)
        );

        let unsupported = vk::DescriptorUpdateTemplateEntry {
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::INLINE_UNIFORM_BLOCK,
            offset: 0,
            stride: 0,
        };
        assert_eq!(
            DescriptorUpdateTemplate::new(
                vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET,
                vk::DescriptorSetLayout::from_raw(1),
                vk::PipelineBindPoint::GRAPHICS,
                vk::PipelineLayout::null(),
                0,
                &[unsupported],
            )
            .err(),
            Some(vk::Result::ERROR_FEATURE_NOT_PRESENT)
        );

        // Null layout for DESCRIPTOR_SET or PUSH_DESCRIPTORS_KHR.
        let ok_entry = vk::DescriptorUpdateTemplateEntry {
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::SAMPLER,
            offset: 0,
            stride: 0,
        };
        assert!(DescriptorUpdateTemplate::new(
            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET,
            vk::DescriptorSetLayout::null(),
            vk::PipelineBindPoint::GRAPHICS,
            vk::PipelineLayout::null(),
            0,
            &[ok_entry],
        )
        .is_err());
        assert!(DescriptorUpdateTemplate::new(
            vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR,
            vk::DescriptorSetLayout::from_raw(1),
            vk::PipelineBindPoint::GRAPHICS,
            vk::PipelineLayout::null(),
            0,
            &[ok_entry],
        )
        .is_err());

        // Table bookkeeping.
        let tpl = DescriptorUpdateTemplate::new(
            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET,
            vk::DescriptorSetLayout::from_raw(1),
            vk::PipelineBindPoint::GRAPHICS,
            vk::PipelineLayout::null(),
            0,
            &[ok_entry],
        )
        .unwrap();
        let mut table = DescriptorUpdateTemplates::default();
        assert!(table.insert(0, tpl.clone()).is_err());
        table.insert(1, tpl.clone()).unwrap();
        assert!(table.insert(1, tpl).is_err());
        assert!(table.get(1).is_some());
        assert!(table.remove(1).is_some());
        assert!(table.get(1).is_none());
    }
}
