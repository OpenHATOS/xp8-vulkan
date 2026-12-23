//! Render pass creation. `vkCreateRenderPass` and `vkCreateRenderPass2KHR`
//! convert their structures to a [`Description`], and [`build`] does the rest
//! for both.
//!
//! The driver runs the subpasses in order, and each subpass for all of its
//! views before the next one starts. This satisfies every dependency and view
//! offset, so it keeps neither. An image has one memory layout, so it keeps no
//! layouts. Correlated view masks are only a hint.

use super::{attachment_aspects, physical_limits, supported_format, transfer, RenderPass, Subpass, MAX_VIEWS};
use ash::vk;

const UNUSED: u32 = vk::ATTACHMENT_UNUSED;
const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const UNSUPPORTED: vk::Result = vk::Result::ERROR_FEATURE_NOT_PRESENT;

pub(super) struct Description {
    attachments: Vec<Attachment>,
    subpasses: Vec<SubpassDescription>,
    dependencies: Vec<Dependency>,
    correlated_view_masks: Vec<u32>,
}

struct Attachment {
    format: vk::Format,
    samples: vk::SampleCountFlags,
    load_op: vk::AttachmentLoadOp,
    stencil_load_op: vk::AttachmentLoadOp,
}

struct SubpassDescription {
    bind_point: vk::PipelineBindPoint,
    view_mask: u32,
    /// Attachment and aspects.
    inputs: Vec<(u32, vk::ImageAspectFlags)>,
    colors: Vec<u32>,
    /// Empty, or one for each color attachment.
    resolves: Vec<u32>,
    depth: u32,
    preserves: Vec<u32>,
}

struct Dependency {
    src: u32,
    dst: u32,
    flags: vk::DependencyFlags,
    view_offset: i32,
}

/// An array of a create structure. A count without an array is an error.
unsafe fn array<'a, T>(data: *const T, count: u32) -> Result<&'a [T], vk::Result> {
    match count {
        0 => Ok(&[]),
        _ if data.is_null() => Err(INVALID),
        _ => Ok(std::slice::from_raw_parts(data, count as usize)),
    }
}

/// The structures of a `pNext` chain.
pub(super) unsafe fn chain<'a>(first: *const std::ffi::c_void) -> impl Iterator<Item = &'a vk::BaseInStructure<'a>> {
    std::iter::successors(first.cast::<vk::BaseInStructure<'a>>().as_ref(), |base| base.p_next.as_ref())
}

/// Read one structure of a chain as its own type.
unsafe fn cast<'a, T>(base: &vk::BaseInStructure<'a>) -> &'a T {
    &*std::ptr::from_ref(base).cast::<T>()
}

/// Flags and structures of the create info that need other extensions.
unsafe fn check_create_info(flags: vk::RenderPassCreateFlags, next: *const std::ffi::c_void) -> Result<(), vk::Result> {
    let fragment_density = chain(next)
        .any(|base| base.s_type == vk::StructureType::RENDER_PASS_FRAGMENT_DENSITY_MAP_CREATE_INFO_EXT);
    if !flags.is_empty() || fragment_density {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

/// # Safety
/// `info` must be a valid `VkRenderPassCreateInfo`.
pub(super) unsafe fn read(info: &vk::RenderPassCreateInfo<'_>) -> Result<Description, vk::Result> {
    check_create_info(info.flags, info.p_next)?;
    let attachments: Vec<Attachment> = array(info.p_attachments, info.attachment_count)?.iter()
        .map(|a| Attachment {
            format: a.format, samples: a.samples, load_op: a.load_op, stencil_load_op: a.stencil_load_op,
        })
        .collect();
    let mut multiview = None;
    let mut input_aspects = None;
    for base in chain(info.p_next) {
        match base.s_type {
            vk::StructureType::RENDER_PASS_MULTIVIEW_CREATE_INFO => {
                multiview = Some(cast::<vk::RenderPassMultiviewCreateInfo<'_>>(base));
            }
            vk::StructureType::RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO => {
                input_aspects = Some(cast::<vk::RenderPassInputAttachmentAspectCreateInfo<'_>>(base));
            }
            _ => {}
        }
    }
    let (mut view_masks, mut view_offsets, mut correlated_view_masks): (&[u32], &[i32], &[u32]) = (&[], &[], &[]);
    if let Some(multiview) = multiview {
        // Each count is zero, or the count of what it describes.
        if (multiview.subpass_count != 0 && multiview.subpass_count != info.subpass_count)
            || (multiview.dependency_count != 0 && multiview.dependency_count != info.dependency_count)
        {
            return Err(INVALID);
        }
        view_masks = array(multiview.p_view_masks, multiview.subpass_count)?;
        view_offsets = array(multiview.p_view_offsets, multiview.dependency_count)?;
        correlated_view_masks = array(multiview.p_correlation_masks, multiview.correlation_mask_count)?;
    }
    // Without an aspect from the application, an input attachment has all the
    // aspects of its format.
    let all_aspects = |index: u32| {
        attachments.get(index as usize).map_or(vk::ImageAspectFlags::empty(), |a| attachment_aspects(a.format))
    };
    let mut subpasses = Vec::new();
    for (index, subpass) in array(info.p_subpasses, info.subpass_count)?.iter().enumerate() {
        if subpass.flags != vk::SubpassDescriptionFlags::empty() {
            return Err(UNSUPPORTED);
        }
        let color_count = subpass.color_attachment_count;
        let indices = |references: &[vk::AttachmentReference]| references.iter().map(|r| r.attachment).collect();
        let resolves = if subpass.p_resolve_attachments.is_null() {
            Vec::new()
        } else {
            indices(array(subpass.p_resolve_attachments, color_count)?)
        };
        subpasses.push(SubpassDescription {
            bind_point: subpass.pipeline_bind_point,
            view_mask: view_masks.get(index).copied().unwrap_or(0),
            inputs: array(subpass.p_input_attachments, subpass.input_attachment_count)?.iter()
                .map(|r| (r.attachment, all_aspects(r.attachment)))
                .collect(),
            colors: indices(array(subpass.p_color_attachments, color_count)?),
            resolves,
            depth: subpass.p_depth_stencil_attachment.as_ref().map_or(UNUSED, |r| r.attachment),
            preserves: array(subpass.p_preserve_attachments, subpass.preserve_attachment_count)?.to_vec(),
        });
    }
    if let Some(aspects) = input_aspects {
        for aspect in array(aspects.p_aspect_references, aspects.aspect_reference_count)? {
            let input = subpasses.get_mut(aspect.subpass as usize)
                .and_then(|subpass| subpass.inputs.get_mut(aspect.input_attachment_index as usize))
                .ok_or(INVALID)?;
            input.1 = aspect.aspect_mask;
        }
    }
    let dependencies = array(info.p_dependencies, info.dependency_count)?.iter().enumerate()
        .map(|(index, d)| Dependency {
            src: d.src_subpass,
            dst: d.dst_subpass,
            flags: d.dependency_flags,
            view_offset: view_offsets.get(index).copied().unwrap_or(0),
        })
        .collect();
    Ok(Description { attachments, subpasses, dependencies, correlated_view_masks: correlated_view_masks.to_vec() })
}

/// The structures of a `VkSubpassDescription2` chain that change what a
/// subpass does, and that the driver does not have.
unsafe fn check_subpass_chain(next: *const std::ffi::c_void) -> Result<(), vk::Result> {
    let used = |reference: *const vk::AttachmentReference2<'_>| {
        reference.as_ref().is_some_and(|r| r.attachment != UNUSED)
    };
    for base in chain(next) {
        let needs_support = match base.s_type {
            vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE => used(
                cast::<vk::SubpassDescriptionDepthStencilResolve<'_>>(base).p_depth_stencil_resolve_attachment),
            vk::StructureType::FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR => used(
                cast::<vk::FragmentShadingRateAttachmentInfoKHR<'_>>(base).p_fragment_shading_rate_attachment),
            vk::StructureType::MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_INFO_EXT => {
                cast::<vk::MultisampledRenderToSingleSampledInfoEXT<'_>>(base)
                    .multisampled_render_to_single_sampled_enable != vk::FALSE
            }
            _ => false,
        };
        if needs_support {
            return Err(UNSUPPORTED);
        }
    }
    Ok(())
}

/// # Safety
/// `info` must be a valid `VkRenderPassCreateInfo2`.
pub(super) unsafe fn read2(info: &vk::RenderPassCreateInfo2<'_>) -> Result<Description, vk::Result> {
    check_create_info(info.flags, info.p_next)?;
    let attachments = array(info.p_attachments, info.attachment_count)?.iter()
        .map(|a| Attachment {
            format: a.format, samples: a.samples, load_op: a.load_op, stencil_load_op: a.stencil_load_op,
        })
        .collect();
    let indices = |references: &[vk::AttachmentReference2<'_>]| references.iter().map(|r| r.attachment).collect();
    let mut subpasses = Vec::new();
    for subpass in array(info.p_subpasses, info.subpass_count)? {
        if subpass.flags != vk::SubpassDescriptionFlags::empty() {
            return Err(UNSUPPORTED);
        }
        check_subpass_chain(subpass.p_next)?;
        let color_count = subpass.color_attachment_count;
        let resolves = if subpass.p_resolve_attachments.is_null() {
            Vec::new()
        } else {
            indices(array(subpass.p_resolve_attachments, color_count)?)
        };
        subpasses.push(SubpassDescription {
            bind_point: subpass.pipeline_bind_point,
            view_mask: subpass.view_mask,
            // The aspect of an unused reference has no meaning.
            inputs: array(subpass.p_input_attachments, subpass.input_attachment_count)?.iter()
                .map(|r| {
                    let used = r.attachment != UNUSED;
                    (r.attachment, if used { r.aspect_mask } else { vk::ImageAspectFlags::empty() })
                })
                .collect(),
            colors: indices(array(subpass.p_color_attachments, color_count)?),
            resolves,
            depth: subpass.p_depth_stencil_attachment.as_ref().map_or(UNUSED, |r| r.attachment),
            preserves: array(subpass.p_preserve_attachments, subpass.preserve_attachment_count)?.to_vec(),
        });
    }
    let dependencies = array(info.p_dependencies, info.dependency_count)?.iter()
        .map(|d| Dependency {
            src: d.src_subpass, dst: d.dst_subpass, flags: d.dependency_flags, view_offset: d.view_offset,
        })
        .collect();
    let correlated_view_masks =
        array(info.p_correlated_view_masks, info.correlated_view_mask_count)?.to_vec();
    Ok(Description { attachments, subpasses, dependencies, correlated_view_masks })
}

impl Description {
    fn attachment(&self, index: u32) -> Result<&Attachment, vk::Result> {
        self.attachments.get(index as usize).ok_or(INVALID)
    }

    fn check_subpass(&self, subpass: &SubpassDescription) -> Result<(), vk::Result> {
        if subpass.bind_point != vk::PipelineBindPoint::GRAPHICS {
            return Err(INVALID);
        }
        if subpass.view_mask >> MAX_VIEWS != 0 {
            return Err(UNSUPPORTED);
        }
        if subpass.colors.len() > physical_limits().max_color_attachments as usize {
            return Err(UNSUPPORTED);
        }
        for &(index, aspect) in &subpass.inputs {
            if index == UNUSED {
                continue;
            }
            let format = self.attachment(index)?.format;
            if aspect.is_empty() || !attachment_aspects(format).contains(aspect) {
                return Err(INVALID);
            }
        }
        for &index in &subpass.preserves {
            self.attachment(index)?;
        }
        // The color and depth attachments of a subpass have one sample count.
        let mut samples = None;
        let colors = subpass.colors.iter().map(|&index| (index, false));
        for (index, depth) in colors.chain([(subpass.depth, true)]) {
            if index == UNUSED {
                continue;
            }
            let attachment = self.attachment(index)?;
            if transfer::is_depth_format(attachment.format) != depth {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            if samples.replace(attachment.samples).is_some_and(|other| other != attachment.samples) {
                return Err(INVALID);
            }
        }
        for (&color, &resolve) in subpass.colors.iter().zip(&subpass.resolves) {
            if resolve == UNUSED {
                continue;
            }
            if color == UNUSED {
                return Err(INVALID);
            }
            let (color, resolve) = (self.attachment(color)?, self.attachment(resolve)?);
            if color.samples == vk::SampleCountFlags::TYPE_1
                || resolve.samples != vk::SampleCountFlags::TYPE_1
                || resolve.format != color.format
            {
                return Err(INVALID);
            }
        }
        Ok(())
    }

    fn check_views(&self) -> Result<(), vk::Result> {
        let multiview = self.subpasses.iter().any(|subpass| subpass.view_mask != 0);
        if multiview && self.subpasses.iter().any(|subpass| subpass.view_mask == 0) {
            return Err(INVALID);
        }
        // Correlated masks have no views in common.
        let mut correlated = 0;
        for &mask in &self.correlated_view_masks {
            if !multiview || correlated & mask != 0 {
                return Err(INVALID);
            }
            correlated |= mask;
        }
        let count = self.subpasses.len();
        for dependency in &self.dependencies {
            let Dependency { src, dst, flags, view_offset } = *dependency;
            let external = (src == vk::SUBPASS_EXTERNAL, dst == vk::SUBPASS_EXTERNAL);
            if external == (true, true)
                || (!external.0 && src as usize >= count)
                || (!external.1 && dst as usize >= count)
                // The subpasses run in order.
                || (external == (false, false) && src > dst)
            {
                return Err(INVALID);
            }
            if view_offset != 0
                && (!flags.contains(vk::DependencyFlags::VIEW_LOCAL) || external != (false, false) || src == dst)
            {
                return Err(INVALID);
            }
        }
        Ok(())
    }
}

/// Make the render pass of a description, after all the checks.
pub(super) fn build(description: &Description) -> Result<RenderPass, vk::Result> {
    let mut attachment_samples = Vec::with_capacity(description.attachments.len());
    for attachment in &description.attachments {
        if !supported_format(attachment.format) {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }
        attachment_samples.push(match attachment.samples {
            vk::SampleCountFlags::TYPE_1 => 1,
            vk::SampleCountFlags::TYPE_2 => 2,
            vk::SampleCountFlags::TYPE_4 => 4,
            _ => return Err(UNSUPPORTED),
        });
    }
    // The views that used each attachment so far, or `None` if no subpass did.
    let mut used = vec![None; description.attachments.len()];
    let mut subpasses = Vec::with_capacity(description.subpasses.len());
    for subpass in &description.subpasses {
        description.check_subpass(subpass)?;
        let references = subpass.inputs.iter().map(|input| input.0)
            .chain(subpass.colors.iter().copied())
            .chain(subpass.resolves.iter().copied())
            .chain([subpass.depth]);
        let mut first_uses = Vec::new();
        for index in references.filter(|&index| index != UNUSED) {
            // A resolve index is checked above; this does not rely on that.
            let entry = used.get_mut(index as usize).ok_or(INVALID)?;
            let views = subpass.view_mask & !entry.unwrap_or(0);
            if entry.is_none() || views != 0 {
                first_uses.push((index, views));
            }
            *entry = Some(entry.unwrap_or(0) | subpass.view_mask);
        }
        first_uses.sort_unstable();
        subpasses.push(Subpass {
            resolves: subpass.colors.iter().zip(&subpass.resolves)
                .map(|(&color, &resolve)| (color, resolve))
                .filter(|&(color, resolve)| color != UNUSED && resolve != UNUSED)
                .collect(),
            depth_attachment: (subpass.depth != UNUSED).then_some(subpass.depth),
            color_attachments: subpass.colors.clone(),
            view_mask: subpass.view_mask,
            first_uses,
        });
    }
    description.check_views()?;
    // An attachment that no subpass uses keeps its contents, whatever its load
    // operation is.
    let load = |op: fn(&Attachment) -> vk::AttachmentLoadOp| {
        description.attachments.iter().zip(&used)
            .map(|(attachment, used)| if used.is_some() { op(attachment) } else { vk::AttachmentLoadOp::LOAD })
            .collect()
    };
    Ok(RenderPass {
        attachments: load(|attachment| attachment.load_op),
        stencil_load_ops: load(|attachment| attachment.stencil_load_op),
        attachment_samples,
        subpasses,
    })
}

#[cfg(test)]
mod tests {
    use super::super::*;

    const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
    const UNUSED: u32 = vk::ATTACHMENT_UNUSED;
    const X1: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_1;
    const X4: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

    /// A render pass, from which the tests fill in both create structures.
    #[derive(Clone)]
    struct Spec {
        attachments: Vec<(vk::Format, vk::SampleCountFlags)>,
        subpasses: Vec<SpecSubpass>,
        /// Source, destination, flags and view offset.
        dependencies: Vec<(u32, u32, vk::DependencyFlags, i32)>,
        correlated: Vec<u32>,
    }

    #[derive(Clone)]
    struct SpecSubpass {
        view_mask: u32,
        inputs: Vec<(u32, vk::ImageAspectFlags)>,
        colors: Vec<u32>,
        /// Empty, or one for each color attachment.
        resolves: Vec<u32>,
        depth: u32,
        preserves: Vec<u32>,
    }

    fn subpass(colors: &[u32]) -> SpecSubpass {
        SpecSubpass {
            view_mask: 0, inputs: vec![], colors: colors.to_vec(), resolves: vec![], depth: UNUSED, preserves: vec![],
        }
    }

    /// Attachments: 0 multisampled color, 1 its resolve, 2 multisampled depth,
    /// 3 color. Two views.
    fn multiview_spec() -> Spec {
        Spec {
            attachments: vec![(COLOR, X4), (COLOR, X1), (DEPTH, X4), (COLOR, X1)],
            subpasses: vec![
                SpecSubpass { view_mask: 0b11, resolves: vec![1, UNUSED], depth: 2, ..subpass(&[0, UNUSED]) },
                SpecSubpass {
                    view_mask: 0b10,
                    inputs: vec![(1, vk::ImageAspectFlags::COLOR), (UNUSED, vk::ImageAspectFlags::empty())],
                    preserves: vec![0],
                    ..subpass(&[3])
                },
            ],
            dependencies: vec![
                (vk::SUBPASS_EXTERNAL, 0, vk::DependencyFlags::empty(), 0),
                (0, 1, vk::DependencyFlags::VIEW_LOCAL, -1),
            ],
            correlated: vec![0b11],
        }
    }

    fn command<T: Copy>(name: &CStr) -> T {
        let function = lookup_proc(name).unwrap_or_else(|| panic!("{name:?} is missing")).pointer();
        // SAFETY: the caller names the type of the command.
        unsafe { std::mem::transmute_copy(&function) }
    }

    fn create_1(device: vk::Device, spec: &Spec) -> Result<vk::RenderPass, vk::Result> {
        let attachments: Vec<_> = spec.attachments.iter().map(|&(format, samples)| {
            vk::AttachmentDescription::default().format(format).samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
        }).collect();
        let reference = |&attachment: &u32| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let references: Vec<_> = spec.subpasses.iter().map(|subpass| (
            subpass.inputs.iter().map(|input| reference(&input.0)).collect::<Vec<_>>(),
            subpass.colors.iter().map(reference).collect::<Vec<_>>(),
            subpass.resolves.iter().map(reference).collect::<Vec<_>>(),
            reference(&subpass.depth),
        )).collect();
        let subpasses: Vec<_> = spec.subpasses.iter().zip(&references).map(|(subpass, references)| {
            let description = vk::SubpassDescription::default()
                .input_attachments(&references.0)
                .color_attachments(&references.1)
                .depth_stencil_attachment(&references.3)
                .preserve_attachments(&subpass.preserves);
            if references.2.is_empty() { description } else { description.resolve_attachments(&references.2) }
        }).collect();
        let dependencies: Vec<_> = spec.dependencies.iter().map(|&(src, dst, flags, _)| {
            vk::SubpassDependency::default().src_subpass(src).dst_subpass(dst).dependency_flags(flags)
        }).collect();
        let masks: Vec<u32> = spec.subpasses.iter().map(|subpass| subpass.view_mask).collect();
        let offsets: Vec<i32> = spec.dependencies.iter().map(|dependency| dependency.3).collect();
        let mut multiview = vk::RenderPassMultiviewCreateInfo::default()
            .view_masks(&masks).view_offsets(&offsets).correlation_masks(&spec.correlated);
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses)
            .dependencies(&dependencies).push_next(&mut multiview);
        let mut pass = vk::RenderPass::null();
        let create = command::<vk::PFN_vkCreateRenderPass>(c"vkCreateRenderPass");
        match unsafe { create(device, &info, ptr::null(), &mut pass) } {
            vk::Result::SUCCESS => Ok(pass),
            error => Err(error),
        }
    }

    /// `change` can add to the description of the first subpass.
    fn create_2_with(
        device: vk::Device,
        spec: &Spec,
        change: impl FnOnce(&mut vk::SubpassDescription2<'_>),
    ) -> Result<vk::RenderPass, vk::Result> {
        let attachments: Vec<_> = spec.attachments.iter().map(|&(format, samples)| {
            vk::AttachmentDescription2::default().format(format).samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
        }).collect();
        let reference = |attachment: u32, aspect| vk::AttachmentReference2::default()
            .attachment(attachment).layout(vk::ImageLayout::GENERAL).aspect_mask(aspect);
        let plain = |&attachment: &u32| reference(attachment, vk::ImageAspectFlags::empty());
        let references: Vec<_> = spec.subpasses.iter().map(|subpass| (
            subpass.inputs.iter().map(|&(index, aspect)| reference(index, aspect)).collect::<Vec<_>>(),
            subpass.colors.iter().map(plain).collect::<Vec<_>>(),
            subpass.resolves.iter().map(plain).collect::<Vec<_>>(),
            plain(&subpass.depth),
        )).collect();
        let mut subpasses: Vec<_> = spec.subpasses.iter().zip(&references).map(|(subpass, references)| {
            let description = vk::SubpassDescription2::default()
                .view_mask(subpass.view_mask)
                .input_attachments(&references.0)
                .color_attachments(&references.1)
                .depth_stencil_attachment(&references.3)
                .preserve_attachments(&subpass.preserves);
            if references.2.is_empty() { description } else { description.resolve_attachments(&references.2) }
        }).collect();
        if let Some(first) = subpasses.first_mut() {
            change(first);
        }
        let dependencies: Vec<_> = spec.dependencies.iter().map(|&(src, dst, flags, offset)| {
            vk::SubpassDependency2::default().src_subpass(src).dst_subpass(dst)
                .dependency_flags(flags).view_offset(offset)
        }).collect();
        let info = vk::RenderPassCreateInfo2::default().attachments(&attachments).subpasses(&subpasses)
            .dependencies(&dependencies).correlated_view_masks(&spec.correlated);
        let mut pass = vk::RenderPass::null();
        let create = command::<vk::PFN_vkCreateRenderPass2>(c"vkCreateRenderPass2KHR");
        match unsafe { create(device, &info, ptr::null(), &mut pass) } {
            vk::Result::SUCCESS => Ok(pass),
            error => Err(error),
        }
    }

    fn create_2(device: vk::Device, spec: &Spec) -> Result<vk::RenderPass, vk::Result> {
        create_2_with(device, spec, |_| ())
    }

    struct TestDevice(vk::Device);

    impl TestDevice {
        fn new() -> Self {
            Self(testing::device_without_gpu())
        }

        fn description(&self, pass: vk::RenderPass) -> String {
            let device = device_from_handle(self.0).unwrap();
            let state = device.state.lock_state();
            format!("{:?}", state.render_passes[&pass.as_raw()])
        }

        /// A framebuffer of 64x32 images with two layers.
        fn framebuffer(&self, pass: vk::RenderPass, spec: &Spec) -> vk::Framebuffer {
            let views: Vec<vk::ImageView> = spec.attachments.iter().map(|&(format, samples)| {
                let (usage, aspect) = if transfer::is_depth_format(format) {
                    (vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, attachment_aspects(format))
                } else {
                    (vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR)
                };
                let info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D).format(format).samples(samples).usage(usage)
                    .extent(vk::Extent3D { width: 64, height: 32, depth: 1 }).mip_levels(1).array_layers(2);
                let mut image = vk::Image::null();
                assert_eq!(unsafe { vkCreateImage(self.0, &info, ptr::null(), &mut image) }, vk::Result::SUCCESS);
                let info = vk::ImageViewCreateInfo::default()
                    .image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 2,
                    });
                let mut view = vk::ImageView::null();
                assert_eq!(unsafe { vkCreateImageView(self.0, &info, ptr::null(), &mut view) }, vk::Result::SUCCESS);
                view
            }).collect();
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass).attachments(&views).width(64).height(32).layers(1);
            let mut framebuffer = vk::Framebuffer::null();
            let result = unsafe { vkCreateFramebuffer(self.0, &info, ptr::null(), &mut framebuffer) };
            assert_eq!(result, vk::Result::SUCCESS);
            framebuffer
        }

        /// A primary command buffer that records.
        fn command_buffer(&self) -> (vk::CommandPool, vk::CommandBuffer) {
            let info = vk::CommandPoolCreateInfo::default();
            let mut pool = vk::CommandPool::null();
            assert_eq!(unsafe { vkCreateCommandPool(self.0, &info, ptr::null(), &mut pool) }, vk::Result::SUCCESS);
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let mut handle = vk::CommandBuffer::null();
            assert_eq!(unsafe { vkAllocateCommandBuffers(self.0, &info, &mut handle) }, vk::Result::SUCCESS);
            let begin = vk::CommandBufferBeginInfo::default();
            assert_eq!(unsafe { vkBeginCommandBuffer(handle, &begin) }, vk::Result::SUCCESS);
            (pool, handle)
        }
    }

    impl Drop for TestDevice {
        fn drop(&mut self) {
            unsafe { vkDestroyDevice(self.0, ptr::null()) };
        }
    }

    /// The attachments that draws use now, and what was recorded so far.
    fn recorded(handle: vk::CommandBuffer) -> String {
        let cb = command_buffer_from_handle(handle).unwrap();
        let ops: Vec<String> = cb.ops.iter().map(|op| match op {
            CommandOp::ClearAttachmentRects { view, aspect, value, rects, .. } => format!(
                "clear {view:?} {aspect:?} {value:?} {:?}",
                rects.iter().map(|r| (r.rect, r.base_array_layer, r.layer_count)).collect::<Vec<_>>()),
            CommandOp::ResolveImage { src, dst, regions, .. } => format!(
                "resolve {src} {dst} {:?}",
                regions.iter().map(|r| (r.src_base_array_layer, r.extent)).collect::<Vec<_>>()),
            _ => "other".to_owned(),
        }).collect();
        format!(
            "extent {:?} colors {:?} depth {:?} samples {} views {:#b} subpasses left {} ops {ops:?}",
            cb.render_extent, cb.render_color_views, cb.render_depth_view, cb.render_samples,
            cb.render_view_mask, cb.pending_subpasses.len(),
        )
    }

    /// Record the whole pass with the old commands or the new ones, and give the
    /// state after each command.
    fn record(
        handle: vk::CommandBuffer,
        begin: &vk::RenderPassBeginInfo<'_>,
        subpasses: usize,
        khr: bool,
    ) -> Vec<String> {
        record_with(handle, begin, subpasses, khr, || recorded(handle))
    }

    /// Record the whole pass, and call `observe` after each command.
    fn record_with<T>(
        handle: vk::CommandBuffer,
        begin: &vk::RenderPassBeginInfo<'_>,
        subpasses: usize,
        khr: bool,
        mut observe: impl FnMut() -> T,
    ) -> Vec<T> {
        let contents = vk::SubpassContents::INLINE;
        let subpass_begin = vk::SubpassBeginInfo::default().contents(contents);
        let subpass_end = vk::SubpassEndInfo::default();
        let mut states = Vec::new();
        unsafe {
            if khr {
                command::<vk::PFN_vkCmdBeginRenderPass2>(c"vkCmdBeginRenderPass2KHR")(handle, begin, &subpass_begin);
            } else {
                command::<vk::PFN_vkCmdBeginRenderPass>(c"vkCmdBeginRenderPass")(handle, begin, contents);
            }
            states.push(observe());
            for _ in 1..subpasses {
                if khr {
                    command::<vk::PFN_vkCmdNextSubpass2>(c"vkCmdNextSubpass2KHR")(handle, &subpass_begin, &subpass_end);
                } else {
                    command::<vk::PFN_vkCmdNextSubpass>(c"vkCmdNextSubpass")(handle, contents);
                }
                states.push(observe());
            }
            if khr {
                command::<vk::PFN_vkCmdEndRenderPass2>(c"vkCmdEndRenderPass2KHR")(handle, &subpass_end);
            } else {
                command::<vk::PFN_vkCmdEndRenderPass>(c"vkCmdEndRenderPass")(handle);
            }
            states.push(observe());
        }
        states
    }

    #[test]
    fn both_create_commands_make_the_same_render_pass() {
        let device = TestDevice::new();
        let mut plain = multiview_spec();
        plain.subpasses.iter_mut().for_each(|subpass| subpass.view_mask = 0);
        plain.dependencies.iter_mut().for_each(|dependency| (dependency.2, dependency.3) = Default::default());
        plain.correlated.clear();
        for spec in [multiview_spec(), plain] {
            let old = create_1(device.0, &spec).unwrap();
            let new = create_2(device.0, &spec).unwrap();
            assert_eq!(device.description(old), device.description(new));
        }
    }

    #[test]
    fn the_khr_commands_record_the_same_as_the_old_ones() {
        let device = TestDevice::new();
        let spec = multiview_spec();
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let clears = [vk::ClearValue::default(); 4];
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(vk::Extent2D { width: 64, height: 32 }.into()).clear_values(&clears);
        let states: Vec<Vec<String>> = [false, true].into_iter().map(|khr| {
            let (_pool, handle) = device.command_buffer();
            record(handle, &begin, spec.subpasses.len(), khr)
        }).collect();
        assert_eq!(states[0], states[1]);
        // The pass did record: two subpasses, and a resolve for each view.
        assert!(states[0][0].contains("samples 4 views 0b11 subpasses left 1"), "{}", states[0][0]);
        assert_eq!(states[0][2].matches("resolve ").count(), 2, "{}", states[0][2]);
    }

    /// Subpasses with different sample counts, as in the CTS case
    /// `mixed_sample_count_subpasses`: the second draws to the resolve target
    /// of the first.
    #[test]
    fn subpasses_can_have_different_sample_counts() {
        let device = TestDevice::new();
        let spec = Spec {
            attachments: vec![(COLOR, X4), (COLOR, X1)],
            subpasses: vec![SpecSubpass { resolves: vec![1], ..subpass(&[0]) }, subpass(&[1])],
            dependencies: vec![(0, 1, vk::DependencyFlags::BY_REGION, 0)],
            correlated: vec![],
        };
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(vk::Extent2D { width: 64, height: 32 }.into());
        let (_pool, handle) = device.command_buffer();
        let states = record(handle, &begin, 2, true);
        assert!(states[0].contains("samples 4"), "{}", states[0]);
        assert!(states[1].contains("samples 1") && states[1].contains("resolve "), "{}", states[1]);
    }

    #[test]
    fn a_device_group_render_area_replaces_the_render_area() {
        let device = TestDevice::new();
        let spec = multiview_spec();
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let areas = [vk::Rect2D::from(vk::Extent2D { width: 16, height: 8 })];
        let mut group = vk::DeviceGroupRenderPassBeginInfo::default().device_mask(1).device_render_areas(&areas);
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(vk::Extent2D { width: 64, height: 32 }.into()).push_next(&mut group);
        let (_pool, handle) = device.command_buffer();
        let states = record(handle, &begin, 2, true);
        assert!(states[0].contains("extent Some((16, 8))"), "{}", states[0]);
    }

    /// The operations that each command of a pass records, with attachments as
    /// their indices. The pass uses one command buffer of its own.
    fn operations(
        device: &TestDevice,
        begin: &vk::RenderPassBeginInfo<'_>,
        subpasses: usize,
        khr: bool,
    ) -> Vec<Vec<String>> {
        let (images, views): (Vec<u64>, Vec<u64>) = {
            let state = device_from_handle(device.0).unwrap();
            let state = state.state.lock_state();
            let views = state.framebuffers[&begin.framebuffer.as_raw()].attachments.clone();
            (views.iter().map(|view| state.image_views[view].image).collect(), views)
        };
        let index = |ids: &[u64], id: u64| ids.iter().position(|&other| other == id).unwrap();
        let (_pool, handle) = device.command_buffer();
        let mut seen = 0;
        record_with(handle, begin, subpasses, khr, || {
            let cb = command_buffer_from_handle(handle).unwrap();
            let new: Vec<String> = cb.ops[seen..].iter().map(|op| match op {
                CommandOp::ClearAttachmentRects { view, aspect, value, rects, .. } => format!(
                    "clear {} {aspect:?} {} {:?}",
                    index(&views, view.unwrap()), value[0],
                    rects.iter().map(|r| (r.rect.offset.x, r.rect.offset.y, r.rect.extent.width,
                        r.rect.extent.height, r.base_array_layer, r.layer_count)).collect::<Vec<_>>()),
                CommandOp::ResolveImage { src, dst, regions, .. } => format!(
                    "resolve {}>{} {:?}", index(&images, *src), index(&images, *dst),
                    regions.iter().map(|r| {
                        assert_eq!((r.src_offset, r.src_base_array_layer), (r.dst_offset, r.dst_base_array_layer));
                        (r.src_offset.x, r.src_offset.y, r.extent.width, r.extent.height,
                            r.src_base_array_layer, r.src_layer_count)
                    }).collect::<Vec<_>>()),
                _ => "other".to_owned(),
            }).collect();
            seen = cb.ops.len();
            new
        })
    }

    /// Clear value `N + 1` for attachment `N`.
    fn clear_values<const N: usize>() -> [vk::ClearValue; N] {
        std::array::from_fn(|i| vk::ClearValue {
            color: vk::ClearColorValue { uint32: [i as u32 + 1; 4] },
        })
    }

    fn rect(x: i32, y: i32, width: u32, height: u32) -> vk::Rect2D {
        vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width, height } }
    }

    /// The common pass: one subpass. It records its clears in attachment order
    /// at begin, and its resolve at the end.
    #[test]
    fn a_pass_with_one_subpass_records_clears_then_resolves() {
        let device = TestDevice::new();
        let spec = Spec {
            attachments: vec![(COLOR, X4), (COLOR, X1), (DEPTH, X4)],
            subpasses: vec![SpecSubpass { resolves: vec![1], depth: 2, ..subpass(&[0]) }],
            dependencies: vec![],
            correlated: vec![],
        };
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let values = clear_values::<3>();
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(rect(0, 0, 64, 32)).clear_values(&values);
        for khr in [false, true] {
            assert_eq!(operations(&device, &begin, 1, khr), [
                vec![
                    "clear 0 COLOR 1 [(0, 0, 64, 32, 0, 1)]".to_owned(),
                    "clear 1 COLOR 2 [(0, 0, 64, 32, 0, 1)]".to_owned(),
                    "clear 2 DEPTH 3 [(0, 0, 64, 32, 0, 1)]".to_owned(),
                ],
                vec!["resolve 0>1 [(0, 0, 64, 32, 0, 2)]".to_owned()],
            ]);
        }
    }

    #[test]
    fn a_resolve_covers_only_the_render_area() {
        let device = TestDevice::new();
        let spec = Spec {
            attachments: vec![(COLOR, X4), (COLOR, X1)],
            subpasses: vec![SpecSubpass { resolves: vec![1], ..subpass(&[0]) }],
            dependencies: vec![],
            correlated: vec![],
        };
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        for (area, region) in [
            (rect(8, 4, 16, 8), Some((8, 4, 16, 8))),
            // Too large, or partly outside: the part inside the images.
            (rect(60, 30, 100, 100), Some((60, 30, 4, 2))),
            (rect(-8, -4, 24, 12), Some((0, 0, 16, 8))),
            (rect(-8, -4, u32::MAX, u32::MAX), Some((0, 0, 64, 32))),
            (rect(1, 2, u32::MAX, u32::MAX), Some((1, 2, 63, 30))),
            // No part inside.
            (rect(64, 0, 8, 8), None),
            (rect(0, i32::MAX, 8, u32::MAX), None),
            (rect(i32::MIN, 0, 8, 8), None),
        ] {
            let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
                .render_area(area);
            let expected: Vec<String> = region.into_iter()
                .map(|(x, y, width, height)| format!("resolve 0>1 [({x}, {y}, {width}, {height}, 0, 2)]"))
                .collect();
            for khr in [false, true] {
                assert_eq!(operations(&device, &begin, 1, khr)[1], expected, "{area:?}");
            }
        }
    }

    #[test]
    fn each_view_resolves_the_device_group_render_area() {
        let device = TestDevice::new();
        let spec = multiview_spec();
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let areas = [rect(8, 4, 16, 8)];
        let mut group = vk::DeviceGroupRenderPassBeginInfo::default().device_mask(1).device_render_areas(&areas);
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(rect(0, 0, 64, 32)).push_next(&mut group);
        for khr in [false, true] {
            let states = operations(&device, &begin, 2, khr);
            assert_eq!(states[1].iter().filter(|op| op.starts_with("resolve")).collect::<Vec<_>>(), [
                "resolve 0>1 [(8, 4, 16, 8, 0, 1)]",
                "resolve 0>1 [(8, 4, 16, 8, 1, 1)]",
            ]);
        }
    }

    /// The load operation is at the start of the first subpass that uses the
    /// attachment: as color, resolve, depth or input attachment.
    #[test]
    fn a_clear_is_recorded_at_the_first_subpass_of_its_attachment() {
        let device = TestDevice::new();
        let color = vk::ImageAspectFlags::COLOR;
        let spec = Spec {
            attachments: vec![(COLOR, X1), (COLOR, X4), (COLOR, X1), (DEPTH, X4), (COLOR, X1), (COLOR, X1)],
            subpasses: vec![
                subpass(&[0]),
                SpecSubpass { resolves: vec![2], depth: 3, ..subpass(&[1]) },
                // Attachment 4 is only an input. Attachment 5 has no use.
                SpecSubpass { inputs: vec![(0, color), (4, color)], ..subpass(&[0]) },
            ],
            dependencies: vec![],
            correlated: vec![],
        };
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        for khr in [false, true] {
            // The application can free the values after the begin.
            let mut values = clear_values::<6>();
            let states = {
                let pointer = values.as_mut_ptr();
                let mut begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
                    .render_area(rect(8, 4, 16, 8));
                (begin.clear_value_count, begin.p_clear_values) = (6, pointer);
                let mut states = Vec::new();
                let (_pool, handle) = device.command_buffer();
                record_with(handle, &begin, 3, khr, || {
                    // SAFETY: the values are alive, and no command runs now.
                    unsafe { pointer.write_bytes(0xff, 6) };
                    let cb = command_buffer_from_handle(handle).unwrap();
                    states.push(cb.ops.iter().filter_map(|op| match op {
                        CommandOp::ClearAttachmentRects { value, .. } => Some(value[0]),
                        _ => None,
                    }).collect::<Vec<_>>());
                });
                states
            };
            // One attachment is used first in subpass 0, three in subpass 1,
            // and one in subpass 2.
            assert_eq!(states, [vec![1], vec![1, 2, 3, 4], vec![1, 2, 3, 4, 5], vec![1, 2, 3, 4, 5]]);
        }
    }

    #[test]
    fn a_view_is_cleared_at_the_first_subpass_that_has_it() {
        let device = TestDevice::new();
        let spec = Spec {
            attachments: vec![(COLOR, X1), (COLOR, X1)],
            subpasses: vec![
                SpecSubpass { view_mask: 0b01, ..subpass(&[0]) },
                SpecSubpass { view_mask: 0b11, ..subpass(&[0]) },
                SpecSubpass { view_mask: 0b10, ..subpass(&[1]) },
            ],
            dependencies: vec![],
            correlated: vec![],
        };
        let pass = create_2(device.0, &spec).unwrap();
        let framebuffer = device.framebuffer(pass, &spec);
        let values = clear_values::<2>();
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(rect(0, 0, 64, 32)).clear_values(&values);
        for khr in [false, true] {
            assert_eq!(operations(&device, &begin, 3, khr), [
                vec!["clear 0 COLOR 1 [(0, 0, 64, 32, 0, 1)]".to_owned()],
                vec!["clear 0 COLOR 1 [(0, 0, 64, 32, 1, 1)]".to_owned()],
                vec!["clear 1 COLOR 2 [(0, 0, 64, 32, 1, 1)]".to_owned()],
                vec![],
            ]);
        }
    }

    /// The depth and stencil load operations each clear their own aspect.
    #[test]
    fn depth_and_stencil_are_cleared_at_their_first_subpass() {
        let device = TestDevice::new();
        let (clear, load) = (vk::AttachmentLoadOp::CLEAR, vk::AttachmentLoadOp::LOAD);
        let attachment = |format, load_op, stencil_load_op| vk::AttachmentDescription::default()
            .format(format).samples(X1).load_op(load_op).stencil_load_op(stencil_load_op);
        let format = vk::Format::D24_UNORM_S8_UINT;
        let attachments = [attachment(format, clear, load), attachment(format, load, clear)];
        let reference = |attachment| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let (first, second) = (reference(0), reference(1));
        let subpasses = [
            vk::SubpassDescription::default().depth_stencil_attachment(&first),
            vk::SubpassDescription::default().depth_stencil_attachment(&second),
        ];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        let mut pass = vk::RenderPass::null();
        let create = command::<vk::PFN_vkCreateRenderPass>(c"vkCreateRenderPass");
        assert_eq!(unsafe { create(device.0, &info, ptr::null(), &mut pass) }, vk::Result::SUCCESS);
        let spec = Spec {
            attachments: vec![(format, X1); 2], subpasses: vec![], dependencies: vec![], correlated: vec![],
        };
        let framebuffer = device.framebuffer(pass, &spec);
        let value = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 7 } };
        let values = [value; 2];
        let begin = vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer)
            .render_area(rect(0, 0, 64, 32)).clear_values(&values);
        for khr in [false, true] {
            assert_eq!(operations(&device, &begin, 2, khr), [
                vec!["clear 0 DEPTH 0 [(0, 0, 64, 32, 0, 1)]".to_owned()],
                vec!["clear 1 STENCIL 0 [(0, 0, 64, 32, 0, 1)]".to_owned()],
                vec![],
            ]);
        }
    }

    /// Each change makes the description one that the driver must not accept.
    #[test]
    fn invalid_render_passes_are_errors_from_both_commands() {
        use vk::Result as R;
        const INVALID: R = R::ERROR_INITIALIZATION_FAILED;
        let device = TestDevice::new();
        let cases: &[(&str, fn(&mut Spec), R)] = &[
            ("color index", |s| s.subpasses[0].colors[0] = 4, INVALID),
            ("input index", |s| s.subpasses[1].inputs[0].0 = 4, INVALID),
            ("resolve index", |s| s.subpasses[0].resolves[0] = 4, INVALID),
            ("depth index", |s| s.subpasses[0].depth = 4, INVALID),
            ("preserve index", |s| s.subpasses[1].preserves[0] = 4, INVALID),
            ("preserve unused", |s| s.subpasses[1].preserves[0] = UNUSED, INVALID),
            ("color of a depth format", |s| s.attachments[3].0 = DEPTH, R::ERROR_FORMAT_NOT_SUPPORTED),
            ("depth of a color format", |s| s.attachments[2].0 = COLOR, R::ERROR_FORMAT_NOT_SUPPORTED),
            ("sample count", |s| s.attachments[3].1 = vk::SampleCountFlags::TYPE_8, R::ERROR_FEATURE_NOT_PRESENT),
            ("color and depth samples", |s| s.attachments[2].1 = X1, INVALID),
            ("color samples", |s| s.subpasses[0].colors[1] = 3, INVALID),
            ("resolve of one sample", |s| (s.attachments[0].1, s.attachments[2].1) = (X1, X1), INVALID),
            ("resolve to samples", |s| s.attachments[1].1 = X4, INVALID),
            ("resolve format", |s| s.attachments[1].0 = vk::Format::R8G8B8A8_SRGB, INVALID),
            ("resolve without color", |s| s.subpasses[0].resolves[1] = 3, INVALID),
            ("too many colors", |s| s.subpasses[1].colors = vec![UNUSED; 9], R::ERROR_FEATURE_NOT_PRESENT),
            ("input aspect", |s| s.subpasses[1].inputs[0].0 = 2, INVALID),
            ("too many views", |s| s.subpasses[0].view_mask = 1 << MAX_VIEWS, R::ERROR_FEATURE_NOT_PRESENT),
            ("views in one subpass only", |s| s.subpasses[1].view_mask = 0, INVALID),
            ("overlapping correlation", |s| s.correlated = vec![0b11, 0b10], INVALID),
            ("dependency index", |s| s.dependencies[0].1 = 2, INVALID),
            ("external to external", |s| s.dependencies[0].1 = vk::SUBPASS_EXTERNAL, INVALID),
            ("backward dependency", |s| (s.dependencies[1].0, s.dependencies[1].1) = (1, 0), INVALID),
            ("offset without view local", |s| s.dependencies[1].2 = vk::DependencyFlags::empty(), INVALID),
            ("offset of an external dependency", |s| s.dependencies[0].3 = 1, INVALID),
            ("offset of a self-dependency", |s| s.dependencies[1].0 = 1, INVALID),
        ];
        for (name, change, expected) in cases {
            let mut spec = multiview_spec();
            change(&mut spec);
            // The aspect of an input attachment comes from the format with the
            // old command.
            if *name != "input aspect" {
                assert_eq!(create_1(device.0, &spec).err(), Some(*expected), "{name}, old");
            }
            assert_eq!(create_2(device.0, &spec).err(), Some(*expected), "{name}, new");
        }
    }

    #[test]
    fn what_the_driver_cannot_do_is_an_error() {
        let device = TestDevice::new();
        let spec = multiview_spec();
        let target = vk::AttachmentReference2::default().attachment(1);
        let depth_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
            .depth_stencil_resolve_attachment(&target);
        let shading_rate = vk::FragmentShadingRateAttachmentInfoKHR::default()
            .fragment_shading_rate_attachment(&target);
        type Change<'c> = &'c dyn Fn(&mut vk::SubpassDescription2<'_>);
        let cases: &[(&str, Change, vk::Result)] = &[
            ("depth resolve", &|s| s.p_next = ptr::from_ref(&depth_resolve).cast(), vk::Result::ERROR_FEATURE_NOT_PRESENT),
            ("shading rate", &|s| s.p_next = ptr::from_ref(&shading_rate).cast(), vk::Result::ERROR_FEATURE_NOT_PRESENT),
            ("subpass flags", &|s| s.flags = vk::SubpassDescriptionFlags::from_raw(1), vk::Result::ERROR_FEATURE_NOT_PRESENT),
            ("bind point", &|s| s.pipeline_bind_point = vk::PipelineBindPoint::COMPUTE,
                vk::Result::ERROR_INITIALIZATION_FAILED),
            // A count without an array must not be read.
            ("no input array", &|s| (s.input_attachment_count, s.p_input_attachments) = (1, ptr::null()),
                vk::Result::ERROR_INITIALIZATION_FAILED),
        ];
        for (name, change, expected) in cases {
            assert_eq!(create_2_with(device.0, &spec, change).err(), Some(*expected), "{name}");
        }
    }

    #[test]
    fn the_khr_commands_need_the_extension() {
        for name in [c"vkCreateRenderPass2KHR", c"vkCmdBeginRenderPass2KHR", c"vkCmdNextSubpass2KHR",
            c"vkCmdEndRenderPass2KHR"]
        {
            assert!(lookup_proc(name).is_some(), "{name:?}");
            assert!(!command_enabled(name, &[]), "{name:?}");
            assert!(command_enabled(name, &["VK_KHR_create_renderpass2"]), "{name:?}");
            let device = TestDevice::new();
            assert!(unsafe { vkGetDeviceProcAddr(device.0, name.as_ptr()) }.is_none(), "{name:?}");
        }
    }
}
