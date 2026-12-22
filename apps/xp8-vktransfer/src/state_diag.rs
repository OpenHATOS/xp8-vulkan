//! Optional `XP8_STATE_DIAG` graphics-state diagnostics (issues #76, #77, #78).
//!
//! `XP8_STATE_DIAG=76|77|78|all` runs exact-pixel regressions for:
//!
//! * **#76** depth-only render pass: a primary-inline control and the same
//!   draws recorded in two secondary command buffers, depth read back.
//! * **#77** pipelines that mix static and dynamic viewport/scissor, drawn in
//!   one pass so a stale dynamic value overriding static state shows up as a
//!   wrong quadrant.
//! * **#78** a render pass whose subpass colour attachment is not the first
//!   non-depth attachment: attachment 0 as resolve target with the 4x colour
//!   target at attachment 1, and an unused attachment 0 with the colour target
//!   at attachment 1, each via primary and secondary command buffers.
//!
//! All draws use the `depth.vert`/`depth.frag` fixtures (position + colour per
//! vertex, no descriptors). Failure messages name the missing behaviour.

use super::*;

const W: u32 = 32;
const H: u32 = 32;

fn shader(ctx: &Ctx, spv: &[u8]) -> Result<vk::ShaderModule, String> {
    let info = vk::ShaderModuleCreateInfo {
        code_size: spv.len(),
        p_code: spv.as_ptr() as *const u32,
        ..Default::default()
    };
    unsafe { ctx.device.create_shader_module(&info, None) }
        .map_err(|e| format!("state_diag shader: {e:?}"))
}

/// One triangle that covers the whole `[-1, 1]` clip square when `big`,
/// otherwise a small centred one. Vertex: x y z r g b a (28 bytes).
fn tri(big: bool, z: f32, rgba: [f32; 4]) -> Vec<u8> {
    let pts: [[f32; 2]; 3] = if big {
        [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]
    } else {
        [[-0.5, -0.5], [0.5, -0.5], [0.0, 0.5]]
    };
    let mut out = Vec::new();
    for p in pts {
        for f in [p[0], p[1], z, rgba[0], rgba[1], rgba[2], rgba[3]] {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

struct PipeOpts<'a> {
    depth: bool,
    color_attachments: u32,
    samples: vk::SampleCountFlags,
    dynamic: &'a [vk::DynamicState],
    viewport: Option<vk::Viewport>,
    scissor: Option<vk::Rect2D>,
}

fn rect(x: i32, y: i32, w: u32, h: u32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    }
}

fn viewport(x: f32, y: f32, w: f32, h: f32) -> vk::Viewport {
    vk::Viewport {
        x,
        y,
        width: w,
        height: h,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

fn make_pipeline(
    ctx: &Ctx,
    rp: vk::RenderPass,
    layout: vk::PipelineLayout,
    vs: vk::ShaderModule,
    fs: vk::ShaderModule,
    o: &PipeOpts,
) -> Result<vk::Pipeline, String> {
    let entry = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::VERTEX,
            module: vs,
            p_name: entry.as_ptr(),
            ..Default::default()
        },
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::FRAGMENT,
            module: fs,
            p_name: entry.as_ptr(),
            ..Default::default()
        },
    ];
    let vbind = vk::VertexInputBindingDescription {
        binding: 0,
        stride: 28,
        input_rate: vk::VertexInputRate::VERTEX,
    };
    let vattrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 12,
        },
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo {
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &vbind,
        vertex_attribute_description_count: 2,
        p_vertex_attribute_descriptions: vattrs.as_ptr(),
        ..Default::default()
    };
    let ia = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let vp = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        p_viewports: o.viewport.as_ref().map_or(std::ptr::null(), |v| v),
        scissor_count: 1,
        p_scissors: o.scissor.as_ref().map_or(std::ptr::null(), |s| s),
        ..Default::default()
    };
    let rs = vk::PipelineRasterizationStateCreateInfo {
        polygon_mode: vk::PolygonMode::FILL,
        cull_mode: vk::CullModeFlags::NONE,
        front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        line_width: 1.0,
        ..Default::default()
    };
    let ms = vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples: o.samples,
        ..Default::default()
    };
    let ds = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::Bool32::from(o.depth),
        depth_write_enable: vk::Bool32::from(o.depth),
        depth_compare_op: vk::CompareOp::LESS,
        ..Default::default()
    };
    let cba = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    };
    let cbs = vk::PipelineColorBlendStateCreateInfo {
        attachment_count: o.color_attachments,
        p_attachments: &cba,
        ..Default::default()
    };
    let dy = vk::PipelineDynamicStateCreateInfo {
        dynamic_state_count: o.dynamic.len() as u32,
        p_dynamic_states: o.dynamic.as_ptr(),
        ..Default::default()
    };
    let info = vk::GraphicsPipelineCreateInfo {
        stage_count: 2,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: &vi,
        p_input_assembly_state: &ia,
        p_viewport_state: &vp,
        p_rasterization_state: &rs,
        p_multisample_state: &ms,
        p_depth_stencil_state: &ds,
        p_color_blend_state: &cbs,
        p_dynamic_state: if o.dynamic.is_empty() {
            std::ptr::null()
        } else {
            &dy
        },
        layout,
        render_pass: rp,
        subpass: 0,
        ..Default::default()
    };
    let pipelines = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .map_err(|(_, e)| format!("state_diag pipeline: {e:?}"))?;
    Ok(pipelines[0])
}

fn vertex_buffer(ctx: &Ctx, bytes: &[u8]) -> Result<BufferRes, String> {
    let buf = ctx.create_buffer(bytes.len() as u64, vk::BufferUsageFlags::VERTEX_BUFFER)?;
    let ptr = ctx.map(buf.memory, buf.size)?;
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        ctx.device.unmap_memory(buf.memory);
    }
    Ok(buf)
}

fn image_view(
    ctx: &Ctx,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Result<vk::ImageView, String> {
    let info = vk::ImageViewCreateInfo {
        image,
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    unsafe { ctx.device.create_image_view(&info, None) }
        .map_err(|e| format!("state_diag view: {e:?}"))
}

fn framebuffer(
    ctx: &Ctx,
    rp: vk::RenderPass,
    views: &[vk::ImageView],
) -> Result<vk::Framebuffer, String> {
    let info = vk::FramebufferCreateInfo {
        render_pass: rp,
        attachment_count: views.len() as u32,
        p_attachments: views.as_ptr(),
        width: W,
        height: H,
        layers: 1,
        ..Default::default()
    };
    unsafe { ctx.device.create_framebuffer(&info, None) }
        .map_err(|e| format!("state_diag framebuffer: {e:?}"))
}

fn secondary(ctx: &Ctx) -> Result<vk::CommandBuffer, String> {
    let info = vk::CommandBufferAllocateInfo {
        command_pool: ctx.command_pool,
        level: vk::CommandBufferLevel::SECONDARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    unsafe { ctx.device.allocate_command_buffers(&info) }
        .map(|v| v[0])
        .map_err(|e| format!("state_diag secondary alloc: {e:?}"))
}

fn begin_secondary(
    ctx: &Ctx,
    cb: vk::CommandBuffer,
    rp: vk::RenderPass,
    fb: vk::Framebuffer,
) -> Result<(), String> {
    let inh = vk::CommandBufferInheritanceInfo {
        render_pass: rp,
        subpass: 0,
        framebuffer: fb,
        ..Default::default()
    };
    let info = vk::CommandBufferBeginInfo {
        flags: vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
        p_inheritance_info: &inh,
        ..Default::default()
    };
    unsafe { ctx.device.begin_command_buffer(cb, &info) }
        .map_err(|e| format!("state_diag secondary begin: {e:?}"))
}

fn px(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * W + x) * 4) as usize;
    [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
}

pub fn run(ctx: &mut Ctx, which: &str) -> Result<(), String> {
    let all = which == "all" || which == "1";
    if all || which == "76" {
        depth_only_secondary(ctx)?;
    }
    if all || which == "77" {
        mixed_static_dynamic(ctx)?;
    }
    if all || which == "78" {
        for secondary_cb in [false, true] {
            subpass_color_attachment(ctx, true, secondary_cb)?;
            subpass_color_attachment(ctx, false, secondary_cb)?;
        }
    }
    println!("state_diag: all requested cases OK");
    Ok(())
}

// ---------------------------------------------------------------- #76 ----

fn depth_only_secondary(ctx: &mut Ctx) -> Result<(), String> {
    let format = vk::Format::D32_SFLOAT;
    let vs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.vert.spv"))?;
    let fs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.frag.spv"))?;
    let layout = unsafe {
        ctx.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
    }
    .map_err(|e| format!("layout: {e:?}"))?;
    let att = vk::AttachmentDescription {
        format,
        samples: vk::SampleCountFlags::TYPE_1,
        load_op: vk::AttachmentLoadOp::CLEAR,
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ..Default::default()
    };
    let dref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        p_depth_stencil_attachment: &dref,
        ..Default::default()
    };
    let rp = unsafe {
        ctx.device.create_render_pass(
            &vk::RenderPassCreateInfo {
                attachment_count: 1,
                p_attachments: &att,
                subpass_count: 1,
                p_subpasses: &sub,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("depth-only render pass: {e:?}"))?;
    let pipeline = make_pipeline(
        ctx,
        rp,
        layout,
        vs,
        fs,
        &PipeOpts {
            depth: true,
            color_attachments: 0,
            samples: vk::SampleCountFlags::TYPE_1,
            dynamic: &[],
            viewport: Some(viewport(0.0, 0.0, W as f32, H as f32)),
            scissor: Some(rect(0, 0, W, H)),
        },
    )?;
    // Big triangle at z=0.5, then a small one at z=0.25 (nearer, centre only).
    let mut bytes = tri(true, 0.5, [0.0, 1.0, 0.0, 1.0]);
    bytes.extend(tri(false, 0.25, [1.0, 0.0, 0.0, 1.0]));
    let vb = vertex_buffer(ctx, &bytes)?;
    let readback = ctx.create_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(readback.memory, readback.size)?;
    let depth_region = vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        image_extent: vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        },
    };
    let clear = [vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        },
    }];

    let mut results: Vec<(&str, f32, f32)> = Vec::new();
    for via_secondary in [false, true] {
        let depth = ctx.create_image(
            format,
            W,
            H,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let view = image_view(ctx, depth.image, format, vk::ImageAspectFlags::DEPTH)?;
        let fb = framebuffer(ctx, rp, &[view])?;
        let secondaries = if via_secondary {
            let a = secondary(ctx)?;
            let b = secondary(ctx)?;
            for (cb, first) in [(a, 0u32), (b, 3u32)] {
                begin_secondary(ctx, cb, rp, fb)?;
                unsafe {
                    ctx.device
                        .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    ctx.device.cmd_bind_vertex_buffers(cb, 0, &[vb.buffer], &[0]);
                    ctx.device.cmd_draw(cb, 3, 1, first, 0);
                    ctx.device
                        .end_command_buffer(cb)
                        .map_err(|e| format!("secondary end: {e:?}"))?;
                }
            }
            Some([a, b])
        } else {
            None
        };
        let rpbi = vk::RenderPassBeginInfo {
            render_pass: rp,
            framebuffer: fb,
            render_area: rect(0, 0, W, H),
            clear_value_count: 1,
            p_clear_values: clear.as_ptr(),
            ..Default::default()
        };
        ctx.begin()?;
        unsafe {
            let contents = if via_secondary {
                vk::SubpassContents::SECONDARY_COMMAND_BUFFERS
            } else {
                vk::SubpassContents::INLINE
            };
            ctx.device
                .cmd_begin_render_pass(ctx.command_buffer, &rpbi, contents);
            if let Some(cbs) = &secondaries {
                ctx.device.cmd_execute_commands(ctx.command_buffer, cbs);
            } else {
                ctx.device.cmd_bind_pipeline(
                    ctx.command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline,
                );
                ctx.device
                    .cmd_bind_vertex_buffers(ctx.command_buffer, 0, &[vb.buffer], &[0]);
                ctx.device.cmd_draw(ctx.command_buffer, 3, 1, 0, 0);
                ctx.device.cmd_draw(ctx.command_buffer, 3, 1, 3, 0);
            }
            ctx.device.cmd_end_render_pass(ctx.command_buffer);
            ctx.device.cmd_copy_image_to_buffer(
                ctx.command_buffer,
                depth.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[depth_region],
            );
        }
        ctx.submit_end()?;
        let floats = unsafe { std::slice::from_raw_parts(mapped as *const f32, (W * H) as usize) };
        let at = |x: u32, y: u32| floats[(y * W + x) as usize];
        results.push((
            if via_secondary { "secondary" } else { "primary" },
            at(W / 2, H / 2),
            at(1, 1),
        ));
        unsafe {
            ctx.device.destroy_framebuffer(fb, None);
            ctx.device.destroy_image_view(view, None);
            if let Some(cbs) = secondaries {
                ctx.device.free_command_buffers(ctx.command_pool, &cbs);
            }
        }
        ctx.destroy_image(depth);
    }
    for (name, centre, corner) in &results {
        if (centre - 0.25).abs() > 1e-3 {
            return Err(format!(
                "#76 depth-only {name}: centre depth {centre} (want 0.25) corner {corner} \
                 (want 0.5): {}",
                if (*centre - 1.0).abs() < 1e-3 && (*corner - 1.0).abs() < 1e-3 {
                    "the draws were dropped (depth still at the clear value)"
                } else {
                    "second/nearer draw missing or wrong"
                }
            ));
        }
        if (corner - 0.5).abs() > 1e-3 {
            return Err(format!(
                "#76 depth-only {name}: corner depth {corner} (want 0.5) centre {centre}: \
                 first (big z=0.5) draw missing"
            ));
        }
    }
    println!(
        "state_diag #76: depth-only primary {:?} == secondary {:?} (centre, corner) OK",
        (results[0].1, results[0].2),
        (results[1].1, results[1].2)
    );
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(vb);
    unsafe {
        ctx.device.destroy_pipeline(pipeline, None);
        ctx.device.destroy_render_pass(rp, None);
        ctx.device.destroy_pipeline_layout(layout, None);
        ctx.device.destroy_shader_module(vs, None);
        ctx.device.destroy_shader_module(fs, None);
    }
    Ok(())
}

// ---------------------------------------------------------------- #77 ----

fn single_color_render_pass(ctx: &Ctx) -> Result<vk::RenderPass, String> {
    let att = vk::AttachmentDescription {
        format: vk::Format::R8G8B8A8_UNORM,
        samples: vk::SampleCountFlags::TYPE_1,
        load_op: vk::AttachmentLoadOp::CLEAR,
        store_op: vk::AttachmentStoreOp::STORE,
        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ..Default::default()
    };
    let cref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &cref,
        ..Default::default()
    };
    unsafe {
        ctx.device.create_render_pass(
            &vk::RenderPassCreateInfo {
                attachment_count: 1,
                p_attachments: &att,
                subpass_count: 1,
                p_subpasses: &sub,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("render pass: {e:?}"))
}

fn mixed_static_dynamic(ctx: &mut Ctx) -> Result<(), String> {
    let vs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.vert.spv"))?;
    let fs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.frag.spv"))?;
    let layout = unsafe {
        ctx.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
    }
    .map_err(|e| format!("layout: {e:?}"))?;
    let rp = single_color_render_pass(ctx)?;
    let half = (W / 2) as f32;
    let vp_full = viewport(0.0, 0.0, W as f32, H as f32);
    use vk::DynamicState as D;
    // A: viewport + scissor dynamic.
    let pa = make_pipeline(ctx, rp, layout, vs, fs, &PipeOpts {
        depth: false, color_attachments: 1, samples: vk::SampleCountFlags::TYPE_1,
        dynamic: &[D::VIEWPORT, D::SCISSOR], viewport: None, scissor: None,
    })?;
    // B: fully static, right half.
    let pb = make_pipeline(ctx, rp, layout, vs, fs, &PipeOpts {
        depth: false, color_attachments: 1, samples: vk::SampleCountFlags::TYPE_1,
        dynamic: &[], viewport: Some(viewport(half, 0.0, half, H as f32)),
        scissor: Some(rect(W as i32 / 2, 0, W / 2, H)),
    })?;
    // C: dynamic viewport, static scissor (top half, full width).
    let pc = make_pipeline(ctx, rp, layout, vs, fs, &PipeOpts {
        depth: false, color_attachments: 1, samples: vk::SampleCountFlags::TYPE_1,
        dynamic: &[D::VIEWPORT], viewport: None, scissor: Some(rect(0, 0, W, H / 2)),
    })?;
    // D: static viewport (full), dynamic scissor.
    let pd = make_pipeline(ctx, rp, layout, vs, fs, &PipeOpts {
        depth: false, color_attachments: 1, samples: vk::SampleCountFlags::TYPE_1,
        dynamic: &[D::SCISSOR], viewport: Some(vp_full), scissor: None,
    })?;
    let colors = [
        [1.0, 0.0, 0.0, 1.0], // 0 red   (A, left half)
        [0.0, 1.0, 0.0, 1.0], // 1 green (B, right half)
        [0.0, 0.0, 1.0, 1.0], // 2 blue  (C, top-left quarter)
        [1.0, 1.0, 0.0, 1.0], // 3 yellow(D, bottom-right quarter)
    ];
    let mut bytes = Vec::new();
    for c in colors {
        bytes.extend(tri(true, 0.5, c));
    }
    let vb = vertex_buffer(ctx, &bytes)?;
    let color = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let view = image_view(ctx, color.image, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)?;
    let fb = framebuffer(ctx, rp, &[view])?;
    let readback = ctx.create_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(readback.memory, readback.size)?;
    let clear = [vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    }];
    let rpbi = vk::RenderPassBeginInfo {
        render_pass: rp,
        framebuffer: fb,
        render_area: rect(0, 0, W, H),
        clear_value_count: 1,
        p_clear_values: clear.as_ptr(),
        ..Default::default()
    };
    let cb = ctx.command_buffer;
    ctx.begin()?;
    unsafe {
        let d = &ctx.device;
        d.cmd_begin_render_pass(cb, &rpbi, vk::SubpassContents::INLINE);
        d.cmd_bind_vertex_buffers(cb, 0, &[vb.buffer], &[0]);
        // 1: A sets left-half viewport+scissor.
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pa);
        d.cmd_set_viewport(cb, 0, &[viewport(0.0, 0.0, half, H as f32)]);
        d.cmd_set_scissor(cb, 0, &[rect(0, 0, W / 2, H)]);
        d.cmd_draw(cb, 3, 1, 0, 0);
        // 2: B is fully static; the earlier dynamic values must not apply.
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pb);
        d.cmd_draw(cb, 3, 1, 3, 0);
        // 3: C dynamic viewport (top-left quarter); static scissor; the left-half
        //    dynamic scissor set for A must not leak in.
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pc);
        d.cmd_set_viewport(cb, 0, &[viewport(0.0, 0.0, half, half)]);
        d.cmd_draw(cb, 3, 1, 6, 0);
        // 4: D static viewport (full); dynamic scissor bottom-right quarter; the
        //    quarter viewport set for C must not leak in.
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pd);
        d.cmd_set_scissor(cb, 0, &[rect(W as i32 / 2, H as i32 / 2, W / 2, H / 2)]);
        d.cmd_draw(cb, 3, 1, 9, 0);
        d.cmd_end_render_pass(cb);
        d.cmd_copy_image_to_buffer(
            cb,
            color.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[copy_region(0, 0, W, H, 0, 0)],
        );
    }
    ctx.submit_end()?;
    let pixels = unsafe { std::slice::from_raw_parts(mapped, (W * H * 4) as usize) };
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    let blue = [0, 0, 255, 255];
    let yellow = [255, 255, 0, 255];
    // (x, y, expected, what a wrong value means)
    let checks: [(u32, u32, [u8; 4], &str); 10] = [
        (8, 8, blue, "C dynamic viewport/static scissor (top-left quarter)"),
        (15, 0, blue, "C left edge of top-left quarter"),
        (24, 8, green, "B static right half (stale dynamic left-half state clipped it)"),
        (16, 0, green, "B static viewport left edge"),
        (8, 24, red, "A dynamic left half / C static scissor leaked into bottom-left"),
        (15, 16, red, "A bottom-left right edge"),
        (24, 24, yellow, "D static viewport/dynamic scissor (stale quarter viewport leaked)"),
        (16, 16, yellow, "D bottom-right quarter corner"),
        (31, 31, yellow, "D bottom-right far corner"),
        (0, 31, red, "A bottom-left far corner"),
    ];
    for (x, y, want, what) in checks {
        let got = px(pixels, x, y);
        if got != want {
            return Err(format!(
                "#77 mixed static/dynamic: pixel ({x},{y}) {got:?}, want {want:?}: {what}"
            ));
        }
    }
    println!("state_diag #77: mixed static/dynamic viewport+scissor, four quadrants exact OK");
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(vb);
    unsafe {
        ctx.device.destroy_framebuffer(fb, None);
        ctx.device.destroy_image_view(view, None);
        for p in [pa, pb, pc, pd] {
            ctx.device.destroy_pipeline(p, None);
        }
        ctx.device.destroy_render_pass(rp, None);
        ctx.device.destroy_pipeline_layout(layout, None);
        ctx.device.destroy_shader_module(vs, None);
        ctx.device.destroy_shader_module(fs, None);
    }
    ctx.destroy_image(color);
    Ok(())
}

// ---------------------------------------------------------------- #78 ----

/// `resolve == true`: attachment 0 = single-sample resolve target, attachment 1
/// = 4x colour target; subpass colour ref 1, resolve ref 0.
/// `resolve == false`: attachment 0 = unused single-sample image holding a known
/// colour, attachment 1 = single-sample colour target; subpass colour ref 1.
fn subpass_color_attachment(
    ctx: &mut Ctx,
    resolve: bool,
    via_secondary: bool,
) -> Result<(), String> {
    let name = format!(
        "{} via {}",
        if resolve { "resolve(0)/colour(1)" } else { "unused(0)/colour(1)" },
        if via_secondary { "secondary" } else { "primary" }
    );
    let samples = if resolve {
        vk::SampleCountFlags::TYPE_4
    } else {
        vk::SampleCountFlags::TYPE_1
    };
    let vs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.vert.spv"))?;
    let fs = shader(ctx, include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.frag.spv"))?;
    let layout = unsafe {
        ctx.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
    }
    .map_err(|e| format!("layout: {e:?}"))?;
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let img0 = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        usage | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let img1 = ctx.create_image_samples(vk::Format::R8G8B8A8_UNORM, W, H, usage, samples)?;
    if !resolve {
        // Fill attachment 0 with magenta so any stray write is visible.
        ctx.begin()?;
        unsafe {
            image_barrier(
                &ctx.device,
                ctx.command_buffer,
                img0.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            );
            ctx.device.cmd_clear_color_image(
                ctx.command_buffer,
                img0.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue {
                    float32: [1.0, 0.0, 1.0, 1.0],
                },
                &[color_range()],
            );
            image_barrier(
                &ctx.device,
                ctx.command_buffer,
                img0.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            );
        }
        ctx.submit_end()?;
    }
    let attachments = [
        vk::AttachmentDescription {
            format: vk::Format::R8G8B8A8_UNORM,
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: if resolve {
                vk::AttachmentLoadOp::DONT_CARE
            } else {
                vk::AttachmentLoadOp::LOAD
            },
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: if resolve {
                vk::ImageLayout::UNDEFINED
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            },
            final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ..Default::default()
        },
        vk::AttachmentDescription {
            format: vk::Format::R8G8B8A8_UNORM,
            samples,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: if resolve {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            },
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            final_layout: if resolve {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            },
            ..Default::default()
        },
    ];
    let cref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let rref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &cref,
        p_resolve_attachments: if resolve { &rref } else { std::ptr::null() },
        ..Default::default()
    };
    let rp = unsafe {
        ctx.device.create_render_pass(
            &vk::RenderPassCreateInfo {
                attachment_count: 2,
                p_attachments: attachments.as_ptr(),
                subpass_count: 1,
                p_subpasses: &sub,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("render pass: {e:?}"))?;
    let view0 = image_view(ctx, img0.image, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)?;
    let view1 = image_view(ctx, img1.image, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)?;
    let fb = framebuffer(ctx, rp, &[view0, view1])?;
    let pipeline = make_pipeline(
        ctx,
        rp,
        layout,
        vs,
        fs,
        &PipeOpts {
            depth: false,
            color_attachments: 1,
            samples,
            dynamic: &[],
            viewport: Some(viewport(0.0, 0.0, W as f32, H as f32)),
            scissor: Some(rect(0, 0, W, H)),
        },
    )?;
    let vb = vertex_buffer(ctx, &tri(false, 0.5, [1.0, 0.0, 0.0, 1.0]))?;
    let rb0 = ctx.create_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let rb1 = ctx.create_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let m0 = ctx.map(rb0.memory, rb0.size)?;
    let m1 = ctx.map(rb1.memory, rb1.size)?;
    let clear = [
        vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 1.0, 1.0, 1.0],
            },
        },
        vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        },
    ];
    let rpbi = vk::RenderPassBeginInfo {
        render_pass: rp,
        framebuffer: fb,
        render_area: rect(0, 0, W, H),
        clear_value_count: 2,
        p_clear_values: clear.as_ptr(),
        ..Default::default()
    };
    let sec = if via_secondary {
        let cb = secondary(ctx)?;
        begin_secondary(ctx, cb, rp, fb)?;
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            ctx.device.cmd_bind_vertex_buffers(cb, 0, &[vb.buffer], &[0]);
            ctx.device.cmd_draw(cb, 3, 1, 0, 0);
            ctx.device
                .end_command_buffer(cb)
                .map_err(|e| format!("secondary end: {e:?}"))?;
        }
        Some(cb)
    } else {
        None
    };
    ctx.begin()?;
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_begin_render_pass(
            cb,
            &rpbi,
            if via_secondary {
                vk::SubpassContents::SECONDARY_COMMAND_BUFFERS
            } else {
                vk::SubpassContents::INLINE
            },
        );
        if let Some(s) = sec {
            d.cmd_execute_commands(cb, &[s]);
        } else {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_vertex_buffers(cb, 0, &[vb.buffer], &[0]);
            d.cmd_draw(cb, 3, 1, 0, 0);
        }
        d.cmd_end_render_pass(cb);
        d.cmd_copy_image_to_buffer(
            cb,
            img0.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            rb0.buffer,
            &[copy_region(0, 0, W, H, 0, 0)],
        );
        if !resolve {
            d.cmd_copy_image_to_buffer(
                cb,
                img1.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb1.buffer,
                &[copy_region(0, 0, W, H, 0, 0)],
            );
        }
    }
    ctx.submit_end()?;
    let p0 = unsafe { std::slice::from_raw_parts(m0, (W * H * 4) as usize) };
    let p1 = unsafe { std::slice::from_raw_parts(m1, (W * H * 4) as usize) };
    let red = [255, 0, 0, 255];
    let black = [0, 0, 0, 255];
    let magenta = [255, 0, 255, 255];
    if resolve {
        let (c, k) = (px(p0, W / 2, H / 2), px(p0, 1, 1));
        if c != red || k != black {
            return Err(format!(
                "#78 {name}: resolve target centre {c:?} (want {red:?}) corner {k:?} (want {black:?}): {}",
                if c == [0, 255, 255, 255] || k == [0, 255, 255, 255] {
                    "attachment 0 got the clear colour of the wrong attachment"
                } else {
                    "draw went to the wrong attachment or the resolve missed attachment 0"
                }
            ));
        }
    } else {
        let (c1, k1) = (px(p1, W / 2, H / 2), px(p1, 1, 1));
        let (c0, k0) = (px(p0, W / 2, H / 2), px(p0, 1, 1));
        if c1 != red || k1 != black {
            return Err(format!(
                "#78 {name}: colour target centre {c1:?} (want {red:?}) corner {k1:?} (want {black:?}): \
                 draw went to the unused attachment 0 instead of attachment 1"
            ));
        }
        if c0 != magenta || k0 != magenta {
            return Err(format!(
                "#78 {name}: unused attachment 0 centre {c0:?} corner {k0:?} (want {magenta:?}): \
                 it was written although the subpass never references it"
            ));
        }
    }
    println!("state_diag #78: {name} OK");
    ctx.destroy_buffer(rb0);
    ctx.destroy_buffer(rb1);
    ctx.destroy_buffer(vb);
    unsafe {
        if let Some(s) = sec {
            ctx.device.free_command_buffers(ctx.command_pool, &[s]);
        }
        ctx.device.destroy_pipeline(pipeline, None);
        ctx.device.destroy_framebuffer(fb, None);
        ctx.device.destroy_image_view(view0, None);
        ctx.device.destroy_image_view(view1, None);
        ctx.device.destroy_render_pass(rp, None);
        ctx.device.destroy_pipeline_layout(layout, None);
        ctx.device.destroy_shader_module(vs, None);
        ctx.device.destroy_shader_module(fs, None);
    }
    ctx.destroy_image(img0);
    ctx.destroy_image(img1);
    Ok(())
}
