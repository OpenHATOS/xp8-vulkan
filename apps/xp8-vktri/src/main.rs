//! Off-screen solid-color triangle for the private a5vk Vulkan ICD.
use std::ffi::CStr;
use std::ptr;
use ash::vk;

fn main() {
    if let Err(e) = run() {
        eprintln!("xp8-vktri: {e}");
        std::process::exit(1);
    }
}
fn run() -> Result<(), String> {
    if std::env::var_os("A5VK_ICD_PATH").is_none()
        && (std::env::var_os("VK_DRIVER_FILES").is_some() || std::env::var_os("VK_ICD_FILENAMES").is_some())
    {
        return Err("set A5VK_ICD_PATH explicitly when selecting a Vulkan ICD with loader variables".into());
    }
    let path = std::env::var("A5VK_ICD_PATH")
        .unwrap_or_else(|_| "/usr/local/lib/xp8-vulkan/libvulkan_a5vk.so".into());
    eprintln!("xp8-vktri: loading ICD {path}");
    let entry = unsafe { ash::Entry::load_from(&path) }.map_err(|e| format!("load ICD: {e:?}"))?;
    let app = vk::ApplicationInfo {
        p_application_name: b"xp8-vktri\0".as_ptr(),
        api_version: vk::API_VERSION_1_1,
        ..Default::default()
    };
    let ii = vk::InstanceCreateInfo { p_application_info: &app, ..Default::default() };
    let instance = unsafe { entry.create_instance(&ii, None) }.map_err(|e| format!("instance: {e:?}"))?;
    let physicals = unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("phys: {e:?}"))?;
    if physicals.is_empty() { return Err("no physical device".into()); }
    let physical = physicals[0];
    let prios = [1.0f32];
    let qi = vk::DeviceQueueCreateInfo { queue_family_index: 0, queue_count: 1, p_queue_priorities: prios.as_ptr(), ..Default::default() };
    let di = vk::DeviceCreateInfo { queue_create_info_count: 1, p_queue_create_infos: &qi, ..Default::default() };
    let device = unsafe { instance.create_device(physical, &di, None) }.map_err(|e| format!("device: {e:?}"))?;
    let queue = unsafe { device.get_device_queue(0, 0) };
    let mp = unsafe { instance.get_physical_device_memory_properties(physical) };
    let mem_type = (0..mp.memory_type_count).find(|&i| mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)).ok_or("no host-visible memory")?;

    const W: u32 = 64;
    const H: u32 = 64;
    let image_info = vk::ImageCreateInfo {
        image_type: vk::ImageType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: W, height: H, depth: 1 },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        ..Default::default()
    };
    let image = unsafe { device.create_image(&image_info, None) }.map_err(|e| format!("image: {e:?}"))?;
    let ireq = unsafe { device.get_image_memory_requirements(image) };
    let imem = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: ireq.size, memory_type_index: mem_type, ..Default::default() }, None) }.map_err(|e| format!("imem: {e:?}"))?;
    unsafe { device.bind_image_memory(image, imem, 0) }.map_err(|e| format!("bind image: {e:?}"))?;
    let view_info = vk::ImageViewCreateInfo {
        image, view_type: vk::ImageViewType::TYPE_2D, format: vk::Format::R8G8B8A8_UNORM,
        subresource_range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        ..Default::default()
    };
    let view = unsafe { device.create_image_view(&view_info, None) }.map_err(|e| format!("view: {e:?}"))?;

    let read_size = (W * H * 4) as u64;
    let read_buf = create_buffer(&device, read_size, vk::BufferUsageFlags::TRANSFER_DST)?;
    let read_mem = bind_memory(&device, read_buf, mem_type, &mp)?;
    let mapped = unsafe { device.map_memory(read_mem, 0, read_size, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("map: {e:?}"))?;

    let verts: [[f32; 2]; 3] = [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]];
    let vbytes: &[u8] = unsafe { std::slice::from_raw_parts(verts.as_ptr() as *const u8, std::mem::size_of_val(&verts)) };
    let vbuf = create_buffer(&device, vbytes.len() as u64, vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)?;
    let vmem = bind_memory(&device, vbuf, mem_type, &mp)?;
    let vmapped = unsafe { device.map_memory(vmem, 0, vbytes.len() as u64, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("map v: {e:?}"))?;
    unsafe { ptr::copy_nonoverlapping(vbytes.as_ptr(), vmapped as *mut u8, vbytes.len()); device.unmap_memory(vmem); }

    let att = vk::AttachmentDescription { format: vk::Format::R8G8B8A8_UNORM, samples: vk::SampleCountFlags::TYPE_1, load_op: vk::AttachmentLoadOp::CLEAR, store_op: vk::AttachmentStoreOp::STORE, stencil_load_op: vk::AttachmentLoadOp::DONT_CARE, stencil_store_op: vk::AttachmentStoreOp::DONT_CARE, initial_layout: vk::ImageLayout::UNDEFINED, final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL, ..Default::default() };
    let aref = vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL };
    let sub = vk::SubpassDescription { pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS, color_attachment_count: 1, p_color_attachments: &aref, ..Default::default() };
    let rp_info = vk::RenderPassCreateInfo { attachment_count: 1, p_attachments: &att, subpass_count: 1, p_subpasses: &sub, ..Default::default() };
    let rp = unsafe { device.create_render_pass(&rp_info, None) }.map_err(|e| format!("renderpass: {e:?}"))?;
    let fb_info = vk::FramebufferCreateInfo { render_pass: rp, attachment_count: 1, p_attachments: &view, width: W, height: H, layers: 1, ..Default::default() };
    let fb = unsafe { device.create_framebuffer(&fb_info, None) }.map_err(|e| format!("fb: {e:?}"))?;

    let vs_spv = include_bytes!("../../../drivers/a5vk/tests/fixtures/tri_solid.vert.spv");
    let fs_spv = include_bytes!("../../../drivers/a5vk/tests/fixtures/tri_solid.frag.spv");
    let make_shader = |spv: &[u8]| -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo { code_size: spv.len(), p_code: spv.as_ptr() as *const u32, ..Default::default() };
        unsafe { device.create_shader_module(&info, None) }.map_err(|e| format!("shader: {e:?}"))
    };
    let vs = make_shader(vs_spv)?;
    let fs = make_shader(fs_spv)?;
    let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::VERTEX, module: vs, p_name: entry_name.as_ptr(), ..Default::default() },
        vk::PipelineShaderStageCreateInfo { stage: vk::ShaderStageFlags::FRAGMENT, module: fs, p_name: entry_name.as_ptr(), ..Default::default() },
    ];
    let vbind = vk::VertexInputBindingDescription { binding: 0, stride: 8, input_rate: vk::VertexInputRate::VERTEX };
    let vattr = vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 0 };
    let vi = vk::PipelineVertexInputStateCreateInfo { vertex_binding_description_count: 1, p_vertex_binding_descriptions: &vbind, vertex_attribute_description_count: 1, p_vertex_attribute_descriptions: &vattr, ..Default::default() };
    let ia = vk::PipelineInputAssemblyStateCreateInfo { topology: vk::PrimitiveTopology::TRIANGLE_LIST, ..Default::default() };
    let viewport = vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 };
    let scissor = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W, height: H } };
    let vp = vk::PipelineViewportStateCreateInfo { viewport_count: 1, p_viewports: &viewport, scissor_count: 1, p_scissors: &scissor, ..Default::default() };
    let rs = vk::PipelineRasterizationStateCreateInfo { polygon_mode: vk::PolygonMode::FILL, cull_mode: vk::CullModeFlags::NONE, front_face: vk::FrontFace::COUNTER_CLOCKWISE, line_width: 1.0, ..Default::default() };
    let ms = vk::PipelineMultisampleStateCreateInfo { rasterization_samples: vk::SampleCountFlags::TYPE_1, ..Default::default() };
    let cba = vk::PipelineColorBlendAttachmentState { color_write_mask: vk::ColorComponentFlags::RGBA, ..Default::default() };
    let cb = vk::PipelineColorBlendStateCreateInfo { attachment_count: 1, p_attachments: &cba, ..Default::default() };
    let pl_info = vk::PipelineLayoutCreateInfo::default();
    let pl = unsafe { device.create_pipeline_layout(&pl_info, None) }.map_err(|e| format!("pipeline layout: {e:?}"))?;
    let pi = vk::GraphicsPipelineCreateInfo {
        stage_count: 2, p_stages: stages.as_ptr(), p_vertex_input_state: &vi, p_input_assembly_state: &ia,
        p_viewport_state: &vp, p_rasterization_state: &rs, p_multisample_state: &ms, p_color_blend_state: &cb,
        layout: pl, render_pass: rp, subpass: 0, ..Default::default()
    };
    let pipeline = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[pi], None) }.map_err(|(_, e)| format!("graphics pipeline: {e:?}"))?[0];

    let cp_info = vk::CommandPoolCreateInfo { queue_family_index: 0, ..Default::default() };
    let cp = unsafe { device.create_command_pool(&cp_info, None) }.map_err(|e| format!("cmd pool: {e:?}"))?;
    let cba_info = vk::CommandBufferAllocateInfo { command_pool: cp, level: vk::CommandBufferLevel::PRIMARY, command_buffer_count: 1, ..Default::default() };
    let cmd = unsafe { device.allocate_command_buffers(&cba_info) }.map_err(|e| format!("cmd: {e:?}"))?[0];
    let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } };
    let rpbi = vk::RenderPassBeginInfo { render_pass: rp, framebuffer: fb, render_area: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W, height: H } }, clear_value_count: 1, p_clear_values: &clear, ..Default::default() };
    let copy_region = vk::BufferImageCopy { buffer_offset: 0, buffer_row_length: 0, buffer_image_height: 0, image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }, image_offset: vk::Offset3D { x: 0, y: 0, z: 0 }, image_extent: vk::Extent3D { width: W, height: H, depth: 1 } };
    unsafe {
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("begin: {e:?}"))?;
        device.cmd_begin_render_pass(cmd, &rpbi, vk::SubpassContents::INLINE);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        device.cmd_bind_vertex_buffers(cmd, 0, &[vbuf], &[0]);
        device.cmd_draw(cmd, 3, 1, 0, 0);
        device.cmd_end_render_pass(cmd);
        device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, read_buf, &[copy_region]);
        device.end_command_buffer(cmd).map_err(|e| format!("end: {e:?}"))?;
    }
    let submit = vk::SubmitInfo { command_buffer_count: 1, p_command_buffers: &cmd, ..Default::default() };
    unsafe {
        device.queue_submit(queue, &[submit], vk::Fence::null()).map_err(|e| format!("submit: {e:?}"))?;
        device.queue_wait_idle(queue).map_err(|e| format!("wait: {e:?}"))?;
    }
    let pixels = unsafe { std::slice::from_raw_parts(mapped as *const u8, (W * H * 4) as usize) };
    let center = ((H / 2 * W + W / 2) * 4) as usize;
    let px = [pixels[center], pixels[center + 1], pixels[center + 2], pixels[center + 3]];
    println!("center pixel: {:?}", px);
    if px != [255, 0, 0, 255] { return Err(format!("unexpected center pixel: {px:?}")); }

    Ok(())
}
fn create_buffer(device: &ash::Device, size: u64, usage: vk::BufferUsageFlags) -> Result<vk::Buffer, String> {
    let info = vk::BufferCreateInfo { size, usage, sharing_mode: vk::SharingMode::EXCLUSIVE, ..Default::default() };
    unsafe { device.create_buffer(&info, None) }.map_err(|e| format!("buffer: {e:?}"))
}
fn bind_memory(device: &ash::Device, buffer: vk::Buffer, mem_type: u32, mp: &vk::PhysicalDeviceMemoryProperties) -> Result<vk::DeviceMemory, String> {
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut index = mem_type;
    for i in 0..mp.memory_type_count {
        if req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) { index = i; break; }
    }
    let mem = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo { allocation_size: req.size, memory_type_index: index, ..Default::default() }, None) }.map_err(|e| format!("mem: {e:?}"))?;
    unsafe { device.bind_buffer_memory(buffer, mem, 0) }.map_err(|e| format!("bind: {e:?}"))?;
    Ok(mem)
}
