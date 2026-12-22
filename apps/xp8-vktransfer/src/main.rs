//! M3 phone test for the private a5vk ICD: clear, buffer/image copy, blit,
//! barriers with color/UCHE cache packets, and dynamic glyph-atlas uploads.

use ash::vk;

mod queue_event;
mod same_alloc;
mod state_diag;

fn main() {
    if let Err(err) = run() {
        eprintln!("xp8-vktransfer: {err}");
        std::process::exit(1);
    }
}

struct Ctx {
    entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    memory_type: u32,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
}

struct ImageRes {
    image: vk::Image,
    memory: vk::DeviceMemory,
}

struct BufferRes {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

fn run() -> Result<(), String> {
    if std::env::var_os("A5VK_ICD_PATH").is_none()
        && (std::env::var_os("VK_DRIVER_FILES").is_some() || std::env::var_os("VK_ICD_FILENAMES").is_some())
    {
        return Err("set A5VK_ICD_PATH explicitly when selecting a Vulkan ICD with loader variables".into());
    }
    let path = std::env::var("A5VK_ICD_PATH")
        .unwrap_or_else(|_| "/usr/local/lib/xp8-vulkan/libvulkan_a5vk.so".into());
    eprintln!("xp8-vktransfer: loading ICD {path}");
    let entry = unsafe { ash::Entry::load_from(&path) }
        .map_err(|e| format!("load ICD {path}: {e:?}"))?;
    let app_info = vk::ApplicationInfo {
        p_application_name: b"xp8-vktransfer\0".as_ptr() as *const std::ffi::c_char,
        api_version: vk::API_VERSION_1_1,
        ..Default::default()
    };
    let instance_info = vk::InstanceCreateInfo {
        p_application_info: &app_info,
        ..Default::default()
    };
    let instance = unsafe { entry.create_instance(&instance_info, None) }
        .map_err(|e| format!("instance: {e:?}"))?;
    let physicals = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("physical devices: {e:?}"))?;
    let Some(&physical) = physicals.first() else {
        return Err("no physical device".into());
    };
    let priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo {
        queue_family_index: 0,
        queue_count: 1,
        p_queue_priorities: priorities.as_ptr(),
        ..Default::default()
    };
    let extension_names = [
        ash::khr::push_descriptor::NAME.as_ptr(),
        ash::khr::draw_indirect_count::NAME.as_ptr(),
    ];
    let device_info = vk::DeviceCreateInfo {
        queue_create_info_count: 1,
        p_queue_create_infos: &queue_info,
        enabled_extension_count: extension_names.len() as u32,
        pp_enabled_extension_names: extension_names.as_ptr(),
        ..Default::default()
    };
    let device = unsafe { instance.create_device(physical, &device_info, None) }
        .map_err(|e| format!("device: {e:?}"))?;
    let queue = unsafe { device.get_device_queue(0, 0) };
    let memory_props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let memory_type = (0..memory_props.memory_type_count)
        .find(|&i| {
            memory_props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .ok_or("no host-visible memory type")?;
    let pool_info = vk::CommandPoolCreateInfo {
        queue_family_index: 0,
        ..Default::default()
    };
    let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
        .map_err(|e| format!("command pool: {e:?}"))?;
    let cmd_info = vk::CommandBufferAllocateInfo {
        command_pool,
        level: vk::CommandBufferLevel::PRIMARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    let command_buffer = unsafe { device.allocate_command_buffers(&cmd_info) }
        .map_err(|e| format!("command buffer: {e:?}"))?[0];

    let mut ctx = Ctx {
        entry,
        instance,
        device,
        queue,
        memory_type,
        command_pool,
        command_buffer,
    };
    let result = run_tests(&mut ctx);
    unsafe {
        let _ = ctx.device.queue_wait_idle(ctx.queue);
        ctx.device.destroy_command_pool(ctx.command_pool, None);
        ctx.device.destroy_device(None);
        ctx.instance.destroy_instance(None);
    }
    let _ = ctx.entry;
    result
}

impl Ctx {
    fn create_image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
    ) -> Result<ImageRes, String> {
        self.create_image_samples(format, width, height, usage, vk::SampleCountFlags::TYPE_1)
    }

    fn create_image_samples(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        usage: vk::ImageUsageFlags,
        samples: vk::SampleCountFlags,
    ) -> Result<ImageRes, String> {
        let info = vk::ImageCreateInfo {
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            ..Default::default()
        };
        let image = unsafe { self.device.create_image(&info, None) }
            .map_err(|e| format!("create image: {e:?}"))?;
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: self.memory_type,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("allocate image memory: {e:?}"))?;
        unsafe { self.device.bind_image_memory(image, memory, 0) }
            .map_err(|e| format!("bind image memory: {e:?}"))?;
        Ok(ImageRes { image, memory })
    }

    fn destroy_image(&self, image: ImageRes) {
        unsafe {
            self.device.destroy_image(image.image, None);
            self.device.free_memory(image.memory, None);
        }
    }

    fn create_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<BufferRes, String> {
        let info = vk::BufferCreateInfo {
            size,
            usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        let buffer = unsafe { self.device.create_buffer(&info, None) }
            .map_err(|e| format!("create buffer: {e:?}"))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo {
                    allocation_size: req.size,
                    memory_type_index: self.memory_type,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("allocate buffer memory: {e:?}"))?;
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("bind buffer memory: {e:?}"))?;
        Ok(BufferRes {
            buffer,
            memory,
            size,
        })
    }

    fn destroy_buffer(&self, buffer: BufferRes) {
        unsafe {
            self.device.destroy_buffer(buffer.buffer, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    fn map(&self, memory: vk::DeviceMemory, size: vk::DeviceSize) -> Result<*mut u8, String> {
        unsafe {
            self.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("map memory: {e:?}"))
        .map(|p| p as *mut u8)
    }

    fn begin(&self) -> Result<(), String> {
        unsafe {
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset command buffer: {e:?}"))?;
            self.device
                .begin_command_buffer(
                    self.command_buffer,
                    &vk::CommandBufferBeginInfo::default(),
                )
                .map_err(|e| format!("begin command buffer: {e:?}"))
        }
    }

    fn submit_end(&self) -> Result<(), String> {
        unsafe {
            self.device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end command buffer: {e:?}"))?;
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: &self.command_buffer,
                ..Default::default()
            };
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())
                .map_err(|e| format!("queue submit: {e:?}"))?;
            self.device
                .queue_wait_idle(self.queue)
                .map_err(|e| format!("queue wait: {e:?}"))
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn copy_region(
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    buffer_offset: vk::DeviceSize,
    buffer_row_length: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset,
        buffer_row_length,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D { x, y, z: 0 },
        image_extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
    }
}

fn image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier {
        src_access_mask: src_access,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: color_range(),
        ..Default::default()
    };
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

 fn run_tests(ctx: &mut Ctx) -> Result<(), String> {
    if std::env::var_os("XP8_SAMPLED_MSAA").is_some() {
        return test_sampled_msaa(ctx);
    }
    // XP8_STATE_DIAG=76|77|78|all: depth-only secondary draws (#76), mixed
    // static/dynamic viewport+scissor (#77), subpass colour attachment choice (#78).
    // XP8_SAME_ALLOC=1: same-image mip copy/blit and two images in one allocation (#81).
    if std::env::var_os("XP8_SAME_ALLOC").is_some() {
        return same_alloc::run(ctx);
    }
    // XP8_QUEUE_EVENT=1: submit waiting on a VkEvent must not block the host (#75).
    if std::env::var_os("XP8_QUEUE_EVENT").is_some() {
        return queue_event::run(ctx);
    }
    if let Some(which) = std::env::var_os("XP8_STATE_DIAG") {
        return state_diag::run(ctx, &which.to_string_lossy());
    }
    if std::env::var_os("XP8_DEPTH_DIAG").is_some() {
        return test_depth_diag(ctx);
    }
    if std::env::var_os("XP8_DEPTH_TILE_DIAG").is_some() {
        return test_depth_tile_diag(ctx);
    }
    if std::env::var_os("XP8_D24S8_DIAG").is_some() {
        return test_d24s8_diag(ctx);
    }
    // XP8_GRAPHICS_BUFFER_READS=1 (one shared SSBO GEM) or =split (one per
    // stage): VS+FS dynamic-offset SSBO reads and a conditional FS UBO read.
    if let Some(mode) = std::env::var_os("XP8_GRAPHICS_BUFFER_READS") {
        return test_graphics_buffer_reads(ctx, mode == "split");
    }
    // Diagnostics for the intermittent first-depth-draw failure:
    // XP8_ONLY_DEPTH=1 skips every other test; XP8_DEPTH_REPEAT=N repeats the
    // near-first depth test N times in this process and reports each failure.
    if std::env::var_os("XP8_ONLY_DEPTH").is_some() {
        let repeat = std::env::var("XP8_DEPTH_REPEAT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(1);
        let mut failed = 0;
        for i in 0..repeat {
            if let Err(e) = test_depth(ctx, true, true) {
                println!("depth iteration {i} FAILED: {e}");
                eprintln!("ITER {i} FAIL");
                failed += 1;
            } else {
                eprintln!("ITER {i} PASS");
            }
        }
        return if failed == 0 { Ok(()) } else { Err(format!("{failed}/{repeat} depth iterations failed")) };
    }
    test_clear_copy(ctx)?;
    test_copy_buffer_image(ctx)?;
    test_blit(ctx)?;
    test_glyph_atlas(ctx)?;
    test_msaa_resolve(ctx)?;
    for variant in [
        DrawVariant::Direct,
        DrawVariant::Indirect,
        DrawVariant::IndirectCount(1),
        DrawVariant::IndirectCount(0),
    ] {
        test_push_descriptor(ctx, variant)?;
    }
    test_depth(ctx, true, true)?;
    test_depth(ctx, true, false)?;
    test_depth(ctx, false, true)?;
    println!("all transfer/glyph/MSAA/push/depth tests passed");
    Ok(())
}

fn test_clear_copy(ctx: &mut Ctx) -> Result<(), String> {
    const W: u32 = 64;
    const H: u32 = 48;
    const LEN: usize = (W * H * 4) as usize;
    for (format, expected) in [
        (vk::Format::B8G8R8A8_UNORM, [191u8, 128, 64, 255]),
        (vk::Format::R8G8B8A8_UNORM, [64u8, 128, 191, 255]),
    ] {
        let image = ctx.create_image(
            format,
            W,
            H,
            vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let buffer = ctx.create_buffer(LEN as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let mapped = ctx.map(buffer.memory, buffer.size)?;
        ctx.begin()?;
        let clear = vk::ClearColorValue {
            float32: [0.25, 0.5, 0.75, 1.0],
        };
        unsafe {
            ctx.device.cmd_clear_color_image(
                ctx.command_buffer,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &[color_range()],
            );
        }
        image_barrier(
            &ctx.device,
            ctx.command_buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ,
        );
        let region = copy_region(0, 0, W, H, 0, 0);
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                ctx.command_buffer,
                image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer.buffer,
                &[region],
            );
        }
        ctx.submit_end()?;
        let pixels = unsafe { std::slice::from_raw_parts(mapped, LEN) };
        for (index, px) in pixels.chunks_exact(4).enumerate() {
            if px != expected {
                return Err(format!(
                    "clear/copy {format:?} pixel {index}: got {px:?}, expected {expected:?}"
                ));
            }
        }
        println!("clear_copy {format:?}: {W}x{H} pixels OK");
        ctx.destroy_buffer(buffer);
        ctx.destroy_image(image);
    }
    Ok(())
}

fn test_copy_buffer_image(ctx: &mut Ctx) -> Result<(), String> {
    const W: u32 = 96;
    const H: u32 = 64;
    const STAGE_SIZE: usize = 32768;
    let image = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let staging = ctx.create_buffer(STAGE_SIZE as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let readback = ctx.create_buffer(
        (W * H * 4) as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
    )?;
    let stage_ptr = ctx.map(staging.memory, staging.size)?;
    let read_ptr = ctx.map(readback.memory, readback.size)?;
    let stage = unsafe { std::slice::from_raw_parts_mut(stage_ptr, STAGE_SIZE) };
    stage.fill(0xAA);
    let offset = 1024usize;
    let row_length = 128u32;
    let row_bytes = (row_length * 4) as usize;
    let src_w = 64u32;
    let src_h = 32u32;
    let src_x = 8i32;
    let src_y = 4i32;
    for y in 0..src_h {
        for x in 0..src_w {
            let o = offset + y as usize * row_bytes + x as usize * 4;
            stage[o] = ((x * 3 + y * 5 + 1) & 0xff) as u8;
            stage[o + 1] = ((y * 7 + x * 2 + 3) & 0xff) as u8;
            stage[o + 2] = ((x ^ y) & 0xff) as u8;
            stage[o + 3] = 255;
        }
    }
    ctx.begin()?;
    let clear = vk::ClearColorValue {
        float32: [0.0, 0.0, 0.0, 0.0],
    };
    unsafe {
        ctx.device.cmd_clear_color_image(
            ctx.command_buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear,
            &[color_range()],
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        image.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_WRITE,
    );
    let upload = copy_region(
        src_x,
        src_y,
        src_w,
        src_h,
        offset as u64,
        row_length,
    );
    unsafe {
        ctx.device.cmd_copy_buffer_to_image(
            ctx.command_buffer,
            staging.buffer,
            image.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[upload],
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        image.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ,
    );
    let read_region = copy_region(0, 0, W, H, 0, 0);
    unsafe {
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[read_region],
        );
    }
    ctx.submit_end()?;
    let pixels = unsafe { std::slice::from_raw_parts(read_ptr, (W * H * 4) as usize) };
    for y in 0..H {
        for x in 0..W {
            let o = ((y * W + x) * 4) as usize;
            let inside = x >= src_x as u32
                && x < (src_x as u32 + src_w)
                && y >= src_y as u32
                && y < (src_y as u32 + src_h);
            if inside {
                let sx = x - src_x as u32;
                let sy = y - src_y as u32;
                let expected = [
                    ((sx * 3 + sy * 5 + 1) & 0xff) as u8,
                    ((sy * 7 + sx * 2 + 3) & 0xff) as u8,
                    ((sx ^ sy) & 0xff) as u8,
                    255,
                ];
                if pixels[o..o + 4] != expected {
                    return Err(format!(
                        "copy_buffer_to_image mismatch at ({x},{y}): got {:?}, expected {:?}",
                        &pixels[o..o + 4],
                        expected
                    ));
                }
            } else if pixels[o..o + 4] != [0, 0, 0, 0] {
                return Err(format!(
                    "copy_buffer_to_image outside region mismatch at ({x},{y}): {:?}",
                    &pixels[o..o + 4]
                ));
            }
        }
    }
    println!(
        "copy_buffer_to_image: region {src_w}x{src_h} at ({src_x},{src_y}) with row pitch {row_length} texels OK"
    );
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(staging);
    ctx.destroy_image(image);
    Ok(())
}

fn test_blit(ctx: &mut Ctx) -> Result<(), String> {
    const SW: u32 = 32;
    const SH: u32 = 32;
    const DW: u32 = 64;
    const DH: u32 = 64;
    let src = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        SW,
        SH,
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let dst = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        DW,
        DH,
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let staging = ctx.create_buffer((SW * SH * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let readback = ctx.create_buffer((DW * DH * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let stage_ptr = ctx.map(staging.memory, staging.size)?;
    let read_ptr = ctx.map(readback.memory, readback.size)?;
    let stage = unsafe { std::slice::from_raw_parts_mut(stage_ptr, (SW * SH * 4) as usize) };
    for y in 0..SH {
        for x in 0..SW {
            let o = ((y * SW + x) * 4) as usize;
            stage[o] = ((x * 5 + y * 3) & 0xff) as u8;
            stage[o + 1] = ((y * 9 + x * 2) & 0xff) as u8;
            stage[o + 2] = ((x * 7 ^ y * 11) & 0xff) as u8;
            stage[o + 3] = 255;
        }
    }
    ctx.begin()?;
    let upload = copy_region(0, 0, SW, SH, 0, 0);
    unsafe {
        ctx.device.cmd_copy_buffer_to_image(
            ctx.command_buffer,
            staging.buffer,
            src.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[upload],
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        src.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_READ,
    );
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        dst.image,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
    );
    let blit = vk::ImageBlit {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: SW as i32,
                y: SH as i32,
                z: 0,
            },
        ],
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: DW as i32,
                y: DH as i32,
                z: 0,
            },
        ],
    };
    unsafe {
        ctx.device.cmd_blit_image(
            ctx.command_buffer,
            src.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[blit],
            vk::Filter::NEAREST,
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        dst.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ,
    );
    let read_region = copy_region(0, 0, DW, DH, 0, 0);
    unsafe {
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            dst.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[read_region],
        );
    }
    ctx.submit_end()?;
    let out = unsafe { std::slice::from_raw_parts(read_ptr, (DW * DH * 4) as usize) };
    for y in 0..DH {
        for x in 0..DW {
            let sx = x / 2;
            let sy = y / 2;
            let expected = [
                ((sx * 5 + sy * 3) & 0xff) as u8,
                ((sy * 9 + sx * 2) & 0xff) as u8,
                ((sx * 7 ^ sy * 11) & 0xff) as u8,
                255,
            ];
            let o = ((y * DW + x) * 4) as usize;
            if out[o..o + 4] != expected {
                return Err(format!(
                    "blit nearest mismatch at ({x},{y}): got {:?}, expected {:?}",
                    &out[o..o + 4],
                    expected
                ));
            }
        }
    }
    println!("blit_nearest: {SW}x{SH} -> {DW}x{DH} OK");
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(staging);
    ctx.destroy_image(dst);
    ctx.destroy_image(src);
    Ok(())
}

fn glyph_pixel(frame: u32, tile: u32, x: u32, y: u32) -> [u8; 4] {
    let inside = x > 1 && x < 30 && y > 1 && y < 30 && ((x + y + frame) % 7 != 0);
    if !inside {
        return [0, 0, 0, 0];
    }
    [
        ((tile * 11 + x * 3 + frame * 17) & 0xff) as u8,
        ((tile * 7 + y * 5 + frame * 29) & 0xff) as u8,
        ((tile * 13 + (x ^ y) * 3 + frame * 5) & 0xff) as u8,
        255,
    ]
}

fn test_glyph_atlas(ctx: &mut Ctx) -> Result<(), String> {
    const ATLAS_W: u32 = 512;
    const ATLAS_H: u32 = 1024;
    const TILE: u32 = 32;
    const TILES: u32 = (ATLAS_W / TILE) * (ATLAS_H / TILE);
    const PIXELS: usize = (ATLAS_W * ATLAS_H) as usize;
    let atlas = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        ATLAS_W,
        ATLAS_H,
        vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
    )?;
    let staging = ctx.create_buffer((PIXELS * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let readback = ctx.create_buffer((PIXELS * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let stage_ptr = ctx.map(staging.memory, staging.size)?;
    let read_ptr = ctx.map(readback.memory, readback.size)?;
    let stage = unsafe { std::slice::from_raw_parts_mut(stage_ptr, PIXELS * 4) };
    let mut regions = Vec::with_capacity(TILES as usize);
    for tile in 0..TILES {
        let tx = tile % (ATLAS_W / TILE);
        let ty = tile / (ATLAS_W / TILE);
        regions.push(copy_region(
            (tx * TILE) as i32,
            (ty * TILE) as i32,
            TILE,
            TILE,
            u64::from(tile) * u64::from(TILE * TILE * 4),
            0,
        ));
    }
    for frame in 0..4u32 {
        for tile in 0..TILES {
            let base = (tile * TILE * TILE * 4) as usize;
            for ty in 0..TILE {
                for tx in 0..TILE {
                    let o = base + ((ty * TILE + tx) * 4) as usize;
                    stage[o..o + 4].copy_from_slice(&glyph_pixel(frame, tile, tx, ty));
                }
            }
        }
        ctx.begin()?;
        let old_layout = if frame == 0 {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let src_access = if frame == 0 {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::TRANSFER_READ
        };
        image_barrier(
            &ctx.device,
            ctx.command_buffer,
            atlas.image,
            old_layout,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            src_access,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                ctx.command_buffer,
                staging.buffer,
                atlas.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        // Force both the color flush and UCHE invalidation packets.
        image_barrier(
            &ctx.device,
            ctx.command_buffer,
            atlas.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ,
        );
        let read_region = copy_region(0, 0, ATLAS_W, ATLAS_H, 0, 0);
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                ctx.command_buffer,
                atlas.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[read_region],
            );
        }
        ctx.submit_end()?;
        let pixels = unsafe { std::slice::from_raw_parts(read_ptr, PIXELS * 4) };
        for y in 0..ATLAS_H {
            for x in 0..ATLAS_W {
                let tile = (y / TILE) * (ATLAS_W / TILE) + (x / TILE);
                let expected = glyph_pixel(frame, tile, x % TILE, y % TILE);
                let o = ((y * ATLAS_W + x) * 4) as usize;
                if pixels[o..o + 4] != expected {
                    return Err(format!(
                        "glyph atlas frame {frame} mismatch at ({x},{y}) tile {tile}: got {:?}, expected {:?}",
                        &pixels[o..o + 4],
                        expected
                    ));
                }
            }
        }
        println!(
            "glyph_atlas frame {frame}: {TILES} tiles / {PIXELS} pixels OK (UCHE invalidate + color flush)"
        );
    }
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(staging);
    ctx.destroy_image(atlas);
    Ok(())
}

/// A508-specific diagnostic: write distinct values to each interleaved color
/// sample in a known linear sysmem image, then read every sample using ISAMM.
fn test_sampled_msaa(ctx: &mut Ctx) -> Result<(), String> {
    let colors = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]];
    let bindings = [
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let dsl = unsafe { ctx.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) }
        .map_err(|e| format!("MSAA sample layout: {e:?}"))?;
    let layout = unsafe { ctx.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]), None) }
        .map_err(|e| format!("MSAA sample pipeline layout: {e:?}"))?;
    let code: Vec<u32> = include_bytes!("shaders/sample_msaa.comp.spv").chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())).collect();
    let shader = unsafe { ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
        .map_err(|e| format!("MSAA sample shader: {e:?}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
    let pipeline = unsafe { ctx.device.create_compute_pipelines(vk::PipelineCache::null(),
        &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)], None) }
        .map_err(|(_, e)| format!("MSAA sample pipeline: {e:?}"))?[0];
    let sampler = unsafe { ctx.device.create_sampler(&vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST).min_filter(vk::Filter::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE).address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE), None) }
        .map_err(|e| format!("MSAA sampler: {e:?}"))?;
    let pool_sizes = [
        vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 1 },
        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
    ];
    let pool = unsafe { ctx.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None) }
        .map_err(|e| format!("MSAA descriptor pool: {e:?}"))?;
    let set = unsafe { ctx.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[dsl])) }
        .map_err(|e| format!("MSAA descriptor set: {e:?}"))?[0];
    let result = ctx.create_buffer(80, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    for (count, samples) in [(2usize, vk::SampleCountFlags::TYPE_2), (4, vk::SampleCountFlags::TYPE_4)] {
        let image = ctx.create_image_samples(vk::Format::R8G8B8A8_UNORM, 16, 4,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT, samples)?;
        let view = unsafe { ctx.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image.image)
            .view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(color_range()), None) }
            .map_err(|e| format!("MSAA view: {e:?}"))?;
        ctx.begin()?;
        image_barrier(&ctx.device, ctx.command_buffer, image.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::HOST, vk::AccessFlags::empty(), vk::AccessFlags::HOST_WRITE);
        ctx.submit_end()?;
        let memory_size = unsafe { ctx.device.get_image_memory_requirements(image.image) }.size;
        let mapped = ctx.map(image.memory, memory_size)?;
        // Both widths use the A508's 256-byte pitch. Pixel (1,2) starts
        // after two full rows and one pixel of interleaved samples.
        let start = 2 * 256 + 4 * count;
        unsafe {
            std::ptr::write_bytes(mapped, 0, memory_size as usize);
            for (index, color) in colors[..count].iter().enumerate() {
                std::ptr::copy_nonoverlapping(color.as_ptr(), mapped.add(start + index * 4), 4);
            }
            ctx.device.unmap_memory(image.memory);
        }
        let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::GENERAL }];
        let buffer = [vk::DescriptorBufferInfo { buffer: result.buffer, offset: 0, range: result.size }];
        unsafe { ctx.device.update_descriptor_sets(&[
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer),
        ], &[]); }
        let ptr = ctx.map(result.memory, result.size)?;
        unsafe { std::ptr::write_bytes(ptr, 0, result.size as usize); ctx.device.unmap_memory(result.memory); }
        ctx.begin()?;
        image_barrier(&ctx.device, ctx.command_buffer, image.image, vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::HOST_WRITE, vk::AccessFlags::SHADER_READ);
        unsafe {
            ctx.device.cmd_bind_pipeline(ctx.command_buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
            ctx.device.cmd_bind_descriptor_sets(ctx.command_buffer, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            ctx.device.cmd_dispatch(ctx.command_buffer, 1, 1, 1);
        }
        ctx.submit_end()?;
        let ptr = ctx.map(result.memory, result.size)?;
        let data = unsafe { std::slice::from_raw_parts(ptr, result.size as usize) };
        let reported_count = i32::from_le_bytes(data[64..68].try_into().unwrap());
        let actual: Vec<[f32; 4]> = data[..count * 16].chunks_exact(16).map(|pixel| {
            std::array::from_fn(|c| f32::from_le_bytes(pixel[c * 4..c * 4 + 4].try_into().unwrap()))
        }).collect();
        unsafe { ctx.device.unmap_memory(result.memory); ctx.device.destroy_image_view(view, None); }
        ctx.destroy_image(image);
        let expected: Vec<[f32; 4]> = colors[..count].iter().map(|color| color.map(|c| c as f32 / 255.0)).collect();
        if reported_count != count as i32 || actual != expected {
            return Err(format!("sampled MSAA {count}x: count {reported_count}, actual {actual:?}, expected {expected:?}"));
        }
        println!("sampled MSAA {count}x: distinct sample fetches and textureSamples OK");
    }
    ctx.destroy_buffer(result);
    unsafe {
        ctx.device.destroy_descriptor_pool(pool, None);
        ctx.device.destroy_sampler(sampler, None);
        ctx.device.destroy_pipeline(pipeline, None);
        ctx.device.destroy_shader_module(shader, None);
        ctx.device.destroy_pipeline_layout(layout, None);
        ctx.device.destroy_descriptor_set_layout(dsl, None);
    }
    Ok(())
}

fn test_msaa_resolve(ctx: &mut Ctx) -> Result<(), String> {
    const W: u32 = 32;
    const H: u32 = 16;
    const LEN: usize = (W * H * 4) as usize;
    let msaa = ctx.create_image_samples(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
        vk::SampleCountFlags::TYPE_4,
    )?;
    let dst = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let readback = ctx.create_buffer(LEN as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(readback.memory, readback.size)?;
    ctx.begin()?;
    let clear = vk::ClearColorValue {
        float32: [0.25, 0.5, 0.75, 1.0],
    };
    unsafe {
        ctx.device.cmd_clear_color_image(
            ctx.command_buffer,
            msaa.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear,
            &[color_range()],
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        msaa.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_READ,
    );
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        dst.image,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
    );
    let resolve = vk::ImageResolve {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        },
    };
    unsafe {
        ctx.device.cmd_resolve_image(
            ctx.command_buffer,
            msaa.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[resolve],
        );
    }
    image_barrier(
        &ctx.device,
        ctx.command_buffer,
        dst.image,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::TRANSFER_READ,
    );
    let region = copy_region(0, 0, W, H, 0, 0);
    unsafe {
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            dst.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[region],
        );
    }
    ctx.submit_end()?;
    let pixels = unsafe { std::slice::from_raw_parts(mapped, LEN) };
    let expected = [64u8, 128, 191, 255];
    for (index, px) in pixels.chunks_exact(4).enumerate() {
        if px != expected {
            return Err(format!(
                "msaa resolve pixel {index}: got {px:?}, expected {expected:?}"
            ));
        }
    }
    println!("msaa_resolve: 4x {W}x{H} clear+resolve OK");
    ctx.destroy_buffer(readback);
    ctx.destroy_image(dst);
    ctx.destroy_image(msaa);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum DrawVariant {
    Direct,
    Indirect,
    /// `vkCmdDrawIndirectCountKHR` with this value in the count buffer and a
    /// `maxDrawCount` of 4; a count of 0 must draw nothing.
    IndirectCount(u32),
}

fn test_push_descriptor(ctx: &mut Ctx, variant: DrawVariant) -> Result<(), String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const LEN: usize = (W * H * 4) as usize;
    let image = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let view_info = vk::ImageViewCreateInfo {
        image: image.image,
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        subresource_range: color_range(),
        ..Default::default()
    };
    let view = unsafe { ctx.device.create_image_view(&view_info, None) }
        .map_err(|e| format!("push view: {e:?}"))?;
    let readback = ctx.create_buffer(LEN as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(readback.memory, readback.size)?;

    let vertices: [[f32; 6]; 3] = [
        [-0.8, -0.8, 1.0, 0.0, 0.0, 1.0],
        [0.8, -0.8, 1.0, 0.0, 0.0, 1.0],
        [0.0, 0.8, 1.0, 0.0, 0.0, 1.0],
    ];
    let vertex_bytes = unsafe {
        std::slice::from_raw_parts(
            vertices.as_ptr() as *const u8,
            std::mem::size_of_val(&vertices),
        )
    };
    let vertex_buffer = ctx.create_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    let vertex_ptr = ctx.map(vertex_buffer.memory, vertex_buffer.size)?;
    unsafe {
        std::ptr::copy_nonoverlapping(vertex_bytes.as_ptr(), vertex_ptr, vertex_bytes.len());
        ctx.device.unmap_memory(vertex_buffer.memory);
    }

    // Four VkDrawIndirectCommand entries (16 bytes each) followed by the u32
    // draw count at offset 64.
    let indirect_buffer = ctx.create_buffer(
        68,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    {
        let ptr = ctx.map(indirect_buffer.memory, indirect_buffer.size)?;
        let mut bytes = [0u8; 68];
        for i in 0..4usize {
            let cmd = &mut bytes[i * 16..i * 16 + 16];
            cmd[0..4].copy_from_slice(&3u32.to_le_bytes()); // vertexCount
            cmd[4..8].copy_from_slice(&1u32.to_le_bytes()); // instanceCount
        }
        let count = match variant {
            DrawVariant::IndirectCount(n) => n,
            _ => 4,
        };
        bytes[64..68].copy_from_slice(&count.to_le_bytes());
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            ctx.device.unmap_memory(indirect_buffer.memory);
        }
    }
    let count_ext = ash::khr::draw_indirect_count::Device::new(&ctx.instance, &ctx.device);

    let mut globals = [0u8; 32];
    globals[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    globals[4..8].copy_from_slice(&1.0f32.to_le_bytes());
    for chunk in globals[16..32].chunks_exact_mut(4) {
        chunk.copy_from_slice(&1.0f32.to_le_bytes());
    }
    let ubo = ctx.create_buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let ubo_ptr = ctx.map(ubo.memory, ubo.size)?;
    unsafe {
        std::ptr::copy_nonoverlapping(globals.as_ptr(), ubo_ptr, globals.len());
        ctx.device.unmap_memory(ubo.memory);
    }

    let make_shader = |spv: &[u8]| -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo {
            code_size: spv.len(),
            p_code: spv.as_ptr() as *const u32,
            ..Default::default()
        };
        unsafe { ctx.device.create_shader_module(&info, None) }
            .map_err(|e| format!("push shader: {e:?}"))
    };
    let vs = make_shader(include_bytes!(
        "../../../drivers/a5vk/tests/fixtures/wgpu_tri.vert.spv"
    ))?;
    let fs = make_shader(include_bytes!(
        "../../../drivers/a5vk/tests/fixtures/wgpu_tri.frag.spv"
    ))?;
    let vs_name = std::ffi::CStr::from_bytes_with_nul(b"vs_main\0").unwrap();
    let fs_name = std::ffi::CStr::from_bytes_with_nul(b"fs_main\0").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::VERTEX,
            module: vs,
            p_name: vs_name.as_ptr(),
            ..Default::default()
        },
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::FRAGMENT,
            module: fs,
            p_name: fs_name.as_ptr(),
            ..Default::default()
        },
    ];
    let dsl_binding = vk::DescriptorSetLayoutBinding {
        binding: 0,
        descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        ..Default::default()
    };
    let dsl_info = vk::DescriptorSetLayoutCreateInfo {
        flags: vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR,
        binding_count: 1,
        p_bindings: &dsl_binding,
        ..Default::default()
    };
    let dsl = unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| format!("push dsl: {e:?}"))?;
    let pl_info = vk::PipelineLayoutCreateInfo {
        set_layout_count: 1,
        p_set_layouts: &dsl,
        ..Default::default()
    };
    let pl = unsafe { ctx.device.create_pipeline_layout(&pl_info, None) }
        .map_err(|e| format!("push layout: {e:?}"))?;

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
    let aref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &aref,
        ..Default::default()
    };
    let rp_info = vk::RenderPassCreateInfo {
        attachment_count: 1,
        p_attachments: &att,
        subpass_count: 1,
        p_subpasses: &sub,
        ..Default::default()
    };
    let rp = unsafe { ctx.device.create_render_pass(&rp_info, None) }
        .map_err(|e| format!("push rp: {e:?}"))?;
    let fb_info = vk::FramebufferCreateInfo {
        render_pass: rp,
        attachment_count: 1,
        p_attachments: &view,
        width: W,
        height: H,
        layers: 1,
        ..Default::default()
    };
    let fb = unsafe { ctx.device.create_framebuffer(&fb_info, None) }
        .map_err(|e| format!("push fb: {e:?}"))?;

    let vbind = vk::VertexInputBindingDescription {
        binding: 0,
        stride: 24,
        input_rate: vk::VertexInputRate::VERTEX,
    };
    let vattrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 8,
        },
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo {
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &vbind,
        vertex_attribute_description_count: vattrs.len() as u32,
        p_vertex_attribute_descriptions: vattrs.as_ptr(),
        ..Default::default()
    };
    let ia = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: W as f32,
        height: H as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width: W, height: H },
    };
    let vp = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        p_viewports: &viewport,
        scissor_count: 1,
        p_scissors: &scissor,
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
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    let cba = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    };
    let cb = vk::PipelineColorBlendStateCreateInfo {
        attachment_count: 1,
        p_attachments: &cba,
        ..Default::default()
    };
    let pipeline_info = vk::GraphicsPipelineCreateInfo {
        stage_count: 2,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: &vi,
        p_input_assembly_state: &ia,
        p_viewport_state: &vp,
        p_rasterization_state: &rs,
        p_multisample_state: &ms,
        p_color_blend_state: &cb,
        layout: pl,
        render_pass: rp,
        subpass: 0,
        ..Default::default()
    };
    let pipeline = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    }
    .map_err(|(_, e)| format!("push pipeline: {e:?}"))?[0];

    let push = ash::khr::push_descriptor::Device::new(&ctx.instance, &ctx.device);
    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    let rpbi = vk::RenderPassBeginInfo {
        render_pass: rp,
        framebuffer: fb,
        render_area: vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: W, height: H },
        },
        clear_value_count: 1,
        p_clear_values: &clear,
        ..Default::default()
    };
    let buffer_info = vk::DescriptorBufferInfo {
        buffer: ubo.buffer,
        offset: 0,
        range: 32,
    };
    let write = vk::WriteDescriptorSet {
        dst_set: vk::DescriptorSet::null(),
        dst_binding: 0,
        descriptor_count: 1,
        descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
        p_buffer_info: &buffer_info,
        ..Default::default()
    };
    let region = copy_region(0, 0, W, H, 0, 0);
    ctx.begin()?;
    unsafe {
        ctx.device
            .cmd_begin_render_pass(ctx.command_buffer, &rpbi, vk::SubpassContents::INLINE);
        ctx.device.cmd_bind_pipeline(
            ctx.command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline,
        );
        push.cmd_push_descriptor_set(
            ctx.command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pl,
            0,
            &[write],
        );
        ctx.device
            .cmd_bind_vertex_buffers(ctx.command_buffer, 0, &[vertex_buffer.buffer], &[0]);
        match variant {
            DrawVariant::Direct => ctx.device.cmd_draw(ctx.command_buffer, 3, 1, 0, 0),
            DrawVariant::Indirect => {
                ctx.device
                    .cmd_draw_indirect(ctx.command_buffer, indirect_buffer.buffer, 0, 1, 16)
            }
            DrawVariant::IndirectCount(_) => count_ext.cmd_draw_indirect_count(
                ctx.command_buffer,
                indirect_buffer.buffer,
                0,
                indirect_buffer.buffer,
                64,
                4,
                16,
            ),
        }
        ctx.device.cmd_end_render_pass(ctx.command_buffer);
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[region],
        );
    }
    ctx.submit_end()?;
    let pixels = unsafe { std::slice::from_raw_parts(mapped, LEN) };
    let center = ((H / 2 * W + W / 2) * 4) as usize;
    let center_px = [
        pixels[center],
        pixels[center + 1],
        pixels[center + 2],
        pixels[center + 3],
    ];
    let corner_px = [pixels[0], pixels[1], pixels[2], pixels[3]];
    let expected_center = match variant {
        DrawVariant::IndirectCount(0) => [0, 0, 0, 255],
        _ => [255, 0, 0, 255],
    };
    if center_px != expected_center || corner_px != [0, 0, 0, 255] {
        return Err(format!(
            "push descriptor {variant:?} render mismatch: center {center_px:?} corner {corner_px:?}"
        ));
    }
    println!("push_descriptor: inline UBO draw {variant:?} OK (center={center_px:?})");
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(ubo);
    ctx.destroy_buffer(indirect_buffer);
    ctx.destroy_buffer(vertex_buffer);
    ctx.destroy_image(image);
    Ok(())
}

/// `XP8_GRAPHICS_BUFFER_READS=1` (shared) or `=split` diagnostic for #72/#73.
///
/// One draw whose vertex stage and fragment stage each read a read-only SSBO
/// through a different dynamic offset, plus a fragment UBO in its own GEM that
/// is read only under a flag and indexed by an SSBO value:
///
/// * vertex SSBO @ dynamic offset 256: triangle positions + tint (blue = 1)
/// * fragment SSBO @ dynamic offset 512: flag, palette index, green = 1
/// * palette UBO (separate buffer): `colors[2].r = 1`, other entries 0
///
/// Output R = palette[idx].r (0.5 if the flag read is wrong), G = fragment
/// SSBO, B = vertex SSBO; no triangle at all means the vertex SSBO read (or
/// its descriptor) failed. Shared mode binds one SSBO GEM at both offsets
/// (shared SSBO state); `split` uses one GEM per stage.
fn test_graphics_buffer_reads(ctx: &mut Ctx, split: bool) -> Result<(), String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const LEN: usize = (W * H * 4) as usize;
    const VS_OFFSET: u32 = 256;
    const FS_OFFSET: u32 = 512;
    const SSBO_SIZE: u64 = 1024;
    let f = |v: f32| v.to_le_bytes();
    let u = |v: u32| v.to_le_bytes();

    // Zero-filled so the poison regions (offset 0, and the stage not being
    // read) leave no triangle and a clear flag.
    let mut vs_bytes = vec![0u8; SSBO_SIZE as usize];
    let mut fs_bytes = vec![0u8; SSBO_SIZE as usize];
    let verts: [[f32; 4]; 3] = [
        [-0.8, -0.8, 0.0, 1.0],
        [0.8, -0.8, 0.0, 1.0],
        [0.0, 0.8, 0.0, 1.0],
    ];
    for (i, v) in verts.iter().enumerate() {
        for (j, c) in v.iter().enumerate() {
            let at = VS_OFFSET as usize + i * 16 + j * 4;
            vs_bytes[at..at + 4].copy_from_slice(&f(*c));
        }
    }
    for (j, c) in [0.0f32, 0.0, 1.0, 1.0].iter().enumerate() {
        let at = VS_OFFSET as usize + 48 + j * 4;
        vs_bytes[at..at + 4].copy_from_slice(&f(*c));
    }
    for (j, c) in [1u32, 2, 0, 0].iter().enumerate() {
        let at = FS_OFFSET as usize + j * 4;
        fs_bytes[at..at + 4].copy_from_slice(&u(*c));
    }
    for (j, c) in [0.0f32, 1.0, 0.0, 1.0].iter().enumerate() {
        let at = FS_OFFSET as usize + 16 + j * 4;
        fs_bytes[at..at + 4].copy_from_slice(&f(*c));
    }
    if !split {
        // One GEM holds both stages' data: merge the two images.
        for i in 0..SSBO_SIZE as usize {
            vs_bytes[i] |= fs_bytes[i];
        }
    }
    let mut palette = [0u8; 64];
    for i in 0..4usize {
        let r = if i == 2 { 1.0f32 } else { 0.0 };
        palette[i * 16..i * 16 + 4].copy_from_slice(&f(r));
        palette[i * 16 + 12..i * 16 + 16].copy_from_slice(&f(1.0));
    }

    let upload = |ctx: &Ctx, bytes: &[u8], usage: vk::BufferUsageFlags| -> Result<BufferRes, String> {
        let buf = ctx.create_buffer(bytes.len() as u64, usage)?;
        let ptr = ctx.map(buf.memory, buf.size)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
            ctx.device.unmap_memory(buf.memory);
        }
        Ok(buf)
    };
    let vs_ssbo = upload(ctx, &vs_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let fs_ssbo = if split {
        Some(upload(ctx, &fs_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?)
    } else {
        None
    };
    let ubo = upload(ctx, &palette, vk::BufferUsageFlags::UNIFORM_BUFFER)?;

    let image = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let view = unsafe {
        ctx.device.create_image_view(
            &vk::ImageViewCreateInfo {
                image: image.image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
                subresource_range: color_range(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads view: {e:?}"))?;
    let readback = ctx.create_buffer(LEN as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let mapped = ctx.map(readback.memory, readback.size)?;

    let make_shader = |spv: &[u8]| -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo {
            code_size: spv.len(),
            p_code: spv.as_ptr() as *const u32,
            ..Default::default()
        };
        unsafe { ctx.device.create_shader_module(&info, None) }
            .map_err(|e| format!("buffer reads shader: {e:?}"))
    };
    // glslc output is 4-byte aligned data; copy into u32 storage to be safe.
    let words = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let vs_words = words(include_bytes!("shaders/buffer_reads.vert.spv"));
    let fs_words = words(include_bytes!("shaders/buffer_reads.frag.spv"));
    let cs_words = words(include_bytes!("shaders/buffer_reads_prelude.comp.spv"));
    let cs_mod = unsafe {
        ctx.device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(&cs_words), None,
        )
    }.map_err(|e| format!("buffer reads compute prelude shader: {e:?}"))?;
    let vs_mod = unsafe {
        ctx.device.create_shader_module(
            &vk::ShaderModuleCreateInfo {
                code_size: vs_words.len() * 4,
                p_code: vs_words.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads vs: {e:?}"))?;
    let fs_mod = unsafe {
        ctx.device.create_shader_module(
            &vk::ShaderModuleCreateInfo {
                code_size: fs_words.len() * 4,
                p_code: fs_words.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads fs: {e:?}"))?;
    let _ = make_shader; // kept for symmetry with the other tests
    let entry = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::VERTEX,
            module: vs_mod,
            p_name: entry.as_ptr(),
            ..Default::default()
        },
        vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::FRAGMENT,
            module: fs_mod,
            p_name: entry.as_ptr(),
            ..Default::default()
        },
    ];

    let bindings = [
        vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 2,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            ..Default::default()
        },
    ];
    let dsl = unsafe {
        ctx.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo {
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads dsl: {e:?}"))?;
    let pl = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo {
                set_layout_count: 1,
                p_set_layouts: &dsl,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads layout: {e:?}"))?;
    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            descriptor_count: 2,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
        },
    ];
    let pool = unsafe {
        ctx.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                max_sets: 1,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads pool: {e:?}"))?;
    let set = unsafe {
        ctx.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
            ..Default::default()
        })
    }
    .map_err(|e| format!("buffer reads set: {e:?}"))?[0];
    let vs_info = vk::DescriptorBufferInfo {
        buffer: vs_ssbo.buffer,
        offset: 0,
        range: 64,
    };
    let fs_info = vk::DescriptorBufferInfo {
        buffer: fs_ssbo.as_ref().map_or(vs_ssbo.buffer, |b| b.buffer),
        offset: 0,
        range: 32,
    };
    let ubo_info = vk::DescriptorBufferInfo {
        buffer: ubo.buffer,
        offset: 0,
        range: 64,
    };
    let writes = [
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 0,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            p_buffer_info: &vs_info,
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 1,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            p_buffer_info: &fs_info,
            ..Default::default()
        },
        vk::WriteDescriptorSet {
            dst_set: set,
            dst_binding: 2,
            descriptor_count: 1,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            p_buffer_info: &ubo_info,
            ..Default::default()
        },
    ];
    unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };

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
    let aref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &aref,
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
    .map_err(|e| format!("buffer reads rp: {e:?}"))?;
    let fb = unsafe {
        ctx.device.create_framebuffer(
            &vk::FramebufferCreateInfo {
                render_pass: rp,
                attachment_count: 1,
                p_attachments: &view,
                width: W,
                height: H,
                layers: 1,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("buffer reads fb: {e:?}"))?;

    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: W as f32,
        height: H as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width: W, height: H },
    };
    let vp = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        p_viewports: &viewport,
        scissor_count: 1,
        p_scissors: &scissor,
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
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    let cba = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    };
    let cb = vk::PipelineColorBlendStateCreateInfo {
        attachment_count: 1,
        p_attachments: &cba,
        ..Default::default()
    };
    let pipeline = unsafe {
        ctx.device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo {
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vi,
                p_input_assembly_state: &ia,
                p_viewport_state: &vp,
                p_rasterization_state: &rs,
                p_multisample_state: &ms,
                p_color_blend_state: &cb,
                layout: pl,
                render_pass: rp,
                subpass: 0,
                ..Default::default()
            }],
            None,
        )
    }
    .map_err(|(_, e)| format!("buffer reads pipeline: {e:?}"))?[0];
    let compute_pipeline = unsafe {
        ctx.device.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE).module(cs_mod).name(entry))
                .layout(pl)],
            None,
        )
    }.map_err(|(_, e)| format!("buffer reads compute prelude pipeline: {e:?}"))?[0];

    let clear = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 1.0],
        },
    };
    let rpbi = vk::RenderPassBeginInfo {
        render_pass: rp,
        framebuffer: fb,
        render_area: vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: W, height: H },
        },
        clear_value_count: 1,
        p_clear_values: &clear,
        ..Default::default()
    };
    ctx.begin()?;
    unsafe {
        // Populate the compute IBO state before drawing. The marker is at
        // byte zero, disjoint from both dynamically offset graphics reads.
        ctx.device.cmd_bind_pipeline(ctx.command_buffer, vk::PipelineBindPoint::COMPUTE, compute_pipeline);
        ctx.device.cmd_bind_descriptor_sets(ctx.command_buffer, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[0, 0]);
        ctx.device.cmd_dispatch(ctx.command_buffer, 1, 1, 1);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ);
        ctx.device.cmd_pipeline_barrier(
            ctx.command_buffer, vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(), &[barrier], &[], &[],
        );
        ctx.device
            .cmd_begin_render_pass(ctx.command_buffer, &rpbi, vk::SubpassContents::INLINE);
        ctx.device.cmd_bind_pipeline(
            ctx.command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline,
        );
        ctx.device.cmd_bind_descriptor_sets(
            ctx.command_buffer,
            vk::PipelineBindPoint::GRAPHICS,
            pl,
            0,
            &[set],
            &[VS_OFFSET, FS_OFFSET],
        );
        ctx.device.cmd_draw(ctx.command_buffer, 3, 1, 0, 0);
        ctx.device.cmd_end_render_pass(ctx.command_buffer);
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            image.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback.buffer,
            &[copy_region(0, 0, W, H, 0, 0)],
        );
    }
    ctx.submit_end()?;

    let pixels = unsafe { std::slice::from_raw_parts(mapped, LEN) };
    let at = |x: u32, y: u32| -> [u8; 4] {
        let i = ((y * W + x) * 4) as usize;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };
    let center = at(W / 2, H / 2);
    let corner = at(0, 0);
    let mode = if split { "split" } else { "shared" };
    let mut problems = Vec::new();
    let marker_ptr = ctx.map(vs_ssbo.memory, vs_ssbo.size)?;
    let marker = unsafe { u32::from_le_bytes(std::slice::from_raw_parts(marker_ptr, 4).try_into().unwrap()) };
    unsafe { ctx.device.unmap_memory(vs_ssbo.memory); }
    if marker != 0x12345678 {
        problems.push(format!("compute prelude marker {marker:#x} was not written"));
    }
    if center == [0, 0, 0, 255] {
        problems.push("no triangle (vertex SSBO read or its dynamic offset failed)".to_string());
    } else {
        if center[0] == 128 {
            problems.push("R=0.5: fragment SSBO flag read as zero (wrong offset or no SSBO)".into());
        } else if center[0] != 255 {
            problems.push(format!("R={}: palette UBO dynamic index/read wrong", center[0]));
        }
        if center[1] != 255 {
            problems.push(format!("G={}: fragment SSBO value missing", center[1]));
        }
        if center[2] != 255 {
            problems.push(format!("B={}: vertex SSBO tint missing", center[2]));
        }
        if center[3] != 255 {
            problems.push(format!("A={}", center[3]));
        }
    }
    if corner != [0, 0, 0, 255] {
        problems.push(format!("corner {corner:?} is not the clear colour"));
    }

    unsafe {
        ctx.device.destroy_pipeline(pipeline, None);
        ctx.device.destroy_pipeline(compute_pipeline, None);
        ctx.device.destroy_framebuffer(fb, None);
        ctx.device.destroy_render_pass(rp, None);
        ctx.device.destroy_descriptor_pool(pool, None);
        ctx.device.destroy_pipeline_layout(pl, None);
        ctx.device.destroy_descriptor_set_layout(dsl, None);
        ctx.device.destroy_shader_module(vs_mod, None);
        ctx.device.destroy_shader_module(fs_mod, None);
        ctx.device.destroy_shader_module(cs_mod, None);
        ctx.device.destroy_image_view(view, None);
    }
    ctx.destroy_buffer(readback);
    ctx.destroy_buffer(ubo);
    if let Some(b) = fs_ssbo {
        ctx.destroy_buffer(b);
    }
    ctx.destroy_buffer(vs_ssbo);
    ctx.destroy_image(image);

    if problems.is_empty() {
        println!(
            "graphics_buffer_reads ({mode}): VS+FS dynamic-offset SSBO reads and FS UBO read OK (center={center:?})"
        );
        Ok(())
    } else {
        Err(format!(
            "graphics_buffer_reads ({mode}) mismatch: center {center:?}: {}",
            problems.join("; ")
        ))
    }
}

/// Two overlapping triangles drawn near-first then far, into a color target
/// plus a `D32_SFLOAT` depth target. With the depth test on (`LESS`) the far
/// triangle must lose where they overlap, so the center stays red and the
/// stored depth is the near value; with it off the later (far) draw wins.
/// Depth format under test: D32_SFLOAT, or D16_UNORM when XP8_DEPTH_D16 is set.
fn depth_format() -> vk::Format {
    if std::env::var_os("XP8_DEPTH_D16").is_some() {
        vk::Format::D16_UNORM
    } else {
        vk::Format::D32_SFLOAT
    }
}

fn test_depth(ctx: &mut Ctx, depth_test: bool, near_first: bool) -> Result<(), String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const NEAR: f32 = 0.25;
    const FAR: f32 = 0.75;
    let color = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let depth = ctx.create_image(
        depth_format(),
        W,
        H,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    )?;
    let color_view_info = vk::ImageViewCreateInfo {
        image: color.image,
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        subresource_range: color_range(),
        ..Default::default()
    };
    let color_view = unsafe { ctx.device.create_image_view(&color_view_info, None) }
        .map_err(|e| format!("depth color view: {e:?}"))?;
    let depth_view_info = vk::ImageViewCreateInfo {
        image: depth.image,
        view_type: vk::ImageViewType::TYPE_2D,
        format: depth_format(),
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    let depth_view = unsafe { ctx.device.create_image_view(&depth_view_info, None) }
        .map_err(|e| format!("depth view: {e:?}"))?;
    let color_readback = ctx.create_buffer((W * H * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let color_mapped = ctx.map(color_readback.memory, color_readback.size)?;

    // x, y, z, r, g, b, a
    let tri = |z: f32, rgba: [f32; 4]| -> [[f32; 7]; 3] {
        [
            [-0.8, -0.8, z, rgba[0], rgba[1], rgba[2], rgba[3]],
            [0.8, -0.8, z, rgba[0], rgba[1], rgba[2], rgba[3]],
            [0.0, 0.8, z, rgba[0], rgba[1], rgba[2], rgba[3]],
        ]
    };
    let near_tri = tri(NEAR, [1.0, 0.0, 0.0, 1.0]);
    let far_tri = tri(FAR, [0.0, 1.0, 0.0, 1.0]);
    let mut vertex_bytes = Vec::new();
    for v in near_tri.iter().chain(far_tri.iter()) {
        for f in v {
            vertex_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let vertex_buffer = ctx.create_buffer(
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    let vertex_ptr = ctx.map(vertex_buffer.memory, vertex_buffer.size)?;
    unsafe {
        std::ptr::copy_nonoverlapping(vertex_bytes.as_ptr(), vertex_ptr, vertex_bytes.len());
        ctx.device.unmap_memory(vertex_buffer.memory);
    }

    let make_shader = |spv: &[u8]| -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo {
            code_size: spv.len(),
            p_code: spv.as_ptr() as *const u32,
            ..Default::default()
        };
        unsafe { ctx.device.create_shader_module(&info, None) }
            .map_err(|e| format!("depth shader: {e:?}"))
    };
    let vs = make_shader(include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.vert.spv"))?;
    let fs = make_shader(include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.frag.spv"))?;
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
    let pl = unsafe {
        ctx.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
    }
    .map_err(|e| format!("depth layout: {e:?}"))?;

    let attachments = [
        vk::AttachmentDescription {
            format: vk::Format::R8G8B8A8_UNORM,
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ..Default::default()
        },
        vk::AttachmentDescription {
            format: depth_format(),
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ..Default::default()
        },
    ];
    let color_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let depth_ref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let sub = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &color_ref,
        p_depth_stencil_attachment: &depth_ref,
        ..Default::default()
    };
    let rp_info = vk::RenderPassCreateInfo {
        attachment_count: 2,
        p_attachments: attachments.as_ptr(),
        subpass_count: 1,
        p_subpasses: &sub,
        ..Default::default()
    };
    let rp = unsafe { ctx.device.create_render_pass(&rp_info, None) }
        .map_err(|e| format!("depth rp: {e:?}"))?;
    let views = [color_view, depth_view];
    let fb_info = vk::FramebufferCreateInfo {
        render_pass: rp,
        attachment_count: 2,
        p_attachments: views.as_ptr(),
        width: W,
        height: H,
        layers: 1,
        ..Default::default()
    };
    let fb = unsafe { ctx.device.create_framebuffer(&fb_info, None) }
        .map_err(|e| format!("depth fb: {e:?}"))?;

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
        vertex_attribute_description_count: vattrs.len() as u32,
        p_vertex_attribute_descriptions: vattrs.as_ptr(),
        ..Default::default()
    };
    let ia = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: W as f32,
        height: H as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width: W, height: H },
    };
    let vp = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        p_viewports: &viewport,
        scissor_count: 1,
        p_scissors: &scissor,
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
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    let ds = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::Bool32::from(depth_test),
        depth_write_enable: vk::Bool32::from(depth_test),
        depth_compare_op: vk::CompareOp::LESS,
        ..Default::default()
    };
    let cba = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    };
    let cbs = vk::PipelineColorBlendStateCreateInfo {
        attachment_count: 1,
        p_attachments: &cba,
        ..Default::default()
    };
    let pipeline_info = vk::GraphicsPipelineCreateInfo {
        stage_count: 2,
        p_stages: stages.as_ptr(),
        p_vertex_input_state: &vi,
        p_input_assembly_state: &ia,
        p_viewport_state: &vp,
        p_rasterization_state: &rs,
        p_multisample_state: &ms,
        p_depth_stencil_state: &ds,
        p_color_blend_state: &cbs,
        layout: pl,
        render_pass: rp,
        subpass: 0,
        ..Default::default()
    };
    let pipeline = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    }
    .map_err(|(_, e)| format!("depth pipeline: {e:?}"))?[0];

    let clears = [
        vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
        },
        vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 },
        },
    ];
    let rpbi = vk::RenderPassBeginInfo {
        render_pass: rp,
        framebuffer: fb,
        render_area: vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: W, height: H },
        },
        clear_value_count: 2,
        p_clear_values: clears.as_ptr(),
        ..Default::default()
    };
    let color_region = copy_region(0, 0, W, H, 0, 0);
    ctx.begin()?;
    unsafe {
        ctx.device
            .cmd_begin_render_pass(ctx.command_buffer, &rpbi, vk::SubpassContents::INLINE);
        ctx.device
            .cmd_bind_pipeline(ctx.command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        ctx.device
            .cmd_bind_vertex_buffers(ctx.command_buffer, 0, &[vertex_buffer.buffer], &[0]);
        // Vertices 0..3 are the near red triangle, 3..6 the far green one.
        let (first, second) = if near_first { (0, 3) } else { (3, 0) };
        ctx.device.cmd_draw(ctx.command_buffer, 3, 1, first, 0);
        if std::env::var_os("XP8_DEPTH_SINGLE").is_none() {
            ctx.device.cmd_draw(ctx.command_buffer, 3, 1, second, 0);
        }
        ctx.device.cmd_end_render_pass(ctx.command_buffer);
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            color.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            color_readback.buffer,
            &[color_region],
        );
    }
    ctx.submit_end()?;
    let pixels = unsafe { std::slice::from_raw_parts(color_mapped, (W * H * 4) as usize) };
    let center = ((H / 2 * W + W / 2) * 4) as usize;
    let center_px = [pixels[center], pixels[center + 1], pixels[center + 2], pixels[center + 3]];
    let corner_px = [pixels[0], pixels[1], pixels[2], pixels[3]];
    // With the test on the near (red) triangle wins in either draw order; with
    // it off the later draw wins, which is the far green one when near is first.
    let expect_px: [u8; 4] = if std::env::var_os("XP8_DEPTH_SINGLE").is_some() {
        // Only the first draw is issued: its colour must be visible.
        if near_first { [255, 0, 0, 255] } else { [0, 255, 0, 255] }
    } else if depth_test || !near_first {
        [255, 0, 0, 255]
    } else {
        [0, 255, 0, 255]
    };
    if center_px != expect_px || corner_px != [0, 0, 0, 255] {
        return Err(format!(
            "depth test (enabled={depth_test}, near_first={near_first}) mismatch: center {center_px:?} \
             (want {expect_px:?}), corner {corner_px:?}"
        ));
    }
    println!(
        "depth: LESS test enabled={depth_test} near_first={near_first} OK (center={center_px:?})"
    );
    ctx.destroy_buffer(color_readback);
    ctx.destroy_buffer(vertex_buffer);
    ctx.destroy_image(color);
    ctx.destroy_image(depth);
    Ok(())
}

fn test_depth_diag(ctx: &mut Ctx) -> Result<(), String> {
    const W: u32 = 32;
    const H: u32 = 32;

    let make_shader = |bytes: &[u8]| -> Result<vk::ShaderModule, String> {
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo {
            code_size: words.len() * 4,
            p_code: words.as_ptr(),
            ..Default::default()
        };
        unsafe { ctx.device.create_shader_module(&info, None) }
            .map_err(|e| format!("depth_diag shader: {e:?}"))
    };
    let plain_mod = make_shader(include_bytes!("shaders/depth_sample.comp.spv"))?;
    let shadow_mod = make_shader(include_bytes!("shaders/depth_shadow.comp.spv"))?;
    let entry = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();

    let bindings = [
        vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            ..Default::default()
        },
    ];
    let dsl = unsafe {
        ctx.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo {
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("dsl: {e:?}"))?;
    let layout = unsafe {
        ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo {
                set_layout_count: 1,
                p_set_layouts: &dsl,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("pipeline layout: {e:?}"))?;

    let make_comp_pipe = |module: vk::ShaderModule| -> Result<vk::Pipeline, String> {
        let info = vk::ComputePipelineCreateInfo {
            stage: vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::COMPUTE,
                module,
                p_name: entry.as_ptr(),
                ..Default::default()
            },
            layout,
            ..Default::default()
        };
        unsafe { ctx.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
            .map_err(|(_, e)| format!("compute pipeline: {e:?}"))
            .map(|v| v[0])
    };
    let plain_pipe = make_comp_pipe(plain_mod)?;
    let shadow_pipe = make_comp_pipe(shadow_mod)?;

    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
        },
    ];
    let dpool = unsafe {
        ctx.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                max_sets: 1,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("dpool: {e:?}"))?;
    let dset = unsafe {
        ctx.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: dpool,
            descriptor_set_count: 1,
            p_set_layouts: &dsl,
            ..Default::default()
        })
    }
    .map_err(|e| format!("dset: {e:?}"))?[0];

    let make_sampler = |compare_enable: bool| -> Result<vk::Sampler, String> {
        unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo {
                    mag_filter: vk::Filter::NEAREST,
                    min_filter: vk::Filter::NEAREST,
                    mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                    address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                    compare_enable: vk::Bool32::from(compare_enable),
                    compare_op: vk::CompareOp::LESS_OR_EQUAL,
                    min_lod: 0.0,
                    max_lod: 0.0,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("sampler: {e:?}"))
    };
    let plain_sampler = make_sampler(false)?;
    let shadow_sampler = make_sampler(true)?;

    let ssbo = ctx.create_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let ssbo_ptr = ctx.map(ssbo.memory, 16)?;

    let run_sample = |ctx: &Ctx,
                      pipe: vk::Pipeline,
                      view: vk::ImageView,
                      sampler: vk::Sampler|
     -> Result<[f32; 4], String> {
        unsafe {
            let s = std::slice::from_raw_parts_mut(ssbo_ptr as *mut f32, 4);
            s.fill(-999.0);
        }
        let img_info = vk::DescriptorImageInfo {
            sampler,
            image_view: view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let buf_info = vk::DescriptorBufferInfo {
            buffer: ssbo.buffer,
            offset: 0,
            range: 16,
        };
        let writes = [
            vk::WriteDescriptorSet {
                dst_set: dset,
                dst_binding: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                p_image_info: &img_info,
                ..Default::default()
            },
            vk::WriteDescriptorSet {
                dst_set: dset,
                dst_binding: 1,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                p_buffer_info: &buf_info,
                ..Default::default()
            },
        ];
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        ctx.begin()?;
        unsafe {
            ctx.device
                .cmd_bind_pipeline(ctx.command_buffer, vk::PipelineBindPoint::COMPUTE, pipe);
            ctx.device.cmd_bind_descriptor_sets(
                ctx.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[dset],
                &[],
            );
            ctx.device.cmd_dispatch(ctx.command_buffer, 1, 1, 1);
        }
        ctx.submit_end()?;
        let out = unsafe {
            let s = std::slice::from_raw_parts(ssbo_ptr as *const f32, 4);
            [s[0], s[1], s[2], s[3]]
        };
        Ok(out)
    };

    let dump_raw_bo = |ctx: &Ctx, label: &str, img: &ImageRes| -> Result<(), String> {
        let req = unsafe { ctx.device.get_image_memory_requirements(img.image) };
        let ptr = ctx.map(img.memory, req.size)?;
        let dwords = unsafe { std::slice::from_raw_parts(ptr as *const u32, (req.size / 4) as usize) };
        let nonzero = dwords.iter().filter(|&&w| w != 0).count();
        let head: Vec<String> = dwords.iter().take(8).map(|w| format!("0x{w:08x}")).collect();
        println!("  {label}: size={} nonzero_dwords={nonzero}/{} first8=[{}]", req.size, dwords.len(), head.join(", "));
        unsafe { ctx.device.unmap_memory(img.memory) };
        Ok(())
    };

    let depth_copy_region = vk::BufferImageCopy {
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
        image_extent: vk::Extent3D { width: W, height: H, depth: 1 },
    };

    for (fmt, name, bpp) in [
        (vk::Format::D32_SFLOAT, "D32_SFLOAT", 4usize),
        (vk::Format::D16_UNORM, "D16_UNORM", 2usize),
    ] {
        println!("=== depth_diag {name} ({W}x{H}) ===");
        let byte_len = (W as usize) * (H as usize) * bpp;
        let upload = ctx.create_buffer(byte_len as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let readback = ctx.create_buffer(byte_len as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
        let up_ptr = ctx.map(upload.memory, byte_len as u64)?;
        let rb_ptr = ctx.map(readback.memory, byte_len as u64)?;

        // Fill left half (x < 16) with 0.25, right half (x >= 16) with 0.75.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(up_ptr, byte_len);
            for y in 0..H as usize {
                for x in 0..W as usize {
                    let idx = (y * W as usize + x) * bpp;
                    if bpp == 4 {
                        let v: f32 = if x < 16 { 0.25 } else { 0.75 };
                        dst[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
                    } else {
                        let v: u16 = if x < 16 { 0x4000 } else { 0xc000 };
                        dst[idx..idx + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        // Path A: RB_2D upload (copyBufferToImage) -> raw BO + copyImageToBuffer + plain/shadow sample
        let img_a = ctx.create_image(
            fmt,
            W,
            H,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        let view_a = unsafe {
            ctx.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: img_a.image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: fmt,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("view_a: {e:?}"))?;

        ctx.begin()?;
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                ctx.command_buffer,
                upload.buffer,
                img_a.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[depth_copy_region],
            );
        }
        ctx.submit_end()?;
        dump_raw_bo(ctx, "upload_raw_bo", &img_a)?;

        // Untile roundtrip (copyImageToBuffer)
        unsafe { std::slice::from_raw_parts_mut(rb_ptr, byte_len).fill(0xaa) };
        ctx.begin()?;
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                ctx.command_buffer,
                img_a.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[depth_copy_region],
            );
        }
        match ctx.submit_end() {
            Ok(()) => {
                let src = unsafe { std::slice::from_raw_parts(up_ptr, byte_len) };
                let got = unsafe { std::slice::from_raw_parts(rb_ptr, byte_len) };
                let matches = src.chunks_exact(bpp).zip(got.chunks_exact(bpp)).filter(|(a, b)| a == b).count();
                let idx_l = (4 * W as usize + 4) * bpp;
                let idx_r = (4 * W as usize + 24) * bpp;
                if bpp == 4 {
                    let vl = f32::from_le_bytes(got[idx_l..idx_l + 4].try_into().unwrap());
                    let vr = f32::from_le_bytes(got[idx_r..idx_r + 4].try_into().unwrap());
                    println!("  upload_untile_roundtrip: matches={matches}/{} (4,4)={vl} (24,4)={vr}", W * H);
                } else {
                    let vl = u16::from_le_bytes(got[idx_l..idx_l + 2].try_into().unwrap());
                    let vr = u16::from_le_bytes(got[idx_r..idx_r + 2].try_into().unwrap());
                    println!("  upload_untile_roundtrip: matches={matches}/{} (4,4)=0x{vl:04x} (24,4)=0x{vr:04x}", W * H);
                }
            }
            Err(e) => println!("  upload_untile_roundtrip: ERR {e}"),
        }

        match run_sample(ctx, plain_pipe, view_a, plain_sampler) {
            Ok(v) => println!("  upload_plain_sample (expect [0.25,0.75,0.25,0.75]): {v:?}"),
            Err(e) => println!("  upload_plain_sample: ERR {e}"),
        }
        match run_sample(ctx, shadow_pipe, view_a, shadow_sampler) {
            Ok(v) => println!("  upload_shadow_le_0.5 (expect [0.0,1.0,0.0,1.0]): {v:?}"),
            Err(e) => println!("  upload_shadow_le_0.5: ERR {e}"),
        }

        // Path B: 3D LOAD_OP_CLEAR = 0.75 control (depth-only render pass)
        let img_b = ctx.create_image(
            fmt,
            W,
            H,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        let view_b = unsafe {
            ctx.device.create_image_view(
                &vk::ImageViewCreateInfo {
                    image: img_b.image,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: fmt,
                    subresource_range: vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("view_b: {e:?}"))?;

        let att = vk::AttachmentDescription {
            format: fmt,
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            final_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            ..Default::default()
        };
        let depth_ref = vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = vk::SubpassDescription {
            pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
            p_depth_stencil_attachment: &depth_ref,
            ..Default::default()
        };
        let rp = unsafe {
            ctx.device.create_render_pass(
                &vk::RenderPassCreateInfo {
                    attachment_count: 1,
                    p_attachments: &att,
                    subpass_count: 1,
                    p_subpasses: &subpass,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("clear3d rp: {e:?}"))?;
        let fb = unsafe {
            ctx.device.create_framebuffer(
                &vk::FramebufferCreateInfo {
                    render_pass: rp,
                    attachment_count: 1,
                    p_attachments: &view_b,
                    width: W,
                    height: H,
                    layers: 1,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("clear3d fb: {e:?}"))?;
        let clear = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth: 0.75, stencil: 0 },
        };
        ctx.begin()?;
        unsafe {
            ctx.device.cmd_begin_render_pass(
                ctx.command_buffer,
                &vk::RenderPassBeginInfo {
                    render_pass: rp,
                    framebuffer: fb,
                    render_area: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: W, height: H },
                    },
                    clear_value_count: 1,
                    p_clear_values: &clear,
                    ..Default::default()
                },
                vk::SubpassContents::INLINE,
            );
            ctx.device.cmd_end_render_pass(ctx.command_buffer);
        }
        ctx.submit_end()?;
        dump_raw_bo(ctx, "clear3d_raw_bo", &img_b)?;

        unsafe { std::slice::from_raw_parts_mut(rb_ptr, byte_len).fill(0xaa) };
        ctx.begin()?;
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                ctx.command_buffer,
                img_b.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[depth_copy_region],
            );
        }
        match ctx.submit_end() {
            Ok(()) => {
                let got = unsafe { std::slice::from_raw_parts(rb_ptr, byte_len) };
                let idx = (4 * W as usize + 4) * bpp;
                if bpp == 4 {
                    let v = f32::from_le_bytes(got[idx..idx + 4].try_into().unwrap());
                    println!("  clear3d_untile: (4,4)={v} (expect 0.75)");
                } else {
                    let v = u16::from_le_bytes(got[idx..idx + 2].try_into().unwrap());
                    println!("  clear3d_untile: (4,4)=0x{v:04x} (expect ~0xc000)");
                }
            }
            Err(e) => println!("  clear3d_untile: ERR {e}"),
        }
        match run_sample(ctx, plain_pipe, view_b, plain_sampler) {
            Ok(v) => println!("  clear3d_plain_sample (expect [0.75,..]): {v:?}"),
            Err(e) => println!("  clear3d_plain_sample: ERR {e}"),
        }
        match run_sample(ctx, shadow_pipe, view_b, shadow_sampler) {
            Ok(v) => println!("  clear3d_shadow_le_0.5 (expect [1.0,..]): {v:?}"),
            Err(e) => println!("  clear3d_shadow_le_0.5: ERR {e}"),
        }

        unsafe {
            ctx.device.destroy_framebuffer(fb, None);
            ctx.device.destroy_render_pass(rp, None);
            ctx.device.destroy_image_view(view_a, None);
            ctx.device.destroy_image_view(view_b, None);
        }
        ctx.destroy_image(img_a);
        ctx.destroy_image(img_b);
        ctx.destroy_buffer(upload);
        ctx.destroy_buffer(readback);
    }

    unsafe {
        ctx.device.destroy_sampler(plain_sampler, None);
        ctx.device.destroy_sampler(shadow_sampler, None);
        ctx.device.destroy_descriptor_pool(dpool, None);
        ctx.device.destroy_pipeline(plain_pipe, None);
        ctx.device.destroy_pipeline(shadow_pipe, None);
        ctx.device.destroy_pipeline_layout(layout, None);
        ctx.device.destroy_descriptor_set_layout(dsl, None);
        ctx.device.destroy_shader_module(plain_mod, None);
        ctx.device.destroy_shader_module(shadow_mod, None);
    }
    ctx.destroy_buffer(ssbo);
    Ok(())
}

fn test_depth_tile_diag(ctx: &mut Ctx) -> Result<(), String> {
    let out_dir = std::env::var("XP8_DEPTH_TILE_DIR").unwrap_or_else(|_| "/tmp".into());
    const DYADIC_DENOM: f32 = 16384.0;
    for (w, h) in [(64u32, 64u32), (33u32, 35u32), (128u32, 64u32), (129u32, 65u32)] {
        for (fmt, name, bpp) in [
            (vk::Format::D32_SFLOAT, "d32", 4usize),
            (vk::Format::D16_UNORM, "d16", 2usize),
        ] {
            let byte_len = (w as usize) * (h as usize) * bpp;
            let upload = ctx.create_buffer(byte_len as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
            let up_ptr = ctx.map(upload.memory, byte_len as u64)?;
            unsafe {
                let dst = std::slice::from_raw_parts_mut(up_ptr, byte_len);
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let idx = y * w as usize + x;
                        let off = idx * bpp;
                        if bpp == 4 {
                            // Exact dyadic float in (0, 1): (idx + 1) / 16384.0
                            let v = (idx + 1) as f32 / DYADIC_DENOM;
                            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        } else {
                            let v = (idx + 1) as u16;
                            dst[off..off + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            let img = ctx.create_image(
                fmt,
                w,
                h,
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )?;
            let region = vk::BufferImageCopy {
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
                image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
            };
            ctx.begin()?;
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    ctx.command_buffer,
                    upload.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            ctx.submit_end()?;
            let req = unsafe { ctx.device.get_image_memory_requirements(img.image) };
            let ptr = ctx.map(img.memory, req.size)?;
            let raw = unsafe { std::slice::from_raw_parts(ptr, req.size as usize) };
            let path = format!("{out_dir}/depth_tile_{name}_{w}x{h}.bin");
            std::fs::write(&path, raw).map_err(|e| format!("write {path}: {e}"))?;
            let mut decoded = Vec::new();
            for i in 0..16usize {
                let off = i * bpp;
                if off + bpp > raw.len() {
                    break;
                }
                let idx_1based = if bpp == 4 {
                    let f = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                    (f * DYADIC_DENOM).round() as i32
                } else {
                    u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()) as i32
                };
                if idx_1based > 0 && idx_1based <= (w * h) as i32 {
                    let idx = (idx_1based - 1) as u32;
                    decoded.push(format!("({},{})", idx % w, idx / w));
                } else {
                    decoded.push(format!("pad({idx_1based})"));
                }
            }
            println!(
                "depth_tile {name} {w}x{h}: size={} file={path} first16_xy=[{}]",
                req.size,
                decoded.join(",")
            );
            unsafe { ctx.device.unmap_memory(img.memory) };
            ctx.destroy_image(img);
            ctx.destroy_buffer(upload);
        }
    }
    Ok(())
}

fn test_d24s8_diag(ctx: &mut Ctx) -> Result<(), String> {
    const W: u32 = 32;
    const H: u32 = 32;
    const FMT: vk::Format = vk::Format::D24_UNORM_S8_UINT;
    let pixels = (W * H) as usize;

    println!("=== d24s8_diag ({W}x{H}) ===");
    let img = ctx.create_image(
        FMT,
        W,
        H,
        vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED,
    )?;

    // 1. Per-aspect upload (DEPTH left=0x400000 / right=0xc00000; STENCIL top=0x5a / bottom=0xa5)
    let depth_up = ctx.create_buffer((pixels * 4) as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let depth_rb = ctx.create_buffer((pixels * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let stencil_up = ctx.create_buffer(pixels as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let stencil_rb = ctx.create_buffer(pixels as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let d_up_ptr = ctx.map(depth_up.memory, (pixels * 4) as u64)?;
    let d_rb_ptr = ctx.map(depth_rb.memory, (pixels * 4) as u64)?;
    let s_up_ptr = ctx.map(stencil_up.memory, pixels as u64)?;
    let s_rb_ptr = ctx.map(stencil_rb.memory, pixels as u64)?;

    unsafe {
        let d_dst = std::slice::from_raw_parts_mut(d_up_ptr as *mut u32, pixels);
        let s_dst = std::slice::from_raw_parts_mut(s_up_ptr, pixels);
        for y in 0..H as usize {
            for x in 0..W as usize {
                let idx = y * W as usize + x;
                d_dst[idx] = if x < 16 { 0x0040_0000 } else { 0x00c0_0000 };
                s_dst[idx] = if y < 16 { 0x5a } else { 0xa5 };
            }
        }
    }

    let make_region = |aspect: vk::ImageAspectFlags| vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        image_extent: vk::Extent3D { width: W, height: H, depth: 1 },
    };
    let d_region = make_region(vk::ImageAspectFlags::DEPTH);
    let s_region = make_region(vk::ImageAspectFlags::STENCIL);

    ctx.begin()?;
    unsafe {
        ctx.device.cmd_copy_buffer_to_image(
            ctx.command_buffer,
            depth_up.buffer,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[d_region],
        );
        ctx.device.cmd_copy_buffer_to_image(
            ctx.command_buffer,
            stencil_up.buffer,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[s_region],
        );
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            img.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            depth_rb.buffer,
            &[d_region],
        );
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            img.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            stencil_rb.buffer,
            &[s_region],
        );
    }
    ctx.submit_end()?;

    let d_src = unsafe { std::slice::from_raw_parts(d_up_ptr as *const u32, pixels) };
    let d_got = unsafe { std::slice::from_raw_parts(d_rb_ptr as *const u32, pixels) };
    let s_src = unsafe { std::slice::from_raw_parts(s_up_ptr, pixels) };
    let s_got = unsafe { std::slice::from_raw_parts(s_rb_ptr, pixels) };
    let d_matches = d_src.iter().zip(d_got.iter()).filter(|(a, b)| (*a & 0x00ff_ffff) == (*b & 0x00ff_ffff)).count();
    let s_matches = s_src.iter().zip(s_got.iter()).filter(|(a, b)| a == b).count();
    println!(
        "  aspect_roundtrip: depth={d_matches}/{pixels} ((4,4)=0x{:06x} (24,4)=0x{:06x}) stencil={s_matches}/{pixels} ((4,4)=0x{:02x} (4,24)=0x{:02x})",
        d_got[4 * W as usize + 4] & 0x00ff_ffff,
        d_got[4 * W as usize + 24] & 0x00ff_ffff,
        s_got[4 * W as usize + 4],
        s_got[24 * W as usize + 4],
    );

    // 2. Stencil test draw against uploaded stencil (top half 0x5a == ref 0x5a -> red; bottom 0xa5 -> black)
    let color = ctx.create_image(
        vk::Format::R8G8B8A8_UNORM,
        W,
        H,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let color_rb = ctx.create_buffer((pixels * 4) as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let color_rb_ptr = ctx.map(color_rb.memory, (pixels * 4) as u64)?;
    let color_view = unsafe {
        ctx.device.create_image_view(
            &vk::ImageViewCreateInfo {
                image: color.image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
                subresource_range: color_range(),
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("d24s8 color view: {e:?}"))?;
    let ds_view = unsafe {
        ctx.device.create_image_view(
            &vk::ImageViewCreateInfo {
                image: img.image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: FMT,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("d24s8 ds view: {e:?}"))?;

    let atts = [
        vk::AttachmentDescription {
            format: vk::Format::R8G8B8A8_UNORM,
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
            initial_layout: vk::ImageLayout::UNDEFINED,
            final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ..Default::default()
        },
        vk::AttachmentDescription {
            format: FMT,
            samples: vk::SampleCountFlags::TYPE_1,
            load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::STORE,
            stencil_load_op: vk::AttachmentLoadOp::LOAD,
            stencil_store_op: vk::AttachmentStoreOp::STORE,
            initial_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            final_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            ..Default::default()
        },
    ];
    let color_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    };
    let ds_ref = vk::AttachmentReference {
        attachment: 1,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let subpass = vk::SubpassDescription {
        pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
        color_attachment_count: 1,
        p_color_attachments: &color_ref,
        p_depth_stencil_attachment: &ds_ref,
        ..Default::default()
    };
    let rp = unsafe {
        ctx.device.create_render_pass(
            &vk::RenderPassCreateInfo {
                attachment_count: 2,
                p_attachments: atts.as_ptr(),
                subpass_count: 1,
                p_subpasses: &subpass,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("d24s8 rp: {e:?}"))?;
    let fb_views = [color_view, ds_view];
    let fb = unsafe {
        ctx.device.create_framebuffer(
            &vk::FramebufferCreateInfo {
                render_pass: rp,
                attachment_count: 2,
                p_attachments: fb_views.as_ptr(),
                width: W,
                height: H,
                layers: 1,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("d24s8 fb: {e:?}"))?;

    let make_shader = |bytes: &[u8]| -> Result<vk::ShaderModule, String> {
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        unsafe {
            ctx.device.create_shader_module(
                &vk::ShaderModuleCreateInfo {
                    code_size: words.len() * 4,
                    p_code: words.as_ptr(),
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| format!("d24s8 shader: {e:?}"))
    };
    let vs = make_shader(include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.vert.spv"))?;
    let fs = make_shader(include_bytes!("../../../drivers/a5vk/tests/fixtures/depth.frag.spv"))?;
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
    // Fullscreen red triangle (xyz + rgba = 7 f32s per vertex, matching depth.vert.spv)
    let verts: [f32; 21] = [
        -1.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
         3.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0,
        -1.0,  3.0, 0.5, 1.0, 0.0, 0.0, 1.0,
    ];
    let vbuf = ctx.create_buffer(std::mem::size_of_val(&verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER)?;
    let vptr = ctx.map(vbuf.memory, std::mem::size_of_val(&verts) as u64)?;
    unsafe {
        std::ptr::copy_nonoverlapping(verts.as_ptr() as *const u8, vptr, std::mem::size_of_val(&verts));
    }
    let vbinding = vk::VertexInputBindingDescription {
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
    let vinput = vk::PipelineVertexInputStateCreateInfo {
        vertex_binding_description_count: 1,
        p_vertex_binding_descriptions: &vbinding,
        vertex_attribute_description_count: 2,
        p_vertex_attribute_descriptions: vattrs.as_ptr(),
        ..Default::default()
    };
    let iasm = vk::PipelineInputAssemblyStateCreateInfo {
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
        ..Default::default()
    };
    let vp = vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 };
    let sc = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W, height: H } };
    let vp_state = vk::PipelineViewportStateCreateInfo {
        viewport_count: 1,
        p_viewports: &vp,
        scissor_count: 1,
        p_scissors: &sc,
        ..Default::default()
    };
    let rast = vk::PipelineRasterizationStateCreateInfo {
        polygon_mode: vk::PolygonMode::FILL,
        cull_mode: vk::CullModeFlags::NONE,
        front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        line_width: 1.0,
        ..Default::default()
    };
    let msaa = vk::PipelineMultisampleStateCreateInfo {
        rasterization_samples: vk::SampleCountFlags::TYPE_1,
        ..Default::default()
    };
    let stencil_op = vk::StencilOpState {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::KEEP,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::EQUAL,
        compare_mask: 0xff,
        write_mask: 0x00,
        reference: 0x5a,
    };
    let ds_state = vk::PipelineDepthStencilStateCreateInfo {
        depth_test_enable: vk::FALSE,
        depth_write_enable: vk::FALSE,
        stencil_test_enable: vk::TRUE,
        front: stencil_op,
        back: stencil_op,
        ..Default::default()
    };
    let blend_att = vk::PipelineColorBlendAttachmentState {
        color_write_mask: vk::ColorComponentFlags::RGBA,
        ..Default::default()
    };
    let blend = vk::PipelineColorBlendStateCreateInfo {
        attachment_count: 1,
        p_attachments: &blend_att,
        ..Default::default()
    };
    let playout = unsafe { ctx.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None) }
        .map_err(|e| format!("d24s8 layout: {e:?}"))?;
    let pipe = unsafe {
        ctx.device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo {
                stage_count: 2,
                p_stages: stages.as_ptr(),
                p_vertex_input_state: &vinput,
                p_input_assembly_state: &iasm,
                p_viewport_state: &vp_state,
                p_rasterization_state: &rast,
                p_multisample_state: &msaa,
                p_depth_stencil_state: &ds_state,
                p_color_blend_state: &blend,
                layout: playout,
                render_pass: rp,
                subpass: 0,
                ..Default::default()
            }],
            None,
        )
    }
    .map_err(|(_, e)| format!("d24s8 pipe: {e:?}"))?[0];

    let clears = [
        vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
        vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
    ];
    let color_region = copy_region(0, 0, W, H, 0, 0);
    ctx.begin()?;
    unsafe {
        ctx.device.cmd_begin_render_pass(
            ctx.command_buffer,
            &vk::RenderPassBeginInfo {
                render_pass: rp,
                framebuffer: fb,
                render_area: sc,
                clear_value_count: 2,
                p_clear_values: clears.as_ptr(),
                ..Default::default()
            },
            vk::SubpassContents::INLINE,
        );
        ctx.device.cmd_bind_pipeline(ctx.command_buffer, vk::PipelineBindPoint::GRAPHICS, pipe);
        ctx.device.cmd_bind_vertex_buffers(ctx.command_buffer, 0, &[vbuf.buffer], &[0]);
        ctx.device.cmd_draw(ctx.command_buffer, 3, 1, 0, 0);
        ctx.device.cmd_end_render_pass(ctx.command_buffer);
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer,
            color.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            color_rb.buffer,
            &[color_region],
        );
    }
    ctx.submit_end()?;
    let px = unsafe { std::slice::from_raw_parts(color_rb_ptr, pixels * 4) };
    let top_i = (4 * W as usize + 4) * 4;
    let bot_i = (24 * W as usize + 4) * 4;
    let top_px = [px[top_i], px[top_i + 1], px[top_i + 2], px[top_i + 3]];
    let bot_px = [px[bot_i], px[bot_i + 1], px[bot_i + 2], px[bot_i + 3]];
    println!(
        "  stencil_draw (ref=0x5a EQUAL): top(4,4)={top_px:?} (expect [255,0,0,255]) bot(4,24)={bot_px:?} (expect [0,0,0,255])"
    );

    unsafe {
        ctx.device.destroy_pipeline(pipe, None);
        ctx.device.destroy_pipeline_layout(playout, None);
        ctx.device.destroy_shader_module(vs, None);
        ctx.device.destroy_shader_module(fs, None);
        ctx.device.destroy_framebuffer(fb, None);
        ctx.device.destroy_render_pass(rp, None);
        ctx.device.destroy_image_view(color_view, None);
        ctx.device.destroy_image_view(ds_view, None);
    }
    ctx.destroy_buffer(vbuf);
    ctx.destroy_buffer(color_rb);
    ctx.destroy_image(color);
    ctx.destroy_buffer(depth_up);
    ctx.destroy_buffer(depth_rb);
    ctx.destroy_buffer(stencil_up);
    ctx.destroy_buffer(stencil_rb);
    ctx.destroy_image(img);
    if d_matches != pixels || s_matches != pixels || top_px != [255, 0, 0, 255] || bot_px != [0, 0, 0, 255] {
        return Err("d24s8_diag mismatch".into());
    }
    println!("d24s8_diag OK");
    Ok(())
}
