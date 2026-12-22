//! Off-screen compute smoke test for the Rust a5vk Vulkan ICD.
//!
//! It loads `liba5vk.so` directly through its `vkGetInstanceProcAddr` (no
//! system Vulkan loader is required), dispatches a GLSL compute shader that
//! writes `gl_GlobalInvocationID.x + 1` into a storage buffer, copies the
//! result to a host-visible buffer, and checks the eight values. The
//! --private-memory case forces an indexed per-invocation scratch array.

use std::ffi::CStr;
use std::ptr;

use ash::vk;

mod texel;

fn main() {
    if let Err(err) = run() {
        eprintln!("xp8-vktest: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (private_memory, texel_buffer) = match args.as_slice() {
        [] => (false, false),
        [arg] if arg == "--private-memory" => (true, false),
        [arg] if arg == "--texel-buffer" => (false, true),
        _ => return Err("usage: xp8-vktest [--private-memory | --texel-buffer]".into()),
    };
    if std::env::var_os("A5VK_ICD_PATH").is_none()
        && (std::env::var_os("VK_DRIVER_FILES").is_some() || std::env::var_os("VK_ICD_FILENAMES").is_some())
    {
        return Err("set A5VK_ICD_PATH explicitly when selecting a Vulkan ICD with loader variables".into());
    }
    let icd_path = std::env::var("A5VK_ICD_PATH")
        .unwrap_or_else(|_| "/usr/local/lib/xp8-vulkan/libvulkan_a5vk.so".to_string());
    eprintln!("xp8-vktest: loading ICD {icd_path}");
    let entry = unsafe { ash::Entry::load_from(&icd_path) }
        .map_err(|e| format!("load {icd_path}: {e:?}"))?;

    let app_info = vk::ApplicationInfo {
        p_application_name: b"xp8-vktest\0".as_ptr(),
        application_version: vk::make_api_version(0, 1, 0, 0),
        p_engine_name: b"a5vk\0".as_ptr(),
        engine_version: vk::make_api_version(0, 1, 0, 0),
        api_version: vk::API_VERSION_1_1,
        ..Default::default()
    };
    let instance_info = vk::InstanceCreateInfo {
        p_application_info: &app_info,
        ..Default::default()
    };
    let instance = unsafe { entry.create_instance(&instance_info, None) }
        .map_err(|e| format!("create instance: {e:?}"))?;

    let physicals = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate physical devices: {e:?}"))?;
    if physicals.is_empty() {
        return Err("no physical devices".to_string());
    }
    for physical in &physicals {
        let props = unsafe { instance.get_physical_device_properties(*physical) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) };
        println!(
            "device: {:?} api={}.{}.{}",
            name,
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        );
    }
    let physical = physicals[0];
    let priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo {
        queue_family_index: 0,
        queue_count: 1,
        p_queue_priorities: priorities.as_ptr(),
        ..Default::default()
    };
    let device_info = vk::DeviceCreateInfo {
        queue_create_info_count: 1,
        p_queue_create_infos: &queue_info,
        ..Default::default()
    };
    let device = unsafe { instance.create_device(physical, &device_info, None) }
        .map_err(|e| format!("create device: {e:?}"))?;
    let queue = unsafe { device.get_device_queue(0, 0) };

    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let memory_type_index = (0..mem_props.memory_type_count)
        .find(|&i| {
            mem_props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .ok_or_else(|| "no host-visible memory type".to_string())?;

    if texel_buffer {
        let result = unsafe { texel::run(&device, queue, memory_type_index, &mem_props) };
        unsafe {
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        return result;
    }

    let bytes: vk::DeviceSize = if private_memory { 520 * 4 } else { 64 };
    let buffer_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let out_buffer = create_buffer(&device, bytes, buffer_usage)?;
    let read_buffer = create_buffer(&device, bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
    let out_memory = allocate_bind(
        &device,
        out_buffer,
        memory_type_index,
        &mem_props,
    )?;
    let read_memory = allocate_bind(
        &device,
        read_buffer,
        memory_type_index,
        &mem_props,
    )?;
    let mapped = unsafe {
        device.map_memory(read_memory, 0, bytes, vk::MemoryMapFlags::empty())
    }
    .map_err(|e| format!("map readback memory: {e:?}"))?;
    unsafe { ptr::write_bytes(mapped as *mut u8, 0, bytes as usize) };

    let expected_private = if private_memory {
        let mut data: Vec<u32> = (1..=512u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
        let indices = [0u32, 17, 255, 511];
        data.extend_from_slice(&indices);
        data.extend_from_slice(&[0xdeaddead; 4]);
        let expected = indices.iter().enumerate()
            .map(|(id, &index)| data[index as usize] ^ id as u32).collect::<Vec<_>>();
        unsafe {
            let ptr = device.map_memory(out_memory, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("map private-memory input: {e:?}"))?;
            ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast(), data.len());
            device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange {
                memory: out_memory, offset: 0, size: vk::WHOLE_SIZE, ..Default::default()
            }]).map_err(|e| format!("flush private-memory input: {e:?}"))?;
            device.unmap_memory(out_memory);
        }
        Some((data, expected))
    } else { None };

    let shader_bytes: &[u8] = if private_memory {
        include_bytes!("../private-memory.comp.spv")
    } else { include_bytes!("../compute.comp.spv") };
    let shader_info = vk::ShaderModuleCreateInfo {
        code_size: shader_bytes.len(),
        p_code: shader_bytes.as_ptr() as *const u32,
        ..Default::default()
    };
    let shader = unsafe { device.create_shader_module(&shader_info, None) }
        .map_err(|e| format!("create shader module: {e:?}"))?;

    let binding = vk::DescriptorSetLayoutBinding {
        binding: 0,
        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        p_immutable_samplers: ptr::null(),
        ..Default::default()
    };
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
        binding_count: 1,
        p_bindings: &binding,
        ..Default::default()
    };
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_layout_info, None) }
        .map_err(|e| format!("create descriptor set layout: {e:?}"))?;
    let pipeline_layout_info = vk::PipelineLayoutCreateInfo {
        set_layout_count: 1,
        p_set_layouts: &set_layout,
        ..Default::default()
    };
    let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info, None) }
        .map_err(|e| format!("create pipeline layout: {e:?}"))?;

    let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo {
        stage: vk::ShaderStageFlags::COMPUTE,
        module: shader,
        p_name: entry_name.as_ptr(),
        ..Default::default()
    };
    let pipeline_info = vk::ComputePipelineCreateInfo {
        stage,
        layout: pipeline_layout,
        ..Default::default()
    };
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    }
    .map_err(|(_, e)| format!("create compute pipeline: {e:?}"))?[0];

    let pool_info = vk::DescriptorPoolCreateInfo {
        max_sets: 1,
        pool_size_count: 1,
        p_pool_sizes: &vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
        },
        ..Default::default()
    };
    let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| format!("create descriptor pool: {e:?}"))?;
    let alloc_info = vk::DescriptorSetAllocateInfo {
        descriptor_pool,
        descriptor_set_count: 1,
        p_set_layouts: &set_layout,
        ..Default::default()
    };
    let descriptor_set = unsafe { device.allocate_descriptor_sets(&alloc_info) }
        .map_err(|e| format!("allocate descriptor set: {e:?}"))?[0];
    let buffer_info = vk::DescriptorBufferInfo {
        buffer: out_buffer,
        offset: 0,
        range: bytes,
    };
    let write = vk::WriteDescriptorSet {
        dst_set: descriptor_set,
        dst_binding: 0,
        descriptor_count: 1,
        descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
        p_buffer_info: &buffer_info,
        ..Default::default()
    };
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    let cmd_pool_info = vk::CommandPoolCreateInfo {
        queue_family_index: 0,
        ..Default::default()
    };
    let cmd_pool = unsafe { device.create_command_pool(&cmd_pool_info, None) }
        .map_err(|e| format!("create command pool: {e:?}"))?;
    let cb_info = vk::CommandBufferAllocateInfo {
        command_pool: cmd_pool,
        level: vk::CommandBufferLevel::PRIMARY,
        command_buffer_count: 1,
        ..Default::default()
    };
    let cmd = unsafe { device.allocate_command_buffers(&cb_info) }
        .map_err(|e| format!("allocate command buffer: {e:?}"))?[0];
    let begin = vk::CommandBufferBeginInfo::default();
    unsafe {
        device
            .begin_command_buffer(cmd, &begin)
            .map_err(|e| format!("begin command buffer: {e:?}"))?;
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            &[descriptor_set],
            &[],
        );
        device.cmd_dispatch(cmd, if private_memory { 1 } else { 2 }, 1, 1);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[],
        );
        device.cmd_copy_buffer(
            cmd,
            out_buffer,
            read_buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            }],
        );
        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end command buffer: {e:?}"))?;
    }

    let submit = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: &cmd,
        ..Default::default()
    };
    unsafe {
        device
            .queue_submit(queue, &[submit], vk::Fence::null())
            .map_err(|e| format!("queue submit: {e:?}"))?;
        device
            .queue_wait_idle(queue)
            .map_err(|e| format!("queue wait idle: {e:?}"))?;
    }
    let values = unsafe { std::slice::from_raw_parts(mapped as *const u32, bytes as usize / 4) };
    if let Some((input, expected)) = expected_private {
        if values[..516] != input[..516] || values[516..520] != expected {
            return Err(format!("private-memory mismatch: outputs {:?}, expected {expected:?}", &values[516..520]));
        }
        println!("private-memory result: {:?}", &values[516..520]);
    } else {
        println!("result: {:?}", &values[..8]);
        if values[..8] != [1, 2, 3, 4, 5, 6, 7, 8] {
            return Err(format!("unexpected result: {:?}", &values[..8]));
        }
    }

    unsafe {
        device.unmap_memory(read_memory);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_descriptor_pool(descriptor_pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(pipeline_layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_shader_module(shader, None);
        device.free_memory(out_memory, None);
        device.free_memory(read_memory, None);
        device.destroy_buffer(out_buffer, None);
        device.destroy_buffer(read_buffer, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}

fn create_buffer(
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Result<vk::Buffer, String> {
    let info = vk::BufferCreateInfo {
        size,
        usage,
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        ..Default::default()
    };
    unsafe { device.create_buffer(&info, None) }
        .map_err(|e| format!("create buffer: {e:?}"))
}

fn allocate_bind(
    device: &ash::Device,
    buffer: vk::Buffer,
    memory_type_index: u32,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
) -> Result<vk::DeviceMemory, String> {
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mut index = memory_type_index;
    for i in 0..mem_props.memory_type_count {
        let flags = mem_props.memory_types[i as usize].property_flags;
        if req.memory_type_bits & (1 << i) != 0
            && flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            index = i;
            break;
        }
    }
    let info = vk::MemoryAllocateInfo {
        allocation_size: req.size,
        memory_type_index: index,
        ..Default::default()
    };
    let memory = unsafe { device.allocate_memory(&info, None) }
        .map_err(|e| format!("allocate memory: {e:?}"))?;
    unsafe {
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| format!("bind buffer memory: {e:?}"))?;
    }
    Ok(memory)
}
