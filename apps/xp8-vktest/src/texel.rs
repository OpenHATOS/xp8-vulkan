//! Check typed buffer fetch, storage, and GETBUF size with real GPU readback.
use ash::vk;

const VIEW_OFFSET: u64 = 64;
const RESULT_BYTES: u64 = 128;

pub unsafe fn run(
    device: &ash::Device,
    queue: vk::Queue,
    memory_type_index: u32,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
) -> Result<(), String> {
    let elements = match std::env::var("XP8_TEXEL_ELEMENTS") {
        Ok(value) => value.parse::<u64>().map_err(|_| "invalid XP8_TEXEL_ELEMENTS")?,
        Err(_) => 65536,
    };
    if !(3..=65536).contains(&elements) {
        return Err("XP8_TEXEL_ELEMENTS must be in 3..=65536".into());
    }
    let view_bytes = elements * 4;
    let buffer_bytes = (VIEW_OFFSET + view_bytes).max(192);
    let input = super::create_buffer(device, buffer_bytes, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER)?;
    let storage = super::create_buffer(device, buffer_bytes, vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER)?;
    let result = super::create_buffer(device, RESULT_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let input_mem = super::allocate_bind(device, input, memory_type_index, mem_props)?;
    let storage_mem = super::allocate_bind(device, storage, memory_type_index, mem_props)?;
    let result_mem = super::allocate_bind(device, result, memory_type_index, mem_props)?;

    let input_pixel = [0u8, 128, 255, 255];
    let data = device.map_memory(input_mem, 0, buffer_bytes, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("map texel input: {e:?}"))?.cast::<u8>();
    std::ptr::write_bytes(data, 0x7b, buffer_bytes as usize);
    std::ptr::copy_nonoverlapping(input_pixel.as_ptr(), data.add(VIEW_OFFSET as usize + 4), 4);
    device.flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
        .memory(input_mem).size(vk::WHOLE_SIZE)])
        .map_err(|e| format!("flush texel input: {e:?}"))?;
    println!("input before submit: {:?}", probe_bytes(data));
    device.unmap_memory(input_mem);

    let create_view = |buffer| {
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer).format(vk::Format::R8G8B8A8_UNORM)
            .offset(VIEW_OFFSET).range(view_bytes);
        device.create_buffer_view(&info, None).map_err(|e| format!("create texel view: {e:?}"))
    };
    let input_view = create_view(input)?;
    let storage_view = create_view(storage)?;
    let types = [
        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        vk::DescriptorType::STORAGE_BUFFER,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    ];
    let bindings = types.iter().enumerate().map(|(index, &ty)| {
        vk::DescriptorSetLayoutBinding::default().binding(index as u32)
            .descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
    }).collect::<Vec<_>>();
    let set_layout = device.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None,
    ).map_err(|e| format!("texel descriptor layout: {e:?}"))?;
    let layouts = [set_layout];
    let pipeline_layout = device.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None,
    ).map_err(|e| format!("texel pipeline layout: {e:?}"))?;
    let pool_sizes = types.map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: 1 });
    let pool = device.create_descriptor_pool(
        &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None,
    ).map_err(|e| format!("texel descriptor pool: {e:?}"))?;
    let set = device.allocate_descriptor_sets(
        &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
    ).map_err(|e| format!("texel descriptor set: {e:?}"))?[0];
    let storage_views = [storage_view];
    let input_views = [input_view];
    let result_info = [vk::DescriptorBufferInfo::default().buffer(result).range(RESULT_BYTES)];
    let writes = [
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0)
            .descriptor_type(types[0]).texel_buffer_view(&storage_views),
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1)
            .descriptor_type(types[1]).buffer_info(&result_info),
        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2)
            .descriptor_type(types[2]).texel_buffer_view(&input_views),
    ];
    device.update_descriptor_sets(&writes, &[]);

    let bytes = include_bytes!("../../../drivers/a5vk/tests/fixtures/storage-texel-buffer.comp.spv");
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
        .map_err(|e| format!("read texel shader: {e}"))?;
    let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        .map_err(|e| format!("texel shader module: {e:?}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader).name(c"main");
    let pipeline_info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout);
    let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        .map_err(|(_, e)| format!("texel pipeline: {e:?}"))?[0];
    let cmd_pool = device.create_command_pool(
        &vk::CommandPoolCreateInfo::default().queue_family_index(0), None,
    ).map_err(|e| format!("texel command pool: {e:?}"))?;
    let cmd = device.allocate_command_buffers(
        &vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
    ).map_err(|e| format!("texel command buffer: {e:?}"))?[0];

    device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
        .map_err(|e| format!("begin texel command: {e:?}"))?;
    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
    device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, &[set], &[]);
    device.cmd_dispatch(cmd, 1, 1, 1);
    device.end_command_buffer(cmd).map_err(|e| format!("end texel command: {e:?}"))?;
    device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null())
        .map_err(|e| format!("submit texel compute: {e:?}"))?;
    device.queue_wait_idle(queue).map_err(|e| format!("wait texel compute: {e:?}"))?;

    let result_map = device.map_memory(result_mem, 0, RESULT_BYTES, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("map texel result: {e:?}"))?.cast::<u32>();
    let storage_map = device.map_memory(storage_mem, 0, buffer_bytes, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("map storage texels: {e:?}"))?.cast::<u8>();
    device.invalidate_mapped_memory_ranges(&[
        vk::MappedMemoryRange::default().memory(result_mem).size(vk::WHOLE_SIZE),
        vk::MappedMemoryRange::default().memory(storage_mem).size(vk::WHOLE_SIZE),
    ]).map_err(|e| format!("invalidate texel result: {e:?}"))?;
    let result_words = std::slice::from_raw_parts(result_map, 26);
    let values: Vec<[f32; 4]> = result_words[..24].chunks_exact(4)
        .map(|words| std::array::from_fn(|i| f32::from_bits(words[i])))
        .collect();
    let sizes = [result_words[24], result_words[25]];
    let stored0 = std::slice::from_raw_parts(storage_map.add(VIEW_OFFSET as usize), 4).to_vec();
    let stored1 = std::slice::from_raw_parts(storage_map.add(VIEW_OFFSET as usize + 4), 4).to_vec();
    let stored_last = std::slice::from_raw_parts(storage_map.add((VIEW_OFFSET + view_bytes - 4) as usize), 4).to_vec();
    let input_after = device.map_memory(input_mem, 0, buffer_bytes, vk::MemoryMapFlags::empty())
        .map_err(|e| format!("map input again: {e:?}"))?.cast::<u8>();
    device.invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
        .memory(input_mem).size(vk::WHOLE_SIZE)])
        .map_err(|e| format!("invalidate input: {e:?}"))?;
    println!("input after submit: {:?}", probe_bytes(input_after));
    println!("storage after submit: {:?}", probe_bytes(storage_map));
    device.unmap_memory(input_mem);
    let second = [0.0, 128.0 / 255.0, 1.0, 1.0];
    let expected = [
        [123.0 / 255.0; 4], second, [1.0, 64.0 / 255.0, 128.0 / 255.0, 1.0], second,
        [123.0 / 255.0; 4], [64.0 / 255.0, 1.0, 191.0 / 255.0, 1.0],
    ];
    let correct = values.iter().zip(expected).all(|(actual, want)|
        actual.iter().zip(want).all(|(component, expected)| (component - expected).abs() < 0.002))
        && sizes == [elements as u32; 2] && stored0 == [255, 64, 128, 255] && stored1 == input_pixel && stored_last == [64, 255, 191, 255];

    device.unmap_memory(result_mem);
    device.unmap_memory(storage_mem);
    device.destroy_command_pool(cmd_pool, None);
    device.destroy_pipeline(pipeline, None);
    device.destroy_shader_module(shader, None);
    device.destroy_descriptor_pool(pool, None);
    device.destroy_pipeline_layout(pipeline_layout, None);
    device.destroy_descriptor_set_layout(set_layout, None);
    device.destroy_buffer_view(input_view, None);
    device.destroy_buffer_view(storage_view, None);
    for (buffer, memory) in [(input, input_mem), (storage, storage_mem), (result, result_mem)] {
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
    }
    println!("texel fetched0/fetched1/loaded0/loaded1/fetched_last/loaded_last: {values:?}, sizes: {sizes:?}, stored0: {stored0:?}, stored1: {stored1:?}, stored_last: {stored_last:?}");
    if !correct {
        return Err(format!("expected {expected:?}, sizes {elements}, stored0 [255, 64, 128, 255], stored1 {input_pixel:?}, stored_last [64, 255, 191, 255]"));
    }
    Ok(())
}


unsafe fn probe_bytes(base: *const u8) -> Vec<(usize, [u8; 4])> {
    [0, 4, 64, 68, 128, 132].into_iter().map(|offset| {
        let mut pixel = [0; 4];
        std::ptr::copy_nonoverlapping(base.add(offset), pixel.as_mut_ptr(), 4);
        (offset, pixel)
    }).collect()
}
