use a5vk::compiler::{compile_spirv, CompiledShader, compile_spirv_entry, compile_spirv_specialized, BindingKind, RawBindingMap, Stage};
use a5vk::compute::{emit_compute, emit_compute_with_storage_images, emit_compute_with_textures, emit_compute_with_descriptors, ComputeJob, SsboBinding, StorageImageBinding, StorageImageFormat, UboData, UboUpload};
use a5vk::graphics::{
    emit_graphics, BoundVertexBuffer, ColorFormat, DrawParameters, GraphicsJob, Scissor,
    VertexAttribute, VertexFormat, Viewport,
};

#[test]
fn compiles_storage_texel_formats_across_element_sizes() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..8).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 1, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(include_bytes!("fixtures/storage-texel-formats.comp.spv"),
        Stage::Compute, &bindings).expect("subword, packed and multiword storage texels");
    assert_eq!(shader.num_ssbos, 8);
    assert_eq!(shader.images.dims_mask, 0);
}

#[test]
fn compiles_r32_storage_texels_through_untyped_buffer_path() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..3).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 1, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(include_bytes!("fixtures/storage-texel-r32.comp.spv"),
        Stage::Compute, &bindings).expect("R32 storage texel buffers and atomics");
    assert_eq!(shader.num_ssbos, 3);
    assert_eq!(shader.images.dims_mask, 0);
}

#[test]
fn compiles_signed_and_float_storage_image_formats() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 3, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 1, kind: 3, sampler_slot: 0 },
    ];
    let shader = compile_spirv(include_bytes!("fixtures/storage-image-r32i-r32f.comp.spv"),
        Stage::Compute, &bindings).expect("signed and float storage images");
    assert_eq!(shader.images.dims_mask, 3);
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &[],
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let images = [
        StorageImageBinding {slot: 0, format: StorageImageFormat::R32Sint, addr: 0x4000,
            width: 16, height: 8, depth: 1, pitch: 256, layer_pitch: 2048, texture: None},
        StorageImageBinding {slot: 1, format: StorageImageFormat::R32Sfloat, addr: 0x5000,
            width: 16, height: 8, depth: 1, pitch: 256, layer_pitch: 2048, texture: None},
    ];
    let stream = emit_compute_with_storage_images(&job, [0; 3], 0, &images).unwrap();
    assert!(stream.dwords.contains(&((0x4c << 8) | (16 << 16))));
    assert!(stream.dwords.contains(&((0x4a << 8) | (16 << 16))));
}

#[test]
fn implicit_lod_requires_fragment_quad_helpers() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let binding = RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 5, sampler_slot: 0 };
    let shader = compile_spirv(
        include_bytes!("fixtures/implicit-lod.frag.spv"), Stage::Fragment, &[binding],
    ).expect("implicit LOD fragment shader should compile");
    assert!(shader.need_pixlod, "implicit derivatives need fragment helper lanes");
}

#[test]
fn lowers_push_constants_to_the_reserved_ubo() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let push = RawBindingMap {
        set: a5vk::compiler::PUSH_CONSTANT_SET,
        binding: a5vk::compiler::PUSH_CONSTANT_BINDING,
        flat_slot: 0, kind: 0, sampler_slot: 0,
    };
    let frag = include_bytes!("fixtures/push-constants.frag.spv");
    let shader = compile_spirv(frag, Stage::Fragment, &[push]).expect("fragment push constants");
    assert!(shader.ubo_ranges.iter().any(|range| range.block == 0));
    assert!(compile_spirv(frag, Stage::Fragment, &[]).is_err());
    let bindings = [
        push,
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 },
    ];
    let shader = compile_spirv(
        include_bytes!("fixtures/push-constants.comp.spv"), Stage::Compute, &bindings,
    ).expect("dynamic compute push constants");
    assert_eq!(shader.num_ssbos, 1);
    assert!(shader.num_ubos > 0 || shader.ubo_ranges.iter().any(|r| r.block == 0));
}

#[test]
fn graphics_storage_reads_use_reserved_ubo_pointers() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 17, kind: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 18, kind: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 2, flat_slot: 0, kind: 0, sampler_slot: 0 },
    ];
    let vs_spirv = include_bytes!("../../../apps/xp8-vktransfer/src/shaders/buffer_reads.vert.spv");
    let fs_spirv = include_bytes!("../../../apps/xp8-vktransfer/src/shaders/buffer_reads.frag.spv");
    let vs = compile_spirv(vs_spirv, Stage::Vertex, &bindings).expect("vertex storage reads");
    let fs = compile_spirv(fs_spirv, Stage::Fragment, &bindings).expect("fragment storage reads");
    for (shader, slot) in [(&vs, 17), (&fs, 18)] {
        assert_eq!(shader.num_ssbos, 0);
        assert!(!shader.has_ssbo);
        assert_eq!(shader.num_ubos, slot + 1);
        assert!(shader.ubo_ptrs_size_vec4 * 2 >= shader.num_ubos);
        assert!(shader.ubo_ptrs_offset_vec4 + shader.ubo_ptrs_size_vec4 <= shader.constlen);
        assert!(shader.ubo_ranges.iter().any(|range| range.block == slot));
    }
    assert!(!fs.ubo_ranges.iter().any(|range| range.block == 0));
    let native_ibo = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    assert!(compile_spirv(vs_spirv, Stage::Vertex, &native_ibo).is_err());
}

#[test]
fn compiles_multisample_fetch_and_cube_array_sampling() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 5, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 1, kind: 5, sampler_slot: 1 },
        RawBindingMap { set: 0, binding: 2, flat_slot: 0, kind: 1, sampler_slot: 0 },
    ];
    let shader = compile_spirv(include_bytes!("fixtures/sampled-msaa-cube-array.comp.spv"),
        Stage::Compute, &bindings).expect("A5xx multisample fetch and cube-array sampling");
    assert_eq!(shader.num_textures, 2);
    assert_eq!(shader.num_ssbos, 1);
}

#[test]
fn compiles_compute_sampler_tables_for_sampled_dimensions() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let mut bindings: Vec<_> = (0..4).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 5, sampler_slot: slot,
    }).collect();
    bindings.push(RawBindingMap { set: 0, binding: 4, flat_slot: 0, kind: 1, sampler_slot: 0 });
    let shader = compile_spirv(
        include_bytes!("fixtures/sampled-dimensions.comp.spv"), Stage::Compute, &bindings,
    ).expect("compute sampling should compile");
    assert_eq!(shader.num_textures, 4);
    assert_eq!(shader.num_samplers, 4);
    let ssbos = [SsboBinding { addr: 0x1000, size: 64 }];
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &ssbos,
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let stream = emit_compute_with_descriptors(&job, [0; 3], 0, &[], &[[0; 12]; 4], &[[0; 4]; 4]).unwrap();
    let sampler_header = (5 << 18) | (4 << 22);
    assert!(stream.dwords.windows(3).any(|words| words == [sampler_header, 0, 0]));
}

#[test]
fn compiles_uniform_texel_buffer_fetch_and_size() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 2, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 0, kind: 1, sampler_slot: 0 },
    ];
    let shader = compile_spirv(
        include_bytes!("fixtures/texel-buffer.comp.spv"), Stage::Compute, &bindings,
    ).expect("uniform texel buffer fetch and size should compile");
    assert_eq!(shader.num_textures, 1);
    assert_eq!(shader.num_ssbos, 1);
}

#[test]
fn compiles_storage_texel_buffer_load_store_and_size() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 1, kind: 1, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 2, flat_slot: 0, kind: 2, sampler_slot: 0 },
    ];
    let shader = compile_spirv(
        include_bytes!("fixtures/storage-texel-buffer.comp.spv"), Stage::Compute, &bindings,
    ).expect("storage texel buffer should compile");
    assert_eq!(shader.num_ssbos, 2);
    assert_eq!(shader.images.dims_mask, 0);
    assert_eq!(shader.images.texture_mask, 0);
    assert_eq!(shader.num_textures, 1);
    let ssbos = [
        SsboBinding { addr: 0x4000, size: 65536 * 4 },
        SsboBinding { addr: 0x1000, size: 128 },
    ];
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &ssbos,
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let stream = emit_compute_with_textures(&job, [0; 3], 0, &[], &[[0; 12]]).unwrap();
    assert!(stream.dwords.windows(2).any(|pair| pair == [0, 4]));
    assert!(stream.dwords.contains(&0x4000));
}

#[test]
fn compiles_and_emits_typed_r32ui_storage_image() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 0, kind: 3, sampler_slot: 0 },
    ];
    let spirv = include_bytes!("fixtures/storage-image.comp.spv");
    let shader = compile_spirv(spirv, Stage::Compute, &bindings)
        .expect("typed R32_UINT image load/store/atomic should compile");
    assert_eq!(shader.num_ssbos, 1);
    assert_eq!(shader.images.dims_mask, 1);
    assert!(shader.images.dims_size_vec4 >= 1);
    assert!(shader.has_ssbo);
    assert!(compile_spirv(spirv, Stage::Compute, &bindings[..1]).is_err());
    let ssbos = [SsboBinding { addr: 0x1000, size: 64 }];
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &ssbos,
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let images = [StorageImageBinding {
        slot: 0, format: StorageImageFormat::R32Uint, addr: 0x4000, width: 16, height: 8, depth: 1,
        pitch: 256, layer_pitch: 2048, texture: None,
    }];
    let stream = emit_compute_with_storage_images(&job, [0; 3], 0, &images).unwrap();
    assert!(stream.dwords.contains(&((0x4b << 8) | (16 << 16))));
    assert!(stream.dwords.contains(&0x4000));
    assert!(stream.dwords.windows(3).any(|words| words == [4, 256, 2048]));
    assert!(emit_compute(&job).is_err());

    let size_shader = compile_spirv(
        include_bytes!("fixtures/storage-image-size.comp.spv"), Stage::Compute, &bindings,
    ).expect("imageSize should compile");
    assert_eq!(size_shader.images.texture_mask, 1);
    assert!(size_shader.images.texture_slots[0] < 32);
    let size_job = ComputeJob { shader: &size_shader, ..job };
    let size_images = [StorageImageBinding { texture: Some([0; 12]), ..images[0].clone() }];
    let stream = emit_compute_with_storage_images(&size_job, [0; 3], 0, &size_images).unwrap();
    let texture_header = size_shader.images.texture_slots[0] | (0x5 << 18) | (1 << 22);
    assert!(stream.dwords.contains(&texture_header));
}

#[test]
fn compiles_distinct_slots_for_static_ssbo_array_elements() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let shader = compile_spirv(include_bytes!("fixtures/ssbo-array.comp.spv"), Stage::Compute, &bindings)
        .expect("static SSBO array elements should compile");
    assert_eq!(shader.num_ssbos, 2);
    assert!(shader.has_ssbo);
}

#[test]
fn retains_ubo_pointer_for_loads_inside_loops() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 0, kind: 1, sampler_slot: 0 },
    ];
    let shader = compile_spirv(
        include_bytes!("fixtures/conditional-ubo.comp.spv"),
        Stage::Compute,
        &bindings,
    ).expect("conditional UBO load should compile");
    assert_eq!(shader.num_ubos, 1);
    assert!(shader.ubo_ptrs_size_vec4 >= 1);
    assert!(shader.driver_params_size_vec4 > 0);
    assert!(shader.ubo_ptrs_offset_vec4 >= shader.driver_params_offset_vec4 + shader.driver_params_size_vec4
        || shader.driver_params_offset_vec4 >= shader.ubo_ptrs_offset_vec4 + shader.ubo_ptrs_size_vec4);
}

#[test]
fn specializes_workgroup_dimensions() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let spirv = include_bytes!("fixtures/specialized-local-size.comp.spv");
    assert_eq!(compile_spirv(spirv, Stage::Compute, &bindings).unwrap().workgroup_size, [1, 1, 1]);
    for (id, value, expected) in [(0, 1024, [1024, 1, 1]), (1, 1024, [1, 1024, 1]), (2, 64, [1, 1, 64])] {
        let shader = compile_spirv_specialized(spirv, Stage::Compute, &bindings, "main", &[id, 4, value, 0], false)
            .expect("specialized workgroup shader should compile");
        assert_eq!(shader.workgroup_size, expected);
    }
}

#[test]
fn localizes_initialized_private_globals_after_inlining() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap {
        set: 0,
        binding: 1,
        flat_slot: 0,
        kind: 1,
        sampler_slot: 0,
    }];
    let shader = compile_spirv(
        include_bytes!("fixtures/private-global.comp.spv"),
        Stage::Compute,
        &bindings,
    )
    .expect("private global shared by inlined helpers should compile");
    assert_eq!(shader.workgroup_size, [1, 1, 1]);
    assert!(shader.has_ssbo);
    assert!(!shader.code.is_empty());
}

#[test]
fn lowers_workgroup_shared_atomics_and_barriers() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let binding = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let spirv = include_bytes!("fixtures/shared-atomic.comp.spv");
    let shader = compile_spirv(spirv, Stage::Compute, &binding)
        .expect("workgroup atomic and barrier shader should compile");
    assert_eq!(shader.workgroup_size, [3, 1, 1]);
    assert!(shader.shared_size >= 4);
    assert!(shader.has_ssbo);
    assert!(!shader.code.is_empty());
    assert!(compile_spirv(spirv, Stage::Compute, &[]).is_err());
}

#[test]
fn a_subgroup_is_one_invocation() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let binding = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let compile = |spirv: &[u8]| compile_spirv(spirv, Stage::Compute, &binding).unwrap();
    let subgroups = compile(include_bytes!("fixtures/subgroup-basic.comp.spv"));
    let expected = compile(include_bytes!("fixtures/subgroup-basic-expected.comp.spv"));
    assert_eq!(subgroups.workgroup_size, [4, 3, 2]);
    // The registers of two constants can differ. The high word of an
    // instruction has its category and operation.
    let operations = |shader: &CompiledShader| {
        shader.code.chunks_exact(2).map(|words| words[1] >> 20).collect::<Vec<_>>()
    };
    assert_eq!(operations(&subgroups), operations(&expected));
}

/// ir3 ends the process if one of these gets to its instruction selection.
#[test]
fn operations_that_the_hardware_does_not_have_are_lowered() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = |binding, flat_slot, kind| RawBindingMap { set: 0, binding, flat_slot, kind, sampler_slot: flat_slot };
    compile_spirv(include_bytes!("fixtures/frexp.vert.spv"), Stage::Vertex, &[]).expect("frexp");

    let spirv = include_bytes!("fixtures/texture-lowering.frag.spv");
    let shader = compile_spirv(spirv, Stage::Fragment, &[map(0, 0, 5), map(1, 1, 5)]).expect("texture lowering");
    // Category 5 has the texture operations. Bit 21 is the projection flag.
    let texture: Vec<_> = shader.code.chunks_exact(2).map(|words| words[1]).filter(|word| word >> 29 == 5).collect();
    assert_eq!(texture.len(), 2, "one lookup and one size query");
    assert!(texture.iter().all(|word| word & (1 << 21) == 0));

    let spirv = include_bytes!("fixtures/point-coord.frag.spv");
    let shader = compile_spirv(spirv, Stage::Fragment, &[map(0, 0, 0)]).expect("point coordinate");
    assert!(shader.inputs.iter().any(|input| input.slot == 25 && input.compmask == 3 && input.flags & 2 != 0));
}

#[test]
fn a_workgroup_with_a_barrier_fits_in_the_register_file() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let spirv = include_bytes!("fixtures/barrier-registers.comp.spv");
    let shader = compile_spirv(spirv, Stage::Compute, &bindings).unwrap();
    let count = |max: u32| if max == u32::MAX { 0 } else { max + 1 };
    let registers = count(shader.max_reg) + count(shader.max_half_reg).div_ceil(2);
    assert!(registers <= 8, "{registers} registers");
    assert!(shader.pvtmem_size > 0);
}

#[test]
fn a_fine_derivative_has_a_coarse_fallback() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let spirv = include_bytes!("fixtures/fine-derivatives.frag.spv");
    let shader = compile_spirv(spirv, Stage::Fragment, &[]).unwrap();
    // Category 5: dsx is 14, dsy is 15, dsxpp.1 is 24, dsypp.1 is 25.
    let has = |operation: u32| {
        shader.code.chunks_exact(2).any(|w| w[1] >> 29 == 5 && (w[1] >> 22) & 0x1f == operation)
    };
    for operation in [14, 15, 24, 25] {
        assert!(has(operation), "no operation {operation}");
    }
}

#[test]
fn the_device_index_is_zero() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let compile = |spirv: &[u8]| compile_spirv(spirv, Stage::Compute, &bindings).unwrap().code;
    assert_eq!(
        compile(include_bytes!("fixtures/device-index.comp.spv")),
        compile(include_bytes!("fixtures/device-index-expected.comp.spv")),
    );
}

#[test]
fn an_invariant_output_keeps_its_operations() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let shader = compile_spirv(include_bytes!("fixtures/invariant.vert.spv"), Stage::Vertex, &[]).unwrap();
    // Category 3 has mad, which only the unchanged expression needs.
    assert!(shader.code.chunks_exact(2).any(|words| words[1] >> 29 == 3));
}

#[test]
fn a_compute_shader_reports_the_storage_buffers_that_it_uses() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..3)
        .map(|slot| RawBindingMap { set: 0, binding: slot, flat_slot: slot, kind: 1, sampler_slot: 0 })
        .collect();
    let shader = compile_spirv(include_bytes!("fixtures/unused-buffers.comp.spv"), Stage::Compute, &bindings).unwrap();
    assert_eq!((shader.num_ssbos, shader.ssbo_slots_used), (3, 0b110));
}

#[test]
fn retains_compiler_constant_data_after_instructions() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let shader = compile_spirv(
        include_bytes!("fixtures/dynamic-private.vert.spv"),
        Stage::Vertex,
        &[],
    )
    .expect("dynamically indexed private array should compile");
    assert!(shader.consts_ubo_idx >= 0);
    assert!(shader.info_constant_data_offset >= shader.info_sizedwords * 4);
    assert!(shader.info_size > shader.info_constant_data_offset);
    assert!(shader.code.len() * 4 >= shader.info_size as usize);
    let first_word = shader.info_constant_data_offset as usize / 4;
    assert!(shader.code[first_word..].iter().any(|word| *word != 0));
}

#[test]
fn compiles_a5xx_compute_shader_with_shim() {
    // The fixture is a Naga-generated WGSL compute shader that writes two
    // constants through one storage buffer.  The shim is a separate build
    // artifact; only run when a caller points at it.
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let binding = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let shader = compile_spirv(include_bytes!("fixtures/const.comp.spv"), Stage::Compute, &binding)
        .expect("compile should succeed");
    assert!(!shader.code.is_empty());
    assert_eq!(shader.workgroup_size, [1, 1, 1]);
    assert_eq!(shader.num_ssbos, 1);
    assert!(shader.has_ssbo);
    assert!(shader.branchstack <= 255);
    let ssbo = SsboBinding { addr: 0x1000, size: 0x100 };
    let stream = emit_compute(&ComputeJob {
        shader: &shader,
        code_addr: 0x2000,
        grid: [4, 2, 1],
        ssbos: &[ssbo],
        ubo_uploads: &[],
        ubo_ptrs: &[],
        control_addr: 0x3000,
        seqno: 7,
        gpu_id: 508,
    })
    .expect("emitter should accept compiled shader metadata");
    assert!(!stream.dwords.is_empty());
    assert!(stream.dwords.contains(&0x3000));
    assert!(stream.dwords.contains(&7));
}

#[test]
fn compiles_and_emits_global_invocation_driver_params() {
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let binding = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 1, sampler_slot: 0 }];
    let shader = compile_spirv(
        include_bytes!("fixtures/global_id.comp.spv"),
        Stage::Compute,
        &binding,
    )
    .expect("GLSL shader should compile");
    assert_eq!(shader.workgroup_size, [4, 1, 1]);
    assert_eq!(shader.num_driver_params, 8);
    assert_eq!(shader.driver_params_size_vec4, 4);
    assert_eq!(shader.subgroup_size, 32);
    let ssbo = [SsboBinding { addr: 0x1000, size: 0x100 }];
    let stream = emit_compute(&ComputeJob {
        shader: &shader,
        code_addr: 0x2000,
        grid: [2, 1, 1],
        ssbos: &ssbo,
        ubo_uploads: &[],
        ubo_ptrs: &[],
        control_addr: 0x3000,
        seqno: 9,
        gpu_id: 508,
    })
    .expect("emitter should emit driver params");
    assert!(stream.dwords.contains(&2));
    assert!(stream.dwords.contains(&32));
    assert!(stream.dwords.contains(&9));
}

#[test]
fn compiles_ubo_and_emits_constant_upload() {
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let bindings = [
        RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, flat_slot: 0, kind: 1, sampler_slot: 0 },
    ];
    let shader = compile_spirv(
        include_bytes!("fixtures/ubo.comp.spv"),
        Stage::Compute,
        &bindings,
    )
    .expect("UBO shader should compile");
    assert_eq!(shader.ubo_ranges.len(), 1);
    assert_eq!(shader.ubo_ranges[0].block, 0);
    assert_eq!(shader.ubo_ranges[0].offset_bytes, 0);
    assert!(shader.ubo_ranges[0].size_bytes >= 16);
    let upload = [UboUpload {
        dst_offset_vec4: 0,
        data: UboData::Words(vec![41, 0, 0, 0]),
    }];
    let ssbo = [SsboBinding { addr: 0x1000, size: 0x100 }];
    let stream = emit_compute(&ComputeJob {
        shader: &shader,
        code_addr: 0x2000,
        grid: [1, 1, 1],
        ssbos: &ssbo,
        ubo_uploads: &upload,
        ubo_ptrs: &[],
        control_addr: 0x3000,
        seqno: 3,
        gpu_id: 508,
    })
    .expect("emitter should accept UBO upload");
    assert!(stream.dwords.contains(&41));
}

#[test]
fn compiles_vertex_and_fragment_shaders_for_m2() {
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let vs = compile_spirv(include_bytes!("fixtures/tri.vert.spv"), Stage::Vertex, &[])
        .expect("vertex shader should compile");
    assert!(!vs.code.is_empty());
    assert_eq!(vs.max_reg, 1);
    assert_eq!(vs.inputs.len(), 2);
    assert_ne!(vs.pos_regid, 0xfc);
    let fs = compile_spirv(include_bytes!("fixtures/tri.frag.spv"), Stage::Fragment, &[])
        .expect("fragment shader should compile");
    assert!(!fs.code.is_empty());
    assert_eq!(fs.max_reg, 1);
    assert!(!fs.inputs.is_empty());
    assert_ne!(fs.color0_regid, 0xfc);
    assert_eq!(fs.color0_mrt, 0);
}

#[test]
fn compiles_wgpu_wgsl_entry_points_with_ubo_and_varying() {
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 0, sampler_slot: 0 }];
    let vs = compile_spirv_entry(
        include_bytes!("fixtures/wgpu_tri.vert.spv"),
        Stage::Vertex,
        &bindings,
        "vs_main",
    )
    .expect("wgpu vertex shader should compile");
    let fs = compile_spirv_entry(
        include_bytes!("fixtures/wgpu_tri.frag.spv"),
        Stage::Fragment,
        &bindings,
        "fs_main",
    )
    .expect("wgpu fragment shader should compile");
    assert!(!vs.code.is_empty());
    assert!(!fs.code.is_empty());
    assert_eq!(vs.inputs.len(), 2);
    assert_eq!(vs.inputs[0].slot, 15);
    assert_eq!(vs.inputs[0].compmask, 0x3);
    assert_eq!(vs.inputs[1].slot, 16);
    assert_eq!(vs.inputs[1].compmask, 0xf);
    assert!(vs.outputs.iter().any(|o| o.slot == 32 && o.regid != 0xfc));
    assert_ne!(vs.pos_regid, 0xfc);
    assert_eq!(fs.total_in, 4);
    assert!(fs
        .inputs
        .iter()
        .any(|i| i.slot == 32 && i.inloc == 0 && i.compmask == 0xf && i.flags & 2 != 0));
    assert_ne!(fs.color0_regid, 0xfc);
    assert_eq!(vs.ubo_ranges.len(), 1);
    assert_eq!(vs.ubo_ranges[0].block, 0);
    assert_eq!(fs.ubo_ranges.len(), 1);

    let mut ubo_words = vec![0u32; 16];
    ubo_words[0] = 1.0f32.to_bits();
    ubo_words[1] = 1.0f32.to_bits();
    for word in &mut ubo_words[4..8] {
        *word = 1.0f32.to_bits();
    }
    let vs_ubos = [UboUpload { dst_offset_vec4: 0, data: UboData::Words(ubo_words.clone()) }];
    let fs_ubos = [UboUpload { dst_offset_vec4: 0, data: UboData::Words(ubo_words) }];
    let vbs = [BoundVertexBuffer {
        binding: 0,
        addr: 0x1000_0000,
        size: 3 * 24,
        stride: 24,
        instanced: false,
    }];
    let attributes = [
        VertexAttribute {
            location: 0,
            binding: 0,
            format: VertexFormat::R32G32Sfloat,
            offset: 0,
        },
        VertexAttribute {
            location: 1,
            binding: 0,
            format: VertexFormat::R32G32B32A32Sfloat,
            offset: 8,
        },
    ];
    let color_targets = [Some(a5vk::graphics::ColorTarget {
        addr: 0x5000_0000,
        pitch: 64 * 4,
        format: ColorFormat::Rgba8Unorm,
        output: Default::default(),
    })];
    let job = GraphicsJob {
        vs: &vs,
        fs: &fs,
        vs_code: 0x2000_0000,
        fs_code: 0x3000_0000,
        vs_ubos: &vs_ubos,
        fs_ubos: &fs_ubos,
        vs_ubo_ptrs: &[],
        fs_ubo_ptrs: &[],
        vs_textures: &[],
        fs_textures: &[],
        vs_samplers: &[],
        fs_samplers: &[],
        vertex_buffers: &vbs,
        attributes: &attributes,
        topology: 4,
        cull_front: false,
        cull_back: false,
        front_cw: false,
        coverage: Default::default(),
        viewport: Viewport {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 50.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Scissor { x: 10, y: 20, width: 100, height: 50 },
        blend_constants: [0.0; 4],
        color_targets: &color_targets,
        render_width: 64,
        render_height: 64,
        samples: 1,
        depth_target: None,
        depth_state: a5vk::graphics::DepthState::default(),
        stencil_state: a5vk::graphics::StencilState::default(),
        depth_bias: a5vk::graphics::DepthBias::default(),
        draw: DrawParameters {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            indexed: None,
        },
    };
    let words = emit_graphics(&job).expect("wgpu graphics stream should build");
    // Both stages upload the 32-byte globals UBO; 1.0 values must survive in
    // the CP_LOAD_STATE4 payloads, not just in the host-side upload structs.
    let one = 1.0f32.to_bits();
    assert!(words.iter().filter(|&&word| word == one).count() >= 8);
    // VPC_VAR_DISABLE enables the varying, position, and point-size dwords.
    assert!(words.windows(6).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe294, 4).unwrap()
            && w[1] == 0xffff_fe00
            && w[2] == 0xffff_ffff
            && w[3] == 0xffff_ffff
            && w[4] == 0xffff_ffff
    }));
    // SP_VS_OUT_REG(0): varying r2 (0xf) + position r7 (0xf).
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe593, 1).unwrap() && w[1] == 0x0f07_0f02
    }));
    // The Naga FS input uses a hardware barycentric sysval (slot 59).  Its
    // register must be enabled in GRAS/RB and its presentation mode in VPC.
    assert!(fs
        .inputs
        .iter()
        .any(|i| i.slot == 59 && i.flags & 1 != 0));
    let gras = words
        .windows(2)
        .find(|w| w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_GRAS_CNTL, 1).unwrap())
        .expect("GRAS_CNTL");
    assert_eq!(gras[1] & a5vk::a5xx::A5XX_GRAS_CNTL_IJ_PERSP_PIXEL, 1);
    let rb_render = words
        .windows(3)
        .find(|w| {
            w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_RB_RENDER_CONTROL0, 2).unwrap()
        })
        .expect("RB_RENDER_CONTROL0");
    assert_eq!(rb_render[1] & a5vk::a5xx::A5XX_RB_RENDER_CONTROL0_IJ_PERSP_PIXEL, 1);
    // SP_VS_VPC_DST_REG(0): varying at OUTLOC 0, position at OUTLOC 4,
    // point size at OUTLOC 8.
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe5a3, 1).unwrap() && w[1] == 0x0008_0400
    }));
    // VPC_PACK: 4 non-position dwords, point size at OUTLOC 8.
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_VPC_PACK, 1).unwrap()
            && w[1] == 0x0000_0804
    }));
    // VPC_CNTL_0: stride 9 (varying + position + psize), varying enabled.
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_VPC_CNTL_0, 1).unwrap()
            && w[1] == 0x0001_0809
    }));
    // Vertex fetch formats 0x67 and 0x82 and the two destination registers.
    assert!(words.iter().any(|w| ((*w >> 20) & 0xff) == 0x67));
    assert!(words.iter().any(|w| ((*w >> 20) & 0xff) == 0x82));
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe48a, 2).unwrap()
            && ((w[1] >> 20) & 0xff) == 0x67
    }));
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe48c, 2).unwrap()
            && ((w[1] >> 20) & 0xff) == 0x82
    }));
    assert!(words.windows(6).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe40e, 4).unwrap() && w[1] == 0x1000_0008
    }));
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe4ca, 1).unwrap() && w[1] == 0x3
    }));
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe4cb, 1).unwrap() && w[1] == 0x2f
    }));
    // UBO data is uploaded to both VS and FS shader state blocks.
    assert!(words.windows(19).any(|w| {
        w[0] == a5vk::pm4::pkt7_hdr(0x30, 3 + 16).unwrap()
            && ((w[1] >> 18) & 0xf) == 8
            && w[4] == 1.0f32.to_bits()
            && w[8] == 1.0f32.to_bits()
    }));
    assert!(words.windows(19).any(|w| {
        w[0] == a5vk::pm4::pkt7_hdr(0x30, 3 + 16).unwrap()
            && ((w[1] >> 18) & 0xf) == 12
            && w[4] == 1.0f32.to_bits()
    }));
    // Scissor TL/BR: (10,20) .. (109,69).
    assert!(words.windows(3).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, 2).unwrap()
            && w[1] == (10 | (20 << 16))
            && w[2] == (109 | (69 << 16))
    }));
    // Positive/negative viewport conversion: xoff=60, xscale=50, yoff=45, yscale=25.
    assert!(words.windows(7).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(a5vk::a5xx::REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6).unwrap()
            && w[1] == 60.0f32.to_bits()
            && w[2] == 50.0f32.to_bits()
            && w[3] == 45.0f32.to_bits()
            && w[4] == 25.0f32.to_bits()
    }));
}

#[test]
fn emits_minimal_sysmem_triangle_stream() {
    let Some(_) = std::env::var_os("A5VK_COMPILER_LIB") else {
        return;
    };
    let vs = compile_spirv(include_bytes!("fixtures/tri_solid.vert.spv"), Stage::Vertex, &[])
        .expect("solid vertex shader should compile");
    let fs = compile_spirv(include_bytes!("fixtures/tri_solid.frag.spv"), Stage::Fragment, &[])
        .expect("solid fragment shader should compile");
    let mut b = a5vk::pm4::Pm4Builder::new();
    a5vk::graphics::emit_draw_triangle(
        &mut b,
        &vs,
        &fs,
        0x2000,
        0x3000,
        0x4000,
        3 * 8,
        8,
        0x5000,
        64,
        64,
        64 * 4,
    )
    .expect("draw stream should build");
    let words = b.into_dwords();
    let draw_header = a5vk::pm4::pkt7_hdr(56, 3).unwrap();
    assert!(words.windows(4).any(|w| w[0] == draw_header && w[2] == 1 && w[3] == 3));
    assert!(words.windows(6).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe152, 5).unwrap() && w[2] == 4 && w[3] == 256
    }));
    assert!(words.windows(2).any(|w| {
        w[0] == a5vk::pm4::pkt4_hdr(0xe48a, 2).unwrap()
            && ((w[1] >> 20) & 0xff) == 0x67
    }));
    assert!(words.iter().any(|w| *w == 0xe150 || ((*w >> 8) & 0x3ffff) == 0xe150));
    assert!(words.iter().any(|w| ((*w >> 8) & 0x3ffff) == 0xe141));
}

#[test]
fn compiles_storage_image_dimensions() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..4).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 3, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(
        include_bytes!("fixtures/storage-image-dimensions.comp.spv"), Stage::Compute, &bindings,
    ).expect("array, volume and cube storage images");
    assert_eq!(shader.images.dims_mask, 15);
    assert_eq!(shader.images.texture_mask, 15);
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &[],
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let images: Vec<_> = (0..4).map(|slot| StorageImageBinding {
        slot, format: StorageImageFormat::R32Uint, addr: 0x4000 + u64::from(slot) * 0x10000,
        width: 16, height: if slot == 0 { 1 } else { 8 },
        depth: slot + 3, pitch: 256, layer_pitch: 4096, texture: Some([0; 12]),
    }).collect();
    let stream = emit_compute_with_storage_images(&job, [0; 3], 0, &images).unwrap();
    for image in images {
        assert!(stream.dwords.contains(&(image.height | (image.depth << 16))));
    }
}

#[test]
fn compiles_multichannel_typed_storage_images() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..4).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 3, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(
        include_bytes!("fixtures/storage-image-typed.comp.spv"), Stage::Compute, &bindings,
    ).expect("multi-channel typed storage images");
    assert_eq!(shader.images.dims_mask, 15);
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &[],
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let images: Vec<_> = [(0x30, 4), (0x62, 8), (0x69, 8), (0x83, 16)]
        .into_iter().enumerate().map(|(slot, (tfmt, bytes_per_pixel))| StorageImageBinding {
            slot: slot as u32, format: if slot == 2 { StorageImageFormat::RawWords { words: 2 } }
                else { StorageImageFormat::Typed { tfmt, bytes_per_pixel } },
            addr: 0x4000 + slot as u64 * 0x10000,
            width: 16, height: 8, depth: 1, pitch: 256,
            layer_pitch: 4096, texture: None,
        }).collect();
    let stream = emit_compute_with_storage_images(&job, [0; 3], 0, &images).unwrap();
    assert!(stream.dwords.contains(&((0x4b << 8) | (32 << 16))));
    for (tfmt, cpp) in [(0x30, 4), (0x62, 8), (0x83, 16)] {
        assert!(stream.dwords.contains(&((tfmt << 8) | (16 << 16))));
        assert!(stream.dwords.windows(3).any(|words| words == [cpp, 256, 4096]));
    }
}

#[test]
fn native_shim_decodes_bc_format_texels() {
    // The decoder loads the shim in this process, also with a worker.
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    // BC1 stores endpoint 0 as red RGB565 and index 0 for every pixel.
    let red = [0, 0xf8, 0, 0, 0, 0, 0, 0];
    assert_eq!(a5vk::compiler::decode_bc_texel(131, &red, 3, 3), Some([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(a5vk::compiler::decode_bc_texel(131, &red[..7], 0, 0), None);
    assert_eq!(a5vk::compiler::decode_bc_texel(131, &red, 4, 0), None);
    use a5vk::transfer::{blit_image, BlitFilter, ImageBlitRegion, ImageGeometry};
    use ash::vk;
    let src_geom = ImageGeometry::new(vk::Format::BC1_RGB_UNORM_BLOCK, 4, 4, 1, 1).unwrap();
    let dst_geom = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 8, 8, 1, 1).unwrap();
    let mut src = vec![0; src_geom.size as usize];
    src[..8].copy_from_slice(&red);
    let mut dst = vec![0; dst_geom.size as usize];
    let origin = vk::Offset3D { x: 0, y: 0, z: 0 };
    let region = ImageBlitRegion {
        src_aspect_mask: vk::ImageAspectFlags::COLOR, src_mip_level: 0,
        src_base_array_layer: 0, src_layer_count: 1,
        src_offsets: [origin, vk::Offset3D { x: 4, y: 4, z: 1 }],
        dst_aspect_mask: vk::ImageAspectFlags::COLOR, dst_mip_level: 0,
        dst_base_array_layer: 0, dst_layer_count: 1,
        dst_offsets: [origin, vk::Offset3D { x: 8, y: 8, z: 1 }],
    };
    blit_image(&src, &mut dst, &src_geom, &dst_geom, &[region], BlitFilter::Linear).unwrap();
    for y in 0..8 {
        for x in 0..8 {
            let offset = y * dst_geom.row_pitch as usize + x * 4;
            assert_eq!(&dst[offset..offset+4], &[255, 0, 0, 255]);
        }
    }
    for format in 131..=146 {
        let size = if matches!(format, 131..=134 | 139..=140) { 8 } else { 16 };
        assert!(a5vk::compiler::decode_bc_texel(format, &[0; 16][..size], 0, 0).is_some(),
            "missing BC decoder for format {format}");
    }
}

#[test]
fn compiles_raw_word_storage_image_formats() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..3).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 3, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(
        include_bytes!("fixtures/storage-image-raw.comp.spv"), Stage::Compute, &bindings,
    ).expect("RGBA8 SNORM and RG32 raw storage images");
    assert_eq!(shader.images.dims_mask, 7);
    assert_eq!(shader.images.texture_mask, 2);
    let job = ComputeJob {
        shader: &shader, code_addr: 0x2000, grid: [1, 1, 1], ssbos: &[],
        ubo_uploads: &[], ubo_ptrs: &[], control_addr: 0x3000, seqno: 1, gpu_id: 508,
    };
    let images: Vec<_> = (0..3).map(|slot| StorageImageBinding {
        slot, format: StorageImageFormat::RawWords { words: if slot == 0 { 1 } else { 2 } },
        addr: 0x4000 + u64::from(slot) * 0x10000, width: 16, height: 8,
        depth: 4, pitch: 256, layer_pitch: 4096,
        texture: (slot == 1).then_some([0; 12]),
    }).collect();
    let stream = emit_compute_with_storage_images(&job, [0; 3], 0, &images).unwrap();
    assert!(stream.dwords.contains(&((0x4b << 8) | (16 << 16))));
    assert!(stream.dwords.contains(&((0x4b << 8) | (32 << 16))));
    assert!(stream.dwords.windows(3).any(|words| words == [4, 256, 4096]));
}

#[test]
fn compiles_internal_depth_copy_shaders() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let vs = compile_spirv(
        include_bytes!("../src/shaders/depth_upload.vert.spv"),
        Stage::Vertex,
        &[],
    )
    .expect("depth_upload.vert.spv");
    assert_ne!(vs.pos_regid, 252);

    let fs_bindings = [
        RawBindingMap { set: 0, binding: 0, kind: 0, flat_slot: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, kind: 5, flat_slot: 0, sampler_slot: 0 },
    ];
    let fs = compile_spirv(
        include_bytes!("../src/shaders/depth_upload.frag.spv"),
        Stage::Fragment,
        &fs_bindings,
    )
    .expect("depth_upload.frag.spv");
    assert!(fs.writes_pos, "depth_upload.frag must set writes_pos");
    assert!(
        fs.outputs.iter().any(|o| o.slot == 0 && o.regid != 252),
        "depth_upload.frag must emit FRAG_RESULT_DEPTH output"
    );
    assert_eq!(fs.num_textures, 1);
    assert_eq!(fs.num_samplers, 1);

    let cs_bindings = [
        RawBindingMap { set: 0, binding: 0, kind: 0, flat_slot: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 1, kind: 5, flat_slot: 0, sampler_slot: 0 },
        RawBindingMap { set: 0, binding: 2, kind: 1, flat_slot: 0, sampler_slot: 0 },
    ];
    let cs = compile_spirv(
        include_bytes!("../src/shaders/depth_readback.comp.spv"),
        Stage::Compute,
        &cs_bindings,
    )
    .expect("depth_readback.comp.spv");
    assert_eq!(cs.num_textures, 1);
    assert_eq!(cs.num_samplers, 1);
    assert_eq!(cs.num_ssbos, 1);
}

#[test]
fn shadow_array_sampling_rounds_floating_layer_coordinate() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: a5vk::compiler::BindingKind::CombinedImageSampler as u32, sampler_slot: 0 }];
    let shader = compile_spirv(
        include_bytes!("fixtures/shadow-array.frag.spv"), Stage::Fragment, &bindings,
    ).expect("array shadow texture should compile");
    assert_eq!(shader.num_textures, 1);
    assert_eq!(shader.num_samplers, 1);
    assert!(shader.code.windows(2).any(|words| words == [0x28010000, 0x40100005])); // add.f r1.y, r0.x, (0.5)
}

#[test]
fn input_attachments_are_fetched_at_the_fragment_position() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings: Vec<_> = (0..3).map(|slot| RawBindingMap {
        set: 0, binding: slot, flat_slot: slot, kind: 2, sampler_slot: 0,
    }).collect();
    let shader = compile_spirv(include_bytes!("fixtures/input-attachments.frag.spv"),
        Stage::Fragment, &bindings).expect("input attachments");
    assert_eq!((shader.num_textures, shader.num_samplers), (3, 0));
    // The coordinate is the fragment position, x and y.
    assert_eq!(shader.fragcoord_compmask & 3, 3);
}

#[test]
fn a_descriptor_array_uses_consecutive_slots() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = |binding, kind, flat_slot, sampler_slot| RawBindingMap { set: 0, binding, flat_slot, kind, sampler_slot };
    let (ubo, image, storage, sampler, combined) = (0, 2, 3, 4, 5);
    let arrays = [map(0, combined, 1, 2), map(1, image, 7, 0), map(2, sampler, 0, 0), map(3, ubo, 0, 0)];
    let single = [
        map(0, combined, 6, 7), map(1, combined, 2, 3), map(2, image, 7, 0), map(3, image, 8, 0),
        map(4, sampler, 0, 0), map(5, sampler, 1, 1), map(6, ubo, 1, 0),
    ];
    let array = compile_spirv(include_bytes!("fixtures/descriptor-arrays.frag.spv"), Stage::Fragment, &arrays).unwrap();
    let expected = compile_spirv(include_bytes!("fixtures/descriptor-arrays-expected.frag.spv"), Stage::Fragment, &single).unwrap();
    assert_eq!(array.code, expected.code);
    assert_eq!((array.num_textures, array.num_samplers), (9, 8));
    // The gaps between the arrays are not used.
    assert_eq!((array.texture_slots_used, array.sampler_slots_used), (0b1_1100_0100, 0b1000_1011));
    assert_eq!((expected.num_textures, expected.num_samplers), (9, 8));
    // The second uniform buffer.
    assert_eq!(array.ubo_ranges.iter().map(|range| range.block).collect::<Vec<_>>(), [1]);

    let compile = |spirv: &[u8], slot| compile_spirv(spirv, Stage::Compute, &[map(0, storage, slot, 0)]).unwrap();
    assert_eq!(compile(include_bytes!("fixtures/storage-image-array.comp.spv"), 1).code,
        compile(include_bytes!("fixtures/storage-image-array-expected.comp.spv"), 3).code);
}

#[test]
fn a_dynamic_texture_index_is_an_error() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = [RawBindingMap { set: 0, binding: 0, flat_slot: 0, kind: 5, sampler_slot: 0 }];
    // The driver does not report shaderSampledImageArrayDynamicIndexing.
    assert!(compile_spirv(include_bytes!("fixtures/descriptor-arrays-dynamic.frag.spv"), Stage::Fragment, &map).is_err());
}

#[test]
fn a_fragment_shader_reads_storage_images_as_textures() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let maps = |kind| -> Vec<_> {
        (0..4).map(|slot| RawBindingMap { set: 0, binding: slot, flat_slot: slot, kind, sampler_slot: 0 }).collect()
    };
    let (sampled, storage) = (2, 3);
    let reads = compile_spirv(include_bytes!("fixtures/storage-reads.frag.spv"), Stage::Fragment, &maps(storage)).unwrap();
    let fetches = compile_spirv(include_bytes!("fixtures/storage-reads-expected.frag.spv"), Stage::Fragment, &maps(sampled)).unwrap();
    assert_eq!(reads.code, fetches.code);
    assert_eq!((reads.num_textures, reads.num_samplers), (4, 0));
    // The driver does not report fragmentStoresAndAtomics.
    assert!(compile_spirv(include_bytes!("fixtures/storage-write.frag.spv"), Stage::Fragment, &maps(storage)).is_err());
}

#[test]
fn the_empty_fragment_shader_has_no_outputs() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let shader = compile_spirv(include_bytes!("../src/shaders/empty.frag.spv"), Stage::Fragment, &[]).unwrap();
    assert!(shader.outputs.is_empty() && !shader.writes_pos);
    assert_eq!((shader.num_textures, shader.num_samplers, shader.num_ssbos), (0, 0, 0));
}

/// Compile with robust buffer access.
fn compile_robust(spirv: &[u8], stage: Stage, bindings: &[RawBindingMap]) -> CompiledShader {
    compile_spirv_specialized(spirv, stage, bindings, "main", &[], true).unwrap()
}

#[test]
fn robust_buffer_access_checks_each_access_and_reports_uniform_extents() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = |binding, flat_slot, kind| RawBindingMap { set: 0, binding, flat_slot, kind, sampler_slot: 0 };
    let push = RawBindingMap { set: u32::MAX, binding: u32::MAX, flat_slot: 1, kind: 0, sampler_slot: 0 };
    let spirv = include_bytes!("fixtures/robust-buffers.comp.spv");
    let bindings = [map(0, 0, 0), map(1, 0, 1)];
    let plain = compile_spirv(spirv, Stage::Compute, &bindings).unwrap();
    assert_eq!(plain.ubo_extents, [0; 17]);
    let robust = compile_robust(spirv, Stage::Compute, &bindings);
    // vec4 values[8], and the first two components of the vec4 behind it.
    assert_eq!(robust.ubo_extents[0], 8 * 16 + 8);
    assert!(robust.ubo_extents[1..].iter().all(|&extent| extent == 0));
    assert!(robust.code.len() > plain.code.len());

    // Graphics stages get the sizes of storage buffers from the push constant
    // UBO, and cannot compile without it.
    let spirv = include_bytes!("fixtures/robust-buffers.frag.spv");
    let storage = map(1, 17, 0);
    let shader = compile_robust(spirv, Stage::Fragment, &[map(0, 0, 0), storage, push]);
    assert_eq!(shader.num_ssbos, 0);
    assert_eq!(shader.ubo_extents[0], 9 * 16);
    assert_eq!(shader.ubo_extents[1], 0);
    assert!(shader.ubo_ranges.iter().any(|r| r.block == 1 && r.start_bytes <= 128 && r.start_bytes + r.size_bytes >= 132)
        || shader.num_ubos > 1);
    assert!(compile_spirv_specialized(spirv, Stage::Fragment, &[map(0, 0, 0), storage], "main", &[], true).is_err());
}

#[test]
fn the_view_index_comes_from_the_push_constant_ubo() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = |set, binding, flat_slot, kind| RawBindingMap { set, binding, flat_slot, kind, sampler_slot: 0 };
    // ir3 rounds the ranges, so a driver test compares the exact offset.
    let reads_view = |shader: &CompiledShader| shader.ubo_ranges.iter().any(|r| r.block == 0 && r.start_bytes <= 160 && r.start_bytes + r.size_bytes >= 164);
    let multiview = [map(u32::MAX, u32::MAX, 0, 0), map(u32::MAX, u32::MAX - 1, 0, 0), map(0, 0, 0, 2)];
    for (stage, spirv) in [
        (Stage::Vertex, &include_bytes!("fixtures/multiview.vert.spv")[..]),
        (Stage::Fragment, &include_bytes!("fixtures/multiview.frag.spv")[..]),
    ] {
        assert!(reads_view(&compile_spirv(spirv, stage, &multiview).expect("multiview")));
        // Without multiview the index is 0.
        let plain = compile_spirv(spirv, stage, &multiview[2..]).expect("one view");
        assert_eq!((plain.num_ubos, plain.ubo_ranges.len()), (0, 0));
    }
    // An input attachment is read from the layer of the view, also if the
    // shader does not use the index.
    let spirv = include_bytes!("fixtures/input-attachments.frag.spv");
    let inputs: Vec<_> = (0..8).map(|binding| map(0, binding, binding, 2)).collect();
    let layered: Vec<_> = multiview[..2].iter().chain(&inputs).copied().collect();
    assert!(reads_view(&compile_spirv(spirv, Stage::Fragment, &layered).expect("layered input")));
    assert!(!reads_view(&compile_spirv(spirv, Stage::Fragment, &inputs).expect("input")));
}

#[test]
fn a_vertex_shader_can_write_no_position() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let writes = |spirv: &[u8]| a5vk::graphics::writes_position(&compile_spirv(spirv, Stage::Vertex, &[]).unwrap());
    assert!(!writes(include_bytes!("fixtures/no-position.vert.spv")));
    assert!(writes(include_bytes!("fixtures/multiview.vert.spv")));
}

#[test]
fn an_image_load_reserves_four_registers() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let map = |binding, flat_slot, kind| RawBindingMap { set: 0, binding, flat_slot, kind, sampler_slot: 0 };
    let spirv = include_bytes!("fixtures/image-load-registers.comp.spv");
    let shader = compile_spirv(spirv, Stage::Compute, &[map(0, 0, 3), map(1, 1, 3), map(2, 0, 1)]).unwrap();
    // ldib is operation 6 of category 6. The low byte of the second word is
    // its first destination register component.
    let loads: Vec<u32> = shader.code.chunks_exact(2)
        .filter(|w| w[1] >> 29 == 6 && (w[1] >> 22) & 0x1f == 6)
        .map(|w| w[1] & 0xff)
        .collect();
    let [first, second] = loads[..] else { panic!("image loads: {loads:?}") };
    // The GPU writes four components. The first value is still in use.
    assert!(!(second..second + 4).contains(&first), "{loads:?}");
}

#[test]
fn a_centroid_input_uses_the_centroid_position() {
    const PERSP_PIXEL: u32 = 59;
    const PERSP_CENTROID: u32 = 61;
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let shader = compile_spirv(include_bytes!("fixtures/centroid.frag.spv"), Stage::Fragment, &[]).unwrap();
    const UNUSED: u32 = 0xfc; // r63.x
    let reads = |slot| shader.inputs.iter().any(|input| input.slot == slot && input.regid != UNUSED);
    assert!(reads(PERSP_CENTROID), "{:?}", shader.inputs);
    assert!(!reads(PERSP_PIXEL), "{:?}", shader.inputs);
}

/// Give the output variable of a SPIR-V module the float constant `value` as
/// its initial value. The variable goes after all constants.
fn with_output_initializer(spirv: &[u8], value: f32) -> Vec<u8> {
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_VARIABLE: u32 = 59;
    const STORAGE_OUTPUT: u32 = 3;
    let words: Vec<u32> = spirv.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    let mut out = words[..5].to_vec();
    let (mut constant, mut variable) = (None, None);
    let mut rest = &words[5..];
    while let Some(&first) = rest.first() {
        let (instruction, next) = rest.split_at((first >> 16) as usize);
        rest = next;
        match first & 0xffff {
            OP_CONSTANT if instruction[3] == value.to_bits() => constant = Some(instruction[2]),
            OP_VARIABLE if instruction[3] == STORAGE_OUTPUT => {
                variable = Some(instruction.to_vec());
                continue;
            }
            OP_FUNCTION => {
                if let Some(variable) = variable.take() {
                    out.push(5 << 16 | OP_VARIABLE);
                    out.extend_from_slice(&variable[1..]);
                    out.push(constant.unwrap());
                }
            }
            _ => {}
        }
        out.extend_from_slice(instruction);
    }
    out.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn an_output_has_its_initial_value() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let compile = |spirv: &[u8]| compile_spirv(spirv, Stage::Fragment, &[]).unwrap().code;
    assert_eq!(
        compile(&with_output_initializer(include_bytes!("fixtures/output-initializer.frag.spv"), 0.25)),
        compile(include_bytes!("fixtures/output-initializer-expected.frag.spv")),
    );
}

#[test]
fn the_buffer_copy_shader_has_its_parameters_in_constants() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [(0, BindingKind::Ubo, 0), (1, BindingKind::Ssbo, 0), (2, BindingKind::Ssbo, 1)]
        .map(|(binding, kind, flat_slot)| RawBindingMap {
            set: 0, binding, flat_slot, kind: kind as u32, sampler_slot: 0,
        });
    let shader = compile_spirv(
        include_bytes!("../src/shaders/buffer_copy.comp.spv"), Stage::Compute, &bindings,
    ).unwrap();
    // The driver gives the shader no memory for the uniform block. It must have
    // all parameters in constants, without a load from global memory.
    let global_loads = shader.code.chunks_exact(2)
        .filter(|instruction| instruction[1] >> 29 == 6 && instruction[1] >> 22 & 0x1f == 0).count();
    assert_eq!(global_loads, 0);
    assert_eq!((shader.pvtmem_size, shader.num_ssbos), (0, 2));
    assert_eq!(shader.workgroup_size, [64, 1, 1]);
}

#[test]
fn a_compute_shader_stays_in_the_constant_memory() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let bindings = [(0, BindingKind::Ubo), (1, BindingKind::Ssbo)].map(|(binding, kind)| RawBindingMap {
        set: 0, binding, flat_slot: 0, kind: kind as u32, sampler_slot: 0,
    });
    let shader = compile_spirv(
        include_bytes!("fixtures/large-uniform-block.comp.spv"), Stage::Compute, &bindings,
    ).unwrap();
    // The block has 256 vectors, and the driver parameters need space too.
    assert!(shader.constlen <= 256, "{} vectors", shader.constlen);
}

#[test]
fn a_shader_with_early_tests_does_not_write_the_depth() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let shader = compile_spirv(
        include_bytes!("fixtures/early-tests-depth.frag.spv"), Stage::Fragment, &[],
    ).unwrap();
    assert!(!shader.writes_pos);
    assert_eq!(shader.outputs.len(), 1, "only the color");
}

#[test]
fn each_vertex_has_its_own_gradient() {
    if std::env::var_os("A5VK_COMPILER_LIB").is_none() {
        return;
    }
    let binding = RawBindingMap {
        set: 0, binding: 0, flat_slot: 0, kind: BindingKind::CombinedImageSampler as u32, sampler_slot: 0,
    };
    let shader = compile_spirv(
        include_bytes!("fixtures/vertex-gradient.vert.spv"), Stage::Vertex, &[binding],
    ).unwrap();
    // `samgq` uses one gradient for a group of four vertices.
    let samgq = shader.code.chunks_exact(2)
        .filter(|instruction| instruction[1] >> 29 == 5 && instruction[1] >> 22 & 0x1f == 6).count();
    assert_eq!(samgq, 0);
}
