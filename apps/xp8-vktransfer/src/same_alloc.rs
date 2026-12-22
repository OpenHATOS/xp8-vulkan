//! Optional `XP8_SAME_ALLOC=1` diagnostic for issue #81: transfers whose source
//! and destination share backing memory.
//!
//! Part A: one 4-mip RGBA8 image (64, 32, 16, 8). Mip 0 holds a distinctive
//! pattern and every other mip a guard fill. `vkCmdCopyImage` mip0 -> mip1,
//! mip1 -> mip2 and `vkCmdBlitImage` (nearest) mip2 -> mip3, all on the same
//! image in `GENERAL`, each into a sub-rectangle so the rest of every
//! destination mip must keep its guard bytes. All four mips are read back and
//! compared exactly.
//!
//! Part B: two images bound at different offsets of ONE `VkDeviceMemory`. In
//! one submission the left half of A is copied over the left half of B and the
//! right half of B over the right half of A; both images are read back.

use super::*;

const MIPS: usize = 4;
const GUARD: u8 = 0xEE;

fn mip_dim(level: usize) -> u32 {
    64 >> level
}

fn pattern(seed: u8, x: u32, y: u32) -> [u8; 4] {
    [
        (x as u8).wrapping_mul(4).wrapping_add(seed),
        (y as u8).wrapping_mul(4).wrapping_add(seed),
        ((x ^ y) as u8).wrapping_add(seed),
        255,
    ]
}

fn raw_image(ctx: &Ctx, w: u32, h: u32, mips: u32) -> Result<vk::Image, String> {
    let info = vk::ImageCreateInfo {
        image_type: vk::ImageType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: w, height: h, depth: 1 },
        mip_levels: mips,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        tiling: vk::ImageTiling::OPTIMAL,
        usage: vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        ..Default::default()
    };
    unsafe { ctx.device.create_image(&info, None) }.map_err(|e| format!("create image: {e:?}"))
}

fn general_barrier(ctx: &Ctx, image: vk::Image, mips: u32) {
    let barrier = vk::ImageMemoryBarrier {
        src_access_mask: vk::AccessFlags::empty(),
        dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        old_layout: vk::ImageLayout::UNDEFINED,
        new_layout: vk::ImageLayout::GENERAL,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mips,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    unsafe {
        ctx.device.cmd_pipeline_barrier(
            ctx.command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

/// Transfer-to-transfer dependency on all memory.
fn transfer_barrier(ctx: &Ctx) {
    let mb = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
        ..Default::default()
    };
    unsafe {
        ctx.device.cmd_pipeline_barrier(
            ctx.command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
    }
}

fn layers(level: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: level,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn mip_copy(
    level_buf_offset: u64,
    level: u32,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: level_buf_offset,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: layers(level),
        image_offset: vk::Offset3D { x, y, z: 0 },
        image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
    }
}

fn image_copy(sl: u32, sx: i32, sy: i32, dl: u32, dx: i32, dy: i32, w: u32, h: u32) -> vk::ImageCopy {
    vk::ImageCopy {
        src_subresource: layers(sl),
        src_offset: vk::Offset3D { x: sx, y: sy, z: 0 },
        dst_subresource: layers(dl),
        dst_offset: vk::Offset3D { x: dx, y: dy, z: 0 },
        extent: vk::Extent3D { width: w, height: h, depth: 1 },
    }
}

pub fn run(ctx: &mut Ctx) -> Result<(), String> {
    same_image_mips(ctx)?;
    two_images_one_allocation(ctx)?;
    println!("same_alloc: all cases OK");
    Ok(())
}

fn same_image_mips(ctx: &mut Ctx) -> Result<(), String> {
    // Host model of all four mips: mip 0 pattern, others guard.
    let mut model: Vec<Vec<u8>> = (0..MIPS)
        .map(|l| vec![GUARD; (mip_dim(l) * mip_dim(l) * 4) as usize])
        .collect();
    for y in 0..64u32 {
        for x in 0..64u32 {
            let i = ((y * 64 + x) * 4) as usize;
            model[0][i..i + 4].copy_from_slice(&pattern(0, x, y));
        }
    }
    let upload = model.clone();
    let get = |m: &Vec<Vec<u8>>, l: usize, x: u32, y: u32| -> [u8; 4] {
        let i = ((y * mip_dim(l) + x) * 4) as usize;
        [m[l][i], m[l][i + 1], m[l][i + 2], m[l][i + 3]]
    };
    let put = |m: &mut Vec<Vec<u8>>, l: usize, x: u32, y: u32, v: [u8; 4]| {
        let i = ((y * mip_dim(l) + x) * 4) as usize;
        m[l][i..i + 4].copy_from_slice(&v);
    };
    // 1: copy mip0 (16,16) 16x16 -> mip1 (8,8).
    for y in 0..16 {
        for x in 0..16 {
            let v = get(&model, 0, x + 16, y + 16);
            put(&mut model, 1, x + 8, y + 8, v);
        }
    }
    // 2: copy mip1 (8,8) 16x16 -> mip2 (0,0).
    for y in 0..16 {
        for x in 0..16 {
            let v = get(&model, 1, x + 8, y + 8);
            put(&mut model, 2, x, y, v);
        }
    }
    // 3: blit mip2 (0,0)-(8,8) -> mip3 (0,0)-(4,4), nearest (2x down).
    let blit_candidates: Vec<[[u8; 4]; 2]> = (0..4u32)
        .flat_map(|y| (0..4u32).map(move |x| (x, y)))
        .map(|(x, y)| [get(&model, 2, 2 * x, 2 * y), get(&model, 2, 2 * x + 1, 2 * y + 1)])
        .collect();

    let mut offsets = [0u64; MIPS];
    let mut total = 0u64;
    for (l, off) in offsets.iter_mut().enumerate() {
        *off = total;
        total += (mip_dim(l) * mip_dim(l) * 4) as u64;
    }
    let image = raw_image(ctx, 64, 64, MIPS as u32)?;
    let req = unsafe { ctx.device.get_image_memory_requirements(image) };
    let mem = unsafe {
        ctx.device.allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: req.size,
                memory_type_index: ctx.memory_type,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("alloc: {e:?}"))?;
    unsafe { ctx.device.bind_image_memory(image, mem, 0) }.map_err(|e| format!("bind: {e:?}"))?;
    let up = ctx.create_buffer(total, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let down = ctx.create_buffer(total, vk::BufferUsageFlags::TRANSFER_DST)?;
    let up_ptr = ctx.map(up.memory, up.size)?;
    let down_ptr = ctx.map(down.memory, down.size)?;
    for l in 0..MIPS {
        unsafe {
            std::ptr::copy_nonoverlapping(upload[l].as_ptr(), up_ptr.add(offsets[l] as usize), upload[l].len());
        }
    }
    let up_regions: Vec<_> = (0..MIPS)
        .map(|l| mip_copy(offsets[l], l as u32, 0, 0, mip_dim(l), mip_dim(l)))
        .collect();
    let down_regions: Vec<_> = (0..MIPS)
        .map(|l| mip_copy(offsets[l], l as u32, 0, 0, mip_dim(l), mip_dim(l)))
        .collect();
    let blit = vk::ImageBlit {
        src_subresource: layers(2),
        src_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 8, y: 8, z: 1 }],
        dst_subresource: layers(3),
        dst_offsets: [vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 4, y: 4, z: 1 }],
    };
    ctx.begin()?;
    general_barrier(ctx, image, MIPS as u32);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_copy_buffer_to_image(cb, up.buffer, image, vk::ImageLayout::GENERAL, &up_regions);
    }
    transfer_barrier(ctx);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_copy_image(cb, image, vk::ImageLayout::GENERAL, image, vk::ImageLayout::GENERAL,
            &[image_copy(0, 16, 16, 1, 8, 8, 16, 16)]);
    }
    transfer_barrier(ctx);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_copy_image(cb, image, vk::ImageLayout::GENERAL, image, vk::ImageLayout::GENERAL,
            &[image_copy(1, 8, 8, 2, 0, 0, 16, 16)]);
    }
    transfer_barrier(ctx);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_blit_image(cb, image, vk::ImageLayout::GENERAL, image, vk::ImageLayout::GENERAL,
            &[blit], vk::Filter::NEAREST);
    }
    transfer_barrier(ctx);
    unsafe {
        ctx.device.cmd_copy_image_to_buffer(
            ctx.command_buffer, image, vk::ImageLayout::GENERAL, down.buffer, &down_regions);
    }
    ctx.submit_end()?;
    let got = |l: usize| -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(down_ptr.add(offsets[l] as usize), (mip_dim(l) * mip_dim(l) * 4) as usize)
        }
    };
    // Mips 0..2 exact; mip 3: blit region may take either texel of each 2x2
    // (rounding is implementation-defined for nearest), rest must be guard.
    for l in 0..3 {
        if let Some(i) = got(l).iter().zip(&model[l]).position(|(a, b)| a != b) {
            let px = i / 4;
            return Err(format!(
                "#81 same-image mip {l}: first mismatch at ({}, {}) got {:02x?} want {:02x?} \
                 (region {}; guard is {GUARD:#04x})",
                px as u32 % mip_dim(l), px as u32 / mip_dim(l),
                &got(l)[px * 4..px * 4 + 4], &model[l][px * 4..px * 4 + 4],
                if got(l)[px * 4] == GUARD { "guard region overwritten or copy missing" } else { "data differs" }
            ));
        }
    }
    let m3 = got(3);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let i = ((y * 8 + x) * 4) as usize;
            let v = [m3[i], m3[i + 1], m3[i + 2], m3[i + 3]];
            let ok = if x < 4 && y < 4 {
                let c = &blit_candidates[(y * 4 + x) as usize];
                v == c[0] || v == c[1]
            } else {
                v == [GUARD; 4]
            };
            if !ok {
                return Err(format!("#81 same-image blit mip 3: pixel ({x},{y}) got {v:02x?}"));
            }
        }
    }
    println!("same_alloc A: same-image mip copy, copy and nearest blit exact, guards preserved OK");
    ctx.destroy_buffer(up);
    ctx.destroy_buffer(down);
    unsafe {
        ctx.device.destroy_image(image, None);
        ctx.device.free_memory(mem, None);
    }
    Ok(())
}

fn two_images_one_allocation(ctx: &mut Ctx) -> Result<(), String> {
    const D: u32 = 32;
    let a = raw_image(ctx, D, D, 1)?;
    let b = raw_image(ctx, D, D, 1)?;
    let ra = unsafe { ctx.device.get_image_memory_requirements(a) };
    let rb = unsafe { ctx.device.get_image_memory_requirements(b) };
    let align = rb.alignment.max(ra.alignment).max(1);
    let off_b = ((ra.size.max(64 * 1024) + align - 1) / align) * align;
    let mem = unsafe {
        ctx.device.allocate_memory(
            &vk::MemoryAllocateInfo {
                allocation_size: off_b + rb.size,
                memory_type_index: ctx.memory_type,
                ..Default::default()
            },
            None,
        )
    }
    .map_err(|e| format!("alloc shared: {e:?}"))?;
    unsafe {
        ctx.device.bind_image_memory(a, mem, 0).map_err(|e| format!("bind A: {e:?}"))?;
        ctx.device.bind_image_memory(b, mem, off_b).map_err(|e| format!("bind B: {e:?}"))?;
    }
    let bytes = (D * D * 4) as u64;
    let up_a = ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let up_b = ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let dn_a = ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
    let dn_b = ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
    let (pa, pb) = (ctx.map(up_a.memory, bytes)?, ctx.map(up_b.memory, bytes)?);
    let (qa, qb) = (ctx.map(dn_a.memory, bytes)?, ctx.map(dn_b.memory, bytes)?);
    let mut pat_a = vec![0u8; bytes as usize];
    let mut pat_b = vec![0u8; bytes as usize];
    for y in 0..D {
        for x in 0..D {
            let i = ((y * D + x) * 4) as usize;
            pat_a[i..i + 4].copy_from_slice(&pattern(0x10, x, y));
            pat_b[i..i + 4].copy_from_slice(&pattern(0x80, x, y));
        }
    }
    unsafe {
        std::ptr::copy_nonoverlapping(pat_a.as_ptr(), pa, bytes as usize);
        std::ptr::copy_nonoverlapping(pat_b.as_ptr(), pb, bytes as usize);
    }
    let whole = |off: u64| mip_copy(off, 0, 0, 0, D, D);
    ctx.begin()?;
    general_barrier(ctx, a, 1);
    general_barrier(ctx, b, 1);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_copy_buffer_to_image(cb, up_a.buffer, a, vk::ImageLayout::GENERAL, &[whole(0)]);
        d.cmd_copy_buffer_to_image(cb, up_b.buffer, b, vk::ImageLayout::GENERAL, &[whole(0)]);
    }
    transfer_barrier(ctx);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        // A.left -> B.left and B.right -> A.right in the same submission.
        d.cmd_copy_image(cb, a, vk::ImageLayout::GENERAL, b, vk::ImageLayout::GENERAL,
            &[image_copy(0, 0, 0, 0, 0, 0, D / 2, D)]);
        d.cmd_copy_image(cb, b, vk::ImageLayout::GENERAL, a, vk::ImageLayout::GENERAL,
            &[image_copy(0, (D / 2) as i32, 0, 0, (D / 2) as i32, 0, D / 2, D)]);
    }
    transfer_barrier(ctx);
    unsafe {
        let d = &ctx.device;
        let cb = ctx.command_buffer;
        d.cmd_copy_image_to_buffer(cb, a, vk::ImageLayout::GENERAL, dn_a.buffer, &[whole(0)]);
        d.cmd_copy_image_to_buffer(cb, b, vk::ImageLayout::GENERAL, dn_b.buffer, &[whole(0)]);
    }
    ctx.submit_end()?;
    let ga = unsafe { std::slice::from_raw_parts(qa, bytes as usize) };
    let gb = unsafe { std::slice::from_raw_parts(qb, bytes as usize) };
    for y in 0..D {
        for x in 0..D {
            let i = ((y * D + x) * 4) as usize;
            let left = x < D / 2;
            let want_a = if left { &pat_a[i..i + 4] } else { &pat_b[i..i + 4] };
            let want_b = if left { &pat_a[i..i + 4] } else { &pat_b[i..i + 4] };
            if &ga[i..i + 4] != want_a {
                return Err(format!("#81 shared allocation: image A ({x},{y}) {:02x?} want {want_a:02x?}", &ga[i..i + 4]));
            }
            if &gb[i..i + 4] != want_b {
                return Err(format!("#81 shared allocation: image B ({x},{y}) {:02x?} want {want_b:02x?}", &gb[i..i + 4]));
            }
        }
    }
    println!("same_alloc B: two images in one allocation (B at offset {off_b}) exact OK");
    for buf in [up_a, up_b, dn_a, dn_b] {
        ctx.destroy_buffer(buf);
    }
    unsafe {
        ctx.device.destroy_image(a, None);
        ctx.device.destroy_image(b, None);
        ctx.device.free_memory(mem, None);
    }
    Ok(())
}
