# a5vk dEQP-VK findings

Issue numbers such as `#64` in this document belong to the tracker of the private
source repository, not to this one. They are external: do not look them up in
this repository's issues.

Binary: `deqp-vk` 1.4.7.2 (commit `bd3cef04`), `vulkan_headless` target, SHA-256 `8122a4ba93c8…c18c6`, run on the phone with ICD SHA `42791a83…` via `graphics/a5vk/cts-run.py` and `graphics/a5vk/cts-baseline.txt`.

## Run 1 (2026-12-19, 34 of 49 baseline cases before the runner stopped)

Pass 17, Fail 8, NotSupported 8, InfrastructureError 1. Raw QPA files stay local under `work/evidence/a5vk-cts/run1`.

| Case | Result | Cause (as reported) | Owner/area |
|---|---|---|---|
| `api.smoke.*` (8) | Pass | | |
| `info.device_features` | Fail | `robustBufferAccess` is mandatory and reported false | icd.rs features |
| `info.device_memory_properties` | Fail | single heap not DEVICE_LOCAL | icd.rs memory heaps |
| `info.device_properties` | Fail | limit minimums: maxDescriptorSet{Samplers 16<?, UniformBuffers, StorageBuffers, SampledImages, StorageImages}, framebuffer/sampledImage depth+stencil+noAttachments sample counts = 1, discreteQueuePriorities = 1, pointSize/lineWidthGranularity | icd.rs limits |
| `api.copy_and_blit.core.buffer_to_buffer.partial`, `.regions` | Fail | `vkQueueSubmit` returns VK_ERROR_UNKNOWN (buffer copy with offsets / multiple regions) | transfer.rs |
| `draw.renderpass.simple_draw.simple_draw_triangle_list`, `_triangle_strip` | Fail | image comparison difference 4145 (threshold 0.05) | graphics.rs / draw path |
| `draw.renderpass.simple_draw.simple_draw_instanced_triangle_list` | Fail | `vkQueueSubmit` VK_ERROR_UNKNOWN | draw path |
| `pipeline.monolithic.early_destroy.no_cache` | InfrastructureError | SSH exit 255 after 7.3 s; QPA truncated after shader compile/link. Phone uptime and GPU fault count (43) remained unchanged. A direct retry subsequently reproduced a process SIGSEGV (see Run 2). | rerun with the matched ICD and compiler shim |
| `api.buffer.suballocation.*.create.binding` (5) | NotSupported | sparse bindings (expected) | |
| `api.info.extended_flags_*` (2), `buffer_to_image.2d_images.whole_rgba8_uint` | NotSupported | extension / format support | |

## Known core conformance debt

The smoke cases demonstrate working native Vulkan on FD508, but the baseline
does not establish full Vulkan 1.0/1.1 conformance. The driver
now reports `robustBufferAccess`. When a device enables it, the compiler adds
these checks:

- **Uniform buffers:** a dynamic offset stays in the static range of its
  access. The compiler reports the extent of each block that the shader can
  read. If the descriptor is smaller, the driver binds a copy that has zeros
  after the end of the descriptor.
- **Storage buffers and storage texel buffers:** a load after the end returns
  zero. A store or an atomic after the end does nothing. Compute shaders get
  the size from the hardware descriptor. Graphics stages get it from a table
  after the push constants, which also gives them `.length()`.
- **Vertex buffers:** the fetch unit has the size of each buffer. An attribute
  that starts after the end reads zeros.

Likewise, descriptor-set count and sample-count minimum failures must be
resolved by actual supported layout/attachment behavior before increasing
advertised limits. Truthful corrections to the unified DEVICE_LOCAL heap,
discrete queue priorities and point/line granularity can proceed separately.
Basic occlusion queries and unresolved required core commands also remain
conformance gaps until implemented. Track these in #64/#65/#66, and keep
working Iced/wgpu/Wayland validation distinct from a full conformance claim.

## Run 2: early-destroy process crash investigation

The direct retry of `pipeline.monolithic.early_destroy.no_cache` terminated
with SIGSEGV, with no observed new GPU faults or handset reboot. The QPA
contains the vertex SPIR-V assembly for a dynamically indexed private array.
That shader compiled successfully in an isolated AArch64 QEMU compiler probe.
The probe revealed that the original shim returned only instruction words,
omitting the appended shader constant data used by IR3's internal UBO.
Commit `8ebdcf4` preserves the full binary and rejects truncated blobs. Commit
`cb72bd8` uploads ranges belonging to that internal UBO using the shader's
own data. The rebuilt shim compiled the exact shader with 192 words and a
constant-data offset of 640 bytes. The native compiler bridge regression
suite passed 7/7. Retest the original process crash with the matched runtime
before attributing its cause to either fix.

The host CTS runner now preserves an independently recorded remote exit status
when SSH returns 255, allowing a confirmed signal exit to be classified as
Crash even if the transport also failed.

## Run 3: group sweeps (installed ICD b5521345 + debug logging, 2026-12-19 23:00)

Ran whole groups on the phone with `deqp-vk --deqp-case=GROUP` (not through the runner). Totals:

| Group | Pass | Fail | NotSupported | Notes |
|---|---|---|---|---|
| `api.info.*` | 5596 | 156 | 4738 | of 10490 |
| `api.device_init.*` | 232 | 7 | 13 | of 252 |
| `draw.renderpass.simple_draw.*` | 2 | 2 | 0 | instanced variants fail at submit |
| `api.object_management.*` | — | — | — | SEGFAULT at `alloc_callback_fail_multiple.compute_pipeline` |
| `compute.basic.*` | 0/0 | | | group name does not exist; use `compute.pipeline.basic`/`compute.basic` check |

`api.info` failure clusters (156):
- 40 `unsupported_image_usage.optimal.storage_*`: formats we advertise as storage-capable must not (or the failing check expects a different result).
- 34 `image_format_properties.*` "Invalid dimensions for ND image" and 17 "Invalid maxArrayLayers for ND image": `vkGetPhysicalDeviceImageFormatProperties` maxExtent/maxArrayLayers inconsistent with our limits (e.g. 3D maxExtent, 1D/array layers).
- ~25 `format_properties.*_uint/_sint/srgb/unorm`: mandatory optimal-tiling features missing (BLIT_SRC/DST, COLOR_ATTACHMENT, SAMPLED_IMAGE, STORAGE...) for R8/R8G8/R32/R32G32/R32G32B32A32 uint formats.
- 9 `format_properties.r32g32b32_*`: bufferFeatures must include VERTEX_BUFFER_BIT.
- b4g4r4a4 pack16 required features missing.

`device_init`: 6x "Enabling unsupported features didn't return VK_ERROR_FEATURE_NOT_PRESENT" (variable_pointers etc.) and the core `fullDrawIndexUint32` case: fixed by feature-chain validation (features.rs integration). 1x `enumerate_devices_alloc_leak`.

`simple_draw_instanced_*`: root cause is `resolve_stage_ubos` failing for ubo ranges on the shader constant-data UBO (`consts_ubo_idx`); fix spec sent to the icd.rs owner.

## Run 4: matched-runtime group results (2026-12-20)

ICD built from HEAD with the packaged compiler shim 0bf47e02 (specialization constants, conditional-UBO pointer reservation, static descriptor arrays, shared-memory atomics and global-load fixes). All numbers from `deqp-vk --deqp-case=GROUP` on the phone, 0 new GPU faults unless noted.

| Group | Result | Change since Run 3 |
|---|---|---|
| `compute.pipeline.basic.*` | 44 pass / 8 fail / 29 NotSupported (81) | was a crash; the 8 are all storage-image formats |
| `draw.renderpass.simple_draw.*` | 4/4 pass | instanced draws fixed (VFD instance system value) |
| `pipeline.monolithic.early_destroy.*` | 4 pass / 5 NotSupported | was 4 fail: vertex-only pipelines with rasterizerDiscardEnable |
| `api.smoke.*` | 8/8 pass | unchanged |
| `api.device_init.*` | 239 pass / 0 fail / 13 NotSupported | was 232/7 |
| `api.command_buffers.*` | 43 pass / 5 fail / 83 NotSupported | no longer crashes |
| `api.info.*` | 5642 pass / 110 fail / 4738 NotSupported | was 156 fail |
| `api.object_management.*` | 172 pass / 199 fail / 85 NotSupported | no longer crashes; 126 fail with EXTENSION_NOT_PRESENT in `createDeviceInternal` |

Open failures, by cause:
- Storage images and extra formats: `compute.pipeline.basic` copy_image_to_ssbo / ssbo_to_image / image_atomic_op / image_barrier (8), `createImage` FORMAT_NOT_SUPPORTED in `object_management` (30 FEATURE_NOT_PRESENT for 1D/3D/cube images; 13+6 `createRenderPass`/`createImage` FORMAT_NOT_SUPPORTED), `command_buffers.render_pass_continue*` (R8G8B8A8_UINT render target).
- Queries: `createQueryPool` FEATURE_NOT_PRESENT (`command_buffers.record_query_precise_w_flag`, `object_management.single.query_pool`).
- `object_management` device creation with extra extensions: 126 cases fail in `createDeviceInternal` with EXTENSION_NOT_PRESENT; the extension that CTS requests has not been identified yet.
- Single cases: `secondary_push_descriptor_set_with_template` queueSubmit ERROR_UNKNOWN; `many_indirect_draws_on_secondary` wrong colour; `trim_command_pool_secondary`.
- Not yet run: `api.buffer`/`api.image` families beyond the baseline, `memory.*`, `pipeline.*` beyond early_destroy, `renderpass*`, `dynamic_state`, `ubo`/`ssbo` shader-layout groups, and the full dEQP-VK conformance list.

## Intermittent wrong-pixel flake (open)

About 3-6 percent of `xp8-vktransfer` runs fail one of its depth or push-descriptor checks; `xp8-vktri` showed it once in about 100 runs. Evidence, in order:
- Rate is the same with CPU and GPU clears (7/120 vs 4/120) and with or without the earlier per-draw idle experiments, so it is not the clear path.
- Two failure classes. (a) Garbage pixels in colour images, always the same value `[168,140,12x,63]` (little-endian float 0x3F788CA8, about 0.971): stale depth-like data read back from a colour image. (b) The near-first depth test passing the far draw (centre `[0,255,0,255]`, wanted `[255,0,0,255]`).
- Flushing COLOR, DEPTH and CACHE timestamps plus wait-for-idle at the end of every graphics job (commit c162158, `A5VK_FLUSH_EVERY_SUBMIT=0` disables it) removed class (a): 0/200 versus 6/200. Total failures 5/200 versus 11/200. Class (b) remains, all 5 failures.
- PM4 dumps (`A5VK_DUMP_DIR`) of a failing run and three passing runs of the same binary are byte-identical for all 22 submissions, including every IOVA. The difference is therefore hardware or cache state that the stream does not set. LRZ state, which the driver never programs, is the current suspect.

## Run 5: fa3805b, matched ABI v4 (2026-12-20)

Clean build of `fa3805b` with compiler shim `171271ea` and worker `09608edd`, in-process compiler, microSD install, 0 new GPU faults. This checkpoint adds the RB_CCU_CNTL fix, pipeline_creation_cache_control, R32_UINT storage images, occlusion queries, D16 depth, more render-target formats, and 1D/3D/cube images.

| Group | Result | Run 4 |
|---|---|---|
| `api.smoke.*` | 8/8 | 8/8 |
| `draw.renderpass.simple_draw.*` | 4/4 | 4/4 |
| `compute.pipeline.basic.*` | 52 pass / 0 fail / 29 NS | 44 / 8 / 29 |
| `api.command_buffers.*` | 46 pass / 2 fail / 83 NS | 43 / 5 / 83 |
| `api.object_management.*` | 350 pass / 18 fail / 49 NS | 172 / 199 / 85 |
| `api.device_init.*` | 239 / 0 / 13 | 239 / 0 / 13 |
| `api.info.*` | 5633 pass / 119 fail / 4738 NS | 5642 / 110 / 4738 |
| `query_pool.occlusion_query.*` (a0c07fb) | 52 pass / 65 fail / 95 NS, then SIGSEGV at `get_reset_results_conservative_size_32_wait_queue_with_availability_draw_points` | not run |

Open items: `buffer_view_{uniform,storage}_r8g8b8a8_unorm` (texel buffers, shim fix in progress); `many_indirect_draws_on_secondary` wrong colour; `secondary_push_descriptor_set_with_template` submit ERROR_UNKNOWN; `api.info` regressed by 9 (`image_format_properties` 1D/2D/3D limits, four `format_properties.r8g8b8a8_*`); occlusion query results (`basic_conservative` returns 0, 64 `copy_*` cases, the segfault above, `occlusionQueryPrecise` false skips 125 cases).

## Intermittent depth failure: resolved

The near-first depth failure was an `RB_CCU_CNTL=0` aliasing of the colour and depth CCU regions, not a stale-cache or LRZ problem. Repro: `XP8_ONLY_DEPTH=1 XP8_DEPTH_REPEAT=N xp8-vktransfer` (add `XP8_DEPTH_D16=1` for D16). At 700 MHz it failed 40%, and 0% at 19.2 MHz. The fix (`RB_CCU_CNTL=0x00056080`) gives 0/600 at the default governor and 0/600 at 700 MHz for D32, and 0/300 for D16. Bit 28 (`0x10000000`, `0xb0056080`) also stops the race but breaks colour exactly (`api.smoke` 4/8), so it must stay clear.

## Run 6 and M5 gate baseline (2026-12-20)

Matched ABI v5 builds (`defc2c7` → `599b7cb`), 0 new GPU faults. Pass/fail/not-supported:

| Group | Before | After |
|---|---|---|
| `api.smoke` | 8/0/0 | 8/0/0 |
| `api.object_management` | 366/0/49 | 366/0/49 |
| `api.command_buffers` | 47/1/83 | 48/0/83 |
| `api.info` | 5634/118/4738 | 5693/59/4738 |
| `compute.pipeline.basic` | 52/0/29 | 52/0/29 |
| `query_pool.occlusion_query` | 84/199/158 | 283/0/158 |
| `draw.renderpass.basic_draw` | 104/50/177 | 154/0/177 |
| `draw.renderpass.indirect_draw` | 91/44/237 | 135/0/237 |
| `draw.renderpass.instanced` | 0/24/992 | 24/0/992 |
| `draw.renderpass.multiple_clears_within_render_pass` | 0/18/126 | 18/0/126 |
| `synchronization.smoke` | 5/3/4 | 8/0/4 |
| `texture.texel_buffer` | 0/9/14 | 15/0/8 |
| `texture.explicit_lod` | 0/217/163 | 159/58/163 |
| `texture.mipmap` | 0/225/288 | 9/216/288 |
| `renderpasses.renderpass1.remaining_array_layers` | 0/9/4 | 0/9/4 |

Causes found this run: the point-size clamp (occlusion), `LINEHALFWIDTH` (lines), indirect stride/zero-count, `VK_WHOLE_SIZE` fill, push constants, storage texel width 0 at multiples of 32768. Still open: mipmap errors are thin stripes at quad edges (about 2.5% of pixels, so addressing is right and implicit LOD is wrong), the B8G8R8A8 sampled view returns raw byte order, 14 sampled formats are unsupported, and `remaining_array_layers` fails inside the ICD submit path.

## Run 7: final matched ABI v5 packages (`feaa0f62` + `afc58c10`, 2026-12-20)

Two matched ABI v5 runtime packages tested back-to-back on the XP8800 handset (`shim 52e3a02185971bf7`, `worker df729a719eacb0f3`, **0 new GPU faults** across all runs):
- **`feaa0f62a6c9ec4d`** (`67ecf38`): full CTS sweep including `api.info`, `api.command_buffers`, `draw.renderpass.indirect_draw`, `draw.renderpass.*instanced.*`, `synchronization.smoke`, `texture.texel_buffer`, and 3D volume slice clears.
- **`afc58c10c55f1114`** (`81c52ea`): adds 3D `TYPE_2D_ARRAY_COMPATIBLE` color attachments in `execute_draw`, re-verifies core CTS groups, opt-in `A5VK_COMPILER_WORKER` phone smoke (`#71`), candidate launch flags (`A5VK_CACHE_DRAW_BOS=1 A5VK_CACHE_DRAW_MAPPINGS=1 A5VK_REUSE_UBO_MAPPINGS=1`), and 400x depth stress (`simple_ondemand` + 700 MHz `performance`).

| Group | `feaa0f62` (`67ecf38`) | `afc58c10` (`81c52ea`) | Notes |
|---|---|---|---|
| `api.smoke.*` | 8/0/0 | 8/0/0 | |
| `api.object_management.*` | 366/0/49 | 366/0/49 | |
| `api.command_buffers.*` | 48/0/83 | — | Verified on `feaa0f62` |
| `compute.pipeline.basic.*` | 52/0/29 | 52/0/29 | Also **52/0/29** under `A5VK_COMPILER_WORKER` on `afc58c10` |
| `draw.renderpass.basic_draw.*` | 154/0/177 | 154/0/177 | |
| `draw.renderpass.indirect_draw.*` | 135/0/237 | — | Verified on `feaa0f62` |
| `draw.renderpass.*instanced.*` | 84/0/1116 | — | Verified on `feaa0f62` |
| `synchronization.smoke.*` | 8/0/4 | — | Verified on `feaa0f62` |
| `texture.texel_buffer.*` | 15/0/8 | — | Verified on `feaa0f62` |
| `texture.explicit_lod.*` | 187/0/190 | 187/0/190 | BGRA/packed16 swap fix (`f1a9c43`) |
| `texture.mipmap.*` | 225/0/288 | 225/0/288 | Fragment `nir_shader_gather_info` `need_pixlod` fix (`347d1ec`) |
| `image.load_store.with_format.2d_array.r32_uint_single_layer*` | 2/0/0 | 2/0/0 | Nonzero mip/layer 2D `R32_UINT` storage (`a796d03`) |
| `renderpasses.renderpass1.remaining_array_layers.*` | 1/8/4 | **9/0/4** | 3D slice clears (`67ecf38`) + 3D `TYPE_2D_ARRAY_COMPATIBLE` draw (`81c52ea`) |
| `query_pool.occlusion_query.*` (default) | 283/0/158 | 283/0/158 | `occlusionQueryPrecise` stays opt-in |
| `query_pool.occlusion_query.*` (`A5VK_OCCLUSION_PRECISE=1`) | 382/3/56 | 382/3/56 | Opt-in only; late-Z (`99466ac`) cleared all 20 discard cases; 3 remaining fails are `blit`, `no_attachments_single_sample`, `resolve` (`stride_zero` was only printed via the parser's summary line) |
| `api.info.*` | 5696/56/4738 | — | Down from 74 fail (`7b0ad73` + `86f0935`: sampled-only `sampleCounts`, `D16`/`R32_UINT` 2D mip pyramid, `IDProperties`); remaining 56 are unimplemented mandatory `format_properties.*` formats + honest non-2D `R32_UINT` storage rejections |

Core runtime & stress verification on `afc58c10` (`faults_total+=0`):
- **Core apps (default flags & candidate flags `A5VK_CACHE_DRAW_BOS=1 A5VK_CACHE_DRAW_MAPPINGS=1 A5VK_REUSE_UBO_MAPPINGS=1`)**: `xp8-vktri` center `[255, 0, 0, 255]`, `xp8-vktransfer` all transfer/glyph/MSAA/push/depth checks passed, `xp8-vktest --texel-buffer` exit 0.
- **Opt-in `A5VK_COMPILER_WORKER` phone smoke (`#71`)**: `xp8-vktri` `[255, 0, 0, 255]`, `xp8-vktransfer` all passed, `compute.pipeline.basic.*` **52/0/29** (`faults+=0`).
- **400x depth stress (`XP8_ONLY_DEPTH=1`)**: `default-gov baseline 100/100`, `default-gov flags 100/100`, `700MHz baseline 100/100`, `700MHz flags 100/100` (governor restored to `simple_ondemand`).

The remaining validation scope includes the full CTS suite, additional texture and synchronization cases, and the Iced interactive and soak qualification. The earlier helper-lane, BGRA, sampled-format and layered-rendering failures are resolved in this checkpoint.

### Bounded texture-filtering subset on `afc58c10` (2026-12-20)

0 GPU faults. `texture.filtering.2d.formats.r8g8b8a8_unorm` 6/0/12, `texture.filtering.2d.sizes` 36/0/72, `texture.filtering.cube` 368/0/1280 (pass/fail/not supported). The broad groups (swizzle, shadow, compressed, dynamic-rendering draw, synchronization op/signal-order/timeline, renderpass2, dynamic-rendering renderpasses) were deliberately not run: the script was stopped before them to avoid hours of unrequested conformance runs. Logs are on the phone in `/tmp/qb_*.out`.

## Run 8: storage images, BC compression, depth/shadow, and packed `D24S8` (`3b4d04a9` → `e492b110`, 2026-12-20)

All Run 8 candidates were tested isolated under `/tmp` on the XP8800 microSD without replacing the pinned Iced Vulkan-default runtime (`7f5f2271` / `22b40a0` via `91-vulkan-default.conf`, which stayed active throughout; operator physical interface checks remain pending).

- **`3b4d04a9` (`95b00cc`, shim `b6e07cdc`)**: raw-word `RG32` / `RGBA8_SNORM` storage images + dimensional (`1D`/`1D_ARRAY`/`2D_ARRAY`/`CUBE`/`3D`) storage images + opt-in BC (`A5VK_BC=1`), **0 new GPU faults**.
- **`28992234` (`216d42b`) — zero-attachment experiment reverted**: opt-in `A5VK_ZERO_ATTACHMENT_DRAWS=1` dummy depth backing caused 3 GPU hangs (`faults 60 → 63`) on `no_attachments_single_sample` and was reverted in `07c56b3`. Zero-attachment draws remain cleanly rejected with `VK_ERROR_FEATURE_NOT_PRESENT` (0 faults); `occlusionQueryPrecise` remains opt-in (`A5VK_OCCLUSION_PRECISE=1`, `384/1/56`).
- **`c4cc16c9` (`0b2913d`) → `7424a541` (`9cc4dd5` + `2dab9b8`)**: replaced silent-noop `RB_2D` depth copies with A508-verified GPU shader depth upload (`FRAG_RESULT_DEPTH` + fullscreen depth-only draw) / compute `textureLod` readback, added `TEX_CONST_3_TILE_ALL` on depth views (`2dab9b8`), wired depth `vkCmdCopyImage` / nearest `vkCmdBlitImage` + truthful `D16_UNORM`/`D32_SFLOAT` `TRANSFER_SRC`/`BLIT_SRC`/`BLIT_DST` (`9cc4dd5`), and captured 8 synthetic `TILE5_3` ramps (`0dbb908`, pitches 256/512/768 across `64x64`, `33x35`, `128x64`, `129x65`), matching the 4 KiB macrotile + 4×4 bank-XOR + Morton 4×4 formula with **0 mismatches**.
- **`e492b110` (`420cbf4`, shim `b6e07cdc`, worker `df729a71`)**: BC promoted to default (`A5VK_BC=0` to disable), exact CPU `TILE5_3` depth copy (`A5VK_CPU_DEPTH_COPY=1`), and opt-in `D24_UNORM_S8_UINT` (`A5VK_D24S8=1`) with front/back stencil PM4 + dynamic masks (`bb77599`), **0 new GPU faults**.

| Group / Check | `3b4d04a9` (`95b00cc`) | `7424a541` (`9cc4dd5`) | `e492b110` (`420cbf4`) | Notes |
|---|---|---|---|---|
| `api.smoke.*` | 8/0/0 | 8/0/0 | 8/0/0 | |
| `api.object_management.*` | — | — | 366/0/49 | |
| `compute.pipeline.basic.*` | — | — | 52/0/29 | |
| `draw.renderpass.basic_draw.*` | — | — | 154/0/177 | |
| `query_pool.occlusion_query.*` (default) | — | — | 283/0/158 | `PRECISE` opt-in `384/1/56` (0 faults) |
| `texture.mipmap.*` | — | — | 225/0/288 | |
| `image.load_store` (`R32` wildcard) | **216/0** | — | **216/0** | 1D/1D-array/2D/2D-array/cube/3D |
| `image.load_store` (`RGBA8` incl. `SNORM`) | **96/0** | — | — | Raw-word lowering (`95b00cc`) |
| `image.load_store` (`RG32`) | **72/0** | — | — | Raw-word lowering (`95b00cc`) |
| `texture.shadow.2d.*` | — | **96/0** | **96/0** | `TILE_ALL` (`2dab9b8`) cleared all 16 small-mip fails |
| `texture.shadow.cube.*` | — | **96/0** (`c4cc16c9`) | — | |
| `texture.compressed` (BC) | targeted pass (`A5VK_BC=1`) | **96/0** + 4/4 blit/copy (`A5VK_BC=1`) | **96/0** (default) | Promoted default in `420cbf4` |
| Depth `D16`/`D32` diag + nearest blits | — | 1024/1024 + **2/2** blits | 1024/1024 (shader + CPU raw) + blits pass | |
| `api.info.*` | — | `d16_unorm`, `d32_sfloat` pass | **5751/1** (default) | Only `depth_stencil` fails at default; passes under `A5VK_D24S8=1` |
| `A5VK_D24S8=1` (`XP8_D24S8_DIAG=1` + CTS) | — | — | **PASS** (0 faults) | Depth 1024/1024, stencil 1024/1024, stencil `EQUAL` draw, `api.info` `depth_stencil`, D24 shadow, 2 stencil pipelines, stencil sampling |

### Combined matched runtime checkpoint (`5a1d15ac` → `3f545665`, 2026-12-20)

Two matched ABI v5 runtime packages validated side by side under `/tmp` on the XP8800 microSD. During these isolated tests the installed Iced Vulkan-default runtime was **`7f5f2271`** / `22b40a0` via `91-vulkan-default.conf`.

- **`5a1d15ac`** (`ae91bec`, shim `b6e07cdc`, worker `df729a71`): promoted `D24_UNORM_S8_UINT`, exact raw `TILE5_3` depth copy, and BC compression to default; passed **`api.info.*` 5752/0/4738**, **`api.command_buffers.*` 52/0/79** (including all 4 new large `D24S8` draw-recording cases up to 262,144 draws), `texture.compressed` BC **96/0**, `texture.texel_buffer` **15/0**, `query_pool.occlusion_query` **283/0**, `image.load_store` R32 **216/0**, and depth stress **100/100** at default governor + **100/100** at 700 MHz. The expanded `texture.shadow.*` sweep uncovered 108 `2d_array` shadow fails (missing IR3 float array `+0.5` rounding) and 1 `texel_replacement.d32_sfloat` IOMMU read fault at `iova=0` (`faults 63 → 64`, `CLAMP_TO_BORDER` with unset `TPL1_TP_BORDER_COLOR_BASE_ADDR`).
- **`3f545665`** (`2f53f88`, shim `7c6cd5a9`, worker `df729a71`; 148/148 host unit + 27/27 native & QEMU AArch64 bridge tests passing, **0 new GPU faults**): adds IR3 floating array `+0.5` rounding (`55ce962`) and the standard 6-entry `VkBorderColor` table + `TPL1_TP_BORDER_COLOR_BASE_ADDR` (`9413c02` + `55fe8dd`).

| Group / Check | `5a1d15ac` (`ae91bec`) | `3f545665` (`2f53f88`) | Notes |
|---|---|---|---|
| `api.info.*` (default) | **5752/0/4738** | **5752/0/4738** | 0 failures across all supported `api.info` cases |
| `api.smoke.*` | 8/0/0 | 8/0/0 | |
| `api.object_management.*` | 366/0/49 | 366/0/49 | |
| `api.command_buffers.*` | **52/0/79** | — | Verified on `5a1d15ac` (+4 large `D24S8` cases incl. 262,144 draws) |
| `compute.pipeline.basic.*` | 52/0/29 | 52/0/29 | |
| `draw.renderpass.basic_draw.*` | 154/0/177 | 154/0/177 | |
| `texture.mipmap.*` | 225/0/288 | 225/0/288 | |
| `texture.explicit_lod.*` | 187/0/190 | — | 187/0/190 rerun on ICD `5a1d15ac` with new shim `7c6cd5a9` |
| `texture.shadow.2d.*` | 144/0/624 | 1/0 representative | Full 144/0/624 rerun on ICD `5a1d15ac` with shim `7c6cd5a9`; D16 + D24S8 + D32 |
| `texture.shadow.cube.*` | 144/0/1392 | 1/0 representative | Full 144/0/1392 rerun on ICD `5a1d15ac` with shim `7c6cd5a9`; D16 + D24S8 + D32 |
| `texture.shadow.2d_array.*` | 36/108/624 | 1/0 representative | Full 144/0/624 rerun on ICD `5a1d15ac` with shim `7c6cd5a9`; fixed by `55ce962` (`+0.5` array coord rounding) |
| `texel_replacement.d32_sfloat` (`CLAMP_TO_BORDER`) | FAIL (1 `iova=0` fault) | **PASS** (**0 faults**) | Fixed by `9413c02` + `55fe8dd` (`VkBorderColor` table) |
| `texture.compressed` (BC default) | **96/0** | — | Verified on `5a1d15ac` |
| `texture.texel_buffer.*` | 15/0/8 | — | Verified on `5a1d15ac` |
| `image.load_store` (`R32` wildcard) | **216/0** | — | Verified on `5a1d15ac` |
| `query_pool.occlusion_query.*` (default) | 283/0/158 | — | `A5VK_OCCLUSION_PRECISE=1` remains opt-in (`384/1/56`, zero-attachment guarded) |
| Default `D24S8` / `D16` / `D32` diag + depth stress | 1024/1024 + 200/200 stress | `xp8-vktransfer` pass; 200/200 stress | Final stress 100/100 at the default governor and 100/100 at 700 MHz with the three cache flags, 0 new faults, governor restored |

The final combined test window ended with GPU fault counter 64, unchanged
throughout all `3f545665` runs, and the Iced session active. In-process and
worker-mode triangle smoke passed. The pinned Iced process was still running
after 1h51m with 27.2 MB RSS and the private driver mapped. This was concurrent
bench stability evidence during the isolated tests; the formal 24-hour
Iced soak is pending.

### Persistent deployment

After operator approval on 2026-12-20, `3f545665` was installed on the
microSD with the exact matched shim and worker. All installed component
hashes match the host manifest. The former set is retained as `.m45` files
under `/usr/local/lib/xp8-vulkan/`. The restarted Vulkan-default Iced session
displayed Home correctly and passed a ten-minute idle check (1.32% CPU,
19.6 MB RSS, zero new GPU faults, no unexpected fallback or panic).
Per-frame timing was disabled. See [Iced qualification](a5vk-iced-qualification.md).

Open items remaining outside this driver checkpoint:
- Opt-in `A5VK_OCCLUSION_PRECISE=1` zero-attachment draw (`no_attachments_single_sample`, cleanly guarded with `VK_ERROR_FEATURE_NOT_PRESENT` and 0 faults).
- Operator-run physical Iced UI checks (Info pages, on-screen keyboard, 30 s video, blank/wake) and long soak.

## Run 9: isolated WSI acquire fix (`3ed87a98`, 2026-12-20)

Commit `2d0f061` addresses #84/#85 with bounded acquire waits outside
device/global surface locks, per-target lifetime/dispatch synchronization,
pending presentation release flags and transactional acquire signalling.
Host tests passed 152/152, shader bridge 27/27 native and AArch64 QEMU, and
runtime packaging tests passed. The matched staged driver `3ed87a98` uses
the same `7c6cd5a9` shim and `df729a71` worker.

On the XP8800, the isolated package passed the border texel replacement,
representative array/2D/cube shadow cases, triangle, transfer and worker
triangle smoke. API smoke 8/0, object management 366/0, compute 52/0,
basic draw 154/0, mipmap 225/0 and API-info 5752/0/4738 all passed. There
were zero new GPU faults during these tests (baseline 67).

An independent Wayland burst client presented one frame before labwc
aborted following an innocent GLES GPU reset and wlroots renderer teardown
assertion. Kernel fault counter remained 67. The three prior fault lines
were attributable to a separate Bevy workload on `3f545665` before this
candidate was staged (#89). A delayed reset notification is a plausible
explanation for the compositor abort, but causation is unverified (#91).
The session automatically recovered on its installed `3f545665` runtime;
installed hashes were verified unchanged. No further live WSI tests were
run. Lifecycle and blank/wake hardware validation are still outstanding.
