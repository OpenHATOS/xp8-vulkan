# Adreno 508 (`A508`) Deep-Dive Research & Vulkan Driver Planning

> **Scope:** Hardware architecture, register/ISA documentation, firmware, `drm/msm` kernel interface, known silicon quirks on the Sonim XP8 (`SDM630`), and architectural options for building an open-source **Adreno 508 Vulkan 1.0/1.1 driver**.
> **Sources:** Mesa 26.3.1 source (the verified release archive `mesa-26.3.1.tar.xz`), XP8 device tree ([`kernel/dts/sdm630-sonim-xp8.dts`](../kernel/dts/sdm630-sonim-xp8.dts)), XP8 Freedreno bring-up ([`graphics/freedreno/`](../graphics/freedreno/README.md)), [`docs/hardware.md`](hardware.md), [`docs/phase-5-report.md`](phase-5-report.md), and upstream Mesa/Freedreno/Turnip documentation.
>
> **Implementation plan:** See [`adreno-508-rust-vulkan-plan.md`](adreno-508-rust-vulkan-plan.md) for the Rust Vulkan ICD plan, compiler bridge, milestones, and issue sequencing.

---

## 1. Hardware & Microarchitecture (Verified Against Mesa 26.3.1)

The **Adreno 508** (`GPUId(508)`, `CHIP.A5XX`, `FD508`) is the integrated GPU in the **Qualcomm Snapdragon 630 (`SDM630`)**. It belongs to the **A5xx (5th-generation Adreno / Oxili lineage)** architecture — the final generation before Qualcomm's major Command Processor (`SQE`) and bindless descriptor redesign in A6xx.

### Exact Hardware Parameters (`src/freedreno/common/freedreno_devices.py`)

| Parameter | Adreno 508 (`GPUId(508)`) | Notes |
|---|---|---|
| Architecture family | `CHIP.A5XX` | Shares ISA & PM4 structure with A505/A506/A510/A530/A540 |
| Shader Processor (SP) cores | `1` (`num_sp_cores = 1`) | Also `num_ccu = 1` (1 Color/Depth Cache Unit) |
| FP32 ALUs | `96` (up to `650 MHz`, ~`124.8 GFLOPS`) | Double the A506 (48 ALUs) |
| Wave size & granularity | `threadsize_base = 32`, `wave_granularity = 2` | Launches waves in pairs (unlike A505/A506 where `wave_granularity = 1`) |
| Fibers per SP | `1024` (`64 * 16`) | Used for private/scratch memory sizing (`PVT_MEM`) |
| Vector register file | `reg_size_vec4 = 64` | 64 full-precision `vec4` registers (or half-precision `hr*` aliased) |
| Compute shared memory (LM) | `32 KiB` (`cs_shared_mem_size = 32768`) | Shared with const regs in Local Buffer (LB) |
| Tile & GMEM alignment | `tile_align_w = 64`, `tile_align_h = 32` | `gmem_align_w = 64`, `gmem_align_h = 32` |
| Max tile size | `1024 × 1024` | `tile_max_w = 1024`, `tile_max_h = max_bitfield_val(16, 9, 5)` |
| Visibility Stream Compressor (VSC) pipes | `16` (`num_vsc_pipes = 16`) | Hardware binning visibility streams |
| Highest bank bit | `14` (`highest_bank_bit = 14`) | Memory controller bank swizzling for tiled/UBWC surfaces |
| Memory interface | Dual-channel 16-bit LPDDR4/4X (10.6 GB/s) | Shared system RAM via `kgsl_smmu` IOMMU |
| Rendering modes | FlexRender: **GMEM (TBDR)** + **Sysmem (bypass)** | GMEM on-chip tile SRAM cuts LPDDR4 bandwidth dramatically |
| Compression | **UBWC** (Universal Bandwidth Compression) | Hardware lossless color/depth/texture compression |
| Proprietary API baseline | OpenGL ES 3.1+AEP/3.2, OpenCL 2.0, **Vulkan 1.0/1.1** | Proves the silicon *can* execute Vulkan 1.0/1.1 |

### Known Adreno 508 Silicon Quirks (Observed on This XP8 Unit)

1. **Sysmem `RB_CCU_CNTL` bit-28 color corruption:**
   - In `fd5_gmem.c`, setting `RB_CCU_CNTL = 0x10000000` (bypass mode) on A508 3D draws corrupts linear framebuffer color writes (XR24 and AR24). Clearing bit 28 (`0x0`) for A508 draw batches fixes it ([`graphics/freedreno/mesa-26.3.1-a508-sysmem-ccu.patch`](../graphics/freedreno/mesa-26.3.1-a508-sysmem-ccu.patch)).
2. **Sysmem dynamic texture upload (`glTexSubImage2D`) glyph drops:**
   - Even with `RB_CCU_CNTL` patched, partial texture uploads to a live glyph atlas drop individual glyphs under sysmem mode, requiring `FD_MESA_DEBUG=gmem` for FemtoVG ([`graphics/freedreno/README.md`](../graphics/freedreno/README.md)). Any Vulkan driver must handle cache flushes (`UCHE`/`TP` invalidation) and GMEM vs sysmem coherency explicitly on A508.

---

## 2. Schematics, Register Databases, and Reference Material

Qualcomm does **not** publish public schematics, RTL, or an Adreno 5xx Programmer's Reference Manual. However, the open-source ecosystem already has **nearly complete** documentation of the A5xx programming interface:

| Resource | Location / Source | What It Gives Us |
|---|---|---|
| **A5xx Register XML (`rnndb`)** | Mesa `src/freedreno/registers/adreno/a5xx.xml` + `adreno_pm4.xml` | Complete register addresses, bitfields, enums, and PM4 packet definitions for A5xx (CP, VFD, VPC, GRAS, RB, SP, TPL1, UCHE, HLSQ, PC, VSC, LRZ). |
| **A5xx Perf Counters** | Mesa `src/freedreno/registers/adreno/a5xx_perfcntrs.json` | Hardware performance counter selectors for profiling/debugging. |
| **A5xx Gallium3D Driver (`fd5`)** | Mesa `src/gallium/drivers/freedreno/a5xx/fd5_*.c` (26 files) | Working reference sequences for every GPU block: `fd5_gmem.c` (binning, GMEM load/store, sysmem), `fd5_draw.c`, `fd5_emit.c`, `fd5_program.c`, `fd5_texture.c`, `fd5_image.c`, `fd5_compute.c`, `fd5_blitter.c`, `fd5_blend.c`, `fd5_zsa.c`, `fd5_rasterizer.c`, `fd5_format.c`, `fd5_query.c`. |
| **A5xx Surface Layout (`fdl`)** | Mesa `src/freedreno/fdl/fd5_layout.c` | Exact macrotile, UBWC, mipmap, pitch, and slice alignment math for A5xx. |
| **Adreno Shader Compiler (`ir3`)** | Mesa `src/freedreno/ir3/` | Full NIR → A5xx machine ISA compiler, assembler, disassembler (`disasm-a3xx.c`), register allocator, scheduler, and delay-slot legalizer. |
| **Linux `drm/msm` Kernel Driver** | Linux `drivers/gpu/drm/msm/adreno/a5xx_*.c` | GPU init, zap shader, PFP/PM4/GPMU loading, preemption, crash-dump (`devcoredump`), SMMU pagetables, GEM/syncobj submission. |
| **Proprietary Android Blob (Reference)** | XP8 stock `system_a` / `vendor` backup (`libvulkan_adreno.so` / `vulkan.sdm630.so`) | Clean-room behavioral reference if ever needed via KGSL/command-stream dumps (keep private/offline; never ship). |

---

## 3. Firmware & Boot Sequence on the Sonim XP8

From [`kernel/dts/sdm630-sonim-xp8.dts`](../kernel/dts/sdm630-sonim-xp8.dts#L204-L210) and [`docs/phase-5-report.md`](phase-5-report.md#L68-L80), the XP8's GPU firmware stack is **already working on mainline Linux**:

1. **Zap Shader (`qcom/a508_zap.mdt` + `.b00`–`.b02`):**
   - Loaded into reserved memory `zap_shader_region: gpu@fe49c000` (56 KiB) and authenticated by TrustZone via SCM (`qcom_scm_pas_*`).
   - Transitions the A508 out of boot-time secure mode into non-secure mode so normal command streams can execute.
2. **Command Processor Microcode (`a530_pfp.fw`, `a530_pm4.fw`):**
   - A508 uses the upstream `a530` Prefetch Parser (`PFP`) and Micro Engine (`PM4`/ME) firmware from `linux-firmware`.
   - Unlike A6xx (which replaced PFP+ME with a single programmable `SQE` microcontroller running `a630_sqe.fw`), A5xx splits packet fetching (`PFP`) and execution (`ME`).
3. **GPMU (`a530_gpmu.fw2`):**
   - Graphics Power Management Unit microcode handles autonomous clock gating / power management.
4. **IOMMU (`kgsl_smmu`) & Clocks (`gpucc`):**
   - `kgsl_smmu` gives each DRM file descriptor (process) its own GPU virtual address space (per-process pagetables), which is essential for Vulkan memory isolation.

---

## 4. Kernel Driver (`drm/msm`) Readiness for Vulkan

Good news: **no major kernel rewrite is required to start a Vulkan 1.0/1.1 driver on A508.** The existing mainline `drm/msm` driver already provides:

- **Command submission:** `DRM_IOCTL_MSM_GEM_SUBMIT` with `MSM_SUBMIT_BO_READ` / `MSM_SUBMIT_BO_WRITE` / `MSM_SUBMIT_BO_DUMP`, multiple command buffers (IB1/IB2) per submit, and `submitqueue` priority levels.
- **Synchronization:** `drm_syncobj` (binary + timeline semaphores, `MSM_SUBMIT_SYNCOBJ_IN` / `MSM_SUBMIT_SYNCOBJ_OUT`, `sync_file` import/export for Wayland explicit sync).
- **Memory management:** `MSM_GEM_NEW` (`MSM_BO_WC`, `MSM_BO_CACHED`, `MSM_BO_GPU_READONLY`), `MSM_GEM_INFO` (`MSM_INFO_GET_IOVA`, `MSM_INFO_SET_IOVA`), DMA-BUF prime import/export (zero-copy Wayland WSI scanout).
- **Device discovery:** `MSM_PARAM_GPU_ID` (`508`), `MSM_PARAM_GMEM_SIZE`, `MSM_PARAM_GMEM_BASE`, `MSM_PARAM_CHIP_ID`, `MSM_PARAM_MAX_FREQ`, `MSM_PARAM_VA_START` / `VA_SIZE`.
- **Debugging:** GPU hang recovery + `/sys/class/devcoredump` snapshots (decodable with Mesa's `cffdump` / `rddecompiler`).

**Kernel limitations to note:**
- Sparse binding (`VK_FEATURE_sparseBinding` / `VM_BIND`) is not required for Vulkan 1.0/1.1 and can be omitted initially.

---

## 5. Why Turnip Skips A5xx — The 7 Concrete Technical Gaps

Understanding the exact A5xx vs A6xx differences is the blueprint for writing an A508 Vulkan driver:

1. **Command Processor Packets (`CP_LOAD_STATE4` vs `CP_LOAD_STATE6`):**
   - A6xx Turnip emits `CP_LOAD_STATE6` / `CP_LOAD_STATE6_GEOM` / `CP_LOAD_STATE6_FRAG` and relies on `SQE` helper opcodes (`CP_SET_DRAW_STATE`, `CP_SET_MARKER`, `CP_COND_REG_EXEC` variants).
   - A5xx uses `CP_LOAD_STATE4` (opcode `0x30`) and A5xx-specific `CP_SET_DRAW_STATE` / `CP_EVENT_WRITE` sequences (all already demonstrated in `fd5_emit.c`).
2. **Descriptor Sets & Lack of Full Hardware Bindless (`SP_BINDLESS_BASE`):**
   - **This is the single biggest architectural difference.**
   - Turnip maps Vulkan descriptor sets directly to A6xx hardware bindless descriptor heaps (`SP_BINDLESS_BASE[0..4]`) using `ir3` bindless instructions (`isam.bindless`, `ldib.b`, etc.).
   - A5xx has **fixed direct slots** per shader stage (textures `0..15` / `0..127` via `TPL1` const/tex state, samplers `0..15`, UBOs `0..15`, SSBOs/images via `SSBO` descriptors loaded by `CP_LOAD_STATE4` + `ir3_a4xx.c` lowering).
   - **How an A508 Vulkan driver solves this (for Vulkan 1.0/1.1):**
     - Map `(descriptor_set, binding)` statically at pipeline-layout / NIR-lowering time to flat per-stage A5xx slot indices (textures, samplers, UBOs, SSBOs, storage images) — just like `freedreno` GLES and early Vulkan drivers (`anv` pre-bindless, `v3dv`, `panvk` v1).
     - Store descriptor payloads in CPU/GPU-accessible `vk_descriptor_set` buffers, and at `vkCmdDraw` / `vkCmdDispatch` emit `CP_LOAD_STATE4` packets for the dirty bound slots (or a pre-baked `CP_SET_DRAW_STATE` group per set).
     - Dynamic UBO offsets and push constants map cleanly to A5xx `HLSQ` constant memory (`CP_LOAD_STATE4` into const regs).
3. **`ir3` Compiler Adjustments for A5xx Vulkan:**
   - `ir3` **already** compiles NIR to A5xx ISA for OpenGL ES 3.1/3.2 (VS, FS, CS, GS, tess, SSBOs, images, atomics, UBOs).
   - What must be added/wired for Vulkan on A5xx:
     - SPIR-V → NIR (provided by Mesa's `vk_pipeline` / `spirv_to_nir`).
     - A NIR lowering pass (`a5vk_nir_lower_descriptors.c`) translating `nir_intrinsic_vulkan_resource_index` / `load_vulkan_descriptor` into A5xx direct texture/sampler/UBO/SSBO/image indices + push-constant const-file offsets.
     - Subpass input attachment lowering (reading from GMEM tile or sysmem texture).
4. **GMEM Tiling, Binning, and Sysmem Fallback:**
   - Must port `fd5_gmem.c`'s tile calculator, `VSC` binning pass (`RB_BIN_CONTROL`, `VSC_PIPE_CONFIG`), GMEM `loadOp` (`CLEAR`/`LOAD`), GMEM `storeOp` (`STORE` resolve), and sysmem bypass path — **including the A508 `RB_CCU_CNTL` bit-28 fix** and conservative `CCU`/`UCHE` flushes on barriers.
5. **RenderPass & Dynamic Rendering:**
   - Mesa's common `vk_render_pass` + `vk_dynamic_rendering` runtime lowers both legacy `VkRenderPass` and `VK_KHR_dynamic_rendering` into a unified `vk_rendering_state`, drastically shrinking driver code.
6. **2D Blits, Copies, and Clears (`vkCmdCopy*`, `vkCmdBlitImage`, `vkCmdClear*`):**
   - A5xx has a dedicated 2D blitter engine (`RB_2D_*` in `fd5_blitter.c`) for fast linear/tiled/UBWC copies and clears, with a 3D/compute fallback for format conversions and scaled blits.
7. **Realistic Vulkan Feature Ceiling on A508:**
   - **Achievable:** **Vulkan 1.0 core** (and most of **Vulkan 1.1**: `VK_KHR_swapchain`, `VK_KHR_wayland_surface`, `VK_KHR_external_memory_fd`, `VK_KHR_external_semaphore_fd`, `VK_KHR_dedicated_allocation`, `VK_KHR_get_memory_requirements2`, `VK_KHR_maintenance1/2/3`, `VK_KHR_push_descriptor`, `VK_KHR_dynamic_rendering`). This is **more than enough** for `wgpu` / `iced`, Wayland compositors, and 3D apps.
   - **Out of scope / hardware-limited:** `VK_EXT_descriptor_indexing` (unbounded bindless arrays), `bufferDeviceAddress` (full 64-bit physical pointers), sparse residency, mesh shaders, ray tracing.

---

## 6. Architectural Options Comparison

| Option | Approach | Pros | Cons / Risks |
|---|---|---|---|
| **Option A (Recommended)** | **New Mesa Vulkan driver (`src/freedreno/a5vk`)** built on Mesa's `vk_*` common runtime + `ir3` + `fdl` (`fd5_layout`) + `drm/msm` | Reuses ~70% of a Vulkan driver for free (SPIR-V→NIR, `ir3` A5xx compiler, `a5xx.xml` headers, `fd5_layout.c`, Wayland/DRM WSI, `vk_sync`/`drm_syncobj`, `vk_command_buffer`, `vk_render_pass`). Clean separation from Turnip's A6xx bindless assumptions. | Still ~15,000–25,000 LOC of C/C++ in Mesa; requires maintaining a Mesa fork/branch (we already build Mesa 26.3.1 for XP8). |
| **Option B** | **Add `a5xx` backend inside Turnip (`src/freedreno/vulkan`)** | Shares `tu_knl_drm_msm.cc` and WSI glue. | Turnip's command buffer, descriptor set, and pipeline code deeply assume A6xx bindless, `CP_LOAD_STATE6`, and `SQE`. Heavy `#ifdef`/branching fights upstream architecture. |
| **Option C** | **Standalone Rust/C Vulkan ICD outside Mesa** | Full language freedom (e.g. Rust). | Must reimplement SPIR-V→NIR→A5xx ISA compiler, register allocator, delay-slot scheduler, UBWC/macrotile layout, and Wayland WSI from scratch (~80k+ LOC). Not realistic for a small team. |

---

## 7. Phased Implementation Plan (Option A: Mesa `a5vk`)

Each milestone produces a verifiable artifact on the XP8 (microSD-only, private runtime under `/usr/local/lib/xp8-vulkan/`, zero impact on stock `/usr/lib`):

1. **Milestone 0 — Skeleton ICD & Kernel/WSI Plumbing:**
   - Wire `src/freedreno/a5vk/` into Mesa's `meson.build` producing `libvulkan_freedreno_a5xx.so` + ICD JSON.
   - Implement `vk_instance`, `vk_physical_device` (query `drm/msm` for `GPUId(508)`, GMEM size, VA range), `vk_device`, `vk_queue` (`MSM_GEM_SUBMIT` + `drm_syncobj`), and `vk_device_memory` (`MSM_GEM_NEW` + IOVA).
   - **Gate:** `vulkaninfo` enumerates `Adreno 508 (a5vk)` with zero errors.
2. **Milestone 1 — Compute Pipeline & Buffer Copies (No GMEM Yet):**
   - Wire SPIR-V → NIR → `a5vk_nir_lower_descriptors` → `ir3` (A5xx compute) + `CP_LOAD_STATE4` + `CP_EXEC_CS` (mirroring `fd5_compute.c`).
   - Implement `vkCmdFillBuffer`, `vkCmdCopyBuffer`, `vkCmdDispatch`, and `UCHE`/`WFI` barriers.
   - **Gate:** Compute shader writes expected output buffer on A508 and passes readback check.
3. **Milestone 2 — Sysmem 3D Rendering (First Triangle):**
   - Implement `vk_image` / `vk_image_view` (`fd5_layout.c`), `vk_graphics_pipeline` (VS + FS via `ir3`, `fd5_blend`/`fd5_zsa`/`fd5_rasterizer` state), `vk_descriptor_set` (UBO + sampled image + sampler via `CP_LOAD_STATE4`), and sysmem renderpass (**with the A508 `RB_CCU_CNTL = 0` fix**).
   - **Gate:** Off-screen Vulkan triangle renders to linear RGBA8 buffer with exact probe pixel colors (matching `xp8-gltest`).
4. **Milestone 3 — GMEM Tile-Based Rendering & Hardware Binning:**
   - Port `fd5_gmem.c` tile partitioning, `VSC` binning pass, GMEM `loadOp`/`storeOp`, depth/stencil (`Z24S8`/`D32F`), and `RB_2D` blitter (`vkCmdBlitImage` / `vkCmdCopyBufferToImage`).
   - **Gate:** Tiled GMEM rendering + dynamic texture upload test passes with zero dropped glyphs or color corruption.
5. **Milestone 4 — Wayland WSI & `vkcube` / `iced` (`wgpu` Vulkan) Bring-Up:**
   - Enable Mesa's common `wsi_wayland` + `wsi_display` (`VK_KHR_swapchain`, DMA-BUF modifiers/linear).
   - **Gate:** `vkcube-wayland` renders smoothly under `labwc` on DSI-1, followed by `iced` / `wgpu` (`WGPU_BACKEND=vulkan`) smoke test on the XP8.
6. **Milestone 5 — Conformance Hardening & OTel/DevCoreDump:**
   - Run targeted `dEQP-VK` subsets (`api.*`, `draw.*`, `renderpass.*`, `compute.*`, `texture.*`) and fix edge cases (push constants, secondary command buffers, MSAA, dynamic states, `RB_CCU` hazards).
