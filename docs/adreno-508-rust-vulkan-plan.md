# Adreno 508 Rust Vulkan Driver Plan (`a5vk-rs`)

> **Status:** implementation started 2026-12-18. M0 host objects and the M1
> compiler/compute path are implemented and tested on the host; the M1 phone
> compute gate passed on 2026-12-18. The M2 off-screen triangle gate also
> passed on the XP8 on 2026-12-18 (see section 9).
>
> **External numbers:** issue numbers such as `#41` in this document belong to
> the tracker of the private source repository, not to this one. They are
> external: do not look them up in this repository's issues.
>
> **Scope:** Rust Vulkan driver for mainline Linux, with a narrow pinned-Mesa
> shader-compiler bridge. The kernel stays `drm/msm`; this is not a kernel
> driver rewrite.
>
> **Inputs:** [`adreno-508-vulkan-research.md`](adreno-508-vulkan-research.md),
> [`phase-6-status.md`](phase-6-status.md), [`worklog.md`](worklog.md),
> [`graphics/freedreno/README.md`](../graphics/freedreno/README.md), and issues
> #41, #48–#54, #56, #58, and #63.

## 1. Decision summary

Build the **runtime in Rust** and reuse Mesa only for the part that would
otherwise be a compiler project of its own:

```text
Iced / wgpu / vkcube
        |
Vulkan loader
        |
libvulkan_a5vk.so                 Rust: Vulkan API, objects, validation of
  - instance / device / queue     supported subset, memory, descriptors,
  - command buffers / pipelines   barriers, PM4 emission, Wayland WSI
  - memory / synchronization
        |                         |
        |                         +--> liba5vk_compiler.so (C shim)
        |                                Mesa 26.3.1 NIR + ir3 (A5xx)
        |                                SPIR-V -> NIR -> A5xx machine code
        |
/dev/dri/renderD128               drm/msm: GEM, IOVA, submit, syncobj
        |
Wayland wl_surface (labwc)        wl_shm first, then zwp_linux_dmabuf_v1
```

The **Rust driver owns** the Vulkan entry points and dispatch, physical-device
and device objects, queue submission, `VkDeviceMemory` and GEM/IOVA mapping,
descriptor-set lowering, render-pass/pipeline state, PM4 command encoding,
cache/barrier rules, swapchain presentation, and diagnostics.

The **C bridge is deliberately narrow**: it accepts SPIR-V plus a pipeline
layout description and returns compiled A5xx shader code and metadata. It is
built from the already verified Mesa 26.3.1 source and exposes a small C ABI;
it is not Mesa's Vulkan runtime and does not own `vk_*` objects. Keeping this
bridge C-only avoids a C++ runtime dependency and keeps the AArch64 build
simple.

### Why not a pure-Rust compiler in the first version

A pure-Rust Vulkan driver would need a SPIR-V to Adreno A5xx compiler,
including NIR-equivalent lowering, A5xx register allocation, scheduling,
delay-slot legalization, and descriptor lowering. Mesa's `ir3` already does
this for the working Freedreno GLES driver. Replacing `ir3` is a separate
compiler project, not a prerequisite for a working Vulkan runtime. The C ABI
is the seam: the compiler can be replaced incrementally later without changing
the Rust Vulkan layer.

If a strictly pure-Rust build is required, state that as a separate decision.
It would replace only the compiler bridge and would require its own design and
gate before M1; it should not be hidden inside M0.

### Why not a new Mesa Vulkan driver

The existing research doc recommends a new Mesa C driver (`src/freedreno/a5vk`)
because Mesa already contains `ir3`, `fdl`, and Vulkan common code. That remains
the shortest path to a *Mesa* driver, but it puts the driver outside the Rust
codebase and inherits Mesa's C/C++ runtime. This plan takes the hardware
analysis and milestone gates from that research while moving the Vulkan
runtime, state layer, and command submission into Rust. Turnip is still not a
useful base: it assumes A6xx bindless descriptors, `CP_LOAD_STATE6`, and SQE.

## 2. What the documentation and issues already establish

| Area | Evidence | Consequence for this plan |
|---|---|---|
| GPU and kernel | FD508 binds with `drm/msm`; OpenGL ES 3.1 renders on the phone; zap shader is accepted; A530 PFP/PM4 firmware is used ([phase 5 report](phase-5-report.md), [hardware](hardware.md)). | No kernel port or firmware loader is needed. Start from the existing DRM render node. |
| Mesa | Patched Freedreno 26.3.1 fixes the A508 sysmem `RB_CCU_CNTL` bit-28 corruption; dynamic glyph uploads still need explicit cache handling; the private runtime is under `/usr/local/lib/xp8-freedreno/26.3.1` ([freedreno README](../graphics/freedreno/README.md)). | Copy the A508 state fix and cache rules; never assume Mesa's GLES workaround is inherited by an independent ICD. |
| Vulkan availability | Mesa `turnip` supports A6xx+, not A5xx ([research](adreno-508-vulkan-research.md), [rust OS feasibility](rust-os-feasibility.md)). | A new ICD is required for native Vulkan. |
| A5xx programming model | Fixed per-stage slots, `CP_LOAD_STATE4`, no A6xx bindless heaps or SQE; descriptor mapping and PM4 sequences can be ported from `fd5_*` and `a5xx.xml` ([research](adreno-508-vulkan-research.md)). | Do not try to reuse Turnip's command/descriptor architecture. Use static slot lowering and small command streams. |
| Iced today | Iced 0.14 + winit works with **tiny-skia** on the phone: correct rendering, touch, scrolling, OSK input; idle 0–1% CPU, 34.5 MB RSS; wgpu GLES on the patched Freedreno driver draws only the clear colour (#41, #63). | Tiny-skia is the shipping fallback. A Vulkan driver must beat or complement it on measured metrics, not just exist. |
| wgpu GLES failure | #63 is unresolved; the suspected cause is uniform-buffer/dynamic-offset handling, not a missing renderer. | Fix #63 independently as the near-term GPU path. It does not block tiny-skia and may make native Vulkan less urgent. |
| Sequencing | Operator decision on #48: a5vk starts after the Iced shell reaches parity and the phone switches (#56, #58). Go/no-go after M1/M2 is required. | Do not deploy or start phone work for a5vk before #58. Plan and host-side preparation can proceed; #63 and #41 remain active. |
| Safety | All test installs stay on the microSD under `/usr/local/lib/xp8-vulkan/`; no eMMC writes, no bootloader/NV access, no `DRM` master takeover. | The ICD must be explicitly selected with `VK_ICD_FILENAMES`; labwc keeps the display. |

The existing research doc's hardware tables, register references, and
`fd5_*` file map remain the implementation reference. The milestone numbers
below keep the #49–#54 tracking issue numbers, but the implementation target
changes from a Mesa driver to the Rust ICD with the compiler bridge.

## 3. Architecture and repository layout

### 3.1 Initial layout

Keep the first implementation in the XP8 repository, next to the existing
build and phone-test helpers:

```text
drivers/a5vk/
  Cargo.toml
  src/
    lib.rs                 # vk_icd* exports and dispatch table
    instance.rs            # instance, physical device, limits, extensions
    device.rs              # device, queues, feature exposure
    drm_msm.rs             # raw UAPI structs and ioctls
    memory.rs              # GEM allocation, PRIME, IOVA ranges, mappings
    sync.rs                # fences, syncobj, binary semaphores
    pm4.rs                 # packet builder and bounds checks
    state/                 # A5xx state blocks mirrored from fd5_*
    descriptor.rs          # (set, binding) -> flat stage slots
    pipeline.rs            # shader modules, graphics/compute pipelines
    image.rs               # linear format/layout, views, uploads
    render_pass.rs         # vk_render_pass and dynamic-rendering lowering
    command.rs             # command buffers, barriers, draws/dispatches
    wsi/
      mod.rs               # VK_KHR_surface, VK_KHR_wayland_surface
      shm.rs               # first present path: CPU copy to wl_shm
      dmabuf.rs            # later: zwp_linux_dmabuf_v1, zero-copy
    shader/
      bridge.rs            # FFI to the pinned Mesa compiler shim
  tests/                   # host-only encoder/layout/unit tests

graphics/a5vk/
  build.sh                 # cross-build Rust ICD + compiler shim
  compiler-shim/           # C wrapper built against Mesa 26.3.1 NIR/ir3
  install.sh               # copy runtime + ICD JSON to microSD only
  a5vk_icd.aarch64.json
```

If the driver becomes reusable outside this project, extract
`drivers/a5vk` and the shim to an `OpenHATOS` repository. Until then, keeping
them here keeps the phone test harness, worklog, ledger, and pinned Mesa
source in one reviewable place. The Mesa fork is a **compiler source
dependency**, not a second Vulkan runtime.

### 3.2 ICD ABI

- Build a Rust `cdylib` exporting `vk_icdNegotiateLoaderICDInterfaceVersion`,
  `vk_icdGetInstanceProcAddr`, and `vk_icdGetPhysicalDeviceProcAddr`.
- Use `ash`-style Vulkan ABI types or hand-written `#[repr(C)]` types for the
  supported subset; do not expose Rust types across the boundary.
- All dispatchable handles and entry points follow the Vulkan loader ICD
  contract. Every entry point catches panics at the FFI boundary
  (`drivers/a5vk/src/boundary.rs`) instead of unwinding across C. The device
  of the command is then lost, and a command with a result returns a Vulkan
  error. Release builds use `panic = "unwind"` for this.
- Expose a conservative `vkGetPhysicalDeviceProperties` and
  `vkGetPhysicalDeviceFeatures` first. Report only features the driver actually
  implements; `wgpu` and `vkcube` must adapt to that subset.
- Advertise `VK_KHR_surface` + `VK_KHR_wayland_surface` at instance level and
  `VK_KHR_swapchain` at device level. Add extensions only after the wgpu probe
  in M0 shows a real requirement.
- Target the Vulkan 1.0 core needed by wgpu/Iced, plus the 1.1 entry points and
  extensions the early wgpu probe demonstrates. Do not claim full Vulkan 1.1
  conformance until M5.

### 3.3 `drm/msm` layer

Use `/dev/dri/renderD128` directly; do not open the card node for modeset and
do not become DRM master.

- **Discovery:** `MSM_PARAM_GPU_ID` (must be 508), `GMEM_SIZE`, `GMEM_BASE`,
  `CHIP_ID`, `VA_START`, `VA_SIZE`, and the supported sync capabilities. Reject
  non-A508 devices instead of guessing.
- **Memory:** `MSM_GEM_NEW` for buffers, `MSM_GEM_INFO` for IOVA/mapping
  metadata, `MSM_GEM_CPU_PREP`/`CPU_FINI` for host access, and PRIME export or
  import for WSI later. Use the kernel-returned IOVA range and a Rust interval
  allocator for Vulkan memory bindings.
- **Submission:** `DRM_IOCTL_MSM_GEM_SUBMIT` with the BO read/write lists and
  one or more command buffers (`MSM_SUBMIT_BO_READ`, `MSM_SUBMIT_BO_WRITE`,
  submission flags, and per-submit sync objects). Keep the BO list alive until
  the kernel has consumed the submission.
- **Synchronization:** implement binary semaphores and fences with
  `drm_syncobj`/sync-file first; add timeline semaphores only if the wgpu
  probe or `vkcube` requires them. Prove correctness with CPU waits initially,
  then replace waits with syncobj/fence passing. Never block the compositor on
  a GPU hang.
- **Coherency:** choose GEM cache flags per memory type and issue explicit
  CPU/GPU cache operations on map/unmap and barrier transitions. A508 sysmem
  writes need the same `RB_CCU_CNTL` bit-28 workaround as the Freedreno GLES
  patch.

### 3.4 Shader compiler bridge

The C shim is versioned against the verified Mesa 26.3.1 source archive and
must expose a stable, small ABI:

```c
int a5vk_compile_spirv(const uint8_t *spirv, size_t spirv_size,
                       uint32_t stage, const A5vkShaderLayout *layout,
                       const uint32_t *spec_constants, size_t spec_count,
                       A5vkCompiledShader *out);
void a5vk_free_compiled_shader(A5vkCompiledShader *shader);
```

`A5vkCompiledShader` returns the A5xx machine code and metadata the Rust
pipeline/descriptor layer needs: shader stage, workgroup size, input/output
counts, used constant/UBO/SSBO/texture/sampler slots, push-constant ranges,
and any driver-specific constants. Keep the structs explicitly versioned and
check the bridge version at load time.

- The shim runs Mesa SPIR-V to NIR, applies the A5xx/Vulkan descriptor and
  lowering passes, and invokes `ir3` for the A5xx chip.
- It does not create Vulkan objects, allocate MSM memory, submit jobs, or
  implement WSI.
- Build the shim from the pinned source archive; do not depend on Alpine's
  installed Mesa headers or `libvulkan`. Record the archive and shim hashes in
  [`verified-artifacts.md`](verified-artifacts.md).
- Cache compiled shaders in memory keyed by SPIR-V hash, stage, layout, and
  specialization constants. A persistent cache is optional and must live on
  writable microSD-safe storage, never in the root filesystem.

### 3.5 Descriptors, state, and command encoding

A5xx has fixed per-stage resource slots, not Turnip's A6xx bindless model.

- For each pipeline layout, assign `(set, binding)` to flat A5xx slots for
  UBOs, SSBOs, sampled images, samplers, and storage images. Detect conflicts
  and fail pipeline creation cleanly when a layout cannot fit.
- Store descriptor payloads in CPU/GPU-visible memory. At draw/dispatch time,
  emit `CP_LOAD_STATE4` for only the dirty or dynamic-offset slots. Apply
  dynamic UBO offsets in the descriptor/constant data rather than relying on
  GL-style `glBindBufferRange`.
- Map push constants to the A5xx constant file; expose push-constant support
  only if the bridge and state emitter can place every range correctly.
- Port the A5xx state sequences from the Freedreno reference rather than
  reconstructing registers from memory:
  - `fd5_emit.c` / `fd5_draw.c`: packet ordering, state groups, draw setup.
  - `fd5_program.c` + `ir3`: shader metadata and constant/texture state.
  - `fd5_blend.c`, `fd5_zsa.c`, `fd5_rasterizer.c`, `fd5_format.c`: pipeline
    state and formats.
  - `fd5_texture.c` / `fd5_image.c`: image layouts and texture/sampler state.
  - `fd5_blitter.c`: 2D clear/copy/blit path.
  - `fd5_gmem.c`: tile/GMEM/VSC path for the later performance milestone.
- Use sysmem rendering first: linear images in GEM memory, explicit clears and
  draws, and `RB_CCU_CNTL` bit 28 clear for A508 sysmem draw batches. GMEM is a
  performance optimization, not a correctness prerequisite for the first Iced
  bring-up.
- Implement `vkCmdPipelineBarrier` as an explicit schedule of waits, writes
  flushes, and `UCHE`/`TP` invalidations. Dynamic texture uploads must be
  covered by a dedicated test; `FD_MESA_DEBUG=gmem` is not available to hide a
  missing invalidation in a Vulkan driver.

### 3.6 Wayland WSI

The app creates the `wl_display` and `wl_surface`; WSI must borrow them, not
open a second display connection.

1. **First present path (correctness):** allocate linear GEM images, render
   with the sysmem path, map/read back, copy into a `wl_shm` buffer, attach,
   and commit. This avoids modifier and explicit-sync work while proving
   `vkAcquireNextImageKHR`/`vkQueuePresentKHR`, resize/out-of-date handling,
   and wgpu integration.
2. **Second present path (throughput):** export GEM as DMA-BUF, import through
   `zwp_linux_dmabuf_v1`, use a linear modifier first, and attach the
   resulting `wl_buffer`. Start with a GPU-finished wait before commit; add
   explicit `linux-drm-syncobj-v1` or compositor-supported sync later.
3. Let `labwc` keep DRM master and mode setting. Never program the DSI panel
   from the ICD. Validate with `vkcube-wayland` and Iced's wgpu Vulkan backend,
   not only offscreen readback.

## 4. Milestones and gates

### M0 — Rust ICD skeleton and kernel discovery (tracks #49)

Deliver:

- `drivers/a5vk` crate, `cdylib` exports, ICD JSON, build script, and private
  install path `/usr/local/lib/xp8-vulkan/`.
- `vk_instance`, physical device querying, device creation, queue, GEM memory
  allocation/free, and IOVA mapping.
- Loader smoke test with `VK_ICD_FILENAMES=... vulkaninfo`.
- A wgpu adapter-enumeration probe (no rendering) that logs the Vulkan
  version, extensions, features, formats, and limits wgpu actually requests.

**Gate:** `vulkaninfo` enumerates `Adreno 508 (a5vk-rs)` with zero loader
errors; wgpu can enumerate the adapter and reports which requirements are
still missing. Do not invent extensions in advance; record the probe output.

### M1 — Compiler bridge, compute, and buffer copies (tracks #50)

Deliver:

- Pinned Mesa 26.3.1 C shim built into a narrow shared library; host-side
  compiler test for a known compute shader.
- SPIR-V to NIR to `ir3` A5xx compile path + descriptor lowering metadata.
- `CP_LOAD_STATE4` + `CP_EXEC_CS` command encoding, `vkCmdFillBuffer`,
  `vkCmdCopyBuffer`, `vkCmdDispatch`, and host-mapped readback.
- Conservative CPU-wait synchronization first; no GMEM, no WSI, no display
  takeover.

**Gate:** a compute shader dispatches on the XP8 and writes expected values
that pass a host readback check, with no GPU hang. **This is the go/no-go
point from #48.** If the compiler bridge or MMU/PM4 path cannot be made
reliable here, stop and keep tiny-skia/wgpu GLES; do not spend M2–M5 effort.

### M2 — Sysmem 3D and first off-screen triangle (tracks #51)

Deliver:

- Linear `VkImage`/view, graphics pipeline (VS + FS), vertex input, UBO +
  sampled image + sampler descriptors, render-pass clear/draw, blend and
  rasterization state.
- A508 `RB_CCU_CNTL` fix in the sysmem draw path and explicit barriers around
  image writes.
- Off-screen RGBA/BGRA render-to-buffer with CPU readback.

**Gate:** the triangle matches exact probe pixel colours on the phone, from a
linear off-screen target. Compare with the existing `xp8-gltest` probe.

### M3 — Transfers, dynamic texture coherency, and first WSI (tracks #52/#53)

Deliver in this order; split out GMEM so correctness work is not blocked by
binning:

1. `vkCmdCopyBufferToImage`, `vkCmdCopyImageToBuffer`, `vkCmdClearColorImage`,
   image barriers, and a 3D or `RB_2D` blitter fallback for scaled blits.
2. Dynamic glyph-atlas upload stress test with `UCHE`/`TP` invalidation, no
   reliance on `FD_MESA_DEBUG`.
3. Wayland surface and swapchain, first with the `wl_shm` copy path, then
   DMA-BUF. Resize, out-of-date, acquire/present, and clean shutdown.

**Gate:** dynamic texture uploads and clear/copy tests pass with zero dropped
glyphs or wrong pixels; a Vulkan test pattern presents under `labwc` without
taking DRM master.

### M4 — `vkcube` and Iced/wgpu Vulkan bring-up (tracks #53)

Deliver:

- `vkcube-wayland` under `labwc` on DSI-1 with no hangs.
- A minimal wgpu/Iced Vulkan window using the same shell primitives as the
  #41 spike (`WGPU_BACKEND=vulkan`), then a full-page smoke test.
- Measurements matching #41: startup to first frame, idle CPU/wake-ups,
  20 updates/s, flat-out frame rate, RSS, dynamic glyph stress, and visual
  captures with `xp8-kmsshot`.

**Gate:** `vkcube-wayland` presents cleanly and Iced with wgpu Vulkan renders
text, buttons, lists, and images without corruption. Compare with the #41
baseline: tiny-skia (30 fps flat out, 22% core, 34.5 MB RSS) and wgpu GLES
(60 fps flat out, 58% core, 52–62 MB RSS). A driver that cannot meet the
product threshold stays off the default shell.

### M5 — Hardening, performance, and conformance (tracks #54)

Deliver:

- GMEM/VSC tiling and depth/stencil only if M4 measurements justify them;
  port the `fd5_gmem.c` tile calculator, 16-pipe VSC setup, load/store ops,
  and `RB_2D` blitter.
- Remaining Vulkan 1.0/1.1 essentials needed by real clients: secondary
  command buffers, MSAA if exposed, dynamic states, push descriptors if
  exposed, `VK_KHR_maintenance1/2/3` only where probed.
- Targeted `dEQP-VK` subsets: `api.*`, `compute.*`, `draw.*`, `renderpass.*`,
  `texture.*`, `synchronization.*`.
- `/sys/class/devcoredump` + `cffdump` workflow, command-stream dumps, and
  clear device-lost reporting. Add OTel/tracing to the test harness, not as a
  dependency of the ICD.

**Gate:** documented pass rates, no unrecovered GPU hangs, and a written
decision on whether the Vulkan path replaces wgpu GLES/tiny-skia for the shell.

## 5. Verification and operational rules

- **Host tests:** `cargo test` for PM4 packet bounds/encoding, IOVA interval
  allocation, descriptor slot assignment, image row/pitch arithmetic, format
  conversion tables, sync state machines, and compiler-bridge version checks.
  Add property tests for alignment/overflow cases. No phone required.
- **Compiler tests:** compile representative vertex/fragment/compute SPIR-V
  shaders on the host and verify A5xx code is produced and deterministic;
  compare disassembly with Mesa's A5xx disassembler where available.
- **Phone tests:** run offscreen tests before any WSI test. Keep `labwc` and
  the Slint shell running until M4; use `xp8-kmsshot` for evidence and
  `devcoredump` for hangs. Record each phone change in `docs/worklog.md`.
- **Loader selection:** always run with
  `VK_ICD_FILENAMES=/usr/local/lib/xp8-vulkan/a5vk_icd.aarch64.json` and the
  private runtime path. Do not overwrite `/usr/lib`, `/usr/local/lib/xp8-freedreno`,
  or the active systemd units.
- **Rollback:** deleting the private runtime path or unsetting the ICD
  variables returns the phone to the existing tiny-skia or Freedreno GLES
  path. The driver must not modify boot, DRM master, or partition state.
- **Supply chain:** pin Rust dependencies, vendor and audit them with
  `cargo-deny`/`cargo-audit` (no GPL/LGPL/AGPL crates), verify the Mesa 26.3.1
  archive SHA-256, and record the ICD, shim, and build hashes in
  [`verified-artifacts.md`](verified-artifacts.md).
- **ABI hygiene:** keep all FFI types `#[repr(C)]`, never unwind across C,
  check every length/offset before pointer arithmetic, and release GEM/sync
  resources only after kernel completion.

## 6. Risks and stop conditions

| Risk | Evidence | Mitigation / decision |
|---|---|---|
| Compiler bridge is brittle against Mesa internals | Mesa has no stable public NIR/ir3 ABI; `ir3` is built for the GLES driver. | Pin Mesa 26.3.1, version the C ABI, build the shim from source, and gate on M1. If the bridge cannot compile compute shaders reliably, stop at M1. |
| wgpu requires a feature not implemented | #63 shows wgpu GLES already has a driver-specific failure; wgpu 27's Vulkan feature set has not been measured on the phone. | Run the wgpu adapter probe in M0, log exact requirements, and expose only what is implemented. Choose a Vulkan 1.1 subset deliberately; do not claim conformance. |
| A5xx state/cache differences | A508 sysmem CCU corruption and texture-upload coherency already broke GLES. | Port `fd5_*` sequences and add explicit `UCHE`/`TP` barriers; test dynamic glyph atlases without `gmem`. |
| GPU hangs or display corruption | First bring-up touches a live display/compositor. | Offscreen first, CPU waits initially, no DRM master, private runtime, devcoredump logs, and one-command rollback. |
| WSI/sync complexity | Wayland DMA-BUF modifiers and explicit sync vary by compositor. | Ship `wl_shm` copy path first; use linear DMA-BUF only after correctness; keep compositor-owned presentation. |
| Effort does not improve the shell | #41 already has correct tiny-skia and a fast wgpu GLES path once #63 is fixed. | Keep #63 as the near-term fix; M1 and M4 have go/no-go gates; GMEM only if measurements justify it. |
| Pure-Rust requirement | Removing C bridge means replacing Mesa's A5xx shader compiler. | Treat as a separate project; first deliver the Rust runtime with the bridge, then consider a Rust compiler if required. |
| Test-only exposure on the phone | This plan does not authorize new writes or display changes. | Follow AGENTS.md: microSD-only test installs, explicit selection, worklog entry after each phone change, operator sign-off for switch-over. |

## 7. Issue and documentation alignment

Before implementation, update the tracking issues to match this plan:

- **#48:** replace the "Mesa `src/freedreno/a5vk`" source expectation with the
  Rust ICD + pinned Mesa compiler bridge; keep the #58 sequencing and M1
  go/no-go decision.
- **#49–#54:** retarget the milestones from Mesa C files to
  `drivers/a5vk` + `graphics/a5vk/compiler-shim`; keep the existing hardware
  references and gate outcomes.
- **#52/#53:** make 2D transfers and dynamic texture coherency urgent, and
  allow GMEM/VSC to follow the first Iced bring-up unless performance requires
  it. Do not make binning a prerequisite for proving `vkcube` or wgpu.
- **#63:** keep active independently. It is the shortest path to GPU-accelerated
  Iced today: minimal wgpu uniform-buffer triangle, trace comparison with
  femtovg, Freedreno UBO alignment/`fd5_emit` inspection, then fix in Mesa or a
  wgpu workaround.
- **#41/#56/#58:** keep tiny-skia as the shipping renderer and do not switch
  the shell on the basis of this plan alone; use the M4 measurements.

## 8. Immediate next actions

1. **Do not start phone work for a5vk until #58.** In parallel, resolve #63 so
   Iced has a GPU path that does not depend on a new Vulkan driver.
2. Approve the hybrid architecture (Rust runtime + C shader-compiler bridge)
   and the M3/M5 reordering that puts transfers and WSI ahead of GMEM.
3. Create the M0 skeleton and host tests; build the pinned compiler shim and
   verify it on the host before touching the phone.
4. Run the M0 loader/wgpu enumeration probe on the phone once the sequencing
   gate opens; record the exact extension/feature list in #49.
5. Stop at the M1 compute gate and decide whether native Vulkan remains worth
   continuing, using the #41 measurements and the operator's priorities.

## 9. Implementation status (2026-12-18)

Host-side M0 and M1 are in the worktree:

- `drivers/a5vk/` is a Rust `cdylib`/`rlib` targeting Vulkan 1.1:
  instance/physical-device/device/queue, `drm/msm` GEM + IOVA + submit/wait,
  buffer memory, descriptor sets, fences, command pools/buffers, compute
  pipelines, dispatch, fill/copy/update and no-op barriers. It also includes
  the A5xx PM4 builder and compute stream emitter modeled on
  `fd5_compute.c`/`fd5_emit.c`.
- `graphics/a5vk/compiler-shim/` is the versioned C ABI around Mesa 26.3.1
  NIR/ir3. It compiles SPIR-V to A5xx code and exports shader metadata
  including workgroup shape, SSBO/UBO bindings, driver-param offset,
  UBO ranges and constant data. `build.sh` builds it against a native or
  cross-configured Mesa build.
- `apps/xp8-vktest/` is the off-screen compute smoke test. It loads the ICD
  directly through `vkGetInstanceProcAddr` (no system Vulkan loader), runs a
  GLSL compute shader using `gl_GlobalInvocationID`, copies the storage buffer
  back, and checks the result.

Verified on the host:

- `cargo test` in `drivers/a5vk`: 19 unit tests and 3 compiler-bridge tests
  pass, including a Naga GLSL fixture, global-invocation driver params and a
  UBO constant upload.
- The pinned Mesa 26.3.1 shim compiles and links for the host and for AArch64
  musl. The AArch64 shim was run under `qemu-aarch64-static` and produced A5xx
  code and the expected metadata for the same shaders.
- `xp8-vktest` and `liba5vk.so` cross-build for `aarch64-unknown-linux-musl`.
  The ICD was loaded through `ash::Entry::load_from` under
  `qemu-aarch64-static`; instance creation and enumeration ran (the host has
  no A508 render node, so no physical device was returned).
- The packaged runtime `graphics/a5vk/runtime/` contains
  `libvulkan_a5vk.so`, `liba5vk_compiler.so`, the ICD JSON and `SHA256SUMS`.

Phone gate (2026-12-18 14:06 EST): passed. With operator approval and t12wt's
hardware priority, the runtime and `xp8-vktest` were installed on the microSD
root only and run over Tailscale SSH. The test reported
`device: "Adreno 508 (a5vk-rs)" api=1.1.0` and
`result: [1, 2, 3, 4, 5, 6, 7, 8]` (exit 0); the Slint shell remained active
and no GPU faults appeared in `dmesg`. The phone's existing `libz.so.1`,
`libzstd.so.1` and `libdrm.so.2` satisfied the shim dependencies.

M0 wgpu enumeration probe (2026-12-18 15:34 EST): passed. wgpu 27 through the
phone's Vulkan loader (ICD JSON + private runtime) enumerated one Vulkan
adapter, `Adreno 508 (a5vk-rs)`, with backend Vulkan and no loader errors.

M2 host implementation (2026-12-18): added linear `VkImage`/`VkImageView`,
image memory/binding/layout, render-pass/framebuffer objects, render-pass
clear recording, CPU-backed image clear/copy; graphics VS/FS NIR lowering and
IO metadata export; generated A5xx register constants; a minimal A5xx sysmem
solid-color triangle emitter; `VkGraphicsPipeline` creation, vertex-buffer
binding, `vkCmdDraw`, and an `xp8-vktri` readback smoke app. Host tests pass
(19 unit + 5 compiler-bridge).

M2 phone gate (2026-12-18 17:55 EST): passed. With the microSD runtime updated
and no shell or eMMC changes, `xp8-vktri` read back the solid red triangle at
`center pixel: [255, 0, 0, 255]` (exit 0). The fix included A5xx `BYPASS`
render mode, A508 `RB_CCU_CNTL`, VFD/VPC position state, 64-byte MRT pitch
units, and the `FRAG_RESULT_COLOR` compiler-shim lookup. See
`docs/worklog.md` 2026-12-18 17:55.

M3 host implementation (2026-12-18): added `drivers/a5vk/src/transfer.rs`
for linear-image geometry, buffer/image copy, clear, nearest/linear blit,
subresource layout tracking, cache-action planning, and A5xx cache-barrier
packets, with a dynamic glyph-atlas upload stress test. The ICD now executes
`vkCmdCopyBufferToImage`, `vkCmdCopyImageToBuffer`, `vkCmdClearColorImage`,
`vkCmdBlitImage`, and `vkCmdPipelineBarrier` through mapped-GEM helpers;
image barriers update subresource layouts and emit color-flush/UCHE
invalidation packets when required. Added `drivers/a5vk/src/wsi.rs` with
host-testable acquire/present/resize/out-of-date/surface-lost swapchain state
and the linear-image-to-`wl_shm` BGRA/XRGB copy path. Host tests pass (33 unit
+ 5 compiler-bridge), and the AArch64 musl runtime was rebuilt locally
(`libvulkan_a5vk.so` `ea0309514d176c84b26c41b98e89fab20c2df2a2486e9b17debae495b365b8b4`,
5,735,104 bytes). The phone M3 gate is not yet run: the DMA-BUF path and
on-phone dynamic upload/clear/copy and presentation tests remained.

Wayland surface/swapchain implementation (2026-12-18): added dynamic
`libwayland-client` loading in `drivers/a5vk/src/wayland.rs` (no link-time
Wayland dependency), core protocol wrappers, registry binding, `wl_shm`
pool/buffer creation, buffer-release tracking, and
`WaylandTarget::new`/`present`. The ICD now advertises
`VK_KHR_surface`, `VK_KHR_wayland_surface` and `VK_KHR_swapchain`, and
implements `vkCreateWaylandSurfaceKHR`, `vkDestroySurfaceKHR`,
`vkGetPhysicalDeviceWaylandPresentationSupportKHR`, surface support /
capabilities / formats / present-mode queries, `vkCreateSwapchainKHR`,
`vkDestroySwapchainKHR`, `vkGetSwapchainImagesKHR`,
`vkAcquireNextImageKHR`, and `vkQueuePresentKHR`. Swapchain images are
linear GEM-backed images; presentation copies the image to a `wl_shm`
buffer (ARGB8888/XRGB8888), attaches/damages/commits it to the client
`wl_surface`, and flushes the display. Host tests pass
(38 unit + 5 compiler-bridge), and a host smoke test against headless
Weston created a `WaylandTarget`, allocated a `wl_shm` buffer, and
presented it successfully. AArch64 runtime rebuilt locally
(`libvulkan_a5vk.so`
`0784f14f0c4c151bf94b75ba8d6e5b14f04a063633c52d2809c17016089029b3`,
5,867,912 bytes); not installed on the phone. DMA-BUF, a client
test-pattern app, and the on-phone M3 gate remain.

DMA-BUF and test-pattern client (2026-12-18): added
`MSMDevice::gem_export_dmabuf` via `DRM_IOCTL_PRIME_HANDLE_TO_FD` in
`drivers/a5vk/src/msm.rs` and `zwp_linux_dmabuf_v1` version 3 protocol
metadata plus `create_immed` import in `drivers/a5vk/src/wayland.rs`.
Swapchain images export their linear GEM buffer and present zero-copy when
the compositor advertises linear `ARGB8888`/`ABGR8888`; failure falls back
to the `wl_shm` copy path, and `A5VK_NO_DMABUF=1` forces the fallback.
Added `apps/xp8-vkwsi`: a minimal hand-written xdg-shell Wayland client
(no link-time Wayland dependency) that creates a `VK_KHR_wayland_surface`
swapchain and presents cycling clear colours through the private ICD.
Host verification: `cargo test` passes 39 unit + 5 compiler-bridge tests; a
Weston GL headless smoke confirmed `zwp_linux_dmabuf_v1` binds and
advertises linear ARGB8888/ABGR8888; a Weston headless GL run confirmed
`xp8-vkwsi` creates and configures its xdg-shell window and that the host
`a5vk` ICD accepts `vkCreateWaylandSurfaceKHR` for it, stopping at the
expected host `no physical device` result (no MSM GPU). Cross-built
`xp8-vkwsi` for AArch64 musl
(`67e6b962c8b4026ae8c20b65f6738177df0e6564b5198bf733f7468d655bc8d2`,
5,097,040 bytes) and rebuilt the local AArch64 runtime
(`libvulkan_a5vk.so`
`b19c067a1f9603f61aafcc24ec5936e4c0a88453173cfc047de41e3494757b4e`,
5,894,432 bytes). No phone access or phone changes; the on-phone M3 gate
still needs operator approval and t12wt coordination.

M3 WSI phone gate (2026-12-18 19:10 EST): passed on the XP8, microSD-only
and with Iced left running. Installed `/usr/local/bin/xp8-vkwsi`
(`67e6b962c8b4026ae8c20b65f6738177df0e6564b5198bf733f7468d655bc8d2`)
and the final runtime
`libvulkan_a5vk.so`
(`d278d7b6abc5d1f3778f04b2820ed1144c255bc5f80bd75bd7103ebc007ea907`,
5,895,440 bytes; previous M2 runtime preserved as `.m2`). Labwc with
`WLR_DRM_NO_MODIFIERS=1` advertises `DRM_FORMAT_MOD_INVALID` (hi
`0x00ffffff`, lo `0xffffffff`) rather than linear modifier `0`; the ICD now
selects the implicit modifier when advertised. Both paths passed:
`A5VK_NO_DMABUF=1` logged `wl_shm fallback (Argb8888)` and presented 18
frames; the default path logged `dmabuf Argb8888` and presented 29 frames.
`xp8-kmsshot` captured the 640x480 cycling-colour window over the Iced shell
in both runs. `xp8-vktri` regression with the new runtime returned
`[255, 0, 0, 255]` (exit 0); `dmesg` showed no new GPU faults. Host
`cargo test` passes 40 unit + 5 compiler-bridge tests. `/etc/xp8/shell`,
`/usr/local/bin/xp8-shell-iced`, the Freedreno runtime, and eMMC
`force_ro=1` were not changed. The dynamic glyph-atlas/upload stress remains
host-tested; the WSI test-pattern gate passed on the phone.

M3 transfer/glyph phone gate (2026-12-18 19:14 EST): passed. Added
`apps/xp8-vktransfer` (cross-built AArch64 musl, SHA-256
`d4cd79ed01849bf32b177f64a3db76879b763f4b567bc885a9e5c0d3671b8ee6`,
5,016,352 bytes) and installed it at `/usr/local/bin/xp8-vktransfer` on
the microSD. With the final runtime (`d278d7b6…`), it passed:
`clear_copy` for `B8G8R8A8_UNORM` and `R8G8B8A8_UNORM` (64x48 pixels),
`copy_buffer_to_image` with a 64x32 region at (8,4) and 128-texel row
pitch, `blit_nearest` 32x32 to 64x64, and four dynamic atlas frames of 512
glyphs / 524,288 pixels each with color-flush and UCHE-invalidation
barriers. `dmesg` showed no GPU faults since 19:00; Iced/labwc/xp8-osk
remained running and `/etc/xp8/shell`, `xp8-shell-iced*`, Freedreno, and
`force_ro=1` were untouched. This completes the M3 gate on the phone; M4
(wgpu/Iced draw) remains.

M4 host implementation and phone gate (2026-12-18): added graphics blend
state and blend constants (pipeline parsing and A5xx
`RB_MRT_BLEND_CONTROL`, `SP_BLEND_CNTL`, `RB_BLEND_CNTL`, `RB_BLEND_RED`
emission), fragment system-value setup for barycentric interpolation,
fragment coordinates, front face, sample ID/mask, and
`GRAS_CNTL`/`RB_RENDER_CONTROL0/1` state, and corrected VS/FS constant
object offsets (`SP_VS_CONFIG`/`SP_FS_CONFIG` and HLSQ equivalents).
Populated the Vulkan 1.1 `p_next` chain in `vkGetPhysicalDeviceProperties2`
(`VkPhysicalDeviceMaintenance3Properties.maxMemoryAllocationSize` and
`VkPhysicalDeviceSubgroupProperties`) so wgpu's allocator accepts device
memory. Added `apps/xp8-wgpugfx`: a wgpu 27 off-screen graphics test using
named WGSL `vs_main`/`fs_main` entry points, a uniform buffer, two vertex
attributes with different formats, dynamic viewport/scissor, render-pass
clear, and texture readback; it uses `InstanceFlags::empty()` like Iced.

Host verification: `cargo test --manifest-path drivers/a5vk/Cargo.toml`
passes 45 unit + 6 compiler-bridge tests; the AArch64 musl runtime was
rebuilt (`libvulkan_a5vk.so` SHA-256
`006df7e29d58834ad4f5591a543401f0d46b6d94cc082ddde44cd4ec9e6d6c33`,
6,090,016 bytes; compiler shim `8bda08d8…`), and `xp8-wgpugfx`
cross-built for AArch64 musl
(`15484ec5536b16cd4c346f439632b7551b97df205c9d31ef9a9169561ed5a334`,
27,442,744 bytes). Memory mappings use write-combined GEM for both memory
types until explicit ARM cache maintenance is implemented; this removed a
stale-black readback race seen on the phone.

M4 off-screen phone gate (2026-12-18 20:25 EST): passed with Iced left
running and `/etc/xp8/shell = iced`. Installed the final runtime, compiler
shim, and `/usr/local/bin/xp8-wgpugfx` on the microSD, preserving the M3
runtime as `.m3`. Three consecutive
`VK_ICD_FILENAMES=/usr/local/lib/xp8-vulkan/a5vk_icd.aarch64.json
WGPU_BACKEND=vulkan /usr/local/bin/xp8-wgpugfx` runs printed
`center: [255, 0, 0, 255] corner: [0, 0, 0, 255]` (exit 0). `xp8-vktri`
printed `center pixel: [255, 0, 0, 255]` and `xp8-vktransfer` printed
`all transfer/glyph tests passed`. `dmesg` showed no GPU faults after the
last pre-test entry; Iced/labwc, `/usr/local/bin/xp8-shell-iced`, the
Freedreno runtime, and eMMC `force_ro=1` were untouched. The windowed
wgpu/Iced Vulkan gate (shadowed by the Iced shell) remains for the next
phone step.

M4 windowed Iced/wgpu gate (2026-12-18 21:35 EST): passed with the
installed tiny-skia Iced shell left running. Root cause of the first
startup failure: `iced::Settings` defaults `antialiasing: true`, so
`iced_wgpu` requests MSAAx4 triangle pipelines; the M4 ICD is single-sample
and returned `ERROR_FEATURE_NOT_PRESENT`, which wgpu treated as device lost
before the image atlas view was created. A throwaway copy of
`apps/xp8-shell-iced` built with `antialiasing: false` initialized and drew
the home page through the private Vulkan ICD: 5 quads (6 vertices each) and
42 glyphs (4 vertices each) per frame, DMA-BUF presentation, and a
`xp8-kmsshot` frame matching the tiny-skia shell (time, status bar, borders,
text). Added Cryoglyph `Sint32x2` (`R32G32_SINT`, A5xx VFMT5 0x69) support
and default-queue Wayland buffer-release dispatch; a 6 s debug run logged
zero `presenting wl_buffer before release` warnings and no GPU faults.
Final runtime `graphics/a5vk/runtime/libvulkan_a5vk.so` SHA-256
`a21c6fe65e2f5d9c5732f0c958530e1329da813f7004de59fa210e69416c79a7`
(6,199,640 bytes) is installed on the microSD; host tests pass 46 unit + 6
compiler-bridge. `apps/xp8-shell-iced/src/app.rs` now sets
`antialiasing: false` (landed in main as commit `9225b07`); it takes effect
on the next Iced build/install until M5 adds MSAA or Iced gains an MSAA
capability check.

M5 host-side hardening (2026-12-18 22:20 EST; phone left in t12wt's 24 h Iced
soak): added `drivers/a5vk/src/diagnostics.rs` with structured device-lost
reports, sticky lost-device state across `vkQueueSubmit`/`vkQueuePresentKHR`/
`vkDeviceWaitIdle`/`vkQueueWaitIdle`, `/sys/class/devcoredump` discovery, and
opt-in `A5VK_DUMP_DIR` PM4 stream dumps; fixed `execute_draw` to return
`ERROR_DEVICE_LOST` instead of ignoring a failed fence wait. Added basic
secondary command-buffer support (`SECONDARY` allocation, render-pass
inheritance, `vkCmdExecuteCommands`, parent image and dynamic viewport/scissor/
blend-constant inheritance), plus `p_color_blend_state.blend_constants` for
static/dynamic blend constants. Added indirect graphics/compute dispatch
(`vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, `vkCmdDispatchIndirect`) and
same-format linear `vkCmdCopyImage`. Added OTel spans/counters to the
`xp8-vkwsi` and `xp8-wgpugfx` harnesses (not the ICD) and documented the
devcoredump/`crashdec`/`cffdump` and CTS workflow in
[`a5vk-debugging.md`](a5vk-debugging.md). MSAA remains unexposed (`TYPE_1`
only; Iced uses `antialiasing: false`); `VK_KHR_push_descriptor`,
`VK_KHR_maintenance2`, depth/stencil, and `vkCmdDrawIndirectCount` remain
unadvertised/unimplemented. Host tests: 51 unit + 6 compiler-bridge pass.
Targeted `dEQP-VK` phone runs (`api.*`, `compute.*`, `draw.*`, `renderpass.*`,
`texture.*`, `synchronization.*`) remain blocked by the active soak and need a
fresh operator-approved phone window.

M5 host-side conformance follow-up (2026-12-19 16:24 EST; phone still in
t12wt's Iced soak, no phone commands): added MSAA support for color attachments
with sample counts 1, 2, and 4, including multisample image geometry, clears
covering every sample, A5xx MSAA pipeline/render state, `vkCmdResolveImage`,
and automatic render-pass resolve execution. Advertised and implemented
`VK_KHR_push_descriptor` with inline descriptor sets applied by
`vkCmdPushDescriptorSetKHR`. Added RB_CCU hazard tracking that keeps color
writes dirty across consecutive draws to the same target and flushes/cleans
before target switches, render-target sampling, CPU transfers, presentation,
and queue-submit completion; `PC_CCU_INVALIDATE_COLOR` is now conditional while
dirty CCU lines belong to the current target. Host tests pass 58 unit + 6
compiler-bridge. Phone verification followed on 2026-12-19 after the soak
ended and the operator approved the window: `xp8-vktri` passed, `xp8-vktransfer`
passed clear/copy/blit/glyph plus 4x MSAA clear+resolve and inline push-descriptor
UBO draw, and `xp8-wgpugfx` passed offscreen, `--msaa`, `--double-draw`,
`--msaa --double-draw`, and 3 s windowed presentation (20 frames), with no new
GPU faults. Targeted `dEQP-VK` subsets still need a separate conformance package
and phone window.


### M5 functional qualification checkpoint (2026-12-20)

The private a5vk runtime is working on the XP8800. The matched ABI v5 package
from driver `81c52ea` is installed on the microSD, with the previous package
preserved for rollback. SHA-256 hashes are in [the ledger](verified-artifacts.md)
and `graphics/a5vk/runtime/SHA256SUMS`. The compiler shim is built from verified
Mesa 26.3.1, and the optional isolated compiler worker has passed both real
QEMU compiler-bridge and on-phone pipeline execution tests.

- Host: 135 driver tests, 18 real compiler-bridge cases (native and AArch64
  worker under QEMU), 10 compiler-worker containment tests, runtime packaging,
  dependency audit and licence checks passed.
- On the XP8: zero new GPU faults or unrecovered GPU hangs during the recorded
  CTS and stress windows. The targeted draw, compute, texture, render-pass,
  transfer and synchronization subsets passed as recorded in
  [CTS findings, Run 7](a5vk-cts-findings.md). The final package passed 400/400
  depth repetitions across default and 700 MHz performance governors, with
  and without the three cache options. `xp8-vktri`, `xp8-vktransfer`, texel
  smoke and worker-mode compute also passed. The governor was restored.
- In the live Iced test, tiny-skia idle CPU was 0.57% of one core, Vulkan
  default was 1.90%, and Vulkan with the three cache options was 1.35%
  (0.78 percentage-point gap, meeting the one-point criterion). With optional
  deferred barriers, idle CPU was 1.20%. The test launcher uses the three
  cache options. The generic ICD and compiler worker retain their opt-in
  switches; deferred barriers remain optional.
- The driver is qualified for the tested functional subset. Formal Vulkan
  conformance is still open: 56 `api.info` failures remain on the preceding matched package
  `feaa0f62`, precise occlusion
  is experimental (382 pass, 3 fail when explicitly enabled), and the full
  CTS suite has not been run. Unsupported feature gates are listed in the
  CTS report.

**Renderer decision:** keep the existing tiny-skia default pending the
separate Iced qualification. The live Vulkan startup and idle performance
checks passed, but the shell currently has no frame-pacing telemetry; the
video and glyph workload, physical interaction parity, and Vulkan-specific
24-hour soak require their own approved test window. This checkpoint leaves
the private Vulkan ICD available for applications and for the temporary
[qualification launcher](a5vk-iced-qualification.md).
