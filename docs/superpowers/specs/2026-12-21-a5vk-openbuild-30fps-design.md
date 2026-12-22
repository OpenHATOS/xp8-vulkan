# a5vk: OpenBuild playable at 30 fps on the XP8

Date: 2026-12-21. Status: revised after measurement; for operator approval.

## Intent

Let users play OpenBuild on the Sonim XP8. Today the game runs in-world at
about 1.4 fps on the a5vk Vulkan driver. The aim is a game that is playable
while moving around a world, on the phone's own panel, booted from microSD.

The driver and the XP8 build of the client are designed together. The Adreno
508 and the eight Cortex-A53 cores are the fixed quantities.

## Goals

1. **30 fps in-world at the phone preset.** Median frame time at or below
   33 ms and 1 % low at or above 20 fps, over 60 s of walking a fixed loop
   that stays inside the already loaded and meshed area (no dirty or active
   mesh work at the start; no new chunks streamed). Server: the host build on
   the generated world `playtest-xp8/data/worlds/world`, as in attempt 32.
   Measured from raw client frame times and cross-checked against Wayland
   presents. A second walk that streams new chunks is reported for
   information and is not part of the pass mark.
2. **The phone preset** (an XP8-only build preset; the desktop game is
   unchanged):
   - render at about 720×1280, scaled to the 1080×1920 panel;
   - render distance 6;
   - a simple terrain material in place of Bevy's PBR `StandardMaterial`.
   The operator judges on the panel whether the look is acceptable.
3. **Stability unchanged from attempt 32.** A 5-minute in-world soak with no
   device loss, zero new kernel log lines, and no compositor restart.
4. **No regression** in the a5vk CTS baseline (`graphics/a5vk/cts-baseline.txt`)
   or the standalone bench tools (`xp8-vktri`, `xp8-vktest`, `xp8-vktransfer`,
   `xp8-vkwsi`, `vkcube`).

## Non-goals

- 30 fps at native 1080×1920, with PBR, or at render distance 12.
- Tile-based (GMEM) rendering, binning, and an LRZ buffer. These are a
  possible later design, decided by measurement (see Decision gates).
- New Vulkan features for Bevy (graphics storage buffers, compute-driven
  preprocessing, independent blend, multisampled depth).
- Replacing the installed a5vk runtime or the Iced shell's renderer. Work is
  tested from an isolated staged runtime.
- Any eMMC, fastboot or EDL action.

## Anti-goals

- Reaching the number with visible corruption, missing geometry, or a look so
  degraded the game is unpleasant on the panel.
- A fast path that makes the driver wrong for other clients (Iced, CTS).
- GPU faults or hangs traded for speed.

## What was measured

Run of 2026-12-21 with `A5VK_OP_PROFILE` spans, native 1080×1920, render
distance 12, world fully meshed (726 meshed, 0 dirty, 0 tasks). Evidence:
`docs/evidence/vulkan-gpu/opprofile-20261221/`. Mean of the last four
30-frame windows, per frame:

| Where the time goes | Count | ms | Share |
|---|---|---|---|
| Whole frame | | 721 | 100 % |
| Attachment clears, all on the CPU path | 4 | 306 | 42 % |
| Fence wait for graphics submits (GPU execution) | 7 submits, 62 draws | 207 | 29 % |
| Outside `vkQueueSubmit` (client, and untimed driver calls) | | 130 | 18 % |
| Pipeline barriers (each a submit and wait) | 40 | 38 | 5 % |
| CPU build of draw streams | 62 | 22 | 3 % |
| Buffer copies on the CPU (227 KiB) | 25 | 15 | 2 % |
| Present and acquire | 1 + 1 | 0.2 | 0 % |

Other readings from the same session:

- **The GPU clock sits at its floor much of the time.** The devfreq governor
  is `simple_ondemand` over 19.2–700 MHz; 11 of 20 in-world samples read
  19.2 MHz. Whether that lengthens the 207 ms of GPU wait has not been tested.
- **The connect screen costs 156 ms a frame** with five draws: one CPU clear
  is 90 ms of it.
- **The client is not CPU-starved overall.** The process used about one core
  of eight; the render thread and one compute-pool thread were busiest.

What this does not tell us: the cost at the phone preset, how the 130 ms
outside the driver splits between Bevy and untimed driver calls, and how much
of the GPU wait is the clock, the per-draw flushes, or real shading work.

An earlier version of this design ranked per-draw driver overhead first, on
an assumed draw count of several hundred per frame. The measured count is 62.
The order below follows the measurement.

## Approaches

**A. Evolve the executor in place.** Fix the measured costs inside the
existing op list: clears, barriers, copies, then submits.

**B. A render-pass backend beside the old path.** A new module writes PM4
into a command buffer as draws are recorded, with dirty-state tracking, one
flush per pass, and fences waited on only when a result is read.

**C. Run Bevy on the patched Freedreno GLES driver**, which already has
tiling, binning and LRZ. Attempt 20 stopped because wgpu saw no Wayland
present modes on GLES.

**Decision (operator, 2026-12-21):** B was chosen, with C as a throwaway
spike. After the measurement the operator directed: change the design to
follow the numbers, and still do the pass-stream backend if it gives a
performance gain, even a small one.

**Resulting shape:** the measured costs are fixed first, in the existing
executor where that is the direct route (the A items). The pass-stream
backend follows; the measurement shows it has a gain to collect (the 22 ms
of per-draw CPU build and the per-draw flushes inside the 207 ms GPU wait),
so it stays in scope. The C spike stays as a throwaway.

## Design

Work is ordered by measured cost. Each step ends with the same profiled run,
so the next step is chosen from numbers.

### Step 0. Finish the baseline (measurement only)

- **Preset baseline.** The same profiled run at 720×1280 (`OPENBUILD_WIDTH`,
  `OPENBUILD_HEIGHT`) and render distance 6, with today's material.
- **GPU clock test.** One run with the GPU devfreq governor held at
  `performance`, then restored. This is a temporary sysfs setting on the
  microSD boot and needs the operator's go-ahead as a phone setting change.
- **Split the 130 ms outside the driver.** Add spans to the remaining
  hot driver entry points (command recording, descriptor updates, memory
  map and flush) and capture raw client frame times with Bevy's own
  per-system timing, so client cost and driver cost are separate numbers.
- **Per-frame pass list** from the client at the preset: passes, attachment
  formats, and draws by kind.

### Step 1. Clears on the GPU (306 ms measured)

Every attachment clear in the measured run fell back to the CPU path. The
causes visible in the code: depth and stencil clears are always sent to the
CPU; colour clears use one pipeline per clear value with a cap of 16, and
only four 8-bit colour formats qualify.

- Colour clear: one pipeline for all values, with the colour loaded as a
  constant at draw time. Cover every colour format the driver can render to.
- Depth and stencil clear: a clear draw with depth write, compare `ALWAYS`,
  and stencil replace, for all three depth formats.
- The CPU path stays as the fallback for cases the GPU clear does not cover
  (multisampled, layered, partial-aspect D24S8 if it proves awkward).

### Step 2. The GPU clock (part of 207 ms, size unknown)

If step 0 shows the governor costs frame time, the fix is outside the
driver: a governor or minimum-frequency setting applied by the game's
launcher while it runs, restored on exit. Thermal limits from Phase 5 apply.
If the clock makes no difference, this step is dropped.

### Step 3. Barriers and submission (38 ms measured, plus overlap)

- Pipeline barriers stop submitting. Their cache actions fold into the next
  GPU job's prelude.
- `vkQueueSubmit` no longer waits. A fence tracker records the kernel fence
  of each MSM submit; `VkFence` and semaphore signals follow those fences
  from the queue thread, which becomes persistent or is woken per submit.
- CPU-side operations (buffer and image copies, fills, CPU clears, readback)
  first wait for outstanding GPU work on the memory they touch, using
  `MSM_GEM_CPU_PREP` without `NOSYNC`.
- Present waits for the fence that last wrote the swapchain image before
  committing the buffer.

This also lets the client's 130 ms and the GPU's work overlap, which the
blocking design prevents today.

### Step 4. Pass-stream backend (22 ms CPU measured, plus per-draw flushes)

New code in new modules (working names `pass.rs` and `submit.rs`).

- `vkCmdBeginRenderPass` opens a pass stream. Prologue once per pass: render
  mode, mode-control registers, framebuffer, one cache prelude. Clears from
  step 1 at pass start.
- Per draw, only state groups that changed: program; vertex buffers and
  attributes; textures and samplers per stage; constants and UBO pointers
  per stage; rasteriser, depth and stencil; blend; viewport and scissor.
- Epilogue once per pass: one colour flush, one depth flush, one cache flush
  timestamp. No per-draw flush, poll or wait-for-idle.
- UBO ranges that IR3 pushes into the constant file are loaded with indirect
  `CP_LOAD_STATE4` from the buffer's GPU address, so the driver does not read
  application buffers while recording. Push constants are written into the
  stream. Shader private memory is allocated once per pipeline. Descriptor
  sets are resolved when the draw is recorded.
- A pass uses the new backend only when every draw in it qualifies. Passes
  with an active occlusion query, multisampled targets, indirect draws,
  secondary command buffers, or layered or multi-attachment colour targets go
  whole to the old path at first. If step 0's pass list shows the in-world
  passes need one of these, covering it is part of this step.
- A switch forces the old path everywhere.

### Step 5. Smaller driver items (15 ms measured)

- Buffer copies: one copy through persistent mappings, no intermediate heap
  buffer.
- Read every `A5VK_*` switch once at device creation.

### Step 6. The XP8 preset in OpenBuild

In the client's existing `xp8` feature, in the OpenBuild worktree:

- **Resolution.** The camera renders to a 720×1280 target that a final pass
  scales to the surface. The builder may choose another means with the same
  result.
- **Render distance** defaults to 6.
- **Terrain material.** Applies to the chunk material in `world_view.rs`.
  Vertex colour or atlas texture, the existing lightmap from `lighting.rs`,
  and distance fog. The three alpha layers (opaque, mask, blend) stay. No
  clustered lights, no PBR.
- **Everything else that uses `StandardMaterial`** (viewmodel, block
  entities, entities, sky objects, weather) is set to unlit in the preset.
- **Tonemapping** set to a LUT-free mode.
- **Client frame cost.** Whatever step 0 shows inside the client's share is
  addressed here. At 30 fps the whole client has 33 ms; it measured up to
  130 ms at distance 12.

The preset can be built in parallel with the driver steps, since it is in a
different repository.

### The Freedreno GLES spike (throwaway)

Purpose: frames per second in-world at the preset on a mature driver, which
separates client cost from a5vk cost. Get the XP8 client to create a wgpu
GLES surface on the live session with the private Freedreno Mesa. No tests,
nothing merged. Stop after two bench sessions if the surface problem is not
solved; the other steps do not wait on it.

### Decision gates

- **After step 0.** If the client's own share at the preset is above 33 ms,
  the client work in step 6 is on the critical path and starts first.
- **After each driver step.** Rerun the profile; reorder the remaining steps
  if the numbers say so.
- **After steps 1–6, below 30 fps with GPU wait dominant.** Lower the preset
  to about 540×960 and distance 4 if the operator accepts the look;
  otherwise open a second design for LRZ and binning.
- **Spike under 20 fps at the preset.** Treat 540×960 and distance 4 as the
  working target, subject to the operator.

## Constraints

- `AGENTS.md` hard rules apply. Phone runs need the operator's go-ahead for
  the bench session; nothing touches eMMC, fastboot, EDL or NV.
- The Iced shell has priority on the phone.
- Test from an isolated staged runtime with matched ICD, shim and worker; do
  not replace the installed runtime.
- Record host and phone changes in `docs/worklog.md`, and artifacts in
  `docs/verified-artifacts.md`.
- No new dependencies without `cargo-audit` and `cargo-deny` passing.
- Work continues on `feat/a5vk-87-stage-descriptor-maps-default` from the
  measured checkpoint. The earlier session's work on this branch is finished
  (`docs/handoff-vulkan-gpu.md`).
- The XP8 client changes are uncommitted in the OpenBuild worktree
  (`OPENBUILD_CHECKOUT`, Bevy 0.20). They
  are committed on a branch there before step 6 builds on them.

## Testing

- Host unit tests: golden PM4 for the clear draws, the pass prologue, each
  state group, dirty-state elision and the epilogue; the fence tracker; the
  CPU-access wait rule.
- On the phone, per step: the bench tools, `vkcube` for 60 s, the targeted
  CTS groups for the area changed (clears; draws, dynamic state, UBOs and
  push constants; synchronisation) against the baseline, then the profiled
  OpenBuild run.
- At the end: the goal-1 walk and the 5-minute soak.
- Each phone-tested checkpoint is committed with its evidence under
  `docs/evidence/vulkan-gpu/`.

## Known starting points in the code

- `A5VK_OP_PROFILE=1` prints the span report used above every 30 presents
  (`drivers/a5vk/src/diagnostics.rs`).
- GPU clears are refused in `try_gpu_clear_attachment_rects`; the cap is
  `MAX_CLEAR_PIPELINES`; the format list is `gpu_clearable_format`.
- `SS4_INDIRECT` constant loads are already encoded in `graphics.rs`.
- `gem_cpu_prep` exists, but most CPU write paths pass `MSM_PREP_NOSYNC`.
- The `a5vk-queue` thread in `queue.rs` runs only while work is deferred.
- The client has `OPENBUILD_WIDTH`, `OPENBUILD_HEIGHT` and `dev_autoplay.rs`
  (`OPENBUILD_AUTOPLAY`) as the base for the fixed walk. `telemetry.rs`
  records frame time only as histograms; raw samples are added.
- The client has no directional or point lights, so there are no shadow
  passes.
- The server must be started on the generated world
  (`--data-dir …/playtest-xp8/data`, default world name). The heavy
  `playtest-xp8/world` copy makes the server drop the client.

## Left to the builder

- Module and type names, and how the two recording forms coexist.
- The register grouping for dirty state, following Mesa's `fd5_emit.c` where
  it applies.
- Whether submits are per pass or per command buffer.
- How the 720×1280 render target is produced in Bevy.
- The fixed-walk mechanism in the client.
