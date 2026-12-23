# a5vk: OpenBuild playable at 30 fps on the XP8

Date: 2026-12-21. Status: approved. Revised on 2026-12-21 after the GPU-clear
work and the survey of comparable drivers
([`a5vk-comparable-drivers.md`](../../a5vk-comparable-drivers.md)); the
operator approved the new order of work the same day. Steps 0 and 1 of the
first version are done.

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
4. **No regression** against the a5vk CTS expectation files (`graphics/a5vk/cts`)
   or the standalone bench tools (`xp8-vktri`, `xp8-vktest`, `xp8-vktransfer`,
   `vkcube`; `xp8-vkwsi` from the `xp8800` repository).

## Non-goals

- 30 fps at native 1080×1920, with PBR, or at render distance 12.
- An LRZ buffer. Tile-based (GMEM) rendering with binning is not built
  under this design either; item 9 is the measured decision whether to open
  a design for it.
- New Vulkan features for Bevy (graphics storage buffers, compute-driven
  preprocessing, independent blend, multisampled depth).
- Changing the Iced shell's renderer. Work is tested from an isolated staged
  runtime; the installed runtime changes only through a tagged release.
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

### After the GPU clears (same day)

Steps 0 and 1 of the first version were then done: three baseline runs, and
attachment clears moved to GPU draws. Evidence:
`docs/evidence/vulkan-gpu/baseline-20261221/` and
`docs/evidence/vulkan-gpu/gpu-clears-20261221/`. Same scene, native
1080×1920, per frame:

| Where the time goes | Count | ms |
|---|---|---|
| Whole frame (2.7 fps) | | 366 |
| Fence wait for graphics submits | 7 submits, 62 draws | 142 |
| Client share (outside the driver's timed entry points) | | 118 |
| CPU build of draw streams | 62 | 43 |
| Pipeline barriers (18 ms of it fence wait) | about 40 | 33 |
| Descriptor set updates | about 2200 | 13 |
| Buffer copies on the CPU | 24 | 11 |
| Attachment clears | 4 | 0.5 |

- **The GPU clock is a small cost.** With the governor held at
  `performance`, the graphics fence wait fell from 122 ms to 112 ms and the
  frame from 499 ms to 490 ms.
- **The phone preset has not been measured.** The client on the phone
  ignores the resolution request (OpenBuild issue 330), so every run is at
  native resolution.
- **The 142 ms is not split.** It is wall time in the fence wait; nothing
  says which pass costs what.

An earlier version of this design ranked per-draw driver overhead first, on
an assumed draw count of several hundred per frame. The measured count is 62.
The order below follows the measurements and the driver survey.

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

Work is ordered by measured cost and by what makes later steps safe. Each
item ends with the same profiled run, so the next one is chosen from
numbers. References such as P1 or S1 are sections of the driver survey.

### Done

- **Baseline** (first version's step 0): three profiled runs, the governor
  test, spans on the remaining driver entry points, the per-frame pass list.
- **Clears on the GPU** (first version's step 1): 306 ms a frame to 0.5 ms.
  One pipeline per clear kind, with the value loaded at draw time, for every
  colour and depth format the driver renders to. The CPU path remains as the
  fallback.

### 1. Expectation files and the full conformance list (S1)

Every later item is gated on this.

- `fails`, `flakes` and `skips` files in the repository beside a
  `deqp-runner` suite file, in Mesa's format. A skip carries a written
  reason.
- The full must-pass list runs on the phone in fractions. Groups that hang
  or lose the device are skipped by name until fixed.
- Any result that differs from the files fails the run, including an
  unexpected pass.
- This replaces the 52 exact cases of `cts-run.py` as the regression check.

### 2. Tracing with per-pass GPU times (survey, tracing section, option A)

Before item 4, so that the 142 ms is measured and not guessed.

- **In the driver:** per-thread span buffers in place of the global lock;
  self time, a maximum and histogram buckets per span name; one span-name
  scheme. No telemetry dependency and no network code in the driver.
- **GPU time per pass:** the command stream writes the GPU's counter to a
  buffer at the start and end of each render pass (`CP_EVENT_WRITE` with
  `RB_DONE_TS`); the driver reads it after the fence. Freedreno uses this
  event on a5xx for queries; it is untested for tracing, and the counter
  rate on this unit has to be measured first.
- **Out of the driver:** compact per-frame records go to a file or a local
  socket. A small sidecar program posts them as OTLP to the collector that
  already runs on the phone, which forwards to the operator's OpenObserve
  server.
- **What is sent:** always-on histograms per span name every 10 s; a full
  span tree only for frames over budget or the slowest five a minute, with
  runs of identical siblings collapsed.
- **Off by default.** One relaxed atomic read per site when off.
- To confirm at the start: that the collector accepts trace and metric
  streams, and its headroom under bursts.

### 3. Read switches once (P2)

Read every `A5VK_*` switch once at device creation into one settings
structure. Today there are 84 reads, some per draw.

### 4. Barriers without submits (P1; 33 ms measured)

Pipeline barriers stop submitting. Each records pending cache-flush and
invalidate bits, which the next GPU job emits in its prelude. Flushes are
emitted before invalidates, as Turnip does. A switch keeps the old
behaviour.

### 5. Flat, pre-encoded descriptor sets (P3; 13 ms measured, part of 43 ms)

A descriptor set becomes one flat array of ready-to-emit words, written at
`vkUpdateDescriptorSets` time. Binding a set at a draw is a copy or a
pointer, not a walk of per-binding structures.

### 6. Non-blocking submit (P4; overlaps 142 ms with the client's 118 ms)

- `vkQueueSubmit` returns without waiting. `VkFence` and semaphore signals
  follow the kernel fences from the queue thread.
- A userspace completion stamp, written by the GPU at the end of each
  submit, answers "is it done" without a system call.
- Per-buffer fences: CPU-side operations (copies, fills, readback, CPU
  clears) wait only for GPU work on the memory they touch. CPU work stays
  in order with GPU work.
- One device-wide buffer list for submits. Merged submits stay under the
  kernel's limit of 128 commands.
- Present waits for the fence that last wrote the swapchain image.
- **Fault counter check (S2):** compare the kernel's GPU fault counters
  before and after, so that device loss is still seen when waits are
  asynchronous.
- A switch restores the wait after every submit.

### 7. Pass-stream backend (P5, C4; 43 ms CPU measured, and part of 142 ms)

New code in new modules (working names `pass.rs` and `submit.rs`).

- One internal "begin rendering" primitive. Render passes, and later dynamic
  rendering, both lower to it.
- `vkCmdBeginRenderPass` opens a pass stream. Prologue once per pass: render
  mode, mode-control registers, framebuffer, one cache prelude, then the
  clears.
- Per draw, only state that changed, tracked with dirty bits as in
  Freedreno's `fd5_emit.c`. Not `CP_SET_DRAW_STATE` groups.
- Epilogue once per pass: one colour flush, one depth flush, one timestamp.
  No per-draw flush, poll or wait-for-idle.
- UBO ranges that IR3 pushes into the constant file are loaded indirectly
  from the buffer's GPU address. Push constants are written into the
  stream. Shader private memory is allocated once per pipeline.
- A pass uses the new backend only when every draw in it qualifies. Passes
  with an active occlusion query, multisampled targets, indirect draws,
  secondary command buffers, or layered or multi-attachment colour targets
  go whole to the old path at first.
- A switch forces the old path everywhere. A stale-register debug mode
  (S4) checks that no state is forgotten.

### 8. GPU copies and buffer reuse (P6, P7; 11 ms measured)

- Buffer and image copies as `CP_BLIT` on the GPU where formats allow; the
  CPU path otherwise, through persistent mappings with no intermediate heap
  buffer.
- A cache of freed buffer objects by size class.

### 9. Decision gate: tiled rendering with binning (P8)

Not built under this design. After item 7, with per-pass GPU times from
item 2: if GPU time is the largest remaining cost and the frame is still
over budget at the phone preset, open a separate design for GMEM rendering
with binning. It is the only technique that shrinks the GPU work itself,
and the largest and riskiest item.

### Independent, at any point

- **Vulkan 1.1 gaps and extension names (C1, C3).** Add the missing core
  entry points (`vkTrimCommandPool` and others) and advertise by name the
  extensions the driver already implements.
- **The GPU clock.** Measured at about 10 ms of 499 ms. If wanted, the
  game's launcher holds a governor or minimum frequency while it runs and
  restores it on exit. Thermal limits apply.

### The XP8 preset in OpenBuild

In the client's `xp8` feature, in the OpenBuild repository. It can be built
in parallel with the driver items. Tracked there as issues 330 to 333.

*Note, 2026-12-23: the OpenBuild issue numbers in this document belong to
OpenBuild's own tracker, not to this repository, and have no links here.*

- **Resolution.** The camera renders to a 720×1280 target that a final pass
  scales to the surface (issue 330; needed before the preset can be
  measured at all).
- **Render distance** defaults to 6.
- **Terrain material.** Vertex colour or atlas texture, the existing
  lightmap, and distance fog. The three alpha layers stay. No clustered
  lights, no PBR.
- **Everything else that uses `StandardMaterial`** is set to unlit.
- **Tonemapping** set to a LUT-free mode.
- **Client frame cost.** The client's share measured 118 ms at native
  resolution. At 30 fps the whole client has 33 ms.

### The Freedreno GLES spike (throwaway)

Purpose: frames per second in-world at the preset on a mature driver, which
separates client cost from a5vk cost. Get the XP8 client to create a wgpu
GLES surface on the live session with the private Freedreno Mesa. No tests,
nothing merged. Stop after two bench sessions if the surface problem is not
solved; the other steps do not wait on it.

### Decision gates

- **Client share.** It is 118 ms against a budget of 33 ms, so the client
  work in the preset is on the critical path and does not wait for the
  driver.
- **After each driver item.** Rerun the profile and the expectation files;
  reorder the remaining items if the numbers say so.
- **After item 7:** the binning decision (item 9).
- **All items done, below 30 fps with GPU wait dominant.** Lower the preset
  to about 540×960 and distance 4 if the operator accepts the look.
- **Spike under 20 fps at the preset.** Treat 540×960 and distance 4 as the
  working target, subject to the operator.

## Constraints

- The driver lives in this repository. The phone, its bench rules, the work
  log and the trust ledger belong to the private `xp8800` repository; its
  hard rules apply to every phone run. Nothing touches eMMC, fastboot, EDL
  or NV.
- Phone runs need the operator's go-ahead. The Iced shell has priority on
  the phone.
- Test from an isolated staged runtime with matched ICD, shim and worker.
  The installed runtime changes only by a tagged release installed with
  `install-phone.sh`.
- Keep a switch for each slow, safe behaviour that an item removes (S3).
- No telemetry or network dependency in the driver.
- No new dependencies without `cargo-audit` and `cargo-deny` passing.
- This repository is public: no addresses, serial numbers, host paths or
  server details in code, documents or evidence.

## Testing

- Host unit tests: golden PM4 for the pass prologue, dirty-state elision
  and the epilogue; the pending barrier bits; the flat descriptor encoding;
  the fence tracker and the CPU-access wait rule; the span buffers.
- On the phone, per item: the expectation files from item 1, the bench
  tools, `vkcube` for 60 s, then the profiled OpenBuild run.
- At the end: the goal-1 walk and the 5-minute soak.
- Each phone-tested checkpoint is committed with its evidence under
  `docs/evidence/vulkan-gpu/`.

## Known starting points in the code

- `A5VK_OP_PROFILE=1` prints the span report used above every 30 presents
  (`drivers/a5vk/src/diagnostics.rs`).
- `settings.rs` reads every `A5VK_*` switch once (item 3).
- `msm.rs` defines no fault-counter parameter (`MSM_PARAM_FAULTS`).
  *Correction, 2026-12-23: `msm.rs` now reads the fault count of the driver's
  queue (`MSM_SUBMITQUEUE_PARAM_FAULTS`), and the driver checks it after each
  submit it has waited for.*
- `graphics/a5vk/cts-suite.py` runs the conformance list and compares it with
  the expectation files.
- `SS4_INDIRECT` constant loads are already encoded in `graphics.rs`.
- `gem_cpu_prep` exists, but most CPU write paths pass `MSM_PREP_NOSYNC`.
- The `a5vk-queue` thread in `queue.rs` runs only while work is deferred.
  *Correction, 2026-12-23: by default it now prepares and submits all queue
  work, a second thread (`a5vk-complete`) waits for draw batches, and both stay
  until the device is destroyed.*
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
- The dirty-bit grouping, following Mesa's `fd5_emit.c` where it applies.
- The record format between the driver and the tracing sidecar.
- Whether submits are per pass or per command buffer.
- How the 720×1280 render target is produced in Bevy.
- The fixed-walk mechanism in the client.
