# a5vk: what comparable open-source drivers do

Date: 2026-12-21. Status: survey, no driver code changed.

This survey reads Mesa 26.3.1 for techniques that a5vk can adopt for speed, stability and application compatibility. It feeds the [30 fps design](superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md). It also covers how to send driver timing to a self-hosted OpenObserve server.

## How to read this

- Source read: the Mesa 26.3.1 release archive recorded in [`verified-artifacts.md`](verified-artifacts.md), and `drivers/a5vk/src` at `c678eb8`.
- Method: four parallel source readings (Freedreno a5xx, Turnip, v3dv with PanVK and the shared Vulkan runtime, tracing). I then checked these claims directly: environment reads in hot paths, the barrier submit, the missing entry points, the missing faults check, and the a5xx LRZ switch. Other file and line references come from the readings and were not each re-checked.
- Nothing was built or run. Every gain below is an estimate against the measured frame, not a measurement.
- Mesa is MIT and a5vk is `MIT OR Apache-2.0`. Ported code needs the Mesa copyright notice kept.

The measured frame (run E, [evidence](evidence/vulkan-gpu/gpu-clears-20261221/README.md)): about 366 ms. GPU wait 142 ms, draw building 43 ms, barriers 33 ms, descriptor updates 13 ms, copies 11 ms, the client about 118 ms.

## The drivers

| Driver | Mesa path | Why it is comparable |
|---|---|---|
| Freedreno a5xx (GLES) | `src/gallium/drivers/freedreno/a5xx`, `src/freedreno/drm` | Same GPU family. Already a5vk's register reference. |
| Turnip | `src/freedreno/vulkan` | Adreno Vulkan for a6xx and later. Same kernel interface and command format. |
| v3dv | `src/broadcom/vulkan` | From-scratch Vulkan for a weak mobile GPU; conformant. |
| PanVK | `src/panfrost/vulkan` | Small driver that leans on the shared runtime. |
| Shared runtime | `src/vulkan/runtime`, `src/vulkan/util` | What every Mesa Vulkan driver gets for free. |

No production Rust Vulkan driver was found to compare against.

## Main conclusions

1. **The approved design has the right shape.** Mesa drivers build the command stream while recording, emit only changed state, never submit for a barrier, and do not block the application on the GPU. Design steps 3 and 4 are those same things.
2. **Three cheap items are missing from the design** and should go first: read `A5VK_*` switches once, flat pre-encoded descriptor sets, and a userspace completion timestamp.
3. **Tiled rendering is the only technique that shrinks GPU work itself**, and Mesa uses it for almost every 3D pass on this GPU. It is also the largest and riskiest item. It should stay behind a measurement.
4. **Compatibility is mostly bookkeeping.** Several Vulkan 1.1 core functions are absent, and several extensions a5vk already implements are not advertised by name.
5. **Test practice is the cheapest stability gain.** Mesa gates every change on expectation files for the full conformance list. a5vk checks 52 cases.

## Performance techniques

Ranked by estimated gain for the effort.

### P1. Barriers cost nothing (33 ms)

- **Upstream:** Turnip's `tu_barrier` and `tu_flush_for_access` (`tu_cmd_buffer.cc`) only set pending flush bits. The bits become a few cache events before the next draw or blit (`tu6_emit_flushes`). Freedreno has no barrier submits at all; cache events sit in the batch prologue and epilogue.
- **a5vk today:** `execute_barrier` calls `submit_cache_action`, which is its own kernel submit and a fence wait (`icd.rs` near 10984). Skipping is opt-in through `A5VK_DEFER_REDUNDANT_BARRIERS=1`.
- **Rule to copy from Turnip:** always flush the colour cache before invalidating it.
- **Effort:** small to medium. **Risk:** medium; a5vk has notes on cache aliasing failures at high GPU clock.
- **Design:** this is step 3, first part.

### P2. Read switches once (part of 43 ms)

- **Upstream:** Turnip parses `TU_DEBUG` once at start (`tu_util.cc`).
- **a5vk today:** `icd.rs` has 84 `std::env::var` reads. Several are per draw (`A5VK_CACHE_DRAW_BOS`, `A5VK_FLUSH_EVERY_SUBMIT` near line 9162). `submit_profile_enabled` reads the environment on every submit.
- **Effort:** small. **Risk:** none. **Design:** new item.

### P3. Flat, pre-encoded descriptor sets (13 ms, and part of 43 ms)

- **Upstream:** Turnip keeps each set as a block of final hardware words, so an update is a copy and a bind records an address (`tu_descriptor_set.cc`). Its bind step uses a6xx bindless registers, which a5xx does not have.
- **a5vk today:** a set is three hash maps keyed by binding and element. Every update takes the device-wide lock. Hardware words are built at draw time.
- **What transfers to a5xx:**
  - Flat arrays indexed by a slot computed from the layout.
  - Texture and sampler words encoded at update time, so draw building copies them.
  - A generation counter per set, so an unchanged set and pipeline reuse the last emitted block.
  - A lock per pool instead of the device lock.
- **Effort:** medium. **Risk:** low.
- **Not confirmed:** whether indirect state loads work for textures and samplers on the Adreno 508. Freedreno only uses them for constants.
- **Design:** replaces the smaller descriptor item in step 5.

### P4. Do not block on the GPU (overlaps 142 ms with the client's 118 ms)

- **Upstream, three building blocks:**
  - A userspace completion stamp. Freedreno ends each submit with an event that writes a sequence number into a mapped buffer (`fd_pipe_emit_fence`), so "is it done?" costs no system call.
  - A fence list per buffer (`fd_bo_add_fence`, `fd_bo_cpu_prep`). A CPU access waits only for work that used that buffer.
  - Kernel sync objects as fences (Turnip, `tu_knl_drm_msm.cc`), so `vkQueueSubmit` returns after the submit call. Turnip also keeps one device-wide buffer list instead of searching per draw.
- **a5vk today:** every submit is followed by `wait_fence` (`icd.rs` near 7585). `msm.rs` has no sync object or fence file support. The buffer table is searched linearly per draw.
- **Effort:** medium to large. **Risk:** medium. CPU paths must then wait for the buffers they touch.
- **Limit to respect:** Freedreno caps merged submits at 128 commands, because more can overflow the kernel ring and deadlock.
- **Not confirmed:** the kernel interface version on the phone.
- **Design:** this is step 3, second part. The completion stamp and per-buffer fences are new detail.

### P5. Build the stream while recording, emit only changes (rest of 43 ms, part of 142 ms)

- **Upstream:**
  - Turnip writes draws into a per-pass stream at record time. Submit only chains the streams (`tu_cmd_render_sysmem`, `tu_cs_emit_call`).
  - Freedreno a5xx emits each register group only when its dirty bit is set (`fd5_emit_state`). Depth, blend, rasteriser and sampler words are computed once at create time.
  - Global setup is emitted once per batch (`fd5_emit_restore`, `fd5_emit_sysmem_prep`).
- **a5vk today:** `emit_graphics*` builds a whole stream per draw, including render mode and cache control registers, then copies it into a batch buffer. All of this runs inside `vkQueueSubmit` under one lock.
- **Do not copy:** Turnip's draw-state groups. The opcode exists for a5xx but no upstream a5xx driver uses it, so it is unproven on this GPU. Use dirty bits and inline writes, as Freedreno does.
- **Effort:** large. **Risk:** medium. **Design:** this is step 4, and Mesa confirms it.

### P6. Copies on the GPU (11 ms)

- **Upstream:** Freedreno's 2D engine copies images and buffers (`fd5_blitter.c`, `emit_blit_buffer`). It rejects scaling, multisampling, 10-bit formats and channel-width changes.
- **a5vk today:** `blit2d.rs` has the 2D command builder. Buffer copies run on the CPU.
- **Effort:** small to medium. **Risk:** low to medium. **Design:** fits step 5.

### P7. Buffer reuse (small frame gain)

- **Upstream:** size-bucketed buffer caches with expiry (`freedreno_bo_cache.c`, `v3dv_bo.c`, 64 MB cap in v3dv). Mappings kept for a buffer's life. Small state allocated inside shared buffers (`tu_suballoc.cc`).
- **a5vk today:** every allocation creates a kernel buffer. Only draw scratch buffers are reused. Mapping is a fresh `mmap` per call, with optional caches behind switches.
- **Benefit:** fewer system calls, and a retry path when memory is short.
- **Effort:** small to medium. **Risk:** low. Contents must be zeroed where Vulkan requires it.

### P8. Tiled rendering with binning (the 142 ms itself)

- **Upstream:** Freedreno uses tiled rendering for nearly every real 3D pass on a5xx. Direct rendering is chosen only for a batch with no clear, no depth or blend, and at most 5 draws. The sample-count autotuner is a6xx only. The implementation is `fd5_gmem.c`: tile setup, load only what needs restoring, replay the draws, store only what is kept, and a binning pass so each tile runs only the draws that touch it.
- **On this phone:** the GLES session already runs Freedreno forced to tiled mode. The private Mesa patch only changes a direct-mode register value.
- **a5vk today:** direct mode only.
- **Cost of adopting:** a second vertex shader variant, visibility streams, unhandled overflow, and hang potential. At 1080×1920 the draw list would replay for many tiles, so binning is mandatory. It needs P5 first.
- **Effort:** large. **Risk:** high.
- **Not confirmed:** that the remaining GPU time is limited by fill or memory bandwidth, which is the case tiling helps. Mesa's choice is a hint, not a measurement for this workload.
- **Recommendation:** decide after P1 to P5, using per-pass GPU times from the tracing work below.

### Not recommended now

- **Early depth rejection (LRZ).** On a5xx Mesa marks it experimental and leaves it off by default (`FD_MESA_DEBUG=lrz`).
- **Linking Mesa's shared runtime.** It depends on Mesa's utility library, its shader compiler representation, and on every object embedding Mesa's base struct. Port ideas instead.
- **The event-based fast clear** (`fd5_clear`). It is smaller than a clear draw, but clears already cost 0.6 ms.

## Compatibility techniques

### C1. Fill the Vulkan 1.1 gaps

**Corrected on 2026-12-21.** The first version of this section listed missing core functions. It read only the table in `icd.rs`; the functions are in a second table in `core_queries.rs`. A comparison with the Vulkan registry found no missing 1.0 or 1.1 command. It did find four missing commands that `VK_KHR_swapchain` needs on a 1.1 driver (`vkAcquireNextImage2KHR`, `vkGetDeviceGroupPresentCapabilitiesKHR`, `vkGetDeviceGroupSurfacePresentModesKHR`, `vkGetPhysicalDevicePresentRectanglesKHR`). These were added in issue #18.

### C2. Check the dispatch table against the registry

- **Upstream:** Mesa generates entry points and dispatch tables from the Vulkan registry (`vk_entrypoints_gen.py`, `vk_dispatch_table_gen.py`). Disabled extensions are hidden and aliases come for free.
- **a5vk:** `gen-entrypoints.py` writes the advertised extensions, the command lists and the aliases from `vk.xml` to `src/entrypoints.rs`. A host test fails if a listed command has no entry point. `vkGetDeviceProcAddr` returns null for commands of extensions that the application did not enable.

### C3. Advertise what already works

Done in issue #18, except the two names marked as cheap. These are core 1.1 behaviour that a5vk implements, but the extension names and aliases were absent: `KHR_maintenance1`, `KHR_maintenance3`, `KHR_bind_memory2`, `KHR_get_memory_requirements2`, `KHR_descriptor_update_template`, `KHR_dedicated_allocation`, `KHR_storage_buffer_storage_class`, `KHR_relaxed_block_layout`. Also cheap: `KHR_driver_properties` and `KHR_copy_commands2`. Effort: small. Which names wgpu looks for was not confirmed.

### C4. One internal "begin rendering" primitive

- **Upstream:** the shared runtime implements legacy render passes, render pass 2 and multiple subpasses on top of the driver's dynamic rendering entry point (`vk_render_pass.c`). PanVK implements only that entry point.
- **a5vk today:** legacy render passes with several subpasses and input attachments work (#47, #48). `KHR_create_renderpass2` uses the same render pass path (#126). `KHR_dynamic_rendering` and `KHR_imageless_framebuffer` are missing.
- **Gain:** `KHR_create_renderpass2`, `KHR_dynamic_rendering`, multiple subpasses, `KHR_imageless_framebuffer`. It unblocks the conformance groups that were NotSupported in today's run.
- **Effort:** medium to large. **Risk:** medium, because it is the hot path. It fits naturally with P5.
- **Not confirmed:** that it fixes the five device-loss cases in the format tests.

### C5. Later items

- **Sync objects for fences and semaphores**, then `KHR_synchronization2` (`vk_sync_timeline.c`, `vk_synchronization.c`). Shares its base with P4. Effort: large. `KHR_timeline_semaphore` is there, with counters in the driver (#125).
- **A real pipeline cache** keyed by shader, state and compiler build, kept on disk (`v3dv_pipeline_cache.c`). It cuts start-up and hitching, not the steady frame. a5vk's cache is an empty header. Effort: medium.
- **A dirty-bit table for dynamic state** (`vk_graphics_state.c`), needed before extended dynamic state. Effort: medium.

## Stability and test practice

### S1. Expectation files for the full conformance list

- **Upstream:** each driver keeps `*-fails.txt`, `*-flakes.txt` and `*-skips.txt` beside a `deqp-runner` suite file (`src/broadcom/ci`, `src/freedreno/ci`). The full must-pass list runs in fractions. Any result that differs from the files fails the job, including an unexpected pass.
- **a5vk today:** `graphics/a5vk/cts-run.py` with 52 exact cases, and results in prose.
- **Adopt:** the three files in the repo, the full list run in fractions on the phone, and skips with a written reason for groups that hang or lose the device.
- **Effort:** small to medium. **Risk:** none. This should come before the larger changes, because it shows regressions per commit.

### S2. Fault counter check

- **Upstream:** Freedreno and Turnip compare the kernel's GPU fault counters before and after (`fd_get_device_reset_status`, `msm_device_check_status`).
- **a5vk today:** device loss is seen only through submit or wait errors. `msm.rs` defines no faults parameter.
- **Effort:** small. It matters more once waits are asynchronous.

### S3. Debug switches to keep

Mesa keeps switches that force the slow, safe behaviour for bisecting: flush at every point, wait after every draw, force direct or tiled mode, disable binning. a5vk's current behaviour is those slow modes. Each one should stay as a switch when P1, P4 and P5 remove it. The design already requires a fallback switch for the new backend.

### S4. Smaller items

- **Stale-register mode.** Turnip can poison registers at the start of a submit to expose state the driver forgot to emit (`TU_DEBUG_STALE_REGS_RANGE`). Cheap, and useful with dirty-bit emission.
- **Standard dump format.** Writing command dumps in Freedreno's `.rd` format would let `cffdump` and `crashdec` read them.
- **Ordering of CPU work.** v3dv runs CPU jobs in order with GPU jobs and waits for earlier GPU work first. a5vk's CPU fallbacks should be audited for the same rule once waits are asynchronous.
- **Full state restore at the start of every submit.** Freedreno does this because another process may have used the GPU. a5vk's values match Freedreno's for this GPU.

## Tracing and OpenObserve

### What exists

- The phone runs `otelcol-contrib` with a receiver on `127.0.0.1:4318`. It forwards to a self-hosted OpenObserve server.
- The phone reaches the OpenObserve LAN ingest address over Wi-Fi (an unauthenticated POST returned 401).
- `apps/xp8-otel` is a zero-dependency Rust library that posts spans, metrics and logs to that receiver. The Vulkan test programs use it.
- The driver has its own profiler (`A5VK_OP_PROFILE`): 31 span sites, a count and a sum per name, a text report every 30 presents.
- The driver deliberately has no telemetry dependency. `diagnostics.rs` and `a5vk-debugging.md` state that the test harness owns telemetry.

### Gaps in the driver's profiler

This list describes the driver on 2026-12-21. Issue #10 added per-thread buffers, self time, maximum, histogram, one name form and a record per frame (see [Span times](a5vk-debugging.md#span-times)). GPU times and the sidecar are still missing.

- No maximum, histogram, start time, parent or thread per span. Parents and children double-count.
- One global lock and a string-keyed map per span: more than 2000 lock operations per frame when on.
- GPU time is only the wall time of the fence wait. Nothing splits it by render pass.

### What Mesa does

- **Two layers.** Sparse CPU scopes around system calls, shader compiles, submits and waits (`cpu_trace.h`), and GPU stage spans per render pass, clear, blit and copy (`u_trace`, `tu_tracepoints.py`).
- **Near-zero cost when off:** one relaxed atomic read per site.
- **GPU timestamps.** The command stream writes the GPU's always-on counter into a buffer at stage boundaries. The driver reads it after the fence.
- **This works on a5xx.** Freedreno's timestamp query uses the same event on this GPU family (`fd5_query.c`), and a5vk already has the register constants. Mesa does not wire a5xx into its GPU tracing, so this path is untested upstream. The counter rate of 19.2 MHz was not measured on this unit.

### Options for sending data

| Option | How | For | Against |
|---|---|---|---|
| A. Sidecar exporter (recommended) | The driver writes compact per-frame records to a file or local socket. A small program built on `xp8-otel` posts them to the local collector. | Keeps the "no telemetry in the driver" rule. No thread or socket inside applications. Works with the collector down. | One more process and a record format to keep stable. |
| B. Exporter thread in the driver | Link `xp8-otel` and post to the local collector directly. | Fewest parts. | A thread and socket in every Vulkan process. The driver aborts on panic, so an exporter bug kills the application. Reverses a written rule. |
| C. JSON lines to the journal | Use the collector's existing journal receiver. | No new code path. | Arrives as logs, not traces. Journal rate limits drop bursts. |

Posting straight to OpenObserve over HTTPS from the driver is rejected: it needs a TLS library and puts credentials in every process.

### What to send

Full detail is not feasible: about 2000 spans per frame at 30 fps is about 1.2 GB of JSON a minute.

- **Always on:** metrics, one histogram per span name, exported every 10 s. Under 100 KB a minute.
  - `a5vk.frame.duration`
  - `a5vk.span.duration` with attribute `span.name`, plus time per frame and calls per frame
  - `a5vk.gpu.wait` by stage
  - counters: passes, pixels, draws, copy bytes
- **On demand:** a full span tree for frames over budget, or the slowest five a minute. Runs of identical siblings (for example 400 draws) collapse into one span with count, sum and maximum. About 175 KB a minute.
- **Span tree:** frame → Vulkan entry point; frame → submit → render pass (extent, draws, load operations) → operation class; frame → GPU wait, with GPU begin and end times per pass.
- **Finding the slowest calls:** group `a5vk.span.duration` by `span.name` and order by the 95th percentile or by time per frame. The traces then show which frame and why.

### Needed in the driver whichever option is chosen

- Per-thread buffers instead of the global lock.
- Self time or explicit depth, so parents do not double-count.
- A maximum and histogram buckets per name.
- GPU timestamps per render pass.
- One span-name prefix scheme (`record:Draw` breaks it today).

### Not confirmed

- That OpenObserve already receives trace and metric streams from the phone.
- The collector's headroom (128 MiB limit) under trace bursts.
- The kernel tracepoint names for the MSM GPU on this kernel.

## Proposed changes to the 30 fps design

Approved by the operator on 2026-12-21 and applied to the [design](superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md).

| Order | Item | Design today | Proposed |
|---|---|---|---|
| 1 | Expectation files and the full conformance list (S1) | Not present | New, first. Every later step is gated on it. |
| 2 | Tracing with per-pass GPU times, sent to OpenObserve (option A) | Step 0 used the text profiler | New, before step 3. It replaces guessing about the 142 ms. |
| 3 | Read switches once (P2) | Not present | New, small. |
| 4 | Barriers without submits (P1) | Step 3 | Unchanged, with Turnip's flush-before-invalidate rule. |
| 5 | Flat pre-encoded descriptor sets (P3) | Small item in step 5 | Moved up and enlarged. |
| 6 | Non-blocking submit (P4) | Step 3 | Add the completion stamp, per-buffer fences, the device-wide buffer list and the 128-command limit. Add the fault counter check (S2). |
| 7 | Pass-stream backend (P5) | Step 4 | Unchanged. Use dirty bits, not draw-state groups. Build it on one internal "begin rendering" primitive (C4). |
| 8 | GPU copies, buffer reuse (P6, P7) | Step 5 | Unchanged. |
| 9 | Tiled rendering with binning (P8) | Not present | New decision gate after item 7, decided on measured per-pass GPU time. |
| — | Vulkan 1.1 gaps and extension names (C1, C3) | Not present | Small, independent; can be done at any point. |
| — | The GPU clock, the OpenBuild preset, the GLES spike | Steps 2 and 6, spike | Unchanged. |
