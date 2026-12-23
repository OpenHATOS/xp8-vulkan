# a5vk debugging, devcoredump, and M5 conformance workflow

This is the operator workflow for the private `a5vk-rs` Vulkan ICD. It is host-side
reference material for Milestone 4/5; the ICD never depends on the OTel client.

## Reported capabilities

`docs/evidence/a5vk-capabilities.txt` lists the extensions, features, limits and formats that the driver reports with the default switches. A host test fails if the driver reports something else. It writes the new list to `drivers/a5vk/target/a5vk-capabilities.txt`. If the change is correct, copy that file to `docs/evidence/`.

`KNOWN_GAPS` in `drivers/a5vk/src/capability_audit.rs` lists the Vulkan requirements that the driver does not meet. Remove an entry when its gap is closed.

## Environment switches

The driver reads every switch once per process, at the first use
(`drivers/a5vk/src/settings.rs`). A later change to the environment has no
effect. "Set" means that any value, also `0`, turns the switch on. A host test
compares this list with the code.

| Switch | Default | Effect |
|---|---|---|
| `A5VK_DEBUG` | not set | Set: trace errors, shaders, pipelines, draws and fences to stderr |
| `A5VK_PROFILE` | not set | Set: print submit, wait and acquire averages |
| `A5VK_BATCH_STATS` | not set | Set: print batch statistics |
| `A5VK_PAGE_RUNS` | not set | Set: for each new buffer of 1 MiB or more, print how scattered its physical pages are. Needs root, and makes the allocation slow |
| `A5VK_OP_PROFILE` | not set | Set: print the time per named span |
| `A5VK_OP_PROFILE_FRAMES` | 30 | Presents between two span reports |
| `A5VK_TRACE` | not set | File, or `unix:` and the path of a datagram socket, for one record per frame |
| `A5VK_TRACE_SLOW_MS` | not set | With `A5VK_TRACE`: add the span tree to the record of a frame that takes this many milliseconds or more |
| `A5VK_DUMP_DIR` | not set | Directory for a copy of each submitted command stream |
| `A5VK_DEVCOREDUMP_ROOT` | `/sys/class/devcoredump` | Where a device-lost report looks for core dumps |
| `XP8_ICED_FRAME_LOG` | not set | File for present times (CSV) |
| `A5VK_DRM_RENDER_NODE` | `/dev/dri/renderD128` | GPU render node |
| `A5VK_COMPILER_LIB` | the installed shim | Path of the shader compiler shim |
| `A5VK_COMPILER_WORKER` | not set | Path of the compiler worker; not set or empty: compile in the process |
| `A5VK_COMPILER_TIMEOUT_MS` | 10000 | Time limit for the worker, 100 to 300000 |
| `A5VK_BC` | on | `0`: do not advertise BC texture formats |
| `A5VK_D24S8` | on | `0`: do not advertise `D24_UNORM_S8_UINT` |
| `A5VK_CUBE_ARRAY` | on | `0`: do not advertise cube arrays |
| `A5VK_SAMPLED_MSAA` | on | `0`: do not advertise sampled multisample images |
| `A5VK_OCCLUSION_PRECISE` | on | `0`: do not advertise precise occlusion queries |
| `A5VK_STAGE_DESCRIPTOR_MAPS` | on | `0`: all shader stages share the descriptor slots, and the per-set limits are lower |
| `A5VK_CACHE_SHADER_CODE` | on | `0`: upload shader code for each use |
| `A5VK_CACHE_DRAW_BOS` | on for draws, off for barriers | `0`: off for both; `1`: on for both |
| `A5VK_CACHE_DRAW_MAPPINGS` | on | `0`: map draw buffers for each use |
| `A5VK_REUSE_UBO_MAPPINGS` | off | `1`: read uniform data through the application's mapping |
| `A5VK_GPU_UNIFORMS` | on | `0`: the CPU copies uniform data into the command stream. With the default, the GPU loads it from the buffer |
| `A5VK_GPU_BUFFER_COPIES` | on | `0`: the CPU copies between buffers and waits for the GPU first. With the default, the GPU copies between two draws. The CPU still does copies that are not a multiple of 4 bytes |
| `A5VK_FLUSH_EVERY_SUBMIT` | on | `0`: no full cache flush after each graphics submit |
| `A5VK_DEFER_REDUNDANT_BARRIERS` | off | `1`: skip a barrier when no cache is dirty |
| `A5VK_PENDING_BARRIERS` | on | `0`: each barrier is a submit and a wait. With the default, a barrier submits nothing, and the next draw does its cache work |
| `A5VK_ASYNC_SUBMIT` | on | `0`: `vkQueueSubmit` and `vkQueuePresentKHR` wait until the GPU is done. With the default, they run on the queue thread |
| `A5VK_OVERLAP_SUBMITS` | on | `0`: the queue thread waits for the GPU after each submit. With the default, it prepares the next submit during that time, and a second thread waits for the GPU. No effect with `A5VK_ASYNC_SUBMIT=0` |
| `A5VK_CPU_CLEAR` | not set | Set: clear attachments on the CPU |
| `A5VK_CPU_DEPTH_COPY` | on | `0`: copy depth with shaders and not on the CPU; single-sampled images only |
| `A5VK_NO_DMABUF` | not set | Set: present through shared memory |
| `A5VK_LRZ_RESET` | on | `0`: do not reset the LRZ state for each draw |
| `A5VK_CCU_CNTL` | `56080` | Hexadecimal `RB_CCU_CNTL` for draws |
| `A5VK_BLIT2D_CCU_CNTL` | `10000000` | Hexadecimal `RB_CCU_CNTL` for 2D blits |

## Span times

The driver times its entry points, the commands that it runs, and each submit
and wait. Two switches turn this on. They can be used together:

- `A5VK_OP_PROFILE=1` prints a report to stderr every `A5VK_OP_PROFILE_FRAMES`
  presents.
- `A5VK_TRACE=PATH` appends one record to a file for each present. The driver
  stops at 64 MiB. `A5VK_TRACE=unix:PATH` sends each record to a datagram
  socket that a reader made before the application started. If the reader is
  too slow, records are lost. The application does not wait.

Span names have the form `group:name`:

| Group | Time in |
|---|---|
| `vk` | A Vulkan entry point |
| `rec` | Recording a command |
| `op` | Running a recorded command at submit |
| `draw` | One part of `op:Draw`: uniform reads, texture descriptors, building the commands, appending them to the batch |
| `msm_submit`, `msm_wait` | The submit call, and the wait for the GPU |
| `gpu` | The GPU, for each submit. The command stream measures this time. It is not CPU time, so do not add it to the self times |
| `flush` | Submitting batched draws or caches before other work |
| `clear` | Clearing attachments |

Names before 2026-12-22 in the evidence files: `record:Draw` is now `rec:Draw`,
`copy_buffer:hazard_flush` is `flush:copy_buffer_hazard`, and
`flush_batch_before_op`, `flush_batch_end` and `flush_hazards_end` start with
`flush:`.

Each span has a total time and a self time. The self time does not include
nested spans, so self times can be added; total times cannot. `p95_us` in the
report is the upper limit of a histogram bucket, so it can be up to twice the
real value.

A record is one line of JSON:

```json
{"v":1,"pid":7,"frame":2,"end_unix_us":1000000,"dur_us":16000,"spans":{"gpu:graphics":[4,6500,6500,4000,{"0":1,"1":2,"3":1}],"op:Draw":[2,3500,1500,3000,{"0":1,"2":1}],"vk:QueueSubmit":[1,9000,5500,9000,{"4":1}]},"counts":{"passes":2},"gpu_passes":[[2048,2048,1500],[720,1280,5000]]}
```

- `v` is the version of the format. `frame` counts the presents of the process.
- `end_unix_us` is the end of the frame in microseconds since 1970. `dur_us` is
  the time since the previous present. For frame 1 it is the time since the
  first span.
- A span has its count, total, self time and maximum in nanoseconds, and a
  histogram. Histogram bucket 0 is below 1 us. Bucket `i` is from 2^(i-1) us to
  below 2^i us. Bucket 23 has no upper limit. Empty buckets are absent.
- `gpu_passes` has the width, the height and the GPU time in nanoseconds of each
  render pass, in the order in which they ran. The time includes the clears of
  the pass if they are draws. A record has at most 256 passes.
- A span that is open at the end of a frame is in the next record. This is
  always so for `vk:QueuePresent`.

With `A5VK_TRACE_SLOW_MS`, the record of a slow frame has one more field:

```json
"tree":[[-1,"vk:QueueSubmit",1,10,1,9000,9000],[0,"op:Draw",2,9,2,6000,3000],[-1,"vk:QueuePresent",12,15,0,0,0],[2,"msm_wait:other",13,15,1,2000,2000],[-1,"vk:QueueSubmit",1,10,1,9000,9000],[4,"op:Draw",2,9,2,6000,3000],[-1,"vk:QueuePresent",12,15,0,0,0],[6,"msm_wait:other",13,15,1,2000,2000]]
```

Each entry is one node: the index of its parent (-1 for none), the name, the
start and the end in microseconds from the start of the frame, the count, and
the total and the maximum in nanoseconds. A parent is always before its nodes.

- Spans with the same name and the same parent are one node. Its start is the
  start of the first span, and its end is the end of the last one.
- Nodes of different threads have different roots.
- A count of 0 is a span that was open at the end of the frame. A negative
  start is a span that was open at the end of the frame before.
- A thread has at most 256 nodes in a frame.

### Send the records to a collector

`apps/a5vk-trace-export` adds the records up and sends them as OTLP metrics
over HTTP, by default to a collector on `127.0.0.1:4318`. Start it before the
application:

```sh
a5vk-trace-export socket /tmp/a5vk-trace.sock &
A5VK_TRACE=unix:/tmp/a5vk-trace.sock application
```

It sends a summary every 10 seconds. If the collector does not answer, that
summary is lost. `a5vk-trace-export file PATH` sends one summary of a record
file.

| Metric | Type | Attributes |
|---|---|---|
| `a5vk.frame.duration` | histogram, us | `process.pid` |
| `a5vk.span.duration` | histogram, us | `process.pid`, `span.name` |
| `a5vk.span.self_time` | sum, us | `process.pid`, `span.name` |
| `a5vk.counter` | sum | `process.pid`, `counter.name` |

Spans in the `gpu` group are times that the GPU works. All others are CPU times:
`msm_wait` is the time that the CPU waits.

If the records have span trees, the exporter also sends the slowest frame of
each summary as an OTLP trace. The root span `frame` has the process, the frame
number and the GPU time of each render pass as attributes. The other spans have
the count, the total and the maximum. A span with more than one call can have
gaps between the calls.

## Device-lost reporting

By default, `vkQueueSubmit` and `vkQueuePresentKHR` do not wait for the GPU,
but a present can wait for an earlier present of the same swapchain. A
queue thread prepares and submits the work, and for draw batches a second thread
waits for the `drm/msm` fence (`A5VK_ASYNC_SUBMIT` and `A5VK_OVERLAP_SUBMITS`,
above). A failure can therefore show at a later call. If the submit ioctl or a
fence wait fails, the first failure is logged once and the device enters a
sticky lost state:

```text
a5vk: device lost stage=graphics detail=fence 42 wait failed: Connection timed out
a5vk: devcoredump path=/sys/class/devcoredump/devcd0/data size=1234567 (copy within 5 min; echo 1 > data releases it)
```

After a GPU hang the kernel stops the work and completes its fence, so the wait
has no error. The driver therefore reads the kernel's fault count for its queue
after each wait. A higher count is also a lost device
(`fence 42 completed after 1 GPU fault(s)`). Faults of other programs are not
in this count. If the kernel refuses the query, the driver writes one line that
starts with `a5vk: cannot read the GPU fault count`, and cannot see such a hang.

After a lost device, `vkQueueSubmit`, `vkQueuePresentKHR`, `vkDeviceWaitIdle`,
`vkQueueWaitIdle`, `vkWaitForFences` and `vkGetFenceStatus` return
`VK_ERROR_DEVICE_LOST`; create a new device to recover.
The report includes the stage (such as `graphics`, `compute` or `barrier`) and
the kernel error. `A5VK_DEBUG=1` additionally traces shader entry points,
pipeline creation results, draws, and fence numbers.

A panic in the driver does not end the application. It is printed with its
source line, then `a5vk: caught a panic in <command>` follows, and the device of
the command is lost:

- A command with a result returns `VK_ERROR_DEVICE_LOST` if the specification
  permits that result for it, and `VK_ERROR_UNKNOWN` if not. A command without
  a result only logs.
- After that, the commands of the device that have a result, and all `vkCmd*`
  commands, do nothing and return the same errors. Destroy and free commands
  still work. `vkDeviceWaitIdle` and `vkQueueWaitIdle` still wait for the queued
  work, then return `VK_ERROR_DEVICE_LOST`.
- A panic in an instance command has no device to lose.

`A5VK_DEVCOREDUMP_ROOT` can point at a test directory for host-side tests; its
default is `/sys/class/devcoredump`.

## GPU devcoredump and Mesa decoders

On a GPU fault or hang the mainline `drm/msm` driver creates a core dump. The
kernel log usually starts with a line such as:

```text
*** gpu fault: ttbr0=... iova=... dir=READ type=TRANSLATION source=...
```

The dump is at `/sys/class/devcoredump/devcdN/data` (often shown through the
`/sys/devices/virtual/devcoredump/devcdN/data` symlink). It expires after
about five minutes and a new dump is blocked until the old one is released.

```sh
# On the XP8, as root, as soon as a fault/hang is reported:
dmesg | grep -i 'gpu fault\|devcoredump'
ls -l /sys/class/devcoredump/devcd*/data
mkdir -p /tmp/a5vk-crash
cp /sys/class/devcoredump/devcd0/data /tmp/a5vk-crash/crash.devcore
echo 1 > /sys/class/devcoredump/devcd0/data   # releases it for the next crash
sync
```

Copy the file off the phone before rebooting or running another GPU workload.
Decode with Mesa's Freedreno tools (built from the verified Mesa 26.3.1 source
with `-Dtools=freedreno`; `crashdec` needs liblua and libarchive):

```sh
crashdec -f /tmp/a5vk-crash/crash.devcore | less
```

`crashdec` prints `ESTIMATED CRASH LOCATION` (look for `CP_SQE_STAT`,
`CP_MEMPOOL`, and the last CP packets). A devcoredump often points a short
distance after the command that actually faulted because the GPU pipelines
commands; compare several dumps before concluding a command is guilty.
`cffdump` is Mesa's command-stream decoder for captured RD traces; use it for
`--frame`, `--draw`, `--once`, `--dump-shaders`, and register-query runs when a
reproducible trace is available. `rddecompiler` turns one command stream into C
for offline replay. The phone's microSD path and the private ICD environment do
not need to change to decode a dump on the host.

## a5vk command-stream dumps

Set `A5VK_DUMP_DIR` before launching a client to preserve every PM4 stream that
`a5vk` submits:

```sh
mkdir -p /tmp/a5vk-streams
A5VK_DUMP_DIR=/tmp/a5vk-streams A5VK_DEBUG=1 \
  VK_ICD_FILENAMES=/usr/local/lib/xp8-vulkan/a5vk_icd.aarch64.json \
  WGPU_BACKEND=vulkan /usr/local/bin/xp8-wgpugfx
```

The driver writes raw little-endian PM4 dwords as
`<stage>-<pid>-<sequence>.pm4` (`graphics`, `compute`, `barrier`). The
files are written before the `msm` submit, so the command stream survives a
hang. Without `A5VK_DUMP_DIR`, no stream is copied or allocated. These files
are useful with `rddecompiler`/the Mesa register tables and complement the
kernel devcoredump; they are not a replacement for `/sys/class/devcoredump`.

## OTel in the test harness

The ICD has no OTel dependency. The Vulkan test harnesses initialize
`xp8-otel` and emit one span and a result counter per run:

- `xp8-vkwsi`: span `xp8_vkwsi.run`, counter `xp8_vkwsi_runs_total`
- `xp8-wgpugfx`: span `xp8_wgpugfx.run`, counter `xp8_wgpugfx_runs_total`

When `otelcol-contrib` is running on the phone, these go to local OTLP and are
buffered/forwarded as described in the OTel worklog entry. On a host without a
collector the process exits normally; `xp8_otel::flush()` is best-effort.

## M5 conformance status and expected failures

Host-side implementation before the phone CTS pass:

- Core Vulkan 1.1 device/queue/instance surface, `VK_KHR_swapchain`,
  `VK_KHR_wayland_surface`, graphics/compute/transfer commands, DMA-BUF and
  `wl_shm` WSI, image layout barriers, and the `PC_CCU_FLUSH_COLOR_TS`/UCHE
  invalidation planner are present and covered by host tests.
- Indirect graphics/compute work (`vkCmdDrawIndirect`,
  `vkCmdDrawIndexedIndirect`, `vkCmdDispatchIndirect`) reads arguments from
  the bound buffer when the command buffer executes; `vkCmdCopyImage` copies
  between color formats with the same texel block size, and between depth
  images of the same format.
- Secondary command buffers support the basic record-and-execute path:
  `SECONDARY` allocation, inheritance of the parent render image, and dynamic
  viewport/scissor/blend-constant inheritance at `vkCmdExecuteCommands`.
- Dynamic viewport, scissor, and blend constants are tracked for primary and
  secondary draws; static blend constants come from the pipeline descriptor.
- `VK_KHR_get_physical_device_properties2` is an instance extension; Vulkan 1.1
  maintenance1/3 structures are filled where used (`maxPerSetDescriptors`,
  `maxMemoryAllocationSize`).
- MSAA color attachments support sample counts 1, 2, and 4. Multisampled
  images use the linear per-pixel sample layout, render-pass clears cover every
  sample, and `vkCmdResolveImage` plus render-pass resolve attachments average
  samples into a single-sample image. Verified on the XP8 with 4x clear+resolve
  (`xp8-vktransfer`) and wgpu MSAA draw+resolve (`xp8-wgpugfx --msaa`).
- `VK_KHR_create_renderpass2` is advertised. Both create commands give the same
  internal render pass. Depth and stencil resolve, fragment shading rate and
  multisampled render to single sampled are errors. Not yet run on the phone.
- `VK_KHR_timeline_semaphore` is advertised. The counters are in the driver:
  there is no kernel sync object. A submission that waits for a value that is
  not there yet goes to the queue thread, and the later submissions stay behind
  it. A signal comes after the GPU has completed the batch. A lost device ends
  all queue and host waits. `vkSignalSemaphoreKHR` cannot report the loss.
  Not yet run on the phone.
- `VK_KHR_push_descriptor`, `VK_KHR_draw_indirect_count` and
  `VK_KHR_maintenance2` are advertised (`vkCmdPushDescriptorSetKHR` stores
  inline descriptor sets on the command buffer; indirect-count reads the count
  buffer at execution time and clamps it to `maxDrawCount`). The
  point-clipping behaviour (`USER_CLIP_PLANES_ONLY`) is a conservative value
  that has not been checked on hardware. Sparse resources,
  geometry/tessellation shaders and wide lines are not advertised.
  Tests that require them are expected failures, not regressions. Multiview is
  supported, with up to 6 views.
- Depth and stencil: `D16_UNORM`, `D32_SFLOAT` and `D24_UNORM_S8_UINT` work as
  attachments, with stencil for `D24_UNORM_S8_UINT`, and they can be copied and
  sampled. The GPU stores depth tiled. By default the CPU does the depth and
  stencil copies (`A5VK_CPU_DEPTH_COPY`, above). Depth bounds and
  `D32_SFLOAT_S8_UINT` are not supported.
- RB_CCU hazard tracking keeps color-cache writes dirty across consecutive
  draws to the same render target, then emits `PC_CCU_FLUSH_COLOR_TS` and a
  cache clean before a draw that switches targets or samples the rendered
  image, before a CPU transfer reads or writes the image, before presentation,
  and at queue-submit completion. `PC_CCU_INVALIDATE_COLOR` is omitted while
  the same target has dirty CCU lines; UCHE invalidation remains in every
  graphics/compute stream because clients can write mapped memory directly.

The full must-pass list has run on the phone, over several driver builds; see
[#9](https://github.com/OpenHATOS/xp8-vulkan/issues/9). Each new phone run still
needs the operator's approval, and it must not interrupt a running soak or
restart the shell session. Runs use the script below. For a hang, keep the core
dump (see above) and attach the `crashdec` report to the issue.

### Conformance runs with expectation files

`graphics/a5vk/cts-suite.py` runs one fraction of the must-pass list on the
phone and compares the results with the files in `graphics/a5vk/cts`:

| File | Contents |
|---|---|
| `a5vk-fails.txt` | `CASE,STATUS` for each expected failure |
| `a5vk-flakes.txt` | patterns for cases with results that change |
| `a5vk-skips.txt` | patterns for cases that do not run, each with a reason |
| `suite.toml` | the `deqp-runner` suite |
| `smoke.txt` | 49 cases to test a new stage first |

The files use Mesa's format. Any difference fails the run: a new failure, an
unexpected pass, a new flake, or a case without a result.

Check the files on the host after each edit:

```sh
uv run --offline --no-project graphics/a5vk/cts-suite.py check \
  --caselist VK-GL-CTS/external/vulkancts/mustpass/main/vk-default.txt
uv run --offline --no-project graphics/a5vk/test-cts-suite.py
```

Build `deqp-runner` for the phone once:

```sh
graphics/a5vk/ci/sysroot.sh SYSROOT
graphics/a5vk/cts/build-runner.sh SYSROOT NEW_BUILD_DIR
```

After the operator approves the run and `deqp-vk` with its data is in
`/root/cts-stage` (microSD) or below `/tmp`:

```sh
uv run --offline --no-project graphics/a5vk/cts-suite.py run \
  --ssh-target XP8_SSH_HOST --cts-dir /root/cts-stage \
  --runtime graphics/a5vk/runtime --deqp-runner NEW_BUILD_DIR/deqp-runner \
  --cts-revision bd3cef040530c66b56a7ad0dbb4d853e44588d5b \
  --caselist VK-GL-CTS/external/vulkancts/mustpass/main/vk-default.txt \
  --fraction 1000 --fraction-start 1 --budget-seconds 3600 --out NEW_RESULTS_DIR
```

This takes a sample from the full list. `deqp-vk` builds the tree of all test
groups in its list at each start, which takes about a minute for a sample. For
the full list, add `--contiguous` and use blocks of about 20,000 cases
(`--fraction 161`). Such a block has few groups, and on the phone one block ran
in 86 seconds. A sample of 3,263 cases needed 22 minutes, with 19 seconds of
test time.

The program puts the driver, shim, worker and expectation files in a new
`/tmp/a5vk-cts-*` directory. It does not use the installed runtime. A guard on
the phone stops the run when the kernel logs a new GPU fault, when a device
core dump appears, or when the time is used up. A lost connection does not
stop the run.

`NEW_RESULTS_DIR` then has `manifest.json` (hashes, counts and result),
`differences.txt`, and `phone/` with `results.csv`, the logs, new kernel lines
and any core dump. After a hang, the last `#beginTestCaseResult` line in
`phone/*.qpa` names the case. Exit code 0 means that all results match, 1
that some differ, and 2 that the run is not complete. After an incomplete run
the directory stays on the phone with the diagnostics, and the next run does
not start until it is removed.
