# a5vk debugging, devcoredump, and M5 conformance workflow

This is the operator workflow for the private `a5vk-rs` Vulkan ICD. It is host-side
reference material for Milestone 4/5; the ICD never depends on the OTel client.

## Device-lost reporting

When `a5vk` submits work, it waits synchronously for the `drm/msm` fence. If the
submit ioctl or fence wait fails, the first failure is logged once and the
device enters a sticky lost state:

```text
a5vk: device lost stage=graphics detail=fence 42 wait failed: Connection timed out
a5vk: devcoredump path=/sys/class/devcoredump/devcd0/data size=1234567 (copy within 5 min; echo 1 > data releases it)
```

After that, `vkQueueSubmit`, `vkQueuePresentKHR`, `vkDeviceWaitIdle`, and
`vkQueueWaitIdle` return `VK_ERROR_DEVICE_LOST`; create a new device to recover.
The report includes the stage (`graphics`, `compute`, `barrier`) and
the kernel error. `A5VK_DEBUG=1` additionally traces shader entry points,
pipeline creation results, draws, and fence numbers.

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
  the bound buffer when the command buffer executes; `vkCmdCopyImage`
  performs same-format linear image-to-image copies.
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
- `VK_KHR_push_descriptor`, `VK_KHR_draw_indirect_count` and
  `VK_KHR_maintenance2` are advertised (`vkCmdPushDescriptorSetKHR` stores
  inline descriptor sets on the command buffer; indirect-count reads the count
  buffer at execution time and clamps it to `maxDrawCount`). The
  point-clipping behaviour (`USER_CLIP_PLANES_ONLY`) is a conservative value
  that has not been checked on hardware. Sparse resources,
  geometry/tessellation shaders, multiview and wide lines are not advertised.
  Tests that require them are expected failures, not regressions.
- Depth: `D32_SFLOAT` depth attachments with depth test/write/compare work in
  the sysmem path (`xp8-vktransfer` depth cases pass on the XP8). The GPU
  stores depth tiled, so buffer<->image copies of the depth aspect and depth
  sampling are unsupported (expected failures); only the uniform depth clear
  touches the depth plane from the CPU. Stencil, depth bounds, `D16`,
  `D24_UNORM_S8_UINT` and `D32_SFLOAT_S8_UINT` are not supported;
  `D24_UNORM_S8_UINT` is deliberately not advertised.
- RB_CCU hazard tracking keeps color-cache writes dirty across consecutive
  draws to the same render target, then emits `PC_CCU_FLUSH_COLOR_TS` and a
  cache clean before a draw that switches targets or samples the rendered
  image, before a CPU transfer reads or writes the image, before presentation,
  and at queue-submit completion. `PC_CCU_INVALIDATE_COLOR` is omitted while
  the same target has dirty CCU lines; UCHE invalidation remains in every
  graphics/compute stream because clients can write mapped memory directly.
- Cross-format or overlapping `vkCmdCopyImage` cases are not implemented yet; the authoring
  tools should treat those cases as expected failures until added.

The phone pass runs the targeted `dEQP-VK` subsets only after the installed
Iced soak ends and the operator approves a phone window:

```sh
dEQP-VK.api.*
dEQP-VK.compute.*
dEQP-VK.draw.*
dEQP-VK.renderpass.*
dEQP-VK.texture.*
dEQP-VK.synchronization.*
```

Record per-subsystem pass/fail counts and every crash in `docs/worklog.md`;
for a hang, capture `/sys/class/devcoredump` before releasing it and attach the
`crashdec` report to the issue. Do not run the conformance pass during an
active Iced soak or restart the shell session.

### Bounded baseline runner

`graphics/a5vk/cts-baseline.txt` contains 49 exact cases from the mustpass
lists at VK-GL-CTS commit `bd3cef040530c66b56a7ad0dbb4d853e44588d5b`.
It covers device information, device initialization, smoke, buffer and image
transfers, graphics, compute, texture, render-pass and synchronization. This
diagnostic subset is a starting point for the full targeted CTS workflow.

After the operator-approved staging of the AArch64 `deqp-vk` binary and its
archive data under `/root/cts-stage` (microSD) or a staging directory beneath
`/tmp`, run from the host:

```sh
uv run --offline --no-project graphics/a5vk/cts-run.py \
  --ssh-target XP8_SSH_HOST --remote-dir /root/cts-stage \
  --cts-revision bd3cef040530c66b56a7ad0dbb4d853e44588d5b \
  --cases graphics/a5vk/cts-baseline.txt --out /path/to/new-results \
  --timeout 45 --budget-seconds 300
```

The runner creates a unique `/tmp/a5vk-cts-*` directory on the phone for the
QPA logs, uses it as the working/cache directory, selects the private ICD and
compiler shim and disables the shader cache. It collects each case's QPA,
stdout, stderr, elapsed time and status independently, including timeout and
crash outcomes. The host manifest records the exact cases, CTS binary and
private runtime hashes, kernel version and boot ID. A repeated invocation with the
same output directory resumes only if those identifiers and case timeouts
still match. A time budget stops between cases; the maximum extra time is
one bounded case plus SSH collection.

The runner stops on an incomplete QPA record, timeout, crash, device loss,
observed device reset or SSH infrastructure failure. Capture GPU diagnostics and investigate before
using `--continue-after-crash` to continue the same unchanged build. A failed
transport is retried on resume if the boot ID is unchanged; a reboot or new driver/CTS build uses a fresh output
directory. Remote logs are retained for diagnostics and can be removed by
the operator after the evidence is copied. `summary.json` includes individual
case outcomes and counts. A zero exit requires every executed case to have
passed or reported `NotSupported`; the latter is reported separately and
must be evaluated against the advertised capabilities.

Host-only mock tests: `uv run --offline --no-project graphics/a5vk/test-cts-run.py`.
