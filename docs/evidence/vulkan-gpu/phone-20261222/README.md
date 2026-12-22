# First phone run since release 0.1.0 (2026-12-22)

Runtime: the CI build of `main` at `9029fe9`, staged below `/tmp`. The hashes
are in the `.json` files. The installed release 0.1.0 was not used or changed.
The Iced shell ran during all tests. The kernel log got no new line, there was
no GPU fault, and the shell process did not restart.

## Conformance

| Run | Pass | Fail | Skip | Files |
|---|---|---|---|---|
| Smoke list, default switches | 38 | 2 | 9 | `smoke-default.*` |
| Smoke list, `A5VK_PENDING_BARRIERS=1` | 38 | 2 | 9 | `smoke-pending-barriers.*` |
| The groups of issue #25, skips removed | 166 | 480 | 39 | `issue25.*` |

- The two smoke runs have the same result for each case. The two failures are
  `info.device_features` (`robustBufferAccess`) and `info.device_properties`
  (sample counts and granularity). Release 0.1.0 has the same values. Issue #30.
- `info.device_properties` no longer reports the descriptor limits.
- No case of issue #25 loses the device. `attachment.1.*` has no failure. All
  480 failures are `formats.*.input.*` cases: input attachments, issue #42.
- The manifests say `differs` because the expectation files did not have these
  failures at that time.

## Bevy stage test (Bevy 0.20, wgpu 30, 1080×1920)

Each stage ran in its own process with `XP8_BEVYTEST_MSAA_OFF=1` (no depth
MSAA, issue #30) and `A5VK_TRACE`. A script stopped it before its screenshot,
so that a readback of the swapchain image (issue #20) did not occur. **The
images were therefore not checked.**

At the driver's own limits wgpu reports 8 storage and 16 uniform buffers for
each stage. Bevy stopped after one frame: its GPU light clustering needs
storage buffer writes in fragment shaders (`fragmentStoresAndAtomics`), which
the driver does not have. The submit with invalid bind groups did not hang the
GPU.

With `XP8_BEVYTEST_CONSTRAIN=1` (storage buffers 0, clustering on the CPU),
after the first 30 frames:

| Mean per frame, ms | unlit | terrain | lit |
|---|---|---|---|
| frame, median | 60.4 | 328.6 | 1696.7 |
| `msm_wait:graphics` | 25.9 | 291.7 | 1146.3 |
| `op:Draw`, self | 1.1 | 1.6 | 460.7 |
| `op:CopyBuffer`, self | 6.2 | 6.1 | 45.8 |
| `op:Barrier`, with waits | 11.0 | 11.5 | 15.1 |
| draws | 2 | 2 | 254 |
| frames in the mean | 193 | 190 | 60 |

- `lit` ended at its time limit of 120 s.
- One graphics wait in `lit` took 1057 ms, without a GPU reset.
- In `lit`, a draw takes 1.8 ms of CPU time in `op:Draw`. `A5VK_REUSE_UBO_MAPPINGS`
  was off, which is the default; the Iced shell sets it. Without it, each read
  of uniform data maps the whole memory allocation. Whether that is the cause
  was not tested. The other two draw cache switches are on by default.
- The `bevy-*.jsonl.gz` files have the trace records.

## Not tested

The full must-pass list, the compiler worker, `A5VK_PENDING_BARRIERS=1` with a
real application, OpenBuild, and the Iced shell with this build.
