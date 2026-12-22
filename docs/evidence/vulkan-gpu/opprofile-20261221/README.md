# a5vk per-op timing of OpenBuild on the XP8 (2026-12-21)

Build: working tree on `3c9bffe` plus the `A5VK_OP_PROFILE` spans, ICD
`50a2f0f3932bf99ea7a20ccb2b6982568557c31a0d45480ee09b5f41dbbb9967`, shim
`0f2a5fdf…`, staged isolated in `/tmp/cand-xp8` (`liba5vk-opprof.so`,
`opprof.json`). Client `openbuild-flat`, native 1080×1920, render distance 12,
`A5VK_STAGE_DESCRIPTOR_MAPS=1`. Server: host debug build on the generated
`playtest-xp8/data/worlds/world`.

Smoke before the run: `vulkaninfo --summary` exit 0 (Adreno 508, 1.1.0);
`vkcube` on Wayland 62 s until SIGTERM, no device loss. Kernel log delta over
smoke and all runs: 0 lines. Session PID 1584528 and restart count 11
unchanged. This is also the first phone run of the fix commits `81d5036`,
`13c8d4a` and `5dea8dc`.

## In-world, fully meshed (mean of the last 4 windows of 30 frames)

1516 chunks loaded, 726 meshed, 0 dirty, 0 tasks. Spans nest: `vk:QueueSubmit`
contains the `op:*` spans, which contain the `msm_*` and `clear:*` spans.

| Span | Per frame | ms per frame |
|---|---|---|
| wall | | 721 |
| `vk:QueueSubmit` | 3 | 591 |
| `op:ClearAttachmentRects` (all four fall back to `clear:cpu`) | 4 | 306 |
| `msm_wait:graphics` (inside `flush_batch_before_op`) | 7 | 207 |
| `op:Barrier` (`msm_wait:barrier` 19.6, `msm_submit:barrier` 5.1) | 40 | 38 |
| `op:Draw` (CPU stream build) | 62 | 22 |
| `op:CopyBuffer` (227 KiB per frame) | 25 | 15 |
| `record:Draw` | 62 | 0.9 |
| `vk:QueuePresent` + `vk:AcquireNextImage` | 1 + 1 | 0.2 |
| outside `vk:QueueSubmit` (client and untimed driver calls) | | 130 |

## Connect screen (run 1, after the server dropped the client)

5 draws per frame, 156 ms per frame: one CPU clear 90 ms, graphics fence wait
34 ms over 3 submits, 17 barriers 15 ms, 13 ms outside `vk:QueueSubmit`.
Run 1 used the heavy `playtest-xp8/world` copy by mistake; the server dropped
the client after 16 s ("not keeping up"). Run 2 repeated that and is not kept.

## GPU frequency

`/sys/class/devfreq/5000000.gpu`: governor `simple_ondemand`, range
19.2–700 MHz. Sampled every 10 s in-world: 19.2 MHz in 11 of 20 samples,
700 MHz in 8, 160 MHz in 1. The process used about 12 % of 8 cores; the busiest
threads were one compute-pool thread and the render thread.

## Files

- `inworld-run3.log`: profile windows and world telemetry lines.
- `connect-screen-run1.log`: profile windows from run 1.
- `inworld-gpu-freq-samples.txt`, `connect-screen-gpu-freq-samples.txt`.
