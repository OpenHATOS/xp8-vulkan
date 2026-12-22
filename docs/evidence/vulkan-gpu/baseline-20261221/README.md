# a5vk baseline for the 30 fps work (2026-12-21)

Build: commit `123222e` (the `A5VK_OP_PROFILE` spans for recording and memory
entry points, the pass list and draw counters). ICD
`cd2021abfae7046486672eaabd63f6f656b882574aaa23b1f10a70533ab94e6e`, staged
isolated as `/tmp/cand-xp8/liba5vk-base.so` with `base.json`. Client
`openbuild-flat`, server the host debug build on the generated
`playtest-xp8/data/worlds/world`. All runs ended fully meshed (1516 chunks
loaded, 726 meshed, 0 dirty, 0 tasks) without a disconnect. Kernel log delta
0 lines for every run; session PID 1584528 and restart count 11 unchanged.

Numbers are the mean of the last four 30-frame windows, per frame. Spans nest.

| | Run A | Run B | Run C |
|---|---|---|---|
| GPU governor | `simple_ondemand` | `simple_ondemand` | `performance` (700 MHz in 28 of 28 samples) |
| wall, ms | 650 | 499 | 490 |
| `vk:QueueSubmit`, ms | 519 | 367 | 357 |
| `clear:cpu`, count and ms | 4, 303 | 2, 172 | 2, 173 |
| `msm_wait:graphics`, submits and ms | 7, 124 | 8, 122 | 7, 112 |
| `op:Barrier`, count and ms | 46, 42 | 39, 35 | 37, 32 |
| `op:Draw` (CPU stream build), ms | 21 | 25 | 23 |
| `op:CopyBuffer`, count and ms | 31, 25 | 24, 12 | 24, 13 |
| `vk:UpdateDescriptorSets`, count and ms | 2087, 12.5 | 2240, 12.1 | 2240, 12.2 |
| other timed driver entry points, ms | 5 | 5 | 4 |
| client share (wall − submit − other driver), ms | 113 | 114 | 117 |
| draws (indexed + direct), passes | 60 + 2, 7 | 60 + 2, 7 | 59 + 2, 6 |

## What the runs show

**Clears.** Runs B and C kept the two colour clears on the old GPU path; run A
lost it from the third window on and cleared all four attachments on the CPU.
That fits the old limit of 16 cached clear colours while the sky colour
changes, but the cause was not checked directly. The two depth clears that
always used the CPU cost about 172 ms. Both are most likely 1080×1920 (see
the pass list below).

**Run B is not a preset run.** It was meant to be 720×1280 at render distance
6. The resolution did not take effect: the compositor resizes the window to
the full panel whatever `OPENBUILD_WIDTH`/`HEIGHT` ask for (a later run with a
pixel counter showed every steady-state pass at 1080×1920). The distance
setting was not applied either, because `OPENBUILD_OPTIONS_FILE` is not in
the client binary on the phone. It may not matter: the server's default view
radius is six chunks, so every run here already received a radius-six world
whatever the client asked for. Run B is therefore a second native run and the
comparison for run C. A preset baseline needs the client's render-target
scaling (OpenBuild issue #330).

**Passes.** The `opprofile note pass` lines print each distinct pass once,
so they show what occurred, not what runs every frame (formats as `VkFormat`
numbers: 43 `R8G8B8A8_SRGB`, 50 `B8G8R8A8_SRGB`, 126 `D32_SFLOAT`). Two
depth-only passes of shadow-map size (1024×1024 and 2048×2048) appear in the
list, but they are not part of the steady frame: the later runs with a pixel
counter report exactly 6 or 7 passes × 1080×1920 pixels per frame. The steady
frame is the main colour + depth pass (both cleared), further colour + depth
passes that load colour (one clears depth), a colour-only pass on format 43,
and the swapchain passes on format 50 (one cleared).

**Client share.** About 115 ms per frame is spent outside the driver's timed
entry points at native resolution and distance 12. The driver's recording
calls are small: descriptor updates 12 ms (about 2200 calls per frame), bind
descriptor sets 2.5 ms, draw recording 1 ms.

## Gates from the design

- **Client share above 33 ms: yes (about 115 ms at native settings).** The
  client work is on the critical path. This was measured at native settings
  only, because the preset could not be applied.
- **GPU clock: below the 10 % mark.** Holding the GPU at 700 MHz changed
  `msm_wait:graphics` from 122 ms (run B) to 112 ms (run C), about 8 %, and
  wall time by about 2 %. The comparison is not clean: run C had 6 passes and
  7 graphics submits per frame, run B 7 and 8, so part of the difference may
  be the missing pass. The conclusion holds either way. Step 2 of the design (launcher sets the governor) is
  not needed now. It should be tested again once the CPU-side costs are gone,
  because the load pattern the governor sees will be different.

The governor was set to `performance` for run C only and restored to
`simple_ondemand` afterwards (read back and confirmed).

## Files

- `runA-native.log`, `runB-second-native.log`, `runC-governor-performance.log`:
  the `opprofile` and `world:` lines of each run.
- `run*-gpu-freq.txt`: epoch seconds, `cur_freq`, governor, every 10 s.
