# Phone record of 2027-01-01: the changes merged after the full conformance run

Runtime: the CI build `0.4.0-dev.b1772b8` of `main`, staged below `/tmp`. The
hashes are in `run.json`. The installed release 0.1.0 was not used or changed.
The Iced shell ran during all tests, and its process did not restart. There was
no new GPU fault and no GPU hang.

## Conformance

These groups test the code of #134 (render pass 2), #137 (timeline semaphores),
#139 (render area and clears) and #141 (present order).

| List | Cases | Pass | Skip | Expected failure | Failure |
|---|---|---|---|---|---|
| Smoke list | 49 | 39 | 9 | 1 | 0 |
| `synchronization`: `basic`, `smoke`, `timeline_semaphore`, `signal_order`, `implicit`, `op.single_queue` | 18,397 | 1,867 | 16,530 | 0 | 0 |
| `renderpasses.renderpass2`, `multiview.renderpass2` | 32,962 | 6,559 | 26,401 | 0 | 2 |
| `renderpasses.renderpass1`, other `multiview`, `device_group` | 20,375 | 10,933 | 9,442 | 0 | 0 |
| `draw.renderpass` | 12,466 | 586 | 11,874 | 6 | 0 |

The two failures are errors in the tests. The fragment shader of each writes to
a storage buffer or a storage image, and the test does not check
`fragmentStoresAndAtomics`, which the driver reports as false:

- `renderpass2.suballocation.low_resolution_z.fuzz.14`
- `renderpass2.suballocation.attachment_sparse_filling.input_attachment_1`

`a5vk-skips.txt` now has both. The same tests of `renderpass1` were already
there.

`mixed_sample_count_subpasses`, which ended with a SIGSEGV before #134, passes.

## Bevy

The `unlit` and `lit` scenes of the earlier records, with `A5VK_TRACE` and
`A5VK_OP_PROFILE=1`, three runs of each build in alternating order. `a6e9c97`
is the build before #134 to #141. Medians of a run, in ms, for a frame:

| Scene | Build | Frame | GPU |
|---|---|---|---|
| `unlit` | `a6e9c97` | 26.1, 25.7, 27.8 | 16.6, 16.8, 16.8 |
| `unlit` | `b1772b8` | 27.9, 25.7, 27.5 | 17.0, 16.7, 16.7 |
| `lit` | `a6e9c97` | 707, 674, 668 | 697, 659, 653 |
| `lit` | `b1772b8` | 690, 663, 654 | 674, 645, 642 |

The builds do not differ by more than the runs of one build do. The guard stopped
each `lit` run at its time limit of 100 s, as planned. The images were not checked.

## OpenBuild

One client build, a fixed world and a player that stands still, at 1080×1920.
Each run has 240 s, and the numbers are from the last 60 s. The phone cooled to
48 °C or less before each run. `b1772b8` runs had `A5VK_TRACE` on. Release 0.1.0
does not have that trace, so its GPU time is not known.

| Runtime | Median frame, ms | p95, ms | Frames per second | GPU, ms |
|---|---|---|---|---|
| 0.1.0 | 284.3, 285.5 | 315.9, 316.8 | 3.5, 3.5 | not recorded |
| `b1772b8` | 157.7, 157.1 | 196.1, 194.3 | 6.2, 6.3 | 85.7, 87.4 |

By eye, one screenshot of each runtime shows the same image.

The first runs on `b1772b8` did not connect. The client starts its 5 s connection
limit before it loads its stored block registry, and that load took most of the
limit. This is a fault of the client, not of the driver. The `b1772b8` runs above
started with an empty store. The runs on 0.1.0 used the stored registry for the
first run and an empty store for the second.

The CPU limits this result. With the GPU work cut to 27 ms by a test shader, the
frame stayed at 164 ms. A sampling profile showed that
`prepare_mesh_bind_groups` of Bevy makes all mesh bind groups again in each
frame, and that this takes most of the CPU time. The phone has no CPU frequency
control: four cores run at about 1685 MHz and four at about 605 MHz.
