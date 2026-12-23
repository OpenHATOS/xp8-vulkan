# GPU time of each render pass (2026-12-23)

Driver: the source of the pull request on top of `main` at `41a3d2d`, with the
compiler of the CI build of #83, staged below `/tmp`. The installed release was
not used or changed. The Iced shell ran during all tests. There was no new GPU
fault, and the shell process did not restart.

## Counter

The kernel's `MSM_PARAM_TIMESTAMP` value, read for 1 s without a pause of more
than 2 ms: 19,200,000 Hz in three of four runs and 19,186,490 Hz in the first. With
pauses of 1 s the counter started again from a low value: it loses its value
when the GPU powers down. The driver therefore compares only values of one
submit.

## Conformance

86 cases with `A5VK_TRACE` set (smoke tests, simple draws, compute without
barriers, image copies, two occlusion queries): 47 pass, 39 skip, 0 fail.

## Bevy

The program and settings of the
[run of 2026-12-22](../phone-20261222/README.md). Mean per frame in ms, without
the first 30 frames. The images were not checked.

| | unlit | terrain | lit |
|---|---|---|---|
| frame, median | 58.2 | 238.1 | 1260.0 |
| `msm_wait:graphics` | 25.61 | 203.95 | 729.39 |
| `gpu:graphics` | 24.22 | 202.37 | 706.62 |
| `msm_wait:barrier` | 4.79 | 4.80 | 9.11 |
| `gpu:barrier` | 0.02 | 0.02 | 0.09 |
| frames in the mean | 192 | 190 | 73 |

GPU time of each pass, median in ms:

| Pass | unlit | terrain | lit |
|---|---|---|---|
| 4 passes of 2048×2048 | - | - | 58.3, 11.9, 5.6, 4.5 |
| 1080×1920, first | 19.2 | 195.4 | 616.0 |
| 1080×1920, second | 3.7 | 3.3 | 3.4 |

- In no frame was the GPU time of a kind of submit more than its submit and
  wait time.
- A barrier submit takes almost no GPU time, but the CPU waits about 5 ms
  for these submits in each frame of `unlit` and `terrain`.

## Span trees of slow frames

A second build adds `A5VK_TRACE_SLOW_MS`. With a limit of 65 ms, 100 of 221
frames of `unlit` and all 146 frames of `lit` had a tree, and no frame below the
limit had one. The total time of each span name in the trees was the same as in
the span list of its record. The largest record had less than 8 KB. There was no
GPU fault.
