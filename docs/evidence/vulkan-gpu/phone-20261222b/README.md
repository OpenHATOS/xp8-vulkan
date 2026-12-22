# Second phone run of 2026-12-22

Runtime: the CI build of `main` at `c4a49d6` (0.2.0 with #44, #45, #47, #48
and #49), staged below `/tmp`. The hashes are in the `.json` files. The
installed release 0.1.0 was not used or changed. The Iced shell ran during all
tests. There was no GPU fault, and the shell process did not restart.

## Conformance

| Run | Pass | Fail | Skip | Files |
|---|---|---|---|---|
| Smoke list | 38 | 2 | 9 | `smoke.*` |
| The groups of issue #25 | 466 | 180 | 39 | `issue25.*` |
| Render passes with several subpasses | 21 | 9 | 15 | `subpasses.*` |

- Smoke list: the same result for each case as in the first run of the day.
  The two failures are issue #30.
- Input attachments (#42): 300 cases that failed in the first run pass, also
  those where a subpass reads the image that it draws to. The other 180 use
  multisampled integer images, which the driver does not support.
- Subpasses (#46): the 9 failures are `late_fragment_tests` with
  `d24_unorm_s8_uint` ("Stencil compare failed"). The render pass did not clear
  stencil, because the attachment view has the depth aspect only (#50).
- The manifests of `issue25` and `subpasses` say `differs`: the expectation
  files had the results from before this run.
- The driver read the kernel fault count after each wait (#49) and reported no
  lost device. A real GPU fault did not occur, so its detection is not tested.

## Bevy `lit` stage

The same program and settings as in the [first run](../phone-20261222/README.md)
(`XP8_BEVYTEST_CONSTRAIN=1`, `XP8_BEVYTEST_MSAA_OFF=1`, 1080×1920, 254 draws),
150 s for each run, without the first 30 frames. The images were not checked.

| Mean per frame, ms | `A5VK_REUSE_UBO_MAPPINGS` off | on |
|---|---|---|
| frame, median | 1191.6 | 1143.6 |
| `msm_wait:graphics` | 1088.0 | 1049.5 |
| `op:Draw`, with nested spans | 72.1 | 35.4 |
| `draw:uniforms` | 50.2 | 8.4 |
| `draw:emit` | 10.6 | 13.1 |
| frames in the mean | 122 | 134 |

- The switch saves about 42 ms of CPU time in `draw:uniforms`. The frame is
  about 4 % faster. One run each, so small differences are not reliable.
- The wait for the GPU is about 91 % of the frame. The CPU cost of draws is not
  the limit in this scene.
- In the first run `op:Draw` took 461 ms with the switch off, now 72 ms. No
  change between the two builds explains this. The cause is not known.

## Not tested

The 1344 input attachment cases of other formats in `a5vk-fails.txt`, which
failed before the driver had input attachments. The full must-pass list, the compiler worker, recovery from a GPU fault, and
the Iced shell with this build.
