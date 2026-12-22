# GPU attachment clears on the XP8 (2026-12-21)

Build: commit `187bccf`. ICD
`1ba05848ba8bfa0514e82d05c716ea7f2a5b7dabaf560446083a58c313eb4b14`, staged
isolated as `/tmp/cand-xp8/liba5vk-gpuclear.so` with `gpuclear.json`. "Before"
is the baseline ICD `cd2021ab…` (`base.json`), see `../baseline-20261221/`.

## Result

OpenBuild in-world, fully meshed (1516 loaded, 726 meshed, 0 dirty, 0 tasks),
native 1080×1920, distance 12, mean of the last four 30-frame windows:

| Per frame | Before, run A | Before, run B | After, run D | After, run E |
|---|---|---|---|---|
| wall, ms | 650 | 499 | 371 | 366 |
| frames per second | 1.5 | 2.0 | 2.7 | 2.7 |
| `op:ClearAttachmentRects`, ms | 304 | 172 | 0.6 | 0.5 |
| `clear:cpu`, count | 4 | 2 | 0 | 0 |
| `vk:QueueSubmit`, ms | 519 | 367 | 231 | 232 |
| `msm_wait:graphics`, ms | 124 | 122 | 144 | 141 |
| `op:Draw` (CPU stream build), ms | 21 | 25 | 42 | 44 |
| `op:Barrier`, ms | 42 | 35 | 32 | 33 |
| `op:CopyBuffer`, ms | 25 | 12 | 11 | 11 |
| client share, ms | 113 | 114 | 122 | 117 |

All four clears per frame now run as GPU draws. The clear work moved to the
GPU, so the graphics fence wait rose by about 20 ms. `op:Draw` also rose by
about 20 ms; the cause was not investigated (the draws are the same 62).

Run E was started with `OPENBUILD_WIDTH=720 OPENBUILD_HEIGHT=1280` and a
distance-6 options file in a private `XDG_CONFIG_HOME`. The resolution did not
take effect: the pixel counter shows every pass at 1080×1920. The chunk counts
are the same as in every other run, which fits the server's default view
radius of six, so the distance setting cannot be judged from them. Run E is a
second native run. The preset resolution still cannot be measured with the
client on the phone (OpenBuild issue #330).

What is left in the 370 ms frame: graphics fence wait about 142 ms, client
about 120 ms, CPU stream build about 43 ms, barriers about 33 ms (of which
fence wait 18 ms), descriptor updates 13 ms, buffer copies 11 ms.

## Qualification

- **Host tests:** 186 of 186 pass. `clear_shaders_compile_for_each_kind` returns
  early on the host because there is no host build of the compiler shim; the
  three shaders were first compiled on the phone.
- **CTS, before against after** (VK-GL-CTS `bd3cef04…`, staged at
  `/root/cts-stage`): identical case by case with each ICD. In the format groups: 1808 results,
  of which 459 pass, 1344 fail and 5 are device loss, the same with both.
  - `renderpasses.renderpass1.suballocation.formats.<format>.*` for 20 colour
    and depth/stencil formats: same result for every case
    (`cts/formats-summary.txt`, per-case lists in `cts/per-case-results.tar.gz`).
    `clear.clear` and `clear.clear_draw` pass for 8-bit, 16-bit float, 32-bit
    float, `r8g8b8a8_uint`, `r32g32b32a32_sint`, `d16`, `d32` and `d24s8`.
  - The 49-case baseline list, `renderpass1.suballocation.simple.*` and
    `draw.renderpass.simple_draw.*`: same result for every case
    (`cts/groups-summary.txt`).
  - The planned `api.image_clearing.core.*attachment*` groups report
    NotSupported for all cases with both ICDs (they need
    `VK_KHR_create_renderpass2` and other extensions a5vk does not have), so
    they were replaced by the groups above.
- **Faults that exist before and after, not caused by this change:** many
  `formats.*` cases fail with both ICDs (for example 84 of 117 for
  `r8g8b8a8_unorm`); five formats (`r8g8_uint`, `r8g8b8a8_sint`,
  `r16g16b16a16_uint`, `r16g16_sint`, `a2b10g10r10_uint_pack32`) and the
  `attachment.1.*` group stop at the first case with a device loss reported
  by the ICD as `ERROR_FEATURE_NOT_PRESENT`. No kernel log lines.
- **Bench tools with the new ICD:** `xp8-vktransfer` exit 0, every check OK
  (`vktransfer.log`); `vulkaninfo --summary` reports Adreno 508 (a5vk-rs);
  `vkcube` on Wayland ran 62 s to the timeout.
- **Kernel log delta 0 lines** for the CTS runs, the bench tools and the
  OpenBuild runs. Session PID 1584528 and restart count 11 unchanged.

## Screen captures (host webcam; the phone lies sideways in the frame)

- `cam-base-inworld.jpg` and `cam-gpuclear-inworld.jpg`: old and new ICD from
  the same spawn point, about four minutes of world time apart. The HUD and
  the near terrain match. They differ in the sky (pink gradient against
  uniform blue) and in two small regions where one shows sky and the other
  distant terrain. Time of day and chunk loading can explain this, and so
  could a fault in sky or depth clearing; this pair cannot tell them apart.
- `cam-pair-cpu-clear.jpg` and `cam-pair-gpu-clear.jpg`: the new ICD with
  `A5VK_CPU_CLEAR=1` and without it, taken three and a half minutes apart
  after the review asked for a closer pair. It was night in the world: both
  show a black sky with stars, the same dim terrain and the same HUD. The CPU
  run was still meshing (274 of 726) and shows the moon. No clear fault is
  visible, but a night scene is weak evidence for sky colour.
- `cam-menu-base.jpg` and `cam-menu-gpu.jpg`: the menu after a failed connect
  looks the same with the old and the new ICD.
- `cam-menu-cpu-late.jpg`: the new ICD with `A5VK_CPU_CLEAR=1`. The menu
  dialog is drawn at about half the size, still so after 58 s. Not explained.
  The old ICD already cleared colour on the GPU in this screen, so the new
  ICD matches the previous behaviour; only the forced CPU path differs. It
  makes `A5VK_CPU_CLEAR=1` a doubtful visual reference.
- The menu background shows vertical colour bands with every ICD (OpenBuild
  issue #332).

## Not covered

- Integer formats `r8g8_uint`, `r8g8b8a8_sint`, `r16g16b16a16_uint`,
  `r16g16_sint` and `a2b10g10r10_uint_pack32` now clear on the GPU but have no
  passing hardware test: their CTS group stops at the device loss above with
  both ICDs. Passing integer clears exist only for `r8g8b8a8_uint`, `r32_uint`
  and `r32g32b32a32_sint`.
- A view with a base mip level or layer other than 0 is handled in the code
  but has no hardware test aimed at it.

- Multisampled and multi-layer clears keep the CPU path.
- A view whose format differs from its image keeps the CPU path.
- No pixel-exact screenshot comparison: the comparison is by webcam. The
  client's `OPENBUILD_SCREENSHOT` switch was not tried.
