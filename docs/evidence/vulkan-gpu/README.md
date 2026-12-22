# Vulkan GPU / OpenBuild bring-up evidence (2026-12-21)

> **Note on images.** Screenshots and bench photos named in this evidence are not published in this repository. Links to `.png` and `.jpg` files do not resolve. Addresses are replaced with `PHONE_USB_IP` and `HOST_USB_IP`.

Goal: validate a Vulkan driver for the Sonim XP8 (Adreno 508, a5vk) sufficient
to run OpenBuild on the phone from microSD (SD boot), hard-fail only if it does
not run; stretch criteria >=20 fps at 1280x720 and world-load <=30 s.
The initial 15 attempts stopped at the cap. The operator authorized five
more attempts; the fourth passed.

## Qualification after resuming

**Attempt 19 passed the run and stability criteria.** OpenBuild ran
in-world for 361.0 s on the microSD-booted XP8, `vkcube` ran for 65 s
without device loss, and the validation window added zero `dmesg` lines.
The Wayland session PID and restart count did not change.

| Attempt | Outcome |
|---|---|
| 16 | labwc restarted as OpenBuild started; no new GPU fault. |
| 17 | `vkCmdFillBuffer` of 5,877,320 bytes submitted a 1,538,207-dword IB. Its length and IOVA `0x035ec000` matched the pending IB in the kernel dump. [Trace and fault](attempt17-fill-correlation.txt) |
| 18 | OpenBuild ran in-world for 357 s without a new GPU fault. Not used for qualification: labwc restarted during smoke setup, and the initial checksum capture raced the staged ICD swap. |
| 19 | Clean build of `e777494cd5` passed. `A5VK_STAGE_DESCRIPTOR_MAPS=1` enabled per-stage descriptor maps without the earlier uncommitted driver experiments. |

The faulting submission was a large fill, not the fullscreen draw inferred
from the earlier register snapshot. The fix performs fills in queue order
through a mapped GEM buffer, as for existing CPU transfers. The hardware
regression checked a 6 MiB patterned fill, untouched guard words, a
nonzero offset with `VK_WHOLE_SIZE`, and submission order around a host event.

The [attempt 19 archive](attempt19/) contains the
[run log](attempt19/openbuild-19.log), [end-of-run screenshot](attempt19/openbuild-19-end.png),
[Vulkan enumeration](attempt19/vulkaninfo.txt), [smoke log](attempt19/vkcube.log),
[kernel log delta](attempt19/dmesg-delta), and [acceptance check](attempt19/acceptance.txt).
The deny patterns apply to the delta between snapshots, not to faults from
earlier attempts still in the ring buffer. The Vulkan loader enumerated
`Adreno 508 (a5vk-rs)`, Vulkan 1.1.0, driver 0.0.1.

In attempt 19, terrain remained black and some glyphs were incorrect. The
log first reported 1,516 loaded chunks 17.1 s after Playing; that does not
measure full meshing. The last minute averaged 1.31 client updates/s.

## Rendering qualification after the second resume

**Attempt 32 passed** with a clean build of a5vk `13b388eb33` and the XP8
OpenBuild port plus `823be2355c`. The client ran 305 s in-world on the panel
with colored terrain and readable HUD text. Wayland `vkcube` ran 65 s
without device loss, and `vulkaninfo` enumerated the Adreno 508. No kernel
log lines were added, and the Wayland session PID and restart count stayed
the same. Used 13 of the 15 additional attempts (20–32).

The black terrain came from an incorrect RGB9E5 texture descriptor for
Bevy's default tonemapping LUT. The stock tonemapper works with the fix.
Both targeted 3D texture filtering cases passed (linear and nearest).
The HUD fix rasterizes the embedded font. See the
[diagnosis and comparisons](attempt32/rendering-diagnosis.md),
[acceptance checks](attempt32/acceptance.txt), and
[final panel capture](attempt32/panel.png).

The client reported 1,516 loaded chunks after 16.8 s; the first sample
with no mesh work queued or running came after 112.3 s. The final minute
averaged 1.37 successful Wayland submissions/s on the native 1080×1920
panel, not scanout FPS. The 20 FPS at 1280×720 target was not verified.
The client used flat colors because the texture pack was not present.
Only the isolated client and ICD were staged; the installed Iced runtime
and compositor were not replaced.

## State at the initial cap

- Device: XP8 on SD boot (`xp8-session.service` active, labwc + Iced shell
  running, installed Vulkan runtime still `3f545665...`, untouched). eMMC, NV
  partitions, fastboot/EDL were not touched. `vulkan-tools` 1.4.372-r0 was
  installed from the official Alpine edge/main repo earlier in the session
  (`docs/verified-artifacts.md`).
- Staged isolated runtime in phone `/tmp/cand-xp8`:
  - ICD from full package build `1a8e4cc4...` (staged at 10:50 EST), then
    rebuilt 11:04 EST from the working tree incl. the patch below as
    `1c4a0f65f0f0c94663c709d0e1e56c92a0357b461b40e44363636bc3bf30d0e4`
    (tests: `cargo test --lib` 174/174, `graphics/a5vk/build.sh --icd-only`
    OK). Attempt 15 used a temporary diagnostic build with
    `A5VK_NO_CACHE_EVENTS=1` (`7f68b6b9...`); that switch was reverted.
  - Shim `0f2a5fdf...`, worker `c4c50278...`, `icd.json` unchanged.
- OpenBuild worktree `OPENBUILD_CHECKOUT`
  (branch from `f24f628`): client patched for the XP8 feature subset
  (wayland/winit, no ALSA/audio, no X11) and cross-built for aarch64 musl.
  Patch preserved as `openbuild-xp8-client.patch`; uncommitted in that
  worktree.
- Working-tree driver patch tested across attempts 3–14 (uncommitted, saved as
  `a5vk-openbuild-candidate.patch`): `A5VK_STAGE_DESCRIPTOR_MAPS` default on,
  `dsb sy` before MSM_GEM_SUBMIT, `CP_WAIT_REG_MEM` polls removed after the
  completion cache events (three events + `CP_WAIT_FOR_IDLE`), debug
  completion dump. The `dsb sy` and poll-removal hunks are unproven
  hardening/diagnostics, not hang fixes: attempt 15 reproduced the hang with
  no cache events, completion events or `CP_WAIT_FOR_IDLE` at all. The patch
  comments were later neutralized (comment-only change); rebuilding from the
  refreshed patch gives ICD
  `5e44b0e2ff48fa023d35b1c6267652c5ae026905c2cc23ba2efcb9943aec59a9`
  (174 host tests, `build.sh --icd-only`), code-identical to the
  hardware-tested `1c4a0f65...` apart from comment/line-number metadata.
- Phone dmesg GPU fault counter at end: **91** (baseline at goal start 81).
  No new `WARNING`/`BUG`/`Oops` observed in the captured logs.
- Live session: after each GPU reset recover, labwc aborts (SIGABRT,
  renderer-loss assertion in `wlr_renderer_destroy`) 20–150 s later; the
  helper waits 170 s after the last fault and restarts are clean. Attempt 14
  (`openbuild-run14.log`) shows the client killed by that labwc loss
  (`Couldn't get swap chain texture: Lost`).

## Initial results against success criteria

| Criterion | Result |
|---|---|
| SD boot + SSH | PASS (session active, SSH to PHONE_USB_IP) |
| `vulkaninfo --summary` exits 0, Adreno 508 enumerated | PASS: `Adreno 508 (a5vk-rs)`, apiVersion 1.1.0, vendorID 0x5143, deviceID 0x0508 (`vulkaninfo-summary.txt`) |
| Vulkan smoke (`vkcube`) >=60 s, no `VK_ERROR_DEVICE_LOST` | PARTIAL: `vkcube` ran 15 s on Wayland WSI on `Adreno 508 (a5vk-rs)` until SIGTERM (exit 143), no device-lost (`vkcube-15s.log`). 60 s run not performed |
| OpenBuild runs on the panel >=5 min | FAIL: menu renders (`openbuild-shot1.png`); enters Playing, loads 1516 chunks, renders world for ~30–40 s (`openbuild-play3a/b/c.png`; terrain appears black/missing assets, sky + HUD correct), then repeated GPU hangcheck recovery |
| dmesg after run has zero GPU-fault/WARNING/BUG lines | FAIL: `gpu fault ring 2 ... status 800001C1 ... ib1 0x4be2000/0000`, `hangcheck recover!` (`dmesg-faults.txt`); no WARNING/BUG/Oops lines in the captured logs |
| Evidence under `docs/evidence/vulkan-gpu/` and committed | Committed with this partial-goal report |
| Stretch: >=20 fps at 1280x720; world-load <=30 s | Not met: ~4 fps (frames 250–450 ms, `max frame 250.0 ms`), 1516 chunks loaded ~14 s after entering Playing, ~165–180 meshes by hang |

## Initial failure signature (attempts 1–15)

- Hang is detected on ring 2 / render thread, `RBBM_STATUS = 0x800001C1`
  (CP busy), ring `rptr == wptr`, `ib1 0x4be2000/0000` (IB fetched),
  `CP_SCRATCH_REG2` not advanced for the pending submit.
- The devcore register snapshot for attempt 15
  (`devcore-attempt15-keyregs.txt`, from `/sys/class/devcoredump/devcd20`)
  shows the last programmed draw is the 3-vertex fullscreen post-process pass:
  `VFD_CONTROL_1..4` have all attribute register IDs disabled (`0xfc`),
  `GRAS_SC_CNTL = 0x8`, `RB_RENDER_CNTL = 0x8`, `PC_RESTART_INDEX = 0xffffffff`,
  `VPC_CLIP_CNTL = 0x00ffff00`. Draw-stream dumps in earlier attempts also end
  in a 3-vertex auto-index `CP_DRAW_INDX_OFFSET`.
- The hang consistently appears once ~160–180 chunks are meshed (attempt 3:
  162; attempt 12: 167; attempt 13b: 174; attempt 15: 177), at ~4 fps, ~30–40 s
  after entering Playing. Earlier full runs with WFI/cache events present hung
  at the prelude `CP_WAIT_FOR_IDLE` of the fullscreen pass; attempt 15 disabled
  all cache-flush/CCU events, completion events and `CP_WAIT_FOR_IDLE`
  (`A5VK_NO_CACHE_EVENTS=1`, `A5VK_FLUSH_EVERY_SUBMIT=0`) and still hung at the
  same point (fault at t=33, 177 meshed, `openbuild-run15-summary.txt`), so the
  trigger is not the driver's cache-flush/WAIT_FOR_IDLE packets. It lies in the
  draw stream/state or accumulated per-frame GPU state once the world reaches
  that mesh count (candidate causes not yet isolated: a material/pipeline
  variant first drawn near that chunk count, vertex/index/shader resource
  state of chunk draws, or hardware state programming).

## Files

- `vulkaninfo-summary.txt` — phone `vulkaninfo --summary` output.
- `vkcube-15s.log` — phone `vkcube` output (15 s, Wayland WSI, SIGTERM).
- `openbuild-shot1.png` — OpenBuild main menu on the XP8 panel.
- `openbuild-play3a.png`, `openbuild-play3b.png`, `openbuild-play3c.png` —
  Playing world on the panel (sky + HUD + black terrain), attempt 3.
- `openbuild-run13-t30.png`, `openbuild-run13.log` — attempt 13b (flush
  disabled diagnostic; 174 meshed before fault).
- `openbuild-run14.log` — attempt 14: labwc renderer-loss abort killed the
  client at t=3.
- `openbuild-run15-summary.txt`, `openbuild-run15-t30.png`,
  `devcore-attempt15-keyregs.txt`, `dmesg-faults.txt` — attempt 15
  (no cache events): key app lines, screenshot, decoded devcore registers,
  fault log lines.
- `a5vk-openbuild-candidate.patch` — working-tree driver diff for ICD
  `1c4a0f65...`.
- `openbuild-xp8-client.patch` — OpenBuild worktree client patch.
