# Iced Vulkan qualification (XP8)

Issue numbers such as `#67` in this document belong to the tracker of the private
source repository, not to this one. They are external: do not look them up in
this repository's issues.

This runbook records the production renderer decision for issue 69 of the private source repository.
The current Iced shell on `main` uses the established renderer selection and
the `xp8-session.service` session. The operator retired Slint on 2026-12-19,
so the reference renderer is the current Iced binary on tiny-skia; previously
recorded Slint results are historical context. Use separate, approved XP8
bench windows for the driver tests and for the renderer comparison.

## Prerequisites

- A tested driver checkpoint, complete checksummed private runtime and phone
  regression results from #67. Verify the ICD, compiler shim, JSON and shell
  binary hashes, source commits, loader output and wgpu adapter information.
- Complete the WSI lifecycle, device-loss/synchronization and targeted CTS
  gates (#53, #54, #64–#68). Record all supported-subset exclusions in the CTS
  report. Keep full Vulkan conformance as a separate claim.
- Use the same installed Iced application build for the reference and Vulkan
  cases. The `main` source currently sets antialiasing off; after the MSAA
  gate, an optionally enabled MSAA build is a separate comparison.
- Coordinate access with the agent conducting the CTS tests; obtain operator
  approval before installing the test launcher or restarting the session.

## Temporary renderer selection and rollback

The current session launcher on `main` invokes `XP8_ICED_BIN` (default
`/usr/local/bin/xp8-shell-iced`) and starts `XP8_FALLBACK_BIN` if that command
fails early. Keep Vulkan variables scoped to the primary application: setting
them on the entire systemd service would also send the fallback application
through the failing renderer and could affect the compositor.

Copy `graphics/a5vk/iced-vulkan-test.sh` to the microSD host-side or in the
approved SSH test window as `/usr/local/bin/xp8-shell-iced-vulkan-test` with
mode 0755. Verify its hash against the host copy. Confirm that
`/etc/systemd/system/xp8-session.service.d/90-vulkan-qualification.conf`
does not already exist before creating this temporary test drop-in:

```ini
[Service]
Environment=XP8_ICED_BIN=/usr/local/bin/xp8-shell-iced-vulkan-test
Environment=XP8_FALLBACK_BIN=/usr/local/bin/xp8-shell-iced
```

The wrapper sets `ICED_BACKEND=wgpu`, `WGPU_BACKEND=vulkan`, explicitly
selects the private ICD JSON and matching compiler shim, and executes the
normal Iced binary. The launcher enables the three qualified host-overhead
options (`A5VK_CACHE_DRAW_BOS=1`, `A5VK_CACHE_DRAW_MAPPINGS=1`, and
`A5VK_REUSE_UBO_MAPPINGS=1`). Set all three explicitly to `0` for the default ICD
comparison. The optional `A5VK_DEFER_REDUNDANT_BARRIERS=1` remains available
for separate experiments. The established compositor, OSK, browser socket and
Freedreno library selections remain in force for the other applications.
The checked-in session unit defaults to `WLR_RENDERER=pixman`; a deployed
drop-in can select GLES2. Record the effective compositor renderer and actual
Vulkan WSI transport: Pixman may only offer wl_shm, while the patched
Freedreno compositor can also offer DMA-BUF. Compare both transports where
available, with the compositor configuration held constant between renderers.
After approval, reload systemd and restart `xp8-session.service`. Check its
journal for startup or fallback messages, use `xp8-kmsshot` for a visual
capture, and verify that the Iced process maps the private ICD and shim.
On `main`, Iced expands `ICED_BACKEND=wgpu` to `wgpu,tiny-skia` and may
fall back in-process without triggering the session fallback. Mapping the
ICD alone does not establish active rendering. For the start of each trial,
use a short `A5VK_DEBUG=1` diagnostic run and confirm a5vk draw and present
activity as pages or live counters change, the correct adapter and WSI
transport, and no fallback warnings. Disable debug before timing tests and
reconfirm activity afterward. If the actual renderer is ambiguous, use a
qualification build with the in-process fallback disabled and record its
source and hash. A fallback run is recorded as a failed Vulkan trial.

The early-exit fallback runs the normal Iced binary with the original session
environment. Verify the session's effective environment beforehand, especially
`ICED_BACKEND`, `WGPU_BACKEND` and ICD selection. If the existing environment
already selects Vulkan, use a verified fallback launcher selecting tiny-skia.
The session's fallback does not cover a late crash or an unresponsive shell.
The default `XP8_FALLBACK_SECS` window is 20 seconds; exit codes 0, 129,
130 and 143 do not trigger fallback. Use a temporary test stub exiting with
code 3 to demonstrate the startup-failure path, then restore the launcher.
Keep the approved SSH/bench path available during testing.

Rollback from the temporary selection by removing only the newly created
`90-vulkan-qualification.conf`, then reloading and restarting the service:

```sh
systemctl daemon-reload
systemctl restart xp8-session.service
```

Verify Home rendering, input and OSK/browser sockets after rollback, and
restore the previous matching runtime through the #67 rollback procedure if
the ICD or shim itself must be reverted. Record the actual fallback test and
recovery in the worklog. Leave the qualification launcher inactive outside
approved test windows until a default renderer decision is recorded.

## Functional acceptance

Use the Iced parity checklist from #56 for the Vulkan run and repeat dynamic
UI interactions, rather than relying on a Home screenshot. Save captures for
each screen and note the test outcome and timestamp.

| Area | Acceptance |
|---|---|
| Shell startup | Correct portrait Home, status bar updates and navigation through Apps, Utils and Info; private ICD loaded |
| Files and editor | Directory navigation, create/delete, edit/save, text cursor, opening unsaved changes and OSK resize |
| Video and images | 640×360 24 fps clip, play/pause/seek, volume and accurate image/glyph updates without visible corruption or growing RSS |
| Controls | Torch, haptics, LED hand-off, brightness, volume, touch, scroll, hardware Back/Home/Menu/PTT and guarded SOS per operator checklist |
| Live pages | All six Info pages update continuously; clock and battery change without missing glyphs |
| Display lifecycle | Screen blank/wake and repeated OSK resizes; no hung buffer, lost surface or corrupted frame |
| Browser | Launch from Iced, correct security-context/OSK socket operation, return to the shell |
| Recovery | Repeated session startup; verified early failure fallback and external rollback after a failed or hung renderer |

Require no unexpected visual differences, new GPU faults, device losses,
unrecovered hangs or skipped required parity tests. Document intentional
operator-approved exceptions, including the physical guarded SOS procedure.

## Performance and reliability

Use matching brightness, display state, power source, thermal conditions and
workloads for tiny-skia and Vulkan. Use the existing `xp8-sample` and
`xp8-summarize` helpers from the Iced source tree. For example, sample an idle
Home case every 10 seconds for 10 minutes and a soak every 60 seconds for 24
hours (`1440` samples). Ensure the sampler is measuring the intended Iced PID
and verify that the private ICD remains loaded throughout the Vulkan run.
The screen-on and screen-blank cases should be measured separately.

Before the comparison, agree the release thresholds with the operator. Use
these previously established shell requirements as the starting point:

- Idle CPU no more than one percentage point above the measured tiny-skia
  reference; wake-ups and RSS compared at the same workload and window.
- Sustained 24 fps video and correct 20 updates per second glyph/counter
  workload. Measure actual frame pacing, median/p95 frame time and maximum
  sustainable frame rate, including the historical 30 fps tiny-skia result.
- 24-hour Vulkan-specific soak with RSS slope below 100 kB per hour, no new
  GPU faults, no crash, and no session fallback. Record any operator-approved
  shortened run with its actual duration separately.
- Measure startup-to-first-frame, process CPU, RSS, context switches, battery
  current/power where available and thermal readings for each workload. Keep
  the associated compositor and video decoder workload in the comparison.

Record the exact baseline, candidate, firmware/kernel, shell build, runtime
hash, data and conclusions in the worklog and #69. Use the resulting data
to decide whether the GMEM/RB_2D optimization in #70 is necessary. The
operator's default renderer decision follows the conformance and parity gates.
After sign-off, update `AGENTS.md`, `docs/phase-6-status.md`, `docs/os-plan.md`,
the driver and renderer documentation, and the associated tracking issues.

## Vulkan default rollout (operator approved 2026-12-20)

The operator approved making Vulkan the Iced default once the following
minimal-use checks pass. The private driver remains independently installable;
the compositor and existing shell executable are shared by both renderer paths.
The current launchers and drop-in are in `graphics/a5vk/`.

### Install and recovery

The initial Iced qualification used source checkpoint `22b40a0`, preserved on
the host at `graphics/a5vk/runtime.previous.gPFPpEfz`. Verify its manifest
before any rollback. The first three manifest hashes are:

| File | SHA-256 |
|---|---|
| `libvulkan_a5vk.so` | `7f5f2271d3d103355cad18aed4321aeddd98c695f99db7d507f3dfc2cf50c3e0` |
| `liba5vk_compiler.so` | `52e3a02185971bf7a6962a0c663ee3bf8649bbf5441c1b5a9399139f5e33e932` |
| `a5vk-compiler-worker` | `df729a719eacb0f3d8961d85954d64aaa672c9a4bcb2a698732a5e1d13b8768f` |

The bench agent initially installed this package and the default launchers on
the microSD, with rollback copy `.m44`. Three restarts, forced early-failure
fallback, and a ten-minute idle window passed. The measured Vulkan idle CPU
was 1.34% against 0.57% tiny-skia, a gap of 0.77 percentage points. The
operator-driven Info/OSK/video/blank-wake checks remain pending. Keep the
opt-in precise occlusion and experimental compression paths disabled.

The operator approved promotion on 2026-12-20. The independently validated
`2f53f88` checkpoint (ICD `3f545665`, shim `7c6cd5a9`, worker `df729a71`)
is now installed under `/usr/local/lib/xp8-vulkan/`. All installed hashes
match the host `graphics/a5vk/runtime/SHA256SUMS`. The restarted Iced session
rendered Home correctly, confirmed by webcam, and passed ten minutes of idle
operation with 1.32% CPU, 19.6 MB RSS, no new GPU faults and no unexpected
fallback, panic or device loss. The previous 0.57% tiny-skia baseline yields
a gap of 0.75 percentage points. Per-frame CSV telemetry was disabled for
this window. Continue physical qualification on the promoted runtime when
the operator is available. See [CTS findings](a5vk-cts-findings.md) for the
exact test scope.

The immediately preceding runtime is preserved on the phone as the three
`.m45` files in `/usr/local/lib/xp8-vulkan/`. For an approved rollback, copy
`libvulkan_a5vk.so.m45`, `liba5vk_compiler.so.m45` and
`a5vk-compiler-worker.m45` over the respective live names and restart
`xp8-session.service`. The ICD JSON is identical between these checkpoints.
For a future approved reinstall, verify `SHA256SUMS` both before and after
copying and preserve the previous matched runtime. In an approved SSH
window, stage the following three source files and install them as root.
The first source is the same Vulkan wrapper used during qualification.

| Source | Installed path | Mode |
|---|---|---|
| `iced-vulkan-test.sh` | `/usr/local/bin/xp8-shell-iced-vulkan` | 0755 |
| `iced-tiny-skia-fallback.sh` | `/usr/local/bin/xp8-shell-iced-tiny-skia` | 0755 |
| `iced-vulkan-default.conf` | `/etc/systemd/system/xp8-session.service.d/91-vulkan-default.conf` | 0644 |

Before installing, inspect `systemctl cat xp8-session.service` and confirm the
existing `xp8-labwc-session` implements the `XP8_ICED_BIN` / `XP8_FALLBACK_BIN`
early-failure contract. Remove the temporary `90-vulkan-qualification.conf`
only if it was created for this qualification and the approved comparison is
complete. Preserve any pre-existing default drop-in or launcher before
replacement. With the three files staged in `/tmp/a5vk-iced-launchers`:

```sh
stage=/tmp/a5vk-iced-launchers
install -d -m 0755 /etc/systemd/system/xp8-session.service.d
install -m 0755 "$stage/iced-vulkan-test.sh" /usr/local/bin/xp8-shell-iced-vulkan
install -m 0755 "$stage/iced-tiny-skia-fallback.sh" /usr/local/bin/xp8-shell-iced-tiny-skia
install -m 0644 "$stage/iced-vulkan-default.conf" /etc/systemd/system/xp8-session.service.d/91-vulkan-default.conf
systemctl daemon-reload
systemctl restart xp8-session.service
```

The Vulkan wrapper enables the three proven cache flags; Iced can fall back
in-process to tiny-skia. The explicit software wrapper forces tiny-skia and
removes Vulkan-only environment variables. The session also invokes that
wrapper if its primary exits with a failure within 20 seconds of launch.
Verify the latter using a disposable primary wrapper that exits 3 and a
short-lived override, then remove that override and restart with the real
Vulkan wrapper. A late crash or stuck process requires external recovery.

Rollback the renderer by removing the newly installed default drop-in (or
restoring the saved file if one existed), and also remove any temporary
qualification or frame-log drop-in created by this run:

```sh
rm -f /etc/systemd/system/xp8-session.service.d/91-vulkan-default.conf
systemctl daemon-reload
systemctl restart xp8-session.service
```

The session should return to the previously installed tiny-skia shell. If the
runtime itself must be rolled back, restore the matched previous ICD, compiler
shim, worker and manifest together before restarting; see the runtime README.
Do not alter the compositor, OSK, browser service or boot configuration.

### Minimum acceptance before retaining Vulkan as default

Use the real shell, the same brightness and power conditions as the baseline,
and the active private ICD. Record pass/fail and screenshots where applicable.

| Check | Minimum pass condition |
|---|---|
| Startup and fallback | Three successful session restarts; Home appears with correct text and colours; private ICD actually draws and presents; forced early failure returns to tiny-skia. |
| Info and navigation | Open all six Info pages, Apps and Utils, scroll and return Home; live counters update without missing glyphs, stale tiles or hangs. |
| OSK and editor | Open and close keyboard at least three times, type/edit text, save a temporary file and reopen it; resize and input stay responsive. |
| Video | Play a verified 640×360 24 fps clip for at least 30 s; play/pause/seek and audio remain usable; no visible sustained stutter, colour corruption or frozen image. Record present rate and p50/p95 intervals using the log below. |
| Screen lifecycle | Blank and wake the display three times; touch and Home navigation recover, with no black/stuck frame. |
| Stability | Ten minutes on Home and active navigation without new GPU faults, device loss, panic or unexpected renderer fallback. Idle CPU gap stays within one percentage point using the measured cache configuration. |

Any failure returns the session to tiny-skia and is recorded with the runtime
hashes. The 24-hour soak and full physical parity checks remain the longer
qualification gate; the operator can retain Vulkan as the default after the
minimum checks pass and run the longer tests separately.

### Opt-in frame timing

With a package containing `fa7ba54` or later, set `XP8_ICED_FRAME_LOG` in a
separate temporary service drop-in. For example:

```ini
[Service]
Environment=XP8_ICED_FRAME_LOG=/tmp/xp8-iced-frames.csv
```

Choose a fresh file for each trial, restart the session, and keep `A5VK_DEBUG`
off during sampling. Each successful Vulkan present writes one CSV row with
`pid,swapchain,elapsed_us,present_us`. `elapsed_us` is monotonic time after the
Wayland submission, measured from the first logged present call in that
process. `present_us` is API call duration (including the semaphore wait).
Adjacent success timestamps for the same process and swapchain give frame
submission pacing. This observes application presents; compositor scanout,
unique decoded video frames and tiny-skia presentation timing require their
own measurement. Record the PID, swapchain, test window and expected workload;
exclude idle time and startup when calculating active playback percentiles.
For 24 fps video, the target interval is about 41.7 ms; record sustained
present rate and median/p95 against that target, along with actual visual
playback, before making the default decision.

Copy the CSV to the host and summarize a selected time interval with `uv run`:

```sh
uv run --no-project python - frames.csv PID SWAPCHAIN START_US END_US <<'PY'
import csv, math, statistics, sys
path, pid, sc, lo, hi = sys.argv[1:]
with open(path, newline="") as f:
    times = [int(r["elapsed_us"]) for r in csv.DictReader(f)
             if r["pid"] == pid and r["swapchain"] == sc
             and int(lo) <= int(r["elapsed_us"]) <= int(hi)]
if len(times) < 2 or times[-1] <= times[0]:
    raise SystemExit("not enough presents in the selected window")
intervals = sorted((b-a)/1000 for a,b in zip(times,times[1:]))
print(f"presents={len(times)} fps={(len(times)-1)*1e6/(times[-1]-times[0]):.2f} "
      f"p50_ms={statistics.median(intervals):.2f} "
      f"p95_ms={intervals[math.ceil(.95*len(intervals))-1]:.2f}")
PY
```

Remove the frame-log drop-in after capture and restart the service for the
normal performance comparison. The fallback wrapper unsets this variable.
