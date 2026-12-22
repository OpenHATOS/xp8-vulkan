# OpenBuild rendering isolation on XP8

| Attempt | Result |
|---|---|
| 20 | Patched Freedreno GLES exposed no Wayland present modes to wgpu. Bevy stopped before entering the world. |
| 21–22 | Shader and draw traces confirmed the sparse vertex locations (position 0, normal 1, color 5), indexed vertex colors, and material inputs. The terrain fragment shader used 244 instruction blocks. |
| 23 | `0c9d00e648` stopped partial preloads when the vertex and fragment shaders did not fit the shared instruction cache. Fallback HUD glyphs became readable with OpenBuild `823be2355c`, but the terrain was still black. |
| 24–28 | Diagnostic fragments returned correct vertex color, including with all original varyings. Skipping fog and changing IR3 UBO or precision settings did not restore the original fragment path. No diagnostic shader was retained. |
| 29–30 | Bevy's LUT-free `Tonemapping::Linear` restored color without a driver format change. Attempt 30 ran 305 s in-world with no new kernel log lines. The workaround was removed before testing the format fix. |
| 31 | With only the RGB9E5 format fix relative to attempt 23, OpenBuild's default LUT-based tonemapper rendered the terrain and player hand in color. The default material shader and tonemapper stayed in use for qualification. |

Bevy 0.20.1's default TonyMcMapface LUT is a 48×48×48
`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` texture. a5vk encoded its texture descriptor
with format field `0x41`; Mesa's A5xx register definition gives
`TFMT5_9_9_9_E5_FLOAT = 0x35`. Commit `13b388eb33` corrects the field without
changing the upload, format swizzle or color transform. The earlier cache fix
is independent: it does not restore the LUT by itself.

The two `dEQP-VK.texture.filtering.3d.formats.e5b9g9r9_ufloat` graphics cases
failed image comparison before the fix ([linear](cts-icd-linear.log),
[nearest](cts-icd-nearest.log)) and passed after the fix
([linear](cts-rgb9-linear.log), [nearest](cts-rgb9-nearest.log)). The CTS run
added [no kernel log lines](cts-dmesg-delta).

At panel coordinates `(300,350)`, `(300,900)`, and `(100,1200)`, the
[pre-fix capture](attempt23-black.png) returned `(0,0,0)` at all three points.
The [fixed capture](default31.png) returned `(69,123,75)`, `(69,124,75)`, and
`(107,89,64)`. The independent [linear-tonemapping control](linear30.png) also
showed the terrain and hand. The client reported assets unavailable; these
are tests of the flat-color fallback, not the downloaded terrain texture pack.

The fallback HUD used generated placeholder shapes rather than a font.
OpenBuild `823be2355c` uses the already embedded Bevy font and keeps a missing
character marker only for unsupported glyphs. Six targeted HUD font tests
passed. To rebuild the tested client, apply the [XP8 port patch](openbuild-xp8-port-after-font.patch)
to OpenBuild `823be2355ce96ac0a37ee0a6f62c7f0a06c22202` and build the
`openbuild-client` package for `aarch64-unknown-linux-musl` with
`--no-default-features --features xp8`, using the existing Alpine sysroot.
