# a5vk Baseline and GPU Clears Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Status: done (2026-12-21).** Executed in the private development repository before this one existed; the result is in the first commit here. Evidence: `docs/evidence/vulkan-gpu/baseline-20261221/` and `docs/evidence/vulkan-gpu/gpu-clears-20261221/`. The design has since been reordered: what this plan calls steps 0 and 1 are its "Done" section, and the remaining work is its items 1 to 9. Branch names, the work log and the ledger named below belong to the private repository.

**Goal:** Finish the measured baseline for OpenBuild on a5vk (design step 0) and move attachment clears from the CPU to the GPU (design step 1, 306 ms of a 721 ms frame).

**Architecture:** Clears stay inside the existing op executor: `execute_clear_attachment_rects` builds a `CommandOp::Draw` and runs it through `execute_draw`. The decisions (which shader, which constants, which depth/stencil state, whether the GPU path applies) move into a new pure module `clear.rs` that host tests cover. Colour comes from a push constant, depth from the viewport depth range, stencil from the draw's stencil reference, so no pipeline depends on a clear value.

**Tech Stack:** Rust (`drivers/a5vk`, `ash` types), GLSL compiled with `glslc`, AArch64 musl cross-build via `graphics/a5vk/build.sh`, phone over SSH.

**Spec:** `docs/superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md`. This plan covers its step 0 and step 1 only. Steps 2–6 and the Freedreno GLES spike get their own plans after Task 2's numbers, as the spec's decision gates require.

## Global Constraints

- `AGENTS.md` hard rules apply. No eMMC, fastboot, EDL or NV action. Phone runs need the operator's go-ahead for the bench session. The operator approved, on 2026-12-21, one run with the GPU devfreq governor set to `performance`, restored afterwards.
- Test only from the isolated staged runtime in the phone's `/tmp/cand-xp8`. Do not replace `/usr/local/lib/xp8-vulkan` or the compositor.
- Every phone or host change gets an appended entry in `docs/worklog.md`; every staged ICD gets a row in `docs/verified-artifacts.md` (columns: Artifact, SHA-256, Size, Source, Verified, Methods, Verdict, Evidence, Notes).
- No new crate dependencies.
- Host tests: `cargo test --offline --locked --manifest-path drivers/a5vk/Cargo.toml --lib` must stay green (174 tests before this plan).
- Build for the phone: `env -u CARGO_TARGET_DIR graphics/a5vk/build.sh --icd-only`; output `drivers/a5vk/target/aarch64-unknown-linux-musl/release/liba5vk.so`.
- Goals 3 and 4 of the spec: zero new kernel log lines, no compositor restart, no CTS regression.
- Commit at phone-tested checkpoints on `feat/a5vk-87-stage-descriptor-maps-default`, ending messages with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.

## Review Focus

1. **A clear inside a render pass with a scissored or partial rect** must change only that rect. Test: Task 3 `scissor_is_clipped_to_the_target` and the phone partial-clear CTS group in Task 5.
2. **Integer colour formats** (`R8G8B8A8_UINT`, `R16G16B16A16_SINT`, …) must receive the exact integer, not a float conversion. Test: Task 3 `integer_formats_select_integer_shaders`; Task 4 `clear_shaders_compile_for_each_kind`.
3. **A depth-only clear of D24S8 must leave stencil untouched, and a stencil-only clear must leave depth untouched.** Test: Task 3 `depth_only_clear_disables_stencil` and `stencil_only_clear_disables_depth`.
4. **Depth clear values outside [0,1] or NaN** must not produce a malformed viewport. Expected: clamp to [0,1]; NaN falls back to the CPU path. Test: Task 3 `depth_value_is_clamped_and_nan_is_rejected`.
5. **More than 16 distinct clear colours in one session** (OpenBuild animates its sky colour) must stay on the GPU path. Test: Task 4 `many_clear_colours_reuse_one_pipeline`.

---

## Phone run recipe (used by Tasks 2 and 5)

Host, before a run:

```sh
P=OPENBUILD_CHECKOUT/target/playtest-xp8
OPENBUILD_CHECKOUT/target/debug/openbuild-server \
  --data-dir $P/data --bind HOST_USB_IP --port 25565 --no-backup &
ss -ltn '( sport = :25565 )'      # must show HOST_USB_IP:25565
```

Do not pass `--world $P/world`: that heavy copy makes the server drop the client. Stop the server after the run.

Stage an ICD as `NAME` (`ssh root@PHONE_USB_IP`):

```sh
scp drivers/a5vk/target/aarch64-unknown-linux-musl/release/liba5vk.so root@PHONE_USB_IP:/tmp/cand-xp8/liba5vk-NAME.so
ssh root@PHONE_USB_IP 'cd /tmp/cand-xp8 && sha256sum liba5vk-NAME.so && sed "s#liba5vk-opprof.so#liba5vk-NAME.so#" opprof.json > NAME.json'
```

The device SHA-256 must equal the host one.

Smoke, then a profiled run of `SECONDS` seconds (on the phone):

```sh
export XDG_RUNTIME_DIR=/run/xp8-wayland WAYLAND_DISPLAY=wayland-0 \
  A5VK_COMPILER_LIB=/tmp/cand-xp8/liba5vk_compiler.so \
  VK_DRIVER_FILES=/tmp/cand-xp8/NAME.json VK_ICD_FILENAMES=/tmp/cand-xp8/NAME.json
mkdir -p /tmp/RUN; dmesg > /tmp/RUN/dmesg.before
vulkaninfo --summary | grep deviceName          # Adreno 508 (a5vk-rs)
timeout 62 vkcube > /tmp/RUN/vkcube.log 2>&1    # exit 143 = ran to the timeout
cd /root/openbuild-render
WGPU_BACKEND=vulkan A5VK_STAGE_DESCRIPTOR_MAPS=1 A5VK_OP_PROFILE=1 \
  timeout SECONDS ./openbuild-flat --addr HOST_USB_IP:25565 --name xp8test > /tmp/RUN/run.log 2>&1
dmesg > /tmp/RUN/dmesg.after; diff /tmp/RUN/dmesg.before /tmp/RUN/dmesg.after | wc -l   # must be 0
systemctl show xp8-session.service -p MainPID -p NRestarts                              # unchanged
```

A run is usable when the last `world:` line in `run.log` reads `0 dirty, 0 tasks` (about 120 s after joining at distance 12; use `SECONDS=280`) and the log has no `disconnected`. Report the mean of the last four `opprofile` windows, as in `docs/evidence/vulkan-gpu/opprofile-20261221/README.md`.

---

### Task 1: Spans for the untimed driver entry points and a per-frame pass list

**Files:**
- Modify: `drivers/a5vk/src/diagnostics.rs` (the `OpProfile` block)
- Modify: `drivers/a5vk/src/icd.rs` (entry points named below)

**Interfaces:**
- Consumes: `diagnostics::span(name: &'static str) -> Span`, `diagnostics::op_count(name: &'static str, amount: u64)`, `diagnostics::op_profile_enabled() -> bool`.
- Produces: `diagnostics::op_note_once(key: String, line: impl FnOnce() -> String)`, which prints `a5vk: opprofile note <line>` the first time each `key` is seen while profiling.

- [ ] **Step 1: Write the failing test** in `diagnostics.rs` `mod tests`:

```rust
#[test]
fn note_once_reports_each_key_a_single_time() {
    let mut seen = std::collections::BTreeSet::new();
    assert!(note_is_new(&mut seen, "pass:rgba8:d32:1080x1920"));
    assert!(!note_is_new(&mut seen, "pass:rgba8:d32:1080x1920"));
    assert!(note_is_new(&mut seen, "pass:rgba8:none:1080x1920"));
}
```

- [ ] **Step 2: Run it.** `cargo test --offline --locked --manifest-path drivers/a5vk/Cargo.toml --lib note_once` → FAIL, `note_is_new` not found.

- [ ] **Step 3: Implement** `fn note_is_new(seen: &mut BTreeSet<String>, key: &str) -> bool` and `pub fn op_note_once(key: String, line: impl FnOnce() -> String)` (a `Mutex<BTreeSet<String>>` static; no work when `op_profile_enabled()` is false).

- [ ] **Step 4: Add spans and counters in `icd.rs`.** First line of each function body, `let _entry_span = diagnostics::span("<name>");`:

| Function | Span name |
|---|---|
| `vkCmdBeginRenderPass` | `rec:BeginRenderPass` |
| `vkCmdBindPipeline` | `rec:BindPipeline` |
| `vkCmdBindDescriptorSets` | `rec:BindDescriptorSets` |
| `vkCmdBindVertexBuffers` | `rec:BindVertexBuffers` |
| `vkCmdBindIndexBuffer` | `rec:BindIndexBuffer` |
| `vkCmdPipelineBarrier` | `rec:PipelineBarrier` |
| `vkUpdateDescriptorSets` | `vk:UpdateDescriptorSets` |
| `vkMapMemory` | `vk:MapMemory` |
| `vkUnmapMemory` | `vk:UnmapMemory` |
| `vkFlushMappedMemoryRanges` | `vk:FlushMappedMemoryRanges` |
| `vkCreateBuffer` | `vk:CreateBuffer` |
| `vkAllocateMemory` | `vk:AllocateMemory` |
| `vkBeginCommandBuffer` | `vk:BeginCommandBuffer` |
| `vkEndCommandBuffer` | `vk:EndCommandBuffer` |

In `push_graphics_draw`, after the early returns, call `diagnostics::op_count` with `"draws:direct"`, `"draws:indexed"` or `"draws:indirect"` by `draw_kind`. In `vkCmdBeginRenderPass`, after the framebuffer lookup, call `diagnostics::op_count("passes", 1)` and `diagnostics::op_note_once` with a key and line of the form `pass color=<vk format raw or none> depth=<vk format raw or none> extent=<w>x<h> samples=<n> load=<per-attachment load ops>`.

- [ ] **Step 5: Run all host tests.** Expected: 175 passed.

- [ ] **Step 6: Commit.** `git add drivers/a5vk/src/diagnostics.rs drivers/a5vk/src/icd.rs && git commit -m "perf(a5vk): time recording and memory entry points and list passes in the op profile"`

### Task 2: Baseline runs on the phone (measurement only)

**Files:**
- Create: `docs/evidence/vulkan-gpu/baseline-20261221/README.md` plus the trimmed logs
- Modify: `docs/worklog.md`, `docs/verified-artifacts.md`

**Interfaces:**
- Consumes: Task 1's build. Produces: the numbers Tasks 3–5 and the later plans are judged against.

- [ ] **Step 1: Build and stage** the Task 1 ICD as `base` (recipe above). Record the SHA-256.

- [ ] **Step 2: Run A, native.** Recipe with `SECONDS=280`. This repeats the 2026-12-21 run with the new spans.

- [ ] **Step 3: Run B, preset resolution and distance.** On the phone write `/tmp/RUN/options.json` as a copy of the client's current options file with `"render_distance": 6` (find the file with `ls ~/.config/openbuild/options.json`; if absent, run the client once and copy what it creates). Run the recipe with `OPENBUILD_OPTIONS_FILE=/tmp/RUN/options.json OPENBUILD_WIDTH=720 OPENBUILD_HEIGHT=1280` added and `SECONDS=180`.

- [ ] **Step 4: Run C, GPU clock held up.** Operator-approved. On the phone:

```sh
G=/sys/class/devfreq/5000000.gpu; cat $G/governor > /tmp/RUN/governor.saved
echo performance > $G/governor; cat $G/governor $G/cur_freq
```

Repeat run A's settings. Then, whatever the outcome (including a failed or interrupted run):

```sh
cat /tmp/RUN/governor.saved > $G/governor; cat $G/governor     # must print simple_ondemand
```

During runs A and C sample `cat $G/cur_freq` every 10 s into the evidence.

- [ ] **Step 5: Write the evidence README** with one table per run in the format of `docs/evidence/vulkan-gpu/opprofile-20261221/README.md`, plus: the `opprofile note pass …` lines; `draws:*` and `passes` per frame; the sum of all `rec:*` and `vk:*` spans other than `vk:QueueSubmit`; and "client share" = wall − `vk:QueueSubmit` − that sum. State for run C the change in `msm_wait:graphics` against run A.

- [ ] **Step 6: Apply the spec's gate.** In the README's last section write which of these holds, with the numbers: client share at the preset is above 33 ms (the client plan is on the critical path); the GPU clock changes `msm_wait:graphics` by more than 10 % (step 2 of the spec is needed).

- [ ] **Step 7: Worklog, ledger, commit.** Append the worklog entry (host server start and stop, staged file, governor change and restore, results, zero kernel log lines). Add the ledger row. `git add docs/evidence/vulkan-gpu/baseline-20261221 docs/worklog.md docs/verified-artifacts.md && git commit -m "docs(a5vk): record preset baseline and GPU clock test"`

### Task 3: Clear decisions as a pure module

**Files:**
- Create: `drivers/a5vk/src/clear.rs`
- Modify: `drivers/a5vk/src/lib.rs` (add `mod clear;`)

**Interfaces:**
- Consumes: `graphics::{Viewport, Scissor, DepthState, StencilState, StencilFaceState}`; `ash::vk`.
- Produces:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClearShaderKind { Float, Uint, Sint }

/// None when the format cannot be cleared by a draw.
pub fn clear_shader_kind(format: vk::Format) -> Option<ClearShaderKind>;

/// The 16 push-constant bytes for a colour clear: the four value words, little-endian.
pub fn color_push_bytes(value: [u32; 4]) -> [u8; 16];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilClear {
    pub viewport: Viewport,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
}

/// `value` is `[depth f32 bits, stencil, 0, 0]` as built by `clear_value_words`.
/// None when the aspect has neither DEPTH nor STENCIL, or the depth is NaN.
pub fn depth_stencil_clear(
    aspect: vk::ImageAspectFlags, value: [u32; 4], width: u32, height: u32,
) -> Option<DepthStencilClear>;

/// The rect clipped to the target, or None when nothing is left.
pub fn clip_rect(rect: vk::Rect2D, width: u32, height: u32) -> Option<Scissor>;
```

Fixed values: compare `ALWAYS` is `7`; stencil op `REPLACE` is `2`, `KEEP` is `0`; stencil masks `0xff`.

- [ ] **Step 1: Write the failing tests** in `clear.rs` `mod tests`:

```rust
#[test]
fn integer_formats_select_integer_shaders() {
    assert_eq!(clear_shader_kind(vk::Format::R8G8B8A8_UNORM), Some(ClearShaderKind::Float));
    assert_eq!(clear_shader_kind(vk::Format::B8G8R8A8_SRGB), Some(ClearShaderKind::Float));
    assert_eq!(clear_shader_kind(vk::Format::R16G16B16A16_SFLOAT), Some(ClearShaderKind::Float));
    assert_eq!(clear_shader_kind(vk::Format::R8G8B8A8_UINT), Some(ClearShaderKind::Uint));
    assert_eq!(clear_shader_kind(vk::Format::R16G16B16A16_SINT), Some(ClearShaderKind::Sint));
    assert_eq!(clear_shader_kind(vk::Format::D32_SFLOAT), None);
    assert_eq!(clear_shader_kind(vk::Format::BC1_RGB_UNORM_BLOCK), None);
}

#[test]
fn colour_bytes_are_the_value_words_little_endian() {
    let bytes = color_push_bytes([1.0f32.to_bits(), 0, 0x1234_5678, u32::MAX]);
    assert_eq!(&bytes[0..4], &1.0f32.to_le_bytes());
    assert_eq!(&bytes[8..12], &[0x78, 0x56, 0x34, 0x12]);
    assert_eq!(&bytes[12..16], &[0xff; 4]);
}

#[test]
fn depth_clear_pins_the_viewport_depth_range_and_writes_always() {
    let c = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [0.25f32.to_bits(), 9, 0, 0], 64, 32).unwrap();
    assert_eq!((c.viewport.min_depth, c.viewport.max_depth), (0.25, 0.25));
    assert_eq!((c.viewport.width, c.viewport.height), (64.0, 32.0));
    assert_eq!(c.depth_state, DepthState { test: true, write: true, func: 7 });
}

#[test]
fn depth_only_clear_disables_stencil() {
    let c = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [1.0f32.to_bits(), 9, 0, 0], 8, 8).unwrap();
    assert!(!c.stencil_state.enabled);
}

#[test]
fn stencil_only_clear_disables_depth() {
    let c = depth_stencil_clear(vk::ImageAspectFlags::STENCIL, [0, 0x1a5, 0, 0], 8, 8).unwrap();
    assert_eq!(c.depth_state, DepthState { test: false, write: false, func: 7 });
    assert!(c.stencil_state.enabled);
    for face in [c.stencil_state.front, c.stencil_state.back] {
        assert_eq!((face.compare, face.pass, face.fail, face.depth_fail), (7, 2, 2, 2));
        assert_eq!((face.reference, face.write_mask, face.compare_mask), (0xa5, 0xff, 0xff));
    }
}

#[test]
fn depth_value_is_clamped_and_nan_is_rejected() {
    let hi = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [2.0f32.to_bits(), 0, 0, 0], 8, 8).unwrap();
    assert_eq!(hi.viewport.min_depth, 1.0);
    let lo = depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [(-1.0f32).to_bits(), 0, 0, 0], 8, 8).unwrap();
    assert_eq!(lo.viewport.min_depth, 0.0);
    assert!(depth_stencil_clear(vk::ImageAspectFlags::DEPTH, [f32::NAN.to_bits(), 0, 0, 0], 8, 8).is_none());
    assert!(depth_stencil_clear(vk::ImageAspectFlags::COLOR, [0; 4], 8, 8).is_none());
}

#[test]
fn scissor_is_clipped_to_the_target() {
    let rect = |x, y, w, h| vk::Rect2D { offset: vk::Offset2D { x, y }, extent: vk::Extent2D { width: w, height: h } };
    assert_eq!(clip_rect(rect(-4, 2, 10, 100), 8, 8), Some(Scissor { x: 0, y: 2, width: 6, height: 6 }));
    assert_eq!(clip_rect(rect(8, 0, 4, 4), 8, 8), None);
    assert_eq!(clip_rect(rect(0, 0, 0, 4), 8, 8), None);
}
```

- [ ] **Step 2: Run.** `cargo test --offline --locked --manifest-path drivers/a5vk/Cargo.toml --lib clear::` → FAIL to compile (items missing).

- [ ] **Step 3: Implement the five functions.** `clear_shader_kind` classifies through `transfer::canonical_color_format` and the same format set `color_format_from_vk` in `icd.rs` accepts: `*_UINT` → `Uint`, `*_SINT` → `Sint`, everything else it accepts → `Float`. A depth-and-stencil aspect enables both halves.

- [ ] **Step 4: Run.** Same command → 7 passed; whole suite green.

- [ ] **Step 5: Commit.** `git add drivers/a5vk/src/clear.rs drivers/a5vk/src/lib.rs && git commit -m "feat(a5vk): pure decisions for GPU attachment clears"`

### Task 4: Value-independent clear pipelines and the GPU path for colour, depth and stencil

**Files:**
- Modify: `graphics/a5vk/shaders/clear.frag`; create `graphics/a5vk/shaders/clear_uint.frag`, `graphics/a5vk/shaders/clear_sint.frag`
- Modify: `drivers/a5vk/src/clear_shaders.rs` (regenerated)
- Modify: `drivers/a5vk/src/icd.rs`: `DeviceState.clear_pipelines`, `ensure_clear_pipeline`, `try_gpu_clear_attachment_rects`, `gpu_clearable_format`, `MAX_CLEAR_PIPELINES`

**Interfaces:**
- Consumes: Task 3's `clear::*`; `compiler::compile_spirv_entry(spv, Stage, &[RawBindingMap], "main")`; `compiler::{PUSH_CONSTANT_SET, PUSH_CONSTANT_BINDING}`; `PushConstants { bytes: [[u8; 128]; 3] }` indexed by `Stage as usize`; `CommandOp::Draw`.
- Produces:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ClearPipelineKey { Color(clear::ClearShaderKind), DepthStencil { depth_write: bool } }

fn ensure_clear_pipeline(state: &mut DeviceState, key: ClearPipelineKey) -> Result<u64, vk::Result>;
```

`DeviceState.clear_pipelines` becomes `HashMap<ClearPipelineKey, u64>`. `MAX_CLEAR_PIPELINES` and `gpu_clearable_format` are deleted.

- [ ] **Step 1: Shaders.** The three fragment shaders differ only in type:

```glsl
#version 450
layout(push_constant) uniform Clear { vec4 value; } pc;   // uvec4 / ivec4 in the integer variants
layout(location = 0) out vec4 color;                      // uvec4 / ivec4
void main() { color = pc.value; }
```

Regenerate `clear_shaders.rs` with `glslc --target-env=vulkan1.0 -O` (the file header documents this), keeping `CLEAR_VERT_SPIRV` and exporting `CLEAR_FRAG_FLOAT_SPIRV`, `CLEAR_FRAG_UINT_SPIRV`, `CLEAR_FRAG_SINT_SPIRV`. Remove `CLEAR_FRAG_SPIRV`.

- [ ] **Step 2: Write the failing tests** in `icd.rs` `mod tests`, next to the existing clear tests (follow how neighbouring tests obtain a compiler; if they skip when the shim is absent on the host, do the same):

```rust
#[test]
fn clear_shaders_compile_for_each_kind() {
    for words in [&CLEAR_FRAG_FLOAT_SPIRV[..], &CLEAR_FRAG_UINT_SPIRV[..], &CLEAR_FRAG_SINT_SPIRV[..]] {
        let shader = compile_clear_fragment(words).expect("compile");
        assert!(shader.ubo_ranges.iter().any(|r| r.block == 0) || shader.num_ubos > 0);
    }
}

#[test]
fn many_clear_colours_reuse_one_pipeline() {
    let mut keys = std::collections::HashSet::new();
    for i in 0..100u32 {
        let _bytes = clear::color_push_bytes([i, i, i, i]);
        keys.insert(ClearPipelineKey::Color(clear::clear_shader_kind(vk::Format::B8G8R8A8_SRGB).unwrap()));
    }
    assert_eq!(keys.len(), 1);
}
```

`compile_clear_fragment(words: &[u32]) -> Result<compiler::CompiledShader, vk::Result>` compiles with one binding: `RawBindingMap { set: PUSH_CONSTANT_SET, binding: PUSH_CONSTANT_BINDING, kind: BindingKind::Ubo as u32, flat_slot: 0, sampler_slot: 0 }`.

- [ ] **Step 3: Run.** → FAIL to compile.

- [ ] **Step 4: Implement `compile_clear_fragment` and `ensure_clear_pipeline`.** Pipeline fields by key:

| Key | fs | `fs_bindings` | `color_write_mask` | `depth_state` |
|---|---|---|---|---|
| `Color(kind)` | the shader for `kind` | the push binding above | `0xf` | `{ test: false, write: false, func: 0 }` |
| `DepthStencil { depth_write: true }` | float | the push binding | `0` | `{ test: true, write: true, func: 7 }` |
| `DepthStencil { depth_write: false }` | float | the push binding | `0` | `{ test: false, write: false, func: 7 }` |

All other fields as the existing clear pipeline (`samples: 1`, no vertex input, triangle list, no culling, no blend).

- [ ] **Step 5: Rewrite `try_gpu_clear_attachment_rects`.** Remove the `aspect != COLOR` refusal. Keep `A5VK_CPU_CLEAR` as the switch that forces the CPU path. Return `Ok(false)` (CPU fallback) when: the image is not 2D; `samples != 1`; no memory is bound; `view.layer_count != 1`; any rect has `layer_count != 1` or `base_array_layer != 0`; for colour, `clear::clear_shader_kind(view.format)` is `None`; for depth/stencil, `clear::depth_stencil_clear` is `None`. Base mip level and base array layer of the view are no longer a reason to refuse: pass the view to the draw and take width and height from the view's mip level.

  For each rect, `clear::clip_rect` gives the scissor (skip the rect on `None`), then run one `CommandOp::Draw` through `execute_draw` with the occlusion query suspended as today:
  - Colour: `image: <image id>`, `color_view: Some(view_id)`, no depth; `push_constants` with `color_push_bytes(value)` in the first 16 bytes of the fragment stage; full-target viewport with depth range 0..1.
  - Depth/stencil: `image: 0`, `depth_image: Some(<image id>)`, `depth_view: Some(view_id)`; `viewport` and `stencil_state` from `DepthStencilClear`; pipeline `DepthStencil { depth_write: aspect.contains(DEPTH) }`.

- [ ] **Step 6: Run the host suite.** Expected: all green, two new tests passing.

- [ ] **Step 7: Commit.** `git add graphics/a5vk/shaders drivers/a5vk/src/clear_shaders.rs drivers/a5vk/src/icd.rs && git commit -m "feat(a5vk): clear colour, depth and stencil attachments on the GPU"`

### Task 5: Phone qualification of GPU clears

**Files:**
- Create: `docs/evidence/vulkan-gpu/gpu-clears-20261221/` (README, logs, CTS summaries)
- Modify: `docs/worklog.md`, `docs/verified-artifacts.md`

**Interfaces:**
- Consumes: Task 2's staged `base` ICD (the "before") and Task 4's build (the "after").

- [ ] **Step 1: Build and stage** the Task 4 ICD as `gpuclear`.

- [ ] **Step 2: CTS before and after.** On the phone, with the recipe's environment and each of `base.json` and `gpuclear.json` in turn:

```sh
cd /root/cts-stage
for g in 'dEQP-VK.api.image_clearing.core.clear_color_attachment.single_layer.*' \
         'dEQP-VK.api.image_clearing.core.clear_depth_stencil_attachment.single_layer.*' \
         'dEQP-VK.api.image_clearing.core.partial_clear_color_attachment.single_layer.*' \
         'dEQP-VK.api.image_clearing.core.partial_clear_depth_stencil_attachment.single_layer.*' \
         'dEQP-VK.renderpass.suballocation.simple.*'; do
  timeout 900 ./deqp-vk --deqp-case="$g" --deqp-log-filename=/tmp/RUN/$ICD-$(echo "$g" | tr -c 'a-z_' _).qpa | tail -12
done
```

If a pattern matches no cases, list the group's real names with `./deqp-vk --deqp-runmode=stdout-caselist --deqp-case='dEQP-VK.api.image_clearing.*'` and use the closest groups. Pass mark: for every group, the set of cases that pass with `base` also passes with `gpuclear`; no crash, timeout or device loss. A case that newly fails is a defect to fix in Task 4's code before continuing, not a waiver.

- [ ] **Step 3: Bench tools.** Run `/tmp/cand-xp8/xp8-vktransfer` with `A5VK_ICD_PATH=/tmp/cand-xp8/liba5vk-gpuclear.so` (it requires the explicit path); every line must end `OK`. Then the recipe's `vulkaninfo` and `vkcube` smoke.

- [ ] **Step 4: Profiled OpenBuild runs** at native (280 s) and at run B's preset settings (180 s). Pass mark: `clear:cpu` absent or under 1 ms per frame; `op:ClearAttachmentRects` under 5 ms per frame excluding its share of GPU wait; zero new kernel log lines; no compositor restart. Take one screenshot through the client's `OPENBUILD_SCREENSHOT` and check sky, terrain and HUD against `docs/evidence/vulkan-gpu/attempt32/panel.png`.

- [ ] **Step 5: Evidence README** with before/after tables (Task 2 run A and B against this task's runs), the CTS pass counts per group for both ICDs, and the screenshot.

- [ ] **Step 6: Worklog, ledger, commit.** `git add docs/evidence/vulkan-gpu/gpu-clears-20261221 docs/worklog.md docs/verified-artifacts.md && git commit -m "docs(a5vk): record GPU clear qualification on the XP8"`

- [ ] **Step 7: Report to the operator** the new frame time at native and at the preset, and which spec step the numbers put next (GPU clock, barriers and submission, or the client preset). The next plan is written from that.
