# xp8-vulkan

`a5vk` is a Vulkan driver (ICD) for the Qualcomm Adreno 508 in the Sonim XP8 (`XP8800`), written in Rust for mainline Linux and the MSM DRM kernel driver.

## Status

Experimental. The driver runs an Iced shell and wgpu test programs on the phone. It does not pass the Vulkan conformance suite, and it is not yet fast enough for 3D games. See [`docs/a5vk-cts-findings.md`](docs/a5vk-cts-findings.md) and the [30 fps design](docs/superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md).

Conformance: the full must-pass list (3,214,543 cases) ran once, over several driver builds. All 147,794 cases that were not skipped then ran on one build on 2026-12-23: 147,577 pass, 143 skip, 50 give a warning, and 24 are known failures ([record](docs/evidence/vulkan-gpu/phone-20261223/README.md)). The window-system cases ([#21](https://github.com/OpenHATOS/xp8-vulkan/issues/21)) and the separate compiler worker ([#23](https://github.com/OpenHATOS/xp8-vulkan/issues/23)) are not covered. The groups for later changes ran on 2027-01-01 ([record](docs/evidence/vulkan-gpu/phone-20270101/README.md)).

Current work: make a 3D game playable at 30 fps. On 2027-01-01 the median frame of the game in a standing scene at 1080×1920 was 284 ms and 286 ms with release 0.1.0, and 157 ms to 158 ms with a build of `main` ([record](docs/evidence/vulkan-gpu/phone-20270101/README.md)). The [1.0 plan](docs/superpowers/plans/2027-01-01-a5vk-1.0-openbuild-30fps.md) has the order of work.

- [Design](docs/superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md): goals, measurements and the ordered list of work. [#24](https://github.com/OpenHATOS/xp8-vulkan/issues/24) has the current order.
- [Survey of comparable drivers](docs/a5vk-comparable-drivers.md): what Mesa's Freedreno, Turnip, v3dv and PanVK do, and what a5vk adopts.

## Layout

| Path | Contents |
|---|---|
| `drivers/a5vk` | The driver crate (`liba5vk.so`). |
| `graphics/a5vk` | Build and install scripts, the ICD manifest, the shader compiler shim and worker, clear shaders, and the conformance runner. |
| `apps/` | Small Vulkan and wgpu test programs, and `a5vk-trace-export`, which sends the driver's frame records to a collector. |
| `docs/` | Research, debugging notes, designs, plans and test evidence. |

## Build and test

Host unit tests:

```sh
cargo test --locked --manifest-path drivers/a5vk/Cargo.toml --lib
```

Cross-build for the phone (AArch64 musl). This needs a sysroot copied from the phone and the compiler shim built from Mesa 26.3.1; see [`graphics/a5vk/README.md`](graphics/a5vk/README.md).

```sh
graphics/a5vk/build.sh --icd-only
```

## Releases

Tagged releases carry a prebuilt runtime, built by GitHub Actions (`.github/workflows/release.yml`):

- `a5vk-runtime-<version>-aarch64-musl.tar.gz`: the driver, the compiler shim, the compiler worker, the ICD manifest and a `SHA256SUMS` file for those four; the Iced shell launcher files under `shell/`; the on-phone installer `install-phone.sh`; and `PACKAGE.SHA256SUMS`, which covers every file in the archive.
- `a5vk-runtime-<version>-aarch64-musl.tar.gz.sha256`: the archive's SHA-256.

To cut a release, set `version` in `drivers/a5vk/Cargo.toml`, merge, then push a tag `v<version>`. The workflow refuses a tag that does not match the crate version or whose commit is not on `main`.

Every pull request and every push to `main` runs the same build and keeps the archive as a workflow artifact.

The build creates its Alpine sysroot from the `edge` branch at build time, so two builds on different days can differ. A release that passes the build has not been tested on a phone. Release 0.1.0 was installed on an XP8 on 2026-12-21 and runs the Iced shell there. The driver source of release 0.2.0 passed a smoke test on the phone on 2026-12-22, with the limits given in [the record](docs/evidence/vulkan-gpu/phone-20261222/README.md); the release archive itself has not run there.

Releases after 0.1.0 have a signed build provenance. To check that this repository's workflow built an archive:

```sh
gh attestation verify a5vk-runtime-<version>-aarch64-musl.tar.gz --repo OpenHATOS/xp8-vulkan
```

To install a release on a running phone, see [Install and rollback on a running phone](graphics/a5vk/README.md).

## History

This repository starts from a snapshot of a private development repository at commit `e3c9c08` (2026-12-21). Earlier history is not published.

Some documents were written for that repository:

- Links to files outside the paths above (for example `kernel/`, `docs/worklog.md`, `docs/verified-artifacts.md`) do not resolve here.
- Screenshots and bench photos are not included.
- Network addresses are replaced with `PHONE_USB_IP` and `HOST_USB_IP`, and local checkout paths with `OPENBUILD_CHECKOUT`.

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or the [MIT licence](LICENSE), at your option.

The shader compiler shim is built from Mesa (MIT). The patches in `graphics/a5vk/compiler-shim/` apply to Mesa 26.3.1 and carry Mesa's licence.
