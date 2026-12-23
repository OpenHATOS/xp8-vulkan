# Private a5vk runtime

The XP8 uses a Rust Vulkan ICD built for AArch64 musl, a C compiler shim
from verified Mesa 26.3.1, and the opt-in isolated compiler worker binary
(`a5vk-compiler-worker`, pure `std`, zero third-party dependencies). The
published runtime contains the ICD, shim, worker binary, Wayland ICD JSON,
and SHA256SUMS. Each complete runtime is installed under
`/usr/local/lib/xp8-vulkan` on the microSD. In-process `dlopen` of
`liba5vk_compiler.so` remains the default; set
`A5VK_COMPILER_WORKER=/usr/local/lib/xp8-vulkan/a5vk-compiler-worker` (and
optionally `A5VK_COMPILER_TIMEOUT_MS`, default `10000`) to contain compiler
faults in a separate `exec`'d process.


BC1–BC7 compressed textures are enabled in the current driver candidate
after all 96 regular compressed sampling cases and the targeted compressed
copy/blit tests passed on A508. Set `A5VK_BC=0` to hide the feature during
diagnosis. The CPU compressed blit path uses the Mesa format decoder in the
matched shim, including in compiler-worker mode.

The packed D24/S8 depth-stencil format is enabled after exact per-aspect
transfer roundtrips, stencil EQUAL rendering, CTS stencil draws, and depth
and stencil sampling passed on the handset. Set `A5VK_D24S8=0` to hide it
for diagnosis. Depth copies now use the byte-verified A508 TILE5_3 layout
by default, preserving the raw depth/stencil values. Set
`A5VK_CPU_DEPTH_COPY=0` to select the verified D16/D32 GPU shader copy path
for comparison. D24/S8 always uses the aspect-preserving raw copy path.
The pinned Iced package is an earlier matched build and its launcher
requires neither override.

Cube-array image views and cube-count texture descriptors are enabled by
default after `texture.shadow.cube_array.*` (144 pass / 0 fail) and
`image.load_store.with_format.cube_array.*r32*` (36/36) passed on A508. Set
`A5VK_CUBE_ARRAY=0` to hide the feature during diagnosis.

2x/4x sampled non-integer color render-target formats are enabled by default
using A5xx multisample texture fetch after the `xp8-vktransfer` sampled-MSAA
2x/4x tests passed on A508. Set `A5VK_SAMPLED_MSAA=0` to hide the feature
during diagnosis. Storage images with more than one sample remain outside this
feature.

The vertex, fragment and compute stages have independent UBO, texture, sampler
and storage slots. A set can use 48 UBOs, 48 sampled images, 48 samplers,
24 storage buffers and 12 storage images. `A5VK_STAGE_DESCRIPTOR_MAPS=0` makes
all stages share one numbering and lowers these limits.

Eight pointer slots are reserved for storage buffers in graphics shaders. The
matched shim lowers graphics storage reads to pointer-backed UBO loads. The
earlier installed ICD faulted on native graphics IBO accesses; the native
shared IBO table remains unqualified and residual IBO accesses are rejected
before submission. Graphics storage writes, atomics and buffer-size queries
remain unsupported.

## Compiler tests on the packaged files

`test-compiler-qemu.sh SYSROOT RUNTIME_DIR` runs the driver's shader compiler
tests with the packaged AArch64 shim under QEMU, first in the test process and
then through the packaged worker. CI does this for each build. It does not
need a GPU.

## Isolated bench selection

The standalone `xp8-vktri`, `xp8-vktest`, `xp8-vktransfer`, and `xp8-vkwsi`
apps use `ash::Entry::load_from` and select the shared object directly with
`A5VK_ICD_PATH`. They default to the installed ICD under
`/usr/local/lib/xp8-vulkan` and print the selected path at startup. Loader
variables alone select an ICD only for loader-based apps such as CTS and wgpu.
To prevent accidental installed-ICD tests, the standalone tools require an
explicit `A5VK_ICD_PATH` when either loader override variable is present.
When qualifying an isolated runtime, explicitly set the ICD path, compiler
path, and loader manifest to the same staged package. In worker mode also set
the worker executable path to that same package.

```sh
export A5VK_ICD_PATH=/tmp/candidate/libvulkan_a5vk.so
export A5VK_COMPILER_LIB=/tmp/candidate/liba5vk_compiler.so
export VK_DRIVER_FILES=/tmp/candidate/icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
```

The isolated `icd.json` must contain the absolute staged library path. Verify
the manifest before testing, and check the process's mapped driver path during
a long-running smoke before relying on its results for candidate promotion.

## Build

Use the phone-derived musl sysroot (`~/devtmp/xp8800/sysroot`, or set
`XP8_SYSROOT`). Verify the Mesa archive against `docs/verified-artifacts.md`
before configuring its AArch64 musl Meson build. Build the compiler shim
using `compiler-shim/build.sh` and its `A5VK_CROSS_FLAGS` option with the
same target sysroot. The shim build applies pinned Mesa IR3 patches for
conditional A5xx UBO pointer allocation and buffer-texture fetch/size
instructions. Use the shim from the same source checkpoint as the ICD and
compiler worker, and rebuild older shims before making a complete package.
The shim also exports a versioned ABI marker for package validation.

On a Fedora build host with native Clang/lld, Meson, Ninja, Bison and Flex,
use a uv environment containing the verified Meson, Mako, MarkupSafe,
packaging and PyYAML wheels recorded in the trust ledger. Prepare a separate
Alpine AArch64 musl development sysroot with musl-dev, gcc/libstdc++-dev,
Linux headers, zlib-dev, zstd-dev, libdrm-dev and expat-dev from signed
Alpine repositories. With the uv environment's `bin` directory on PATH:

```sh
graphics/a5vk/compiler-shim/cross-build.sh \
    /path/to/mesa-26.3.1.tar.xz /path/to/alpine-arm64/sysroot /path/to/new-build
```

The script verifies the source archive, configures the pinned Mesa compiler
build with downloads disabled, and produces `new-build/shim/liba5vk_compiler.so`.
If the sysroot contains multiple GCC versions, set `A5VK_GCC_INSTALL_DIR`
to the desired target GCC installation directory. The following smoke test
exercises the actual target shim through QEMU with the pinned SPIR-V fixture:

```sh
sysroot=/path/to/alpine-arm64/sysroot
shim=/path/to/new-build/shim
gcc_dir=$sysroot/usr/lib/gcc/aarch64-alpine-linux-musl/15.2.0
clang --target=aarch64-alpine-linux-musl --sysroot="$sysroot" \
    --gcc-install-dir="$gcc_dir" -fuse-ld=lld \
    -Igraphics/a5vk/compiler-shim graphics/a5vk/compiler-shim/smoke.c \
    -L"$shim" -la5vk_compiler -Wl,-rpath-link,"$sysroot/usr/lib" \
    -o /tmp/a5vk-shim-probe
qemu-aarch64-static -L "$sysroot" \
    -E "LD_LIBRARY_PATH=$shim:$sysroot/usr/lib:$sysroot/lib" \
    /tmp/a5vk-shim-probe drivers/a5vk/tests/fixtures/const.comp.spv
```

Expected output includes `compile=0 ABI=5 dwords=32 workgroup=1,1,1 ssbos=1`
for the verified Mesa 26.3.1 build. The hardware smoke tests remain required.

For rapid driver iteration without a local compiler shim:

```sh
graphics/a5vk/build.sh --icd-only
```

This returns success when Cargo builds the ICD and reports the path to
`liba5vk.so` in the AArch64 release target directory. It does not publish a
runtime. The existing phone-side shim may be used for an authorized test
only when its ABI and provenance are known to match.

For a complete runtime:

```sh
graphics/a5vk/build.sh
# Or supply the newly built AArch64 shim:
A5VK_COMPILER_SHIM=/path/to/liba5vk_compiler.so graphics/a5vk/build.sh
```

The package is staged, checked for AArch64 ELF and the required ABI symbol,
and checksummed before publishing `graphics/a5vk/runtime`. A build failure
leaves the previously published directory intact. An exchange preserves the
previous directory beside it as `runtime.previous.<id>`.

Complete package builds require `cargo-audit` and `cargo-deny`. Refresh the
trusted local advisory database as needed before release. The build runs
the audit against that database, checks licences, vendors the locked crates
from the local Cargo cache and builds with `--frozen`. Record the lockfile,
advisory database revision, compiler shim and runtime hashes in the trust
ledger for each tested release.

## Install and rollback on a running phone

A release archive carries `install-phone.sh`. Copy the unpacked archive to
the phone, check `SHA256SUMS`, then run the installer there:

```sh
sh /tmp/a5vk-runtime-VERSION-aarch64-musl/install-phone.sh           # runtime only
sh /tmp/a5vk-runtime-VERSION-aarch64-musl/install-phone.sh --shell   # and the Iced shell launcher files
```

The installer checks the package, copies it beside the installed runtime,
checks the copy, and replaces `/usr/local/lib/xp8-vulkan` by two renames.
It prints the name of the preserved previous directory and never deletes
one. It does not restart the session.

After an install or rollback, restart each application that uses the driver,
also the shell session. A running application keeps the old driver. That driver
loads its compiler when the application creates a Vulkan device, so most
applications continue to work. An application can fail to make new pipelines if:

- it creates its device after the install, but loaded the driver before
- it uses the compiler worker, which starts again for each compilation

The driver refuses a compiler with another ABI, so there is no incorrect code.

```sh
sh install-phone.sh --rollback xp8-vulkan.previous.ID
```

The installer first checks every file of the archive against
`PACKAGE.SHA256SUMS`, and only one install or rollback can run at a time.
With `--shell`, a launcher or drop-in that differs from the new one is kept
as `<file>.previous.ID`; a rollback restores the runtime only, not those
files.

If a run is cut off between the two renames, no runtime is installed and
the old one is complete under its `xp8-vulkan.previous.ID` name. Run the
install again, or roll back to that name. A Vulkan program started in that
state finds no driver.

A rollback is refused when the previous directory fails its checksums. For
a hand-installed runtime without a manifest, check its files against your
own records first, then use `--rollback-unverified`.

Host-only tests: `sh graphics/a5vk/test-install-phone.sh`.

## Install and rollback with the microSD mounted on the host

Run on the Fedora host with the XP8 microSD root mounted independently of
the handset. The installer requires an explicit removable/USB/MMC block
device mount and GNU coreutils with atomic directory exchange support. Check
the device identity before proceeding; stop Vulkan clients before changing
the ICD/compiler pair. Follow the operator-approved bench window rules.

```sh
graphics/a5vk/install.sh /run/media/user/xp8-root
```

The installer verifies the manifest, copies the package into a sibling
staging directory, verifies the copy, and exchanges the complete directory
with the installed runtime. It reports the previous directory name. To
restore a previous checksummed package:

```sh
graphics/a5vk/install.sh --rollback /run/media/user/xp8-root xp8-vulkan.previous.ID
```

The replaced runtime is preserved at that same previous path. Older
installations lacking the new complete manifest are preserved for manual
verification against the trust ledger. An interrupted exchange can leave
the old tree in `.xp8-vulkan-stage.*` alongside the active runtime.

Host-only packaging regression tests:

```sh
sh graphics/a5vk/test-runtime.sh
```

Record build/deployment hashes and operator-approved tests as required by
`AGENTS.md`. See `docs/a5vk-debugging.md` for driver selection and diagnostics.
