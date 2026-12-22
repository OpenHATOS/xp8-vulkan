#!/bin/sh
# Cross-build the a5vk-rs Vulkan ICD and package the private runtime.
#   graphics/a5vk/build.sh [--icd-only] [SYSROOT]
# SYSROOT (default ~/devtmp/xp8800/sysroot) holds files copied from the
# phone so the musl linker/runtime versions match.  The compiler shim is
# built by graphics/a5vk/compiler-shim/build.sh from the verified Mesa 26.3.1
# source; point A5VK_COMPILER_SHIM at it or leave it in compiler-shim/out/.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$here/../.." && pwd)
icd_only=false
if [ "${1:-}" = --icd-only ]; then
    icd_only=true
    shift
fi
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [--icd-only] [SYSROOT]" >&2
    exit 2
fi
shim=${A5VK_COMPILER_SHIM:-$here/compiler-shim/out/liba5vk_compiler.so}
if ! "$icd_only"; then
    test -f "$shim" || { echo "missing compiler shim: $shim (use --icd-only to build just the ICD)" >&2; exit 1; }
fi
sysroot=$(cd "${1:-${XP8_SYSROOT:-$HOME/devtmp/xp8800/sysroot}}" && pwd)
export XP8_SYSROOT="$sysroot"

# Alpine's development sysroot supplies libgcc_s.so as a linker script
# referencing libgcc.a in the versioned GCC installation. A phone-derived
# runtime sysroot can instead have a direct symlink to libgcc_s.so.1.
gcc_dir=${A5VK_GCC_INSTALL_DIR:-}
if [ -z "$gcc_dir" ]; then
    set -- "$sysroot"/usr/lib/gcc/aarch64-alpine-linux-musl/*
    if [ "$#" -eq 1 ] && [ -f "$1/libgcc.a" ]; then
        gcc_dir=$1
    elif [ "$#" -gt 1 ]; then
        echo "set A5VK_GCC_INSTALL_DIR to the target GCC installation" >&2
        exit 1
    fi
fi
if [ -n "$gcc_dir" ]; then
    gcc_dir=$(realpath "$gcc_dir")
    test -f "$gcc_dir/libgcc.a" || { echo "missing $gcc_dir/libgcc.a" >&2; exit 1; }
fi

for f in usr/lib/Scrt1.o usr/lib/crti.o usr/lib/crtn.o \
         usr/lib/libc.so usr/lib/libgcc_s.so; do
    test -e "$sysroot/$f" || { echo "missing $sysroot/$f" >&2; exit 1; }
done
for f in libdl.a libpthread.a librt.a libm.a libutil.a libxnet.a libcrypt.a libresolv.a; do
    test -e "$sysroot/usr/lib/$f" || { echo "missing $sysroot/usr/lib/$f" >&2; exit 1; }
done

target_dir=$(realpath -m "${CARGO_TARGET_DIR:-$repo/drivers/a5vk/target}")
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
export PKG_CONFIG_ALLOW_CROSS=1
CARGO_ENCODED_RUSTFLAGS=$(printf '%s\037' \
    '-Ctarget-feature=-crt-static' \
    "-Lnative=$sysroot/usr/lib" "-Lnative=$sysroot/lib" \
    "-Clink-arg=-rpath-link=$sysroot/usr/lib" "-Clink-arg=-rpath-link=$sysroot/lib" \
    '-Clink-arg=--dynamic-linker=/lib/ld-musl-aarch64.so.1')
CARGO_ENCODED_RUSTFLAGS=${CARGO_ENCODED_RUSTFLAGS%?}
if [ -n "$gcc_dir" ]; then
    CARGO_ENCODED_RUSTFLAGS="$CARGO_ENCODED_RUSTFLAGS$(printf '\037')-Lnative=$gcc_dir"
fi
export CARGO_ENCODED_RUSTFLAGS

if "$icd_only"; then
    (cd "$repo/drivers/a5vk" && CARGO_TARGET_DIR="$target_dir" \
        cargo build --release --target aarch64-unknown-linux-musl --locked)
else
    # A complete deployment package uses only the audited, locked dependency
    # sources. Vendoring is done offline from Cargo's verified local cache.
    vendor_dir="$target_dir/a5vk-vendor"
    (cd "$repo/drivers/a5vk" &&
        cargo audit --no-fetch --file Cargo.lock &&
        cargo deny --offline --locked check licenses &&
        cargo vendor --offline --locked "$vendor_dir" >/dev/null &&
        CARGO_TARGET_DIR="$target_dir" cargo build --release \
            --target aarch64-unknown-linux-musl --frozen \
            --config 'source.crates-io.replace-with="a5vk-vendor"' \
            --config "source.a5vk-vendor.directory=\"$vendor_dir\"")
    # Pure-std isolated compiler worker (#71): zero crates.io dependencies.
    # Executables need link-self-contained=yes so rust-lld links musl Scrt1.o.
    worker_rustflags=$(printf '%s\037' \
        '-Ctarget-feature=-crt-static' \
        '-Clink-self-contained=yes' \
        "-Lnative=$sysroot/usr/lib" "-Lnative=$sysroot/lib" \
        "-Clink-arg=-rpath-link=$sysroot/usr/lib" "-Clink-arg=-rpath-link=$sysroot/lib" \
        '-Clink-arg=--dynamic-linker=/lib/ld-musl-aarch64.so.1')
    worker_rustflags=${worker_rustflags%?}
    if [ -n "$gcc_dir" ]; then
        worker_rustflags="$worker_rustflags$(printf '\037')-Lnative=$gcc_dir"
    fi
    (cd "$here/compiler-worker" &&
        CARGO_ENCODED_RUSTFLAGS="$worker_rustflags" \
        CARGO_TARGET_DIR="$target_dir" cargo build --release \
            --target aarch64-unknown-linux-musl --frozen --offline)
fi

icd="$target_dir/aarch64-unknown-linux-musl/release/liba5vk.so"
worker="$target_dir/aarch64-unknown-linux-musl/release/a5vk-compiler-worker"
if "$icd_only"; then
    echo "built $icd"
    exit 0
fi

# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"
stage=$(mktemp -d "$here/.runtime-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM
cp "$icd" "$stage/libvulkan_a5vk.so"
cp "$shim" "$stage/liba5vk_compiler.so"
cp "$worker" "$stage/a5vk-compiler-worker"
cp "$here/a5vk_icd.aarch64.json" "$stage/"
verify_elf "$stage/libvulkan_a5vk.so" vk_icdGetInstanceProcAddr
verify_elf "$stage/liba5vk_compiler.so" a5vk_compile_spirv
verify_exec_elf "$stage/a5vk-compiler-worker"
abi=$(sed -n 's/^pub const ABI_VERSION: u32 = \([0-9][0-9]*\);$/\1/p' "$repo/drivers/a5vk/src/compiler.rs")
test -n "$abi" || { echo "could not determine compiler ABI" >&2; exit 1; }
verify_elf "$stage/liba5vk_compiler.so" "a5vk_compiler_abi_v$abi"
write_manifest "$stage"
verify_manifest "$stage"
set_runtime_permissions "$stage"

# After an exchange the staging path contains the old runtime. Leave it in
# place on interruption so a complete previous package is recoverable.
trap - EXIT HUP INT TERM
publish_runtime "$stage" "$here/runtime"
echo "built $here/runtime"
