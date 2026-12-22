#!/bin/sh
# Cross-build a fresh Mesa 26.3.1 AArch64 musl compiler shim on the host.
# Requires a verified Alpine AArch64 development sysroot and native Meson,
# Ninja, clang/lld, llvm-ar/strip, Mako, PyYAML, packaging, Bison and Flex.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 MESA_26_3_1_ARCHIVE AARCH64_SYSROOT NEW_BUILD_DIR" >&2
    exit 2
fi
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
archive=$(realpath "$1")
sysroot=$(realpath "$2")
destination=$3
expected=4e4e438eac7b840a9383988cbb7c08dad8041da544b9319fc26d319fa7348961
printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -

# The Alpine sysroot supplies libstdc++, compiler runtime and startup objects.
# Allow a toolchain path override for sysroots that have multiple GCC versions.
if [ -n "${A5VK_GCC_INSTALL_DIR:-}" ]; then
    gcc_dir=$(realpath "$A5VK_GCC_INSTALL_DIR")
else
    set -- "$sysroot"/usr/lib/gcc/aarch64-alpine-linux-musl/*
    if [ "$#" -ne 1 ] || [ ! -d "$1" ]; then
        echo "set A5VK_GCC_INSTALL_DIR to the target GCC installation" >&2
        exit 1
    fi
    gcc_dir=$1
fi
work=$(realpath -m "$destination")
case "$sysroot$gcc_dir$work" in
    *[[:space:]]*|*"'"*|*\\*) echo "use paths without whitespace, apostrophes or backslashes for the cross build" >&2; exit 1;;
esac
mkdir -- "$work"
tar --no-same-owner --no-same-permissions -xJf "$archive" -C "$work"

cat > "$work/cross.ini" <<EOF
[binaries]
c = ['clang', '--target=aarch64-alpine-linux-musl', '--sysroot=$sysroot', '--gcc-install-dir=$gcc_dir']
cpp = ['clang++', '--target=aarch64-alpine-linux-musl', '--sysroot=$sysroot', '--gcc-install-dir=$gcc_dir', '-stdlib=libstdc++']
c_ld = 'lld'
cpp_ld = 'lld'
ar = 'llvm-ar'
strip = 'llvm-strip'
pkg-config = 'pkg-config'
[host_machine]
system = 'linux'
cpu_family = 'aarch64'
cpu = 'aarch64'
endian = 'little'
[properties]
sys_root = '$sysroot'
pkg_config_libdir = ['$sysroot/usr/lib/pkgconfig', '$sysroot/usr/share/pkgconfig']
needs_exe_wrapper = true
EOF

meson setup "$work/mesa-cross" "$work/mesa-26.3.1" \
    --cross-file "$work/cross.ini" --wrap-mode=nodownload \
    -Dbuildtype=release -Dgallium-drivers=freedreno '-Dvulkan-drivers=[]' \
    '-Dplatforms=[]' -Dglx=disabled -Degl=disabled -Dgbm=disabled \
    -Dllvm=disabled -Dfreedreno-kmds=msm -Dlibunwind=disabled \
    -Dvalgrind=disabled -Dgallium-va=disabled -Dgles1=disabled -Dgles2=disabled
export A5VK_CROSS_FLAGS="--target=aarch64-alpine-linux-musl --sysroot=$sysroot --gcc-install-dir=$gcc_dir -fuse-ld=lld"
"$here/build.sh" "$work/mesa-26.3.1" "$work/mesa-cross" "$work/shim" clang
readelf -d "$work/shim/liba5vk_compiler.so"
sha256sum "$work/shim/liba5vk_compiler.so"
