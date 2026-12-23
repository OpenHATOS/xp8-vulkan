#!/bin/sh
# Build the pinned Mesa NIR/ir3 compiler shim.
#   compiler-shim/build.sh [MESA_SRC] [MESA_BUILD] [OUT_DIR] [CC]
# The Mesa build directory must already be configured for the target
# architecture (native host for tests, or an AArch64 musl cross build for the
# phone).  The script uses the generated include flags from that build.
# For a cross build set A5VK_CROSS_FLAGS, e.g.
#   A5VK_CROSS_FLAGS="--target=aarch64-linux-musl --sysroot=... -fuse-ld=lld"
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mesa_src=${1:-${MESA_SRC:-$HOME/devtmp/xp8800/mesa-src/mesa-26.3.1}}
mesa_build=${2:-${MESA_BUILD:-$HOME/devtmp/xp8800/mesa-build}}
out=${3:-$here/out}
cc=${4:-${CC:-cc}}
cross_flags=${A5VK_CROSS_FLAGS:-}

test -f "$mesa_build/build.ninja" || {
    echo "missing Mesa build.ninja at $mesa_build" >&2
    exit 1
}

# A5xx uses bindful UBO pointers. Mesa 26.3.1 drops the pointer allocation
# for loads inside conditional control flow; apply the pinned fix before
# building the static compiler archives. Existing patched trees are accepted.
# Buffer texture-size queries have no LOD and need GETBUF for large buffers.
# A fine derivative is a pair of instructions that can finish in either order.
for mesa_patch in "$here/mesa-26.3.1-ir3-conditional-ubo.patch" \
    "$here/mesa-26.3.1-ir3-texel-buffer-size.patch" \
    "$here/mesa-26.3.1-ir3-fine-derivatives.patch"; do
    if git -C "$mesa_src" apply --no-index --reverse --check "$mesa_patch" 2>/dev/null; then
        :
    else
        git -C "$mesa_src" apply --no-index "$mesa_patch"
    fi
done
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)

lib_names="
src/freedreno/ir3/libfreedreno_ir3.a
src/freedreno/isa/libir3encode.a
src/util/libmesa_util.a
src/util/libmesa_util_simd.a
src/util/blake3/libblake3.a
src/c11/impl/libmesa_util_c11.a
src/compiler/spirv/libvtn.a
src/compiler/nir/libnir.a
src/compiler/libcompiler.a
src/freedreno/common/libfreedreno_common.a
src/freedreno/isa/libir3decode.a
src/compiler/isaspec/libisaspec.a
"
# x86-only cache helper archives are absent from an AArch64 cross build.
for extra in src/util/libmesa_util_clflush.a src/util/libmesa_util_clflushopt.a; do
    if [ -f "$mesa_build/$extra" ]; then
        lib_names="$lib_names
$extra"
    fi
done

# Ensure the generated headers and static compiler libraries exist.
sort -u > "$out/.ninja-targets" <<TARGETS
src/freedreno/registers/adreno/a5xx.xml.h
$lib_names
TARGETS
# Split lines into ninja arguments.
set --
while IFS= read -r target; do
    [ -n "$target" ] && set -- "$@" "$target"
done < "$out/.ninja-targets"
ninja -C "$mesa_build" "$@" >/dev/null

cd "$mesa_build"
args=$(awk '
    /build .*spirv_to_nir\.c\.o:/ { found=1; next }
    found && /^ ARGS =/ { sub(/^ ARGS = /, ""); print; exit }
' build.ninja)
test -n "$args" || { echo "could not find Mesa compiler flags" >&2; exit 1; }
eval "set -- $args"

# Add the freedreno include roots the shim needs.
"$cc" $cross_flags "$@" -fPIC -fvisibility=default \
    -I"$mesa_src/src/freedreno" -I"$mesa_build/src/freedreno" \
    -I"$mesa_src/src/freedreno/ir3" -I"$mesa_build/src/freedreno/ir3" \
    -I"$mesa_src/src/freedreno/common" -I"$mesa_build/src/freedreno/common" \
    -I"$mesa_src/src/freedreno/registers" \
    -I"$mesa_build/src/freedreno/registers" \
    -I"$mesa_src/src/freedreno/registers/adreno" \
    -I"$mesa_build/src/freedreno/registers/adreno" \
    -I"$here" -c "$here/a5vk_compiler.c" -o "$out/a5vk_compiler.o"

lib_paths=""
while IFS= read -r target; do
    case "$target" in
        *.a) lib_paths="$lib_paths $mesa_build/$target" ;;
    esac
done < "$out/.ninja-targets"

unwind=$(awk '
    /"name": "libunwind"/ { found=1 }
    found && /"value":/ { gsub(/.*"value": "|".*/, ""); print; exit }
' "$mesa_build/meson-info/intro-buildoptions.json")
extra_libs="-lz -pthread -lm -lzstd -ldrm"
if [ "$unwind" != "disabled" ]; then
    extra_libs="$extra_libs -lunwind"
fi

# shellcheck disable=SC2086
"$cc" $cross_flags -shared -o "$out/liba5vk_compiler.so" "$out/a5vk_compiler.o" \
    -Wl,--start-group $lib_paths -Wl,--end-group $extra_libs
rm -f "$out/a5vk_compiler.o" "$out/.ninja-targets"
echo "built $out/liba5vk_compiler.so"
