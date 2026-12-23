#!/bin/sh
# Run the shader compiler tests of the driver on the packaged AArch64 shim,
# in the test process and through the packaged worker. Before that, check that
# the release profile catches a panic in an AArch64 musl build.
#   graphics/a5vk/test-compiler-qemu.sh SYSROOT RUNTIME_DIR
# RUNTIME_DIR has the files that build.sh made. This needs QEMU user
# emulation. It does not need a GPU or the kernel's binfmt support.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 SYSROOT RUNTIME_DIR" >&2
    exit 2
fi
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
sysroot=$(CDPATH='' cd -- "$1" && pwd)
runtime=$(CDPATH='' cd -- "$2" && pwd)
qemu=$(command -v qemu-aarch64-static || command -v qemu-aarch64) || {
    echo "QEMU user emulation for AArch64 is not installed" >&2
    exit 1
}
shim=$runtime/liba5vk_compiler.so
worker=$runtime/a5vk-compiler-worker
for file in "$shim" "$worker"; do
    test -f "$file" || { echo "missing $file" >&2; exit 1; }
done
gcc_lib=$(find "$sysroot/usr/lib/gcc" -name libgcc.a | head -n 1)
test -n "$gcc_lib" || { echo "the sysroot has no libgcc.a" >&2; exit 1; }

# Without this path the guest can find libraries of the host.
libraries=$sysroot/usr/lib:$sysroot/lib
target=aarch64-unknown-linux-musl
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
CARGO_ENCODED_RUSTFLAGS=$(printf '%s\037' \
    '-Ctarget-feature=-crt-static' \
    '-Clink-self-contained=yes' \
    "-Lnative=$sysroot/usr/lib" "-Lnative=$sysroot/lib" \
    "-Clink-arg=-rpath-link=$sysroot/usr/lib" "-Clink-arg=-rpath-link=$sysroot/lib" \
    '-Clink-arg=--dynamic-linker=/lib/ld-musl-aarch64.so.1')"-Lnative=$(dirname -- "$gcc_lib")"
export CARGO_ENCODED_RUSTFLAGS

temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
trap 'exit 1' HUP INT TERM
cat > "$temp/worker" <<WRAPPER
#!/bin/sh
echo run >> '$temp/worker-runs'
exec '$qemu' -L '$sysroot' -E 'LD_LIBRARY_PATH=$libraries' '$worker' "\$@"
WRAPPER
chmod 755 "$temp/worker"
: > "$temp/worker-runs"

run_tests() {
    (cd "$here/../../drivers/a5vk" &&
        CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$qemu -L $sysroot -E LD_LIBRARY_PATH=$libraries" \
        A5VK_COMPILER_LIB="$shim" A5VK_COMPILER_TIMEOUT_MS=120000 \
        cargo test --locked --target "$target" --test compiler_bridge)
}

# Unwinding uses libgcc_s of the sysroot, as in the shipped library. This fails
# if the panic ends the program.
echo "== panic boundaries in the release profile"
(cd "$here/../../drivers/a5vk" &&
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$qemu -L $sysroot -E LD_LIBRARY_PATH=$libraries" \
    cargo run --release --locked --target "$target" \
        --features panic-injection --example panic_unwind)

echo "== shim in the test process"
A5VK_COMPILER_WORKER='' run_tests
test ! -s "$temp/worker-runs" || { echo "the worker ran in process mode" >&2; exit 1; }
echo "== shim in the worker"
A5VK_COMPILER_WORKER="$temp/worker" run_tests
# The tests must not pass because the driver ignored the worker.
test -s "$temp/worker-runs" || { echo "the worker did not run" >&2; exit 1; }
echo "worker runs: $(wc -l < "$temp/worker-runs")"
