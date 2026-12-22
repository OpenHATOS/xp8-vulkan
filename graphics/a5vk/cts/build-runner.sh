#!/bin/sh
# Cross-build deqp-runner for the phone (AArch64 musl, static).
#   graphics/a5vk/cts/build-runner.sh SYSROOT NEW_BUILD_DIR
# SYSROOT comes from graphics/a5vk/ci/sysroot.sh; the zstd C code needs its
# headers. Set A5VK_RUNNER_TARGET=native to build for the host instead.
#
# The release's lock file has crates with known advisories (cargo audit,
# 2026-12-21: crossbeam-epoch, mio, serde_json, zstd-safe, zstd-sys). They are
# about Windows pipes, WebAssembly, pointer formatting, and hostile JSON or
# zstd input. This is a test tool that reads only our own files. It is not
# part of a release.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 SYSROOT NEW_BUILD_DIR" >&2
    exit 2
fi
version=0.24.0
expected=06bc5432359b2150cde819f2e324995c1ce3b29ce060af9d5cb9526d1481f5e2
sysroot=$(CDPATH='' cd -- "$1" && pwd)
mkdir -- "$2"
work=$(CDPATH='' cd -- "$2" && pwd)
curl -fsSL --retry 3 -o "$work/deqp-runner.crate" \
    "https://static.crates.io/crates/deqp-runner/deqp-runner-$version.crate"
printf '%s  %s\n' "$expected" "$work/deqp-runner.crate" | sha256sum -c -
tar --no-same-owner --no-same-permissions -xzf "$work/deqp-runner.crate" -C "$work"
cd "$work/deqp-runner-$version"
if [ "${A5VK_RUNNER_TARGET:-}" = native ]; then
    CARGO_TARGET_DIR="$work/target" cargo build --release --locked --bin deqp-runner
    built="$work/target/release/deqp-runner"
else
    target=aarch64-unknown-linux-musl
    export CC_aarch64_unknown_linux_musl=clang
    export AR_aarch64_unknown_linux_musl=llvm-ar
    export CFLAGS_aarch64_unknown_linux_musl="--target=aarch64-alpine-linux-musl --sysroot=$sysroot"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
    CARGO_TARGET_DIR="$work/target" cargo build --release --locked --bin deqp-runner --target "$target"
    built="$work/target/$target/release/deqp-runner"
fi
cp -- "$built" "$work/deqp-runner"
sha256sum "$work/deqp-runner"
