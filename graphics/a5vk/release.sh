#!/bin/sh
# Pack the built runtime into a release archive.
#   graphics/a5vk/release.sh VERSION OUT_DIR
# Run graphics/a5vk/build.sh first. The archive holds the driver, the
# compiler shim, the compiler worker, the ICD manifest, their SHA256SUMS and
# the Iced shell launcher files and the on-phone installer. A .sha256 file is
# written beside it.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 VERSION OUT_DIR" >&2
    exit 2
fi
case "$1" in
    *[!A-Za-z0-9._-]*|'') echo "unexpected version: $1" >&2; exit 2;;
esac
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"
verify_manifest "$here/runtime"
mkdir -p -- "$2"
out=$(CDPATH='' cd -- "$2" && pwd)
name="a5vk-runtime-$1-aarch64-musl"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM
mkdir "$stage/$name" "$stage/$name/shell"
cp -- "$here/runtime/libvulkan_a5vk.so" "$here/runtime/liba5vk_compiler.so" \
    "$here/runtime/a5vk-compiler-worker" "$here/runtime/a5vk_icd.aarch64.json" \
    "$here/runtime/SHA256SUMS" "$stage/$name/"
cp -- "$here/iced-vulkan-test.sh" "$here/iced-vulkan-default.conf" \
    "$here/iced-tiny-skia-fallback.sh" "$stage/$name/shell/"
cp -- "$here/install-phone.sh" "$here/runtime-common.sh" "$stage/$name/"
chmod 0755 "$stage/$name/install-phone.sh"
printf '%s\n' "$1" > "$stage/$name/VERSION"
verify_manifest "$stage/$name"
write_package_manifest "$stage/$name"
verify_package_manifest "$stage/$name"
# Fixed order, owner and times so the same inputs give the same archive.
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2000-01-01 00:00:00Z' \
    -C "$stage" -cf - "$name" | gzip -n > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
cat "$out/$name.tar.gz.sha256"
