#!/bin/sh
# Host-only regression tests for runtime packaging; no device access needed.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
trap 'exit 1' HUP INT TERM

expect_failure() {
    if "$@"; then
        echo "unexpected success: $*" >&2
        exit 1
    fi
}

make_fixture() {
    mkdir "$1"
    printf '%s\n' "$2" > "$1/libvulkan_a5vk.so"
    printf '%s\n' shim > "$1/liba5vk_compiler.so"
    printf '%s\n' worker > "$1/a5vk-compiler-worker"
    cp "$here/a5vk_icd.aarch64.json" "$1/"
    write_manifest "$1"
}

make_fixture "$temp/stage.first" old
verify_manifest "$temp/stage.first"
set_runtime_permissions "$temp/stage.first"
test "$(stat -c %a "$temp/stage.first/libvulkan_a5vk.so")" = 755
test "$(stat -c %a "$temp/stage.first/a5vk-compiler-worker")" = 755
test "$(stat -c %a "$temp/stage.first/SHA256SUMS")" = 644
publish_runtime "$temp/stage.first" "$temp/runtime"
verify_manifest "$temp/runtime"
make_fixture "$temp/stage.second" new
publish_runtime "$temp/stage.second" "$temp/runtime"
verify_manifest "$temp/runtime"
verify_manifest "$temp/runtime.previous.second"
grep -qx new "$temp/runtime/libvulkan_a5vk.so"
grep -qx old "$temp/runtime.previous.second/libvulkan_a5vk.so"

mv -T --exchange --no-copy "$temp/runtime" "$temp/runtime.previous.second"
verify_manifest "$temp/runtime"
grep -qx old "$temp/runtime/libvulkan_a5vk.so"

make_fixture "$temp/bad" invalid
rm "$temp/bad/liba5vk_compiler.so"
expect_failure verify_manifest "$temp/bad"
printf '%s\n' corrupt > "$temp/bad/liba5vk_compiler.so"
expect_failure verify_manifest "$temp/bad"
printf '%s\n' shim > "$temp/bad/liba5vk_compiler.so"
printf '%s\n' 'garbage' >> "$temp/bad/SHA256SUMS"
expect_failure verify_manifest "$temp/bad"
rm "$temp/bad/liba5vk_compiler.so"
mkdir "$temp/bad/liba5vk_compiler.so"
expect_failure verify_manifest "$temp/bad"
rm -rf "$temp/bad/liba5vk_compiler.so"
printf '%s\n' shim > "$temp/bad/liba5vk_compiler.so"
rm "$temp/bad/a5vk-compiler-worker"
expect_failure verify_manifest "$temp/bad"
expect_failure verify_exec_elf /bin/sh
verify_manifest "$temp/runtime"

expect_failure env A5VK_COMPILER_SHIM="$temp/missing.so" sh "$here/build.sh"
expect_failure sh "$here/install.sh" /
expect_failure sh "$here/install.sh" "$temp"
sh "$here/test-install-phone.sh"
echo "runtime packaging tests passed"
