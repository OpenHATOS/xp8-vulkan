#!/bin/sh
# Host-only tests for install-phone.sh. Every case uses its own XP8_ROOT
# under a temporary directory; nothing outside it is written.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
trap 'exit 1' HUP INT TERM
lib=usr/local/lib

fail() { echo "FAIL: $*" >&2; exit 1; }
expect_status() {
    want=$1
    shift
    got=0
    "$@" >"$temp/out" 2>&1 || got=$?
    [ "$got" = "$want" ] || { cat "$temp/out" >&2; fail "expected exit $want, got $got: $*"; }
}

# make_package DIR ICD_CONTENT VERSION: an unpacked release archive.
make_package() {
    mkdir -p "$1/shell"
    printf '%s\n' "$2" > "$1/libvulkan_a5vk.so"
    printf '%s\n' shim > "$1/liba5vk_compiler.so"
    printf '%s\n' worker > "$1/a5vk-compiler-worker"
    cp "$here/a5vk_icd.aarch64.json" "$1/"
    write_manifest "$1"
    printf '%s\n' "$3" > "$1/VERSION"
    cp "$here/install-phone.sh" "$here/runtime-common.sh" "$1/"
    cp "$here/iced-vulkan-test.sh" "$here/iced-vulkan-default.conf" \
        "$here/iced-tiny-skia-fallback.sh" "$1/shell/"
    write_package_manifest "$1"
}
previous_dirs() { find "$1/$lib" -maxdepth 1 -name 'xp8-vulkan.previous.*' | sort; }

make_package "$temp/pkg-old" old 0.0.1
make_package "$temp/pkg-new" new 0.0.2

# install_fresh
root=$temp/fresh
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
grep -q 'installed 0.0.2; no previous runtime' "$temp/out" || fail "install_fresh message"
if grep -q 'Restart each application' "$temp/out"; then fail "restart note without a replaced runtime"; fi
verify_manifest "$root/$lib/xp8-vulkan"
[ "$(stat -c %a "$root/$lib/xp8-vulkan/libvulkan_a5vk.so")" = 755 ] || fail "icd mode"
[ "$(stat -c %a "$root/$lib/xp8-vulkan/liba5vk_compiler.so")" = 755 ] || fail "shim mode"
[ "$(stat -c %a "$root/$lib/xp8-vulkan/a5vk-compiler-worker")" = 755 ] || fail "worker mode"
[ "$(stat -c %a "$root/$lib/xp8-vulkan/a5vk_icd.aarch64.json")" = 644 ] || fail "json mode"
grep -qx 0.0.2 "$root/$lib/xp8-vulkan/VERSION" || fail "VERSION not installed"
[ ! -e "$root/usr/local/bin/xp8-shell-iced-vulkan" ] || fail "shell files installed without --shell"

# install_over_existing
root=$temp/over
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
grep -q 'installed 0.0.2; previous runtime preserved at ' "$temp/out" || fail "install_over message"
grep -q 'Restart each application' "$temp/out" || fail "install_over restart note"
grep -qx new "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "live icd is not new"
[ "$(previous_dirs "$root" | wc -l)" = 1 ] || fail "expected one previous directory"
prev=$(previous_dirs "$root")
grep -qx old "$prev/libvulkan_a5vk.so" || fail "previous icd is not old"
verify_manifest "$prev"

# install_over_unmanifested: a hand-installed runtime with extra files.
root=$temp/unman
mkdir -p "$root/$lib/xp8-vulkan"
printf '%s\n' hand > "$root/$lib/xp8-vulkan/libvulkan_a5vk.so"
printf '%s\n' keep > "$root/$lib/xp8-vulkan/libvulkan_a5vk.so.m46"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
prev=$(previous_dirs "$root")
grep -qx hand "$prev/libvulkan_a5vk.so" || fail "unmanifested runtime not preserved"
grep -qx keep "$prev/libvulkan_a5vk.so.m46" || fail "rollback copy not preserved"
verify_manifest "$root/$lib/xp8-vulkan"

# refuses_bad_package
root=$temp/bad
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
cp -r "$temp/pkg-new" "$temp/pkg-bad"
printf '%s\n' tampered > "$temp/pkg-bad/libvulkan_a5vk.so"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-bad/install-phone.sh"
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "live runtime changed by a bad package"
[ -z "$(previous_dirs "$root")" ] || fail "bad package left a previous directory"

# refuses_host: without XP8_ROOT this machine is not the phone.
if [ "$(uname -m)" != aarch64 ] || [ ! -e /lib/ld-musl-aarch64.so.1 ]; then
    expect_status 1 env -u XP8_ROOT sh "$temp/pkg-new/install-phone.sh"
    grep -q 'not the phone' "$temp/out" || fail "refuses_host message"
fi

# symlinked destination is refused
root=$temp/link
mkdir -p "$root/$lib" "$temp/elsewhere"
ln -s "$temp/elsewhere" "$root/$lib/xp8-vulkan"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"

# recovers_interrupted: the live name is missing, a previous directory and a
# stale stage directory are left from an interrupted run.
root=$temp/interrupted
mkdir -p "$root/$lib/xp8-vulkan.previous.AAAAAA" "$root/$lib/.xp8-vulkan-stage.BBBBBB"
printf '%s\n' older > "$root/$lib/xp8-vulkan.previous.AAAAAA/libvulkan_a5vk.so"
printf '%s\n' partial > "$root/$lib/.xp8-vulkan-stage.BBBBBB/libvulkan_a5vk.so"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
verify_manifest "$root/$lib/xp8-vulkan"
grep -qx older "$root/$lib/xp8-vulkan.previous.AAAAAA/libvulkan_a5vk.so" || fail "previous directory lost"
grep -qx partial "$root/$lib/.xp8-vulkan-stage.BBBBBB/libvulkan_a5vk.so" || fail "stale stage directory deleted"

# rollback_ok
root=$temp/rollback
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
name=$(basename "$(previous_dirs "$root")")
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback "$name"
grep -q 'rolled back to 0.0.1; replaced runtime preserved at ' "$temp/out" || fail "rollback message"
grep -q 'Restart each application' "$temp/out" || fail "rollback restart note"
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "rollback did not restore old"
[ "$(previous_dirs "$root" | wc -l)" = 1 ] || fail "rollback should leave one previous directory"
grep -qx new "$(previous_dirs "$root")/libvulkan_a5vk.so" || fail "replaced runtime not preserved"

# rollback_refuses_corrupt, bad names, and the explicit unverified form
root=$temp/rollback-bad
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
name=$(basename "$(previous_dirs "$root")")
printf '%s\n' rot > "$root/$lib/$name/liba5vk_compiler.so"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback "$name"
grep -qx new "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "live runtime changed by refused rollback"
expect_status 2 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback "../$name"
expect_status 2 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback other-directory
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback xp8-vulkan.previous.missing
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback-unverified "$name"
grep -qx rot "$root/$lib/xp8-vulkan/liba5vk_compiler.so" || fail "unverified rollback did not swap"

# shell_files
root=$temp/shell
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --shell
[ "$(stat -c %a "$root/usr/local/bin/xp8-shell-iced-vulkan")" = 755 ] || fail "launcher mode"
[ "$(stat -c %a "$root/usr/local/bin/xp8-shell-iced-tiny-skia")" = 755 ] || fail "fallback mode"
dropin=$root/etc/systemd/system/xp8-session.service.d/91-vulkan-default.conf
[ "$(stat -c %a "$dropin")" = 644 ] || fail "drop-in mode"
cmp "$here/iced-vulkan-test.sh" "$root/usr/local/bin/xp8-shell-iced-vulkan" || fail "launcher content"
cmp "$here/iced-vulkan-default.conf" "$dropin" || fail "drop-in content"

# interrupted between the two renames: no live runtime, a complete previous
# directory. Rollback must repair it, and an install must name what exists.
root=$temp/gap
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
mv "$root/$lib/xp8-vulkan" "$root/$lib/xp8-vulkan.previous.GAPGAP"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback xp8-vulkan.previous.GAPGAP
grep -q 'rolled back to 0.0.1; no runtime was installed' "$temp/out" || fail "gap rollback message"
[ ! -e "$root/$lib/xp8-vulkan.previous.GAPGAP" ] || fail "gap rollback left the previous name"
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "gap rollback did not restore"
mv "$root/$lib/xp8-vulkan" "$root/$lib/xp8-vulkan.previous.GAPGAP"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
grep -q 'no runtime was installed; existing previous directories:' "$temp/out" || fail "gap install message"
grep -q 'xp8-vulkan.previous.GAPGAP' "$temp/out" || fail "gap install does not name the previous directory"

# a second run is refused while a lock is held, and changes nothing
root=$temp/locked
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
mkdir "$root/$lib/.xp8-vulkan-lock"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
grep -q 'another install' "$temp/out" || fail "lock message"
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "locked run changed the runtime"
[ -d "$root/$lib/.xp8-vulkan-lock" ] || fail "locked run removed a lock it did not take"
rmdir "$root/$lib/.xp8-vulkan-lock"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
[ ! -e "$root/$lib/.xp8-vulkan-lock" ] || fail "lock not released"

# a damaged file outside the four runtime files is refused before any change
root=$temp/pkgsum
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-old/install-phone.sh"
cp -r "$temp/pkg-new" "$temp/pkg-emptyshell"
: > "$temp/pkg-emptyshell/shell/iced-vulkan-test.sh"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-emptyshell/install-phone.sh" --shell
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "runtime swapped despite a damaged shell file"
[ ! -e "$root/usr/local/bin/xp8-shell-iced-vulkan" ] || fail "damaged launcher installed"
cp -r "$temp/pkg-new" "$temp/pkg-noshell"
rm "$temp/pkg-noshell/shell/iced-tiny-skia-fallback.sh"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-noshell/install-phone.sh" --shell
grep -qx old "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "runtime swapped despite a missing shell file"
cp -r "$temp/pkg-new" "$temp/pkg-nomanifest"
rm "$temp/pkg-nomanifest/PACKAGE.SHA256SUMS"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-nomanifest/install-phone.sh"

# --shell keeps a copy of a launcher it replaces with different content
root=$temp/shellbackup
mkdir -p "$root/usr/local/bin"
printf '%s\n' 'local edit' > "$root/usr/local/bin/xp8-shell-iced-vulkan"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --shell
backup=$(find "$root/usr/local/bin" -name 'xp8-shell-iced-vulkan.previous.*')
[ -n "$backup" ] || fail "replaced launcher was not kept"
grep -qx 'local edit' "$backup" || fail "launcher backup content"
grep -q "kept $backup" "$temp/out" || fail "launcher backup not reported"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --shell
[ "$(find "$root/usr/local/bin" -name 'xp8-shell-iced-vulkan.previous.*' | wc -l)" = 1 ] ||
    fail "an unchanged launcher was backed up again"

# an unverified rollback still needs the files a driver cannot work without
root=$temp/rollback-empty
mkdir "$root"
expect_status 0 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh"
mkdir "$root/$lib/xp8-vulkan.previous.EMPTY1"
expect_status 1 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback-unverified xp8-vulkan.previous.EMPTY1
grep -qx new "$root/$lib/xp8-vulkan/libvulkan_a5vk.so" || fail "live runtime replaced by an empty directory"

# usage
expect_status 2 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --bogus
expect_status 2 env XP8_ROOT="$root" sh "$temp/pkg-new/install-phone.sh" --rollback

echo "phone installer tests passed"
