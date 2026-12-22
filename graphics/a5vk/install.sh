#!/bin/sh
# Install or roll back the private a5vk runtime on a mounted XP8 microSD root.
#   graphics/a5vk/install.sh /run/media/.../microsd-root
#   graphics/a5vk/install.sh --rollback /run/media/.../microsd-root PREVIOUS
# Never defaults to / and never touches eMMC or the phone's /usr/lib.
set -eu
rollback=false
if [ "${1:-}" = --rollback ]; then
    rollback=true
    shift
fi
if { "$rollback" && [ "$#" -ne 2 ]; } ||
   { ! "$rollback" && [ "$#" -ne 1 ]; } || [ ! -d "$1" ]; then
    echo "Usage: $0 [--rollback] MOUNTED_SDCARD_ROOT [PREVIOUS]" >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$1" && pwd -P)
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"

test "$root" != / || { echo "refusing host root" >&2; exit 1; }
source=$(findmnt --mountpoint "$root" --evaluate --noheadings --output SOURCE) || {
    echo "expected an explicitly mounted root: $root" >&2; exit 1;
}
test -b "$source" || { echo "expected an explicitly mounted block-device root: $root" >&2; exit 1; }
lsblk --inverse --noheadings --raw --output RM,TRAN "$source" |
    grep -Eq '^1([[:space:]]|$)|[[:space:]](usb|mmc)$' || {
        echo "expected a removable or USB/MMC device: $source" >&2; exit 1;
    }
dest="$root/usr/local/lib/xp8-vulkan"
test "$(realpath -m "$dest")" = "$dest" || { echo "refusing symlinked runtime path: $dest" >&2; exit 1; }
if "$rollback"; then
    case "$2" in
        */*) echo "expected a previous runtime directory basename" >&2; exit 2;;
        xp8-vulkan.previous.*) ;;
        *) echo "expected previous runtime directory name (xp8-vulkan.previous.*)" >&2; exit 2;;
    esac
    previous="${dest%/*}/$2"
    test "$(realpath -m "$previous")" = "$previous" || exit 1
    test -d "$dest" || { echo "missing installed runtime: $dest" >&2; exit 1; }
    verify_manifest "$previous"
    mv -T --exchange --no-copy -- "$previous" "$dest"
    sync -f "${dest%/*}"
    echo "rolled back private ICD; replaced runtime preserved at $previous"
    exit 0
fi

verify_manifest "$here/runtime"
mkdir -p "${dest%/*}"
stage=$(mktemp -d "${dest%/*}/.xp8-vulkan-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM
cp -- "$here/runtime/libvulkan_a5vk.so" "$here/runtime/liba5vk_compiler.so" \
    "$here/runtime/a5vk-compiler-worker" \
    "$here/runtime/a5vk_icd.aarch64.json" "$here/runtime/SHA256SUMS" "$stage/"
verify_manifest "$stage"
set_runtime_permissions "$stage"
sync -f "$stage"
trap - EXIT HUP INT TERM
publish_runtime "$stage" "$dest"
sync -f "${dest%/*}"
echo "installed private ICD at $dest on microSD root $root"
