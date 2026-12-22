#!/bin/sh
# Install the a5vk runtime from an unpacked release archive. Run it on the
# phone, from the directory the archive unpacked to:
#   sh install-phone.sh                      install the runtime
#   sh install-phone.sh --shell              also install the Iced shell
#                                            launcher, fallback and drop-in
#   sh install-phone.sh --rollback NAME      swap a previous runtime back
#   sh install-phone.sh --rollback-unverified NAME
#                                            the same, for a previous runtime
#                                            that has no valid SHA256SUMS
# NAME is a directory name of the form xp8-vulkan.previous.<id>, as printed
# by an earlier install.
#
# The runtime directory is replaced as a whole by two renames. The replaced
# directory is kept and never deleted. The script does not restart the
# session; restart xp8-session.service yourself when ready.
#
# Written for BusyBox sh: no GNU-only options.
# XP8_ROOT is prefixed to every destination path. It exists for tests.
set -eu

usage() {
    echo "Usage: $0 [--shell] | --rollback NAME | --rollback-unverified NAME" >&2
    exit 2
}

mode=install
shell=false
verify_previous=true
name=
case "${1:-}" in
    '') [ "$#" -eq 0 ] || usage;;
    --shell) [ "$#" -eq 1 ] || usage; shell=true;;
    --rollback) [ "$#" -eq 2 ] || usage; mode=rollback; name=$2;;
    --rollback-unverified)
        [ "$#" -eq 2 ] || usage; mode=rollback; verify_previous=false; name=$2;;
    *) usage;;
esac
if [ "$mode" = rollback ]; then
    case "$name" in
        */*|'') echo "expected a directory name, not a path: $name" >&2; exit 2;;
        xp8-vulkan.previous.?*) ;;
        *) echo "expected a name of the form xp8-vulkan.previous.<id>: $name" >&2; exit 2;;
    esac
fi

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=graphics/a5vk/runtime-common.sh
. "$here/runtime-common.sh"

root=${XP8_ROOT:-}
if [ -z "$root" ]; then
    if [ "$(uname -m)" != aarch64 ] || [ ! -e /lib/ld-musl-aarch64.so.1 ]; then
        echo "this machine is not the phone (expected AArch64 with musl); refusing" >&2
        exit 1
    fi
else
    root=$(CDPATH='' cd -- "$root" && pwd -P)
    [ "$root" != / ] || { echo "refusing XP8_ROOT=/" >&2; exit 1; }
fi
parent=$root/usr/local/lib
dest=$parent/xp8-vulkan

check_dest() {
    if [ -L "$dest" ] || { [ -e "$dest" ] && [ ! -d "$dest" ]; }; then
        echo "refusing symlinked or non-directory runtime path: $dest" >&2
        exit 1
    fi
}

version_of() {
    if [ -f "$1/VERSION" ]; then
        head -n 1 "$1/VERSION"
    else
        echo "an unversioned runtime"
    fi
}

if [ "$mode" = rollback ]; then
    check_dest
    previous=$parent/$name
    if [ -L "$previous" ] || [ ! -d "$previous" ]; then
        echo "no such previous runtime: $previous" >&2
        exit 1
    fi
    [ -d "$dest" ] || { echo "missing installed runtime: $dest" >&2; exit 1; }
    if "$verify_previous"; then
        verify_manifest "$previous" || {
            echo "refusing: $previous fails its checksums." >&2
            echo "Check its files against the trust ledger, then use --rollback-unverified." >&2
            exit 1
        }
    fi
    replaced=$(mktemp -u "$parent/xp8-vulkan.previous.XXXXXX")
    mv -- "$dest" "$replaced"
    if ! mv -- "$previous" "$dest"; then
        mv -- "$replaced" "$dest"
        echo "rollback failed; the installed runtime is unchanged" >&2
        exit 1
    fi
    sync
    echo "rolled back to $(version_of "$dest"); replaced runtime preserved at $replaced"
    exit 0
fi

verify_manifest "$here"
[ -s "$here/VERSION" ] || { echo "missing VERSION in $here" >&2; exit 1; }
version=$(head -n 1 "$here/VERSION")
check_dest
mkdir -p -- "$parent"
stage=$(mktemp -d "$parent/.xp8-vulkan-stage.XXXXXX")
# From here on the stage directory is left in place on any failure, so an
# interrupted run never deletes a complete tree.
cp -- "$here/libvulkan_a5vk.so" "$here/liba5vk_compiler.so" \
    "$here/a5vk-compiler-worker" "$here/a5vk_icd.aarch64.json" \
    "$here/SHA256SUMS" "$here/VERSION" "$stage/"
verify_manifest "$stage"
set_runtime_permissions "$stage"
chmod 0644 "$stage/VERSION"
sync

if [ -d "$dest" ]; then
    previous=$parent/xp8-vulkan.previous.${stage##*.}
    [ ! -e "$previous" ] || { echo "unexpected existing path: $previous" >&2; exit 1; }
    mv -- "$dest" "$previous"
    if ! mv -- "$stage" "$dest"; then
        mv -- "$previous" "$dest"
        echo "install failed; the installed runtime is unchanged" >&2
        exit 1
    fi
    result="previous runtime preserved at $previous"
else
    mv -- "$stage" "$dest"
    result="no previous runtime"
fi
sync

# install_file SOURCE DEST MODE: write beside the destination, then rename.
install_file() {
    mkdir -p -- "${2%/*}"
    cp -- "$1" "$2.new"
    chmod "$3" "$2.new"
    mv -- "$2.new" "$2"
}
if "$shell"; then
    install_file "$here/shell/iced-vulkan-test.sh" \
        "$root/usr/local/bin/xp8-shell-iced-vulkan" 0755
    install_file "$here/shell/iced-tiny-skia-fallback.sh" \
        "$root/usr/local/bin/xp8-shell-iced-tiny-skia" 0755
    install_file "$here/shell/iced-vulkan-default.conf" \
        "$root/etc/systemd/system/xp8-session.service.d/91-vulkan-default.conf" 0644
    sync
    if [ -z "$root" ]; then
        systemctl daemon-reload
    fi
fi
echo "installed $version; $result"
