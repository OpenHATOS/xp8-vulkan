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
# --shell keeps a copy of each shell file it replaces with different
# content, as <file>.previous.<id>. A rollback restores the runtime only,
# not those files.
#
# If a run is cut off between the two renames, no runtime is installed and
# the old one is complete under its xp8-vulkan.previous.<id> name. Run the
# install again, or --rollback with that name.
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

previous_names() {
    for d in "$parent"/xp8-vulkan.previous.*; do
        [ -d "$d" ] && printf ' %s' "${d##*/}"
    done
    return 0
}

# One run at a time. A lock left by a killed run must be removed by hand.
lock=$parent/.xp8-vulkan-lock
take_lock() {
    mkdir -p -- "$parent"
    mkdir -- "$lock" 2>/dev/null || {
        echo "another install or rollback holds $lock; refusing." >&2
        echo "If none is running, remove that empty directory and run again." >&2
        exit 1
    }
    trap 'rmdir -- "$lock" 2>/dev/null || :' EXIT
    trap 'exit 1' HUP INT TERM
}

# swap NEW OLD_NAME: make NEW the live runtime. The live runtime, if any,
# is kept under OLD_NAME. Signals are held off so the two renames are not
# separated by a dropped connection. Sets $result.
swap() {
    trap '' HUP INT TERM
    if [ -d "$dest" ]; then
        [ ! -e "$2" ] || { echo "unexpected existing path: $2" >&2; exit 1; }
        mv -T -- "$dest" "$2"
        if ! mv -T -- "$1" "$dest"; then
            mv -T -- "$2" "$dest" ||
                echo "could not restore the runtime; it is complete at $2" >&2
            echo "failed; see above" >&2
            exit 1
        fi
        result="$3 $2"
    else
        mv -T -- "$1" "$dest"
        others=$(previous_names)
        if [ -n "$others" ]; then
            result="no runtime was installed; existing previous directories:$others"
        elif [ "$mode" = rollback ]; then
            result="no runtime was installed"
        else
            result="no previous runtime"
        fi
    fi
    sync
    trap 'exit 1' HUP INT TERM
}

# A running application keeps the driver that it loaded. That driver refuses a
# compiler with another ABI, so it can become unable to make pipelines.
print_restart_note() {
    echo "Restart each application that uses the driver, also the shell session (xp8-session.service)."
    echo "Until then, a running application keeps the old driver and can fail to make new pipelines."
}

if [ "$mode" = rollback ]; then
    check_dest
    previous=$parent/$name
    if [ -L "$previous" ] || [ ! -d "$previous" ]; then
        echo "no such previous runtime: $previous" >&2
        exit 1
    fi
    if "$verify_previous"; then
        verify_manifest "$previous" || {
            echo "refusing: $previous fails its checksums." >&2
            echo "Check its files against your own records, then use --rollback-unverified." >&2
            exit 1
        }
    else
        for file in libvulkan_a5vk.so liba5vk_compiler.so a5vk_icd.aarch64.json; do
            if [ ! -s "$previous/$file" ] || [ -L "$previous/$file" ]; then
                echo "refusing: $previous has no usable $file" >&2
                exit 1
            fi
        done
    fi
    take_lock
    replaced=$(mktemp -u "$parent/xp8-vulkan.previous.XXXXXX")
    swap "$previous" "$replaced" "replaced runtime preserved at"
    echo "rolled back to $(version_of "$dest"); $result"
    print_restart_note
    exit 0
fi

# Check everything before anything on the phone changes.
verify_package_manifest "$here"
verify_manifest "$here"
[ -s "$here/VERSION" ] || { echo "missing VERSION in $here" >&2; exit 1; }
version=$(head -n 1 "$here/VERSION")
if "$shell"; then
    for file in iced-vulkan-test.sh iced-tiny-skia-fallback.sh iced-vulkan-default.conf; do
        if [ ! -s "$here/shell/$file" ] || [ -L "$here/shell/$file" ]; then
            echo "missing or empty shell file: $here/shell/$file" >&2
            exit 1
        fi
    done
    sh -n "$here/shell/iced-vulkan-test.sh"
    sh -n "$here/shell/iced-tiny-skia-fallback.sh"
fi
check_dest
replaces=false
[ ! -d "$dest" ] || replaces=true
take_lock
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
id=${stage##*.}
swap "$stage" "$parent/xp8-vulkan.previous.$id" "previous runtime preserved at"
# Printed before the shell files are touched, so the name is on record even
# if a later step fails.
echo "installed $version; $result"

# install_file SOURCE DEST MODE: write beside the destination, then rename.
# A destination with different content is kept as DEST.previous.<id>.
install_file() {
    mkdir -p -- "${2%/*}"
    if [ -e "$2" ] && cmp -s -- "$1" "$2"; then
        chmod "$3" "$2"
        return 0
    fi
    if [ -e "$2" ] || [ -L "$2" ]; then
        mv -- "$2" "$2.previous.$id"
        echo "kept $2.previous.$id"
    fi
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
    echo "installed shell launcher files"
fi
if "$replaces"; then print_restart_note; fi
