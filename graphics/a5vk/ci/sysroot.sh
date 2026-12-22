#!/bin/sh
# Create an Alpine AArch64 musl development sysroot for cross builds.
#   graphics/a5vk/ci/sysroot.sh NEW_SYSROOT_DIR
# Runs apk inside an x86_64 Alpine container. Packages come from the
# official Alpine repositories and apk checks their signatures against the
# AArch64 keys shipped in the container's alpine-keys package.
# Set A5VK_CONTAINER to docker or podman (default: docker).
# Set A5VK_ALPINE_BRANCH to pin a release branch (default: edge, which the
# phone image follows).
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 NEW_SYSROOT_DIR" >&2
    exit 2
fi
runner=${A5VK_CONTAINER:-docker}
branch=${A5VK_ALPINE_BRANCH:-edge}
case "$branch" in
    edge|v[0-9]*.[0-9]*) ;;
    *) echo "unexpected Alpine branch: $branch" >&2; exit 2;;
esac
mkdir -- "$1"
dest=$(CDPATH='' cd -- "$1" && pwd)
# Rootless podman already maps the container's root to the calling user.
owner=$(id -u):$(id -g)
case "$runner" in *podman*) owner=0:0;; esac
"$runner" run --rm -v "$dest:/sysroot:Z" "docker.io/library/alpine:$branch" sh -euc '
    test -d /usr/share/apk/keys/aarch64
    apk add --no-cache --no-scripts --initdb --arch aarch64 --root /sysroot \
        --keys-dir /usr/share/apk/keys/aarch64 \
        -X "https://dl-cdn.alpinelinux.org/alpine/'"$branch"'/main" \
        -X "https://dl-cdn.alpinelinux.org/alpine/'"$branch"'/community" \
        alpine-release musl-dev gcc libstdc++-dev linux-headers zlib-dev \
        zstd-dev libdrm-dev expat-dev libffi-dev
    cat /sysroot/etc/alpine-release
    chown -R '"$owner"' /sysroot
'
for f in usr/lib/Scrt1.o usr/lib/libc.so usr/lib/libgcc_s.so usr/lib/libstdc++.so; do
    test -e "$dest/$f" || { echo "sysroot is missing $f" >&2; exit 1; }
done
echo "sysroot ready: $dest"
