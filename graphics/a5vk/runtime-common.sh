# shellcheck shell=sh
# Shared runtime packaging helpers for the Fedora build/install host.

write_manifest() (
    cd "$1" || exit 1
    sha256sum libvulkan_a5vk.so liba5vk_compiler.so a5vk-compiler-worker a5vk_icd.aarch64.json > SHA256SUMS
)

verify_manifest() (
    cd "$1" || exit 1
    for file in libvulkan_a5vk.so liba5vk_compiler.so a5vk-compiler-worker a5vk_icd.aarch64.json SHA256SUMS; do
        if [ ! -f "$file" ] || [ ! -s "$file" ] || [ -L "$file" ]; then
            echo "missing, empty or non-regular runtime file: $PWD/$file" >&2
            exit 1
        fi
    done
    # Compare against an independently generated manifest for exactly the
    # expected files. Never follow arbitrary filenames from an input manifest.
    expected=$(sha256sum libvulkan_a5vk.so liba5vk_compiler.so a5vk-compiler-worker a5vk_icd.aarch64.json) || exit 1
    printf '%s\n' "$expected" |
        cmp - SHA256SUMS || { echo "invalid runtime manifest: $PWD" >&2; exit 1; }
)

set_runtime_permissions() (
    cd "$1" || exit 1
    chmod 0755 . libvulkan_a5vk.so liba5vk_compiler.so a5vk-compiler-worker
    chmod 0644 a5vk_icd.aarch64.json SHA256SUMS
)

verify_elf() (
    export LC_ALL=C
    readelf -h "$1" | grep -Eq 'Machine:[[:space:]]+AArch64$' || {
        echo "expected AArch64 ELF: $1" >&2; exit 1;
    }
    readelf -h "$1" | grep -Eq 'Type:[[:space:]]+DYN ' || {
        echo "expected shared object: $1" >&2; exit 1;
    }
    readelf --dyn-syms --wide "$1" | awk -v symbol="$2" '
        $7 != "UND" && $8 == symbol { found=1 }
        END { exit !found }
    ' || { echo "missing exported symbol $2 in $1" >&2; exit 1; }
)

verify_exec_elf() (
    export LC_ALL=C
    readelf -h "$1" | grep -Eq 'Machine:[[:space:]]+AArch64$' || {
        echo "expected AArch64 ELF executable: $1" >&2; exit 1;
    }
    readelf -h "$1" | grep -Eq 'Type:[[:space:]]+(DYN|EXEC) ' || {
        echo "expected executable/PIE ELF: $1" >&2; exit 1;
    }
    readelf -h "$1" | grep -Eq 'Entry point address:[[:space:]]+0x0$' && {
        echo "missing ELF entry point (_start) in $1" >&2; exit 1;
    }
    readelf -l "$1" | grep -Fq '/lib/ld-musl-aarch64.so.1' || {
        echo "expected AArch64 musl dynamic linker in $1" >&2; exit 1;
    }
)

publish_runtime() (
    stage=$1
    dest=$2
    if [ -L "$dest" ] || { [ -e "$dest" ] && [ ! -d "$dest" ]; }; then
        echo "refusing non-directory runtime destination: $dest" >&2
        exit 1
    fi
    if [ -d "$dest" ]; then
        # GNU coreutils on Fedora uses renameat2(RENAME_EXCHANGE). Both paths
        # remain valid across an interruption; never fall back to a copy.
        mv -T --exchange --no-copy -- "$stage" "$dest" || exit 1
        backup="$dest.previous.${stage##*.}"
        mv -T --update=none-fail --no-copy -- "$stage" "$backup" || exit 1
        echo "previous runtime preserved at $backup"
    else
        mv -T --no-copy -- "$stage" "$dest" || exit 1
    fi
)
