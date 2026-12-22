#!/bin/sh
# Run a command on the phone and stop it at the first GPU fault.
#   run-guarded.sh OUT_DIR BUDGET_SECONDS COMMAND [ARG...]
# deqp-runner continues after a GPU hang, and a GPU reset can also stop the
# compositor. This script stops the whole process group when the kernel logs a
# new GPU fault, when a device core dump appears, or when the time is used up.
# OUT_DIR/guard-status then has one line:
#   completed RC | kernel-fault | devcoredump | kernel-log-lost | budget |
#   refused: REASON
# Only BusyBox tools are needed.
set -u
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 OUT_DIR BUDGET_SECONDS COMMAND [ARG...]" >&2
    exit 2
fi
out=$1
budget=$2
shift 2
dumps=${A5VK_DEVCOREDUMP_DIR:-/sys/class/devcoredump}
mkdir -p -- "$out" || exit 2

finish() {
    # Rename, so that the host never reads a partial line.
    printf '%s\n' "$1" > "$out/guard-status.tmp"
    mv -- "$out/guard-status.tmp" "$out/guard-status"
    exit 0
}

# Kernel lines later than the last line at the start.
first=$(dmesg) || finish "refused: cannot read the kernel log"
last=$(printf '%s\n' "$first" | sed -n 's/^\[ *\([0-9][0-9.]*\)\].*/\1/p' | tail -n 1)
new_kernel_lines() {
    log=$(dmesg) || return 1
    printf '%s\n' "$log" | awk -v last="${last:-0}" '
        match($0, /^\[ *[0-9.]+\]/) {
            stamp = substr($0, 2, RLENGTH - 2)
            if (stamp + 0 > last + 0) print
        }'
}

have_dump() {
    for dump in "$dumps"/devcd*/data; do
        [ -e "$dump" ] && return 0
    done
    return 1
}

copy_dumps() {
    for dump in "$dumps"/devcd*/data; do
        [ -e "$dump" ] || continue
        name=${dump%/data}
        cat "$dump" > "$out/devcoredump-${name##*/}"
    done
}

fault_state() {
    if have_dump; then
        echo devcoredump
    elif ! lines=$(new_kernel_lines); then
        echo kernel-log-lost
    elif printf '%s\n' "$lines" | grep -Eiq 'gpu fault|hangcheck|smmu.*fault|iommu.*fault'; then
        echo kernel-fault
    fi
}

stop_group() {
    kill -TERM "-$child" 2>/dev/null
    sleep 1
    kill -KILL "-$child" 2>/dev/null
    wait "$child" 2>/dev/null
}

if have_dump; then
    finish "refused: a device core dump is already present in $dumps"
fi

# setsid makes the command the leader of its own process group.
setsid "$@" > "$out/runner.log" 2>&1 < /dev/null &
child=$!
trap 'stop_group; exit 1' HUP INT TERM

elapsed=0
state=
while kill -0 "$child" 2>/dev/null; do
    state=$(fault_state)
    if [ -z "$state" ] && [ "$elapsed" -ge "$budget" ]; then
        state=budget
    fi
    [ -z "$state" ] || break
    sleep 1
    elapsed=$((elapsed + 1))
done

if [ -n "$state" ]; then
    stop_group
    rc=stopped
else
    wait "$child"
    rc=$?
    # If the runner itself failed, deqp-vk can still be there.
    stop_group
    state=$(fault_state)
fi
if [ -n "$state" ] && [ "$state" != budget ]; then
    # The kernel writes the core dump a moment after the log line.
    sleep 2
    now=$(fault_state)
    state=${now:-$state}
fi
copy_dumps
new_kernel_lines > "$out/kernel-log"
finish "${state:-completed $rc}"
