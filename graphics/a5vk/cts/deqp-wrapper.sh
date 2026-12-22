#!/bin/sh
# Started by deqp-runner in place of deqp-vk (path in A5VK_DEQP_VK).
# - Removes --deqp-log-flush=disable, so that after a GPU hang the QPA log
#   still names the last case.
# - Makes the kernel stop this process first, not the shell session, when
#   memory is short.
# exec keeps the process ID, so a deqp-runner timeout stops deqp-vk itself.
for arg; do
    shift
    [ "$arg" = --deqp-log-flush=disable ] || set -- "$@" "$arg"
done
{ echo 1000 > "/proc/$$/oom_score_adj"; } 2>/dev/null
exec "$A5VK_DEQP_VK" "$@"
