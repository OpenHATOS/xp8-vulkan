#!/bin/sh
# Explicit software-renderer fallback for the Iced session.
set -eu
unset WGPU_BACKEND VK_ICD_FILENAMES VK_DRIVER_FILES VK_ADD_DRIVER_FILES
unset A5VK_COMPILER_LIB A5VK_COMPILER_WORKER XP8_ICED_FRAME_LOG A5VK_DEBUG
export ICED_BACKEND=tiny-skia
exec "${XP8_VULKAN_TEST_BIN:-/usr/local/bin/xp8-shell-iced}" "$@"
