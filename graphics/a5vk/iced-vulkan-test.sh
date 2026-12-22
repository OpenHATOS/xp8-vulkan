#!/bin/sh
# Temporary qualification launcher for the XP8 Iced application only.
# The session's fallback application retains the original renderer variables.
set -eu
unset VK_DRIVER_FILES VK_ADD_DRIVER_FILES
export ICED_BACKEND=wgpu
export WGPU_BACKEND=vulkan
export VK_ICD_FILENAMES=/usr/local/lib/xp8-vulkan/a5vk_icd.aarch64.json
export A5VK_COMPILER_LIB=/usr/local/lib/xp8-vulkan/liba5vk_compiler.so
# The three tested cache options bring the Iced idle CPU gap below 1 pp.
# Allow an explicit value of 0 for baseline measurements.
export A5VK_CACHE_DRAW_BOS="${A5VK_CACHE_DRAW_BOS:-1}"
export A5VK_CACHE_DRAW_MAPPINGS="${A5VK_CACHE_DRAW_MAPPINGS:-1}"
export A5VK_REUSE_UBO_MAPPINGS="${A5VK_REUSE_UBO_MAPPINGS:-1}"
exec "${XP8_VULKAN_TEST_BIN:-/usr/local/bin/xp8-shell-iced}" "$@"
