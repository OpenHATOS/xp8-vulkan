//! `a5vk-rs`: a Rust Vulkan ICD for the Qualcomm Adreno 508 on mainline
//! `drm/msm`.
//!
//! Public Rust modules exist for host-side tests and the build/test harness;
//! the Vulkan loader entry points are the `#[no_mangle]` exports in
//! [`icd`].

#![allow(non_snake_case, non_camel_case_types)]

pub mod a5xx;
pub mod blit2d;
mod boundary;
pub mod buffer_copy;
#[cfg(test)]
mod capability_audit;
mod clear;
mod clear_shaders;
pub mod compiler;
pub mod compute;
pub mod core_queries;
mod descriptor_set;
pub mod descriptor_template;
pub mod diagnostics;
mod entrypoints;
mod events;
pub mod features;
mod gpu_time;
pub mod graphics;
pub mod icd;
pub mod memory;
pub mod msm;
pub mod pipeline_cache;
pub mod pm4;
pub mod query_pool;
mod queue;
pub mod settings;
pub mod sync;
pub mod trace;
pub mod transfer;
pub mod wayland;
pub mod wsi;
