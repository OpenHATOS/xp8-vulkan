//! The panic boundaries in the release profile:
//!
//!   cargo run --release --features panic-injection --example panic_unwind
//!
//! With `panic = "abort"` the first injected panic ends this program. A test
//! cannot check that, because Cargo builds every test with unwinding.

use a5vk::icd::testing::{device_without_gpu, panic_in, panic_on_queue_thread, panic_with_the_lock_held};
use a5vk::icd::vk_icdGetInstanceProcAddr;
use ash::vk;
use std::ffi::CStr;
use std::ptr::null;

/// The command from the table that the loader gets.
fn command<F: Copy>(name: &CStr) -> F {
    // SAFETY: a live name; `F` is the pointer type of that command.
    let function = unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), name.as_ptr()) }.unwrap();
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of_val(&function));
    unsafe { std::mem::transmute_copy(&function) }
}

fn create_buffer(device: vk::Device) -> vk::Result {
    let info = vk::BufferCreateInfo::default().size(64);
    let mut buffer = vk::Buffer::null();
    let create = command::<vk::PFN_vkCreateBuffer>(c"vkCreateBuffer");
    unsafe { create(device, &info, null(), &mut buffer) }
}

/// The device is lost, refuses work and can still be destroyed.
fn check_lost_and_destroy(device: vk::Device) {
    let wait = command::<vk::PFN_vkDeviceWaitIdle>(c"vkDeviceWaitIdle");
    assert_eq!(unsafe { wait(device) }, vk::Result::ERROR_DEVICE_LOST);
    assert_eq!(create_buffer(device), vk::Result::ERROR_UNKNOWN);
    unsafe { command::<vk::PFN_vkDestroyDevice>(c"vkDestroyDevice")(device, null()) };
}

fn main() {
    // A panic in a command.
    let device = device_without_gpu();
    panic_in("vkCreateBuffer");
    assert_eq!(create_buffer(device), vk::Result::ERROR_UNKNOWN);
    check_lost_and_destroy(device);

    // A panic with the device lock held.
    let device = device_without_gpu();
    panic_with_the_lock_held();
    assert_eq!(create_buffer(device), vk::Result::ERROR_UNKNOWN);
    check_lost_and_destroy(device);

    // A panic on a queue thread.
    let device = device_without_gpu();
    let mut fence = vk::Fence::null();
    let info = vk::FenceCreateInfo::default();
    let create = command::<vk::PFN_vkCreateFence>(c"vkCreateFence");
    assert_eq!(unsafe { create(device, &info, null(), &mut fence) }, vk::Result::SUCCESS);
    panic_on_queue_thread(device);
    let wait = command::<vk::PFN_vkWaitForFences>(c"vkWaitForFences");
    assert_eq!(unsafe { wait(device, 1, &fence, vk::TRUE, u64::MAX) }, vk::Result::ERROR_DEVICE_LOST);
    check_lost_and_destroy(device);

    println!("panic boundaries work in this profile");
}
