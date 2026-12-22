//! Probe what wgpu sees through the private a5vk Vulkan ICD.
//! Run with:
//!   VK_ICD_FILENAMES=/usr/local/lib/xp8-vulkan/a5vk_icd.aarch64.json \
//!   WGPU_BACKEND=vulkan /usr/local/bin/xp8-vkprobe

fn main() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
    println!("adapters: {}", adapters.len());
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        println!("adapter[{index}]: {info:?}");
        let features = adapter.features();
        println!("features: {}", features.to_string());
        let limits = adapter.limits();
        println!("limits: {limits:?}");
        println!("downlevel: {:?}", adapter.get_downlevel_capabilities());
    }
    if adapters.is_empty() {
        eprintln!("no Vulkan adapters");
        std::process::exit(1);
    }
}
