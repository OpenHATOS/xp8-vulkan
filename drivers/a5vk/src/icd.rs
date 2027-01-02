//! Minimal Vulkan 1.1 ICD surface for `a5vk-rs`.
//!
//! The real A5xx command processor and shader compiler are layered on top of
//! this skeleton.  This file owns the loader ABI, instance/physical-device
//! queries, device creation, GEM-backed `VkDeviceMemory`, and buffers.

use crate::trace;
use crate::entrypoints::{Extension, ALIASES, DEVICE_EXTENSIONS, INSTANCE_EXTENSIONS};
use crate::settings;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use ash::vk;
use ash::vk::Handle as _;

use crate::buffer_copy;
use crate::clear;
use crate::compiler::{self, compile_spirv_specialized, BindingKind, RawBindingMap, Stage};
use crate::compute::{
    self,
    UboData,
    emit_compute_with_descriptors, emit_compute_with_descriptors_and_border, ComputeJob,
    SsboBinding, StorageImageBinding, StorageImageFormat, UboUpload,
};
use crate::diagnostics;
use crate::gpu_time;
use crate::graphics::{
    batch_completion_seqno, COMPLETION_SEQNO,
    emit_graphics_completion, emit_graphics_with_query, emit_graphics_with_query_and_border,
    standard_border_color_table, BlendEquation, BlendState, BoundVertexBuffer, ColorFormat, ColorOutput, ColorTarget,
    Coverage, DepthBias, MAX_COLOR_TARGETS,
    DepthFormat, DepthState, DepthTarget, DrawParameters, GraphicsJob, StencilFaceState,
    StencilState, IndexType, IndexedDraw, Scissor, VertexAttribute, VertexBinding, VertexFormat,
    Viewport,
};
use crate::memory::{IovaAllocator, IovaLease, MappedRange};
use crate::sync::{BatchSemaphores, SyncState};
use crate::queue::{Lane, QueueExecutor};
use crate::pipeline_cache::PipelineCaches;
use crate::descriptor_set::{
    BufferBinding, Descriptor, DescriptorLayout, DescriptorSet, Encoded, EncodedBuffer, EncodedTexelView,
    EncodedTexture, ImageBinding, LayoutBinding,
};
use crate::descriptor_template::{DecodedDescriptorPayload, DecodedDescriptorWrite, DescriptorUpdateTemplate, DescriptorUpdateTemplates};
use crate::msm::{
    DrmMsmGemSubmitBo, DrmMsmGemSubmitCmd, Gem, MappedGem, MsmDevice, DRM_CLOEXEC, DRM_RDWR,
    MSM_BO_WC, MSM_PREP_NOSYNC, MSM_PREP_READ, MSM_PREP_WRITE, MSM_SUBMIT_BO_READ,
    MSM_SUBMIT_BO_WRITE, MSM_SUBMIT_CMD_BUF,
};
use crate::pm4::{private_memory_bytes, Pm4Builder};
use crate::transfer::{
    self, BlitFilter, CacheAction, HazardTracker, ImageBlitRegion, ImageCopyRegion, ImageGeometry,
    ImageImageCopy, LayoutTracker, SubresourceRange, TransferError,
};
use crate::wayland::{
    DmaBufFormat, WaylandApi, WaylandError, WaylandTarget, WlDisplay, WlImage, WlImageKind, WlProxy,
};
use crate::boundary::{self, boundary, guarded, FirstArgument, Guarded};
use crate::wsi::{self, SwapchainConfig, SwapchainState, WsiError};

pub const ICD_LOADER_MAGIC: usize = 0x01cd_c0de;
const API_VERSION: u32 = vk::API_VERSION_1_1;
const VENDOR_QUALCOMM: u32 = 0x5143;
const DEVICE_A508: u32 = 0x0508;
const ATTACHMENT_SAMPLE_COUNTS: vk::SampleCountFlags = vk::SampleCountFlags::from_raw(0b111);

const EXT_KHR_WAYLAND_SURFACE: &CStr = c"VK_KHR_wayland_surface";

#[repr(C)]
struct Instance {
    // Vulkan loader dispatch slot.  The loader overwrites this after
    // vkCreateInstance; never read it back as our own state.
    loader: usize,
    _api_version: u32,
    wayland_surface: bool,
    physical: Mutex<Option<Box<PhysicalDevice>>>,
}

#[repr(C)]
struct PhysicalDevice {
    loader: usize,
    info: crate::msm::MsmInfo,
    path: PathBuf,
}

#[repr(C)]
struct Queue {
    loader: usize,
    device: *mut Device,
    family: u32,
    index: u32,
}

#[repr(C)]
struct Device {
    loader: usize,
    state: Arc<Mutex<DeviceState>>,
    sync: Arc<SyncState>,
    executor: QueueExecutor,
    queue: Box<Queue>,
    /// Names from `DEVICE_EXTENSIONS` that the application enabled.
    extensions: Vec<&'static str>,
    /// The application enabled the `timelineSemaphore` feature.
    timeline_semaphores: bool,
    /// Destroyed buffers that are still in `DeviceState::buffers`. The submission
    /// thread holds the device lock while it executes a command buffer, and the
    /// destruction of a buffer must not wait for that. The next
    /// `vkCreateBuffer` removes them; a handle has one use, so the delay is safe.
    destroyed_buffers: Mutex<Vec<u64>>,
    /// Layouts of the allocated descriptor sets with dynamic buffers. To bind a
    /// set needs only this. An application does it for each draw, and must not
    /// wait for the submission thread each time. Lock `state` before this.
    dynamic_sets: Mutex<HashMap<u64, Arc<DescriptorLayout>>>,
}

/// Refuse all later use of the device, and wake every waiter.
fn lose_device(state: &Mutex<DeviceState>, sync: &SyncState, stage: &str, detail: &str) {
    sync.mark_lost_by_panic();
    // Reports the loss and wakes the waiters on the queue.
    let _ = state.lock_state().mark_device_lost(stage, detail);
}

impl FirstArgument for vk::Instance {}
impl FirstArgument for vk::PhysicalDevice {}

macro_rules! device_of {
    ($($handle:ty: $find:expr),*) => {$(
        impl FirstArgument for $handle {
            unsafe fn lost_by_panic(self) -> bool {
                let find: fn($handle) -> Option<&'static Device> = $find;
                find(self).is_some_and(|device| device.sync.lost_by_panic())
            }

            unsafe fn lose(self, command: &'static str) {
                let find: fn($handle) -> Option<&'static Device> = $find;
                if let Some(device) = find(self) {
                    lose_device(&device.state, &device.sync, command, "a panic in the driver");
                }
            }
        }
    )*};
}

device_of!(
    vk::Device: device_from_handle,
    vk::Queue: |queue| queue_from_handle(queue).and_then(|queue| unsafe { queue.device.as_ref() }),
    vk::CommandBuffer: |command_buffer| command_buffer_from_handle(command_buffer)
        .and_then(|command_buffer| unsafe { command_buffer.device.as_ref() })
);

/// The only way to take the device lock.
trait StateLock {
    fn lock_state(&self) -> MutexGuard<'_, DeviceState>;
}

impl StateLock for Mutex<DeviceState> {
    fn lock_state(&self) -> MutexGuard<'_, DeviceState> {
        let locked = match self.try_lock() {
            Ok(guard) => Ok(guard),
            Err(std::sync::TryLockError::Poisoned(poison)) => Err(poison),
            Err(std::sync::TryLockError::WouldBlock) => {
                let _span = trace::span("vk:lock_wait");
                LOCK_WAITERS.fetch_add(1, Ordering::SeqCst);
                let locked = self.lock();
                LOCK_WAITERS.fetch_sub(1, Ordering::SeqCst);
                LOCK_HANDOVERS.fetch_add(1, Ordering::SeqCst);
                locked
            }
        };
        let guard = locked.unwrap_or_else(|poison| {
            // A panic left the state half done. The device is lost, and only
            // teardown may use the state from now on.
            self.clear_poison();
            let mut state = poison.into_inner();
            state.sync.mark_lost_by_panic();
            let _ = state.mark_device_lost("device state", "a panic with the lock held");
            state
        });
        #[cfg(any(test, feature = "panic-injection"))]
        crate::boundary::inject::hit(crate::boundary::inject::LOCK_HELD);
        guard
    }
}

/// Threads that wait for a device lock, and the waits that have ended. They
/// count for all devices: more than one is rare, and costs only a short pause.
static LOCK_WAITERS: AtomicUsize = AtomicUsize::new(0);
static LOCK_HANDOVERS: AtomicUsize = AtomicUsize::new(0);

/// The longest time that `yield_to_waiters` gives a waiter to take the lock.
const HANDOVER_LIMIT: Duration = Duration::from_micros(200);

/// Let a thread that waits for the device lock have it now. The execution of a
/// command buffer takes many milliseconds, and the application needs the lock
/// to record the next one. The mutex is not fair: without the pause, this
/// thread would take the lock again before the waiter wakes.
///
/// Call it only between two commands. The application cannot change what a
/// pending command buffer uses, and only the queue thread uses the draw batch
/// and the hazard state.
fn yield_to_waiters<'a>(
    lock: &'a Mutex<DeviceState>,
    state: MutexGuard<'a, DeviceState>,
) -> MutexGuard<'a, DeviceState> {
    if LOCK_WAITERS.load(Ordering::SeqCst) == 0 {
        return state;
    }
    let handovers = LOCK_HANDOVERS.load(Ordering::SeqCst);
    drop(state);
    let start = Instant::now();
    while LOCK_HANDOVERS.load(Ordering::SeqCst) == handovers && start.elapsed() < HANDOVER_LIMIT {
        std::thread::yield_now();
    }
    lock.lock_state()
}

struct DeviceState {
    msm: Arc<MsmDevice>,
    robust_buffer_access: bool,
    _info: crate::msm::MsmInfo,
    iova: Arc<Mutex<IovaAllocator>>,
    buffers: HashMap<u64, Buffer>,
    buffer_views: HashMap<u64, BufferView>,
    images: HashMap<u64, Image>,
    image_views: HashMap<u64, ImageView>,
    render_passes: HashMap<u64, RenderPass>,
    framebuffers: HashMap<u64, Framebuffer>,
    sync: Arc<SyncState>,
    executor: QueueExecutor,
    pipeline_caches: PipelineCaches,
    query_pools: HashMap<u64, crate::query_pool::QueryPool>,
    /// Currently active occlusion query `(pool_id, query_index, accumulated_samples)`.
    active_occlusion_query: Option<(u64, u32, u64)>,
    descriptor_templates: DescriptorUpdateTemplates,
    samplers: HashMap<u64, Sampler>,
    memories: HashMap<u64, Memory>,
    shader_modules: HashMap<u64, Vec<u8>>,
    descriptor_layouts: HashMap<u64, Arc<DescriptorLayout>>,
    pipeline_layouts: HashMap<u64, PipelineLayout>,
    descriptor_pools: HashMap<u64, DescriptorPool>,
    descriptor_sets: HashMap<u64, DescriptorSet>,
    pipelines: HashMap<u64, ComputePipeline>,
    graphics_pipelines: HashMap<u64, Arc<GraphicsPipeline>>,
    /// Internal full-target pipelines (one per clear colour) that clear 8-bit
    /// colour attachments on the GPU, and the shared vertex shader.
    clear_pipelines: HashMap<(ClearPipelineKey, u32), u64>,
    clear_vs: Option<Arc<PipelineShader>>,
    depth_upload_vs: Option<Arc<PipelineShader>>,
    depth_upload_fs: Option<Arc<PipelineShader>>,
    depth_readback_cs: Option<Arc<PipelineShader>>,
    buffer_copy_cs: Option<Arc<PipelineShader>>,
    command_pools: HashMap<u64, CommandPool>,
    swapchains: HashMap<u64, Swapchain>,
    control: Option<Control>,
    border_color: Option<(Gem, u64)>,
    draw_commands: Option<Arc<DrawScratch>>,
    draw_batch: DrawBatch,
    /// Batches that the GPU has completed, with buffers for the next ones.
    idle_batches: Vec<DrawBatch>,
    /// Batches that the completion thread waits for.
    running_batches: usize,
    /// The last submit without a wait. The CPU must not use memory that the
    /// GPU can use before this fence.
    unwaited_fence: Option<u32>,
    /// The current draw may set `draw_yielded` and return, to let the caller
    /// flush the batch without the device lock. The caller then repeats it.
    draw_can_yield: bool,
    draw_yielded: bool,
    gpu_times: Option<Arc<DrawScratch>>,
    current_pass: Option<gpu_time::Pass>,
    passes_traced: u64,
    hazards: HazardTracker,
    lost_reason: Option<String>,
    /// The kernel's fault count for this device after the last wait.
    gpu_faults: u32,
    fault_query_failed: bool,
    next_id: u64,
}

struct Control {
    gem: Gem,
    iova: u64,
    seqno: u32,
}

#[derive(Clone)]
struct PipelineLayout {
    set_layouts: Vec<Arc<DescriptorLayout>>,
    push_ranges: Vec<vk::PushConstantRange>,
}

const PUSH_CONSTANT_BYTES: usize = 128;
/// The UBO with the push constants of a stage. In graphics stages the sizes of
/// the storage buffers follow, because the shader has no other way to get them.
const PUSH_UBO_BYTES: usize = VIEW_INDEX_OFFSET + 4;
/// The view of a multiview draw follows the buffer sizes.
const VIEW_INDEX_OFFSET: usize = PUSH_CONSTANT_BYTES + 4 * STAGE_SSBOS as usize;
/// The views of a multiview subpass. Vulkan asks for 6 or more.
const MAX_VIEWS: u32 = 6;
/// Graphics stages read storage buffers through the UBO slots from this one.
const GRAPHICS_SSBO_BASE: u32 = 17;
const ZERO_PUSH_CONSTANTS: [u8; PUSH_CONSTANT_BYTES] = [0; PUSH_CONSTANT_BYTES];

#[derive(Clone)]
struct PushConstants {
    // Vulkan permits different values for different stages at the same offset.
    bytes: [[u8; PUSH_CONSTANT_BYTES]; 3],
}

impl Default for PushConstants {
    fn default() -> Self {
        Self { bytes: [ZERO_PUSH_CONSTANTS; 3] }
    }
}

const PUSH_STAGES: [vk::ShaderStageFlags; 3] = [
    vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::COMPUTE,
];

impl PushConstants {
    fn write(&mut self, stages: vk::ShaderStageFlags, offset: usize, data: &[u8]) {
        for (index, flag) in PUSH_STAGES.into_iter().enumerate() {
            if stages.contains(flag) {
                self.bytes[index][offset..offset + data.len()].copy_from_slice(data);
            }
        }
    }
}

fn push_binding(slot: u32) -> RawBindingMap {
    RawBindingMap {
        set: compiler::PUSH_CONSTANT_SET, binding: compiler::PUSH_CONSTANT_BINDING,
        flat_slot: slot, kind: BindingKind::Ubo as u32, sampler_slot: 0,
    }
}

/// Tells the compiler that a pipeline is for a multiview subpass, and the UBO
/// that has the view.
fn view_index_binding(slot: u32) -> RawBindingMap {
    RawBindingMap { binding: compiler::VIEW_INDEX_BINDING, ..push_binding(slot) }
}

/// The views in a view mask. Without multiview the mask is 0, and there is one
/// view with index 0.
fn views_of(mask: u32) -> impl Iterator<Item = u32> {
    let mask = mask.max(1);
    (0..32).filter(move |view| mask >> view & 1 != 0)
}

/// The rects of a clear in a subpass. With multiview they apply to each view.
fn view_rects(rects: &[vk::ClearRect], view_mask: u32) -> Vec<vk::ClearRect> {
    if view_mask == 0 {
        return rects.to_vec();
    }
    views_of(view_mask).flat_map(|view| rects.iter().map(move |rect| vk::ClearRect {
        rect: rect.rect, base_array_layer: view, layer_count: 1,
    })).collect()
}

fn is_push_binding(map: &RawBindingMap) -> bool {
    map.set == compiler::PUSH_CONSTANT_SET && map.binding == compiler::PUSH_CONSTANT_BINDING
}


struct DescriptorPool {
    max_sets: u32,
    sets: Vec<u64>,
}

impl DescriptorPool {
    /// Vulkan 1.1 has its own error for a full pool. Applications create
    /// another pool when they get it.
    fn check_room(&self, count: u32) -> Result<(), vk::Result> {
        if self.sets.len() as u64 + u64::from(count) > u64::from(self.max_sets) {
            return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct BoundDescriptorSet {
    set: u64,
    /// Slots and their offsets.
    dynamic_offsets: Vec<(usize, u32)>,
    inline: Option<Arc<DescriptorSet>>,
}

#[derive(Clone, Copy, Debug)]
struct CopyRegion {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

struct BufferView {
    binding: BufferBinding,
    format: vk::Format,
}

#[derive(Clone)]
struct ComputePipeline {
    shader: Arc<PipelineShader>,
    bindings: Vec<DescriptorBinding>,
}

/// The slot of one descriptor. An array has one of these for each element.
#[derive(Clone, Copy, Debug)]
struct DescriptorBinding {
    map: RawBindingMap,
    array_element: u32,
    /// The position in the descriptor set.
    slot: usize,
}

struct ShaderCode {
    gem: Gem,
    iova: u64,
}

/// Compiled code is immutable, so the entire shader blob (including appended
/// constants) can stay in GPU memory for the lifetime of the pipeline.
struct PipelineShader {
    compiled: compiler::CompiledShader,
    code: OnceLock<Arc<ShaderCode>>,
}

impl PipelineShader {
    fn new(compiled: compiler::CompiledShader) -> Arc<Self> {
        Arc::new(Self { compiled, code: OnceLock::new() })
    }

    fn gpu_code(&self, state: &mut DeviceState) -> Result<Arc<ShaderCode>, vk::Result> {
        let cache = settings::get().cache_shader_code;
        if cache {
            if let Some(code) = self.code.get() {
                return Ok(code.clone());
            }
        }
        // Access is serialized by DeviceState. Do not publish a partially
        // uploaded shader, so a failed allocation/upload can be retried.
        let size = (self.compiled.code.len() as u64).saturating_mul(4).max(4);
        let (gem, iova) = alloc_bo(&state.msm.clone(), &state.iova, size, MSM_BO_WC)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        write_gem(&gem, &self.compiled.code)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        let code = Arc::new(ShaderCode { gem, iova });
        if cache {
            return Ok(self.code.get_or_init(|| code.clone()).clone());
        }
        Ok(code)
    }
}

#[derive(Clone, Copy, Default)]
struct StencilDynamicFlags {
    reference: bool,
    compare_mask: bool,
    write_mask: bool,
}

#[derive(Clone, Copy, Default)]
struct DynamicStencilValues {
    reference: [u32; 2],
    compare_mask: [u32; 2],
    write_mask: [u32; 2],
}

impl DynamicStencilValues {
    fn apply(self, mut stencil: StencilState, flags: StencilDynamicFlags) -> StencilState {
        for (index, face) in [&mut stencil.front, &mut stencil.back].into_iter().enumerate() {
            if flags.reference {
                face.reference = self.reference[index];
            }
            if flags.compare_mask {
                face.compare_mask = self.compare_mask[index];
            }
            if flags.write_mask {
                face.write_mask = self.write_mask[index];
            }
        }
        stencil
    }
}

fn set_stencil_faces(values: &mut [u32; 2], face_mask: vk::StencilFaceFlags, value: u32) {
    if face_mask.contains(vk::StencilFaceFlags::FRONT) {
        values[0] = value;
    }
    if face_mask.contains(vk::StencilFaceFlags::BACK) {
        values[1] = value;
    }
}

fn stencil_face_from_vk(face: vk::StencilOpState) -> StencilFaceState {
    StencilFaceState {
        compare: face.compare_op.as_raw() as u32,
        fail: face.fail_op.as_raw() as u32,
        pass: face.pass_op.as_raw() as u32,
        depth_fail: face.depth_fail_op.as_raw() as u32,
        reference: face.reference,
        compare_mask: face.compare_mask,
        write_mask: face.write_mask,
    }
}

struct GraphicsPipeline {
    vs: Arc<PipelineShader>,
    fs: Arc<PipelineShader>,
    vs_bindings: Vec<DescriptorBinding>,
    fs_bindings: Vec<DescriptorBinding>,
    vertex_bindings: Vec<VertexBinding>,
    vertex_attributes: Vec<VertexAttribute>,
    topology: u32,
    primitive_restart: bool,
    cull_front: bool,
    cull_back: bool,
    front_cw: bool,
    /// One for each color attachment of the subpass.
    color_outputs: Vec<ColorOutput>,
    coverage: Coverage,
    blend_constants: [f32; 4],
    depth_state: DepthState,
    stencil_state: StencilState,
    stencil_dynamic: StencilDynamicFlags,
    depth_bias: DepthBias,
    /// `VK_DYNAMIC_STATE_DEPTH_BIAS`: the values come from the command buffer.
    dynamic_depth_bias: bool,
    samples: u32,
    default_viewport: Option<Viewport>,
    default_scissor: Option<Scissor>,
    /// `VK_DYNAMIC_STATE_{VIEWPORT,SCISSOR,BLEND_CONSTANTS}`: the command
    /// buffer's dynamic value is used only for these states; otherwise the
    /// pipeline's static value always wins.
    dynamic_viewport: bool,
    dynamic_scissor: bool,
    dynamic_blend_constants: bool,
    /// Draws have no effect, so they are skipped: with `rasterizerDiscardEnable`,
    /// or when the vertex shader writes no position. The primitives are then
    /// undefined, and a vertex shader has no stores.
    discard: bool,
}

struct CommandPool {
    _queue_family: u32,
    buffers: Vec<u64>,
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        for raw in self.buffers.drain(..) {
            // The pool owns each Box::into_raw handle until an explicit free
            // removes it. Device destruction therefore also frees leftovers.
            unsafe { drop(Box::from_raw(raw as *mut CommandBuffer)); }
        }
    }
}

#[derive(Clone)]
enum DrawKind {
    NonIndexed {
        vertex_count: u32,
        first_vertex: u32,
    },
    Indexed {
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
        index_buffer: u64,
        index_offset: u64,
        index_type: vk::IndexType,
    },
    Indirect {
        buffer: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
        index: Option<BoundIndexBuffer>,
        /// `vkCmdDraw*IndirectCount`: buffer and offset of the u32 draw count;
        /// `draw_count` is then the maximum.
        count: Option<(u64, u64)>,
    },
}

#[derive(Clone)]
struct BoundIndexBuffer {
    buffer: u64,
    offset: u64,
    index_type: vk::IndexType,
}

#[derive(Clone)]
enum CommandOp {
    SetEvent(u64),
    ResetEvent(u64),
    WaitEvents(Vec<u64>),
    Dispatch {
        pipeline: u64,
        sets: Vec<(u32, BoundDescriptorSet)>,
        push_constants: Option<Arc<PushConstants>>,
        grid: [u32; 3],
        base: [u32; 3],
    },
    DispatchIndirect {
        pipeline: u64,
        sets: Vec<(u32, BoundDescriptorSet)>,
        push_constants: Option<Arc<PushConstants>>,
        buffer: u64,
        offset: u64,
    },
    FillBuffer {
        buffer: u64,
        offset: u64,
        size: u64,
        value: u32,
    },
    CopyBuffer {
        src: u64,
        dst: u64,
        regions: Vec<CopyRegion>,
    },
    UpdateBuffer {
        buffer: u64,
        offset: u64,
        data: Vec<u8>,
    },
    CopyBufferToImage {
        buffer: u64,
        image: u64,
        regions: Vec<ImageCopyRegion>,
    },
    CopyImage {
        src: u64,
        dst: u64,
        regions: Vec<ImageImageCopy>,
    },
    CopyImageToBuffer {
        image: u64,
        buffer: u64,
        regions: Vec<ImageCopyRegion>,
    },
    ClearColorImage {
        image: u64,
        color: [u32; 4],
        ranges: Vec<SubresourceRange>,
    },
    ClearAttachmentRects {
        view: Option<u64>,
        attachment: u32,
        aspect: vk::ImageAspectFlags,
        value: [u32; 4],
        rects: Vec<vk::ClearRect>,
    },
    ResolveImage {
        src: u64,
        dst: u64,
        /// The format of the attachment views. A resolve command has none and
        /// uses the formats of the images.
        format: Option<vk::Format>,
        regions: Vec<ImageImageCopy>,
    },
    BlitImage {
        src: u64,
        dst: u64,
        regions: Vec<ImageBlitRegion>,
        filter: BlitFilter,
    },
    Barrier {
        images: Vec<ImageBarrier>,
        cache: CacheAction,
    },
    ResetQueryPool {
        pool: u64,
        first: u32,
        count: u32,
    },
    BeginQuery {
        pool: u64,
        query: u32,
        _flags: vk::QueryControlFlags,
    },
    EndQuery {
        pool: u64,
        query: u32,
    },
    CopyQueryPoolResults {
        pool: u64,
        first: u32,
        count: u32,
        dst_buffer: u64,
        dst_offset: u64,
        stride: u64,
        flags: vk::QueryResultFlags,
    },
    Draw {
        pipeline: u64,
        sets: Vec<(u32, BoundDescriptorSet)>,
        push_constants: Option<Arc<PushConstants>>,
        vertex_buffers: Vec<(u32, u64, u64)>,
        image: u64,
        /// One for each fragment output location.
        color_views: Arc<[Option<u64>]>,
        depth_image: Option<u64>,
        depth_view: Option<u64>,
        /// The views of the subpass, or 0 without multiview.
        view_mask: u32,
        viewport: Viewport,
        scissor: Scissor,
        viewport_set: bool,
        scissor_set: bool,
        blend_constants: [f32; 4],
        blend_constants_set: bool,
        stencil_state: StencilState,
        depth_bias: DepthBias,
        draw_kind: DrawKind,
        instance_count: u32,
        first_instance: u32,
    },
    /// Only with tracing on: a render pass of this size starts, or the last
    /// one ended. It does nothing on the GPU.
    TracePass { extent: Option<(u32, u32)> },
}

fn op_span_name(op: &CommandOp) -> &'static str {
    match op {
        CommandOp::SetEvent(_) | CommandOp::ResetEvent(_) | CommandOp::WaitEvents(_) => "op:Event",
        CommandOp::Dispatch { .. } | CommandOp::DispatchIndirect { .. } => "op:Dispatch",
        CommandOp::FillBuffer { .. } => "op:FillBuffer",
        CommandOp::CopyBuffer { .. } => "op:CopyBuffer",
        CommandOp::UpdateBuffer { .. } => "op:UpdateBuffer",
        CommandOp::CopyBufferToImage { .. } => "op:CopyBufferToImage",
        CommandOp::CopyImage { .. } => "op:CopyImage",
        CommandOp::CopyImageToBuffer { .. } => "op:CopyImageToBuffer",
        CommandOp::ClearColorImage { .. } => "op:ClearColorImage",
        CommandOp::ClearAttachmentRects { .. } => "op:ClearAttachmentRects",
        CommandOp::ResolveImage { .. } => "op:ResolveImage",
        CommandOp::BlitImage { .. } => "op:BlitImage",
        CommandOp::Barrier { .. } => "op:Barrier",
        CommandOp::ResetQueryPool { .. }
        | CommandOp::BeginQuery { .. }
        | CommandOp::EndQuery { .. }
        | CommandOp::CopyQueryPoolResults { .. } => "op:Query",
        CommandOp::Draw { .. } => "op:Draw",
        CommandOp::TracePass { .. } => "op:TracePass",
    }
}

/// Whether draws that wait in the batch can stay there while `op` runs. A
/// pending barrier only changes state that the next draw reads on the CPU. A
/// copy on the GPU goes into the batch, and so does a clear, which is a draw.
fn stays_in_draw_batch(op: &CommandOp, settings: &settings::Settings) -> bool {
    match op {
        CommandOp::CopyBuffer { regions, .. } => settings.gpu_buffer_copies && is_gpu_copy(regions),
        CommandOp::ClearAttachmentRects { .. } => !settings.cpu_clear,
        CommandOp::Draw { .. } | CommandOp::TracePass { .. } => true,
        CommandOp::Barrier { .. } => settings.pending_barriers,
        _ => false,
    }
}

fn op_name(op: &CommandOp) -> &'static str {
    match op {
        CommandOp::SetEvent(_) => "SetEvent",
        CommandOp::ResetEvent(_) => "ResetEvent",
        CommandOp::WaitEvents(_) => "WaitEvents",
        CommandOp::Dispatch { .. } => "Dispatch",
        CommandOp::DispatchIndirect { .. } => "DispatchIndirect",
        CommandOp::FillBuffer { .. } => "FillBuffer",
        CommandOp::CopyBuffer { .. } => "CopyBuffer",
        CommandOp::UpdateBuffer { .. } => "UpdateBuffer",
        CommandOp::CopyBufferToImage { .. } => "CopyBufferToImage",
        CommandOp::CopyImage { .. } => "CopyImage",
        CommandOp::CopyImageToBuffer { .. } => "CopyImageToBuffer",
        CommandOp::ClearColorImage { .. } => "ClearColorImage",
        CommandOp::ClearAttachmentRects { .. } => "ClearAttachmentRects",
        CommandOp::ResolveImage { .. } => "ResolveImage",
        CommandOp::BlitImage { .. } => "BlitImage",
        CommandOp::Barrier { .. } => "Barrier",
        CommandOp::ResetQueryPool { .. } => "ResetQueryPool",
        CommandOp::BeginQuery { .. } => "BeginQuery",
        CommandOp::EndQuery { .. } => "EndQuery",
        CommandOp::CopyQueryPoolResults { .. } => "CopyQueryPoolResults",
        CommandOp::Draw { .. } => "Draw",
        CommandOp::TracePass { .. } => "TracePass",
    }
}

#[repr(C)]
struct CommandBuffer {
    loader: usize,
    device: *mut Device,
    pool: u64,
    level: vk::CommandBufferLevel,
    state: CommandBufferState,
    /// The first error of a recording command. These commands have no result,
    /// so `vkEndCommandBuffer` returns it.
    recording_error: Option<vk::Result>,
    bound_pipeline: Option<u64>,
    bound_graphics_pipeline: Option<u64>,
    /// What the last draw looked up in the device state.
    draw_lookup: DrawLookup,
    bound_vertex_buffers: HashMap<u32, (u64, u64)>,
    bound_index_buffer: Option<BoundIndexBuffer>,
    render_image: Option<u64>,
    render_depth: Option<u64>,
    render_resolves: Vec<ResolveTarget>,
    /// The subpasses of the render pass that have not started.
    pending_subpasses: VecDeque<SubpassTargets>,
    render_extent: Option<(u32, u32)>,
    render_samples: u32,
    render_color_views: Arc<[Option<u64>]>,
    render_depth_view: Option<u64>,
    render_view_mask: u32,
    bound_graphics_sets: HashMap<u32, BoundDescriptorSet>,
    bound_compute_sets: HashMap<u32, BoundDescriptorSet>,
    push_constants: Option<Arc<PushConstants>>,
    viewport: Viewport,
    scissor: Scissor,
    viewport_set: bool,
    scissor_set: bool,
    blend_constants: [f32; 4],
    blend_constants_set: bool,
    stencil_values: DynamicStencilValues,
    /// From `vkCmdSetDepthBias`. The pipeline has the `enabled` state.
    depth_bias: DepthBias,
    /// `VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT`.
    one_time: bool,
    ops: Vec<CommandOp>,
}

/// The pipeline and the size of the target of the last recorded draw. Most
/// draws use the same as the one before, and must not wait for the submission
/// thread to look them up again. A handle has one use, and neither object
/// changes, so an entry stays correct while its handle matches.
#[derive(Default)]
struct DrawLookup {
    pipeline: Option<(u64, Arc<GraphicsPipeline>)>,
    extent: Option<(u64, (u32, u32))>,
}

impl DrawLookup {
    /// `None` if the pipeline does not exist.
    fn get(
        &mut self,
        device: &Device,
        pipeline: u64,
        target: Option<u64>,
    ) -> Option<(Arc<GraphicsPipeline>, Option<(u32, u32)>)> {
        let known = self.pipeline.as_ref().is_some_and(|(id, _)| *id == pipeline)
            && target.is_none_or(|target| self.extent.is_some_and(|(id, _)| id == target));
        if !known {
            let state = device.state.lock_state();
            self.pipeline = state.graphics_pipelines.get(&pipeline).map(|found| (pipeline, found.clone()));
            self.extent = target.and_then(|id| {
                let extent = state.images.get(&id)?.extent;
                Some((id, (extent.width, extent.height)))
            });
        }
        let (_, found) = self.pipeline.as_ref()?;
        let extent = target.and(self.extent).map(|(_, extent)| extent);
        Some((found.clone(), extent))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CommandBufferState {
    Initial,
    Recording,
    Executable,
}

impl CommandBuffer {
    fn end_recording(&mut self) -> vk::Result {
        if self.state != CommandBufferState::Recording {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        if let Some(error) = self.recording_error.take() {
            // Not executable. The application can begin or reset it.
            self.reset();
            return error;
        }
        self.state = CommandBufferState::Executable;
        vk::Result::SUCCESS
    }

    /// The commands for a submission. The application cannot submit a one-time
    /// buffer again, so its commands move. A copy of them, and the release of
    /// the original, took a third of the submit in OpenBuild.
    fn commands_to_submit(&mut self) -> Vec<CommandOp> {
        if !self.one_time {
            return self.ops.clone();
        }
        self.state = CommandBufferState::Initial;
        // The next recording is often as long as this one.
        let next = Vec::with_capacity(self.ops.len());
        std::mem::replace(&mut self.ops, next)
    }

    /// Select the attachments of the next subpass.
    fn start_subpass(&mut self) {
        let Some(mut targets) = self.pending_subpasses.pop_front() else { return };
        self.ops.append(&mut targets.clears);
        self.render_color_views = targets.color_views;
        self.render_depth_view = targets.depth_view;
        self.render_view_mask = targets.view_mask;
        self.render_image = targets.image;
        self.render_depth = targets.depth;
        self.render_samples = targets.samples;
        self.render_resolves = targets.resolves;
    }

    /// Record the resolve of the current subpass and release its attachments.
    fn finish_subpass(&mut self) {
        self.render_color_views = Arc::default();
        self.render_depth_view = None;
        self.render_view_mask = 0;
        self.render_depth = None;
        self.render_image = None;
        let resolves = std::mem::take(&mut self.render_resolves);
        let samples = std::mem::replace(&mut self.render_samples, 1);
        if samples <= 1 {
            return;
        }
        for ResolveTarget { src, dst, format, region } in resolves {
            self.ops.push(CommandOp::ResolveImage { src, dst, format: Some(format), regions: vec![region] });
        }
    }

    fn reset(&mut self) {
        self.recording_error = None;
        self.bound_pipeline = None;
        self.bound_graphics_pipeline = None;
        self.draw_lookup = DrawLookup::default();
        self.bound_vertex_buffers.clear();
        self.bound_index_buffer = None;
        self.render_image = None;
        self.render_depth = None;
        self.render_resolves.clear();
        self.pending_subpasses.clear();
        self.render_extent = None;
        self.render_samples = 1;
        self.render_color_views = Arc::default();
        self.render_depth_view = None;
        self.render_view_mask = 0;
        self.bound_graphics_sets.clear();
        self.bound_compute_sets.clear();
        self.push_constants = None;
        self.viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        self.scissor = Scissor { x: 0, y: 0, width: 0, height: 0 };
        self.viewport_set = false;
        self.scissor_set = false;
        self.blend_constants = [0.0; 4];
        self.blend_constants_set = false;
        self.stencil_values = DynamicStencilValues::default();
        self.depth_bias = DepthBias::default();
        self.ops.clear();
        self.state = CommandBufferState::Initial;
    }
}

impl DeviceState {
    /// The draws that follow belong to a new render pass, or to none.
    fn trace_pass(&mut self, extent: Option<(u32, u32)>) {
        self.passes_traced += u64::from(extent.is_some());
        let serial = self.passes_traced;
        self.current_pass = extent.map(|(width, height)| gpu_time::Pass { serial, width, height });
    }

    fn next_handle(&mut self) -> u64 {
        let handle = self.next_id.max(1);
        self.next_id = handle.checked_add(1).unwrap_or(1);
        handle
    }

    fn mark_device_lost(&mut self, stage: &str, detail: &str) -> vk::Result {
        self.sync.mark_lost();
        if self.lost_reason.is_none() {
            self.lost_reason = Some(format!("{stage}: {detail}"));
            diagnostics::report_device_lost(stage, detail);
        }
        self.executor.notify_progress();
        vk::Result::ERROR_DEVICE_LOST
    }

    fn is_device_lost(&self) -> bool {
        self.lost_reason.is_some()
    }
}

struct Buffer {
    size: vk::DeviceSize,
    _usage: vk::BufferUsageFlags,
    memory: Option<BoundMemory>,
}

struct Image {
    image_type: vk::ImageType,
    flags: vk::ImageCreateFlags,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: u32,
    _tiling: vk::ImageTiling,
    _usage: vk::ImageUsageFlags,
    _bytes_per_pixel: u32,
    row_pitch: u64,
    size: vk::DeviceSize,
    layouts: LayoutTracker,
    memory: Option<BoundMemory>,
}

struct ImageView {
    image: u64,
    view_type: vk::ImageViewType,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    base_mip_level: u32,
    level_count: u32,
    base_array_layer: u32,
    layer_count: u32,
    components: vk::ComponentMapping,
}

#[derive(Clone, Copy)]
struct Sampler {
    mag_filter: vk::Filter,
    min_filter: vk::Filter,
    mipmap_mode: vk::SamplerMipmapMode,
    address_modes: [vk::SamplerAddressMode; 3],
    lod_bias: f32,
    min_lod: f32,
    max_lod: f32,
    unnormalized_coordinates: bool,
    anisotropy_enable: bool,
    max_anisotropy: f32,
    compare_enable: bool,
    compare_op: vk::CompareOp,
    border_color: vk::BorderColor,
}

struct Swapchain {
    surface: u64,
    state: SwapchainState,
    images: Vec<u64>,
    memory_ids: Vec<u64>,
    wl_images: Vec<WlImage>,
    target: Arc<Mutex<WaylandTarget>>,
    /// Presents that the queue thread has not done yet.
    queued_presents: usize,
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        // The private queue may be dispatching buffer callbacks on another
        // thread. Serialize proxy destruction with that dispatch and keep the
        // target/queue alive until the last buffer is destroyed.
        let _target = boundary::lock(&self.target);
        self.wl_images.clear();
    }
}

static SURFACES: LazyLock<Mutex<HashMap<u64, Arc<Mutex<WaylandTarget>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(0x1000_0000);

fn next_surface_id() -> u64 {
    NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed).max(1)
}

fn surface_exists(surface: vk::SurfaceKHR) -> bool {
    boundary::lock(&SURFACES).contains_key(&surface.as_raw())
}

fn surface_target(id: u64) -> Option<Arc<Mutex<WaylandTarget>>> {
    boundary::lock(&SURFACES).get(&id).cloned()
}

fn map_wayland_error(error: WaylandError) -> vk::Result {
    match error {
        WaylandError::Unavailable | WaylandError::Unsupported => {
            vk::Result::ERROR_EXTENSION_NOT_PRESENT
        }
        WaylandError::InvalidArgument => vk::Result::ERROR_INITIALIZATION_FAILED,
        WaylandError::Protocol => vk::Result::ERROR_SURFACE_LOST_KHR,
        WaylandError::OutOfMemory => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    }
}

fn map_wsi_error(error: WsiError) -> vk::Result {
    match error {
        WsiError::OutOfDate => vk::Result::ERROR_OUT_OF_DATE_KHR,
        WsiError::SurfaceLost => vk::Result::ERROR_SURFACE_LOST_KHR,
        WsiError::InvalidArgument => vk::Result::ERROR_INITIALIZATION_FAILED,
        WsiError::Unsupported => vk::Result::ERROR_FEATURE_NOT_PRESENT,
        WsiError::ImageInUse | WsiError::NotAcquired => vk::Result::ERROR_UNKNOWN,
    }
}

// `ash` has `Debug` for its types only in test builds.
#[cfg_attr(test, derive(Debug))]
struct RenderPass {
    attachments: Vec<vk::AttachmentLoadOp>,
    stencil_load_ops: Vec<vk::AttachmentLoadOp>,
    attachment_samples: Vec<u32>,
    subpasses: Vec<Subpass>,
}

/// The attachments of one subpass, as indices into the framebuffer.
#[derive(Debug, Default, PartialEq)]
struct Subpass {
    /// Color attachment and its resolve attachment.
    resolves: Vec<(u32, u32)>,
    depth_attachment: Option<u32>,
    color_attachments: Vec<u32>,
    /// One bit for each view, or 0 without multiview.
    view_mask: u32,
    /// The attachments that this subpass uses before all others do, in the
    /// order of their indices, each with the views for which it is the first.
    /// Their load operations are at its start.
    first_uses: Vec<(u32, u32)>,
}

/// The images that one subpass draws to.
#[derive(Default)]
struct SubpassTargets {
    /// The clears at the start.
    clears: Vec<CommandOp>,
    color_views: Arc<[Option<u64>]>,
    depth_view: Option<u64>,
    image: Option<u64>,
    depth: Option<u64>,
    samples: u32,
    view_mask: u32,
    /// The resolves at the end.
    resolves: Vec<ResolveTarget>,
}

/// Resolve of a multisampled image at the end of a subpass.
struct ResolveTarget {
    src: u64,
    dst: u64,
    format: vk::Format,
    region: ImageImageCopy,
}

struct Framebuffer {
    attachments: Vec<u64>,
    attachment_samples: Vec<u32>,
    layers: u32,
}

impl Framebuffer {
    /// Whether the framebuffer can be used with a render pass. It can be another
    /// one than at its creation, when the two are compatible.
    fn fits(&self, render_pass: &RenderPass) -> bool {
        self.attachment_samples == render_pass.attachment_samples
    }
}

#[derive(Clone, Copy)]
struct ImageBarrier {
    image: u64,
    range: SubresourceRange,
    _old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct BoundMemory {
    memory: u64,
    offset: vk::DeviceSize,
    gpu_addr: u64,
}

struct Memory {
    // Unmap CPU addresses before closing the GEM and releasing its IOVA.
    mapped: Option<MappedGem>,
    gem: Gem,
    size: vk::DeviceSize,
    iova: u64,
    allocation_size: vk::DeviceSize,
    host_visible: bool,
    mapped_range: Option<MappedRange>,
}

impl Memory {
    fn pointer(&self) -> *mut u8 {
        self.mapped
            .as_ref()
            .map(|m| m.as_ptr())
            .unwrap_or(ptr::null_mut())
    }
}

fn instance_from_handle(instance: vk::Instance) -> Option<&'static mut Instance> {
    if instance.as_raw() == 0 {
        return None;
    }
    Some(unsafe { &mut *(instance.as_raw() as *mut Instance) })
}

fn physical_from_handle(physical: vk::PhysicalDevice) -> Option<&'static mut PhysicalDevice> {
    if physical.as_raw() == 0 {
        return None;
    }
    Some(unsafe { &mut *(physical.as_raw() as *mut PhysicalDevice) })
}

fn device_from_handle(device: vk::Device) -> Option<&'static Device> {
    if device.as_raw() == 0 {
        return None;
    }
    Some(unsafe { &*(device.as_raw() as *const Device) })
}

fn handle_from_box<T>(object: Box<T>) -> u64 {
    Box::into_raw(object) as u64
}

fn write_name(dst: &mut [c_char], name: &str) {
    dst.fill(0);
    let bytes = name.as_bytes();
    let n = bytes.len().min(dst.len().saturating_sub(1));
    for (out, byte) in dst.iter_mut().zip(bytes.iter().take(n)) {
        *out = *byte as c_char;
    }
}

// Descriptor slots of one shader stage. The pipeline code gives out these slots
// and the limits report them.
const STAGE_UBOS: u32 = 16;
const STAGE_SSBOS: u32 = 8;
/// The texture table of a graphics stage has 16 entries. On an A508, slot 16
/// overwrites slot 0.
const STAGE_TEXTURES: u32 = 16;
const STAGE_SAMPLERS: u32 = 16;
const STAGE_STORAGE_IMAGES: u32 = 4;

pub(crate) fn physical_limits() -> vk::PhysicalDeviceLimits {
    let mut l = vk::PhysicalDeviceLimits::default();
    l.max_image_dimension1_d = 8192;
    l.max_image_dimension2_d = 8192;
    l.max_image_dimension3_d = 2048;
    l.max_image_dimension_cube = 8192;
    l.max_image_array_layers = 256;
    l.max_texel_buffer_elements = 65536;
    l.max_uniform_buffer_range = 65536;
    l.max_storage_buffer_range = 1 << 27;
    l.max_push_constants_size = 128;
    l.max_memory_allocation_count = 4096;
    l.max_sampler_allocation_count = 4096;
    l.buffer_image_granularity = 64;
    l.sparse_address_space_size = 0;
    l.max_bound_descriptor_sets = 4;
    l.max_per_stage_descriptor_samplers = STAGE_SAMPLERS;
    l.max_per_stage_descriptor_uniform_buffers = STAGE_UBOS;
    l.max_per_stage_descriptor_storage_buffers = STAGE_SSBOS;
    l.max_per_stage_descriptor_sampled_images = STAGE_TEXTURES;
    l.max_per_stage_descriptor_storage_images = STAGE_STORAGE_IMAGES;
    l.max_per_stage_descriptor_input_attachments = 4;
    l.max_per_stage_resources = 64;
    // Vertex, fragment and compute have independent slots, so a set can fill
    // each of them. Without stage maps all stages share one numbering.
    let stages = if stage_descriptor_maps_enabled() { 3 } else { 1 };
    l.max_descriptor_set_samplers = stages * STAGE_SAMPLERS;
    l.max_descriptor_set_uniform_buffers = stages * STAGE_UBOS;
    l.max_descriptor_set_uniform_buffers_dynamic = 8;
    l.max_descriptor_set_storage_buffers = stages * STAGE_SSBOS;
    l.max_descriptor_set_storage_buffers_dynamic = 4;
    l.max_descriptor_set_sampled_images = stages * STAGE_TEXTURES;
    l.max_descriptor_set_storage_images = stages * STAGE_STORAGE_IMAGES;
    l.max_descriptor_set_input_attachments = 4;
    l.max_vertex_input_attributes = 16;
    l.max_vertex_input_bindings = 16;
    l.max_vertex_input_attribute_offset = 2047;
    l.max_vertex_input_binding_stride = 2048;
    l.max_vertex_output_components = 64;
    l.max_fragment_input_components = 64;
    l.max_fragment_output_attachments = 4;
    l.max_fragment_dual_src_attachments = 0;
    // wgpu divides this between storage images, storage buffers and colour
    // attachments, so it is the sum of the three.
    l.max_fragment_combined_output_resources =
        STAGE_STORAGE_IMAGES + STAGE_SSBOS + l.max_fragment_output_attachments;
    l.max_compute_shared_memory_size = 32768;
    l.max_compute_work_group_count = [65535, 65535, 65535];
    // With a barrier, all invocations must be on the GPU at the same time. This
    // leaves 8 registers for each. A workgroup of 961 made the GPU hang.
    l.max_compute_work_group_invocations = 256;
    l.max_compute_work_group_size = [256, 256, 64];
    l.sub_pixel_precision_bits = 8;
    l.sub_texel_precision_bits = 8;
    l.mipmap_precision_bits = 8;
    l.max_draw_indexed_index_value = u32::MAX;
    l.max_draw_indirect_count = 1;
    l.max_sampler_lod_bias = 15.99;
    l.max_sampler_anisotropy = 16.0;
    l.max_viewports = 1;
    l.max_viewport_dimensions = [4096, 4096];
    l.viewport_bounds_range = [-8192.0, 8191.0];
    l.viewport_sub_pixel_bits = 8;
    l.min_memory_map_alignment = 4096;
    l.min_texel_buffer_offset_alignment = 64;
    l.min_uniform_buffer_offset_alignment = 64;
    l.min_storage_buffer_offset_alignment = 64;
    l.min_texel_offset = -8;
    l.max_texel_offset = 7;
    l.min_texel_gather_offset = -32;
    l.max_texel_gather_offset = 31;
    l.min_interpolation_offset = -2.0;
    l.max_interpolation_offset = 1.0;
    l.sub_pixel_interpolation_offset_bits = 4;
    l.max_framebuffer_width = 4096;
    l.max_framebuffer_height = 4096;
    l.max_framebuffer_layers = 256;
    l.framebuffer_color_sample_counts = ATTACHMENT_SAMPLE_COUNTS;
    l.framebuffer_depth_sample_counts = ATTACHMENT_SAMPLE_COUNTS;
    l.framebuffer_stencil_sample_counts = ATTACHMENT_SAMPLE_COUNTS;
    l.framebuffer_no_attachments_sample_counts = vk::SampleCountFlags::TYPE_1;
    l.max_color_attachments = MAX_COLOR_TARGETS as u32;
    l.sampled_image_color_sample_counts = if sampled_msaa_enabled() {
        ATTACHMENT_SAMPLE_COUNTS
    } else {
        vk::SampleCountFlags::TYPE_1
    };
    l.sampled_image_integer_sample_counts = l.sampled_image_color_sample_counts;
    l.sampled_image_depth_sample_counts = l.sampled_image_color_sample_counts;
    l.sampled_image_stencil_sample_counts = l.sampled_image_color_sample_counts;
    l.storage_image_sample_counts = vk::SampleCountFlags::TYPE_1;
    l.max_sample_mask_words = 1;
    l.timestamp_compute_and_graphics = vk::FALSE;
    l.timestamp_period = 1.0;
    l.max_clip_distances = 8;
    l.max_cull_distances = 8;
    l.max_combined_clip_and_cull_distances = 8;
    l.discrete_queue_priorities = 2;
    l.point_size_range = [1.0, 1.0];
    l.line_width_range = [1.0, 1.0];
    // Must be 0 without the largePoints and wideLines features.
    l.point_size_granularity = 0.0;
    l.line_width_granularity = 0.0;
    l.strict_lines = vk::FALSE;
    l.standard_sample_locations = vk::FALSE;
    l.optimal_buffer_copy_offset_alignment = 4;
    l.optimal_buffer_copy_row_pitch_alignment = 4;
    l.non_coherent_atom_size = 64;
    l
}

fn physical_properties(_physical: &PhysicalDevice) -> vk::PhysicalDeviceProperties {
    let mut p = vk::PhysicalDeviceProperties::default();
    p.api_version = API_VERSION;
    p.driver_version = 1;
    p.pipeline_cache_uuid = crate::pipeline_cache::CACHE_UUID;
    p.vendor_id = VENDOR_QUALCOMM;
    p.device_id = DEVICE_A508;
    p.device_type = vk::PhysicalDeviceType::INTEGRATED_GPU;
    write_name(&mut p.device_name, "Adreno 508 (a5vk-rs)");
    p.limits = physical_limits();
    p
}

fn system_heap_size(physical: &PhysicalDevice) -> u64 {
    let min_heap = physical.info.gmem_size.max(256 * 1024 * 1024);
    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        return min_heap;
    };
    let Some(kb) = meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemTotal:")?.trim_start();
        rest.split_whitespace().next()?.parse::<u64>().ok()
    }) else {
        return min_heap;
    };
    // Unified-memory GPU heap: 3/4 of system RAM (matches Mesa Turnip).
    let bytes = kb.saturating_mul(1024);
    (bytes / 4).saturating_mul(3).max(min_heap)
}

fn memory_properties(physical: &PhysicalDevice) -> vk::PhysicalDeviceMemoryProperties {
    let mut m = vk::PhysicalDeviceMemoryProperties::default();
    m.memory_heap_count = 1;
    m.memory_heaps[0] = vk::MemoryHeap {
        size: system_heap_size(physical),
        flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
    };
    m.memory_type_count = 2;
    m.memory_types[0] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT,
        heap_index: 0,
    };
    m.memory_types[1] = vk::MemoryType {
        property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
        heap_index: 0,
    };
    m
}

fn queue_family_properties() -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties {
        queue_flags: vk::QueueFlags::GRAPHICS
            | vk::QueueFlags::COMPUTE
            | vk::QueueFlags::TRANSFER,
        queue_count: 1,
        timestamp_valid_bits: 0,
        min_image_transfer_granularity: vk::Extent3D { width: 1, height: 1, depth: 1 },
    }
}

fn bc_enabled() -> bool {
    settings::get().bc
}

fn supported_format(format: vk::Format) -> bool {
    if format == vk::Format::D24_UNORM_S8_UINT {
        return settings::get().d24s8;
    }
    if transfer::bc_block_bytes(format).is_some() {
        return bc_enabled();
    }
    matches!(
        transfer::canonical_color_format(format),
        vk::Format::R8_UNORM
            | vk::Format::R8_UINT
            | vk::Format::R8_SINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM
            | vk::Format::B4G4R4A4_UNORM_PACK16
            | vk::Format::R5G6B5_UNORM_PACK16
            | vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::E5B9G9R9_UFLOAT_PACK32
            | vk::Format::R8_SNORM
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::R16_SFLOAT
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SFLOAT
            | vk::Format::R32G32_SFLOAT
    )
}

pub(crate) fn format_properties(format: vk::Format) -> vk::FormatProperties {
    let format = transfer::canonical_color_format(format);
    let mut p = vk::FormatProperties::default();
    if vertex_format_from_vk(format).is_some() {
        p.buffer_features |= vk::FormatFeatureFlags::VERTEX_BUFFER;
    }
    if texel_buffer_format(format).is_some() {
        p.buffer_features |= vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER;
    }
    if storage_texel_buffer_format(format) {
        p.buffer_features |= vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
    }
    if matches!(format, vk::Format::R32_UINT | vk::Format::R32_SINT) {
        p.buffer_features |= vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER_ATOMIC;
    }
    if !supported_format(format) {
        return p;
    }
    let mut linear = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    if transfer::bc_block_bytes(format).is_some() {
        linear |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR | vk::FormatFeatureFlags::BLIT_SRC;
        p.linear_tiling_features = linear;
        p.optimal_tiling_features = linear;
        return p;
    }
    if transfer::is_depth_format(format) {
        // A5xx tiled depth is directly sampleable and supports GPU shader
        // upload, readback, image-to-image copy, and nearest depth blit.
        p.optimal_tiling_features = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        return p;
    }
    if transfer::is_integer_format(format)
        || matches!(format, vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16_SFLOAT
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::B4G4R4A4_UNORM_PACK16
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A2B10G10R10_UNORM_PACK32)
    {
        linear |= vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
    } else if matches!(
        format,
        vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::E5B9G9R9_UFLOAT_PACK32
    ) {
        linear |= vk::FormatFeatureFlags::BLIT_SRC;
    }
    if !transfer::is_integer_format(format) {
        linear |= vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    }
    if color_format_from_vk(format).is_some() {
        linear |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        if matches!(format, vk::Format::R8_UNORM
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::B4G4R4A4_UNORM_PACK16
            | vk::Format::R5G6B5_UNORM_PACK16
            | vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::R16_SFLOAT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R16G16B16A16_SFLOAT)
        {
            linear |= vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
        }
    }
    if storage_image_format(format).is_some() {
        linear |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
    if matches!(format, vk::Format::R32_UINT | vk::Format::R32_SINT) {
        linear |= vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC;
    }
    let optimal = linear;
    p.linear_tiling_features = linear;
    p.optimal_tiling_features = optimal;
    p
}

fn image_geometry(
    image_type: vk::ImageType,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: u32,
) -> Option<(u32, u64, u64, u64)> {
    let geometry = if image_type == vk::ImageType::TYPE_3D {
        ImageGeometry::new_3d(format, extent.width, extent.height, extent.depth, mip_levels, array_layers, samples)
    } else {
        ImageGeometry::new_with_samples(format, extent.width, extent.height, mip_levels, array_layers, samples)
    }.ok()?;
    Some((geometry.bpp, geometry.row_pitch, geometry.slice_pitch, geometry.size))
}

fn extension_listed(extensions: &[Extension], name: &CStr) -> bool {
    extensions.iter().any(|extension| extension.name.as_bytes() == name.to_bytes())
}

/// The enabled device extensions. `has_extension` has checked the names.
unsafe fn enabled_extensions(info: &vk::DeviceCreateInfo<'_>) -> Vec<&'static str> {
    (0..info.enabled_extension_count as usize)
        .filter_map(|i| {
            let name = CStr::from_ptr(*info.pp_enabled_extension_names.add(i)).to_bytes();
            DEVICE_EXTENSIONS.iter().map(|extension| extension.name).find(|known| known.as_bytes() == name)
        })
        .collect()
}

/// True for a command that takes an instance or a physical device, or no
/// handle. `vkGetDeviceProcAddr` gives null for these.
fn is_instance_command(name: &CStr) -> bool {
    let name = name.to_bytes();
    name.starts_with(b"vkGetPhysicalDevice")
        || name.starts_with(b"vkEnumerate")
        || matches!(name, b"vkCreateInstance" | b"vkDestroyInstance" | b"vkGetInstanceProcAddr" | b"vkCreateDevice"
            | b"vkCreateWaylandSurfaceKHR" | b"vkDestroySurfaceKHR")
}

/// False for a command that belongs only to extensions that are not enabled.
fn command_enabled(name: &CStr, enabled: &[&str]) -> bool {
    let mut owners = DEVICE_EXTENSIONS.iter()
        .filter(|extension| extension.commands.iter().any(|command| command.as_bytes() == name.to_bytes()))
        .peekable();
    owners.peek().is_none() || owners.any(|extension| enabled.contains(&extension.name))
}

/// Common part of the two extension enumeration commands.
unsafe fn enumerate_extensions(
    extensions: &[Extension],
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !p_layer_name.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    let total = extensions.len() as u32;
    if p_properties.is_null() {
        *p_count = total;
        return vk::Result::SUCCESS;
    }
    let writable = (*p_count).min(total);
    for (i, extension) in extensions.iter().take(writable as usize).enumerate() {
        let mut properties = vk::ExtensionProperties::default();
        write_name(&mut properties.extension_name, extension.name);
        properties.spec_version = extension.spec_version;
        *p_properties.add(i) = properties;
    }
    *p_count = writable;
    if writable < total {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe fn has_extension(
    count: u32,
    names: *const *const c_char,
    supported: fn(&CStr) -> bool,
) -> Result<(), vk::Result> {
    if count == 0 {
        return Ok(());
    }
    if names.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    for i in 0..count as usize {
        let name = *names.add(i);
        if name.is_null() {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        if !supported(CStr::from_ptr(name)) {
            if settings::get().debug {
                eprintln!("a5vk: extension not present: {:?}", CStr::from_ptr(name));
            }
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Global functions
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_version: *mut u32,
) -> vk::Result {
    boundary("vk_icdNegotiateLoaderICDInterfaceVersion", false, p_version, || unsafe {
        if p_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // Version 5 is enough for the Linux loader: getInstanceProcAddr,
        // physical-device extension query, and ICD surface creation.  Never
        // advertise version 7 unless every interface function is queryable.
        *p_version = (*p_version).min(5).max(2);
        vk::Result::SUCCESS
    })
}

unsafe extern "system-unwind" fn vkEnumerateInstanceVersion(p_version: *mut u32) -> vk::Result {
    if p_version.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    *p_version = API_VERSION;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkEnumerateInstanceLayerProperties(
    p_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    *p_count = 0;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkEnumerateInstanceExtensionProperties(
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    enumerate_extensions(INSTANCE_EXTENSIONS, p_layer_name, p_count, p_properties)
}

unsafe extern "system-unwind" fn vkCreateInstance(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    if p_create_info.is_null() || p_instance.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if info.enabled_layer_count != 0 {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    if has_extension(
        info.enabled_extension_count,
        info.pp_enabled_extension_names,
        |name| extension_listed(INSTANCE_EXTENSIONS, name),
    )
    .is_err()
    {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }
    let wayland_surface = if info.enabled_extension_count == 0
        || info.pp_enabled_extension_names.is_null()
    {
        false
    } else {
        (0..info.enabled_extension_count as usize).any(|i| {
            let name = *info.pp_enabled_extension_names.add(i);
            !name.is_null() && CStr::from_ptr(name) == EXT_KHR_WAYLAND_SURFACE
        })
    };
    let instance = Box::new(Instance {
        loader: ICD_LOADER_MAGIC,
        _api_version: API_VERSION,
        wayland_surface,
        physical: Mutex::new(None),
    });
    *p_instance = vk::Instance::from_raw(handle_from_box(instance));
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyInstance(
    instance: vk::Instance,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if instance.as_raw() == 0 {
        return;
    }
    let ptr = instance.as_raw() as *mut Instance;
    drop(Box::from_raw(ptr));
}

// ---------------------------------------------------------------------------
// Physical device functions
// ---------------------------------------------------------------------------

unsafe extern "system-unwind" fn vkEnumeratePhysicalDevices(
    instance: vk::Instance,
    p_count: *mut u32,
    p_physical_devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    let Some(instance) = instance_from_handle(instance) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut guard = boundary::lock(&instance.physical);
    if guard.is_none() {
        if let Ok(msm) = MsmDevice::open_default() {
            let path = settings::get().render_node.clone();
            *guard = Some(Box::new(PhysicalDevice {
                loader: ICD_LOADER_MAGIC,
                info: msm.info().clone(),
                path,
            }));
        }
    }
    let count = guard.as_ref().map(|_| 1u32).unwrap_or(0);
    if p_physical_devices.is_null() {
        *p_count = count;
        return vk::Result::SUCCESS;
    }
    if *p_count < count {
        *p_count = count;
        return vk::Result::INCOMPLETE;
    }
    if let Some(physical) = guard.as_mut() {
        let ptr = &mut **physical as *mut PhysicalDevice;
        *p_physical_devices = vk::PhysicalDevice::from_raw(ptr as u64);
    }
    *p_count = count;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceProperties(
    physical: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties,
) {
    if let Some(physical) = physical_from_handle(physical) {
        if !p_properties.is_null() {
            *p_properties = physical_properties(physical);
        }
    }
}

pub(crate) fn fill_properties2_chain(mut next: *mut std::ffi::c_void, heap_size: u64) {
    while !next.is_null() {
        let base = next as *mut vk::BaseOutStructure<'_>;
        let s_type = unsafe { (*base).s_type };
        let next_ptr = unsafe { (*base).p_next };
        match s_type {
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceMaintenance3Properties<'_>;
                unsafe {
                    (*props).max_per_set_descriptors = MAX_PER_SET_DESCRIPTORS;
                    (*props).max_memory_allocation_size = heap_size;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceSubgroupProperties<'_>;
                unsafe {
                    // `lower_basic_subgroups` in the compiler shim depends on
                    // this size.
                    (*props).subgroup_size = 1;
                    (*props).supported_stages = vk::ShaderStageFlags::COMPUTE;
                    (*props).supported_operations = vk::SubgroupFeatureFlags::BASIC;
                    (*props).quad_operations_in_all_stages = vk::FALSE;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES => {
                let props = base as *mut vk::PhysicalDevicePointClippingProperties<'_>;
                unsafe {
                    // Not yet verified against A5xx hardware; the conservative
                    // answer is that only user clip planes clip points.
                    (*props).point_clipping_behavior = vk::PointClippingBehavior::USER_CLIP_PLANES_ONLY;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceIDProperties<'_>;
                unsafe {
                    (*props).device_uuid = *b"a5vk-adreno-0508";
                    (*props).driver_uuid = *b"a5vk-xp8800-vk11";
                    (*props).device_luid = [0; 8];
                    (*props).device_node_mask = 0;
                    (*props).device_luid_valid = vk::FALSE;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceTimelineSemaphoreProperties<'_>;
                unsafe {
                    // The counters are 64-bit values that the CPU compares.
                    (*props).max_timeline_semaphore_value_difference = u64::MAX;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceMultiviewProperties<'_>;
                unsafe {
                    (*props).max_multiview_view_count = MAX_VIEWS;
                    (*props).max_multiview_instance_index = (1 << 27) - 1;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES => {
                let props = base as *mut vk::PhysicalDeviceProtectedMemoryProperties<'_>;
                unsafe {
                    (*props).protected_no_fault = vk::FALSE;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR => {
                let props = base as *mut vk::PhysicalDevicePushDescriptorPropertiesKHR<'_>;
                unsafe {
                    (*props).max_push_descriptors = 64;
                }
            }
            _ => {}
        }
        next = next_ptr as *mut std::ffi::c_void;
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceProperties2(
    physical: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    if let Some(physical) = physical_from_handle(physical) {
        if !p_properties.is_null() {
            (*p_properties).properties = physical_properties(physical);
            let heap_size = system_heap_size(physical);
            fill_properties2_chain((*p_properties).p_next, heap_size);
        }
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceProperties2KHR(
    physical: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    vkGetPhysicalDeviceProperties2(physical, p_properties);
}

pub(crate) fn supported_core_features() -> vk::PhysicalDeviceFeatures {
    // Opt-in while bench validates the ~158 precise occlusion query CTS cases
    // against hardware ZPASS_DONE counts (conservative queries verified 283/0).
    let precise = settings::get().occlusion_precise;
    vk::PhysicalDeviceFeatures {
        robust_buffer_access: vk::TRUE,
        image_cube_array: vk::Bool32::from(cube_array_enabled()),
        occlusion_query_precise: vk::Bool32::from(precise),
        texture_compression_bc: vk::Bool32::from(bc_enabled()),
        ..vk::PhysicalDeviceFeatures::default()
    }
}

fn cube_array_enabled() -> bool {
    settings::get().cube_array
}

fn sampled_msaa_enabled() -> bool {
    settings::get().sampled_msaa
}

fn stage_descriptor_maps_enabled() -> bool {
    settings::get().stage_descriptor_maps
}

fn sampled_msaa_format(format: vk::Format) -> bool {
    color_format_from_vk(format).is_some() || transfer::is_depth_format(format)
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFeatures(
    _physical: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures,
) {
    if !p_features.is_null() {
        *p_features = supported_core_features();
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFeatures2(
    _physical: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    if !p_features.is_null() {
        (*p_features).features = supported_core_features();
        crate::features::clear_unsupported_features((*p_features).p_next);
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFeatures2KHR(
    physical: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    vkGetPhysicalDeviceFeatures2(physical, p_features);
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceQueueFamilyProperties(
    _physical: vk::PhysicalDevice,
    p_count: *mut u32,
    p_properties: *mut vk::QueueFamilyProperties,
) {
    if p_count.is_null() {
        return;
    }
    if p_properties.is_null() {
        *p_count = 1;
        return;
    }
    if *p_count < 1 {
        *p_count = 1;
        return;
    }
    *p_properties = queue_family_properties();
    *p_count = 1;
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceQueueFamilyProperties2(
    _physical: vk::PhysicalDevice,
    p_count: *mut u32,
    p_properties: *mut vk::QueueFamilyProperties2<'_>,
) {
    if p_count.is_null() {
        return;
    }
    if p_properties.is_null() {
        *p_count = 1;
        return;
    }
    if *p_count < 1 {
        *p_count = 1;
        return;
    }
    (*p_properties).queue_family_properties = queue_family_properties();
    *p_count = 1;
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceQueueFamilyProperties2KHR(
    physical: vk::PhysicalDevice,
    p_count: *mut u32,
    p_properties: *mut vk::QueueFamilyProperties2<'_>,
) {
    vkGetPhysicalDeviceQueueFamilyProperties2(physical, p_count, p_properties);
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceMemoryProperties(
    physical: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties,
) {
    if let Some(physical) = physical_from_handle(physical) {
        if !p_memory_properties.is_null() {
            *p_memory_properties = memory_properties(physical);
            if settings::get().debug {
                eprintln!("a5vk: memory heaps={} types={} heap0_size={} t0={} t1={}", (*p_memory_properties).memory_heap_count, (*p_memory_properties).memory_type_count, (*p_memory_properties).memory_heaps[0].size, (*p_memory_properties).memory_types[0].property_flags.as_raw(), (*p_memory_properties).memory_types[1].property_flags.as_raw());
            }
        }
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceMemoryProperties2(
    physical: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    if let Some(physical) = physical_from_handle(physical) {
        if !p_memory_properties.is_null() {
            (*p_memory_properties).memory_properties = memory_properties(physical);
        }
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceMemoryProperties2KHR(
    physical: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    vkGetPhysicalDeviceMemoryProperties2(physical, p_memory_properties);
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFormatProperties(
    _physical: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties,
) {
    let props = format_properties(format);
    if settings::get().debug {
        eprintln!(
            "a5vk: format raw {} linear={:#x} optimal={:#x}",
            format.as_raw(),
            props.linear_tiling_features.as_raw(),
            props.optimal_tiling_features.as_raw()
        );
    }
    if !p_format_properties.is_null() {
        *p_format_properties = props;
    }
}

/// The formats of Vulkan 1.0 are 1 to this value.
const CORE_FORMATS: i32 = vk::Format::ASTC_12X12_SRGB_BLOCK.as_raw();

/// Whether a mutable image of format `image` can have a view of format `view`.
fn view_compatible(image: vk::Format, view: vk::Format) -> bool {
    let plain = |format| !transfer::is_depth_format(format) && transfer::bc_block_bytes(format).is_none();
    image == view
        || (supported_format(view) && plain(image) && plain(view)
            && transfer::bytes_per_pixel(image) == transfer::bytes_per_pixel(view))
}

pub(crate) fn image_format_properties_for(
    format: vk::Format,
    image_type: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
) -> Result<vk::ImageFormatProperties, vk::Result> {
    if !supported_format(format) || usage.is_empty() {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let unsupported_flags = vk::ImageCreateFlags::SPARSE_BINDING
        | vk::ImageCreateFlags::SPARSE_RESIDENCY
        | vk::ImageCreateFlags::SPARSE_ALIASED
        | vk::ImageCreateFlags::PROTECTED
        | vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE
        | vk::ImageCreateFlags::DISJOINT
        | vk::ImageCreateFlags::SPLIT_INSTANCE_BIND_REGIONS;
    if flags.intersects(unsupported_flags) {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) && image_type != vk::ImageType::TYPE_2D {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE)
        && image_type != vk::ImageType::TYPE_3D
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let tiling_features = |format| {
        let properties = format_properties(format);
        match tiling {
            vk::ImageTiling::LINEAR => properties.linear_tiling_features,
            vk::ImageTiling::OPTIMAL => properties.optimal_tiling_features,
            _ => vk::FormatFeatureFlags::empty(),
        }
    };
    let mut features = tiling_features(format);
    if !features.is_empty()
        && flags.contains(vk::ImageCreateFlags::EXTENDED_USAGE | vk::ImageCreateFlags::MUTABLE_FORMAT)
    {
        // A usage is valid if one of the possible view formats has it.
        for other in (1..=CORE_FORMATS).map(vk::Format::from_raw).filter(|&other| view_compatible(format, other)) {
            features |= tiling_features(other);
        }
    }
    if features.is_empty() {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let known_usage = vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
        | vk::ImageUsageFlags::INPUT_ATTACHMENT;
    if usage.intersects(!known_usage) {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
        && !features.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
        && !features.contains(vk::FormatFeatureFlags::TRANSFER_DST)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::SAMPLED)
        && !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE)
        && !features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if (transfer::is_depth_format(format) || transfer::bc_block_bytes(format).is_some())
        && image_type != vk::ImageType::TYPE_2D
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        && !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        && !features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    if usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
        && !features.intersects(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
        )
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let limits = physical_limits();
    let (max_extent, max_array_layers, max_dim) = match image_type {
        vk::ImageType::TYPE_1D => (
            vk::Extent3D {
                width: limits.max_image_dimension1_d,
                height: 1,
                depth: 1,
            },
            limits.max_image_array_layers,
            limits.max_image_dimension1_d,
        ),
        vk::ImageType::TYPE_2D => (
            vk::Extent3D {
                width: limits.max_image_dimension2_d,
                height: limits.max_image_dimension2_d,
                depth: 1,
            },
            limits.max_image_array_layers,
            limits.max_image_dimension2_d,
        ),
        vk::ImageType::TYPE_3D => (
            vk::Extent3D {
                width: limits.max_image_dimension3_d,
                height: limits.max_image_dimension3_d,
                depth: limits.max_image_dimension3_d,
            },
            1,
            limits.max_image_dimension3_d,
        ),
        _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    };
    let max_mip_levels = 32 - max_dim.leading_zeros();
    let sample_counts = if image_type == vk::ImageType::TYPE_2D
        && tiling == vk::ImageTiling::OPTIMAL
        && features.intersects(vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        && !flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        && !usage.contains(vk::ImageUsageFlags::STORAGE)
        && (!usage.intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::INPUT_ATTACHMENT)
            || (sampled_msaa_enabled() && sampled_msaa_format(format)))
    {
        ATTACHMENT_SAMPLE_COUNTS
    } else {
        vk::SampleCountFlags::TYPE_1
    };
    Ok(vk::ImageFormatProperties {
        max_extent,
        max_mip_levels,
        max_array_layers,
        sample_counts,
        max_resource_size: 1u64 << 31,
    })
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceImageFormatProperties(
    _physical: vk::PhysicalDevice,
    format: vk::Format,
    image_type: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    p_properties: *mut vk::ImageFormatProperties,
) -> vk::Result {
    match image_format_properties_for(format, image_type, tiling, usage, flags) {
        Ok(props) => {
            if !p_properties.is_null() {
                *p_properties = props;
            }
            vk::Result::SUCCESS
        }
        Err(err) => {
            if !p_properties.is_null() {
                *p_properties = vk::ImageFormatProperties::default();
            }
            err
        }
    }
}

unsafe extern "system-unwind" fn vkEnumerateDeviceLayerProperties(
    _physical: vk::PhysicalDevice,
    p_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    *p_count = 0;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSparseImageFormatProperties(
    _physical: vk::PhysicalDevice,
    _format: vk::Format,
    _ty: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    p_property_count: *mut u32,
    _p_properties: *mut vk::SparseImageFormatProperties,
) {
    if !p_property_count.is_null() {
        *p_property_count = 0;
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSparseImageFormatProperties2(
    _physical: vk::PhysicalDevice,
    _p_format_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_property_count: *mut u32,
    _p_properties: *mut vk::SparseImageFormatProperties2<'_>,
) {
    if !p_property_count.is_null() {
        *p_property_count = 0;
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSparseImageFormatProperties2KHR(
    physical: vk::PhysicalDevice,
    p_format_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_property_count: *mut u32,
    p_properties: *mut vk::SparseImageFormatProperties2<'_>,
) {
    vkGetPhysicalDeviceSparseImageFormatProperties2(
        physical,
        p_format_info,
        p_property_count,
        p_properties,
    );
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFormatProperties2(
    _physical: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    if !p_format_properties.is_null() {
        (*p_format_properties).format_properties = format_properties(format);
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceFormatProperties2KHR(
    physical: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    vkGetPhysicalDeviceFormatProperties2(physical, format, p_format_properties);
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceImageFormatProperties2(
    _physical: vk::PhysicalDevice,
    p_image_format_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_properties: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    if p_image_format_info.is_null() || p_properties.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_image_format_info;
    let mut next = (*p_properties).p_next;
    while !next.is_null() {
        let base = next.cast::<vk::BaseOutStructure<'_>>();
        if (*base).s_type == vk::StructureType::EXTERNAL_IMAGE_FORMAT_PROPERTIES {
            let ext = &mut *next.cast::<vk::ExternalImageFormatProperties<'_>>();
            ext.external_memory_properties = vk::ExternalMemoryProperties::default();
        }
        next = (*base).p_next.cast();
    }
    match image_format_properties_for(info.format, info.ty, info.tiling, info.usage, info.flags) {
        Ok(props) => {
            (*p_properties).image_format_properties = props;
            vk::Result::SUCCESS
        }
        Err(err) => {
            (*p_properties).image_format_properties = vk::ImageFormatProperties::default();
            err
        }
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceImageFormatProperties2KHR(
    physical: vk::PhysicalDevice,
    p_image_format_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_properties: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    vkGetPhysicalDeviceImageFormatProperties2(physical, p_image_format_info, p_properties)
}

unsafe extern "system-unwind" fn vkEnumerateDeviceExtensionProperties(
    _physical: vk::PhysicalDevice,
    p_layer_name: *const c_char,
    p_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    enumerate_extensions(DEVICE_EXTENSIONS, p_layer_name, p_count, p_properties)
}

// ---------------------------------------------------------------------------
// Surface and Wayland swapchain functions
// ---------------------------------------------------------------------------

const SURFACE_FORMATS: [vk::SurfaceFormatKHR; 4] = [
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::B8G8R8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
    vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    },
];

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSurfaceSupportKHR(
    physical: vk::PhysicalDevice,
    queue_family_index: u32,
    surface: vk::SurfaceKHR,
    p_supported: *mut vk::Bool32,
) -> vk::Result {
    if physical_from_handle(physical).is_none() || p_supported.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    *p_supported = if queue_family_index == 0 {
        vk::TRUE
    } else {
        vk::FALSE
    };
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceWaylandPresentationSupportKHR(
    physical: vk::PhysicalDevice,
    queue_family_index: u32,
    display: *mut WlDisplay,
) -> vk::Bool32 {
    if physical_from_handle(physical).is_none()
        || queue_family_index != 0
        || display.is_null()
        || WaylandApi::get().is_none()
    {
        vk::FALSE
    } else {
        vk::TRUE
    }
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_capabilities: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    if p_surface_capabilities.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if physical_from_handle(physical).is_none() || !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    *p_surface_capabilities = vk::SurfaceCapabilitiesKHR {
        min_image_count: 2,
        max_image_count: 4,
        current_extent: vk::Extent2D {
            width: u32::MAX,
            height: u32::MAX,
        },
        min_image_extent: vk::Extent2D { width: 1, height: 1 },
        max_image_extent: vk::Extent2D {
            width: 4096,
            height: 4096,
        },
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE
            | vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
            | vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED
            | vk::CompositeAlphaFlagsKHR::INHERIT,
        supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED,
    };
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSurfaceFormatsKHR(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_surface_format_count: *mut u32,
    p_surface_formats: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    if p_surface_format_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if physical_from_handle(physical).is_none() || !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    let count = SURFACE_FORMATS.len() as u32;
    if p_surface_formats.is_null() {
        *p_surface_format_count = count;
        return vk::Result::SUCCESS;
    }
    if *p_surface_format_count < count {
        *p_surface_format_count = count;
        return vk::Result::INCOMPLETE;
    }
    std::ptr::copy_nonoverlapping(SURFACE_FORMATS.as_ptr(), p_surface_formats, count as usize);
    *p_surface_format_count = count;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDeviceSurfacePresentModesKHR(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_present_mode_count: *mut u32,
    p_present_modes: *mut vk::PresentModeKHR,
) -> vk::Result {
    if p_present_mode_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if physical_from_handle(physical).is_none() || !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    if p_present_modes.is_null() {
        *p_present_mode_count = 1;
        return vk::Result::SUCCESS;
    }
    if *p_present_mode_count < 1 {
        *p_present_mode_count = 1;
        return vk::Result::INCOMPLETE;
    }
    *p_present_modes = vk::PresentModeKHR::FIFO;
    *p_present_mode_count = 1;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkCreateWaylandSurfaceKHR(
    instance: vk::Instance,
    p_create_info: *const vk::WaylandSurfaceCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_surface: *mut vk::SurfaceKHR,
) -> vk::Result {
    let Some(instance) = instance_from_handle(instance) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_surface.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !instance.wayland_surface {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }
    let info = &*p_create_info;
    if info.display.is_null() || info.surface.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let target = match WaylandTarget::new(
        info.display as *mut WlDisplay,
        info.surface as *mut WlProxy,
    ) {
        Ok(target) => target,
        Err(error) => return map_wayland_error(error),
    };
    let id = next_surface_id();
    boundary::lock(&SURFACES).insert(id, Arc::new(Mutex::new(target)));
    *p_surface = vk::SurfaceKHR::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroySurfaceKHR(
    _instance: vk::Instance,
    surface: vk::SurfaceKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if surface.as_raw() != 0 {
        boundary::lock(&SURFACES).remove(&surface.as_raw());
    }
}

fn allocate_swapchain_image(
    state: &mut DeviceState,
    format: vk::Format,
    extent: vk::Extent2D,
    usage: vk::ImageUsageFlags,
) -> Result<(u64, u64), vk::Result> {
    let Some((bytes_per_pixel, row_pitch, _slice_pitch, size)) = image_geometry(
        vk::ImageType::TYPE_2D,
        format,
        vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        1,
        1,
        1,
    ) else {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    };
    let aligned = align_page(size.max(1));
    let (gem, iova) = alloc_bo(&state.msm, &state.iova, aligned, MSM_BO_WC)
        .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    let memory_id = state.next_handle();
    state.memories.insert(
        memory_id,
        Memory {
            gem,
            size: aligned,
            iova,
            mapped: None,
            allocation_size: aligned,
            host_visible: false,
            mapped_range: None,
        },
    );
    let image_id = state.next_handle();
    state.images.insert(
        image_id,
        Image {
            image_type: vk::ImageType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            format,
            extent: vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            _tiling: vk::ImageTiling::LINEAR,
            _usage: usage,
            _bytes_per_pixel: bytes_per_pixel,
            row_pitch,
            size,
            layouts: LayoutTracker::new(),
            memory: Some(BoundMemory {
                memory: memory_id,
                offset: 0,
                gpu_addr: iova,
            }),
        },
    );
    Ok((image_id, memory_id))
}

fn free_swapchain_image(state: &mut DeviceState, image_id: u64, memory_id: u64) {
    state.images.remove(&image_id);
    state.memories.remove(&memory_id);
}

/// The least number of images in a swapchain. It is also the most.
const SWAPCHAIN_IMAGES: u32 = 4;

unsafe extern "system-unwind" fn vkCreateSwapchainKHR(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_create_info.is_null() || p_swapchain.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if info.surface.as_raw() == 0 || !surface_exists(info.surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    if info.image_extent.width == 0 || info.image_extent.height == 0 {
        return vk::Result::ERROR_OUT_OF_DATE_KHR;
    }
    if info.image_extent.width > 4096
        || info.image_extent.height > 4096
        || info.image_array_layers != 1
    {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !matches!(
        info.image_format,
        vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
    ) {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    if info.present_mode != vk::PresentModeKHR::FIFO {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if info.min_image_count > 4 {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let supported_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED;
    if info.image_usage.intersects(!supported_usage) {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    // One image is on the panel, one waits for the GPU, and the application draws
    // one. The compositor returns an image only at a refresh, so with three
    // images the application waits when a frame takes two refreshes. Vulkan
    // permits more images than the application asks for.
    let image_count = info.min_image_count.max(SWAPCHAIN_IMAGES) as usize;
    let mut state = device.state.lock_state();
    let Some(target_ref) = surface_target(info.surface.as_raw()) else {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    };
    let Ok(target) = target_ref.lock() else {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    };
    let mut image_ids = Vec::with_capacity(image_count);
    let mut memory_ids = Vec::with_capacity(image_count);
    let mut wl_images = Vec::with_capacity(image_count);
    for _ in 0..image_count {
        let (image_id, memory_id) = match allocate_swapchain_image(
            &mut state,
            info.image_format,
            info.image_extent,
            info.image_usage,
        ) {
            Ok(ids) => ids,
            Err(error) => {
                for (image, memory) in image_ids.iter().copied().zip(memory_ids.iter().copied()) {
                    free_swapchain_image(&mut state, image, memory);
                }
                return error;
            }
        };
        image_ids.push(image_id);
        memory_ids.push(memory_id);
        let dmabuf_format = match info.image_format {
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                Some(DmaBufFormat::Argb8888)
            }
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                Some(DmaBufFormat::Abgr8888)
            }
            _ => None,
        };
        let mut dmabuf_image = None;
        if let Some(format) = dmabuf_format {
            if !settings::get().no_dmabuf && target.supports_dmabuf(format) {
                let row_pitch = state
                    .images
                    .get(&image_id)
                    .map(|image| image.row_pitch)
                    .unwrap_or(0);
                if row_pitch <= u32::MAX as u64 {
                    let export = state
                        .memories
                        .get(&memory_id)
                        .map(|memory| memory.gem.export_dmabuf(DRM_CLOEXEC | DRM_RDWR));
                    match export {
                        Some(Ok(fd)) => match target.create_dmabuf_image(
                            format,
                            info.image_extent.width,
                            info.image_extent.height,
                            row_pitch as u32,
                            fd,
                        ) {
                            Ok(image) => dmabuf_image = Some(image),
                            Err(error) => {
                                if settings::get().debug {
                                    eprintln!("a5vk: dmabuf buffer create failed: {error:?}");
                                }
                            }
                        },
                        Some(Err(error)) => {
                            if settings::get().debug {
                                eprintln!("a5vk: dmabuf export failed: {error:?}");
                            }
                        }
                        None => {}
                    }
                }
            }
        }
        if settings::get().debug {
            if let Some(format) = dmabuf_format {
                if dmabuf_image.is_some() {
                    eprintln!("a5vk: swapchain image using dmabuf {format:?}");
                } else {
                    eprintln!("a5vk: swapchain image using wl_shm fallback ({format:?})");
                }
            } else {
                eprintln!("a5vk: swapchain image using wl_shm");
            }
        }
        let wl_image = match dmabuf_image {
            Some(image) => image,
            None => match target.create_shm_image(
                info.image_extent.width,
                info.image_extent.height,
            ) {
                Ok(wl_image) => wl_image,
                Err(error) => {
                    for (image, memory) in image_ids.iter().copied().zip(memory_ids.iter().copied()) {
                        free_swapchain_image(&mut state, image, memory);
                    }
                    return map_wayland_error(error);
                }
            },
        };
        wl_images.push(wl_image);
    }
    let config = match SwapchainConfig::new(
        info.image_extent.width,
        info.image_extent.height,
        info.image_format,
        info.min_image_count.max(1),
        info.present_mode,
    ) {
        Ok(config) => config,
        Err(error) => {
            for (image, memory) in image_ids.iter().copied().zip(memory_ids.iter().copied()) {
                free_swapchain_image(&mut state, image, memory);
            }
            return map_wsi_error(error);
        }
    };
    let swapchain_state = match SwapchainState::new(config, image_count as u32) {
        Ok(state) => state,
        Err(error) => {
            for (image, memory) in image_ids.iter().copied().zip(memory_ids.iter().copied()) {
                free_swapchain_image(&mut state, image, memory);
            }
            return map_wsi_error(error);
        }
    };
    let id = state.next_handle();
    if info.old_swapchain.as_raw() != 0 {
        if let Some(old) = state.swapchains.get_mut(&info.old_swapchain.as_raw()) {
            old.state.retire();
        }
    }
    state.swapchains.insert(
        id,
        Swapchain {
            surface: info.surface.as_raw(),
            queued_presents: 0,
            state: swapchain_state,
            images: image_ids,
            memory_ids,
            wl_images,
            target: Arc::clone(&target_ref),
        },
    );
    *p_swapchain = vk::SwapchainKHR::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroySwapchainKHR(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    let mut state = wait_for_queued_presents(device, &[swapchain]);
    let Some(mut sc) = state.swapchains.remove(&swapchain.as_raw()) else {
        return;
    };
    let images = std::mem::take(&mut sc.images);
    let memory_ids = std::mem::take(&mut sc.memory_ids);
    drop(sc);
    for (image, memory) in images.into_iter().zip(memory_ids) {
        free_swapchain_image(&mut state, image, memory);
    }
}

unsafe extern "system-unwind" fn vkGetSwapchainImagesKHR(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_swapchain_image_count: *mut u32,
    p_swapchain_images: *mut vk::Image,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_swapchain_image_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let state = device.state.lock_state();
    let Some(sc) = state.swapchains.get(&swapchain.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let count = sc.images.len() as u32;
    if p_swapchain_images.is_null() {
        *p_swapchain_image_count = count;
        return vk::Result::SUCCESS;
    }
    let writable = (*p_swapchain_image_count).min(count);
    for (i, image) in sc.images.iter().take(writable as usize).enumerate() {
        *p_swapchain_images.add(i) = vk::Image::from_raw(*image);
    }
    *p_swapchain_image_count = writable;
    if writable < count {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

/// The device group has one device, which presents its own images.
unsafe extern "system-unwind" fn vkGetDeviceGroupPresentCapabilitiesKHR(
    _device: vk::Device,
    p_capabilities: *mut vk::DeviceGroupPresentCapabilitiesKHR<'_>,
) -> vk::Result {
    let Some(capabilities) = p_capabilities.as_mut() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    capabilities.present_mask.fill(0);
    capabilities.present_mask[0] = 1;
    capabilities.modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetDeviceGroupSurfacePresentModesKHR(
    _device: vk::Device,
    surface: vk::SurfaceKHR,
    p_modes: *mut vk::DeviceGroupPresentModeFlagsKHR,
) -> vk::Result {
    if p_modes.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    *p_modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetPhysicalDevicePresentRectanglesKHR(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    p_rect_count: *mut u32,
    p_rects: *mut vk::Rect2D,
) -> vk::Result {
    if p_rect_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if physical_from_handle(physical).is_none() || !surface_exists(surface) {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    }
    write_present_rectangle(p_rect_count, p_rects)
}

/// One rectangle covers the surface. A Wayland surface has no size of its
/// own, so the extent has the special value of `currentExtent`.
unsafe fn write_present_rectangle(p_rect_count: *mut u32, p_rects: *mut vk::Rect2D) -> vk::Result {
    if p_rects.is_null() {
        *p_rect_count = 1;
        return vk::Result::SUCCESS;
    }
    if *p_rect_count == 0 {
        return vk::Result::INCOMPLETE;
    }
    *p_rects = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width: u32::MAX, height: u32::MAX },
    };
    *p_rect_count = 1;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkAcquireNextImage2KHR(
    device: vk::Device,
    p_info: *const vk::AcquireNextImageInfoKHR<'_>,
    p_image_index: *mut u32,
) -> vk::Result {
    // The only valid device mask is 1.
    let Some(info) = p_info.as_ref() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    vkAcquireNextImageKHR(device, info.swapchain, info.timeout, info.semaphore, info.fence, p_image_index)
}

unsafe extern "system-unwind" fn vkAcquireNextImageKHR(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    p_image_index: *mut u32,
) -> vk::Result {
    let _entry_span = trace::span("vk:AcquireNextImage");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_image_index.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let swapchain_id = swapchain.as_raw();
    let acquire_start = diagnostics::submit_profile_enabled().then(std::time::Instant::now);
    let index = wsi::wait_for_acquire(timeout, || {
        let mut state = device.state.lock_state();
        if state.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        let sc = state.swapchains.get_mut(&swapchain_id)
            .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
        if sc.state.is_out_of_date() {
            return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
        }
        if sc.state.is_surface_lost() {
            return Err(vk::Result::ERROR_SURFACE_LOST_KHR);
        }
        let Some(target) = surface_target(sc.surface) else {
            sc.state.mark_surface_lost();
            return Err(vk::Result::ERROR_SURFACE_LOST_KHR);
        };
        let dispatch = match target.try_lock() {
            Ok(target) => target.dispatch_pending(),
            // A different swapchain may be dispatching this queue. Release
            // flags are atomic, so we can inspect them without waiting here.
            Err(TryLockError::WouldBlock) => Ok(()),
            Err(TryLockError::Poisoned(_)) => Err(WaylandError::Protocol),
        };
        if let Err(err) = dispatch {
            sc.state.mark_surface_lost();
            return Err(map_wayland_error(err));
        }
        match sc.state.reserve_with_release(|i| sc.wl_images[i as usize].is_released()) {
            Ok(acquired) => {
                if let Err(result) = device.sync.signal_acquire(semaphore.as_raw(), fence.as_raw()) {
                    sc.state.cancel_acquire(acquired);
                    return Err(result);
                }
                Ok(wsi::AcquireAttempt::Acquired(acquired.index))
            }
            // The compositor cannot release an image before its present. Do
            // not hold the Wayland target, because the present needs it.
            Err(WsiError::ImageInUse) if sc.queued_presents > 0 => {
                Ok(wsi::AcquireAttempt::Busy(AcquireWait::Present(device.executor.generation())))
            }
            Err(WsiError::ImageInUse) => {
                let releases = sc.state.pending_release_indices()
                    .map(|i| sc.wl_images[i].release_flag()).collect::<Vec<_>>();
                Ok(wsi::AcquireAttempt::Busy(AcquireWait::Release(target, releases)))
            }
            Err(err) => Err(map_wsi_error(err)),
        }
    }, |wait, slice_ns| {
        let (target, releases) = match wait {
            AcquireWait::Release(target, releases) => (target, releases),
            AcquireWait::Present(generation) => {
                let slice = std::time::Duration::from_nanos(slice_ns);
                device.executor.wait_for_progress_timeout(generation, slice);
                return Ok(());
            }
        };
        // No device or SURFACES lock is held here. Serialize Wayland dispatch
        // on this target only, and re-check swapchain state after each slice.
        let result = match target.try_lock() {
            Ok(target) => target.wait_any_released(&releases, slice_ns),
            Err(TryLockError::WouldBlock) => {
                // Respect the caller's timeout even if another operation is
                // using the private queue for a lengthy roundtrip.
                std::thread::sleep(std::time::Duration::from_nanos(slice_ns));
                Ok(false)
            }
            Err(TryLockError::Poisoned(_)) => Err(WaylandError::Protocol),
        };
        if let Err(err) = result {
            let mut state = device.state.lock_state();
            if state.is_device_lost() {
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            let sc = state.swapchains.get_mut(&swapchain_id)
                .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if sc.state.is_out_of_date() {
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            sc.state.mark_surface_lost();
            return Err(map_wayland_error(err));
        }
        Ok(())
    });
    match index {
        Ok(index) => {
            if let Some(start) = acquire_start {
                diagnostics::record_acquire(start.elapsed().as_nanos() as u64);
            }
            *p_image_index = index;
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}

/// Wait until the queue thread has done the presents of these swapchains.
fn wait_for_queued_presents<'a>(
    device: &'a Device,
    swapchains: &[vk::SwapchainKHR],
) -> MutexGuard<'a, DeviceState> {
    loop {
        let generation = device.executor.generation();
        let state = device.state.lock_state();
        let queued = swapchains.iter().any(|swapchain| {
            state.swapchains.get(&swapchain.as_raw()).is_some_and(|sc| sc.queued_presents > 0)
        });
        if !queued || !device.executor.busy() {
            return state;
        }
        drop(state);
        device.executor.wait_for_progress(generation);
    }
}

/// Wait until `queued` is false: the queue thread has done the last present.
/// This limits the number of frames that wait, so it is not necessary for the
/// order. It ends early if only the application can continue the queue: a
/// submission waits for a signal, and no GPU work is left that could send it.
/// The thread that presents can be the one that signals.
fn wait_for_present_turn(
    device: &Device,
    queued: impl Fn(&DeviceState) -> bool,
) -> MutexGuard<'_, DeviceState> {
    const SLICE: std::time::Duration = std::time::Duration::from_millis(5);
    loop {
        let generation = device.executor.generation();
        let state = device.state.lock_state();
        if !queued(&state) || !device.executor.busy() {
            return state;
        }
        drop(state);
        device.executor.wait_for_progress_timeout(generation, SLICE);
        // Without progress in the slice, this is not a thread that wakes now.
        if device.executor.generation() == generation
            && device.sync.queue_waits()
            && !device.executor.completing()
        {
            return device.state.lock_state();
        }
    }
}

/// What an acquire waits for when all images are in use.
enum AcquireWait<R> {
    /// The queue thread presents an image.
    Present(u64),
    /// The compositor releases an image.
    Release(Arc<Mutex<WaylandTarget>>, R),
}

/// Do the presents of one `vkQueuePresentKHR` on the queue thread, or on the
/// completion thread if the GPU can still draw the images.
fn finish_presents(
    state_lock: &Arc<Mutex<DeviceState>>,
    sync: &Arc<SyncState>,
    wait_ids: &[u64],
    presents: Vec<(u64, u32)>,
    start: Option<std::time::Instant>,
) {
    if sync.wait_on_queue(|sync| sync.consume_binary(wait_ids, u64::MAX)) != vk::Result::SUCCESS {
        return;
    }
    let mut state = state_lock.lock_state();
    if flush_pending_gpu_hazards(&mut state, "barrier").is_err() {
        return; // The device is lost.
    }
    if !settings::get().overlaps_submits() {
        drop(state);
        return present_images(state_lock, &presents, start);
    }
    let lock = state_lock.clone();
    let queued = enqueue_completion(&state.executor, sync, state_lock, move || {
        present_images(&lock, &presents, start);
    });
    if queued.is_err() {
        let _ = state.mark_device_lost("queue present", "the completion thread did not start");
    }
}

/// The application sees an error at its next acquire or present.
fn present_images(
    state_lock: &Mutex<DeviceState>,
    presents: &[(u64, u32)],
    start: Option<std::time::Instant>,
) {
    let mut state = state_lock.lock_state();
    for &(swapchain, index) in presents {
        if state.is_device_lost() {
            return;
        }
        let result = present_swapchain_image(&mut state, swapchain, index);
        if let Some(sc) = state.swapchains.get_mut(&swapchain) {
            sc.queued_presents = sc.queued_presents.saturating_sub(1);
            if result.is_err_and(|error| error != vk::Result::ERROR_OUT_OF_DATE_KHR) {
                sc.state.mark_surface_lost();
            }
        }
        if result.is_ok() {
            diagnostics::record_present(swapchain, start);
            trace::end_frame();
        }
    }
}

/// Run `work` on the queue thread. A panic there loses the device.
fn enqueue_device_work(
    device: &Device,
    what: &'static str,
    work: impl FnOnce(&Arc<Mutex<DeviceState>>, &Arc<SyncState>) + Send + 'static,
) -> std::io::Result<()> {
    let (state, sync) = (device.state.clone(), device.sync.clone());
    let work = catch_device_loss(what, &device.sync, &device.state, move || work(&state, &sync));
    device.executor.enqueue(Lane::Submit, work)
}

/// A job that marks the device lost if `work` panics.
fn catch_device_loss(
    what: &'static str,
    sync: &Arc<SyncState>,
    state: &Arc<Mutex<DeviceState>>,
    work: impl FnOnce() + Send + 'static,
) -> Box<dyn FnOnce() + Send> {
    let (state, sync) = (state.clone(), sync.clone());
    Box::new(move || {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
            boundary::caught(what, payload);
            boundary::callback(what, || lose_device(&state, &sync, what, "deferred execution panicked"));
        }
    })
}

/// The caller has completed the pending cache work and the draws.
fn present_swapchain_image(
    state: &mut DeviceState,
    swapchain_id: u64,
    index: u32,
) -> Result<(), vk::Result> {
    let (image_id, surface_id, is_dmabuf) = {
        let sc = state.swapchains.get(&swapchain_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image_id = *sc.images.get(index as usize).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let is_dmabuf = sc
            .wl_images
            .get(index as usize)
            .map(|image| image.is_dmabuf())
            .unwrap_or(false);
        (image_id, sc.surface, is_dmabuf)
    };
    if is_dmabuf {
        let sc = state.swapchains.get_mut(&swapchain_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let wl_image = sc.wl_images.get_mut(index as usize).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let target = surface_target(surface_id).ok_or(vk::Result::ERROR_SURFACE_LOST_KHR)?;
        let target = target.lock().map_err(|_| vk::Result::ERROR_SURFACE_LOST_KHR)?;
        unsafe { target.present(wl_image) }.map_err(map_wayland_error)?;
        sc.state.present_pending(index).map_err(map_wsi_error)?;
        return Ok(());
    }
    let (mapped, bound_offset, image_size, geometry) = {
        let image = state.images.get(&image_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let mapped = map_gem_read(&memory.gem)?;
        let geometry = image_geometry_of(image)?;
        (
            mapped,
            bound.offset,
            image.size as usize,
            geometry,
        )
    };
    let result = {
        let src = unsafe {
            std::slice::from_raw_parts(mapped.as_ptr().add(bound_offset as usize), image_size)
        };
        let sc = state.swapchains.get_mut(&swapchain_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let wl_image = sc.wl_images.get_mut(index as usize).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let copy_result = {
            let stride = wl_image.stride;
            let format = match wl_image.kind {
                WlImageKind::Shm(format) => format,
                WlImageKind::DmaBuf(_) => return Err(vk::Result::ERROR_UNKNOWN),
            };
            let shm = wl_image.memory_mut();
            wsi::copy_image_to_shm(
                src,
                &geometry,
                shm,
                stride,
                format,
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Extent3D {
                    width: geometry.width,
                    height: geometry.height,
                    depth: 1,
                },
            )
        };
        match copy_result {
            Ok(()) => {
                let target = surface_target(surface_id).ok_or(vk::Result::ERROR_SURFACE_LOST_KHR)?;
                let target = target.lock().map_err(|_| vk::Result::ERROR_SURFACE_LOST_KHR)?;
                unsafe { target.present(wl_image) }.map_err(map_wayland_error)?;
                sc.state.present_pending(index).map_err(map_wsi_error)?;
                Ok(())
            }
            Err(error) => Err(map_wsi_error(error)),
        }
    };
    // `GemMap::drop` unmaps and issues `gem_cpu_fini` exactly once on all exit paths.
    drop(mapped);
    result
}

unsafe extern "system-unwind" fn vkQueuePresentKHR(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let _entry_span = trace::span("vk:QueuePresent");
    let Some(queue) = queue_from_handle(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if queue.device.is_null() || p_present_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let device = &*queue.device;
    let info = &*p_present_info;
    if info.swapchain_count == 0 || info.p_swapchains.is_null() || info.p_image_indices.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Some(wait_ids) = raw_handles(info.wait_semaphore_count, info.p_wait_semaphores) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if let Err(error) = device.sync.all_binary(&wait_ids) {
        return error;
    }
    let present_start = diagnostics::present_start();
    // A submission that waits for the application is on the queue thread also
    // without this setting. The present must then follow it there.
    if settings::get().async_submit || device.executor.busy() {
        let mut presents = Vec::with_capacity(info.swapchain_count as usize);
        let mut first_error = vk::Result::SUCCESS;
        {
            // At most one frame waits for the GPU. With more, an acquire can
            // take several slow frames, and applications give up after 1 s.
            let swapchains = std::slice::from_raw_parts(info.p_swapchains, info.swapchain_count as usize);
            let mut state = wait_for_present_turn(device, |state| swapchains.iter().any(|swapchain| {
                state.swapchains.get(&swapchain.as_raw()).is_some_and(|sc| sc.queued_presents > 0)
            }));
            if state.is_device_lost() {
                return vk::Result::ERROR_DEVICE_LOST;
            }
            for i in 0..info.swapchain_count as usize {
                let id = (*info.p_swapchains.add(i)).as_raw();
                let result = match state.swapchains.get_mut(&id) {
                    None => vk::Result::ERROR_UNKNOWN,
                    Some(sc) if sc.state.is_surface_lost() => vk::Result::ERROR_SURFACE_LOST_KHR,
                    Some(sc) if sc.state.is_out_of_date() => vk::Result::ERROR_OUT_OF_DATE_KHR,
                    Some(sc) => {
                        sc.queued_presents += 1;
                        presents.push((id, *info.p_image_indices.add(i)));
                        vk::Result::SUCCESS
                    }
                };
                if !info.p_results.is_null() {
                    *info.p_results.add(i) = result;
                }
                if first_error == vk::Result::SUCCESS {
                    first_error = result;
                }
            }
        }
        let queued: Vec<u64> = presents.iter().map(|&(id, _)| id).collect();
        // A present with an error also consumes its semaphores.
        let job = enqueue_device_work(device, "queue present", move |state, sync| {
            finish_presents(state, sync, &wait_ids, presents, present_start);
        });
        if job.is_err() {
            let mut state = device.state.lock_state();
            for id in queued {
                if let Some(sc) = state.swapchains.get_mut(&id) {
                    sc.queued_presents = sc.queued_presents.saturating_sub(1);
                }
            }
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        return first_error;
    }
    device.executor.wait_idle();
    let result = device.sync.consume_binary(&wait_ids, u64::MAX);
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut state = device.state.lock_state();
    if state.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let mut first_error = vk::Result::SUCCESS;
    for i in 0..info.swapchain_count as usize {
        let handle = *info.p_swapchains.add(i);
        let index = *info.p_image_indices.add(i);
        let result = match flush_pending_gpu_hazards(&mut state, "barrier")
            .and_then(|()| present_swapchain_image(&mut state, handle.as_raw(), index)) {
            Ok(()) => vk::Result::SUCCESS,
            Err(error) => error,
        };
        if result == vk::Result::SUCCESS {
            diagnostics::record_present(handle.as_raw(), present_start);
            trace::end_frame();
        }
        if !info.p_results.is_null() {
            *info.p_results.add(i) = result;
        }
        if result != vk::Result::SUCCESS && first_error == vk::Result::SUCCESS {
            first_error = result;
        }
    }
    first_error
}

// ---------------------------------------------------------------------------
// Device and queue functions
// ---------------------------------------------------------------------------

fn align_page(size: u64) -> u64 {
    (size.saturating_add(4095)) & !4095
}

fn alloc_bo(
    msm: &Arc<MsmDevice>,
    iova: &Arc<Mutex<IovaAllocator>>,
    size: u64,
    flags: u32,
) -> std::io::Result<(Gem, u64)> {
    let aligned = size.max(1).checked_add(4095)
        .map(|value| value & !4095)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "GEM size overflow"))?;
    let mut gem = Gem::new(msm.clone(), aligned, flags)?;
    let kernel_iova = gem.iova().unwrap_or(0);
    if kernel_iova != 0 {
        return Ok((gem, kernel_iova));
    }
    let lease = IovaLease::reserve(iova, aligned, 4096)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::Other, "IOVA range exhausted"))?;
    let addr = lease.address();
    gem.assign_iova(lease)?;
    Ok((gem, addr))
}

struct DrawScratch {
    // Drop the optional CPU mapping before closing its GEM.
    mapping: Option<MappedGem>,
    gem: Gem,
    iova: u64,
}

/// Per-draw state deferred until a batched submit completes: the occlusion
/// readback source and the hazard bookkeeping that follows the fence wait.
struct PostDraw {
    occlusion_active: bool,
    completion: Arc<DrawScratch>,
    /// Per-draw GEMs (push-UBO backings and shader private memory) whose
    /// handles and IOVAs are referenced by the batched stream. They must
    /// outlive the deferred submit, so they are moved here and dropped after
    /// the fence wait instead of when `execute_draw` returns. Never read
    /// directly: the field exists for the `Gem::drop` side effect.
    #[allow(dead_code)]
    keep_alive: Vec<Gem>,
}

/// Consecutive graphics draws are packed into one MSM submit. Streams are
/// appended to a single reused command BO at increasing offsets; the BOs and
/// commands accumulate until a non-draw op (or the end of the command buffer)
/// flushes them.
#[derive(Default)]
struct DrawBatch {
    commands: Option<Arc<DrawScratch>>,
    /// The CPU clears this buffer for each draw, so batches cannot share it.
    completion: Option<Arc<DrawScratch>>,
    offset: u64,
    bos: Vec<DrmMsmGemSubmitBo>,
    cmds: Vec<DrmMsmGemSubmitCmd>,
    /// Only with tracing on: where each render pass starts in `cmds`.
    marks: Vec<gpu_time::Mark>,
    post: Vec<PostDraw>,
    /// The target of the last draw, and the pixels of all targets so far.
    target: Option<DrawTarget>,
    target_pixels: u64,
    /// Bytes that copies in this batch write. The CPU cannot read them before
    /// the batch is complete.
    copied_bytes: u64,
    /// Code that the driver does not keep, because `A5VK_CACHE_SHADER_CODE`
    /// is off.
    code: Vec<Arc<ShaderCode>>,
}

/// The address of the first color target and the depth memory of a draw.
type DrawTarget = (Option<u64>, Option<u64>);

impl DrawBatch {
    /// Whether a draw into `target` must start a new submit.
    fn ends_before(&self, target: DrawTarget) -> bool {
        self.target.is_some_and(|last| last != target) && self.target_pixels >= MAX_PENDING_BATCH_PIXELS
    }

    fn enter_target(&mut self, target: DrawTarget, pixels: u64) {
        if self.target.replace(target) != Some(target) {
            self.target_pixels += pixels;
        }
    }

    fn forget_targets(&mut self) {
        (self.target, self.target_pixels) = (None, 0);
    }

    /// The next command belongs to `pass`.
    fn mark(&mut self, pass: Option<gpu_time::Pass>) {
        if self.marks.last().is_none_or(|mark| mark.pass != pass) {
            self.marks.push(gpu_time::Mark { first: self.cmds.len(), pass });
        }
    }
}

/// Each draw waits for its DRM fence while holding DeviceState's mutex.
/// Retain scratch buffers only for that serialized path, and replace the
/// command buffer when a larger stream needs more space.
fn draw_scratch_bo(
    msm: &Arc<MsmDevice>,
    iova: &Arc<Mutex<IovaAllocator>>,
    cached: &mut Option<Arc<DrawScratch>>,
    size: u64,
    reuse: bool,
) -> Result<Arc<DrawScratch>, vk::Result> {
    if reuse {
        if let Some(bo) = cached.as_ref().filter(|bo| bo.gem.size() >= size) {
            return Ok(bo.clone());
        }
    }
    let (gem, addr) = alloc_bo(msm, iova, size, MSM_BO_WC)
        .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    let reuse_mapping = reuse && settings::get().cache_draw_mappings;
    let mapping = if reuse_mapping { gem.map(gem.size(), 0).ok() } else { None };
    let bo = Arc::new(DrawScratch { mapping, gem, iova: addr });
    if reuse {
        *cached = Some(bo.clone());
    }
    Ok(bo)
}

fn allocate_shader_private_memory(
    state: &mut DeviceState,
    per_fiber: u32,
) -> Result<Option<(Gem, u64)>, vk::Result> {
    let bytes = private_memory_bytes(per_fiber).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
    if bytes == 0 {
        return Ok(None);
    }
    alloc_bo(&state.msm.clone(), &state.iova, bytes, MSM_BO_WC)
        .map(Some).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
}

fn write_gem(gem: &Gem, words: &[u32]) -> std::io::Result<()> {
    write_gem_mapped(gem, words, None)
}

fn write_gem_mapped(gem: &Gem, words: &[u32], mapping: Option<&MappedGem>) -> std::io::Result<()> {
    let bytes_len = words.len() * 4;
    if bytes_len as u64 > gem.size() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "command data exceeds GEM size",
        ));
    }
    let temporary = if mapping.is_none() { Some(gem.map(gem.size(), 0)?) } else { None };
    let mapped = mapping.or(temporary.as_ref()).unwrap();
    gem.device().gem_cpu_prep(gem.handle(), MSM_PREP_WRITE | MSM_PREP_NOSYNC)?;
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), mapped.as_ptr(), bytes_len);
    }
    drop(temporary);
    let _ = gem.device().gem_cpu_fini(gem.handle());
    Ok(())
}

/// Write to a buffer that stays mapped. `first` is the first write since the GPU
/// used the buffer: the kernel then reports an error if it still does. The
/// memory is write combined, so the kernel has no cache to clean, and the two
/// calls for each of the other writes would do nothing.
fn write_batch_gem(
    gem: &Gem,
    words: &[u32],
    offset: u64,
    mapping: Option<&MappedGem>,
    first: bool,
) -> std::io::Result<()> {
    let bytes_len = std::mem::size_of_val(words);
    let inside = offset.checked_add(bytes_len as u64).is_some_and(|end| end <= gem.size());
    let Some(mapping) = mapping.filter(|_| !first && inside) else {
        return write_gem_mapped_at(gem, words, offset, mapping);
    };
    // SAFETY: the mapping covers the whole buffer, and the range is inside it.
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr().cast::<u8>(), mapping.as_ptr().add(offset as usize), bytes_len,
        );
    }
    Ok(())
}

/// Like [`write_gem_mapped`] but writes at a byte offset into the GEM, so a
/// single reused command BO can hold several batched draw streams.
fn write_gem_mapped_at(
    gem: &Gem,
    words: &[u32],
    offset: u64,
    mapping: Option<&MappedGem>,
) -> std::io::Result<()> {
    let bytes_len = words.len() * 4;
    if offset.checked_add(bytes_len as u64).map(|v| v > gem.size()).unwrap_or(true) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "command data exceeds GEM size",
        ));
    }
    let temporary = if mapping.is_none() { Some(gem.map(gem.size(), 0)?) } else { None };
    let mapped = mapping.or(temporary.as_ref()).unwrap();
    gem.device().gem_cpu_prep(gem.handle(), MSM_PREP_WRITE | MSM_PREP_NOSYNC)?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            words.as_ptr().cast::<u8>(),
            mapped.as_ptr().add(offset as usize),
            bytes_len,
        );
    }
    drop(temporary);
    let _ = gem.device().gem_cpu_fini(gem.handle());
    Ok(())
}

fn read_gem_range(gem: &Gem, offset: u64, size: u64) -> std::io::Result<Vec<u8>> {
    read_gem_range_mapped(gem, offset, size, None)
}

fn read_gem_range_mapped(
    gem: &Gem,
    offset: u64,
    size: u64,
    mapping: Option<&MappedGem>,
) -> std::io::Result<Vec<u8>> {
    if offset.checked_add(size).map(|v| v > gem.size()).unwrap_or(true) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "read range exceeds GEM size",
        ));
    }
    let temporary = if mapping.is_none() { Some(gem.map(gem.size().max(1), 0)?) } else { None };
    let mapped = mapping.or(temporary.as_ref()).unwrap();
    gem.device().gem_cpu_prep(gem.handle(), MSM_PREP_READ)?;
    let mut out = vec![0u8; size as usize];
    unsafe {
        std::ptr::copy_nonoverlapping(mapped.as_ptr().add(offset as usize), out.as_mut_ptr(), size as usize);
    }
    drop(temporary);
    let _ = gem.device().gem_cpu_fini(gem.handle());
    Ok(out)
}

fn write_gem_range(gem: &Gem, offset: u64, bytes: &[u8]) -> std::io::Result<()> {
    if offset
        .checked_add(bytes.len() as u64)
        .map(|v| v > gem.size())
        .unwrap_or(true)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "write range exceeds GEM size",
        ));
    }
    gem.device().gem_cpu_prep(gem.handle(), MSM_PREP_WRITE | MSM_PREP_NOSYNC)?;
    let mapped = gem.map(gem.size().max(1), 0)?;
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            mapped.as_ptr().add(offset as usize),
            bytes.len(),
        );
    }
    drop(mapped);
    let _ = gem.device().gem_cpu_fini(gem.handle());
    Ok(())
}


unsafe extern "system-unwind" fn vkCreateDevice(
    physical: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    let Some(physical) = physical_from_handle(physical) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_device.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if settings::get().debug {
        eprintln!("a5vk: vkCreateDevice queues={} exts={}", info.queue_create_info_count, info.enabled_extension_count);
    }
    if info.queue_create_info_count == 0 {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !crate::features::enabled_features_supported(info, &supported_core_features()) {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    if has_extension(
        info.enabled_extension_count,
        info.pp_enabled_extension_names,
        |name| extension_listed(DEVICE_EXTENSIONS, name),
    )
    .is_err()
    {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }
    let msm = match MsmDevice::open_path(&physical.path) {
        Ok(msm) => msm,
        Err(err) => {
            if settings::get().debug {
                eprintln!("a5vk: open_path failed: {err:?}");
            }
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
    };
    let msm_info = msm.info().clone();
    let allocator = match IovaAllocator::new(msm_info.va_start, msm_info.va_size) {
        Ok(a) => Arc::new(Mutex::new(a)),
        Err(_) => return vk::Result::ERROR_INITIALIZATION_FAILED,
    };
    let control = match alloc_bo(&msm, &allocator, 4096, MSM_BO_WC) {
        Ok((gem, iova)) => Control { gem, iova, seqno: 0 },
        Err(_) => return vk::Result::ERROR_INITIALIZATION_FAILED,
    };
    crate::compiler::preload();
    let sync = Arc::new(SyncState::default());
    let executor = QueueExecutor::default();
    let border_words = standard_border_color_table();
    let (border_gem, border_iova) = match alloc_bo(&msm, &allocator, (border_words.len() as u64 * 4).max(1024), MSM_BO_WC) {
        Ok(bo) => bo,
        Err(_) => return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    };
    if write_gem(&border_gem, &border_words).is_err() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    let state = new_device_state(
        msm,
        allocator,
        sync,
        executor,
        Some(control),
        Some((border_gem, border_iova)),
        crate::features::robust_buffer_access_enabled(info),
    );
    let timelines = crate::features::timeline_semaphore_enabled(info);
    *p_device = new_device(state, enabled_extensions(info), timelines);
    if settings::get().debug {
        eprintln!("a5vk: vkCreateDevice success");
    }
    vk::Result::SUCCESS
}

/// The state of a new device.
fn new_device_state(
    msm: Arc<MsmDevice>,
    allocator: Arc<Mutex<IovaAllocator>>,
    sync: Arc<SyncState>,
    executor: QueueExecutor,
    control: Option<Control>,
    border_color: Option<(Gem, u64)>,
    robust_buffer_access: bool,
) -> DeviceState {
    DeviceState {
        _info: msm.info().clone(),
        msm,
        robust_buffer_access,
        iova: allocator,
        buffers: HashMap::new(),
        buffer_views: HashMap::new(),
        images: HashMap::new(),
        image_views: HashMap::new(),
        render_passes: HashMap::new(),
        framebuffers: HashMap::new(),
        sync: sync.clone(),
        executor: executor.clone(),
        pipeline_caches: PipelineCaches::new(VENDOR_QUALCOMM, DEVICE_A508),
        query_pools: HashMap::new(),
        active_occlusion_query: None,
        descriptor_templates: DescriptorUpdateTemplates::default(),
        samplers: HashMap::new(),
        memories: HashMap::new(),
        shader_modules: HashMap::new(),
        descriptor_layouts: HashMap::new(),
        pipeline_layouts: HashMap::new(),
        descriptor_pools: HashMap::new(),
        descriptor_sets: HashMap::new(),
        pipelines: HashMap::new(),
        graphics_pipelines: HashMap::new(),
        clear_pipelines: HashMap::new(),
        clear_vs: None,
        depth_upload_vs: None,
        depth_upload_fs: None,
        depth_readback_cs: None,
        buffer_copy_cs: None,
        command_pools: HashMap::new(),
        swapchains: HashMap::new(),
        control,
        border_color,
        draw_commands: None,
        draw_batch: DrawBatch::default(),
        idle_batches: Vec::new(),
        running_batches: 0,
        unwaited_fence: None,
        draw_can_yield: false,
        draw_yielded: false,
        gpu_times: None,
        current_pass: None,
        passes_traced: 0,
        hazards: HazardTracker::new(),
        lost_reason: None,
        gpu_faults: 0,
        fault_query_failed: false,
        next_id: 1,
    }
}

/// A device handle that owns `state`.
fn new_device(state: DeviceState, extensions: Vec<&'static str>, timeline_semaphores: bool) -> vk::Device {
    let queue = Box::new(Queue {
        loader: ICD_LOADER_MAGIC,
        device: ptr::null_mut(),
        family: 0,
        index: 0,
    });
    let mut device = Box::new(Device {
        loader: ICD_LOADER_MAGIC,
        sync: state.sync.clone(),
        executor: state.executor.clone(),
        state: Arc::new(Mutex::new(state)),
        queue,
        extensions,
        timeline_semaphores,
        destroyed_buffers: Mutex::new(Vec::new()),
        dynamic_sets: Mutex::new(HashMap::new()),
    });
    device.queue.device = &mut *device as *mut Device;
    vk::Device::from_raw(handle_from_box(device))
}

unsafe extern "system-unwind" fn vkDestroyDevice(
    device: vk::Device,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if device.as_raw() == 0 {
        return;
    }
    let ptr = device.as_raw() as *mut Device;
    let device = Box::from_raw(ptr);
    // Valid applications wait for the device to become idle first. Wake a
    // pending host-event/semaphore wait as well, so destruction cannot leave
    // a drain thread referencing device-owned resources.
    if device.executor.busy() {
        device.sync.mark_lost();
    }
    device.executor.shutdown();
    drop(device);
}

unsafe extern "system-unwind" fn vkGetDeviceQueue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    if let Some(device) = device_from_handle(device) {
        if queue_family_index == 0 && queue_index == 0 && !p_queue.is_null() {
            let ptr = &*device.queue as *const Queue;
            *p_queue = vk::Queue::from_raw(ptr as u64);
        }
    }
}

unsafe extern "system-unwind" fn vkDeviceWaitIdle(device: vk::Device) -> vk::Result {
    let _entry_span = trace::span("vk:DeviceWaitIdle");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    device.executor.wait_idle();
    let state = device.state.lock_state();
    if state.is_device_lost() {
        vk::Result::ERROR_DEVICE_LOST
    } else {
        vk::Result::SUCCESS
    }
}

// ---------------------------------------------------------------------------
// Buffer and memory functions
// ---------------------------------------------------------------------------

/// The memory that a buffer needs, or `None` if the value is too large. The GPU
/// can load uniform data up to the end of the last unit.
fn buffer_memory_size(size: u64) -> Option<u64> {
    size.max(4096).checked_next_multiple_of(UBO_LOAD_BYTES)
}

unsafe extern "system-unwind" fn vkCreateBuffer(
    device: vk::Device,
    p_create_info: *const vk::BufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_buffer: *mut vk::Buffer,
) -> vk::Result {
    let _entry_span = trace::span("vk:CreateBuffer");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_buffer.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if settings::get().debug {
        eprintln!("a5vk: vkCreateBuffer size={}", info.size);
    }
    if info.size == 0 {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if buffer_memory_size(info.size).is_none() {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    let mut state = device.state.lock_state();
    for id in boundary::lock(&device.destroyed_buffers).drain(..) {
        state.buffers.remove(&id);
    }
    let buffer = Buffer {
        size: info.size,
        _usage: info.usage,
        memory: None,
    };
    let id = state.next_handle();
    state.buffers.insert(id, buffer);
    *p_buffer = vk::Buffer::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyBuffer(
    device: vk::Device,
    buffer: vk::Buffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let _entry_span = trace::span("vk:DestroyBuffer");
    if buffer == vk::Buffer::null() {
        return;
    }
    if let Some(device) = device_from_handle(device) {
        boundary::lock(&device.destroyed_buffers).push(buffer.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCreateBufferView(
    device: vk::Device,
    p_info: *const vk::BufferViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::BufferView,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_info.is_null() || p_view.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    *p_view = vk::BufferView::null();
    let info = &*p_info;
    let Some((_, bytes_per_texel)) = texel_buffer_format(info.format) else {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    };
    let bytes_per_texel = u64::from(bytes_per_texel);
    let mut state = device.state.lock_state();
    let Some(buffer) = state.buffers.get(&info.buffer.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let texel_usage = vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    if buffer._usage.contains(vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER)
        && !storage_texel_buffer_format(info.format)
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    let range = if info.range == vk::WHOLE_SIZE {
        buffer.size.saturating_sub(info.offset) / bytes_per_texel * bytes_per_texel
    } else {
        info.range
    };
    if !buffer._usage.intersects(texel_usage) || info.offset % 64 != 0
        || range == 0 || range % bytes_per_texel != 0 || range / bytes_per_texel > 65536
        || info.offset.checked_add(range).is_none_or(|end| end > buffer.size)
    {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let id = state.next_handle();
    state.buffer_views.insert(id, BufferView {
        binding: BufferBinding { buffer: info.buffer.as_raw(), offset: info.offset, range },
        format: info.format,
    });
    *p_view = vk::BufferView::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyBufferView(
    device: vk::Device,
    view: vk::BufferView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.state.lock_state().buffer_views.remove(&view.as_raw());
    }
}

unsafe extern "system-unwind" fn vkGetBufferMemoryRequirements(
    device: vk::Device,
    buffer: vk::Buffer,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    if p_memory_requirements.is_null() {
        return;
    }
    let state = device.state.lock_state();
    if let Some(buffer) = state.buffers.get(&buffer.as_raw()) {
        *p_memory_requirements = vk::MemoryRequirements {
            // vkCreateBuffer refuses a size that has no result here.
            size: buffer_memory_size(buffer.size).unwrap_or(buffer.size),
            alignment: 4096,
            memory_type_bits: 0b11,
        };
        if settings::get().debug {
            eprintln!("a5vk: buffer req size={} bits={}", (*p_memory_requirements).size, (*p_memory_requirements).memory_type_bits);
        }
    }
}

unsafe extern "system-unwind" fn vkAllocateMemory(
    device: vk::Device,
    p_allocate_info: *const vk::MemoryAllocateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_memory: *mut vk::DeviceMemory,
) -> vk::Result {
    let _entry_span = trace::span("vk:AllocateMemory");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_allocate_info.is_null() || p_memory.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_allocate_info;
    if settings::get().debug {
        eprintln!("a5vk: vkAllocateMemory size={} type={}", info.allocation_size, info.memory_type_index);
    }
    if info.memory_type_index > 1 || info.allocation_size == 0 {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    let mut state = device.state.lock_state();
    let aligned = match info.allocation_size.checked_add(4095) {
        Some(v) => v & !4095,
        None => return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
    };
    // Keep host mappings uncached (write-combined) for now so CPU clear/copy
    // and GPU draw writes are coherent without extra ARM cache maintenance.
    let mem_flags = MSM_BO_WC;
    let (gem, iova) = match alloc_bo(&state.msm, &state.iova, aligned, mem_flags) {
        Ok(bo) => bo,
        Err(err) => {
            if settings::get().debug {
                eprintln!("a5vk: GEM allocation ({aligned}, type {}): {err:?}", info.memory_type_index);
            }
            return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        }
    };
    let memory = Memory {
        gem,
        size: aligned,
        iova,
        mapped: None,
        allocation_size: info.allocation_size,
        host_visible: info.memory_type_index == 0,
        mapped_range: None,
    };
    let id = state.next_handle();
    state.memories.insert(id, memory);
    *p_memory = vk::DeviceMemory::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkFreeMemory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let _entry_span = trace::span("vk:FreeMemory");
    let Some(device) = device_from_handle(device) else {
        return;
    };
    // The kernel can take many milliseconds to unmap and close a large GEM. Do
    // that after the release of the device lock, which all other threads need.
    let memory = device.state.lock_state().memories.remove(&memory.as_raw());
    let _free_span = trace::span("vk:FreeMemory_close");
    drop(memory);
}

unsafe extern "system-unwind" fn vkMapMemory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    _flags: vk::MemoryMapFlags,
    pp_data: *mut *mut std::ffi::c_void,
) -> vk::Result {
    let _entry_span = trace::span("vk:MapMemory");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if pp_data.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut state = device.state.lock_state();
    let Some(mem) = state.memories.get_mut(&memory.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(range) = MappedRange::for_map(
        mem.allocation_size,
        mem.host_visible,
        mem.mapped_range,
        offset,
        size,
    ) else {
        return vk::Result::ERROR_MEMORY_MAP_FAILED;
    };
    // A map does not wait for the GPU: the application does that with a fence.
    let sync = !settings::get().async_submit;
    if sync && mem
        .gem
        .device()
        .gem_cpu_prep(mem.gem.handle(), MSM_PREP_READ | MSM_PREP_WRITE)
        .is_err()
    {
        return vk::Result::ERROR_MEMORY_MAP_FAILED;
    }
    let mapped = mem.gem.map(mem.size, 0);
    let fini = if sync { mem.gem.device().gem_cpu_fini(mem.gem.handle()) } else { Ok(()) };
    match (mapped, fini) {
        (Ok(mapped), Ok(())) => {
            mem.mapped = Some(mapped);
            mem.mapped_range = Some(range);
            *pp_data = mem.pointer().add(range.offset() as usize).cast();
            vk::Result::SUCCESS
        }
        _ => vk::Result::ERROR_MEMORY_MAP_FAILED,
    }
}

unsafe extern "system-unwind" fn vkUnmapMemory(device: vk::Device, memory: vk::DeviceMemory) {
    let _entry_span = trace::span("vk:UnmapMemory");
    if let Some(device) = device_from_handle(device) {
        if let Some(mem) = device
            .state
            .lock_state()
            .memories
            .get_mut(&memory.as_raw())
        {
            mem.mapped_range = None;
            mem.mapped = None;
        }
    }
}

unsafe extern "system-unwind" fn vkBindBufferMemory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    let _entry_span = trace::span("vk:BindBufferMemory");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let mut state = device.state.lock_state();
    let Some(mem) = state.memories.get(&memory.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let mem_iova = mem.iova;
    let mem_size = mem.allocation_size;
    let Some(buffer) = state.buffers.get_mut(&buffer.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if memory_offset % 4096 != 0
        || memory_offset
            .checked_add(buffer.size)
            .map(|v| v > mem_size)
            .unwrap_or(true)
    {
        if settings::get().debug {
            eprintln!(
                "a5vk: bind buffer offset={memory_offset} size={} mem_size={mem_size} invalid",
                buffer.size
            );
        }
        return vk::Result::ERROR_UNKNOWN;
    }
    if settings::get().debug {
        eprintln!("a5vk: bind buffer offset={memory_offset} size={} mem_size={mem_size}", buffer.size);
    }
    buffer.memory = Some(BoundMemory {
        memory: memory.as_raw(),
        offset: memory_offset,
        gpu_addr: mem_iova + memory_offset,
    });
    let _ = mem_size;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkFlushMappedMemoryRanges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    let _entry_span = trace::span("vk:FlushMappedMemoryRanges");
    cache_mapped_ranges(device, count, ranges, MSM_PREP_WRITE | MSM_PREP_NOSYNC)
}

unsafe extern "system-unwind" fn vkInvalidateMappedMemoryRanges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    cache_mapped_ranges(device, count, ranges, MSM_PREP_READ)
}


// ---------------------------------------------------------------------------
// Shader modules, pipeline layouts, and compute pipelines
// ---------------------------------------------------------------------------

fn command_buffer_from_handle(
    command_buffer: vk::CommandBuffer,
) -> Option<&'static mut CommandBuffer> {
    if command_buffer.as_raw() == 0 {
        return None;
    }
    Some(unsafe { &mut *(command_buffer.as_raw() as *mut CommandBuffer) })
}

fn queue_from_handle(queue: vk::Queue) -> Option<&'static mut Queue> {
    if queue.as_raw() == 0 {
        return None;
    }
    Some(unsafe { &mut *(queue.as_raw() as *mut Queue) })
}

/// Whether an image can have its sample count: the same answer as the query gives.
fn samples_are_supported(info: &vk::ImageCreateInfo<'_>) -> bool {
    image_format_properties_for(info.format, info.image_type, info.tiling, info.usage, info.flags)
        .is_ok_and(|properties| properties.sample_counts.contains(info.samples))
}

unsafe extern "system-unwind" fn vkCreateImage(
    device: vk::Device,
    p_create_info: *const vk::ImageCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_image: *mut vk::Image,
) -> vk::Result {
    let _entry_span = trace::span("vk:CreateImage");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_create_info.is_null() || p_image.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if settings::get().debug {
        eprintln!(
            "a5vk: vkCreateImage format={:?} {}x{} mips={} layers={} samples={:?} tiling={:?} usage={:?}",
            info.format.as_raw(),
            info.extent.width,
            info.extent.height,
            info.mip_levels,
            info.array_layers,
            info.samples.as_raw(),
            info.tiling.as_raw(),
            info.usage.as_raw()
        );
    }
    if !matches!(
        info.image_type,
        vk::ImageType::TYPE_1D | vk::ImageType::TYPE_2D | vk::ImageType::TYPE_3D
    ) {
        if settings::get().debug { eprintln!("a5vk: image type unsupported"); }
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    if !supported_format(info.format) {
        if settings::get().debug { eprintln!("a5vk: image format unsupported"); }
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    if ((storage_image_format(info.format).is_some()
            && info.usage.contains(vk::ImageUsageFlags::STORAGE))
        || transfer::is_depth_format(info.format)
        || transfer::bc_block_bytes(info.format).is_some())
        && !image_format_properties_for(info.format, info.image_type, info.tiling, info.usage, info.flags)
            .is_ok_and(|properties| properties.sample_counts.contains(info.samples))
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    if transfer::is_depth_format(info.format) && info.image_type != vk::ImageType::TYPE_2D {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    let samples = match info.samples {
        vk::SampleCountFlags::TYPE_1 => 1,
        vk::SampleCountFlags::TYPE_2 => 2,
        vk::SampleCountFlags::TYPE_4 => 4,
        _ => return vk::Result::ERROR_INITIALIZATION_FAILED,
    };
    if info.extent.width == 0
        || info.extent.height == 0
        || info.extent.depth == 0
        || info.mip_levels == 0
        || info.array_layers == 0
    {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let limits = physical_limits();
    let max_dim = match info.image_type {
        vk::ImageType::TYPE_1D => {
            if info.extent.height != 1
                || info.extent.depth != 1
                || info.extent.width > limits.max_image_dimension1_d
                || info.array_layers > limits.max_image_array_layers
                || samples != 1
                || info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                || info.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE)
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            info.extent.width
        }
        vk::ImageType::TYPE_2D => {
            if info.extent.depth != 1
                || info.array_layers > limits.max_image_array_layers
                || info.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE)
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            if info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
                if info.extent.width != info.extent.height
                    || info.extent.width > limits.max_image_dimension_cube
                    || info.array_layers < 6
                    || samples != 1
                {
                    return vk::Result::ERROR_INITIALIZATION_FAILED;
                }
            } else if info.extent.width > limits.max_image_dimension2_d
                || info.extent.height > limits.max_image_dimension2_d
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            info.extent.width.max(info.extent.height)
        }
        vk::ImageType::TYPE_3D => {
            if info.array_layers != 1
                || samples != 1
                || info.extent.width > limits.max_image_dimension3_d
                || info.extent.height > limits.max_image_dimension3_d
                || info.extent.depth > limits.max_image_dimension3_d
                || info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            info.extent.width.max(info.extent.height).max(info.extent.depth)
        }
        _ => return vk::Result::ERROR_FEATURE_NOT_PRESENT,
    };
    let max_mip_levels = 32 - max_dim.leading_zeros();
    if info.mip_levels > max_mip_levels {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if samples > 1 && info.mip_levels != 1 {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    if samples > 1 && !samples_are_supported(info) {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let Some((bytes_per_pixel, row_pitch, _slice_pitch, size)) = image_geometry(
        info.image_type,
        info.format,
        info.extent,
        info.mip_levels,
        info.array_layers,
        samples,
    ) else {
        return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    };
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.images.insert(
        id,
        Image {
            image_type: info.image_type,
            flags: info.flags,
            format: info.format,
            extent: info.extent,
            mip_levels: info.mip_levels,
            array_layers: info.array_layers,
            samples,
            _tiling: info.tiling,
            _usage: info.usage,
            _bytes_per_pixel: bytes_per_pixel,
            row_pitch,
            size,
            layouts: LayoutTracker::new(),
            memory: None,
        },
    );
    *p_image = vk::Image::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyImage(
    device: vk::Device,
    image: vk::Image,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let _entry_span = trace::span("vk:DestroyImage");
    if let Some(device) = device_from_handle(device) {
        let mut state = device.state.lock_state();
        state.images.remove(&image.as_raw());
    }
}

unsafe extern "system-unwind" fn vkGetImageMemoryRequirements(
    device: vk::Device,
    image: vk::Image,
    p_memory_requirements: *mut vk::MemoryRequirements,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    if p_memory_requirements.is_null() {
        return;
    }
    let state = device.state.lock_state();
    let Some(image) = state.images.get(&image.as_raw()) else {
        return;
    };
    *p_memory_requirements = vk::MemoryRequirements {
        size: image.size,
        alignment: 4096,
        memory_type_bits: 0b11,
    };
    if settings::get().debug {
        eprintln!("a5vk: image req size={} align=4096 bits=0b11", image.size);
    }
}

unsafe extern "system-unwind" fn vkGetImageMemoryRequirements2(
    device: vk::Device,
    p_info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    if p_info.is_null() || p_memory_requirements.is_null() {
        return;
    }
    vkGetImageMemoryRequirements(
        device,
        (*p_info).image,
        &mut (*p_memory_requirements).memory_requirements,
    );
    fill_dedicated_requirements((*p_memory_requirements).p_next);
}

unsafe extern "system-unwind" fn vkGetImageMemoryRequirements2KHR(
    device: vk::Device,
    p_info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    p_memory_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    vkGetImageMemoryRequirements2(device, p_info, p_memory_requirements);
}

unsafe extern "system-unwind" fn vkBindImageMemory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    memory_offset: vk::DeviceSize,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let mut state = device.state.lock_state();
    let Some((memory_size, memory_iova)) = state
        .memories
        .get(&memory.as_raw())
        .map(|m| (m.allocation_size, m.iova))
    else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(image_obj) = state.images.get_mut(&image.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if memory_offset % 4096 != 0
        || memory_offset
            .checked_add(image_obj.size)
            .map(|end| end > memory_size)
            .unwrap_or(true)
    {
        if settings::get().debug {
            eprintln!(
                "a5vk: bind image failed id={} mem={} offset={} size={} memory_size={}",
                image.as_raw(),
                memory.as_raw(),
                memory_offset,
                image_obj.size,
                memory_size
            );
        }
        return vk::Result::ERROR_UNKNOWN;
    }
    if settings::get().debug {
        eprintln!(
            "a5vk: bind image id={} mem={} offset={} size={}",
            image.as_raw(),
            memory.as_raw(),
            memory_offset,
            image_obj.size
        );
    }
    image_obj.memory = Some(BoundMemory {
        memory: memory.as_raw(),
        offset: memory_offset,
        gpu_addr: memory_iova.saturating_add(memory_offset),
    });
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetImageSubresourceLayout(
    device: vk::Device,
    image: vk::Image,
    p_subresource: *const vk::ImageSubresource,
    p_layout: *mut vk::SubresourceLayout,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    if p_subresource.is_null() || p_layout.is_null() {
        return;
    }
    let state = device.state.lock_state();
    let Some(image_obj) = state.images.get(&image.as_raw()) else {
        return;
    };
    let sub = &*p_subresource;
    if sub.mip_level >= image_obj.mip_levels || sub.array_layer >= image_obj.array_layers {
        return;
    }
    let Ok(geometry) = image_geometry_of(image_obj) else {
        return;
    };
    let Ok(offset) = geometry.subresource_offset(sub.mip_level, sub.array_layer) else {
        return;
    };
    let Ok((_, _, row_pitch)) = geometry.mip_extent(sub.mip_level) else {
        return;
    };
    let Ok(slice_pitch) = geometry.mip_slice_pitch(sub.mip_level) else {
        return;
    };
    let Ok(mip_depth) = geometry.mip_depth(sub.mip_level) else {
        return;
    };
    let level_size = slice_pitch.saturating_mul(u64::from(mip_depth));
    *p_layout = vk::SubresourceLayout {
        offset,
        size: level_size,
        row_pitch,
        array_pitch: geometry.layer_stride(),
        depth_pitch: slice_pitch,
    };
}

unsafe extern "system-unwind" fn vkCreateImageView(
    device: vk::Device,
    p_create_info: *const vk::ImageViewCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_view: *mut vk::ImageView,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_create_info.is_null() || p_view.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    let mut state = device.state.lock_state();
    let Some(image) = state.images.get(&info.image.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let base_mip = info.subresource_range.base_mip_level;
    let base_layer = info.subresource_range.base_array_layer;
    if base_mip >= image.mip_levels {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let level_count = if info.subresource_range.level_count == vk::REMAINING_MIP_LEVELS {
        image.mip_levels - base_mip
    } else {
        info.subresource_range.level_count
    };
    if level_count == 0 || base_mip.checked_add(level_count).is_none_or(|end| end > image.mip_levels) {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let available_layers = if image.image_type == vk::ImageType::TYPE_3D
        && matches!(
            info.view_type,
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
        )
    {
        (image.extent.depth >> base_mip.min(31)).max(1)
    } else {
        image.array_layers
    };
    if base_layer >= available_layers {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let layer_count = if info.subresource_range.layer_count == vk::REMAINING_ARRAY_LAYERS {
        available_layers.saturating_sub(base_layer)
    } else {
        info.subresource_range.layer_count
    };
    if layer_count == 0 || base_layer.saturating_add(layer_count) > available_layers {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let view_ok = match (image.image_type, info.view_type) {
        (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D) => layer_count == 1,
        (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D_ARRAY) => true,
        (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D) => layer_count == 1,
        (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY) => true,
        (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE) => {
            image.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) && layer_count == 6
        }
        (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE_ARRAY) => {
            cube_array_enabled() && image.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
                && layer_count % 6 == 0
        }
        (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D) => layer_count == 1,
        (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_2D) => {
            image.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE) && layer_count == 1
        }
        (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_2D_ARRAY) => {
            image.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE)
        }
        _ => false,
    };
    if !view_ok {
        if settings::get().debug {
            eprintln!("a5vk: unsupported image view type {}", info.view_type.as_raw());
        }
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let format = if info.format == vk::Format::UNDEFINED {
        image.format
    } else {
        info.format
    };
    if !supported_format(format)
        || transfer::format_block_extent(format) != transfer::format_block_extent(image.format)
        || (transfer::bc_block_bytes(image.format).is_some()
            && transfer::bc_block_bytes(format) != transfer::bc_block_bytes(image.format))
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    // Report this here. At the submission it would be a lost device.
    if only_read_as_texture(view_usage(info).unwrap_or(image._usage)) {
        match view_layers_are_encodable(image, info.view_type, base_mip, layer_count) {
            Ok(true) => {}
            Ok(false) => return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            Err(error) => return error,
        }
    }
    let id = state.next_handle();
    state.image_views.insert(
        id,
        ImageView {
            image: info.image.as_raw(),
            view_type: info.view_type,
            format,
            aspect: info.subresource_range.aspect_mask,
            base_mip_level: base_mip,
            level_count,
            base_array_layer: base_layer,
            layer_count,
            components: info.components,
        },
    );
    if settings::get().debug {
        eprintln!(
            "a5vk: create image view id={} image={} type={} format={} aspect={}",
            id,
            info.image.as_raw(),
            info.view_type.as_raw(),
            format.as_raw(),
            info.subresource_range.aspect_mask.as_raw()
        );
    }
    *p_view = vk::ImageView::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyImageView(
    device: vk::Device,
    image_view: vk::ImageView,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        let mut state = device.state.lock_state();
        state.image_views.remove(&image_view.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCmdCopyBufferToImage(
    command_buffer: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_image: vk::Image,
    _dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_regions.is_null() {
        return;
    }
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let r = &*p_regions.add(i);
        regions.push(ImageCopyRegion {
            buffer_offset: r.buffer_offset,
            buffer_row_length: r.buffer_row_length,
            buffer_image_height: r.buffer_image_height,
            aspect_mask: r.image_subresource.aspect_mask,
            mip_level: r.image_subresource.mip_level,
            base_array_layer: r.image_subresource.base_array_layer,
            layer_count: r.image_subresource.layer_count,
            image_offset: r.image_offset,
            image_extent: r.image_extent,
        });
    }
    cb.ops.push(CommandOp::CopyBufferToImage {
        buffer: src_buffer.as_raw(),
        image: dst_image.as_raw(),
        regions,
    });
}

unsafe extern "system-unwind" fn vkCmdCopyImage(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    _src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    _dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageCopy,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || (region_count != 0 && p_regions.is_null())
    {
        return;
    }
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let r = &*p_regions.add(i);
        regions.push(ImageImageCopy {
            src_aspect_mask: r.src_subresource.aspect_mask,
            src_mip_level: r.src_subresource.mip_level,
            src_base_array_layer: r.src_subresource.base_array_layer,
            src_layer_count: r.src_subresource.layer_count,
            src_offset: r.src_offset,
            dst_aspect_mask: r.dst_subresource.aspect_mask,
            dst_mip_level: r.dst_subresource.mip_level,
            dst_base_array_layer: r.dst_subresource.base_array_layer,
            dst_layer_count: r.dst_subresource.layer_count,
            dst_offset: r.dst_offset,
            extent: r.extent,
        });
    }
    cb.ops.push(CommandOp::CopyImage {
        src: src_image.as_raw(),
        dst: dst_image.as_raw(),
        regions,
    });
}

unsafe extern "system-unwind" fn vkCmdCopyImageToBuffer(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    _src_image_layout: vk::ImageLayout,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferImageCopy,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if settings::get().debug {
        eprintln!("a5vk: vkCmdCopyImageToBuffer");
    }
    if cb.state != CommandBufferState::Recording || p_regions.is_null() {
        return;
    }
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let r = &*p_regions.add(i);
        regions.push(ImageCopyRegion {
            buffer_offset: r.buffer_offset,
            buffer_row_length: r.buffer_row_length,
            buffer_image_height: r.buffer_image_height,
            aspect_mask: r.image_subresource.aspect_mask,
            mip_level: r.image_subresource.mip_level,
            base_array_layer: r.image_subresource.base_array_layer,
            layer_count: r.image_subresource.layer_count,
            image_offset: r.image_offset,
            image_extent: r.image_extent,
        });
    }
    cb.ops.push(CommandOp::CopyImageToBuffer {
        image: src_image.as_raw(),
        buffer: dst_buffer.as_raw(),
        regions,
    });
}

unsafe fn clear_value_words(value: vk::ClearValue, aspect: vk::ImageAspectFlags) -> [u32; 4] {
    if aspect.contains(vk::ImageAspectFlags::COLOR) { value.color.uint32 }
    else { [value.depth_stencil.depth.to_bits(), value.depth_stencil.stencil, 0, 0] }
}

unsafe extern "system-unwind" fn vkCmdClearAttachments(
    command_buffer: vk::CommandBuffer,
    attachment_count: u32,
    p_attachments: *const vk::ClearAttachment,
    rect_count: u32,
    p_rects: *const vk::ClearRect,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else { return; };
    if cb.state != CommandBufferState::Recording || attachment_count == 0 || rect_count == 0
        || p_attachments.is_null() || p_rects.is_null() {
        return;
    }
    let rects = std::slice::from_raw_parts(p_rects, rect_count as usize);
    for attachment in std::slice::from_raw_parts(p_attachments, attachment_count as usize) {
        let view = if cb.level == vk::CommandBufferLevel::SECONDARY { None }
        else if attachment.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
            cb.render_color_views.get(attachment.color_attachment as usize).copied().flatten()
        } else { cb.render_depth_view };
        cb.ops.push(CommandOp::ClearAttachmentRects {
            view, attachment: attachment.color_attachment, aspect: attachment.aspect_mask,
            value: clear_value_words(attachment.clear_value, attachment.aspect_mask),
            rects: view_rects(rects, cb.render_view_mask),
        });
    }
}

fn subresource_range_from_vk(r: &vk::ImageSubresourceRange) -> SubresourceRange {
    SubresourceRange {
        aspect_mask: r.aspect_mask,
        base_mip_level: r.base_mip_level,
        level_count: if r.level_count == vk::REMAINING_MIP_LEVELS { 0 } else { r.level_count },
        base_array_layer: r.base_array_layer,
        layer_count: if r.layer_count == vk::REMAINING_ARRAY_LAYERS { 0 } else { r.layer_count },
    }
}

unsafe extern "system-unwind" fn vkCmdClearColorImage(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    _image_layout: vk::ImageLayout,
    p_color: *const vk::ClearColorValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_color.is_null() || p_ranges.is_null() {
        return;
    }
    let color = (*p_color).uint32;
    let mut ranges = Vec::with_capacity(range_count as usize);
    for i in 0..range_count as usize {
        let r = &*p_ranges.add(i);
        ranges.push(subresource_range_from_vk(r));
    }
    cb.ops.push(CommandOp::ClearColorImage {
        image: image.as_raw(),
        color,
        ranges,
    });
}

unsafe extern "system-unwind" fn vkCmdClearDepthStencilImage(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    _image_layout: vk::ImageLayout,
    p_depth_stencil: *const vk::ClearDepthStencilValue,
    range_count: u32,
    p_ranges: *const vk::ImageSubresourceRange,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || p_depth_stencil.is_null()
        || (range_count != 0 && p_ranges.is_null())
    {
        return;
    }
    let depth = (*p_depth_stencil).depth;
    let stencil = (*p_depth_stencil).stencil;
    let mut ranges = Vec::with_capacity(range_count as usize);
    for i in 0..range_count as usize {
        let r = &*p_ranges.add(i);
        ranges.push(subresource_range_from_vk(r));
    }
    cb.ops.push(CommandOp::ClearColorImage {
        image: image.as_raw(),
        color: [depth.to_bits(), stencil, 0, 0],
        ranges,
    });
}

unsafe extern "system-unwind" fn vkCmdResolveImage(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    _src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    _dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageResolve,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || (region_count != 0 && p_regions.is_null())
    {
        return;
    }
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let r = &*p_regions.add(i);
        regions.push(ImageImageCopy {
            src_aspect_mask: r.src_subresource.aspect_mask,
            src_mip_level: r.src_subresource.mip_level,
            src_base_array_layer: r.src_subresource.base_array_layer,
            src_layer_count: r.src_subresource.layer_count,
            src_offset: r.src_offset,
            dst_aspect_mask: r.dst_subresource.aspect_mask,
            dst_mip_level: r.dst_subresource.mip_level,
            dst_base_array_layer: r.dst_subresource.base_array_layer,
            dst_layer_count: r.dst_subresource.layer_count,
            dst_offset: r.dst_offset,
            extent: r.extent,
        });
    }
    cb.ops.push(CommandOp::ResolveImage {
        src: src_image.as_raw(),
        dst: dst_image.as_raw(),
        format: None,
        regions,
    });
}

unsafe extern "system-unwind" fn vkCmdBlitImage(
    command_buffer: vk::CommandBuffer,
    src_image: vk::Image,
    _src_image_layout: vk::ImageLayout,
    dst_image: vk::Image,
    _dst_image_layout: vk::ImageLayout,
    region_count: u32,
    p_regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_regions.is_null() {
        return;
    }
    let filter = if filter == vk::Filter::LINEAR || filter == vk::Filter::CUBIC_EXT {
        BlitFilter::Linear
    } else {
        BlitFilter::Nearest
    };
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let r = &*p_regions.add(i);
        regions.push(ImageBlitRegion {
            src_aspect_mask: r.src_subresource.aspect_mask,
            src_mip_level: r.src_subresource.mip_level,
            src_base_array_layer: r.src_subresource.base_array_layer,
            src_layer_count: r.src_subresource.layer_count,
            src_offsets: r.src_offsets,
            dst_aspect_mask: r.dst_subresource.aspect_mask,
            dst_mip_level: r.dst_subresource.mip_level,
            dst_base_array_layer: r.dst_subresource.base_array_layer,
            dst_layer_count: r.dst_subresource.layer_count,
            dst_offsets: r.dst_offsets,
        });
    }
    cb.ops.push(CommandOp::BlitImage {
        src: src_image.as_raw(),
        dst: dst_image.as_raw(),
        regions,
        filter,
    });
}

/// Find the images of one subpass in a framebuffer.
fn subpass_targets(
    subpass: &Subpass,
    framebuffer: &[u64],
    views: &HashMap<u64, ImageView>,
    images: &HashMap<u64, Image>,
    area: vk::Rect2D,
) -> SubpassTargets {
    let view_of = |index: u32| framebuffer.get(index as usize).copied();
    let image_of = |view: u64| views.get(&view).map(|view| view.image);
    let depth_view = subpass.depth_attachment.and_then(view_of);
    let image = first_color_view(&subpass.color_attachments, framebuffer).and_then(image_of);
    let source = image.and_then(|id| images.get(&id));
    SubpassTargets {
        clears: Vec::new(),
        color_views: subpass.color_attachments.iter().map(|&index| view_of(index)).collect(),
        depth_view,
        image,
        depth: depth_view.and_then(image_of),
        samples: source.map_or(1, |image| image.samples),
        view_mask: subpass.view_mask,
        resolves: subpass.resolves.iter().flat_map(|&pair| {
            views_of(subpass.view_mask).map(move |view| (pair, view))
        }).filter_map(|((color, resolve), view)| {
            let src = views.get(&view_of(color)?)?;
            let dst = views.get(&view_of(resolve)?)?;
            let mut region = resolve_region(
                src, images.get(&src.image)?.extent, dst, images.get(&dst.image)?.extent, area)?;
            if subpass.view_mask != 0 {
                region.src_base_array_layer += view;
                region.dst_base_array_layer += view;
                (region.src_layer_count, region.dst_layer_count) = (1, 1);
            }
            Some(ResolveTarget { src: src.image, dst: dst.image, format: src.format, region })
        }).collect(),
    }
}

/// The resolve of one attachment into another, for the level and the layers of
/// their views. It covers the part of the render area that both levels have, or
/// is `None` if they have no such part.
fn resolve_region(
    src: &ImageView, src_extent: vk::Extent3D, dst: &ImageView, dst_extent: vk::Extent3D, area: vk::Rect2D,
) -> Option<ImageImageCopy> {
    let size = |extent: u32, view: &ImageView| (extent >> view.base_mip_level).max(1);
    // One axis. The sum of any offset and length of an area fits in `i64`.
    let clip = |offset: i32, length: u32, src_size: u32, dst_size: u32| {
        let start = i64::from(offset).max(0);
        let end = (i64::from(offset) + i64::from(length)).min(i64::from(src_size.min(dst_size)));
        (end > start).then(|| (start as i32, (end - start) as u32))
    };
    let (x, width) = clip(area.offset.x, area.extent.width,
        size(src_extent.width, src), size(dst_extent.width, dst))?;
    let (y, height) = clip(area.offset.y, area.extent.height,
        size(src_extent.height, src), size(dst_extent.height, dst))?;
    let layers = src.layer_count.min(dst.layer_count);
    let offset = vk::Offset3D { x, y, z: 0 };
    Some(ImageImageCopy {
        src_aspect_mask: vk::ImageAspectFlags::COLOR,
        src_mip_level: src.base_mip_level,
        src_base_array_layer: src.base_array_layer,
        src_layer_count: layers,
        src_offset: offset,
        dst_aspect_mask: vk::ImageAspectFlags::COLOR,
        dst_mip_level: dst.base_mip_level,
        dst_base_array_layer: dst.base_array_layer,
        dst_layer_count: layers,
        dst_offset: offset,
        extent: vk::Extent3D { width, height, depth: 1 },
    })
}

/// The part that both create commands share.
unsafe fn create_render_pass(
    device: vk::Device,
    description: Result<render_pass::Description, vk::Result>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let pass = match description.and_then(|description| render_pass::build(&description)) {
        Ok(pass) => pass,
        Err(error) => return error,
    };
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.render_passes.insert(id, pass);
    *p_render_pass = vk::RenderPass::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkCreateRenderPass(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    if p_create_info.is_null() || p_render_pass.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    create_render_pass(device, render_pass::read(&*p_create_info), p_render_pass)
}

unsafe extern "system-unwind" fn vkCreateRenderPass2KHR(
    device: vk::Device,
    p_create_info: *const vk::RenderPassCreateInfo2<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_render_pass: *mut vk::RenderPass,
) -> vk::Result {
    if p_create_info.is_null() || p_render_pass.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    create_render_pass(device, render_pass::read2(&*p_create_info), p_render_pass)
}

unsafe extern "system-unwind" fn vkDestroyRenderPass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.state.lock_state().render_passes.remove(&render_pass.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCreateFramebuffer(
    device: vk::Device,
    p_create_info: *const vk::FramebufferCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_create_info.is_null() || p_framebuffer.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    let mut state = device.state.lock_state();
    let Some(render_pass) = state.render_passes.get(&info.render_pass.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let mut attachments = Vec::with_capacity(info.attachment_count as usize);
    for i in 0..info.attachment_count as usize {
        let view = (*info.p_attachments.add(i)).as_raw();
        let Some(image_view) = state.image_views.get(&view) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let Some(image) = state.images.get(&image_view.image) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        if render_pass.attachment_samples.get(i).copied() != Some(image.samples) {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        attachments.push(view);
    }
    let attachment_samples = render_pass.attachment_samples.clone();
    let id = state.next_handle();
    state.framebuffers.insert(
        id,
        Framebuffer {
            attachments,
            attachment_samples,
            layers: info.layers,
        },
    );
    *p_framebuffer = vk::Framebuffer::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyFramebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.state.lock_state().framebuffers.remove(&framebuffer.as_raw());
    }
}

/// The render area of the one physical device: a device group structure
/// replaces the area of the begin info.
unsafe fn render_area(info: &vk::RenderPassBeginInfo<'_>) -> vk::Rect2D {
    render_pass::chain(info.p_next)
        .find(|base| base.s_type == vk::StructureType::DEVICE_GROUP_RENDER_PASS_BEGIN_INFO)
        .map(|base| &*std::ptr::from_ref(base).cast::<vk::DeviceGroupRenderPassBeginInfo<'_>>())
        .filter(|group| group.device_render_area_count != 0 && !group.p_device_render_areas.is_null())
        .map_or(info.render_area, |group| *group.p_device_render_areas)
}

unsafe extern "system-unwind" fn vkCmdBeginRenderPass(
    command_buffer: vk::CommandBuffer,
    p_render_pass_begin: *const vk::RenderPassBeginInfo<'_>,
    _contents: vk::SubpassContents,
) {
    begin_render_pass(command_buffer, p_render_pass_begin);
}

// The subpass structures of the KHR commands have only the contents, which the
// old commands give as a value, and structures of extensions that a5vk lacks.
unsafe extern "system-unwind" fn vkCmdBeginRenderPass2KHR(
    command_buffer: vk::CommandBuffer,
    p_render_pass_begin: *const vk::RenderPassBeginInfo<'_>,
    _p_subpass_begin_info: *const vk::SubpassBeginInfo<'_>,
) {
    begin_render_pass(command_buffer, p_render_pass_begin);
}

unsafe fn begin_render_pass(
    command_buffer: vk::CommandBuffer,
    p_render_pass_begin: *const vk::RenderPassBeginInfo<'_>,
) {
    let _entry_span = trace::span("rec:BeginRenderPass");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if settings::get().debug {
        eprintln!("a5vk: vkCmdBeginRenderPass");
    }
    if cb.state != CommandBufferState::Recording || cb.level != vk::CommandBufferLevel::PRIMARY {
        return;
    }
    if p_render_pass_begin.is_null() {
        return;
    }
    let info = &*p_render_pass_begin;
    let Some(cb_device) = cb.device.as_ref() else {
        return;
    };
    let state = cb_device.state.lock_state();
    let Some(fb) = state.framebuffers.get(&info.framebuffer.as_raw()) else {
        return;
    };
    let Some(rp) = state.render_passes.get(&info.render_pass.as_raw()) else {
        return;
    };
    if !fb.fits(rp) {
        return;
    }
    let area = render_area(info);
    cb.render_extent = Some((area.extent.width.max(1), area.extent.height.max(1)));
    // The clear values are not valid after this command, so the clears of all
    // subpasses are made here. Each is recorded when its subpass starts.
    let clear_of = |attachment: u32, views: u32| {
        let i = attachment as usize;
        let view_id = *fb.attachments.get(i)?;
        let view = state.image_views.get(&view_id)?;
        let mut aspect = vk::ImageAspectFlags::empty();
        if rp.attachments.get(i) == Some(&vk::AttachmentLoadOp::CLEAR) {
            aspect |= attachment_aspects(view.format) & !vk::ImageAspectFlags::STENCIL;
        }
        if rp.stencil_load_ops.get(i) == Some(&vk::AttachmentLoadOp::CLEAR) {
            aspect |= attachment_aspects(view.format) & vk::ImageAspectFlags::STENCIL;
        }
        if aspect.is_empty() {
            return None;
        }
        let value = if i < info.clear_value_count as usize && !info.p_clear_values.is_null() {
            clear_value_words(*info.p_clear_values.add(i), aspect)
        } else { [0; 4] };
        Some(CommandOp::ClearAttachmentRects {
            view: Some(view_id), attachment: 0, aspect, value,
            rects: view_rects(&[vk::ClearRect { rect: area, base_array_layer: 0,
                layer_count: fb.layers }], views),
        })
    };
    cb.pending_subpasses = rp.subpasses.iter()
        .map(|subpass| SubpassTargets {
            clears: subpass.first_uses.iter().filter_map(|&(index, views)| clear_of(index, views)).collect(),
            ..subpass_targets(subpass, &fb.attachments, &state.image_views, &state.images, area)
        })
        .collect();
    trace::count("passes", 1);
    if trace::enabled() {
        cb.ops.push(CommandOp::TracePass { extent: cb.render_extent });
    }
    trace::count("pass_pixels", u64::from(area.extent.width) * u64::from(area.extent.height));
    if diagnostics::op_profile_enabled() {
        let format_of = |view_id: Option<&u64>| view_id.and_then(|id| state.image_views.get(id))
            .map_or("none".to_owned(), |view| view.format.as_raw().to_string());
        let first = rp.subpasses.first();
        let color_view = first.and_then(|subpass| first_color_view(&subpass.color_attachments, &fb.attachments));
        let color = format_of(color_view.as_ref());
        let depth = format_of(first.and_then(|subpass| subpass.depth_attachment)
            .and_then(|index| fb.attachments.get(index as usize)));
        let loads: Vec<i32> = rp.attachments.iter().map(|op| op.as_raw()).collect();
        let line = format!(
            "pass color={color} depth={depth} extent={}x{} samples={} colors={} load={loads:?}",
            area.extent.width, area.extent.height,
            cb.pending_subpasses.front().map_or(1, |targets| targets.samples),
            first.map_or(0, |subpass| subpass.color_attachments.len()),
        );
        diagnostics::op_note_once(line.clone(), || line);
    }
    drop(state);
    cb.start_subpass();
}

unsafe extern "system-unwind" fn vkCmdEndRenderPass(command_buffer: vk::CommandBuffer) {
    end_render_pass(command_buffer);
}

unsafe extern "system-unwind" fn vkCmdEndRenderPass2KHR(
    command_buffer: vk::CommandBuffer,
    _p_subpass_end_info: *const vk::SubpassEndInfo<'_>,
) {
    end_render_pass(command_buffer);
}

unsafe fn end_render_pass(command_buffer: vk::CommandBuffer) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.level == vk::CommandBufferLevel::PRIMARY {
            cb.finish_subpass();
            cb.pending_subpasses.clear();
            cb.render_extent = None;
            if trace::enabled() {
                cb.ops.push(CommandOp::TracePass { extent: None });
            }
        }
    }
}

unsafe extern "system-unwind" fn vkCmdNextSubpass(
    command_buffer: vk::CommandBuffer,
    _contents: vk::SubpassContents,
) {
    next_subpass(command_buffer);
}

unsafe extern "system-unwind" fn vkCmdNextSubpass2KHR(
    command_buffer: vk::CommandBuffer,
    _p_subpass_begin_info: *const vk::SubpassBeginInfo<'_>,
    _p_subpass_end_info: *const vk::SubpassEndInfo<'_>,
) {
    next_subpass(command_buffer);
}

unsafe fn next_subpass(command_buffer: vk::CommandBuffer) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.level == vk::CommandBufferLevel::PRIMARY && !cb.pending_subpasses.is_empty() {
            cb.finish_subpass();
            cb.start_subpass();
        }
    }
}

fn vertex_format_from_vk(format: vk::Format) -> Option<VertexFormat> {
    match format {
        vk::Format::R8_UNORM => Some(VertexFormat::R8Unorm),
        vk::Format::R8_SNORM => Some(VertexFormat::R8Snorm),
        vk::Format::R8_UINT => Some(VertexFormat::R8Uint),
        vk::Format::R8_SINT => Some(VertexFormat::R8Sint),
        vk::Format::R8G8_UNORM => Some(VertexFormat::R8G8Unorm),
        vk::Format::R8G8_SNORM => Some(VertexFormat::R8G8Snorm),
        vk::Format::R8G8_UINT => Some(VertexFormat::R8G8Uint),
        vk::Format::R8G8_SINT => Some(VertexFormat::R8G8Sint),
        vk::Format::R8G8B8A8_UNORM | vk::Format::A8B8G8R8_UNORM_PACK32 => {
            Some(VertexFormat::R8G8B8A8Unorm)
        }
        vk::Format::B8G8R8A8_UNORM => Some(VertexFormat::B8G8R8A8Unorm),
        vk::Format::R8G8B8A8_SNORM | vk::Format::A8B8G8R8_SNORM_PACK32 => {
            Some(VertexFormat::R8G8B8A8Snorm)
        }
        vk::Format::R8G8B8A8_UINT | vk::Format::A8B8G8R8_UINT_PACK32 => {
            Some(VertexFormat::R8G8B8A8Uint)
        }
        vk::Format::R8G8B8A8_SINT | vk::Format::A8B8G8R8_SINT_PACK32 => {
            Some(VertexFormat::R8G8B8A8Sint)
        }
        vk::Format::A2B10G10R10_UNORM_PACK32 => Some(VertexFormat::A2B10G10R10Unorm),
        vk::Format::A2B10G10R10_UINT_PACK32 => Some(VertexFormat::A2B10G10R10Uint),
        vk::Format::R16_UNORM => Some(VertexFormat::R16Unorm),
        vk::Format::R16_SNORM => Some(VertexFormat::R16Snorm),
        vk::Format::R16_SFLOAT => Some(VertexFormat::R16Sfloat),
        vk::Format::R16_UINT => Some(VertexFormat::R16Uint),
        vk::Format::R16_SINT => Some(VertexFormat::R16Sint),
        vk::Format::R16G16_UNORM => Some(VertexFormat::R16G16Unorm),
        vk::Format::R16G16_SNORM => Some(VertexFormat::R16G16Snorm),
        vk::Format::R16G16_SFLOAT => Some(VertexFormat::R16G16Sfloat),
        vk::Format::R16G16_UINT => Some(VertexFormat::R16G16Uint),
        vk::Format::R16G16_SINT => Some(VertexFormat::R16G16Sint),
        vk::Format::R16G16B16A16_UNORM => Some(VertexFormat::R16G16B16A16Unorm),
        vk::Format::R16G16B16A16_SNORM => Some(VertexFormat::R16G16B16A16Snorm),
        vk::Format::R16G16B16A16_SFLOAT => Some(VertexFormat::R16G16B16A16Sfloat),
        vk::Format::R16G16B16A16_UINT => Some(VertexFormat::R16G16B16A16Uint),
        vk::Format::R16G16B16A16_SINT => Some(VertexFormat::R16G16B16A16Sint),
        vk::Format::R32_SFLOAT => Some(VertexFormat::R32Sfloat),
        vk::Format::R32_UINT => Some(VertexFormat::R32Uint),
        vk::Format::R32_SINT => Some(VertexFormat::R32Sint),
        vk::Format::R32G32_SFLOAT => Some(VertexFormat::R32G32Sfloat),
        vk::Format::R32G32_UINT => Some(VertexFormat::R32G32Uint),
        vk::Format::R32G32_SINT => Some(VertexFormat::R32G32Sint),
        vk::Format::R32G32B32_SFLOAT => Some(VertexFormat::R32G32B32Sfloat),
        vk::Format::R32G32B32_UINT => Some(VertexFormat::R32G32B32Uint),
        vk::Format::R32G32B32_SINT => Some(VertexFormat::R32G32B32Sint),
        vk::Format::R32G32B32A32_SFLOAT => Some(VertexFormat::R32G32B32A32Sfloat),
        vk::Format::R32G32B32A32_UINT => Some(VertexFormat::R32G32B32A32Uint),
        vk::Format::R32G32B32A32_SINT => Some(VertexFormat::R32G32B32A32Sint),
        _ => None,
    }
}

fn topology_from_vk(topology: vk::PrimitiveTopology) -> Option<u32> {
    match topology {
        vk::PrimitiveTopology::TRIANGLE_LIST => Some(4),
        vk::PrimitiveTopology::TRIANGLE_STRIP => Some(6),
        vk::PrimitiveTopology::TRIANGLE_FAN => Some(5),
        vk::PrimitiveTopology::LINE_LIST => Some(2),
        vk::PrimitiveTopology::LINE_STRIP => Some(3),
        vk::PrimitiveTopology::POINT_LIST => Some(9),
        _ => None,
    }
}

fn blend_factor_to_a5xx(factor: vk::BlendFactor) -> Option<u32> {
    // A5xx `adreno_rb_blend_factor` encodings.
    match factor {
        vk::BlendFactor::ZERO => Some(0),
        vk::BlendFactor::ONE => Some(1),
        vk::BlendFactor::SRC_COLOR => Some(4),
        vk::BlendFactor::ONE_MINUS_SRC_COLOR => Some(5),
        vk::BlendFactor::SRC_ALPHA => Some(6),
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA => Some(7),
        vk::BlendFactor::DST_COLOR => Some(8),
        vk::BlendFactor::ONE_MINUS_DST_COLOR => Some(9),
        vk::BlendFactor::DST_ALPHA => Some(10),
        vk::BlendFactor::ONE_MINUS_DST_ALPHA => Some(11),
        vk::BlendFactor::CONSTANT_COLOR => Some(12),
        vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR => Some(13),
        vk::BlendFactor::CONSTANT_ALPHA => Some(14),
        vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA => Some(15),
        vk::BlendFactor::SRC_ALPHA_SATURATE => Some(16),
        vk::BlendFactor::SRC1_COLOR => Some(20),
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR => Some(21),
        vk::BlendFactor::SRC1_ALPHA => Some(22),
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA => Some(23),
        _ => None,
    }
}

fn blend_op_to_a5xx(op: vk::BlendOp) -> Option<u32> {
    match op {
        vk::BlendOp::ADD => Some(0),
        vk::BlendOp::SUBTRACT => Some(1),
        vk::BlendOp::REVERSE_SUBTRACT => Some(2),
        vk::BlendOp::MIN => Some(3),
        vk::BlendOp::MAX => Some(4),
        _ => None,
    }
}

fn color_format_from_vk(format: vk::Format) -> Option<ColorFormat> {
    match transfer::canonical_color_format(format) {
        vk::Format::R8_UNORM => Some(ColorFormat::R8Unorm),
        vk::Format::R8_UINT => Some(ColorFormat::R8Uint),
        vk::Format::R8_SINT => Some(ColorFormat::R8Sint),
        vk::Format::R8G8_UNORM => Some(ColorFormat::Rg8Unorm),
        vk::Format::R8G8_UINT => Some(ColorFormat::Rg8Uint),
        vk::Format::R8G8_SINT => Some(ColorFormat::Rg8Sint),
        vk::Format::B4G4R4A4_UNORM_PACK16 => Some(ColorFormat::B4g4r4a4Unorm),
        vk::Format::R5G6B5_UNORM_PACK16 => Some(ColorFormat::R5g6b5Unorm),
        vk::Format::A1R5G5B5_UNORM_PACK16 => Some(ColorFormat::A1r5g5b5Unorm),
        vk::Format::A2B10G10R10_UNORM_PACK32 => Some(ColorFormat::A2b10g10r10Unorm),
        vk::Format::A2B10G10R10_UINT_PACK32 => Some(ColorFormat::A2b10g10r10Uint),
        vk::Format::R16_SFLOAT => Some(ColorFormat::R16Sfloat),
        vk::Format::R16_UINT => Some(ColorFormat::R16Uint),
        vk::Format::R16_SINT => Some(ColorFormat::R16Sint),
        vk::Format::R16G16_SFLOAT => Some(ColorFormat::Rg16Sfloat),
        vk::Format::R16G16_UINT => Some(ColorFormat::Rg16Uint),
        vk::Format::R16G16_SINT => Some(ColorFormat::Rg16Sint),
        vk::Format::R16G16B16A16_SFLOAT => Some(ColorFormat::Rgba16Sfloat),
        vk::Format::R16G16B16A16_UINT => Some(ColorFormat::Rgba16Uint),
        vk::Format::R16G16B16A16_SINT => Some(ColorFormat::Rgba16Sint),
        vk::Format::R32_SFLOAT => Some(ColorFormat::R32Sfloat),
        vk::Format::R32_UINT => Some(ColorFormat::R32Uint),
        vk::Format::R32_SINT => Some(ColorFormat::R32Sint),
        vk::Format::R32G32_SFLOAT => Some(ColorFormat::Rg32Sfloat),
        vk::Format::R32G32_UINT => Some(ColorFormat::Rg32Uint),
        vk::Format::R32G32_SINT => Some(ColorFormat::Rg32Sint),
        vk::Format::R8G8B8A8_UINT => Some(ColorFormat::Rgba8Uint),
        vk::Format::R8G8B8A8_SINT => Some(ColorFormat::Rgba8Sint),
        vk::Format::R32G32B32A32_SFLOAT => Some(ColorFormat::Rgba32Sfloat),
        vk::Format::R32G32B32A32_UINT => Some(ColorFormat::Rgba32Uint),
        vk::Format::R32G32B32A32_SINT => Some(ColorFormat::Rgba32Sint),
        vk::Format::R8G8B8A8_UNORM => Some(ColorFormat::Rgba8Unorm),
        vk::Format::R8G8B8A8_SRGB => Some(ColorFormat::Rgba8Srgb),
        vk::Format::B8G8R8A8_UNORM => Some(ColorFormat::Bgra8Unorm),
        vk::Format::B8G8R8A8_SRGB => Some(ColorFormat::Bgra8Srgb),
        _ => None,
    }
}

struct TextureFormatInfo {
    tfmt: u32,
    srgb: bool,
    swizzle: [u32; 4],
    swap: u32,
}

fn base_texture_format_info(format: vk::Format) -> Option<TextureFormatInfo> {
    // Values match Mesa's fd5_format.c table: TFMT5 encodings, color swap,
    // and the composed component swizzle for an identity sampler view.
    match format {
        vk::Format::B4G4R4A4_UNORM_PACK16 => Some(TextureFormatInfo {
            tfmt: 0x08, srgb: false, swizzle: [1, 2, 3, 0], swap: 0,
        }),
        vk::Format::R5G6B5_UNORM_PACK16 => Some(TextureFormatInfo {
            tfmt: 0x0e, srgb: false, swizzle: [2, 1, 0, 5], swap: 0,
        }),
        vk::Format::A1R5G5B5_UNORM_PACK16 => Some(TextureFormatInfo {
            tfmt: 0x0a, srgb: false, swizzle: [2, 1, 0, 3], swap: 0,
        }),
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => Some(TextureFormatInfo {
            tfmt: 0x35, // TFMT5_9_9_9_E5_FLOAT
            srgb: false, swizzle: [0, 1, 2, 5], swap: 0,
        }),
        vk::Format::R32_UINT => Some(TextureFormatInfo {
            tfmt: 0x4b, // TFMT5_32_UINT
            srgb: false,
            swizzle: [0, 4, 4, 5],
            swap: 0,
        }),
        vk::Format::R8_UNORM => Some(TextureFormatInfo {
            tfmt: 3, // TFMT5_8_UNORM
            srgb: false,
            swizzle: [0, 4, 4, 5], // X, ZERO, ZERO, ONE
            swap: 0,               // WZYX
        }),
        vk::Format::R8G8B8A8_UINT | vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => Some(TextureFormatInfo {
            tfmt: match format {
                vk::Format::R8G8B8A8_UINT => 0x33,
                vk::Format::R32G32B32A32_SFLOAT => 0x82,
                vk::Format::R32G32B32A32_UINT => 0x83,
                _ => 0x84,
            },
            srgb: false,
            swizzle: [0, 1, 2, 3],
            swap: 0,
        }),
        vk::Format::R8G8B8A8_UNORM => Some(TextureFormatInfo {
            tfmt: 48, // TFMT5_8_8_8_8_UNORM
            srgb: false,
            swizzle: [0, 1, 2, 3], // XYZW
            swap: 0,
        }),
        vk::Format::R8G8B8A8_SRGB => Some(TextureFormatInfo {
            tfmt: 48,
            srgb: true,
            swizzle: [0, 1, 2, 3],
            swap: 0,
        }),
        vk::Format::B8G8R8A8_UNORM => Some(TextureFormatInfo {
            tfmt: 48,
            srgb: false,
            swizzle: [2, 1, 0, 3], // ZYXW, matching PIPE_FORMAT_B8G8R8A8_*
            swap: 0,               // Sampler swizzle handles BGRA
        }),
        vk::Format::B8G8R8A8_SRGB => Some(TextureFormatInfo {
            tfmt: 48,
            srgb: true,
            swizzle: [2, 1, 0, 3],
            swap: 0,
        }),
        _ => None,
    }
}

/// Buffer textures have the same A5xx format and component encodings as
/// sampled images but do not require color attachment or image-copy support.
fn texel_buffer_format(format: vk::Format) -> Option<(TextureFormatInfo, u32)> {
    if let (Some(info), Some(bpp)) = (base_texture_format_info(format), transfer::bytes_per_pixel(format)) {
        return Some((info, bpp));
    }
    // The packed Vulkan RGBA formats put R in the least significant byte on
    // this little-endian device, just like the corresponding unpacked RGBA.
    let (tfmt, bpp, channels, srgb) = match format {
        vk::Format::R8_SNORM => (0x04, 1, 1, false),
        vk::Format::R8_UINT => (0x05, 1, 1, false),
        vk::Format::R8_SINT => (0x06, 1, 1, false),
        vk::Format::R8G8_UNORM => (0x0f, 2, 2, false),
        vk::Format::R8G8_SNORM => (0x10, 2, 2, false),
        vk::Format::R8G8_UINT => (0x11, 2, 2, false),
        vk::Format::R8G8_SINT => (0x12, 2, 2, false),
        vk::Format::R16_UNORM => (0x15, 2, 1, false),
        vk::Format::R16_SNORM => (0x16, 2, 1, false),
        vk::Format::R16_SFLOAT => (0x17, 2, 1, false),
        vk::Format::R16_UINT => (0x18, 2, 1, false),
        vk::Format::R16_SINT => (0x19, 2, 1, false),
        vk::Format::A8B8G8R8_UNORM_PACK32 => (0x30, 4, 4, false),
        vk::Format::A8B8G8R8_SRGB_PACK32 => (0x30, 4, 4, true),
        vk::Format::R8G8B8A8_SNORM | vk::Format::A8B8G8R8_SNORM_PACK32 => (0x32, 4, 4, false),
        vk::Format::A8B8G8R8_UINT_PACK32 => (0x33, 4, 4, false),
        vk::Format::R8G8B8A8_SINT | vk::Format::A8B8G8R8_SINT_PACK32 => (0x34, 4, 4, false),
        vk::Format::A2B10G10R10_UNORM_PACK32 => (0x36, 4, 4, false),
        vk::Format::A2B10G10R10_UINT_PACK32 => (0x3a, 4, 4, false),
        vk::Format::B10G11R11_UFLOAT_PACK32 => (0x42, 4, 3, false),
        vk::Format::R16G16_UNORM => (0x43, 4, 2, false),
        vk::Format::R16G16_SNORM => (0x44, 4, 2, false),
        vk::Format::R16G16_SFLOAT => (0x45, 4, 2, false),
        vk::Format::R16G16_UINT => (0x46, 4, 2, false),
        vk::Format::R16G16_SINT => (0x47, 4, 2, false),
        vk::Format::R32_SFLOAT => (0x4a, 4, 1, false),
        vk::Format::R32_SINT => (0x4c, 4, 1, false),
        vk::Format::R16G16B16A16_UNORM => (0x60, 8, 4, false),
        vk::Format::R16G16B16A16_SNORM => (0x61, 8, 4, false),
        vk::Format::R16G16B16A16_SFLOAT => (0x62, 8, 4, false),
        vk::Format::R16G16B16A16_UINT => (0x63, 8, 4, false),
        vk::Format::R16G16B16A16_SINT => (0x64, 8, 4, false),
        vk::Format::R32G32_SFLOAT => (0x67, 8, 2, false),
        vk::Format::R32G32_UINT => (0x68, 8, 2, false),
        vk::Format::R32G32_SINT => (0x69, 8, 2, false),
        vk::Format::R32G32B32_UINT => (0x72, 12, 3, false),
        vk::Format::R32G32B32_SINT => (0x73, 12, 3, false),
        vk::Format::R32G32B32_SFLOAT => (0x74, 12, 3, false),
        _ => return None,
    };
    let swizzle = match channels {
        1 => [0, 4, 4, 5],
        2 => [0, 1, 4, 5],
        3 => [0, 1, 2, 5],
        _ => [0, 1, 2, 3],
    };
    Some((TextureFormatInfo { tfmt, srgb, swizzle, swap: 0 }, bpp))
}

fn texture_format_info(format: vk::Format) -> Option<TextureFormatInfo> {
    if transfer::bc_block_bytes(format).is_some() {
        let (tfmt, srgb, swizzle) = match format {
            vk::Format::BC1_RGB_UNORM_BLOCK => (0xb3, false, [0, 1, 2, 5]),
            vk::Format::BC1_RGB_SRGB_BLOCK => (0xb3, true, [0, 1, 2, 5]),
            vk::Format::BC1_RGBA_UNORM_BLOCK => (0xb3, false, [0, 1, 2, 3]),
            vk::Format::BC1_RGBA_SRGB_BLOCK => (0xb3, true, [0, 1, 2, 3]),
            vk::Format::BC2_UNORM_BLOCK => (0xb4, false, [0, 1, 2, 3]),
            vk::Format::BC2_SRGB_BLOCK => (0xb4, true, [0, 1, 2, 3]),
            vk::Format::BC3_UNORM_BLOCK => (0xb5, false, [0, 1, 2, 3]),
            vk::Format::BC3_SRGB_BLOCK => (0xb5, true, [0, 1, 2, 3]),
            vk::Format::BC4_UNORM_BLOCK => (0xb7, false, [0, 4, 4, 5]),
            vk::Format::BC4_SNORM_BLOCK => (0xb8, false, [0, 4, 4, 5]),
            vk::Format::BC5_UNORM_BLOCK => (0xbb, false, [0, 1, 4, 5]),
            vk::Format::BC5_SNORM_BLOCK => (0xbc, false, [0, 1, 4, 5]),
            vk::Format::BC6H_UFLOAT_BLOCK => (0xbe, false, [0, 1, 2, 5]),
            vk::Format::BC6H_SFLOAT_BLOCK => (0xbf, false, [0, 1, 2, 5]),
            vk::Format::BC7_UNORM_BLOCK => (0xc0, false, [0, 1, 2, 3]),
            vk::Format::BC7_SRGB_BLOCK => (0xc0, true, [0, 1, 2, 3]),
            _ => return None,
        };
        return Some(TextureFormatInfo { tfmt, srgb, swizzle, swap: 0 });
    }
    let depth_format = match format {
        vk::Format::D16_UNORM => Some(0x15),
        vk::Format::D24_UNORM_S8_UINT => Some(0xa0),
        vk::Format::D32_SFLOAT => Some(0x4a),
        _ => None,
    };
    if let Some(tfmt) = depth_format {
        return Some(TextureFormatInfo { tfmt, srgb: false, swizzle: [0, 4, 4, 5], swap: 0 });
    }
    base_texture_format_info(format)
        .or_else(|| texel_buffer_format(format).map(|(info, _)| info))
}

/// If the distance between two layers of a texture fits in `A5XX_TEX_CONST_3`:
/// 14 bits, in units of 4 KiB.
fn layer_pitch_is_encodable(bytes: u64) -> bool {
    bytes & 4095 == 0 && bytes >> 12 <= 0x3fff
}

/// The usage that `VkImageViewUsageCreateInfo` selects for a view.
///
/// # Safety
/// The `pNext` chain of `info` must be valid.
unsafe fn view_usage(info: &vk::ImageViewCreateInfo<'_>) -> Option<vk::ImageUsageFlags> {
    let mut next = info.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = next.as_ref() {
        if base.s_type == vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO {
            return Some((*next.cast::<vk::ImageViewUsageCreateInfo<'_>>()).usage);
        }
        next = base.p_next;
    }
    None
}

/// If a view has no use but to be read through a texture descriptor. A view
/// that can also be a render target or a storage image must stay possible:
/// these do not need the distance between the layers in a descriptor.
fn only_read_as_texture(usage: vk::ImageUsageFlags) -> bool {
    usage.intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::INPUT_ATTACHMENT)
        && !usage.intersects(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
}

/// If a shader can read all layers of a view. The layers of the largest images
/// are too far apart for the hardware. One layer is always correct.
fn view_layers_are_encodable(
    image: &Image,
    view_type: vk::ImageViewType,
    base_mip: u32,
    layer_count: u32,
) -> Result<bool, vk::Result> {
    if image.image_type == vk::ImageType::TYPE_3D && view_type != vk::ImageViewType::TYPE_3D {
        // Only a render target. It never gets a texture descriptor.
        return Ok(true);
    }
    let geometry = image_geometry_of(image)?;
    let (layers, pitch) = if view_type == vk::ImageViewType::TYPE_3D {
        (geometry.mip_depth(base_mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?,
         geometry.mip_slice_pitch(base_mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?)
    } else {
        (layer_count, geometry.layer_stride())
    };
    Ok(layers == 1 || layer_pitch_is_encodable(pitch))
}

fn pack_texture_descriptor(
    image: &Image,
    view: &ImageView,
    base_addr: u64,
) -> Result<[u32; 12], vk::Result> {
    let stencil = image.format == vk::Format::D24_UNORM_S8_UINT && view.aspect == vk::ImageAspectFlags::STENCIL;
    let fmt = if stencil {
        // Stencil is the last byte. XYZW makes it the red component, also for the
        // border color.
        TextureFormatInfo { tfmt: 0x33, srgb: false, swizzle: [0, 4, 4, 5], swap: 3 }
    } else {
        texture_format_info(view.format).ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?
    };
    let depth = transfer::is_depth_format(image.format);
    let aspect = if stencil { vk::ImageAspectFlags::STENCIL }
        else if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
    if view.level_count == 0 || view.level_count > 16 || view.aspect != aspect
        || (depth && view.format != image.format)
        || transfer::format_block_bytes(view.format) != Some(image._bytes_per_pixel)
        || transfer::format_block_extent(view.format) != transfer::format_block_extent(image.format)
    {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    if image.samples != 1 && (image.image_type != vk::ImageType::TYPE_2D
        || !matches!(image.samples, 2 | 4) || view.level_count != 1
        || !matches!(view.view_type, vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY)
        || !sampled_msaa_format(view.format))
    {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let geometry = image_geometry_of(image)?;
    let mip = view.base_mip_level;
    let (width, height, row_pitch) = geometry.mip_extent(mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let (ty, depth, layer_size) = match (image.image_type, view.view_type) {
        (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY) =>
            (0, view.layer_count, geometry.layer_stride()),
        (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY) =>
            (1, view.layer_count, geometry.layer_stride()),
        (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) =>
            (2, view.layer_count / 6, geometry.layer_stride()),
        (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D) =>
            (3, geometry.mip_depth(mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?,
             geometry.mip_slice_pitch(mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?),
        _ => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
    };
    let offset = geometry.subresource_offset(mip, view.base_array_layer)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let addr = base_addr.checked_add(offset).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if addr & 0x1f != 0 || width > 0x7fff || height > 0x3fff || depth > 0x1fff
        || row_pitch > 0x3f_ffff
        || ((view.layer_count > 1 || depth > 1) && !layer_pitch_is_encodable(layer_size))
    {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let components = [view.components.r, view.components.g, view.components.b, view.components.a];
    let mut swizzle = fmt.swizzle;
    for (i, component) in components.into_iter().enumerate() {
        swizzle[i] = match component {
            vk::ComponentSwizzle::IDENTITY => fmt.swizzle[i],
            vk::ComponentSwizzle::ZERO => 4,
            vk::ComponentSwizzle::ONE => 5,
            vk::ComponentSwizzle::R => fmt.swizzle[0],
            vk::ComponentSwizzle::G => fmt.swizzle[1],
            vk::ComponentSwizzle::B => fmt.swizzle[2],
            vk::ComponentSwizzle::A => fmt.swizzle[3],
            _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
        };
    }
    let mut words = [0u32; 12];
    words[0] = (fmt.tfmt << 22) | (fmt.swap << 30)
        | ((view.level_count - 1) << 16)
        // A5XX_TEX_CONST_0_SAMPLES: log2(sample count), bits 20..21.
        | (image.samples.trailing_zeros() << 20)
        | (swizzle[0] << 4) | (swizzle[1] << 7)
        | (swizzle[2] << 10) | (swizzle[3] << 13)
        | if fmt.srgb { 0x4 } else { 0 };
    // A5xx depth attachments use tiled storage (16-row macro-tiles).
    if transfer::is_depth_format(image.format) {
        words[0] |= 3; // TILE5_3
    }
    words[1] = width | (height << 15);
    words[2] = ((row_pitch as u32) << 7) | (ty << 29);
    if view.level_count > 1 {
        words[2] |= (transfer::image_pitch_alignment(image.format) / 64).trailing_zeros();
    }
    // The hardware does not use the pitch for one layer, so it can be too large
    // for the field. It is then zero.
    if layer_pitch_is_encodable(layer_size) {
        words[3] = (layer_size >> 12) as u32;
    }
    if transfer::is_depth_format(image.format) {
        // Keep TILE5_3 active even on small mips (width < 16), matching depth
        // attachment rendering and GPU depth uploads.
        words[3] |= 1 << 27; // A5XX_TEX_CONST_3_TILE_ALL
    }
    if ty == 3 {
        let last_level = mip + view.level_count - 1;
        let min_layer_size = geometry.mip_slice_pitch(last_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        if min_layer_size <= 0xf000 {
            words[3] |= (min_layer_size as u32 >> 12) << 23;
        }
    }
    words[4] = addr as u32;
    words[5] = ((addr >> 32) as u32 & 0x1ffff) | (depth << 17);
    Ok(words)
}

fn sampler_wrap(mode: vk::SamplerAddressMode) -> u32 {
    match mode {
        vk::SamplerAddressMode::REPEAT => 0,
        vk::SamplerAddressMode::CLAMP_TO_EDGE => 1,
        vk::SamplerAddressMode::MIRRORED_REPEAT => 2,
        vk::SamplerAddressMode::CLAMP_TO_BORDER => 3,
        vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE => 4,
        _ => 1,
    }
}

fn sampler_filter(filter: vk::Filter) -> u32 {
    match filter {
        vk::Filter::NEAREST => 0,
        vk::Filter::LINEAR => 1,
        _ => 1,
    }
}

fn pack_sampler_descriptor(sampler: &Sampler) -> [u32; 4] {
    let aniso = if sampler.anisotropy_enable {
        let n = ((sampler.max_anisotropy / 2.0) as u32).min(8);
        if n == 0 { 0 } else { 32 - n.leading_zeros() }
    } else {
        0
    };
    let lod_bias_fixed = ((sampler.lod_bias * 256.0) as i32) as u32;
    let min_lod_fixed = ((sampler.min_lod.max(0.0) * 256.0) as u32).min(0xfff);
    let max_lod_fixed = ((sampler.max_lod.max(0.0) * 256.0) as u32).min(0xfff);
    let mut words0 = 0u32;
    if sampler.mipmap_mode == vk::SamplerMipmapMode::LINEAR {
        words0 |= 1;
    }
    words0 |= sampler_filter(sampler.mag_filter) << 1;
    words0 |= sampler_filter(sampler.min_filter) << 3;
    words0 |= sampler_wrap(sampler.address_modes[0]) << 5;
    words0 |= sampler_wrap(sampler.address_modes[1]) << 8;
    words0 |= sampler_wrap(sampler.address_modes[2]) << 11;
    words0 |= (aniso & 7) << 14;
    words0 |= ((lod_bias_fixed & 0x1fff) << 19) & 0xfff8_0000;
    let mut words1 = if sampler.unnormalized_coordinates { 0x20u32 } else { 0 };
    // The compare instruction selects shadow sampling; the sampler supplies
    // the comparison function (Vulkan and A5xx share the enum values).
    if sampler.compare_enable {
        words1 |= ((sampler.compare_op.as_raw() as u32) & 7) << 1;
    }
    words1 |= (min_lod_fixed << 20) & 0xfff0_0000;
    words1 |= (max_lod_fixed << 8) & 0x000f_ff00;
    let bcolor_index = standard_border_color_index(sampler.border_color).unwrap_or(0);
    // A5XX_TEX_SAMP_2_BCOLOR_OFFSET: byte offset in the 0x80-byte-strided table
    // (bitfield low=7, high=31, i.e. entry_index * 0x80).
    [words0, words1, bcolor_index << 7, 0]
}

/// The sampler for a compute shader, with clamp-to-edge for clamp-to-border.
/// Compute shaders do not use the border color table of the driver: they read
/// from an address that the driver did not set, which is a GPU fault. The edge
/// color is wrong, but the read stays in the image.
fn compute_sampler_descriptor(mut words: [u32; 4]) -> [u32; 4] {
    let border = sampler_wrap(vk::SamplerAddressMode::CLAMP_TO_BORDER);
    let edge = sampler_wrap(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    for shift in [5, 8, 11] {
        if (words[0] >> shift) & 7 == border {
            words[0] = (words[0] & !(7 << shift)) | (edge << shift);
        }
    }
    words
}

fn standard_border_color_index(border_color: vk::BorderColor) -> Option<u32> {
    match border_color {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK => Some(0),
        vk::BorderColor::INT_TRANSPARENT_BLACK => Some(1),
        vk::BorderColor::FLOAT_OPAQUE_BLACK => Some(2),
        vk::BorderColor::INT_OPAQUE_BLACK => Some(3),
        vk::BorderColor::FLOAT_OPAQUE_WHITE => Some(4),
        vk::BorderColor::INT_OPAQUE_WHITE => Some(5),
        _ => None,
    }
}

/// Take the slots of a binding from the table of a stage.
fn take_slots(next: &mut u32, count: u32, limit: u32) -> Result<u32, vk::Result> {
    let first = *next;
    *next = first.checked_add(count).filter(|end| *end <= limit)
        .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
    Ok(first)
}

/// The entry of a binding for the compiler, and one entry for each descriptor.
fn add_binding(
    map: RawBindingMap,
    count: u32,
    first_slot: usize,
    bindings: &mut Vec<RawBindingMap>,
    descriptors: &mut Vec<DescriptorBinding>,
) {
    bindings.push(map);
    descriptors.extend((0..count).map(|array_element| DescriptorBinding {
        map: RawBindingMap {
            flat_slot: map.flat_slot + array_element,
            sampler_slot: map.sampler_slot + array_element,
            ..map
        },
        array_element,
        slot: first_slot + array_element as usize,
    }));
}

/// Slot numbers for the compiler, and one entry for each descriptor.
fn graphics_binding_maps(
    layout: &PipelineLayout,
    stage: vk::ShaderStageFlags,
    stage_local: bool,
    multiview: bool,
) -> Result<(Vec<RawBindingMap>, Vec<DescriptorBinding>), vk::Result> {
    let mut bindings = Vec::new();
    let mut descriptors = Vec::new();
    let mut ubo_next = 0u32;
    let mut ssbo_next = 0u32;
    let mut texture_next = 0u32;
    let mut sampler_next = 0u32;
    for (set_idx, dl) in layout.set_layouts.iter().enumerate() {
        let mut next_slot = 0;
        for lb in &dl.bindings {
            let first_slot = next_slot;
            next_slot += lb.count as usize;
            if stage_local && !lb.stages.intersects(stage) {
                continue;
            }
            let Some(kind) = graphics_binding_kind(lb.ty) else {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            };
            let (flat_slot, sampler_slot) = match kind {
                BindingKind::Ubo => (take_slots(&mut ubo_next, lb.count, STAGE_UBOS)?, 0),
                // The matched shim lowers read-only graphics SSBO loads
                // through reserved GPU pointer slots (17..24). Ordinary
                // UBOs and push constants retain slots 0..16.
                BindingKind::Ssbo => (GRAPHICS_SSBO_BASE + take_slots(&mut ssbo_next, lb.count, STAGE_SSBOS)?, 0),
                BindingKind::SampledImage | BindingKind::StorageImage =>
                    (take_slots(&mut texture_next, lb.count, STAGE_TEXTURES)?, 0),
                BindingKind::Sampler => {
                    let slot = take_slots(&mut sampler_next, lb.count, STAGE_SAMPLERS)?;
                    (slot, slot)
                }
                BindingKind::CombinedImageSampler => (
                    take_slots(&mut texture_next, lb.count, STAGE_TEXTURES)?,
                    take_slots(&mut sampler_next, lb.count, STAGE_SAMPLERS)?,
                ),
            };
            let map = RawBindingMap {
                set: set_idx as u32,
                binding: lb.binding,
                flat_slot,
                kind: if kind == BindingKind::Ssbo { BindingKind::Ubo as u32 } else { kind as u32 },
                sampler_slot,
            };
            add_binding(map, lb.count, first_slot, &mut bindings, &mut descriptors);
        }
    }
    let push_stages = if stage_local { stage } else { vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT };
    // The sizes of the storage buffers are behind the push constants.
    if multiview || ssbo_next > 0 || layout.push_ranges.iter().any(|range| range.stage_flags.intersects(push_stages))
    {
        if ubo_next > 16 {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        add_binding(push_binding(ubo_next), 1, 0, &mut bindings, &mut descriptors);
        if multiview {
            bindings.push(view_index_binding(ubo_next));
        }
    }
    Ok((bindings, descriptors))
}

unsafe extern "system-unwind" fn vkCreateGraphicsPipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let _entry_span = trace::span("vk:CreateGraphicsPipelines");
    let debug = settings::get().debug;
    if debug {
        eprintln!("a5vk: vkCreateGraphicsPipelines count={create_info_count}");
    }
    let result = vkCreateGraphicsPipelines_inner(
        device,
        pipeline_cache,
        create_info_count,
        p_create_infos,
        p_allocator,
        p_pipelines,
    );
    if debug {
        eprintln!("a5vk: vkCreateGraphicsPipelines -> {result:?}");
    }
    result
}

/// Copy VkSpecializationInfo into the compiler ABI's fixed-width entries.
unsafe fn specialization_words(
    info: *const vk::SpecializationInfo<'_>,
) -> Result<Vec<u32>, vk::Result> {
    let Some(info) = info.as_ref() else {
        return Ok(Vec::new());
    };
    if info.map_entry_count == 0 {
        return Ok(Vec::new());
    }
    if info.p_map_entries.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let entries = std::slice::from_raw_parts(info.p_map_entries, info.map_entry_count as usize);
    let mut words = Vec::new();
    for entry in entries {
        // Vulkan sets the size only for constants that the shader has. An
        // entry with another size, for example 0, is for no constant.
        if !matches!(entry.size, 1 | 2 | 4 | 8) {
            continue;
        }
        let offset = entry.offset as usize;
        if info.p_data.is_null()
            || offset.checked_add(entry.size).is_none_or(|end| end > info.data_size)
        {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let mut bytes = [0u8; 8];
        let data = std::slice::from_raw_parts(info.p_data.cast::<u8>().add(offset), entry.size);
        bytes[..entry.size].copy_from_slice(data);
        let value = u64::from_le_bytes(bytes);
        words.extend_from_slice(&[
            entry.constant_id,
            entry.size as u32,
            value as u32,
            (value >> 32) as u32,
        ]);
    }
    Ok(words)
}

/// Execute a Vulkan pipeline creation batch honoring
/// `VK_EXT_pipeline_creation_cache_control` flags (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`
/// and `EARLY_RETURN_ON_FAILURE`). The driver's pipeline cache currently stores
/// no compiled binaries, so `FAIL_ON_PIPELINE_COMPILE_REQUIRED` always misses
/// without compiling and yields `PIPELINE_COMPILE_REQUIRED`.
fn run_pipeline_batch<F>(
    flags_list: &[vk::PipelineCreateFlags],
    out: &mut [vk::Pipeline],
    mut create_one: F,
) -> vk::Result
where
    F: FnMut(usize) -> Result<vk::Pipeline, vk::Result>,
{
    out.fill(vk::Pipeline::null());
    let mut result = vk::Result::SUCCESS;
    for (i, &flags) in flags_list.iter().enumerate() {
        let early_return = flags.contains(vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE);
        if flags.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED) {
            if result == vk::Result::SUCCESS {
                result = vk::Result::PIPELINE_COMPILE_REQUIRED;
            }
            if early_return {
                break;
            }
            continue;
        }
        match create_one(i) {
            Ok(handle) => out[i] = handle,
            Err(err) => {
                if result.as_raw() >= 0 {
                    result = err;
                }
                if early_return {
                    break;
                }
            }
        }
    }
    result
}

unsafe fn vkCreateGraphicsPipelines_inner(
    device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info_count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_create_infos.is_null() || p_pipelines.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let infos = std::slice::from_raw_parts(p_create_infos, create_info_count as usize);
    let flags_list: Vec<vk::PipelineCreateFlags> = infos.iter().map(|i| i.flags).collect();
    let out = std::slice::from_raw_parts_mut(p_pipelines, create_info_count as usize);
    if device.sync.lost_by_panic() {
        out.fill(vk::Pipeline::null());
        return vk::Result::ERROR_UNKNOWN;
    }
    run_pipeline_batch(&flags_list, out, |i| {
        create_single_graphics_pipeline(device, &infos[i])
    })
}

/// A pipeline without a sample mask writes all samples.
unsafe fn coverage_from_vk(ms: &vk::PipelineMultisampleStateCreateInfo<'_>) -> Coverage {
    Coverage {
        // The device has 4 samples at most, so one word is enough.
        sample_mask: if ms.p_sample_mask.is_null() { 0xffff } else { *ms.p_sample_mask as u16 },
        alpha_to_coverage: ms.alpha_to_coverage_enable != vk::FALSE,
    }
}

static EMPTY_FRAGMENT_SHADER: &[u8] = include_bytes!("shaders/empty.frag.spv");

/// Whether the subpass of a pipeline has color and depth attachments, and its
/// view mask. An unknown render pass counts as one that has both.
unsafe fn pipeline_subpass(device: &Device, info: &vk::GraphicsPipelineCreateInfo<'_>) -> (bool, bool, u32) {
    let state = device.state.lock_state();
    state.render_passes.get(&info.render_pass.as_raw())
        .and_then(|render_pass| render_pass.subpasses.get(info.subpass as usize))
        .map_or((true, true, 0), |subpass| {
            (!subpass.color_attachments.is_empty(), subpass.depth_attachment.is_some(), subpass.view_mask)
        })
}

unsafe fn create_single_graphics_pipeline(
    device: &Device,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<vk::Pipeline, vk::Result> {
    if info.p_stages.is_null() || info.p_vertex_input_state.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let mut vs_stage = None;
    let mut fs_stage = None;
    for j in 0..info.stage_count as usize {
        let stage = &*info.p_stages.add(j);
        let entry = if stage.p_name.is_null() {
            "main".to_string()
        } else {
            match CStr::from_ptr(stage.p_name).to_str() {
                Ok(name) => name.to_string(),
                Err(_) => return Err(vk::Result::ERROR_INITIALIZATION_FAILED),
            }
        };
        let spec = specialization_words(stage.p_specialization_info)?;
        if stage.stage == vk::ShaderStageFlags::VERTEX {
            vs_stage = Some((stage.module.as_raw(), entry, spec));
        } else if stage.stage == vk::ShaderStageFlags::FRAGMENT {
            fs_stage = Some((stage.module.as_raw(), entry, spec));
        } else {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
    }
    let discard = !info.p_rasterization_state.is_null()
        && (*info.p_rasterization_state).rasterizer_discard_enable != vk::FALSE;
    // Vulkan ignores these pointers, and they can be invalid.
    let (has_color, has_depth, view_mask) = pipeline_subpass(device, info);
    let viewport_state = if !discard { info.p_viewport_state.as_ref() } else { None };
    let multisample_state = if !discard { info.p_multisample_state.as_ref() } else { None };
    let depth_stencil_state = if !discard && has_depth { info.p_depth_stencil_state.as_ref() } else { None };
    let color_blend_state = if !discard && has_color { info.p_color_blend_state.as_ref() } else { None };
    let Some((vs_module, vs_entry, vs_spec)) = vs_stage else {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    };
    // Without a fragment shader a draw writes only depth and stencil.
    let fs_entry = fs_stage.as_ref().map_or("main", |(_, entry, _)| entry.as_str()).to_string();
    if settings::get().debug {
        eprintln!("a5vk: graphics pipeline stage vs='{vs_entry}' fs='{fs_entry}'");
    }

    let vin = &*info.p_vertex_input_state;
    if vin.vertex_binding_description_count != 0 && vin.p_vertex_binding_descriptions.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    if vin.vertex_attribute_description_count != 0 && vin.p_vertex_attribute_descriptions.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    if vin.vertex_binding_description_count > 16
        || vin.vertex_attribute_description_count > 16
    {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let mut vertex_bindings = Vec::with_capacity(vin.vertex_binding_description_count as usize);
    for j in 0..vin.vertex_binding_description_count as usize {
        let binding = &*vin.p_vertex_binding_descriptions.add(j);
        let instanced = match binding.input_rate {
            vk::VertexInputRate::VERTEX => false,
            vk::VertexInputRate::INSTANCE => true,
            _ => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        };
        if binding.stride > 2048 {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        vertex_bindings.push(VertexBinding {
            binding: binding.binding,
            stride: binding.stride,
            instanced,
        });
    }
    let mut vertex_attributes = Vec::with_capacity(vin.vertex_attribute_description_count as usize);
    for j in 0..vin.vertex_attribute_description_count as usize {
        let attribute = &*vin.p_vertex_attribute_descriptions.add(j);
        let Some(format) = vertex_format_from_vk(attribute.format) else {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        if !vertex_bindings.iter().any(|b| b.binding == attribute.binding) {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        vertex_attributes.push(VertexAttribute {
            location: attribute.location,
            binding: attribute.binding,
            format,
            offset: attribute.offset,
        });
    }

    if info.p_input_assembly_state.is_null() {
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    }
    let input_assembly = &*info.p_input_assembly_state;
    let Some(topology) = topology_from_vk(input_assembly.topology) else {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    };
    let primitive_restart = input_assembly.primitive_restart_enable != vk::FALSE;
    let (mut cull_front, mut cull_back, mut front_cw) = (false, false, false);
    let mut depth_bias = DepthBias::default();
    if !info.p_rasterization_state.is_null() {
        let raster = &*info.p_rasterization_state;
        if raster.polygon_mode != vk::PolygonMode::FILL {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        cull_front = raster.cull_mode.contains(vk::CullModeFlags::FRONT);
        cull_back = raster.cull_mode.contains(vk::CullModeFlags::BACK);
        front_cw = raster.front_face == vk::FrontFace::CLOCKWISE;
        depth_bias = DepthBias {
            enabled: raster.depth_bias_enable != vk::FALSE,
            constant: raster.depth_bias_constant_factor,
            clamp: raster.depth_bias_clamp,
            slope: raster.depth_bias_slope_factor,
        };
    }
    let mut depth_state = DepthState::default();
    let mut stencil_state = StencilState::default();
    if let Some(ds) = depth_stencil_state {
        if ds.depth_bounds_test_enable != vk::FALSE {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        if ds.stencil_test_enable != vk::FALSE {
            stencil_state = StencilState {
                enabled: true,
                front: stencil_face_from_vk(ds.front),
                back: stencil_face_from_vk(ds.back),
            };
        }
        depth_state = DepthState {
            test: ds.depth_test_enable != vk::FALSE,
            write: ds.depth_write_enable != vk::FALSE,
            func: ds.depth_compare_op.as_raw() as u32,
        };
    }
    let mut stencil_dynamic = StencilDynamicFlags::default();
    let mut dynamic_depth_bias = false;
    let (mut dynamic_viewport, mut dynamic_scissor, mut dynamic_blend_constants) = (false, false, false);
    if !info.p_dynamic_state.is_null() {
        let dynamic = &*info.p_dynamic_state;
        for i in 0..dynamic.dynamic_state_count as usize {
            match *dynamic.p_dynamic_states.add(i) {
                vk::DynamicState::STENCIL_REFERENCE => stencil_dynamic.reference = true,
                vk::DynamicState::STENCIL_COMPARE_MASK => stencil_dynamic.compare_mask = true,
                vk::DynamicState::STENCIL_WRITE_MASK => stencil_dynamic.write_mask = true,
                vk::DynamicState::VIEWPORT => dynamic_viewport = true,
                vk::DynamicState::SCISSOR => dynamic_scissor = true,
                vk::DynamicState::BLEND_CONSTANTS => dynamic_blend_constants = true,
                vk::DynamicState::DEPTH_BIAS => dynamic_depth_bias = true,
                _ => {}
            }
        }
    }
    let mut color_outputs = Vec::new();
    let mut pipeline_blend_constants = [0.0f32; 4];
    if let Some(blend) = color_blend_state {
        pipeline_blend_constants = blend.blend_constants;
        if blend.logic_op_enable != vk::FALSE {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let count = if blend.p_attachments.is_null() { 0 } else { blend.attachment_count as usize };
        for i in 0..count {
            let attachment = &*blend.p_attachments.add(i);
            let mut output = ColorOutput {
                write_mask: attachment.color_write_mask.as_raw() & 0xf,
                blend: BlendState::default(),
            };
            if attachment.blend_enable != vk::FALSE {
                let (Some(csrc), Some(cdst), Some(cop), Some(asrc), Some(adst), Some(aop)) = (
                    blend_factor_to_a5xx(attachment.src_color_blend_factor),
                    blend_factor_to_a5xx(attachment.dst_color_blend_factor),
                    blend_op_to_a5xx(attachment.color_blend_op),
                    blend_factor_to_a5xx(attachment.src_alpha_blend_factor),
                    blend_factor_to_a5xx(attachment.dst_alpha_blend_factor),
                    blend_op_to_a5xx(attachment.alpha_blend_op),
                ) else {
                    return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
                };
                output.blend = BlendState {
                    enabled: true,
                    color: BlendEquation { src_factor: csrc, dst_factor: cdst, op: cop },
                    alpha: BlendEquation { src_factor: asrc, dst_factor: adst, op: aop },
                };
            }
            color_outputs.push(output);
        }
    }
    let mut samples = 1u32;
    let mut coverage = Coverage::default();
    if let Some(ms) = multisample_state {
        coverage = coverage_from_vk(ms);
        samples = match ms.rasterization_samples {
            vk::SampleCountFlags::TYPE_1 => 1,
            vk::SampleCountFlags::TYPE_2 => 2,
            vk::SampleCountFlags::TYPE_4 => 4,
            _ => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        };
    }
    let mut default_viewport = None;
    let mut default_scissor = None;
    if let Some(vp_state) = viewport_state {
        // Viewports and scissors are independent: a pipeline may bake one and
        // leave the other dynamic (its pointer is then ignored/NULL).
        if !dynamic_viewport && vp_state.viewport_count > 0 && !vp_state.p_viewports.is_null() {
            let vp = *vp_state.p_viewports;
            default_viewport = Some(Viewport {
                x: vp.x,
                y: vp.y,
                width: vp.width,
                height: vp.height,
                min_depth: vp.min_depth,
                max_depth: vp.max_depth,
            });
        }
        if !dynamic_scissor && vp_state.scissor_count > 0 && !vp_state.p_scissors.is_null() {
            let sc = *vp_state.p_scissors;
            default_scissor = Some(Scissor {
                x: sc.offset.x,
                y: sc.offset.y,
                width: sc.extent.width,
                height: sc.extent.height,
            });
        }
    }

    let layout_id = info.layout.as_raw();
    let mut state = device.state.lock_state();
    let Some(layout) = state.pipeline_layouts.get(&layout_id).cloned() else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let stage_local = stage_descriptor_maps_enabled();
    let (vs_maps, vs_bindings) = graphics_binding_maps(&layout, vk::ShaderStageFlags::VERTEX, stage_local, view_mask != 0)?;
    let (fs_maps, fs_bindings) = graphics_binding_maps(&layout, vk::ShaderStageFlags::FRAGMENT, stage_local, view_mask != 0)?;
    if settings::get().debug {
        eprintln!("a5vk: graphics VS mappings {vs_maps:?}");
        eprintln!("a5vk: graphics FS mappings {fs_maps:?}");
    }
    let Some(vs_spirv) = state.shader_modules.get(&vs_module).cloned() else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let (fs_spirv, fs_spec) = match fs_stage {
        Some((module, _, spec)) => {
            let Some(spirv) = state.shader_modules.get(&module).cloned() else {
                return Err(vk::Result::ERROR_UNKNOWN);
            };
            (spirv, spec)
        }
        None => (EMPTY_FRAGMENT_SHADER.to_vec().into(), Vec::new()),
    };
    let vs = match compile_spirv_specialized(
        &vs_spirv, Stage::Vertex, &vs_maps, &vs_entry, &vs_spec, state.robust_buffer_access,
    ) {
        Ok(shader) => shader,
        Err(error) => {
            if settings::get().debug {
                eprintln!("a5vk: graphics VS compile '{vs_entry}' failed: {error}");
            }
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
    };
    let fs = match compile_spirv_specialized(
        &fs_spirv, Stage::Fragment, &fs_maps, &fs_entry, &fs_spec, state.robust_buffer_access,
    ) {
        Ok(shader) => shader,
        Err(error) => {
            if settings::get().debug {
                eprintln!("a5vk: graphics FS compile '{fs_entry}' failed: {error}");
            }
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
    };
    let writes_position = crate::graphics::writes_position(&vs);
    // Never submit native graphics IBO loads on A508. A stale shim or a
    // shader operation that was not lowered must fail before GPU submission.
    if vs.num_ssbos != 0 || fs.num_ssbos != 0 || vs.has_ssbo || fs.has_ssbo {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    if settings::get().debug {
        eprintln!("a5vk: graphics pipeline vs='{vs_entry}' fs='{fs_entry}' bindings={}/{}", vs_bindings.len(), fs_bindings.len());
    }
    let id = state.next_handle();
    state.graphics_pipelines.insert(
        id,
        Arc::new(GraphicsPipeline {
            vs: PipelineShader::new(vs),
            fs: PipelineShader::new(fs),
            vs_bindings,
            fs_bindings,
            vertex_bindings,
            vertex_attributes,
            topology,
            primitive_restart,
            cull_front,
            cull_back,
            front_cw,
            color_outputs,
            coverage,
            blend_constants: pipeline_blend_constants,
            depth_state,
            stencil_state,
            stencil_dynamic,
            depth_bias,
            dynamic_depth_bias,
            samples,
            default_viewport,
            default_scissor,
            dynamic_viewport,
            dynamic_scissor,
            dynamic_blend_constants,
            discard: discard || !writes_position,
        }),
    );
    Ok(vk::Pipeline::from_raw(id))
}

/// Records one draw into `cb`.
///
/// Viewport, scissor and blend constants follow Vulkan's static/dynamic split:
/// a pipeline that bakes a value always uses it, and the command buffer's
/// value applies only to states the pipeline declares dynamic. A draw that
/// needs dynamic state which was never set is invalid usage; for those the
/// driver keeps a lenient fallback (the primary's value for secondary
/// buffers, else the render-target extent) rather than failing the submit.
fn push_graphics_draw(
    cb: &mut CommandBuffer,
    draw_kind: DrawKind,
    instance_count: u32,
    first_instance: u32,
) {
    let _record_span = trace::span("rec:Draw");
    if cb.state != CommandBufferState::Recording || instance_count == 0 {
        return;
    }
    let non_empty = match &draw_kind {
        DrawKind::NonIndexed { vertex_count, .. } => *vertex_count != 0,
        DrawKind::Indexed { index_count, .. } => *index_count != 0,
        DrawKind::Indirect { draw_count, .. } => *draw_count != 0,
    };
    if !non_empty {
        return;
    }
    trace::count(match &draw_kind {
        DrawKind::NonIndexed { .. } => "draws:direct",
        DrawKind::Indexed { .. } => "draws:indexed",
        DrawKind::Indirect { .. } => "draws:indirect",
    }, 1);
    let Some(pipeline) = cb.bound_graphics_pipeline else {
        return;
    };
    let image = match cb.render_image {
        Some(image) => image,
        None if cb.render_depth.is_some() || cb.level == vk::CommandBufferLevel::SECONDARY => 0,
        None => return,
    };
    let Some(device) = (unsafe { cb.device.as_ref() }) else {
        return;
    };
    let extent_id = if image != 0 { Some(image) } else { cb.render_depth };
    let Some((gp, image_extent)) = cb.draw_lookup.get(device, pipeline, extent_id) else {
        return;
    };
    let default_vp = gp.default_viewport;
    let default_sc = gp.default_scissor;
    let (dyn_vp, dyn_sc, dyn_blend) =
        (gp.dynamic_viewport, gp.dynamic_scissor, gp.dynamic_blend_constants);
    let default_blend_constants = gp.blend_constants;
    let stencil_state = cb.stencil_values.apply(gp.stencil_state, gp.stencil_dynamic);
    let depth_bias = cb.depth_bias.for_pipeline(gp.depth_bias, gp.dynamic_depth_bias);
    let image_extent = image_extent.or(cb.render_extent);
    // Pipeline-baked state always wins over whatever the command buffer last
    // set; the command buffer value only applies to dynamic state (or when the
    // pipeline has neither a static value nor declares it dynamic).
    let cb_viewport = cb_state_applies(dyn_vp, default_vp.is_some(), cb.viewport_set);
    let cb_scissor = cb_state_applies(dyn_sc, default_sc.is_some(), cb.scissor_set);
    let cb_blend = dyn_blend && cb.blend_constants_set;
    let viewport = if cb_viewport {
        cb.viewport
    } else if let Some(vp) = default_vp {
        vp
    } else if let Some((width, height)) = image_extent {
        Viewport {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    } else if cb.level == vk::CommandBufferLevel::SECONDARY {
        Viewport { x: 0.0, y: 0.0, width: 0.0, height: 0.0, min_depth: 0.0, max_depth: 1.0 }
    } else {
        return;
    };
    let scissor = if cb_scissor {
        cb.scissor
    } else if let Some(sc) = default_sc {
        sc
    } else if let Some((width, height)) = image_extent {
        Scissor { x: 0, y: 0, width, height }
    } else if cb.level == vk::CommandBufferLevel::SECONDARY {
        Scissor { x: 0, y: 0, width: 0, height: 0 }
    } else {
        return;
    };
    let sets = cb
        .bound_graphics_sets
        .iter()
        .map(|(&set, bound)| (set, bound.clone()))
        .collect();
    let vertex_buffers = cb
        .bound_vertex_buffers
        .iter()
        .map(|(&binding, &(buffer, offset))| (binding, buffer, offset))
        .collect();
    cb.ops.push(CommandOp::Draw {
        pipeline,
        sets,
        push_constants: cb.push_constants.clone(),
        vertex_buffers,
        image,
        color_views: cb.render_color_views.clone(),
        depth_image: cb.render_depth,
        depth_view: cb.render_depth_view,
        view_mask: cb.render_view_mask,
        viewport,
        scissor,
        viewport_set: cb_viewport || default_vp.is_some(),
        scissor_set: cb_scissor || default_sc.is_some(),
        blend_constants: if cb_blend {
            cb.blend_constants
        } else {
            default_blend_constants
        },
        // `true` means "final value, do not inherit from the primary": a
        // static pipeline constant must not be replaced by the parent's.
        blend_constants_set: cb_blend || !dyn_blend,
        stencil_state,
        depth_bias,
        draw_kind,
        instance_count,
        first_instance,
    });
}

/// Whether a command buffer's explicitly-set viewport/scissor applies to a
/// draw. Pipeline-baked state always wins; the command buffer value is used
/// only when the pipeline declares the state dynamic (or bakes nothing).
fn cb_state_applies(pipeline_dynamic: bool, pipeline_has_static: bool, cb_set: bool) -> bool {
    cb_set && (pipeline_dynamic || !pipeline_has_static)
}

/// Render target id secondary draws inherit from the primary. A depth-only
/// render pass has no color image; draws then use the `0` depth-only sentinel
/// (as `push_graphics_draw` does) instead of dropping the whole secondary.
fn secondary_parent_target(render_image: Option<u64>, render_depth: Option<u64>) -> Option<u64> {
    render_image.or_else(|| render_depth.map(|_| 0))
}

/// First used color attachment view of a subpass. Attachment 0 may be a
/// resolve target, depth, or unused (`VK_ATTACHMENT_UNUSED`), so the first
/// framebuffer attachment that is not depth is not necessarily the color one.
fn first_color_view(color_attachments: &[u32], attachments: &[u64]) -> Option<u64> {
    color_attachments
        .iter()
        .find_map(|&index| attachments.get(index as usize).copied())
}

fn inherit_secondary_ops(
    parent_image: Option<u64>,
    parent_image_extent: Option<(u32, u32)>,
    parent_viewport: Option<Viewport>,
    parent_scissor: Option<Scissor>,
    parent_blend_constants: Option<[f32; 4]>,
    secondary_ops: &[CommandOp],
) -> Option<Vec<CommandOp>> {
    let mut merged = Vec::with_capacity(secondary_ops.len());
    for op in secondary_ops {
        let mut op = op.clone();
        if let CommandOp::Draw {
            image,
            viewport,
            scissor,
            viewport_set,
            scissor_set,
            blend_constants,
            blend_constants_set,
            ..
        } = &mut op
        {
            *image = parent_image?;
            if !*viewport_set {
                if let Some(vp) = parent_viewport {
                    *viewport = vp;
                } else if let Some((width, height)) = parent_image_extent {
                    *viewport = Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: width as f32,
                        height: height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                }
            }
            if !*scissor_set {
                if let Some(sc) = parent_scissor {
                    *scissor = sc;
                } else if let Some((width, height)) = parent_image_extent {
                    *scissor = Scissor { x: 0, y: 0, width, height };
                }
            }
            if !*blend_constants_set {
                if let Some(constants) = parent_blend_constants {
                    *blend_constants = constants;
                }
            }
        }
        merged.push(op);
    }
    Some(merged)
}

unsafe extern "system-unwind" fn vkCmdExecuteCommands(
    command_buffer: vk::CommandBuffer,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    let Some(parent) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if parent.state != CommandBufferState::Recording
        || (command_buffer_count != 0 && p_command_buffers.is_null())
    {
        return;
    }
    let parent_image = secondary_parent_target(parent.render_image, parent.render_depth);
    let parent_image_extent = parent.render_image.or(parent.render_depth).and_then(|img_id| {
        let device = unsafe { parent.device.as_ref() }?;
        let state = device.state.lock_state();
        state.images.get(&img_id).map(|img| (img.extent.width, img.extent.height))
    }).or(parent.render_extent);
    let parent_viewport = parent.viewport_set.then_some(parent.viewport);
    let parent_scissor = parent.scissor_set.then_some(parent.scissor);
    let parent_blend_constants = parent.blend_constants_set.then_some(parent.blend_constants);
    let mut merged = Vec::new();
    for i in 0..command_buffer_count as usize {
        let handle = *p_command_buffers.add(i);
        let Some(secondary) = command_buffer_from_handle(handle) else {
            return;
        };
        if secondary.state != CommandBufferState::Executable
            || secondary.level != vk::CommandBufferLevel::SECONDARY
        {
            return;
        }
        let Some(ops) = inherit_secondary_ops(
            parent_image,
            parent_image_extent,
            parent_viewport,
            parent_scissor,
            parent_blend_constants,
            &secondary.ops,
        ) else {
            return;
        };
        merged.extend(ops);
    }
    for op in merged.iter_mut() {
        match op {
            CommandOp::Draw { color_views, depth_image, depth_view, .. } => {
                if color_views.is_empty() {
                    *color_views = parent.render_color_views.clone();
                }
                if depth_image.is_none() {
                    *depth_image = parent.render_depth;
                }
                if depth_view.is_none() {
                    *depth_view = parent.render_depth_view;
                }
            }
            CommandOp::ClearAttachmentRects { view, attachment, aspect, .. } if view.is_none() => {
                *view = if aspect.contains(vk::ImageAspectFlags::COLOR) {
                    parent.render_color_views.get(*attachment as usize).copied().flatten()
                } else { parent.render_depth_view };
            }
            _ => {}
        }
    }
    parent.ops.extend(merged);
}

unsafe extern "system-unwind" fn vkCmdBindVertexBuffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    p_buffers: *const vk::Buffer,
    p_offsets: *const vk::DeviceSize,
) {
    let _entry_span = trace::span("rec:BindVertexBuffers");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_buffers.is_null() || p_offsets.is_null() {
        return;
    }
    for i in 0..binding_count as usize {
        let buffer = (*p_buffers.add(i)).as_raw();
        let offset = *p_offsets.add(i);
        cb.bound_vertex_buffers.insert(first_binding + i as u32, (buffer, offset));
    }
}

unsafe extern "system-unwind" fn vkCmdBindIndexBuffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    let _entry_span = trace::span("rec:BindIndexBuffer");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    if index_type != vk::IndexType::UINT16 && index_type != vk::IndexType::UINT32 {
        return;
    }
    cb.bound_index_buffer = Some(BoundIndexBuffer {
        buffer: buffer.as_raw(),
        offset,
        index_type,
    });
}

unsafe extern "system-unwind" fn vkCmdDrawIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    push_graphics_draw(
        cb,
        DrawKind::Indirect {
            buffer: buffer.as_raw(),
            offset,
            draw_count,
            stride,
            index: None,
            count: None,
        },
        1,
        0,
    );
}

unsafe extern "system-unwind" fn vkCmdDrawIndexedIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let Some(index) = cb.bound_index_buffer.clone() else {
        return;
    };
    push_graphics_draw(
        cb,
        DrawKind::Indirect {
            buffer: buffer.as_raw(),
            offset,
            draw_count,
            stride,
            index: Some(index),
            count: None,
        },
        1,
        0,
    );
}

unsafe fn cmd_draw_indirect_count(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
    indexed: bool,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let index = if indexed {
        match cb.bound_index_buffer.clone() {
            Some(index) => Some(index),
            None => return,
        }
    } else {
        None
    };
    push_graphics_draw(
        cb,
        DrawKind::Indirect {
            buffer: buffer.as_raw(),
            offset,
            draw_count: max_draw_count,
            stride,
            index,
            count: Some((count_buffer.as_raw(), count_offset)),
        },
        1,
        0,
    );
}

unsafe extern "system-unwind" fn vkCmdDrawIndirectCount(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    cmd_draw_indirect_count(command_buffer, buffer, offset, count_buffer, count_offset, max_draw_count, stride, false);
}

unsafe extern "system-unwind" fn vkCmdDrawIndexedIndirectCount(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    cmd_draw_indirect_count(command_buffer, buffer, offset, count_buffer, count_offset, max_draw_count, stride, true);
}

unsafe extern "system-unwind" fn vkCmdDraw(
    command_buffer: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if settings::get().debug {
        eprintln!("a5vk: vkCmdDraw count={} inst={}", vertex_count, instance_count);
    }
    push_graphics_draw(
        cb,
        DrawKind::NonIndexed { vertex_count, first_vertex },
        instance_count,
        first_instance,
    );
}

unsafe extern "system-unwind" fn vkCmdDrawIndexed(
    command_buffer: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if settings::get().debug {
        eprintln!(
            "a5vk: vkCmdDrawIndexed count={} inst={} first={} vtx={}",
            index_count, instance_count, first_index, vertex_offset
        );
    }
    let Some(index) = cb.bound_index_buffer.clone() else {
        return;
    };
    push_graphics_draw(
        cb,
        DrawKind::Indexed {
            index_count,
            first_index,
            vertex_offset,
            index_buffer: index.buffer,
            index_offset: index.offset,
            index_type: index.index_type,
        },
        instance_count,
        first_instance,
    );
}

unsafe extern "system-unwind" fn vkCmdSetViewport(
    command_buffer: vk::CommandBuffer,
    first_viewport: u32,
    viewport_count: u32,
    p_viewports: *const vk::Viewport,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || first_viewport != 0
        || viewport_count == 0
        || p_viewports.is_null()
    {
        return;
    }
    let vp = *p_viewports;
    cb.viewport = Viewport {
        x: vp.x,
        y: vp.y,
        width: vp.width,
        height: vp.height,
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    };
    cb.viewport_set = true;
}

unsafe extern "system-unwind" fn vkCmdSetScissor(
    command_buffer: vk::CommandBuffer,
    first_scissor: u32,
    scissor_count: u32,
    p_scissors: *const vk::Rect2D,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || first_scissor != 0
        || scissor_count == 0
        || p_scissors.is_null()
    {
        return;
    }
    let sc = *p_scissors;
    cb.scissor = Scissor {
        x: sc.offset.x,
        y: sc.offset.y,
        width: sc.extent.width,
        height: sc.extent.height,
    };
    cb.scissor_set = true;
}

unsafe extern "system-unwind" fn vkCmdSetBlendConstants(
    command_buffer: vk::CommandBuffer,
    blend_constants: *const [f32; 4],
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || blend_constants.is_null() {
        return;
    }
    cb.blend_constants = *blend_constants;
    cb.blend_constants_set = true;
}

unsafe extern "system-unwind" fn vkCmdSetStencilReference(
    command_buffer: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    reference: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state == CommandBufferState::Recording {
        set_stencil_faces(&mut cb.stencil_values.reference, face_mask, reference);
    }
}

unsafe extern "system-unwind" fn vkCmdSetLineWidth(
    _command_buffer: vk::CommandBuffer,
    _line_width: f32,
) {
}

unsafe extern "system-unwind" fn vkCmdSetDepthBias(
    command_buffer: vk::CommandBuffer,
    depth_bias_constant_factor: f32,
    depth_bias_clamp: f32,
    depth_bias_slope_factor: f32,
) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.state == CommandBufferState::Recording {
            cb.depth_bias = DepthBias {
                enabled: true,
                constant: depth_bias_constant_factor,
                clamp: depth_bias_clamp,
                slope: depth_bias_slope_factor,
            };
        }
    }
}

unsafe extern "system-unwind" fn vkCmdSetDepthBounds(
    _command_buffer: vk::CommandBuffer,
    _min_depth_bounds: f32,
    _max_depth_bounds: f32,
) {
}

unsafe extern "system-unwind" fn vkCmdSetStencilCompareMask(
    command_buffer: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    compare_mask: u32,
) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.state == CommandBufferState::Recording {
            set_stencil_faces(&mut cb.stencil_values.compare_mask, face_mask, compare_mask);
        }
    }
}

unsafe extern "system-unwind" fn vkCmdSetStencilWriteMask(
    command_buffer: vk::CommandBuffer,
    face_mask: vk::StencilFaceFlags,
    write_mask: u32,
) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.state == CommandBufferState::Recording {
            set_stencil_faces(&mut cb.stencil_values.write_mask, face_mask, write_mask);
        }
    }
}

unsafe extern "system-unwind" fn vkCmdPushConstants(
    command_buffer: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stage_flags: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    p_values: *const std::ffi::c_void,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else { return; };
    let Some(end) = offset.checked_add(size) else { return; };
    if cb.state != CommandBufferState::Recording || p_values.is_null() || size == 0
        || offset % 4 != 0 || size % 4 != 0 || end as usize > PUSH_CONSTANT_BYTES
    {
        return;
    }
    let Some(device) = cb.device.as_ref() else { return; };
    let push_ranges = {
        let state = device.state.lock_state();
        let Some(layout) = state.pipeline_layouts.get(&layout.as_raw()) else { return; };
        layout.push_ranges.clone()
    };
    if !PUSH_STAGES.iter().filter(|flag| stage_flags.contains(**flag)).all(|flag| {
        push_ranges.iter().any(|range| range.stage_flags.contains(*flag)
            && range.offset <= offset && range.offset + range.size >= end)
    }) {
        return;
    }
    let data = std::slice::from_raw_parts(p_values.cast::<u8>(), size as usize);
    let constants = Arc::make_mut(cb.push_constants.get_or_insert_with(|| Arc::new(PushConstants::default())));
    constants.write(stage_flags, offset as usize, data);
}

unsafe extern "system-unwind" fn vkCreateSemaphore(
    device: vk::Device,
    p_create_info: *const vk::SemaphoreCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_semaphore: *mut vk::Semaphore,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let Some(info) = p_create_info.as_ref() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_semaphore.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let timeline = timeline::initial_value(info);
    if timeline.is_some() && !device.timeline_semaphores {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let id = device.state.lock_state().next_handle();
    let inserted = match timeline {
        Some(value) => device.sync.insert_timeline(id, value),
        None => device.sync.insert_binary(id),
    };
    match inserted {
        Ok(()) => {
            *p_semaphore = vk::Semaphore::from_raw(id);
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}

unsafe extern "system-unwind" fn vkDestroySemaphore(
    device: vk::Device,
    semaphore: vk::Semaphore,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.sync.remove_semaphore(semaphore.as_raw());
    }
}




unsafe extern "system-unwind" fn vkCreateSampler(
    device: vk::Device,
    p_create_info: *const vk::SamplerCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_sampler: *mut vk::Sampler,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if p_create_info.is_null() || p_sampler.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if settings::get().debug {
        eprintln!("a5vk: vkCreateSampler");
    }
    let info = &*p_create_info;
    let uses_border = [info.address_mode_u, info.address_mode_v, info.address_mode_w]
        .contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER);
    if uses_border && standard_border_color_index(info.border_color).is_none() {
        if settings::get().debug {
            eprintln!("a5vk: unsupported custom border color {:?}", info.border_color.as_raw());
        }
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let sampler = Sampler {
        mag_filter: info.mag_filter,
        min_filter: info.min_filter,
        mipmap_mode: info.mipmap_mode,
        address_modes: [info.address_mode_u, info.address_mode_v, info.address_mode_w],
        lod_bias: info.mip_lod_bias,
        min_lod: info.min_lod,
        max_lod: info.max_lod,
        unnormalized_coordinates: info.unnormalized_coordinates != vk::FALSE,
        anisotropy_enable: info.anisotropy_enable != vk::FALSE,
        max_anisotropy: info.max_anisotropy,
        compare_enable: info.compare_enable != vk::FALSE,
        compare_op: info.compare_op,
        border_color: info.border_color,
    };
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.samplers.insert(id, sampler);
    *p_sampler = vk::Sampler::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroySampler(
    device: vk::Device,
    sampler: vk::Sampler,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.state.lock_state().samplers.remove(&sampler.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCreateShaderModule(
    device: vk::Device,
    p_create_info: *const vk::ShaderModuleCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_shader_module.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if info.code_size == 0
        || info.code_size % 4 != 0
        || info.p_code.is_null()
    {
        return vk::Result::ERROR_INVALID_SHADER_NV;
    }
    let bytes = std::slice::from_raw_parts(info.p_code as *const u8, info.code_size as usize);
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.shader_modules.insert(id, bytes.to_vec());
    *p_shader_module = vk::ShaderModule::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyShaderModule(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.state.lock_state().shader_modules.remove(&shader_module.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCreateDescriptorSetLayout(
    device: vk::Device,
    p_create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_set_layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_set_layout.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if info.binding_count != 0 && info.p_bindings.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut bindings = Vec::with_capacity(info.binding_count as usize);
    for i in 0..info.binding_count as usize {
        let b = &*info.p_bindings.add(i);
        if b.descriptor_count == 0 {
            continue; // Reserved binding without descriptors.
        }
        // The array is only valid for the types that have a sampler.
        let has_sampler = matches!(b.descriptor_type,
            vk::DescriptorType::SAMPLER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        let samplers = if has_sampler && !b.p_immutable_samplers.is_null() {
            std::slice::from_raw_parts(b.p_immutable_samplers, b.descriptor_count as usize)
                .iter().map(|sampler| sampler.as_raw()).collect()
        } else {
            Vec::new()
        };
        bindings.push((LayoutBinding {
            binding: b.binding,
            ty: b.descriptor_type,
            count: b.descriptor_count,
            stages: b.stage_flags,
        }, samplers));
    }
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.descriptor_layouts.insert(id, Arc::new(DescriptorLayout::new(bindings)));
    *p_set_layout = vk::DescriptorSetLayout::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyDescriptorSetLayout(
    device: vk::Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device
            .state
            .lock_state()
            .descriptor_layouts
            .remove(&descriptor_set_layout.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCreatePipelineLayout(
    device: vk::Device,
    p_create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_layout: *mut vk::PipelineLayout,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_pipeline_layout.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if info.push_constant_range_count != 0 && info.p_push_constant_ranges.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let push_ranges = if info.push_constant_range_count == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(info.p_push_constant_ranges, info.push_constant_range_count as usize).to_vec()
    };
    let mut stages = vk::ShaderStageFlags::empty();
    for range in &push_ranges {
        if range.size == 0 || range.offset % 4 != 0 || range.size % 4 != 0
            || range.offset.checked_add(range.size).is_none_or(|end| end as usize > PUSH_CONSTANT_BYTES)
            || range.stage_flags.is_empty() || stages.intersects(range.stage_flags)
        {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        stages |= range.stage_flags;
    }
    if info.set_layout_count != 0 && info.p_set_layouts.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut state = device.state.lock_state();
    let mut set_layouts = Vec::with_capacity(info.set_layout_count as usize);
    for i in 0..info.set_layout_count as usize {
        let raw = (*info.p_set_layouts.add(i)).as_raw();
        let Some(layout) = state.descriptor_layouts.get(&raw) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        set_layouts.push(layout.clone());
    }
    let id = state.next_handle();
    state.pipeline_layouts.insert(id, PipelineLayout { set_layouts, push_ranges });
    *p_pipeline_layout = vk::PipelineLayout::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyPipelineLayout(
    device: vk::Device,
    pipeline_layout: vk::PipelineLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device
            .state
            .lock_state()
            .pipeline_layouts
            .remove(&pipeline_layout.as_raw());
    }
}

fn compute_binding_kind(ty: vk::DescriptorType) -> Option<BindingKind> {
    if ty == vk::DescriptorType::STORAGE_TEXEL_BUFFER {
        Some(BindingKind::Ssbo)
    } else {
        graphics_binding_kind(ty)
    }
}

fn graphics_binding_kind(ty: vk::DescriptorType) -> Option<BindingKind> {
    match ty {
        vk::DescriptorType::UNIFORM_BUFFER
        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => Some(BindingKind::Ubo),
        vk::DescriptorType::STORAGE_BUFFER
        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => Some(BindingKind::Ssbo),
        // The compiler turns an input attachment into a texel fetch.
        vk::DescriptorType::SAMPLED_IMAGE
        | vk::DescriptorType::INPUT_ATTACHMENT
        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => Some(BindingKind::SampledImage),
        // Graphics stages only read these, also with a texel fetch.
        vk::DescriptorType::STORAGE_IMAGE
        | vk::DescriptorType::STORAGE_TEXEL_BUFFER => Some(BindingKind::StorageImage),
        vk::DescriptorType::SAMPLER => Some(BindingKind::Sampler),
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER => Some(BindingKind::CombinedImageSampler),
        _ => None,
    }
}

unsafe extern "system-unwind" fn vkCreateComputePipelines(
    device: vk::Device,
    _pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info_count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_create_infos.is_null() || p_pipelines.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let infos = std::slice::from_raw_parts(p_create_infos, create_info_count as usize);
    let flags_list: Vec<vk::PipelineCreateFlags> = infos.iter().map(|i| i.flags).collect();
    let out = std::slice::from_raw_parts_mut(p_pipelines, create_info_count as usize);
    if device.sync.lost_by_panic() {
        out.fill(vk::Pipeline::null());
        return vk::Result::ERROR_UNKNOWN;
    }
    run_pipeline_batch(&flags_list, out, |i| {
        create_single_compute_pipeline(device, &infos[i])
    })
}

/// Slot numbers for the compiler, and one entry for each descriptor.
fn compute_binding_maps(
    layout: &PipelineLayout,
    stage_local: bool,
) -> Result<(Vec<RawBindingMap>, Vec<DescriptorBinding>), vk::Result> {
    let mut bindings = Vec::new();
    let mut descriptor_bindings = Vec::new();
    let mut ubo_next = 0u32;
    let mut ssbo_next = 0u32;
    let mut image_next = 0u32;
    let mut texture_next = 0u32;
    let mut sampler_next = 0u32;
    for (set_idx, dl) in layout.set_layouts.iter().enumerate() {
        let mut next_slot = 0;
        for lb in &dl.bindings {
            let first_slot = next_slot;
            next_slot += lb.count as usize;
            if stage_local && !lb.stages.contains(vk::ShaderStageFlags::COMPUTE) {
                continue;
            }
            let Some(kind) = compute_binding_kind(lb.ty) else {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            };
            let (flat_slot, sampler_slot) = match kind {
                BindingKind::Ubo => (take_slots(&mut ubo_next, lb.count, STAGE_UBOS)?, 0),
                BindingKind::Ssbo => (take_slots(&mut ssbo_next, lb.count, STAGE_SSBOS)?, 0),
                BindingKind::StorageImage => (take_slots(&mut image_next, lb.count, STAGE_STORAGE_IMAGES)?, 0),
                BindingKind::SampledImage => (take_slots(&mut texture_next, lb.count, STAGE_TEXTURES)?, 0),
                BindingKind::Sampler => {
                    let slot = take_slots(&mut sampler_next, lb.count, STAGE_SAMPLERS)?;
                    (slot, slot)
                }
                BindingKind::CombinedImageSampler => (
                    take_slots(&mut texture_next, lb.count, STAGE_TEXTURES)?,
                    take_slots(&mut sampler_next, lb.count, STAGE_SAMPLERS)?,
                ),
            };
            let map = RawBindingMap {
                set: set_idx as u32,
                binding: lb.binding,
                flat_slot,
                kind: kind as u32,
                sampler_slot,
            };
            add_binding(map, lb.count, first_slot, &mut bindings, &mut descriptor_bindings);
        }
    }
    if layout.push_ranges.iter().any(|range| range.stage_flags.contains(vk::ShaderStageFlags::COMPUTE)) {
        add_binding(push_binding(ubo_next), 1, 0, &mut bindings, &mut descriptor_bindings);
    }
    Ok((bindings, descriptor_bindings))
}

/// A compute shader gets the size of a storage image, and some of its data,
/// from a texture. These textures come after the sampled images. A shader that
/// used slots 16 to 19 caused GPU read faults on an A508.
fn image_textures_fit(images: &compiler::StorageImageState) -> bool {
    images.texture_slots.iter().enumerate()
        .all(|(image, slot)| images.texture_mask & (1 << image) == 0 || *slot < STAGE_TEXTURES)
}

unsafe fn create_single_compute_pipeline(
    device: &Device,
    info: &vk::ComputePipelineCreateInfo<'_>,
) -> Result<vk::Pipeline, vk::Result> {
    if info.stage.stage != vk::ShaderStageFlags::COMPUTE {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let entry_name = if info.stage.p_name.is_null() {
        "main".to_string()
    } else {
        match CStr::from_ptr(info.stage.p_name).to_str() {
            Ok(name) => name.to_string(),
            Err(_) => return Err(vk::Result::ERROR_INITIALIZATION_FAILED),
        }
    };
    let module = info.stage.module.as_raw();
    let layout_id = info.layout.as_raw();
    let mut state = device.state.lock_state();
    let Some(spirv) = state.shader_modules.get(&module).cloned() else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let Some(layout) = state.pipeline_layouts.get(&layout_id) else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let (bindings, descriptor_bindings) = compute_binding_maps(layout, stage_descriptor_maps_enabled())?;
    let spec = specialization_words(info.stage.p_specialization_info)?;
    let compiled = compile_spirv_specialized(
        &spirv, Stage::Compute, &bindings, &entry_name, &spec, state.robust_buffer_access,
    )
    .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
    if !image_textures_fit(&compiled.images) {
        eprintln!("a5vk: a compute shader needs more than {STAGE_TEXTURES} textures for its sampled and storage images");
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let id = state.next_handle();
    state.pipelines.insert(id, ComputePipeline {
        shader: PipelineShader::new(compiled),
        bindings: descriptor_bindings,
    });
    Ok(vk::Pipeline::from_raw(id))
}

unsafe extern "system-unwind" fn vkDestroyPipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        let mut state = device.state.lock_state();
        state.pipelines.remove(&pipeline.as_raw());
        state.graphics_pipelines.remove(&pipeline.as_raw());
    }
}

// ---------------------------------------------------------------------------
// Descriptor pools and sets
// ---------------------------------------------------------------------------

unsafe extern "system-unwind" fn vkCreateDescriptorPool(
    device: vk::Device,
    p_create_info: *const vk::DescriptorPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_descriptor_pool: *mut vk::DescriptorPool,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_descriptor_pool.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.descriptor_pools.insert(
        id,
        DescriptorPool { max_sets: info.max_sets, sets: Vec::new() },
    );
    *p_descriptor_pool = vk::DescriptorPool::from_raw(id);
    vk::Result::SUCCESS
}

fn forget_dynamic_sets(device: &Device, sets: &[u64]) {
    let mut dynamic = boundary::lock(&device.dynamic_sets);
    for set in sets {
        dynamic.remove(set);
    }
}

unsafe extern "system-unwind" fn vkDestroyDescriptorPool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        let mut state = device.state.lock_state();
        if let Some(pool) = state.descriptor_pools.remove(&descriptor_pool.as_raw()) {
            forget_dynamic_sets(device, &pool.sets);
            for set in pool.sets {
                state.descriptor_sets.remove(&set);
            }
        }
    }
}

unsafe extern "system-unwind" fn vkResetDescriptorPool(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    _flags: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let mut state = device.state.lock_state();
    let Some(pool) = state.descriptor_pools.get_mut(&descriptor_pool.as_raw()) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let sets = std::mem::take(&mut pool.sets);
    forget_dynamic_sets(device, &sets);
    for set in sets {
        state.descriptor_sets.remove(&set);
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkAllocateDescriptorSets(
    device: vk::Device,
    p_allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    p_descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_allocate_info.is_null() || p_descriptor_sets.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_allocate_info;
    if info.descriptor_set_count == 0 || info.p_set_layouts.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // After a failure, every output handle must be null.
    for i in 0..info.descriptor_set_count as usize {
        *p_descriptor_sets.add(i) = vk::DescriptorSet::null();
    }
    if device.sync.lost_by_panic() {
        return vk::Result::ERROR_UNKNOWN;
    }
    let mut state = device.state.lock_state();
    let pool_id = info.descriptor_pool.as_raw();
    let Some(pool) = state.descriptor_pools.get(&pool_id) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if let Err(error) = pool.check_room(info.descriptor_set_count) {
        return error;
    }
    for i in 0..info.descriptor_set_count as usize {
        let layout = (*info.p_set_layouts.add(i)).as_raw();
        if !state.descriptor_layouts.contains_key(&layout) {
            return vk::Result::ERROR_UNKNOWN;
        }
    }
    let mut sets = Vec::with_capacity(info.descriptor_set_count as usize);
    for i in 0..info.descriptor_set_count as usize {
        let layout = (*info.p_set_layouts.add(i)).as_raw();
        match DescriptorSet::new(state.descriptor_layouts[&layout].clone()) {
            Ok(mut set) => {
                let (_, objects) = descriptor_state(&mut state);
                set.encode_immutable(|descriptor| objects.encode(descriptor));
                sets.push(set);
            }
            Err(error) => return error,
        }
    }
    let mut ids = Vec::with_capacity(sets.len());
    for set in sets {
        let id = state.next_handle();
        if set.layout.dynamic_slots().next().is_some() {
            boundary::lock(&device.dynamic_sets).insert(id, set.layout.clone());
        }
        state.descriptor_sets.insert(id, set);
        ids.push(id);
    }
    if let Some(pool) = state.descriptor_pools.get_mut(&pool_id) {
        pool.sets.extend(ids.iter().copied());
    }
    for (i, id) in ids.into_iter().enumerate() {
        *p_descriptor_sets.add(i) = vk::DescriptorSet::from_raw(id);
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkFreeDescriptorSets(
    device: vk::Device,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let mut state = device.state.lock_state();
    for i in 0..descriptor_set_count as usize {
        let raw = (*p_descriptor_sets.add(i)).as_raw();
        state.descriptor_sets.remove(&raw);
        forget_dynamic_sets(device, &[raw]);
        if let Some(pool) = state.descriptor_pools.get_mut(&descriptor_pool.as_raw()) {
            pool.sets.retain(|&s| s != raw);
        }
    }
    vk::Result::SUCCESS
}

/// The objects that descriptors refer to.
struct DescriptorObjects<'a> {
    buffers: &'a HashMap<u64, Buffer>,
    buffer_views: &'a HashMap<u64, BufferView>,
    memories: &'a HashMap<u64, Memory>,
    images: &'a HashMap<u64, Image>,
    image_views: &'a HashMap<u64, ImageView>,
    samplers: &'a HashMap<u64, Sampler>,
}

/// The descriptor sets and the objects that they refer to.
fn descriptor_state(state: &mut DeviceState) -> (&mut HashMap<u64, DescriptorSet>, DescriptorObjects<'_>) {
    let DeviceState { descriptor_sets, buffers, buffer_views, memories, images, image_views, samplers, .. } = state;
    (descriptor_sets, DescriptorObjects { buffers, buffer_views, memories, images, image_views, samplers })
}

impl DescriptorObjects<'_> {
    /// Vulkan requires that the memory of a buffer or an image is bound before
    /// a descriptor refers to it, so the addresses are final.
    fn encode(&self, descriptor: Descriptor) -> Encoded {
        match descriptor {
            Descriptor::Empty => Encoded::Empty,
            Descriptor::Buffer(binding) => Encoded::Buffer(self.buffer(&binding)),
            Descriptor::Image(binding) => Encoded::Image {
                texture: self.texture(binding.image_view),
                sampler: self.samplers.get(&binding.sampler).map(pack_sampler_descriptor)
                    .ok_or(vk::Result::ERROR_UNKNOWN),
            },
            Descriptor::TexelView(view) => Encoded::TexelView(self.texel_view(view)),
        }
    }

    fn buffer(&self, binding: &BufferBinding) -> Result<EncodedBuffer, vk::Result> {
        let buffer = self.buffers.get(&binding.buffer).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        Ok(EncodedBuffer {
            memory_id: bound.memory,
            memory_offset: bound.offset.saturating_add(binding.offset),
            gpu_addr: bound.gpu_addr.saturating_add(binding.offset),
            range: (binding.range != 0 && binding.range != vk::WHOLE_SIZE).then_some(binding.range),
            available: buffer.size.saturating_sub(binding.offset),
        })
    }

    fn texture(&self, view: u64) -> Result<EncodedTexture, vk::Result> {
        let view = self.image_views.get(&view).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image = self.images.get(&view.image).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        Ok(EncodedTexture { words: pack_texture_descriptor(image, view, bound.gpu_addr)?, memory_id: bound.memory })
    }

    fn texel_view(&self, view: u64) -> Result<EncodedTexelView, vk::Result> {
        let BufferView { binding, format } = self.buffer_views.get(&view).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let buffer = self.buffers.get(&binding.buffer).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let memory_offset = bound.offset.checked_add(binding.offset).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let gpu_addr = bound.gpu_addr.checked_add(binding.offset).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let memory = self.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        if memory_offset.checked_add(binding.range).is_none_or(|end| end > memory.size) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(EncodedTexelView {
            buffer: EncodedBuffer {
                memory_id: bound.memory, memory_offset, gpu_addr,
                range: Some(binding.range), available: binding.range,
            },
            usage: buffer._usage.as_raw(),
            words: pack_texel_buffer_descriptor(*format, binding.range, gpu_addr),
        })
    }
}

fn apply_descriptor_writes(
    set: &mut DescriptorSet,
    objects: &DescriptorObjects<'_>,
    write_count: u32,
    p_writes: *const vk::WriteDescriptorSet<'_>,
) {
    if p_writes.is_null() {
        return;
    }
    for i in 0..write_count as usize {
        // SAFETY: Vulkan requires `write_count` valid writes, each with
        // `descriptor_count` elements in the array for its type.
        let slots = unsafe { set.write(&*p_writes.add(i)) };
        set.encode(slots, |descriptor| objects.encode(descriptor));
    }
}

fn copy_descriptor_set(state: &mut DeviceState, copy: &vk::CopyDescriptorSet<'_>) {
    let Some(src) = state.descriptor_sets.get(&copy.src_set.as_raw()) else { return; };
    let values = src.snapshot(copy);
    let (sets, objects) = descriptor_state(state);
    let Some(dst) = sets.get_mut(&copy.dst_set.as_raw()) else { return; };
    let slots = dst.paste(copy, &values);
    dst.encode(slots, |descriptor| objects.encode(descriptor));
}

unsafe extern "system-unwind" fn vkUpdateDescriptorSets(
    device: vk::Device,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
    descriptor_copy_count: u32,
    p_descriptor_copies: *const vk::CopyDescriptorSet<'_>,
) {
    let _entry_span = trace::span("vk:UpdateDescriptorSets");
    let Some(device) = device_from_handle(device) else {
        return;
    };
    let mut state = device.state.lock_state();
    if !p_descriptor_writes.is_null() {
        let (sets, objects) = descriptor_state(&mut state);
        for i in 0..descriptor_write_count as usize {
            let write = &*p_descriptor_writes.add(i);
            let write_set = write.dst_set.as_raw();
            if let Some(set) = sets.get_mut(&write_set) {
                apply_descriptor_writes(set, &objects, 1, p_descriptor_writes.add(i));
            }
        }
    }
    if !p_descriptor_copies.is_null() {
        for i in 0..descriptor_copy_count as usize {
            copy_descriptor_set(&mut state, &*p_descriptor_copies.add(i));
        }
    }
}

// ---------------------------------------------------------------------------
// Command pools and command buffers
// ---------------------------------------------------------------------------

unsafe extern "system-unwind" fn vkCreateCommandPool(
    device: vk::Device,
    p_create_info: *const vk::CommandPoolCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_command_pool: *mut vk::CommandPool,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_create_info.is_null() || p_command_pool.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_create_info;
    if settings::get().debug {
        eprintln!("a5vk: vkCreateCommandPool family={}", info.queue_family_index);
    }
    if info.queue_family_index != 0 {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.command_pools.insert(
        id,
        CommandPool { _queue_family: 0, buffers: Vec::new() },
    );
    *p_command_pool = vk::CommandPool::from_raw(id);
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkDestroyCommandPool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        let mut state = device.state.lock_state();
        state.command_pools.remove(&command_pool.as_raw());
    }
}

unsafe extern "system-unwind" fn vkResetCommandPool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    _flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let state = device.state.lock_state();
    if let Some(pool) = state.command_pools.get(&command_pool.as_raw()) {
        for raw in &pool.buffers {
            let cb = unsafe { &mut *(*raw as *mut CommandBuffer) };
            cb.reset();
        }
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkAllocateCommandBuffers(
    device: vk::Device,
    p_allocate_info: *const vk::CommandBufferAllocateInfo<'_>,
    p_command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_allocate_info.is_null() || p_command_buffers.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_allocate_info;
    if info.level != vk::CommandBufferLevel::PRIMARY
        && info.level != vk::CommandBufferLevel::SECONDARY
    {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    // After a failure, every output handle must be null.
    for i in 0..info.command_buffer_count as usize {
        *p_command_buffers.add(i) = vk::CommandBuffer::null();
    }
    if device.sync.lost_by_panic() {
        return vk::Result::ERROR_UNKNOWN;
    }
    let device_ptr = device as *const Device as *mut Device;
    let mut state = device.state.lock_state();
    if !state.command_pools.contains_key(&info.command_pool.as_raw()) {
        return vk::Result::ERROR_UNKNOWN;
    }
    let mut raw_ptrs = Vec::with_capacity(info.command_buffer_count as usize);
    for _ in 0..info.command_buffer_count as usize {
        let cb = Box::new(CommandBuffer {
            loader: ICD_LOADER_MAGIC,
            device: device_ptr,
            pool: info.command_pool.as_raw(),
            level: info.level,
            state: CommandBufferState::Initial,
            bound_pipeline: None,
            bound_graphics_pipeline: None,
            draw_lookup: DrawLookup::default(),
            bound_vertex_buffers: HashMap::new(),
            bound_index_buffer: None,
            render_image: None,
            render_depth: None,
            render_resolves: Vec::new(),
            pending_subpasses: VecDeque::new(),
            render_extent: None,
            render_samples: 1,
            render_color_views: Arc::default(),
            render_depth_view: None,
            render_view_mask: 0,
            bound_graphics_sets: HashMap::new(),
            bound_compute_sets: HashMap::new(),
            push_constants: None,
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Scissor { x: 0, y: 0, width: 0, height: 0 },
            viewport_set: false,
            scissor_set: false,
            blend_constants: [0.0; 4],
            blend_constants_set: false,
            stencil_values: DynamicStencilValues::default(),
            depth_bias: DepthBias::default(),
            one_time: false,
            ops: Vec::new(),
            recording_error: None,
        });
        raw_ptrs.push(Box::into_raw(cb) as u64);
    }
    if let Some(pool) = state.command_pools.get_mut(&info.command_pool.as_raw()) {
        pool.buffers.extend(raw_ptrs.iter().copied());
    }
    for (i, raw) in raw_ptrs.into_iter().enumerate() {
        *p_command_buffers.add(i) = vk::CommandBuffer::from_raw(raw);
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkFreeCommandBuffers(
    device: vk::Device,
    command_pool: vk::CommandPool,
    command_buffer_count: u32,
    p_command_buffers: *const vk::CommandBuffer,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    let mut state = device.state.lock_state();
    for i in 0..command_buffer_count as usize {
        let raw = (*p_command_buffers.add(i)).as_raw();
        let owned = state
            .command_pools
            .get_mut(&command_pool.as_raw())
            .map(|pool| {
                if let Some(pos) = pool.buffers.iter().position(|&b| b == raw) {
                    pool.buffers.swap_remove(pos);
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if owned {
            drop(Box::from_raw(raw as *mut CommandBuffer));
        }
    }
}

unsafe extern "system-unwind" fn vkBeginCommandBuffer(
    command_buffer: vk::CommandBuffer,
    p_begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    let _entry_span = trace::span("vk:BeginCommandBuffer");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if cb.state == CommandBufferState::Recording || p_begin_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let begin = &*p_begin_info;
    cb.reset();
    cb.one_time = begin.flags.contains(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    if cb.level == vk::CommandBufferLevel::SECONDARY && !begin.p_inheritance_info.is_null() {
        let inheritance = &*begin.p_inheritance_info;
        if begin.flags.contains(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE) {
            if let Some(device) = cb.device.as_ref() {
                cb.render_view_mask = device.state.lock_state()
                    .render_passes.get(&inheritance.render_pass.as_raw())
                    .and_then(|pass| pass.subpasses.get(inheritance.subpass as usize))
                    .map_or(0, |subpass| subpass.view_mask);
            }
        }
        if !inheritance.framebuffer.is_null() {
            if let Some(device) = cb.device.as_ref() {
                let state = device.state.lock_state();
                if let Some(framebuffer) = state.framebuffers.get(&inheritance.framebuffer.as_raw()) {
                    let color_id = state
                        .render_passes
                        .get(&inheritance.render_pass.as_raw())
                        .and_then(|rp| rp.subpasses.get(inheritance.subpass as usize))
                        .and_then(|subpass| first_color_view(&subpass.color_attachments, &framebuffer.attachments));
                    if let Some(view_id) = color_id.as_ref() {
                        if let Some(view) = state.image_views.get(view_id) {
                            cb.render_image = Some(view.image);
                        }
                    }
                }
            }
        }
    }
    cb.state = CommandBufferState::Recording;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkEndCommandBuffer(command_buffer: vk::CommandBuffer) -> vk::Result {
    let _entry_span = trace::span("vk:EndCommandBuffer");
    if settings::get().debug {
        eprintln!("a5vk: vkEndCommandBuffer");
    }
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    cb.end_recording()
}

unsafe extern "system-unwind" fn vkResetCommandBuffer(
    command_buffer: vk::CommandBuffer,
    _flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    cb.reset();
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkCmdBindPipeline(
    command_buffer: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    let _entry_span = trace::span("rec:BindPipeline");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    if pipeline_bind_point == vk::PipelineBindPoint::COMPUTE {
        cb.bound_pipeline = Some(pipeline.as_raw());
    } else if pipeline_bind_point == vk::PipelineBindPoint::GRAPHICS {
        cb.bound_graphics_pipeline = Some(pipeline.as_raw());
    }
}

unsafe extern "system-unwind" fn vkCmdBindDescriptorSets(
    command_buffer: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    _layout: vk::PipelineLayout,
    first_set: u32,
    descriptor_set_count: u32,
    p_descriptor_sets: *const vk::DescriptorSet,
    dynamic_offset_count: u32,
    p_dynamic_offsets: *const u32,
) {
    let _entry_span = trace::span("rec:BindDescriptorSets");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_descriptor_sets.is_null() {
        return;
    }
    let is_graphics = pipeline_bind_point == vk::PipelineBindPoint::GRAPHICS;
    let is_compute = pipeline_bind_point == vk::PipelineBindPoint::COMPUTE;
    if !is_graphics && !is_compute {
        return;
    }
    let Some(device) = cb.device.as_ref() else {
        return;
    };
    let dynamic_sets = boundary::lock(&device.dynamic_sets);
    let mut dyc_iter = 0usize;
    let mut bound = Vec::with_capacity(descriptor_set_count as usize);
    for i in 0..descriptor_set_count as usize {
        let set_id = (*p_descriptor_sets.add(i)).as_raw();
        let mut dynamic_offsets = Vec::new();
        if let Some(layout) = dynamic_sets.get(&set_id) {
            for slot in layout.dynamic_slots() {
                if dyc_iter < dynamic_offset_count as usize && !p_dynamic_offsets.is_null() {
                    dynamic_offsets.push((slot, *p_dynamic_offsets.add(dyc_iter)));
                    dyc_iter += 1;
                }
            }
        }
        bound.push((
            first_set + i as u32,
            BoundDescriptorSet { set: set_id, dynamic_offsets, inline: None },
        ));
    }
    drop(dynamic_sets);
    if is_graphics {
        for (set, bound_set) in bound {
            cb.bound_graphics_sets.insert(set, bound_set);
        }
    } else {
        for (set, bound_set) in bound {
            cb.bound_compute_sets.insert(set, bound_set);
        }
    }
}

unsafe extern "system-unwind" fn vkCmdPushDescriptorSetKHR(
    command_buffer: vk::CommandBuffer,
    pipeline_bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    set: u32,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || (descriptor_write_count != 0 && p_descriptor_writes.is_null())
    {
        return;
    }
    let is_graphics = pipeline_bind_point == vk::PipelineBindPoint::GRAPHICS;
    let is_compute = pipeline_bind_point == vk::PipelineBindPoint::COMPUTE;
    if !is_graphics && !is_compute {
        return;
    }
    let Some(device) = cb.device.as_ref() else { return; };
    let mut state = device.state.lock_state();
    let Some(layout) = state.pipeline_layouts.get(&layout.as_raw())
        .and_then(|layout| layout.set_layouts.get(set as usize)).cloned() else { return; };
    let (_, objects) = descriptor_state(&mut state);
    let target_map = if is_graphics {
        &mut cb.bound_graphics_sets
    } else {
        &mut cb.bound_compute_sets
    };
    if let Err(error) = record_push_descriptor_set(
        target_map, &objects, set, layout, descriptor_write_count, p_descriptor_writes,
    ) {
        cb.recording_error.get_or_insert(error);
    }
}

fn record_push_descriptor_set(
    target_map: &mut HashMap<u32, BoundDescriptorSet>,
    objects: &DescriptorObjects<'_>,
    set: u32,
    layout: Arc<DescriptorLayout>,
    descriptor_write_count: u32,
    p_descriptor_writes: *const vk::WriteDescriptorSet<'_>,
) -> Result<(), vk::Result> {
    let existing = target_map
        .get(&set)
        .and_then(|bound| bound.inline.as_deref())
        .filter(|existing| existing.layout == layout)
        .cloned();
    let mut set_data = match existing {
        Some(existing) => existing,
        None => {
            let mut new = DescriptorSet::new(layout)?;
            new.encode_immutable(|descriptor| objects.encode(descriptor));
            new
        }
    };
    apply_descriptor_writes(&mut set_data, objects, descriptor_write_count, p_descriptor_writes);
    target_map.insert(
        set,
        BoundDescriptorSet {
            set: 0,
            dynamic_offsets: Vec::new(),
            inline: Some(Arc::new(set_data)),
        },
    );
    Ok(())
}

unsafe extern "system-unwind" fn vkCmdDispatch(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    record_dispatch(command_buffer, [0; 3], [group_count_x, group_count_y, group_count_z]);
}

unsafe fn record_dispatch(command_buffer: vk::CommandBuffer, base: [u32; 3], grid: [u32; 3]) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let Some(pipeline) = cb.bound_pipeline else {
        return;
    };
    let sets = cb
        .bound_compute_sets
        .iter()
        .map(|(&set, bound)| (set, bound.clone()))
        .collect::<Vec<_>>();
    cb.ops.push(CommandOp::Dispatch {
        pipeline,
        sets,
        push_constants: cb.push_constants.clone(),
        grid,
        base,
    });
}

unsafe extern "system-unwind" fn vkCmdDispatchIndirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let Some(pipeline) = cb.bound_pipeline else {
        return;
    };
    let sets = cb
        .bound_compute_sets
        .iter()
        .map(|(&set, bound)| (set, bound.clone()))
        .collect::<Vec<_>>();
    cb.ops.push(CommandOp::DispatchIndirect {
        pipeline,
        sets,
        push_constants: cb.push_constants.clone(),
        buffer: buffer.as_raw(),
        offset,
    });
}

unsafe extern "system-unwind" fn vkCmdFillBuffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    cb.ops.push(CommandOp::FillBuffer {
        buffer: buffer.as_raw(),
        offset,
        size,
        value: data,
    });
}

unsafe extern "system-unwind" fn vkCmdPipelineBarrier(
    command_buffer: vk::CommandBuffer,
    src_stage_mask: vk::PipelineStageFlags,
    dst_stage_mask: vk::PipelineStageFlags,
    _dependency_flags: vk::DependencyFlags,
    memory_barrier_count: u32,
    p_memory_barriers: *const vk::MemoryBarrier<'_>,
    buffer_memory_barrier_count: u32,
    p_buffer_memory_barriers: *const vk::BufferMemoryBarrier<'_>,
    image_memory_barrier_count: u32,
    p_image_memory_barriers: *const vk::ImageMemoryBarrier<'_>,
) {
    let _entry_span = trace::span("rec:PipelineBarrier");
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let mut src_access = vk::AccessFlags::empty();
    let mut dst_access = vk::AccessFlags::empty();
    if memory_barrier_count != 0 && !p_memory_barriers.is_null() {
        for i in 0..memory_barrier_count as usize {
            let barrier = &*p_memory_barriers.add(i);
            src_access |= barrier.src_access_mask;
            dst_access |= barrier.dst_access_mask;
        }
    }
    if buffer_memory_barrier_count != 0 && !p_buffer_memory_barriers.is_null() {
        for i in 0..buffer_memory_barrier_count as usize {
            let barrier = &*p_buffer_memory_barriers.add(i);
            src_access |= barrier.src_access_mask;
            dst_access |= barrier.dst_access_mask;
        }
    }
    let mut images = Vec::with_capacity(image_memory_barrier_count as usize);
    if image_memory_barrier_count != 0 && !p_image_memory_barriers.is_null() {
        for i in 0..image_memory_barrier_count as usize {
            let barrier = &*p_image_memory_barriers.add(i);
            src_access |= barrier.src_access_mask;
            dst_access |= barrier.dst_access_mask;
            images.push(ImageBarrier {
                image: barrier.image.as_raw(),
                range: subresource_range_from_vk(&barrier.subresource_range),
                _old_layout: barrier.old_layout,
                new_layout: barrier.new_layout,
            });
        }
    }
    let cache = transfer::barrier_cache_action(src_stage_mask, dst_stage_mask, src_access, dst_access);
    if images.is_empty() && cache.is_empty() {
        return;
    }
    cb.ops.push(CommandOp::Barrier { images, cache });
}

unsafe extern "system-unwind" fn vkCmdUpdateBuffer(
    command_buffer: vk::CommandBuffer,
    dst_buffer: vk::Buffer,
    dst_offset: vk::DeviceSize,
    data_size: vk::DeviceSize,
    p_data: *const std::ffi::c_void,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording
        || p_data.is_null()
        || data_size == 0
        || data_size % 4 != 0
    {
        return;
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(p_data as *const u8, data_size as usize).to_vec()
    };
    cb.ops.push(CommandOp::UpdateBuffer {
        buffer: dst_buffer.as_raw(),
        offset: dst_offset,
        data: bytes,
    });
}

unsafe extern "system-unwind" fn vkCmdCopyBuffer(
    command_buffer: vk::CommandBuffer,
    src_buffer: vk::Buffer,
    dst_buffer: vk::Buffer,
    region_count: u32,
    p_regions: *const vk::BufferCopy,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || p_regions.is_null() {
        return;
    }
    let mut regions = Vec::with_capacity(region_count as usize);
    for i in 0..region_count as usize {
        let region = &*p_regions.add(i);
        regions.push(CopyRegion {
            src_offset: region.src_offset,
            dst_offset: region.dst_offset,
            size: region.size,
        });
    }
    cb.ops.push(CommandOp::CopyBuffer {
        src: src_buffer.as_raw(),
        dst: dst_buffer.as_raw(),
        regions,
    });
}

// ---------------------------------------------------------------------------
// Execute and submit
// ---------------------------------------------------------------------------

fn submit_bo_map(
    entries: &mut Vec<DrmMsmGemSubmitBo>,
    handle: u32,
    flags: u32,
) -> usize {
    if let Some(pos) = entries.iter().position(|b| b.handle == handle) {
        entries[pos].flags |= flags;
        pos
    } else {
        entries.push(DrmMsmGemSubmitBo { flags, handle, presumed: 0 });
        entries.len() - 1
    }
}

#[derive(Clone, Copy)]
struct ResolvedBuffer {
    memory_id: u64,
    memory_offset: u64,
    gpu_addr: u64,
    size: u64,
}

/// The set of a binding, and the binding in the form that a draw needs.
fn encoded_descriptor<'a>(
    state: &'a DeviceState,
    bound_sets: &'a [(u32, BoundDescriptorSet)],
    binding: &DescriptorBinding,
) -> Result<(&'a BoundDescriptorSet, &'a Encoded), vk::Result> {
    let (_, bound) = bound_sets.iter().find(|(set, _)| *set == binding.map.set)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let set = bound.inline.as_deref()
        .or_else(|| state.descriptor_sets.get(&bound.set))
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    Ok((bound, set.encoded(binding.slot)))
}

fn resolve_buffer_descriptor(
    state: &DeviceState,
    bound_sets: &[(u32, BoundDescriptorSet)],
    binding: &DescriptorBinding,
) -> Result<ResolvedBuffer, vk::Result> {
    let (bound, Encoded::Buffer(buffer)) = encoded_descriptor(state, bound_sets, binding)? else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let dynamic = bound.dynamic_offsets.iter().find(|(slot, _)| *slot == binding.slot)
        .map_or(0, |(_, offset)| u64::from(*offset));
    resolved_buffer(&(*buffer)?, dynamic)
}

fn resolved_buffer(buffer: &EncodedBuffer, dynamic_offset: u64) -> Result<ResolvedBuffer, vk::Result> {
    Ok(ResolvedBuffer {
        memory_id: buffer.memory_id,
        memory_offset: buffer.memory_offset.saturating_add(dynamic_offset),
        gpu_addr: buffer.gpu_addr.saturating_add(dynamic_offset),
        size: buffer.size_at(dynamic_offset).ok_or(vk::Result::ERROR_UNKNOWN)?,
    })
}

/// Faults since the last check. The kernel completes the fence of a submit
/// that it stopped after a hang, so the wait has no error. A kernel without
/// the query gives no information, which is not a fault. The caller reports
/// that with `first_failure`.
fn new_gpu_faults(known: &mut u32, count: std::io::Result<u32>) -> Option<u32> {
    let count = count.ok()?;
    let new = count.wrapping_sub(std::mem::replace(known, count));
    (new != 0).then_some(new)
}

/// True for the first error only. Without the fault count, a hang gives wrong
/// images and no lost device, so the log must show that the check is off.
fn first_failure(failed: &mut bool, count: &std::io::Result<u32>) -> bool {
    count.is_err() && !std::mem::replace(failed, true)
}

fn submit_and_wait(
    state: &mut DeviceState,
    stage: &str,
    msm: &Arc<MsmDevice>,
    bos: &[DrmMsmGemSubmitBo],
    cmds: &[DrmMsmGemSubmitCmd],
) -> Result<u32, vk::Result> {
    submit_marked_and_wait(state, stage, msm, bos, cmds, &[])
}

/// The buffer with the timestamp commands and their values.
fn gpu_time_buffer(state: &mut DeviceState, msm: &Arc<MsmDevice>) -> Option<Arc<DrawScratch>> {
    if state.gpu_times.is_none() {
        let buffer = draw_scratch_bo(msm, &state.iova, &mut None, gpu_time::BUFFER_BYTES, false).ok()?;
        write_gem_mapped(&buffer.gem, &gpu_time::commands(buffer.iova).ok()?, None).ok()?;
        state.gpu_times = Some(buffer);
    }
    // `finish_submit` gives it back.
    state.gpu_times.take()
}

/// A submit that the GPU has not completed yet.
struct InFlight {
    stage: String,
    fence: u32,
    submit_nanos: u64,
    /// With tracing on, the buffer with the times of these parts.
    times: Option<(Arc<DrawScratch>, Vec<gpu_time::Mark>)>,
}

impl InFlight {
    /// Wait for the GPU. This does not need the device state. Give the result
    /// to `finish_submit`.
    fn wait(&self, msm: &MsmDevice) -> std::io::Result<()> {
        let _span = trace::span(match self.stage.as_str() {
            "graphics" => "msm_wait:graphics",
            "barrier" => "msm_wait:barrier",
            "compute" => "msm_wait:compute",
            _ => "msm_wait:other",
        });
        let start = diagnostics::submit_profile_enabled().then(std::time::Instant::now);
        msm.wait_fence(self.fence, FENCE_TIMEOUT_MS)?;
        if let Some(start) = start {
            diagnostics::record_submit(self.submit_nanos, start.elapsed().as_nanos() as u64);
        }
        Ok(())
    }
}

fn submit_marked_and_wait(
    state: &mut DeviceState,
    stage: &str,
    msm: &Arc<MsmDevice>,
    bos: &[DrmMsmGemSubmitBo],
    cmds: &[DrmMsmGemSubmitCmd],
    marks: &[gpu_time::Mark],
) -> Result<u32, vk::Result> {
    let submit = submit_marked(state, stage, msm, bos, cmds, marks)?;
    let waited = submit.wait(msm);
    finish_submit(state, &submit, waited)
}

/// Submit. With tracing on, also measure the GPU time of each part that
/// `marks` gives.
fn submit_marked(
    state: &mut DeviceState,
    stage: &str,
    msm: &Arc<MsmDevice>,
    bos: &[DrmMsmGemSubmitBo],
    cmds: &[DrmMsmGemSubmitCmd],
    marks: &[gpu_time::Mark],
) -> Result<InFlight, vk::Result> {
    let submit_name = match stage {
        "graphics" => "msm_submit:graphics",
        "barrier" => "msm_submit:barrier",
        "compute" => "msm_submit:compute",
        _ => "msm_submit:other",
    };
    // Without the buffer there are no times, but the work still runs.
    let times = if trace::enabled() { gpu_time_buffer(state, msm) } else { None };
    let timed = times.as_ref().map(|buffer| {
        let mut bos = bos.to_vec();
        let index = submit_bo_map(&mut bos, buffer.gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
        let (cmds, parts) = gpu_time::insert(cmds, marks, index as u32);
        (bos, cmds, parts)
    });
    let (bos, cmds) = timed.as_ref().map_or((bos, cmds), |(bos, cmds, _)| (bos, cmds));
    let profile = diagnostics::submit_profile_enabled();
    let submit_start = profile.then(std::time::Instant::now);
    let submit_span = trace::span(submit_name);
    let fence = msm.submit(bos, cmds, 0).map_err(|err| {
        state.mark_device_lost(stage, &format!("submit failed: {err}"))
    })?;
    let submit_nanos = submit_start
        .map(|start| start.elapsed().as_nanos() as u64)
        .unwrap_or(0);
    drop(submit_span);
    let times = times.zip(timed.map(|(_, _, parts)| parts));
    Ok(InFlight { stage: stage.to_string(), fence, submit_nanos, times })
}

/// Examine a submit after `InFlight::wait`.
fn finish_submit(
    state: &mut DeviceState,
    submit: &InFlight,
    waited: std::io::Result<()>,
) -> Result<u32, vk::Result> {
    let InFlight { stage, fence, times, .. } = submit;
    if let Err(err) = waited {
        return Err(state.mark_device_lost(stage, &format!("fence {fence} wait failed: {err}")));
    }
    // The GPU does the submits in order. Fence numbers can wrap.
    if state.unwaited_fence.is_some_and(|last| fence.wrapping_sub(last) as i32 >= 0) {
        state.unwaited_fence = None;
    }
    let faults = state.msm.queue_faults();
    if first_failure(&mut state.fault_query_failed, &faults) {
        eprintln!("a5vk: cannot read the GPU fault count ({}); a GPU hang will not be reported as a lost device",
            faults.as_ref().unwrap_err());
    }
    if let Some(faults) = new_gpu_faults(&mut state.gpu_faults, faults) {
        return Err(state.mark_device_lost(stage, &format!("fence {fence} completed after {faults} GPU fault(s)")));
    }
    if let Some((buffer, parts)) = times {
        state.gpu_times = Some(buffer.clone());
        let gpu_name = match stage.as_str() {
            "graphics" => "gpu:graphics",
            "barrier" => "gpu:barrier",
            "compute" => "gpu:compute",
            _ => "gpu:other",
        };
        if let Ok(bytes) = read_gem_range_mapped(
            &buffer.gem, 0, gpu_time::used_bytes(parts.len()), buffer.mapping.as_ref(),
        ) {
            for (part, nanos) in parts.iter().zip(gpu_time::durations(&bytes, parts.len())) {
                trace::gpu(gpu_name, part.pass, nanos);
            }
        }
    }
    Ok(*fence)
}

/// Command BO size for batched draws. One MiB holds a full frame's worth of
/// per-draw streams (a few hundred dwords each) without reallocation.
const BATCH_COMMAND_SIZE: u64 = 1 << 20;

/// Draws in one submit when barriers do not end a batch. The kernel resets
/// the GPU when one submit runs for more than about 500 ms: an a5xx has no
/// progress check. Freedreno has the same limit for merged submits.
const MAX_PENDING_BATCH_DRAWS: usize = 128;
/// Submits that the GPU has not completed. Each has its own command buffer of
/// `BATCH_COMMAND_SIZE`, which the driver keeps for later batches.
const MAX_RUNNING_BATCHES: usize = 16;
const FENCE_TIMEOUT_MS: u64 = 5000;
/// The kernel resets the GPU if a submit takes too long.
const MAX_BATCH_COPY_BYTES: u64 = 16 << 20;

/// The same limit for the work of the draws: a batch with this many pixels
/// does not continue in another target. Two large passes are never in one
/// submit, but a pass that follows small ones can be.
const MAX_PENDING_BATCH_PIXELS: u64 = 1920 * 1080;

fn batch_is_full(offset: u64, stream_bytes: u64, capacity: u64, draws: usize, pending_barriers: bool) -> bool {
    offset + stream_bytes > capacity || (pending_barriers && draws >= MAX_PENDING_BATCH_DRAWS)
}

/// Append one draw's PM4 stream to the batched command BO and return the byte
/// offset and the BO index for its `DrmMsmGemSubmitCmd`. Flushes and restarts
/// when the stream would overflow the reused BO.
fn append_draw_to_batch(
    state: &mut DeviceState,
    msm: &Arc<MsmDevice>,
    stream: &[u32],
    reuse_draw_bos: bool,
) -> Result<(u64, u32), vk::Result> {
    let stream_bytes = (stream.len() as u64) * 4;
    if state.draw_batch.commands.is_none() {
        let bo = draw_scratch_bo(
            msm,
            &state.iova,
            &mut state.draw_batch.commands,
            BATCH_COMMAND_SIZE,
            reuse_draw_bos,
        )?;
        state.draw_batch.commands = Some(bo);
    }
    let commands = state.draw_batch.commands.as_ref().unwrap().clone();
    if batch_is_full(
        state.draw_batch.offset, stream_bytes, commands.gem.size(),
        state.draw_batch.cmds.len(), settings::get().pending_barriers,
    ) {
        flush_draw_batch(state)?;
        return append_draw_to_batch(state, msm, stream, reuse_draw_bos);
    }
    let offset = state.draw_batch.offset;
    write_batch_gem(&commands.gem, stream, offset, commands.mapping.as_ref(), offset == 0)
        .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    state.draw_batch.offset += stream_bytes;
    let idx = submit_bo_map(
        &mut state.draw_batch.bos,
        commands.gem.handle(),
        MSM_SUBMIT_BO_READ,
    );
    Ok((offset, idx as u32))
}

/// Discard any queued draw batch without submitting it. Called from
/// `finish_submissions`' failure path: the device is already lost, so the
/// unflushed batch will never be submitted, and this releases its per-draw
/// `keep_alive` GEMs instead of holding them open until device destroy.
fn clear_draw_batch(state: &mut DeviceState) {
    state.draw_batch.bos.clear();
    state.draw_batch.cmds.clear();
    state.draw_batch.marks.clear();
    state.draw_batch.post.clear();
    state.draw_batch.offset = 0;
    state.draw_batch.forget_targets();
}

/// Submit the accumulated draw batch with one fence wait, then run the
/// deferred occlusion readbacks in draw order. Hazard bookkeeping stays in
/// `execute_draw` (it models GPU stream order, not submit time).
///
/// This also waits for all earlier submits, because the GPU does them in order.
fn flush_draw_batch(state: &mut DeviceState) -> Result<(), vk::Result> {
    let Some(flush) = submit_draw_batch(state)? else {
        let Some(fence) = state.unwaited_fence.take() else { return Ok(()) };
        let waited = state.msm.wait_fence(fence, FENCE_TIMEOUT_MS);
        return finish_unwaited(state, fence, waited);
    };
    let waited = flush.submit.wait(&state.msm);
    finish_draw_batch(state, flush, waited)
}

fn finish_unwaited(state: &mut DeviceState, fence: u32, waited: std::io::Result<()>) -> Result<(), vk::Result> {
    waited.map_err(|err| state.mark_device_lost("graphics", &format!("fence {fence} wait failed: {err}")))
}

/// Submit the batch, but let the completion thread wait for it. The caller can
/// prepare the next batch at once.
fn submit_without_wait(
    state_lock: &Arc<Mutex<DeviceState>>,
    state: &mut DeviceState,
) -> Result<(), vk::Result> {
    let Some(flush) = submit_draw_batch(state)? else { return Ok(()) };
    let fence = flush.submit.fence;
    let next = state.idle_batches.pop().unwrap_or_default();
    state.draw_batch = next;
    state.running_batches += 1;
    state.unwaited_fence = Some(fence);
    let (msm, lock) = (state.msm.clone(), state_lock.clone());
    enqueue_completion(&state.executor, &state.sync, state_lock, move || {
        let waited = flush.submit.wait(&msm);
        let mut state = lock.lock_state();
        let next = std::mem::take(&mut state.draw_batch);
        // An error marks the device lost.
        let result = finish_draw_batch(&mut state, flush, waited);
        let done = std::mem::replace(&mut state.draw_batch, next);
        state.running_batches -= 1;
        if result.is_ok() && state.idle_batches.len() < MAX_RUNNING_BATCHES {
            state.idle_batches.push(done);
        }
    })
}

/// Submit the batch at a point where the CPU does not need its results. If too
/// many submits run, first wait until the GPU completes one.
fn end_draw_batch<'a>(
    lock: &'a Arc<Mutex<DeviceState>>,
    mut state: MutexGuard<'a, DeviceState>,
) -> Result<MutexGuard<'a, DeviceState>, vk::Result> {
    if !settings::get().overlaps_submits() {
        return flush_draw_batch_unlocked(lock, state);
    }
    while state.running_batches >= MAX_RUNNING_BATCHES {
        if state.is_device_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        // A completion changes the count under the lock, then the generation.
        let executor = state.executor.clone();
        let generation = executor.generation();
        drop(state);
        executor.wait_for_progress(generation);
        state = lock.lock_state();
    }
    submit_without_wait(lock, &mut state)?;
    Ok(state)
}

/// Run `work` on the completion thread, after all earlier completions. A panic
/// there loses the device.
fn enqueue_completion(
    executor: &QueueExecutor,
    sync: &Arc<SyncState>,
    state_lock: &Arc<Mutex<DeviceState>>,
    work: impl FnOnce() + Send + 'static,
) -> Result<(), vk::Result> {
    executor.enqueue(Lane::Complete, catch_device_loss("queue completion", sync, state_lock, work))
        .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)
}

/// The same, but the application can use the device during the wait. Vulkan
/// does not let it change what the GPU uses, and only the queue thread uses
/// the batch and the hazard state.
fn flush_draw_batch_unlocked<'a>(
    lock: &'a Mutex<DeviceState>,
    mut state: MutexGuard<'a, DeviceState>,
) -> Result<MutexGuard<'a, DeviceState>, vk::Result> {
    if !settings::get().async_submit {
        flush_draw_batch(&mut state)?;
        return Ok(state);
    }
    let Some(flush) = submit_draw_batch(&mut state)? else {
        let Some(fence) = state.unwaited_fence.take() else { return Ok(state) };
        let msm = state.msm.clone();
        drop(state);
        let waited = msm.wait_fence(fence, FENCE_TIMEOUT_MS);
        let mut state = lock.lock_state();
        finish_unwaited(&mut state, fence, waited)?;
        return Ok(state);
    };
    let msm = state.msm.clone();
    drop(state);
    let waited = flush.submit.wait(&msm);
    let mut state = lock.lock_state();
    finish_draw_batch(&mut state, flush, waited)?;
    Ok(state)
}

/// A submitted draw batch, and what to do after the wait.
struct DrawFlush {
    submit: InFlight,
    _code: Vec<Arc<ShaderCode>>,
    post: Vec<PostDraw>,
    batch: DrawBatch,
}

fn submit_draw_batch(state: &mut DeviceState) -> Result<Option<DrawFlush>, vk::Result> {
    let mut batch = std::mem::take(&mut state.draw_batch);
    if batch.cmds.is_empty() {
        state.draw_batch = batch;
        return Ok(None);
    }
    if settings::get().batch_stats {
        eprintln!("a5vk: batch flush cmds={} bos={}", batch.cmds.len(), batch.bos.len());
    }
    let msm = state.msm.clone();
    let bos = std::mem::take(&mut batch.bos);
    let cmds = std::mem::take(&mut batch.cmds);
    let post = std::mem::take(&mut batch.post);
    let marks = std::mem::take(&mut batch.marks);
    batch.offset = 0;
    batch.copied_bytes = 0;
    batch.forget_targets();
    let submit = submit_marked(state, "graphics", &msm, &bos, &cmds, &marks)?;
    let code = std::mem::take(&mut batch.code);
    Ok(Some(DrawFlush { submit, _code: code, post, batch }))
}

fn finish_draw_batch(
    state: &mut DeviceState,
    flush: DrawFlush,
    waited: std::io::Result<()>,
) -> Result<(), vk::Result> {
    let DrawFlush { submit, _code, post, batch } = flush;
    finish_submit(state, &submit, waited)?;
    for p in post {
        if p.occlusion_active {
            let bytes = read_gem_range_mapped(&p.completion.gem, 16, 24, p.completion.mapping.as_ref())
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let start = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let stop = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
            let delta = stop.wrapping_sub(start);
            if let Some((_, query_idx, samples)) = state.active_occlusion_query.as_mut() {
                *samples = samples.saturating_add(delta);
                if settings::get().debug {
                    eprintln!(
                        "a5vk: occlusion query={} start={} stop={} delta={} total={}",
                        query_idx, start, stop, delta, *samples,
                    );
                }
            }
        }
    }
    state.draw_batch = batch;
    Ok(())
}

/// Complete the copies in the batch, and all earlier submits, before the CPU
/// reads a buffer.
fn finish_buffer_copies(state: &mut DeviceState) -> Result<(), vk::Result> {
    if state.draw_batch.copied_bytes == 0 && state.unwaited_fence.is_none() {
        return Ok(());
    }
    flush_draw_batch(state)
}

fn read_buffer_bytes(
    state: &mut DeviceState,
    buffer_id: u64,
    offset: u64,
    size: u64,
) -> Result<Vec<u8>, vk::Result> {
    finish_buffer_copies(state)?;
    let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let end = offset
        .checked_add(size)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    if end > buffer.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let range = bound
        .offset
        .checked_add(offset)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    read_gem_range(&memory.gem, range, size).map_err(|_| vk::Result::ERROR_UNKNOWN)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectDrawArgs {
    NonIndexed {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
}

fn parse_indirect_draw(bytes: &[u8], indexed: bool) -> Option<IndirectDrawArgs> {
    let words = if indexed { 5 } else { 4 };
    if bytes.len() < words * 4 {
        return None;
    }
    let read = |i: usize| -> u32 {
        let off = i * 4;
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    if indexed {
        Some(IndirectDrawArgs::Indexed {
            index_count: read(0),
            instance_count: read(1),
            first_index: read(2),
            vertex_offset: read(3) as i32,
            first_instance: read(4),
        })
    } else {
        Some(IndirectDrawArgs::NonIndexed {
            vertex_count: read(0),
            instance_count: read(1),
            first_vertex: read(2),
            first_instance: read(3),
        })
    }
}

fn execute_dispatch_indirect(
    state: &mut DeviceState,
    pipeline_id: u64,
    bound_sets: &[(u32, BoundDescriptorSet)],
    buffer: u64,
    offset: u64,
    push_constants: Option<&PushConstants>,
) -> Result<(), vk::Result> {
    if offset % 4 != 0 {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    flush_hazards_for_cpu(state, false)?;
    let bytes = read_buffer_bytes(state, buffer, offset, 12)?;
    let grid = [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
    ];
    execute_dispatch(state, pipeline_id, bound_sets, grid, [0; 3], push_constants)
}

/// The view of a texel buffer, or `None` if the descriptor is of another type.
fn resolve_texel_view<'a>(
    state: &'a DeviceState,
    bound_sets: &'a [(u32, BoundDescriptorSet)],
    binding: &DescriptorBinding,
    usage: vk::BufferUsageFlags,
) -> Result<Option<&'a EncodedTexelView>, vk::Result> {
    match encoded_descriptor(state, bound_sets, binding)?.1 {
        Encoded::TexelView(Ok(view)) if view.usage & usage.as_raw() == usage.as_raw() => Ok(Some(view)),
        Encoded::TexelView(Ok(_)) => Err(vk::Result::ERROR_UNKNOWN),
        Encoded::TexelView(Err(error)) => Err(*error),
        _ => Ok(None),
    }
}

/// A5xx buffer textures split the element count between WIDTH and HEIGHT.
/// See Mesa fd5_texture.c (PIPE_BUFFER).
fn pack_texel_buffer_descriptor(format: vk::Format, size: u64, gpu_addr: u64) -> Result<[u32; 12], vk::Result> {
    let (fmt, bpp) = texel_buffer_format(format).ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
    let elements = (size / u64::from(bpp)) as u32;
    let mut words = [0u32; 12];
    words[0] = (fmt.tfmt << 22) | (fmt.swap << 30)
        | (fmt.swizzle[0] << 4) | (fmt.swizzle[1] << 7)
        | (fmt.swizzle[2] << 10) | (fmt.swizzle[3] << 13)
        | if fmt.srgb { 4 } else { 0 };
    words[1] = (elements & 0x7fff) | ((elements >> 15) << 15);
    words[2] = (4 << 29) | 0x10; // TYPE=BUFFER, BUFFER bit
    words[4] = gpu_addr as u32;
    words[5] = (gpu_addr >> 32) as u32;
    Ok(words)
}

fn storage_texel_buffer_format(format: vk::Format) -> bool {
    // Keep this table in sync with storage_texel_format in the compiler shim.
    // B10G11R11_UFLOAT is not here: the GPU changes its smallest values
    // (denormals) to 0, so a copy of the data is not exact.
    matches!(transfer::canonical_color_format(format),
        vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT
        | vk::Format::R8G8_UNORM | vk::Format::R8G8_SNORM | vk::Format::R8G8_UINT | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SNORM | vk::Format::R8G8B8A8_UINT | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16_UNORM | vk::Format::R16_SNORM | vk::Format::R16_UINT | vk::Format::R16_SINT | vk::Format::R16_SFLOAT
        | vk::Format::R16G16_UNORM | vk::Format::R16G16_SNORM | vk::Format::R16G16_UINT | vk::Format::R16G16_SINT | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM | vk::Format::R16G16B16A16_SNORM | vk::Format::R16G16B16A16_UINT | vk::Format::R16G16B16A16_SINT | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32_UINT | vk::Format::R32_SINT | vk::Format::R32_SFLOAT
        | vk::Format::R32G32_UINT | vk::Format::R32G32_SINT | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT | vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2B10G10R10_UINT_PACK32)
}

fn storage_image_format(format: vk::Format) -> Option<StorageImageFormat> {
    let format = transfer::canonical_color_format(format);
    match format {
        vk::Format::R32_UINT => Some(StorageImageFormat::R32Uint),
        vk::Format::R32_SINT => Some(StorageImageFormat::R32Sint),
        vk::Format::R32_SFLOAT => Some(StorageImageFormat::R32Sfloat),
        vk::Format::R8G8B8A8_SNORM => Some(StorageImageFormat::RawWords { words: 1 }),
        vk::Format::R32G32_SFLOAT | vk::Format::R32G32_UINT | vk::Format::R32G32_SINT =>
            Some(StorageImageFormat::RawWords { words: 2 }),
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_UINT | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => {
            let (info, bytes_per_pixel) = texel_buffer_format(format)?;
            Some(StorageImageFormat::Typed { tfmt: info.tfmt, bytes_per_pixel })
        }
        _ => None,
    }
}

fn resolve_storage_image(
    state: &DeviceState,
    bound_sets: &[(u32, BoundDescriptorSet)],
    binding: &DescriptorBinding,
    shader: &compiler::CompiledShader,
) -> Result<(StorageImageBinding, u32), vk::Result> {
    let map = &binding.map;
    let descriptor = resolve_image_binding(state, bound_sets, map, binding.array_element)?;
    let view = state.image_views.get(&descriptor.image_view).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image = state.images.get(&view.image).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let format = storage_image_format(view.format).ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
    if transfer::bytes_per_pixel(view.format) != Some(image._bytes_per_pixel)
        || view.aspect != vk::ImageAspectFlags::COLOR || view.level_count != 1
        || image.samples != 1
        || !image._usage.contains(vk::ImageUsageFlags::STORAGE)
    {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    let bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if bound.offset.checked_add(image.size).is_none_or(|end| end > memory.size) {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let geometry = image_geometry_of(image)?;
    let (width, height, pitch) = geometry.mip_extent(view.base_mip_level)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let offset = geometry.subresource_offset(view.base_mip_level, view.base_array_layer)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let addr = bound.gpu_addr.checked_add(offset).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let (depth, layer_stride) = match (image.image_type, view.view_type) {
        (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY)
        | (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) =>
            (view.layer_count, geometry.layer_stride()),
        (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D) =>
            (geometry.mip_depth(view.base_mip_level).map_err(|_| vk::Result::ERROR_UNKNOWN)?,
             geometry.mip_slice_pitch(view.base_mip_level).map_err(|_| vk::Result::ERROR_UNKNOWN)?),
        _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    };
    let texture = if shader.images.texture_mask & (1 << map.flat_slot) != 0 {
        let mut texture = pack_texture_descriptor(image, view, bound.gpu_addr)?;
        // Mesa treats storage cube maps as 2D arrays of faces.
        if matches!(view.view_type, vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY) {
            texture[2] = (texture[2] & !(7 << 29)) | (1 << 29);
            texture[5] = (texture[5] & 0x1ffff) | (depth << 17);
        }
        Some(texture)
    } else {
        None
    };
    let pitch = u32::try_from(pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
    let layer_pitch = u32::try_from(layer_stride).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
    Ok((StorageImageBinding {
        slot: map.flat_slot,
        format,
        addr,
        width,
        height,
        depth,
        pitch,
        layer_pitch,
        texture,
    }, memory.gem.handle()))
}

fn execute_dispatch(
    state: &mut DeviceState,
    pipeline_id: u64,
    bound_sets: &[(u32, BoundDescriptorSet)],
    grid: [u32; 3],
    base: [u32; 3],
    push_constants: Option<&PushConstants>,
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, false)?;
    let pipeline = state
        .pipelines
        .get(&pipeline_id)
        .cloned()
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let shader = &pipeline.shader.compiled;
    let msm = state.msm.clone();
    let push = prepare_push_ubo(state, shader, &pipeline.bindings, bound_sets, push_constants, Stage::Compute, 0)?;

    let mut ssbo_bindings = Vec::new();
    let mut ssbo_handles = Vec::new();
    let mut ubo_resolved = Vec::new();
    let mut storage_images = Vec::new();
    let sampled_bindings: Vec<_> = pipeline.bindings.iter()
        .copied()
        .filter(|binding| binding.map.kind != BindingKind::StorageImage as u32)
        .collect();
    let texture_state = resolve_stage_textures(state, &sampled_bindings, bound_sets, shader)?;
    for binding in &pipeline.bindings {
        let map = &binding.map;
        if is_push_binding(map) {
            continue;
        }
        if map.kind == BindingKind::StorageImage as u32 {
            if (shader.images.dims_mask | shader.images.texture_mask) & (1 << map.flat_slot) != 0 {
                let (image, handle) = resolve_storage_image(state, bound_sets, binding, shader)?;
                storage_images.push(image);
                ssbo_handles.push(handle);
            }
            continue;
        }
        if map.kind == BindingKind::Ubo as u32 {
            if let Ok(resolved) = resolve_buffer_descriptor(state, bound_sets, binding) {
                ubo_resolved.push((map.flat_slot, resolved));
            }
            continue;
        }
        if map.kind != BindingKind::Ssbo as u32 {
            continue;
        }
        // A slot that the shader does not use can have no descriptor.
        if map.flat_slot < 32 && shader.ssbo_slots_used & (1 << map.flat_slot) == 0 {
            ssbo_bindings.push(SsboBinding { addr: 0, size: 0 });
            continue;
        }
        let resolved = match resolve_texel_view(
            state, bound_sets, binding, vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
        )? {
            Some(view) => resolved_buffer(&view.buffer, 0)?,
            None => resolve_buffer_descriptor(state, bound_sets, binding)?,
        };
        if resolved.size > u32::MAX as u64 {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        let memory = state
            .memories
            .get(&resolved.memory_id)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        ssbo_bindings.push(SsboBinding {
            addr: resolved.gpu_addr,
            size: resolved.size as u32,
        });
        ssbo_handles.push(memory.gem.handle());
    }

    let gpu_code = pipeline.shader.gpu_code(state)?;
    let code_gem = &gpu_code.gem;
    let code_iova = gpu_code.iova;

    let short_copies = copy_short_ubos(state, shader, &mut ubo_resolved)?;
    let mut ubo_uploads = Vec::new();
    for range in &shader.ubo_ranges {
        if range.size_bytes == 0 {
            continue;
        }
        if range.block as i32 == shader.consts_ubo_idx {
            ubo_uploads.push(constant_data_upload(shader, range)?);
            continue;
        }
        if let Some(push) = push.as_ref().filter(|push| push.slot == range.block) {
            ubo_uploads.push(push.upload(range));
            continue;
        }
        let Some((_, descriptor)) =
            ubo_resolved.iter().find(|(slot, _)| *slot == range.block)
        else {
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        ubo_uploads.push(buffer_ubo_upload(state, descriptor, range)?);
    }
    let (ubo_ptrs, ubo_memory_ids) = ubo_pointer_table(
        shader.num_ubos,
        u32::try_from(shader.consts_ubo_idx).ok().map(|slot| {
            (slot, code_iova.saturating_add(shader.info_constant_data_offset as u64))
        }),
        push.as_ref().map(|push| (push.slot, push.address())),
        &ubo_resolved,
    );

    let (control_handle, control_iova, seqno) = {
        let control = state
            .control
            .as_mut()
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        control.seqno = control.seqno.wrapping_add(1);
        if control.seqno == 0 {
            control.seqno = 1;
        }
        (control.gem.handle(), control.iova, control.seqno)
    };

    let private = allocate_shader_private_memory(state, shader.pvtmem_size)?;
    let private_addr = private.as_ref().map_or(0, |(_, addr)| *addr);
    let border_addr = state.border_color.as_ref().map_or(0, |(_, addr)| *addr);
    let samplers: Vec<_> = texture_state.samplers.iter().copied().map(compute_sampler_descriptor).collect();
    let stream = emit_compute_with_descriptors_and_border(&ComputeJob {
        shader,
        code_addr: code_iova,
        grid,
        ssbos: &ssbo_bindings,
        ubo_uploads: &ubo_uploads,
        ubo_ptrs: &ubo_ptrs,
        control_addr: control_iova,
        seqno,
        gpu_id: 508,
    }, base, private_addr, &storage_images, &texture_state.textures, &samplers, border_addr)
    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    diagnostics::dump_command_stream("compute", &stream.dwords);
    let cmd_size = (stream.dwords.len() as u64).saturating_mul(4).max(4);
    let (cmd_gem, _cmd_iova) =
        alloc_bo(&msm, &state.iova, cmd_size, MSM_BO_WC).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    write_gem(&cmd_gem, &stream.dwords).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;

    let mut bos = Vec::new();
    let cmd_idx = submit_bo_map(&mut bos, cmd_gem.handle(), MSM_SUBMIT_BO_READ);
    submit_bo_map(&mut bos, code_gem.handle(), MSM_SUBMIT_BO_READ);
    if let Some((gem, _)) = push.as_ref().and_then(|push| push.backing.as_ref()) {
        submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ);
    }
    for gem in &short_copies {
        submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ);
    }
    if let Some((gem, _)) = &private {
        submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
    }
    for id in ubo_memory_ids {
        let memory = state.memories.get(&id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        submit_bo_map(&mut bos, memory.gem.handle(), MSM_SUBMIT_BO_READ);
    }
    for id in texture_state.memory_ids {
        let memory = state.memories.get(&id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        submit_bo_map(&mut bos, memory.gem.handle(), MSM_SUBMIT_BO_READ);
    }
    for handle in ssbo_handles {
        submit_bo_map(&mut bos, handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
    }
    if !texture_state.samplers.is_empty() {
        if let Some((gem, _)) = &state.border_color {
            submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ);
        }
    }
    submit_bo_map(&mut bos, control_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
    let cmds = [DrmMsmGemSubmitCmd {
        kind: MSM_SUBMIT_CMD_BUF,
        submit_idx: cmd_idx as u32,
        submit_offset: 0,
        size: (stream.dwords.len() * 4) as u32,
        pad: 0,
        nr_relocs: 0,
        relocs: 0,
    }];
    submit_and_wait(state, "compute", &msm, &bos, &cmds)?;
    state.hazards.note_barrier(CacheAction {
        flush_color: false,
        invalidate_uche: true,
        clean_cache: true,
    });
    Ok(())
}

fn execute_update_buffer(
    state: &mut DeviceState,
    buffer_id: u64,
    offset: u64,
    data: &[u8],
) -> Result<(), vk::Result> {
    let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    if offset % 4 != 0
        || offset
            .checked_add(data.len() as u64)
            .map(|v| v > buffer.size)
            .unwrap_or(true)
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    flush_hazards_for_cpu(state, true)?;
    let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    write_gem_range(
        &memory.gem,
        bound
            .offset
            .checked_add(offset)
            .ok_or(vk::Result::ERROR_UNKNOWN)?,
        data,
    )
    .map_err(|_| vk::Result::ERROR_UNKNOWN)
}

fn is_gpu_copy(regions: &[CopyRegion]) -> bool {
    regions.iter().all(|r| buffer_copy::is_word_copy(r.src_offset, r.dst_offset, r.size))
}

fn ensure_buffer_copy_shader(state: &mut DeviceState) -> Result<Arc<PipelineShader>, vk::Result> {
    if let Some(shader) = &state.buffer_copy_cs {
        return Ok(shader.clone());
    }
    let binding = |binding, kind: BindingKind, flat_slot| RawBindingMap {
        set: 0, binding, flat_slot, kind: kind as u32, sampler_slot: 0,
    };
    let bindings = [
        binding(0, BindingKind::Ubo, 0), binding(1, BindingKind::Ssbo, 0), binding(2, BindingKind::Ssbo, 1),
    ];
    let compiled = compiler::compile_spirv_entry(
        include_bytes!("shaders/buffer_copy.comp.spv"), Stage::Compute, &bindings, "main",
    ).map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let shader = PipelineShader::new(compiled);
    state.buffer_copy_cs = Some(shader.clone());
    Ok(shader)
}

/// Add one part of a buffer copy to the batch. `src` and `dst` are the handles
/// of the memory.
fn append_buffer_copy(
    state: &mut DeviceState,
    step: &buffer_copy::Step,
    src: u32,
    dst: u32,
) -> Result<(), vk::Result> {
    let action = state.hazards.before_cpu_access(true);
    let control = state.control.as_mut().ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
    control.seqno = control.seqno.wrapping_add(1).max(1);
    let (control_handle, control_addr, seqno) = (control.gem.handle(), control.iova, control.seqno);
    let mut b = Pm4Builder::new();
    b.append_stream(&transfer::emit_cache_barrier(action, control_addr, seqno)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?);
    let mut bos = vec![
        (control_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE),
        (src, MSM_SUBMIT_BO_READ),
        (dst, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE),
    ];
    let mut code = None;
    match *step {
        buffer_copy::Step::CommandProcessor { src, dst, words } => {
            buffer_copy::emit_command_processor_copy(&mut b, src, dst, words)
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        }
        buffer_copy::Step::Dispatch(copy) => {
            let shader = ensure_buffer_copy_shader(state)?;
            let gpu_code = shader.gpu_code(state)?;
            let params: Vec<u8> = copy.params.iter().flat_map(|word| word.to_le_bytes()).collect();
            // The shader has its parameters in constants, so it needs no
            // address of the uniform block.
            let stream = compute::emit_compute(&ComputeJob {
                shader: &shader.compiled,
                code_addr: gpu_code.iova,
                grid: [copy.groups, 1, 1],
                ssbos: &[copy.src, copy.dst],
                ubo_uploads: &build_inline_ubo_uploads(&shader.compiled, &params)?,
                ubo_ptrs: &build_inline_ubo_ptrs(&shader.compiled, gpu_code.iova, 0),
                control_addr,
                seqno,
                gpu_id: state._info.gpu_id as u32,
            }).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            b.append_stream(&stream.dwords);
            bos.push((gpu_code.gem.handle(), MSM_SUBMIT_BO_READ));
            code = Some(gpu_code);
        }
    }
    let stream = b.into_dwords();
    diagnostics::dump_command_stream("copy", &stream);
    let msm = state.msm.clone();
    let (offset, command_idx) = append_draw_to_batch(state, &msm, &stream, settings::get().cache_draw_bos)?;
    let pass = state.current_pass;
    let batch = &mut state.draw_batch;
    for (handle, flags) in bos {
        submit_bo_map(&mut batch.bos, handle, flags);
    }
    if trace::enabled() {
        batch.mark(pass);
    }
    batch.cmds.push(DrmMsmGemSubmitCmd {
        kind: MSM_SUBMIT_CMD_BUF,
        submit_idx: command_idx,
        submit_offset: offset as u32,
        size: (stream.len() * 4) as u32,
        pad: 0,
        nr_relocs: 0,
        relocs: 0,
    });
    batch.code.extend(code);
    batch.copied_bytes += step.bytes();
    if batch.copied_bytes >= MAX_BATCH_COPY_BYTES {
        flush_draw_batch(state)?;
    }
    Ok(())
}

fn execute_copy_buffer(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    regions: &[CopyRegion],
) -> Result<(), vk::Result> {
    if settings::get().gpu_buffer_copies && is_gpu_copy(regions) {
        return copy_buffer_on_gpu(state, src_id, dst_id, regions);
    }
    {
        let _span = trace::span("flush:copy_buffer_hazard");
        flush_hazards_for_cpu(state, true)?;
    }
    let src = state.buffers.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst = state.buffers.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_bound = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_bound = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_mem = state.memories.get(&src_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_mem = state.memories.get(&dst_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    for region in regions {
        if region.size == 0 {
            continue;
        }
        let src_range = src_bound
            .offset
            .checked_add(region.src_offset)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        let dst_range = dst_bound
            .offset
            .checked_add(region.dst_offset)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        if src_range
            .checked_add(region.size)
            .map(|v| v > src_mem.size)
            .unwrap_or(true)
            || dst_range
                .checked_add(region.size)
                .map(|v| v > dst_mem.size)
                .unwrap_or(true)
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        trace::count("copy_buffer_bytes", region.size);
        trace::count("copy_buffer_regions", 1);
        let bytes = read_gem_range(&src_mem.gem, src_range, region.size)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        write_gem_range(&dst_mem.gem, dst_range, &bytes)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    }
    Ok(())
}

fn copy_buffer_on_gpu(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    regions: &[CopyRegion],
) -> Result<(), vk::Result> {
    let bound = |id: u64| {
        let buffer = state.buffers.get(&id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        Ok((memory.gem.handle(), memory.iova, bound.offset, memory.size))
    };
    let (src, dst) = (bound(src_id)?, bound(dst_id)?);
    let address = |(_, base, bound, memory_size): (u32, u64, u64, u64), offset: u64, size: u64| {
        bound.checked_add(offset)
            .filter(|start| start.checked_add(size).is_some_and(|end| end <= memory_size))
            .map(|start| base + start)
            .ok_or(vk::Result::ERROR_UNKNOWN)
    };
    for region in regions {
        let src_address = address(src, region.src_offset, region.size)?;
        let dst_address = address(dst, region.dst_offset, region.size)?;
        trace::count("copy_buffer_bytes", region.size);
        trace::count("copy_buffer_regions", 1);
        for step in buffer_copy::steps(src_address, dst_address, region.size) {
            append_buffer_copy(state, &step, src.0, dst.0)?;
        }
    }
    Ok(())
}

fn image_geometry_of(image: &Image) -> Result<ImageGeometry, vk::Result> {
    let extent = image.extent;
    let geometry = if image.image_type == vk::ImageType::TYPE_3D {
        ImageGeometry::new_3d(
            image.format, extent.width, extent.height, extent.depth,
            image.mip_levels, image.array_layers, image.samples,
        )
    } else {
        ImageGeometry::new_with_samples(
            image.format, extent.width, extent.height,
            image.mip_levels, image.array_layers, image.samples,
        )
    };
    geometry.map_err(|_| vk::Result::ERROR_UNKNOWN)
}

/// The three steps behind a CPU-prepped GEM mapping, so the pairing guard
/// ([`GemMap`]) can be tested without a DRM device.
trait GemMapping {
    /// The live CPU mapping; dropping it unmaps.
    type Mapping;
    /// `MSM_GEM_CPU_PREP` with `prep` flags.
    fn prep(&self, prep: u32) -> Result<(), vk::Result>;
    /// Map the whole object.
    fn map(&self) -> Result<Self::Mapping, vk::Result>;
    /// `MSM_GEM_CPU_FINI`; failure is not actionable here.
    fn fini(&self);
    fn mapping_ptr(mapping: &Self::Mapping) -> *mut u8;
}

impl GemMapping for Gem {
    type Mapping = MappedGem;

    fn prep(&self, prep: u32) -> Result<(), vk::Result> {
        self.device()
            .gem_cpu_prep(self.handle(), prep)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)
    }

    fn map(&self) -> Result<MappedGem, vk::Result> {
        Gem::map(self, self.size().max(1), 0).map_err(|_| vk::Result::ERROR_UNKNOWN)
    }

    fn fini(&self) {
        let _ = self.device().gem_cpu_fini(self.handle());
    }

    fn mapping_ptr(mapping: &MappedGem) -> *mut u8 {
        mapping.as_ptr()
    }
}

/// A CPU-prepped GEM mapping. `MSM_GEM_CPU_PREP` is paired with
/// `MSM_GEM_CPU_FINI` (and the mapping released first) on every exit path,
/// including `?` returns taken while it is held. The guard is created right
/// after a successful prep, so a failed map is cleaned up by the same `Drop`.
struct GemMap<'a, G: GemMapping = Gem> {
    gem: &'a G,
    mapped: Option<G::Mapping>,
}

impl<G: GemMapping> GemMap<'_, G> {
    fn as_ptr(&self) -> *mut u8 {
        self.mapped.as_ref().map_or(std::ptr::null_mut(), G::mapping_ptr)
    }
}

impl<G: GemMapping> Drop for GemMap<'_, G> {
    fn drop(&mut self) {
        drop(self.mapped.take());
        self.gem.fini();
    }
}

fn map_with<G: GemMapping>(gem: &G, prep: u32) -> Result<GemMap<'_, G>, vk::Result> {
    gem.prep(prep)?;
    let mut guard = GemMap { gem, mapped: None };
    guard.mapped = Some(gem.map()?);
    Ok(guard)
}

fn map_gem<'a>(gem: &'a Gem, prep: u32) -> Result<GemMap<'a>, vk::Result> {
    map_with(gem, prep)
}

fn map_gem_read(gem: &Gem) -> Result<GemMap<'_>, vk::Result> {
    map_gem(gem, MSM_PREP_READ)
}

fn map_gem_write(gem: &Gem) -> Result<GemMap<'_>, vk::Result> {
    map_gem(gem, MSM_PREP_WRITE)
}

/// Explicitly end a mapping early. Dropping the guard has the same effect.
fn finish_gem_map(_gem: &Gem, mapped: GemMap<'_>) {
    drop(mapped);
}

#[cfg(test)]
mod gem_map_guard_tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    type Log = Rc<RefCell<Vec<String>>>;

    struct FakeGem {
        name: &'static str,
        log: Log,
        fail_prep: bool,
        fail_map: bool,
    }

    struct FakeMapping {
        name: &'static str,
        log: Log,
    }

    impl Drop for FakeMapping {
        fn drop(&mut self) {
            self.log.borrow_mut().push(format!("unmap {}", self.name));
        }
    }

    impl GemMapping for FakeGem {
        type Mapping = FakeMapping;

        fn prep(&self, _prep: u32) -> Result<(), vk::Result> {
            self.log.borrow_mut().push(format!("prep {}", self.name));
            if self.fail_prep {
                Err(vk::Result::ERROR_UNKNOWN)
            } else {
                Ok(())
            }
        }

        fn map(&self) -> Result<FakeMapping, vk::Result> {
            self.log.borrow_mut().push(format!("map {}", self.name));
            if self.fail_map {
                Err(vk::Result::ERROR_MEMORY_MAP_FAILED)
            } else {
                Ok(FakeMapping { name: self.name, log: self.log.clone() })
            }
        }

        fn fini(&self) {
            self.log.borrow_mut().push(format!("fini {}", self.name));
        }

        fn mapping_ptr(_mapping: &FakeMapping) -> *mut u8 {
            std::ptr::NonNull::dangling().as_ptr()
        }
    }

    fn gem(name: &'static str, log: &Log, fail_prep: bool, fail_map: bool) -> FakeGem {
        FakeGem { name, log: log.clone(), fail_prep, fail_map }
    }

    fn log_of(log: &Log) -> Vec<String> {
        log.borrow().clone()
    }

    #[test]
    fn normal_completion_unmaps_before_fini() {
        let log = Log::default();
        let g = gem("a", &log, false, false);
        {
            let m = map_with(&g, MSM_PREP_READ).expect("map");
            assert!(!m.as_ptr().is_null());
        }
        assert_eq!(log_of(&log), ["prep a", "map a", "unmap a", "fini a"]);
    }

    #[test]
    fn explicit_finish_matches_drop() {
        let log = Log::default();
        let g = gem("a", &log, false, false);
        drop(map_with(&g, MSM_PREP_WRITE).expect("map"));
        assert_eq!(log_of(&log), ["prep a", "map a", "unmap a", "fini a"]);
    }

    #[test]
    fn failed_prep_never_finishes() {
        let log = Log::default();
        let g = gem("a", &log, true, false);
        assert_eq!(map_with(&g, MSM_PREP_READ).err(), Some(vk::Result::ERROR_UNKNOWN));
        assert_eq!(log_of(&log), ["prep a"]);
    }

    #[test]
    fn failed_map_after_prep_finishes_once() {
        let log = Log::default();
        let g = gem("a", &log, false, true);
        assert_eq!(map_with(&g, MSM_PREP_READ).err(), Some(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(log_of(&log), ["prep a", "map a", "fini a"]);
    }

    #[test]
    fn early_error_return_while_held_is_paired() {
        let log = Log::default();
        let g = gem("a", &log, false, false);
        let run = |g: &FakeGem| -> Result<(), vk::Result> {
            let _held = map_with(g, MSM_PREP_READ)?;
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        };
        assert_eq!(run(&g), Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(log_of(&log), ["prep a", "map a", "unmap a", "fini a"]);
    }

    #[test]
    fn failed_second_map_releases_first_after_second_fini() {
        let log = Log::default();
        let src = gem("src", &log, false, false);
        let dst = gem("dst", &log, false, true);
        let run = |s: &FakeGem, d: &FakeGem| -> Result<(), vk::Result> {
            let _src = map_with(s, MSM_PREP_READ)?;
            let _dst = map_with(d, MSM_PREP_WRITE)?;
            Ok(())
        };
        assert_eq!(run(&src, &dst), Err(vk::Result::ERROR_MEMORY_MAP_FAILED));
        assert_eq!(
            log_of(&log),
            ["prep src", "map src", "prep dst", "map dst", "fini dst", "unmap src", "fini src"]
        );
    }

    #[test]
    fn failed_second_prep_still_pairs_the_first() {
        let log = Log::default();
        let src = gem("src", &log, false, false);
        let dst = gem("dst", &log, true, false);
        let run = |s: &FakeGem, d: &FakeGem| -> Result<(), vk::Result> {
            let _src = map_with(s, MSM_PREP_READ)?;
            let _dst = map_with(d, MSM_PREP_WRITE)?;
            Ok(())
        };
        assert_eq!(run(&src, &dst), Err(vk::Result::ERROR_UNKNOWN));
        assert_eq!(log_of(&log), ["prep src", "map src", "prep dst", "unmap src", "fini src"]);
    }
}

/// Shader constant-data UBOs point into the compiler's own instruction/data
/// blob, not an application descriptor. IR3 may preload aligned ranges into
/// the constant file; bytes beyond the compiled constant data are padding.
fn constant_data_upload(
    shader: &compiler::CompiledShader,
    range: &compiler::UboRange,
) -> Result<UboUpload, vk::Result> {
    constant_data_words(&shader.code, shader.info_constant_data_offset, range)
}

fn constant_data_words(
    code: &[u32],
    data_offset: u32,
    range: &compiler::UboRange,
) -> Result<UboUpload, vk::Result> {
    if range.offset_bytes % 16 != 0 {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let data_offset = data_offset as usize;
    let code_bytes = code.len().checked_mul(4).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if data_offset > code_bytes {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let start = data_offset
        .checked_add(range.start_bytes as usize)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let mut data = vec![0u32; (range.size_bytes as usize).div_ceil(4)];
    let copy_len = (range.size_bytes as usize).min(code_bytes.saturating_sub(start));
    for i in 0..copy_len {
        let source = start + i;
        let byte = (code[source / 4] >> ((source % 4) * 8)) & 0xff;
        data[i / 4] |= byte << ((i % 4) * 8);
    }
    Ok(UboUpload {
        dst_offset_vec4: range.offset_bytes / 16,
        data: UboData::Words(data),
    })
}

fn padded_ubo_words(bytes: &[u8], size_bytes: u32) -> Vec<u32> {
    let mut data = vec![0u32; (size_bytes as usize).div_ceil(4)];
    for (word, chunk) in data.iter_mut().zip(bytes.chunks(4)) {
        let mut packed = [0u8; 4];
        packed[..chunk.len()].copy_from_slice(chunk);
        *word = u32::from_le_bytes(packed);
    }
    data
}

/// The unit of a load of uniform data by the GPU.
const UBO_LOAD_BYTES: u64 = 64;

impl ResolvedBuffer {
    /// The bytes from the start of the descriptor that the GPU can read: up to
    /// the end of the last load unit. Buffers have an alignment of 4096, so
    /// the bytes after a short buffer are its own padding. After a short
    /// descriptor, they are other data of its buffer. A robust read outside
    /// the descriptor can return both.
    fn readable_size(&self) -> u64 {
        (self.gpu_addr + self.size).next_multiple_of(UBO_LOAD_BYTES) - self.gpu_addr
    }
}

/// The range as a load by the GPU, or `None` if the CPU must copy it: the GPU
/// cannot add the zeros after a buffer that is too short.
fn gpu_ubo_data(descriptor: &ResolvedBuffer, range: &compiler::UboRange) -> Option<UboData> {
    let address = descriptor.gpu_addr.checked_add(u64::from(range.start_bytes))?;
    let inside = u64::from(range.start_bytes) + u64::from(range.size_bytes) <= descriptor.readable_size();
    (inside && address % 16 == 0 && u64::from(range.size_bytes) % UBO_LOAD_BYTES == 0)
        .then_some(UboData::Memory { address, vec4s: range.size_bytes / 16 })
}

fn buffer_ubo_upload(
    state: &mut DeviceState,
    descriptor: &ResolvedBuffer,
    range: &compiler::UboRange,
) -> Result<UboUpload, vk::Result> {
    if range.offset_bytes % 16 != 0 {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    // IR3 rounds the captured range to its constant-upload granularity. Clip
    // the read to the application's descriptor and zero-fill the padding.
    let available = descriptor.size.saturating_sub(u64::from(range.start_bytes));
    if available == 0 {
        return Ok(UboUpload { dst_offset_vec4: range.offset_bytes / 16, data: UboData::Words(padded_ubo_words(&[], range.size_bytes)) });
    }
    if settings::get().gpu_uniforms {
        if let Some(data) = gpu_ubo_data(descriptor, range) {
            return Ok(UboUpload { dst_offset_vec4: range.offset_bytes / 16, data });
        }
    }
    let words = read_ubo_words(state, descriptor, range, available)?;
    Ok(UboUpload { dst_offset_vec4: range.offset_bytes / 16, data: UboData::Words(words) })
}

/// Read the first `available` bytes of a range on the CPU, with zeros after
/// them. This waits for the GPU.
fn read_ubo_words(
    state: &mut DeviceState,
    descriptor: &ResolvedBuffer,
    range: &compiler::UboRange,
    available: u64,
) -> Result<Vec<u32>, vk::Result> {
    trace::count("cpu_uniform_reads", 1);
    finish_buffer_copies(state)?;
    let copy_len = u64::from(range.size_bytes).min(available);
    let memory = state.memories.get(&descriptor.memory_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let reuse_mapping = settings::get().reuse_ubo_mappings;
    let mapping = if reuse_mapping { memory.mapped.as_ref() } else { None };
    let bytes = read_gem_range_mapped(
        &memory.gem,
        descriptor.memory_offset.saturating_add(range.start_bytes as u64),
        copy_len,
        mapping,
    ).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    Ok(padded_ubo_words(&bytes, range.size_bytes))
}

struct PushUbo {
    slot: u32,
    bytes: [u8; PUSH_UBO_BYTES],
    backing: Option<(Gem, u64)>,
}

impl PushUbo {
    fn upload(&self, range: &compiler::UboRange) -> UboUpload {
        let start = (range.start_bytes as usize).min(self.bytes.len());
        let end = start.saturating_add(range.size_bytes as usize).min(self.bytes.len());
        UboUpload {
            dst_offset_vec4: range.offset_bytes / 16,
            data: UboData::Words(padded_ubo_words(&self.bytes[start..end], range.size_bytes)),
        }
    }

    fn address(&self) -> u64 {
        self.backing.as_ref().map_or(0, |(_, addr)| *addr)
    }
}

/// Attributes that start at or after the end of their vertex buffer read zero.
/// They fetch the first border colour, which is 128 bytes of zeros, with a
/// stride of 0. A fetch with a size of 0 is not known to be safe.
fn redirect_outside_attributes(
    attributes: &[VertexAttribute],
    buffers: &mut Vec<BoundVertexBuffer>,
    zeros: u64,
) -> Option<Vec<VertexAttribute>> {
    const ZERO_BINDING: u32 = u32::MAX;
    let outside = |attribute: &VertexAttribute| buffers.iter()
        .any(|b| b.binding == attribute.binding && u64::from(attribute.offset) >= b.size);
    if zeros == 0 || !attributes.iter().any(outside) {
        return None;
    }
    let redirected = attributes.iter().map(|attribute| {
        if outside(attribute) {
            VertexAttribute { binding: ZERO_BINDING, offset: 0, ..*attribute }
        } else {
            *attribute
        }
    }).collect();
    buffers.push(BoundVertexBuffer { binding: ZERO_BINDING, addr: zeros, size: 128, stride: 0, instanced: false });
    Some(redirected)
}

fn push_ubo_bytes(
    constants: Option<&PushConstants>,
    stage: Stage,
    buffer_sizes: &[u32],
    view_index: u32,
) -> [u8; PUSH_UBO_BYTES] {
    let mut bytes = [0; PUSH_UBO_BYTES];
    let (push, sizes) = bytes.split_at_mut(PUSH_CONSTANT_BYTES);
    if let Some(constants) = constants {
        push.copy_from_slice(&constants.bytes[stage as usize]);
    }
    for (word, size) in sizes.chunks_exact_mut(4).zip(buffer_sizes) {
        word.copy_from_slice(&size.to_le_bytes());
    }
    bytes[VIEW_INDEX_OFFSET..].copy_from_slice(&view_index.to_le_bytes());
    bytes
}

/// The sizes of the storage buffers that a graphics stage reads.
fn graphics_ssbo_sizes(
    state: &DeviceState,
    bindings: &[DescriptorBinding],
    bound_sets: &[(u32, BoundDescriptorSet)],
) -> [u32; STAGE_SSBOS as usize] {
    let mut sizes = [0; STAGE_SSBOS as usize];
    for binding in bindings {
        let map = &binding.map;
        let index = map.flat_slot.wrapping_sub(GRAPHICS_SSBO_BASE) as usize;
        if map.kind == BindingKind::Ubo as u32 && index < sizes.len() {
            if let Ok(buffer) = resolve_buffer_descriptor(state, bound_sets, binding) {
                sizes[index] = u32::try_from(buffer.size).unwrap_or(u32::MAX);
            }
        }
    }
    sizes
}

fn prepare_push_ubo(
    state: &mut DeviceState,
    shader: &compiler::CompiledShader,
    bindings: &[DescriptorBinding],
    bound_sets: &[(u32, BoundDescriptorSet)],
    constants: Option<&PushConstants>,
    stage: Stage,
    view_index: u32,
) -> Result<Option<PushUbo>, vk::Result> {
    let Some(slot) = bindings.iter().find(|binding| is_push_binding(&binding.map))
        .map(|binding| binding.map.flat_slot)
    else {
        return Ok(None);
    };
    if shader.consts_ubo_idx == slot as i32 {
        return Ok(None);
    }
    let pointer_needed = slot < shader.num_ubos;
    if !pointer_needed && !shader.ubo_ranges.iter().any(|range| range.block == slot) {
        return Ok(None);
    }
    let reads_sizes = pointer_needed || shader.ubo_ranges.iter().any(|range| {
        range.block == slot && range.start_bytes + range.size_bytes > PUSH_CONSTANT_BYTES as u32
    });
    let sizes = if stage != Stage::Compute && reads_sizes {
        graphics_ssbo_sizes(state, bindings, bound_sets)
    } else {
        Default::default()
    };
    let bytes = push_ubo_bytes(constants, stage, &sizes, view_index);
    let backing = if pointer_needed {
        let (gem, addr) = alloc_bo(&state.msm, &state.iova, PUSH_UBO_BYTES as u64, MSM_BO_WC)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        write_gem(&gem, &padded_ubo_words(&bytes, PUSH_UBO_BYTES as u32))
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        Some((gem, addr))
    } else {
        None
    };
    Ok(Some(PushUbo { slot, bytes, backing }))
}

fn resolve_stage_ubos(
    state: &mut DeviceState,
    bindings: &[DescriptorBinding],
    bound_sets: &[(u32, BoundDescriptorSet)],
    shader: &compiler::CompiledShader,
    code_iova: u64,
    push: Option<&PushUbo>,
) -> Result<(Vec<UboUpload>, Vec<u64>, Vec<u64>, Vec<Gem>), vk::Result> {
    let needed = |slot: u32| {
        shader.ubo_ranges.iter().any(|r| r.block == slot)
            || (shader.num_ubos > 0 && slot < shader.num_ubos)
    };
    let mut resolved = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let map = &binding.map;
        if is_push_binding(map) || map.kind != BindingKind::Ubo as u32 || !needed(map.flat_slot) {
            continue;
        }
        match resolve_buffer_descriptor(state, bound_sets, binding) {
            Ok(descriptor) => resolved.push((map.flat_slot, descriptor)),
            // Reserved graphics storage pointers must be backed before the
            // shader executes a global read. Fail closed on missing sets or
            // invalid dynamic offsets in the reserved range.
            Err(result) if map.flat_slot >= GRAPHICS_SSBO_BASE => return Err(result),
            Err(_) => {},
        }
    }
    let short_copies = copy_short_ubos(state, shader, &mut resolved)?;
    let mut uploads = Vec::with_capacity(shader.ubo_ranges.len());
    for range in &shader.ubo_ranges {
        if range.size_bytes == 0 {
            continue;
        }
        if range.block as i32 == shader.consts_ubo_idx {
            uploads.push(constant_data_upload(shader, range)?);
            continue;
        }
        if let Some(push) = push.filter(|push| push.slot == range.block) {
            uploads.push(push.upload(range));
            continue;
        }
        let Some(descriptor) = resolved
            .iter()
            .find(|(slot, _)| *slot == range.block)
            .map(|(_, descriptor)| *descriptor)
        else {
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        uploads.push(buffer_ubo_upload(state, &descriptor, range)?);
    }
    let (ubo_ptrs, memory_ids) = ubo_pointer_table(
        shader.num_ubos,
        u32::try_from(shader.consts_ubo_idx).ok().map(|slot| {
            (slot, code_iova.saturating_add(shader.info_constant_data_offset as u64))
        }),
        push.map(|push| (push.slot, push.address())),
        &resolved,
    );
    Ok((uploads, ubo_ptrs, memory_ids, short_copies))
}

/// A robust shader does not check the size of a uniform buffer: it can read up
/// to its extent of each block. If the descriptor is smaller, point the shader
/// to a copy that has zeros after the end of the descriptor.
fn copy_short_ubos(
    state: &mut DeviceState,
    shader: &compiler::CompiledShader,
    resolved: &mut [(u32, ResolvedBuffer)],
) -> Result<Vec<Gem>, vk::Result> {
    let mut copies = Vec::new();
    for (slot, buffer) in resolved {
        let extent = shader.ubo_extents.get(*slot as usize).copied().unwrap_or(0);
        if *slot >= shader.num_ubos || buffer.readable_size() >= u64::from(extent) {
            continue;
        }
        // The buffer is too short, so this is a copy with zeros after it.
        let words = read_ubo_words(state, buffer, &compiler::UboRange {
            block: *slot, offset_bytes: 0, start_bytes: 0, size_bytes: extent,
        }, buffer.size)?;
        let (gem, addr) = alloc_bo(&state.msm, &state.iova, u64::from(extent), MSM_BO_WC)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        write_gem(&gem, &words).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        buffer.gpu_addr = addr;
        copies.push(gem);
    }
    Ok(copies)
}

/// Every resolved application UBO needs GEM residency. Pointer-based loads
/// can bypass prefetch ranges entirely, so derive residency from the same
/// resolved descriptors used to build the hardware pointer table.
fn ubo_pointer_table(
    count: u32,
    constants: Option<(u32, u64)>,
    push: Option<(u32, u64)>,
    resolved: &[(u32, ResolvedBuffer)],
) -> (Vec<u64>, Vec<u64>) {
    let memory_ids = resolved.iter().map(|(_, descriptor)| descriptor.memory_id).collect();
    let pointers = (0..count).map(|index| {
        if let Some((_, address)) = constants.filter(|(slot, _)| *slot == index) {
            address
        } else if let Some((_, address)) = push.filter(|(slot, _)| *slot == index) {
            address
        } else {
            resolved.iter().find(|(slot, _)| *slot == index)
                .map_or(0, |(_, descriptor)| descriptor.gpu_addr)
        }
    }).collect();
    (pointers, memory_ids)
}

struct StageTextureState {
    textures: Vec<[u32; 12]>,
    samplers: Vec<[u32; 4]>,
    memory_ids: Vec<u64>,
}

fn resolve_image_binding(
    state: &DeviceState,
    bound_sets: &[(u32, BoundDescriptorSet)],
    map: &RawBindingMap,
    array_element: u32,
) -> Result<ImageBinding, vk::Result> {
    let bound_set = bound_sets.iter()
        .find(|(set, _)| *set == map.set)
        .map(|(_, bound)| bound)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let set = bound_set.inline.as_deref()
        .or_else(|| state.descriptor_sets.get(&bound_set.set))
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    set.image(map.binding, array_element).ok_or(vk::Result::ERROR_UNKNOWN)
}

fn resolve_stage_textures(
    state: &DeviceState,
    bindings: &[DescriptorBinding],
    bound_sets: &[(u32, BoundDescriptorSet)],
    shader: &compiler::CompiledShader,
) -> Result<StageTextureState, vk::Result> {
    let mut result = StageTextureState {
        textures: vec![[0u32; 12]; shader.num_textures as usize],
        samplers: vec![[0u32; 4]; shader.num_samplers as usize],
        memory_ids: Vec::with_capacity(shader.num_textures as usize),
    };
    if result.textures.is_empty() && result.samplers.is_empty() {
        return Ok(result);
    }
    // A set that no shader uses can be unbound, and an unused descriptor can
    // refer to an object that no longer exists.
    let used = |mask: u32, slot: usize| slot >= 32 || mask >> slot & 1 != 0;
    for binding in bindings {
        let map = &binding.map;
        let encoded_image = || match encoded_descriptor(state, bound_sets, binding)?.1 {
            Encoded::Image { texture, sampler } => Ok((texture, sampler)),
            _ => Err(vk::Result::ERROR_UNKNOWN),
        };
        // The kinds that can also be a texel buffer, with the usage of its buffer.
        let texel_usage = if map.kind == BindingKind::SampledImage as u32 {
            Some(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER)
        } else if map.kind == BindingKind::StorageImage as u32 {
            Some(vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER)
        } else {
            None
        };
        if texel_usage.is_some()
            || map.kind == BindingKind::CombinedImageSampler as u32
        {
            let slot = map.flat_slot as usize;
            if slot >= result.textures.len() || !used(shader.texture_slots_used, slot) {
                continue;
            }
            if let Some(usage) = texel_usage {
                if let Some(view) = resolve_texel_view(state, bound_sets, binding, usage)? {
                    result.textures[slot] = view.words?;
                    result.memory_ids.push(view.buffer.memory_id);
                    continue;
                }
            }
            let (texture, sampler) = encoded_image()?;
            let texture = (*texture)?;
            result.textures[slot] = texture.words;
            result.memory_ids.push(texture.memory_id);
            if map.kind == BindingKind::CombinedImageSampler as u32 {
                let sslot = map.sampler_slot as usize;
                if sslot < result.samplers.len() && used(shader.sampler_slots_used, sslot) {
                    result.samplers[sslot] = (*sampler)?;
                }
            }
        } else if map.kind == BindingKind::Sampler as u32 {
            let slot = map.flat_slot as usize;
            if slot >= result.samplers.len() || !used(shader.sampler_slots_used, slot) {
                continue;
            }
            result.samplers[slot] = (*encoded_image()?.1)?;
        }
    }
    Ok(result)
}

fn execute_indirect_draws(
    state: &mut DeviceState,
    op: &CommandOp,
    buffer_id: u64,
    offset: u64,
    draw_count: u32,
    stride: u32,
    index: Option<&BoundIndexBuffer>,
    count: Option<(u64, u64)>,
) -> Result<(), vk::Result> {
    let mut draw_count = draw_count;
    if let Some((count_buffer, count_offset)) = count {
        if count_offset % 4 != 0 {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        flush_hazards_for_cpu(state, false)?;
        let raw = read_buffer_bytes(state, count_buffer, count_offset, 4)?;
        let value = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        draw_count = draw_count.min(value);
    }
    if draw_count == 0 {
        return Ok(());
    }
    let indexed = index.is_some();
    let arg_bytes = if indexed { 20u64 } else { 16u64 };
    if offset % 4 != 0
        || (draw_count > 1 && (stride % 4 != 0 || u64::from(stride) < arg_bytes))
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let span = if draw_count == 1 {
        arg_bytes
    } else {
        u64::from(stride)
            .checked_mul(u64::from(draw_count - 1))
            .and_then(|v| v.checked_add(arg_bytes))
            .ok_or(vk::Result::ERROR_UNKNOWN)?
    };
    flush_hazards_for_cpu(state, false)?;
    let bytes = read_buffer_bytes(state, buffer_id, offset, span)?;
    for i in 0..draw_count as usize {
        let start = if i == 0 { 0 } else { i * stride as usize };
        let Some(args) = parse_indirect_draw(bytes.get(start..).unwrap_or(&[]), indexed) else {
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        match args {
            IndirectDrawArgs::NonIndexed { vertex_count: 0, .. }
            | IndirectDrawArgs::NonIndexed { instance_count: 0, .. }
            | IndirectDrawArgs::Indexed { index_count: 0, .. }
            | IndirectDrawArgs::Indexed { instance_count: 0, .. } => continue,
            _ => {}
        }
        let mut single = op.clone();
        if let CommandOp::Draw {
            draw_kind,
            instance_count,
            first_instance,
            ..
        } = &mut single
        {
            match args {
                IndirectDrawArgs::NonIndexed {
                    vertex_count,
                    instance_count: instances,
                    first_vertex,
                    first_instance: first,
                } => {
                    *draw_kind = DrawKind::NonIndexed { vertex_count, first_vertex };
                    *instance_count = instances;
                    *first_instance = first;
                }
                IndirectDrawArgs::Indexed {
                    index_count,
                    instance_count: instances,
                    first_index,
                    vertex_offset,
                    first_instance: first,
                } => {
                    let Some(index) = index else {
                        return Err(vk::Result::ERROR_UNKNOWN);
                    };
                    *draw_kind = DrawKind::Indexed {
                        index_count,
                        first_index,
                        vertex_offset,
                        index_buffer: index.buffer,
                        index_offset: index.offset,
                        index_type: index.index_type,
                    };
                    *instance_count = instances;
                    *first_instance = first;
                }
            }
        }
        execute_draw(state, &single)?;
    }
    Ok(())
}

fn attachment_subresource(
    image: &Image,
    base_gpu_addr: u64,
    view: Option<&ImageView>,
) -> Result<(u64, u32, u32, u32, u32), vk::Result> {
    let is_3d_2d_array = image.image_type == vk::ImageType::TYPE_3D
        && image.flags.contains(vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE);
    // A 1D image is stored as a 2D image with a height of 1.
    let is_1d = image.image_type == vk::ImageType::TYPE_1D;
    if image.image_type != vk::ImageType::TYPE_2D && !is_1d && !is_3d_2d_array {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let (mip, layer) = match view {
        Some(v) => {
            let known_view = match v.view_type {
                vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_1D_ARRAY => is_1d,
                vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
                | vk::ImageViewType::CUBE | vk::ImageViewType::CUBE_ARRAY => !is_1d,
                _ => false,
            };
            if !known_view
                || v.level_count != 1
                || v.layer_count == 0
            {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
            (v.base_mip_level, v.base_array_layer)
        }
        None if is_3d_2d_array => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        None => (0, 0),
    };
    if !is_3d_2d_array && mip == 0 && layer == 0 && image.mip_levels == 1 {
        let pitch = u32::try_from(image.row_pitch).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let slice_pitch = u32::try_from(image.size / u64::from(image.array_layers.max(1)))
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        return Ok((
            base_gpu_addr,
            image.extent.width,
            image.extent.height,
            pitch,
            slice_pitch,
        ));
    }
    let geometry = image_geometry_of(image)?;
    let (width, height, pitch) = geometry.mip_extent(mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let offset = if is_3d_2d_array {
        geometry.subresource_slice_offset(mip, 0, layer)
    } else {
        geometry.subresource_offset(mip, layer)
    }
    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let slice_pitch = geometry.mip_slice_pitch(mip).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let addr = base_gpu_addr.checked_add(offset).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let pitch = u32::try_from(pitch).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let slice_pitch = u32::try_from(slice_pitch).map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    Ok((addr, width, height, pitch, slice_pitch))
}

/// The part of an attachment view that one view of a multiview draw uses.
fn view_layer(view: &ImageView, index: u32) -> Result<ImageView, vk::Result> {
    if index >= view.layer_count {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    Ok(ImageView { base_array_layer: view.base_array_layer + index, layer_count: view.layer_count - index, ..*view })
}

/// Run a draw, once for each view of a multiview subpass.
fn execute_draw(state: &mut DeviceState, op: &CommandOp) -> Result<(), vk::Result> {
    let CommandOp::Draw { view_mask, .. } = op else { return Ok(()) };
    if matches!(op, CommandOp::Draw { draw_kind: DrawKind::Indirect { .. }, .. }) {
        // Its draws come back here one by one.
        return execute_draw_view(state, op, 0);
    }
    views_of(*view_mask).try_for_each(|view| execute_draw_view(state, op, view))
}

/// Room for the memory that most draws read: vertices, indices, uniforms, textures.
const READ_BUFFERS: usize = 32;
/// Room for the other buffers of a draw: shaders, targets and scratch memory.
const OTHER_BUFFERS: usize = 16;

fn execute_draw_view(state: &mut DeviceState, op: &CommandOp, view_index: u32) -> Result<(), vk::Result> {
    if settings::get().debug {
        eprintln!("a5vk: execute_draw");
    }
    if let CommandOp::Draw {
        draw_kind: DrawKind::Indirect { buffer, offset, draw_count, stride, index, count },
        ..
    } = op
    {
        return execute_indirect_draws(
            state,
            op,
            *buffer,
            *offset,
            *draw_count,
            *stride,
            index.as_ref(),
            *count,
        );
    }
    let CommandOp::Draw {
        pipeline,
        sets,
        push_constants,
        vertex_buffers,
        image,
        color_views,
        depth_image,
        depth_view,
        viewport,
        scissor,
        blend_constants,
        stencil_state,
        depth_bias,
        draw_kind,
        instance_count,
        first_instance,
        ..
    } = op
    else {
        return Ok(());
    };
    let pipeline = state
        .graphics_pipelines
        .get(pipeline)
        .cloned()
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    if pipeline.discard {
        return Ok(());
    }
    let mut color_targets = [None; MAX_COLOR_TARGETS];
    // Address and memory of each used target.
    // These lists have room from the start. To grow them for each draw took a
    // fifth of the submission thread's time in OpenBuild.
    let mut color_writes = Vec::with_capacity(MAX_COLOR_TARGETS);
    let (image_width, image_height, image_samples) = if *image != 0 {
        let first = [None];
        // Without views, the target is the first subresource of the image.
        let views: &[Option<u64>] = if color_views.is_empty() { &first } else { color_views };
        let mut size: Option<(u32, u32, u32)> = None;
        for (location, view_id) in views.iter().enumerate() {
            if view_id.is_none() && !color_views.is_empty() {
                continue; // VK_ATTACHMENT_UNUSED
            }
            let slot = color_targets.get_mut(location).ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let view = view_id.map(|id| state.image_views.get(&id).ok_or(vk::Result::ERROR_UNKNOWN))
                .transpose()?.map(|view| view_layer(view, view_index)).transpose()?;
            let view = view.as_ref();
            let image_obj = state.images.get(&view.map_or(*image, |view| view.image))
                .ok_or(vk::Result::ERROR_UNKNOWN)?;
            let bound = image_obj.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
            // A view of a mutable image can have a different format.
            let format = color_format_from_vk(view.map_or(image_obj.format, |view| view.format))
                .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
            let (addr, width, height, pitch, _) = attachment_subresource(image_obj, bound.gpu_addr, view)?;
            size = Some(match size {
                None => (width, height, image_obj.samples),
                Some((_, _, samples)) if samples != image_obj.samples => return Err(vk::Result::ERROR_UNKNOWN),
                Some((w, h, samples)) => (w.min(width), h.min(height), samples),
            });
            let output = pipeline.color_outputs.get(location).copied().unwrap_or_default();
            *slot = Some(ColorTarget { addr, pitch, format, output });
            color_writes.push((addr, bound.memory));
        }
        size.ok_or(vk::Result::ERROR_UNKNOWN)?
    } else if let Some(depth_id) = depth_image {
        // Depth-only render pass (zero color attachments).
        let depth_obj = state.images.get(depth_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        if depth_obj.image_type != vk::ImageType::TYPE_2D {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let view = depth_view.and_then(|id| state.image_views.get(&id))
                .map(|view| view_layer(view, view_index)).transpose()?;
        let (_, width, height, _, _) = attachment_subresource(depth_obj, 0, view.as_ref())?;
        (width, height, depth_obj.samples)
    } else {
        // Zero-attachment draws (no color and no depth target) currently
        // hang the A508 RB; reject cleanly instead of submitting an empty target.
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    };
    if pipeline.samples != image_samples {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    // Depth target for this draw (sysmem path), if the
    // render pass has a depth attachment.
    let (depth_target, depth_mem_id) = match depth_image {
        Some(depth_id) => {
            let depth_obj = state.images.get(depth_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let depth_bound = depth_obj.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
            let depth_format = match depth_obj.format {
                vk::Format::D16_UNORM => DepthFormat::D16Unorm,
                vk::Format::D24_UNORM_S8_UINT => DepthFormat::D24UnormS8,
                vk::Format::D32_SFLOAT => DepthFormat::D32Sfloat,
                _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
            };
            let view = depth_view.and_then(|id| state.image_views.get(&id))
                .map(|view| view_layer(view, view_index)).transpose()?;
            let (addr, dw, dh, pitch, array_pitch) =
                attachment_subresource(depth_obj, depth_bound.gpu_addr, view.as_ref())?;
            if depth_obj.samples != image_samples
                || dw < image_width
                || dh < image_height
            {
                return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            (
                Some(DepthTarget {
                    addr,
                    pitch,
                    array_pitch,
                    format: depth_format,
                }),
                Some(depth_bound.memory),
            )
        }
        None => (None, None),
    };
    let msm = state.msm.clone();

    let mut bound_vertex_buffers = Vec::with_capacity(vertex_buffers.len());
    let mut read_mem_ids = Vec::with_capacity(READ_BUFFERS);
    for &(binding, buffer_id, offset) in vertex_buffers {
        let Some(def) = pipeline.vertex_bindings.iter().find(|b| b.binding == binding) else {
            continue;
        };
        let Some(buffer) = state.buffers.get(&buffer_id) else {
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        let Some(bound) = buffer.memory else {
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        if offset > buffer.size {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        bound_vertex_buffers.push(BoundVertexBuffer {
            binding,
            addr: bound.gpu_addr.saturating_add(offset),
            size: buffer.size.saturating_sub(offset),
            stride: def.stride,
            instanced: def.instanced,
        });
        read_mem_ids.push(bound.memory);
    }

    let indexed = match draw_kind {
        DrawKind::NonIndexed { .. } => None,
        DrawKind::Indirect { .. } => return Ok(()),
        DrawKind::Indexed {
            first_index,
            vertex_offset,
            index_buffer,
            index_offset,
            index_type,
            ..
        } => {
            let buffer = state.buffers.get(index_buffer).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
            let (index_size, kind) = match *index_type {
                vk::IndexType::UINT16 => (2u64, IndexType::U16),
                vk::IndexType::UINT32 => (4u64, IndexType::U32),
                _ => return Err(vk::Result::ERROR_UNKNOWN),
            };
            if *index_offset > buffer.size {
                return Err(vk::Result::ERROR_UNKNOWN);
            }
            let start = index_offset
                .checked_add(u64::from(*first_index).saturating_mul(index_size))
                .ok_or(vk::Result::ERROR_UNKNOWN)?;
            if start > buffer.size {
                return Err(vk::Result::ERROR_UNKNOWN);
            }
            let max_indices = ((buffer.size - index_offset) / index_size).min(u32::MAX as u64) as u32;
            read_mem_ids.push(bound.memory);
            let index_count = match draw_kind {
                DrawKind::Indexed { index_count, .. } => *index_count,
                _ => 0,
            };
            Some(IndexedDraw {
                addr: bound.gpu_addr.saturating_add(start),
                index_type: kind,
                index_count,
                max_indices,
                base_vertex: *vertex_offset,
                restart: pipeline.primitive_restart,
            })
        }
    };
    let draw = match draw_kind {
        DrawKind::NonIndexed { vertex_count, first_vertex } => DrawParameters {
            vertex_count: *vertex_count,
            instance_count: *instance_count,
            first_vertex: *first_vertex,
            first_instance: *first_instance,
            indexed,
        },
        DrawKind::Indexed { index_count, .. } => DrawParameters {
            vertex_count: *index_count,
            instance_count: *instance_count,
            first_vertex: 0,
            first_instance: *first_instance,
            indexed,
        },
        DrawKind::Indirect { .. } => return Ok(()),
    };

    let vs_code = pipeline.vs.gpu_code(state)?;
    let fs_code = pipeline.fs.gpu_code(state)?;
    let (vs_gem, vs_iova) = (&vs_code.gem, vs_code.iova);
    let (fs_gem, fs_iova) = (&fs_code.gem, fs_code.iova);
    let vs = &pipeline.vs.compiled;
    let fs = &pipeline.fs.compiled;

    if state.hazards.cache_dirty() {
        flush_hazards_for_cpu(state, false)?;
    }
    let vs_push = prepare_push_ubo(state, vs, &pipeline.vs_bindings, sets, push_constants.as_deref(), Stage::Vertex, view_index)?;
    let fs_push = prepare_push_ubo(state, fs, &pipeline.fs_bindings, sets, push_constants.as_deref(), Stage::Fragment, view_index)?;
    let uniforms_span = trace::span("draw:uniforms");
    let (vs_ubos, vs_ubo_ptrs, vs_mem_ids, mut short_copies) =
        resolve_stage_ubos(state, &pipeline.vs_bindings, sets, vs, vs_iova, vs_push.as_ref())?;
    let (fs_ubos, fs_ubo_ptrs, fs_mem_ids, fs_short_copies) =
        resolve_stage_ubos(state, &pipeline.fs_bindings, sets, fs, fs_iova, fs_push.as_ref())?;
    short_copies.extend(fs_short_copies);
    drop(uniforms_span);
    read_mem_ids.extend(vs_mem_ids);
    read_mem_ids.extend(fs_mem_ids);
    let textures_span = trace::span("draw:textures");
    let vs_textures =
        resolve_stage_textures(state, &pipeline.vs_bindings, sets, vs)?;
    let fs_textures =
        resolve_stage_textures(state, &pipeline.fs_bindings, sets, fs)?;
    drop(textures_span);
    read_mem_ids.extend(vs_textures.memory_ids.iter().copied());
    read_mem_ids.extend(fs_textures.memory_ids.iter().copied());

    let border_addr = state.border_color.as_ref().map_or(0, |(_, addr)| *addr);
    let zero_attributes = redirect_outside_attributes(
        &pipeline.vertex_attributes, &mut bound_vertex_buffers, border_addr,
    );
    let job = GraphicsJob {
        vs,
        fs,
        vs_code: vs_iova,
        fs_code: fs_iova,
        vs_ubos: &vs_ubos,
        fs_ubos: &fs_ubos,
        vs_ubo_ptrs: &vs_ubo_ptrs,
        fs_ubo_ptrs: &fs_ubo_ptrs,
        vs_textures: &vs_textures.textures,
        fs_textures: &fs_textures.textures,
        vs_samplers: &vs_textures.samplers,
        fs_samplers: &fs_textures.samplers,
        vertex_buffers: &bound_vertex_buffers,
        attributes: zero_attributes.as_deref().unwrap_or(&pipeline.vertex_attributes),
        topology: pipeline.topology,
        cull_front: pipeline.cull_front,
        cull_back: pipeline.cull_back,
        front_cw: pipeline.front_cw,
        coverage: pipeline.coverage,
        viewport: *viewport,
        scissor: *scissor,
        blend_constants: *blend_constants,
        color_targets: &color_targets,
        render_width: image_width,
        render_height: image_height,
        samples: image_samples,
        depth_target,
        depth_state: pipeline.depth_state,
        stencil_state: *stencil_state,
        depth_bias: *depth_bias,
        draw,
    };
    if settings::get().pending_barriers {
        let target = (color_writes.first().map(|&(address, _)| address), depth_mem_id);
        // `append_draw_to_batch` also finds a full batch, but only after the
        // work for this draw, so it must wait for the GPU.
        let full = state.draw_batch.cmds.len() >= MAX_PENDING_BATCH_DRAWS;
        if full || state.draw_batch.ends_before(target) {
            if state.draw_can_yield {
                state.draw_yielded = true;
                return Ok(());
            }
            flush_draw_batch(state)?;
        }
        state.draw_batch.enter_target(target, u64::from(image_width) * u64::from(image_height));
    }
    let hazards = state
        .hazards
        .before_draw(&color_writes, &read_mem_ids);
    let reuse_draw_bos = settings::get().cache_draw_bos;
    let completion = draw_scratch_bo(
        &msm, &state.iova, &mut state.draw_batch.completion, 4096, reuse_draw_bos,
    )?;
    let (flush_gem, flush_iova) = (&completion.gem, completion.iova);
    let flush_every_submit = settings::get().flush_every_submit;
    let occlusion_active = state.active_occlusion_query.is_some();
    // Words 0..3 hold cache/completion timestamps; bytes 16..47 hold 16-byte
    // aligned ZPASS_DONE start (offset 16) and stop (offset 32) u64 counters.
    let init_words = if occlusion_active {
        12
    } else if flush_every_submit {
        4
    } else {
        1
    };
    let first = state.draw_batch.cmds.is_empty();
    write_batch_gem(flush_gem, &[0u32; 12][..init_words], 0, completion.mapping.as_ref(), first)
        .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    let prelude = transfer::emit_cache_barrier(hazards.action, flush_iova, 1)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let vs_private = allocate_shader_private_memory(state, vs.pvtmem_size)?;
    let fs_private = allocate_shader_private_memory(state, fs.pvtmem_size)?;
    let private_addrs = [vs_private.as_ref().map_or(0, |(_, addr)| *addr),
        fs_private.as_ref().map_or(0, |(_, addr)| *addr)];
    let occlusion_addrs = if occlusion_active {
        Some((flush_iova + 16, flush_iova + 32))
    } else {
        None
    };
    let emit_span = trace::span("draw:emit");
    let stream = emit_graphics_with_query_and_border(
        &job,
        hazards.invalidate_color,
        private_addrs,
        occlusion_addrs,
        border_addr,
    )
    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let mut b = Pm4Builder::new();
    b.append_stream(&prelude);
    b.append_stream(&stream);
    let first_seqno = if settings::get().pending_barriers {
        batch_completion_seqno(state.draw_batch.cmds.len())
    } else {
        COMPLETION_SEQNO
    };
    emit_graphics_completion(&mut b, flush_iova, first_seqno, flush_every_submit, depth_target.is_some())
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    let stream = b.into_dwords();
    drop(emit_span);
    diagnostics::dump_command_stream("graphics", &stream);
    let append_span = trace::span("draw:append");
    let (cmd_offset, cmd_idx) = append_draw_to_batch(state, &msm, &stream, reuse_draw_bos)?;
    drop(append_span);
    // Collect the remaining BO handles under an immutable borrow, then merge
    // them into the batch's deduplicated BO list.
    let mut extra_bos: Vec<(u32, u32)> = Vec::with_capacity(read_mem_ids.len() + OTHER_BUFFERS);
    if !job.vs_samplers.is_empty() || !job.fs_samplers.is_empty() || zero_attributes.is_some() {
        if let Some((gem, _)) = &state.border_color {
            extra_bos.push((gem.handle(), MSM_SUBMIT_BO_READ));
        }
    }
    extra_bos.push((vs_gem.handle(), MSM_SUBMIT_BO_READ));
    extra_bos.push((fs_gem.handle(), MSM_SUBMIT_BO_READ));
    for (gem, _) in [&vs_push, &fs_push].into_iter().flatten().filter_map(|push| push.backing.as_ref()) {
        extra_bos.push((gem.handle(), MSM_SUBMIT_BO_READ));
    }
    for gem in &short_copies {
        extra_bos.push((gem.handle(), MSM_SUBMIT_BO_READ));
    }
    for (gem, _) in [&vs_private, &fs_private].into_iter().flatten() {
        extra_bos.push((gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE));
    }
    for memory_id in read_mem_ids {
        let memory = state.memories.get(&memory_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        extra_bos.push((memory.gem.handle(), MSM_SUBMIT_BO_READ));
    }
    for memory in color_writes.iter().filter_map(|(_, id)| state.memories.get(id)) {
        extra_bos.push((memory.gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE));
    }
    extra_bos.push((flush_gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE));
    if let Some(memory) = depth_mem_id.and_then(|id| state.memories.get(&id)) {
        extra_bos.push((memory.gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE));
    }
    // The push-UBO backings, the copies of short uniform buffers and shader
    // private memory are per-draw GEMs whose
    // handles/IOVAs are now referenced by the batched stream. Move them into
    // the deferred post-draw record so they are closed only after the fence.
    let mut keep_alive: Vec<Gem> = short_copies;
    for (gem, _) in [vs_push, fs_push].into_iter().flatten().filter_map(|push| push.backing) {
        keep_alive.push(gem);
    }
    for (gem, _) in [vs_private, fs_private].into_iter().flatten() {
        keep_alive.push(gem);
    }
    {
        let batch = &mut state.draw_batch;
        for (handle, flags) in extra_bos {
            submit_bo_map(&mut batch.bos, handle, flags);
        }
        if trace::enabled() {
            batch.mark(state.current_pass);
        }
        batch.cmds.push(DrmMsmGemSubmitCmd {
            kind: MSM_SUBMIT_CMD_BUF,
            submit_idx: cmd_idx,
            submit_offset: cmd_offset as u32,
            size: (stream.len() * 4) as u32,
            pad: 0,
            nr_relocs: 0,
            relocs: 0,
        });
        batch.post.push(PostDraw {
            occlusion_active,
            completion,
            keep_alive,
        });
    }
    // Hazard bookkeeping models GPU stream order, so it runs per draw here
    // rather than at the deferred submit. The flush event is already in the
    // stream; this only updates the CPU-side tracker for the next draw.
    if flush_every_submit {
        state.hazards.note_barrier(CacheAction {
            flush_color: true,
            clean_cache: true,
            invalidate_uche: false,
        });
    } else if !color_writes.is_empty() {
        state.hazards.record_color_write(&color_writes);
    }
    if occlusion_active {
        // An occlusion query may span several draws, and every draw writes its
        // ZPASS_DONE counters into the one shared completion BO. Submit and
        // read back immediately so each draw's counters are observed before
        // the next draw overwrites them.
        flush_draw_batch(state)?;
    }
    if settings::get().debug {
        eprintln!("a5vk: draw stream={} batched", stream.len());
    }
    Ok(())
}

fn transfer_result(result: Result<(), TransferError>) -> Result<(), vk::Result> {
    result.map_err(|err| match err {
        TransferError::OutOfHostMemory => vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        TransferError::UnsupportedFormat | TransferError::MismatchedLayout => {
            vk::Result::ERROR_FEATURE_NOT_PRESENT
        }
        _ => vk::Result::ERROR_UNKNOWN,
    })
}

fn resolve_copy_regions(regions: &[ImageCopyRegion], array_layers: u32) -> Vec<ImageCopyRegion> {
    regions
        .iter()
        .map(|r| {
            let mut r = *r;
            if r.layer_count == vk::REMAINING_ARRAY_LAYERS {
                r.layer_count = array_layers.saturating_sub(r.base_array_layer);
            }
            r
        })
        .collect()
}

fn ensure_depth_upload_shaders(
    state: &mut DeviceState,
) -> Result<(Arc<PipelineShader>, Arc<PipelineShader>), vk::Result> {
    if state.depth_upload_vs.is_none() {
        let spv = include_bytes!("shaders/depth_upload.vert.spv");
        let compiled = compiler::compile_spirv_entry(spv, Stage::Vertex, &[], "main")
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        state.depth_upload_vs = Some(PipelineShader::new(compiled));
    }
    if state.depth_upload_fs.is_none() {
        let spv = include_bytes!("shaders/depth_upload.frag.spv");
        let bindings = [
            RawBindingMap {
                set: 0,
                binding: 0,
                kind: BindingKind::Ubo as u32,
                flat_slot: 0,
                sampler_slot: 0,
            },
            RawBindingMap {
                set: 0,
                binding: 1,
                kind: BindingKind::CombinedImageSampler as u32,
                flat_slot: 0,
                sampler_slot: 0,
            },
        ];
        let compiled = compiler::compile_spirv_entry(spv, Stage::Fragment, &bindings, "main")
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        state.depth_upload_fs = Some(PipelineShader::new(compiled));
    }
    Ok((
        state.depth_upload_vs.clone().ok_or(vk::Result::ERROR_UNKNOWN)?,
        state.depth_upload_fs.clone().ok_or(vk::Result::ERROR_UNKNOWN)?,
    ))
}

fn ensure_depth_readback_shader(
    state: &mut DeviceState,
) -> Result<Arc<PipelineShader>, vk::Result> {
    if state.depth_readback_cs.is_none() {
        let spv = include_bytes!("shaders/depth_readback.comp.spv");
        let bindings = [
            RawBindingMap {
                set: 0,
                binding: 0,
                kind: BindingKind::Ubo as u32,
                flat_slot: 0,
                sampler_slot: 0,
            },
            RawBindingMap {
                set: 0,
                binding: 1,
                kind: BindingKind::CombinedImageSampler as u32,
                flat_slot: 0,
                sampler_slot: 0,
            },
            RawBindingMap {
                set: 0,
                binding: 2,
                kind: BindingKind::Ssbo as u32,
                flat_slot: 0,
                sampler_slot: 0,
            },
        ];
        let compiled = compiler::compile_spirv_entry(spv, Stage::Compute, &bindings, "main")
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        state.depth_readback_cs = Some(PipelineShader::new(compiled));
    }
    state.depth_readback_cs.clone().ok_or(vk::Result::ERROR_UNKNOWN)
}

fn build_inline_ubo_uploads(
    shader: &compiler::CompiledShader,
    params_bytes: &[u8],
) -> Result<Vec<UboUpload>, vk::Result> {
    let mut uploads = Vec::new();
    for range in &shader.ubo_ranges {
        if range.size_bytes == 0 {
            continue;
        }
        if range.block as i32 == shader.consts_ubo_idx {
            uploads.push(constant_data_upload(shader, range)?);
        } else if range.block == 0 {
            let start = (range.start_bytes as usize).min(params_bytes.len());
            let end = start.saturating_add(range.size_bytes as usize).min(params_bytes.len());
            uploads.push(UboUpload {
                dst_offset_vec4: range.offset_bytes / 16,
                data: UboData::Words(padded_ubo_words(&params_bytes[start..end], range.size_bytes)),
            });
        } else {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
    }
    Ok(uploads)
}

fn build_inline_ubo_ptrs(
    shader: &compiler::CompiledShader,
    code_iova: u64,
    ubo_iova: u64,
) -> Vec<u64> {
    let mut ptrs = Vec::new();
    for index in 0..shader.num_ubos {
        if shader.consts_ubo_idx == index as i32 {
            ptrs.push(code_iova.saturating_add(shader.info_constant_data_offset as u64));
        } else if index == 0 {
            ptrs.push(ubo_iova);
        } else {
            ptrs.push(0);
        }
    }
    ptrs
}

fn pack_nearest_clamp_sampler() -> [u32; 4] {
    // NEAREST mag/min/mip, CLAMP_TO_EDGE on S/T/R, no compare.
    [(1 << 5) | (1 << 8) | (1 << 11), 0, 0, 0]
}

fn pack_depth_helper_tex_desc(
    tfmt: u32,
    tiled: bool,
    width: u32,
    height: u32,
    row_pitch: u32,
    array_pitch: u64,
    addr: u64,
) -> [u32; 12] {
    let mut words = [0u32; 12];
    words[0] = (tfmt << 22)
        | (0 << 4)
        | (4 << 7)
        | (4 << 10)
        | (5 << 13)
        | if tiled { 3 } else { 0 };
    words[1] = width | (height << 15);
    words[2] = (row_pitch << 7) | (1 << 29); // A5XX_TEX_2D
    words[3] = ((array_pitch >> 12) as u32) & 0x3fff;
    if tiled && width < 16 {
        words[3] |= 1 << 27; // A5XX_TEX_CONST_3_TILE_ALL
    }
    words[4] = addr as u32;
    words[5] = ((addr >> 32) as u32 & 0x1ffff) | (1 << 17);
    words
}

fn execute_depth_buffer_image_copy(
    state: &mut DeviceState,
    buffer_id: u64,
    image_id: u64,
    regions: &[ImageCopyRegion],
    to_image: bool,
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, true)?;
    let (buffer_bound, buffer_size, image_bound, image_format, image_type, image_samples, image_layers, geometry) = {
        let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image = state.images.get(&image_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let buffer_bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image_bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let buffer_mem = state.memories.get(&buffer_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let image_mem = state.memories.get(&image_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        if buffer_bound.offset.checked_add(buffer.size).is_none_or(|e| e > buffer_mem.size)
            || image_bound.offset.checked_add(image.size).is_none_or(|e| e > image_mem.size)
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        (
            buffer_bound,
            buffer.size,
            image_bound,
            image.format,
            image.image_type,
            image.samples,
            image.array_layers,
            image_geometry_of(image)?,
        )
    };
    let (depth_fmt, tfmt, bpp, is_d16) = match image_format {
        vk::Format::D16_UNORM => (DepthFormat::D16Unorm, 0x15u32, 2u64, true),
        vk::Format::D32_SFLOAT => (DepthFormat::D32Sfloat, 0x4au32, 4u64, false),
        _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    };
    if image_type != vk::ImageType::TYPE_2D || image_samples != 1 || (image_bound.gpu_addr & 0x3f) != 0 {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let resolved = resolve_copy_regions(regions, image_layers);
    let msm = state.msm.clone();
    let image_gem_handle = state
        .memories
        .get(&image_bound.memory)
        .ok_or(vk::Result::ERROR_UNKNOWN)?
        .gem
        .handle();
    let samp_desc = pack_nearest_clamp_sampler();

    for region in &resolved {
        if region.aspect_mask != vk::ImageAspectFlags::DEPTH
            || region.layer_count == 0
            || region.image_offset.x < 0
            || region.image_offset.y < 0
            || region.image_offset.z != 0
            || region.image_extent.depth != 1
        {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        if region.image_extent.width == 0 || region.image_extent.height == 0 {
            continue;
        }
        let (mip_w, mip_h, tiled_pitch) = geometry
            .mip_extent(region.mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let tiled_array_pitch = geometry
            .mip_slice_pitch(region.mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let ox = region.image_offset.x as u32;
        let oy = region.image_offset.y as u32;
        if ox.checked_add(region.image_extent.width).is_none_or(|e| e > mip_w)
            || oy.checked_add(region.image_extent.height).is_none_or(|e| e > mip_h)
            || region.base_array_layer.checked_add(region.layer_count).is_none_or(|e| e > image_layers)
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let row_texels = if region.buffer_row_length == 0 {
            region.image_extent.width
        } else {
            region.buffer_row_length
        };
        let img_rows = if region.buffer_image_height == 0 {
            region.image_extent.height
        } else {
            region.buffer_image_height
        };
        if row_texels < region.image_extent.width || img_rows < region.image_extent.height {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let buf_row_stride = u64::from(row_texels).checked_mul(bpp).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let buf_layer_stride = buf_row_stride.checked_mul(u64::from(img_rows)).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let row_bytes = u64::from(region.image_extent.width).checked_mul(bpp).ok_or(vk::Result::ERROR_UNKNOWN)?;

        if to_image {
            // Upload linear staging rows -> tiled depth attachment via depth-only
            // fullscreen draw with gl_FragDepth (verified on A508).
            let (vs_shader, fs_shader) = ensure_depth_upload_shaders(state)?;
            let vs_code = vs_shader.gpu_code(state)?;
            let fs_code = fs_shader.gpu_code(state)?;
            let linear_pitch = row_bytes
                .checked_add(255)
                .ok_or(vk::Result::ERROR_UNKNOWN)?
                & !255;
            let staging_size = linear_pitch
                .checked_mul(u64::from(region.image_extent.height))
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?
                .max(64);
            let (staging_gem, staging_iova) = alloc_bo(&msm, &state.iova, staging_size, MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let params_words = [
                (ox as f32).to_bits(),
                (oy as f32).to_bits(),
                (1.0f32 / region.image_extent.width as f32).to_bits(),
                (1.0f32 / region.image_extent.height as f32).to_bits(),
            ];
            let params_bytes: Vec<u8> = params_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (ubo_gem, ubo_iova) = alloc_bo(&msm, &state.iova, 64, MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            write_gem(&ubo_gem, &params_words).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let fs_ubos = build_inline_ubo_uploads(&fs_shader.compiled, &params_bytes)?;
            let fs_ubo_ptrs = build_inline_ubo_ptrs(&fs_shader.compiled, fs_code.iova, ubo_iova);
            let tex_desc = pack_depth_helper_tex_desc(
                tfmt,
                false,
                region.image_extent.width,
                region.image_extent.height,
                u32::try_from(linear_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?,
                0,
                staging_iova,
            );
            let vs_private = allocate_shader_private_memory(state, vs_shader.compiled.pvtmem_size)?;
            let fs_private = allocate_shader_private_memory(state, fs_shader.compiled.pvtmem_size)?;
            let private_addrs = [
                vs_private.as_ref().map_or(0, |(_, addr)| *addr),
                fs_private.as_ref().map_or(0, |(_, addr)| *addr),
            ];
            let tiled_pitch_u32 = u32::try_from(tiled_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let tiled_ap_u32 = u32::try_from(tiled_array_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;

            for l in 0..region.layer_count {
                {
                    let buffer_mem = state.memories.get(&buffer_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
                    let src_mapped = map_gem_read(&buffer_mem.gem)?;
                    let dst_mapped = match map_gem_write(&staging_gem) {
                        Ok(m) => m,
                        Err(e) => {
                            finish_gem_map(&buffer_mem.gem, src_mapped);
                            return Err(e);
                        }
                    };
                    let src_slice = unsafe {
                        std::slice::from_raw_parts(
                            src_mapped.as_ptr().add(buffer_bound.offset as usize),
                            buffer_size as usize,
                        )
                    };
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(dst_mapped.as_ptr(), staging_size as usize)
                    };
                    let mut copy_res = Ok(());
                    for row in 0..region.image_extent.height {
                        let s_off = buf_layer_stride
                            .checked_mul(u64::from(l))
                            .and_then(|v| v.checked_add(buf_row_stride.checked_mul(u64::from(row))?))
                            .and_then(|v| region.buffer_offset.checked_add(v));
                        let d_off = linear_pitch.checked_mul(u64::from(row));
                        let (Some(s_off), Some(d_off)) = (s_off, d_off) else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        let (Some(s_start), Some(s_end), Some(d_start), Some(d_end)) = (
                            usize::try_from(s_off).ok(),
                            s_off.checked_add(row_bytes).and_then(|v| usize::try_from(v).ok()),
                            usize::try_from(d_off).ok(),
                            d_off.checked_add(row_bytes).and_then(|v| usize::try_from(v).ok()),
                        ) else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        let (Some(s), Some(d)) = (src_slice.get(s_start..s_end), dst_slice.get_mut(d_start..d_end)) else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        d.copy_from_slice(s);
                    }
                    finish_gem_map(&buffer_mem.gem, src_mapped);
                    finish_gem_map(&staging_gem, dst_mapped);
                    copy_res?;
                }

                let layer = region.base_array_layer + l;
                let tiled_off = geometry
                    .subresource_offset(region.mip_level, layer)
                    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
                let tiled_addr = image_bound
                    .gpu_addr
                    .checked_add(tiled_off)
                    .ok_or(vk::Result::ERROR_UNKNOWN)?;
                let job = GraphicsJob {
                    vs: &vs_shader.compiled,
                    fs: &fs_shader.compiled,
                    vs_code: vs_code.iova,
                    fs_code: fs_code.iova,
                    vs_ubos: &[],
                    fs_ubos: &fs_ubos,
                    vs_ubo_ptrs: &[],
                    fs_ubo_ptrs: &fs_ubo_ptrs,
                    vs_textures: &[],
                    fs_textures: &[tex_desc],
                    vs_samplers: &[],
                    fs_samplers: &[samp_desc],
                    vertex_buffers: &[],
                    attributes: &[],
                    topology: 4, // DI_PT_TRILIST
                    cull_front: false,
                    cull_back: false,
                    front_cw: false,
                    coverage: Coverage::default(),
                    viewport: Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: mip_w as f32,
                        height: mip_h as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    },
                    scissor: Scissor {
                        x: ox as i32,
                        y: oy as i32,
                        width: region.image_extent.width,
                        height: region.image_extent.height,
                    },
                    blend_constants: [0.0; 4],
                    color_targets: &[],
                    render_width: mip_w,
                    render_height: mip_h,
                    samples: 1,
                    depth_target: Some(DepthTarget {
                        addr: tiled_addr,
                        pitch: tiled_pitch_u32,
                        array_pitch: tiled_ap_u32,
                        format: depth_fmt,
                    }),
                    depth_state: DepthState {
                        test: true,
                        write: true,
                        func: 7, // ALWAYS
                    },
                    stencil_state: StencilState::default(),
                    depth_bias: DepthBias::default(),
                    draw: DrawParameters {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                        indexed: None,
                    },
                };
                let (completion_gem, completion_iova) = alloc_bo(&msm, &state.iova, 64, MSM_BO_WC)
                    .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                write_gem(&completion_gem, &[0u32; 16])
                    .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                let stream = emit_graphics_with_query(&job, false, private_addrs, None)
                    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
                let mut b = Pm4Builder::new();
                b.append_stream(&stream);
                emit_graphics_completion(&mut b, completion_iova, COMPLETION_SEQNO, true, true)
                    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
                let dwords = b.into_dwords();
                diagnostics::dump_command_stream("depth_upload", &dwords);
                let (cmd_gem, _) = alloc_bo(&msm, &state.iova, (dwords.len() as u64 * 4).max(4), MSM_BO_WC)
                    .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                write_gem(&cmd_gem, &dwords).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                let mut bos = Vec::new();
                let cmd_idx = submit_bo_map(&mut bos, cmd_gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, completion_gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                submit_bo_map(&mut bos, vs_code.gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, fs_code.gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, staging_gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, ubo_gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, image_gem_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                if let Some((gem, _)) = &vs_private {
                    submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                }
                if let Some((gem, _)) = &fs_private {
                    submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                }
                let cmd = DrmMsmGemSubmitCmd {
                    kind: MSM_SUBMIT_CMD_BUF,
                    submit_idx: cmd_idx as u32,
                    submit_offset: 0,
                    size: (dwords.len() * 4) as u32,
                    pad: 0,
                    nr_relocs: 0,
                    relocs: 0,
                };
                submit_and_wait(state, "depth_upload", &msm, &bos, &[cmd])?;
                state.hazards.record_gpu_write();
            }
        } else {
            // Readback tiled depth image -> linear staging SSBO via compute
            // textureLod (verified on A508), then copy into user buffer.
            let cs_shader = ensure_depth_readback_shader(state)?;
            let cs_code = cs_shader.gpu_code(state)?;
            let pixel_count = u64::from(region.image_extent.width)
                .checked_mul(u64::from(region.image_extent.height))
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let staging_size = pixel_count
                .checked_mul(4)
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?
                .max(64);
            let (staging_gem, staging_iova) = alloc_bo(&msm, &state.iova, staging_size, MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let params_words = [
                ox,
                oy,
                region.image_extent.width,
                region.image_extent.height,
                mip_w,
                mip_h,
                u32::from(is_d16),
                0u32,
            ];
            let params_bytes: Vec<u8> = params_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (ubo_gem, ubo_iova) = alloc_bo(&msm, &state.iova, 64, MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            write_gem(&ubo_gem, &params_words).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let cs_ubos = build_inline_ubo_uploads(&cs_shader.compiled, &params_bytes)?;
            let cs_ubo_ptrs = build_inline_ubo_ptrs(&cs_shader.compiled, cs_code.iova, ubo_iova);
            let cs_private = allocate_shader_private_memory(state, cs_shader.compiled.pvtmem_size)?;
            let private_addr = cs_private.as_ref().map_or(0, |(_, addr)| *addr);
            let tiled_pitch_u32 = u32::try_from(tiled_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            let ssbo_size = u32::try_from(staging_size).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let grid = [
                (region.image_extent.width + 7) / 8,
                (region.image_extent.height + 7) / 8,
                1,
            ];

            for l in 0..region.layer_count {
                let layer = region.base_array_layer + l;
                let tiled_off = geometry
                    .subresource_offset(region.mip_level, layer)
                    .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
                let tiled_addr = image_bound
                    .gpu_addr
                    .checked_add(tiled_off)
                    .ok_or(vk::Result::ERROR_UNKNOWN)?;
                let tex_desc = pack_depth_helper_tex_desc(
                    tfmt,
                    true,
                    mip_w,
                    mip_h,
                    tiled_pitch_u32,
                    tiled_array_pitch,
                    tiled_addr,
                );
                let (control_handle, control_iova, seqno) = {
                    let control = state
                        .control
                        .as_mut()
                        .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
                    control.seqno = control.seqno.wrapping_add(1);
                    if control.seqno == 0 {
                        control.seqno = 1;
                    }
                    (control.gem.handle(), control.iova, control.seqno)
                };
                let job = ComputeJob {
                    shader: &cs_shader.compiled,
                    code_addr: cs_code.iova,
                    grid,
                    ssbos: &[SsboBinding {
                        addr: staging_iova,
                        size: ssbo_size,
                    }],
                    ubo_uploads: &cs_ubos,
                    ubo_ptrs: &cs_ubo_ptrs,
                    control_addr: control_iova,
                    seqno,
                    gpu_id: state._info.gpu_id as u32,
                };
                let stream = emit_compute_with_descriptors(
                    &job,
                    [0; 3],
                    private_addr,
                    &[],
                    &[tex_desc],
                    &[samp_desc],
                )
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
                diagnostics::dump_command_stream("depth_readback", &stream.dwords);
                let (cmd_gem, _) = alloc_bo(
                    &msm,
                    &state.iova,
                    (stream.dwords.len() as u64 * 4).max(4),
                    MSM_BO_WC,
                )
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                write_gem(&cmd_gem, &stream.dwords)
                    .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
                let mut bos = Vec::new();
                let cmd_idx = submit_bo_map(&mut bos, cmd_gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, control_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                submit_bo_map(&mut bos, cs_code.gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, ubo_gem.handle(), MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, image_gem_handle, MSM_SUBMIT_BO_READ);
                submit_bo_map(&mut bos, staging_gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                if let Some((gem, _)) = &cs_private {
                    submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
                }
                let cmd = DrmMsmGemSubmitCmd {
                    kind: MSM_SUBMIT_CMD_BUF,
                    submit_idx: cmd_idx as u32,
                    submit_offset: 0,
                    size: (stream.dwords.len() * 4) as u32,
                    pad: 0,
                    nr_relocs: 0,
                    relocs: 0,
                };
                submit_and_wait(state, "depth_readback", &msm, &bos, &[cmd])?;

                {
                    let buffer_mem = state.memories.get(&buffer_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
                    let src_mapped = map_gem_read(&staging_gem)?;
                    let dst_mapped = match map_gem_write(&buffer_mem.gem) {
                        Ok(m) => m,
                        Err(e) => {
                            finish_gem_map(&staging_gem, src_mapped);
                            return Err(e);
                        }
                    };
                    let src_words = unsafe {
                        std::slice::from_raw_parts(src_mapped.as_ptr() as *const u32, pixel_count as usize)
                    };
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst_mapped.as_ptr().add(buffer_bound.offset as usize),
                            buffer_size as usize,
                        )
                    };
                    let mut copy_res = Ok(());
                    for row in 0..region.image_extent.height {
                        let d_off = buf_layer_stride
                            .checked_mul(u64::from(l))
                            .and_then(|v| v.checked_add(buf_row_stride.checked_mul(u64::from(row))?))
                            .and_then(|v| region.buffer_offset.checked_add(v));
                        let Some(d_off) = d_off else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        let (Some(d_start), Some(d_end)) = (
                            usize::try_from(d_off).ok(),
                            d_off.checked_add(row_bytes).and_then(|v| usize::try_from(v).ok()),
                        ) else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        let Some(dst_row) = dst_slice.get_mut(d_start..d_end) else {
                            copy_res = Err(vk::Result::ERROR_UNKNOWN);
                            break;
                        };
                        let row_base = row as usize * region.image_extent.width as usize;
                        if is_d16 {
                            for x in 0..region.image_extent.width as usize {
                                let v = (src_words[row_base + x] & 0xffff) as u16;
                                dst_row[x * 2..x * 2 + 2].copy_from_slice(&v.to_le_bytes());
                            }
                        } else {
                            for x in 0..region.image_extent.width as usize {
                                let v = src_words[row_base + x];
                                dst_row[x * 4..x * 4 + 4].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    finish_gem_map(&staging_gem, src_mapped);
                    finish_gem_map(&buffer_mem.gem, dst_mapped);
                    copy_res?;
                }
            }
        }
    }
    Ok(())
}

fn copy_mapped_ranges(
    source: (&Gem, u64, u64),
    destination: (&Gem, u64, u64),
    read_destination: bool,
    copy: impl FnOnce(&[u8], &mut [u8]) -> Result<(), TransferError>,
) -> Result<(), vk::Result> {
    let (src, src_offset, src_size) = source;
    let (dst, dst_offset, dst_size) = destination;
    if src_offset.checked_add(src_size).is_none_or(|end| end > src.size())
        || dst_offset.checked_add(dst_size).is_none_or(|end| end > dst.size())
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let same_gem = src.handle() == dst.handle();
    if same_gem {
        // One mapping serves both ranges. Split disjoint ranges directly and
        // snapshot overlapping ranges before borrowing the destination.
        let mapped = map_gem(dst, MSM_PREP_READ | MSM_PREP_WRITE)?;
        let whole = unsafe { std::slice::from_raw_parts_mut(mapped.as_ptr(), dst.size().max(1) as usize) };
        let result = copy_ranges_in_buffer(whole, (src_offset, src_size), (dst_offset, dst_size), copy);
        drop(mapped);
        return transfer_result(result);
    }
    let src_map = map_gem_read(src)?;
    let src_slice = unsafe {
        std::slice::from_raw_parts(src_map.as_ptr().add(src_offset as usize), src_size as usize)
    };
    let dst_map = map_gem(dst, MSM_PREP_WRITE | if read_destination { MSM_PREP_READ } else { 0 })?;
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_map.as_ptr().add(dst_offset as usize), dst_size as usize) };
    let result = copy(src_slice, dst_slice);
    drop(dst_map);
    drop(src_map);
    transfer_result(result)
}

/// Copy between two ranges of the same mapped buffer. Snapshot overlapping
/// ranges before borrowing the destination mutably.
fn copy_ranges_in_buffer(
    whole: &mut [u8],
    source: (u64, u64),
    destination: (u64, u64),
    copy: impl FnOnce(&[u8], &mut [u8]) -> Result<(), TransferError>,
) -> Result<(), TransferError> {
    let range = |(offset, size): (u64, u64)| -> Result<std::ops::Range<usize>, TransferError> {
        let end = offset.checked_add(size).ok_or(TransferError::OutOfBounds)?;
        if end > whole.len() as u64 {
            return Err(TransferError::OutOfBounds);
        }
        Ok(offset as usize..end as usize)
    };
    let (src_range, dst_range) = (range(source)?, range(destination)?);
    if src_range.end <= dst_range.start {
        let (before, after) = whole.split_at_mut(dst_range.start);
        return copy(&before[src_range], &mut after[..dst_range.len()]);
    }
    if dst_range.end <= src_range.start {
        let (before, after) = whole.split_at_mut(src_range.start);
        return copy(&after[..src_range.len()], &mut before[dst_range]);
    }
    let mut snapshot = Vec::new();
    snapshot.try_reserve_exact(src_range.len()).map_err(|_| TransferError::OutOfHostMemory)?;
    snapshot.extend_from_slice(&whole[src_range]);
    copy(&snapshot, &mut whole[dst_range])
}

fn shader_depth_copy(format: vk::Format) -> bool {
    transfer::is_depth_format(format)
        && format != vk::Format::D24_UNORM_S8_UINT
        && settings::get().shader_depth_copy
}

fn execute_copy_buffer_to_image(
    state: &mut DeviceState,
    buffer_id: u64,
    image_id: u64,
    regions: &[ImageCopyRegion],
) -> Result<(), vk::Result> {
    if state
        .images
        .get(&image_id)
        .is_some_and(|img| shader_depth_copy(img.format))
    {
        return execute_depth_buffer_image_copy(state, buffer_id, image_id, regions, true);
    }
    flush_hazards_for_cpu(state, true)?;
    let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image = state.images.get(&image_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let buffer_bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image_bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let buffer_mem = state.memories.get(&buffer_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image_mem = state.memories.get(&image_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if buffer_bound.offset + buffer.size > buffer_mem.size
        || image_bound.offset + image.size > image_mem.size
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let geometry = image_geometry_of(image)?;
    let resolved = resolve_copy_regions(regions, image.array_layers);
    copy_mapped_ranges(
        (&buffer_mem.gem, buffer_bound.offset, buffer.size),
        (&image_mem.gem, image_bound.offset, image.size),
        image.format == vk::Format::D24_UNORM_S8_UINT,
        |src, dst| transfer::copy_buffer_to_image(src, dst, &geometry, &resolved),
    )
}

fn execute_copy_image_to_buffer(
    state: &mut DeviceState,
    image_id: u64,
    buffer_id: u64,
    regions: &[ImageCopyRegion],
) -> Result<(), vk::Result> {
    if state
        .images
        .get(&image_id)
        .is_some_and(|img| shader_depth_copy(img.format))
    {
        return execute_depth_buffer_image_copy(state, buffer_id, image_id, regions, false);
    }
    flush_hazards_for_cpu(state, true)?;
    let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image = state.images.get(&image_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let buffer_bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image_bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let buffer_mem = state.memories.get(&buffer_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let image_mem = state.memories.get(&image_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if buffer_bound.offset + buffer.size > buffer_mem.size
        || image_bound.offset + image.size > image_mem.size
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let geometry = image_geometry_of(image)?;
    let resolved = resolve_copy_regions(regions, image.array_layers);
    copy_mapped_ranges(
        (&image_mem.gem, image_bound.offset, image.size),
        (&buffer_mem.gem, buffer_bound.offset, buffer.size),
        false,
        |src, dst| transfer::copy_image_to_buffer(src, dst, &geometry, &resolved),
    )
}

fn depth_blit_uv_params(
    src_x0: i32,
    src_y0: i32,
    src_x1: i32,
    src_y1: i32,
    dst_x0: i32,
    dst_y0: i32,
    dst_x1: i32,
    dst_y1: i32,
    src_mip_w: u32,
    src_mip_h: u32,
) -> Option<([f32; 4], Scissor)> {
    let sw = src_x1 - src_x0;
    let sh = src_y1 - src_y0;
    let dw = dst_x1 - dst_x0;
    let dh = dst_y1 - dst_y0;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src_mip_w == 0 || src_mip_h == 0 {
        return None;
    }
    let sx0 = src_x0 as f32;
    let sy0 = src_y0 as f32;
    let dx0 = dst_x0 as f32;
    let dy0 = dst_y0 as f32;
    let swf = sw as f32;
    let shf = sh as f32;
    let dwf = dw as f32;
    let dhf = dh as f32;
    let scale_x = swf / (dwf * src_mip_w as f32);
    let scale_y = shf / (dhf * src_mip_h as f32);
    let ox_eff = dx0 - sx0 * dwf / swf;
    let oy_eff = dy0 - sy0 * dhf / shf;
    let scissor = Scissor {
        x: dst_x0.min(dst_x1),
        y: dst_y0.min(dst_y1),
        width: dw.unsigned_abs(),
        height: dh.unsigned_abs(),
    };
    Some(([ox_eff, oy_eff, scale_x, scale_y], scissor))
}

fn execute_depth_image_to_image(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    blits: &[ImageBlitRegion],
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, true)?;
    let (
        src_bound,
        src_format,
        src_type,
        src_samples,
        src_layers,
        src_geom,
        dst_bound,
        dst_format,
        dst_type,
        dst_samples,
        dst_layers,
        dst_geom,
    ) = {
        let src = state.images.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let dst = state.images.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let src_bound = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let dst_bound = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
        let src_mem = state.memories.get(&src_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        let dst_mem = state.memories.get(&dst_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
        if src_bound.offset.checked_add(src.size).is_none_or(|e| e > src_mem.size)
            || dst_bound.offset.checked_add(dst.size).is_none_or(|e| e > dst_mem.size)
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        (
            src_bound,
            src.format,
            src.image_type,
            src.samples,
            src.array_layers,
            image_geometry_of(src)?,
            dst_bound,
            dst.format,
            dst.image_type,
            dst.samples,
            dst.array_layers,
            image_geometry_of(dst)?,
        )
    };
    if src_format != dst_format
        || src_type != vk::ImageType::TYPE_2D
        || dst_type != vk::ImageType::TYPE_2D
        || src_samples != 1
        || dst_samples != 1
        || (src_bound.gpu_addr & 0x3f) != 0
        || (dst_bound.gpu_addr & 0x3f) != 0
    {
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }
    let (depth_fmt, tfmt) = match src_format {
        vk::Format::D16_UNORM => (DepthFormat::D16Unorm, 0x15u32),
        vk::Format::D32_SFLOAT => (DepthFormat::D32Sfloat, 0x4au32),
        _ => return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    };
    let (vs_shader, fs_shader) = ensure_depth_upload_shaders(state)?;
    let vs_code = vs_shader.gpu_code(state)?;
    let fs_code = fs_shader.gpu_code(state)?;
    let vs_private = allocate_shader_private_memory(state, vs_shader.compiled.pvtmem_size)?;
    let fs_private = allocate_shader_private_memory(state, fs_shader.compiled.pvtmem_size)?;
    let private_addrs = [
        vs_private.as_ref().map_or(0, |(_, addr)| *addr),
        fs_private.as_ref().map_or(0, |(_, addr)| *addr),
    ];
    let msm = state.msm.clone();
    let src_gem_handle = state
        .memories
        .get(&src_bound.memory)
        .ok_or(vk::Result::ERROR_UNKNOWN)?
        .gem
        .handle();
    let dst_gem_handle = state
        .memories
        .get(&dst_bound.memory)
        .ok_or(vk::Result::ERROR_UNKNOWN)?
        .gem
        .handle();
    let samp_desc = pack_nearest_clamp_sampler();

    for region in blits {
        if region.src_aspect_mask != vk::ImageAspectFlags::DEPTH
            || region.dst_aspect_mask != vk::ImageAspectFlags::DEPTH
        {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let src_count = if region.src_layer_count == vk::REMAINING_ARRAY_LAYERS {
            src_layers.saturating_sub(region.src_base_array_layer)
        } else {
            region.src_layer_count
        };
        let dst_count = if region.dst_layer_count == vk::REMAINING_ARRAY_LAYERS {
            dst_layers.saturating_sub(region.dst_base_array_layer)
        } else {
            region.dst_layer_count
        };
        if src_count == 0
            || src_count != dst_count
            || region.src_base_array_layer.checked_add(src_count).is_none_or(|e| e > src_layers)
            || region.dst_base_array_layer.checked_add(dst_count).is_none_or(|e| e > dst_layers)
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let (src_mip_w, src_mip_h, src_pitch) = src_geom
            .mip_extent(region.src_mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let src_ap = src_geom
            .mip_slice_pitch(region.src_mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let (dst_mip_w, dst_mip_h, dst_pitch) = dst_geom
            .mip_extent(region.dst_mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let dst_ap = dst_geom
            .mip_slice_pitch(region.dst_mip_level)
            .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
        let (sx0, sy0) = (region.src_offsets[0].x, region.src_offsets[0].y);
        let (sx1, sy1) = (region.src_offsets[1].x, region.src_offsets[1].y);
        let (dx0, dy0) = (region.dst_offsets[0].x, region.dst_offsets[0].y);
        let (dx1, dy1) = (region.dst_offsets[1].x, region.dst_offsets[1].y);
        if sx0.min(sx1) < 0
            || sy0.min(sy1) < 0
            || sx0.max(sx1) as u32 > src_mip_w
            || sy0.max(sy1) as u32 > src_mip_h
            || dx0.min(dx1) < 0
            || dy0.min(dy1) < 0
            || dx0.max(dx1) as u32 > dst_mip_w
            || dy0.max(dy1) as u32 > dst_mip_h
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let Some((params_f32, scissor)) =
            depth_blit_uv_params(sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, src_mip_w, src_mip_h)
        else {
            continue;
        };
        let params_words = params_f32.map(f32::to_bits);
        let params_bytes: Vec<u8> = params_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (ubo_gem, ubo_iova) = alloc_bo(&msm, &state.iova, 64, MSM_BO_WC)
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        write_gem(&ubo_gem, &params_words).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        let fs_ubos = build_inline_ubo_uploads(&fs_shader.compiled, &params_bytes)?;
        let fs_ubo_ptrs = build_inline_ubo_ptrs(&fs_shader.compiled, fs_code.iova, ubo_iova);
        let src_pitch_u32 = u32::try_from(src_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let dst_pitch_u32 = u32::try_from(dst_pitch).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let dst_ap_u32 = u32::try_from(dst_ap).map_err(|_| vk::Result::ERROR_FEATURE_NOT_PRESENT)?;

        for l in 0..src_count {
            let src_layer = region.src_base_array_layer + l;
            let dst_layer = region.dst_base_array_layer + l;
            let src_off = src_geom
                .subresource_offset(region.src_mip_level, src_layer)
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let dst_off = dst_geom
                .subresource_offset(region.dst_mip_level, dst_layer)
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let src_addr = src_bound.gpu_addr.checked_add(src_off).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let dst_addr = dst_bound.gpu_addr.checked_add(dst_off).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let tex_desc = pack_depth_helper_tex_desc(
                tfmt,
                true,
                src_mip_w,
                src_mip_h,
                src_pitch_u32,
                src_ap,
                src_addr,
            );
            let job = GraphicsJob {
                vs: &vs_shader.compiled,
                fs: &fs_shader.compiled,
                vs_code: vs_code.iova,
                fs_code: fs_code.iova,
                vs_ubos: &[],
                fs_ubos: &fs_ubos,
                vs_ubo_ptrs: &[],
                fs_ubo_ptrs: &fs_ubo_ptrs,
                vs_textures: &[],
                fs_textures: &[tex_desc],
                vs_samplers: &[],
                fs_samplers: &[samp_desc],
                vertex_buffers: &[],
                attributes: &[],
                topology: 4, // DI_PT_TRILIST
                cull_front: false,
                cull_back: false,
                front_cw: false,
                coverage: Coverage::default(),
                viewport: Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: dst_mip_w as f32,
                    height: dst_mip_h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                scissor,
                blend_constants: [0.0; 4],
                color_targets: &[],
                render_width: dst_mip_w,
                render_height: dst_mip_h,
                samples: 1,
                depth_target: Some(DepthTarget {
                    addr: dst_addr,
                    pitch: dst_pitch_u32,
                    array_pitch: dst_ap_u32,
                    format: depth_fmt,
                }),
                depth_state: DepthState {
                    test: true,
                    write: true,
                    func: 7, // ALWAYS
                },
                stencil_state: StencilState::default(),
                depth_bias: DepthBias::default(),
                draw: DrawParameters {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                    indexed: None,
                },
            };
            let (completion_gem, completion_iova) = alloc_bo(&msm, &state.iova, 64, MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            write_gem(&completion_gem, &[0u32; 16])
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let stream = emit_graphics_with_query(&job, false, private_addrs, None)
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let mut b = Pm4Builder::new();
            b.append_stream(&stream);
            emit_graphics_completion(&mut b, completion_iova, COMPLETION_SEQNO, true, true)
                .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
            let dwords = b.into_dwords();
            diagnostics::dump_command_stream("depth_blit", &dwords);
            let (cmd_gem, _) = alloc_bo(&msm, &state.iova, (dwords.len() as u64 * 4).max(4), MSM_BO_WC)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            write_gem(&cmd_gem, &dwords).map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let mut bos = Vec::new();
            let cmd_idx = submit_bo_map(&mut bos, cmd_gem.handle(), MSM_SUBMIT_BO_READ);
            submit_bo_map(&mut bos, completion_gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
            submit_bo_map(&mut bos, vs_code.gem.handle(), MSM_SUBMIT_BO_READ);
            submit_bo_map(&mut bos, fs_code.gem.handle(), MSM_SUBMIT_BO_READ);
            submit_bo_map(&mut bos, ubo_gem.handle(), MSM_SUBMIT_BO_READ);
            submit_bo_map(&mut bos, src_gem_handle, MSM_SUBMIT_BO_READ);
            submit_bo_map(&mut bos, dst_gem_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
            if let Some((gem, _)) = &vs_private {
                submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
            }
            if let Some((gem, _)) = &fs_private {
                submit_bo_map(&mut bos, gem.handle(), MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
            }
            let cmd = DrmMsmGemSubmitCmd {
                kind: MSM_SUBMIT_CMD_BUF,
                submit_idx: cmd_idx as u32,
                submit_offset: 0,
                size: (dwords.len() * 4) as u32,
                pad: 0,
                nr_relocs: 0,
                relocs: 0,
            };
            submit_and_wait(state, "depth_blit", &msm, &bos, &[cmd])?;
            state.hazards.record_gpu_write();
        }
    }
    Ok(())
}

fn cpu_depth_image_transfer(
    state: &mut DeviceState, src_id: u64, dst_id: u64,
    copy: impl FnOnce(&[u8], &mut [u8], &ImageGeometry, &ImageGeometry) -> Result<(), TransferError>,
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, true)?;
    let src = state.images.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst = state.images.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let sb = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let db = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let sm = state.memories.get(&sb.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dm = state.memories.get(&db.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if sb.offset.checked_add(src.size).is_none_or(|end| end > sm.size)
        || db.offset.checked_add(dst.size).is_none_or(|end| end > dm.size)
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let sg = image_geometry_of(src)?;
    let dg = image_geometry_of(dst)?;
    copy_mapped_ranges(
        (&sm.gem, sb.offset, src.size),
        (&dm.gem, db.offset, dst.size),
        dst.format == vk::Format::D24_UNORM_S8_UINT,
        |source, destination| copy(source, destination, &sg, &dg),
    )
}

fn execute_copy_image(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    regions: &[ImageImageCopy],
) -> Result<(), vk::Result> {
    let src_depth = state.images.get(&src_id).is_some_and(|img| transfer::is_depth_format(img.format));
    let dst_depth = state.images.get(&dst_id).is_some_and(|img| transfer::is_depth_format(img.format));
    if src_depth || dst_depth {
        if !(src_depth && dst_depth) {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        if state.images.get(&src_id).is_some_and(|img| !shader_depth_copy(img.format)) {
            return cpu_depth_image_transfer(state, src_id, dst_id, |src, dst, sg, dg| {
                transfer::copy_image(src, dst, sg, dg, regions)
            });
        }
        let mut blits = Vec::with_capacity(regions.len());
        for r in regions {
            if r.src_offset.z != 0 || r.dst_offset.z != 0 || r.extent.depth != 1 {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
            let sx1 = r.src_offset.x.checked_add(r.extent.width as i32).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let sy1 = r.src_offset.y.checked_add(r.extent.height as i32).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let dx1 = r.dst_offset.x.checked_add(r.extent.width as i32).ok_or(vk::Result::ERROR_UNKNOWN)?;
            let dy1 = r.dst_offset.y.checked_add(r.extent.height as i32).ok_or(vk::Result::ERROR_UNKNOWN)?;
            blits.push(ImageBlitRegion {
                src_aspect_mask: r.src_aspect_mask,
                src_mip_level: r.src_mip_level,
                src_base_array_layer: r.src_base_array_layer,
                src_layer_count: r.src_layer_count,
                src_offsets: [r.src_offset, vk::Offset3D { x: sx1, y: sy1, z: 1 }],
                dst_aspect_mask: r.dst_aspect_mask,
                dst_mip_level: r.dst_mip_level,
                dst_base_array_layer: r.dst_base_array_layer,
                dst_layer_count: r.dst_layer_count,
                dst_offsets: [r.dst_offset, vk::Offset3D { x: dx1, y: dy1, z: 1 }],
            });
        }
        return execute_depth_image_to_image(state, src_id, dst_id, &blits);
    }
    flush_hazards_for_cpu(state, true)?;
    let src = state.images.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst = state.images.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_bound = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_bound = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_mem = state.memories.get(&src_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_mem = state.memories.get(&dst_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if src_bound.offset + src.size > src_mem.size || dst_bound.offset + dst.size > dst_mem.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let src_geometry = image_geometry_of(src)?;
    let dst_geometry = image_geometry_of(dst)?;
    // Same-GEM safe: the source is snapshotted when both images share a GEM
    // (copy within one image, or two images bound to one allocation).
    copy_mapped_ranges(
        (&src_mem.gem, src_bound.offset, src.size),
        (&dst_mem.gem, dst_bound.offset, dst.size),
        false,
        |source, destination| {
            transfer::copy_image(source, destination, &src_geometry, &dst_geometry, regions)
        },
    )
}

fn execute_resolve_image(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    format: Option<vk::Format>,
    regions: &[ImageImageCopy],
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, true)?;
    let src = state.images.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst = state.images.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_bound = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_bound = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_mem = state.memories.get(&src_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_mem = state.memories.get(&dst_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if src_bound.offset + src.size > src_mem.size || dst_bound.offset + dst.size > dst_mem.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let mut src_geometry = image_geometry_of(src)?;
    let mut dst_geometry = image_geometry_of(dst)?;
    if let Some(format) = format {
        if transfer::bytes_per_pixel(format) != Some(src_geometry.bpp) || src_geometry.bpp != dst_geometry.bpp {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        src_geometry.format = transfer::canonical_color_format(format);
        dst_geometry.format = src_geometry.format;
    }
    copy_mapped_ranges(
        (&src_mem.gem, src_bound.offset, src.size),
        (&dst_mem.gem, dst_bound.offset, dst.size),
        false,
        |source, destination| {
            transfer::resolve_image(source, destination, &src_geometry, &dst_geometry, regions)
        },
    )
}

/// Internal clear pipelines are keyed by what they write, never by the clear
/// value: colour arrives as a push constant, depth through the viewport depth
/// range and stencil through the draw's stencil reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ClearPipelineKey {
    Color(clear::ClearShaderKind),
    DepthStencil { depth_write: bool },
}

/// The aspects of a framebuffer attachment. Vulkan ignores the aspect mask of
/// its view: an attachment always uses both depth and stencil of its image.
fn attachment_aspects(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D24_UNORM_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        _ if transfer::is_depth_format(format) => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// The clear pipeline for an attachment aspect and view format, or `None`
/// when the clear cannot be done by a draw.
fn clear_pipeline_key(aspect: vk::ImageAspectFlags, format: vk::Format) -> Option<ClearPipelineKey> {
    let depth_stencil = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    if aspect == vk::ImageAspectFlags::COLOR {
        clear::clear_shader_kind(format).map(ClearPipelineKey::Color)
    } else if !aspect.is_empty() && depth_stencil.contains(aspect) {
        let has_depth = matches!(format,
            vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT);
        let has_stencil = format == vk::Format::D24_UNORM_S8_UINT;
        if (aspect.contains(vk::ImageAspectFlags::DEPTH) && !has_depth)
            || (aspect.contains(vk::ImageAspectFlags::STENCIL) && !has_stencil)
        {
            return None;
        }
        Some(ClearPipelineKey::DepthStencil { depth_write: aspect.contains(vk::ImageAspectFlags::DEPTH) })
    } else {
        None
    }
}

/// Push constants carrying a colour clear value to the fragment stage.
fn clear_push_constants(value: [u32; 4]) -> PushConstants {
    let mut constants = PushConstants::default();
    constants.write(vk::ShaderStageFlags::FRAGMENT, 0, &clear::color_push_bytes(value));
    constants
}

fn compile_clear_fragment(kind: clear::ClearShaderKind) -> Result<compiler::CompiledShader, vk::Result> {
    let words: &[u32] = match kind {
        clear::ClearShaderKind::Float => &crate::clear_shaders::CLEAR_FRAG_FLOAT_SPIRV,
        clear::ClearShaderKind::Uint => &crate::clear_shaders::CLEAR_FRAG_UINT_SPIRV,
        clear::ClearShaderKind::Sint => &crate::clear_shaders::CLEAR_FRAG_SINT_SPIRV,
    };
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    compiler::compile_spirv_entry(&bytes, Stage::Fragment, &[push_binding(0)], "main")
        .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)
}

/// Returns the internal clear pipeline for `key`, creating it on first use: a
/// vertex-index fullscreen triangle plus a fragment shader that writes the
/// push-constant colour, so the hardware does the format conversion.
fn ensure_clear_pipeline(state: &mut DeviceState, key: ClearPipelineKey, samples: u32) -> Result<u64, vk::Result> {
    if let Some(id) = state.clear_pipelines.get(&(key, samples)) {
        return Ok(*id);
    }
    if state.clear_vs.is_none() {
        let vs_bytes: Vec<u8> = crate::clear_shaders::CLEAR_VERT_SPIRV.iter().flat_map(|v| v.to_le_bytes()).collect();
        state.clear_vs = Some(PipelineShader::new(
            compiler::compile_spirv_entry(&vs_bytes, Stage::Vertex, &[], "main")
                .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?,
        ));
    }
    let vs = state.clear_vs.clone().ok_or(vk::Result::ERROR_UNKNOWN)?;
    let (kind, color_write_mask, depth_state) = match key {
        ClearPipelineKey::Color(kind) => (kind, 0xf, DepthState { test: false, write: false, func: 0 }),
        ClearPipelineKey::DepthStencil { depth_write } => (
            clear::ClearShaderKind::Float, 0,
            DepthState { test: depth_write, write: depth_write, func: 7 },
        ),
    };
    let fs = compile_clear_fragment(kind)?;
    let topology = topology_from_vk(vk::PrimitiveTopology::TRIANGLE_LIST).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let id = state.next_handle();
    state.graphics_pipelines.insert(
        id,
        Arc::new(GraphicsPipeline {
            vs,
            fs: PipelineShader::new(fs),
            vs_bindings: Vec::new(),
            fs_bindings: vec![DescriptorBinding { map: push_binding(0), array_element: 0, slot: 0 }],
            vertex_bindings: Vec::new(),
            vertex_attributes: Vec::new(),
            topology,
            primitive_restart: false,
            cull_front: false,
            cull_back: false,
            front_cw: false,
            color_outputs: vec![ColorOutput { write_mask: color_write_mask, ..ColorOutput::default() }],
            coverage: Coverage::default(),
            blend_constants: [0.0; 4],
            depth_state,
            stencil_state: StencilState::default(),
            depth_bias: DepthBias::default(),
            stencil_dynamic: StencilDynamicFlags::default(),
            samples,
            default_viewport: None,
            default_scissor: None,
            dynamic_viewport: false,
            dynamic_scissor: false,
            dynamic_blend_constants: false,
            dynamic_depth_bias: false,
            discard: false,
        }),
    );
    state.clear_pipelines.insert((key, samples), id);
    Ok(id)
}

/// The single-layer views and rects that clear a multisample depth view with
/// more than one layer. `None` for any other view.
fn multisample_depth_layers(
    state: &DeviceState,
    view_id: u64,
    rects: &[vk::ClearRect],
) -> Option<Vec<(ImageView, vk::ClearRect)>> {
    let view = state.image_views.get(&view_id)?;
    let image = state.images.get(&view.image)?;
    if image.samples == 1 || !transfer::is_depth_format(image.format) || view.layer_count == 1 {
        return None;
    }
    let mut layers = Vec::new();
    for rect in rects {
        let end = if rect.layer_count == vk::REMAINING_ARRAY_LAYERS {
            view.layer_count
        } else {
            rect.base_array_layer.checked_add(rect.layer_count)?
        };
        if end > view.layer_count {
            return None;
        }
        for layer in rect.base_array_layer..end {
            let view = ImageView {
                view_type: vk::ImageViewType::TYPE_2D,
                base_array_layer: view.base_array_layer + layer,
                layer_count: 1,
                ..*view
            };
            layers.push((view, vk::ClearRect { rect: rect.rect, base_array_layer: 0, layer_count: 1 }));
        }
    }
    Some(layers)
}

/// Clears attachment rects (colour, depth and/or stencil) with GPU draws.
/// Returns `Ok(false)` when the target is not eligible so the caller falls
/// back to the CPU clear.
fn try_gpu_clear_attachment_rects(
    state: &mut DeviceState,
    view_id: u64,
    aspect: vk::ImageAspectFlags,
    value: [u32; 4],
    rects: &[vk::ClearRect],
) -> Result<bool, vk::Result> {
    if settings::get().cpu_clear {
        return Ok(false);
    }
    if let Some(layers) = multisample_depth_layers(state, view_id, rects) {
        // One draw writes one layer.
        for (view, rect) in layers {
            let layer_view = state.next_handle();
            state.image_views.insert(layer_view, view);
            let result = try_gpu_clear_attachment_rects(state, layer_view, aspect, value, &[rect]);
            state.image_views.remove(&layer_view);
            if !result? {
                return Ok(false);
            }
            if state.draw_yielded {
                break;
            }
        }
        return Ok(true);
    }
    let (image_id, width, height, samples, key) = {
        let Some(view) = state.image_views.get(&view_id) else { return Ok(false); };
        let Some(image) = state.images.get(&view.image) else { return Ok(false); };
        if image.image_type != vk::ImageType::TYPE_2D
            || view.format != image.format
            || !attachment_aspects(view.format).contains(aspect)
            || (image.samples != 1 && !transfer::is_depth_format(image.format))
            || image.memory.is_none()
            || view.layer_count != 1
            || rects.iter().any(|r| r.base_array_layer != 0 || r.layer_count != 1)
        {
            return Ok(false);
        }
        let Some(key) = clear_pipeline_key(aspect, view.format) else { return Ok(false); };
        let Ok((_, width, height, _, _)) = attachment_subresource(image, 0, Some(view)) else {
            return Ok(false);
        };
        (view.image, width, height, image.samples, key)
    };
    let is_color = matches!(key, ClearPipelineKey::Color(_));
    let (viewport, stencil_state, push_constants) = if is_color {
        (
            Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 },
            StencilState::default(),
            Some(Arc::new(clear_push_constants(value))),
        )
    } else {
        let Some(ds) = clear::depth_stencil_clear(aspect, value, width, height) else { return Ok(false); };
        (ds.viewport, ds.stencil_state, None)
    };
    let pipeline = ensure_clear_pipeline(state, key, samples)?;
    for rect in rects {
        let Some(scissor) = clear::clip_rect(rect.rect, width, height) else { continue; };
        let op = CommandOp::Draw {
            pipeline,
            sets: Vec::new(),
            push_constants: push_constants.clone(),
            vertex_buffers: Vec::new(),
            image: if is_color { image_id } else { 0 },
            color_views: if is_color { [Some(view_id)].into() } else { Arc::default() },
            depth_image: (!is_color).then_some(image_id),
            depth_view: (!is_color).then_some(view_id),
            view_mask: 0,
            viewport,
            scissor,
            viewport_set: true,
            scissor_set: true,
            blend_constants: [0.0; 4],
            blend_constants_set: false,
            stencil_state,
            depth_bias: DepthBias::default(),
            draw_kind: DrawKind::NonIndexed { vertex_count: 3, first_vertex: 0 },
            instance_count: 1,
            first_instance: 0,
        };
        let saved_query = state.active_occlusion_query.take();
        let draw_res = execute_draw(state, &op);
        state.active_occlusion_query = saved_query;
        draw_res?;
        if state.draw_yielded {
            break; // The caller repeats the clear.
        }
    }
    Ok(true)
}

fn execute_clear_attachment_rects(
    state: &mut DeviceState,
    view_id: u64,
    aspect: vk::ImageAspectFlags,
    value: [u32; 4],
    rects: &[vk::ClearRect],
) -> Result<(), vk::Result> {
    let gpu_clear_span = trace::span("clear:gpu_attempt");
    if try_gpu_clear_attachment_rects(state, view_id, aspect, value, rects).map_err(|e| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects gpu clear failed: {}", e.as_raw());
        }
        e
    })? {
        return Ok(());
    }
    drop(gpu_clear_span);
    let _cpu_clear_span = trace::span("clear:cpu");
    flush_draw_batch(state)?;
    flush_hazards_for_cpu(state, true).map_err(|e| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects flush failed: {}", e.as_raw());
        }
        e
    })?;
    let view = state.image_views.get(&view_id).ok_or_else(|| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects missing view failed: {}", view_id);
        }
        vk::Result::ERROR_UNKNOWN
    })?;
    let image = state.images.get(&view.image).ok_or_else(|| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects missing image failed: {}", view.image);
        }
        vk::Result::ERROR_UNKNOWN
    })?;
    let bound = image.memory.ok_or_else(|| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects unbound image failed: {}", view.image);
        }
        vk::Result::ERROR_UNKNOWN
    })?;
    let memory = state.memories.get(&bound.memory).ok_or_else(|| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects missing memory failed: {}", bound.memory);
        }
        vk::Result::ERROR_UNKNOWN
    })?;
    if bound.offset.checked_add(image.size).is_none_or(|end| end > memory.size)
        || !attachment_aspects(view.format).contains(aspect) {
        if settings::get().debug {
            eprintln!(
                "a5vk: clear_attachment_rects guard failed bound_end={} mem_size={} view_aspect={} aspect={}",
                bound.offset.saturating_add(image.size), memory.size, view.aspect.as_raw(), aspect.as_raw()
            );
        }
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let mut geometry = image_geometry_of(image).map_err(|e| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects geometry failed: {}", e.as_raw());
        }
        e
    })?;
    if transfer::bytes_per_pixel(view.format) != Some(geometry.bpp) {
        return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
    }
    geometry.format = transfer::canonical_color_format(view.format);
    let mapped = map_gem(&memory.gem, MSM_PREP_WRITE | if image.format == vk::Format::D24_UNORM_S8_UINT { MSM_PREP_READ } else { 0 }).map_err(|e| {
        if settings::get().debug {
            eprintln!("a5vk: clear_attachment_rects map failed: {}", e.as_raw());
        }
        e
    })?;
    let image_slice = unsafe { std::slice::from_raw_parts_mut(
        mapped.as_ptr().add(bound.offset as usize), image.size as usize) };
    let result = rects.iter().try_for_each(|rect| {
        let mut rect = *rect;
        if rect.layer_count == vk::REMAINING_ARRAY_LAYERS {
            rect.layer_count = view.layer_count.saturating_sub(rect.base_array_layer);
        }
        if rect.base_array_layer.checked_add(rect.layer_count).is_none_or(|end| end > view.layer_count) {
            if settings::get().debug {
                eprintln!(
                    "a5vk: clear_attachment_rects oob failed view={} view_base={} view_layers={} img_layers={} rect_base={} rect_layers={}",
                    view_id, view.base_array_layer, view.layer_count, image.array_layers, rect.base_array_layer, rect.layer_count
                );
            }
            return Err(transfer::TransferError::OutOfBounds);
        }
        rect.base_array_layer = rect.base_array_layer.checked_add(view.base_array_layer)
            .ok_or(transfer::TransferError::OutOfBounds)?;
        let res = transfer::clear_attachment_rect(image_slice, &geometry, value, aspect, view.base_mip_level, rect);
        if let Err(err) = &res {
            if settings::get().debug {
                eprintln!(
                    "a5vk: clear_attachment_rect failed err={:?} fmt={} aspect={} view_base={} view_layers={} img_layers={} rect=({},{} {}x{} base={} layers={})",
                    err, view.format.as_raw(), aspect.as_raw(), view.base_array_layer, view.layer_count, image.array_layers,
                    rect.rect.offset.x, rect.rect.offset.y, rect.rect.extent.width, rect.rect.extent.height,
                    rect.base_array_layer, rect.layer_count
                );
            }
        }
        res
    });
    finish_gem_map(&memory.gem, mapped);
    transfer_result(result)
}

fn execute_clear_color_image(
    state: &mut DeviceState,
    image_id: u64,
    color: [u32; 4],
    ranges: &[SubresourceRange],
) -> Result<(), vk::Result> {
    flush_hazards_for_cpu(state, true)?;
    let image = state.images.get(&image_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let bound = image.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if bound.offset + image.size > memory.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let geometry = image_geometry_of(image)?;
    let mapped = map_gem(&memory.gem, MSM_PREP_WRITE | if image.format == vk::Format::D24_UNORM_S8_UINT { MSM_PREP_READ } else { 0 })?;
    let image_slice = unsafe {
        std::slice::from_raw_parts_mut(
            mapped.as_ptr().add(bound.offset as usize),
            image.size as usize,
        )
    };
    let result = transfer::clear_color_image_words(image_slice, &geometry, color, ranges);
    finish_gem_map(&memory.gem, mapped);
    transfer_result(result)
}

fn execute_blit_image(
    state: &mut DeviceState,
    src_id: u64,
    dst_id: u64,
    regions: &[ImageBlitRegion],
    filter: BlitFilter,
) -> Result<(), vk::Result> {
    let src_depth = state.images.get(&src_id).is_some_and(|img| transfer::is_depth_format(img.format));
    let dst_depth = state.images.get(&dst_id).is_some_and(|img| transfer::is_depth_format(img.format));
    if src_depth || dst_depth {
        if !(src_depth && dst_depth) || filter != BlitFilter::Nearest {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        if state.images.get(&src_id).is_some_and(|img| !shader_depth_copy(img.format)) {
            return cpu_depth_image_transfer(state, src_id, dst_id, |src, dst, sg, dg| {
                transfer::blit_image(src, dst, sg, dg, regions, filter)
            });
        }
        return execute_depth_image_to_image(state, src_id, dst_id, regions);
    }
    flush_hazards_for_cpu(state, true)?;
    let src = state.images.get(&src_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst = state.images.get(&dst_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_bound = src.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_bound = dst.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let src_mem = state.memories.get(&src_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let dst_mem = state.memories.get(&dst_bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    if src_bound.offset + src.size > src_mem.size || dst_bound.offset + dst.size > dst_mem.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let src_geometry = image_geometry_of(src)?;
    let dst_geometry = image_geometry_of(dst)?;
    copy_mapped_ranges(
        (&src_mem.gem, src_bound.offset, src.size),
        (&dst_mem.gem, dst_bound.offset, dst.size),
        false,
        |source, destination| {
            transfer::blit_image(source, destination, &src_geometry, &dst_geometry, regions, filter)
        },
    )
}

fn submit_cache_action(
    state: &mut DeviceState,
    stage: &str,
    cache: CacheAction,
) -> Result<(), vk::Result> {
    if cache.is_empty() {
        return Ok(());
    }
    let msm = state.msm.clone();
    let (control_handle, control_iova, seqno) = {
        let control = state
            .control
            .as_mut()
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        control.seqno = control.seqno.wrapping_add(1);
        if control.seqno == 0 {
            control.seqno = 1;
        }
        (control.gem.handle(), control.iova, control.seqno)
    };
    let dwords = transfer::emit_cache_barrier(cache, control_iova, seqno)
        .map_err(|_| vk::Result::ERROR_UNKNOWN)?;
    if dwords.is_empty() {
        return Ok(());
    }
    diagnostics::dump_command_stream("barrier", &dwords);
    let reuse = settings::get().cache_barrier_bos;
    let commands = draw_scratch_bo(
        &msm, &state.iova, &mut state.draw_commands,
        (dwords.len() as u64 * 4).max(4), reuse,
    )?;
    let cmd_gem = &commands.gem;
    write_gem_mapped(cmd_gem, &dwords, commands.mapping.as_ref())
        .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    let mut bos = Vec::new();
    let cmd_idx = submit_bo_map(&mut bos, cmd_gem.handle(), MSM_SUBMIT_BO_READ);
    submit_bo_map(&mut bos, control_handle, MSM_SUBMIT_BO_READ | MSM_SUBMIT_BO_WRITE);
    let cmds = [DrmMsmGemSubmitCmd {
        kind: MSM_SUBMIT_CMD_BUF,
        submit_idx: cmd_idx as u32,
        submit_offset: 0,
        size: (dwords.len() * 4) as u32,
        pad: 0,
        nr_relocs: 0,
        relocs: 0,
    }];
    submit_and_wait(state, stage, &msm, &bos, &cmds)?;
    Ok(())
}

fn flush_hazards_for_cpu(state: &mut DeviceState, write: bool) -> Result<(), vk::Result> {
    let action = state.hazards.before_cpu_access(write);
    submit_cache_action(state, "barrier", action)
}

fn flush_pending_gpu_hazards(state: &mut DeviceState, stage: &str) -> Result<(), vk::Result> {
    let action = state.hazards.pending_visible();
    submit_cache_action(state, stage, action)
}

fn execute_barrier(
    state: &mut DeviceState,
    images: &[ImageBarrier],
    cache: CacheAction,
) -> Result<(), vk::Result> {
    for barrier in images {
        let image = state
            .images
            .get_mut(&barrier.image)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        let level_end = if barrier.range.level_count == 0 {
            image.mip_levels
        } else {
            barrier
                .range
                .base_mip_level
                .checked_add(barrier.range.level_count)
                .ok_or(vk::Result::ERROR_UNKNOWN)?
        };
        let layer_end = if barrier.range.layer_count == 0 {
            image.array_layers
        } else {
            barrier
                .range
                .base_array_layer
                .checked_add(barrier.range.layer_count)
                .ok_or(vk::Result::ERROR_UNKNOWN)?
        };
        if level_end > image.mip_levels || layer_end > image.array_layers {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        for level in barrier.range.base_mip_level..level_end {
            for layer in barrier.range.base_array_layer..layer_end {
                image.layouts.set(level, layer, barrier.new_layout);
            }
        }
    }
    if cache.is_empty() {
        return Ok(());
    }
    if settings::get().pending_barriers {
        state.hazards.defer_barrier(cache);
        return Ok(());
    }
    // Every DRM job is synchronous. With no unflushed GPU writes, a cache
    // invalidation can wait until the next graphics/compute stream, both
    // of which invalidate UCHE before any shader reads. Keep dirty-state
    // tracking intact until an actual cache operation occurs.
    let defer = settings::get().defer_redundant_barriers;
    if defer && !state.hazards.color_dirty() && !state.hazards.cache_dirty() {
        return Ok(());
    }
    submit_cache_action(state, "barrier", cache)?;
    state.hazards.note_barrier(cache);
    Ok(())
}

fn resolve_fill_size(buffer_size: u64, offset: u64, size: u64) -> Option<u64> {
    if offset % 4 != 0 || offset > buffer_size {
        return None;
    }
    let resolved = if size == vk::WHOLE_SIZE {
        (buffer_size - offset) & !3
    } else {
        if size % 4 != 0 {
            return None;
        }
        size
    };
    if resolved == 0 || offset.checked_add(resolved)? > buffer_size {
        return None;
    }
    Some(resolved)
}

fn execute_fill(
    state: &mut DeviceState,
    buffer_id: u64,
    offset: u64,
    size: u64,
    value: u32,
) -> Result<(), vk::Result> {
    let buffer = state.buffers.get(&buffer_id).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let size = resolve_fill_size(buffer.size, offset, size).ok_or(vk::Result::ERROR_UNKNOWN)?;
    // Like buffer copies, fill in queue order through the mapped GEM. Expanding
    // a large fill into CP_MEM_WRITE packets can hang the A508.
    flush_hazards_for_cpu(state, true)?;
    let memory = state.memories.get(&bound.memory).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let mapped = map_gem_write(&memory.gem)?;
    // SAFETY: Buffer binding validates the entire range against the allocation
    // and aligns the binding to a page. resolve_fill_size aligns offset and
    // size to dwords and bounds both to the buffer. The queue executor and
    // Vulkan's synchronization rules exclude conflicting accesses.
    unsafe {
        let start = mapped.as_ptr().add((bound.offset + offset) as usize).cast::<u32>();
        std::slice::from_raw_parts_mut(start, (size / 4) as usize).fill(value);
    }
    Ok(())
}

struct QueuedSubmission {
    semaphores: BatchSemaphores,
    commands: Vec<Vec<CommandOp>>,
}

unsafe extern "system-unwind" fn vkQueueSubmit(
    queue: vk::Queue,
    submit_count: u32,
    p_submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let _entry_span = trace::span("vk:QueueSubmit");
    if settings::get().debug {
        eprintln!("a5vk: vkQueueSubmit");
    }
    let Some(queue) = queue_from_handle(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if queue.device.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let device = &*queue.device;
    if submit_count != 0 && p_submits.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // Copy all caller-owned parameters while they are live, and validate the
    // entire batch before consuming a semaphore or executing any commands.
    let mut submissions = Vec::new();
    if submissions.try_reserve_exact(submit_count as usize).is_err() {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    }
    let mut command_buffers = Vec::new();
    let mut defer = settings::get().async_submit || device.executor.busy();
    if let Err(error) = device.sync.validate_fence(fence.as_raw()) { return error; }
    for i in 0..submit_count as usize {
        let submit = &*p_submits.add(i);
        let Some(wait_ids) = raw_handles(submit.wait_semaphore_count, submit.p_wait_semaphores) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let Some(signal_ids) = raw_handles(submit.signal_semaphore_count, submit.p_signal_semaphores) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let (wait_values, signal_values) = timeline::submit_values(submit);
        let semaphores = match device.sync.batch(wait_ids, wait_values, signal_ids, signal_values) {
            Ok((semaphores, ready)) => {
                defer |= !ready;
                semaphores
            }
            Err(error) => return error,
        };
        if submit.command_buffer_count != 0 && submit.p_command_buffers.is_null() {
            return vk::Result::ERROR_UNKNOWN;
        }
        let mut commands = Vec::new();
        let count = submit.command_buffer_count as usize;
        if commands.try_reserve_exact(count).is_err() || command_buffers.try_reserve(count).is_err() {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        for j in 0..submit.command_buffer_count as usize {
            let handle = *submit.p_command_buffers.add(j);
            let Some(cb) = command_buffer_from_handle(handle) else {
                return vk::Result::ERROR_UNKNOWN;
            };
            if cb.state != CommandBufferState::Executable || cb.device != queue.device {
                return vk::Result::ERROR_UNKNOWN;
            }
            defer |= cb.ops.iter().any(|op| matches!(op, CommandOp::WaitEvents(_)));
            command_buffers.push((i, handle));
        }
        submissions.push(QueuedSubmission { semaphores, commands });
    }
    // Only now: an error above must leave every command buffer as it was.
    for (submission, handle) in command_buffers {
        let Some(cb) = command_buffer_from_handle(handle) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        submissions[submission].commands.push(cb.commands_to_submit());
    }
    let fence_id = fence.as_raw();
    if defer {
        if settings::get().profile {
            static DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n % 50 == 0 {
                eprintln!("a5vk: profile deferred_submits={n}");
            }
        }
        let job = enqueue_device_work(device, "queue submit", move |state, sync| {
            let _ = finish_submissions(state, sync, submissions, fence_id);
        });
        if let Err(error) = job {
            if settings::get().debug {
                eprintln!("a5vk: queue executor start failed: {error}");
            }
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        return vk::Result::SUCCESS;
    }
    finish_submissions(&device.state, &device.sync, submissions, fence_id)
}

/// A successful enqueue promises eventual completion or device loss. Once
/// execution starts, a failed operation may have consumed wait semaphores or
/// written buffers, so mark loss and wake every waiter instead of leaving
/// a partially submitted batch with an indefinitely unsignalled fence.
fn finish_submissions(
    state_lock: &Arc<Mutex<DeviceState>>,
    sync: &Arc<SyncState>,
    submissions: Vec<QueuedSubmission>,
    fence: u64,
) -> vk::Result {
    let result = execute_submissions(state_lock, sync, submissions, fence);
    if result == vk::Result::SUCCESS {
        return result;
    }
    let mut state = state_lock.lock_state();
    // Release any queued draw batch (and its per-draw keep_alive GEMs) that
    // the failed submission left unflushed; the device is lost, so it will
    // never be submitted.
    clear_draw_batch(&mut state);
    state.mark_device_lost("queue submit", &format!("submission failed: {result:?}"))
}

fn execute_submissions(
    state_lock: &Arc<Mutex<DeviceState>>,
    sync: &Arc<SyncState>,
    submissions: Vec<QueuedSubmission>,
    fence: u64,
) -> vk::Result {
    for QueuedSubmission { semaphores, commands } in submissions {
        let BatchSemaphores { waits, timeline_waits, signals, timeline_signals } = semaphores;
        // Without a lock: the host can signal what this waits for.
        let wait = sync.wait_on_queue(|sync| sync.consume_waits(&waits, &timeline_waits, u64::MAX));
        if wait != vk::Result::SUCCESS { return wait; }
        let mut state = state_lock.lock_state();
        if state.is_device_lost() { return vk::Result::ERROR_DEVICE_LOST; }
        for ops in commands {
            state.active_occlusion_query = None;
            for op in ops {
                if settings::get().async_submit {
                    state = yield_to_waiters(state_lock, state);
                    if state.is_device_lost() { return vk::Result::ERROR_DEVICE_LOST; }
                }
                if !stays_in_draw_batch(&op, settings::get()) {
                    if settings::get().batch_stats {
                        eprintln!("a5vk: flush-before {}", op_name(&op));
                    }
                    let _flush_span = trace::span("flush:batch_before_op");
                    state = match flush_draw_batch_unlocked(state_lock, state) {
                        Ok(state) => state,
                        Err(result) => return result,
                    };
                }
                let _op_span = trace::span(op_span_name(&op));
                match op {
                    CommandOp::TracePass { extent } => state.trace_pass(extent),
                    CommandOp::SetEvent(id) => {
                        if let Err(result) = flush_pending_gpu_hazards(&mut state, "event") { return result; }
                        if let Err(result) = sync.set_event(id) { return result; }
                    }
                    CommandOp::ResetEvent(id) => {
                        if let Err(result) = sync.reset_event(id) { return result; }
                    }
                    CommandOp::WaitEvents(ids) => {
                        if let Err(result) = flush_pending_gpu_hazards(&mut state, "event wait") { return result; }
                        // A query can be active across the wait. Vulkan
                        // requires its pool to remain live while this command
                        // buffer is pending; the worker retains queue order.
                        drop(state);
                        let result = sync.wait_on_queue(|sync| sync.wait_events(&ids, u64::MAX));
                        if result != vk::Result::SUCCESS { return result; }
                        state = state_lock.lock_state();
                        if state.is_device_lost() { return vk::Result::ERROR_DEVICE_LOST; }
                    }
                    CommandOp::Dispatch { pipeline, sets, grid, base, push_constants } => {
                        if let Err(result) = execute_dispatch(&mut state, pipeline, &sets, grid, base, push_constants.as_deref()) {
                            return result;
                        }
                    }
                    CommandOp::DispatchIndirect { pipeline, sets, buffer, offset, push_constants } => {
                        if let Err(result) = execute_dispatch_indirect(
                            &mut state,
                            pipeline,
                            &sets,
                            buffer,
                            offset,
                            push_constants.as_deref(),
                        ) {
                            return result;
                        }
                    }
                    CommandOp::FillBuffer { buffer, offset, size, value } => {
                        if let Err(result) = execute_fill(&mut state, buffer, offset, size, value) {
                            return result;
                        }
                    }
                    CommandOp::CopyBuffer { src, dst, regions } => {
                        if let Err(result) = execute_copy_buffer(&mut state, src, dst, &regions) {
                            return result;
                        }
                    }
                    CommandOp::UpdateBuffer { buffer, offset, data } => {
                        if let Err(result) = execute_update_buffer(&mut state, buffer, offset, &data)
                        {
                            return result;
                        }
                    }
                    CommandOp::CopyBufferToImage { buffer, image, regions } => {
                        if let Err(result) =
                            execute_copy_buffer_to_image(&mut state, buffer, image, &regions)
                        {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_copy_buffer_to_image failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::CopyImage { src, dst, regions } => {
                        if let Err(result) = execute_copy_image(&mut state, src, dst, &regions) {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_copy_image failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::CopyImageToBuffer { image, buffer, regions } => {
                        if let Err(result) =
                            execute_copy_image_to_buffer(&mut state, image, buffer, &regions)
                        {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_copy_image_to_buffer failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::ClearColorImage { image, color, ranges } => {
                        if let Err(result) =
                            execute_clear_color_image(&mut state, image, color, &ranges)
                        {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_clear_color_image failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::ClearAttachmentRects { view, aspect, value, rects, .. } => {
                        let Some(view) = view else { continue; };
                        // A clear has the same result when it runs again, so
                        // it can stop at any of its draws.
                        state.draw_can_yield = settings::get().async_submit;
                        let mut cleared = execute_clear_attachment_rects(&mut state, view, aspect, value, &rects);
                        state.draw_can_yield = false;
                        if std::mem::take(&mut state.draw_yielded) {
                            state = match end_draw_batch(state_lock, state) {
                                Ok(state) => state,
                                Err(result) => return result,
                            };
                            cleared = execute_clear_attachment_rects(&mut state, view, aspect, value, &rects);
                        }
                        if let Err(result) = cleared {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_clear_attachment_rects failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::ResolveImage { src, dst, format, regions } => {
                        if let Err(result) = execute_resolve_image(&mut state, src, dst, format, &regions) {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_resolve_image failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::BlitImage { src, dst, regions, filter } => {
                        if let Err(result) =
                            execute_blit_image(&mut state, src, dst, &regions, filter)
                        {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_blit_image failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::Barrier { images, cache } => {
                        if let Err(result) = execute_barrier(&mut state, &images, cache) {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_barrier failed: {}", result.as_raw());
                            }
                            return result;
                        }
                    }
                    CommandOp::ResetQueryPool { pool, first, count } => {
                        if count == 0 {
                            continue;
                        }
                        let Some(qp) = state.query_pools.get_mut(&pool) else {
                            return vk::Result::ERROR_UNKNOWN;
                        };
                        if let Err(result) = qp.reset(first, count) {
                            return result;
                        }
                    }
                    CommandOp::BeginQuery { pool, query, .. } => {
                        if state.active_occlusion_query.is_some() {
                            return vk::Result::ERROR_UNKNOWN;
                        }
                        let Some(qp) = state.query_pools.get_mut(&pool) else {
                            return vk::Result::ERROR_UNKNOWN;
                        };
                        if let Err(result) = qp.begin(query) {
                            return result;
                        }
                        state.active_occlusion_query = Some((pool, query, 0));
                    }
                    CommandOp::EndQuery { pool, query } => {
                        let Some((active_pool, active_query, samples)) =
                            state.active_occlusion_query.take()
                        else {
                            return vk::Result::ERROR_UNKNOWN;
                        };
                        if active_pool != pool || active_query != query {
                            return vk::Result::ERROR_UNKNOWN;
                        }
                        let Some(qp) = state.query_pools.get_mut(&pool) else {
                            return vk::Result::ERROR_UNKNOWN;
                        };
                        if let Err(result) = qp.complete(query, samples) {
                            return result;
                        }
                        state.executor.notify_progress();
                    }
                    CommandOp::CopyQueryPoolResults {
                        pool,
                        first,
                        count,
                        dst_buffer,
                        dst_offset,
                        stride,
                        flags,
                    } => {
                        if let Err(result) = execute_copy_query_pool_results(
                            &mut state, pool, first, count, dst_buffer, dst_offset, stride, flags,
                        ) {
                            return result;
                        }
                    }
                    CommandOp::Draw { view_mask, ref draw_kind, .. } => {
                        state.draw_can_yield = settings::get().async_submit
                            && !matches!(draw_kind, DrawKind::Indirect { .. })
                            && views_of(view_mask).count() == 1;
                        let mut drawn = execute_draw(&mut state, &op);
                        state.draw_can_yield = false;
                        if std::mem::take(&mut state.draw_yielded) {
                            state = match end_draw_batch(state_lock, state) {
                                Ok(state) => state,
                                Err(result) => return result,
                            };
                            drawn = execute_draw(&mut state, &op);
                        }
                        if let Err(result) = drawn {
                            if settings::get().debug {
                                eprintln!("a5vk: execute_draw failed: {result:?}");
                            }
                            return result;
                        }
                    }
                }
            }
        }
        {
            let _span = trace::span("flush:batch_end");
            state = match end_draw_batch(state_lock, state) {
                Ok(state) => state,
                Err(result) => return result,
            };
        }
        {
            let _span = trace::span("flush:hazards_end");
            if let Err(result) = flush_pending_gpu_hazards(&mut state, "barrier") { return result; }
        }
        drop(state);
        // Only later work on this queue waits for these semaphores, so the
        // GPU can still be busy.
        if let Err(result) = sync.signal_binaries(&signals) { return result; }
        if !timeline_signals.is_empty() {
            // The host sees these, so the GPU must have completed the batch.
            let signaled = after_gpu_completion(state_lock, sync, move |sync| sync.signal_timelines(&timeline_signals));
            if let Err(result) = signaled { return result; }
        }
    }
    if fence == 0 {
        return vk::Result::SUCCESS;
    }
    let signaled = after_gpu_completion(state_lock, sync, move |sync| sync.signal_fence(fence));
    signaled.err().unwrap_or(vk::Result::SUCCESS)
}

/// Run `signal` when the GPU has completed all work that the queue has
/// submitted, after the signals that an earlier call asked for.
fn after_gpu_completion(
    state_lock: &Arc<Mutex<DeviceState>>,
    sync: &Arc<SyncState>,
    signal: impl FnOnce(&SyncState) -> Result<(), vk::Result> + Send + 'static,
) -> Result<(), vk::Result> {
    if !settings::get().overlaps_submits() {
        // The queue thread itself has waited for the GPU.
        return signal(sync);
    }
    let executor = state_lock.lock_state().executor.clone();
    let signals = sync.clone();
    // A signal fails only if the device is lost, which wakes every waiter.
    enqueue_completion(&executor, sync, state_lock, move || { let _ = signal(&signals); })
}

unsafe extern "system-unwind" fn vkQueueWaitIdle(queue: vk::Queue) -> vk::Result {
    let _entry_span = trace::span("vk:QueueWaitIdle");
    let Some(queue) = queue_from_handle(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if !queue.device.is_null() {
        let device = &*queue.device;
        device.executor.wait_idle();
        if device.state.lock_state().is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkCreateFence(
    device: vk::Device,
    p_create_info: *const vk::FenceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_fence: *mut vk::Fence,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(info) = p_create_info.as_ref() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_fence.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let id = device.state.lock_state().next_handle();
    match device
        .sync
        .insert_fence(id, info.flags.contains(vk::FenceCreateFlags::SIGNALED))
    {
        Ok(()) => {
            *p_fence = vk::Fence::from_raw(id);
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}

unsafe extern "system-unwind" fn vkDestroyFence(
    device: vk::Device,
    fence: vk::Fence,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.sync.remove_fence(fence.as_raw());
    }
}

unsafe extern "system-unwind" fn vkResetFences(
    device: vk::Device,
    count: u32,
    fences: *const vk::Fence,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(ids) = raw_handles(count, fences) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    device
        .sync
        .reset_fences(&ids)
        .err()
        .unwrap_or(vk::Result::SUCCESS)
}

unsafe extern "system-unwind" fn vkWaitForFences(
    device: vk::Device,
    count: u32,
    fences: *const vk::Fence,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    let _entry_span = trace::span("vk:WaitForFences");
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(ids) = raw_handles(count, fences) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    device
        .sync
        .wait_fences(&ids, wait_all != vk::FALSE, timeout)
}

unsafe extern "system-unwind" fn vkGetFenceStatus(device: vk::Device, fence: vk::Fence) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    device.sync.fence_status(fence.as_raw())
}

// ---------------------------------------------------------------------------
// Vulkan 1.1 compatibility entry points
// ---------------------------------------------------------------------------

unsafe extern "system-unwind" fn vkEnumeratePhysicalDeviceGroups(
    instance: vk::Instance,
    p_count: *mut u32,
    p_groups: *mut vk::PhysicalDeviceGroupProperties<'_>,
) -> vk::Result {
    if p_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut physical = vk::PhysicalDevice::null();
    let mut count = 1;
    let result = vkEnumeratePhysicalDevices(instance, &mut count, &mut physical);
    if result != vk::Result::SUCCESS {
        return result;
    }
    if p_groups.is_null() {
        *p_count = count;
        return vk::Result::SUCCESS;
    }
    if count == 1 && *p_count == 0 {
        return vk::Result::INCOMPLETE;
    }
    if count == 1 {
        (*p_groups).physical_device_count = 1;
        (*p_groups).physical_devices.fill(vk::PhysicalDevice::null());
        (*p_groups).physical_devices[0] = physical;
        (*p_groups).subset_allocation = vk::FALSE;
    }
    *p_count = count;
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkGetDeviceQueue2(
    device: vk::Device,
    p_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    if p_queue.is_null() {
        return;
    }
    *p_queue = vk::Queue::null();
    let Some(info) = p_info.as_ref() else { return };
    if info.flags.is_empty() {
        vkGetDeviceQueue(device, info.queue_family_index, info.queue_index, p_queue);
    }
}

unsafe fn fill_dedicated_requirements(mut next: *mut std::ffi::c_void) {
    while !next.is_null() {
        let base = next.cast::<vk::BaseOutStructure<'_>>();
        if (*base).s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS {
            let requirements = &mut *next.cast::<vk::MemoryDedicatedRequirements<'_>>();
            requirements.prefers_dedicated_allocation = vk::FALSE;
            requirements.requires_dedicated_allocation = vk::FALSE;
        }
        next = (*base).p_next.cast();
    }
}

unsafe extern "system-unwind" fn vkGetBufferMemoryRequirements2(
    device: vk::Device,
    p_info: *const vk::BufferMemoryRequirementsInfo2<'_>,
    p_requirements: *mut vk::MemoryRequirements2<'_>,
) {
    if p_info.is_null() || p_requirements.is_null() {
        return;
    }
    vkGetBufferMemoryRequirements(device, (*p_info).buffer, &mut (*p_requirements).memory_requirements);
    fill_dedicated_requirements((*p_requirements).p_next);
}

unsafe fn singleton_device_indices(count: u32, indices: *const u32) -> bool {
    count == 0 || (count == 1 && !indices.is_null() && *indices == 0)
}

unsafe extern "system-unwind" fn vkBindBufferMemory2(
    device: vk::Device,
    count: u32,
    p_infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    if count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_infos.is_null() {
        return vk::Result::ERROR_UNKNOWN;
    }
    for info in std::slice::from_raw_parts(p_infos, count as usize) {
        let mut next = info.p_next;
        while !next.is_null() {
            let base = &*next.cast::<vk::BaseInStructure<'_>>();
            if base.s_type == vk::StructureType::BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO {
                let group = &*next.cast::<vk::BindBufferMemoryDeviceGroupInfo<'_>>();
                if !singleton_device_indices(group.device_index_count, group.p_device_indices) {
                    return vk::Result::ERROR_FEATURE_NOT_PRESENT;
                }
            }
            next = base.p_next.cast();
        }
        let result = vkBindBufferMemory(device, info.buffer, info.memory, info.memory_offset);
        if result != vk::Result::SUCCESS {
            return result;
        }
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkBindImageMemory2(
    device: vk::Device,
    count: u32,
    p_infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    if count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_infos.is_null() {
        return vk::Result::ERROR_UNKNOWN;
    }
    for info in std::slice::from_raw_parts(p_infos, count as usize) {
        let mut next = info.p_next;
        while !next.is_null() {
            let base = &*next.cast::<vk::BaseInStructure<'_>>();
            match base.s_type {
                vk::StructureType::BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO => {
                    let group = &*next.cast::<vk::BindImageMemoryDeviceGroupInfo<'_>>();
                    if !singleton_device_indices(group.device_index_count, group.p_device_indices)
                        || group.split_instance_bind_region_count != 0
                    {
                        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
                    }
                }
                vk::StructureType::BIND_IMAGE_PLANE_MEMORY_INFO
                | vk::StructureType::BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR => {
                    return vk::Result::ERROR_FEATURE_NOT_PRESENT;
                }
                _ => {}
            }
            next = base.p_next.cast();
        }
        let result = vkBindImageMemory(device, info.image, info.memory, info.memory_offset);
        if result != vk::Result::SUCCESS {
            return result;
        }
    }
    vk::Result::SUCCESS
}

const MAX_PER_SET_DESCRIPTORS: u32 = 4096;

unsafe fn descriptor_layout_supported(info: &vk::DescriptorSetLayoutCreateInfo<'_>) -> bool {
    if info.binding_count != 0 && info.p_bindings.is_null() {
        return false;
    }
    let mut count = 0u32;
    for i in 0..info.binding_count as usize {
        let binding = &*info.p_bindings.add(i);
        let Some(sum) = count.checked_add(binding.descriptor_count) else { return false };
        count = sum;
    }
    let limit = if info.flags.contains(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR) {
        64
    } else {
        MAX_PER_SET_DESCRIPTORS
    };
    count <= limit
}

unsafe extern "system-unwind" fn vkGetDescriptorSetLayoutSupport(
    _device: vk::Device,
    p_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    p_support: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    let Some(support) = p_support.as_mut() else { return };
    support.supported = p_info.as_ref().map(|info| descriptor_layout_supported(info)).unwrap_or(false).into();
    let mut next = support.p_next;
    while !next.is_null() {
        let base = next.cast::<vk::BaseOutStructure<'_>>();
        if (*base).s_type == vk::StructureType::DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT {
            (*next.cast::<vk::DescriptorSetVariableDescriptorCountLayoutSupport<'_>>()).max_variable_descriptor_count = 0;
        }
        next = (*base).p_next.cast();
    }
}

unsafe extern "system-unwind" fn vkCmdDispatchBase(
    command_buffer: vk::CommandBuffer,
    base_x: u32, base_y: u32, base_z: u32,
    count_x: u32, count_y: u32, count_z: u32,
) {
    record_dispatch(command_buffer, [base_x, base_y, base_z], [count_x, count_y, count_z]);
}

// ---------------------------------------------------------------------------
// Core synchronization and object entry points
// ---------------------------------------------------------------------------

unsafe fn raw_handles<H: vk::Handle + Copy>(count: u32, handles: *const H) -> Option<Vec<u64>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if handles.is_null() {
        return None;
    }
    Some(
        std::slice::from_raw_parts(handles, count as usize)
            .iter()
            .map(|h| h.as_raw())
            .collect(),
    )
}

unsafe fn cache_mapped_ranges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
    op: u32,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if count == 0 {
        return vk::Result::SUCCESS;
    }
    if ranges.is_null() {
        return vk::Result::ERROR_UNKNOWN;
    }
    let state = device.state.lock_state();
    if state.is_device_lost() {
        return vk::Result::ERROR_DEVICE_LOST;
    }
    let mut validated = Vec::with_capacity(count as usize);
    let atom = physical_limits().non_coherent_atom_size;
    for range in std::slice::from_raw_parts(ranges, count as usize) {
        let Some(memory) = state.memories.get(&range.memory.as_raw()) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let Some(mapped) = MappedRange::for_cache_operation(
            memory.allocation_size,
            memory.mapped_range,
            range.offset,
            range.size,
            atom,
        ) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        if mapped.size() != 0 {
            validated.push(memory);
        }
    }
    // GEM mappings are write-combined. Use a paired kernel CPU operation for
    // the requested access; the logical application map remains active.
    for memory in validated {
        let msm = memory.gem.device();
        if msm.gem_cpu_prep(memory.gem.handle(), op).is_err()
            || msm.gem_cpu_fini(memory.gem.handle()).is_err()
        {
            return vk::Result::ERROR_MEMORY_MAP_FAILED;
        }
    }
    vk::Result::SUCCESS
}

unsafe extern "system-unwind" fn vkCreatePipelineCache(
    device: vk::Device,
    p_info: *const vk::PipelineCacheCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    p_cache: *mut vk::PipelineCache,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_info.is_null() || p_cache.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    match state.pipeline_caches.create(id) {
        Ok(()) => {
            *p_cache = vk::PipelineCache::from_raw(id);
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}

unsafe extern "system-unwind" fn vkDestroyPipelineCache(
    device: vk::Device,
    cache: vk::PipelineCache,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device
            .state
            .lock_state()
            .pipeline_caches
            .destroy(cache.as_raw());
    }
}

unsafe extern "system-unwind" fn vkGetPipelineCacheData(
    device: vk::Device,
    cache: vk::PipelineCache,
    p_size: *mut usize,
    data: *mut std::ffi::c_void,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(size) = p_size.as_mut() else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let output = if data.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts_mut(data.cast::<u8>(), *size))
    };
    let (result, written) = device
        .state
        .lock_state()
        .pipeline_caches
        .get_data(cache.as_raw(), output);
    *size = written;
    result
}

unsafe extern "system-unwind" fn vkMergePipelineCaches(
    device: vk::Device,
    dst: vk::PipelineCache,
    count: u32,
    src: *const vk::PipelineCache,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(ids) = raw_handles(count, src) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    device
        .state
        .lock_state()
        .pipeline_caches
        .merge(dst.as_raw(), &ids)
        .err()
        .unwrap_or(vk::Result::SUCCESS)
}

unsafe extern "system-unwind" fn vkCreateEvent(
    device: vk::Device,
    p_info: *const vk::EventCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    p_event: *mut vk::Event,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_info.is_null() || p_event.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let id = device.state.lock_state().next_handle();
    match device.sync.insert_event(id) {
        Ok(()) => {
            *p_event = vk::Event::from_raw(id);
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}
unsafe extern "system-unwind" fn vkDestroyEvent(
    device: vk::Device,
    event: vk::Event,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device.sync.remove_event(event.as_raw());
    }
}
unsafe extern "system-unwind" fn vkGetEventStatus(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    device.sync.event_status(event.as_raw())
}
unsafe extern "system-unwind" fn vkSetEvent(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    device
        .sync
        .set_event(event.as_raw())
        .err()
        .unwrap_or(vk::Result::SUCCESS)
}
unsafe extern "system-unwind" fn vkResetEvent(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    device
        .sync
        .reset_event(event.as_raw())
        .err()
        .unwrap_or(vk::Result::SUCCESS)
}
unsafe extern "system-unwind" fn vkCmdSetEvent(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    _stage: vk::PipelineStageFlags,
) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.state == CommandBufferState::Recording {
            cb.ops.push(CommandOp::SetEvent(event.as_raw()));
        }
    }
}
unsafe extern "system-unwind" fn vkCmdResetEvent(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    _stage: vk::PipelineStageFlags,
) {
    if let Some(cb) = command_buffer_from_handle(command_buffer) {
        if cb.state == CommandBufferState::Recording {
            cb.ops.push(CommandOp::ResetEvent(event.as_raw()));
        }
    }
}
unsafe extern "system-unwind" fn vkCmdWaitEvents(
    command_buffer: vk::CommandBuffer,
    count: u32,
    events: *const vk::Event,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    memory_count: u32,
    memory: *const vk::MemoryBarrier<'_>,
    buffer_count: u32,
    buffers: *const vk::BufferMemoryBarrier<'_>,
    image_count: u32,
    images: *const vk::ImageMemoryBarrier<'_>,
) {
    let Some(ids) = raw_handles(count, events) else {
        return;
    };
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording || ids.is_empty() {
        return;
    }
    cb.ops.push(CommandOp::WaitEvents(ids));
    vkCmdPipelineBarrier(
        command_buffer,
        src_stage,
        dst_stage,
        vk::DependencyFlags::empty(),
        memory_count,
        memory,
        buffer_count,
        buffers,
        image_count,
        images,
    );
}

#[allow(clippy::too_many_arguments)]
fn execute_copy_query_pool_results(
    state: &mut DeviceState,
    pool_id: u64,
    first: u32,
    count: u32,
    dst_buffer: u64,
    dst_offset: u64,
    stride: u64,
    flags: vk::QueryResultFlags,
) -> Result<(), vk::Result> {
    if count == 0 {
        return Ok(());
    }
    let Some(layout) = crate::query_pool::QueryResultLayout::new(count as usize, stride, flags)
    else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    let req_bytes = layout.required_bytes();
    flush_hazards_for_cpu(state, true)?;
    let buffer = state.buffers.get(&dst_buffer).ok_or(vk::Result::ERROR_UNKNOWN)?;
    let bound = buffer.memory.ok_or(vk::Result::ERROR_UNKNOWN)?;
    let end = dst_offset
        .checked_add(req_bytes as u64)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    if end > buffer.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let mem_offset = bound
        .offset
        .checked_add(dst_offset)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let mem_end = mem_offset
        .checked_add(req_bytes as u64)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    let memory = state
        .memories
        .get(&bound.memory)
        .ok_or(vk::Result::ERROR_UNKNOWN)?;
    if mem_end > memory.size {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    let Some(qp) = state.query_pools.get(&pool_id) else {
        return Err(vk::Result::ERROR_UNKNOWN);
    };
    // Write directly into the destination buffer so unavailable result slots
    // (when PARTIAL is unset) and inter-stride padding keep their prior bytes.
    let mapped = map_gem(&memory.gem, MSM_PREP_READ | MSM_PREP_WRITE)?;
    let res = unsafe {
        let dst = std::slice::from_raw_parts_mut(
            mapped.as_ptr().add(mem_offset as usize),
            req_bytes,
        );
        qp.write_results(first, count, stride, flags, dst)
    };
    finish_gem_map(&memory.gem, mapped);
    if res != vk::Result::SUCCESS && res != vk::Result::NOT_READY {
        return Err(res);
    }
    Ok(())
}

// Basic OCCLUSION queries use hardware ZPASS_DONE snapshots accumulated per
// draw. An application can create a TIMESTAMP pool, but not write to it, because
// timestampValidBits is 0. PIPELINE_STATISTICS is not supported.
unsafe extern "system-unwind" fn vkCreateQueryPool(
    device: vk::Device,
    p_info: *const vk::QueryPoolCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    p_pool: *mut vk::QueryPool,
) -> vk::Result {
    if !p_pool.is_null() {
        *p_pool = vk::QueryPool::null();
    }
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_info.is_null() || p_pool.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = &*p_info;
    let qp = match crate::query_pool::QueryPool::new(info.query_type, info.query_count) {
        Ok(qp) => qp,
        Err(result) => return result,
    };
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    state.query_pools.insert(id, qp);
    *p_pool = vk::QueryPool::from_raw(id);
    vk::Result::SUCCESS
}
unsafe extern "system-unwind" fn vkDestroyQueryPool(
    device: vk::Device,
    pool: vk::QueryPool,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(device) = device_from_handle(device) else {
        return;
    };
    let mut state = device.state.lock_state();
    let id = pool.as_raw();
    state.query_pools.remove(&id);
    if matches!(state.active_occlusion_query, Some((active_pool, _, _)) if active_pool == id) {
        state.active_occlusion_query = None;
    }
}
unsafe extern "system-unwind" fn vkGetQueryPoolResults(
    device: vk::Device,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
    data_size: usize,
    p_data: *mut std::ffi::c_void,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_data.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let output = std::slice::from_raw_parts_mut(p_data.cast::<u8>(), data_size);
    let wait = flags.contains(vk::QueryResultFlags::WAIT);
    let mut generation = if wait { device.executor.generation() } else { 0 };
    loop {
        let state = device.state.lock_state();
        if state.is_device_lost() {
            return vk::Result::ERROR_DEVICE_LOST;
        }
        let Some(qp) = state.query_pools.get(&pool.as_raw()) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let result = qp.write_results(first, count, stride, flags, output);
        if !wait || result != vk::Result::NOT_READY {
            return result;
        }
        drop(state);
        // A deferred command buffer may complete this query and then wait
        // on a later host event. Wait for progress, rather than queue idle.
        match device.executor.wait_for_progress(generation) {
            Some(next) => generation = next,
            None => return result,
        }
    }
}
unsafe extern "system-unwind" fn vkResetQueryPool(
    device: vk::Device,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
) {
    if count == 0 {
        return;
    }
    let Some(device) = device_from_handle(device) else {
        return;
    };
    let mut state = device.state.lock_state();
    if let Some(qp) = state.query_pools.get_mut(&pool.as_raw()) {
        let _ = qp.reset(first, count);
    }
}
unsafe extern "system-unwind" fn vkCmdResetQueryPool(
    command_buffer: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    cb.ops.push(CommandOp::ResetQueryPool {
        pool: pool.as_raw(),
        first,
        count,
    });
}
unsafe extern "system-unwind" fn vkCmdBeginQuery(
    command_buffer: vk::CommandBuffer,
    pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    cb.ops.push(CommandOp::BeginQuery {
        pool: pool.as_raw(),
        query,
        _flags: flags,
    });
}
unsafe extern "system-unwind" fn vkCmdEndQuery(
    command_buffer: vk::CommandBuffer,
    pool: vk::QueryPool,
    query: u32,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    let pool = pool.as_raw();
    cb.ops.push(CommandOp::EndQuery { pool, query });
    // With multiview a query uses one index for each view. The first one has
    // the total, which Vulkan allows, and the others are 0.
    for query in (query + 1..).take(views_of(cb.render_view_mask).count() - 1) {
        cb.ops.push(CommandOp::BeginQuery { pool, query, _flags: vk::QueryControlFlags::empty() });
        cb.ops.push(CommandOp::EndQuery { pool, query });
    }
}
unsafe extern "system-unwind" fn vkCmdWriteTimestamp(
    _cb: vk::CommandBuffer,
    _stage: vk::PipelineStageFlags,
    _pool: vk::QueryPool,
    _query: u32,
) {
}
unsafe extern "system-unwind" fn vkCmdCopyQueryPoolResults(
    command_buffer: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    if cb.state != CommandBufferState::Recording {
        return;
    }
    cb.ops.push(CommandOp::CopyQueryPoolResults {
        pool: pool.as_raw(),
        first,
        count,
        dst_buffer: buffer.as_raw(),
        dst_offset: offset,
        stride,
        flags,
    });
}

unsafe extern "system-unwind" fn vkCreateDescriptorUpdateTemplate(
    device: vk::Device,
    p_info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    _allocator: *const vk::AllocationCallbacks<'_>,
    p_template: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    let Some(device) = device_from_handle(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(info) = p_info.as_ref() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if p_template.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let template = match DescriptorUpdateTemplate::from_create_info(info) {
        Ok(template) => template,
        Err(result) => return result,
    };
    let mut state = device.state.lock_state();
    let id = state.next_handle();
    match state.descriptor_templates.insert(id, template) {
        Ok(()) => {
            *p_template = vk::DescriptorUpdateTemplate::from_raw(id);
            vk::Result::SUCCESS
        }
        Err(result) => result,
    }
}
unsafe extern "system-unwind" fn vkDestroyDescriptorUpdateTemplate(
    device: vk::Device,
    template: vk::DescriptorUpdateTemplate,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    if let Some(device) = device_from_handle(device) {
        device
            .state
            .lock_state()
            .descriptor_templates
            .remove(template.as_raw());
    }
}
fn template_writes(
    target: vk::DescriptorSet,
    decoded: &[DecodedDescriptorWrite],
) -> Vec<vk::WriteDescriptorSet<'_>> {
    decoded
        .iter()
        .map(|entry| {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(target)
                .dst_binding(entry.dst_binding)
                .dst_array_element(entry.dst_array_element)
                .descriptor_type(entry.descriptor_type);
            match &entry.payload {
                DecodedDescriptorPayload::Buffer(infos) => write.buffer_info(infos),
                DecodedDescriptorPayload::Image(infos) => write.image_info(infos),
                DecodedDescriptorPayload::Texel(views) => write.texel_buffer_view(views),
            }
        })
        .collect()
}
unsafe extern "system-unwind" fn vkUpdateDescriptorSetWithTemplate(
    device: vk::Device,
    set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    data: *const std::ffi::c_void,
) {
    let Some(dev) = device_from_handle(device) else {
        return;
    };
    let decoded = {
        let state = dev.state.lock_state();
        let Some(template) = state.descriptor_templates.get(template.as_raw()) else {
            return;
        };
        if template.template_type() != vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET {
            return;
        }
        match template.expand_raw(data) {
            Ok(decoded) => decoded,
            Err(_) => return,
        }
    };
    let writes = template_writes(set, &decoded);
    vkUpdateDescriptorSets(
        device,
        writes.len() as u32,
        writes.as_ptr(),
        0,
        std::ptr::null(),
    );
}
unsafe extern "system-unwind" fn vkCmdPushDescriptorSetWithTemplateKHR(
    command_buffer: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    data: *const std::ffi::c_void,
) {
    let Some(cb) = command_buffer_from_handle(command_buffer) else {
        return;
    };
    let Some(device) = cb.device.as_ref() else {
        return;
    };
    let (point, decoded) = {
        let state = device.state.lock_state();
        let Some(template) = state.descriptor_templates.get(template.as_raw()) else {
            return;
        };
        if template.template_type() != vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR {
            return;
        }
        let decoded = match template.expand_raw(data) {
            Ok(decoded) => decoded,
            Err(_) => return,
        };
        (template.pipeline_bind_point(), decoded)
    };
    let writes = template_writes(vk::DescriptorSet::null(), &decoded);
    vkCmdPushDescriptorSetKHR(
        command_buffer,
        point,
        layout,
        set,
        writes.len() as u32,
        writes.as_ptr(),
    );
}
// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

fn lookup_proc(name: &CStr) -> Option<Guarded> {
    macro_rules! fp {
        ($f:ident($($a:tt),*)) => {
            fp!(stringify!($f), $f($($a),*))
        };
        ($name:expr, $f:ident($($a:tt),*)) => {
            Some(guarded!($name, $f, unsafe extern "system-unwind" fn($($a),*) -> _))
        };
    }
    match name.to_bytes() {
        b"vkGetInstanceProcAddr" => fp!("vkGetInstanceProcAddr", instance_proc_addr(_, _)),
        b"vkGetDeviceProcAddr" => fp!("vkGetDeviceProcAddr", device_proc_addr(_, _)),
        b"vkCreateInstance" => fp!(vkCreateInstance(_, _, _)),
        b"vkDestroyInstance" => fp!(vkDestroyInstance(_, _)),
        b"vkEnumerateInstanceExtensionProperties" => fp!(vkEnumerateInstanceExtensionProperties(_, _, _)),
        b"vkEnumerateInstanceVersion" => fp!(vkEnumerateInstanceVersion(_)),
        b"vkEnumerateInstanceLayerProperties" => fp!(vkEnumerateInstanceLayerProperties(_, _)),
        b"vkEnumeratePhysicalDevices" => fp!(vkEnumeratePhysicalDevices(_, _, _)),
        b"vkEnumeratePhysicalDeviceGroups" => fp!(vkEnumeratePhysicalDeviceGroups(_, _, _)),
        b"vkGetPhysicalDeviceProperties" => fp!(vkGetPhysicalDeviceProperties(_, _)),
        b"vkGetPhysicalDeviceProperties2" => fp!(vkGetPhysicalDeviceProperties2(_, _)),
        b"vkGetPhysicalDeviceProperties2KHR" => fp!(vkGetPhysicalDeviceProperties2KHR(_, _)),
        b"vkGetPhysicalDeviceFeatures" => fp!(vkGetPhysicalDeviceFeatures(_, _)),
        b"vkGetPhysicalDeviceFeatures2" => fp!(vkGetPhysicalDeviceFeatures2(_, _)),
        b"vkGetPhysicalDeviceFeatures2KHR" => fp!(vkGetPhysicalDeviceFeatures2KHR(_, _)),
        b"vkGetPhysicalDeviceQueueFamilyProperties" => fp!(vkGetPhysicalDeviceQueueFamilyProperties(_, _, _)),
        b"vkGetPhysicalDeviceQueueFamilyProperties2" => fp!(vkGetPhysicalDeviceQueueFamilyProperties2(_, _, _)),
        b"vkGetPhysicalDeviceQueueFamilyProperties2KHR" => fp!(vkGetPhysicalDeviceQueueFamilyProperties2KHR(_, _, _)),
        b"vkGetPhysicalDeviceMemoryProperties" => fp!(vkGetPhysicalDeviceMemoryProperties(_, _)),
        b"vkGetPhysicalDeviceMemoryProperties2" => fp!(vkGetPhysicalDeviceMemoryProperties2(_, _)),
        b"vkGetPhysicalDeviceMemoryProperties2KHR" => fp!(vkGetPhysicalDeviceMemoryProperties2KHR(_, _)),
        b"vkGetPhysicalDeviceFormatProperties" => fp!(vkGetPhysicalDeviceFormatProperties(_, _, _)),
        b"vkGetPhysicalDeviceImageFormatProperties" => fp!(vkGetPhysicalDeviceImageFormatProperties(_, _, _, _, _, _, _)),
        b"vkEnumerateDeviceLayerProperties" => fp!(vkEnumerateDeviceLayerProperties(_, _, _)),
        b"vkGetPhysicalDeviceSparseImageFormatProperties" => fp!(vkGetPhysicalDeviceSparseImageFormatProperties(_, _, _, _, _, _, _, _)),
        b"vkGetPhysicalDeviceSparseImageFormatProperties2" => fp!(vkGetPhysicalDeviceSparseImageFormatProperties2(_, _, _, _)),
        b"vkGetPhysicalDeviceSparseImageFormatProperties2KHR" => fp!(vkGetPhysicalDeviceSparseImageFormatProperties2KHR(_, _, _, _)),
        b"vkGetPhysicalDeviceFormatProperties2" => fp!(vkGetPhysicalDeviceFormatProperties2(_, _, _)),
        b"vkGetPhysicalDeviceFormatProperties2KHR" => fp!(vkGetPhysicalDeviceFormatProperties2KHR(_, _, _)),
        b"vkGetPhysicalDeviceImageFormatProperties2" => fp!(vkGetPhysicalDeviceImageFormatProperties2(_, _, _)),
        b"vkGetPhysicalDeviceImageFormatProperties2KHR" => fp!(vkGetPhysicalDeviceImageFormatProperties2KHR(_, _, _)),
        b"vkEnumerateDeviceExtensionProperties" => fp!(vkEnumerateDeviceExtensionProperties(_, _, _, _)),
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => fp!(vkGetPhysicalDeviceSurfaceSupportKHR(_, _, _, _)),
        b"vkGetPhysicalDeviceWaylandPresentationSupportKHR" => {
            fp!(vkGetPhysicalDeviceWaylandPresentationSupportKHR(_, _, _))
        }
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => {
            fp!(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(_, _, _))
        }
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => fp!(vkGetPhysicalDeviceSurfaceFormatsKHR(_, _, _, _)),
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => {
            fp!(vkGetPhysicalDeviceSurfacePresentModesKHR(_, _, _, _))
        }
        b"vkCreateWaylandSurfaceKHR" => fp!(vkCreateWaylandSurfaceKHR(_, _, _, _)),
        b"vkDestroySurfaceKHR" => fp!(vkDestroySurfaceKHR(_, _, _)),
        b"vkCreateSwapchainKHR" => fp!(vkCreateSwapchainKHR(_, _, _, _)),
        b"vkDestroySwapchainKHR" => fp!(vkDestroySwapchainKHR(_, _, _)),
        b"vkGetSwapchainImagesKHR" => fp!(vkGetSwapchainImagesKHR(_, _, _, _)),
        b"vkAcquireNextImageKHR" => fp!(vkAcquireNextImageKHR(_, _, _, _, _, _)),
        b"vkQueuePresentKHR" => fp!(vkQueuePresentKHR(_, _)),
        b"vkGetDeviceGroupPresentCapabilitiesKHR" => fp!(vkGetDeviceGroupPresentCapabilitiesKHR(_, _)),
        b"vkGetDeviceGroupSurfacePresentModesKHR" => fp!(vkGetDeviceGroupSurfacePresentModesKHR(_, _, _)),
        b"vkGetPhysicalDevicePresentRectanglesKHR" => fp!(vkGetPhysicalDevicePresentRectanglesKHR(_, _, _, _)),
        b"vkAcquireNextImage2KHR" => fp!(vkAcquireNextImage2KHR(_, _, _)),
        b"vkCreateDevice" => fp!(vkCreateDevice(_, _, _, _)),
        b"vkDestroyDevice" => fp!(vkDestroyDevice(_, _)),
        b"vkGetDeviceQueue" => fp!(vkGetDeviceQueue(_, _, _, _)),
        b"vkGetDeviceQueue2" => fp!(vkGetDeviceQueue2(_, _, _)),
        b"vkDeviceWaitIdle" => fp!(vkDeviceWaitIdle(_)),
        b"vkCreateBuffer" => fp!(vkCreateBuffer(_, _, _, _)),
        b"vkDestroyBuffer" => fp!(vkDestroyBuffer(_, _, _)),
        b"vkCreateBufferView" => fp!(vkCreateBufferView(_, _, _, _)),
        b"vkDestroyBufferView" => fp!(vkDestroyBufferView(_, _, _)),
        b"vkGetBufferMemoryRequirements" => fp!(vkGetBufferMemoryRequirements(_, _, _)),
        b"vkGetBufferMemoryRequirements2" => fp!(vkGetBufferMemoryRequirements2(_, _, _)),
        b"vkAllocateMemory" => fp!(vkAllocateMemory(_, _, _, _)),
        b"vkFreeMemory" => fp!(vkFreeMemory(_, _, _)),
        b"vkMapMemory" => fp!(vkMapMemory(_, _, _, _, _, _)),
        b"vkUnmapMemory" => fp!(vkUnmapMemory(_, _)),
        b"vkBindBufferMemory" => fp!(vkBindBufferMemory(_, _, _, _)),
        b"vkBindBufferMemory2" => fp!(vkBindBufferMemory2(_, _, _)),
        b"vkFlushMappedMemoryRanges" => fp!(vkFlushMappedMemoryRanges(_, _, _)),
        b"vkInvalidateMappedMemoryRanges" => fp!(vkInvalidateMappedMemoryRanges(_, _, _)),
        b"vkCreateSampler" => fp!(vkCreateSampler(_, _, _, _)),
        b"vkDestroySampler" => fp!(vkDestroySampler(_, _, _)),
        b"vkCreateShaderModule" => fp!(vkCreateShaderModule(_, _, _, _)),
        b"vkDestroyShaderModule" => fp!(vkDestroyShaderModule(_, _, _)),
        b"vkCreateDescriptorSetLayout" => fp!(vkCreateDescriptorSetLayout(_, _, _, _)),
        b"vkGetDescriptorSetLayoutSupport" => fp!(vkGetDescriptorSetLayoutSupport(_, _, _)),
        b"vkDestroyDescriptorSetLayout" => fp!(vkDestroyDescriptorSetLayout(_, _, _)),
        b"vkCreatePipelineLayout" => fp!(vkCreatePipelineLayout(_, _, _, _)),
        b"vkDestroyPipelineLayout" => fp!(vkDestroyPipelineLayout(_, _, _)),
        b"vkCreateComputePipelines" => fp!(vkCreateComputePipelines(_, _, _, _, _, _)),
        b"vkCreateGraphicsPipelines" => fp!(vkCreateGraphicsPipelines(_, _, _, _, _, _)),
        b"vkCmdExecuteCommands" => fp!(vkCmdExecuteCommands(_, _, _)),
        b"vkCmdBindVertexBuffers" => fp!(vkCmdBindVertexBuffers(_, _, _, _, _)),
        b"vkCmdBindIndexBuffer" => fp!(vkCmdBindIndexBuffer(_, _, _, _)),
        b"vkCmdDraw" => fp!(vkCmdDraw(_, _, _, _, _)),
        b"vkCmdDrawIndexed" => fp!(vkCmdDrawIndexed(_, _, _, _, _, _)),
        b"vkCmdSetViewport" => fp!(vkCmdSetViewport(_, _, _, _)),
        b"vkCmdSetScissor" => fp!(vkCmdSetScissor(_, _, _, _)),
        b"vkCmdSetBlendConstants" => fp!(vkCmdSetBlendConstants(_, _)),
        b"vkCmdSetStencilReference" => fp!(vkCmdSetStencilReference(_, _, _)),
        b"vkCmdSetLineWidth" => fp!(vkCmdSetLineWidth(_, _)),
        b"vkCmdSetDepthBias" => fp!(vkCmdSetDepthBias(_, _, _, _)),
        b"vkCmdSetDepthBounds" => fp!(vkCmdSetDepthBounds(_, _, _)),
        b"vkCmdSetStencilCompareMask" => fp!(vkCmdSetStencilCompareMask(_, _, _)),
        b"vkCmdSetStencilWriteMask" => fp!(vkCmdSetStencilWriteMask(_, _, _)),
        b"vkCmdPushConstants" => fp!(vkCmdPushConstants(_, _, _, _, _, _)),
        b"vkDestroyPipeline" => fp!(vkDestroyPipeline(_, _, _)),
        b"vkCreateDescriptorPool" => fp!(vkCreateDescriptorPool(_, _, _, _)),
        b"vkDestroyDescriptorPool" => fp!(vkDestroyDescriptorPool(_, _, _)),
        b"vkResetDescriptorPool" => fp!(vkResetDescriptorPool(_, _, _)),
        b"vkAllocateDescriptorSets" => fp!(vkAllocateDescriptorSets(_, _, _)),
        b"vkFreeDescriptorSets" => fp!(vkFreeDescriptorSets(_, _, _, _)),
        b"vkUpdateDescriptorSets" => fp!(vkUpdateDescriptorSets(_, _, _, _, _)),
        b"vkCreateCommandPool" => fp!(vkCreateCommandPool(_, _, _, _)),
        b"vkDestroyCommandPool" => fp!(vkDestroyCommandPool(_, _, _)),
        b"vkResetCommandPool" => fp!(vkResetCommandPool(_, _, _)),
        b"vkAllocateCommandBuffers" => fp!(vkAllocateCommandBuffers(_, _, _)),
        b"vkFreeCommandBuffers" => fp!(vkFreeCommandBuffers(_, _, _, _)),
        b"vkBeginCommandBuffer" => fp!(vkBeginCommandBuffer(_, _)),
        b"vkEndCommandBuffer" => fp!(vkEndCommandBuffer(_)),
        b"vkResetCommandBuffer" => fp!(vkResetCommandBuffer(_, _)),
        b"vkCmdBindPipeline" => fp!(vkCmdBindPipeline(_, _, _)),
        b"vkCmdBindDescriptorSets" => fp!(vkCmdBindDescriptorSets(_, _, _, _, _, _, _, _)),
        b"vkCmdPushDescriptorSetKHR" => fp!(vkCmdPushDescriptorSetKHR(_, _, _, _, _, _)),
        b"vkCmdDispatch" => fp!(vkCmdDispatch(_, _, _, _)),
        b"vkCmdDispatchBase" => fp!(vkCmdDispatchBase(_, _, _, _, _, _, _)),
        b"vkCmdDispatchIndirect" => fp!(vkCmdDispatchIndirect(_, _, _)),
        b"vkCmdDrawIndirect" => fp!(vkCmdDrawIndirect(_, _, _, _, _)),
        b"vkCmdDrawIndexedIndirect" => fp!(vkCmdDrawIndexedIndirect(_, _, _, _, _)),
        b"vkCmdDrawIndirectCount" => fp!(vkCmdDrawIndirectCount(_, _, _, _, _, _, _)),
        b"vkCmdDrawIndexedIndirectCount" => fp!(vkCmdDrawIndexedIndirectCount(_, _, _, _, _, _, _)),
        b"vkCmdDrawIndexedIndirectCountKHR" => fp!(vkCmdDrawIndexedIndirectCount(_, _, _, _, _, _, _)),
        b"vkCmdDrawIndirectCountKHR" => fp!(vkCmdDrawIndirectCount(_, _, _, _, _, _, _)),
        b"vkCmdFillBuffer" => fp!(vkCmdFillBuffer(_, _, _, _, _)),
        b"vkCmdCopyBuffer" => fp!(vkCmdCopyBuffer(_, _, _, _, _)),
        b"vkCreateImage" => fp!(vkCreateImage(_, _, _, _)),
        b"vkDestroyImage" => fp!(vkDestroyImage(_, _, _)),
        b"vkGetImageMemoryRequirements" => fp!(vkGetImageMemoryRequirements(_, _, _)),
        b"vkGetImageMemoryRequirements2" => fp!(vkGetImageMemoryRequirements2(_, _, _)),
        b"vkGetImageMemoryRequirements2KHR" => fp!(vkGetImageMemoryRequirements2KHR(_, _, _)),
        b"vkBindImageMemory" => fp!(vkBindImageMemory(_, _, _, _)),
        b"vkBindImageMemory2" => fp!(vkBindImageMemory2(_, _, _)),
        b"vkGetImageSubresourceLayout" => fp!(vkGetImageSubresourceLayout(_, _, _, _)),
        b"vkCreateImageView" => fp!(vkCreateImageView(_, _, _, _)),
        b"vkCreateRenderPass" => fp!(vkCreateRenderPass(_, _, _, _)),
        b"vkCreateRenderPass2KHR" => fp!(vkCreateRenderPass2KHR(_, _, _, _)),
        b"vkDestroyRenderPass" => fp!(vkDestroyRenderPass(_, _, _)),
        b"vkCreateFramebuffer" => fp!(vkCreateFramebuffer(_, _, _, _)),
        b"vkDestroyFramebuffer" => fp!(vkDestroyFramebuffer(_, _, _)),
        b"vkCmdBeginRenderPass" => fp!(vkCmdBeginRenderPass(_, _, _)),
        b"vkCmdEndRenderPass" => fp!(vkCmdEndRenderPass(_)),
        b"vkCmdNextSubpass" => fp!(vkCmdNextSubpass(_, _)),
        b"vkCmdBeginRenderPass2KHR" => fp!(vkCmdBeginRenderPass2KHR(_, _, _)),
        b"vkCmdNextSubpass2KHR" => fp!(vkCmdNextSubpass2KHR(_, _, _)),
        b"vkCmdEndRenderPass2KHR" => fp!(vkCmdEndRenderPass2KHR(_, _)),
        b"vkDestroyImageView" => fp!(vkDestroyImageView(_, _, _)),
        b"vkCmdCopyBufferToImage" => fp!(vkCmdCopyBufferToImage(_, _, _, _, _, _)),
        b"vkCmdCopyImage" => fp!(vkCmdCopyImage(_, _, _, _, _, _, _)),
        b"vkCmdCopyImageToBuffer" => fp!(vkCmdCopyImageToBuffer(_, _, _, _, _, _)),
        b"vkCmdClearAttachments" => fp!(vkCmdClearAttachments(_, _, _, _, _)),
        b"vkCmdClearColorImage" => fp!(vkCmdClearColorImage(_, _, _, _, _, _)),
        b"vkCmdClearDepthStencilImage" => fp!(vkCmdClearDepthStencilImage(_, _, _, _, _, _)),
        b"vkCmdResolveImage" => fp!(vkCmdResolveImage(_, _, _, _, _, _, _)),
        b"vkCmdBlitImage" => fp!(vkCmdBlitImage(_, _, _, _, _, _, _, _)),
        b"vkCmdUpdateBuffer" => fp!(vkCmdUpdateBuffer(_, _, _, _, _)),
        b"vkCmdPipelineBarrier" => fp!(vkCmdPipelineBarrier(_, _, _, _, _, _, _, _, _, _)),
        b"vkQueueSubmit" => fp!(vkQueueSubmit(_, _, _, _)),
        b"vkQueueWaitIdle" => fp!(vkQueueWaitIdle(_)),
        b"vkCreateFence" => fp!(vkCreateFence(_, _, _, _)),
        b"vkCreateSemaphore" => fp!(vkCreateSemaphore(_, _, _, _)),
        b"vkDestroySemaphore" => fp!(vkDestroySemaphore(_, _, _)),
        b"vkGetSemaphoreCounterValueKHR" => fp!(vkGetSemaphoreCounterValueKHR(_, _, _)),
        b"vkWaitSemaphoresKHR" => fp!(vkWaitSemaphoresKHR(_, _, _)),
        b"vkSignalSemaphoreKHR" => fp!(vkSignalSemaphoreKHR(_, _)),
        b"vkDestroyFence" => fp!(vkDestroyFence(_, _, _)),
        b"vkResetFences" => fp!(vkResetFences(_, _, _)),
        b"vkWaitForFences" => fp!(vkWaitForFences(_, _, _, _, _)),
        b"vkGetFenceStatus" => fp!(vkGetFenceStatus(_, _)),
        b"vkCreatePipelineCache" => fp!(vkCreatePipelineCache(_, _, _, _)),
        b"vkDestroyPipelineCache" => fp!(vkDestroyPipelineCache(_, _, _)),
        b"vkGetPipelineCacheData" => fp!(vkGetPipelineCacheData(_, _, _, _)),
        b"vkMergePipelineCaches" => fp!(vkMergePipelineCaches(_, _, _, _)),
        b"vkCreateEvent" => fp!(vkCreateEvent(_, _, _, _)),
        b"vkDestroyEvent" => fp!(vkDestroyEvent(_, _, _)),
        b"vkGetEventStatus" => fp!(vkGetEventStatus(_, _)),
        b"vkSetEvent" => fp!(vkSetEvent(_, _)),
        b"vkResetEvent" => fp!(vkResetEvent(_, _)),
        b"vkCmdSetEvent" => fp!(vkCmdSetEvent(_, _, _)),
        b"vkCmdResetEvent" => fp!(vkCmdResetEvent(_, _, _)),
        b"vkCmdWaitEvents" => fp!(vkCmdWaitEvents(_, _, _, _, _, _, _, _, _, _, _)),
        b"vkCreateQueryPool" => fp!(vkCreateQueryPool(_, _, _, _)),
        b"vkDestroyQueryPool" => fp!(vkDestroyQueryPool(_, _, _)),
        b"vkGetQueryPoolResults" => fp!(vkGetQueryPoolResults(_, _, _, _, _, _, _, _)),
        b"vkResetQueryPool" => fp!(vkResetQueryPool(_, _, _, _)),
        b"vkResetQueryPoolEXT" => fp!(vkResetQueryPool(_, _, _, _)),
        b"vkCmdResetQueryPool" => fp!(vkCmdResetQueryPool(_, _, _, _)),
        b"vkCmdBeginQuery" => fp!(vkCmdBeginQuery(_, _, _, _)),
        b"vkCmdEndQuery" => fp!(vkCmdEndQuery(_, _, _)),
        b"vkCmdWriteTimestamp" => fp!(vkCmdWriteTimestamp(_, _, _, _)),
        b"vkCmdCopyQueryPoolResults" => fp!(vkCmdCopyQueryPoolResults(_, _, _, _, _, _, _, _)),
        b"vkCreateDescriptorUpdateTemplate" => fp!(vkCreateDescriptorUpdateTemplate(_, _, _, _)),
        b"vkDestroyDescriptorUpdateTemplate" => fp!(vkDestroyDescriptorUpdateTemplate(_, _, _)),
        b"vkUpdateDescriptorSetWithTemplate" => fp!(vkUpdateDescriptorSetWithTemplate(_, _, _, _)),
        b"vkCmdPushDescriptorSetWithTemplateKHR" => fp!(vkCmdPushDescriptorSetWithTemplateKHR(_, _, _, _, _)),
        bytes => crate::core_queries::lookup_proc(name).or_else(|| {
            let (_, target) = ALIASES.iter().find(|(alias, _)| alias.as_bytes() == bytes)?;
            lookup_proc(&CString::new(*target).ok()?)
        }),
    }
}

unsafe extern "system-unwind" fn instance_proc_addr(
    _instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    lookup_proc(CStr::from_ptr(p_name)).map(Guarded::pointer)
}

#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    _instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    boundary("vkGetInstanceProcAddr", false, _instance, || unsafe {
        instance_proc_addr(_instance, p_name)
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    _instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    boundary("vk_icdGetInstanceProcAddr", false, _instance, || unsafe {
        vkGetInstanceProcAddr(vk::Instance::null(), p_name)
    })
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    boundary("vk_icdGetPhysicalDeviceProcAddr", false, instance, || unsafe {
        vkGetInstanceProcAddr(instance, p_name)
    })
}

unsafe extern "system-unwind" fn device_proc_addr(
    device: vk::Device,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    let name = CStr::from_ptr(p_name);
    if is_instance_command(name) {
        return None;
    }
    // Vulkan requires null for a command of an extension that is not enabled.
    if device_from_handle(device).is_some_and(|device| !command_enabled(name, &device.extensions)) {
        return None;
    }
    lookup_proc(name).map(Guarded::pointer)
}

#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: vk::Device,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    boundary("vkGetDeviceProcAddr", false, device, || unsafe { device_proc_addr(device, p_name) })
}


/// A device without a GPU, to inject panics into the real commands.
#[cfg(any(test, feature = "panic-injection"))]
pub mod testing {
    use super::*;

    /// Destroy it with `vkDestroyDevice`, like any device.
    pub fn device_without_gpu() -> vk::Device {
        new_device_without_gpu(false)
    }

    /// The same, with the `timelineSemaphore` feature.
    pub fn timeline_device_without_gpu() -> vk::Device {
        new_device_without_gpu(true)
    }

    fn new_device_without_gpu(timeline_semaphores: bool) -> vk::Device {
        let msm = MsmDevice::without_gpu();
        let allocator = IovaAllocator::new(msm.info().va_start, msm.info().va_size).unwrap();
        let state = new_device_state(
            msm,
            Arc::new(Mutex::new(allocator)),
            Arc::new(SyncState::default()),
            QueueExecutor::default(),
            None,
            None,
            false,
        );
        new_device(state, Vec::new(), timeline_semaphores)
    }

    /// Panic once, when this thread next runs the command `name`.
    pub fn panic_in(name: &'static str) {
        crate::boundary::inject::arm(name);
    }

    /// Panic once, when this thread next takes a device lock.
    pub fn panic_with_the_lock_held() {
        crate::boundary::inject::arm(crate::boundary::inject::LOCK_HELD);
    }

    /// Make a job of the queue thread panic with the device lock held.
    pub fn panic_on_queue_thread(device: vk::Device) {
        let device = device_from_handle(device).unwrap();
        enqueue_device_work(device, "injected", |state, _| {
            let _state = state.lock_state();
            panic!("injected panic on the queue thread");
        })
        .unwrap();
    }
}

mod render_pass;
mod timeline;
use timeline::{vkGetSemaphoreCounterValueKHR, vkSignalSemaphoreKHR, vkWaitSemaphoresKHR};

#[cfg(test)]
mod tests {
    /// The default settings with these variables.
    fn settings_with(variables: &[(&str, &str)]) -> settings::Settings {
        settings::Settings::read(|name| {
            variables.iter().find(|(variable, _)| *variable == name).map(|(_, value)| value.into())
        })
    }

    #[test]
    fn some_operations_stay_in_the_draw_batch() {
        let on = settings_with(&[]);
        let barrier = CommandOp::Barrier { images: Vec::new(), cache: CacheAction::default() };
        assert!(stays_in_draw_batch(&barrier, &on));
        assert!(!stays_in_draw_batch(&barrier, &settings_with(&[("A5VK_PENDING_BARRIERS", "0")])));
        let clear = CommandOp::ClearAttachmentRects {
            view: None, attachment: 0, aspect: vk::ImageAspectFlags::COLOR, value: [0; 4], rects: Vec::new(),
        };
        assert!(stays_in_draw_batch(&clear, &on));
        assert!(!stays_in_draw_batch(&clear, &settings_with(&[("A5VK_CPU_CLEAR", "1")])));
        // Work on the CPU always ends the batch.
        let fill = CommandOp::FillBuffer { buffer: 1, offset: 0, size: 4, value: 0 };
        assert!(!stays_in_draw_batch(&fill, &on));
    }

    #[test]
    fn a_copy_of_words_stays_in_the_draw_batch() {
        let copy = |sizes: &[u64]| CommandOp::CopyBuffer {
            src: 1, dst: 2,
            regions: sizes.iter().map(|&size| CopyRegion { src_offset: 4, dst_offset: 8, size }).collect(),
        };
        let on = settings_with(&[]);
        assert!(stays_in_draw_batch(&copy(&[4, 65536]), &on));
        assert!(!stays_in_draw_batch(&copy(&[4, 65536]), &settings_with(&[("A5VK_GPU_BUFFER_COPIES", "0")])));
        // The CPU copies all regions if one is not in words.
        assert!(!stays_in_draw_batch(&copy(&[4, 5]), &on));
    }

    #[test]
    fn a_batch_has_one_large_target() {
        let (small, large, other) = ((Some(1), None), (Some(2), Some(9)), (None, Some(9)));
        let mut batch = DrawBatch::default();
        assert!(!batch.ends_before(large));
        batch.enter_target(small, 1024 * 1024);
        assert!(!batch.ends_before(large));
        batch.enter_target(large, 1920 * 1080);
        // More draws into the same target do not add pixels or end the batch.
        batch.enter_target(large, 1920 * 1080);
        assert_eq!(batch.target_pixels, 1024 * 1024 + 1920 * 1080);
        assert!(!batch.ends_before(large));
        assert!(batch.ends_before(small) && batch.ends_before(other));
        batch.forget_targets();
        assert!(!batch.ends_before(small));
    }

    #[test]
    fn a_batch_without_barrier_submits_has_a_draw_limit() {
        assert!(!batch_is_full(0, 100, 1000, MAX_PENDING_BATCH_DRAWS - 1, true));
        assert!(batch_is_full(0, 100, 1000, MAX_PENDING_BATCH_DRAWS, true));
        assert!(!batch_is_full(0, 100, 1000, MAX_PENDING_BATCH_DRAWS, false));
        for pending in [false, true] {
            assert!(!batch_is_full(900, 100, 1000, 1, pending));
            assert!(batch_is_full(901, 100, 1000, 1, pending));
        }
    }

    #[test]
    fn dynamic_graphics_storage_layout_matches_real_shader_lowering() {
        let layout = PipelineLayout {
            set_layouts: vec![Arc::new(DescriptorLayout::from(vec![
                LayoutBinding { binding: 0, ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, count: 1, stages: vk::ShaderStageFlags::VERTEX },
                LayoutBinding { binding: 1, ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, count: 1, stages: vk::ShaderStageFlags::FRAGMENT },
                LayoutBinding { binding: 2, ty: vk::DescriptorType::UNIFORM_BUFFER, count: 1, stages: vk::ShaderStageFlags::FRAGMENT },
            ]))],
            push_ranges: Vec::new(),
        };
        let maps = graphics_binding_maps(&layout, vk::ShaderStageFlags::VERTEX, false, false).unwrap().0;
        assert_eq!(maps.iter().map(|m| (m.binding, m.flat_slot, m.kind)).collect::<Vec<_>>(),
            [(0, 17, 0), (1, 18, 0), (2, 0, 0), (compiler::PUSH_CONSTANT_BINDING, 1, 0)]);
        if settings::get().compiler_lib.is_some() {
            for (stage, source) in [
                (Stage::Vertex, include_bytes!("../../../apps/xp8-vktransfer/src/shaders/buffer_reads.vert.spv").as_slice()),
                (Stage::Fragment, include_bytes!("../../../apps/xp8-vktransfer/src/shaders/buffer_reads.frag.spv").as_slice()),
            ] {
                let shader = compiler::compile_spirv(source, stage, &maps).unwrap();
                assert_eq!(shader.num_ssbos, 0);
                assert!(!shader.has_ssbo);
            }
        }
    }

    #[test]
    fn stage_local_graphics_bindings_reserve_storage_pointer_slots() {
        let vertex = vk::ShaderStageFlags::VERTEX;
        let fragment = vk::ShaderStageFlags::FRAGMENT;
        let mut bindings: Vec<_> = (0..32).map(|binding| LayoutBinding {
            binding, ty: vk::DescriptorType::UNIFORM_BUFFER, count: 1,
            stages: if binding < 16 { vertex } else { fragment },
        }).collect();
        bindings.extend((32..40).map(|binding| LayoutBinding {
            binding, ty: vk::DescriptorType::STORAGE_BUFFER, count: 1,
            stages: if binding % 2 == 0 { vertex } else { fragment },
        }));
        let layout = PipelineLayout {
            set_layouts: vec![Arc::new(DescriptorLayout::from(bindings))],
            push_ranges: vec![vk::PushConstantRange { stage_flags: fragment, offset: 0, size: 16 }],
        };
        let vs = graphics_binding_maps(&layout, vertex, true, false).unwrap().0;
        let fs = graphics_binding_maps(&layout, fragment, true, false).unwrap().0;
        assert_eq!(vs[0].binding, 0);
        assert_eq!(vs[15].flat_slot, 15);
        assert_eq!(fs[0].binding, 16);
        assert_eq!(fs[15].flat_slot, 15);
        assert_eq!(vs[16].binding, 32);
        assert_eq!(fs[16].binding, 33);
        assert_eq!(vs[19].flat_slot, 20);
        assert_eq!(fs[19].flat_slot, 20);
        assert_eq!(fs[19].kind, BindingKind::Ubo as u32);
        assert!(is_push_binding(&fs[20]));
        assert_eq!(fs[20].flat_slot, 16);
        // The vertex stage has it only for the sizes of its storage buffers.
        assert!(is_push_binding(&vs[20]));
        assert_eq!(vs[20].flat_slot, 16);
        assert_eq!(vs.len(), 21);
        assert!(graphics_binding_maps(&layout, vertex, false, false).is_err());
        let mut excessive = layout.clone();
        Arc::make_mut(&mut excessive.set_layouts[0]).bindings.push(LayoutBinding {
            binding: 40, ty: vk::DescriptorType::UNIFORM_BUFFER, count: 1, stages: fragment,
        });
        assert!(graphics_binding_maps(&excessive, fragment, true, false).is_err());
        let mut excessive = layout.clone();
        Arc::make_mut(&mut excessive.set_layouts[0]).bindings.extend((40..45).map(|binding| LayoutBinding {
            binding, ty: vk::DescriptorType::STORAGE_BUFFER, count: 1, stages: fragment,
        }));
        assert!(graphics_binding_maps(&excessive, fragment, true, false).is_err());
    }

    /// One set with `count` descriptors of a type for each of the three stages.
    fn layout_with_each_stage(ty: vk::DescriptorType, count: u32) -> PipelineLayout {
        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::COMPUTE];
        let bindings: Vec<_> = (0..3 * count)
            .map(|binding| LayoutBinding { binding, ty, count: 1, stages: stages[(binding / count) as usize] })
            .collect();
        PipelineLayout { set_layouts: vec![Arc::new(DescriptorLayout::from(bindings))], push_ranges: Vec::new() }
    }

    #[test]
    fn each_array_element_has_its_slot() {
        let all = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        let binding = |binding, ty, count| LayoutBinding { binding, ty, count, stages: all };
        let layout = PipelineLayout {
            set_layouts: vec![Arc::new(DescriptorLayout::from(vec![
                binding(0, vk::DescriptorType::SAMPLER, 2),
                binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 3),
                binding(2, vk::DescriptorType::SAMPLED_IMAGE, 2),
                binding(3, vk::DescriptorType::UNIFORM_BUFFER, 2),
            ]))],
            push_ranges: vec![vk::PushConstantRange { stage_flags: all, offset: 0, size: 16 }],
        };
        for (maps, descriptors) in [
            graphics_binding_maps(&layout, vk::ShaderStageFlags::FRAGMENT, true, false).unwrap(),
            compute_binding_maps(&layout, true).unwrap(),
        ] {
            assert_eq!(maps.iter().map(|m| (m.flat_slot, m.sampler_slot)).collect::<Vec<_>>(),
                [(0, 0), (0, 2), (3, 0), (0, 0), (2, 0)]);
            let slots: Vec<_> = descriptors.iter().filter(|d| d.map.binding == 1 && d.map.set == 0)
                .map(|d| (d.array_element, d.map.flat_slot, d.map.sampler_slot)).collect();
            assert_eq!(slots, [(0, 0, 2), (1, 1, 3), (2, 2, 4)]);
            assert_eq!(descriptors.len(), 2 + 3 + 2 + 2 + 1);
        }
    }

    #[test]
    fn a_buffer_needs_at_least_its_own_size() {
        for (size, needed) in [
            (1, Some(4096)), (4096, Some(4096)), (4097, Some(4160)),
            (u64::MAX - 63, Some(u64::MAX - 63)), (u64::MAX - 62, None), (u64::MAX, None),
        ] {
            assert_eq!(buffer_memory_size(size), needed, "size {size}");
        }
    }

    #[test]
    fn a_set_can_reach_each_descriptor_limit_and_not_pass_it() {
        let l = physical_limits();
        for (ty, per_stage, per_set) in [
            (vk::DescriptorType::UNIFORM_BUFFER, l.max_per_stage_descriptor_uniform_buffers, l.max_descriptor_set_uniform_buffers),
            (vk::DescriptorType::STORAGE_BUFFER, l.max_per_stage_descriptor_storage_buffers, l.max_descriptor_set_storage_buffers),
            (vk::DescriptorType::SAMPLED_IMAGE, l.max_per_stage_descriptor_sampled_images, l.max_descriptor_set_sampled_images),
            (vk::DescriptorType::SAMPLER, l.max_per_stage_descriptor_samplers, l.max_descriptor_set_samplers),
        ] {
            assert_eq!(per_set, 3 * per_stage);
            let full = layout_with_each_stage(ty, per_stage);
            let over = layout_with_each_stage(ty, per_stage + 1);
            for stage in [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT] {
                let maps = graphics_binding_maps(&full, stage, true, false).unwrap().0;
                assert_eq!(maps.iter().filter(|map| !is_push_binding(map)).count() as u32, per_stage);
                // The push constant UBO also has the sizes of storage buffers.
                assert_eq!(maps.iter().any(is_push_binding), ty == vk::DescriptorType::STORAGE_BUFFER);
                assert!(graphics_binding_maps(&over, stage, true, false).is_err());
            }
            assert_eq!(compute_binding_maps(&full, true).unwrap().0.len() as u32, per_stage);
            assert!(compute_binding_maps(&over, true).is_err());
        }
        let images = l.max_per_stage_descriptor_storage_images;
        assert_eq!(l.max_descriptor_set_storage_images, 3 * images);
        let storage = vk::DescriptorType::STORAGE_IMAGE;
        assert!(compute_binding_maps(&layout_with_each_stage(storage, images), true).is_ok());
        assert!(compute_binding_maps(&layout_with_each_stage(storage, images + 1), true).is_err());
        // Graphics stages read them, and also storage texel buffers, as textures.
        for ty in [storage, vk::DescriptorType::STORAGE_TEXEL_BUFFER] {
            let (maps, _) = graphics_binding_maps(&layout_with_each_stage(ty, images), vk::ShaderStageFlags::FRAGMENT, true, false).unwrap();
            assert_eq!(maps.len() as u32, images);
            assert!(maps.iter().all(|map| map.kind == BindingKind::StorageImage as u32));
        }
        // The three kinds share the 16 textures of a graphics stage.
        let fragment = vk::ShaderStageFlags::FRAGMENT;
        let binding = |binding, ty, count| LayoutBinding { binding, ty, count, stages: fragment };
        let layout = |sampled| PipelineLayout {
            set_layouts: vec![Arc::new(DescriptorLayout::from(vec![
                binding(0, vk::DescriptorType::SAMPLED_IMAGE, sampled),
                binding(1, storage, 4),
                binding(2, vk::DescriptorType::INPUT_ATTACHMENT, 4),
            ]))],
            push_ranges: Vec::new(),
        };
        let (maps, _) = graphics_binding_maps(&layout(8), fragment, true, false).unwrap();
        assert_eq!(maps.iter().map(|map| map.flat_slot).collect::<Vec<_>>(), [0, 8, 12]);
        assert!(graphics_binding_maps(&layout(9), fragment, true, false).is_err());
    }

    #[test]
    fn wgpu_gets_the_buffers_and_attachments_that_bevy_needs() {
        // wgpu takes half of a per-set limit for each stage. It lowers the
        // values if their sum passes the combined limits.
        let l = physical_limits();
        let uniform = l.max_per_stage_descriptor_uniform_buffers.min(l.max_descriptor_set_uniform_buffers / 2);
        let storage = l.max_per_stage_descriptor_storage_buffers.min(l.max_descriptor_set_storage_buffers / 2);
        let images = l.max_per_stage_descriptor_storage_images.min(l.max_descriptor_set_storage_images / 2);
        let textures = l.max_per_stage_descriptor_sampled_images.min(l.max_descriptor_set_sampled_images / 2);
        assert!(uniform >= 9 && storage >= 7 && l.max_color_attachments == 4);
        assert!(images + storage + l.max_color_attachments <= l.max_fragment_combined_output_resources);
        assert!(textures + uniform + images + storage + l.max_color_attachments <= l.max_per_stage_resources);
    }

    #[test]
    fn stage_local_texture_slots_are_independent_and_bounded() {
        let vertex = vk::ShaderStageFlags::VERTEX;
        let fragment = vk::ShaderStageFlags::FRAGMENT;
        let bindings: Vec<_> = (0..32).map(|binding| LayoutBinding {
            binding, ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, count: 1,
            stages: if binding < 16 { vertex } else { fragment },
        }).collect();
        let mut layout = PipelineLayout {
            set_layouts: vec![Arc::new(DescriptorLayout::from(bindings))],
            push_ranges: Vec::new(),
        };
        let vs = graphics_binding_maps(&layout, vertex, true, false).unwrap().0;
        let fs = graphics_binding_maps(&layout, fragment, true, false).unwrap().0;
        assert_eq!(vs[15].flat_slot, 15);
        assert_eq!(fs[0].flat_slot, 0);
        assert_eq!(fs[15].sampler_slot, 15);
        Arc::make_mut(&mut layout.set_layouts[0]).bindings.push(LayoutBinding {
            binding: 32, ty: vk::DescriptorType::SAMPLER, count: 1, stages: vertex,
        });
        assert!(graphics_binding_maps(&layout, vertex, true, false).is_err());
    }

    #[test]
    fn the_textures_of_compute_storage_images_are_bounded() {
        let mut images = compiler::StorageImageState { texture_mask: 0b11, ..Default::default() };
        images.texture_slots[..2].copy_from_slice(&[14, 15]);
        assert!(image_textures_fit(&images));
        images.texture_slots[1] = 16;
        assert!(!image_textures_fit(&images));
        // Only the images in the mask use a texture.
        images.texture_mask = 0b01;
        assert!(image_textures_fit(&images));
    }

    #[test]
    fn pointer_only_ubo_retains_memory_residency() {
        let resolved = [(2, ResolvedBuffer {
            memory_id: 42, memory_offset: 64, gpu_addr: 0x1234_0040, size: 32,
        })];
        let (pointers, memory_ids) = ubo_pointer_table(
            4, Some((0, 0x2000)), Some((1, 0x3000)), &resolved,
        );
        assert_eq!(pointers, [0x2000, 0x3000, 0x1234_0040, 0]);
        assert_eq!(memory_ids, [42]);
    }

    #[test]
    fn the_compiler_reads_the_push_ubo_with_the_same_layout() {
        let header = include_str!("../../../graphics/a5vk/compiler-shim/a5vk_compiler.h");
        let value = |name: &str| header.lines()
            .find_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("{name}"));
        assert_eq!(value("A5VK_PUSH_CONSTANT_BYTES"), PUSH_CONSTANT_BYTES.to_string());
        assert_eq!(value("A5VK_GRAPHICS_SSBO_COUNT"), STAGE_SSBOS.to_string());
        assert_eq!(value("A5VK_VIEW_INDEX_OFFSET"), "(A5VK_PUSH_CONSTANT_BYTES + 4 * A5VK_GRAPHICS_SSBO_COUNT)");
        assert_eq!(VIEW_INDEX_OFFSET, 160);
    }

    #[test]
    fn push_constants_snapshot_per_stage_and_pad_ubo_uploads() {
        let mut constants = Arc::new(PushConstants::default());
        Arc::make_mut(&mut constants).write(vk::ShaderStageFlags::VERTEX, 4, &[1, 2, 3, 4]);
        let first_draw = constants.clone();
        Arc::make_mut(&mut constants).write(vk::ShaderStageFlags::VERTEX, 4, &[5, 6, 7, 8]);
        Arc::make_mut(&mut constants).write(vk::ShaderStageFlags::FRAGMENT, 4, &[9, 10, 11, 12]);
        assert_eq!(&first_draw.bytes[Stage::Vertex as usize][4..8], &[1, 2, 3, 4]);
        assert_eq!(&constants.bytes[Stage::Vertex as usize][4..8], &[5, 6, 7, 8]);
        assert_eq!(&constants.bytes[Stage::Fragment as usize][4..8], &[9, 10, 11, 12]);
        let push = PushUbo { slot: 0, bytes: push_ubo_bytes(Some(&constants), Stage::Fragment, &[7, 64], 5), backing: None };
        let upload = push.upload(&compiler::UboRange {
            block: 0, start_bytes: 4, size_bytes: 16, offset_bytes: 32,
        });
        assert_eq!(upload.dst_offset_vec4, 2);
        assert_eq!(upload.data, UboData::Words(vec![u32::from_le_bytes([9,10,11,12]), 0, 0, 0]));
        // The sizes of the storage buffers follow the push constants.
        let sizes = push.upload(&compiler::UboRange {
            block: 0, start_bytes: PUSH_CONSTANT_BYTES as u32, size_bytes: 16, offset_bytes: 0,
        });
        assert_eq!(sizes.data, UboData::Words(vec![7, 64, 0, 0]));
    }

    #[test]
    fn attributes_after_the_end_of_their_buffer_read_zeros() {
        let attribute = |location, binding, offset| VertexAttribute {
            location, binding, format: VertexFormat::R32G32Sfloat, offset,
        };
        let buffer = |binding, size| BoundVertexBuffer { binding, addr: 0x1000, size, stride: 16, instanced: false };
        let attributes = [attribute(0, 0, 8), attribute(1, 1, 8), attribute(2, 1, 4)];
        let mut buffers = vec![buffer(0, 64), buffer(1, 64)];
        assert!(redirect_outside_attributes(&attributes, &mut buffers, 0x9000).is_none());
        assert_eq!(buffers.len(), 2);
        buffers[1].size = 8;
        let redirected = redirect_outside_attributes(&attributes, &mut buffers, 0x9000).unwrap();
        assert_eq!(redirected, [attributes[0], attribute(1, u32::MAX, 0), attributes[2]]);
        let zeros = BoundVertexBuffer { binding: u32::MAX, addr: 0x9000, size: 128, stride: 0, instanced: false };
        assert_eq!(buffers[2..], [zeros]);
        assert!(crate::graphics::standard_border_color_table()[..32].iter().all(|&word| word == 0));
    }

    #[test]
    fn packed_texel_view_uses_format_size_and_channel_encoding() {
        let descriptor = pack_texel_buffer_descriptor(vk::Format::R8G8_SNORM, 65536 * 2, 0x1040).unwrap();
        assert_eq!((descriptor[0] >> 22) & 0xff, 0x10);
        assert_eq!(descriptor[1], 65536);
        assert_eq!(descriptor[4], 0x1040);
        assert_eq!((descriptor[0] >> 10) & 7, 4); // missing B = zero
        assert_eq!((descriptor[0] >> 13) & 7, 5); // missing A = one
        assert!(format_properties(vk::Format::A2B10G10R10_UINT_PACK32)
            .buffer_features.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER));
        assert!(format_properties(vk::Format::A2B10G10R10_UINT_PACK32)
            .buffer_features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER));
    }

    #[test]
    fn a_fault_during_a_submit_is_found_once() {
        let mut known = 0;
        assert_eq!(new_gpu_faults(&mut known, Ok(0)), None);
        assert_eq!(new_gpu_faults(&mut known, Ok(2)), Some(2));
        assert_eq!(new_gpu_faults(&mut known, Ok(2)), None);
        // An error keeps the count, so a later fault is still found.
        assert_eq!(new_gpu_faults(&mut known, Err(std::io::ErrorKind::InvalidInput.into())), None);
        assert_eq!(new_gpu_faults(&mut known, Ok(3)), Some(1));
    }

    #[test]
    fn a_failed_fault_query_is_reported_once() {
        let failure = || Err(std::io::ErrorKind::InvalidInput.into());
        let mut failed = false;
        assert!(!first_failure(&mut failed, &Ok(0)));
        assert!(first_failure(&mut failed, &failure()));
        assert!(!first_failure(&mut failed, &failure()));
        assert!(!first_failure(&mut failed, &Ok(1)));
    }

    #[test]
    fn the_multisample_state_selects_the_samples() {
        let coverage = |ms: &vk::PipelineMultisampleStateCreateInfo<'_>| unsafe { coverage_from_vk(ms) };
        assert_eq!(coverage(&vk::PipelineMultisampleStateCreateInfo::default()), Coverage::default());
        let mask = [0b0110];
        let ms = vk::PipelineMultisampleStateCreateInfo::default().sample_mask(&mask).alpha_to_coverage_enable(true);
        assert_eq!(coverage(&ms), Coverage { sample_mask: 0b0110, alpha_to_coverage: true });
    }

    fn no_objects() -> DescriptorObjects<'static> {
        fn none<T>() -> &'static HashMap<u64, T> {
            Box::leak(Box::default())
        }
        DescriptorObjects {
            buffers: none(), buffer_views: none(), memories: none(),
            images: none(), image_views: none(), samplers: none(),
        }
    }

    #[test]
    fn input_attachments_are_bound_as_sampled_images() {
        let ty = vk::DescriptorType::INPUT_ATTACHMENT;
        let layout = Arc::new(DescriptorLayout::from(vec![
            LayoutBinding { binding: 0, ty, count: 1, stages: vk::ShaderStageFlags::FRAGMENT },
        ]));
        let info = [vk::DescriptorImageInfo::default().image_view(vk::ImageView::from_raw(5))];
        let write = vk::WriteDescriptorSet::default().descriptor_type(ty).image_info(&info);
        let mut set = DescriptorSet::new(layout).unwrap();
        apply_descriptor_writes(&mut set, &no_objects(), 1, &write);
        assert_eq!(set.image(0, 0).map(|image| image.image_view), Some(5));
        assert!(graphics_binding_kind(ty) == Some(BindingKind::SampledImage));

        let samples = |format| image_format_properties_for(format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::INPUT_ATTACHMENT,
            vk::ImageCreateFlags::empty()).unwrap().sample_counts;
        assert_eq!(samples(vk::Format::R8G8B8A8_UNORM), ATTACHMENT_SAMPLE_COUNTS);
        assert_eq!(samples(vk::Format::R8G8B8A8_UINT), ATTACHMENT_SAMPLE_COUNTS);
    }

    #[test]
    fn texel_writes_span_consecutive_descriptor_bindings() {
        let layout = Arc::new(DescriptorLayout::from(vec![
            LayoutBinding { binding: 0, ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, count: 2, stages: vk::ShaderStageFlags::ALL },
            LayoutBinding { binding: 2, ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, count: 1, stages: vk::ShaderStageFlags::ALL },
        ]));
        let views = [vk::BufferView::from_raw(17), vk::BufferView::from_raw(29)];
        let write = vk::WriteDescriptorSet::default()
            .dst_binding(0).dst_array_element(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .texel_buffer_view(&views);
        let mut set = DescriptorSet::new(layout).unwrap();
        apply_descriptor_writes(&mut set, &no_objects(), 1, &write);
        assert_eq!(set.texel_view(0, 1), Some(17));
        assert_eq!(set.texel_view(2, 0), Some(29));
    }

    fn test_command_buffer(level: vk::CommandBufferLevel) -> Box<CommandBuffer> {
        Box::new(CommandBuffer {
            loader: ICD_LOADER_MAGIC,
            device: ptr::null_mut(),
            pool: 1,
            level,
            state: CommandBufferState::Recording,
            bound_pipeline: None,
            bound_graphics_pipeline: None,
            draw_lookup: DrawLookup::default(),
            bound_compute_sets: HashMap::new(),
            push_constants: None,
            bound_graphics_sets: HashMap::new(),
            bound_vertex_buffers: HashMap::new(),
            bound_index_buffer: None,
            render_image: None,
            render_depth: None,
            render_resolves: Vec::new(),
            pending_subpasses: VecDeque::new(),
            render_extent: None,
            render_samples: 1,
            render_color_views: Arc::default(),
            render_depth_view: None,
            render_view_mask: 0,
            viewport: Viewport { x: 0.0, y: 0.0, width: 0.0, height: 0.0, min_depth: 0.0, max_depth: 1.0 },
            viewport_set: false,
            scissor: Scissor { x: 0, y: 0, width: 0, height: 0 },
            scissor_set: false,
            blend_constants: [0.0; 4],
            blend_constants_set: false,
            stencil_values: DynamicStencilValues::default(),
            depth_bias: DepthBias::default(),
            one_time: false,
            ops: Vec::new(),
            recording_error: None,
        })
    }

    /// Attachments: 0 multisampled colour, 1 resolve target, 2 depth, 3 colour.
    fn test_subpasses() -> Vec<Subpass> {
        let reference = |attachment| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let attachment = |format, samples| vk::AttachmentDescription::default().format(format).samples(samples);
        let color = vk::Format::R8G8B8A8_UNORM;
        let (one, four) = (vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_4);
        let attachments = [attachment(color, four), attachment(color, one),
            attachment(vk::Format::D32_SFLOAT, one), attachment(color, one)];
        let (msaa, resolve, last, depth) = ([reference(0)], [reference(1)], [reference(3)], reference(2));
        let subpasses = [
            vk::SubpassDescription::default().color_attachments(&msaa).resolve_attachments(&resolve),
            vk::SubpassDescription::default().depth_stencil_attachment(&depth),
            vk::SubpassDescription::default().color_attachments(&last).depth_stencil_attachment(&depth),
        ];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        build_pass(&info).unwrap().subpasses
    }

    fn build_pass(info: &vk::RenderPassCreateInfo<'_>) -> Result<RenderPass, vk::Result> {
        unsafe { render_pass::read(info) }.and_then(|description| render_pass::build(&description))
    }

    #[test]
    fn a_multiview_render_pass_keeps_its_views() {
        let reference = |attachment| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let attachments = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM).samples(vk::SampleCountFlags::TYPE_1); 3];
        let (first, second) = ([reference(0)], [reference(1)]);
        let subpasses = [
            vk::SubpassDescription::default().color_attachments(&first),
            vk::SubpassDescription::default().input_attachments(&first).color_attachments(&second),
        ];
        let create = |masks: &[u32]| {
            let mut multiview = vk::RenderPassMultiviewCreateInfo::default().view_masks(masks);
            let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses)
                .push_next(&mut multiview);
            build_pass(&info)
        };
        let pass = create(&[0b0101, 0b1000]).unwrap();
        assert_eq!(pass.subpasses.iter().map(|subpass| subpass.view_mask).collect::<Vec<_>>(), [0b0101, 0b1000]);
        // The second subpass is the first for view 3 of attachment 0. Attachment
        // 2 has no subpass.
        let first_uses: Vec<&[(u32, u32)]> = pass.subpasses.iter().map(|subpass| &subpass.first_uses[..]).collect();
        assert_eq!(first_uses, [&[(0, 0b0101)][..], &[(0, 0b1000), (1, 0b1000)]]);
        assert_eq!(create(&[1 << MAX_VIEWS, 1]).unwrap_err(), vk::Result::ERROR_FEATURE_NOT_PRESENT);
    }

    #[test]
    fn multiview_clears_and_queries_apply_to_each_view() {
        let mut cb = test_command_buffer(vk::CommandBufferLevel::PRIMARY);
        let handle = vk::CommandBuffer::from_raw(&mut *cb as *mut CommandBuffer as u64);
        cb.render_view_mask = 0b1010;
        let attachment = vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, ..Default::default() };
        let rect = vk::ClearRect { layer_count: 1, ..Default::default() };
        unsafe { vkCmdClearAttachments(handle, 1, &attachment, 1, &rect) };
        assert!(matches!(&cb.ops[..], [CommandOp::ClearAttachmentRects { rects, .. }]
            if rects.iter().map(|r| (r.base_array_layer, r.layer_count)).eq([(1, 1), (3, 1)])));
        cb.ops.clear();
        unsafe { vkCmdEndQuery(handle, vk::QueryPool::from_raw(9), 4) };
        assert!(matches!(cb.ops[..], [CommandOp::EndQuery { query: 4, .. },
            CommandOp::BeginQuery { query: 5, .. }, CommandOp::EndQuery { query: 5, .. }]));
        assert_eq!(views_of(0).collect::<Vec<_>>(), [0]);
        assert_eq!(views_of(0b1010).collect::<Vec<_>>(), [1, 3]);
    }

    #[test]
    fn every_subpass_of_a_render_pass_is_kept() {
        assert_eq!(test_subpasses(), [
            Subpass { color_attachments: vec![0], resolves: vec![(0, 1)], depth_attachment: None, view_mask: 0,
                first_uses: vec![(0, 0), (1, 0)] },
            Subpass { color_attachments: vec![], resolves: vec![], depth_attachment: Some(2), view_mask: 0,
                first_uses: vec![(2, 0)] },
            Subpass { color_attachments: vec![3], resolves: vec![], depth_attachment: Some(2), view_mask: 0,
                first_uses: vec![(3, 0)] },
        ]);
    }

    fn test_attachment_view(image: u64, base_mip_level: u32, base_array_layer: u32) -> ImageView {
        ImageView {
            image, base_mip_level, base_array_layer,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            level_count: 1,
            layer_count: 1,
            components: vk::ComponentMapping::default(),
        }
    }

    #[test]
    fn a_mutable_image_can_have_the_samples_of_a_view_format() {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_SNORM)
            .samples(vk::SampleCountFlags::TYPE_4)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        // The format itself is not a color attachment, but R8G8B8A8_UNORM is.
        assert!(!samples_are_supported(&info));
        let mutable = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        assert!(samples_are_supported(&info.flags(mutable)));
        assert!(!samples_are_supported(&info.flags(mutable).usage(vk::ImageUsageFlags::STORAGE)));
        assert!(samples_are_supported(&info.format(vk::Format::R8G8B8A8_UNORM)));
    }

    #[test]
    fn a_resolve_uses_the_level_and_layer_of_its_views() {
        let extent = |width, height| vk::Extent3D { width, height, depth: 1 };
        let whole = vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 256, height: 128 } };
        let (src, dst) = (test_attachment_view(1, 0, 2), test_attachment_view(2, 3, 5));
        let region = resolve_region(&src, extent(32, 16), &dst, extent(256, 128), whole).unwrap();
        assert_eq!((region.src_mip_level, region.src_base_array_layer), (0, 2));
        assert_eq!((region.dst_mip_level, region.dst_base_array_layer), (3, 5));
        assert_eq!((region.src_layer_count, region.dst_layer_count), (1, 1));
        assert!(region.extent == extent(32, 16));
        // The area is in the coordinates of the level: level 3 is 32x16 here.
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 24, y: 8 }, extent: vk::Extent2D { width: 100, height: 100 },
        };
        let region = resolve_region(&src, extent(64, 64), &dst, extent(256, 128), area).unwrap();
        assert!(region.src_offset == vk::Offset3D { x: 24, y: 8, z: 0 } && region.dst_offset == region.src_offset);
        assert!(region.extent == extent(8, 8));
    }

    #[test]
    fn a_framebuffer_fits_each_compatible_render_pass() {
        let pass = |samples: &[u32], resolves| RenderPass {
            attachments: vec![vk::AttachmentLoadOp::DONT_CARE; samples.len()],
            stencil_load_ops: vec![vk::AttachmentLoadOp::DONT_CARE; samples.len()],
            attachment_samples: samples.to_vec(),
            subpasses: vec![Subpass { resolves, ..Default::default() }],
        };
        let framebuffer = Framebuffer { attachments: vec![1, 2], attachment_samples: vec![4, 1], layers: 1 };
        assert!(framebuffer.fits(&pass(&[4, 1], vec![])));
        assert!(framebuffer.fits(&pass(&[4, 1], vec![(0, 1)])));
        assert!(!framebuffer.fits(&pass(&[2, 1], vec![])));
        assert!(!framebuffer.fits(&pass(&[4], vec![])));
    }

    #[test]
    fn attachments_without_a_subpass_are_not_used() {
        let reference = |attachment| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let attachment = |format, samples| vk::AttachmentDescription::default()
            .format(format).samples(samples).load_op(vk::AttachmentLoadOp::CLEAR);
        let color_format = vk::Format::R8G8B8A8_UNORM;
        let (one, four) = (vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_4);
        let mut attachments = [attachment(color_format, one); 7];
        attachments[1] = attachment(color_format, four);
        attachments[5] = attachment(vk::Format::D32_SFLOAT, one);
        let (color, resolve) = ([reference(1), reference(vk::ATTACHMENT_UNUSED)], [reference(2), reference(vk::ATTACHMENT_UNUSED)]);
        let (input, depth) = ([reference(3)], reference(5));
        let subpasses = [
            vk::SubpassDescription::default().color_attachments(&color).resolve_attachments(&resolve),
            vk::SubpassDescription::default().input_attachments(&input).depth_stencil_attachment(&depth),
        ];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        // Only the used attachments are cleared.
        let used: Vec<bool> = build_pass(&info).unwrap().attachments.iter()
            .map(|op| *op == vk::AttachmentLoadOp::CLEAR)
            .collect();
        assert_eq!(used, [false, true, true, true, false, true, false]);
    }

    #[test]
    fn each_color_attachment_can_have_a_resolve() {
        let reference = |attachment| vk::AttachmentReference { attachment, layout: vk::ImageLayout::GENERAL };
        let mut attachments = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM).samples(vk::SampleCountFlags::TYPE_4); 6];
        attachments[3..].iter_mut().for_each(|resolve| resolve.samples = vk::SampleCountFlags::TYPE_1);
        let unused = vk::ATTACHMENT_UNUSED;
        let color = [reference(0), reference(unused), reference(1), reference(2)];
        let resolve = [reference(3), reference(unused), reference(unused), reference(5)];
        let subpasses = [vk::SubpassDescription::default().color_attachments(&color).resolve_attachments(&resolve)];
        let info = vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);
        let subpass = build_pass(&info).unwrap().subpasses.remove(0);
        assert_eq!(subpass.color_attachments, [0, unused, 1, 2]);
        assert_eq!(subpass.resolves, [(0, 3), (2, 5)]);
    }

    #[test]
    fn next_subpass_resolves_and_selects_the_next_attachments() {
        let extent = vk::Extent3D { width: 64, height: 32, depth: 1 };
        let area = vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: 64, height: 32 } };
        let region = resolve_region(
            &test_attachment_view(11, 0, 0), extent, &test_attachment_view(12, 0, 0), extent, area).unwrap();
        let mut cb = test_command_buffer(vk::CommandBufferLevel::PRIMARY);
        let handle = vk::CommandBuffer::from_raw(&mut *cb as *mut CommandBuffer as u64);
        // View N is of image N + 10.
        cb.pending_subpasses = VecDeque::from([
            SubpassTargets { color_views: [Some(1)].into(), image: Some(11), samples: 4,
                resolves: vec![ResolveTarget { src: 11, dst: 12, format: vk::Format::R8G8B8A8_SRGB, region }], ..Default::default() },
            SubpassTargets { depth_view: Some(3), depth: Some(13), samples: 1, ..Default::default() },
            SubpassTargets { color_views: [Some(4)].into(), image: Some(14), depth_view: Some(3),
                depth: Some(13), samples: 1, ..Default::default() },
        ]);
        cb.start_subpass();
        assert_eq!((cb.render_image, cb.render_depth, cb.render_samples), (Some(11), None, 4));
        unsafe { vkCmdNextSubpass(handle, vk::SubpassContents::INLINE) };
        assert!(matches!(&cb.ops[..], [CommandOp::ResolveImage {
            src: 11, dst: 12, format: Some(vk::Format::R8G8B8A8_SRGB), regions,
        }]
            if regions[0].extent == extent));
        assert_eq!((cb.render_image, cb.render_depth, cb.render_samples), (None, Some(13), 1));
        assert!(cb.render_color_views.is_empty());
        unsafe { vkCmdNextSubpass(handle, vk::SubpassContents::INLINE) };
        assert_eq!((cb.render_image, cb.render_depth, cb.render_depth_view), (Some(14), Some(13), Some(3)));
        assert_eq!(*cb.render_color_views, [Some(4)]);
        unsafe { vkCmdEndRenderPass(handle) };
        assert_eq!((cb.render_image, cb.render_depth, cb.render_depth_view), (None, None, None));
        // Only the multisampled subpass has a resolve.
        assert_eq!(cb.ops.len(), 1);
    }

    #[test]
    fn push_descriptor_preserves_prior_bindings_in_same_set() {
        let mut cb = test_command_buffer(vk::CommandBufferLevel::SECONDARY);
        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(vk::Buffer::from_raw(10))
            .offset(0)
            .range(64);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(vk::Buffer::from_raw(20))
            .offset(16)
            .range(128);
        let w0 = vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&b0));
        let w1 = vk::WriteDescriptorSet::default()
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&b1));
        let layout = Arc::new(DescriptorLayout::from(vec![
            LayoutBinding { binding: 0, ty: vk::DescriptorType::UNIFORM_BUFFER, count: 1, stages: vk::ShaderStageFlags::ALL },
            LayoutBinding { binding: 1, ty: vk::DescriptorType::STORAGE_BUFFER, count: 1, stages: vk::ShaderStageFlags::ALL },
        ]));
        record_push_descriptor_set(&mut cb.bound_graphics_sets, &no_objects(), 0, layout.clone(), 1, &w0).unwrap();
        record_push_descriptor_set(&mut cb.bound_graphics_sets, &no_objects(), 0, layout, 1, &w1).unwrap();
        let inline = cb.bound_graphics_sets.get(&0).unwrap().inline.as_ref().unwrap();
        assert_eq!(inline.buffer(0, 0).unwrap().buffer, 10);
        assert_eq!(inline.buffer(1, 0).unwrap().buffer, 20);

        // An error while recording is the result of the end, one time.
        assert_eq!(cb.end_recording(), vk::Result::SUCCESS);
        assert!(cb.state == CommandBufferState::Executable);
        cb.state = CommandBufferState::Recording;
        cb.recording_error = Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(cb.end_recording(), vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert!(cb.state == CommandBufferState::Initial);
        assert!(cb.recording_error.is_none() && cb.bound_graphics_sets.is_empty());
    }

    #[test]
    fn query_pool_rejects_unsupported_types_and_accumulates_occlusion_draws() {
        // Without a real DRM device, verify vkCreateQueryPool rejects null/invalid
        // and that QueryPool::new + graphics ZPASS_DONE alignment enforce OCCLUSION-only.
        let mut pool_handle = vk::QueryPool::from_raw(42);
        let ts_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(1);
        assert_eq!(
            unsafe {
                vkCreateQueryPool(
                    vk::Device::null(),
                    &ts_info,
                    ptr::null(),
                    &mut pool_handle,
                )
            }
            .as_raw(),
            vk::Result::ERROR_INITIALIZATION_FAILED.as_raw()
        );
        assert_eq!(pool_handle.as_raw(), 0);

        // Multi-draw accumulation semantics: Reset -> Begin -> accumulate two
        // per-draw hardware deltas -> End -> read 64-bit + availability.
        let mut qp = crate::query_pool::QueryPool::new(vk::QueryType::OCCLUSION, 2).unwrap();
        qp.reset(0, 2).unwrap();
        qp.begin(0).unwrap();
        let draw1_delta = 120u64.wrapping_sub(100);
        let draw2_delta = 500u64.wrapping_sub(120);
        qp.complete(0, draw1_delta.saturating_add(draw2_delta)).unwrap();
        let mut out = [0u8; 16];
        assert_eq!(
            qp.write_results(
                0,
                1,
                16,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                &mut out,
            )
            .as_raw(),
            vk::Result::SUCCESS.as_raw()
        );
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 400);
        assert_eq!(u64::from_le_bytes(out[8..16].try_into().unwrap()), 1);
    }

    #[test]
    fn r32_uint_storage_image_properties_match_compute_support() {
        let features = format_properties(vk::Format::R32_UINT).optimal_tiling_features;
        assert!(features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE
            | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT
            | vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST));
        assert!(!features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR));
        assert!(!features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND));
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
        let props = image_format_properties_for(vk::Format::R32_UINT, vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty()).unwrap();
        assert_eq!(props.max_mip_levels, 14);
        assert_eq!(props.max_array_layers, 256);
        assert_eq!(props.sample_counts.as_raw(), vk::SampleCountFlags::TYPE_1.as_raw());
        assert!(image_format_properties_for(vk::Format::R32_UINT, vk::ImageType::TYPE_3D,
            vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty()).is_ok());
        let props_3d_xfer = image_format_properties_for(vk::Format::R32_UINT, vk::ImageType::TYPE_3D,
            vk::ImageTiling::OPTIMAL, vk::ImageUsageFlags::TRANSFER_DST, vk::ImageCreateFlags::empty()).unwrap();
        assert_eq!(props_3d_xfer.max_mip_levels, 12);
        assert_eq!(props_3d_xfer.max_array_layers, 1);
        assert_eq!(props_3d_xfer.sample_counts.as_raw(), vk::SampleCountFlags::TYPE_1.as_raw());
        let snorm_props = image_format_properties_for(
            vk::Format::R8G8B8A8_SNORM,
            vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL,
            vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageCreateFlags::empty(),
        ).unwrap();
        assert_eq!(snorm_props.sample_counts.as_raw(), vk::SampleCountFlags::TYPE_1.as_raw());
        let d16_props = image_format_properties_for(
            vk::Format::D16_UNORM,
            vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageCreateFlags::empty(),
        ).unwrap();
        assert_eq!(d16_props.max_mip_levels, 14);
        assert_eq!(d16_props.max_array_layers, 256);
        assert_eq!(d16_props.sample_counts, ATTACHMENT_SAMPLE_COUNTS);
    }

    #[test]
    fn pipeline_creation_cache_control_extension_and_instance_partial_enum() {
        let mut count = 0u32;
        assert_eq!(
            unsafe {
                vkEnumerateDeviceExtensionProperties(
                    vk::PhysicalDevice::null(),
                    ptr::null(),
                    &mut count,
                    ptr::null_mut(),
                )
            }
            .as_raw(),
            vk::Result::SUCCESS.as_raw()
        );
        let mut props = vec![vk::ExtensionProperties::default(); count as usize];
        assert_eq!(
            unsafe {
                vkEnumerateDeviceExtensionProperties(
                    vk::PhysicalDevice::null(),
                    ptr::null(),
                    &mut count,
                    props.as_mut_ptr(),
                )
            }
            .as_raw(),
            vk::Result::SUCCESS.as_raw()
        );
        let found = props.iter().find(|p| {
            let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
            name == c"VK_EXT_pipeline_creation_cache_control"
        });
        assert_eq!(found.map(|p| p.spec_version), Some(3));

        // Partial instance extension enumeration must write `writable` entries
        // and preserve `*p_count = writable` when returning INCOMPLETE.
        let mut inst_count = 1u32;
        let mut one = [vk::ExtensionProperties::default()];
        assert_eq!(
            unsafe {
                vkEnumerateInstanceExtensionProperties(
                    ptr::null(),
                    &mut inst_count,
                    one.as_mut_ptr(),
                )
            }
            .as_raw(),
            vk::Result::INCOMPLETE.as_raw()
        );
        assert_eq!(inst_count, 1);
        assert_eq!(
            unsafe { CStr::from_ptr(one[0].extension_name.as_ptr()) },
            c"VK_KHR_get_physical_device_properties2"
        );
    }

    #[test]
    fn pipeline_batch_honors_cache_control_and_early_return_flags() {
        let fail_compile = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let early = vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE;

        // 1. Mixed batch without EARLY_RETURN continues past compile-required miss.
        let mut out = [vk::Pipeline::from_raw(99); 3];
        let mut visited = Vec::new();
        let res = run_pipeline_batch(
            &[vk::PipelineCreateFlags::empty(), fail_compile, vk::PipelineCreateFlags::empty()],
            &mut out,
            |i| {
                visited.push(i);
                Ok(vk::Pipeline::from_raw((i as u64) + 10))
            },
        );
        assert_eq!(res.as_raw(), vk::Result::PIPELINE_COMPILE_REQUIRED.as_raw());
        assert_eq!(visited, vec![0, 2]);
        assert_eq!(out[0].as_raw(), 10);
        assert_eq!(out[1].as_raw(), 0);
        assert_eq!(out[2].as_raw(), 12);

        // 2. EARLY_RETURN on compile-required stops immediately and zeroes rest.
        let mut out = [vk::Pipeline::from_raw(99); 3];
        let mut visited = Vec::new();
        let res = run_pipeline_batch(
            &[vk::PipelineCreateFlags::empty(), fail_compile | early, vk::PipelineCreateFlags::empty()],
            &mut out,
            |i| {
                visited.push(i);
                Ok(vk::Pipeline::from_raw((i as u64) + 20))
            },
        );
        assert_eq!(res.as_raw(), vk::Result::PIPELINE_COMPILE_REQUIRED.as_raw());
        assert_eq!(visited, vec![0]);
        assert_eq!(out[0].as_raw(), 20);
        assert_eq!(out[1].as_raw(), 0);
        assert_eq!(out[2].as_raw(), 0);

        // 3. Negative error overrides PIPELINE_COMPILE_REQUIRED; EARLY_RETURN stops.
        let mut out = [vk::Pipeline::from_raw(99); 3];
        let mut visited = Vec::new();
        let res = run_pipeline_batch(
            &[fail_compile, early, vk::PipelineCreateFlags::empty()],
            &mut out,
            |i| {
                visited.push(i);
                Err(vk::Result::ERROR_INITIALIZATION_FAILED)
            },
        );
        assert_eq!(res.as_raw(), vk::Result::ERROR_INITIALIZATION_FAILED.as_raw());
        assert_eq!(visited, vec![1]);
        assert_eq!(out[0].as_raw(), 0);
        assert_eq!(out[1].as_raw(), 0);
        assert_eq!(out[2].as_raw(), 0);
    }

    #[test]
    fn clear_shaders_compile_for_each_kind() {
        if settings::get().compiler_lib.is_none() {
            return;
        }
        for kind in [clear::ClearShaderKind::Float, clear::ClearShaderKind::Uint, clear::ClearShaderKind::Sint] {
            let shader = compile_clear_fragment(kind).expect("compile");
            assert!(shader.ubo_ranges.iter().any(|r| r.block == 0) || shader.num_ubos > 0);
        }
    }

    #[test]
    fn many_clear_colours_reuse_one_pipeline() {
        let mut keys = std::collections::HashSet::new();
        for i in 0..100u32 {
            let constants = clear_push_constants([i, i, i, i]);
            assert_eq!(&constants.bytes[Stage::Fragment as usize][0..4], &i.to_le_bytes());
            keys.insert(clear_pipeline_key(vk::ImageAspectFlags::COLOR, vk::Format::B8G8R8A8_SRGB).unwrap());
        }
        assert_eq!(keys.len(), 1);
    }

    #[test]
    fn an_attachment_has_all_aspects_of_its_format() {
        use vk::ImageAspectFlags as Aspect;
        assert_eq!(attachment_aspects(vk::Format::D24_UNORM_S8_UINT), Aspect::DEPTH | Aspect::STENCIL);
        assert_eq!(attachment_aspects(vk::Format::D16_UNORM), Aspect::DEPTH);
        assert_eq!(attachment_aspects(vk::Format::D32_SFLOAT), Aspect::DEPTH);
        assert_eq!(attachment_aspects(vk::Format::R8G8B8A8_UNORM), Aspect::COLOR);
    }

    #[test]
    fn clear_pipeline_key_follows_aspect_and_format() {
        use clear::ClearShaderKind::*;
        let color = vk::ImageAspectFlags::COLOR;
        let depth = vk::ImageAspectFlags::DEPTH;
        let stencil = vk::ImageAspectFlags::STENCIL;
        assert_eq!(clear_pipeline_key(color, vk::Format::R32G32B32A32_SFLOAT), Some(ClearPipelineKey::Color(Float)));
        assert_eq!(clear_pipeline_key(color, vk::Format::R8_UINT), Some(ClearPipelineKey::Color(Uint)));
        assert_eq!(clear_pipeline_key(color, vk::Format::R16_SINT), Some(ClearPipelineKey::Color(Sint)));
        assert_eq!(clear_pipeline_key(color, vk::Format::D32_SFLOAT), None);
        assert_eq!(clear_pipeline_key(depth, vk::Format::D32_SFLOAT), Some(ClearPipelineKey::DepthStencil { depth_write: true }));
        assert_eq!(clear_pipeline_key(depth | stencil, vk::Format::D24_UNORM_S8_UINT), Some(ClearPipelineKey::DepthStencil { depth_write: true }));
        assert_eq!(clear_pipeline_key(stencil, vk::Format::D24_UNORM_S8_UINT), Some(ClearPipelineKey::DepthStencil { depth_write: false }));
        assert_eq!(clear_pipeline_key(depth, vk::Format::R8G8B8A8_UNORM), None);
        assert_eq!(clear_pipeline_key(color | depth, vk::Format::R8G8B8A8_UNORM), None);
    }

    #[test]
    fn every_supported_colour_format_has_a_clear_encoding() {
        for format in (1..=184).map(vk::Format::from_raw).filter(|format| supported_format(*format)) {
            let cannot_clear = transfer::is_depth_format(format) || transfer::bc_block_bytes(format).is_some();
            assert!(cannot_clear || transfer::clear_words_bytes(format, [1; 4]).is_some(), "format {}", format.as_raw());
        }
    }

    #[test]
    fn clearable_colour_formats_are_exactly_the_renderable_ones() {
        for raw in 0..185 {
            let format = vk::Format::from_raw(raw);
            assert_eq!(clear::clear_shader_kind(format).is_some(), color_format_from_vk(format).is_some(), "format {raw}");
        }
    }

    #[test]
    fn the_gpu_loads_a_range_that_is_inside_its_buffer() {
        let buffer = |size| ResolvedBuffer { memory_id: 1, memory_offset: 0, gpu_addr: 0x1_0000_0040, size };
        let range = compiler::UboRange { block: 0, offset_bytes: 0, start_bytes: 64, size_bytes: 128 };
        assert_eq!(gpu_ubo_data(&buffer(192), &range), Some(UboData::Memory { address: 0x1_0000_0080, vec4s: 8 }));
        // The rest of the last unit is padding or other data of the buffer.
        assert!(gpu_ubo_data(&buffer(129), &range).is_some());
        // The GPU would read a unit that can belong to other memory.
        assert_eq!(gpu_ubo_data(&buffer(128), &range), None);
        assert_eq!(gpu_ubo_data(&buffer(192), &compiler::UboRange { size_bytes: 32, ..range }), None);
    }

    #[test]
    fn small_ubo_upload_preserves_value_and_zero_pads() {
        let words = padded_ubo_words(&127u32.to_le_bytes(), 64);
        assert_eq!(words.len(), 16);
        assert_eq!(words[0], 127);
        assert!(words[1..].iter().all(|&word| word == 0));
        assert_eq!(padded_ubo_words(&[1, 2, 3], 8), [0x00030201, 0]);
    }

    #[test]
    fn eight_bit_color_formats_are_blendable_but_float32_is_not() {
        for f in [
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UNORM,
        ] {
            let p = format_properties(f);
            assert!(p.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND), "{}", f.as_raw());
            assert!(p.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR), "{}", f.as_raw());
        }
        let p = format_properties(vk::Format::R32G32B32A32_SFLOAT);
        assert!(!p.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND));
    }

    use super::*;
    use std::ffi::CString;

    #[test]
    fn copies_specialization_constants_by_id_and_byte_offset() {
        let data = [0xaa, 0x78, 0x56, 0x34, 0x12, 0xbb, 1, 2, 3, 4, 5, 6, 7, 8];
        let entries = [
            vk::SpecializationMapEntry { constant_id: 17, offset: 1, size: 4 },
            vk::SpecializationMapEntry { constant_id: 2, offset: 6, size: 8 },
        ];
        let info = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        assert_eq!(unsafe { specialization_words(&info) }.unwrap(), [
            17, 4, 0x12345678, 0,
            2, 8, 0x04030201, 0x08070605,
        ]);
        let truncated = vk::SpecializationInfo::default().map_entries(&entries).data(&data[..13]);
        assert!(unsafe { specialization_words(&truncated) }.is_err());
        assert!(unsafe { specialization_words(std::ptr::null()) }.unwrap().is_empty());
        // Entries for constants that the shader does not have.
        let unused = [vk::SpecializationMapEntry { constant_id: 5, offset: 0, size: 0 }];
        let no_data = vk::SpecializationInfo::default().map_entries(&unused);
        assert!(unsafe { specialization_words(&no_data) }.unwrap().is_empty());
        let used = [vk::SpecializationMapEntry { constant_id: 5, offset: 0, size: 4 }];
        let no_data = vk::SpecializationInfo::default().map_entries(&used);
        assert!(unsafe { specialization_words(&no_data) }.is_err());
    }

    #[test]
    fn constant_ubo_preloads_shader_data_and_zero_pads() {
        let code = [0xaaaaaaaa, 0x44332211, 0x88776655];
        let range = compiler::UboRange { block: 1, offset_bytes: 32, start_bytes: 1, size_bytes: 12 };
        let upload = constant_data_words(&code, 4, &range).unwrap();
        assert_eq!(upload.dst_offset_vec4, 2);
        assert_eq!(upload.data, UboData::Words(vec![0x55443322, 0x00887766, 0]));
        assert!(constant_data_words(&code, 16, &range).is_err());
    }

    #[test]
    fn descriptor_layout_support_checks_reported_limit() {
        let binding = [vk::DescriptorSetLayoutBinding::default().descriptor_count(MAX_PER_SET_DESCRIPTORS)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
        assert!(unsafe { descriptor_layout_supported(&info) });
        let binding = [vk::DescriptorSetLayoutBinding::default().descriptor_count(MAX_PER_SET_DESCRIPTORS + 1)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
        assert!(!unsafe { descriptor_layout_supported(&info) });
        let binding = [vk::DescriptorSetLayoutBinding::default().descriptor_count(65)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding)
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
        assert!(!unsafe { descriptor_layout_supported(&info) });
    }

    #[test]
    fn dedicated_requirements_query_clears_both_flags() {
        let mut requirements = vk::MemoryDedicatedRequirements::default()
            .prefers_dedicated_allocation(true).requires_dedicated_allocation(true);
        let next = (&mut requirements as *mut vk::MemoryDedicatedRequirements<'_>).cast();
        unsafe { fill_dedicated_requirements(next) };
        assert_eq!(requirements.prefers_dedicated_allocation, vk::FALSE);
        assert_eq!(requirements.requires_dedicated_allocation, vk::FALSE);
    }

    fn proc(name: &str) -> vk::PFN_vkVoidFunction {
        let name = CString::new(name).unwrap();
        unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), name.as_ptr()) }
    }

    #[test]
    fn exposes_required_loader_entry_points() {
        for name in [
            "vkCreateInstance",
            "vkDestroyInstance",
            "vkEnumeratePhysicalDevices",
            "vkGetPhysicalDeviceProperties",
            "vkGetPhysicalDeviceProperties2",
            "vkGetPhysicalDeviceFeatures",
            "vkGetPhysicalDeviceQueueFamilyProperties",
            "vkGetPhysicalDeviceMemoryProperties",
            "vkGetPhysicalDeviceFormatProperties",
            "vkGetPhysicalDeviceImageFormatProperties",
            "vkGetPhysicalDeviceSparseImageFormatProperties",
            "vkEnumerateInstanceExtensionProperties",
            "vkEnumerateInstanceLayerProperties",
            "vkEnumerateInstanceVersion",
            "vkCreateImage",
            "vkCreateImageView",
            "vkCmdCopyBufferToImage",
            "vkCmdCopyImage",
            "vkCmdCopyImageToBuffer",
            "vkCmdClearAttachments",
            "vkCmdClearColorImage",
            "vkCmdClearDepthStencilImage",
            "vkCmdResolveImage",
            "vkCmdBlitImage",
            "vkCmdPushDescriptorSetKHR",
            "vkCmdPipelineBarrier",
            "vkCmdExecuteCommands",
            "vkCmdDrawIndirect",
            "vkCmdDrawIndexedIndirect",
            "vkCmdDispatchIndirect",
            "vkGetPhysicalDeviceSurfaceSupportKHR",
            "vkGetPhysicalDeviceWaylandPresentationSupportKHR",
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
            "vkGetPhysicalDeviceSurfaceFormatsKHR",
            "vkGetPhysicalDeviceSurfacePresentModesKHR",
            "vkCreateWaylandSurfaceKHR",
            "vkDestroySurfaceKHR",
            "vkCreateSwapchainKHR",
            "vkDestroySwapchainKHR",
            "vkGetSwapchainImagesKHR",
            "vkAcquireNextImageKHR",
            "vkQueuePresentKHR",
            "vkGetInstanceProcAddr",
            "vkGetDeviceProcAddr",
        ] {
            assert!(proc(name).is_some(), "missing {name}");
        }
        assert!(proc("vkNotARealEntryPoint").is_none());
    }

    #[test]
    fn every_registry_command_has_an_entry_point() {
        let extensions = INSTANCE_EXTENSIONS.iter().chain(DEVICE_EXTENSIONS);
        let missing: Vec<&str> = crate::entrypoints::CORE_COMMANDS.iter()
            .chain(extensions.flat_map(|extension| extension.commands))
            .filter(|name| proc(name).is_none())
            .copied()
            .collect();
        assert!(missing.is_empty(), "missing entry points: {missing:?}");
    }

    #[test]
    fn extension_names_are_exact() {
        assert!(extension_listed(DEVICE_EXTENSIONS, c"VK_KHR_maintenance1"));
        assert!(!extension_listed(DEVICE_EXTENSIONS, c"VK_KHR_maintenance"));
        assert!(extension_listed(DEVICE_EXTENSIONS, c"VK_KHR_timeline_semaphore"));
        assert!(!extension_listed(DEVICE_EXTENSIONS, c"VK_KHR_surface"));
        assert!(!extension_listed(INSTANCE_EXTENSIONS, c"VK_KHR_swapchain"));
    }

    #[test]
    fn device_commands_need_their_extension() {
        for name in [c"vkGetPhysicalDeviceFeatures2KHR", c"vkDestroySurfaceKHR", c"vkCreateDevice", c"vkEnumerateInstanceVersion"] {
            assert!(lookup_proc(name).is_some());
            assert!(unsafe { vkGetDeviceProcAddr(vk::Device::null(), name.as_ptr()) }.is_none());
        }
        for name in [c"vkGetDeviceQueue", c"vkQueuePresentKHR", c"vkGetDeviceProcAddr", c"vkDestroyDevice"] {
            assert!(unsafe { vkGetDeviceProcAddr(vk::Device::null(), name.as_ptr()) }.is_some());
        }
        assert!(command_enabled(c"vkBindBufferMemory2", &[]));
        assert!(!command_enabled(c"vkBindBufferMemory2KHR", &[]));
        assert!(command_enabled(c"vkBindBufferMemory2KHR", &["VK_KHR_bind_memory2"]));
        assert!(!command_enabled(c"vkQueuePresentKHR", &["VK_KHR_bind_memory2"]));
        // Two extensions define this command; one of them is enough.
        let shared = c"vkCmdPushDescriptorSetWithTemplateKHR";
        assert!(!command_enabled(shared, &[]));
        assert!(command_enabled(shared, &["VK_KHR_push_descriptor"]));
        assert!(command_enabled(shared, &["VK_KHR_descriptor_update_template"]));
    }

    #[test]
    fn enabled_extension_names_are_collected() {
        let names = [c"VK_KHR_swapchain".as_ptr(), c"VK_KHR_maintenance1".as_ptr()];
        let info = vk::DeviceCreateInfo::default().enabled_extension_names(&names);
        assert_eq!(unsafe { enabled_extensions(&info) }, ["VK_KHR_swapchain", "VK_KHR_maintenance1"]);
        assert!(unsafe { enabled_extensions(&vk::DeviceCreateInfo::default()) }.is_empty());
    }

    #[test]
    fn full_descriptor_pool_has_its_own_error() {
        let pool = DescriptorPool { max_sets: 3, sets: vec![1, 2] };
        assert_eq!(pool.check_room(1), Ok(()));
        assert_eq!(pool.check_room(2), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY));
        assert_eq!(pool.check_room(u32::MAX), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY));
    }

    #[test]
    fn device_group_presents_locally() {
        let mut capabilities = vk::DeviceGroupPresentCapabilitiesKHR::default();
        capabilities.present_mask.fill(7);
        let result = unsafe {
            vkGetDeviceGroupPresentCapabilitiesKHR(vk::Device::null(), &mut capabilities)
        };
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(capabilities.present_mask[0], 1);
        assert!(capabilities.present_mask[1..].iter().all(|mask| *mask == 0));
        assert_eq!(capabilities.modes.as_raw(), vk::DeviceGroupPresentModeFlagsKHR::LOCAL.as_raw());
    }

    #[test]
    fn present_rectangle_enumeration() {
        let mut count = 0;
        let mut rect = vk::Rect2D::default();
        unsafe {
            assert_eq!(write_present_rectangle(&mut count, ptr::null_mut()), vk::Result::SUCCESS);
            assert_eq!(count, 1);
            count = 0;
            assert_eq!(write_present_rectangle(&mut count, &mut rect), vk::Result::INCOMPLETE);
            count = 5;
            assert_eq!(write_present_rectangle(&mut count, &mut rect), vk::Result::SUCCESS);
        }
        assert_eq!((count, rect.extent.width), (1, u32::MAX));
    }

    #[test]
    fn creates_instance_and_reports_extensions() {
        let create = vk::InstanceCreateInfo::default();
        let mut instance = vk::Instance::null();
        let result = unsafe {
            vkCreateInstance(&create, ptr::null(), &mut instance)
        };
        assert_eq!(result, vk::Result::SUCCESS);
        assert!(!instance.as_raw().eq(&0));

        let mut count = 0u32;
        let result = unsafe {
            vkEnumerateInstanceExtensionProperties(ptr::null(), &mut count, ptr::null_mut())
        };
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(count, 3);

        let mut props = [vk::ExtensionProperties::default(); 3];
        let mut count = 3u32;
        let result = unsafe {
            vkEnumerateInstanceExtensionProperties(ptr::null(), &mut count, props.as_mut_ptr())
        };
        assert_eq!(result, vk::Result::SUCCESS);
        let names: Vec<&CStr> = props
            .iter()
            .map(|p| p.extension_name_as_c_str().unwrap())
            .collect();
        assert!(names.contains(&c"VK_KHR_get_physical_device_properties2"));
        assert!(names.contains(&c"VK_KHR_surface"));
        assert!(names.contains(&EXT_KHR_WAYLAND_SURFACE));

        unsafe {
            vkDestroyInstance(instance, ptr::null());
        }
    }

    #[test]
    fn enumerates_swapchain_extension_and_rejects_unknown_surfaces() {
        let mut count = 0u32;
        let result = unsafe {
            vkEnumerateDeviceExtensionProperties(
                vk::PhysicalDevice::null(),
                ptr::null(),
                &mut count,
                ptr::null_mut(),
            )
        };
        assert_eq!(result, vk::Result::SUCCESS);
        assert_eq!(count as usize, DEVICE_EXTENSIONS.len());
        let mut props = vec![vk::ExtensionProperties::default(); count as usize];
        let result = unsafe {
            vkEnumerateDeviceExtensionProperties(
                vk::PhysicalDevice::null(),
                ptr::null(),
                &mut count,
                props.as_mut_ptr(),
            )
        };
        assert_eq!(result, vk::Result::SUCCESS);
        for (found, wanted) in props.iter().zip(DEVICE_EXTENSIONS) {
            assert_eq!(found.extension_name_as_c_str().unwrap().to_str(), Ok(wanted.name));
            assert_eq!(found.spec_version, wanted.spec_version);
        }
        assert!(lookup_proc(c"vkResetQueryPool").is_some());
        assert!(lookup_proc(c"vkResetQueryPoolEXT").is_some());

        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        let result = unsafe {
            vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                vk::PhysicalDevice::null(),
                vk::SurfaceKHR::from_raw(1),
                &mut caps,
            )
        };
        assert_eq!(result, vk::Result::ERROR_SURFACE_LOST_KHR);
        let mut supported = 0u32;
        let result = unsafe {
            vkGetPhysicalDeviceSurfaceSupportKHR(
                vk::PhysicalDevice::null(),
                0,
                vk::SurfaceKHR::from_raw(1),
                &mut supported,
            )
        };
        assert_eq!(result, vk::Result::ERROR_INITIALIZATION_FAILED);
    }

    #[test]
    fn wayland_surface_requires_enabled_extension() {
        let create = vk::InstanceCreateInfo::default();
        let mut instance = vk::Instance::null();
        let result = unsafe { vkCreateInstance(&create, ptr::null(), &mut instance) };
        assert_eq!(result, vk::Result::SUCCESS);
        let info = vk::WaylandSurfaceCreateInfoKHR::default();
        let mut surface = vk::SurfaceKHR::null();
        let result = unsafe {
            vkCreateWaylandSurfaceKHR(instance, &info, ptr::null(), &mut surface)
        };
        assert_eq!(result, vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        assert_eq!(surface.as_raw(), 0);
        unsafe { vkDestroyInstance(instance, ptr::null()) };
    }

    #[test]
    fn enabled_wayland_extension_validates_surface_info() {
        let names = [c"VK_KHR_surface".as_ptr(), EXT_KHR_WAYLAND_SURFACE.as_ptr()];
        let create = vk::InstanceCreateInfo {
            enabled_extension_count: names.len() as u32,
            pp_enabled_extension_names: names.as_ptr(),
            ..Default::default()
        };
        let mut instance = vk::Instance::null();
        let result = unsafe { vkCreateInstance(&create, ptr::null(), &mut instance) };
        assert_eq!(result, vk::Result::SUCCESS);
        let info = vk::WaylandSurfaceCreateInfoKHR::default();
        let mut surface = vk::SurfaceKHR::null();
        let result = unsafe {
            vkCreateWaylandSurfaceKHR(instance, &info, ptr::null(), &mut surface)
        };
        assert_eq!(result, vk::Result::ERROR_INITIALIZATION_FAILED);
        assert_eq!(surface.as_raw(), 0);
        unsafe { vkDestroyInstance(instance, ptr::null()) };
    }

    #[test]
    fn properties2_chain_populates_maintenance3_and_subgroup() {
        let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut id = vk::PhysicalDeviceIDProperties {
            device_uuid: [0xaa; 16],
            driver_uuid: [0xbb; 16],
            device_luid: [0xcc; 8],
            device_node_mask: 99,
            device_luid_valid: vk::TRUE,
            ..Default::default()
        };
        maintenance.p_next =
            &mut subgroup as *mut vk::PhysicalDeviceSubgroupProperties as *mut std::ffi::c_void;
        subgroup.p_next =
            &mut id as *mut vk::PhysicalDeviceIDProperties as *mut std::ffi::c_void;
        fill_properties2_chain(
            &mut maintenance as *mut vk::PhysicalDeviceMaintenance3Properties as *mut std::ffi::c_void,
            256 * 1024 * 1024,
        );
        assert_eq!(maintenance.max_per_set_descriptors, 4096);
        assert_eq!(maintenance.max_memory_allocation_size, 256 * 1024 * 1024);
        assert_eq!(subgroup.subgroup_size, 1);
        assert_eq!(subgroup.supported_stages, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(subgroup.supported_operations, vk::SubgroupFeatureFlags::BASIC);
        assert_eq!(id.device_uuid, *b"a5vk-adreno-0508");
        assert_eq!(id.driver_uuid, *b"a5vk-xp8800-vk11");
        assert_eq!(id.device_luid, [0; 8]);
        assert_eq!(id.device_node_mask, 0);
        assert_eq!(id.device_luid_valid, vk::FALSE);
    }

    #[test]
    fn physical_device_limits_are_plausible() {
        let l = physical_limits();
        assert_eq!(l.max_image_dimension2_d, 8192);
        assert_eq!(l.max_storage_buffer_range, 1 << 27);
        assert_eq!(l.max_push_constants_size, 128);
        assert_eq!(l.max_compute_work_group_invocations, 256);
        assert_eq!(l.min_memory_map_alignment, 4096);
        assert_eq!(l.max_color_attachments, 4);
        assert!(l.buffer_image_granularity.is_power_of_two());
    }

    #[test]
    fn rejects_unknown_instance_extension_and_layer() {
        let name = CString::new("VK_EXT_does_not_exist").unwrap();
        let names = [name.as_ptr()];
        let mut create = vk::InstanceCreateInfo::default();
        create.enabled_extension_count = 1;
        create.pp_enabled_extension_names = names.as_ptr();
        let mut instance = vk::Instance::null();
        let result = unsafe { vkCreateInstance(&create, ptr::null(), &mut instance) };
        assert_eq!(result, vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        assert_eq!(instance.as_raw(), 0);

        let layer = CString::new("VK_LAYER_does_not_exist").unwrap();
        let layers = [layer.as_ptr()];
        let mut create = vk::InstanceCreateInfo::default();
        create.enabled_layer_count = 1;
        create.pp_enabled_layer_names = layers.as_ptr();
        let mut instance = vk::Instance::null();
        let result = unsafe { vkCreateInstance(&create, ptr::null(), &mut instance) };
        assert_eq!(result, vk::Result::ERROR_LAYER_NOT_PRESENT);
    }

    #[test]
    fn stencil_dynamic_values_apply_only_selected_faces_and_fields() {
        let mut values = DynamicStencilValues::default();
        set_stencil_faces(&mut values.reference, vk::StencilFaceFlags::FRONT_AND_BACK, 8);
        set_stencil_faces(&mut values.reference, vk::StencilFaceFlags::BACK, 9);
        set_stencil_faces(&mut values.compare_mask, vk::StencilFaceFlags::FRONT, 3);
        let stencil = StencilState {
            enabled: true,
            front: StencilFaceState { write_mask: 0xff, ..StencilFaceState::default() },
            back: StencilFaceState { write_mask: 0x33, ..StencilFaceState::default() },
        };
        let resolved = values.apply(stencil, StencilDynamicFlags {
            reference: true, compare_mask: true, write_mask: false,
        });
        assert_eq!(resolved.front.reference, 8);
        assert_eq!(resolved.back.reference, 9);
        assert_eq!(resolved.front.compare_mask, 3);
        assert_eq!(resolved.back.compare_mask, 0);
        assert_eq!(resolved.front.write_mask, 0xff);
        assert_eq!(resolved.back.write_mask, 0x33);
    }

    fn test_draw_op(image: u64, viewport_set: bool, scissor_set: bool) -> CommandOp {
        CommandOp::Draw {
            pipeline: 1,
            sets: Vec::new(),
            push_constants: None,
            vertex_buffers: Vec::new(),
            image,
            color_views: Arc::default(),
            depth_image: None,
            depth_view: None,
            view_mask: 0,
            viewport: Viewport {
                x: 1.0,
                y: 2.0,
                width: 3.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Scissor { x: 5, y: 6, width: 7, height: 8 },
            viewport_set,
            scissor_set,
            blend_constants: [0.0; 4],
            blend_constants_set: false,
            stencil_state: StencilState::default(),
            depth_bias: DepthBias::default(),
            draw_kind: DrawKind::NonIndexed { vertex_count: 3, first_vertex: 0 },
            instance_count: 1,
            first_instance: 0,
        }
    }

    #[test]
    fn descriptor_writes_populate_inline_push_sets() {
        let buffer_info = vk::DescriptorBufferInfo {
            buffer: vk::Buffer::from_raw(7),
            offset: 16,
            range: 64,
        };
        let mut write = vk::WriteDescriptorSet::default();
        write.dst_binding = 2;
        write.dst_array_element = 0;
        write.descriptor_count = 1;
        write.descriptor_type = vk::DescriptorType::UNIFORM_BUFFER;
        write.p_buffer_info = &buffer_info;
        let mut set = DescriptorSet::new(
            Arc::new(DescriptorLayout::from(vec![
                LayoutBinding { binding: 2, ty: vk::DescriptorType::UNIFORM_BUFFER, count: 1, stages: vk::ShaderStageFlags::ALL },
            ])),
        ).unwrap();
        apply_descriptor_writes(&mut set, &no_objects(), 1, &write);
        let binding = set.buffer(2, 0).unwrap();
        assert_eq!(binding.buffer, 7);
        assert_eq!(binding.offset, 16);
        assert_eq!(binding.range, 64);
    }

    #[test]
    fn parses_indirect_draw_arguments_and_rejects_truncation() {
        let mut bytes = Vec::new();
        for word in [6u32, 2, 3, 4, 5] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(
            parse_indirect_draw(&bytes, false),
            Some(IndirectDrawArgs::NonIndexed {
                vertex_count: 6,
                instance_count: 2,
                first_vertex: 3,
                first_instance: 4,
            })
        );
        assert_eq!(
            parse_indirect_draw(&bytes, true),
            Some(IndirectDrawArgs::Indexed {
                index_count: 6,
                instance_count: 2,
                first_index: 3,
                vertex_offset: 4,
                first_instance: 5,
            })
        );
        assert!(parse_indirect_draw(&bytes[..15], false).is_none());
        assert!(parse_indirect_draw(&bytes[..19], true).is_none());
    }

    #[test]
    fn extended_usage_is_the_usage_of_the_view_formats() {
        let query = |format, usage, flags| {
            image_format_properties_for(format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags).is_ok()
        };
        let extended = vk::ImageCreateFlags::EXTENDED_USAGE | vk::ImageCreateFlags::MUTABLE_FORMAT;
        let (storage, color) = (vk::ImageUsageFlags::STORAGE, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        let depth = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        for (format, usage) in [(vk::Format::R8G8B8A8_SRGB, storage), (vk::Format::R8G8B8A8_SNORM, color)] {
            assert!(!query(format, usage, vk::ImageCreateFlags::empty()));
            assert!(!query(format, usage, vk::ImageCreateFlags::EXTENDED_USAGE));
            assert!(query(format, usage, extended));
        }
        // Color and depth formats are not compatible, and one byte is not enough for storage.
        assert!(!query(vk::Format::R32_SFLOAT, depth, extended));
        assert!(!query(vk::Format::D32_SFLOAT, color, extended));
        assert!(!query(vk::Format::R8_UNORM, storage, extended));
    }

    #[test]
    fn depth_only_secondary_draws_inherit_zero_image_sentinel() {
        // Depth-only primary: no color image, but a depth image -> sentinel 0.
        assert_eq!(secondary_parent_target(None, Some(9)), Some(0));
        assert_eq!(secondary_parent_target(Some(5), Some(9)), Some(5));
        assert_eq!(secondary_parent_target(None, None), None);
        let secondary = vec![test_draw_op(0, false, false)];
        let merged = inherit_secondary_ops(
            secondary_parent_target(None, Some(9)),
            Some((32, 16)),
            None,
            None,
            None,
            &secondary,
        )
        .expect("depth-only secondary must not be dropped");
        match &merged[0] {
            CommandOp::Draw { image, viewport, .. } => {
                assert_eq!(*image, 0);
                assert_eq!((viewport.width, viewport.height), (32.0, 16.0));
            }
            _ => panic!("unexpected op"),
        }
    }

    #[test]
    fn same_gem_copy_snapshots_overlapping_ranges() {
        // Overlapping ranges in one buffer: the source must be read as it was
        // before the write (memmove semantics), never aliased.
        let mut buf: Vec<u8> = (0..16).collect();
        copy_ranges_in_buffer(&mut buf, (0, 8), (4, 8), |src, dst| {
            dst.copy_from_slice(src);
            Ok(())
        })
        .unwrap();
        assert_eq!(&buf[..12], &[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&buf[12..], &[12, 13, 14, 15]);
        // Identical source and destination range.
        let mut same: Vec<u8> = (0..8).collect();
        copy_ranges_in_buffer(&mut same, (0, 8), (0, 8), |src, dst| {
            dst.copy_from_slice(src);
            Ok(())
        })
        .unwrap();
        assert_eq!(same, (0..8).collect::<Vec<u8>>());
        // Out-of-range or overflowing ranges are rejected before copying.
        let mut small = vec![0u8; 8];
        assert!(copy_ranges_in_buffer(&mut small, (4, 8), (0, 4), |_, _| Ok(())).is_err());
        assert!(copy_ranges_in_buffer(&mut small, (u64::MAX, 2), (0, 4), |_, _| Ok(())).is_err());
    }

    #[test]
    fn baked_pipeline_state_wins_over_command_buffer_state() {
        // Dynamic state takes the command buffer value when it was set.
        assert!(cb_state_applies(true, false, true));
        assert!(!cb_state_applies(true, false, false));
        // A pipeline that bakes the state ignores stale command-buffer state.
        assert!(!cb_state_applies(false, true, true));
        // Neither baked nor dynamic: keep honoring the command buffer value.
        assert!(cb_state_applies(false, false, true));
    }

    #[test]
    fn first_color_view_follows_subpass_colors_not_attachment_zero() {
        // Attachments: 0 = resolve target, 1 = depth, 2 = color.
        let views = [100u64, 101, 102];
        assert_eq!(first_color_view(&[2], &views), Some(102));
        // Unused (VK_ATTACHMENT_UNUSED) entries are skipped.
        assert_eq!(first_color_view(&[u32::MAX, 2], &views), Some(102));
        // Depth-only subpass: no color view even though attachments exist.
        assert_eq!(first_color_view(&[], &views), None);
        assert_eq!(first_color_view(&[u32::MAX], &views), None);
    }

    #[test]
    fn the_command_buffer_sets_the_depth_bias() {
        let mut cb = test_command_buffer(vk::CommandBufferLevel::PRIMARY);
        let handle = vk::CommandBuffer::from_raw(&mut *cb as *mut CommandBuffer as u64);
        unsafe { vkCmdSetDepthBias(handle, 2.0, 0.5, 1.5) };
        let pipeline = DepthBias { enabled: true, constant: 9.0, clamp: 9.0, slope: 9.0 };
        assert_eq!(cb.depth_bias.for_pipeline(pipeline, false), pipeline);
        assert_eq!(cb.depth_bias.for_pipeline(pipeline, true),
            DepthBias { enabled: true, constant: 2.0, clamp: 0.5, slope: 1.5 });
        // The pipeline decides if there is a bias.
        assert!(!cb.depth_bias.for_pipeline(DepthBias::default(), true).enabled);
        cb.reset();
        assert_eq!(cb.depth_bias, DepthBias::default());
    }

    #[test]
    fn secondary_draws_inherit_parent_image_and_unset_dynamic_state() {
        let secondary = vec![test_draw_op(0, false, true)];
        let parent_viewport = Viewport {
            x: 10.0,
            y: 20.0,
            width: 30.0,
            height: 40.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let merged = inherit_secondary_ops(
            Some(77),
            Some((128, 64)),
            Some(parent_viewport),
            Some(Scissor { x: 1, y: 1, width: 100, height: 100 }),
            Some([0.1, 0.2, 0.3, 0.4]),
            &secondary,
        )
        .expect("draw op should inherit primary render image");
        match &merged[0] {
            CommandOp::Draw {
                image,
                viewport,
                scissor,
                viewport_set,
                scissor_set,
                blend_constants,
                blend_constants_set,
                ..
            } => {
                assert_eq!(*image, 77);
                assert_eq!(*viewport, parent_viewport);
                assert_eq!(*scissor, Scissor { x: 5, y: 6, width: 7, height: 8 });
                assert!(!viewport_set);
                assert!(scissor_set);
                assert_eq!(*blend_constants, [0.1, 0.2, 0.3, 0.4]);
                assert!(!blend_constants_set);
            }
            _ => panic!("unexpected op"),
        }
        // When neither secondary nor parent set dynamic viewport/scissor, fall back
        // to the primary render attachment extent rather than keeping 0x0.
        let unset_both = vec![test_draw_op(0, false, false)];
        let fallback = inherit_secondary_ops(
            Some(77),
            Some((128, 64)),
            None,
            None,
            None,
            &unset_both,
        )
        .expect("draw op should fall back to parent render image extent");
        match &fallback[0] {
            CommandOp::Draw { viewport, scissor, .. } => {
                assert_eq!(
                    *viewport,
                    Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: 128.0,
                        height: 64.0,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }
                );
                assert_eq!(*scissor, Scissor { x: 0, y: 0, width: 128, height: 64 });
            }
            _ => panic!("unexpected op"),
        }
        assert!(inherit_secondary_ops(None, None, None, None, None, &secondary).is_none());
        assert!(inherit_secondary_ops(None, None, None, None, None, &[]).unwrap().is_empty());
    }

    #[test]
    fn a_write_encodes_each_descriptor_type() {
        let memory = Some(BoundMemory { memory: 9, offset: 0x100, gpu_addr: 0x1_0000_1000 });
        let buffers = HashMap::from([
            (1, Buffer { size: 256, _usage: vk::BufferUsageFlags::UNIFORM_BUFFER, memory }),
            (2, Buffer { size: 256, _usage: vk::BufferUsageFlags::UNIFORM_BUFFER, memory: None }),
        ]);
        let (format, extent) = (vk::Format::R8G8B8A8_UNORM, vk::Extent3D { width: 8, height: 8, depth: 1 });
        let (bpp, row_pitch, _, size) = image_geometry(vk::ImageType::TYPE_2D, format, extent, 1, 1, 1).unwrap();
        let images = HashMap::from([(3, Image {
            image_type: vk::ImageType::TYPE_2D, flags: vk::ImageCreateFlags::empty(),
            format, extent, mip_levels: 1, array_layers: 1, samples: 1,
            _tiling: vk::ImageTiling::OPTIMAL, _usage: vk::ImageUsageFlags::SAMPLED,
            _bytes_per_pixel: bpp, row_pitch, size, layouts: LayoutTracker::new(), memory,
        })]);
        let image_views = HashMap::from([(4, ImageView {
            image: 3, view_type: vk::ImageViewType::TYPE_2D, format, aspect: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
            components: vk::ComponentMapping::default(),
        })]);
        let samplers = HashMap::from([(5, Sampler {
            mag_filter: vk::Filter::LINEAR, min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST, address_modes: [vk::SamplerAddressMode::REPEAT; 3],
            lod_bias: 0.0, min_lod: 0.0, max_lod: 1.0, unnormalized_coordinates: false,
            anisotropy_enable: false, max_anisotropy: 1.0, compare_enable: false,
            compare_op: vk::CompareOp::NEVER, border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        })]);
        let objects = DescriptorObjects { buffers: &buffers, images: &images, image_views: &image_views, samplers: &samplers, ..no_objects() };

        let Encoded::Buffer(Ok(buffer)) = objects.encode(Descriptor::Buffer(BufferBinding { buffer: 1, offset: 64, range: 64 }))
            else { panic!("not a buffer") };
        let resolved = resolved_buffer(&buffer, 128).unwrap();
        assert_eq!((resolved.memory_id, resolved.memory_offset, resolved.gpu_addr, resolved.size),
            (9, 0x100 + 192, 0x1_0000_1000 + 192, 64));
        assert!(resolved_buffer(&buffer, 192).is_err());
        let whole = Descriptor::Buffer(BufferBinding { buffer: 1, offset: 64, range: vk::WHOLE_SIZE });
        assert!(matches!(objects.encode(whole), Encoded::Buffer(Ok(buffer)) if buffer.size_at(0) == Some(192)));
        // An invalid descriptor is an error only for a shader that uses it.
        for buffer in [2, 77] {
            assert_eq!(objects.encode(Descriptor::Buffer(BufferBinding { buffer, offset: 0, range: 64 })),
                Encoded::Buffer(Err(vk::Result::ERROR_UNKNOWN)));
        }

        let words = pack_texture_descriptor(&images[&3], &image_views[&4], 0x1_0000_1000).unwrap();
        let sampler = Ok(pack_sampler_descriptor(&samplers[&5]));
        assert_eq!(objects.encode(Descriptor::Image(ImageBinding { image_view: 4, sampler: 5 })),
            Encoded::Image { texture: Ok(EncodedTexture { words, memory_id: 9 }), sampler });
        // A sampler descriptor has no image.
        assert_eq!(objects.encode(Descriptor::Image(ImageBinding { image_view: 0, sampler: 5 })),
            Encoded::Image { texture: Err(vk::Result::ERROR_UNKNOWN), sampler });
        assert_eq!(objects.encode(Descriptor::TexelView(6)), Encoded::TexelView(Err(vk::Result::ERROR_UNKNOWN)));
    }

    #[test]
    fn descriptor_slots_count_bindings_of_other_stages() {
        let binding = |binding, count, stages| LayoutBinding { binding, ty: vk::DescriptorType::UNIFORM_BUFFER, count, stages };
        let set = Arc::new(DescriptorLayout::from(vec![
            binding(0, 2, vk::ShaderStageFlags::VERTEX),
            binding(3, 2, vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
        ]));
        let layout = PipelineLayout { set_layouts: vec![set.clone(), set], push_ranges: Vec::new() };
        let slots = |bindings: Vec<DescriptorBinding>| bindings.iter()
            .map(|b| (b.map.set, b.map.binding, b.array_element, b.slot)).collect::<Vec<_>>();
        let expected = [(0, 3, 0, 2), (0, 3, 1, 3), (1, 3, 0, 2), (1, 3, 1, 3)];
        assert_eq!(slots(graphics_binding_maps(&layout, vk::ShaderStageFlags::FRAGMENT, true, false).unwrap().1), expected);
        assert_eq!(slots(compute_binding_maps(&layout, true).unwrap().1), expected);
    }

    #[test]
    fn pack_texture_descriptor_handles_single_mip_sampled_views() {
        let make_img = |image_type, width, height, depth, array_layers| {
            let format = vk::Format::R8G8B8A8_UNORM;
            let extent = vk::Extent3D { width, height, depth };
            let (bpp, row_pitch, _, size) = image_geometry(image_type, format, extent, 1, array_layers, 1).unwrap();
            Image {
                image_type,
                flags: vk::ImageCreateFlags::empty(),
                format, extent, mip_levels: 1, array_layers, samples: 1,
                _tiling: vk::ImageTiling::OPTIMAL,
                _usage: vk::ImageUsageFlags::SAMPLED,
                _bytes_per_pixel: bpp, row_pitch, size,
                layouts: LayoutTracker::new(), memory: None,
            }
        };
        let make_view = |view_type, base_array_layer, layer_count| ImageView {
            image: 1, view_type, format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer, layer_count,
            components: vk::ComponentMapping::default(),
        };
        let image = make_img(vk::ImageType::TYPE_1D, 8, 1, 1, 4);
        let view = make_view(vk::ImageViewType::TYPE_1D_ARRAY, 1, 2);
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!(descriptor[2] >> 29, 0);
        assert_eq!(descriptor[3] & 0x3fff, 1);
        assert_eq!(descriptor[4], 0x2000);
        assert_eq!(descriptor[5] >> 17, 2);

        let image = make_img(vk::ImageType::TYPE_2D, 8, 8, 1, 6);
        let view = make_view(vk::ImageViewType::CUBE, 0, 6);
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!(descriptor[2] >> 29, 2);
        assert_eq!(descriptor[3] & 0x3fff, 1);
        assert_eq!(descriptor[5] >> 17, 1);

        // Each cube has six faces. A cube-array descriptor counts cubes,
        // but retains the pitch of a single face, as in Mesa fd5_texture.c.
        let image = make_img(vk::ImageType::TYPE_2D, 8, 8, 1, 18);
        let view = make_view(vk::ImageViewType::CUBE_ARRAY, 6, 12);
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!(descriptor[2] >> 29, 2);
        assert_eq!(descriptor[3] & 0x3fff, 1);
        assert_eq!(descriptor[5] >> 17, 2);
        assert_eq!(descriptor[4], 0x7000);

        let mut image = make_img(vk::ImageType::TYPE_2D, 129, 8, 1, 1);
        image.samples = 4;
        let geometry = image_geometry_of(&image).unwrap();
        image.row_pitch = geometry.row_pitch;
        image.size = geometry.size;
        let view = make_view(vk::ImageViewType::TYPE_2D, 0, 1);
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!((descriptor[0] >> 20) & 3, 2);
        assert_eq!(descriptor[1], 129 | (8 << 15));
        assert_eq!((descriptor[2] >> 7) & 0x3f_ffff, geometry.row_pitch as u32);

        let image = make_img(vk::ImageType::TYPE_3D, 8, 8, 4, 1);
        let view = make_view(vk::ImageViewType::TYPE_3D, 0, 1);
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!(descriptor[2] >> 29, 3);
        assert_eq!(descriptor[3] & 0x3fff, 1);
        assert_eq!(descriptor[5] >> 17, 4);

        // One layer of 64 MiB or more does not fit in the array pitch field. A
        // view of one layer does not use the field.
        for side in [4096, 8192] {
            let image = make_img(vk::ImageType::TYPE_2D, side, side, 1, 1);
            let view = make_view(vk::ImageViewType::TYPE_2D, 0, 1);
            let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
            assert_eq!(descriptor[1], side | (side << 15));
            assert_eq!((descriptor[2] >> 7) & 0x3f_ffff, side * 4);
            assert_eq!(descriptor[3] & 0x3fff, 0);
            assert_eq!(descriptor[5] >> 17, 1);
        }
        let image = make_img(vk::ImageType::TYPE_2D, 4096, 4096, 1, 2);
        let view = make_view(vk::ImageViewType::TYPE_2D_ARRAY, 0, 2);
        assert!(pack_texture_descriptor(&image, &view, 0x1000).is_err());
        let encodable = |image: &Image, layers| view_layers_are_encodable(image, view.view_type, 0, layers).unwrap();
        assert!(!encodable(&image, 2));
        assert!(encodable(&image, 1));
        assert!(encodable(&make_img(vk::ImageType::TYPE_2D, 2048, 2048, 1, 2), 2));
        // Two slices of a volume of 64 MiB, as a render target.
        assert!(encodable(&make_img(vk::ImageType::TYPE_3D, 256, 256, 256, 1), 2));

        let (sampled, color) = (vk::ImageUsageFlags::SAMPLED, vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert!(only_read_as_texture(sampled | vk::ImageUsageFlags::TRANSFER_DST));
        assert!(!only_read_as_texture(sampled | color));
        assert!(!only_read_as_texture(sampled | vk::ImageUsageFlags::STORAGE));
        assert!(!only_read_as_texture(color));
        let mut narrowed = vk::ImageViewUsageCreateInfo::default().usage(sampled);
        let info = vk::ImageViewCreateInfo::default();
        assert_eq!(unsafe { view_usage(&info) }, None);
        assert_eq!(unsafe { view_usage(&info.push_next(&mut narrowed)) }, Some(sampled));

        // Bevy's tonemapping LUT is a 48³ RGB9E5 sampled volume.
        let format = vk::Format::E5B9G9R9_UFLOAT_PACK32;
        let image = Image { format, ..make_img(vk::ImageType::TYPE_3D, 48, 48, 48, 1) };
        let view = ImageView { format, ..make_view(vk::ImageViewType::TYPE_3D, 0, 1) };
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!((descriptor[0] >> 22) & 0xff, 0x35);
        assert_eq!(descriptor[5] >> 17, 48);

        let mut image = make_img(vk::ImageType::TYPE_2D, 129, 19, 1, 2);
        image.mip_levels = 4;
        image.size = image_geometry(image.image_type, image.format, image.extent, 4, 2, 1).unwrap().3;
        let mut view = make_view(vk::ImageViewType::TYPE_2D_ARRAY, 1, 1);
        view.base_mip_level = 1;
        view.level_count = 3;
        let descriptor = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
        assert_eq!((descriptor[0] >> 16) & 0xf, 2);
        assert_eq!(descriptor[2] & 0xf, 2);
        assert_eq!((descriptor[2] >> 7) & 0x3f_ffff, 512);
        assert_eq!(descriptor[4] as u64, 0x1000 + image.size / 2 + 768 * 19);
    }

    #[test]
    fn compute_samplers_do_not_read_border_colors() {
        let wrap = |modes: [vk::SamplerAddressMode; 3]| {
            modes.iter().zip([5, 8, 11]).fold(0xfff8_c01f, |word, (mode, shift)| word | sampler_wrap(*mode) << shift)
        };
        let (border, edge, repeat) = (
            vk::SamplerAddressMode::CLAMP_TO_BORDER,
            vk::SamplerAddressMode::CLAMP_TO_EDGE,
            vk::SamplerAddressMode::MIRRORED_REPEAT,
        );
        assert_eq!(compute_sampler_descriptor([wrap([border, repeat, border]), 1, 2, 3]), [wrap([edge, repeat, edge]), 1, 2, 3]);
        assert_eq!(compute_sampler_descriptor([wrap([repeat; 3]), 1, 2, 3]), [wrap([repeat; 3]), 1, 2, 3]);
    }

    /// The border color uses the components in memory order. Stencil must be
    /// the first one, or opaque black gives its alpha as the stencil value.
    #[test]
    fn stencil_views_read_the_red_component() {
        let extent = vk::Extent3D { width: 64, height: 32, depth: 1 };
        let format = vk::Format::D24_UNORM_S8_UINT;
        let (bpp, row_pitch, _, size) = image_geometry(vk::ImageType::TYPE_2D, format, extent, 1, 1, 1).unwrap();
        let image = Image {
            image_type: vk::ImageType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            format, extent, mip_levels: 1, array_layers: 1, samples: 1,
            _tiling: vk::ImageTiling::OPTIMAL,
            _usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            _bytes_per_pixel: bpp, row_pitch, size,
            layouts: LayoutTracker::new(), memory: None,
        };
        let mut view = test_attachment_view(1, 0, 0);
        (view.format, view.aspect) = (format, vk::ImageAspectFlags::STENCIL);
        let words = pack_texture_descriptor(&image, &view, 0x10000).unwrap();
        assert_eq!((words[0] >> 22) & 0xff, 0x33); // TFMT5_8_8_8_8_UINT
        assert_eq!(words[0] >> 30, 3); // XYZW
        assert_eq!((words[0] >> 4) & 7, 0); // red
    }

    #[test]
    fn depth_views_use_tiled_texture_format_and_shadow_compare() {
        for (format, tfmt) in [(vk::Format::D16_UNORM, 0x15), (vk::Format::D32_SFLOAT, 0x4a)] {
            let extent = vk::Extent3D { width: 64, height: 32, depth: 1 };
            let (bpp, row_pitch, _, size) = image_geometry(vk::ImageType::TYPE_2D, format, extent, 1, 1, 1).unwrap();
            let image = Image {
                image_type: vk::ImageType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                format, extent, mip_levels: 1, array_layers: 1, samples: 1,
                _tiling: vk::ImageTiling::OPTIMAL,
                _usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                _bytes_per_pixel: bpp, row_pitch, size,
                layouts: LayoutTracker::new(), memory: None,
            };
            let view = ImageView {
                image: 1, view_type: vk::ImageViewType::TYPE_2D, format,
                aspect: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                components: vk::ComponentMapping::default(),
            };
            let words = pack_texture_descriptor(&image, &view, 0x1000).unwrap();
            assert_eq!(words[0] & 3, 3);
            assert_eq!((words[0] >> 22) & 0xff, tfmt);
            assert_ne!(words[3] & (1 << 27), 0, "tiled depth view should set TILE_ALL");
            let feats = format_properties(format).optimal_tiling_features;
            assert!(feats.contains(
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::TRANSFER_SRC
                    | vk::FormatFeatureFlags::TRANSFER_DST
                    | vk::FormatFeatureFlags::BLIT_SRC
                    | vk::FormatFeatureFlags::BLIT_DST
            ));
            assert!(texel_buffer_format(format).is_none());
        }
        // Depth blit affine UV mapping: offset copy, 2x scale, and X flip.
        let (p_copy, sc_copy) = depth_blit_uv_params(4, 2, 36, 18, 8, 6, 40, 22, 64, 32).unwrap();
        assert_eq!(sc_copy, Scissor { x: 8, y: 6, width: 32, height: 16 });
        assert!(((8.5 - p_copy[0]) * p_copy[2] - 4.5 / 64.0).abs() < 1e-6);
        assert!(((6.5 - p_copy[1]) * p_copy[3] - 2.5 / 32.0).abs() < 1e-6);
        let (p_flip, sc_flip) = depth_blit_uv_params(16, 0, 0, 16, 0, 0, 16, 16, 16, 16).unwrap();
        assert_eq!(sc_flip, Scissor { x: 0, y: 0, width: 16, height: 16 });
        assert!(((0.5 - p_flip[0]) * p_flip[2] - 15.5 / 16.0).abs() < 1e-6);
        assert!(((15.5 - p_flip[0]) * p_flip[2] - 0.5 / 16.0).abs() < 1e-6);
        let mut sampler = Sampler {
            mag_filter: vk::Filter::NEAREST, min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_modes: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            lod_bias: 0.0, min_lod: 0.0, max_lod: 0.0,
            unnormalized_coordinates: false, anisotropy_enable: false, max_anisotropy: 1.0,
            compare_enable: true, compare_op: vk::CompareOp::LESS_OR_EQUAL,
            border_color: vk::BorderColor::FLOAT_OPAQUE_WHITE,
        };
        let packed = pack_sampler_descriptor(&sampler);
        assert_eq!((packed[1] >> 1) & 7, 3);
        assert_eq!(packed[2], 4 << 7); // FLOAT_OPAQUE_WHITE -> entry 4 * 0x80
        sampler.compare_enable = false;
        sampler.border_color = vk::BorderColor::FLOAT_OPAQUE_BLACK;
        let packed2 = pack_sampler_descriptor(&sampler);
        assert_eq!((packed2[1] >> 1) & 7, 0);
        assert_eq!(packed2[2], 2 << 7); // FLOAT_OPAQUE_BLACK -> entry 2 * 0x80
        assert!(standard_border_color_index(vk::BorderColor::FLOAT_CUSTOM_EXT).is_none());
        assert!(standard_border_color_index(vk::BorderColor::INT_CUSTOM_EXT).is_none());
    }

    #[test]
    fn image_geometry_handles_1d_3d_cube_and_keeps_d16_constraints() {
        // 1D image with array layers
        let g1d = image_geometry(
            vk::ImageType::TYPE_1D,
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent3D { width: 16, height: 1, depth: 1 },
            1,
            4,
            1,
        )
        .expect("1D array geometry");
        assert_eq!(g1d, (4, 256, 256, 4 * 4096));
        // 3D image with 2 mip levels (4x2x2 + 2x1x1)
        let g3d = image_geometry(
            vk::ImageType::TYPE_3D,
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent3D { width: 4, height: 2, depth: 2 },
            2,
            1,
            1,
        )
        .expect("3D mip geometry");
        assert_eq!(g3d, (4, 256, 4096, 3 * 4096));
        // Cube-compatible 2D image (6 layers)
        let gcube = image_geometry(
            vk::ImageType::TYPE_2D,
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent3D { width: 8, height: 8, depth: 1 },
            1,
            6,
            1,
        )
        .expect("cube geometry");
        assert_eq!(gcube, (4, 256, 2048, 6 * 4096));
        // D16_UNORM still pads tiled rows to 16 and rejects 3D depth > 1
        let gd16 = image_geometry(
            vk::ImageType::TYPE_2D,
            vk::Format::D16_UNORM,
            vk::Extent3D { width: 129, height: 17, depth: 1 },
            1,
            1,
            1,
        )
        .expect("D16 2D geometry");
        assert_eq!(gd16, (2, 512, 512 * 32, 512 * 32));
        assert!(image_geometry(
            vk::ImageType::TYPE_3D,
            vk::Format::D16_UNORM,
            vk::Extent3D { width: 8, height: 8, depth: 2 },
            1,
            1,
            1,
        )
        .is_none());
    }

    #[test]
    fn r32_storage_texels_advertise_only_supported_atomic_formats() {
        for format in [vk::Format::R32_UINT, vk::Format::R32_SINT, vk::Format::R32_SFLOAT] {
            let features = format_properties(format).buffer_features;
            assert!(features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER));
            assert_eq!(features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER_ATOMIC),
                format != vk::Format::R32_SFLOAT);
        }
        assert!(format_properties(vk::Format::R16_UINT).buffer_features
            .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER));
        assert!(!format_properties(vk::Format::R16_UINT).buffer_features
            .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER_ATOMIC));
        assert!(!format_properties(vk::Format::R32G32B32_UINT).buffer_features
            .contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER));
    }

    #[test]
    fn packed_rgba8_aliases_share_supported_features() {
        for (packed, unpacked) in [
            (vk::Format::A8B8G8R8_UNORM_PACK32, vk::Format::R8G8B8A8_UNORM),
            (vk::Format::A8B8G8R8_UINT_PACK32, vk::Format::R8G8B8A8_UINT),
            (vk::Format::A8B8G8R8_SRGB_PACK32, vk::Format::R8G8B8A8_SRGB),
            (vk::Format::A8B8G8R8_SNORM_PACK32, vk::Format::R8G8B8A8_SNORM),
        ] {
            let p = format_properties(packed);
            let u = format_properties(unpacked);
            assert_eq!(p.linear_tiling_features.as_raw(), u.linear_tiling_features.as_raw());
            assert_eq!(p.optimal_tiling_features.as_raw(), u.optimal_tiling_features.as_raw());
            assert_eq!(p.buffer_features.as_raw(), u.buffer_features.as_raw());
            assert_eq!(color_format_from_vk(packed), color_format_from_vk(unpacked));
        }
        assert!(format_properties(vk::Format::A8B8G8R8_UNORM_PACK32)
            .buffer_features.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER));
    }

    #[test]
    fn vertex_buffer_format_features_match_vertex_format_table() {
        assert!(format_properties(vk::Format::R32G32B32_SFLOAT)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
        assert!(format_properties(vk::Format::B8G8R8A8_UNORM)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
        assert!(format_properties(vk::Format::R32G32B32_UINT)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
        assert!(format_properties(vk::Format::R32G32B32_SINT)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
        assert!(format_properties(vk::Format::R16_SFLOAT)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
        assert!(format_properties(vk::Format::R8G8B8A8_UNORM)
            .buffer_features
            .contains(
                vk::FormatFeatureFlags::VERTEX_BUFFER
                    | vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
                    | vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER
            ));
        assert!(!format_properties(vk::Format::D32_SFLOAT)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER));
    }

    #[test]
    fn fill_buffer_resolves_whole_size_and_validates_alignment() {
        assert_eq!(resolve_fill_size(64, 0, vk::WHOLE_SIZE), Some(64));
        assert_eq!(resolve_fill_size(66, 4, vk::WHOLE_SIZE), Some(60));
        assert_eq!(resolve_fill_size(64, 4, 16), Some(16));
        assert_eq!(resolve_fill_size(64, 2, vk::WHOLE_SIZE), None);
        assert_eq!(resolve_fill_size(64, 0, 0), None);
        assert_eq!(resolve_fill_size(64, 0, 68), None);
    }

    #[test]
    fn attachment_subresource_resolves_depth_and_color_mip_and_layer() {
        let d16_geom = ImageGeometry::new_with_samples(
            vk::Format::D16_UNORM,
            64,
            64,
            3,
            4,
            1,
        )
        .unwrap();
        let d16_image = Image {
            image_type: vk::ImageType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            format: vk::Format::D16_UNORM,
            extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
            mip_levels: 3,
            array_layers: 4,
            samples: 1,
            _tiling: vk::ImageTiling::OPTIMAL,
            _usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            _bytes_per_pixel: d16_geom.bpp,
            row_pitch: d16_geom.row_pitch,
            size: d16_geom.size,
            layouts: LayoutTracker::new(),
            memory: None,
        };
        let d16_view = ImageView {
            image: 1,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::D16_UNORM,
            aspect: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 1,
            level_count: 1,
            base_array_layer: 2,
            layer_count: 1,
            components: vk::ComponentMapping::default(),
        };
        let (addr, w, h, pitch, slice_pitch) =
            attachment_subresource(&d16_image, 0x1000_0000, Some(&d16_view)).unwrap();
        assert_eq!(w, 32);
        assert_eq!(h, 32);
        assert_eq!(
            addr,
            0x1000_0000 + d16_geom.subresource_offset(1, 2).unwrap()
        );
        assert_eq!(u64::from(pitch), d16_geom.mip_extent(1).unwrap().2);
        assert_eq!(u64::from(slice_pitch), d16_geom.mip_slice_pitch(1).unwrap());

        // Mip 0 on a multi-mip image must still compute mip-0 slice_pitch via ImageGeometry,
        // not total_size / array_layers, and 3D views must be rejected.
        let (_, _, _, _, mip0_slice_pitch) =
            attachment_subresource(&d16_image, 0x1000_0000, None).unwrap();
        assert_eq!(u64::from(mip0_slice_pitch), d16_geom.mip_slice_pitch(0).unwrap());
        // The faces of a cube view are its layers.
        let cube_view = ImageView { view_type: vk::ImageViewType::CUBE, ..d16_view };
        assert_eq!(attachment_subresource(&d16_image, 0x1000_0000, Some(&cube_view)).unwrap().0, addr);
        let bad_view = ImageView { view_type: vk::ImageViewType::TYPE_3D, ..d16_view };
        assert_eq!(
            attachment_subresource(&d16_image, 0x1000_0000, Some(&bad_view)),
            Err(vk::Result::ERROR_FEATURE_NOT_PRESENT)
        );

        let line_geom = ImageGeometry::new_with_samples(vk::Format::R8G8B8A8_UNORM, 64, 1, 2, 4, 1).unwrap();
        let line_image = Image {
            image_type: vk::ImageType::TYPE_1D,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D { width: 64, height: 1, depth: 1 },
            mip_levels: 2,
            _bytes_per_pixel: line_geom.bpp,
            row_pitch: line_geom.row_pitch,
            size: line_geom.size,
            layouts: LayoutTracker::new(),
            ..d16_image
        };
        let line_view = ImageView {
            view_type: vk::ImageViewType::TYPE_1D_ARRAY,
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            ..d16_view
        };
        let line = attachment_subresource(&line_image, 0x1000_0000, Some(&line_view)).unwrap();
        assert_eq!((line.0, line.1, line.2), (0x1000_0000 + line_geom.subresource_offset(1, 2).unwrap(), 32, 1));
        let flat_view = ImageView { view_type: vk::ImageViewType::TYPE_2D, ..line_view };
        assert!(attachment_subresource(&line_image, 0x1000_0000, Some(&flat_view)).is_err());

        // 3D image with TYPE_2D_ARRAY_COMPATIBLE renders into the selected z slice.
        let vol_geom = ImageGeometry::new_3d(vk::Format::R8G8B8A8_UNORM, 16, 8, 4, 2, 1, 1).unwrap();
        let vol_image = Image {
            image_type: vk::ImageType::TYPE_3D,
            flags: vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D { width: 16, height: 8, depth: 4 },
            mip_levels: 2,
            array_layers: 1,
            samples: 1,
            _tiling: vk::ImageTiling::OPTIMAL,
            _usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            _bytes_per_pixel: vol_geom.bpp,
            row_pitch: vol_geom.row_pitch,
            size: vol_geom.size,
            layouts: LayoutTracker::new(),
            memory: None,
        };
        let vol_view = ImageView {
            image: 2,
            view_type: vk::ImageViewType::TYPE_2D_ARRAY,
            format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 2,
            layer_count: 2,
            components: vk::ComponentMapping::default(),
        };
        let (vaddr, vw, vh, vpitch, vslice) =
            attachment_subresource(&vol_image, 0x2000_0000, Some(&vol_view)).unwrap();
        assert_eq!((vw, vh), (16, 8));
        assert_eq!(vaddr, 0x2000_0000 + vol_geom.subresource_slice_offset(0, 0, 2).unwrap());
        assert_eq!(u64::from(vpitch), vol_geom.mip_extent(0).unwrap().2);
        assert_eq!(u64::from(vslice), vol_geom.mip_slice_pitch(0).unwrap());
        let plain_3d = Image { flags: vk::ImageCreateFlags::empty(), ..vol_image };
        assert_eq!(
            attachment_subresource(&plain_3d, 0x2000_0000, Some(&vol_view)),
            Err(vk::Result::ERROR_FEATURE_NOT_PRESENT)
        );
    }
}

#[cfg(test)]
mod panic_tests {
    use super::testing::*;
    use super::*;
    use crate::boundary::inject;

    fn create_buffer(device: vk::Device) -> Result<vk::Buffer, vk::Result> {
        let info = vk::BufferCreateInfo::default().size(64);
        let mut buffer = vk::Buffer::null();
        let create = proc::<vk::PFN_vkCreateBuffer>(c"vkCreateBuffer");
        unsafe { create(device, &info, ptr::null(), &mut buffer) }.result().map(|()| buffer)
    }

    fn proc<F: Copy>(name: &CStr) -> F {
        let function = unsafe { vk_icdGetInstanceProcAddr(vk::Instance::null(), name.as_ptr()) }.unwrap();
        assert_eq!(std::mem::size_of::<F>(), std::mem::size_of_val(&function));
        unsafe { std::mem::transmute_copy(&function) }
    }

    fn destroy_buffer(device: vk::Device, buffer: vk::Buffer) {
        unsafe { proc::<vk::PFN_vkDestroyBuffer>(c"vkDestroyBuffer")(device, buffer, ptr::null()) }
    }

    fn destroy_device(device: vk::Device) {
        unsafe { proc::<vk::PFN_vkDestroyDevice>(c"vkDestroyDevice")(device, ptr::null()) }
    }

    fn wait_idle(device: vk::Device) -> vk::Result {
        unsafe { proc::<vk::PFN_vkDeviceWaitIdle>(c"vkDeviceWaitIdle")(device) }
    }

    fn create_fence(device: vk::Device) -> vk::Fence {
        let mut fence = vk::Fence::null();
        let info = vk::FenceCreateInfo::default();
        let create = proc::<vk::PFN_vkCreateFence>(c"vkCreateFence");
        assert_eq!(unsafe { create(device, &info, ptr::null(), &mut fence) }, vk::Result::SUCCESS);
        fence
    }

    fn wait_fence(device: vk::Device, fence: vk::Fence) -> vk::Result {
        let wait = proc::<vk::PFN_vkWaitForFences>(c"vkWaitForFences");
        unsafe { wait(device, 1, &fence, vk::TRUE, u64::MAX) }
    }

    #[test]
    fn panic_with_the_device_lock_held_loses_the_device() {
        let device = device_without_gpu();
        let buffer = create_buffer(device).unwrap();
        inject::arm(inject::LOCK_HELD);
        // vkCreateBuffer does not permit VK_ERROR_DEVICE_LOST.
        assert_eq!(create_buffer(device), Err(vk::Result::ERROR_UNKNOWN));
        assert_eq!(create_buffer(device), Err(vk::Result::ERROR_UNKNOWN));
        assert_eq!(wait_idle(device), vk::Result::ERROR_DEVICE_LOST);
        destroy_buffer(device, buffer);
        destroy_device(device);
    }

    #[test]
    fn a_waiter_gets_the_lock_between_two_commands() {
        let device = device_without_gpu();
        let state = Arc::clone(&device_from_handle(device).unwrap().state);
        let mut held = state.lock_state();
        let (done, created) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let _ = done.send(create_buffer(device).is_ok());
        });
        // As the queue thread does: never give the lock up for another reason.
        let start = Instant::now();
        let mut result = None;
        while result.is_none() && start.elapsed() < Duration::from_secs(5) {
            held = yield_to_waiters(&state, held);
            result = created.try_recv().ok();
        }
        drop(held);
        thread.join().unwrap();
        assert_eq!(result, Some(true), "the waiter did not get the lock");
        destroy_device(device);
    }

    #[test]
    fn destroy_buffer_does_not_wait_for_the_device_lock() {
        let device = device_without_gpu();
        let buffer = create_buffer(device).unwrap();
        let state = Arc::clone(&device_from_handle(device).unwrap().state);
        let held = state.lock_state();
        let (done, destroyed) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            destroy_buffer(device, buffer);
            let _ = done.send(());
        });
        let result = destroyed.recv_timeout(std::time::Duration::from_secs(5));
        drop(held);
        thread.join().unwrap();
        assert!(result.is_ok(), "vkDestroyBuffer waited for the device lock");
        // The next creation removes the entry.
        let other = create_buffer(device).unwrap();
        assert_ne!(other, buffer);
        let ids: Vec<u64> = state.lock_state().buffers.keys().copied().collect();
        assert_eq!(ids, [other.as_raw()]);
        destroy_device(device);
    }

    #[test]
    fn bind_descriptor_sets_does_not_wait_for_the_device_lock() {
        let device = device_without_gpu();
        let create_layout = proc::<vk::PFN_vkCreateDescriptorSetLayout>(c"vkCreateDescriptorSetLayout");
        let layouts = [vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, vk::DescriptorType::UNIFORM_BUFFER].map(|ty| {
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::VERTEX)];
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
            let mut layout = vk::DescriptorSetLayout::null();
            assert_eq!(unsafe { create_layout(device, &info, ptr::null(), &mut layout) }, vk::Result::SUCCESS);
            layout
        });
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, descriptor_count: 3 }];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(3).pool_sizes(&sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        let mut pool = vk::DescriptorPool::null();
        let create_pool = proc::<vk::PFN_vkCreateDescriptorPool>(c"vkCreateDescriptorPool");
        assert_eq!(unsafe { create_pool(device, &info, ptr::null(), &mut pool) }, vk::Result::SUCCESS);
        let wanted = [layouts[0], layouts[1], layouts[0]];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&wanted);
        let mut sets = [vk::DescriptorSet::null(); 3];
        let allocate = proc::<vk::PFN_vkAllocateDescriptorSets>(c"vkAllocateDescriptorSets");
        assert_eq!(unsafe { allocate(device, &info, sets.as_mut_ptr()) }, vk::Result::SUCCESS);

        let mut commands = vk::CommandPool::null();
        let create_pool = proc::<vk::PFN_vkCreateCommandPool>(c"vkCreateCommandPool");
        let info = vk::CommandPoolCreateInfo::default();
        assert_eq!(unsafe { create_pool(device, &info, ptr::null(), &mut commands) }, vk::Result::SUCCESS);
        let info = vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1);
        let mut cb = vk::CommandBuffer::null();
        let allocate = proc::<vk::PFN_vkAllocateCommandBuffers>(c"vkAllocateCommandBuffers");
        assert_eq!(unsafe { allocate(device, &info, &mut cb) }, vk::Result::SUCCESS);
        let begin = proc::<vk::PFN_vkBeginCommandBuffer>(c"vkBeginCommandBuffer");
        assert_eq!(unsafe { begin(cb, &vk::CommandBufferBeginInfo::default()) }, vk::Result::SUCCESS);

        let owner = device_from_handle(device).unwrap();
        let state = Arc::clone(&owner.state);
        let held = state.lock_state();
        let (done, bound) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let bind = proc::<vk::PFN_vkCmdBindDescriptorSets>(c"vkCmdBindDescriptorSets");
            let offsets = [256, 512];
            unsafe {
                bind(cb, vk::PipelineBindPoint::GRAPHICS, vk::PipelineLayout::null(), 0,
                    3, sets.as_ptr(), 2, offsets.as_ptr());
            }
            let _ = done.send(());
        });
        let result = bound.recv_timeout(Duration::from_secs(5));
        drop(held);
        thread.join().unwrap();
        assert!(result.is_ok(), "vkCmdBindDescriptorSets waited for the device lock");
        // A set without a dynamic buffer takes no offset.
        let recorded = unsafe { command_buffer_from_handle(cb) }.unwrap();
        let offsets = [0, 1, 2].map(|set| recorded.bound_graphics_sets[&set].dynamic_offsets.clone());
        assert_eq!(offsets, [vec![(0, 256)], vec![], vec![(0, 512)]]);

        let free = proc::<vk::PFN_vkFreeDescriptorSets>(c"vkFreeDescriptorSets");
        assert_eq!(unsafe { free(device, pool, 1, sets.as_ptr()) }, vk::Result::SUCCESS);
        assert_eq!(boundary::lock(&owner.dynamic_sets).len(), 1);
        let reset = proc::<vk::PFN_vkResetDescriptorPool>(c"vkResetDescriptorPool");
        assert_eq!(unsafe { reset(device, pool, vk::DescriptorPoolResetFlags::empty()) }, vk::Result::SUCCESS);
        assert!(boundary::lock(&owner.dynamic_sets).is_empty());
        destroy_device(device);
    }

    fn add_graphics_pipeline(state: &mut DeviceState, blend: f32) -> u64 {
        let shader = || PipelineShader::new(crate::compute::tests::shader());
        let id = state.next_handle();
        state.graphics_pipelines.insert(id, Arc::new(GraphicsPipeline {
            vs: shader(),
            fs: shader(),
            vs_bindings: Vec::new(),
            fs_bindings: Vec::new(),
            vertex_bindings: Vec::new(),
            vertex_attributes: Vec::new(),
            topology: 0,
            primitive_restart: false,
            cull_front: false,
            cull_back: false,
            front_cw: false,
            color_outputs: Vec::new(),
            coverage: Coverage::default(),
            blend_constants: [blend; 4],
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            stencil_dynamic: StencilDynamicFlags::default(),
            depth_bias: DepthBias::default(),
            dynamic_depth_bias: false,
            samples: 1,
            default_viewport: None,
            default_scissor: None,
            dynamic_viewport: false,
            dynamic_scissor: false,
            dynamic_blend_constants: false,
            discard: false,
        }));
        id
    }

    fn add_color_image(state: &mut DeviceState, width: u32) -> u64 {
        let id = state.next_handle();
        state.images.insert(id, Image {
            image_type: vk::ImageType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D { width, height: 8, depth: 1 },
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            _tiling: vk::ImageTiling::LINEAR,
            _usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            _bytes_per_pixel: 4,
            row_pitch: u64::from(width) * 4,
            size: u64::from(width) * 32,
            layouts: LayoutTracker::new(),
            memory: None,
        });
        id
    }

    /// The pipeline, scissor width and blend constant of the recorded draws.
    fn recorded_draws(cb: &CommandBuffer) -> Vec<(u64, u32, f32)> {
        cb.ops.iter().map(|op| match op {
            CommandOp::Draw { pipeline, scissor, blend_constants, .. } =>
                (*pipeline, scissor.width, blend_constants[0]),
            _ => panic!("not a draw"),
        }).collect()
    }

    #[test]
    fn a_repeated_draw_does_not_wait_for_the_device_lock() {
        let device = device_without_gpu();
        let state = Arc::clone(&device_from_handle(device).unwrap().state);
        let (first, second, small, large) = {
            let mut state = state.lock_state();
            (add_graphics_pipeline(&mut state, 0.25), add_graphics_pipeline(&mut state, 0.5),
                add_color_image(&mut state, 16), add_color_image(&mut state, 32))
        };
        let cb = allocate_command_buffer(device);
        let begin = proc::<vk::PFN_vkBeginCommandBuffer>(c"vkBeginCommandBuffer");
        assert_eq!(unsafe { begin(cb, &vk::CommandBufferBeginInfo::default()) }, vk::Result::SUCCESS);
        let draw = move |pipeline: u64, image: u64| {
            let recorded = unsafe { command_buffer_from_handle(cb) }.unwrap();
            recorded.bound_graphics_pipeline = Some(pipeline);
            recorded.render_image = Some(image);
            let draw = proc::<vk::PFN_vkCmdDraw>(c"vkCmdDraw");
            unsafe { draw(cb, 3, 1, 0, 0) };
        };
        draw(first, small);

        let held = state.lock_state();
        let (done, drawn) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            draw(first, small);
            let _ = done.send(());
        });
        let result = drawn.recv_timeout(Duration::from_secs(5));
        drop(held);
        thread.join().unwrap();
        assert!(result.is_ok(), "vkCmdDraw waited for the device lock");

        // A different pipeline or target is looked up again.
        draw(second, small);
        draw(second, large);
        draw(first, small);
        let recorded = unsafe { command_buffer_from_handle(cb) }.unwrap();
        assert_eq!(recorded_draws(recorded), [
            (first, 16, 0.25), (first, 16, 0.25), (second, 16, 0.5), (second, 32, 0.5), (first, 16, 0.25),
        ]);
        // A reset releases the pipeline.
        recorded.reset();
        assert!(recorded.draw_lookup.pipeline.is_none());
        destroy_device(device);
    }

    #[test]
    fn a_one_time_command_buffer_moves_its_commands() {
        let device = device_without_gpu();
        let begin = proc::<vk::PFN_vkBeginCommandBuffer>(c"vkBeginCommandBuffer");
        let end = proc::<vk::PFN_vkEndCommandBuffer>(c"vkEndCommandBuffer");
        let set_event = proc::<vk::PFN_vkCmdSetEvent>(c"vkCmdSetEvent");
        for (flags, moves) in [
            (vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT, true),
            (vk::CommandBufferUsageFlags::empty(), false),
        ] {
            let cb = allocate_command_buffer(device);
            let info = vk::CommandBufferBeginInfo::default().flags(flags);
            unsafe {
                assert_eq!(begin(cb, &info), vk::Result::SUCCESS);
                set_event(cb, vk::Event::from_raw(7), vk::PipelineStageFlags::ALL_COMMANDS);
                assert_eq!(end(cb), vk::Result::SUCCESS);
            }
            let recorded = unsafe { command_buffer_from_handle(cb) }.unwrap();
            let start = recorded.ops.as_ptr();
            let submitted = recorded.commands_to_submit();
            assert!(matches!(submitted[..], [CommandOp::SetEvent(7)]));
            assert_eq!(submitted.as_ptr() == start, moves);
            assert_eq!(recorded.ops.is_empty(), moves);
            assert_eq!(recorded.state == CommandBufferState::Executable, !moves);
            // It can record again.
            unsafe {
                assert_eq!(begin(cb, &info), vk::Result::SUCCESS);
                assert_eq!(end(cb), vk::Result::SUCCESS);
            }
        }
        destroy_device(device);
    }

    fn allocate_command_buffer(device: vk::Device) -> vk::CommandBuffer {
        let mut pool = vk::CommandPool::null();
        let create_pool = proc::<vk::PFN_vkCreateCommandPool>(c"vkCreateCommandPool");
        let info = vk::CommandPoolCreateInfo::default();
        assert_eq!(unsafe { create_pool(device, &info, ptr::null(), &mut pool) }, vk::Result::SUCCESS);
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let mut cb = vk::CommandBuffer::null();
        let allocate = proc::<vk::PFN_vkAllocateCommandBuffers>(c"vkAllocateCommandBuffers");
        assert_eq!(unsafe { allocate(device, &info, &mut cb) }, vk::Result::SUCCESS);
        cb
    }

    #[test]
    fn panic_while_recording_loses_the_device() {
        let device = device_without_gpu();
        let other = device_without_gpu();
        let pool_info = vk::CommandPoolCreateInfo::default();
        let mut pool = vk::CommandPool::null();
        let create_pool = proc::<vk::PFN_vkCreateCommandPool>(c"vkCreateCommandPool");
        assert_eq!(unsafe { create_pool(device, &pool_info, ptr::null(), &mut pool) }, vk::Result::SUCCESS);
        let allocate = proc::<vk::PFN_vkAllocateCommandBuffers>(c"vkAllocateCommandBuffers");
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let mut command_buffer = vk::CommandBuffer::null();
        assert_eq!(unsafe { allocate(device, &info, &mut command_buffer) }, vk::Result::SUCCESS);
        let begin = proc::<vk::PFN_vkBeginCommandBuffer>(c"vkBeginCommandBuffer");
        let begin_info = vk::CommandBufferBeginInfo::default();
        assert_eq!(unsafe { begin(command_buffer, &begin_info) }, vk::Result::SUCCESS);

        inject::arm("vkCmdDraw");
        unsafe { proc::<vk::PFN_vkCmdDraw>(c"vkCmdDraw")(command_buffer, 3, 1, 0, 0) };

        let end = proc::<vk::PFN_vkEndCommandBuffer>(c"vkEndCommandBuffer");
        assert_eq!(unsafe { end(command_buffer) }, vk::Result::ERROR_UNKNOWN);
        let mut queue = vk::Queue::null();
        unsafe { proc::<vk::PFN_vkGetDeviceQueue>(c"vkGetDeviceQueue")(device, 0, 0, &mut queue) };
        let submit = proc::<vk::PFN_vkQueueSubmit>(c"vkQueueSubmit");
        let result = unsafe { submit(queue, 0, ptr::null(), vk::Fence::null()) };
        assert_eq!(result, vk::Result::ERROR_DEVICE_LOST);
        // A failed allocation leaves null handles.
        let mut refused = command_buffer;
        assert_eq!(unsafe { allocate(device, &info, &mut refused) }, vk::Result::ERROR_UNKNOWN);
        assert_eq!(refused, vk::CommandBuffer::null());
        // Another device does not notice.
        assert_eq!(wait_idle(other), vk::Result::SUCCESS);

        let free = proc::<vk::PFN_vkFreeCommandBuffers>(c"vkFreeCommandBuffers");
        unsafe { free(device, pool, 1, &command_buffer) };
        let destroy_pool = proc::<vk::PFN_vkDestroyCommandPool>(c"vkDestroyCommandPool");
        unsafe { destroy_pool(device, pool, ptr::null()) };
        destroy_device(device);
        destroy_device(other);
        assert_eq!(inject::CAUGHT.get(), 1);
    }

    #[test]
    fn a_lost_device_still_frees_descriptor_sets() {
        let device = device_without_gpu();
        inject::arm("vkCreateBuffer");
        assert_eq!(create_buffer(device), Err(vk::Result::ERROR_UNKNOWN));
        let free = proc::<vk::PFN_vkFreeDescriptorSets>(c"vkFreeDescriptorSets");
        let set = vk::DescriptorSet::null();
        let result = unsafe { free(device, vk::DescriptorPool::null(), 1, &set) };
        assert_eq!(result, vk::Result::SUCCESS);
        destroy_device(device);
    }

    #[test]
    fn panic_wakes_a_waiter() {
        let device = device_without_gpu();
        let fence = create_fence(device);
        let waiter = std::thread::spawn(move || wait_fence(device, fence));
        // The waiter may start later: then it sees the loss at once.
        std::thread::sleep(std::time::Duration::from_millis(20));
        inject::arm("vkCreateBuffer");
        assert_eq!(create_buffer(device), Err(vk::Result::ERROR_UNKNOWN));
        assert_eq!(waiter.join().unwrap(), vk::Result::ERROR_DEVICE_LOST);
        destroy_device(device);
    }

    #[test]
    fn panic_on_a_queue_thread_loses_the_device() {
        let device = device_without_gpu();
        let fence = create_fence(device);
        panic_on_queue_thread(device);
        assert_eq!(wait_fence(device, fence), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(wait_idle(device), vk::Result::ERROR_DEVICE_LOST);
        assert_eq!(create_buffer(device), Err(vk::Result::ERROR_UNKNOWN));
        destroy_device(device);
    }

    #[test]
    fn panic_in_destroy_device_returns() {
        let device = device_without_gpu();
        inject::arm("vkDestroyDevice");
        destroy_device(device);
        assert_eq!(inject::CAUGHT.get(), 1);
    }

    #[test]
    fn panic_without_a_device_returns_an_error() {
        let create_info = vk::InstanceCreateInfo::default();
        let mut instance = vk::Instance::null();
        let create = proc::<vk::PFN_vkCreateInstance>(c"vkCreateInstance");
        assert_eq!(unsafe { create(&create_info, ptr::null(), &mut instance) }, vk::Result::SUCCESS);
        let enumerate = proc::<vk::PFN_vkEnumeratePhysicalDevices>(c"vkEnumeratePhysicalDevices");
        let mut count = 0;
        inject::arm("vkEnumeratePhysicalDevices");
        let result = unsafe { enumerate(instance, &mut count, ptr::null_mut()) };
        assert_eq!(result, vk::Result::ERROR_UNKNOWN);
        inject::arm("vkGetInstanceProcAddr");
        let name = c"vkCreateDevice".as_ptr();
        assert!(unsafe { vkGetInstanceProcAddr(instance, name) }.is_none());
        unsafe { proc::<vk::PFN_vkDestroyInstance>(c"vkDestroyInstance")(instance, ptr::null()) };
    }

    #[test]
    fn every_listed_command_has_a_boundary() {
        // `lookup_proc` can only return a `Guarded`, so a command that it
        // returns has a boundary.
        let extensions = INSTANCE_EXTENSIONS.iter().chain(DEVICE_EXTENSIONS);
        let commands = crate::entrypoints::CORE_COMMANDS.iter()
            .chain(extensions.flat_map(|extension| extension.commands));
        for name in commands {
            assert!(lookup_proc(&CString::new(*name).unwrap()).is_some(), "{name}");
        }
    }

    /// The code of a source file, without its test modules.
    fn driver_code(source: &str) -> String {
        let mut parts = source.split("\n#[cfg(test)]\nmod ");
        let mut code = parts.next().unwrap().to_owned();
        for part in parts {
            // The code after the closing brace of the test module.
            code += part.split_once("\n}\n").map_or("", |(_, rest)| rest);
        }
        code
    }

    #[test]
    fn exports_and_c_callbacks_have_a_boundary() {
        let code = driver_code(include_str!("icd.rs"));
        let exports: Vec<&str> = code.split("\n#[no_mangle]\n").skip(1).collect();
        assert_eq!(exports.len(), 5);
        for export in exports {
            let body = export.split("\n}\n").next().unwrap();
            assert!(body.contains("\n    boundary("), "{body}");
        }
        // Trivial atomic stores need none; a callback that calls on does.
        let wayland = include_str!("wayland.rs");
        let registry = wayland.split("fn registry_global(").nth(1).unwrap();
        assert!(registry.split("\n}\n").next().unwrap().contains("boundary::callback("));
    }

    #[test]
    fn no_lock_or_wait_panics_on_poison() {
        let sources = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src")).unwrap();
        for path in sources.map(|entry| entry.unwrap().path()).filter(|path| path.is_file()) {
            let text = std::fs::read_to_string(&path).unwrap();
            let code: String = driver_code(&text).split_whitespace().collect();
            for bad in [".lock().unwrap()", ".lock().expect(", ".wait(pending).unwrap()"] {
                assert!(!code.contains(bad), "{} has {bad}", path.display());
            }
        }
    }
}
