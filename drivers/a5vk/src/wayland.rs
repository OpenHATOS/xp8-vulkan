//! Minimal dynamic Wayland client bindings for the a5vk WSI path.
//!
//! The ICD is loaded into arbitrary Wayland clients (winit, wgpu, vkcube) and
//! must not add a link-time dependency on a particular libwayland version.
//! Function pointers and protocol interface descriptors are resolved from
//! `libwayland-client.so` at first use.  Only the core objects needed for a
//! `wl_shm` swapchain are wrapped here: display, registry, compositor,
//! surface, shm, shm_pool, and buffer.

use crate::settings;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::os::fd::RawFd;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};

use crate::boundary;

use crate::wsi::ShmFormat;

#[repr(C)]
pub struct WlDisplay {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlEventQueue {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlProxy {
    _private: [u8; 0],
}

#[repr(C)]
pub struct WlMessage {
    pub name: *const c_char,
    pub signature: *const c_char,
    pub types: *const *const WlInterface,
}

unsafe impl Sync for WlMessage {}

#[repr(C)]
pub struct WlInterface {
    pub name: *const c_char,
    pub version: c_int,
    pub method_count: c_int,
    pub methods: *const WlMessage,
    pub event_count: c_int,
    pub events: *const WlMessage,
}

unsafe impl Send for WlInterface {}
unsafe impl Sync for WlInterface {}

#[repr(transparent)]
struct SyncInterfacePtr(*const WlInterface);

unsafe impl Sync for SyncInterfacePtr {}

const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241;
const DRM_FORMAT_ABGR8888: u32 = 0x3432_4241;
const DRM_FORMAT_MOD_LINEAR_HI: u32 = 0;
const DRM_FORMAT_MOD_LINEAR_LO: u32 = 0;
const DRM_FORMAT_MOD_INVALID_HI: u32 = 0x00ff_ffff;
const DRM_FORMAT_MOD_INVALID_LO: u32 = 0xffff_ffff;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaBufFormat {
    Argb8888,
    Abgr8888,
}

impl DmaBufFormat {
    pub fn drm_code(self) -> u32 {
        match self {
            DmaBufFormat::Argb8888 => DRM_FORMAT_ARGB8888,
            DmaBufFormat::Abgr8888 => DRM_FORMAT_ABGR8888,
        }
    }

    fn mask(self) -> u32 {
        match self {
            DmaBufFormat::Argb8888 => 1 << 0,
            DmaBufFormat::Abgr8888 => 1 << 1,
        }
    }
}

fn dmabuf_format_mask(code: u32) -> u32 {
    match code {
        DRM_FORMAT_ARGB8888 => DmaBufFormat::Argb8888.mask(),
        DRM_FORMAT_ABGR8888 => DmaBufFormat::Abgr8888.mask(),
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaylandError {
    Unavailable,
    InvalidArgument,
    Protocol,
    OutOfMemory,
    Unsupported,
}

impl std::fmt::Display for WaylandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WaylandError {}

const WL_MARSHAL_FLAG_DESTROY: u32 = 1;
const OP_DMABUF_DESTROY: u32 = 0;
const OP_DMABUF_CREATE_PARAMS: u32 = 1;
const OP_PARAMS_DESTROY: u32 = 0;
const OP_PARAMS_ADD: u32 = 1;
const OP_PARAMS_CREATE_IMMED: u32 = 3;

const OP_DISPLAY_GET_REGISTRY: u32 = 1;
const OP_REGISTRY_BIND: u32 = 0;
const OP_SHM_CREATE_POOL: u32 = 0;
const OP_SHM_POOL_CREATE_BUFFER: u32 = 0;
const OP_SHM_POOL_DESTROY: u32 = 1;
const OP_SURFACE_ATTACH: u32 = 1;
const OP_SURFACE_DAMAGE: u32 = 2;
const OP_SURFACE_COMMIT: u32 = 6;
const OP_SURFACE_DAMAGE_BUFFER: u32 = 9;
const OP_BUFFER_DESTROY: u32 = 0;

static NULL_INTERFACE_TYPES: [SyncInterfacePtr; 1] = [SyncInterfacePtr(ptr::null())];

static WL_BUFFER_DMABUF_REQUESTS: [WlMessage; 1] = [WlMessage {
    name: b"destroy\0".as_ptr() as *const c_char,
    signature: b"\0".as_ptr() as *const c_char,
    types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
}];
static WL_BUFFER_DMABUF_EVENTS: [WlMessage; 1] = [WlMessage {
    name: b"release\0".as_ptr() as *const c_char,
    signature: b"\0".as_ptr() as *const c_char,
    types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
}];
static WL_BUFFER_DMABUF_INTERFACE: WlInterface = WlInterface {
    name: b"wl_buffer\0".as_ptr() as *const c_char,
    version: 1,
    method_count: 1,
    methods: WL_BUFFER_DMABUF_REQUESTS.as_ptr(),
    event_count: 1,
    events: WL_BUFFER_DMABUF_EVENTS.as_ptr(),
};

static DMABUF_CREATE_PARAMS_TYPES: [SyncInterfacePtr; 1] = [SyncInterfacePtr(
    std::ptr::addr_of!(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE),
)];

static ZWP_LINUX_BUFFER_PARAMS_REQUESTS: [WlMessage; 4] = [
    WlMessage {
        name: b"destroy\0".as_ptr() as *const c_char,
        signature: b"\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"add\0".as_ptr() as *const c_char,
        signature: b"huuuuu\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"create\0".as_ptr() as *const c_char,
        signature: b"iiuu\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"create_immed\0".as_ptr() as *const c_char,
        signature: b"2niiuu\0".as_ptr() as *const c_char,
        types: CREATE_IMMED_TYPES.as_ptr() as *const *const WlInterface,
    },
];

static CREATE_IMMED_TYPES: [SyncInterfacePtr; 5] = [
    SyncInterfacePtr(std::ptr::addr_of!(WL_BUFFER_DMABUF_INTERFACE)),
    SyncInterfacePtr(ptr::null()),
    SyncInterfacePtr(ptr::null()),
    SyncInterfacePtr(ptr::null()),
    SyncInterfacePtr(ptr::null()),
];

static ZWP_LINUX_BUFFER_PARAMS_EVENTS: [WlMessage; 2] = [
    WlMessage {
        name: b"created\0".as_ptr() as *const c_char,
        signature: b"n\0".as_ptr() as *const c_char,
        types: CREATED_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"failed\0".as_ptr() as *const c_char,
        signature: b"\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
];

static CREATED_TYPES: [SyncInterfacePtr; 1] = [SyncInterfacePtr(std::ptr::addr_of!(
    WL_BUFFER_DMABUF_INTERFACE
))];

static ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE: WlInterface = WlInterface {
    name: b"zwp_linux_buffer_params_v1\0".as_ptr() as *const c_char,
    version: 3,
    method_count: 4,
    methods: ZWP_LINUX_BUFFER_PARAMS_REQUESTS.as_ptr(),
    event_count: 2,
    events: ZWP_LINUX_BUFFER_PARAMS_EVENTS.as_ptr(),
};

static ZWP_LINUX_DMABUF_REQUESTS: [WlMessage; 2] = [
    WlMessage {
        name: b"destroy\0".as_ptr() as *const c_char,
        signature: b"\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"create_params\0".as_ptr() as *const c_char,
        signature: b"n\0".as_ptr() as *const c_char,
        types: DMABUF_CREATE_PARAMS_TYPES.as_ptr() as *const *const WlInterface,
    },
];

static ZWP_LINUX_DMABUF_EVENTS: [WlMessage; 2] = [
    WlMessage {
        name: b"format\0".as_ptr() as *const c_char,
        signature: b"u\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
    WlMessage {
        name: b"modifier\0".as_ptr() as *const c_char,
        signature: b"3uuu\0".as_ptr() as *const c_char,
        types: NULL_INTERFACE_TYPES.as_ptr() as *const *const WlInterface,
    },
];

static ZWP_LINUX_DMABUF_V1_INTERFACE: WlInterface = WlInterface {
    name: b"zwp_linux_dmabuf_v1\0".as_ptr() as *const c_char,
    version: 3,
    method_count: 2,
    methods: ZWP_LINUX_DMABUF_REQUESTS.as_ptr(),
    event_count: 2,
    events: ZWP_LINUX_DMABUF_EVENTS.as_ptr(),
};

const WL_SHM_FORMAT_ARGB8888: u32 = 0;
const WL_SHM_FORMAT_XRGB8888: u32 = 1;

type ProxyMarshalFlagsFn = unsafe extern "C" fn(
    *mut WlProxy,
    u32,
    *const WlInterface,
    u32,
    u32,
    ...
) -> *mut WlProxy;
type ProxyAddListenerFn =
    unsafe extern "C" fn(*mut WlProxy, *const *const c_void, *mut c_void) -> c_int;
type ProxyDestroyFn = unsafe extern "C" fn(*mut WlProxy);
type ProxyGetVersionFn = unsafe extern "C" fn(*mut WlProxy) -> u32;
type DisplayRoundtripFn = unsafe extern "C" fn(*mut WlDisplay) -> c_int;
type DisplayDispatchPendingFn = unsafe extern "C" fn(*mut WlDisplay) -> c_int;
type DisplayFlushFn = unsafe extern "C" fn(*mut WlDisplay) -> c_int;
type DisplayCreateQueueFn = unsafe extern "C" fn(*mut WlDisplay) -> *mut WlEventQueue;
type EventQueueDestroyFn = unsafe extern "C" fn(*mut WlEventQueue);
type DisplayRoundtripQueueFn =
    unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int;
type DisplayDispatchQueuePendingFn =
    unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int;
type DisplayPrepareReadQueueFn =
    unsafe extern "C" fn(*mut WlDisplay, *mut WlEventQueue) -> c_int;
type DisplayReadEventsFn = unsafe extern "C" fn(*mut WlDisplay) -> c_int;
type DisplayCancelReadFn = unsafe extern "C" fn(*mut WlDisplay);
type DisplayGetFdFn = unsafe extern "C" fn(*mut WlDisplay) -> c_int;
type ProxyCreateWrapperFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type ProxyWrapperDestroyFn = unsafe extern "C" fn(*mut c_void);
type ProxySetQueueFn = unsafe extern "C" fn(*mut WlProxy, *mut WlEventQueue);

pub struct WaylandApi {
    _handle: *mut c_void,
    pub proxy_marshal_flags: ProxyMarshalFlagsFn,
    pub proxy_add_listener: ProxyAddListenerFn,
    pub proxy_destroy: ProxyDestroyFn,
    pub proxy_get_version: ProxyGetVersionFn,
    pub display_roundtrip: DisplayRoundtripFn,
    pub display_dispatch_pending: DisplayDispatchPendingFn,
    pub display_flush: DisplayFlushFn,
    pub display_create_queue: DisplayCreateQueueFn,
    pub event_queue_destroy: EventQueueDestroyFn,
    pub display_roundtrip_queue: DisplayRoundtripQueueFn,
    pub display_dispatch_queue_pending: DisplayDispatchQueuePendingFn,
    pub display_prepare_read_queue: DisplayPrepareReadQueueFn,
    pub display_read_events: DisplayReadEventsFn,
    pub display_cancel_read: DisplayCancelReadFn,
    pub display_get_fd: DisplayGetFdFn,
    pub proxy_create_wrapper: ProxyCreateWrapperFn,
    pub proxy_wrapper_destroy: ProxyWrapperDestroyFn,
    pub proxy_set_queue: ProxySetQueueFn,
    pub wl_registry_interface: *const WlInterface,
    pub wl_compositor_interface: *const WlInterface,
    pub wl_surface_interface: *const WlInterface,
    pub wl_shm_interface: *const WlInterface,
    pub wl_shm_pool_interface: *const WlInterface,
    pub wl_buffer_interface: *const WlInterface,
}

// The library handle and interface pointers are immutable for the process
// lifetime. Vulkan calls are serialized by the device lock; the DidOpen
// state is only read.
unsafe impl Send for WaylandApi {}
unsafe impl Sync for WaylandApi {}

unsafe fn load_symbol(handle: *mut c_void, name: &[u8]) -> *mut c_void {
    libc::dlsym(handle, name.as_ptr() as *const c_char)
}

unsafe fn load_fn<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let p = load_symbol(handle, name);
    if p.is_null() {
        if settings::get().debug {
            eprintln!(
                "a5vk: missing Wayland symbol {}",
                CStr::from_bytes_with_nul(name)
                    .ok()
                    .and_then(|s| s.to_str().ok())
                    .unwrap_or("?")
            );
        }
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

unsafe fn load_interface(
    handle: *mut c_void,
    name: &[u8],
) -> Option<*const WlInterface> {
    let p = load_symbol(handle, name);
    if p.is_null() {
        if settings::get().debug {
            eprintln!(
                "a5vk: missing Wayland interface {}",
                CStr::from_bytes_with_nul(name)
                    .ok()
                    .and_then(|s| s.to_str().ok())
                    .unwrap_or("?")
            );
        }
        None
    } else {
        Some(p as *const WlInterface)
    }
}

impl WaylandApi {
    pub fn get() -> Option<&'static Self> {
        static API: LazyLock<Option<WaylandApi>> =
            LazyLock::new(|| unsafe { WaylandApi::load() });
        API.as_ref()
    }

    unsafe fn load() -> Option<Self> {
        let mut handle = ptr::null_mut();
        for name in [b"libwayland-client.so.0\0".as_slice(), b"libwayland-client.so\0".as_slice()] {
            handle = libc::dlopen(name.as_ptr() as *const c_char, libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            if settings::get().debug {
                eprintln!("a5vk: libwayland-client not found");
            }
            return None;
        }
        let api = WaylandApi {
            _handle: handle,
            proxy_marshal_flags: load_fn(handle, b"wl_proxy_marshal_flags\0")?,
            proxy_add_listener: load_fn(handle, b"wl_proxy_add_listener\0")?,
            proxy_destroy: load_fn(handle, b"wl_proxy_destroy\0")?,
            proxy_get_version: load_fn(handle, b"wl_proxy_get_version\0")?,
            display_roundtrip: load_fn(handle, b"wl_display_roundtrip\0")?,
            display_dispatch_pending: load_fn(handle, b"wl_display_dispatch_pending\0")?,
            display_flush: load_fn(handle, b"wl_display_flush\0")?,
            display_create_queue: load_fn(handle, b"wl_display_create_queue\0")?,
            event_queue_destroy: load_fn(handle, b"wl_event_queue_destroy\0")?,
            display_roundtrip_queue: load_fn(handle, b"wl_display_roundtrip_queue\0")?,
            display_dispatch_queue_pending: load_fn(handle, b"wl_display_dispatch_queue_pending\0")?,
            display_prepare_read_queue: load_fn(handle, b"wl_display_prepare_read_queue\0")?,
            display_read_events: load_fn(handle, b"wl_display_read_events\0")?,
            display_cancel_read: load_fn(handle, b"wl_display_cancel_read\0")?,
            display_get_fd: load_fn(handle, b"wl_display_get_fd\0")?,
            proxy_create_wrapper: load_fn(handle, b"wl_proxy_create_wrapper\0")?,
            proxy_wrapper_destroy: load_fn(handle, b"wl_proxy_wrapper_destroy\0")?,
            proxy_set_queue: load_fn(handle, b"wl_proxy_set_queue\0")?,
            wl_registry_interface: load_interface(handle, b"wl_registry_interface\0")?,
            wl_compositor_interface: load_interface(handle, b"wl_compositor_interface\0")?,
            wl_surface_interface: load_interface(handle, b"wl_surface_interface\0")?,
            wl_shm_interface: load_interface(handle, b"wl_shm_interface\0")?,
            wl_shm_pool_interface: load_interface(handle, b"wl_shm_pool_interface\0")?,
            wl_buffer_interface: load_interface(handle, b"wl_buffer_interface\0")?,
        };
        Some(api)
    }

    unsafe fn display_get_registry(&self, display_proxy: *mut WlProxy) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            display_proxy,
            OP_DISPLAY_GET_REGISTRY,
            self.wl_registry_interface,
            1,
            0,
            ptr::null::<c_void>(),
        )
    }

    unsafe fn registry_bind(
        &self,
        registry: *mut WlProxy,
        name: u32,
        interface: *const WlInterface,
        interface_name: &'static CStr,
        version: u32,
    ) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            registry,
            OP_REGISTRY_BIND,
            interface,
            version,
            0,
            name,
            interface_name.as_ptr(),
            version,
            ptr::null::<c_void>(),
        )
    }

    unsafe fn shm_create_pool(
        &self,
        shm: *mut WlProxy,
        fd: c_int,
        size: c_int,
    ) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            shm,
            OP_SHM_CREATE_POOL,
            self.wl_shm_pool_interface,
            (self.proxy_get_version)(shm),
            0,
            ptr::null::<c_void>(),
            fd,
            size,
        )
    }

    unsafe fn shm_pool_create_buffer(
        &self,
        pool: *mut WlProxy,
        offset: c_int,
        width: c_int,
        height: c_int,
        stride: c_int,
        format: u32,
    ) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            pool,
            OP_SHM_POOL_CREATE_BUFFER,
            self.wl_buffer_interface,
            (self.proxy_get_version)(pool),
            0,
            ptr::null::<c_void>(),
            offset,
            width,
            height,
            stride,
            format,
        )
    }

    unsafe fn shm_pool_destroy(&self, pool: *mut WlProxy) {
        let _ = (self.proxy_marshal_flags)(
            pool,
            OP_SHM_POOL_DESTROY,
            ptr::null(),
            (self.proxy_get_version)(pool),
            WL_MARSHAL_FLAG_DESTROY,
        );
    }

    unsafe fn dmabuf_destroy(&self, dmabuf: *mut WlProxy) {
        let _ = (self.proxy_marshal_flags)(
            dmabuf,
            OP_DMABUF_DESTROY,
            ptr::null(),
            (self.proxy_get_version)(dmabuf),
            WL_MARSHAL_FLAG_DESTROY,
        );
    }

    unsafe fn dmabuf_create_params(&self, dmabuf: *mut WlProxy) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            dmabuf,
            OP_DMABUF_CREATE_PARAMS,
            std::ptr::addr_of!(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE),
            (self.proxy_get_version)(dmabuf),
            0,
            ptr::null::<c_void>(),
        )
    }

    unsafe fn dmabuf_params_add(
        &self,
        params: *mut WlProxy,
        fd: c_int,
        plane_idx: u32,
        offset: u32,
        stride: u32,
        modifier_hi: u32,
        modifier_lo: u32,
    ) {
        let _ = (self.proxy_marshal_flags)(
            params,
            OP_PARAMS_ADD,
            ptr::null(),
            (self.proxy_get_version)(params),
            0,
            fd,
            plane_idx,
            offset,
            stride,
            modifier_hi,
            modifier_lo,
        );
    }

    unsafe fn dmabuf_params_create_immed(
        &self,
        params: *mut WlProxy,
        width: i32,
        height: i32,
        format: u32,
        flags: u32,
    ) -> *mut WlProxy {
        (self.proxy_marshal_flags)(
            params,
            OP_PARAMS_CREATE_IMMED,
            self.wl_buffer_interface,
            (self.proxy_get_version)(params),
            0,
            ptr::null::<c_void>(),
            width,
            height,
            format,
            flags,
        )
    }

    unsafe fn dmabuf_params_destroy(&self, params: *mut WlProxy) {
        let _ = (self.proxy_marshal_flags)(
            params,
            OP_PARAMS_DESTROY,
            ptr::null(),
            (self.proxy_get_version)(params),
            WL_MARSHAL_FLAG_DESTROY,
        );
    }

    unsafe fn surface_attach(
        &self,
        surface: *mut WlProxy,
        buffer: *mut WlProxy,
        x: i32,
        y: i32,
    ) {
        let _ = (self.proxy_marshal_flags)(
            surface,
            OP_SURFACE_ATTACH,
            ptr::null(),
            (self.proxy_get_version)(surface),
            0,
            buffer,
            x,
            y,
        );
    }

    unsafe fn surface_damage(
        &self,
        surface: *mut WlProxy,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        let _ = (self.proxy_marshal_flags)(
            surface,
            OP_SURFACE_DAMAGE,
            ptr::null(),
            (self.proxy_get_version)(surface),
            0,
            x,
            y,
            width,
            height,
        );
    }

    unsafe fn surface_damage_buffer(
        &self,
        surface: *mut WlProxy,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        let _ = (self.proxy_marshal_flags)(
            surface,
            OP_SURFACE_DAMAGE_BUFFER,
            ptr::null(),
            (self.proxy_get_version)(surface),
            0,
            x,
            y,
            width,
            height,
        );
    }

    unsafe fn surface_commit(&self, surface: *mut WlProxy) {
        let _ = (self.proxy_marshal_flags)(
            surface,
            OP_SURFACE_COMMIT,
            ptr::null(),
            (self.proxy_get_version)(surface),
            0,
        );
    }

    unsafe fn buffer_destroy(&self, buffer: *mut WlProxy) {
        let _ = (self.proxy_marshal_flags)(
            buffer,
            OP_BUFFER_DESTROY,
            ptr::null(),
            (self.proxy_get_version)(buffer),
            WL_MARSHAL_FLAG_DESTROY,
        );
    }
}

#[repr(C)]
struct WlRegistryListener {
    global: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut WlProxy,
            u32,
            *const c_char,
            u32,
        ),
    >,
    global_remove: Option<unsafe extern "C" fn(*mut c_void, *mut WlProxy, u32)>,
}

#[repr(C)]
struct WlShmListener {
    format: Option<unsafe extern "C" fn(*mut c_void, *mut WlProxy, u32)>,
}

#[repr(C)]
struct WlBufferListener {
    release: Option<unsafe extern "C" fn(*mut c_void, *mut WlProxy)>,
}

#[repr(C)]
struct WlDmabufListener {
    format: Option<unsafe extern "C" fn(*mut c_void, *mut WlProxy, u32)>,
    modifier: Option<unsafe extern "C" fn(*mut c_void, *mut WlProxy, u32, u32, u32)>,
}

struct BindState {
    api: *const WaylandApi,
    compositor: *mut WlProxy,
    shm: *mut WlProxy,
    dmabuf: *mut WlProxy,
}

struct ShmFormatState {
    formats: AtomicU32,
}

struct DmabufFormatState {
    formats: AtomicU32,
    linear: AtomicU32,
    implicit: AtomicU32,
}

impl Default for DmabufFormatState {
    fn default() -> Self {
        Self {
            formats: AtomicU32::new(0),
            linear: AtomicU32::new(0),
            implicit: AtomicU32::new(0),
        }
    }
}

fn choose_dmabuf_modifier(
    state: &DmabufFormatState,
    format: DmaBufFormat,
) -> Option<(u32, u32)> {
    let bit = format.mask();
    let linear = state.linear.load(Ordering::Acquire);
    let implicit = state.implicit.load(Ordering::Acquire);
    let formats = state.formats.load(Ordering::Acquire);
    if linear & bit != 0 {
        Some((DRM_FORMAT_MOD_LINEAR_HI, DRM_FORMAT_MOD_LINEAR_LO))
    } else if implicit & bit != 0 {
        Some((DRM_FORMAT_MOD_INVALID_HI, DRM_FORMAT_MOD_INVALID_LO))
    } else if linear == 0 && implicit == 0 && formats & bit != 0 {
        // Version 1/2 has only the format event; use the implicit/linear path.
        Some((DRM_FORMAT_MOD_LINEAR_HI, DRM_FORMAT_MOD_LINEAR_LO))
    } else {
        None
    }
}

unsafe extern "C" fn registry_global(
    data: *mut c_void,
    registry: *mut WlProxy,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    boundary::callback("wl_registry.global", || unsafe {
        if data.is_null() || interface.is_null() {
            return;
        }
        let state = &mut *(data as *mut BindState);
        if state.api.is_null() {
            return;
        }
        let api = &*state.api;
        let Ok(iface) = CStr::from_ptr(interface).to_str() else {
            return;
        };
        match iface {
            "wl_compositor" if state.compositor.is_null() => {
                let bound = version.min(4);
                state.compositor = api.registry_bind(
                    registry,
                    name,
                    api.wl_compositor_interface,
                    c"wl_compositor",
                    bound,
                );
            }
            "wl_shm" if state.shm.is_null() => {
                let bound = version.min(2);
                state.shm = api.registry_bind(
                    registry,
                    name,
                    api.wl_shm_interface,
                    c"wl_shm",
                    bound,
                );
            }
            "zwp_linux_dmabuf_v1" if state.dmabuf.is_null() => {
                let bound = version.min(3);
                state.dmabuf = api.registry_bind(
                    registry,
                    name,
                    std::ptr::addr_of!(ZWP_LINUX_DMABUF_V1_INTERFACE),
                    c"zwp_linux_dmabuf_v1",
                    bound,
                );
            }
            _ => {}
        }
    });
}

unsafe extern "C" fn registry_global_remove(
    _data: *mut c_void,
    _registry: *mut WlProxy,
    _name: u32,
) {
}

unsafe extern "C" fn shm_format(data: *mut c_void, _shm: *mut WlProxy, format: u32) {
    if data.is_null() || format >= 32 {
        return;
    }
    let state = &*(data as *const ShmFormatState);
    state.formats.fetch_or(1u32 << format, Ordering::Relaxed);
}

unsafe extern "C" fn buffer_release(data: *mut c_void, _buffer: *mut WlProxy) {
    if !data.is_null() {
        let released = &*(data as *const AtomicBool);
        released.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn dmabuf_format(data: *mut c_void, _dmabuf: *mut WlProxy, format: u32) {
    if data.is_null() {
        return;
    }
    let mask = dmabuf_format_mask(format);
    if mask != 0 {
        let state = &*(data as *const DmabufFormatState);
        state.formats.fetch_or(mask, Ordering::Relaxed);
    }
}

unsafe extern "C" fn dmabuf_modifier(
    data: *mut c_void,
    _dmabuf: *mut WlProxy,
    format: u32,
    modifier_hi: u32,
    modifier_lo: u32,
) {
    if data.is_null() {
        return;
    }
    let mask = dmabuf_format_mask(format);
    if mask == 0 {
        return;
    }
    let state = &*(data as *const DmabufFormatState);
    if modifier_hi == DRM_FORMAT_MOD_LINEAR_HI && modifier_lo == DRM_FORMAT_MOD_LINEAR_LO {
        state.linear.fetch_or(mask, Ordering::Relaxed);
    } else if modifier_hi == DRM_FORMAT_MOD_INVALID_HI
        && modifier_lo == DRM_FORMAT_MOD_INVALID_LO
    {
        state.implicit.fetch_or(mask, Ordering::Relaxed);
    }
}

static SHM_LISTENER: WlShmListener = WlShmListener {
    format: Some(shm_format),
};

static BUFFER_LISTENER: WlBufferListener = WlBufferListener {
    release: Some(buffer_release),
};

static DMABUF_LISTENER: WlDmabufListener = WlDmabufListener {
    format: Some(dmabuf_format),
    modifier: Some(dmabuf_modifier),
};

/// A Wayland surface plus the compositor/shm globals discovered on its
/// display.  The wl_surface and wl_display are owned by the Vulkan client and
/// are never destroyed here. All ICD-owned proxies are attached to a private
/// `wl_event_queue` so ICD roundtrips and `wl_buffer.release` dispatches never
/// interfere with the client's own Wayland event queue.
pub struct WaylandTarget {
    api: &'static WaylandApi,
    display: *mut WlDisplay,
    queue: *mut WlEventQueue,
    surface: *mut WlProxy,
    compositor: *mut WlProxy,
    shm: *mut WlProxy,
    dmabuf: *mut WlProxy,
    shm_formats: Box<ShmFormatState>,
    dmabuf_formats: Box<DmabufFormatState>,
}

unsafe impl Send for WaylandTarget {}

impl WaylandTarget {
    pub unsafe fn new(
        display: *mut WlDisplay,
        surface: *mut WlProxy,
    ) -> Result<Self, WaylandError> {
        if display.is_null() || surface.is_null() {
            return Err(WaylandError::InvalidArgument);
        }
        let api = WaylandApi::get().ok_or(WaylandError::Unavailable)?;
        let queue = (api.display_create_queue)(display);
        if queue.is_null() {
            return Err(WaylandError::OutOfMemory);
        }
        let display_wrapper = (api.proxy_create_wrapper)(display as *mut c_void) as *mut WlProxy;
        if display_wrapper.is_null() {
            (api.event_queue_destroy)(queue);
            return Err(WaylandError::OutOfMemory);
        }
        (api.proxy_set_queue)(display_wrapper, queue);
        let registry = api.display_get_registry(display_wrapper);
        (api.proxy_wrapper_destroy)(display_wrapper as *mut c_void);
        if registry.is_null() {
            (api.event_queue_destroy)(queue);
            return Err(WaylandError::Protocol);
        }
        let mut bind = BindState {
            api,
            compositor: ptr::null_mut(),
            shm: ptr::null_mut(),
            dmabuf: ptr::null_mut(),
        };
        let cleanup_bind = |bind: &mut BindState, queue: *mut WlEventQueue| {
            if !bind.compositor.is_null() {
                (api.proxy_destroy)(bind.compositor);
                bind.compositor = ptr::null_mut();
            }
            if !bind.shm.is_null() {
                (api.proxy_destroy)(bind.shm);
                bind.shm = ptr::null_mut();
            }
            if !bind.dmabuf.is_null() {
                api.dmabuf_destroy(bind.dmabuf);
                bind.dmabuf = ptr::null_mut();
            }
            (api.event_queue_destroy)(queue);
        };
        let listener = WlRegistryListener {
            global: Some(registry_global),
            global_remove: Some(registry_global_remove),
        };
        if (api.proxy_add_listener)(
            registry,
            &listener as *const _ as *const *const c_void,
            &mut bind as *mut _ as *mut c_void,
        ) != 0
        {
            (api.proxy_destroy)(registry);
            (api.event_queue_destroy)(queue);
            return Err(WaylandError::Protocol);
        }
        let roundtrip = (api.display_roundtrip_queue)(display, queue);
        (api.proxy_destroy)(registry);
        if roundtrip < 0 {
            cleanup_bind(&mut bind, queue);
            return Err(WaylandError::Protocol);
        }
        if bind.compositor.is_null() || bind.shm.is_null() {
            cleanup_bind(&mut bind, queue);
            return Err(WaylandError::Unsupported);
        }
        let shm_formats = Box::new(ShmFormatState {
            formats: AtomicU32::new(0),
        });
        if (api.proxy_add_listener)(
            bind.shm,
            &SHM_LISTENER as *const _ as *const *const c_void,
            &*shm_formats as *const _ as *mut c_void,
        ) != 0
        {
            cleanup_bind(&mut bind, queue);
            return Err(WaylandError::Protocol);
        }
        let dmabuf_formats = Box::new(DmabufFormatState::default());
        if !bind.dmabuf.is_null()
            && (api.proxy_add_listener)(
                bind.dmabuf,
                &DMABUF_LISTENER as *const _ as *const *const c_void,
                &*dmabuf_formats as *const _ as *mut c_void,
            ) != 0
        {
            api.dmabuf_destroy(bind.dmabuf);
            bind.dmabuf = ptr::null_mut();
        }
        if (api.display_roundtrip_queue)(display, queue) < 0 {
            cleanup_bind(&mut bind, queue);
            return Err(WaylandError::Protocol);
        }
        Ok(Self {
            api,
            display,
            queue,
            surface,
            compositor: bind.compositor,
            shm: bind.shm,
            dmabuf: bind.dmabuf,
            shm_formats,
            dmabuf_formats,
        })
    }

    pub fn shm_format_mask(&self) -> u32 {
        self.shm_formats.formats.load(Ordering::Acquire)
    }

    pub fn choose_shm_format(&self) -> Result<ShmFormat, WaylandError> {
        let mask = self.shm_format_mask();
        // Some minimal compositors do not send wl_shm.format before the
        // client commits; ARGB8888 is mandatory in the core protocol.
        if mask == 0 || mask & (1 << WL_SHM_FORMAT_ARGB8888) != 0 {
            Ok(ShmFormat::Argb8888)
        } else if mask & (1 << WL_SHM_FORMAT_XRGB8888) != 0 {
            Ok(ShmFormat::Xrgb8888)
        } else {
            Err(WaylandError::Unsupported)
        }
    }

    pub fn supports_dmabuf(&self, format: DmaBufFormat) -> bool {
        !self.dmabuf.is_null() && choose_dmabuf_modifier(&self.dmabuf_formats, format).is_some()
    }

    /// Import a caller-owned GEM DMA-BUF fd as a wl_buffer.  On success the
    /// returned image owns the fd; on failure the fd is closed.
    pub fn create_dmabuf_image(
        &self,
        format: DmaBufFormat,
        width: u32,
        height: u32,
        stride: u32,
        fd: RawFd,
    ) -> Result<WlImage, WaylandError> {
        if self.dmabuf.is_null()
            || width == 0
            || height == 0
            || stride < width.saturating_mul(4)
        {
            unsafe { libc::close(fd) };
            return Err(WaylandError::Unsupported);
        }
        let Some((modifier_hi, modifier_lo)) =
            choose_dmabuf_modifier(&self.dmabuf_formats, format)
        else {
            unsafe { libc::close(fd) };
            return Err(WaylandError::Unsupported);
        };
        let version = unsafe { (self.api.proxy_get_version)(self.dmabuf) };
        if version < 2 {
            unsafe { libc::close(fd) };
            return Err(WaylandError::Unsupported);
        }
        unsafe {
            let params = self.api.dmabuf_create_params(self.dmabuf);
            if params.is_null() {
                libc::close(fd);
                return Err(WaylandError::Protocol);
            }
            self.api.dmabuf_params_add(
                params,
                fd as c_int,
                0,
                0,
                stride,
                modifier_hi,
                modifier_lo,
            );
            let buffer = self.api.dmabuf_params_create_immed(
                params,
                width as i32,
                height as i32,
                format.drm_code(),
                0,
            );
            self.api.dmabuf_params_destroy(params);
            if buffer.is_null() {
                libc::close(fd);
                return Err(WaylandError::Protocol);
            }
            let released = Arc::new(AtomicBool::new(true));
            if (self.api.proxy_add_listener)(
                buffer,
                &BUFFER_LISTENER as *const _ as *const *const c_void,
                &*released as *const _ as *mut c_void,
            ) != 0
            {
                self.api.buffer_destroy(buffer);
                libc::close(fd);
                return Err(WaylandError::Protocol);
            }
            Ok(WlImage {
                api: self.api,
                fd,
                ptr: ptr::null_mut(),
                len: 0,
                width,
                height,
                stride,
                kind: WlImageKind::DmaBuf(format),
                buffer,
                released,
            })
        }
    }

    /// Create a wl_shm-backed buffer for one swapchain image.  The returned
    /// object owns its file descriptor, mapping, and wl_buffer proxy.
    pub fn create_shm_image(
        &self,
        width: u32,
        height: u32,
    ) -> Result<WlImage, WaylandError> {
        if width == 0 || height == 0 {
            return Err(WaylandError::InvalidArgument);
        }
        let stride = width
            .checked_mul(4)
            .filter(|v| *v <= i32::MAX as u32)
            .ok_or(WaylandError::InvalidArgument)?;
        let size = stride
            .checked_mul(height)
            .filter(|v| *v <= i32::MAX as u32)
            .ok_or(WaylandError::InvalidArgument)?;
        let format = self.choose_shm_format()?;
        let format_code = match format {
            ShmFormat::Argb8888 => WL_SHM_FORMAT_ARGB8888,
            ShmFormat::Xrgb8888 => WL_SHM_FORMAT_XRGB8888,
        };
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                b"a5vk-shm\0".as_ptr() as *const c_char,
                0,
            ) as c_int
        };
        if fd < 0 {
            return Err(WaylandError::OutOfMemory);
        }
        let cleanup_fd = || unsafe {
            libc::close(fd);
        };
        if unsafe { libc::ftruncate(fd, libc::off_t::try_from(size).map_err(|_| WaylandError::InvalidArgument)?) } != 0 {
            cleanup_fd();
            return Err(WaylandError::OutOfMemory);
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size as libc::size_t,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            cleanup_fd();
            return Err(WaylandError::OutOfMemory);
        }
        let pool = unsafe { self.api.shm_create_pool(self.shm, fd, size as c_int) };
        if pool.is_null() {
            unsafe {
                libc::munmap(ptr, size as libc::size_t);
            }
            cleanup_fd();
            return Err(WaylandError::Protocol);
        }
        let buffer = unsafe {
            self.api.shm_pool_create_buffer(
                pool,
                0,
                width as c_int,
                height as c_int,
                stride as c_int,
                format_code,
            )
        };
        unsafe { self.api.shm_pool_destroy(pool) };
        if buffer.is_null() {
            unsafe {
                libc::munmap(ptr, size as libc::size_t);
            }
            cleanup_fd();
            return Err(WaylandError::Protocol);
        }
        let released = Arc::new(AtomicBool::new(true));
        if unsafe {
            (self.api.proxy_add_listener)(
                buffer,
                &BUFFER_LISTENER as *const _ as *const *const c_void,
                &*released as *const _ as *mut c_void,
            )
        } != 0
        {
            unsafe {
                self.api.buffer_destroy(buffer);
                libc::munmap(ptr, size as libc::size_t);
            }
            cleanup_fd();
            return Err(WaylandError::Protocol);
        }
        Ok(WlImage {
            api: self.api,
            fd,
            ptr: ptr as *mut u8,
            len: size as usize,
            width,
            height,
            stride,
            kind: WlImageKind::Shm(format),
            buffer,
            released,
        })
    }

    /// Dispatch any already-buffered events on the ICD's private event queue
    /// (including `wl_buffer.release`), returning `WaylandError::Protocol` if
    /// the compositor connection has errored or disconnected.
    pub fn dispatch_pending(&self) -> Result<(), WaylandError> {
        if unsafe { (self.api.display_dispatch_queue_pending)(self.display, self.queue) } < 0 {
            return Err(WaylandError::Protocol);
        }
        Ok(())
    }

    /// Wait up to `timeout_ns` for at least one pending presentation to receive
    /// `wl_buffer.release` on the ICD's private event queue. Returns `Ok(true)`
    /// when a released image is available, `Ok(false)` on timeout, or
    /// `Err(WaylandError::Protocol)` on compositor disconnect/error.
    pub fn wait_any_released(
        &self,
        releases: &[Arc<AtomicBool>],
        timeout_ns: u64,
    ) -> Result<bool, WaylandError> {
        if releases.iter().any(|released| released.load(Ordering::Acquire)) {
            return Ok(true);
        }
        self.dispatch_pending()?;
        if releases.iter().any(|released| released.load(Ordering::Acquire)) {
            return Ok(true);
        }
        if timeout_ns == 0 {
            return Ok(false);
        }
        let deadline = if timeout_ns == u64::MAX {
            None
        } else {
            Some(std::time::Instant::now() + std::time::Duration::from_nanos(timeout_ns))
        };
        let fd = unsafe { (self.api.display_get_fd)(self.display) };
        if fd < 0 {
            return Err(WaylandError::Protocol);
        }
        loop {
            while unsafe { (self.api.display_prepare_read_queue)(self.display, self.queue) } != 0 {
                if unsafe { (self.api.display_dispatch_queue_pending)(self.display, self.queue) }
                    < 0
                {
                    return Err(WaylandError::Protocol);
                }
                if releases.iter().any(|released| released.load(Ordering::Acquire)) {
                    return Ok(true);
                }
                if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                    return Ok(false);
                }
            }
            let flush_blocked = if unsafe { (self.api.display_flush)(self.display) } < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::EAGAIN) {
                    unsafe { (self.api.display_cancel_read)(self.display) };
                    return Err(WaylandError::Protocol);
                }
                true
            } else {
                false
            };
            let poll_ms: c_int = match deadline {
                None => -1,
                Some(dl) => {
                    let now = std::time::Instant::now();
                    if now >= dl {
                        unsafe { (self.api.display_cancel_read)(self.display) };
                        return Ok(false);
                    }
                    let rem = dl.duration_since(now).as_millis();
                    rem.min(c_int::MAX as u128).max(1) as c_int
                }
            };
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN | if flush_blocked { libc::POLLOUT } else { 0 },
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, poll_ms) };
            if rc > 0 {
                if pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                    unsafe { (self.api.display_cancel_read)(self.display) };
                    return Err(WaylandError::Protocol);
                }
                if pfd.revents & libc::POLLIN == 0 {
                    unsafe { (self.api.display_cancel_read)(self.display) };
                    continue;
                }
                if unsafe { (self.api.display_read_events)(self.display) } < 0 {
                    return Err(WaylandError::Protocol);
                }
                if unsafe { (self.api.display_dispatch_queue_pending)(self.display, self.queue) }
                    < 0
                {
                    return Err(WaylandError::Protocol);
                }
                if releases.iter().any(|released| released.load(Ordering::Acquire)) {
                    return Ok(true);
                }
            } else if rc == 0 {
                unsafe { (self.api.display_cancel_read)(self.display) };
                return Ok(false);
            } else {
                unsafe { (self.api.display_cancel_read)(self.display) };
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                return Err(WaylandError::Protocol);
            }
        }
    }

    /// Attach the image's wl_buffer, damage the whole surface, and commit.
    pub unsafe fn present(&self, image: &mut WlImage) -> Result<(), WaylandError> {
        if image.buffer.is_null() {
            return Err(WaylandError::InvalidArgument);
        }
        // Dispatch pending wl_buffer.release events on our private queue
        // without interfering with the client's default Wayland queue.
        self.dispatch_pending()?;
        let was_released = image.released.swap(false, Ordering::AcqRel);
        if !was_released && settings::get().debug {
            eprintln!("a5vk: presenting wl_buffer before release");
        }
        let version = (self.api.proxy_get_version)(self.surface);
        self.api.surface_attach(self.surface, image.buffer, 0, 0);
        if version >= 4 {
            self.api.surface_damage_buffer(
                self.surface,
                0,
                0,
                image.width as i32,
                image.height as i32,
            );
        } else {
            self.api
                .surface_damage(self.surface, 0, 0, image.width as i32, image.height as i32);
        }
        self.api.surface_commit(self.surface);
        if (self.api.display_flush)(self.display) < 0 {
            return Err(WaylandError::Protocol);
        }
        Ok(())
    }

}

impl Drop for WaylandTarget {
    fn drop(&mut self) {
        unsafe {
            if !self.compositor.is_null() {
                (self.api.proxy_destroy)(self.compositor);
            }
            if !self.shm.is_null() {
                (self.api.proxy_destroy)(self.shm);
            }
            if !self.dmabuf.is_null() {
                self.api.dmabuf_destroy(self.dmabuf);
            }
            if !self.queue.is_null() {
                (self.api.event_queue_destroy)(self.queue);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WlImageKind {
    Shm(ShmFormat),
    DmaBuf(DmaBufFormat),
}

/// One swapchain buffer backed by either wl_shm memory or a GEM DMA-BUF.
pub struct WlImage {
    api: &'static WaylandApi,
    fd: c_int,
    ptr: *mut u8,
    len: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub kind: WlImageKind,
    buffer: *mut WlProxy,
    released: Arc<AtomicBool>,
}

pub type WlShmImage = WlImage;

unsafe impl Send for WlImage {}

impl WlImage {
    pub fn memory_mut(&mut self) -> &mut [u8] {
        if self.ptr.is_null() || self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    pub fn memory(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    pub(crate) fn release_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.released)
    }

    pub fn is_dmabuf(&self) -> bool {
        matches!(self.kind, WlImageKind::DmaBuf(_))
    }
}

impl Drop for WlImage {
    fn drop(&mut self) {
        unsafe {
            if !self.buffer.is_null() {
                self.api.buffer_destroy(self.buffer);
            }
            if !self.ptr.is_null() && self.len != 0 {
                libc::munmap(self.ptr as *mut c_void, self.len);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_wayland_client_symbols() {
        let api = WaylandApi::get().expect("host libwayland-client should load");
        assert!(!api.wl_registry_interface.is_null());
        assert!(!api.wl_compositor_interface.is_null());
        assert!(!api.wl_surface_interface.is_null());
        assert!(!api.wl_shm_interface.is_null());
        assert!(!api.wl_shm_pool_interface.is_null());
        assert!(!api.wl_buffer_interface.is_null());
    }

    #[test]
    fn rejects_null_surface_inputs() {
        let result = unsafe { WaylandTarget::new(ptr::null_mut(), ptr::null_mut()) };
        assert_eq!(result.err(), Some(WaylandError::InvalidArgument));
    }

    #[test]
    fn dmabuf_protocol_descriptors_match_spec() {
        assert_eq!(
            unsafe { CStr::from_ptr(ZWP_LINUX_DMABUF_V1_INTERFACE.name) },
            c"zwp_linux_dmabuf_v1"
        );
        assert_eq!(ZWP_LINUX_DMABUF_V1_INTERFACE.version, 3);
        assert_eq!(ZWP_LINUX_DMABUF_V1_INTERFACE.method_count, 2);
        assert_eq!(ZWP_LINUX_DMABUF_V1_INTERFACE.event_count, 2);
        assert_eq!(
            unsafe { CStr::from_ptr(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE.name) },
            c"zwp_linux_buffer_params_v1"
        );
        assert_eq!(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE.version, 3);
        assert_eq!(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE.method_count, 4);
        assert_eq!(ZWP_LINUX_BUFFER_PARAMS_V1_INTERFACE.event_count, 2);
        assert_eq!(DmaBufFormat::Argb8888.drm_code(), 0x3432_5241);
        assert_eq!(DmaBufFormat::Abgr8888.drm_code(), 0x3432_4241);
    }

    #[test]
    fn dmabuf_modifier_selection_accepts_implicit_modifier() {
        let state = DmabufFormatState::default();
        state
            .implicit
            .fetch_or(DmaBufFormat::Argb8888.mask(), Ordering::Relaxed);
        assert_eq!(
            choose_dmabuf_modifier(&state, DmaBufFormat::Argb8888),
            Some((DRM_FORMAT_MOD_INVALID_HI, DRM_FORMAT_MOD_INVALID_LO))
        );
        assert_eq!(choose_dmabuf_modifier(&state, DmaBufFormat::Abgr8888), None);
        let state = DmabufFormatState::default();
        state
            .linear
            .fetch_or(DmaBufFormat::Abgr8888.mask(), Ordering::Relaxed);
        assert_eq!(
            choose_dmabuf_modifier(&state, DmaBufFormat::Abgr8888),
            Some((DRM_FORMAT_MOD_LINEAR_HI, DRM_FORMAT_MOD_LINEAR_LO))
        );
        assert_eq!(choose_dmabuf_modifier(&state, DmaBufFormat::Argb8888), None);
    }

    #[test]
    fn dmabuf_modifier_selection_prefers_linear_and_handles_v1_v2_fallback() {
        // When both linear and implicit are advertised, prefer explicit linear.
        let state = DmabufFormatState::default();
        state
            .linear
            .fetch_or(DmaBufFormat::Argb8888.mask(), Ordering::Relaxed);
        state
            .implicit
            .fetch_or(DmaBufFormat::Argb8888.mask(), Ordering::Relaxed);
        assert_eq!(
            choose_dmabuf_modifier(&state, DmaBufFormat::Argb8888),
            Some((DRM_FORMAT_MOD_LINEAR_HI, DRM_FORMAT_MOD_LINEAR_LO))
        );

        // Version 1/2 only emits format events (no modifier events).
        let state = DmabufFormatState::default();
        state
            .formats
            .fetch_or(DmaBufFormat::Argb8888.mask(), Ordering::Relaxed);
        assert_eq!(
            choose_dmabuf_modifier(&state, DmaBufFormat::Argb8888),
            Some((DRM_FORMAT_MOD_LINEAR_HI, DRM_FORMAT_MOD_LINEAR_LO))
        );
        assert_eq!(choose_dmabuf_modifier(&state, DmaBufFormat::Abgr8888), None);
    }
}
