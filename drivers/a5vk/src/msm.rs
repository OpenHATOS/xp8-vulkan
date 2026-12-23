//! Minimal, self-contained `drm/msm` UAPI layer for the Adreno 508 ICD.
//!
//! The definitions mirror `include/uapi/drm/msm_drm.h` from current mainline
//! Linux.  They are kept here instead of using the host's libdrm headers so
//! the AArch64 musl cross-build does not depend on a libdrm development
//! package.

use crate::settings;
use std::ffi::CString;
use std::io;
use std::os::fd::RawFd;
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use crate::memory::IovaLease;

pub const MSM_PIPE_NONE: u32 = 0x00;
pub const MSM_PIPE_3D0: u32 = 0x10;

pub const MSM_PARAM_GPU_ID: u32 = 0x01;
pub const MSM_PARAM_GMEM_SIZE: u32 = 0x02;
pub const MSM_PARAM_CHIP_ID: u32 = 0x03;
pub const MSM_PARAM_MAX_FREQ: u32 = 0x04;
pub const MSM_PARAM_GMEM_BASE: u32 = 0x06;
pub const MSM_PARAM_PRIORITIES: u32 = 0x07;
pub const MSM_PARAM_VA_START: u32 = 0x0e;
pub const MSM_PARAM_VA_SIZE: u32 = 0x0f;

pub const MSM_SUBMITQUEUE_PARAM_FAULTS: u32 = 0;

pub const MSM_BO_SCANOUT: u32 = 0x0000_0001;
pub const MSM_BO_GPU_READONLY: u32 = 0x0000_0002;
pub const MSM_BO_CACHE_MASK: u32 = 0x000f_0000;
pub const MSM_BO_CACHED: u32 = 0x0001_0000;
pub const MSM_BO_WC: u32 = 0x0002_0000;
pub const MSM_BO_CACHED_COHERENT: u32 = 0x0008_0000;

pub const MSM_INFO_GET_OFFSET: u32 = 0x00;
pub const MSM_INFO_GET_IOVA: u32 = 0x01;
pub const MSM_INFO_SET_IOVA: u32 = 0x04;

pub const MSM_PREP_READ: u32 = 0x01;
pub const MSM_PREP_WRITE: u32 = 0x02;
pub const MSM_PREP_NOSYNC: u32 = 0x04;
pub const MSM_PREP_BOOST: u32 = 0x08;

pub const MSM_SUBMIT_BO_READ: u32 = 0x0001;
pub const MSM_SUBMIT_BO_WRITE: u32 = 0x0002;
pub const MSM_SUBMIT_BO_DUMP: u32 = 0x0004;
pub const MSM_SUBMIT_BO_NO_IMPLICIT: u32 = 0x0008;

pub const MSM_SUBMIT_CMD_BUF: u32 = 0x0001;
pub const MSM_SUBMIT_CMD_IB_TARGET_BUF: u32 = 0x0002;

pub const MSM_SUBMIT_NO_IMPLICIT: u32 = 0x8000_0000;
pub const MSM_SUBMIT_FENCE_FD_IN: u32 = 0x4000_0000;
pub const MSM_SUBMIT_FENCE_FD_OUT: u32 = 0x2000_0000;
pub const MSM_SUBMIT_SYNCOBJ_IN: u32 = 0x0800_0000;
pub const MSM_SUBMIT_SYNCOBJ_OUT: u32 = 0x0400_0000;

pub const MSM_BO_FLAGS: u32 =
    MSM_BO_SCANOUT | MSM_BO_GPU_READONLY | MSM_BO_CACHE_MASK | MSM_BO_CACHED_COHERENT;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmTimespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmParam {
    pub pipe: u32,
    pub param: u32,
    pub value: u64,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemNew {
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemInfo {
    pub handle: u32,
    pub info: u32,
    pub value: u64,
    pub len: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemCpuPrep {
    pub handle: u32,
    pub op: u32,
    pub timeout: DrmMsmTimespec,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemCpuFini {
    pub handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemSubmitReloc {
    pub submit_offset: u32,
    pub or: u32,
    pub shift: i32,
    pub reloc_idx: u32,
    pub reloc_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemSubmitCmd {
    pub kind: u32,
    pub submit_idx: u32,
    pub submit_offset: u32,
    pub size: u32,
    pub pad: u32,
    pub nr_relocs: u32,
    pub relocs: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemSubmitBo {
    pub flags: u32,
    pub handle: u32,
    pub presumed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmGemSubmit {
    pub flags: u32,
    pub fence: u32,
    pub nr_bos: u32,
    pub nr_cmds: u32,
    pub bos: u64,
    pub cmds: u64,
    pub fence_fd: i32,
    pub queueid: u32,
    pub in_syncobjs: u64,
    pub out_syncobjs: u64,
    pub nr_in_syncobjs: u32,
    pub nr_out_syncobjs: u32,
    pub syncobj_stride: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmSyncobj {
    pub handle: u32,
    pub flags: u32,
    pub point: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmWaitFence {
    pub fence: u32,
    pub pad: u32,
    pub timeout: DrmMsmTimespec,
    pub queueid: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmPrimeHandle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DrmMsmSubmitqueueQuery {
    pub data: u64,
    pub id: u32,
    pub param: u32,
    pub len: u32,
    pub pad: u32,
}

// Linux `_IOC` encoding.  Keep these const so ioctl numbers are checked at
// compile time and never depend on C struct packing in a header.
const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u64 {
    ((dir << IOC_DIRSHIFT)
        | (ty << IOC_TYPESHIFT)
        | (nr << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)) as u64
}

const fn drm_iowr(nr: u32, size: usize) -> u64 {
    ioc(IOC_READ | IOC_WRITE, b'd' as u32, nr, size)
}

const fn drm_iow(nr: u32, size: usize) -> u64 {
    ioc(IOC_WRITE, b'd' as u32, nr, size)
}

const DRM_COMMAND_BASE: u32 = 0x40;
pub const DRM_IOCTL_GEM_CLOSE: u64 =
    drm_iow(0x09, std::mem::size_of::<DrmGemClose>());
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: u64 =
    drm_iowr(0x2d, std::mem::size_of::<DrmPrimeHandle>());
pub const DRM_CLOEXEC: u32 = libc::O_CLOEXEC as u32;
pub const DRM_RDWR: u32 = libc::O_RDWR as u32;
pub const DRM_IOCTL_MSM_GET_PARAM: u64 =
    drm_iowr(DRM_COMMAND_BASE + 0x00, std::mem::size_of::<DrmMsmParam>());
pub const DRM_IOCTL_MSM_GEM_NEW: u64 =
    drm_iowr(DRM_COMMAND_BASE + 0x02, std::mem::size_of::<DrmMsmGemNew>());
pub const DRM_IOCTL_MSM_GEM_INFO: u64 =
    drm_iowr(DRM_COMMAND_BASE + 0x03, std::mem::size_of::<DrmMsmGemInfo>());
pub const DRM_IOCTL_MSM_GEM_CPU_PREP: u64 =
    drm_iow(DRM_COMMAND_BASE + 0x04, std::mem::size_of::<DrmMsmGemCpuPrep>());
pub const DRM_IOCTL_MSM_GEM_CPU_FINI: u64 =
    drm_iow(DRM_COMMAND_BASE + 0x05, std::mem::size_of::<DrmMsmGemCpuFini>());
pub const DRM_IOCTL_MSM_GEM_SUBMIT: u64 =
    drm_iowr(DRM_COMMAND_BASE + 0x06, std::mem::size_of::<DrmMsmGemSubmit>());
pub const DRM_IOCTL_MSM_WAIT_FENCE: u64 =
    drm_iowr(DRM_COMMAND_BASE + 0x07, std::mem::size_of::<DrmMsmWaitFence>());
pub const DRM_IOCTL_MSM_SUBMITQUEUE_QUERY: u64 =
    drm_iow(DRM_COMMAND_BASE + 0x0c, std::mem::size_of::<DrmMsmSubmitqueueQuery>());

fn ioctl_inout<T>(fd: RawFd, request: u64, value: &mut T) -> io::Result<()> {
    loop {
        let ret = unsafe {
            libc::ioctl(
                fd,
                request as libc::Ioctl,
                value as *mut T as *mut libc::c_void,
            )
        };
        if ret >= 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

#[derive(Clone, Debug)]
pub struct MsmInfo {
    pub gpu_id: u64,
    pub gmem_size: u64,
    pub gmem_base: u64,
    pub chip_id: u64,
    pub max_freq: u64,
    pub priorities: u64,
    pub va_start: u64,
    pub va_size: u64,
    pub has_kernel_va_range: bool,
}

pub struct MsmDevice {
    fd: RawFd,
    info: MsmInfo,
}

impl MsmDevice {
    /// Open the default MSM render node and verify that it is an Adreno 508.
    pub fn open_default() -> io::Result<Arc<Self>> {
        let path = settings::get().render_node.clone();
        Self::open_path(&path)
    }

    pub fn open_path(path: &Path) -> io::Result<Arc<Self>> {
        let c_path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "render node path has NUL"))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        match Self::query_info_fd(fd) {
            Ok(info) => Ok(Arc::new(Self { fd, info })),
            Err(err) => {
                unsafe { libc::close(fd) };
                Err(err)
            }
        }
    }

    fn query_info_fd(fd: RawFd) -> io::Result<MsmInfo> {
        let query = |param| Self::query_param_fd(fd, param);
        let gpu_id = query(MSM_PARAM_GPU_ID)?;
        if gpu_id != 508 {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("MSM GPU id {gpu_id} is not Adreno 508"),
            ));
        }
        let gmem_size = query(MSM_PARAM_GMEM_SIZE).unwrap_or(0);
        let gmem_base = query(MSM_PARAM_GMEM_BASE).unwrap_or(0);
        let chip_id = query(MSM_PARAM_CHIP_ID).unwrap_or(0);
        let max_freq = query(MSM_PARAM_MAX_FREQ).unwrap_or(0);
        let priorities = query(MSM_PARAM_PRIORITIES).unwrap_or(1);
        let va_start = query(MSM_PARAM_VA_START);
        let va_size = query(MSM_PARAM_VA_SIZE);
        let (va_start, va_size, has_kernel_va_range) = match (va_start, va_size) {
            (Ok(start), Ok(size)) if size != 0 => (start, size, true),
            // Pre-VA-query kernels still expose IOVA via MSM_INFO_GET_IOVA.
            // Keep a conservative 32-bit range for the allocator fallback.
            _ => (0, 1u64 << 32, false),
        };
        Ok(MsmInfo {
            gpu_id,
            gmem_size,
            gmem_base,
            chip_id,
            max_freq,
            priorities,
            va_start,
            va_size,
            has_kernel_va_range,
        })
    }

    fn query_param_fd(fd: RawFd, param: u32) -> io::Result<u64> {
        let mut req = DrmMsmParam {
            pipe: MSM_PIPE_3D0,
            param,
            ..Default::default()
        };
        ioctl_inout(fd, DRM_IOCTL_MSM_GET_PARAM, &mut req)?;
        Ok(req.value)
    }

    pub fn info(&self) -> &MsmInfo {
        &self.info
    }

    pub fn query_param(&self, param: u32) -> io::Result<u64> {
        Self::query_param_fd(self.fd, param)
    }

    pub fn gem_new(&self, size: u64, flags: u32) -> io::Result<u32> {
        if size == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero-sized GEM request"));
        }
        if flags & !MSM_BO_FLAGS != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "unknown MSM_BO flag"));
        }
        let mut req = DrmMsmGemNew { size, flags, handle: 0 };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_NEW, &mut req)?;
        if req.handle == 0 {
            return Err(io::Error::new(io::ErrorKind::Other, "MSM returned a null GEM handle"));
        }
        if size >= 1 << 20 && settings::get().page_runs {
            match self.page_frames(req.handle, size) {
                Ok(frames) => eprintln!("a5vk: page runs size={size} flags={flags:#x} {}", describe_frames(&frames)),
                Err(e) => eprintln!("a5vk: page runs size={size} flags={flags:#x} error={e}"),
            }
        }
        Ok(req.handle)
    }

    /// Diagnostic for issue 95: the physical page number of each page of a new
    /// buffer. Reads one byte of each page through a temporary mapping, so that
    /// `/proc/self/pagemap` has its address. Needs CAP_SYS_ADMIN.
    fn page_frames(&self, handle: u32, size: u64) -> io::Result<Vec<u64>> {
        use std::os::unix::fs::FileExt;
        let pages = size.div_ceil(4096) as usize;
        let offset = self.gem_offset(handle)?;
        // SAFETY: a new shared mapping of a buffer that this process owns.
        let ptr = unsafe {
            libc::mmap(ptr::null_mut(), pages * 4096, libc::PROT_READ, libc::MAP_SHARED, self.fd, offset as libc::off_t)
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        for page in 0..pages {
            // SAFETY: the offset is inside the mapping.
            unsafe { ptr::read_volatile(ptr.cast::<u8>().add(page * 4096)) };
        }
        let mut entries = vec![0u8; pages * 8];
        let read = std::fs::File::open("/proc/self/pagemap")
            .and_then(|map| map.read_exact_at(&mut entries, ptr as u64 / 4096 * 8));
        // SAFETY: the mapping from above, with the same length.
        unsafe { libc::munmap(ptr, pages * 4096) };
        read?;
        Ok(entries
            .chunks_exact(8)
            .map(|entry| u64::from_ne_bytes(entry.try_into().unwrap()))
            // Bit 63: the page is present. Bits 0 to 54: its number.
            .map(|entry| if entry >> 63 == 1 { entry & ((1 << 55) - 1) } else { 0 })
            .collect())
    }

    fn gem_info(&self, handle: u32, info: u32) -> io::Result<u64> {
        let mut req = DrmMsmGemInfo {
            handle,
            info,
            value: 0,
            len: 0,
            pad: 0,
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_INFO, &mut req)?;
        Ok(req.value)
    }

    pub fn gem_close(&self, handle: u32) -> io::Result<()> {
        let mut req = DrmGemClose { handle, pad: 0 };
        ioctl_inout(self.fd, DRM_IOCTL_GEM_CLOSE, &mut req)
    }

    pub fn gem_export_dmabuf(&self, handle: u32, flags: u32) -> io::Result<RawFd> {
        let mut req = DrmPrimeHandle { handle, flags, fd: -1 };
        ioctl_inout(self.fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut req)?;
        if req.fd < 0 {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "DRM_IOCTL_PRIME_HANDLE_TO_FD returned a negative fd",
            ));
        }
        Ok(req.fd)
    }

    pub fn gem_cpu_prep(&self, handle: u32, op: u32) -> io::Result<()> {
        let mut req = DrmMsmGemCpuPrep {
            handle,
            op,
            timeout: DrmMsmTimespec { tv_sec: 0, tv_nsec: 0 },
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_CPU_PREP, &mut req)
    }

    pub fn gem_cpu_fini(&self, handle: u32) -> io::Result<()> {
        let mut req = DrmMsmGemCpuFini { handle };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_CPU_FINI, &mut req)
    }

    pub fn gem_iova(&self, handle: u32) -> io::Result<u64> {
        self.gem_info(handle, MSM_INFO_GET_IOVA)
    }

    pub fn gem_offset(&self, handle: u32) -> io::Result<u64> {
        self.gem_info(handle, MSM_INFO_GET_OFFSET)
    }

    pub fn gem_set_iova(&self, handle: u32, iova: u64) -> io::Result<()> {
        let mut req = DrmMsmGemInfo {
            handle,
            info: MSM_INFO_SET_IOVA,
            value: iova,
            len: 0,
            pad: 0,
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_INFO, &mut req)
    }

    pub fn submit(
        &self,
        bos: &[DrmMsmGemSubmitBo],
        cmds: &[DrmMsmGemSubmitCmd],
        flags: u32,
    ) -> io::Result<u32> {
        if bos.is_empty() || cmds.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty MSM submit"));
        }
        for cmd in cmds {
            if cmd.submit_idx as usize >= bos.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "submit command references an out-of-range BO",
                ));
            }
            if cmd.nr_relocs != 0 || cmd.relocs != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "relocations are not implemented yet",
                ));
            }
        }
        let mut req = DrmMsmGemSubmit {
            flags: MSM_PIPE_3D0 | flags,
            fence: 0,
            nr_bos: bos.len() as u32,
            nr_cmds: cmds.len() as u32,
            bos: bos.as_ptr() as u64,
            cmds: cmds.as_ptr() as u64,
            fence_fd: -1,
            queueid: 0,
            ..Default::default()
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_GEM_SUBMIT, &mut req)?;
        Ok(req.fence)
    }

    /// GPU faults and hangs that the kernel blamed on submits of this file.
    /// Faults of other clients are not in this count. After a hang the kernel
    /// completes the fence, so a wait alone does not show the failure.
    pub fn queue_faults(&self) -> io::Result<u32> {
        let mut faults = 0u32;
        // Queue 0 is the default queue, which `submit` uses.
        let mut req = DrmMsmSubmitqueueQuery {
            data: &mut faults as *mut u32 as u64,
            param: MSM_SUBMITQUEUE_PARAM_FAULTS,
            len: std::mem::size_of::<u32>() as u32,
            ..Default::default()
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_SUBMITQUEUE_QUERY, &mut req)?;
        // The kernel wrote through the pointer in `req`.
        Ok(unsafe { std::ptr::read_volatile(&faults) })
    }

    pub fn wait_fence(&self, fence: u32, timeout_ms: u64) -> io::Result<()> {
        let mut now = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // The kernel takes an absolute CLOCK_MONOTONIC timeout, not a
        // relative duration.
        let nanos = (timeout_ms as i64)
            .saturating_mul(1_000_000)
            .saturating_add(now.tv_nsec as i64);
        let mut req = DrmMsmWaitFence {
            fence,
            pad: 0,
            timeout: DrmMsmTimespec {
                tv_sec: now.tv_sec as i64 + nanos / 1_000_000_000,
                tv_nsec: nanos % 1_000_000_000,
            },
            queueid: 0,
        };
        ioctl_inout(self.fd, DRM_IOCTL_MSM_WAIT_FENCE, &mut req)
    }
}

#[cfg(any(test, feature = "panic-injection"))]
impl MsmDevice {
    /// No kernel device: every ioctl fails.
    pub(crate) fn without_gpu() -> Arc<Self> {
        let info = MsmInfo {
            gpu_id: 0, gmem_size: 0, gmem_base: 0, chip_id: 0, max_freq: 0, priorities: 1,
            va_start: 0x1000_0000, va_size: 0x1000_0000, has_kernel_va_range: false,
        };
        Arc::new(Self { fd: -1, info })
    }
}

impl Drop for MsmDevice {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
    }
}

/// A GEM object owned by a device.  Closing the handle is synchronous with
/// respect to the kernel (in-flight submissions keep their own reference).
pub struct Gem {
    dev: Arc<MsmDevice>,
    handle: u32,
    size: u64,
    flags: u32,
    iova_lease: Option<IovaLease>,
}

impl Gem {
    pub fn new(dev: Arc<MsmDevice>, size: u64, flags: u32) -> io::Result<Self> {
        let handle = dev.gem_new(size, flags)?;
        Ok(Self { dev, handle, size, flags, iova_lease: None })
    }

    pub fn handle(&self) -> u32 {
        self.handle
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn flags(&self) -> u32 {
        self.flags
    }

    pub fn device(&self) -> &Arc<MsmDevice> {
        &self.dev
    }

    pub fn export_dmabuf(&self, flags: u32) -> io::Result<RawFd> {
        self.dev.gem_export_dmabuf(self.handle, flags)
    }

    pub fn iova(&self) -> io::Result<u64> {
        self.dev.gem_iova(self.handle)
    }

    pub fn assign_iova(&mut self, lease: IovaLease) -> io::Result<()> {
        if self.iova_lease.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "GEM already owns an IOVA lease"));
        }
        self.dev.gem_set_iova(self.handle, lease.address())?;
        self.iova_lease = Some(lease);
        Ok(())
    }

    /// Map the object into the process address space.  The caller must ensure
    /// the mapping is not accessed concurrently with a resetting GPU.
    pub fn map(&self, length: u64, offset: u64) -> io::Result<MappedGem> {
        if length == 0 || offset.checked_add(length).is_none() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid GEM mapping range"));
        }
        let mmap_offset = self.dev.gem_offset(self.handle)?;
        let total = mmap_offset
            .checked_add(offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "GEM mmap offset overflow"))?;
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                length as libc::size_t,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.dev.fd,
                total as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(MappedGem { ptr: ptr as *mut u8, length })
    }
}

impl Drop for Gem {
    fn drop(&mut self) {
        if self.dev.gem_close(self.handle).is_err() {
            if let Some(lease) = self.iova_lease.take() {
                lease.retain();
            }
        }
        // A successful close releases the userspace lease after this method.
    }
}

pub struct MappedGem {
    ptr: *mut u8,
    length: u64,
}

// A GEM mmap is process-wide, so its ownership can move between threads.
// Safe methods expose only a raw pointer and a length. Actual accesses must
// obey Vulkan host synchronization and the DeviceState submission mutex;
// the final owner alone unmaps the range in Drop.
unsafe impl Send for MappedGem {}
unsafe impl Sync for MappedGem {}

impl MappedGem {
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> u64 {
        self.length
    }
}

impl Drop for MappedGem {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.length as libc::size_t);
        }
    }
}

/// How scattered a buffer is: contiguous runs, and the pages that are in fully
/// contiguous blocks of 64 KiB and 2 MiB at the same alignment in the buffer.
fn describe_frames(frames: &[u64]) -> String {
    let missing = frames.iter().filter(|frame| **frame == 0).count();
    let mut runs = 0;
    let mut longest = 0;
    let mut length = 0;
    for (i, frame) in frames.iter().enumerate() {
        if i > 0 && *frame != 0 && *frame == frames[i - 1] + 1 {
            length += 1;
        } else {
            runs += 1;
            length = 1;
        }
        longest = longest.max(length);
    }
    let blocks = |pages: usize| {
        frames.chunks_exact(pages)
            .filter(|block| block[0] != 0 && block[0] % pages as u64 == 0 && block.windows(2).all(|w| w[1] == w[0] + 1))
            .count()
    };
    format!(
        "pages={} missing={missing} runs={runs} longest={longest} blocks_64k={} blocks_2m={} first={:#x}",
        frames.len(), blocks(16), blocks(512), frames.first().copied().unwrap_or(0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uapi_layouts_are_stable() {
        assert_eq!(std::mem::size_of::<DrmMsmParam>(), 24);
        assert_eq!(std::mem::size_of::<DrmMsmGemNew>(), 16);
        assert_eq!(std::mem::size_of::<DrmMsmGemInfo>(), 24);
        assert_eq!(std::mem::size_of::<DrmMsmGemCpuPrep>(), 24);
        assert_eq!(std::mem::size_of::<DrmMsmGemSubmitBo>(), 16);
        assert_eq!(std::mem::size_of::<DrmMsmGemSubmitCmd>(), 32);
        assert_eq!(std::mem::size_of::<DrmMsmGemSubmit>(), 72);
        assert_eq!(std::mem::size_of::<DrmMsmSyncobj>(), 16);
        assert_eq!(std::mem::size_of::<DrmMsmSubmitqueueQuery>(), 24);
    }

    #[test]
    fn ioctl_numbers_match_linux_encoding() {
        // DRM_IOCTL_MSM_GET_PARAM: _IOWR('d', 0x40, 24)
        assert_eq!(DRM_IOCTL_MSM_GET_PARAM, 0xc018_6440);
        // DRM_IOCTL_MSM_GEM_NEW: _IOWR('d', 0x42, 16)
        assert_eq!(DRM_IOCTL_MSM_GEM_NEW, 0xc010_6442);
        // DRM_IOCTL_GEM_CLOSE: _IOW('d', 0x09, 8)
        assert_eq!(DRM_IOCTL_GEM_CLOSE, 0x4008_6409);
        assert_eq!(std::mem::size_of::<DrmPrimeHandle>(), 12);
        // DRM_IOCTL_PRIME_HANDLE_TO_FD: _IOWR('d', 0x2d, 12)
        assert_eq!(DRM_IOCTL_PRIME_HANDLE_TO_FD, 0xc00c_642d);
        // DRM_IOCTL_MSM_SUBMITQUEUE_QUERY: _IOW('d', 0x4c, 24)
        assert_eq!(DRM_IOCTL_MSM_SUBMITQUEUE_QUERY, 0x4018_644c);
    }

    #[test]
    fn page_runs_are_counted() {
        // One aligned block of 64 KiB, then two single pages, then a missing one.
        let mut frames: Vec<u64> = (32..48).collect();
        frames.extend([100, 7, 0]);
        assert_eq!(
            super::describe_frames(&frames),
            "pages=19 missing=1 runs=4 longest=16 blocks_64k=1 blocks_2m=0 first=0x20",
        );
        // Contiguous, but not aligned.
        let frames: Vec<u64> = (33..49).collect();
        assert!(super::describe_frames(&frames).contains("runs=1 longest=16 blocks_64k=0"));
    }

    #[test]
    fn open_rejects_non_adreno_or_missing_node() {
        // This must not fail the suite on a host without the XP8 render node.
        let result = MsmDevice::open_path(Path::new("/dev/dri/renderD128"));
        match result {
            Ok(dev) => assert_eq!(dev.info().gpu_id, 508),
            Err(_) => {}
        }
    }
}
