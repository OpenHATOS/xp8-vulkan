//! Host-testable Wayland WSI state and the first `wl_shm` present path.
//!
//! The real Wayland client bindings live behind the ICD surface/swapchain
//! entry points; this module owns the resize/acquire/present/out-of-date state
//! machine and the linear-image -> `wl_shm` pixel conversion so both can be
//! tested without a compositor.

use ash::vk;
use std::time::{Duration, Instant};

use crate::transfer::{ImageGeometry, TransferError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WsiError {
    InvalidArgument,
    OutOfDate,
    SurfaceLost,
    Unsupported,
    ImageInUse,
    NotAcquired,
}

impl From<TransferError> for WsiError {
    fn from(err: TransferError) -> Self {
        match err {
            TransferError::UnsupportedFormat | TransferError::MismatchedLayout => {
                WsiError::Unsupported
            }
            _ => WsiError::InvalidArgument,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShmFormat {
    Argb8888,
    Xrgb8888,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SwapchainConfig {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub min_image_count: u32,
    pub present_mode: vk::PresentModeKHR,
}

impl SwapchainConfig {
    pub fn new(
        width: u32,
        height: u32,
        format: vk::Format,
        min_image_count: u32,
        present_mode: vk::PresentModeKHR,
    ) -> Result<Self, WsiError> {
        if width == 0
            || height == 0
            || min_image_count == 0
            || format == vk::Format::UNDEFINED
        {
            return Err(WsiError::InvalidArgument);
        }
        Ok(Self {
            width,
            height,
            format,
            min_image_count,
            present_mode,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SwapchainImageState {
    pub acquired: bool,
    pub layout: vk::ImageLayout,
    pub present_pending: bool,
}

impl Default for SwapchainImageState {
    fn default() -> Self {
        Self {
            acquired: false,
            layout: vk::ImageLayout::UNDEFINED,
            present_pending: false,
        }
    }
}

/// Acquire/present/resize state machine for a swapchain.
///
/// Images start in `UNDEFINED`, move to `PRESENT_SRC_KHR` through the caller's
/// render path, are attached/presented, and return to `UNDEFINED` for the next
/// acquire.  Anything that changes the surface extent marks the swapchain
/// out-of-date; the caller recreates it before acquiring again.
pub struct SwapchainState {
    config: SwapchainConfig,
    images: Vec<SwapchainImageState>,
    out_of_date: bool,
    surface_lost: bool,
    next_acquire: usize,
    present_count: u64,
}

pub(crate) struct AcquiredImage {
    pub index: u32,
    previous_next: usize,
    previous_state: SwapchainImageState,
}

pub(crate) enum AcquireAttempt<T> {
    Acquired(u32),
    Busy(T),
}

/// Retry under the caller's state lock, then wait outside that lock. Bounded
/// slices ensure even an infinite acquire notices retirement, destruction, or
/// device loss when no compositor event arrives.
pub(crate) fn wait_for_acquire<T>(
    timeout_ns: u64,
    mut attempt: impl FnMut() -> Result<AcquireAttempt<T>, vk::Result>,
    mut wait: impl FnMut(T, u64) -> Result<(), vk::Result>,
) -> Result<u32, vk::Result> {
    const WAIT_SLICE_NS: u64 = 10_000_000;
    let start = Instant::now();
    let timeout = Duration::from_nanos(timeout_ns);
    loop {
        match attempt()? {
            AcquireAttempt::Acquired(index) => return Ok(index),
            AcquireAttempt::Busy(candidates) => {
                if timeout_ns == 0 {
                    return Err(vk::Result::NOT_READY);
                }
                let remaining = if timeout_ns == u64::MAX {
                    WAIT_SLICE_NS
                } else {
                    timeout.saturating_sub(start.elapsed()).as_nanos()
                        .min(u128::from(WAIT_SLICE_NS)) as u64
                };
                if remaining == 0 {
                    return Err(vk::Result::TIMEOUT);
                }
                wait(candidates, remaining)?;
            }
        }
    }
}

impl SwapchainState {
    pub fn new(config: SwapchainConfig, image_count: u32) -> Result<Self, WsiError> {
        if image_count == 0 || image_count < config.min_image_count {
            return Err(WsiError::InvalidArgument);
        }
        Ok(Self {
            config,
            images: vec![SwapchainImageState::default(); image_count as usize],
            out_of_date: false,
            surface_lost: false,
            next_acquire: 0,
            present_count: 0,
        })
    }

    pub fn config(&self) -> SwapchainConfig {
        self.config
    }

    pub fn image_count(&self) -> u32 {
        self.images.len() as u32
    }

    pub fn image_state(&self, index: u32) -> Result<SwapchainImageState, WsiError> {
        self.images
            .get(index as usize)
            .copied()
            .ok_or(WsiError::InvalidArgument)
    }

    pub fn is_out_of_date(&self) -> bool {
        self.out_of_date
    }

    pub fn is_surface_lost(&self) -> bool {
        self.surface_lost
    }

    pub fn present_count(&self) -> u64 {
        self.present_count
    }

    pub fn mark_surface_lost(&mut self) {
        self.surface_lost = true;
    }

    /// Retire this swapchain (for example, when passed as `oldSwapchain` to
    /// `vkCreateSwapchainKHR`). Subsequent acquires and presents return
    /// `WsiError::OutOfDate` until destroyed or recreated.
    pub fn retire(&mut self) {
        self.out_of_date = true;
    }

    /// Update the surface extent.  A changed extent marks the current
    /// swapchain out-of-date; the caller must recreate it.
    pub fn resize(&mut self, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            self.out_of_date = true;
            return false;
        }
        if width != self.config.width || height != self.config.height {
            self.out_of_date = true;
            return false;
        }
        true
    }

    pub fn recreate(&mut self, config: SwapchainConfig, image_count: u32) -> Result<(), WsiError> {
        if image_count == 0 || image_count < config.min_image_count {
            return Err(WsiError::InvalidArgument);
        }
        self.config = config;
        self.images = vec![SwapchainImageState::default(); image_count as usize];
        self.out_of_date = false;
        self.surface_lost = false;
        self.next_acquire = 0;
        Ok(())
    }

    pub fn acquire(&mut self) -> Result<u32, WsiError> {
        if self.surface_lost {
            return Err(WsiError::SurfaceLost);
        }
        if self.out_of_date {
            return Err(WsiError::OutOfDate);
        }
        for offset in 0..self.images.len() {
            let index = (self.next_acquire + offset) % self.images.len();
            if !self.images[index].acquired && !self.images[index].present_pending {
                self.images[index].acquired = true;
                self.images[index].layout = vk::ImageLayout::UNDEFINED;
                self.next_acquire = (index + 1) % self.images.len();
                return Ok(index as u32);
            }
        }
        Err(WsiError::OutOfDate)
    }

    /// Acquire the next image that is neither currently acquired by the
    /// application nor awaiting compositor release. `is_released(index)` is
    /// consulted to clear `present_pending` on images whose `wl_buffer.release`
    /// has arrived. Returns `WsiError::ImageInUse` when every image is busy.
    pub fn acquire_with_release(
        &mut self,
        is_released: impl FnMut(u32) -> bool,
    ) -> Result<u32, WsiError> {
        self.reserve_with_release(is_released).map(|image| image.index)
    }

    pub(crate) fn reserve_with_release(
        &mut self,
        mut is_released: impl FnMut(u32) -> bool,
    ) -> Result<AcquiredImage, WsiError> {
        if self.surface_lost {
            return Err(WsiError::SurfaceLost);
        }
        if self.out_of_date {
            return Err(WsiError::OutOfDate);
        }
        for (idx, image) in self.images.iter_mut().enumerate() {
            if image.present_pending && is_released(idx as u32) {
                image.present_pending = false;
            }
        }
        for offset in 0..self.images.len() {
            let index = (self.next_acquire + offset) % self.images.len();
            if !self.images[index].acquired && !self.images[index].present_pending {
                let acquired = AcquiredImage {
                    index: index as u32,
                    previous_next: self.next_acquire,
                    previous_state: self.images[index],
                };
                self.images[index].acquired = true;
                self.images[index].layout = vk::ImageLayout::UNDEFINED;
                self.next_acquire = (index + 1) % self.images.len();
                return Ok(acquired);
            }
        }
        Err(WsiError::ImageInUse)
    }

    /// Restore the reservation if publishing its synchronization objects
    /// failed. Must be called while still holding the swapchain state lock.
    pub(crate) fn cancel_acquire(&mut self, acquired: AcquiredImage) {
        self.images[acquired.index as usize] = acquired.previous_state;
        self.next_acquire = acquired.previous_next;
    }

    pub(crate) fn pending_release_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.images.iter().enumerate().filter_map(|(index, image)| {
            image.present_pending.then_some(index)
        })
    }

    /// Mark an acquired image as ready for presentation.  The render path
    /// normally records this layout transition itself before calling present.
    pub fn mark_present_source(&mut self, index: u32) -> Result<(), WsiError> {
        let image = self
            .images
            .get_mut(index as usize)
            .ok_or(WsiError::InvalidArgument)?;
        if !image.acquired {
            return Err(WsiError::NotAcquired);
        }
        image.layout = vk::ImageLayout::PRESENT_SRC_KHR;
        Ok(())
    }

    /// Present an acquired image and immediately return it to the pool.
    /// Prefer `present_pending` + `acquire_with_release` when tracking
    /// compositor `wl_buffer.release` backpressure.
    pub fn present(&mut self, index: u32) -> Result<(), WsiError> {
        if self.surface_lost {
            return Err(WsiError::SurfaceLost);
        }
        if self.out_of_date {
            return Err(WsiError::OutOfDate);
        }
        let image = self
            .images
            .get_mut(index as usize)
            .ok_or(WsiError::InvalidArgument)?;
        if !image.acquired {
            return Err(WsiError::NotAcquired);
        }
        image.acquired = false;
        image.present_pending = false;
        image.layout = vk::ImageLayout::UNDEFINED;
        self.present_count += 1;
        Ok(())
    }

    /// Present an acquired image and keep it marked `present_pending` until
    /// the compositor releases its `wl_buffer` (cleared by `release_image` or
    /// `acquire_with_release`).
    pub fn present_pending(&mut self, index: u32) -> Result<(), WsiError> {
        if self.surface_lost {
            return Err(WsiError::SurfaceLost);
        }
        if self.out_of_date {
            return Err(WsiError::OutOfDate);
        }
        let image = self
            .images
            .get_mut(index as usize)
            .ok_or(WsiError::InvalidArgument)?;
        if !image.acquired {
            return Err(WsiError::NotAcquired);
        }
        image.acquired = false;
        image.present_pending = true;
        image.layout = vk::ImageLayout::UNDEFINED;
        self.present_count += 1;
        Ok(())
    }

    /// Mark a presented image as released by the compositor so it can be
    /// acquired again.
    pub fn release_image(&mut self, index: u32) -> Result<(), WsiError> {
        let image = self
            .images
            .get_mut(index as usize)
            .ok_or(WsiError::InvalidArgument)?;
        image.present_pending = false;
        Ok(())
    }

    /// Clean shutdown: release all acquired images and reject further use.
    pub fn shutdown(&mut self) {
        self.surface_lost = true;
        for image in &mut self.images {
            image.acquired = false;
            image.present_pending = false;
            image.layout = vk::ImageLayout::UNDEFINED;
        }
        self.images.clear();
    }
}

/// Copy a linear Vulkan image into a `wl_shm` buffer using the ARGB8888 /
/// XRGB8888 byte layout (little-endian B, G, R, A) expected by Wayland.
/// This is the correctness path before DMA-BUF support.
pub fn copy_image_to_shm(
    image: &[u8],
    geometry: &ImageGeometry,
    shm: &mut [u8],
    shm_stride: u32,
    shm_format: ShmFormat,
    image_offset: vk::Offset3D,
    extent: vk::Extent3D,
) -> Result<(), WsiError> {
    if extent.depth != 1
        || extent.width == 0
        || extent.height == 0
        || image_offset.z != 0
        || image_offset.x < 0
        || image_offset.y < 0
        || geometry.mip_levels != 1
        || geometry.array_layers != 1
    {
        return Err(WsiError::InvalidArgument);
    }
    let x0 = image_offset.x as u64;
    let y0 = image_offset.y as u64;
    let width = u64::from(extent.width);
    let height = u64::from(extent.height);
    if x0 + width > u64::from(geometry.width)
        || y0 + height > u64::from(geometry.height)
        || u64::from(shm_stride) < width * 4
        || shm.len() < usize::try_from(u64::from(shm_stride) * height).map_err(|_| WsiError::InvalidArgument)?
        || image.len() < geometry.size as usize
    {
        return Err(WsiError::InvalidArgument);
    }
    let bpp = u64::from(geometry.bpp);
    for y in 0..height {
        let src_row = geometry
            .subresource_offset(0, 0)
            .map_err(WsiError::from)?
            .checked_add(geometry.row_pitch * (y0 + y))
            .and_then(|v| v.checked_add(x0 * bpp))
            .ok_or(WsiError::InvalidArgument)?;
        let dst_row = u64::from(shm_stride) * y;
        for x in 0..width {
            let so = (src_row + x * bpp) as usize;
            let dof = (dst_row + x * 4) as usize;
            let px = &image[so..so + geometry.bpp as usize];
            let (r, g, b, a) = match geometry.format {
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                    (px[0], px[1], px[2], px[3])
                }
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                    (px[2], px[1], px[0], px[3])
                }
                _ => return Err(WsiError::Unsupported),
            };
            let alpha = if shm_format == ShmFormat::Xrgb8888 { 0xff } else { a };
            shm[dof] = b;
            shm[dof + 1] = g;
            shm[dof + 2] = r;
            shm[dof + 3] = alpha;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::SyncState;
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;

    fn config(width: u32, height: u32) -> SwapchainConfig {
        SwapchainConfig::new(
            width,
            height,
            vk::Format::B8G8R8A8_UNORM,
            2,
            vk::PresentModeKHR::FIFO,
        )
        .unwrap()
    }

    #[test]
    fn stalled_acquire_allows_other_threads_and_observes_swapchain_removal() {
        for destroy in [false, true] {
            let mut chain = SwapchainState::new(config(64, 64), 2).unwrap();
            for _ in 0..2 {
                let index = chain.acquire_with_release(|_| false).unwrap();
                chain.present_pending(index).unwrap();
            }
            let device = Arc::new(Mutex::new(Some(chain)));
            let surfaces = Arc::new(Mutex::new(()));
            let (waiting_tx, waiting_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (wait_device, wait_surfaces) = (device.clone(), surfaces.clone());
            let waiter = thread::spawn(move || {
                wait_for_acquire(u64::MAX, || {
                    let mut state = wait_device.lock().unwrap();
                    let _surfaces = wait_surfaces.lock().unwrap();
                    let chain = state.as_mut().ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
                    match chain.reserve_with_release(|_| false) {
                        Ok(image) => Ok(AcquireAttempt::Acquired(image.index)),
                        Err(WsiError::ImageInUse) => Ok(AcquireAttempt::Busy(())),
                        Err(WsiError::OutOfDate) => Err(vk::Result::ERROR_OUT_OF_DATE_KHR),
                        Err(error) => panic!("unexpected acquire error {error:?}"),
                    }
                }, |(), ns| {
                    assert!(ns <= 10_000_000);
                    waiting_tx.send(()).unwrap();
                    // The fake compositor never releases a buffer.
                    resume_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                    Ok(())
                })
            });
            waiting_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            {
                let mut state = device.try_lock().expect("device lock held across wait");
                let _surfaces = surfaces.try_lock().expect("surface lock held across wait");
                if destroy {
                    *state = None;
                } else {
                    state.as_mut().unwrap().retire();
                }
            }
            resume_tx.send(()).unwrap();
            assert_eq!(waiter.join().unwrap(), Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        }
    }

    #[test]
    fn acquire_timeout_rechecks_with_bounded_waits() {
        assert_eq!(wait_for_acquire(0,
            || Ok(AcquireAttempt::Busy(())),
            |(), _| panic!("zero timeout must not wait")), Err(vk::Result::NOT_READY));
        let start = Instant::now();
        let mut waits = 0;
        assert_eq!(wait_for_acquire(25_000_000,
            || Ok(AcquireAttempt::Busy(())),
            |(), ns| {
                assert!(ns > 0 && ns <= 10_000_000);
                waits += 1;
                thread::sleep(Duration::from_nanos(ns));
                Ok(())
            }), Err(vk::Result::TIMEOUT));
        assert!(waits > 0);
        assert!(start.elapsed() >= Duration::from_millis(25));
    }

    #[test]
    fn acquire_wait_ignores_held_unpresented_image() {
        let mut chain = SwapchainState::new(config(64, 64), 3).unwrap();
        for index in 0..2 {
            assert_eq!(chain.acquire_with_release(|_| false), Ok(index));
            chain.present_pending(index).unwrap();
        }
        // The third wl_buffer has never been presented, so its release
        // flag is initially true despite being held by the application.
        let released = [false, false, true];
        assert_eq!(chain.acquire_with_release(|i| released[i as usize]), Ok(2));
        assert_eq!(chain.acquire_with_release(|i| released[i as usize]), Err(WsiError::ImageInUse));
        let pending = chain.pending_release_indices().collect::<Vec<_>>();
        assert_eq!(pending, vec![0, 1]);
        assert!(!pending.iter().any(|&index| released[index]));
        assert_eq!(chain.acquire_with_release(|i| i != 1), Ok(0));
    }

    #[test]
    fn failed_acquire_signal_restores_image_and_cursor() {
        let mut chain = SwapchainState::new(config(64, 64), 3).unwrap();
        let sync = SyncState::default();
        sync.insert_binary(1).unwrap();
        sync.insert_fence(2, false).unwrap();
        sync.signal_binary(1).unwrap();
        let acquired = chain.reserve_with_release(|_| true).unwrap();
        assert_eq!(acquired.index, 0);
        assert!(sync.signal_acquire(1, 2).is_err());
        chain.cancel_acquire(acquired);
        assert!(!chain.image_state(0).unwrap().acquired);
        assert_eq!(sync.fence_status(2), vk::Result::NOT_READY);
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::SUCCESS);
        let acquired = chain.reserve_with_release(|_| true).unwrap();
        assert_eq!(acquired.index, 0);
        // An invalid fence must also leave the semaphore untouched.
        assert!(sync.signal_acquire(1, 999).is_err());
        chain.cancel_acquire(acquired);
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::TIMEOUT);
        let acquired = chain.reserve_with_release(|_| true).unwrap();
        assert_eq!(acquired.index, 0);
        sync.signal_acquire(1, 2).unwrap();
        assert_eq!(sync.fence_status(2), vk::Result::SUCCESS);
        assert_eq!(sync.consume_binary(&[1], 0), vk::Result::SUCCESS);
    }

    #[test]
    fn acquire_present_cycles_and_reuses_images() {
        let mut chain = SwapchainState::new(config(64, 64), 2).unwrap();
        let a = chain.acquire().unwrap();
        let b = chain.acquire().unwrap();
        assert_ne!(a, b);
        assert_eq!(chain.acquire(), Err(WsiError::OutOfDate));
        chain.mark_present_source(a).unwrap();
        assert_eq!(
            chain.image_state(a).unwrap().layout.as_raw(),
            vk::ImageLayout::PRESENT_SRC_KHR.as_raw()
        );
        chain.present(a).unwrap();
        assert_eq!(chain.present_count(), 1);
        assert_eq!(chain.acquire().unwrap(), a);
        chain.present(b).unwrap();
        assert_eq!(chain.present_count(), 2);
    }

    #[test]
    fn resize_marks_out_of_date_until_recreated() {
        let mut chain = SwapchainState::new(config(64, 64), 2).unwrap();
        assert!(chain.resize(64, 64));
        assert!(chain.acquire().is_ok());
        assert!(!chain.resize(128, 64));
        assert!(chain.is_out_of_date());
        assert_eq!(chain.acquire(), Err(WsiError::OutOfDate));
        chain.recreate(config(128, 64), 2).unwrap();
        assert!(!chain.is_out_of_date());
        assert!(chain.acquire().is_ok());
    }

    #[test]
    fn surface_lost_and_clean_shutdown() {
        let mut chain = SwapchainState::new(config(32, 32), 2).unwrap();
        let index = chain.acquire().unwrap();
        chain.mark_surface_lost();
        assert_eq!(chain.acquire(), Err(WsiError::SurfaceLost));
        assert_eq!(chain.present(index), Err(WsiError::SurfaceLost));
        chain.shutdown();
        assert_eq!(chain.image_count(), 0);
        assert_eq!(chain.acquire(), Err(WsiError::SurfaceLost));
    }

    #[test]
    fn rejects_present_without_acquire_and_bad_config() {
        let mut chain = SwapchainState::new(config(16, 16), 2).unwrap();
        assert_eq!(chain.present(0), Err(WsiError::NotAcquired));
        assert_eq!(chain.mark_present_source(0), Err(WsiError::NotAcquired));
        assert_eq!(
            SwapchainState::new(config(16, 16), 1).err(),
            Some(WsiError::InvalidArgument)
        );
        assert_eq!(
            SwapchainConfig::new(0, 16, vk::Format::B8G8R8A8_UNORM, 2, vk::PresentModeKHR::FIFO)
                .err(),
            Some(WsiError::InvalidArgument)
        );
    }

    #[test]
    fn shm_copy_converts_rgba_to_bgra_and_pads_rows() {
        let g = ImageGeometry::new(vk::Format::R8G8B8A8_UNORM, 2, 2, 1, 1).unwrap();
        let mut image = vec![0u8; g.size as usize];
        let pixels = [
            [1u8, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ];
        for y in 0..2 {
            for x in 0..2 {
                let o = y * g.row_pitch as usize + x * 4;
                image[o..o + 4].copy_from_slice(&pixels[y * 2 + x]);
            }
        }
        let mut shm = vec![0u8; 3 * 8];
        copy_image_to_shm(
            &image,
            &g,
            &mut shm,
            12,
            ShmFormat::Argb8888,
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Extent3D { width: 2, height: 2, depth: 1 },
        )
        .unwrap();
        assert_eq!(&shm[0..4], &[3, 2, 1, 4]);
        assert_eq!(&shm[4..8], &[7, 6, 5, 8]);
        assert_eq!(&shm[12..16], &[11, 10, 9, 12]);
        assert_eq!(&shm[16..20], &[15, 14, 13, 16]);

        // XRGB forces an opaque alpha byte.
        copy_image_to_shm(
            &image,
            &g,
            &mut shm,
            12,
            ShmFormat::Xrgb8888,
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Extent3D { width: 1, height: 1, depth: 1 },
        )
        .unwrap();
        assert_eq!(&shm[0..4], &[3, 2, 1, 255]);
    }

    #[test]
    fn shm_copy_from_bgra_and_subregion() {
        let g = ImageGeometry::new(vk::Format::B8G8R8A8_UNORM, 4, 2, 1, 1).unwrap();
        let mut image = vec![0u8; g.size as usize];
        for y in 0..2 {
            for x in 0..4 {
                let o = y * g.row_pitch as usize + x * 4;
                image[o..o + 4].copy_from_slice(&[(x + y * 4) as u8, 2, 3, 4]);
            }
        }
        let mut shm = vec![0u8; 8 * 2];
        copy_image_to_shm(
            &image,
            &g,
            &mut shm,
            8,
            ShmFormat::Argb8888,
            vk::Offset3D { x: 2, y: 1, z: 0 },
            vk::Extent3D { width: 2, height: 1, depth: 1 },
        )
        .unwrap();
        assert_eq!(&shm[0..4], &[6, 2, 3, 4]);
        assert_eq!(&shm[4..8], &[7, 2, 3, 4]);
    }

    #[test]
    fn present_pending_blocks_reuse_until_compositor_releases() {
        let mut chain = SwapchainState::new(config(64, 64), 2).unwrap();
        let mut released = [true, true];

        let a = chain.acquire_with_release(|i| released[i as usize]).unwrap();
        let b = chain.acquire_with_release(|i| released[i as usize]).unwrap();
        assert_ne!(a, b);
        assert_eq!(
            chain.acquire_with_release(|i| released[i as usize]),
            Err(WsiError::ImageInUse)
        );

        released[a as usize] = false;
        chain.present_pending(a).unwrap();
        assert!(chain.image_state(a).unwrap().present_pending);
        // Compositor has not released `a` yet, and `b` is still acquired.
        assert_eq!(
            chain.acquire_with_release(|i| released[i as usize]),
            Err(WsiError::ImageInUse)
        );

        // Compositor releases `a`; now `a` can be re-acquired.
        released[a as usize] = true;
        assert_eq!(chain.acquire_with_release(|i| released[i as usize]), Ok(a));
        assert!(!chain.image_state(a).unwrap().present_pending);
    }

    #[test]
    fn retire_marks_old_swapchain_out_of_date() {
        let mut chain = SwapchainState::new(config(64, 64), 2).unwrap();
        let a = chain.acquire().unwrap();
        chain.retire();
        assert!(chain.is_out_of_date());
        assert_eq!(chain.acquire(), Err(WsiError::OutOfDate));
        assert_eq!(
            chain.acquire_with_release(|_| true),
            Err(WsiError::OutOfDate)
        );
        assert_eq!(chain.present_pending(a), Err(WsiError::OutOfDate));
    }

    #[test]
    fn sustained_triple_buffer_backpressure_cycle() {
        let mut chain = SwapchainState::new(config(1080, 1920), 3).unwrap();
        let mut released = [true; 3];
        let mut held_by_compositor: Option<u32> = None;

        for _ in 0..100 {
            let idx = chain.acquire_with_release(|i| released[i as usize]).unwrap();
            assert_ne!(Some(idx), held_by_compositor, "reused image still held by compositor");
            // Presenting `idx` causes compositor to release the previously held buffer.
            released[idx as usize] = false;
            chain.present_pending(idx).unwrap();
            if let Some(prev) = held_by_compositor.replace(idx) {
                released[prev as usize] = true;
            }
        }
        assert_eq!(chain.present_count(), 100);
        if let Some(last) = held_by_compositor {
            chain.release_image(last).unwrap();
            assert!(!chain.image_state(last).unwrap().present_pending);
        }
    }
}
