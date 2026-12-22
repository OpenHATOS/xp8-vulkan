//! GPU virtual-address range allocation for MSM GEM objects.
//!
//! A5xx has a single 32-bit-style GPU address window exposed by `drm/msm`.
//! The allocator is deliberately conservative: allocations are aligned and
//! never overlap, and freeing coalesces neighbours.

use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IovaRange {
    pub start: u64,
    pub size: u64,
}

impl IovaRange {
    pub fn end(self) -> u64 {
        self.start.saturating_add(self.size)
    }
}

pub struct IovaAllocator {
    base: u64,
    limit: u64,
    free: BTreeMap<u64, u64>,
    allocated: BTreeMap<u64, u64>,
}

impl IovaAllocator {
    pub fn new(base: u64, size: u64) -> io::Result<Self> {
        if size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty IOVA range",
            ));
        }
        let end = base
            .checked_add(size)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "IOVA range overflow"))?;
        let mut free = BTreeMap::new();
        free.insert(base, end);
        Ok(Self {
            base,
            limit: end,
            free,
            allocated: BTreeMap::new(),
        })
    }

    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Allocate `size` bytes aligned to `align` (must be a power of two).
    pub fn allocate(&mut self, size: u64, align: u64) -> Option<IovaRange> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let mut chosen: Option<(u64, u64, u64)> = None;
        for (&start, &end) in self.free.iter() {
            let mask = align - 1;
            let aligned = match start.checked_add(mask) {
                Some(v) => v & !mask,
                None => continue,
            };
            let alloc_end = match aligned.checked_add(size) {
                Some(v) => v,
                None => continue,
            };
            if alloc_end <= end {
                chosen = Some((start, end, aligned));
                break;
            }
        }
        let (start, end, aligned) = chosen?;
        self.free.remove(&start);
        if aligned > start {
            self.free.insert(start, aligned);
        }
        if aligned + size < end {
            self.free.insert(aligned + size, end);
        }
        self.allocated.insert(aligned, size);
        Some(IovaRange {
            start: aligned,
            size,
        })
    }

    pub fn free(&mut self, range: IovaRange) -> bool {
        // Only a complete outstanding allocation can be freed. Merely
        // checking overlap with free intervals would accept an interior range
        // or one spanning adjacent live allocations.
        if self.allocated.get(&range.start) != Some(&range.size) {
            return false;
        }
        self.allocated.remove(&range.start);
        let mut start = range.start;
        let mut end = range.end();
        if let Some((&prev_start, &prev_end)) = self.free.range(..=start).next_back() {
            if prev_end == start {
                self.free.remove(&prev_start);
                start = prev_start;
            }
        }
        if let Some(&next_end) = self.free.get(&end) {
            self.free.remove(&end);
            end = next_end;
        }
        self.free.insert(start, end);
        true
    }

    pub fn available(&self) -> u64 {
        self.free.iter().map(|(start, end)| end - start).sum()
    }
}

/// Own a userspace-assigned GPU virtual-address range for the lifetime of
/// its GEM handle. Kernel-assigned addresses do not need a lease.
pub struct IovaLease {
    allocator: Arc<Mutex<IovaAllocator>>,
    range: IovaRange,
    release: bool,
}

impl IovaLease {
    pub fn reserve(allocator: &Arc<Mutex<IovaAllocator>>, size: u64, align: u64) -> Option<Self> {
        let range = allocator.lock().ok()?.allocate(size, align)?;
        Some(Self { allocator: allocator.clone(), range, release: true })
    }

    pub fn address(&self) -> u64 {
        self.range.start
    }

    /// Retain the reservation if GEM_CLOSE failed and the mapping's lifetime
    /// is unknown. The whole allocator is discarded with the device.
    pub fn retain(mut self) {
        self.release = false;
    }
}

impl Drop for IovaLease {
    fn drop(&mut self) {
        if self.release {
            if let Ok(mut allocator) = self.allocator.lock() {
                let released = allocator.free(self.range);
                debug_assert!(released);
            }
        }
    }
}

/// Range visible to the Vulkan application. This is distinct from the
/// driver's page-rounded backing GEM allocation or its internal CPU mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedRange {
    offset: u64,
    end: u64,
}

impl MappedRange {
    pub fn offset(self) -> u64 {
        self.offset
    }

    pub fn size(self) -> u64 {
        self.end - self.offset
    }

    /// Validate a map against the originally requested VkDeviceMemory size.
    /// Store the returned range only after the backing BO mapping succeeds.
    pub fn for_map(
        allocation_size: u64,
        host_visible: bool,
        current_mapping: Option<Self>,
        offset: u64,
        size: u64,
    ) -> Option<Self> {
        if !host_visible || current_mapping.is_some() {
            return None;
        }
        Self::bounded(offset, size, allocation_size)
    }

    /// Resolve and validate a flush/invalidate range using the Vulkan mapping
    /// bounds and the advertised non-coherent atom size. WHOLE_SIZE ends at
    /// the end of the current mapping, which may be smaller than the allocation.
    /// See https://docs.vulkan.org/refpages/latest/refpages/source/VkMappedMemoryRange.html.
    pub fn for_cache_operation(
        allocation_size: u64,
        current_mapping: Option<Self>,
        offset: u64,
        size: u64,
        atom_size: u64,
    ) -> Option<Self> {
        let mapping = current_mapping?;
        if atom_size == 0
            || offset % atom_size != 0
            || offset < mapping.offset
            || mapping.end > allocation_size
        {
            return None;
        }
        // An explicit zero-length cache operation is an aligned empty range;
        // unlike vkMapMemory, VkMappedMemoryRange does not forbid size == 0.
        if size == 0 {
            return (offset <= mapping.end).then_some(Self {
                offset,
                end: offset,
            });
        }
        let range = Self::bounded(offset, size, mapping.end)?;
        if range.end % atom_size != 0 && range.end != allocation_size {
            return None;
        }
        Some(range)
    }

    fn bounded(offset: u64, size: u64, limit: u64) -> Option<Self> {
        let end = if size == ash::vk::WHOLE_SIZE {
            limit
        } else {
            offset.checked_add(size)?
        };
        if end <= offset || end > limit {
            return None;
        }
        Some(Self { offset, end })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_releases_exact_range_on_drop_or_retains_after_close_failure() {
        let allocator = Arc::new(Mutex::new(IovaAllocator::new(0x1000, 0x3000).unwrap()));
        let lease = IovaLease::reserve(&allocator, 0x1000, 0x1000).unwrap();
        assert_eq!(lease.address(), 0x1000);
        let second = IovaLease::reserve(&allocator, 0x1000, 0x1000).unwrap();
        assert_eq!(second.address(), 0x2000);
        drop(lease);
        assert_eq!(IovaLease::reserve(&allocator, 0x1000, 0x1000).unwrap().address(), 0x1000);
        second.retain();
        assert_eq!(allocator.lock().unwrap().available(), 0x2000);
    }

    #[test]
    fn aligns_and_reuses_holes() {
        let mut alloc = IovaAllocator::new(0x1000, 0x10000).unwrap();
        let a = alloc.allocate(0x1000, 0x1000).unwrap();
        let b = alloc.allocate(0x2000, 0x2000).unwrap();
        let c = alloc.allocate(0x1000, 0x1000).unwrap();
        assert_eq!(
            a,
            IovaRange {
                start: 0x1000,
                size: 0x1000
            }
        );
        assert_eq!(b.start % 0x2000, 0);
        assert!(b.end() <= c.start || c.end() <= b.start);
        assert!(alloc.free(a));
        assert!(!alloc.free(a), "double free must be rejected");
        assert!(alloc.free(b));
        let d = alloc.allocate(0x1000, 0x1000).unwrap();
        assert_eq!(d.start, 0x1000);
        assert!(alloc.free(c));
        assert!(alloc.free(d));
        assert_eq!(alloc.available(), 0x10000);
    }

    #[test]
    fn rejects_invalid_and_exhausted_requests() {
        let mut alloc = IovaAllocator::new(0x1000, 0x2000).unwrap();
        assert!(alloc.allocate(0, 1).is_none());
        assert!(alloc.allocate(0x1000, 3).is_none());
        let a = alloc.allocate(0x1000, 0x1000).unwrap();
        assert!(alloc.allocate(0x1800, 0x1000).is_none());
        assert!(!alloc.free(IovaRange {
            start: a.start,
            size: 0
        }));
        assert!(!alloc.free(IovaRange {
            start: 0,
            size: 0x1000
        }));
    }

    #[test]
    fn allocator_can_bump_without_fragmentation() {
        let mut alloc = IovaAllocator::new(0, 4096 * 4).unwrap();
        let ranges: Vec<_> = (0..4)
            .map(|_i| alloc.allocate(4096, 4096).unwrap())
            .collect();
        for (i, r) in ranges.iter().enumerate() {
            assert_eq!(r.start, (i as u64) * 4096);
        }
        assert!(alloc.available() == 0);
    }

    #[test]
    fn rejects_partial_and_cross_allocation_frees() {
        let mut alloc = IovaAllocator::new(0, 4096 * 4).unwrap();
        let a = alloc.allocate(4096, 4096).unwrap();
        let b = alloc.allocate(4096, 4096).unwrap();
        assert!(!alloc.free(IovaRange {
            start: a.start,
            size: 1024
        }));
        assert!(!alloc.free(IovaRange {
            start: a.start + 1024,
            size: 1024
        }));
        assert!(!alloc.free(IovaRange {
            start: a.start,
            size: 8192
        }));
        assert!(!alloc.free(IovaRange {
            start: b.start,
            size: 8192
        }));
        assert_eq!(alloc.available(), 8192);
        assert!(alloc.free(a));
        assert!(alloc.free(b));
        assert_eq!(alloc.available(), 16384);
    }

    #[test]
    fn checks_original_allocation_and_single_host_mapping() {
        let mapping = MappedRange::for_map(1000, true, None, 128, ash::vk::WHOLE_SIZE).unwrap();
        assert_eq!((mapping.offset(), mapping.size()), (128, 872));
        assert!(MappedRange::for_map(1000, false, None, 0, 64).is_none());
        assert!(MappedRange::for_map(1000, true, Some(mapping), 128, 64).is_none());
        assert!(MappedRange::for_map(1000, true, None, 1000, ash::vk::WHOLE_SIZE).is_none());
        assert!(MappedRange::for_map(1000, true, None, 900, 128).is_none());
        assert!(MappedRange::for_map(u64::MAX - 1, true, None, u64::MAX - 8, 16).is_none());
        assert!(MappedRange::for_map(1000, true, None, 128, 0).is_none());
    }

    #[test]
    fn checks_cache_ranges_and_whole_size_uses_current_mapping() {
        let mapping = MappedRange::for_map(1000, true, None, 128, 384).unwrap();
        let whole =
            MappedRange::for_cache_operation(1000, Some(mapping), 256, ash::vk::WHOLE_SIZE, 64)
                .unwrap();
        assert_eq!((whole.offset(), whole.size()), (256, 256));
        assert_eq!(
            MappedRange::for_cache_operation(1000, Some(mapping), 128, 0, 64)
                .unwrap()
                .size(),
            0
        );
        assert!(MappedRange::for_cache_operation(1000, None, 128, 64, 64).is_none());
        assert!(MappedRange::for_cache_operation(1000, Some(mapping), 64, 64, 64).is_none());
        assert!(MappedRange::for_cache_operation(1000, Some(mapping), 129, 64, 64).is_none());
        assert!(MappedRange::for_cache_operation(1000, Some(mapping), 128, 65, 64).is_none());
        assert!(MappedRange::for_cache_operation(1000, Some(mapping), 448, 128, 64).is_none());
        assert!(MappedRange::for_cache_operation(
            1000,
            Some(mapping),
            512,
            ash::vk::WHOLE_SIZE,
            64
        )
        .is_none());
        let tail = MappedRange::for_map(1000, true, None, 896, ash::vk::WHOLE_SIZE).unwrap();
        assert_eq!(
            MappedRange::for_cache_operation(1000, Some(tail), 896, 104, 64),
            Some(tail)
        );
        let unaligned = MappedRange::for_map(1000, true, None, 128, 65).unwrap();
        assert!(MappedRange::for_cache_operation(
            1000,
            Some(unaligned),
            128,
            ash::vk::WHOLE_SIZE,
            64
        )
        .is_none());
    }
}
