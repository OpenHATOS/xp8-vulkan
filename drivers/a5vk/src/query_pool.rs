//! Query pool bookkeeping and single-counter result layout.
//!
//! This module deliberately does not synthesize GPU occlusion or timestamp
//! counters. Until a real counter collection path is implemented, the ICD
//! must not advertise those capabilities or create a pool that pretends to
//! produce results. The state/layout helpers can be used once supported.
//! See https://docs.vulkan.org/refpages/latest/refpages/source/vkGetQueryPoolResults.html.

use ash::vk;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Uninitialized,
    Unavailable,
    Active,
    Available(u64),
}

pub struct QueryPool {
    kind: vk::QueryType,
    slots: Vec<Slot>,
}

/// Layout of a contiguous or strided list of scalar query results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryResultLayout {
    word_bytes: usize,
    availability: bool,
    stride: usize,
    required_bytes: usize,
}

impl QueryResultLayout {
    pub fn new(count: usize, stride: u64, flags: vk::QueryResultFlags) -> Option<Self> {
        let allowed = vk::QueryResultFlags::TYPE_64
            | vk::QueryResultFlags::WAIT
            | vk::QueryResultFlags::WITH_AVAILABILITY
            | vk::QueryResultFlags::PARTIAL;
        if !allowed.contains(flags) {
            return None;
        }
        let word_bytes = if flags.contains(vk::QueryResultFlags::TYPE_64) {
            8
        } else {
            4
        };
        let availability = flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
        let record_bytes = word_bytes * (1 + usize::from(availability));
        let stride = if count <= 1 {
            0
        } else {
            usize::try_from(stride).ok()?
        };
        if count > 1 && (stride < record_bytes || stride % word_bytes != 0) {
            return None;
        }
        let required_bytes = if count == 0 {
            0
        } else {
            (count - 1).checked_mul(stride)?.checked_add(record_bytes)?
        };
        Some(Self {
            word_bytes,
            availability,
            stride,
            required_bytes,
        })
    }

    pub fn required_bytes(self) -> usize {
        self.required_bytes
    }

    fn write_word(self, data: &mut [u8], offset: usize, value: u64) {
        if self.word_bytes == 8 {
            data[offset..offset + 8].copy_from_slice(&value.to_ne_bytes());
        } else {
            data[offset..offset + 4].copy_from_slice(&(value as u32).to_ne_bytes());
        }
    }
}

impl QueryPool {
    /// Call only after verifying that the actual GPU query type is supported.
    pub fn new(kind: vk::QueryType, count: u32) -> Result<Self, vk::Result> {
        if kind != vk::QueryType::OCCLUSION && kind != vk::QueryType::TIMESTAMP {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        if count == 0 {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let count = count as usize;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count)
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
        slots.resize(count, Slot::Uninitialized);
        Ok(Self { kind, slots })
    }

    fn range(&self, first: u32, count: u32) -> Result<std::ops::Range<usize>, vk::Result> {
        let first = first as usize;
        let end = first
            .checked_add(count as usize)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        if first >= self.slots.len() || end > self.slots.len() {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(first..end)
    }

    pub fn reset(&mut self, first: u32, count: u32) -> Result<(), vk::Result> {
        let range = self.range(first, count)?;
        if self.slots[range.clone()].contains(&Slot::Active) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        self.slots[range].fill(Slot::Unavailable);
        Ok(())
    }

    pub fn begin(&mut self, index: u32) -> Result<(), vk::Result> {
        let slot = self
            .slots
            .get_mut(index as usize)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        if self.kind != vk::QueryType::OCCLUSION || *slot != Slot::Unavailable {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        *slot = Slot::Active;
        Ok(())
    }

    /// Publish the actual GPU counter readback once the query finishes.
    pub fn complete(&mut self, index: u32, value: u64) -> Result<(), vk::Result> {
        let slot = self
            .slots
            .get_mut(index as usize)
            .ok_or(vk::Result::ERROR_UNKNOWN)?;
        let expected = if self.kind == vk::QueryType::OCCLUSION {
            Slot::Active
        } else {
            Slot::Unavailable
        };
        if *slot != expected {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        *slot = Slot::Available(value);
        Ok(())
    }

    /// Encode completed scalar queries and optional availability words.
    /// With WAIT, the caller must arrange for pending GPU work to finish
    /// before retrying if this returns NOT_READY. This pure layout helper
    /// never blocks or creates fake completed results.
    pub fn write_results(
        &self,
        first: u32,
        count: u32,
        stride: u64,
        flags: vk::QueryResultFlags,
        output: &mut [u8],
    ) -> vk::Result {
        let range = match self.range(first, count) {
            Ok(range) => range,
            Err(result) => return result,
        };
        let Some(layout) = QueryResultLayout::new(count as usize, stride, flags) else {
            return vk::Result::ERROR_UNKNOWN;
        };
        let partial = flags.contains(vk::QueryResultFlags::PARTIAL);
        let slots = &self.slots[range];
        if output.len() < layout.required_bytes()
            || (self.kind == vk::QueryType::TIMESTAMP && partial)
        {
            return vk::Result::ERROR_UNKNOWN;
        }
        let all_ready = slots.iter().all(|slot| matches!(slot, Slot::Available(_)));
        if flags.contains(vk::QueryResultFlags::WAIT) && !all_ready {
            return vk::Result::NOT_READY;
        }
        if slots.contains(&Slot::Uninitialized) {
            return vk::Result::ERROR_UNKNOWN;
        }
        for (index, slot) in slots.iter().enumerate() {
            let offset = index * layout.stride;
            let available = match slot {
                Slot::Available(value) => {
                    layout.write_word(output, offset, *value);
                    true
                }
                _ => {
                    if partial {
                        // Zero is a valid intermediate count for occlusion.
                        layout.write_word(output, offset, 0);
                    }
                    false
                }
            };
            if layout.availability {
                layout.write_word(output, offset + layout.word_bytes, u64::from(available));
            }
        }
        if all_ready || partial {
            vk::Result::SUCCESS
        } else {
            vk::Result::NOT_READY
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_strided_64_bit_result_and_availability() {
        let mut pool = QueryPool::new(vk::QueryType::TIMESTAMP, 2).unwrap();
        pool.reset(0, 2).unwrap();
        pool.complete(0, 0x1234_5678_9abc_def0).unwrap();
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        let mut data = [0xcc; 40];
        assert_eq!(
            pool.write_results(0, 2, 24, flags, &mut data),
            vk::Result::NOT_READY
        );
        assert_eq!(
            u64::from_ne_bytes(data[..8].try_into().unwrap()),
            0x1234_5678_9abc_def0
        );
        assert_eq!(u64::from_ne_bytes(data[8..16].try_into().unwrap()), 1);
        assert_eq!(&data[16..32], &[0xcc; 16]);
        assert_eq!(u64::from_ne_bytes(data[32..40].try_into().unwrap()), 0);
        pool.complete(1, 127).unwrap();
        assert_eq!(
            pool.write_results(0, 2, 24, flags | vk::QueryResultFlags::WAIT, &mut data),
            vk::Result::SUCCESS
        );
        assert_eq!(u64::from_ne_bytes(data[24..32].try_into().unwrap()), 127);
    }

    #[test]
    fn validates_layout_before_writing_and_uses_32_bit_words() {
        let mut pool = QueryPool::new(vk::QueryType::OCCLUSION, 2).unwrap();
        pool.reset(0, 2).unwrap();
        pool.begin(0).unwrap();
        pool.complete(0, 0x1_0000_0042).unwrap();
        let flags = vk::QueryResultFlags::WITH_AVAILABILITY;
        let mut data = [0xcc; 16];
        assert_eq!(
            pool.write_results(0, 2, 4, flags, &mut data),
            vk::Result::ERROR_UNKNOWN
        );
        assert_eq!(data, [0xcc; 16]);
        assert_eq!(
            pool.write_results(0, 2, 16, flags, &mut data),
            vk::Result::ERROR_UNKNOWN
        );
        assert_eq!(
            pool.write_results(0, 2, 8, flags | vk::QueryResultFlags::PARTIAL, &mut data),
            vk::Result::SUCCESS
        );
        assert_eq!(u32::from_ne_bytes(data[..4].try_into().unwrap()), 0x42);
        assert_eq!(u32::from_ne_bytes(data[4..8].try_into().unwrap()), 1);
        assert_eq!(&data[8..16], &[0; 8]);
    }

    #[test]
    fn rejects_uninitialized_active_reset_and_bad_ranges() {
        let mut pool = QueryPool::new(vk::QueryType::OCCLUSION, 1).unwrap();
        let mut data = [0; 8];
        assert_eq!(
            pool.write_results(0, 1, 0, vk::QueryResultFlags::empty(), &mut data),
            vk::Result::ERROR_UNKNOWN
        );
        pool.reset(0, 1).unwrap();
        assert!(pool.reset(0, 2).is_err());
        assert!(pool.complete(0, 42).is_err());
        pool.begin(0).unwrap();
        assert!(pool.reset(0, 1).is_err());
        assert!(pool.begin(0).is_err());
        pool.complete(0, 42).unwrap();
        assert_eq!(
            pool.write_results(0, 1, 0, vk::QueryResultFlags::empty(), &mut data),
            vk::Result::SUCCESS
        );
        assert!(QueryResultLayout::new(3, u64::MAX - 7, vk::QueryResultFlags::TYPE_64).is_none());
    }
}
