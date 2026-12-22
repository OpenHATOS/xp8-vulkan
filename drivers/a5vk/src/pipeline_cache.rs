//! Vulkan pipeline-cache object bookkeeping with a valid empty cache header.
//!
//! The current compiler does not persist compiled pipelines. Ignoring initial
//! cache data and returning an empty version-one cache keeps cache API
//! semantics valid without pretending to reuse compiled shaders.
//! See https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPipelineCacheData.html.

use ash::vk;
use std::collections::HashSet;

pub const CACHE_UUID: [u8; vk::UUID_SIZE] = *b"a5vk-empty-v0001";
pub const HEADER_SIZE: usize = 4 * std::mem::size_of::<u32>() + vk::UUID_SIZE;

pub struct PipelineCaches {
    header: [u8; HEADER_SIZE],
    handles: HashSet<u64>,
}

impl PipelineCaches {
    pub fn new(vendor_id: u32, device_id: u32) -> Self {
        let mut header = [0; HEADER_SIZE];
        for (index, value) in [HEADER_SIZE as u32, 1, vendor_id, device_id]
            .iter()
            .enumerate()
        {
            header[index * 4..(index + 1) * 4].copy_from_slice(&value.to_le_bytes());
        }
        header[16..].copy_from_slice(&CACHE_UUID);
        Self {
            header,
            handles: HashSet::new(),
        }
    }

    /// The initial cache data is intentionally ignored since no pipeline
    /// binaries are reused. This includes data from an incompatible driver.
    pub fn create(&mut self, id: u64) -> Result<(), vk::Result> {
        if id == 0 || !self.handles.insert(id) {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(())
    }

    pub fn destroy(&mut self, id: u64) {
        self.handles.remove(&id);
    }

    pub fn contains(&self, id: u64) -> bool {
        self.handles.contains(&id)
    }

    /// None requests the required size. A too-small output writes nothing
    /// and returns VK_INCOMPLETE with a returned size of zero.
    pub fn get_data(&self, id: u64, output: Option<&mut [u8]>) -> (vk::Result, usize) {
        if !self.contains(id) {
            return (vk::Result::ERROR_UNKNOWN, 0);
        }
        match output {
            None => (vk::Result::SUCCESS, HEADER_SIZE),
            Some(output) if output.len() >= HEADER_SIZE => {
                output[..HEADER_SIZE].copy_from_slice(&self.header);
                (vk::Result::SUCCESS, HEADER_SIZE)
            }
            Some(_) => (vk::Result::INCOMPLETE, 0),
        }
    }

    /// Merging empty caches is a no-op after validating their handles.
    pub fn merge(&self, destination: u64, sources: &[u64]) -> Result<(), vk::Result> {
        if !self.contains(destination)
            || sources
                .iter()
                .any(|source| *source == destination || !self.contains(*source))
        {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_version_one_header_matching_device() {
        let mut caches = PipelineCaches::new(0x5143, 508);
        caches.create(1).unwrap();
        assert_eq!(caches.get_data(1, None), (vk::Result::SUCCESS, 32));
        let mut data = [0xff; HEADER_SIZE + 4];
        assert_eq!(
            caches.get_data(1, Some(&mut data)),
            (vk::Result::SUCCESS, HEADER_SIZE)
        );
        for (index, expected) in [32u32, 1, 0x5143, 508].iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(data[index * 4..(index + 1) * 4].try_into().unwrap()),
                *expected
            );
        }
        assert_eq!(&data[16..32], &CACHE_UUID);
        assert_eq!(&data[32..], &[0xff; 4]);
        let mut repeat = [0; HEADER_SIZE];
        assert_eq!(
            caches.get_data(1, Some(&mut repeat)),
            (vk::Result::SUCCESS, HEADER_SIZE)
        );
        assert_eq!(&data[..HEADER_SIZE], &repeat);
    }

    #[test]
    fn short_buffer_writes_nothing_and_reports_incomplete() {
        let mut caches = PipelineCaches::new(0x5143, 508);
        caches.create(1).unwrap();
        let mut output = [0xaa; HEADER_SIZE - 1];
        assert_eq!(
            caches.get_data(1, Some(&mut output)),
            (vk::Result::INCOMPLETE, 0)
        );
        assert_eq!(output, [0xaa; HEADER_SIZE - 1]);
        assert_eq!(
            caches.get_data(1, Some(&mut [])),
            (vk::Result::INCOMPLETE, 0)
        );
    }

    #[test]
    fn validates_creation_merge_and_destruction() {
        let mut caches = PipelineCaches::new(0x5143, 508);
        caches.create(1).unwrap();
        caches.create(2).unwrap();
        assert!(caches.create(1).is_err());
        assert!(caches.create(0).is_err());
        assert!(caches.merge(1, &[2]).is_ok());
        assert!(caches.merge(1, &[1]).is_err());
        assert!(caches.merge(1, &[99]).is_err());
        caches.destroy(2);
        assert_eq!(caches.get_data(2, None), (vk::Result::ERROR_UNKNOWN, 0));
        assert!(!caches.contains(2));
    }
}
