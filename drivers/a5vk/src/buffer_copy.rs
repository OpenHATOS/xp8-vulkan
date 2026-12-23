//! Buffer copies as commands in the GPU stream.
//!
//! The 2D engine (`CP_BLIT`) writes nothing on this GPU. The command processor
//! copies one word in about 0.3 µs, so a compute shader does the large copies.
//! The shader copies whole groups of words, and the command processor the rest.

use crate::compute::SsboBinding;
use crate::pm4::{Pm4Builder, Pm4Error};

const CP_WAIT_MEM_WRITES: u8 = 0x12;
const CP_WAIT_FOR_ME: u8 = 0x13;
const CP_MEM_TO_MEM: u8 = 0x73;

/// The largest copy for the command processor.
const COMMAND_PROCESSOR_BYTES: u64 = 1024;
/// One dispatch has at most 65,535 groups of 64 words.
const DISPATCH_BYTES: u64 = 8 << 20;
const GROUP_BYTES: u64 = 64 * 4;
const SSBO_ALIGNMENT: u64 = 64;

/// One part of a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    CommandProcessor { src: u64, dst: u64, words: u32 },
    Dispatch(Dispatch),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub src: SsboBinding,
    pub dst: SsboBinding,
    /// The uniform block of `buffer_copy.comp`.
    pub params: [u32; 2],
    pub groups: u32,
}

/// The GPU copies only words.
pub fn is_word_copy(src_offset: u64, dst_offset: u64, size: u64) -> bool {
    (src_offset | dst_offset | size) & 3 == 0
}

/// Divide the copy of `size` bytes between two GPU addresses. All values are
/// multiples of 4.
pub fn steps(src: u64, dst: u64, size: u64) -> impl Iterator<Item = Step> {
    let shader_bytes = if size <= COMMAND_PROCESSOR_BYTES { 0 } else { size - size % GROUP_BYTES };
    let dispatches = (0..shader_bytes).step_by(DISPATCH_BYTES as usize)
        .map(move |done| dispatch(src + done, dst + done, (shader_bytes - done).min(DISPATCH_BYTES)));
    let rest = (size > shader_bytes).then(|| Step::CommandProcessor {
        src: src + shader_bytes, dst: dst + shader_bytes, words: ((size - shader_bytes) / 4) as u32,
    });
    dispatches.chain(rest)
}

fn dispatch(src: u64, dst: u64, bytes: u64) -> Step {
    let binding = |address: u64| {
        let offset = address % SSBO_ALIGNMENT;
        (SsboBinding { addr: address - offset, size: (offset + bytes) as u32 }, (offset / 4) as u32)
    };
    let ((src, src_word), (dst, dst_word)) = (binding(src), binding(dst));
    Step::Dispatch(Dispatch { src, dst, params: [src_word, dst_word], groups: (bytes / GROUP_BYTES) as u32 })
}

impl Step {
    pub fn bytes(&self) -> u64 {
        match self {
            Self::CommandProcessor { words, .. } => u64::from(*words) * 4,
            Self::Dispatch(copy) => u64::from(copy.groups) * GROUP_BYTES,
        }
    }
}

/// Copy words with the command processor. All earlier work must have its
/// results in memory.
pub fn emit_command_processor_copy(b: &mut Pm4Builder, src: u64, dst: u64, words: u32) -> Result<(), Pm4Error> {
    b.emit_wait_for_idle()?;
    for offset in (0..u64::from(words)).map(|word| word * 4) {
        let (src, dst) = (src + offset, dst + offset);
        b.emit_pkt7(CP_MEM_TO_MEM, &[0, dst as u32, (dst >> 32) as u32, src as u32, (src >> 32) as u32])?;
    }
    b.emit_pkt7(CP_WAIT_MEM_WRITES, &[])?;
    b.emit_wait_for_idle()?;
    // The next draw can load constants from this memory.
    b.emit_pkt7(CP_WAIT_FOR_ME, &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pm4::pkt7_hdr;

    #[test]
    fn a_copy_has_steps_that_cover_it() {
        assert_eq!(steps(0x1000, 0x2000, 0).count(), 0);
        assert_eq!(steps(0x1004, 0x2008, 1024).collect::<Vec<_>>(), [
            Step::CommandProcessor { src: 0x1004, dst: 0x2008, words: 256 },
        ]);
        // Whole groups, then the rest.
        assert_eq!(steps(0x1044, 0x2008, 1288).collect::<Vec<_>>(), [
            Step::Dispatch(Dispatch {
                src: SsboBinding { addr: 0x1040, size: 1284 },
                dst: SsboBinding { addr: 0x2000, size: 1288 },
                params: [1, 2],
                groups: 5,
            }),
            Step::CommandProcessor { src: 0x1044 + 1280, dst: 0x2008 + 1280, words: 2 },
        ]);
        let parts: Vec<_> = steps(0, 1 << 32, 2 * DISPATCH_BYTES + 256).collect();
        assert_eq!(parts.len(), 3);
        assert!(matches!(parts[1], Step::Dispatch(Dispatch { src, dst, groups: 32768, .. })
            if src.addr == DISPATCH_BYTES && dst.addr == (1 << 32) + DISPATCH_BYTES));
        for size in [4, 1024, 1028, 4096, 65472, DISPATCH_BYTES + 4] {
            let (mut next, mut total) = (0x1010, 0);
            for step in steps(0x1010, 0x9010, size) {
                let (src, dst) = match step {
                    Step::CommandProcessor { src, dst, .. } => (src, dst),
                    Step::Dispatch(copy) => (
                        copy.src.addr + u64::from(copy.params[0]) * 4, copy.dst.addr + u64::from(copy.params[1]) * 4,
                    ),
                };
                assert_eq!((src, dst), (next, next + 0x8000));
                next += step.bytes();
                total += step.bytes();
            }
            assert_eq!(total, size);
        }
    }

    #[test]
    fn the_gpu_copies_only_words() {
        assert!(is_word_copy(4, 8, 12));
        assert!(!is_word_copy(1, 8, 12) && !is_word_copy(4, 2, 12) && !is_word_copy(4, 8, 13));
    }

    #[test]
    fn the_command_processor_waits_before_and_after_its_copies() {
        let mut b = Pm4Builder::new();
        emit_command_processor_copy(&mut b, 0x1_0000_0010, 0x2_0000_0020, 2).unwrap();
        let (wait, copy) = (pkt7_hdr(0x26, 0).unwrap(), pkt7_hdr(CP_MEM_TO_MEM, 5).unwrap());
        assert_eq!(b.into_dwords(), [
            wait,
            copy, 0, 0x20, 2, 0x10, 1,
            copy, 0, 0x24, 2, 0x14, 1,
            pkt7_hdr(CP_WAIT_MEM_WRITES, 0).unwrap(), wait, pkt7_hdr(CP_WAIT_FOR_ME, 0).unwrap(),
        ]);
    }
}
