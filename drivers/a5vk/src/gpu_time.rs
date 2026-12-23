//! GPU times of render passes and other GPU work, for `trace`.
//!
//! The command stream writes the GPU's counter to memory before the first
//! command of a submit, at the start of each render pass in it, and after the
//! last command. The CPU reads the values after the fence. The counter starts
//! again when the GPU powers down, so only values of one submit can be
//! compared.

use crate::msm::{DrmMsmGemSubmitCmd, MSM_SUBMIT_CMD_BUF};
use crate::pm4::{Pm4Builder, Pm4Error};

const CP_EVENT_WRITE: u8 = 0x46;
/// `RB_DONE_TS` with the timestamp flag: when all earlier work is complete,
/// write the 64-bit counter.
const EVENT_TIMESTAMP: u32 = 0x16 | 1 << 30;

/// Each slot has its commands and the value that they write.
const SLOT_BYTES: u64 = 32;
const VALUE_OFFSET: u64 = 24;
const COMMAND_BYTES: u32 = 20;
pub const BUFFER_BYTES: u64 = 16384;
const MAX_SLOTS: usize = (BUFFER_BYTES / SLOT_BYTES) as usize;

/// A render pass. `serial` is different for each one that runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub serial: u64,
    pub width: u32,
    pub height: u32,
}

/// `pass` starts at command `first` of a submit. `None` is work that is not in
/// a render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub first: usize,
    pub pass: Option<Pass>,
}

/// Nanoseconds for a difference of the counter, which runs at 19.2 MHz
/// (measured on the Adreno 508).
fn nanos(ticks: u64) -> u64 {
    (u128::from(ticks) * 625 / 12) as u64
}

/// The commands of all slots, as the content of the buffer at `address`.
pub fn commands(address: u64) -> Result<Vec<u32>, Pm4Error> {
    let mut words = Vec::with_capacity((BUFFER_BYTES / 4) as usize);
    for slot in 0..MAX_SLOTS as u64 {
        let value = address + slot * SLOT_BYTES + VALUE_OFFSET;
        let mut b = Pm4Builder::new();
        b.emit_pkt7(CP_EVENT_WRITE, &[EVENT_TIMESTAMP, value as u32, (value >> 32) as u32, 0])?;
        words.extend(b.into_dwords());
        words.resize(((slot + 1) * SLOT_BYTES / 4) as usize, 0);
    }
    Ok(words)
}

/// `cmds` with the timestamp commands from buffer `submit_idx`, and the start
/// of each measured part. There is one slot more than there are parts.
pub fn insert(
    cmds: &[DrmMsmGemSubmitCmd],
    marks: &[Mark],
    submit_idx: u32,
) -> (Vec<DrmMsmGemSubmitCmd>, Vec<Mark>) {
    let mut parts: Vec<Mark> = Vec::new();
    if marks.first().is_none_or(|mark| mark.first != 0) {
        parts.push(Mark { first: 0, pass: None });
    }
    parts.extend(marks.iter().filter(|mark| mark.first < cmds.len()));
    // The work after the last slot counts for the last part.
    parts.truncate(MAX_SLOTS - 1);
    let stamp = |slot: usize| DrmMsmGemSubmitCmd {
        kind: MSM_SUBMIT_CMD_BUF,
        submit_idx,
        submit_offset: slot as u32 * SLOT_BYTES as u32,
        size: COMMAND_BYTES,
        ..Default::default()
    };
    let mut all = Vec::with_capacity(cmds.len() + parts.len() + 1);
    let mut next = 0;
    for (index, cmd) in cmds.iter().enumerate() {
        while parts.get(next).is_some_and(|part| part.first == index) {
            all.push(stamp(next));
            next += 1;
        }
        all.push(*cmd);
    }
    all.push(stamp(next));
    (all, parts)
}

/// The GPU time of each part, from the content of the buffer.
pub fn durations(buffer: &[u8], parts: usize) -> Vec<u64> {
    let value = |slot: usize| {
        let at = slot * SLOT_BYTES as usize + VALUE_OFFSET as usize;
        buffer.get(at..at + 8).map_or(0, |bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
    };
    (0..parts).map(|part| nanos(value(part + 1).saturating_sub(value(part)))).collect()
}

/// The part of the buffer that `parts` parts use.
pub fn used_bytes(parts: usize) -> u64 {
    (parts as u64 + 1) * SLOT_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(offset: u32) -> DrmMsmGemSubmitCmd {
        DrmMsmGemSubmitCmd { submit_idx: 1, submit_offset: offset, ..Default::default() }
    }

    fn pass(serial: u64) -> Option<Pass> {
        Some(Pass { serial, width: 720, height: 1280 })
    }

    /// The buffer index and the offset of each command.
    fn order(cmds: &[DrmMsmGemSubmitCmd]) -> Vec<(u32, u32)> {
        cmds.iter().map(|cmd| (cmd.submit_idx, cmd.submit_offset)).collect()
    }

    #[test]
    fn each_pass_starts_and_ends_with_a_timestamp() {
        let cmds = [cmd(0), cmd(4), cmd(8)];
        let marks = [Mark { first: 0, pass: pass(1) }, Mark { first: 2, pass: pass(2) }];
        let (all, parts) = insert(&cmds, &marks, 9);
        assert_eq!(order(&all), [(9, 0), (1, 0), (1, 4), (9, 32), (1, 8), (9, 64)]);
        assert_eq!(parts, marks);
        assert!(all.iter().filter(|cmd| cmd.submit_idx == 9).all(|cmd| cmd.size == COMMAND_BYTES));
    }

    #[test]
    fn work_before_the_first_pass_has_its_own_part() {
        let (all, parts) = insert(&[cmd(0), cmd(4)], &[Mark { first: 1, pass: pass(1) }], 9);
        assert_eq!(order(&all), [(9, 0), (1, 0), (9, 32), (1, 4), (9, 64)]);
        assert_eq!(parts, [Mark { first: 0, pass: None }, Mark { first: 1, pass: pass(1) }]);
        let (all, parts) = insert(&[cmd(0)], &[], 9);
        assert_eq!((order(&all), parts.len()), (vec![(9, 0), (1, 0), (9, 32)], 1));
    }

    #[test]
    fn many_passes_stay_in_the_buffer() {
        let cmds: Vec<_> = (0..2000).map(cmd).collect();
        let marks: Vec<_> = (0..2000).map(|first| Mark { first, pass: pass(first as u64) }).collect();
        let (all, parts) = insert(&cmds, &marks, 9);
        assert_eq!(parts.len(), MAX_SLOTS - 1);
        assert_eq!(all.len(), cmds.len() + MAX_SLOTS);
        assert_eq!(used_bytes(parts.len()), BUFFER_BYTES);
        assert!(all.iter().filter(|cmd| cmd.submit_idx == 9)
            .all(|cmd| u64::from(cmd.submit_offset) + SLOT_BYTES <= BUFFER_BYTES));
    }

    #[test]
    fn commands_write_the_values_that_are_read() {
        let address = 0x1_2345_6000;
        let words = commands(address).unwrap();
        assert_eq!(words.len() as u64 * 4, BUFFER_BYTES);
        // Do what the GPU does: write a value to the address in each command.
        let mut buffer = vec![0u8; BUFFER_BYTES as usize];
        for (slot, ticks) in [1000u64, 1000 + 19_200_000, 1000 + 19_200_000 + 192].into_iter().enumerate() {
            let command = &words[slot * 8..];
            assert_eq!(command[..2], [crate::pm4::pkt7_hdr(CP_EVENT_WRITE, 4).unwrap(), 0x4000_0016]);
            let at = (u64::from(command[2]) | u64::from(command[3]) << 32) - address;
            assert!(at >= slot as u64 * SLOT_BYTES + u64::from(COMMAND_BYTES) && at % 8 == 0);
            buffer[at as usize..at as usize + 8].copy_from_slice(&ticks.to_le_bytes());
        }
        assert_eq!(durations(&buffer, 2), [1_000_000_000, 10_000]);
        // The counter started again, or the buffer is too short: no time.
        assert_eq!(durations(&buffer, 3)[2], 0);
        assert_eq!(durations(&[], 1), [0]);
    }
}
