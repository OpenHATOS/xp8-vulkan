//! A5xx PM4 command-stream packet builder.
//!
//! Packet headers follow Mesa's `freedreno_pm4.h`: type-4 packets address
//! registers directly and type-7 packets carry CP opcodes.

use std::fmt;

pub const CP_TYPE4_PKT: u32 = 0x4000_0000;
pub const CP_TYPE7_PKT: u32 = 0x7000_0000;

pub const CP_NOP: u8 = 0x10;
pub const CP_WAIT_FOR_IDLE: u8 = 0x26;
pub const CP_LOAD_STATE4: u8 = 0x30;
pub const CP_EXEC_CS: u8 = 0x33;
pub const CP_MEM_WRITE: u8 = 0x3d;
pub const CP_SET_PROTECTED_MODE: u8 = 0x5f;

pub const CP_LOAD_STATE4_ST4_CONSTANTS: u32 = 0;
pub const CP_LOAD_STATE4_SS4_DIRECT: u32 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pm4Error(pub String);

impl fmt::Display for Pm4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Pm4Error {}

/// A508 has one shader processor and 1024 fibers per SP (Mesa's
/// freedreno_devices.py). Private memory is 512-byte aligned per fiber and
/// 4 KiB aligned per SP; the register fields encode these same byte sizes.
pub fn private_memory_bytes(per_fiber: u32) -> Result<u64, Pm4Error> {
    if per_fiber % 512 != 0 || per_fiber >> 9 > 0xff {
        return Err(Pm4Error("invalid A508 private memory size".into()));
    }
    let per_sp = u64::from(per_fiber) * 1024;
    if per_sp >> 11 > 0xffff || per_sp >> 12 > 0x3ffff {
        return Err(Pm4Error("A508 private memory exceeds register fields".into()));
    }
    Ok(per_sp)
}

pub fn emit_shader_object(
    builder: &mut Pm4Builder,
    register: u32,
    code_addr: u64,
    per_fiber: u32,
    private_addr: u64,
) -> Result<(), Pm4Error> {
    let per_sp = private_memory_bytes(per_fiber)?;
    if (per_sp != 0 && (private_addr == 0 || private_addr % 32 != 0))
        || (per_sp == 0 && private_addr != 0) {
        return Err(Pm4Error("missing or invalid A508 private memory address".into()));
    }
    builder.emit_pkt4(register, &[
        code_addr as u32, (code_addr >> 32) as u32,
        (per_fiber >> 9) | ((per_sp as u32 >> 11) << 8),
        private_addr as u32, (private_addr >> 32) as u32,
        (per_sp >> 12) as u32,
    ])
}

fn odd_parity_bit(value: u32) -> u32 {
    let mut v = value;
    v ^= v >> 16;
    v ^= v >> 8;
    v ^= v >> 4;
    v &= 0xf;
    (!(0x6996u32 >> v)) & 1
}

pub fn pkt4_hdr(reg: u32, count: usize) -> Result<u32, Pm4Error> {
    if count == 0 || count >= 0x7f {
        return Err(Pm4Error(format!("invalid type-4 data count {count}")));
    }
    if reg == 0 || reg > 0x3ffff {
        return Err(Pm4Error(format!("invalid type-4 register {reg:#x}")));
    }
    Ok(CP_TYPE4_PKT
        | count as u32
        | (odd_parity_bit(count as u32) << 7)
        | ((reg & 0x3ffff) << 8)
        | (odd_parity_bit(reg) << 27))
}

pub fn pkt7_hdr(opcode: u8, count: usize) -> Result<u32, Pm4Error> {
    if count > 0x3fff {
        return Err(Pm4Error(format!("invalid type-7 data count {count}")));
    }
    let opcode = opcode & 0x7f;
    Ok(CP_TYPE7_PKT
        | count as u32
        | (odd_parity_bit(count as u32) << 15)
        | ((opcode as u32) << 16)
        | (odd_parity_bit(opcode as u32) << 23))
}

/// 4 KiB.
const START_DWORDS: usize = 1024;

#[derive(Default, Debug, Clone)]
pub struct Pm4Builder {
    dwords: Vec<u32>,
}

impl Pm4Builder {
    /// Most streams are the state of one draw. Start with room for it: growth
    /// from empty took a quarter of the submission thread's time in OpenBuild.
    pub fn new() -> Self {
        Self { dwords: Vec::with_capacity(START_DWORDS) }
    }

    pub fn dwords(&self) -> &[u32] {
        &self.dwords
    }

    pub fn into_dwords(self) -> Vec<u32> {
        self.dwords
    }

    pub fn len_dwords(&self) -> usize {
        self.dwords.len()
    }

    pub fn len_bytes(&self) -> usize {
        self.dwords.len() * 4
    }

    pub fn emit_ring(&mut self, value: u32) {
        self.dwords.push(value);
    }

    pub fn append_stream(&mut self, dwords: &[u32]) {
        self.dwords.extend_from_slice(dwords);
    }

    pub fn emit_pkt4(&mut self, reg: u32, data: &[u32]) -> Result<(), Pm4Error> {
        self.dwords.push(pkt4_hdr(reg, data.len())?);
        self.dwords.extend_from_slice(data);
        Ok(())
    }

    pub fn emit_pkt7(&mut self, opcode: u8, data: &[u32]) -> Result<(), Pm4Error> {
        self.dwords.push(pkt7_hdr(opcode, data.len())?);
        self.dwords.extend_from_slice(data);
        Ok(())
    }

    /// One packet with its data in parts that follow each other.
    pub fn emit_pkt7_parts(&mut self, opcode: u8, parts: &[&[u32]]) -> Result<(), Pm4Error> {
        self.dwords.push(pkt7_hdr(opcode, parts.iter().map(|part| part.len()).sum())?);
        for part in parts {
            self.dwords.extend_from_slice(part);
        }
        Ok(())
    }

    pub fn emit_nop(&mut self, payload: &[u32]) -> Result<(), Pm4Error> {
        self.emit_pkt7(CP_NOP, payload)
    }

    pub fn emit_wait_for_idle(&mut self) -> Result<(), Pm4Error> {
        self.emit_pkt7(CP_WAIT_FOR_IDLE, &[])
    }

    pub fn emit_set_protected_mode(&mut self, mode: u32) -> Result<(), Pm4Error> {
        self.emit_pkt7(CP_SET_PROTECTED_MODE, &[mode])
    }

    /// Emit a 64-bit GPU address followed by one or more dwords using
    /// `CP_MEM_WRITE` (A5xx uses 64-bit addresses in the packet).
    pub fn emit_mem_write(&mut self, addr: u64, words: &[u32]) -> Result<(), Pm4Error> {
        if words.is_empty() {
            return Err(Pm4Error("CP_MEM_WRITE needs at least one data dword".into()));
        }
        let mut payload = Vec::with_capacity(words.len() + 2);
        payload.push(addr as u32);
        payload.push((addr >> 32) as u32);
        payload.extend_from_slice(words);
        self.emit_pkt7(CP_MEM_WRITE, &payload)
    }

    /// Emit `CP_EXEC_CS` for a compute dispatch.
    pub fn emit_exec_cs(&mut self, groups: [u32; 3]) -> Result<(), Pm4Error> {
        if groups.contains(&0) {
            return Err(Pm4Error("compute groups must be non-zero".into()));
        }
        self.emit_pkt7(CP_EXEC_CS, &[0, groups[0], groups[1], groups[2]])
    }

    /// Emit a type-4 register write.
    pub fn emit_reg(&mut self, reg: u32, value: u32) -> Result<(), Pm4Error> {
        self.emit_pkt4(reg, &[value])
    }
}

/// Encode one `CP_LOAD_STATE4` direct-constant packet.  `regid` and
/// `sizedwords` follow Mesa's `fd5_emit_const_user`: `regid` is in dwords,
/// and both must be multiples of four for the A5xx constant upload path.
pub fn load_state4_constants(
    stage_block: u32,
    dst_dword: u32,
    words: &[u32],
) -> Result<Vec<u32>, Pm4Error> {
    if dst_dword % 4 != 0 || words.len() % 4 != 0 || words.is_empty() {
        return Err(Pm4Error("CP_LOAD_STATE4 requires vec4-aligned constants".into()));
    }
    let num_units = (words.len() / 4) as u32;
    let mut out = Vec::with_capacity(words.len() + 3);
    out.push(
        ((dst_dword / 4) & 0x3fff)
            | ((CP_LOAD_STATE4_SS4_DIRECT & 0x3) << 16)
            | ((stage_block & 0x1f) << 18)
            | ((num_units & 0x3fff) << 22),
    );
    out.push(CP_LOAD_STATE4_ST4_CONSTANTS << 28);
    out.push(0);
    out.extend_from_slice(words);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_memory_layout_bounds() {
        assert_eq!(private_memory_bytes(0).unwrap(), 0);
        assert_eq!(private_memory_bytes(512).unwrap(), 512 * 1024);
        assert!(private_memory_bytes(513).is_err());
        assert!(private_memory_bytes(512 * 256).is_err());
    }

    #[test]
    fn a_packet_in_parts_is_the_same_as_in_one() {
        let (mut whole, mut parts) = (Pm4Builder::new(), Pm4Builder::new());
        whole.emit_pkt7(CP_NOP, &[1, 2, 3, 4, 5]).unwrap();
        parts.emit_pkt7_parts(CP_NOP, &[&[1, 2, 3], &[], &[4, 5]]).unwrap();
        assert_eq!(parts.dwords(), whole.dwords());
    }

    #[test]
    fn parity_matches_mesa_examples() {
        // CP_TYPE4 packet for REG_A5XX_SP_SP_CNTL with one data dword.
        // Header fields are checked by decoding them back.
        let h = pkt4_hdr(0xa900, 1).unwrap();
        assert_eq!(h & 0xf000_0000, CP_TYPE4_PKT);
        assert_eq!(h & 0x7f, 1);
        assert_eq!((h >> 8) & 0x3ffff, 0xa900 & 0x3ffff);
        assert_eq!((h >> 7) & 1, 0);
        let h2 = pkt7_hdr(CP_MEM_WRITE, 3).unwrap();
        assert_eq!(h2 & 0xf000_0000, CP_TYPE7_PKT);
        assert_eq!((h2 >> 16) & 0x7f, CP_MEM_WRITE as u32);
        assert_eq!(h2 & 0x3fff, 3);
    }

    #[test]
    fn builds_mem_write_with_little_endian_address() {
        let mut b = Pm4Builder::new();
        b.emit_mem_write(0x1234_5678_9abc_def0, &[0xdead_beef]).unwrap();
        let d = b.into_dwords();
        assert_eq!(d[0], pkt7_hdr(CP_MEM_WRITE, 3).unwrap());
        assert_eq!(d[1], 0x9abc_def0);
        assert_eq!(d[2], 0x1234_5678);
        assert_eq!(d[3], 0xdead_beef);
    }

    #[test]
    fn rejects_oversized_and_empty_packets() {
        let mut b = Pm4Builder::new();
        assert!(b.emit_pkt4(0x100, &[0; 0x7f]).is_err());
        assert!(b.emit_mem_write(0, &[]).is_err());
        assert!(b.emit_exec_cs([1, 0, 1]).is_err());
        assert!(pkt4_hdr(0, 1).is_err());
        assert!(pkt7_hdr(1, 0x4000).is_err());
    }

    #[test]
    fn load_state4_constants_aligns_vec4_units() {
        let p = load_state4_constants(2, 8, &[1, 2, 3, 4]).unwrap();
        assert_eq!(p.len(), 7);
        assert_eq!((p[0] >> 22) & 0x3fff, 1);
        assert_eq!(p[1], 0);
        assert_eq!(&p[3..], &[1, 2, 3, 4]);
        assert!(load_state4_constants(2, 2, &[1, 2, 3, 4]).is_err());
    }

    #[test]
    fn idle_and_exec_cs_packets() {
        let mut b = Pm4Builder::new();
        b.emit_wait_for_idle().unwrap();
        b.emit_exec_cs([2, 3, 4]).unwrap();
        let d = b.into_dwords();
        assert_eq!(d[0], pkt7_hdr(CP_WAIT_FOR_IDLE, 0).unwrap());
        assert_eq!(d[1], pkt7_hdr(CP_EXEC_CS, 4).unwrap());
        assert_eq!(&d[2..], &[0, 2, 3, 4]);
    }
}
