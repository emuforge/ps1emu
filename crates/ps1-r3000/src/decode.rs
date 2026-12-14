//! Compact pre-decoded MIPS R3000A instruction representation.
//!
//! Each 32-bit MIPS I instruction word decodes into a single 64-bit packed
//! [`DecodedInstr`] stored directly alongside the raw instruction words in
//! [`crate::ICache`]. Packing into a single `u64` lets cache hits load the
//! entire decoded instruction in one aligned 64-bit load with zero unaligned
//! sub-field reads.

/// Dense `u8` opcode discriminants for pre-decoded MIPS I instructions.
pub(crate) mod op {
    pub const NOP: u8 = 0;
    // Immediate & variable shifts
    pub const SLL: u8 = 1;
    pub const SRL: u8 = 2;
    pub const SRA: u8 = 3;
    pub const SLLV: u8 = 4;
    pub const SRLV: u8 = 5;
    pub const SRAV: u8 = 6;
    // Jumps & branches
    pub const JR: u8 = 7;
    pub const JALR: u8 = 8;
    pub const BLTZ: u8 = 9;
    pub const BGEZ: u8 = 10;
    pub const BLTZAL: u8 = 11;
    pub const BGEZAL: u8 = 12;
    pub const J: u8 = 13;
    pub const JAL: u8 = 14;
    pub const BEQ: u8 = 15;
    pub const BNE: u8 = 16;
    pub const BLEZ: u8 = 17;
    pub const BGTZ: u8 = 18;
    // HI/LO & multiply/divide
    pub const MFHI: u8 = 19;
    pub const MTHI: u8 = 20;
    pub const MFLO: u8 = 21;
    pub const MTLO: u8 = 22;
    pub const MULT: u8 = 23;
    pub const MULTU: u8 = 24;
    pub const DIV: u8 = 25;
    pub const DIVU: u8 = 26;
    // R-type ALU
    pub const ADD: u8 = 27;
    pub const ADDU: u8 = 28;
    pub const SUB: u8 = 29;
    pub const SUBU: u8 = 30;
    pub const AND: u8 = 31;
    pub const OR: u8 = 32;
    pub const XOR: u8 = 33;
    pub const NOR: u8 = 34;
    pub const SLT: u8 = 35;
    pub const SLTU: u8 = 36;
    // I-type ALU
    pub const ADDI: u8 = 37;
    pub const ADDIU: u8 = 38;
    pub const SLTI: u8 = 39;
    pub const SLTIU: u8 = 40;
    pub const ANDI: u8 = 41;
    pub const ORI: u8 = 42;
    pub const XORI: u8 = 43;
    pub const LUI: u8 = 44;
    // Loads
    pub const LB: u8 = 45;
    pub const LH: u8 = 46;
    pub const LWL: u8 = 47;
    pub const LW: u8 = 48;
    pub const LBU: u8 = 49;
    pub const LHU: u8 = 50;
    pub const LWR: u8 = 51;
    // Stores
    pub const SB: u8 = 52;
    pub const SH: u8 = 53;
    pub const SWL: u8 = 54;
    pub const SW: u8 = 55;
    pub const SWR: u8 = 56;
    // System & coprocessors
    pub const SYSCALL: u8 = 57;
    pub const BREAK: u8 = 58;
    pub const MFC0: u8 = 59;
    pub const MTC0: u8 = 60;
    pub const RFE: u8 = 61;
    pub const COP0_RESERVED: u8 = 62;
    pub const COP2_CMD: u8 = 63;
    pub const MFC2: u8 = 64;
    pub const CFC2: u8 = 65;
    pub const MTC2: u8 = 66;
    pub const CTC2: u8 = 67;
    pub const COP2_RESERVED: u8 = 68;
    pub const LWC2: u8 = 69;
    pub const SWC2: u8 = 70;
    pub const COP_UNUSABLE: u8 = 71;
    pub const RESERVED: u8 = 72;
}

/// Pre-decoded 64-bit MIPS R3000A instruction.
///
/// Bit layout:
/// - bits `0..=7`: `op` (from [`op`])
/// - bits `8..=15`: `rs` (`0..=31`), or `shamt` (`0..=31`) for `SLL`/`SRL`/`SRA`
/// - bits `16..=23`: `rt` (`0..=31`)
/// - bits `24..=31`: `rd` (`0..=31`), or coprocessor number (`0..=3`) for `COP_UNUSABLE`
/// - bits `32..=63`: `imm` (pre-extended immediate, branch/jump offset, 20-bit `BREAK` code,
///   or full 32-bit opcode for `COP2_CMD`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct DecodedInstr(u64);

const _: () = assert!(core::mem::size_of::<DecodedInstr>() == 8);
const _: () = assert!(core::mem::align_of::<DecodedInstr>() == 8);

impl DecodedInstr {
    /// Canonical decoded `NOP` (`0x0000_0000`).
    pub const NOP: Self = Self(0);

    /// Flag stored in bit 31 (unused high bit of `rd` on `BEQ`/`BNE`) marking short
    /// backward branches eligible for idle-loop fast-forwarding.
    const IDLE_CANDIDATE_BIT: u64 = 1u64 << 31;

    /// Returns `true` if this instruction is a short backward `BEQ`/`BNE` still
    /// eligible for bit-exact idle-loop fast-forwarding.
    #[inline(always)]
    pub const fn is_idle_candidate(self) -> bool {
        (self.0 & Self::IDLE_CANDIDATE_BIT) != 0
    }

    /// Permanently clear the idle-loop candidate flag on an L1-cached branch proven
    /// not to be a wait loop, avoiding repeat checks with zero memory lookups.
    #[inline(always)]
    pub fn clear_idle_candidate(&mut self) {
        self.0 &= !Self::IDLE_CANDIDATE_BIT;
    }

    #[inline(always)]
    const fn pack(op: u8, rs: u8, rt: u8, rd: u8, imm: u32) -> Self {
        Self(
            (op as u64)
                | ((rs as u64) << 8)
                | ((rt as u64) << 16)
                | ((rd as u64) << 24)
                | ((imm as u64) << 32),
        )
    }

    /// Operation tag (`0..=72`).
    #[inline(always)]
    pub const fn op(self) -> u8 {
        self.0 as u8
    }

    /// Source register 1 (`0..=31`), or shift amount for immediate shifts.
    #[inline(always)]
    pub const fn rs(self) -> usize {
        ((self.0 >> 8) & 31) as usize
    }

    /// Shift amount (`0..=31`) stored in `rs`.
    #[inline(always)]
    pub const fn shamt(self) -> u32 {
        ((self.0 >> 8) & 31) as u32
    }

    /// Target register (`0..=31`) as `usize`.
    #[inline(always)]
    pub const fn rt(self) -> usize {
        ((self.0 >> 16) & 31) as usize
    }

    /// Target register (`0..=31`) as `u8`.
    #[inline(always)]
    pub const fn rt_u8(self) -> u8 {
        ((self.0 >> 16) & 31) as u8
    }

    /// Destination register (`0..=31`) as `u8` (or `cop_num` for `COP_UNUSABLE`).
    #[inline(always)]
    pub const fn rd_u8(self) -> u8 {
        ((self.0 >> 24) & 31) as u8
    }

    /// Pre-extended immediate / offset / command word.
    #[inline(always)]
    pub const fn imm(self) -> u32 {
        (self.0 >> 32) as u32
    }

    /// Decode a raw 32-bit MIPS I instruction word into a packed [`DecodedInstr`].
    #[inline]
    pub const fn decode(opcode: u32) -> Self {
        if opcode == 0 {
            return Self::NOP;
        }

        let primary = opcode >> 26;
        let rs = ((opcode >> 21) & 0x1F) as u8;
        let rt = ((opcode >> 16) & 0x1F) as u8;
        let rd = ((opcode >> 11) & 0x1F) as u8;
        let shamt = ((opcode >> 6) & 0x1F) as u8;
        let imm16 = opcode & 0xFFFF;
        let imm_sext = (imm16 as i16 as i32) as u32;

        match primary {
            // SPECIAL (0x00)
            0x00 => match opcode & 0x3F {
                0x00 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SLL, shamt, rt, rd, 0)
                    }
                }
                0x02 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SRL, shamt, rt, rd, 0)
                    }
                }
                0x03 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SRA, shamt, rt, rd, 0)
                    }
                }
                0x04 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SLLV, rs, rt, rd, 0)
                    }
                }
                0x06 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SRLV, rs, rt, rd, 0)
                    }
                }
                0x07 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SRAV, rs, rt, rd, 0)
                    }
                }
                0x08 => Self::pack(op::JR, rs, 0, 0, 0),
                0x09 => Self::pack(op::JALR, rs, 0, rd, 0),
                0x0C => Self::pack(op::SYSCALL, 0, 0, 0, 0),
                0x0D => Self::pack(op::BREAK, 0, 0, 0, (opcode >> 6) & 0xF_FFFF),
                0x10 => Self::pack(op::MFHI, 0, 0, rd, 0),
                0x11 => Self::pack(op::MTHI, rs, 0, 0, 0),
                0x12 => Self::pack(op::MFLO, 0, 0, rd, 0),
                0x13 => Self::pack(op::MTLO, rs, 0, 0, 0),
                0x18 => Self::pack(op::MULT, rs, rt, 0, 0),
                0x19 => Self::pack(op::MULTU, rs, rt, 0, 0),
                0x1A => Self::pack(op::DIV, rs, rt, 0, 0),
                0x1B => Self::pack(op::DIVU, rs, rt, 0, 0),
                0x20 => Self::pack(op::ADD, rs, rt, rd, 0),
                0x21 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::ADDU, rs, rt, rd, 0)
                    }
                }
                0x22 => Self::pack(op::SUB, rs, rt, rd, 0),
                0x23 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SUBU, rs, rt, rd, 0)
                    }
                }
                0x24 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::AND, rs, rt, rd, 0)
                    }
                }
                0x25 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::OR, rs, rt, rd, 0)
                    }
                }
                0x26 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::XOR, rs, rt, rd, 0)
                    }
                }
                0x27 => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::NOR, rs, rt, rd, 0)
                    }
                }
                0x2A => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SLT, rs, rt, rd, 0)
                    }
                }
                0x2B => {
                    if rd == 0 {
                        Self::NOP
                    } else {
                        Self::pack(op::SLTU, rs, rt, rd, 0)
                    }
                }
                _ => Self::pack(op::RESERVED, 0, 0, 0, 0),
            },

            // BcondZ (REGIMM: BLTZ, BGEZ, BLTZAL, BGEZAL)
            0x01 => {
                let is_bgez = (rt & 1) != 0;
                let is_link = (rt & 0x1E) == 0x10;
                let code = match (is_bgez, is_link) {
                    (false, false) => op::BLTZ,
                    (true, false) => op::BGEZ,
                    (false, true) => op::BLTZAL,
                    (true, true) => op::BGEZAL,
                };
                Self::pack(code, rs, 0, 31, imm_sext << 2)
            }

            // J / JAL
            0x02 => Self::pack(op::J, 0, 0, 0, (opcode & 0x03FF_FFFF) << 2),
            0x03 => Self::pack(op::JAL, 0, 0, 31, (opcode & 0x03FF_FFFF) << 2),

            // Conditional branches
            0x04 => {
                let off = imm_sext << 2;
                let flag = if off.wrapping_add(128) <= 124 { 0x80 } else { 0 };
                Self::pack(op::BEQ, rs, rt, flag, off)
            }
            0x05 => {
                let off = imm_sext << 2;
                let flag = if off.wrapping_add(128) <= 124 { 0x80 } else { 0 };
                Self::pack(op::BNE, rs, rt, flag, off)
            }
            0x06 => Self::pack(op::BLEZ, rs, 0, 0, imm_sext << 2),
            0x07 => Self::pack(op::BGTZ, rs, 0, 0, imm_sext << 2),

            // I-type ALU
            0x08 => Self::pack(op::ADDI, rs, rt, 0, imm_sext),
            0x09 => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::ADDIU, rs, rt, 0, imm_sext)
                }
            }
            0x0A => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::SLTI, rs, rt, 0, imm_sext)
                }
            }
            0x0B => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::SLTIU, rs, rt, 0, imm_sext)
                }
            }
            0x0C => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::ANDI, rs, rt, 0, imm16)
                }
            }
            0x0D => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::ORI, rs, rt, 0, imm16)
                }
            }
            0x0E => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::XORI, rs, rt, 0, imm16)
                }
            }
            0x0F => {
                if rt == 0 {
                    Self::NOP
                } else {
                    Self::pack(op::LUI, 0, rt, 0, imm16 << 16)
                }
            }

            // COP0 (0x10)
            0x10 => match rs {
                0x00 => Self::pack(op::MFC0, 0, rt, rd, 0),
                0x04 => Self::pack(op::MTC0, 0, rt, rd, 0),
                0x10..=0x1F if (opcode & 0x3F) == 0x10 => Self::pack(op::RFE, 0, 0, 0, 0),
                _ => Self::pack(op::COP0_RESERVED, 0, 0, 0, 0),
            },

            // COP1 (0x11) and COP3 (0x13) - absent on PS1
            0x11 | 0x13 => Self::pack(op::COP_UNUSABLE, 0, 0, (primary & 3) as u8, 0),

            // COP2 (0x12 - GTE)
            0x12 => {
                if (opcode & (1 << 25)) != 0 {
                    Self::pack(op::COP2_CMD, 0, 0, 0, opcode)
                } else {
                    match rs {
                        0x00 => Self::pack(op::MFC2, 0, rt, rd, 0),
                        0x02 => Self::pack(op::CFC2, 0, rt, rd, 0),
                        0x04 => Self::pack(op::MTC2, 0, rt, rd, 0),
                        0x06 => Self::pack(op::CTC2, 0, rt, rd, 0),
                        _ => Self::pack(op::COP2_RESERVED, 0, 0, 0, 0),
                    }
                }
            }

            // Loads
            0x20 => Self::pack(op::LB, rs, rt, 0, imm_sext),
            0x21 => Self::pack(op::LH, rs, rt, 0, imm_sext),
            0x22 => Self::pack(op::LWL, rs, rt, 0, imm_sext),
            0x23 => Self::pack(op::LW, rs, rt, 0, imm_sext),
            0x24 => Self::pack(op::LBU, rs, rt, 0, imm_sext),
            0x25 => Self::pack(op::LHU, rs, rt, 0, imm_sext),
            0x26 => Self::pack(op::LWR, rs, rt, 0, imm_sext),

            // Stores
            0x28 => Self::pack(op::SB, rs, rt, 0, imm_sext),
            0x29 => Self::pack(op::SH, rs, rt, 0, imm_sext),
            0x2A => Self::pack(op::SWL, rs, rt, 0, imm_sext),
            0x2B => Self::pack(op::SW, rs, rt, 0, imm_sext),
            0x2E => Self::pack(op::SWR, rs, rt, 0, imm_sext),

            // LWC0, LWC1, LWC3 / SWC0, SWC1, SWC3
            0x30 | 0x31 | 0x33 | 0x38 | 0x39 | 0x3B => {
                Self::pack(op::COP_UNUSABLE, 0, 0, (primary & 3) as u8, 0)
            }

            // LWC2 / SWC2
            0x32 => Self::pack(op::LWC2, rs, rt, 0, imm_sext),
            0x3A => Self::pack(op::SWC2, rs, rt, 0, imm_sext),

            // All other primary opcodes trigger Reserved Instruction.
            _ => Self::pack(op::RESERVED, 0, 0, 0, 0),
        }
    }
}
