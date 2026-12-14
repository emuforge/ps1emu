//! Compact pre-decoded MIPS R3000A instruction representation.
//!
//! Each 32-bit MIPS I instruction word decodes into a single 64-bit packed
//! [`DecodedInstr`] stored directly alongside the raw instruction words in
//! [`crate::ICache`]. Packing into a single `u64` lets cache hits load the
//! entire decoded instruction in one aligned 64-bit load with zero unaligned
//! sub-field reads.

/// Dense `u8` opcode discriminants for pre-decoded MIPS I instructions.
pub mod op {
    /// No-operation (`sll $0, $0, 0` or folded `$0`-destination ALU op).
    pub const NOP: u8 = 0;
    /// Shift word left logical (`sll`).
    pub const SLL: u8 = 1;
    /// Shift word right logical (`srl`).
    pub const SRL: u8 = 2;
    /// Shift word right arithmetic (`sra`).
    pub const SRA: u8 = 3;
    /// Shift word left logical variable (`sllv`).
    pub const SLLV: u8 = 4;
    /// Shift word right logical variable (`srlv`).
    pub const SRLV: u8 = 5;
    /// Shift word right arithmetic variable (`srav`).
    pub const SRAV: u8 = 6;
    /// Jump register (`jr`).
    pub const JR: u8 = 7;
    /// Jump and link register (`jalr`).
    pub const JALR: u8 = 8;
    /// Branch on less than zero (`bltz`).
    pub const BLTZ: u8 = 9;
    /// Branch on greater than or equal to zero (`bgez`).
    pub const BGEZ: u8 = 10;
    /// Branch on less than zero and link (`bltzal`).
    pub const BLTZAL: u8 = 11;
    /// Branch on greater than or equal to zero and link (`bgezal`).
    pub const BGEZAL: u8 = 12;
    /// Unconditional jump (`j`).
    pub const J: u8 = 13;
    /// Jump and link (`jal`).
    pub const JAL: u8 = 14;
    /// Branch on equal (`beq`).
    pub const BEQ: u8 = 15;
    /// Branch on not equal (`bne`).
    pub const BNE: u8 = 16;
    /// Branch on less than or equal to zero (`blez`).
    pub const BLEZ: u8 = 17;
    /// Branch on greater than zero (`bgtz`).
    pub const BGTZ: u8 = 18;
    /// Move from `HI` (`mfhi`).
    pub const MFHI: u8 = 19;
    /// Move to `HI` (`mthi`).
    pub const MTHI: u8 = 20;
    /// Move from `LO` (`mflo`).
    pub const MFLO: u8 = 21;
    /// Move to `LO` (`mtlo`).
    pub const MTLO: u8 = 22;
    /// Signed multiply (`mult`).
    pub const MULT: u8 = 23;
    /// Unsigned multiply (`multu`).
    pub const MULTU: u8 = 24;
    /// Signed divide (`div`).
    pub const DIV: u8 = 25;
    /// Unsigned divide (`divu`).
    pub const DIVU: u8 = 26;
    /// Add signed with overflow trap (`add`).
    pub const ADD: u8 = 27;
    /// Add unsigned without trap (`addu`).
    pub const ADDU: u8 = 28;
    /// Subtract signed with overflow trap (`sub`).
    pub const SUB: u8 = 29;
    /// Subtract unsigned without trap (`subu`).
    pub const SUBU: u8 = 30;
    /// Bitwise AND (`and`).
    pub const AND: u8 = 31;
    /// Bitwise OR (`or`).
    pub const OR: u8 = 32;
    /// Bitwise XOR (`xor`).
    pub const XOR: u8 = 33;
    /// Bitwise NOR (`nor`).
    pub const NOR: u8 = 34;
    /// Set on less than signed (`slt`).
    pub const SLT: u8 = 35;
    /// Set on less than unsigned (`sltu`).
    pub const SLTU: u8 = 36;
    /// Add immediate signed with overflow trap (`addi`).
    pub const ADDI: u8 = 37;
    /// Add immediate unsigned without trap (`addiu`).
    pub const ADDIU: u8 = 38;
    /// Set on less than immediate signed (`slti`).
    pub const SLTI: u8 = 39;
    /// Set on less than immediate unsigned (`sltiu`).
    pub const SLTIU: u8 = 40;
    /// Bitwise AND immediate (`andi`).
    pub const ANDI: u8 = 41;
    /// Bitwise OR immediate (`ori`).
    pub const ORI: u8 = 42;
    /// Bitwise XOR immediate (`xori`).
    pub const XORI: u8 = 43;
    /// Load upper immediate (`lui`).
    pub const LUI: u8 = 44;
    /// Load byte signed (`lb`).
    pub const LB: u8 = 45;
    /// Load halfword signed (`lh`).
    pub const LH: u8 = 46;
    /// Load word left (`lwl`).
    pub const LWL: u8 = 47;
    /// Load word (`lw`).
    pub const LW: u8 = 48;
    /// Load byte unsigned (`lbu`).
    pub const LBU: u8 = 49;
    /// Load halfword unsigned (`lhu`).
    pub const LHU: u8 = 50;
    /// Load word right (`lwr`).
    pub const LWR: u8 = 51;
    /// Store byte (`sb`).
    pub const SB: u8 = 52;
    /// Store halfword (`sh`).
    pub const SH: u8 = 53;
    /// Store word left (`swl`).
    pub const SWL: u8 = 54;
    /// Store word (`sw`).
    pub const SW: u8 = 55;
    /// Store word right (`swr`).
    pub const SWR: u8 = 56;
    /// System call exception (`syscall`).
    pub const SYSCALL: u8 = 57;
    /// Breakpoint exception (`break`).
    pub const BREAK: u8 = 58;
    /// Move from COP0 register (`mfc0`).
    pub const MFC0: u8 = 59;
    /// Move to COP0 register (`mtc0`).
    pub const MTC0: u8 = 60;
    /// Return from exception (`rfe`).
    pub const RFE: u8 = 61;
    /// Reserved COP0 encoding.
    pub const COP0_RESERVED: u8 = 62;
    /// Execute COP2 (GTE) command (`cop2`).
    pub const COP2_CMD: u8 = 63;
    /// Move from COP2 data register (`mfc2`).
    pub const MFC2: u8 = 64;
    /// Move from COP2 control register (`cfc2`).
    pub const CFC2: u8 = 65;
    /// Move to COP2 data register (`mtc2`).
    pub const MTC2: u8 = 66;
    /// Move to COP2 control register (`ctc2`).
    pub const CTC2: u8 = 67;
    /// Reserved COP2 encoding.
    pub const COP2_RESERVED: u8 = 68;
    /// Load word to COP2 data register (`lwc2`).
    pub const LWC2: u8 = 69;
    /// Store word from COP2 data register (`swc2`).
    pub const SWC2: u8 = 70;
    /// Unusable coprocessor (`cop1`/`cop3`/`lwc*`/`swc*`).
    pub const COP_UNUSABLE: u8 = 71;
    /// Reserved / illegal instruction (`RI`).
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
pub struct DecodedInstr(u64);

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

    /// Source register 1 (`0..=31`) as `u8`.
    #[inline(always)]
    pub const fn rs_u8(self) -> u8 {
        ((self.0 >> 8) & 31) as u8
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
