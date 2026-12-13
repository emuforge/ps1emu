//! MIPS R3000A instruction decoder and executor.
//!
//! Implements the full MIPS I instruction set, branch and load delay slots
//! (including `LWL`/`LWR` delay-slot merging), COP0/COP2 transfers and commands,
//! multiply/divide stall timing, and exceptions.

use crate::cop0::{CAUSE_BD, CAUSE_BT, SR_CM};
use crate::{Bus, Cpu, EXCEPTION_VECTOR_RAM, EXCEPTION_VECTOR_ROM, Exception};

/// Branchless virtual-to-physical address mask table indexed by `vaddr >> 29`.
///
/// - `0..=3`: `KUSEG` (`0x0000_0000..=0x7FFF_FFFF`) -> identity
/// - `4`: `KSEG0` (`0x8000_0000..=0x9FFF_FFFF`) -> strip bit 31
/// - `5`: `KSEG1` (`0xA000_0000..=0xBFFF_FFFF`) -> strip bits 31..=29
/// - `6..=7`: `KSEG2` (`0xC000_0000..=0xFFFF_FFFF`) -> identity (internal CPU regs)
const REGION_MASK: [u32; 8] = [
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0x7FFF_FFFF,
    0x1FFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
];

/// Translate a virtual address to physical address without branches.
#[inline(always)]
pub const fn virt_to_phys(vaddr: u32) -> u32 {
    vaddr & REGION_MASK[(vaddr >> 29) as usize]
}

/// Returns `true` when `vaddr` is in a cacheable region (`KUSEG` or `KSEG0`).
#[inline(always)]
const fn is_cacheable(vaddr: u32) -> bool {
    vaddr < 0xA000_0000
}

/// Compute `MULTU` hardware latency in cycles from operand `rs`.
#[inline(always)]
const fn multu_cycles(rs: u32) -> u32 {
    if rs < 0x0000_0800 {
        6
    } else if rs < 0x0010_0000 {
        9
    } else {
        13
    }
}

/// Compute `MULT` hardware latency in cycles from signed operand `rs`.
#[inline(always)]
const fn mult_cycles(rs: u32) -> u32 {
    let magnitude = if (rs as i32) < 0 { !rs } else { rs };
    if magnitude < 0x0000_0800 {
        6
    } else if magnitude < 0x0010_0000 {
        9
    } else {
        13
    }
}

impl Cpu {
    /// Run instructions in a tight loop until `self.cycles >= target_cycle` or
    /// `self.cycles >= bus.next_event()`.
    #[inline]
    pub fn run_until<B: Bus>(&mut self, bus: &mut B, target_cycle: u64) {
        let mut limit = target_cycle.min(bus.next_event());
        while self.cycles < limit {
            self.step(bus);
            limit = target_cycle.min(bus.next_event());
        }
    }

    /// Execute a single instruction (or take a pending hardware/software interrupt).
    #[inline]
    pub fn step<B: Bus>(&mut self, bus: &mut B) {
        // Sample external IRQ line into Cause.IP2 before instruction execution.
        self.cop0.set_irq_pending(bus.irq_pending());
        if self.cop0.interrupt_ready() {
            // Check PS1 hardware quirk: if an interrupt arrives at a COP2 command
            // (and not in a branch delay slot), the GTE command executes while EPC
            // still points to it so the BIOS handler skips it.
            let pc = self.pc;
            if (pc & 3) == 0 && !self.in_delay_slot && self.cop0.cop2_usable() {
                let phys = virt_to_phys(pc);
                let (opcode, _) = if is_cacheable(pc) {
                    self.icache.fetch(phys, |a| bus.fetch32(a))
                } else {
                    (bus.fetch32(phys), 4)
                };
                if (opcode & 0xFE00_0000) == 0x4A00_0000 {
                    let gte_cycles = bus.cop2_command(opcode);
                    self.cycles = self.cycles.wrapping_add(u64::from(gte_cycles));
                }
            }
            self.commit_load_delay();
            self.raise_exception(
                Exception::Interrupt,
                self.pc,
                self.in_delay_slot,
                self.branch_taken,
                0,
            );
            self.cycles = self.cycles.wrapping_add(1);
            return;
        }

        let cur_pc = self.pc;
        let in_delay = self.in_delay_slot;
        let was_taken = self.branch_taken;

        // Check instruction fetch alignment and user-mode KUSEG boundary.
        if (cur_pc & 3) != 0 || (self.cop0.in_user_mode() && cur_pc >= 0x8000_0000) {
            self.cop0.bad_vaddr = cur_pc;
            self.commit_load_delay();
            self.raise_exception(Exception::AddressErrorLoad, cur_pc, in_delay, was_taken, 0);
            self.cycles = self.cycles.wrapping_add(1);
            return;
        }

        let phys_pc = virt_to_phys(cur_pc);
        let (opcode, fetch_cycles) = if is_cacheable(cur_pc) {
            self.icache.fetch(phys_pc, |a| bus.fetch32(a))
        } else {
            (bus.fetch32(phys_pc), 4)
        };
        self.cycles = self.cycles.wrapping_add(u64::from(fetch_cycles));

        self.execute_opcode::<B, false>(bus, cur_pc, opcode, in_delay, was_taken);
    }

    /// Execute one instruction in flat single-step test mode (no I-cache, no address
    /// translation/exceptions, no IRQ sampling, fixed 4-cycle step) for `SingleStepTests/r3000`.
    pub fn step_flat_test<B: Bus>(&mut self, bus: &mut B) {
        let cur_pc = self.pc;
        let in_delay = self.in_delay_slot;
        let was_taken = self.branch_taken;
        let opcode = bus.fetch32(cur_pc);
        self.cycles = self.cycles.wrapping_add(4);
        self.execute_opcode::<B, true>(bus, cur_pc, opcode, in_delay, was_taken);
    }

    /// Core instruction decoder and executor.
    ///
    /// `FLAT_TEST` is a compile-time constant so test-mode branches are completely
    /// eliminated in normal emulation builds.
    #[inline(always)]
    fn execute_opcode<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        cur_pc: u32,
        opcode: u32,
        in_delay: bool,
        was_taken: bool,
    ) {
        // Advance PC pipeline before decoding so branches overwrite `self.next_pc`.
        let next_seq = self.next_pc;
        self.pc = next_seq;
        self.next_pc = next_seq.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;

        // Snapshot pending load from the previous instruction; it commits at the end of
        // this instruction (after source registers are read), unless cancelled by a write
        // or another load to the same destination register.
        let pending_load = self.load_delay;
        self.load_delay = (0, 0);

        let primary = opcode >> 26;
        let rs = ((opcode >> 21) & 0x1F) as usize;
        let rt = ((opcode >> 16) & 0x1F) as usize;
        let rd = ((opcode >> 11) & 0x1F) as usize;
        let shamt = (opcode >> 6) & 0x1F;
        let imm16 = opcode & 0xFFFF;
        let imm_sext = (imm16 as i16 as i32) as u32;

        // Helper macro to commit pending load and optionally write a destination GPR.
        macro_rules! finish_write {
            ($reg:expr, $val:expr) => {{
                let dst = $reg;
                let value = $val;
                if pending_load.0 != 0 {
                    self.regs[pending_load.0 as usize] = pending_load.1;
                }
                self.regs[dst] = value;
                self.regs[0] = 0;
            }};
        }

        macro_rules! finish_no_write {
            () => {{
                if pending_load.0 != 0 {
                    self.regs[pending_load.0 as usize] = pending_load.1;
                }
            }};
        }

        macro_rules! finish_load {
            ($reg:expr, $val:expr) => {{
                let dst = $reg as u8;
                let value = $val;
                if pending_load.0 != 0 && pending_load.0 != dst {
                    self.regs[pending_load.0 as usize] = pending_load.1;
                }
                if dst != 0 {
                    self.load_delay = (dst, value);
                }
            }};
        }

        match primary {
            // SPECIAL (0x00)
            0x00 => {
                let funct = opcode & 0x3F;
                match funct {
                    // SLL
                    0x00 => {
                        let val = self.regs[rt] << shamt;
                        finish_write!(rd, val);
                    }
                    // SRL
                    0x02 => {
                        let val = self.regs[rt] >> shamt;
                        finish_write!(rd, val);
                    }
                    // SRA
                    0x03 => {
                        let val = ((self.regs[rt] as i32) >> shamt) as u32;
                        finish_write!(rd, val);
                    }
                    // SLLV
                    0x04 => {
                        let val = self.regs[rt] << (self.regs[rs] & 0x1F);
                        finish_write!(rd, val);
                    }
                    // SRLV
                    0x06 => {
                        let val = self.regs[rt] >> (self.regs[rs] & 0x1F);
                        finish_write!(rd, val);
                    }
                    // SRAV
                    0x07 => {
                        let val = ((self.regs[rt] as i32) >> (self.regs[rs] & 0x1F)) as u32;
                        finish_write!(rd, val);
                    }
                    // JR
                    0x08 => {
                        let target = self.regs[rs];
                        self.next_pc = target;
                        self.in_delay_slot = true;
                        self.branch_taken = true;
                        finish_no_write!();
                    }
                    // JALR
                    0x09 => {
                        let target = self.regs[rs];
                        let link = self.pc.wrapping_add(4);
                        self.next_pc = target;
                        self.in_delay_slot = true;
                        self.branch_taken = true;
                        finish_write!(rd, link);
                    }
                    // SYSCALL
                    0x0C => {
                        finish_no_write!();
                        self.raise_exception(Exception::Syscall, cur_pc, in_delay, was_taken, 0);
                    }
                    // BREAK
                    0x0D => {
                        finish_no_write!();
                        // Reserved BIOS trap hook: if the break occurred inside BIOS ROM
                        // and the bus handles it as a native BIOS service, skip exception.
                        if !FLAT_TEST
                            && (0xBFC0_0000..0xBFC8_0000).contains(&cur_pc)
                            && bus.on_bios_trap(self, (opcode >> 6) & 0xF_FFFF)
                        {
                            return;
                        }
                        self.raise_exception(Exception::Breakpoint, cur_pc, in_delay, was_taken, 0);
                    }
                    // MFHI
                    0x10 => {
                        if !FLAT_TEST && self.cycles < self.mult_div_ready_cycle {
                            self.cycles = self.mult_div_ready_cycle;
                        }
                        let val = self.hi;
                        finish_write!(rd, val);
                    }
                    // MTHI
                    0x11 => {
                        self.hi = self.regs[rs];
                        finish_no_write!();
                    }
                    // MFLO
                    0x12 => {
                        if !FLAT_TEST && self.cycles < self.mult_div_ready_cycle {
                            self.cycles = self.mult_div_ready_cycle;
                        }
                        let val = self.lo;
                        finish_write!(rd, val);
                    }
                    // MTLO
                    0x13 => {
                        self.lo = self.regs[rs];
                        finish_no_write!();
                    }
                    // MULT
                    0x18 => {
                        let a = self.regs[rs] as i32 as i64;
                        let b = self.regs[rt] as i32 as i64;
                        let prod = (a.wrapping_mul(b)) as u64;
                        self.lo = prod as u32;
                        self.hi = (prod >> 32) as u32;
                        if !FLAT_TEST {
                            self.mult_div_ready_cycle =
                                self.cycles.wrapping_add(u64::from(mult_cycles(self.regs[rs])));
                        }
                        finish_no_write!();
                    }
                    // MULTU
                    0x19 => {
                        let a = u64::from(self.regs[rs]);
                        let b = u64::from(self.regs[rt]);
                        let prod = a.wrapping_mul(b);
                        self.lo = prod as u32;
                        self.hi = (prod >> 32) as u32;
                        if !FLAT_TEST {
                            self.mult_div_ready_cycle =
                                self.cycles.wrapping_add(u64::from(multu_cycles(self.regs[rs])));
                        }
                        finish_no_write!();
                    }
                    // DIV
                    0x1A => {
                        let n = self.regs[rs] as i32;
                        let d = self.regs[rt] as i32;
                        if d == 0 {
                            self.hi = n as u32;
                            self.lo = if n >= 0 { 0xFFFF_FFFF } else { 1 };
                        } else if n == i32::MIN && d == -1 {
                            self.hi = 0;
                            self.lo = 0x8000_0000;
                        } else {
                            self.lo = (n / d) as u32;
                            self.hi = (n % d) as u32;
                        }
                        if !FLAT_TEST {
                            self.mult_div_ready_cycle = self.cycles.wrapping_add(36);
                        }
                        finish_no_write!();
                    }
                    // DIVU
                    0x1B => {
                        let n = self.regs[rs];
                        let d = self.regs[rt];
                        if let Some(q) = n.checked_div(d) {
                            self.lo = q;
                            self.hi = n % d;
                        } else {
                            self.hi = n;
                            self.lo = 0xFFFF_FFFF;
                        }
                        if !FLAT_TEST {
                            self.mult_div_ready_cycle = self.cycles.wrapping_add(36);
                        }
                        finish_no_write!();
                    }
                    // ADD (traps on signed overflow)
                    0x20 => {
                        let a = self.regs[rs] as i32;
                        let b = self.regs[rt] as i32;
                        match a.checked_add(b) {
                            Some(sum) => finish_write!(rd, sum as u32),
                            None => {
                                finish_no_write!();
                                self.raise_exception(
                                    Exception::Overflow,
                                    cur_pc,
                                    in_delay,
                                    was_taken,
                                    0,
                                );
                            }
                        }
                    }
                    // ADDU
                    0x21 => {
                        let val = self.regs[rs].wrapping_add(self.regs[rt]);
                        finish_write!(rd, val);
                    }
                    // SUB (traps on signed overflow)
                    0x22 => {
                        let a = self.regs[rs] as i32;
                        let b = self.regs[rt] as i32;
                        match a.checked_sub(b) {
                            Some(diff) => finish_write!(rd, diff as u32),
                            None => {
                                finish_no_write!();
                                self.raise_exception(
                                    Exception::Overflow,
                                    cur_pc,
                                    in_delay,
                                    was_taken,
                                    0,
                                );
                            }
                        }
                    }
                    // SUBU
                    0x23 => {
                        let val = self.regs[rs].wrapping_sub(self.regs[rt]);
                        finish_write!(rd, val);
                    }
                    // AND
                    0x24 => {
                        let val = self.regs[rs] & self.regs[rt];
                        finish_write!(rd, val);
                    }
                    // OR
                    0x25 => {
                        let val = self.regs[rs] | self.regs[rt];
                        finish_write!(rd, val);
                    }
                    // XOR
                    0x26 => {
                        let val = self.regs[rs] ^ self.regs[rt];
                        finish_write!(rd, val);
                    }
                    // NOR
                    0x27 => {
                        let val = !(self.regs[rs] | self.regs[rt]);
                        finish_write!(rd, val);
                    }
                    // SLT
                    0x2A => {
                        let val = u32::from((self.regs[rs] as i32) < (self.regs[rt] as i32));
                        finish_write!(rd, val);
                    }
                    // SLTU
                    0x2B => {
                        let val = u32::from(self.regs[rs] < self.regs[rt]);
                        finish_write!(rd, val);
                    }
                    _ => {
                        finish_no_write!();
                        self.raise_exception(
                            Exception::ReservedInstruction,
                            cur_pc,
                            in_delay,
                            was_taken,
                            0,
                        );
                    }
                }
            }

            // BcondZ (REGIMM: BLTZ, BGEZ, BLTZAL, BGEZAL)
            0x01 => {
                let is_bgez = (rt & 1) != 0;
                let is_link = (rt & 0x1E) == 0x10;
                let s = self.regs[rs] as i32;
                let taken = if is_bgez { s >= 0 } else { s < 0 };
                let link = self.pc.wrapping_add(4);

                self.in_delay_slot = true;
                self.branch_taken = taken;
                if taken {
                    self.next_pc = self.pc.wrapping_add(imm_sext << 2);
                }
                if is_link {
                    finish_write!(31, link);
                } else {
                    finish_no_write!();
                }
            }

            // J
            0x02 => {
                let target = (self.pc & 0xF000_0000) | ((opcode & 0x03FF_FFFF) << 2);
                self.next_pc = target;
                self.in_delay_slot = true;
                self.branch_taken = true;
                finish_no_write!();
            }

            // JAL
            0x03 => {
                let target = (self.pc & 0xF000_0000) | ((opcode & 0x03FF_FFFF) << 2);
                let link = self.pc.wrapping_add(4);
                self.next_pc = target;
                self.in_delay_slot = true;
                self.branch_taken = true;
                finish_write!(31, link);
            }

            // BEQ
            0x04 => {
                let taken = self.regs[rs] == self.regs[rt];
                self.in_delay_slot = true;
                self.branch_taken = taken;
                if taken {
                    self.next_pc = self.pc.wrapping_add(imm_sext << 2);
                }
                finish_no_write!();
            }

            // BNE
            0x05 => {
                let taken = self.regs[rs] != self.regs[rt];
                self.in_delay_slot = true;
                self.branch_taken = taken;
                if taken {
                    self.next_pc = self.pc.wrapping_add(imm_sext << 2);
                }
                finish_no_write!();
            }

            // BLEZ
            0x06 => {
                let taken = (self.regs[rs] as i32) <= 0;
                self.in_delay_slot = true;
                self.branch_taken = taken;
                if taken {
                    self.next_pc = self.pc.wrapping_add(imm_sext << 2);
                }
                finish_no_write!();
            }

            // BGTZ
            0x07 => {
                let taken = (self.regs[rs] as i32) > 0;
                self.in_delay_slot = true;
                self.branch_taken = taken;
                if taken {
                    self.next_pc = self.pc.wrapping_add(imm_sext << 2);
                }
                finish_no_write!();
            }

            // ADDI (traps on signed overflow)
            0x08 => {
                let a = self.regs[rs] as i32;
                let b = imm_sext as i32;
                match a.checked_add(b) {
                    Some(sum) => finish_write!(rt, sum as u32),
                    None => {
                        finish_no_write!();
                        self.raise_exception(Exception::Overflow, cur_pc, in_delay, was_taken, 0);
                    }
                }
            }

            // ADDIU
            0x09 => {
                let val = self.regs[rs].wrapping_add(imm_sext);
                finish_write!(rt, val);
            }

            // SLTI
            0x0A => {
                let val = u32::from((self.regs[rs] as i32) < (imm_sext as i32));
                finish_write!(rt, val);
            }

            // SLTIU
            0x0B => {
                let val = u32::from(self.regs[rs] < imm_sext);
                finish_write!(rt, val);
            }

            // ANDI
            0x0C => {
                let val = self.regs[rs] & imm16;
                finish_write!(rt, val);
            }

            // ORI
            0x0D => {
                let val = self.regs[rs] | imm16;
                finish_write!(rt, val);
            }

            // XORI
            0x0E => {
                let val = self.regs[rs] ^ imm16;
                finish_write!(rt, val);
            }

            // LUI
            0x0F => {
                let val = imm16 << 16;
                finish_write!(rt, val);
            }

            // COP0 (0x10)
            0x10 => {
                if !self.cop0.cop0_usable() && !(rs == 0x00 && rd >= 16) {
                    finish_no_write!();
                    self.raise_exception(
                        Exception::CoprocessorUnusable,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                match rs {
                    // MFC0 (1-instruction load delay)
                    0x00 => match self.cop0.read(rd as u8) {
                        Some(val) => finish_load!(rt, val),
                        None => {
                            finish_no_write!();
                            self.raise_exception(
                                Exception::ReservedInstruction,
                                cur_pc,
                                in_delay,
                                was_taken,
                                0,
                            );
                        }
                    },
                    // MTC0
                    0x04 => {
                        let val = self.regs[rt];
                        self.cop0.write(rd as u8, val);
                        finish_no_write!();
                    }
                    // COP0 command (`bit 25 == 1`)
                    0x10..=0x1F => {
                        let funct = opcode & 0x3F;
                        if funct == 0x10 {
                            // RFE
                            self.cop0.rfe();
                            finish_no_write!();
                        } else {
                            finish_no_write!();
                            self.raise_exception(
                                Exception::ReservedInstruction,
                                cur_pc,
                                in_delay,
                                was_taken,
                                0,
                            );
                        }
                    }
                    _ => {
                        finish_no_write!();
                        self.raise_exception(
                            Exception::ReservedInstruction,
                            cur_pc,
                            in_delay,
                            was_taken,
                            0,
                        );
                    }
                }
            }

            // COP1 (0x11) and COP3 (0x13) - absent on PS1
            0x11 | 0x13 => {
                let cop_num = (primary & 3) as u8;
                finish_no_write!();
                self.raise_exception(
                    Exception::CoprocessorUnusable,
                    cur_pc,
                    in_delay,
                    was_taken,
                    cop_num,
                );
            }

            // COP2 (0x12 - GTE)
            0x12 => {
                if !self.cop0.cop2_usable() {
                    finish_no_write!();
                    self.raise_exception(
                        Exception::CoprocessorUnusable,
                        cur_pc,
                        in_delay,
                        was_taken,
                        2,
                    );
                    return;
                }
                if (opcode & (1 << 25)) != 0 {
                    let gte_cycles = bus.cop2_command(opcode);
                    if !FLAT_TEST && gte_cycles > 1 {
                        self.cycles = self.cycles.wrapping_add(u64::from(gte_cycles - 1));
                    }
                    finish_no_write!();
                } else {
                    match rs {
                        // MFC2 (load delay)
                        0x00 => {
                            let val = bus.cop2_read_data(rd as u8);
                            finish_load!(rt, val);
                        }
                        // CFC2 (load delay)
                        0x02 => {
                            let val = bus.cop2_read_ctrl(rd as u8);
                            finish_load!(rt, val);
                        }
                        // MTC2
                        0x04 => {
                            let val = self.regs[rt];
                            bus.cop2_write_data(rd as u8, val);
                            finish_no_write!();
                        }
                        // CTC2
                        0x06 => {
                            let val = self.regs[rt];
                            bus.cop2_write_ctrl(rd as u8, val);
                            finish_no_write!();
                        }
                        _ => {
                            finish_no_write!();
                            self.raise_exception(
                                Exception::ReservedInstruction,
                                cur_pc,
                                in_delay,
                                was_taken,
                                0,
                            );
                        }
                    }
                }
            }

            // LB
            0x20 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let val = self.data_read8::<B, FLAT_TEST>(bus, addr) as i8 as i32 as u32;
                finish_load!(rt, val);
            }

            // LH
            0x21 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if (addr & 1) != 0
                    || (!FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        ((opcode >> 26) & 3) as u8,
                    );
                    return;
                }
                let val = self.data_read16::<B, FLAT_TEST>(bus, addr) as i16 as i32 as u32;
                finish_load!(rt, val);
            }

            // LWL (merges into pending load of same register `rt`)
            0x22 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let cur_val = if pending_load.0 as usize == rt && rt != 0 {
                    pending_load.1
                } else {
                    self.regs[rt]
                };
                let aligned = addr & !3;
                let mem = self.data_read32::<B, FLAT_TEST>(bus, aligned);
                let merged = match addr & 3 {
                    0 => (cur_val & 0x00FF_FFFF) | (mem << 24),
                    1 => (cur_val & 0x0000_FFFF) | (mem << 16),
                    2 => (cur_val & 0x0000_00FF) | (mem << 8),
                    _ => mem,
                };
                finish_load!(rt, merged);
            }

            // LW
            0x23 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if (addr & 3) != 0
                    || (!FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        ((opcode >> 26) & 3) as u8,
                    );
                    return;
                }
                let val = self.data_read32::<B, FLAT_TEST>(bus, addr);
                finish_load!(rt, val);
            }

            // LBU
            0x24 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let val = u32::from(self.data_read8::<B, FLAT_TEST>(bus, addr));
                finish_load!(rt, val);
            }

            // LHU
            0x25 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if (addr & 1) != 0
                    || (!FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        ((opcode >> 26) & 3) as u8,
                    );
                    return;
                }
                let val = u32::from(self.data_read16::<B, FLAT_TEST>(bus, addr));
                finish_load!(rt, val);
            }

            // LWR (merges into pending load of same register `rt`)
            0x26 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let cur_val = if pending_load.0 as usize == rt && rt != 0 {
                    pending_load.1
                } else {
                    self.regs[rt]
                };
                let aligned = addr & !3;
                let mem = self.data_read32::<B, FLAT_TEST>(bus, aligned);
                let merged = match addr & 3 {
                    0 => mem,
                    1 => (cur_val & 0xFF00_0000) | (mem >> 8),
                    2 => (cur_val & 0xFFFF_0000) | (mem >> 16),
                    _ => (cur_val & 0xFFFF_FF00) | (mem >> 24),
                };
                finish_load!(rt, merged);
            }

            // SB
            0x28 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let val = self.regs[rt] as u8;
                self.data_write8::<B, FLAT_TEST>(bus, addr, val);
                finish_no_write!();
            }

            // SH
            0x29 => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if (addr & 1) != 0
                    || (!FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        ((opcode >> 26) & 3) as u8,
                    );
                    return;
                }
                let val = self.regs[rt] as u16;
                self.data_write16::<B, FLAT_TEST>(bus, addr, val);
                finish_no_write!();
            }

            // SWL
            0x2A => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let aligned = addr & !3;
                let cur_mem = self.data_read32::<B, FLAT_TEST>(bus, aligned);
                let reg_val = self.regs[rt];
                let merged = match addr & 3 {
                    0 => (cur_mem & 0xFFFF_FF00) | (reg_val >> 24),
                    1 => (cur_mem & 0xFFFF_0000) | (reg_val >> 16),
                    2 => (cur_mem & 0xFF00_0000) | (reg_val >> 8),
                    _ => reg_val,
                };
                self.data_write32::<B, FLAT_TEST>(bus, aligned, merged);
                finish_no_write!();
            }

            // SW
            0x2B => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if (addr & 3) != 0
                    || (!FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        ((opcode >> 26) & 3) as u8,
                    );
                    return;
                }
                let val = self.regs[rt];
                self.data_write32::<B, FLAT_TEST>(bus, addr, val);
                finish_no_write!();
            }

            // SWR
            0x2E => {
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST && self.cop0.in_user_mode() && addr >= 0x8000_0000 {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let aligned = addr & !3;
                let cur_mem = self.data_read32::<B, FLAT_TEST>(bus, aligned);
                let reg_val = self.regs[rt];
                let merged = match addr & 3 {
                    0 => reg_val,
                    1 => (cur_mem & 0x0000_00FF) | (reg_val << 8),
                    2 => (cur_mem & 0x0000_FFFF) | (reg_val << 16),
                    _ => (cur_mem & 0x00FF_FFFF) | (reg_val << 24),
                };
                self.data_write32::<B, FLAT_TEST>(bus, aligned, merged);
                finish_no_write!();
            }

            // LWC0, LWC1, LWC3 (not supported -> CpU)
            0x30 | 0x31 | 0x33 => {
                let cop_num = (primary & 3) as u8;
                finish_no_write!();
                self.raise_exception(
                    Exception::CoprocessorUnusable,
                    cur_pc,
                    in_delay,
                    was_taken,
                    cop_num,
                );
            }

            // LWC2 (load word directly into GTE data register `rt`)
            0x32 => {
                if !self.cop0.cop2_usable() {
                    finish_no_write!();
                    self.raise_exception(
                        Exception::CoprocessorUnusable,
                        cur_pc,
                        in_delay,
                        was_taken,
                        2,
                    );
                    return;
                }
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST
                    && ((addr & 3) != 0 || (self.cop0.in_user_mode() && addr >= 0x8000_0000))
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorLoad,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let val = self.data_read32::<B, FLAT_TEST>(bus, addr);
                bus.cop2_write_data(rt as u8, val);
                finish_no_write!();
            }

            // SWC0, SWC1, SWC3 (not supported -> CpU)
            0x38 | 0x39 | 0x3B => {
                let cop_num = (primary & 3) as u8;
                finish_no_write!();
                self.raise_exception(
                    Exception::CoprocessorUnusable,
                    cur_pc,
                    in_delay,
                    was_taken,
                    cop_num,
                );
            }

            // SWC2 (store GTE data register `rt` to memory)
            0x3A => {
                if !self.cop0.cop2_usable() {
                    finish_no_write!();
                    self.raise_exception(
                        Exception::CoprocessorUnusable,
                        cur_pc,
                        in_delay,
                        was_taken,
                        2,
                    );
                    return;
                }
                let addr = self.regs[rs].wrapping_add(imm_sext);
                if !FLAT_TEST
                    && ((addr & 3) != 0 || (self.cop0.in_user_mode() && addr >= 0x8000_0000))
                {
                    self.cop0.bad_vaddr = addr;
                    finish_no_write!();
                    self.raise_exception(
                        Exception::AddressErrorStore,
                        cur_pc,
                        in_delay,
                        was_taken,
                        0,
                    );
                    return;
                }
                let val = bus.cop2_read_data(rt as u8);
                self.data_write32::<B, FLAT_TEST>(bus, addr, val);
                finish_no_write!();
            }

            // All other primary opcodes trigger Reserved Instruction.
            _ => {
                finish_no_write!();
                self.raise_exception(
                    Exception::ReservedInstruction,
                    cur_pc,
                    in_delay,
                    was_taken,
                    0,
                );
            }
        }
    }

    #[inline(always)]
    fn commit_load_delay(&mut self) {
        if self.load_delay.0 != 0 {
            self.regs[self.load_delay.0 as usize] = self.load_delay.1;
            self.load_delay = (0, 0);
        }
    }

    #[inline(always)]
    fn data_read8<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32) -> u8 {
        if FLAT_TEST {
            return bus.read8(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() && is_cacheable(vaddr) {
            let (word, hit) = self.icache.isolated_read(phys & !3);
            if hit {
                self.cop0.sr |= SR_CM;
            } else {
                self.cop0.sr &= !SR_CM;
            }
            return (word >> ((phys & 3) * 8)) as u8;
        }
        if vaddr == 0xFFFE_0130 {
            return self.icache.control as u8;
        }
        if phys < 0x0080_0000 {
            self.cycles += 4;
        } else if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles += 2;
        }
        bus.read8(phys)
    }

    #[inline(always)]
    fn data_read16<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32) -> u16 {
        if FLAT_TEST {
            return bus.read16(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() && is_cacheable(vaddr) {
            let (word, hit) = self.icache.isolated_read(phys & !3);
            if hit {
                self.cop0.sr |= SR_CM;
            } else {
                self.cop0.sr &= !SR_CM;
            }
            return (word >> ((phys & 2) * 8)) as u16;
        }
        if vaddr == 0xFFFE_0130 {
            return self.icache.control as u16;
        }
        if phys < 0x0080_0000 {
            self.cycles += 4;
        } else if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles += 2;
        }
        bus.read16(phys)
    }

    #[inline(always)]
    fn data_read32<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32) -> u32 {
        if FLAT_TEST {
            return bus.read32(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() && is_cacheable(vaddr) {
            let (word, hit) = self.icache.isolated_read(phys);
            if hit {
                self.cop0.sr |= SR_CM;
            } else {
                self.cop0.sr &= !SR_CM;
            }
            return word;
        }
        if vaddr == 0xFFFE_0130 {
            return self.icache.control;
        }
        if phys < 0x0080_0000 {
            self.cycles += 4;
        } else if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles += 2;
        }
        bus.read32(phys)
    }

    #[inline(always)]
    fn data_write8<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32, val: u8) {
        if FLAT_TEST {
            bus.write8(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys & !3, u32::from(val));
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = (self.icache.control & !0xFF) | u32::from(val);
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
        }
        bus.write8(phys, val);
    }

    #[inline(always)]
    fn data_write16<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32, val: u16) {
        if FLAT_TEST {
            bus.write16(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys & !3, u32::from(val));
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = (self.icache.control & !0xFFFF) | u32::from(val);
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
        }
        bus.write16(phys, val);
    }

    #[inline(always)]
    fn data_write32<B: Bus, const FLAT_TEST: bool>(&mut self, bus: &mut B, vaddr: u32, val: u32) {
        if FLAT_TEST {
            bus.write32(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys, val);
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = val;
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
        }
        bus.write32(phys, val);
    }

    /// Enter a COP0 exception handler.
    #[inline]
    pub(crate) fn raise_exception(
        &mut self,
        exc: Exception,
        fault_pc: u32,
        in_delay: bool,
        was_taken: bool,
        cop_num: u8,
    ) {
        let vector = if (self.cop0.sr & crate::cop0::SR_BEV) != 0 {
            EXCEPTION_VECTOR_ROM
        } else {
            EXCEPTION_VECTOR_RAM
        };

        self.cop0.push_exception_mode();

        // Update Cause: preserve IP[7:0] (bits 8..=15), clear ExcCode/CE/BD/BT, then set new fields.
        let mut cause = self.cop0.cause & 0x0000_FF00;
        cause |= u32::from(exc as u8) << 2;
        cause |= u32::from(cop_num & 3) << 28;

        if in_delay {
            cause |= CAUSE_BD;
            self.cop0.epc = fault_pc.wrapping_sub(4);
            if was_taken {
                cause |= CAUSE_BT;
                self.cop0.tar = self.pc;
            }
        } else {
            self.cop0.epc = fault_pc;
        }
        self.cop0.cause = cause;

        self.pc = vector;
        self.next_pc = vector.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;
    }
}
