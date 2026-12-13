//! MIPS R3000A instruction decoder and executor.
//!
//! Implements the full MIPS I instruction set, branch and load delay slots
//! (including `LWL`/`LWR` delay-slot merging), COP0/COP2 transfers and commands,
//! multiply/divide stall timing, and exceptions.

use crate::cop0::{CAUSE_BD, CAUSE_BT, SR_CM};
use crate::decode::{DecodedInstr, op};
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

/// Packed loop flag bits carried in a single `u32` scalar register.
const FLAG_IN_DELAY: u32 = 1 << 0;
const FLAG_BRANCH_TAKEN: u32 = 1 << 1;
const FLAG_IRQ_READY: u32 = 1 << 2;
const FLAG_IRQ_DIRTY: u32 = 1 << 3;
const FLAG_SLOW: u32 = 1 << 4;
const FLAG_NO_CU2: u32 = 1 << 5;
const FLAG_DELAY_MASK: u32 = FLAG_IN_DELAY | FLAG_BRANCH_TAKEN;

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

/// Pack `(reg, val)` into a single 64-bit register (`reg == 0` means no pending load).
#[inline(always)]
const fn pack_load_delay(reg: u8, val: u32) -> u64 {
    if reg != 0 { ((reg as u64) << 32) | (val as u64) } else { 0 }
}

/// Extract `(reg, val)` from packed 64-bit load delay.
#[inline(always)]
const fn unpack_load_delay(packed: u64) -> (u8, u32) {
    let reg = (packed >> 32) as u8;
    if reg != 0 { (reg, packed as u32) } else { (0, 0) }
}

/// Deferred register writeback or load-delay update returned by `exec_decoded`.
enum StepWrite {
    None,
    /// Write `val` to GPR `dst` (caller guarantees `dst` is `1..=31`).
    Reg(u8, u32),
    /// Schedule a load-delay write to GPR `dst` (`0` means no destination write).
    Load(u8, u32),
}

impl Cpu {
    #[inline(always)]
    fn compute_slow_bit(&self, irq_ready: bool, irq_dirty: bool) -> u32 {
        let fast = !irq_ready
            && !irq_dirty
            && !self.cop0.in_user_mode()
            && !self.cop0.cache_isolated()
            && self.icache.enabled();
        if fast { 0 } else { FLAG_SLOW }
    }

    #[inline(always)]
    fn rebuild_flags(&self, delay_bits: u32, irq_ready: bool, irq_dirty: bool) -> u32 {
        let mut f = delay_bits & FLAG_DELAY_MASK;
        if irq_ready {
            f |= FLAG_IRQ_READY;
        }
        if irq_dirty {
            f |= FLAG_IRQ_DIRTY;
        }
        if !self.cop0.cop2_usable() {
            f |= FLAG_NO_CU2;
        }
        f | self.compute_slow_bit(irq_ready, irq_dirty)
    }

    /// Run instructions in a tight loop until `self.cycles >= target_cycle` or
    /// `self.cycles >= bus.next_event()`.
    #[inline]
    pub fn run_until<B: Bus>(&mut self, bus: &mut B, target_cycle: u64) {
        let mut limit = target_cycle.min(bus.next_event());
        if self.cycles >= limit {
            return;
        }

        // Sample IRQ line once on entry; refreshed only when MMIO/COP0/BIOS changes it.
        self.cop0.set_irq_pending(bus.irq_pending());
        let irq_ready = self.cop0.interrupt_ready();
        let init_delay = u32::from(self.in_delay_slot) | (u32::from(self.branch_taken) << 1);
        let mut flags = self.rebuild_flags(init_delay, irq_ready, false);

        let mut pc = self.pc;
        let mut next_pc = self.next_pc;
        let mut cycles = self.cycles;
        let mut load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);

        while cycles < limit {
            if (flags & FLAG_SLOW) == 0 && (pc & 3) == 0 && pc < 0xC000_0000 {
                // Fast multi-line loop: kernel mode, I-cache enabled, cache not isolated,
                // no pending IRQ, aligned PC in KUSEG/KSEG0/KSEG1. Keeps hot state in
                // locals across cache-line boundaries and KSEG1 BIOS execution with a
                // single inlined `exec_decoded` body.
                let mut b_pc = pc;
                let mut b_next_pc = next_pc;
                let mut b_cycles = cycles;
                let mut b_limit = limit;
                let mut b_load_delay = load_delay;
                let mut b_flags = flags;

                'fast: loop {
                    let (mut instr, line_dec, line_base_pc) = if b_pc < 0xA000_0000 {
                        let phys_pc = b_pc & 0x7FFF_FFFF;
                        let line_idx = ((phys_pc >> 4) & 0xFF) as usize;
                        let word_idx = ((phys_pc >> 2) & 3) as usize;
                        let tag = phys_pc & 0xFFFF_F000;
                        let line = &self.icache.lines[line_idx];
                        if line.tag == tag && line.valid == 0x0F {
                            (line.decoded[word_idx], line.decoded, b_pc & !0xF)
                        } else if line.tag == tag && (line.valid & (1u8 << word_idx)) != 0 {
                            let d = line.decoded[word_idx];
                            (d, [d; 4], 0xFFFF_FFFF)
                        } else {
                            let (d, cost) = self.icache.refill_decoded(phys_pc, bus);
                            if phys_pc >= 0x1F80_1000
                                && !(0x1FC0_0000..0x1FC8_0000).contains(&phys_pc)
                            {
                                b_cycles = b_cycles.wrapping_add(u64::from(cost));
                                b_limit = target_cycle.min(bus.next_event());
                                self.cop0.set_irq_pending(bus.irq_pending());
                                b_flags = self.rebuild_flags(
                                    b_flags,
                                    self.cop0.interrupt_ready(),
                                    false,
                                );
                                self.exec_one_cold(
                                    bus,
                                    target_cycle,
                                    d,
                                    b_pc,
                                    &mut b_pc,
                                    &mut b_next_pc,
                                    &mut b_cycles,
                                    &mut b_limit,
                                    &mut b_load_delay,
                                    &mut b_flags,
                                );
                                if b_cycles >= b_limit
                                    || (b_flags & FLAG_SLOW) != 0
                                    || (b_pc & 3) != 0
                                    || b_pc >= 0xC000_0000
                                {
                                    break 'fast;
                                }
                                continue 'fast;
                            }
                            let refilled = &self.icache.lines[line_idx];
                            // Add miss penalty minus the 1 cycle added inside the inner loop.
                            b_cycles = b_cycles.wrapping_add(u64::from(cost - 1));
                            if refilled.valid == 0x0F {
                                (d, refilled.decoded, b_pc & !0xF)
                            } else {
                                (d, [d; 4], 0xFFFF_FFFF)
                            }
                        }
                    } else {
                        // Uncached KSEG1 (BIOS ROM / uncached RAM): L2-cached decode, 4 cycles total.
                        let phys_pc = b_pc & 0x1FFF_FFFF;
                        let d = self.icache.fetch_uncached_decoded(phys_pc, bus);
                        b_cycles = b_cycles.wrapping_add(3);
                        if phys_pc >= 0x1F80_1000 && !(0x1FC0_0000..0x1FC8_0000).contains(&phys_pc)
                        {
                            b_limit = target_cycle.min(bus.next_event());
                            self.cop0.set_irq_pending(bus.irq_pending());
                            b_flags =
                                self.rebuild_flags(b_flags, self.cop0.interrupt_ready(), false);
                        }
                        (d, [d; 4], 0xFFFF_FFFF)
                    };

                    loop {
                        let cpc = b_pc;
                        b_cycles = b_cycles.wrapping_add(1);
                        self.exec_decoded::<B, false>(
                            bus,
                            target_cycle,
                            instr,
                            cpc,
                            &mut b_pc,
                            &mut b_next_pc,
                            &mut b_cycles,
                            &mut b_limit,
                            &mut b_load_delay,
                            &mut b_flags,
                        );
                        if b_cycles >= b_limit || (b_flags & FLAG_SLOW) != 0 {
                            break 'fast;
                        }
                        if ((b_pc ^ line_base_pc) & !0xC) != 0 {
                            if (b_pc & 3) != 0 || b_pc >= 0xC000_0000 {
                                break 'fast;
                            }
                            continue 'fast;
                        }
                        instr = line_dec[((b_pc >> 2) & 3) as usize];
                    }
                }

                pc = b_pc;
                next_pc = b_next_pc;
                cycles = b_cycles;
                limit = b_limit;
                load_delay = b_load_delay;
                flags = b_flags;
                continue;
            }

            let cur_pc = pc;

            self.pc = pc;
            self.next_pc = next_pc;
            self.cycles = cycles;
            self.in_delay_slot = (flags & FLAG_IN_DELAY) != 0;
            self.branch_taken = (flags & FLAG_BRANCH_TAKEN) != 0;
            self.load_delay = unpack_load_delay(load_delay);
            let mut out_limit = limit;
            let mut out_flags = flags;
            let fetched = self.fetch_slow(bus, target_cycle, &mut out_limit, &mut out_flags);
            pc = self.pc;
            next_pc = self.next_pc;
            cycles = self.cycles;
            load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);
            limit = out_limit;
            flags = out_flags;
            if let Some(d) = fetched {
                self.exec_one_cold(
                    bus,
                    target_cycle,
                    d,
                    cur_pc,
                    &mut pc,
                    &mut next_pc,
                    &mut cycles,
                    &mut limit,
                    &mut load_delay,
                    &mut flags,
                );
            }
        }

        self.pc = pc;
        self.next_pc = next_pc;
        self.cycles = cycles;
        self.in_delay_slot = (flags & FLAG_IN_DELAY) != 0;
        self.branch_taken = (flags & FLAG_BRANCH_TAKEN) != 0;
        self.load_delay = unpack_load_delay(load_delay);
    }

    /// Execute a single instruction (or take a pending hardware/software interrupt).
    #[inline]
    pub fn step<B: Bus>(&mut self, bus: &mut B) {
        // Sample external IRQ line into Cause.IP2 before instruction execution.
        self.cop0.set_irq_pending(bus.irq_pending());
        if self.cop0.interrupt_ready() {
            self.take_interrupt(bus);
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
        let (instr, fetch_cycles) = if is_cacheable(cur_pc) {
            self.icache.fetch_decoded(phys_pc, bus)
        } else {
            (DecodedInstr::decode(bus.fetch32(phys_pc)), 4)
        };

        let mut pc = self.pc;
        let mut next_pc = self.next_pc;
        let mut cycles = self.cycles.wrapping_add(u64::from(fetch_cycles));
        let mut limit = u64::MAX;
        let mut load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);
        let init_delay = u32::from(in_delay) | (u32::from(was_taken) << 1);
        let mut flags = self.rebuild_flags(init_delay, false, false);

        self.exec_decoded::<B, false>(
            bus,
            u64::MAX,
            instr,
            cur_pc,
            &mut pc,
            &mut next_pc,
            &mut cycles,
            &mut limit,
            &mut load_delay,
            &mut flags,
        );

        self.pc = pc;
        self.next_pc = next_pc;
        self.cycles = cycles;
        self.in_delay_slot = (flags & FLAG_IN_DELAY) != 0;
        self.branch_taken = (flags & FLAG_BRANCH_TAKEN) != 0;
        self.load_delay = unpack_load_delay(load_delay);
    }

    /// Execute one instruction in flat single-step test mode (no I-cache, no address
    /// translation/exceptions, no IRQ sampling, fixed 4-cycle step) for `SingleStepTests/r3000`.
    pub fn step_flat_test<B: Bus>(&mut self, bus: &mut B) {
        let cur_pc = self.pc;
        let opcode = bus.fetch32(cur_pc);
        let instr = DecodedInstr::decode(opcode);

        let mut pc = self.pc;
        let mut next_pc = self.next_pc;
        let mut cycles = self.cycles.wrapping_add(4);
        let mut limit = u64::MAX;
        let mut load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);
        let mut flags = u32::from(self.in_delay_slot)
            | (u32::from(self.branch_taken) << 1)
            | FLAG_SLOW
            | if self.cop0.cop2_usable() { 0 } else { FLAG_NO_CU2 };

        self.exec_decoded::<B, true>(
            bus,
            u64::MAX,
            instr,
            cur_pc,
            &mut pc,
            &mut next_pc,
            &mut cycles,
            &mut limit,
            &mut load_delay,
            &mut flags,
        );

        self.pc = pc;
        self.next_pc = next_pc;
        self.cycles = cycles;
        self.in_delay_slot = (flags & FLAG_IN_DELAY) != 0;
        self.branch_taken = (flags & FLAG_BRANCH_TAKEN) != 0;
        self.load_delay = unpack_load_delay(load_delay);
    }

    /// Cold instruction fetch path handling pending IRQs, alignment/user-mode traps,
    /// uncached BIOS/KSEG1 fetches, and disabled I-cache.
    #[cold]
    #[inline(never)]
    fn fetch_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> Option<DecodedInstr> {
        let delay_bits = *flags & FLAG_DELAY_MASK;
        let mut irq_ready = (*flags & FLAG_IRQ_READY) != 0;
        if (*flags & FLAG_IRQ_DIRTY) != 0 {
            self.cop0.set_irq_pending(bus.irq_pending());
            irq_ready = self.cop0.interrupt_ready();
            *flags = self.rebuild_flags(delay_bits, irq_ready, false);
        }

        if irq_ready {
            self.take_interrupt(bus);
            let new_irq_ready = self.cop0.interrupt_ready();
            *flags = self.rebuild_flags(0, new_irq_ready, false);
            return None;
        }

        let cur_pc = self.pc;
        let in_delay = self.in_delay_slot;
        let was_taken = self.branch_taken;

        if (cur_pc & 3) != 0 || (self.cop0.in_user_mode() && cur_pc >= 0x8000_0000) {
            self.cop0.bad_vaddr = cur_pc;
            self.commit_load_delay();
            self.raise_exception(Exception::AddressErrorLoad, cur_pc, in_delay, was_taken, 0);
            self.cycles = self.cycles.wrapping_add(1);
            let new_irq_ready = self.cop0.interrupt_ready();
            *flags = self.rebuild_flags(0, new_irq_ready, false);
            return None;
        }

        let phys_pc = virt_to_phys(cur_pc);
        let (instr, fetch_cycles) = if is_cacheable(cur_pc) {
            self.icache.fetch_decoded(phys_pc, bus)
        } else {
            (DecodedInstr::decode(bus.fetch32(phys_pc)), 4)
        };
        self.cycles = self.cycles.wrapping_add(u64::from(fetch_cycles));
        if phys_pc >= 0x1F80_1000 && !(0x1FC0_0000..0x1FC8_0000).contains(&phys_pc) {
            *limit = target_cycle.min(bus.next_event());
            *flags |= FLAG_IRQ_DIRTY | FLAG_SLOW;
        }
        Some(instr)
    }

    /// Take a pending hardware or software interrupt, preserving the PS1 GTE-at-IRQ quirk.
    #[cold]
    #[inline(never)]
    fn take_interrupt<B: Bus>(&mut self, bus: &mut B) {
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
    }

    /// Out-of-line single-instruction execution wrapper for cold/partial-line paths
    /// so `run_until` keeps exactly one inlined copy of `exec_decoded`.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_one_cold<B: Bus>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        instr: DecodedInstr,
        cur_pc: u32,
        pc: &mut u32,
        next_pc: &mut u32,
        cycles: &mut u64,
        limit: &mut u64,
        load_delay: &mut u64,
        flags: &mut u32,
    ) {
        self.exec_decoded::<B, false>(
            bus,
            target_cycle,
            instr,
            cur_pc,
            pc,
            next_pc,
            cycles,
            limit,
            load_delay,
            flags,
        );
    }

    /// Core pre-decoded instruction executor.
    ///
    /// `FLAT_TEST` is a compile-time constant so test-mode branches are completely
    /// eliminated in normal emulation builds.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn exec_decoded<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        instr: DecodedInstr,
        cur_pc: u32,
        pc: &mut u32,
        next_pc: &mut u32,
        cycles: &mut u64,
        limit: &mut u64,
        load_delay: &mut u64,
        flags: &mut u32,
    ) {
        // Advance PC pipeline before executing so branches overwrite `next_pc`.
        let next_seq = *next_pc;
        *pc = next_seq;
        *next_pc = next_seq.wrapping_add(4);
        let prev_delay = *flags & FLAG_DELAY_MASK;
        *flags &= !FLAG_DELAY_MASK;

        // Snapshot pending load from the previous instruction; it commits at the end of
        // this instruction (after source registers are read), unless cancelled by a write
        // or another load to the same destination register.
        let pending_load = *load_delay;
        *load_delay = 0;

        macro_rules! commit_pending_now {
            () => {{
                let preg = (pending_load >> 32) as usize;
                if preg != 0 {
                    self.regs[preg & 31] = pending_load as u32;
                }
            }};
        }

        macro_rules! trap_exception {
            ($exc:expr, $cop:expr) => {{
                commit_pending_now!();
                self.pc = *pc;
                self.next_pc = *next_pc;
                self.cycles = *cycles;
                self.in_delay_slot = false;
                self.branch_taken = false;
                self.load_delay = (0, 0);
                let mut out_flags = *flags;
                self.raise_exception_slow($exc, cur_pc, prev_delay, $cop, &mut out_flags);
                *pc = self.pc;
                *next_pc = self.next_pc;
                *flags = out_flags;
                return;
            }};
        }

        let outcome = match instr.op() {
            op::NOP => StepWrite::None,

            // Shifts
            op::SLL => StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] << instr.shamt()),
            op::SRL => StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] >> instr.shamt()),
            op::SRA => StepWrite::Reg(
                instr.rd_u8(),
                ((self.regs[instr.rt()] as i32) >> instr.shamt()) as u32,
            ),
            op::SLLV => {
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] << (self.regs[instr.rs()] & 31))
            }
            op::SRLV => {
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] >> (self.regs[instr.rs()] & 31))
            }
            op::SRAV => StepWrite::Reg(
                instr.rd_u8(),
                ((self.regs[instr.rt()] as i32) >> (self.regs[instr.rs()] & 31)) as u32,
            ),

            // Jumps & branches
            op::JR => {
                *next_pc = self.regs[instr.rs()];
                *flags |= FLAG_DELAY_MASK;
                StepWrite::None
            }
            op::JALR => {
                let target = self.regs[instr.rs()];
                let link = (*pc).wrapping_add(4);
                *next_pc = target;
                *flags |= FLAG_DELAY_MASK;
                let rd = instr.rd_u8();
                if rd != 0 { StepWrite::Reg(rd, link) } else { StepWrite::None }
            }
            op::BLTZ => {
                let taken = (self.regs[instr.rs()] as i32) < 0;
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }
            op::BGEZ => {
                let taken = (self.regs[instr.rs()] as i32) >= 0;
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }
            op::BLTZAL => {
                let taken = (self.regs[instr.rs()] as i32) < 0;
                let link = (*pc).wrapping_add(4);
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::Reg(31, link)
            }
            op::BGEZAL => {
                let taken = (self.regs[instr.rs()] as i32) >= 0;
                let link = (*pc).wrapping_add(4);
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::Reg(31, link)
            }
            op::J => {
                *next_pc = (*pc & 0xF000_0000) | instr.imm();
                *flags |= FLAG_DELAY_MASK;
                StepWrite::None
            }
            op::JAL => {
                let link = (*pc).wrapping_add(4);
                *next_pc = (*pc & 0xF000_0000) | instr.imm();
                *flags |= FLAG_DELAY_MASK;
                StepWrite::Reg(31, link)
            }
            op::BEQ => {
                let taken = self.regs[instr.rs()] == self.regs[instr.rt()];
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }
            op::BNE => {
                let taken = self.regs[instr.rs()] != self.regs[instr.rt()];
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }
            op::BLEZ => {
                let taken = (self.regs[instr.rs()] as i32) <= 0;
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }
            op::BGTZ => {
                let taken = (self.regs[instr.rs()] as i32) > 0;
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    *next_pc = (*pc).wrapping_add(instr.imm());
                }
                StepWrite::None
            }

            // HI/LO & multiply/divide
            op::MFHI => {
                if !FLAT_TEST && *cycles < self.mult_div_ready_cycle {
                    *cycles = self.mult_div_ready_cycle;
                }
                let rd = instr.rd_u8();
                if rd != 0 { StepWrite::Reg(rd, self.hi) } else { StepWrite::None }
            }
            op::MTHI => {
                self.hi = self.regs[instr.rs()];
                StepWrite::None
            }
            op::MFLO => {
                if !FLAT_TEST && *cycles < self.mult_div_ready_cycle {
                    *cycles = self.mult_div_ready_cycle;
                }
                let rd = instr.rd_u8();
                if rd != 0 { StepWrite::Reg(rd, self.lo) } else { StepWrite::None }
            }
            op::MTLO => {
                self.lo = self.regs[instr.rs()];
                StepWrite::None
            }
            op::MULT => {
                let rs_val = self.regs[instr.rs()];
                let a = rs_val as i32 as i64;
                let b = self.regs[instr.rt()] as i32 as i64;
                let prod = a.wrapping_mul(b) as u64;
                self.lo = prod as u32;
                self.hi = (prod >> 32) as u32;
                if !FLAT_TEST {
                    self.mult_div_ready_cycle =
                        (*cycles).wrapping_add(u64::from(mult_cycles(rs_val)));
                }
                StepWrite::None
            }
            op::MULTU => {
                let rs_val = self.regs[instr.rs()];
                let a = u64::from(rs_val);
                let b = u64::from(self.regs[instr.rt()]);
                let prod = a.wrapping_mul(b);
                self.lo = prod as u32;
                self.hi = (prod >> 32) as u32;
                if !FLAT_TEST {
                    self.mult_div_ready_cycle =
                        (*cycles).wrapping_add(u64::from(multu_cycles(rs_val)));
                }
                StepWrite::None
            }
            op::DIV => {
                let n = self.regs[instr.rs()] as i32;
                let d = self.regs[instr.rt()] as i32;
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
                    self.mult_div_ready_cycle = (*cycles).wrapping_add(36);
                }
                StepWrite::None
            }
            op::DIVU => {
                let n = self.regs[instr.rs()];
                let d = self.regs[instr.rt()];
                if let Some(q) = n.checked_div(d) {
                    self.lo = q;
                    self.hi = n % d;
                } else {
                    self.hi = n;
                    self.lo = 0xFFFF_FFFF;
                }
                if !FLAT_TEST {
                    self.mult_div_ready_cycle = (*cycles).wrapping_add(36);
                }
                StepWrite::None
            }

            // R-type ALU
            op::ADD => {
                match (self.regs[instr.rs()] as i32).checked_add(self.regs[instr.rt()] as i32) {
                    Some(sum) => {
                        let rd = instr.rd_u8();
                        if rd != 0 { StepWrite::Reg(rd, sum as u32) } else { StepWrite::None }
                    }
                    None => trap_exception!(Exception::Overflow, 0),
                }
            }
            op::ADDU => StepWrite::Reg(
                instr.rd_u8(),
                self.regs[instr.rs()].wrapping_add(self.regs[instr.rt()]),
            ),
            op::SUB => {
                match (self.regs[instr.rs()] as i32).checked_sub(self.regs[instr.rt()] as i32) {
                    Some(diff) => {
                        let rd = instr.rd_u8();
                        if rd != 0 { StepWrite::Reg(rd, diff as u32) } else { StepWrite::None }
                    }
                    None => trap_exception!(Exception::Overflow, 0),
                }
            }
            op::SUBU => StepWrite::Reg(
                instr.rd_u8(),
                self.regs[instr.rs()].wrapping_sub(self.regs[instr.rt()]),
            ),
            op::AND => StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] & self.regs[instr.rt()]),
            op::OR => StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] | self.regs[instr.rt()]),
            op::XOR => StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] ^ self.regs[instr.rt()]),
            op::NOR => {
                StepWrite::Reg(instr.rd_u8(), !(self.regs[instr.rs()] | self.regs[instr.rt()]))
            }
            op::SLT => StepWrite::Reg(
                instr.rd_u8(),
                u32::from((self.regs[instr.rs()] as i32) < (self.regs[instr.rt()] as i32)),
            ),
            op::SLTU => StepWrite::Reg(
                instr.rd_u8(),
                u32::from(self.regs[instr.rs()] < self.regs[instr.rt()]),
            ),

            // I-type ALU
            op::ADDI => match (self.regs[instr.rs()] as i32).checked_add(instr.imm() as i32) {
                Some(sum) => {
                    let rt = instr.rt_u8();
                    if rt != 0 { StepWrite::Reg(rt, sum as u32) } else { StepWrite::None }
                }
                None => trap_exception!(Exception::Overflow, 0),
            },
            op::ADDIU => {
                StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()].wrapping_add(instr.imm()))
            }
            op::SLTI => StepWrite::Reg(
                instr.rt_u8(),
                u32::from((self.regs[instr.rs()] as i32) < (instr.imm() as i32)),
            ),
            op::SLTIU => {
                StepWrite::Reg(instr.rt_u8(), u32::from(self.regs[instr.rs()] < instr.imm()))
            }
            op::ANDI => StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] & instr.imm()),
            op::ORI => StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] | instr.imm()),
            op::XORI => StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] ^ instr.imm()),
            op::LUI => StepWrite::Reg(instr.rt_u8(), instr.imm()),

            // Loads
            op::LB => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 0);
                }
                let val =
                    self.read8_exec::<B, FLAT_TEST>(bus, target_cycle, addr, cycles, limit, flags)
                        as i8 as i32 as u32;
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::LH => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if (addr & 1) != 0
                    || (!FLAT_TEST
                        && (*flags & FLAG_SLOW) != 0
                        && self.cop0.in_user_mode()
                        && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 1);
                }
                let val =
                    self.read16_exec::<B, FLAT_TEST>(bus, target_cycle, addr, cycles, limit, flags)
                        as i16 as i32 as u32;
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::LWL => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 0);
                }
                let rt_u8 = instr.rt_u8();
                let cur_val = if (pending_load >> 32) as u8 == rt_u8 && rt_u8 != 0 {
                    pending_load as u32
                } else {
                    self.regs[rt_u8 as usize]
                };
                let aligned = addr & !3;
                let mem = self.read32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    cycles,
                    limit,
                    flags,
                );
                let merged = match addr & 3 {
                    0 => (cur_val & 0x00FF_FFFF) | (mem << 24),
                    1 => (cur_val & 0x0000_FFFF) | (mem << 16),
                    2 => (cur_val & 0x0000_00FF) | (mem << 8),
                    _ => mem,
                };
                StepWrite::Load(rt_u8, merged)
            }
            op::LW => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if (addr & 3) != 0
                    || (!FLAT_TEST
                        && (*flags & FLAG_SLOW) != 0
                        && self.cop0.in_user_mode()
                        && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 3);
                }
                let val =
                    self.read32_exec::<B, FLAT_TEST>(bus, target_cycle, addr, cycles, limit, flags);
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::LBU => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 0);
                }
                let val = u32::from(self.read8_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    cycles,
                    limit,
                    flags,
                ));
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::LHU => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if (addr & 1) != 0
                    || (!FLAT_TEST
                        && (*flags & FLAG_SLOW) != 0
                        && self.cop0.in_user_mode()
                        && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 1);
                }
                let val = u32::from(self.read16_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    cycles,
                    limit,
                    flags,
                ));
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::LWR => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 0);
                }
                let rt_u8 = instr.rt_u8();
                let cur_val = if (pending_load >> 32) as u8 == rt_u8 && rt_u8 != 0 {
                    pending_load as u32
                } else {
                    self.regs[rt_u8 as usize]
                };
                let aligned = addr & !3;
                let mem = self.read32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    cycles,
                    limit,
                    flags,
                );
                let merged = match addr & 3 {
                    0 => mem,
                    1 => (cur_val & 0xFF00_0000) | (mem >> 8),
                    2 => (cur_val & 0xFFFF_0000) | (mem >> 16),
                    _ => (cur_val & 0xFFFF_FF00) | (mem >> 24),
                };
                StepWrite::Load(rt_u8, merged)
            }

            // Stores
            op::SB => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 0);
                }
                let val = self.regs[instr.rt()] as u8;
                self.write8_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    val,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }
            op::SH => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if (addr & 1) != 0
                    || (!FLAT_TEST
                        && (*flags & FLAG_SLOW) != 0
                        && self.cop0.in_user_mode()
                        && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 1);
                }
                let val = self.regs[instr.rt()] as u16;
                self.write16_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    val,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }
            op::SWL => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 0);
                }
                let aligned = addr & !3;
                let cur_mem = self.read32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    cycles,
                    limit,
                    flags,
                );
                let reg_val = self.regs[instr.rt()];
                let merged = match addr & 3 {
                    0 => (cur_mem & 0xFFFF_FF00) | (reg_val >> 24),
                    1 => (cur_mem & 0xFFFF_0000) | (reg_val >> 16),
                    2 => (cur_mem & 0xFF00_0000) | (reg_val >> 8),
                    _ => reg_val,
                };
                self.write32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    merged,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }
            op::SW => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if (addr & 3) != 0
                    || (!FLAT_TEST
                        && (*flags & FLAG_SLOW) != 0
                        && self.cop0.in_user_mode()
                        && addr >= 0x8000_0000)
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 3);
                }
                let val = self.regs[instr.rt()];
                self.write32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    val,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }
            op::SWR => {
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && (*flags & FLAG_SLOW) != 0
                    && self.cop0.in_user_mode()
                    && addr >= 0x8000_0000
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 0);
                }
                let aligned = addr & !3;
                let cur_mem = self.read32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    cycles,
                    limit,
                    flags,
                );
                let reg_val = self.regs[instr.rt()];
                let merged = match addr & 3 {
                    0 => reg_val,
                    1 => (cur_mem & 0x0000_00FF) | (reg_val << 8),
                    2 => (cur_mem & 0x0000_FFFF) | (reg_val << 16),
                    _ => (cur_mem & 0x00FF_FFFF) | (reg_val << 24),
                };
                self.write32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    aligned,
                    merged,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }

            // System & COP0
            op::SYSCALL => trap_exception!(Exception::Syscall, 0),
            op::BREAK => {
                commit_pending_now!();
                if !FLAT_TEST && (0xBFC0_0000..0xBFC8_0000).contains(&cur_pc) {
                    self.pc = *pc;
                    self.next_pc = *next_pc;
                    self.cycles = *cycles;
                    self.in_delay_slot = false;
                    self.branch_taken = false;
                    self.load_delay = (0, 0);
                    let mut out_limit = *limit;
                    let mut out_flags = *flags;
                    if self.try_bios_trap_slow(
                        bus,
                        target_cycle,
                        instr.imm(),
                        &mut out_limit,
                        &mut out_flags,
                    ) {
                        *pc = self.pc;
                        *next_pc = self.next_pc;
                        *cycles = self.cycles;
                        *load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);
                        *limit = out_limit;
                        *flags = out_flags;
                        return;
                    }
                }
                self.pc = *pc;
                self.next_pc = *next_pc;
                self.cycles = *cycles;
                self.in_delay_slot = false;
                self.branch_taken = false;
                self.load_delay = (0, 0);
                let mut out_flags = *flags;
                self.raise_exception_slow(
                    Exception::Breakpoint,
                    cur_pc,
                    prev_delay,
                    0,
                    &mut out_flags,
                );
                *pc = self.pc;
                *next_pc = self.next_pc;
                *flags = out_flags;
                return;
            }
            op::MFC0 => {
                let rd = instr.rd_u8();
                if !self.cop0.cop0_usable() && rd < 16 {
                    trap_exception!(Exception::CoprocessorUnusable, 0);
                }
                match self.cop0.read(rd) {
                    Some(val) => StepWrite::Load(instr.rt_u8(), val),
                    None => trap_exception!(Exception::ReservedInstruction, 0),
                }
            }
            op::MTC0 => {
                if !self.cop0.cop0_usable() {
                    trap_exception!(Exception::CoprocessorUnusable, 0);
                }
                let val = self.regs[instr.rt()];
                self.cop0.write(instr.rd_u8(), val);
                if !FLAT_TEST {
                    let irq_ready = self.cop0.interrupt_ready();
                    let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
                    *flags = self.rebuild_flags(*flags, irq_ready, irq_dirty);
                }
                StepWrite::None
            }
            op::RFE => {
                if !self.cop0.cop0_usable() {
                    trap_exception!(Exception::CoprocessorUnusable, 0);
                }
                self.cop0.rfe();
                if !FLAT_TEST {
                    let irq_ready = self.cop0.interrupt_ready();
                    let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
                    *flags = self.rebuild_flags(*flags, irq_ready, irq_dirty);
                }
                StepWrite::None
            }
            op::COP0_RESERVED => {
                if !self.cop0.cop0_usable() {
                    trap_exception!(Exception::CoprocessorUnusable, 0);
                }
                trap_exception!(Exception::ReservedInstruction, 0);
            }

            // COP2 (GTE)
            op::COP2_CMD => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let gte_cycles = bus.cop2_command(instr.imm());
                if !FLAT_TEST && gte_cycles > 1 {
                    *cycles = (*cycles).wrapping_add(u64::from(gte_cycles - 1));
                }
                StepWrite::None
            }
            op::MFC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let val = bus.cop2_read_data(instr.rd_u8());
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::CFC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let val = bus.cop2_read_ctrl(instr.rd_u8());
                StepWrite::Load(instr.rt_u8(), val)
            }
            op::MTC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let val = self.regs[instr.rt()];
                bus.cop2_write_data(instr.rd_u8(), val);
                StepWrite::None
            }
            op::CTC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let val = self.regs[instr.rt()];
                bus.cop2_write_ctrl(instr.rd_u8(), val);
                StepWrite::None
            }
            op::COP2_RESERVED => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                trap_exception!(Exception::ReservedInstruction, 0);
            }
            op::LWC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && ((addr & 3) != 0
                        || ((*flags & FLAG_SLOW) != 0
                            && self.cop0.in_user_mode()
                            && addr >= 0x8000_0000))
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorLoad, 0);
                }
                let val =
                    self.read32_exec::<B, FLAT_TEST>(bus, target_cycle, addr, cycles, limit, flags);
                bus.cop2_write_data(instr.rt_u8(), val);
                StepWrite::None
            }
            op::SWC2 => {
                if (*flags & FLAG_NO_CU2) != 0 {
                    trap_exception!(Exception::CoprocessorUnusable, 2);
                }
                let addr = self.regs[instr.rs()].wrapping_add(instr.imm());
                if !FLAT_TEST
                    && ((addr & 3) != 0
                        || ((*flags & FLAG_SLOW) != 0
                            && self.cop0.in_user_mode()
                            && addr >= 0x8000_0000))
                {
                    self.cop0.bad_vaddr = addr;
                    trap_exception!(Exception::AddressErrorStore, 0);
                }
                let val = bus.cop2_read_data(instr.rt_u8());
                self.write32_exec::<B, FLAT_TEST>(
                    bus,
                    target_cycle,
                    addr,
                    val,
                    cycles,
                    limit,
                    flags,
                );
                StepWrite::None
            }

            op::COP_UNUSABLE => trap_exception!(Exception::CoprocessorUnusable, instr.rd_u8()),
            _ => trap_exception!(Exception::ReservedInstruction, 0),
        };

        // Shared writeback / load-delay epilogue keeps the match arms tiny.
        // Testing `pending_load != 0` directly avoids a 32-bit shift on the ~85% non-load path.
        match outcome {
            StepWrite::Reg(dst, val) => {
                if pending_load != 0 {
                    self.regs[((pending_load >> 32) & 31) as usize] = pending_load as u32;
                }
                self.regs[(dst & 31) as usize] = val;
            }
            StepWrite::None => {
                if pending_load != 0 {
                    self.regs[((pending_load >> 32) & 31) as usize] = pending_load as u32;
                }
            }
            StepWrite::Load(dst, val) => {
                if pending_load != 0 {
                    let preg = (pending_load >> 32) as u8;
                    if preg != dst {
                        self.regs[(preg & 31) as usize] = pending_load as u32;
                    }
                }
                if dst != 0 {
                    *load_delay = pack_load_delay(dst, val);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn try_bios_trap_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        code: u32,
        limit: &mut u64,
        flags: &mut u32,
    ) -> bool {
        if bus.on_bios_trap(self, code) {
            let delay_bits = u32::from(self.in_delay_slot) | (u32::from(self.branch_taken) << 1);
            *limit = target_cycle.min(bus.next_event());
            self.cop0.set_irq_pending(bus.irq_pending());
            *flags = self.rebuild_flags(delay_bits, self.cop0.interrupt_ready(), false);
            return true;
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn raise_exception_slow(
        &mut self,
        exc: Exception,
        fault_pc: u32,
        prev_delay: u32,
        cop_num: u8,
        flags: &mut u32,
    ) {
        self.raise_exception(
            exc,
            fault_pc,
            (prev_delay & FLAG_IN_DELAY) != 0,
            (prev_delay & FLAG_BRANCH_TAKEN) != 0,
            cop_num,
        );
        let irq_ready = self.cop0.interrupt_ready();
        let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
        *flags = self.rebuild_flags(0, irq_ready, irq_dirty);
    }

    #[inline(always)]
    fn commit_load_delay(&mut self) {
        if self.load_delay.0 != 0 {
            self.regs[(self.load_delay.0 & 31) as usize] = self.load_delay.1;
            self.load_delay = (0, 0);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn read8_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u8 {
        if FLAT_TEST {
            return bus.read8(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                *cycles = (*cycles).wrapping_add(4);
                return bus.ram_read8(phys);
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                return bus.scratchpad_read8(phys);
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        let val =
            self.data_read8_slow(bus, vaddr, phys, target_cycle, &mut out_limit, &mut out_flags);
        *cycles = self.cycles;
        *limit = out_limit;
        *flags = out_flags;
        val
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn read16_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u16 {
        if FLAT_TEST {
            return bus.read16(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                *cycles = (*cycles).wrapping_add(4);
                return bus.ram_read16(phys);
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                return bus.scratchpad_read16(phys);
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        let val =
            self.data_read16_slow(bus, vaddr, phys, target_cycle, &mut out_limit, &mut out_flags);
        *cycles = self.cycles;
        *limit = out_limit;
        *flags = out_flags;
        val
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn read32_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u32 {
        if FLAT_TEST {
            return bus.read32(vaddr);
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                *cycles = (*cycles).wrapping_add(4);
                return bus.ram_read32(phys);
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                return bus.scratchpad_read32(phys);
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        let val =
            self.data_read32_slow(bus, vaddr, phys, target_cycle, &mut out_limit, &mut out_flags);
        *cycles = self.cycles;
        *limit = out_limit;
        *flags = out_flags;
        val
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write8_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        val: u8,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if FLAT_TEST {
            bus.write8(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                bus.ram_write8(phys, val);
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                bus.scratchpad_write8(phys, val);
                return;
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        self.data_write8_slow(bus, vaddr, phys, val, target_cycle, &mut out_limit, &mut out_flags);
        *limit = out_limit;
        *flags = out_flags;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write16_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        val: u16,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if FLAT_TEST {
            bus.write16(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                bus.ram_write16(phys, val);
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                bus.scratchpad_write16(phys, val);
                return;
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        self.data_write16_slow(bus, vaddr, phys, val, target_cycle, &mut out_limit, &mut out_flags);
        *limit = out_limit;
        *flags = out_flags;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn write32_exec<B: Bus, const FLAT_TEST: bool>(
        &mut self,
        bus: &mut B,
        target_cycle: u64,
        vaddr: u32,
        val: u32,
        cycles: &mut u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if FLAT_TEST {
            bus.write32(vaddr, val);
            return;
        }
        let phys = virt_to_phys(vaddr);
        if (*flags & FLAG_SLOW) == 0 {
            if phys < 0x0080_0000 {
                bus.ram_write32(phys, val);
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                bus.scratchpad_write32(phys, val);
                return;
            }
        }
        self.cycles = *cycles;
        let mut out_limit = *limit;
        let mut out_flags = *flags;
        self.data_write32_slow(bus, vaddr, phys, val, target_cycle, &mut out_limit, &mut out_flags);
        *limit = out_limit;
        *flags = out_flags;
    }

    #[cold]
    #[inline(never)]
    fn data_read8_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u8 {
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
            self.cycles = self.cycles.wrapping_add(4);
            return bus.read8(phys);
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles = self.cycles.wrapping_add(2);
            let val = bus.read8(phys);
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                *limit = target_cycle.min(bus.next_event());
                self.cop0.set_irq_pending(bus.irq_pending());
                *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            }
            return val;
        }
        bus.read8(phys)
    }

    #[cold]
    #[inline(never)]
    fn data_read16_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u16 {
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
            self.cycles = self.cycles.wrapping_add(4);
            return bus.read16(phys);
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles = self.cycles.wrapping_add(2);
            let val = bus.read16(phys);
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                *limit = target_cycle.min(bus.next_event());
                self.cop0.set_irq_pending(bus.irq_pending());
                *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            }
            return val;
        }
        bus.read16(phys)
    }

    #[cold]
    #[inline(never)]
    fn data_read32_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) -> u32 {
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
            self.cycles = self.cycles.wrapping_add(4);
            return bus.read32(phys);
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            self.cycles = self.cycles.wrapping_add(2);
            let val = bus.read32(phys);
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                *limit = target_cycle.min(bus.next_event());
                self.cop0.set_irq_pending(bus.irq_pending());
                *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            }
            return val;
        }
        bus.read32(phys)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn data_write8_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        val: u8,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys & !3, u32::from(val));
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = (self.icache.control & !0xFF) | u32::from(val);
            let irq_ready = (*flags & FLAG_IRQ_READY) != 0;
            let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
            *flags = self.rebuild_flags(*flags, irq_ready, irq_dirty);
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            bus.write8(phys, val);
            *limit = target_cycle.min(bus.next_event());
            self.cop0.set_irq_pending(bus.irq_pending());
            *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            return;
        }
        bus.write8(phys, val);
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn data_write16_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        val: u16,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys & !3, u32::from(val));
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = (self.icache.control & !0xFFFF) | u32::from(val);
            let irq_ready = (*flags & FLAG_IRQ_READY) != 0;
            let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
            *flags = self.rebuild_flags(*flags, irq_ready, irq_dirty);
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            bus.write16(phys, val);
            *limit = target_cycle.min(bus.next_event());
            self.cop0.set_irq_pending(bus.irq_pending());
            *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            return;
        }
        bus.write16(phys, val);
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn data_write32_slow<B: Bus>(
        &mut self,
        bus: &mut B,
        vaddr: u32,
        phys: u32,
        val: u32,
        target_cycle: u64,
        limit: &mut u64,
        flags: &mut u32,
    ) {
        if self.cop0.cache_isolated() {
            self.icache.isolated_write(phys, val);
            return;
        }
        if vaddr == 0xFFFE_0130 {
            self.icache.control = val;
            let irq_ready = (*flags & FLAG_IRQ_READY) != 0;
            let irq_dirty = (*flags & FLAG_IRQ_DIRTY) != 0;
            *flags = self.rebuild_flags(*flags, irq_ready, irq_dirty);
            return;
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(self.cycles);
            bus.write32(phys, val);
            *limit = target_cycle.min(bus.next_event());
            self.cop0.set_irq_pending(bus.irq_pending());
            *flags = self.rebuild_flags(*flags, self.cop0.interrupt_ready(), false);
            return;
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
