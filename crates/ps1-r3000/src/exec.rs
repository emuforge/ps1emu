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

/// Optional shadow-register operation tracked only when `CPU_HOOK == true`.
#[derive(Clone, Copy)]
enum CpuShadowOp {
    None,
    Move(u8),
    ShiftLeft(u8, u8),
    ShiftRightArith(u8, u8),
    ShiftRightLog(u8, u8),
    FlagOp(u8, u8),
    AddOp(u8, u8),
    LoadMfc2(u8),
    LoadWord(u32),
    LoadHalf(u32),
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
        if bus.cpu_shadow_tracking_enabled() {
            self.run_until_inner::<B, true>(bus, target_cycle);
        } else {
            self.run_until_inner::<B, false>(bus, target_cycle);
        }
    }

    #[inline]
    fn run_until_inner<B: Bus, const CPU_HOOK: bool>(&mut self, bus: &mut B, target_cycle: u64) {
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
                            self.last_non_idle_br_pc = 0;
                            if phys_pc >= 0x1F80_1000
                                && !(0x1FC0_0000..0x1FC8_0000).contains(&phys_pc)
                            {
                                b_cycles = b_cycles.wrapping_add(u64::from(cost));
                                b_limit = target_cycle.min(bus.next_event());
                                self.cop0.set_irq_pending(bus.irq_pending());
                                b_flags =
                                    self.rebuild_flags(b_flags, self.cop0.interrupt_ready(), false);
                                self.exec_one_cold::<B, CPU_HOOK>(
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
                        self.exec_decoded::<B, false, CPU_HOOK>(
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
                self.exec_one_cold::<B, CPU_HOOK>(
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
            let preg = self.load_delay.0;
            self.commit_load_delay();
            if preg != 0 && bus.cpu_shadow_tracking_enabled() {
                bus.on_cpu_commit_load_delay(preg);
            }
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
        let mut limit = 0u64;
        let mut load_delay = pack_load_delay(self.load_delay.0, self.load_delay.1);
        let init_delay = u32::from(in_delay) | (u32::from(was_taken) << 1);
        let mut flags = self.rebuild_flags(init_delay, false, false);

        if bus.cpu_shadow_tracking_enabled() {
            self.exec_decoded::<B, false, true>(
                bus,
                0,
                instr,
                cur_pc,
                &mut pc,
                &mut next_pc,
                &mut cycles,
                &mut limit,
                &mut load_delay,
                &mut flags,
            );
        } else {
            self.exec_decoded::<B, false, false>(
                bus,
                0,
                instr,
                cur_pc,
                &mut pc,
                &mut next_pc,
                &mut cycles,
                &mut limit,
                &mut load_delay,
                &mut flags,
            );
        }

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

        self.exec_decoded::<B, true, false>(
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
            let preg = self.load_delay.0;
            self.commit_load_delay();
            if preg != 0 && bus.cpu_shadow_tracking_enabled() {
                bus.on_cpu_commit_load_delay(preg);
            }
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
        let preg = self.load_delay.0;
        self.commit_load_delay();
        if preg != 0 && bus.cpu_shadow_tracking_enabled() {
            bus.on_cpu_commit_load_delay(preg);
        }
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
    fn exec_one_cold<B: Bus, const CPU_HOOK: bool>(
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
        self.exec_decoded::<B, false, CPU_HOOK>(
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
    /// `FLAT_TEST` and `CPU_HOOK` are compile-time constants so test-mode and
    /// shadow-tracking branches are completely eliminated on the default hot path.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn exec_decoded<B: Bus, const FLAT_TEST: bool, const CPU_HOOK: bool>(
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
        let mut shadow_op = CpuShadowOp::None;

        macro_rules! commit_pending_now {
            () => {{
                let preg = (pending_load >> 32) as usize;
                if preg != 0 {
                    self.regs[preg & 31] = pending_load as u32;
                    if CPU_HOOK {
                        bus.on_cpu_commit_load_delay(preg as u8);
                    }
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
            op::SLL => {
                if CPU_HOOK {
                    let sh = instr.shamt();
                    if sh == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rt_u8());
                    } else {
                        shadow_op = CpuShadowOp::ShiftLeft(instr.rt_u8(), sh as u8);
                    }
                }
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] << instr.shamt())
            }
            op::SRL => {
                if CPU_HOOK {
                    let sh = instr.shamt();
                    if sh == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rt_u8());
                    } else {
                        shadow_op = CpuShadowOp::ShiftRightLog(instr.rt_u8(), sh as u8);
                    }
                }
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rt()] >> instr.shamt())
            }
            op::SRA => {
                if CPU_HOOK {
                    let sh = instr.shamt();
                    if sh == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rt_u8());
                    } else {
                        shadow_op = CpuShadowOp::ShiftRightArith(instr.rt_u8(), sh as u8);
                    }
                }
                StepWrite::Reg(
                    instr.rd_u8(),
                    ((self.regs[instr.rt()] as i32) >> instr.shamt()) as u32,
                )
            }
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
                    let target = (*pc).wrapping_add(instr.imm());
                    *next_pc = target;
                    if !FLAT_TEST
                        && !CPU_HOOK
                        && instr.is_idle_candidate()
                        && prev_delay == 0
                        && cur_pc != self.last_non_idle_br_pc
                        && (*flags & FLAG_SLOW) == 0
                        && (*cycles).wrapping_add(16) < *limit
                    {
                        commit_pending_now!();
                        self.try_skip_idle_loop(bus, cur_pc, target, cycles, *limit);
                        return;
                    }
                }
                StepWrite::None
            }
            op::BNE => {
                let taken = self.regs[instr.rs()] != self.regs[instr.rt()];
                *flags |= FLAG_IN_DELAY | (u32::from(taken) << 1);
                if taken {
                    let target = (*pc).wrapping_add(instr.imm());
                    *next_pc = target;
                    if !FLAT_TEST
                        && !CPU_HOOK
                        && instr.is_idle_candidate()
                        && prev_delay == 0
                        && cur_pc != self.last_non_idle_br_pc
                        && (*flags & FLAG_SLOW) == 0
                        && (*cycles).wrapping_add(16) < *limit
                    {
                        commit_pending_now!();
                        self.try_skip_idle_loop(bus, cur_pc, target, cycles, *limit);
                        return;
                    }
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
                        if CPU_HOOK {
                            if instr.rt_u8() == 0 {
                                shadow_op = CpuShadowOp::Move(instr.rs_u8());
                            } else if instr.rs_u8() == 0 {
                                shadow_op = CpuShadowOp::Move(instr.rt_u8());
                            } else {
                                shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), instr.rt_u8());
                            }
                        }
                        if rd != 0 { StepWrite::Reg(rd, sum as u32) } else { StepWrite::None }
                    }
                    None => trap_exception!(Exception::Overflow, 0),
                }
            }
            op::ADDU => {
                if CPU_HOOK {
                    if instr.rt_u8() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else if instr.rs_u8() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rt_u8());
                    } else {
                        shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), instr.rt_u8());
                    }
                }
                StepWrite::Reg(
                    instr.rd_u8(),
                    self.regs[instr.rs()].wrapping_add(self.regs[instr.rt()]),
                )
            }
            op::SUB => {
                match (self.regs[instr.rs()] as i32).checked_sub(self.regs[instr.rt()] as i32) {
                    Some(diff) => {
                        let rd = instr.rd_u8();
                        if CPU_HOOK {
                            if instr.rt_u8() == 0 {
                                shadow_op = CpuShadowOp::Move(instr.rs_u8());
                            } else {
                                shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), instr.rt_u8());
                            }
                        }
                        if rd != 0 { StepWrite::Reg(rd, diff as u32) } else { StepWrite::None }
                    }
                    None => trap_exception!(Exception::Overflow, 0),
                }
            }
            op::SUBU => {
                if CPU_HOOK {
                    if instr.rt_u8() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else {
                        shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), instr.rt_u8());
                    }
                }
                StepWrite::Reg(
                    instr.rd_u8(),
                    self.regs[instr.rs()].wrapping_sub(self.regs[instr.rt()]),
                )
            }
            op::AND => {
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), instr.rt_u8());
                }
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] & self.regs[instr.rt()])
            }
            op::OR => {
                if CPU_HOOK {
                    if instr.rt_u8() == 0 || instr.rs_u8() == instr.rt_u8() {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else if instr.rs_u8() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rt_u8());
                    } else {
                        shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), instr.rt_u8());
                    }
                }
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] | self.regs[instr.rt()])
            }
            op::XOR => {
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), instr.rt_u8());
                }
                StepWrite::Reg(instr.rd_u8(), self.regs[instr.rs()] ^ self.regs[instr.rt()])
            }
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
                    if CPU_HOOK {
                        if instr.imm() == 0 {
                            shadow_op = CpuShadowOp::Move(instr.rs_u8());
                        } else {
                            shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), 0);
                        }
                    }
                    if rt != 0 { StepWrite::Reg(rt, sum as u32) } else { StepWrite::None }
                }
                None => trap_exception!(Exception::Overflow, 0),
            },
            op::ADDIU => {
                if CPU_HOOK {
                    if instr.imm() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else {
                        shadow_op = CpuShadowOp::AddOp(instr.rs_u8(), 0);
                    }
                }
                StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()].wrapping_add(instr.imm()))
            }
            op::SLTI => StepWrite::Reg(
                instr.rt_u8(),
                u32::from((self.regs[instr.rs()] as i32) < (instr.imm() as i32)),
            ),
            op::SLTIU => {
                StepWrite::Reg(instr.rt_u8(), u32::from(self.regs[instr.rs()] < instr.imm()))
            }
            op::ANDI => {
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), 0);
                }
                StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] & instr.imm())
            }
            op::ORI => {
                if CPU_HOOK {
                    if instr.imm() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else {
                        shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), 0);
                    }
                }
                StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] | instr.imm())
            }
            op::XORI => {
                if CPU_HOOK {
                    if instr.imm() == 0 {
                        shadow_op = CpuShadowOp::Move(instr.rs_u8());
                    } else {
                        shadow_op = CpuShadowOp::FlagOp(instr.rs_u8(), 0);
                    }
                }
                StepWrite::Reg(instr.rt_u8(), self.regs[instr.rs()] ^ instr.imm())
            }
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
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::LoadHalf(virt_to_phys(addr));
                }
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
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::LoadWord(virt_to_phys(addr));
                }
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
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::LoadHalf(virt_to_phys(addr));
                }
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
                if CPU_HOOK {
                    bus.on_cpu_sh(instr.rt_u8(), virt_to_phys(addr), u32::from(val));
                }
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
                if CPU_HOOK {
                    let phys = virt_to_phys(addr);
                    if phys == 0x1F80_1810 {
                        bus.on_cpu_sw(instr.rt_u8(), phys, val);
                        self.write32_exec::<B, FLAT_TEST>(
                            bus,
                            target_cycle,
                            addr,
                            val,
                            cycles,
                            limit,
                            flags,
                        );
                    } else {
                        self.write32_exec::<B, FLAT_TEST>(
                            bus,
                            target_cycle,
                            addr,
                            val,
                            cycles,
                            limit,
                            flags,
                        );
                        bus.on_cpu_sw(instr.rt_u8(), phys, val);
                    }
                } else {
                    self.write32_exec::<B, FLAT_TEST>(
                        bus,
                        target_cycle,
                        addr,
                        val,
                        cycles,
                        limit,
                        flags,
                    );
                }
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
                let gte_reg = instr.rd_u8();
                let val = bus.cop2_read_data(gte_reg);
                if CPU_HOOK {
                    shadow_op = CpuShadowOp::LoadMfc2(gte_reg);
                }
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
                let gte_reg = instr.rd_u8();
                bus.cop2_write_data(gte_reg, val);
                if CPU_HOOK {
                    bus.on_cpu_mtc2(instr.rt_u8(), gte_reg, val);
                } else {
                    bus.on_cop2_mtc2(gte_reg, val);
                }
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
                let gte_reg = instr.rt_u8();
                bus.cop2_write_data(gte_reg, val);
                bus.on_cop2_lwc2(gte_reg, virt_to_phys(addr), val);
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
                let gte_reg = instr.rt_u8();
                let val = bus.cop2_read_data(gte_reg);
                let phys = virt_to_phys(addr);
                if phys == 0x1F80_1810 {
                    bus.on_cop2_swc2(gte_reg, phys, val);
                    self.write32_exec::<B, FLAT_TEST>(
                        bus,
                        target_cycle,
                        addr,
                        val,
                        cycles,
                        limit,
                        flags,
                    );
                } else {
                    self.write32_exec::<B, FLAT_TEST>(
                        bus,
                        target_cycle,
                        addr,
                        val,
                        cycles,
                        limit,
                        flags,
                    );
                    bus.on_cop2_swc2(gte_reg, phys, val);
                }
                StepWrite::None
            }

            op::COP_UNUSABLE => trap_exception!(Exception::CoprocessorUnusable, instr.rd_u8()),
            _ => trap_exception!(Exception::ReservedInstruction, 0),
        };

        // Shared writeback / load-delay epilogue keeps the match arms tiny.
        // Testing `pending_load != 0` directly avoids a 32-bit shift on the ~85% non-load path.
        if CPU_HOOK {
            let preg = (pending_load >> 32) as u8;
            match outcome {
                StepWrite::Reg(dst, val) => match shadow_op {
                    CpuShadowOp::Move(src) => bus.on_cpu_gpr_move(dst, src, val, preg),
                    CpuShadowOp::ShiftLeft(src, shamt) => {
                        bus.on_cpu_gpr_sll(dst, src, shamt, val, preg);
                    }
                    CpuShadowOp::ShiftRightArith(src, shamt) => {
                        bus.on_cpu_gpr_sra(dst, src, shamt, val, preg);
                    }
                    CpuShadowOp::ShiftRightLog(src, shamt) => {
                        bus.on_cpu_gpr_srl(dst, src, shamt, val, preg);
                    }
                    CpuShadowOp::FlagOp(src_a, src_b) => {
                        bus.on_cpu_gpr_flag_op(dst, src_a, src_b, val, preg);
                    }
                    CpuShadowOp::AddOp(src_a, src_b) => {
                        bus.on_cpu_gpr_add_op(dst, src_a, src_b, val, preg);
                    }
                    _ => bus.on_cpu_gpr_invalidate(dst, preg),
                },
                StepWrite::None => {
                    if preg != 0 {
                        bus.on_cpu_commit_load_delay(preg);
                    }
                }
                StepWrite::Load(dst, val) => match shadow_op {
                    CpuShadowOp::LoadMfc2(gte_reg) => bus.on_cpu_mfc2(dst, gte_reg, val, preg),
                    CpuShadowOp::LoadWord(phys) => bus.on_cpu_lw(dst, phys, val, preg),
                    CpuShadowOp::LoadHalf(phys) => bus.on_cpu_lh(dst, phys, val, preg),
                    _ => bus.on_cpu_load_invalidate(dst, preg),
                },
            }
        }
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

    /// Attempt bit-exact cycle fast-forwarding on a tight taken backward `BEQ`/`BNE` wait loop.
    ///
    /// Proves by 1-iteration dry-run fixed-point simulation that every instruction in
    /// `[target..=br_pc + 4]` is L1-cached (or KSEG1 `beq/j; nop`), side-effect-free, and
    /// leaves `self.regs` and `load_delay` bit-for-bit identical while still taking the branch.
    /// Caches statically non-idle branches in `self.last_non_idle_br_pc` so compute loops
    /// incur zero repeat analysis overhead.
    /// Mark `br_pc` as a non-idle branch so hot compute loops do not re-enter
    /// `try_skip_idle_loop`. Clearing the L1 candidate bit eliminates even memory loads
    /// on multi-line loops, while `last_non_idle_br_pc` guards single-line loops whose
    /// decoded line is still pinned in local registers.
    #[inline]
    fn mark_non_idle_branch(&mut self, br_pc: u32, clear_l1: bool) {
        self.last_non_idle_br_pc = br_pc;
        if clear_l1 && br_pc < 0xA000_0000 {
            let phys = br_pc & 0x7FFF_FFFF;
            let line = &mut self.icache.lines[((phys >> 4) & 0xFF) as usize];
            let wi = ((phys >> 2) & 3) as usize;
            if line.tag == (phys & 0xFFFF_F000) && (line.valid & (1u8 << wi)) != 0 {
                line.decoded[wi].clear_idle_candidate();
            }
        }
    }

    /// Bit-exact idle-loop fast-forwarding for short backward `BEQ`/`BNE` wait loops.
    ///
    /// Supports two mathematically proven wait-loop classes with zero approximations:
    /// 1. **Pure polling loops** (0 stores, optional forward internal branches): dry-runs
    ///    one full iteration `[delay_pc, target..=br_pc]` on a local register copy; if all
    ///    registers and load-delay slots return to their exact starting state and `br_pc`
    ///    remains taken, skips `floor((limit - cycles - 1) / iter_cycles)` whole iterations.
    /// 2. **Single-word linear-counter wait loops** (such as Sony PsyQ `VSync()`): exactly
    ///    one aligned `SW` to RAM or scratchpad advancing a word by `+1` or `-1` per
    ///    iteration, proven via affine taint tracking to leave every final register
    ///    invariant and keep every branch outcome identical for `max_safe_skips` iterations.
    ///    Advances `*cycles` by `skips * iter_cycles` and updates the single counter word
    ///    by `skips * delta`.
    #[cold]
    #[inline(never)]
    fn try_skip_idle_loop<B: Bus>(
        &mut self,
        bus: &mut B,
        br_pc: u32,
        target: u32,
        cycles: &mut u64,
        limit: u64,
    ) {
        #[derive(Clone, Copy)]
        struct TraceStep {
            d: DecodedInstr,
            mem_is_sp: bool,
            mem_off: u32,
        }
        impl TraceStep {
            const EMPTY: Self = Self { d: DecodedInstr::NOP, mem_is_sp: false, mem_off: 0 };
        }

        let ram_mask = bus.ram_mask();
        let canonical_data_phys = |phys: u32| -> Option<(bool, u32)> {
            if phys < 0x0080_0000 {
                Some((false, phys & ram_mask))
            } else if (0x1F80_0000..0x1F80_0400).contains(&phys) {
                Some((true, phys & 0x3FF))
            } else {
                None
            }
        };

        if *cycles < self.mult_div_ready_cycle {
            return;
        }
        let delay_pc = br_pc.wrapping_add(4);

        // Fast KSEG1 pure infinite spin (`IDLE_LOOP_PC`: `beq $r,$r,-1; nop`).
        if br_pc >= 0xA000_0000 {
            if br_pc < 0xC000_0000 && target == br_pc {
                let br_phys = br_pc & 0x1FFF_FFFF;
                let delay_phys = delay_pc & 0x1FFF_FFFF;
                let br_ok = br_phys < 0x0080_0000 || (0x1FC0_0000..0x1FC8_0000).contains(&br_phys);
                let delay_ok =
                    delay_phys < 0x0080_0000 || (0x1FC0_0000..0x1FC8_0000).contains(&delay_phys);
                if br_ok && delay_ok {
                    let delay_d = self.icache.fetch_uncached_decoded(delay_phys, bus);
                    if delay_d.op() == op::NOP {
                        let rem = limit - *cycles;
                        if rem > 8 {
                            let skips = (rem - 1) / 8;
                            *cycles = (*cycles).wrapping_add(skips * 8);
                        }
                        return;
                    }
                }
            }
            self.last_non_idle_br_pc = br_pc;
            return;
        }

        if target >= 0xA000_0000 || delay_pc >= 0xA000_0000 || target > br_pc {
            self.mark_non_idle_branch(br_pc, true);
            return;
        }

        // Pass 1: dry-run 1 full iteration along `[delay_pc, target..=br_pc]` from L1 I-cache.
        let mut trace = [TraceStep::EMPTY; 32];
        let mut trace_len: usize = 0;
        let mut sim_regs = self.regs;
        let mut sim_ld: u64 = 0;
        let mut sim_pc = delay_pc;
        let mut sim_next_pc = target;
        let mut sim_in_delay = true;
        let mut iter_cycles: u64 = 0;

        let mut sw_count: u8 = 0;
        let mut sw_phys: u32 = 0;
        let mut sw_is_sp = false;
        let mut sw_off: u32 = 0;
        let mut sw_old_val: u32 = 0;
        let mut sw_new_val: u32 = 0;

        for (step, slot) in trace.iter_mut().enumerate() {
            let cur = sim_pc;
            if cur >= 0xA000_0000 {
                self.mark_non_idle_branch(br_pc, true);
                return;
            }
            let phys_pc = cur & 0x7FFF_FFFF;
            let line = &self.icache.lines[((phys_pc >> 4) & 0xFF) as usize];
            let wi = ((phys_pc >> 2) & 3) as usize;
            if line.tag != (phys_pc & 0xFFFF_F000) || (line.valid & (1u8 << wi)) == 0 {
                // Instruction not yet resident in L1: do not negative-cache, retry next trip.
                return;
            }
            let d = line.decoded[wi];

            let is_back_br = cur == br_pc;
            let was_in_delay = sim_in_delay;
            sim_pc = sim_next_pc;
            sim_next_pc = sim_next_pc.wrapping_add(4);
            sim_in_delay = false;
            iter_cycles += 1;

            let pending = sim_ld;
            sim_ld = 0;
            let mut write_reg: u8 = 0;
            let mut write_val: u32 = 0;
            let mut next_ld: u64 = 0;
            let mut mem_is_sp = false;
            let mut mem_off: u32 = 0;

            match d.op() {
                op::NOP => {}
                op::LUI => {
                    write_reg = d.rt_u8();
                    write_val = d.imm();
                }
                op::ADDIU => {
                    write_reg = d.rt_u8();
                    write_val = sim_regs[d.rs()].wrapping_add(d.imm());
                }
                op::ANDI => {
                    write_reg = d.rt_u8();
                    write_val = sim_regs[d.rs()] & d.imm();
                }
                op::ORI => {
                    write_reg = d.rt_u8();
                    write_val = sim_regs[d.rs()] | d.imm();
                }
                op::XORI => {
                    write_reg = d.rt_u8();
                    write_val = sim_regs[d.rs()] ^ d.imm();
                }
                op::SLTI => {
                    write_reg = d.rt_u8();
                    write_val = u32::from((sim_regs[d.rs()] as i32) < (d.imm() as i32));
                }
                op::SLTIU => {
                    write_reg = d.rt_u8();
                    write_val = u32::from(sim_regs[d.rs()] < d.imm());
                }
                op::ADDU => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rs()].wrapping_add(sim_regs[d.rt()]);
                }
                op::SUBU => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rs()].wrapping_sub(sim_regs[d.rt()]);
                }
                op::AND => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rs()] & sim_regs[d.rt()];
                }
                op::OR => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rs()] | sim_regs[d.rt()];
                }
                op::XOR => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rs()] ^ sim_regs[d.rt()];
                }
                op::NOR => {
                    write_reg = d.rd_u8();
                    write_val = !(sim_regs[d.rs()] | sim_regs[d.rt()]);
                }
                op::SLT => {
                    write_reg = d.rd_u8();
                    write_val = u32::from((sim_regs[d.rs()] as i32) < (sim_regs[d.rt()] as i32));
                }
                op::SLTU => {
                    write_reg = d.rd_u8();
                    write_val = u32::from(sim_regs[d.rs()] < sim_regs[d.rt()]);
                }
                op::SLL => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rt()] << d.shamt();
                }
                op::SRL => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rt()] >> d.shamt();
                }
                op::SRA => {
                    write_reg = d.rd_u8();
                    write_val = ((sim_regs[d.rt()] as i32) >> d.shamt()) as u32;
                }
                op::SLLV => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rt()] << (sim_regs[d.rs()] & 31);
                }
                op::SRLV => {
                    write_reg = d.rd_u8();
                    write_val = sim_regs[d.rt()] >> (sim_regs[d.rs()] & 31);
                }
                op::SRAV => {
                    write_reg = d.rd_u8();
                    write_val = ((sim_regs[d.rt()] as i32) >> (sim_regs[d.rs()] & 31)) as u32;
                }
                op::LB | op::LBU => {
                    let vaddr = sim_regs[d.rs()].wrapping_add(d.imm());
                    let phys = virt_to_phys(vaddr);
                    let Some((is_sp, off)) = canonical_data_phys(phys) else {
                        self.mark_non_idle_branch(br_pc, false);
                        return;
                    };
                    if sw_count != 0 && is_sp == sw_is_sp && off >= sw_off && off < sw_off + 4 {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    mem_is_sp = is_sp;
                    mem_off = off;
                    let byte = if is_sp {
                        bus.scratchpad_read8(phys)
                    } else {
                        iter_cycles += 4;
                        bus.ram_read8(phys)
                    };
                    let val =
                        if d.op() == op::LB { byte as i8 as i32 as u32 } else { u32::from(byte) };
                    next_ld = pack_load_delay(d.rt_u8(), val);
                }
                op::LH | op::LHU => {
                    let vaddr = sim_regs[d.rs()].wrapping_add(d.imm());
                    if (vaddr & 1) != 0 {
                        return;
                    }
                    let phys = virt_to_phys(vaddr);
                    let Some((is_sp, off)) = canonical_data_phys(phys) else {
                        self.mark_non_idle_branch(br_pc, false);
                        return;
                    };
                    if sw_count != 0
                        && is_sp == sw_is_sp
                        && !(off + 2 <= sw_off || off >= sw_off + 4)
                    {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    mem_is_sp = is_sp;
                    mem_off = off;
                    let hw = if is_sp {
                        bus.scratchpad_read16(phys)
                    } else {
                        iter_cycles += 4;
                        bus.ram_read16(phys)
                    };
                    let val =
                        if d.op() == op::LH { hw as i16 as i32 as u32 } else { u32::from(hw) };
                    next_ld = pack_load_delay(d.rt_u8(), val);
                }
                op::LW => {
                    let vaddr = sim_regs[d.rs()].wrapping_add(d.imm());
                    if (vaddr & 3) != 0 {
                        return;
                    }
                    let phys = virt_to_phys(vaddr);
                    let Some((is_sp, off)) = canonical_data_phys(phys) else {
                        self.mark_non_idle_branch(br_pc, false);
                        return;
                    };
                    mem_is_sp = is_sp;
                    mem_off = off;
                    let w = if sw_count != 0 && is_sp == sw_is_sp && off == sw_off {
                        if !is_sp {
                            iter_cycles += 4;
                        }
                        sw_new_val
                    } else if sw_count != 0
                        && is_sp == sw_is_sp
                        && !(off + 4 <= sw_off || off >= sw_off + 4)
                    {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    } else if is_sp {
                        bus.scratchpad_read32(phys)
                    } else {
                        iter_cycles += 4;
                        bus.ram_read32(phys)
                    };
                    next_ld = pack_load_delay(d.rt_u8(), w);
                }
                op::SW => {
                    if sw_count != 0 {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    let vaddr = sim_regs[d.rs()].wrapping_add(d.imm());
                    if (vaddr & 3) != 0 {
                        return;
                    }
                    let phys = virt_to_phys(vaddr);
                    let Some((is_sp, off)) = canonical_data_phys(phys) else {
                        self.mark_non_idle_branch(br_pc, false);
                        return;
                    };
                    sw_count = 1;
                    sw_phys = phys;
                    sw_is_sp = is_sp;
                    sw_off = off;
                    sw_new_val = sim_regs[d.rt()];
                    sw_old_val =
                        if is_sp { bus.scratchpad_read32(phys) } else { bus.ram_read32(phys) };
                    mem_is_sp = is_sp;
                    mem_off = off;
                }
                op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::BLTZ | op::BGEZ => {
                    if was_in_delay {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    let taken = match d.op() {
                        op::BEQ => sim_regs[d.rs()] == sim_regs[d.rt()],
                        op::BNE => sim_regs[d.rs()] != sim_regs[d.rt()],
                        op::BLEZ => (sim_regs[d.rs()] as i32) <= 0,
                        op::BGTZ => (sim_regs[d.rs()] as i32) > 0,
                        op::BLTZ => (sim_regs[d.rs()] as i32) < 0,
                        op::BGEZ => (sim_regs[d.rs()] as i32) >= 0,
                        _ => false,
                    };
                    if is_back_br {
                        if !taken || !matches!(d.op(), op::BEQ | op::BNE) {
                            return;
                        }
                        if pending != 0 {
                            sim_regs[((pending >> 32) as usize) & 31] = pending as u32;
                        }
                        *slot = TraceStep { d, mem_is_sp: false, mem_off: 0 };
                        trace_len = step + 1;
                        break;
                    }
                    if taken {
                        let br_target = sim_pc.wrapping_add(d.imm());
                        if br_target <= cur.wrapping_add(4) || br_target > br_pc {
                            self.mark_non_idle_branch(br_pc, true);
                            return;
                        }
                        sim_next_pc = br_target;
                    }
                    sim_in_delay = true;
                }
                _ => {
                    self.mark_non_idle_branch(br_pc, true);
                    return;
                }
            }

            if is_back_br {
                // `br_pc` was not a branch instruction (should be unreachable).
                self.mark_non_idle_branch(br_pc, true);
                return;
            }

            if write_reg != 0 {
                if pending != 0 && ((pending >> 32) as u8) != write_reg {
                    sim_regs[((pending >> 32) as usize) & 31] = pending as u32;
                }
                sim_regs[(write_reg as usize) & 31] = write_val;
            } else if next_ld != 0 {
                let dst = (next_ld >> 32) as u8;
                if pending != 0 && ((pending >> 32) as u8) != dst {
                    sim_regs[((pending >> 32) as usize) & 31] = pending as u32;
                }
                sim_ld = next_ld;
            } else if pending != 0 {
                sim_regs[((pending >> 32) as usize) & 31] = pending as u32;
            }

            *slot = TraceStep { d, mem_is_sp, mem_off };
            if sim_pc < target || sim_pc > br_pc {
                self.mark_non_idle_branch(br_pc, true);
                return;
            }
        }

        if trace_len == 0 {
            self.mark_non_idle_branch(br_pc, true);
            return;
        }

        if sim_ld != 0 || sim_regs != self.regs {
            // Distinguish a transient 1-iteration state change (e.g. an IRQ updated a
            // polled RAM counter right between `lw` and `bne`) from a true register-
            // mutating compute loop by checking if a 2nd iteration stabilizes.
            if sw_count == 0 {
                let mut sim2_regs = sim_regs;
                let mut sim2_ld = sim_ld;
                let mut stabilized = true;
                for &step in &trace[..trace_len] {
                    let d = step.d;
                    let pending = sim2_ld;
                    sim2_ld = 0;
                    let mut write_reg: u8 = 0;
                    let mut write_val: u32 = 0;
                    let mut next_ld: u64 = 0;
                    match d.op() {
                        op::NOP => {}
                        op::LUI => {
                            write_reg = d.rt_u8();
                            write_val = d.imm();
                        }
                        op::ADDIU => {
                            write_reg = d.rt_u8();
                            write_val = sim2_regs[d.rs()].wrapping_add(d.imm());
                        }
                        op::ANDI => {
                            write_reg = d.rt_u8();
                            write_val = sim2_regs[d.rs()] & d.imm();
                        }
                        op::ORI => {
                            write_reg = d.rt_u8();
                            write_val = sim2_regs[d.rs()] | d.imm();
                        }
                        op::XORI => {
                            write_reg = d.rt_u8();
                            write_val = sim2_regs[d.rs()] ^ d.imm();
                        }
                        op::SLTI => {
                            write_reg = d.rt_u8();
                            write_val = u32::from((sim2_regs[d.rs()] as i32) < (d.imm() as i32));
                        }
                        op::SLTIU => {
                            write_reg = d.rt_u8();
                            write_val = u32::from(sim2_regs[d.rs()] < d.imm());
                        }
                        op::ADDU => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rs()].wrapping_add(sim2_regs[d.rt()]);
                        }
                        op::SUBU => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rs()].wrapping_sub(sim2_regs[d.rt()]);
                        }
                        op::AND => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rs()] & sim2_regs[d.rt()];
                        }
                        op::OR => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rs()] | sim2_regs[d.rt()];
                        }
                        op::XOR => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rs()] ^ sim2_regs[d.rt()];
                        }
                        op::NOR => {
                            write_reg = d.rd_u8();
                            write_val = !(sim2_regs[d.rs()] | sim2_regs[d.rt()]);
                        }
                        op::SLT => {
                            write_reg = d.rd_u8();
                            write_val =
                                u32::from((sim2_regs[d.rs()] as i32) < (sim2_regs[d.rt()] as i32));
                        }
                        op::SLTU => {
                            write_reg = d.rd_u8();
                            write_val = u32::from(sim2_regs[d.rs()] < sim2_regs[d.rt()]);
                        }
                        op::SLL => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rt()] << d.shamt();
                        }
                        op::SRL => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rt()] >> d.shamt();
                        }
                        op::SRA => {
                            write_reg = d.rd_u8();
                            write_val = ((sim2_regs[d.rt()] as i32) >> d.shamt()) as u32;
                        }
                        op::SLLV => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rt()] << (sim2_regs[d.rs()] & 31);
                        }
                        op::SRLV => {
                            write_reg = d.rd_u8();
                            write_val = sim2_regs[d.rt()] >> (sim2_regs[d.rs()] & 31);
                        }
                        op::SRAV => {
                            write_reg = d.rd_u8();
                            write_val =
                                ((sim2_regs[d.rt()] as i32) >> (sim2_regs[d.rs()] & 31)) as u32;
                        }
                        op::LB | op::LBU | op::LH | op::LHU | op::LW => {
                            let vaddr = sim2_regs[d.rs()].wrapping_add(d.imm());
                            let phys = virt_to_phys(vaddr);
                            let Some((is_sp, _)) = canonical_data_phys(phys) else {
                                stabilized = false;
                                break;
                            };
                            let val = match d.op() {
                                op::LB | op::LBU => {
                                    let b = if is_sp {
                                        bus.scratchpad_read8(phys)
                                    } else {
                                        bus.ram_read8(phys)
                                    };
                                    if d.op() == op::LB {
                                        b as i8 as i32 as u32
                                    } else {
                                        u32::from(b)
                                    }
                                }
                                op::LH | op::LHU => {
                                    if (vaddr & 1) != 0 {
                                        stabilized = false;
                                        break;
                                    }
                                    let h = if is_sp {
                                        bus.scratchpad_read16(phys)
                                    } else {
                                        bus.ram_read16(phys)
                                    };
                                    if d.op() == op::LH {
                                        h as i16 as i32 as u32
                                    } else {
                                        u32::from(h)
                                    }
                                }
                                _ => {
                                    if (vaddr & 3) != 0 {
                                        stabilized = false;
                                        break;
                                    }
                                    if is_sp {
                                        bus.scratchpad_read32(phys)
                                    } else {
                                        bus.ram_read32(phys)
                                    }
                                }
                            };
                            next_ld = pack_load_delay(d.rt_u8(), val);
                        }
                        op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::BLTZ | op::BGEZ => {}
                        _ => {
                            stabilized = false;
                            break;
                        }
                    }
                    if write_reg != 0 {
                        if pending != 0 && ((pending >> 32) as u8) != write_reg {
                            sim2_regs[((pending >> 32) as usize) & 31] = pending as u32;
                        }
                        sim2_regs[(write_reg as usize) & 31] = write_val;
                    } else if next_ld != 0 {
                        let dst = (next_ld >> 32) as u8;
                        if pending != 0 && ((pending >> 32) as u8) != dst {
                            sim2_regs[((pending >> 32) as usize) & 31] = pending as u32;
                        }
                        sim2_ld = next_ld;
                    } else if pending != 0 {
                        sim2_regs[((pending >> 32) as usize) & 31] = pending as u32;
                    }
                }
                if stabilized && sim2_ld == 0 && sim2_regs == sim_regs {
                    // Transient 1-trip state (e.g. IRQ updated polled value): let 1 real
                    // iteration update `self.regs`, then skip on the next trip.
                    return;
                }
            }
            let delay_op = trace[0].d.op();
            let clear_l1 = delay_op == op::NOP
                || (delay_op == op::ADDIU && trace[0].d.rs() == trace[0].d.rt());
            self.mark_non_idle_branch(br_pc, clear_l1);
            return;
        }

        // Case 1: Pure polling loop (no memory change).
        if sw_count == 0 || sw_new_val == sw_old_val {
            let rem = limit - *cycles;
            if rem > iter_cycles {
                let skips = (rem - 1) / iter_cycles;
                *cycles = (*cycles).wrapping_add(skips * iter_cycles);
            }
            return;
        }

        // Case 2: Single-word linear-counter wait loop (e.g. Sony PsyQ `VSync()`).
        let delta = sw_new_val.wrapping_sub(sw_old_val);
        if delta != 0xFFFF_FFFF && delta != 1 {
            self.mark_non_idle_branch(br_pc, true);
            return;
        }

        // Pass 2: Affine taint proof over `trace[..trace_len]`.
        // A bit `r` in `tainted` proves `reg[r](k) == reg[r](0) + k * delta` on iteration `k`.
        let mut t_regs = self.regs;
        let mut t_ld: u64 = 0;
        let mut tainted: u32 = 0;
        let mut ld_tainted = false;
        let mut seen_sw = false;
        let mut max_safe_skips: u64 = u64::MAX;

        for &step in &trace[..trace_len] {
            let d = step.d;
            let pending = t_ld;
            let pending_tainted = ld_tainted;
            t_ld = 0;
            ld_tainted = false;
            let mut write_reg: u8 = 0;
            let mut write_val: u32 = 0;
            let mut write_tainted = false;
            let mut next_ld: u64 = 0;
            let mut next_ld_tainted = false;

            let rs_t = (tainted & (1u32 << d.rs())) != 0;
            let rt_t = (tainted & (1u32 << d.rt())) != 0;

            match d.op() {
                op::NOP => {}
                op::LUI => {
                    write_reg = d.rt_u8();
                    write_val = d.imm();
                }
                op::ADDIU => {
                    write_reg = d.rt_u8();
                    write_val = t_regs[d.rs()].wrapping_add(d.imm());
                    write_tainted = rs_t;
                }
                op::ADDU => {
                    if rs_t && rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    write_reg = d.rd_u8();
                    write_val = t_regs[d.rs()].wrapping_add(t_regs[d.rt()]);
                    write_tainted = rs_t || rt_t;
                }
                op::SUBU => {
                    if rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    write_reg = d.rd_u8();
                    write_val = t_regs[d.rs()].wrapping_sub(t_regs[d.rt()]);
                    write_tainted = rs_t;
                }
                op::ANDI | op::ORI | op::XORI | op::SLTI | op::SLTIU => {
                    if rs_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    write_reg = d.rt_u8();
                    write_val = match d.op() {
                        op::ANDI => t_regs[d.rs()] & d.imm(),
                        op::ORI => t_regs[d.rs()] | d.imm(),
                        op::XORI => t_regs[d.rs()] ^ d.imm(),
                        op::SLTI => u32::from((t_regs[d.rs()] as i32) < (d.imm() as i32)),
                        op::SLTIU => u32::from(t_regs[d.rs()] < d.imm()),
                        _ => 0,
                    };
                }
                op::AND
                | op::OR
                | op::XOR
                | op::NOR
                | op::SLT
                | op::SLTU
                | op::SLLV
                | op::SRLV
                | op::SRAV => {
                    if rs_t || rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    write_reg = d.rd_u8();
                    write_val = match d.op() {
                        op::AND => t_regs[d.rs()] & t_regs[d.rt()],
                        op::OR => t_regs[d.rs()] | t_regs[d.rt()],
                        op::XOR => t_regs[d.rs()] ^ t_regs[d.rt()],
                        op::NOR => !(t_regs[d.rs()] | t_regs[d.rt()]),
                        op::SLT => u32::from((t_regs[d.rs()] as i32) < (t_regs[d.rt()] as i32)),
                        op::SLTU => u32::from(t_regs[d.rs()] < t_regs[d.rt()]),
                        op::SLLV => t_regs[d.rt()] << (t_regs[d.rs()] & 31),
                        op::SRLV => t_regs[d.rt()] >> (t_regs[d.rs()] & 31),
                        op::SRAV => ((t_regs[d.rt()] as i32) >> (t_regs[d.rs()] & 31)) as u32,
                        _ => 0,
                    };
                }
                op::SLL | op::SRL | op::SRA => {
                    if rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    write_reg = d.rd_u8();
                    write_val = match d.op() {
                        op::SLL => t_regs[d.rt()] << d.shamt(),
                        op::SRL => t_regs[d.rt()] >> d.shamt(),
                        op::SRA => ((t_regs[d.rt()] as i32) >> d.shamt()) as u32,
                        _ => 0,
                    };
                }
                op::LB | op::LBU => {
                    if rs_t
                        || (step.mem_is_sp == sw_is_sp
                            && step.mem_off >= sw_off
                            && step.mem_off < sw_off + 4)
                    {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    let phys =
                        if step.mem_is_sp { 0x1F80_0000 | step.mem_off } else { step.mem_off };
                    let byte = if step.mem_is_sp {
                        bus.scratchpad_read8(phys)
                    } else {
                        bus.ram_read8(phys)
                    };
                    let val =
                        if d.op() == op::LB { byte as i8 as i32 as u32 } else { u32::from(byte) };
                    next_ld = pack_load_delay(d.rt_u8(), val);
                }
                op::LH | op::LHU => {
                    if rs_t
                        || (step.mem_is_sp == sw_is_sp
                            && !(step.mem_off + 2 <= sw_off || step.mem_off >= sw_off + 4))
                    {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    let phys =
                        if step.mem_is_sp { 0x1F80_0000 | step.mem_off } else { step.mem_off };
                    let hw = if step.mem_is_sp {
                        bus.scratchpad_read16(phys)
                    } else {
                        bus.ram_read16(phys)
                    };
                    let val =
                        if d.op() == op::LH { hw as i16 as i32 as u32 } else { u32::from(hw) };
                    next_ld = pack_load_delay(d.rt_u8(), val);
                }
                op::LW => {
                    if rs_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    if step.mem_is_sp == sw_is_sp && step.mem_off == sw_off {
                        let w = if seen_sw { sw_new_val } else { sw_old_val };
                        next_ld = pack_load_delay(d.rt_u8(), w);
                        next_ld_tainted = d.rt_u8() != 0;
                    } else if step.mem_is_sp == sw_is_sp
                        && !(step.mem_off + 4 <= sw_off || step.mem_off >= sw_off + 4)
                    {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    } else {
                        let phys =
                            if step.mem_is_sp { 0x1F80_0000 | step.mem_off } else { step.mem_off };
                        let w = if step.mem_is_sp {
                            bus.scratchpad_read32(phys)
                        } else {
                            bus.ram_read32(phys)
                        };
                        next_ld = pack_load_delay(d.rt_u8(), w);
                    }
                }
                op::SW => {
                    if rs_t || !rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    seen_sw = true;
                }
                op::BEQ | op::BNE => {
                    if rs_t && rt_t {
                        self.mark_non_idle_branch(br_pc, true);
                        return;
                    }
                    if rs_t || rt_t {
                        let (x0, c) = if rs_t {
                            (t_regs[d.rs()], t_regs[d.rt()])
                        } else {
                            (t_regs[d.rt()], t_regs[d.rs()])
                        };
                        if x0 == c {
                            // Equal on iteration 0 will flip on iteration 1: cannot skip.
                            return;
                        }
                        let until_eq = if delta == 0xFFFF_FFFF {
                            x0.wrapping_sub(c)
                        } else {
                            c.wrapping_sub(x0)
                        };
                        max_safe_skips = max_safe_skips.min(u64::from(until_eq));
                    }
                }
                op::BLEZ | op::BGTZ | op::BLTZ | op::BGEZ => {
                    if rs_t {
                        if delta != 0xFFFF_FFFF {
                            self.mark_non_idle_branch(br_pc, true);
                            return;
                        }
                        let x0 = t_regs[d.rs()] as i32;
                        let until_flip = match d.op() {
                            op::BGTZ | op::BLEZ if x0 > 0 => x0 as u64,
                            op::BGEZ | op::BLTZ if x0 >= 0 => (x0 as u64) + 1,
                            _ => return,
                        };
                        max_safe_skips = max_safe_skips.min(until_flip);
                    }
                }
                _ => {
                    self.mark_non_idle_branch(br_pc, true);
                    return;
                }
            }

            if write_reg != 0 {
                let wr = (write_reg as usize) & 31;
                if pending != 0 && ((pending >> 32) as u8) != write_reg {
                    let pr = ((pending >> 32) as usize) & 31;
                    t_regs[pr] = pending as u32;
                    if pending_tainted {
                        tainted |= 1u32 << pr;
                    } else {
                        tainted &= !(1u32 << pr);
                    }
                }
                t_regs[wr] = write_val;
                if write_tainted {
                    tainted |= 1u32 << wr;
                } else {
                    tainted &= !(1u32 << wr);
                }
            } else if next_ld != 0 {
                let dst = (next_ld >> 32) as u8;
                if pending != 0 && ((pending >> 32) as u8) != dst {
                    let pr = ((pending >> 32) as usize) & 31;
                    t_regs[pr] = pending as u32;
                    if pending_tainted {
                        tainted |= 1u32 << pr;
                    } else {
                        tainted &= !(1u32 << pr);
                    }
                }
                t_ld = next_ld;
                ld_tainted = next_ld_tainted;
            } else if pending != 0 {
                let pr = ((pending >> 32) as usize) & 31;
                t_regs[pr] = pending as u32;
                if pending_tainted {
                    tainted |= 1u32 << pr;
                } else {
                    tainted &= !(1u32 << pr);
                }
            }
        }

        if !seen_sw || tainted != 0 || ld_tainted || max_safe_skips == 0 {
            self.mark_non_idle_branch(br_pc, true);
            return;
        }

        let rem = limit - *cycles;
        if rem > iter_cycles {
            let skips = ((rem - 1) / iter_cycles).min(max_safe_skips);
            if skips > 0 {
                *cycles = (*cycles).wrapping_add(skips * iter_cycles);
                let final_val = sw_old_val.wrapping_add((skips as u32).wrapping_mul(delta));
                if sw_is_sp {
                    bus.scratchpad_write32(sw_phys, final_val);
                } else {
                    bus.ram_write32(sw_phys, final_val);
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
