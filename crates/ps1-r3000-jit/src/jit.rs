//! Native x86_64 dynamic recompiler for the PlayStation MIPS R3000A CPU.
//!
//! All `unsafe` code in `ps1-r3000-jit` is isolated in this module:
//! - Calling executable machine code allocated via `forge-jit-memory` (`CodeMemory`).
//! - C-ABI runtime helpers invoked from compiled blocks with raw pointers to `JitContext`,
//!   `Cpu`, `BusState`, and `R3000Jit` valid for the synchronous duration of `run_until`.
#![allow(unsafe_code)]

use core::mem::offset_of;

use forge_jit_memory::CodeMemory;
use ps1_r3000::decode::{DecodedInstr, op};
use ps1_r3000::{Bus, Cpu, virt_to_phys};
use ps1emu_core::{BusState, CpuRunner, EXPANDED_RAM_BYTES, MAIN_RAM_BYTES, STOCK_RAM_MASK};

use crate::JitStats;
use crate::x64::{Asm, Cc, Patch32, Reg};

/// Executable code cache capacity (32 MiB virtual; Linux only faults touched pages).
const CODE_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum MIPS instructions compiled into a single basic block.
const MAX_BLOCK_INSNS: usize = 64;

/// Maximum number of 64-byte code-tracking lines across 8 MiB Main RAM (`131_072` lines -> `16 KiB` bitmap).
const MAX_CODE_LINES: usize = EXPANDED_RAM_BYTES / 64;
const MAX_CODE_LINE_WORDS: usize = MAX_CODE_LINES / 64;

/// Exit reasons written to [`JitContext::exit_reason`] before returning to Rust.
const EXIT_LIMIT_OR_IRQ: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_NEAR_LIMIT: u32 = 2;
const EXIT_INTERP_STEP: u32 = 3;
const EXIT_LOAD_DELAY: u32 = 4;

/// Shared execution state pinned in `RBP` while running compiled x86_64 code.
#[repr(C)]
struct JitContext {
    /// MIPS general-purpose registers `$0..=$31` (offset 0, 1-byte `disp8` for all 32 regs).
    regs: [u32; 32],
    pc: u32,
    next_pc: u32,
    hi: u32,
    lo: u32,
    pending_val: u32,
    load_delay_val: u32,
    br_target: u32,
    exit_reason: u32,
    scratch_vaddr: u32,
    ram_mask: u32,
    pgxp_mask: u32,
    _pad2: u32,
    load_delay_reg: u8,
    in_delay_slot: u8,
    branch_taken: u8,
    cu2_enabled: u8,
    br_taken: u8,
    irq_or_slow_exit: u8,
    _pad: [u8; 2],
    cycles: u64,
    limit: u64,
    target_cycle: u64,
    mult_div_ready_cycle: u64,
    loop_start_cycle: u64,
    ram_ptr: *mut u8,
    scratchpad_ptr: *mut u8,
    icache_lines_ptr: *const u8,
    icache_dirty_ptr: *mut u8,
    dispatch_ptr: *mut *const u8,
    exit_trampoline: *const u8,
    cpu_ptr: *mut Cpu,
    bus_ptr: *mut BusState,
    jit_ptr: *mut R3000Jit,
    code_word_bitmap_ptr: *const u64,
    pgxp_ram_bitmap_ptr: *const u64,
    pgxp_mask_ptr: *const u32,
    /// Bitmap of 64-byte physical RAM lines containing compiled code (up to 8 MiB = 131,072 lines).
    code_line_bitmap: [u64; MAX_CODE_LINE_WORDS],
}

const OFF_PC: i32 = offset_of!(JitContext, pc) as i32;
const OFF_NEXT_PC: i32 = offset_of!(JitContext, next_pc) as i32;
const OFF_HI: i32 = offset_of!(JitContext, hi) as i32;
const OFF_LO: i32 = offset_of!(JitContext, lo) as i32;
const OFF_PENDING_VAL: i32 = offset_of!(JitContext, pending_val) as i32;
const OFF_LOAD_DELAY_VAL: i32 = offset_of!(JitContext, load_delay_val) as i32;
const OFF_BR_TARGET: i32 = offset_of!(JitContext, br_target) as i32;
const OFF_EXIT_REASON: i32 = offset_of!(JitContext, exit_reason) as i32;
const OFF_SCRATCH_VADDR: i32 = offset_of!(JitContext, scratch_vaddr) as i32;
const OFF_PGXP_MASK: i32 = offset_of!(JitContext, pgxp_mask) as i32;
const OFF_PGXP_RAM_BITMAP_PTR: i32 = offset_of!(JitContext, pgxp_ram_bitmap_ptr) as i32;
const OFF_LOAD_DELAY_REG: i32 = offset_of!(JitContext, load_delay_reg) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(JitContext, in_delay_slot) as i32;
const OFF_BRANCH_TAKEN: i32 = offset_of!(JitContext, branch_taken) as i32;
const OFF_CU2_ENABLED: i32 = offset_of!(JitContext, cu2_enabled) as i32;
const OFF_BR_TAKEN: i32 = offset_of!(JitContext, br_taken) as i32;
const OFF_IRQ_OR_SLOW_EXIT: i32 = offset_of!(JitContext, irq_or_slow_exit) as i32;
const OFF_CYCLES: i32 = offset_of!(JitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(JitContext, limit) as i32;
const OFF_MULT_DIV_READY: i32 = offset_of!(JitContext, mult_div_ready_cycle) as i32;
const OFF_LOOP_START_CYCLE: i32 = offset_of!(JitContext, loop_start_cycle) as i32;
const OFF_RAM_PTR: i32 = offset_of!(JitContext, ram_ptr) as i32;
const OFF_SCRATCHPAD_PTR: i32 = offset_of!(JitContext, scratchpad_ptr) as i32;
const OFF_ICACHE_LINES_PTR: i32 = offset_of!(JitContext, icache_lines_ptr) as i32;
const OFF_ICACHE_DIRTY_PTR: i32 = offset_of!(JitContext, icache_dirty_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(JitContext, dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(JitContext, exit_trampoline) as i32;
const OFF_CODE_WORD_BITMAP_PTR: i32 = offset_of!(JitContext, code_word_bitmap_ptr) as i32;
const OFF_CODE_LINE_BITMAP: i32 = offset_of!(JitContext, code_line_bitmap) as i32;

#[inline(always)]
const fn gpr_off(reg: u8) -> i32 {
    (reg as i32) * 4
}

/// Returns `true` when `pc` is a word-aligned address inside active Main RAM of `KUSEG` or `KSEG0`.
#[inline(always)]
const fn is_jit_ram_pc(pc: u32, ram_mask: u32) -> bool {
    (pc & (!(ram_mask | 0x8000_0000) | 3)) == 0
}

/// Map a valid JIT RAM `pc` (`KUSEG` or `KSEG0`, 2 MiB or 8 MiB) to its unique `dispatch_table` slot.
#[inline(always)]
const fn dispatch_slot(pc: u32, ram_mask: u32) -> usize {
    let shift = ram_mask.count_ones() - 2;
    let hi = ((pc >> 31) as usize) << shift;
    let lo = ((pc & ram_mask) >> 2) as usize;
    hi | lo
}

/// Cycle-exact native x86_64 dynamic recompiler for the PlayStation R3000A CPU.
pub struct R3000Jit {
    code: CodeMemory,
    ram_mask: u32,
    dispatch: Vec<*const u8>,
    code_word_bitmap: Vec<u64>,
    asm: Asm,
    enter_trampoline: *const u8,
    exit_trampoline: *const u8,
    uncompiled_trampoline: *const u8,
    needs_code_reset: bool,
    ctx: Box<JitContext>,
    stats: JitStats,
}

// SAFETY: `R3000Jit` exclusively owns its `CodeMemory` and `dispatch` table. Ephemeral
// pointers inside `ctx` (`cpu_ptr`, `bus_ptr`, `ram_ptr`, `scratchpad_ptr`, `icache_lines_ptr`,
// `jit_ptr`) are only populated and dereferenced synchronously inside `run_until` on the
// calling thread and are cleared before `run_until` returns.
unsafe impl Send for R3000Jit {}

impl R3000Jit {
    /// Allocate executable JIT memory and initialize dispatch tables and trampolines.
    pub fn new() -> Result<Self, String> {
        let code = CodeMemory::new(CODE_CACHE_BYTES)
            .map_err(|e| format!("failed to allocate R3000A JIT code memory: {e}"))?;
        let dispatch_slots = 2 * (MAIN_RAM_BYTES / 4);
        let code_word_words = (MAIN_RAM_BYTES / 4) / 64;
        let dispatch = vec![core::ptr::null(); dispatch_slots];
        let code_word_bitmap = vec![0u64; code_word_words];
        let code_word_bitmap_ptr = code_word_bitmap.as_ptr();
        let ctx = Box::new(JitContext {
            regs: [0; 32],
            pc: 0,
            next_pc: 0,
            hi: 0,
            lo: 0,
            pending_val: 0,
            load_delay_val: 0,
            br_target: 0,
            exit_reason: 0,
            scratch_vaddr: 0,
            ram_mask: STOCK_RAM_MASK,
            pgxp_mask: 0,
            _pad2: 0,
            load_delay_reg: 0,
            in_delay_slot: 0,
            branch_taken: 0,
            cu2_enabled: 0,
            br_taken: 0,
            irq_or_slow_exit: 0,
            _pad: [0; 2],
            cycles: 0,
            limit: 0,
            target_cycle: 0,
            mult_div_ready_cycle: 0,
            loop_start_cycle: 0,
            ram_ptr: core::ptr::null_mut(),
            scratchpad_ptr: core::ptr::null_mut(),
            icache_lines_ptr: core::ptr::null(),
            icache_dirty_ptr: core::ptr::null_mut(),
            dispatch_ptr: core::ptr::null_mut(),
            exit_trampoline: core::ptr::null(),
            cpu_ptr: core::ptr::null_mut(),
            bus_ptr: core::ptr::null_mut(),
            jit_ptr: core::ptr::null_mut(),
            code_word_bitmap_ptr,
            pgxp_ram_bitmap_ptr: core::ptr::null(),
            pgxp_mask_ptr: core::ptr::null(),
            code_line_bitmap: [0; MAX_CODE_LINE_WORDS],
        });
        let mut jit = Self {
            code,
            ram_mask: STOCK_RAM_MASK,
            dispatch,
            code_word_bitmap,
            asm: Asm::new(4096),
            enter_trampoline: core::ptr::null(),
            exit_trampoline: core::ptr::null(),
            uncompiled_trampoline: core::ptr::null(),
            needs_code_reset: false,
            ctx,
            stats: JitStats::default(),
        };
        jit.emit_trampolines();
        jit.dispatch.fill(jit.uncompiled_trampoline);
        Ok(jit)
    }

    #[inline]
    const fn code_words(&self) -> usize {
        ((self.ram_mask as usize) + 1) / 4
    }

    #[inline]
    const fn total_pages(&self) -> usize {
        ((self.ram_mask as usize) + 1) >> 12
    }

    /// Reconfigure dispatch tables and bitmaps when the active Main RAM size changes (2 MiB <-> 8 MiB).
    fn configure_ram_mask(&mut self, ram_mask: u32) {
        self.ram_mask = ram_mask;
        let ram_bytes = (ram_mask as usize) + 1;
        let dispatch_slots = 2 * (ram_bytes / 4);
        let code_word_words = (ram_bytes / 4) / 64;
        self.dispatch.resize(dispatch_slots, self.uncompiled_trampoline);
        self.dispatch.fill(self.uncompiled_trampoline);
        self.code_word_bitmap.resize(code_word_words, 0);
        self.code_word_bitmap.fill(0);
        self.ctx.ram_mask = ram_mask;
        self.ctx.code_word_bitmap_ptr = self.code_word_bitmap.as_ptr();
        self.ctx.dispatch_ptr = self.dispatch.as_mut_ptr();
        self.ctx.code_line_bitmap.fill(0);
        self.needs_code_reset = true;
    }

    /// Return diagnostic JIT statistics.
    #[must_use]
    pub fn stats(&self) -> JitStats {
        self.stats
    }

    /// Emit `enter_trampoline`, `exit_trampoline`, and `uncompiled_trampoline` at the start
    /// of the code buffer using a scratch assembler so `self.asm` is never clobbered.
    fn emit_trampolines(&mut self) {
        self.code.reset();
        let mut asm = Asm::new(128);

        // 1. exit_trampoline:
        //    Stores `r14` back to `ctx.cycles`, restores stack and callee-saved regs, returns.
        asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
        asm.add64_ri(Reg::Rsp, 8);
        asm.pop(Reg::R15);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        asm.pop(Reg::Rbp);
        asm.pop(Reg::Rbx);
        asm.ret();
        self.exit_trampoline = self.code.push(&asm.buf).expect("exit trampoline fits");
        self.code.align(16);

        // 2. uncompiled_trampoline:
        //    Called via `dispatch[slot]` when a chained target has not yet been compiled.
        //    `ctx.pc` already holds the target PC; compute `ctx.next_pc = ctx.pc + 4` here.
        asm.clear();
        asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_PC);
        asm.add32_ri(Reg::Rax, 4);
        asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_UNCOMPILED);
        asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        self.uncompiled_trampoline = self.code.push(&asm.buf).expect("uncompiled trampoline fits");
        self.code.align(16);

        // 3. enter_trampoline(rdi = *mut JitContext, rsi = *const u8 entry):
        //    Saves callee-saved regs, aligns stack to 16 bytes, loads pinned state, jumps to entry.
        asm.clear();
        asm.push(Reg::Rbx);
        asm.push(Reg::Rbp);
        asm.push(Reg::R12);
        asm.push(Reg::R13);
        asm.push(Reg::R14);
        asm.push(Reg::R15);
        asm.sub64_ri(Reg::Rsp, 8);
        asm.mov64_rr(Reg::Rbp, Reg::Rdi);
        asm.mov64_rm(Reg::R12, Reg::Rbp, OFF_RAM_PTR);
        asm.mov64_rm(Reg::R13, Reg::Rbp, OFF_SCRATCHPAD_PTR);
        asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
        asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
        asm.mov64_rm(Reg::Rbx, Reg::Rbp, OFF_DISPATCH_PTR);
        asm.jmp_reg(Reg::Rsi);
        self.enter_trampoline = self.code.push(&asm.buf).expect("enter trampoline fits");
        self.code.align(16);
    }

    /// Reset the executable code buffer and dispatch table when no JIT frame is on the call stack.
    fn reset_code_cache(&mut self) {
        self.emit_trampolines();
        self.dispatch.fill(self.uncompiled_trampoline);
        self.ctx.code_line_bitmap.fill(0);
        self.code_word_bitmap.fill(0);
        self.needs_code_reset = false;
        self.stats.full_flushes += 1;
    }

    /// Invalidate all compiled blocks overlapping 4-byte physical RAM word `word`.
    #[inline]
    fn invalidate_word(&mut self, word: usize) {
        if word >= self.code_words() {
            return;
        }
        let w_idx = word >> 6;
        let w_bit = 1u64 << (word & 63);
        if (self.code_word_bitmap[w_idx] & w_bit) == 0 {
            return;
        }
        self.code_word_bitmap[w_idx] &= !w_bit;

        // If all 16 words in this 64-byte line are now clear, clear the L1 line-bitmap bit too.
        let line = word >> 4;
        let line_shift = (line & 3) * 16;
        if ((self.code_word_bitmap[w_idx] >> line_shift) & 0xFFFF) == 0 {
            self.ctx.code_line_bitmap[line >> 6] &= !(1u64 << (line & 63));
        }

        // Every block stays within a single 4 KiB page (1024 words) and has at most MAX_BLOCK_INSNS words.
        let page_start_word = word & !1023;
        let first_slot = word.saturating_sub(MAX_BLOCK_INSNS - 1).max(page_start_word);
        let end_slot = word + 1;
        self.dispatch[first_slot..end_slot].fill(self.uncompiled_trampoline);
        let kseg0_off = self.dispatch.len() / 2;
        self.dispatch[kseg0_off + first_slot..kseg0_off + end_slot]
            .fill(self.uncompiled_trampoline);
        self.stats.page_invalidations += 1;
        self.stats.last_inv_addr = (word as u32) << 2;
    }

    /// Invalidate all compiled blocks belonging to 4 KiB physical page `page`.
    #[inline]
    fn invalidate_page(&mut self, page: usize) {
        if page >= self.total_pages() || self.ctx.code_line_bitmap[page] == 0 {
            return;
        }
        self.ctx.code_line_bitmap[page] = 0;
        self.code_word_bitmap[page * 16..(page + 1) * 16].fill(0);
        let base = page * 1024;
        self.dispatch[base..base + 1024].fill(self.uncompiled_trampoline);
        let kseg0_base = (self.dispatch.len() / 2) + base;
        self.dispatch[kseg0_base..kseg0_base + 1024].fill(self.uncompiled_trampoline);
        self.stats.page_invalidations += 1;
        self.stats.last_inv_addr = (page as u32) << 12;
    }

    /// Drain pending bus RAM dirty ranges/pages or full flush flags into JIT dispatch state.
    /// Returns `true` if any compiled instruction word was invalidated.
    #[inline]
    fn drain_bus_dirty(&mut self, bus: &mut BusState) -> bool {
        if !bus.has_jit_dirty() {
            return false;
        }
        let (flush_all, ranges, range_count, dirty_pages) = bus.take_jit_dirty();
        if flush_all {
            self.invalidate_all();
            return true;
        }
        let ram_mask = self.ram_mask as usize;
        let code_words = self.code_words();
        let total_pages = self.total_pages();
        let mut hit = false;
        for &(start, len) in &ranges[..range_count] {
            if len == 0 {
                continue;
            }
            let first_w = ((start as usize) & ram_mask) >> 2;
            let last_w = (((start as usize) + (len as usize) - 1) & ram_mask) >> 2;
            let mut invalidate_word_span = |lo: usize, hi: usize| {
                let first_line = lo >> 4;
                let last_line = hi >> 4;
                let mut line = first_line;
                while line <= last_line {
                    // Fast-skip whole 4 KiB page (64 lines) when `code_line_bitmap[page] == 0`.
                    if (line & 63) == 0
                        && line + 63 <= last_line
                        && self.ctx.code_line_bitmap[line >> 6] == 0
                    {
                        line += 64;
                        continue;
                    }
                    if (self.ctx.code_line_bitmap[line >> 6] & (1u64 << (line & 63))) != 0 {
                        let w_lo = (line << 4).max(lo);
                        let w_hi = ((line << 4) + 15).min(hi);
                        for w in w_lo..=w_hi {
                            if (self.code_word_bitmap[w >> 6] & (1u64 << (w & 63))) != 0 {
                                self.invalidate_word(w);
                                self.stats.bus_dirty_hits += 1;
                                hit = true;
                            }
                        }
                    }
                    line += 1;
                }
            };
            if first_w <= last_w {
                invalidate_word_span(first_w, last_w);
            } else {
                invalidate_word_span(first_w, code_words - 1);
                invalidate_word_span(0, last_w);
            }
        }
        for (w, &mask) in dirty_pages.iter().enumerate() {
            let mut m = mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                let page = (w << 6) | b;
                if page < total_pages && self.ctx.code_line_bitmap[page] != 0 {
                    self.invalidate_page(page);
                    self.stats.bus_dirty_hits += 1;
                    hit = true;
                }
                m &= m - 1;
            }
        }
        hit
    }

    /// Compile the basic block starting at `start_pc`, returning its entry pointer or `None`
    /// if the first instruction requires direct interpreter execution.
    fn compile_block(&mut self, start_pc: u32, cpu: &Cpu, bus: &BusState) -> Option<*const u8> {
        let ram_mask = self.ram_mask;
        debug_assert!(is_jit_ram_pc(start_pc, ram_mask));

        let ram: &[u8] = &bus.ram;
        let page_end_pc = (start_pc & !0xFFF) + 0x1000;

        // Pass 1: collect decoded instructions for this basic block within the single 4 KiB page.
        let mut insns: [(u32, DecodedInstr); MAX_BLOCK_INSNS] =
            [(0, DecodedInstr::NOP); MAX_BLOCK_INSNS];
        let mut count: usize = 0;
        let mut ends_with_branch = false;

        let mut cur_pc = start_pc;
        let mut est_cycles: u32 = 0;
        let mut est_prev_line: u32 = u32::MAX;
        while count < MAX_BLOCK_INSNS && cur_pc < page_end_pc {
            if count > 0
                && est_cycles >= 48
                && !matches!(
                    insns[count - 1].1.op(),
                    op::LB
                        | op::LBU
                        | op::LH
                        | op::LHU
                        | op::LW
                        | op::LWL
                        | op::LWR
                        | op::MFC2
                        | op::CFC2
                )
            {
                break;
            }
            let phys = cur_pc & ram_mask;
            let idx = phys as usize;
            let ram_word = u32::from_le_bytes([ram[idx], ram[idx + 1], ram[idx + 2], ram[idx + 3]]);

            // Hardware L1 I-cache coherence check: if L1 currently holds a different word than RAM
            // (stale cache line after RAM write without FlushCache), stop before this instruction.
            if let Some(l1_word) = cpu.icache.peek_line_word(phys)
                && l1_word != ram_word
            {
                break;
            }

            let d = DecodedInstr::decode(ram_word);
            if needs_interp_always(d.op()) {
                break;
            }

            if is_branch_or_jump(d.op()) {
                // Branch delay slot must reside in the same 4 KiB page and fit in the block.
                let delay_pc = cur_pc.wrapping_add(4);
                if delay_pc >= page_end_pc || count + 2 > MAX_BLOCK_INSNS {
                    break;
                }
                let d_phys = delay_pc & ram_mask;
                let d_idx = d_phys as usize;
                let d_word = u32::from_le_bytes([
                    ram[d_idx],
                    ram[d_idx + 1],
                    ram[d_idx + 2],
                    ram[d_idx + 3],
                ]);
                if let Some(l1_word) = cpu.icache.peek_line_word(d_phys)
                    && l1_word != d_word
                {
                    break;
                }
                let delay_d = DecodedInstr::decode(d_word);
                // Do not compile branch-in-delay-slot or always-trapping delay slots.
                if is_branch_or_jump(delay_d.op()) || needs_interp_always(delay_d.op()) {
                    break;
                }
                insns[count] = (cur_pc, d);
                insns[count + 1] = (delay_pc, delay_d);
                count += 2;
                ends_with_branch = true;
                break;
            }

            insns[count] = (cur_pc, d);
            count += 1;
            let line = phys >> 4;
            est_cycles += 1 + if line != est_prev_line {
                est_prev_line = line;
                6
            } else {
                0
            };
            if matches!(
                d.op(),
                op::LB
                    | op::LBU
                    | op::LH
                    | op::LHU
                    | op::LW
                    | op::LWL
                    | op::LWR
                    | op::LWC2
                    | op::SWL
                    | op::SWR
            ) {
                est_cycles += 4;
            } else if matches!(d.op(), op::MFHI | op::MFLO) {
                est_cycles += 36;
            } else if d.op() == op::COP2_CMD {
                est_cycles += 44;
            }
            cur_pc = cur_pc.wrapping_add(4);
        }

        if count == 0 {
            return None;
        }

        // Compute conservative upper bound on cycles this block can consume without an MMIO limit change.
        let mut max_cycles: u32 = 0;
        let mut prev_line: u32 = u32::MAX;
        let mut saw_mf_hilo = false;
        for &(pc, d) in &insns[..count] {
            let line = (pc & ram_mask) >> 4;
            max_cycles += 1;
            if line != prev_line {
                max_cycles += 6; // max I-cache miss penalty (7 - 1)
                prev_line = line;
            }
            match d.op() {
                op::LB
                | op::LBU
                | op::LH
                | op::LHU
                | op::LW
                | op::LWL
                | op::LWR
                | op::LWC2
                | op::SWL
                | op::SWR => {
                    max_cycles += 4;
                }
                op::MULT | op::MULTU | op::DIV | op::DIVU => {
                    saw_mf_hilo = false;
                }
                op::MFHI | op::MFLO => {
                    if !saw_mf_hilo {
                        max_cycles += 36;
                        saw_mf_hilo = true;
                    }
                }
                op::COP2_CMD => {
                    max_cycles += 44;
                }
                _ => {}
            }
        }

        // Pre-compute the exact word mask needed in each 16-byte I-cache line touched by this block.
        let mut line_entry_mask: [u8; MAX_BLOCK_INSNS] = [0; MAX_BLOCK_INSNS];
        {
            let mut i = 0;
            while i < count {
                let line = (insns[i].0 & ram_mask) >> 4;
                let mut mask = 0u8;
                let mut j = i;
                while j < count && ((insns[j].0 & ram_mask) >> 4) == line {
                    let wi = ((insns[j].0 >> 2) & 3) as u8;
                    mask |= 1u8 << wi;
                    j += 1;
                }
                line_entry_mask[i] = mask;
                i = j;
            }
        }

        // Pass 2: emit x86_64 code for the block.
        let pgxp_active = bus.has_pgxp();
        let pgxp_cpu = bus.pgxp_needs_cpu();
        let (pgxp_bmp_ptr, pgxp_bmp_words) = bus.pgxp_ram_valid_bitmap();
        let has_pgxp_bitmap = pgxp_active
            && !pgxp_bmp_ptr.is_null()
            && pgxp_bmp_words >= (((ram_mask as usize) + 1) >> 2);
        let poll_loop_cycles =
            pure_polling_self_loop_cycles(start_pc, &insns[..count], ends_with_branch);
        self.asm.clear();
        let mut stubs: Vec<ColdStub> = Vec::with_capacity(16);

        // Block-entry budget check: if `r14 + max_cycles >= r15`, bail to `EXIT_NEAR_LIMIT`
        // so single-step execution crosses the peripheral event boundary at the exact cycle.
        self.asm.lea64_rm(Reg::Rax, Reg::R14, max_cycles as i32);
        self.asm.cmp64_rr(Reg::Rax, Reg::R15);
        let near_limit_patch = self.asm.jcc_rel32(Cc::Ae);
        stubs.push(ColdStub::NearLimit { from: near_limit_patch, pc: start_pc });

        if poll_loop_cycles.is_some() {
            self.asm.mov64_mr(Reg::Rbp, OFF_LOOP_START_CYCLE, Reg::R14);
        }

        let mut pending_load: Option<u8> = None;
        let mut pending_cycles: i32 = 0;
        let mut pgxp_track = PgxpBlockTrack::new();
        let main_count = if ends_with_branch { count - 2 } else { count };

        for i in 0..main_count {
            let (pc, d) = insns[i];
            if line_entry_mask[i] != 0 {
                emit_icache_line_check(
                    &mut self.asm,
                    &mut stubs,
                    pc,
                    ram_mask,
                    line_entry_mask[i],
                    pending_load,
                    pending_cycles,
                    false,
                );
            }
            pending_load = emit_insn(
                &mut self.asm,
                &mut stubs,
                pc,
                pc.wrapping_add(4),
                d,
                ram_mask,
                pending_load,
                &mut pending_cycles,
                false,
                pgxp_active,
                pgxp_cpu,
                has_pgxp_bitmap,
                &mut pgxp_track,
            );
        }

        if ends_with_branch {
            let (br_pc, br_d) = insns[count - 2];
            let (delay_pc, delay_d) = insns[count - 1];

            if line_entry_mask[count - 2] != 0 {
                emit_icache_line_check(
                    &mut self.asm,
                    &mut stubs,
                    br_pc,
                    ram_mask,
                    line_entry_mask[count - 2],
                    pending_load,
                    pending_cycles,
                    false,
                );
            }

            // Evaluate branch condition / target BEFORE committing `pending_load` or writing link.
            let branch_kind = emit_branch_eval(
                &mut self.asm,
                &mut stubs,
                br_pc,
                br_d,
                pending_load,
                pgxp_cpu,
                &mut pgxp_track,
            );
            // Branch instruction consumes 1 cycle (coalesced with subsequent delay slot).
            pending_cycles += 1;

            // Execute the branch delay slot instruction.
            if line_entry_mask[count - 1] != 0 {
                emit_icache_line_check(
                    &mut self.asm,
                    &mut stubs,
                    delay_pc,
                    ram_mask,
                    line_entry_mask[count - 1],
                    None,
                    pending_cycles,
                    true,
                );
            }
            let delay_load = emit_insn(
                &mut self.asm,
                &mut stubs,
                delay_pc,
                delay_pc.wrapping_add(4),
                delay_d,
                ram_mask,
                None,
                &mut pending_cycles,
                true,
                pgxp_active,
                pgxp_cpu,
                has_pgxp_bitmap,
                &mut pgxp_track,
            );
            flush_cycles(&mut self.asm, &mut pending_cycles);

            // Exit / chain to branch target (or fallthrough).
            if let Some(ld_reg) = delay_load {
                // Fast in-JIT single-step load-delay resolution: avoids leaving native execution
                // and copying 32 GPRs when the target instruction is a simple L1-cached op.
                self.asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                self.asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rax);
                self.asm.add32_ri(Reg::Rax, 4);
                self.asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
                self.asm.mov32_rm(Reg::Rcx, Reg::Rbp, OFF_PENDING_VAL);
                self.asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rcx);
                self.asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, ld_reg);
                self.asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                self.asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                self.asm.mov64_ri(Reg::Rax, jit_step_load_delay as *const () as usize as u64);
                self.asm.call_reg(Reg::Rax);
                self.asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                self.asm.test32_rr(Reg::Rax, Reg::Rax);
                let fallback = self.asm.jcc_rel32(Cc::E);
                stubs.push(ColdStub::LoadDelayExit { from: fallback });
                self.asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_PC);
                emit_indirect_chain(&mut self.asm, &mut stubs, ram_mask);
            } else {
                match branch_kind {
                    BranchKind::DirectAlways(target_pc) => {
                        if let Some(iter_cycles) = poll_loop_cycles
                            && target_pc == start_pc
                        {
                            emit_poll_loop_fast_forward(&mut self.asm, iter_cycles);
                        }
                        emit_direct_chain(&mut self.asm, start_pc, target_pc, ram_mask);
                    }
                    BranchKind::DirectCond { taken_pc, not_taken_pc } => {
                        self.asm.cmp8_mi(Reg::Rbp, OFF_BR_TAKEN, 0);
                        let not_taken_jmp = self.asm.jcc_rel32(Cc::E);
                        if let Some(iter_cycles) = poll_loop_cycles
                            && taken_pc == start_pc
                        {
                            emit_poll_loop_fast_forward(&mut self.asm, iter_cycles);
                        }
                        emit_direct_chain(&mut self.asm, start_pc, taken_pc, ram_mask);
                        self.asm.patch_here(not_taken_jmp);
                        emit_direct_chain(&mut self.asm, start_pc, not_taken_pc, ram_mask);
                    }
                    BranchKind::Indirect => {
                        self.asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                        emit_indirect_chain(&mut self.asm, &mut stubs, ram_mask);
                    }
                }
            }
        } else {
            flush_cycles(&mut self.asm, &mut pending_cycles);
            // Fallthrough at page boundary, MAX_BLOCK_INSNS, or before a special instruction.
            let next_pc = insns[count - 1].0.wrapping_add(4);
            if let Some(ld_reg) = pending_load {
                self.asm.mov32_mi(Reg::Rbp, OFF_PC, next_pc);
                self.asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, next_pc.wrapping_add(4));
                self.asm.mov32_rm(Reg::Rcx, Reg::Rbp, OFF_PENDING_VAL);
                self.asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rcx);
                self.asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, ld_reg);
                self.asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                self.asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                self.asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LOAD_DELAY);
                self.asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            } else {
                emit_direct_chain(&mut self.asm, start_pc, next_pc, ram_mask);
            }
        }

        // Emit all out-of-line cold stubs at the end of the block.
        emit_cold_stubs(&mut self.asm, &stubs, ram_mask, pgxp_active, pgxp_cpu);

        // Push compiled bytes into executable memory, resetting cache if full.
        // Safe: `compile_block` is only called from Rust between native entries (no live JIT stack).
        let ptr = match self.code.push(&self.asm.buf) {
            Some(p) => p,
            None => {
                self.reset_code_cache();
                self.code.push(&self.asm.buf).expect("single block fits in empty code cache")
            }
        };
        self.code.align(16);

        let slot = dispatch_slot(start_pc, ram_mask);
        self.dispatch[slot] = ptr;
        let first_word = ((start_pc & ram_mask) >> 2) as usize;
        let last_word = ((insns[count - 1].0 & ram_mask) >> 2) as usize;
        for w in first_word..=last_word {
            self.code_word_bitmap[w >> 6] |= 1u64 << (w & 63);
            let line = w >> 4;
            self.ctx.code_line_bitmap[line >> 6] |= 1u64 << (line & 63);
        }
        self.stats.blocks_compiled += 1;
        Some(ptr)
    }

    /// Execute one interpreter step and keep JIT invalidations in sync.
    #[inline]
    fn step_interp(&mut self, cpu: &mut Cpu, bus: &mut BusState) {
        cpu.icache.sync_line_if_dirty(cpu.pc & 0x7FFF_FFFF);
        cpu.step(bus);
        self.stats.interp_steps += 1;
        self.drain_bus_dirty(bus);
    }
}

impl CpuRunner for R3000Jit {
    fn debug_summary(&self) -> Option<String> {
        Some(format!(
            "blocks={} inv={} (smc={} bus={} last=0x{:06X}) flushes={} near_limit={} load_delay={} interp_steps={} code_kb={}",
            self.stats.blocks_compiled,
            self.stats.page_invalidations,
            self.stats.smc_hits,
            self.stats.bus_dirty_hits,
            self.stats.last_inv_addr,
            self.stats.full_flushes,
            self.stats.near_limit_exits,
            self.stats.load_delay_exits,
            self.stats.interp_steps,
            self.code.used() / 1024,
        ))
    }

    fn invalidate_all(&mut self) {
        // Defer `CodeMemory::reset()` until we are outside any active native JIT stack frame,
        // while immediately clearing dispatch slots so no stale block can be entered.
        self.dispatch.fill(self.uncompiled_trampoline);
        self.ctx.code_line_bitmap.fill(0);
        self.code_word_bitmap.fill(0);
        self.needs_code_reset = true;
    }

    fn run_until(&mut self, cpu: &mut Cpu, bus: &mut BusState, target_cycle: u64) {
        let bus_ram_mask = bus.ram_mask();
        if bus_ram_mask != self.ram_mask {
            self.configure_ram_mask(bus_ram_mask);
        }
        self.drain_bus_dirty(bus);
        if self.needs_code_reset {
            self.reset_code_cache();
        }

        let mut limit = target_cycle.min(bus.next_event());
        if cpu.cycles >= limit {
            return;
        }

        cpu.cop0.set_irq_pending(bus.irq_pending());

        while cpu.cycles < limit {
            let ram_mask = self.ram_mask;
            let can_jit = !cpu.cop0.interrupt_ready()
                && !cpu.cop0.in_user_mode()
                && !cpu.cop0.cache_isolated()
                && cpu.icache.enabled()
                && !cpu.in_delay_slot
                && cpu.load_delay.0 == 0
                && is_jit_ram_pc(cpu.pc, ram_mask);

            if !can_jit {
                self.step_interp(cpu, bus);
                limit = target_cycle.min(bus.next_event());
                cpu.cop0.set_irq_pending(bus.irq_pending());
                continue;
            }

            let slot = dispatch_slot(cpu.pc, ram_mask);
            let mut entry = self.dispatch[slot];
            if entry == self.uncompiled_trampoline {
                match self.compile_block(cpu.pc, cpu, bus) {
                    Some(ptr) => entry = ptr,
                    None => {
                        self.step_interp(cpu, bus);
                        limit = target_cycle.min(bus.next_event());
                        cpu.cop0.set_irq_pending(bus.irq_pending());
                        continue;
                    }
                }
            }

            // Populate JitContext once before entering the native compile-and-run loop.
            self.ctx.regs = cpu.regs;
            self.ctx.pc = cpu.pc;
            self.ctx.next_pc = cpu.next_pc;
            self.ctx.hi = cpu.hi;
            self.ctx.lo = cpu.lo;
            self.ctx.ram_mask = ram_mask;
            self.ctx.pgxp_mask = bus.pgxp_gpr_shadow_mask();
            self.ctx.pgxp_mask_ptr = bus.pgxp_gpr_shadow_mask_ptr();
            let (pgxp_bmp_ptr, pgxp_bmp_words) = bus.pgxp_ram_valid_bitmap();
            let ram_words = ((ram_mask as usize) + 1) >> 2;
            self.ctx.pgxp_ram_bitmap_ptr =
                if pgxp_bmp_words >= ram_words { pgxp_bmp_ptr } else { core::ptr::null() };
            self.ctx.load_delay_reg = 0;
            self.ctx.load_delay_val = 0;
            self.ctx.in_delay_slot = 0;
            self.ctx.branch_taken = 0;
            self.ctx.cu2_enabled = u8::from(cpu.cop0.cop2_usable());
            self.ctx.irq_or_slow_exit = 0;
            self.ctx.cycles = cpu.cycles;
            self.ctx.limit = limit;
            self.ctx.target_cycle = target_cycle;
            self.ctx.mult_div_ready_cycle = cpu.mult_div_ready_cycle;
            self.ctx.ram_ptr = bus.ram.as_mut_ptr();
            self.ctx.scratchpad_ptr = bus.scratchpad.as_mut_ptr();
            self.ctx.icache_lines_ptr = cpu.icache.lines_ptr();
            self.ctx.icache_dirty_ptr = cpu.icache.decoded_dirty_ptr();
            self.ctx.dispatch_ptr = self.dispatch.as_mut_ptr();
            self.ctx.cpu_ptr = core::ptr::from_mut(cpu);
            self.ctx.bus_ptr = core::ptr::from_mut(bus);

            // Fast inner loop: handle `EXIT_UNCOMPILED` without copying `regs` out and back.
            loop {
                self.ctx.exit_reason = EXIT_LIMIT_OR_IRQ;
                self.ctx.exit_trampoline = self.exit_trampoline;
                let jit_raw = core::ptr::from_mut(self);
                let enter_addr = self.enter_trampoline;
                // SAFETY: `enter_addr` points to our generated SysV AMD64 trampoline in RW->RX
                // `CodeMemory`. `ctx_ptr` is derived from `self.ctx` heap allocation; helpers
                // drop `&mut JitContext` before mutating `R3000Jit` fields.
                unsafe {
                    let ctx_ptr: *mut JitContext = &mut *(*jit_raw).ctx;
                    (*ctx_ptr).jit_ptr = jit_raw;
                    let enter: extern "sysv64" fn(*mut JitContext, *const u8) =
                        core::mem::transmute(enter_addr);
                    enter(ctx_ptr, entry);
                }

                if self.needs_code_reset {
                    self.reset_code_cache();
                }

                if self.ctx.exit_reason == EXIT_UNCOMPILED {
                    let next_pc = self.ctx.pc;
                    if is_jit_ram_pc(next_pc, ram_mask) {
                        let s = dispatch_slot(next_pc, ram_mask);
                        let e = self.dispatch[s];
                        if e != self.uncompiled_trampoline {
                            entry = e;
                            continue;
                        }
                        if let Some(ptr) = self.compile_block(next_pc, cpu, bus) {
                            entry = ptr;
                            continue;
                        }
                    }
                    self.ctx.exit_reason = EXIT_INTERP_STEP;
                }
                break;
            }

            // Clear ephemeral pointers before resuming Rust logic.
            self.ctx.cpu_ptr = core::ptr::null_mut();
            self.ctx.bus_ptr = core::ptr::null_mut();
            self.ctx.jit_ptr = core::ptr::null_mut();
            self.ctx.pgxp_mask_ptr = core::ptr::null();

            // Write back hot CPU state.
            cpu.regs = self.ctx.regs;
            cpu.regs[0] = 0;
            cpu.pc = self.ctx.pc;
            cpu.next_pc = self.ctx.next_pc;
            cpu.hi = self.ctx.hi;
            cpu.lo = self.ctx.lo;
            cpu.cycles = self.ctx.cycles;
            cpu.mult_div_ready_cycle = self.ctx.mult_div_ready_cycle;
            cpu.in_delay_slot = self.ctx.in_delay_slot != 0;
            cpu.branch_taken = self.ctx.branch_taken != 0;
            cpu.load_delay = if self.ctx.load_delay_reg != 0 {
                (self.ctx.load_delay_reg, self.ctx.load_delay_val)
            } else {
                (0, 0)
            };

            limit = target_cycle.min(bus.next_event());
            cpu.cop0.set_irq_pending(bus.irq_pending());

            match self.ctx.exit_reason {
                EXIT_NEAR_LIMIT => {
                    self.stats.near_limit_exits += 1;
                    // Cross the peripheral event horizon cycle-accurately, syncing only
                    // the L1 cache lines actually fetched by the tail instructions.
                    while cpu.cycles < limit {
                        cpu.icache.sync_line_if_dirty(cpu.pc & 0x7FFF_FFFF);
                        cpu.step(bus);
                        limit = target_cycle.min(bus.next_event());
                        if cpu.cycles >= limit {
                            break;
                        }
                    }
                    self.drain_bus_dirty(bus);
                    if self.needs_code_reset {
                        self.reset_code_cache();
                    }
                    cpu.cop0.set_irq_pending(bus.irq_pending());
                }
                EXIT_LOAD_DELAY if cpu.cycles < limit => {
                    self.stats.load_delay_exits += 1;
                    self.step_interp(cpu, bus);
                    limit = target_cycle.min(bus.next_event());
                    cpu.cop0.set_irq_pending(bus.irq_pending());
                }
                EXIT_INTERP_STEP if cpu.cycles < limit => {
                    self.step_interp(cpu, bus);
                    limit = target_cycle.min(bus.next_event());
                    cpu.cop0.set_irq_pending(bus.irq_pending());
                }
                _ => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Classification helpers
// ---------------------------------------------------------------------------

#[inline]
const fn is_branch_or_jump(opcode: u8) -> bool {
    matches!(
        opcode,
        op::JR
            | op::JALR
            | op::BLTZ
            | op::BGEZ
            | op::BLTZAL
            | op::BGEZAL
            | op::J
            | op::JAL
            | op::BEQ
            | op::BNE
            | op::BLEZ
            | op::BGTZ
    )
}

#[inline]
const fn needs_interp_always(opcode: u8) -> bool {
    matches!(
        opcode,
        op::SYSCALL
            | op::BREAK
            | op::MFC0
            | op::MTC0
            | op::RFE
            | op::COP0_RESERVED
            | op::COP2_RESERVED
            | op::COP_UNUSABLE
            | op::RESERVED
    )
}

#[derive(Clone, Copy)]
enum BranchKind {
    DirectAlways(u32),
    DirectCond { taken_pc: u32, not_taken_pc: u32 },
    Indirect,
}

#[derive(Clone, Copy)]
enum MemWidth {
    Byte,
    Half,
    Word,
}

#[derive(Clone, Copy)]
enum SlowStoreKind {
    Other,
    Swc2(u8),
    SwCpu(u8),
    ShCpu(u8),
}

#[derive(Clone, Copy)]
enum PgxpStubKind {
    CommitPending { preg: u8 },
    GprInvalidate { dst: u8, preg: u8 },
    GprMove { dst: u8, src: u8, preg: u8 },
    GprShift { dst: u8, src: u8, shamt: u8, kind: u8, preg: u8 },
    GprFlagOp { dst: u8, src_a: u8, src_b: u8, preg: u8 },
    GprAddOp { dst: u8, src_a: u8, src_b: u8, preg: u8 },
    LoadInvalidate { dst: u8, preg: u8 },
    Load { dst: u8, is_half: bool, preg: u8 },
    Store { src: u8, is_half: bool },
    InvalidateRam,
}

/// Compile-time intra-block PGXP GPR cleanliness tracker (used only when `pgxp_cpu == true`).
///
/// Bit `r` (`1..=31`) in `clean_gprs` is `1` when register `r` is provably guaranteed to have
/// no live PGXP shadow (`gpr_shadow[r].is_valid() == false`). Bit `0` (`$0`) is always `1`.
#[derive(Clone, Copy)]
struct PgxpBlockTrack {
    clean_gprs: u32,
    pending_result_clean: bool,
    pending_needs_commit: bool,
}

impl PgxpBlockTrack {
    #[inline(always)]
    const fn new() -> Self {
        Self { clean_gprs: 1, pending_result_clean: true, pending_needs_commit: false }
    }

    #[inline(always)]
    const fn is_clean(&self, reg: u8) -> bool {
        reg == 0 || (self.clean_gprs & (1u32 << (reg & 31))) != 0
    }

    #[inline(always)]
    const fn reg_bit(&self, reg: u8) -> u32 {
        if self.is_clean(reg) { 0 } else { 1u32 << (reg & 31) }
    }

    #[inline(always)]
    const fn pending_mask(&self, pending_load: Option<u8>) -> u32 {
        if self.pending_needs_commit { pgxp_pending_mask(pending_load) } else { 0 }
    }

    #[inline(always)]
    fn finish_commit_pending(&mut self, pending_load: Option<u8>, cancel_reg: u8) {
        if let Some(preg) = pending_load
            && preg != 0
            && preg != cancel_reg
        {
            if self.pending_result_clean {
                self.clean_gprs |= 1u32 << (preg & 31);
            } else {
                self.clean_gprs &= !(1u32 << (preg & 31));
            }
        }
        self.pending_result_clean = true;
        self.pending_needs_commit = false;
    }

    #[inline(always)]
    fn on_invalidate(&mut self, dst: u8, pending_load: Option<u8>) {
        self.finish_commit_pending(pending_load, dst);
        if dst != 0 {
            self.clean_gprs |= 1u32 << (dst & 31);
        }
    }

    #[inline(always)]
    fn on_propagate(&mut self, dst: u8, src_a: u8, src_b: u8, pending_load: Option<u8>) {
        let srcs_clean = self.is_clean(src_a) && self.is_clean(src_b);
        self.finish_commit_pending(pending_load, dst);
        if dst != 0 {
            if srcs_clean {
                self.clean_gprs |= 1u32 << (dst & 31);
            } else {
                self.clean_gprs &= !(1u32 << (dst & 31));
            }
        }
    }

    #[inline(always)]
    fn on_load_invalidate(&mut self, rt: u8, pending_load: Option<u8>) {
        self.finish_commit_pending(pending_load, rt);
        if rt != 0 {
            self.pending_result_clean = true;
            self.pending_needs_commit = !self.is_clean(rt);
        }
    }

    #[inline(always)]
    fn on_load_maybe_shadow(&mut self, rt: u8, pending_load: Option<u8>) {
        self.finish_commit_pending(pending_load, rt);
        if rt != 0 {
            self.pending_result_clean = false;
            self.pending_needs_commit = true;
        }
    }
}

enum ColdStub {
    NearLimit {
        from: Patch32,
        pc: u32,
    },
    ICacheMiss {
        from_tag: Patch32,
        from_valid: Patch32,
        resume: usize,
        pc: u32,
        phys_pc: u32,
        line_mask: u8,
        pending_load: Option<u8>,
        pending_cycles: i32,
        in_delay_slot: bool,
    },
    BailToInterp {
        from: Patch32,
        pc: u32,
        pending_load: Option<u8>,
        pending_cycles: i32,
        in_delay_slot: bool,
    },
    SlowLoad {
        from: Patch32,
        resume: usize,
        pc: u32,
        next_pc: u32,
        width: MemWidth,
        signed: bool,
        rt: u8,
        pending_load: Option<u8>,
        pending_cycles: i32,
        in_delay_slot: bool,
        pgxp_load: bool,
    },
    SlowStore {
        from: Patch32,
        resume: usize,
        pc: u32,
        next_pc: u32,
        width: MemWidth,
        store_kind: SlowStoreKind,
        pending_load: Option<u8>,
        pending_cycles: i32,
        in_delay_slot: bool,
    },
    SlowLwc2 {
        from: Patch32,
        resume: usize,
        next_pc: u32,
        rt: u8,
        pending_load: Option<u8>,
        in_delay_slot: bool,
    },
    SmcHit {
        from: Patch32,
        resume: usize,
        next_pc: u32,
        pending_load: Option<u8>,
        in_delay_slot: bool,
    },
    LoadDelayExit {
        from: Patch32,
    },
    SlowExitAfterLoad {
        from: Patch32,
        next_pc: u32,
        rt: u8,
        pending_load: Option<u8>,
        in_delay_slot: bool,
    },
    SlowExitAfterStore {
        from: Patch32,
        next_pc: u32,
        pending_load: Option<u8>,
        in_delay_slot: bool,
    },
    IndirectNonRam {
        from: Patch32,
    },
    Pgxp {
        from0: Patch32,
        from1: Option<Patch32>,
        resume: usize,
        kind: PgxpStubKind,
    },
}

// ---------------------------------------------------------------------------
// Code generation helpers
// ---------------------------------------------------------------------------

/// Load MIPS register `r` into host register `dst` (`$0` folds to `xor dst, dst`).
#[inline]
fn emit_load_gpr(asm: &mut Asm, dst: Reg, r: u8) {
    if r == 0 {
        asm.xor32_rr(dst, dst);
    } else {
        asm.mov32_rm(dst, Reg::Rbp, gpr_off(r));
    }
}

/// Commit a compile-time tracked `pending_load` into `regs[preg]`, unless cancelled by `skip_reg`.
#[inline]
fn emit_commit_pending(asm: &mut Asm, pending_load: Option<u8>, skip_reg: u8) {
    if let Some(preg) = pending_load
        && preg != 0
        && preg != skip_reg
    {
        asm.mov32_rm(Reg::R9, Reg::Rbp, OFF_PENDING_VAL);
        asm.mov32_mr(Reg::Rbp, gpr_off(preg), Reg::R9);
    }
}

#[inline(always)]
const fn pgxp_reg_bit(reg: u8) -> u32 {
    if reg == 0 { 0 } else { 1u32 << (reg & 31) }
}

#[inline(always)]
const fn pgxp_pending_mask(pending_load: Option<u8>) -> u32 {
    match pending_load {
        Some(preg) if preg != 0 => (1u32 << (preg & 31)) | 1,
        _ => 0,
    }
}

/// Inline PGXP CPU load-delay commit (used inside already-cold stubs).
fn emit_pgxp_commit_pending_inline(asm: &mut Asm, pending_load: Option<u8>) {
    let mask = pgxp_pending_mask(pending_load);
    if mask == 0 {
        return;
    }
    let preg = pending_load.unwrap_or(0);
    asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
    let skip = asm.jcc_rel32(Cc::E);
    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
    asm.mov32_ri(Reg::Rsi, u32::from(preg));
    asm.mov64_ri(Reg::Rax, jit_pgxp_commit_load_delay as *const () as usize as u64);
    asm.call_reg(Reg::Rax);
    asm.patch_here(skip);
}

/// Inline PGXP CPU non-LW load invalidation (used inside already-cold stubs).
fn emit_pgxp_load_invalidate_inline(asm: &mut Asm, dst: u8, pending_load: Option<u8>) {
    let mask = pgxp_reg_bit(dst) | pgxp_pending_mask(pending_load);
    if mask == 0 {
        return;
    }
    asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
    let skip = asm.jcc_rel32(Cc::E);
    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
    asm.mov32_ri(Reg::Rsi, u32::from(dst));
    asm.mov32_ri(Reg::Rdx, u32::from(pending_load.unwrap_or(0)));
    asm.mov64_ri(Reg::Rax, jit_pgxp_load_invalidate as *const () as usize as u64);
    asm.call_reg(Reg::Rax);
    asm.patch_here(skip);
}

/// Inline PGXP CPU `LW` / `LH` / `LHU` tracking (loaded value in `eax`, vaddr in `OFF_SCRATCH_VADDR`).
fn emit_pgxp_load_inline(asm: &mut Asm, dst: u8, is_half: bool, pending_load: Option<u8>) {
    asm.mov32_rr(Reg::Rcx, Reg::Rax);
    asm.mov32_rm(Reg::Rdx, Reg::Rbp, OFF_SCRATCH_VADDR);
    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
    asm.mov32_ri(Reg::Rsi, u32::from(dst));
    asm.mov32_ri(Reg::R8, u32::from(pending_load.unwrap_or(0)));
    let helper =
        if is_half { jit_pgxp_lh as *const () as usize } else { jit_pgxp_lw as *const () as usize };
    asm.mov64_ri(Reg::Rax, helper as u64);
    asm.call_reg(Reg::Rax);
}

/// Out-of-line guarded PGXP CPU load-delay commit (`Memory + CPU` mode).
fn emit_pgxp_commit_pending(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    let mask = track.pending_mask(pending_load);
    if mask != 0 {
        let preg = pending_load.unwrap_or(0);
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::CommitPending { preg },
        });
    }
    track.finish_commit_pending(pending_load, 0);
}

/// Out-of-line guarded PGXP CPU GPR invalidation (`Memory + CPU` mode).
fn emit_pgxp_gpr_invalidate(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    if dst == 0 {
        emit_pgxp_commit_pending(asm, stubs, pending_load, track);
        return;
    }
    let mask = track.reg_bit(dst) | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::GprInvalidate { dst, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_invalidate(dst, pending_load);
}

/// Out-of-line guarded PGXP CPU verbatim GPR move (`dst <- src`, result value in `eax`).
fn emit_pgxp_gpr_move(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    src: u8,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    if dst == 0 {
        emit_pgxp_commit_pending(asm, stubs, pending_load, track);
        return;
    }
    if track.is_clean(src) {
        emit_pgxp_gpr_invalidate(asm, stubs, dst, pending_load, track);
        return;
    }
    let mask = track.reg_bit(dst) | track.reg_bit(src) | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::GprMove { dst, src, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_propagate(dst, src, 0, pending_load);
}

/// Out-of-line guarded PGXP CPU `SLL` / `SRA` / `SRL` propagation (result value in `eax`).
#[allow(clippy::too_many_arguments)]
fn emit_pgxp_gpr_shift(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    src: u8,
    shamt: u8,
    kind: u8, // 0 = SLL, 1 = SRA, 2 = SRL
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    if dst == 0 {
        emit_pgxp_commit_pending(asm, stubs, pending_load, track);
        return;
    }
    if track.is_clean(src) {
        emit_pgxp_gpr_invalidate(asm, stubs, dst, pending_load, track);
        return;
    }
    let mask = track.reg_bit(dst) | track.reg_bit(src) | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::GprShift { dst, src, shamt, kind, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_propagate(dst, src, 0, pending_load);
}

/// Out-of-line guarded PGXP CPU bitwise flag/halfword-pack propagation (result value in `eax`).
#[allow(clippy::too_many_arguments)]
fn emit_pgxp_gpr_flag_op(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    src_a: u8,
    src_b: u8,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    if dst == 0 {
        emit_pgxp_commit_pending(asm, stubs, pending_load, track);
        return;
    }
    if track.is_clean(src_a) && track.is_clean(src_b) {
        emit_pgxp_gpr_invalidate(asm, stubs, dst, pending_load, track);
        return;
    }
    let mask = track.reg_bit(dst)
        | track.reg_bit(src_a)
        | track.reg_bit(src_b)
        | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::GprFlagOp { dst, src_a, src_b, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_propagate(dst, src_a, src_b, pending_load);
}

/// Out-of-line guarded PGXP CPU additive/subtractive offset/recombine propagation (result value in `eax`).
#[allow(clippy::too_many_arguments)]
fn emit_pgxp_gpr_add_op(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    src_a: u8,
    src_b: u8,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    if dst == 0 {
        emit_pgxp_commit_pending(asm, stubs, pending_load, track);
        return;
    }
    if track.is_clean(src_a) && track.is_clean(src_b) {
        emit_pgxp_gpr_invalidate(asm, stubs, dst, pending_load, track);
        return;
    }
    let mask = track.reg_bit(dst)
        | track.reg_bit(src_a)
        | track.reg_bit(src_b)
        | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::GprAddOp { dst, src_a, src_b, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_propagate(dst, src_a, src_b, pending_load);
}

/// Out-of-line guarded PGXP CPU non-LW load invalidation (`LB`/`LBU`/`LWL`/`LWR`/`CFC2`/`MFC2`).
fn emit_pgxp_load_invalidate(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    dst: u8,
    pending_load: Option<u8>,
    track: &mut PgxpBlockTrack,
) {
    let mask = track.reg_bit(dst) | track.pending_mask(pending_load);
    if mask != 0 {
        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, mask);
        let call = asm.jcc_rel32(Cc::Ne);
        let resume = asm.pos();
        stubs.push(ColdStub::Pgxp {
            from0: call,
            from1: None,
            resume,
            kind: PgxpStubKind::LoadInvalidate { dst, preg: pending_load.unwrap_or(0) },
        });
    }
    track.on_load_invalidate(dst, pending_load);
}

/// Out-of-line bitmap-guarded PGXP RAM shadow invalidation (RAM offset in `eax`, preserved).
fn emit_pgxp_invalidate_ram_guarded(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    has_pgxp_bitmap: bool,
) {
    let call = if has_pgxp_bitmap {
        asm.mov64_rm(Reg::Rsi, Reg::Rbp, OFF_PGXP_RAM_BITMAP_PTR);
        asm.mov32_rr(Reg::Rcx, Reg::Rax);
        asm.shr32_ri(Reg::Rcx, 2);
        asm.bt64_mdr(Reg::Rsi, 0, Reg::Rcx);
        asm.jcc_rel32(Cc::B) // CF == 1 -> jump to cold invalidation stub!
    } else {
        asm.jmp_rel32()
    };
    let resume = asm.pos();
    stubs.push(ColdStub::Pgxp {
        from0: call,
        from1: None,
        resume,
        kind: PgxpStubKind::InvalidateRam,
    });
}

/// Flush coalesced cycle count into `r14`.
#[inline]
fn flush_cycles(asm: &mut Asm, pending_cycles: &mut i32) {
    if *pending_cycles != 0 {
        asm.add64_ri(Reg::R14, *pending_cycles);
        *pending_cycles = 0;
    }
}

/// Detect a mathematically pure side-effect-free polling self-loop (`BEQ`/`BNE` branching back
/// to `start_pc`) where every written register is overwritten independently of prior iterations.
/// Returns the exact L1-hit + Main-RAM cycle count for one iteration if provably pure.
fn pure_polling_self_loop_cycles(
    start_pc: u32,
    insns: &[(u32, DecodedInstr)],
    ends_with_branch: bool,
) -> Option<u32> {
    if !ends_with_branch || insns.len() < 2 {
        return None;
    }
    let (br_pc, br_d) = insns[insns.len() - 2];
    if !matches!(br_d.op(), op::BEQ | op::BNE) {
        return None;
    }
    let taken_pc = br_pc.wrapping_add(4).wrapping_add(br_d.imm());
    if taken_pc != start_pc {
        return None;
    }
    let mut read_before_write: u32 = 0;
    let mut written: u32 = 0;
    let mut pending_ld: u8 = 0;
    let mut ram_loads: u32 = 0;

    for &(pc, d) in insns {
        let is_br = pc == br_pc;
        let (r1, r2, w, is_load) = match d.op() {
            op::NOP => (0, 0, 0, false),
            op::LUI => (0, 0, d.rt_u8(), false),
            op::ADDIU | op::SLTI | op::SLTIU | op::ANDI | op::ORI | op::XORI => {
                (d.rs_u8(), 0, d.rt_u8(), false)
            }
            op::ADDU
            | op::SUBU
            | op::AND
            | op::OR
            | op::XOR
            | op::NOR
            | op::SLT
            | op::SLTU
            | op::SLLV
            | op::SRLV
            | op::SRAV => (d.rs_u8(), d.rt_u8(), d.rd_u8(), false),
            op::SLL | op::SRL | op::SRA => (0, d.rt_u8(), d.rd_u8(), false),
            op::LB | op::LBU | op::LH | op::LHU | op::LW => {
                ram_loads += 1;
                (d.rs_u8(), 0, d.rt_u8(), true)
            }
            op::BEQ | op::BNE if is_br => (d.rs_u8(), d.rt_u8(), 0, false),
            _ => return None,
        };
        for r in [r1, r2] {
            if r != 0 {
                let bit = 1u32 << r;
                if (written & bit) == 0 {
                    read_before_write |= bit;
                }
            }
        }
        if pending_ld != 0 && pending_ld != w {
            written |= 1u32 << pending_ld;
        }
        if is_load {
            pending_ld = w;
        } else {
            pending_ld = 0;
            if w != 0 {
                written |= 1u32 << w;
            }
        }
    }
    if pending_ld != 0 || (read_before_write & written) != 0 {
        return None;
    }
    Some(insns.len() as u32 + ram_loads * 4)
}

/// Emit bit-exact cycle fast-forwarding on a taken pure-polling self-loop back-edge.
///
/// Only fast-forwards when the completed iteration took exactly `iter_cycles` (proving every
/// fetch was an L1 hit and every load was Main RAM with zero MMIO side effects).
fn emit_poll_loop_fast_forward(asm: &mut Asm, iter_cycles: u32) {
    // rcx = r14 - loop_start_cycle; verify exact L1-hit + RAM iteration cost.
    asm.mov64_rr(Reg::Rcx, Reg::R14);
    asm.mov64_rm(Reg::Rax, Reg::Rbp, OFF_LOOP_START_CYCLE);
    asm.sub64_rr(Reg::Rcx, Reg::Rax);
    asm.cmp32_ri(Reg::Rcx, iter_cycles as i32);
    let skip_ff = asm.jcc_rel32(Cc::Ne);

    // rem = (r15 - 1) - r14; if rem >= iter_cycles, advance r14 by (rem / iter_cycles) * iter_cycles.
    asm.mov64_rr(Reg::Rax, Reg::R15);
    asm.sub64_ri(Reg::Rax, 1);
    asm.sub64_rr(Reg::Rax, Reg::R14);
    let no_rem = asm.jcc_rel32(Cc::Be);
    if iter_cycles.is_power_of_two() {
        asm.and32_ri(Reg::Rax, !(iter_cycles - 1));
        asm.add64_rr(Reg::R14, Reg::Rax);
    } else {
        asm.mov64_rr(Reg::R8, Reg::Rax);
        asm.xor32_rr(Reg::Rdx, Reg::Rdx);
        asm.div64_r(Reg::Rcx);
        asm.sub64_rr(Reg::R8, Reg::Rdx);
        asm.add64_rr(Reg::R14, Reg::R8);
    }
    asm.patch_here(no_rem);
    asm.patch_here(skip_ff);
}

/// Emit an inline L1 I-cache tag + valid-mask check for a 16-byte line entered at `pc`.
#[allow(clippy::too_many_arguments)]
fn emit_icache_line_check(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    pc: u32,
    ram_mask: u32,
    line_mask: u8,
    pending_load: Option<u8>,
    pending_cycles: i32,
    in_delay_slot: bool,
) {
    let phys_pc = pc & ram_mask;
    let line_idx = ((phys_pc >> 4) & 0xFF) as i32;
    let tag = phys_pc & 0xFFFF_F000;
    let line_off = line_idx * 64;

    asm.mov64_rm(Reg::Rax, Reg::Rbp, OFF_ICACHE_LINES_PTR);
    asm.cmp32_mi(Reg::Rax, line_off, tag);
    let miss_tag = asm.jcc_rel32(Cc::Ne);

    let miss_valid = if line_mask == 0x0F {
        asm.cmp8_mi(Reg::Rax, line_off + 4, 0x0F);
        asm.jcc_rel32(Cc::Ne)
    } else if line_mask.is_power_of_two() {
        asm.test8_mi(Reg::Rax, line_off + 4, line_mask);
        asm.jcc_rel32(Cc::E)
    } else {
        asm.movzx8_rm(Reg::Rcx, Reg::Rax, line_off + 4);
        asm.and32_ri(Reg::Rcx, u32::from(line_mask));
        asm.cmp32_ri(Reg::Rcx, i32::from(line_mask));
        asm.jcc_rel32(Cc::Ne)
    };

    let resume = asm.pos();
    stubs.push(ColdStub::ICacheMiss {
        from_tag: miss_tag,
        from_valid: miss_valid,
        resume,
        pc,
        phys_pc,
        line_mask,
        pending_load,
        pending_cycles,
        in_delay_slot,
    });
}

/// Emit direct chain to a compile-time constant `target_pc` (using a direct relative
/// jump for tight self-loops where `target_pc == start_pc`).
fn emit_direct_chain(asm: &mut Asm, start_pc: u32, target_pc: u32, ram_mask: u32) {
    if target_pc == start_pc {
        asm.jmp_to(0);
    } else if is_jit_ram_pc(target_pc, ram_mask) {
        let slot_off = (dispatch_slot(target_pc, ram_mask) * 8) as i32;
        asm.mov32_mi(Reg::Rbp, OFF_PC, target_pc);
        asm.jmp_mem64(Reg::Rbx, slot_off);
    } else {
        asm.mov32_mi(Reg::Rbp, OFF_PC, target_pc);
        asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, target_pc.wrapping_add(4));
        asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT_OR_IRQ);
        asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
    }
}

/// Emit indirect chain to runtime `eax = target_pc`.
fn emit_indirect_chain(asm: &mut Asm, stubs: &mut Vec<ColdStub>, ram_mask: u32) {
    let reject_mask = !(ram_mask | 0x8000_0000) | 3;
    asm.test32_ri(Reg::Rax, reject_mask);
    let non_ram = asm.jcc_rel32(Cc::Ne);
    stubs.push(ColdStub::IndirectNonRam { from: non_ram });

    // slot = ((eax >> 31) << shift) | ((eax & ram_mask) >> 2)
    let shift = ram_mask.count_ones() - 2;
    let lo_mask = ram_mask >> 2;
    let hi_shift = (31 - shift) as u8;
    let hi_mask = 1u32 << shift;
    asm.mov32_rr(Reg::Rcx, Reg::Rax);
    asm.shr32_ri(Reg::Rcx, 2);
    asm.and32_ri(Reg::Rcx, lo_mask);
    asm.mov32_rr(Reg::Rdx, Reg::Rax);
    asm.shr32_ri(Reg::Rdx, hi_shift);
    asm.and32_ri(Reg::Rdx, hi_mask);
    asm.or32_rr(Reg::Rcx, Reg::Rdx);

    asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rax);
    asm.jmp_mem64_sib(Reg::Rbx, Reg::Rcx, 8, 0);
}

/// Evaluate a branch or jump instruction, storing `br_target` and `br_taken` in `JitContext`,
/// committing `pending_load`, and writing any link register (`JAL`/`JALR`/`BLTZAL`/`BGEZAL`).
fn emit_branch_eval(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    br_pc: u32,
    d: DecodedInstr,
    pending_load: Option<u8>,
    pgxp_cpu: bool,
    pgxp_track: &mut PgxpBlockTrack,
) -> BranchKind {
    let delay_pc = br_pc.wrapping_add(4);
    let fallthrough_pc = br_pc.wrapping_add(8);

    match d.op() {
        op::J => {
            let target = (delay_pc & 0xF000_0000) | d.imm();
            asm.mov32_mi(Reg::Rbp, OFF_BR_TARGET, target);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            BranchKind::DirectAlways(target)
        }
        op::JAL => {
            let target = (delay_pc & 0xF000_0000) | d.imm();
            asm.mov32_mi(Reg::Rbp, OFF_BR_TARGET, target);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 31);
            asm.mov32_mi(Reg::Rbp, gpr_off(31), fallthrough_pc);
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, 31, pending_load, pgxp_track);
            }
            BranchKind::DirectAlways(target)
        }
        op::JR => {
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.mov32_mr(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            BranchKind::Indirect
        }
        op::JALR => {
            let rd = d.rd_u8();
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.mov32_mr(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mi(Reg::Rbp, gpr_off(rd), fallthrough_pc);
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rd, pending_load, pgxp_track);
            }
            BranchKind::Indirect
        }
        op::BEQ if d.rs_u8() == d.rt_u8() => {
            let taken_pc = delay_pc.wrapping_add(d.imm());
            asm.mov32_mi(Reg::Rbp, OFF_BR_TARGET, taken_pc);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            BranchKind::DirectAlways(taken_pc)
        }
        op::BEQ | op::BNE | op::BLEZ | op::BGTZ | op::BLTZ | op::BGEZ | op::BLTZAL | op::BGEZAL => {
            let taken_pc = delay_pc.wrapping_add(d.imm());
            let cc = match d.op() {
                op::BEQ => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
                    asm.cmp32_rr(Reg::Rax, Reg::Rcx);
                    Cc::E
                }
                op::BNE => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
                    asm.cmp32_rr(Reg::Rax, Reg::Rcx);
                    Cc::Ne
                }
                op::BLEZ => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    asm.cmp32_ri(Reg::Rax, 0);
                    Cc::Le
                }
                op::BGTZ => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    asm.cmp32_ri(Reg::Rax, 0);
                    Cc::G
                }
                op::BLTZ | op::BLTZAL => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    asm.test32_rr(Reg::Rax, Reg::Rax);
                    Cc::S
                }
                op::BGEZ | op::BGEZAL => {
                    emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                    asm.test32_rr(Reg::Rax, Reg::Rax);
                    Cc::Ns
                }
                _ => unreachable!(),
            };

            // Compute `edx = taken (0 or 1)` and select `br_target = taken ? taken_pc : fallthrough_pc`.
            asm.setcc_zext32(cc, Reg::Rdx);
            asm.mov8_mr(Reg::Rbp, OFF_BR_TAKEN, Reg::Rdx);
            asm.mov32_ri(Reg::Rax, fallthrough_pc);
            asm.mov32_ri(Reg::Rcx, taken_pc);
            asm.test32_rr(Reg::Rdx, Reg::Rdx);
            asm.cmov64(Cc::Ne, Reg::Rax, Reg::Rcx);
            asm.mov32_mr(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);

            let is_link = matches!(d.op(), op::BLTZAL | op::BGEZAL);
            if is_link {
                emit_commit_pending(asm, pending_load, 31);
                asm.mov32_mi(Reg::Rbp, gpr_off(31), fallthrough_pc);
                if pgxp_cpu {
                    emit_pgxp_gpr_invalidate(asm, stubs, 31, pending_load, pgxp_track);
                }
            } else {
                emit_commit_pending(asm, pending_load, 0);
                if pgxp_cpu {
                    emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
                }
            }

            BranchKind::DirectCond { taken_pc, not_taken_pc: fallthrough_pc }
        }
        _ => unreachable!("non-branch passed to emit_branch_eval"),
    }
}

/// Emit a single non-branch MIPS instruction. Returns the new `pending_load` register (if any).
#[allow(clippy::too_many_arguments)]
fn emit_insn(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    pc: u32,
    next_pc: u32,
    d: DecodedInstr,
    ram_mask: u32,
    pending_load: Option<u8>,
    pending_cycles: &mut i32,
    in_delay_slot: bool,
    pgxp_active: bool,
    pgxp_cpu: bool,
    has_pgxp_bitmap: bool,
    pgxp_track: &mut PgxpBlockTrack,
) -> Option<u8> {
    match d.op() {
        op::NOP => {
            *pending_cycles += 1;
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }

        // --- Shifts ---
        op::SLL => {
            let rd = d.rd_u8();
            let rt = d.rt_u8();
            let sh = d.shamt() as u8;
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, rt);
            asm.shl32_ri(Reg::Rax, sh);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                if sh == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_shift(asm, stubs, rd, rt, sh, 0, pending_load, pgxp_track);
                }
            }
            None
        }
        op::SRL => {
            let rd = d.rd_u8();
            let rt = d.rt_u8();
            let sh = d.shamt() as u8;
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, rt);
            asm.shr32_ri(Reg::Rax, sh);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                if sh == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_shift(asm, stubs, rd, rt, sh, 2, pending_load, pgxp_track);
                }
            }
            None
        }
        op::SRA => {
            let rd = d.rd_u8();
            let rt = d.rt_u8();
            let sh = d.shamt() as u8;
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, rt);
            asm.sar32_ri(Reg::Rax, sh);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                if sh == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_shift(asm, stubs, rd, rt, sh, 1, pending_load, pgxp_track);
                }
            }
            None
        }
        op::SLLV | op::SRLV | op::SRAV => {
            let rd = d.rd_u8();
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, d.rt_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rs_u8());
            match d.op() {
                op::SLLV => asm.shl32_cl(Reg::Rax),
                op::SRLV => asm.shr32_cl(Reg::Rax),
                op::SRAV => asm.sar32_cl(Reg::Rax),
                _ => unreachable!(),
            }
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rd, pending_load, pgxp_track);
            }
            None
        }

        // --- HI/LO & Multiply/Divide ---
        op::MFHI | op::MFLO => {
            let rd = d.rd_u8();
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            asm.mov64_rm(Reg::Rax, Reg::Rbp, OFF_MULT_DIV_READY);
            asm.cmp64_rr(Reg::R14, Reg::Rax);
            asm.cmov64(Cc::B, Reg::R14, Reg::Rax);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                let src_off = if d.op() == op::MFHI { OFF_HI } else { OFF_LO };
                asm.mov32_rm(Reg::Rax, Reg::Rbp, src_off);
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rd, pending_load, pgxp_track);
            }
            None
        }
        op::MTHI | op::MTLO => {
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            let dst_off = if d.op() == op::MTHI { OFF_HI } else { OFF_LO };
            asm.mov32_mr(Reg::Rbp, dst_off, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::MULT | op::MULTU => {
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            asm.mov32_rr(Reg::R8, Reg::Rax); // preserve rs_val for latency calc
            if d.op() == op::MULT {
                asm.imul32_r(Reg::Rcx);
            } else {
                asm.mul32_r(Reg::Rcx);
            }
            asm.mov32_mr(Reg::Rbp, OFF_LO, Reg::Rax);
            asm.mov32_mr(Reg::Rbp, OFF_HI, Reg::Rdx);
            // Compute exact hardware latency (6 / 9 / 13 cycles) branchlessly.
            if d.op() == op::MULT {
                asm.mov32_rr(Reg::Rdx, Reg::R8);
                asm.sar32_ri(Reg::Rdx, 31);
                asm.xor32_rr(Reg::R8, Reg::Rdx);
            }
            asm.mov32_ri(Reg::Rax, 13);
            asm.mov32_ri(Reg::Rdx, 9);
            asm.cmp32_ri(Reg::R8, 0x0010_0000);
            asm.cmov64(Cc::B, Reg::Rax, Reg::Rdx);
            asm.mov32_ri(Reg::Rdx, 6);
            asm.cmp32_ri(Reg::R8, 0x0000_0800);
            asm.cmov64(Cc::B, Reg::Rax, Reg::Rdx);
            asm.add64_rr(Reg::Rax, Reg::R14);
            asm.mov64_mr(Reg::Rbp, OFF_MULT_DIV_READY, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::DIV => {
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            asm.test32_rr(Reg::Rcx, Reg::Rcx);
            let div_zero = asm.jcc_rel32(Cc::E);
            asm.cmp32_ri(Reg::Rax, i32::MIN);
            let do_div1 = asm.jcc_rel32(Cc::Ne);
            asm.cmp32_ri(Reg::Rcx, -1);
            let div_ovf = asm.jcc_rel32(Cc::E);

            asm.patch_here(do_div1);
            asm.cdq();
            asm.idiv32_r(Reg::Rcx);
            let done1 = asm.jmp_rel32();

            asm.patch_here(div_zero);
            asm.mov32_rr(Reg::Rdx, Reg::Rax); // hi = n
            asm.test32_rr(Reg::Rax, Reg::Rax);
            asm.mov32_ri(Reg::Rax, 0xFFFF_FFFF);
            asm.mov32_ri(Reg::Rcx, 1);
            asm.cmov64(Cc::S, Reg::Rax, Reg::Rcx); // lo = (n < 0) ? 1 : -1
            let done2 = asm.jmp_rel32();

            asm.patch_here(div_ovf);
            asm.mov32_ri(Reg::Rax, 0x8000_0000);
            asm.xor32_rr(Reg::Rdx, Reg::Rdx);

            asm.patch_here(done1);
            asm.patch_here(done2);
            asm.mov32_mr(Reg::Rbp, OFF_LO, Reg::Rax);
            asm.mov32_mr(Reg::Rbp, OFF_HI, Reg::Rdx);
            asm.lea64_rm(Reg::Rax, Reg::R14, 36);
            asm.mov64_mr(Reg::Rbp, OFF_MULT_DIV_READY, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::DIVU => {
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            asm.test32_rr(Reg::Rcx, Reg::Rcx);
            let div_zero = asm.jcc_rel32(Cc::E);
            asm.xor32_rr(Reg::Rdx, Reg::Rdx);
            asm.div32_r(Reg::Rcx);
            let done = asm.jmp_rel32();

            asm.patch_here(div_zero);
            asm.mov32_rr(Reg::Rdx, Reg::Rax);
            asm.mov32_ri(Reg::Rax, 0xFFFF_FFFF);

            asm.patch_here(done);
            asm.mov32_mr(Reg::Rbp, OFF_LO, Reg::Rax);
            asm.mov32_mr(Reg::Rbp, OFF_HI, Reg::Rdx);
            asm.lea64_rm(Reg::Rax, Reg::R14, 36);
            asm.mov64_mr(Reg::Rbp, OFF_MULT_DIV_READY, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }

        // --- R-type ALU ---
        op::ADD | op::SUB => {
            let rd = d.rd_u8();
            let rs = d.rs_u8();
            let rt = d.rt_u8();
            emit_load_gpr(asm, Reg::Rax, rs);
            emit_load_gpr(asm, Reg::Rcx, rt);
            if d.op() == op::ADD {
                asm.add32_rr(Reg::Rax, Reg::Rcx);
            } else {
                asm.sub32_rr(Reg::Rax, Reg::Rcx);
            }
            let ovf = asm.jcc_rel32(Cc::O);
            stubs.push(ColdStub::BailToInterp {
                from: ovf,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });
            *pending_cycles += 1;
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                if d.op() == op::ADD {
                    if rt == 0 {
                        emit_pgxp_gpr_move(asm, stubs, rd, rs, pending_load, pgxp_track);
                    } else if rs == 0 {
                        emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                    } else {
                        emit_pgxp_gpr_add_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                    }
                } else if rt == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rd, rs, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_add_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                }
            }
            None
        }
        op::ADDU | op::SUBU | op::AND | op::OR | op::XOR | op::NOR => {
            let rd = d.rd_u8();
            let rs = d.rs_u8();
            let rt = d.rt_u8();
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, rs);
            emit_load_gpr(asm, Reg::Rcx, rt);
            match d.op() {
                op::ADDU => asm.add32_rr(Reg::Rax, Reg::Rcx),
                op::SUBU => asm.sub32_rr(Reg::Rax, Reg::Rcx),
                op::AND => asm.and32_rr(Reg::Rax, Reg::Rcx),
                op::OR => asm.or32_rr(Reg::Rax, Reg::Rcx),
                op::XOR => asm.xor32_rr(Reg::Rax, Reg::Rcx),
                op::NOR => {
                    asm.or32_rr(Reg::Rax, Reg::Rcx);
                    asm.not32(Reg::Rax);
                }
                _ => unreachable!(),
            }
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                match d.op() {
                    op::ADDU => {
                        if rt == 0 {
                            emit_pgxp_gpr_move(asm, stubs, rd, rs, pending_load, pgxp_track);
                        } else if rs == 0 {
                            emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                        } else {
                            emit_pgxp_gpr_add_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                        }
                    }
                    op::SUBU => {
                        if rt == 0 {
                            emit_pgxp_gpr_move(asm, stubs, rd, rs, pending_load, pgxp_track);
                        } else {
                            emit_pgxp_gpr_add_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                        }
                    }
                    op::OR => {
                        if rt == 0 || rs == rt {
                            emit_pgxp_gpr_move(asm, stubs, rd, rs, pending_load, pgxp_track);
                        } else if rs == 0 {
                            emit_pgxp_gpr_move(asm, stubs, rd, rt, pending_load, pgxp_track);
                        } else {
                            emit_pgxp_gpr_flag_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                        }
                    }
                    op::AND | op::XOR => {
                        emit_pgxp_gpr_flag_op(asm, stubs, rd, rs, rt, pending_load, pgxp_track);
                    }
                    _ => emit_pgxp_gpr_invalidate(asm, stubs, rd, pending_load, pgxp_track),
                }
            }
            None
        }
        op::SLT | op::SLTU => {
            let rd = d.rd_u8();
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            asm.cmp32_rr(Reg::Rax, Reg::Rcx);
            asm.setcc_zext32(if d.op() == op::SLT { Cc::L } else { Cc::B }, Reg::Rax);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rd, pending_load, pgxp_track);
            }
            None
        }

        // --- I-type ALU ---
        op::ADDI => {
            let rt = d.rt_u8();
            let rs = d.rs_u8();
            emit_load_gpr(asm, Reg::Rax, rs);
            asm.add32_ri(Reg::Rax, d.imm() as i32);
            let ovf = asm.jcc_rel32(Cc::O);
            stubs.push(ColdStub::BailToInterp {
                from: ovf,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });
            *pending_cycles += 1;
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            if pgxp_cpu {
                if d.imm() == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rt, rs, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_add_op(asm, stubs, rt, rs, 0, pending_load, pgxp_track);
                }
            }
            None
        }
        op::ADDIU => {
            let rt = d.rt_u8();
            let rs = d.rs_u8();
            *pending_cycles += 1;
            if rs == 0 {
                asm.mov32_ri(Reg::Rax, d.imm());
            } else {
                emit_load_gpr(asm, Reg::Rax, rs);
                if d.imm() != 0 {
                    asm.add32_ri(Reg::Rax, d.imm() as i32);
                }
            }
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            if pgxp_cpu {
                if d.imm() == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rt, rs, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_add_op(asm, stubs, rt, rs, 0, pending_load, pgxp_track);
                }
            }
            None
        }
        op::SLTI | op::SLTIU => {
            let rt = d.rt_u8();
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.cmp32_ri(Reg::Rax, d.imm() as i32);
            asm.setcc_zext32(if d.op() == op::SLTI { Cc::L } else { Cc::B }, Reg::Rax);
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rt, pending_load, pgxp_track);
            }
            None
        }
        op::ANDI | op::ORI | op::XORI => {
            let rt = d.rt_u8();
            let rs = d.rs_u8();
            *pending_cycles += 1;
            emit_load_gpr(asm, Reg::Rax, rs);
            match d.op() {
                op::ANDI => asm.and32_ri(Reg::Rax, d.imm()),
                op::ORI => asm.or32_ri(Reg::Rax, d.imm()),
                op::XORI => asm.xor32_ri(Reg::Rax, d.imm()),
                _ => unreachable!(),
            }
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            if pgxp_cpu {
                if matches!(d.op(), op::ORI | op::XORI) && d.imm() == 0 {
                    emit_pgxp_gpr_move(asm, stubs, rt, rs, pending_load, pgxp_track);
                } else {
                    emit_pgxp_gpr_flag_op(asm, stubs, rt, rs, 0, pending_load, pgxp_track);
                }
            }
            None
        }
        op::LUI => {
            let rt = d.rt_u8();
            *pending_cycles += 1;
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mi(Reg::Rbp, gpr_off(rt), d.imm());
            }
            if pgxp_cpu {
                emit_pgxp_gpr_invalidate(asm, stubs, rt, pending_load, pgxp_track);
            }
            None
        }

        // --- Loads ---
        op::LB | op::LBU | op::LH | op::LHU | op::LW => {
            let (width, signed, test_mask) = match d.op() {
                op::LB => (MemWidth::Byte, true, 0x7F80_0000u32),
                op::LBU => (MemWidth::Byte, false, 0x7F80_0000u32),
                op::LH => (MemWidth::Half, true, 0x7F80_0001u32),
                op::LHU => (MemWidth::Half, false, 0x7F80_0001u32),
                op::LW => (MemWidth::Word, false, 0x7F80_0003u32),
                _ => unreachable!(),
            };
            let rt = d.rt_u8();
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            if pgxp_cpu && matches!(width, MemWidth::Word | MemWidth::Half) {
                asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
            }
            asm.test32_ri(Reg::Rax, test_mask);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM path: flush coalesced cycles + 1 fetch + 4 RAM load cycles.
            let pre_cycles = *pending_cycles;
            *pending_cycles = 0;
            asm.and32_ri(Reg::Rax, ram_mask);
            asm.add64_ri(Reg::R14, pre_cycles + 5);
            if pgxp_cpu && matches!(width, MemWidth::Word | MemWidth::Half) {
                let is_half = matches!(width, MemWidth::Half);
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                match (width, signed) {
                    (MemWidth::Half, true) => asm.movsx16_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    (MemWidth::Half, false) => asm.movzx16_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    _ => asm.mov32_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                }
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                }
                // Straight-line fast path: branch out-of-line only if GPR shadow or RAM bitmap hits.
                let gpr_mask = pgxp_track.reg_bit(rt) | pgxp_track.pending_mask(pending_load);
                let (from0, from1) = if has_pgxp_bitmap {
                    let gpr_hit = if gpr_mask != 0 {
                        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, gpr_mask);
                        Some(asm.jcc_rel32(Cc::Ne))
                    } else {
                        None
                    };
                    asm.mov64_rm(Reg::Rsi, Reg::Rbp, OFF_PGXP_RAM_BITMAP_PTR);
                    asm.shr32_ri(Reg::Rcx, 2);
                    asm.bt64_mdr(Reg::Rsi, 0, Reg::Rcx);
                    let bmp_hit = asm.jcc_rel32(Cc::B); // CF == 1 -> shadow present!
                    match gpr_hit {
                        Some(g) => (g, Some(bmp_hit)),
                        None => (bmp_hit, None),
                    }
                } else {
                    (asm.jmp_rel32(), None)
                };
                let resume = asm.pos();
                stubs.push(ColdStub::Pgxp {
                    from0,
                    from1,
                    resume,
                    kind: PgxpStubKind::Load { dst: rt, is_half, preg: pending_load.unwrap_or(0) },
                });
                stubs.push(ColdStub::SlowLoad {
                    from: slow,
                    resume,
                    pc,
                    next_pc,
                    width,
                    signed,
                    rt,
                    pending_load,
                    pending_cycles: pre_cycles,
                    in_delay_slot,
                    pgxp_load: true,
                });
                pgxp_track.on_load_maybe_shadow(rt, pending_load);
            } else {
                match (width, signed) {
                    (MemWidth::Byte, true) => asm.movsx8_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    (MemWidth::Byte, false) => asm.movzx8_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    (MemWidth::Half, true) => asm.movsx16_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    (MemWidth::Half, false) => asm.movzx16_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                    (MemWidth::Word, _) => asm.mov32_rm_idx(Reg::Rax, Reg::R12, Reg::Rax),
                }

                let resume = asm.pos();
                stubs.push(ColdStub::SlowLoad {
                    from: slow,
                    resume,
                    pc,
                    next_pc,
                    width,
                    signed,
                    rt,
                    pending_load,
                    pending_cycles: pre_cycles,
                    in_delay_slot,
                    pgxp_load: false,
                });

                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                }
                if pgxp_cpu {
                    emit_pgxp_load_invalidate(asm, stubs, rt, pending_load, pgxp_track);
                }
            }
            if rt != 0 { Some(rt) } else { None }
        }

        op::LWL | op::LWR => {
            let rt = d.rt_u8();
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            emit_load_gpr(asm, Reg::Rsi, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rsi, d.imm() as i32);
            }
            // LWL/LWR merge against the pending load value if targeting the same register!
            if pending_load == Some(rt) && rt != 0 {
                asm.mov32_rm(Reg::Rdx, Reg::Rbp, OFF_PENDING_VAL);
            } else {
                emit_load_gpr(asm, Reg::Rdx, rt);
            }
            asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            let helper = if d.op() == op::LWL {
                jit_lwl as *const () as usize
            } else {
                jit_lwr as *const () as usize
            };
            asm.mov64_ri(Reg::Rax, helper as u64);
            asm.call_reg(Reg::Rax);
            asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
            asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);

            asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
            let slow_exit = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::SlowExitAfterLoad {
                from: slow_exit,
                next_pc,
                rt,
                pending_load,
                in_delay_slot,
            });

            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
            }
            if pgxp_cpu {
                emit_pgxp_load_invalidate(asm, stubs, rt, pending_load, pgxp_track);
            }
            if rt != 0 { Some(rt) } else { None }
        }

        // --- Stores ---
        op::SB | op::SH | op::SW => {
            let (width, test_mask) = match d.op() {
                op::SB => (MemWidth::Byte, 0x7F80_0000u32),
                op::SH => (MemWidth::Half, 0x7F80_0001u32),
                op::SW => (MemWidth::Word, 0x7F80_0003u32),
                _ => unreachable!(),
            };
            let rt = d.rt_u8();
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            emit_load_gpr(asm, Reg::Rdx, rt);
            asm.test32_ri(Reg::Rax, test_mask);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM store + 2-level SMC bitmap check.
            let pre_cycles = *pending_cycles;
            *pending_cycles = 0;
            asm.and32_ri(Reg::Rax, ram_mask);
            asm.add64_ri(Reg::R14, pre_cycles + 1);
            match width {
                MemWidth::Byte => asm.mov8_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
                MemWidth::Half => asm.mov16_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
                MemWidth::Word => asm.mov32_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
            }
            if pgxp_cpu && matches!(width, MemWidth::Word | MemWidth::Half) {
                let is_half = matches!(width, MemWidth::Half);
                let reg_bit = pgxp_track.reg_bit(rt);
                if reg_bit == 0 {
                    // `rt` is provably clean -> store can only invalidate an existing RAM shadow!
                    emit_pgxp_invalidate_ram_guarded(asm, stubs, has_pgxp_bitmap);
                } else {
                    let (from0, from1) = if has_pgxp_bitmap {
                        asm.test32_mi(Reg::Rbp, OFF_PGXP_MASK, reg_bit);
                        let gpr_hit = asm.jcc_rel32(Cc::Ne);
                        asm.mov64_rm(Reg::Rsi, Reg::Rbp, OFF_PGXP_RAM_BITMAP_PTR);
                        asm.mov32_rr(Reg::Rcx, Reg::Rax);
                        asm.shr32_ri(Reg::Rcx, 2);
                        asm.bt64_mdr(Reg::Rsi, 0, Reg::Rcx);
                        let bmp_hit = asm.jcc_rel32(Cc::B); // CF == 1 -> shadow present!
                        (gpr_hit, Some(bmp_hit))
                    } else {
                        (asm.jmp_rel32(), None)
                    };
                    let resume_store = asm.pos();
                    stubs.push(ColdStub::Pgxp {
                        from0,
                        from1,
                        resume: resume_store,
                        kind: PgxpStubKind::Store { src: rt, is_half },
                    });
                }
            } else if pgxp_active {
                emit_pgxp_invalidate_ram_guarded(asm, stubs, has_pgxp_bitmap);
            }
            asm.mov32_rr(Reg::Rcx, Reg::Rax);
            asm.shr32_ri(Reg::Rcx, 6);
            asm.bt64_mdr(Reg::Rbp, OFF_CODE_LINE_BITMAP, Reg::Rcx);
            let smc = asm.jcc_rel32(Cc::B); // CF == 1 (jc)

            let resume = asm.pos();
            stubs.push(ColdStub::SmcHit {
                from: smc,
                resume,
                next_pc,
                pending_load,
                in_delay_slot,
            });
            stubs.push(ColdStub::SlowStore {
                from: slow,
                resume,
                pc,
                next_pc,
                width,
                store_kind: if pgxp_cpu && matches!(width, MemWidth::Word) {
                    SlowStoreKind::SwCpu(rt)
                } else if pgxp_cpu && matches!(width, MemWidth::Half) {
                    SlowStoreKind::ShCpu(rt)
                } else {
                    SlowStoreKind::Other
                },
                pending_load,
                pending_cycles: pre_cycles,
                in_delay_slot,
            });

            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }

        op::SWL | op::SWR => {
            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            emit_load_gpr(asm, Reg::Rsi, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rsi, d.imm() as i32);
            }
            emit_load_gpr(asm, Reg::Rdx, d.rt_u8());
            asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            let helper = if d.op() == op::SWL {
                jit_swl as *const () as usize
            } else {
                jit_swr as *const () as usize
            };
            asm.mov64_ri(Reg::Rax, helper as u64);
            asm.call_reg(Reg::Rax);
            asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
            asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);

            asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
            let slow_exit = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::SlowExitAfterStore {
                from: slow_exit,
                next_pc,
                pending_load,
                in_delay_slot,
            });

            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }

        // --- COP2 (GTE) ---
        op::COP2_CMD => {
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp {
                from: no_cu2,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            *pending_cycles += 1;
            flush_cycles(asm, pending_cycles);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, d.imm());
            asm.mov64_ri(Reg::Rax, jit_cop2_command as *const () as usize as u64);
            asm.call_reg(Reg::Rax);
            asm.add64_rr(Reg::R14, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::MFC2 | op::CFC2 => {
            let rt = d.rt_u8();
            let gte_reg = d.rd_u8();
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp {
                from: no_cu2,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            *pending_cycles += 1;
            if pgxp_cpu && d.op() == op::MFC2 && (12..=15).contains(&(gte_reg & 31)) {
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov32_ri(Reg::Rdx, u32::from(gte_reg));
                asm.mov32_ri(Reg::Rcx, u32::from(pending_load.unwrap_or(0)));
                asm.mov64_ri(Reg::Rax, jit_cop2_mfc2_cpu as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                }
                pgxp_track.on_load_maybe_shadow(rt, pending_load);
            } else {
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(gte_reg));
                let helper = if d.op() == op::MFC2 {
                    jit_cop2_read_data as *const () as usize
                } else {
                    jit_cop2_read_ctrl as *const () as usize
                };
                asm.mov64_ri(Reg::Rax, helper as u64);
                asm.call_reg(Reg::Rax);
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                }
                if pgxp_cpu {
                    emit_pgxp_load_invalidate(asm, stubs, rt, pending_load, pgxp_track);
                }
            }
            if rt != 0 { Some(rt) } else { None }
        }
        op::MTC2 | op::CTC2 => {
            let rt = d.rt_u8();
            let gte_reg = d.rd_u8();
            let gte_tracks_pgxp = (12..=19).contains(&(gte_reg & 31));
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp {
                from: no_cu2,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            *pending_cycles += 1;
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, u32::from(gte_reg));
            emit_load_gpr(asm, Reg::Rdx, rt);
            if d.op() == op::MTC2 && pgxp_cpu && gte_tracks_pgxp {
                asm.mov32_ri(Reg::Rcx, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_mtc2_cpu as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
            } else {
                let helper = if d.op() == op::MTC2 {
                    if pgxp_active && gte_tracks_pgxp {
                        jit_cop2_mtc2 as *const () as usize
                    } else {
                        jit_cop2_write_data as *const () as usize
                    }
                } else {
                    jit_cop2_write_ctrl as *const () as usize
                };
                asm.mov64_ri(Reg::Rax, helper as u64);
                asm.call_reg(Reg::Rax);
            }
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::LWC2 => {
            let rt = d.rt_u8();
            let gte_tracks_pgxp = (12..=19).contains(&(rt & 31));
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp {
                from: no_cu2,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            asm.test32_ri(Reg::Rax, 3);
            let misalign = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::BailToInterp {
                from: misalign,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            flush_cycles(asm, pending_cycles);
            asm.test32_ri(Reg::Rax, 0x7F80_0000);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM read -> COP2 data register write.
            asm.and32_ri(Reg::Rax, ram_mask);
            asm.add64_ri(Reg::R14, 5);
            if pgxp_active && gte_tracks_pgxp {
                asm.mov32_rm_idx(Reg::Rcx, Reg::R12, Reg::Rax);
                asm.mov32_rr(Reg::Rdx, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_lwc2 as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
            } else {
                asm.mov32_rm_idx(Reg::Rdx, Reg::R12, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
            }

            let resume = asm.pos();
            stubs.push(ColdStub::SlowLwc2 {
                from: slow,
                resume,
                next_pc,
                rt,
                pending_load,
                in_delay_slot,
            });
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }
        op::SWC2 => {
            let rt = d.rt_u8();
            let gte_is_sxy = (12..=15).contains(&(rt & 31));
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp {
                from: no_cu2,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            asm.test32_ri(Reg::Rax, 3);
            let misalign = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::BailToInterp {
                from: misalign,
                pc,
                pending_load,
                pending_cycles: *pending_cycles,
                in_delay_slot,
            });

            let pre_cycles = *pending_cycles;
            *pending_cycles = 0;
            let slow = if pgxp_active && gte_is_sxy {
                asm.test32_ri(Reg::Rax, 0x7F80_0000);
                let slow = asm.jcc_rel32(Cc::Ne);

                asm.and32_ri(Reg::Rax, ram_mask);
                asm.add64_ri(Reg::R14, pre_cycles + 1);
                asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                asm.mov32_rr(Reg::Rdx, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_swc2_ram as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov32_rr(Reg::Rdx, Reg::Rax);
                asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR);
                asm.mov32_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx);
                slow
            } else {
                asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_read_data as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov32_rr(Reg::Rdx, Reg::Rax); // val
                asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR); // vaddr

                asm.test32_ri(Reg::Rax, 0x7F80_0000);
                let slow = asm.jcc_rel32(Cc::Ne);

                asm.and32_ri(Reg::Rax, ram_mask);
                asm.add64_ri(Reg::R14, pre_cycles + 1);
                asm.mov32_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx);
                if pgxp_active {
                    emit_pgxp_invalidate_ram_guarded(asm, stubs, has_pgxp_bitmap);
                }
                slow
            };
            asm.mov32_rr(Reg::Rcx, Reg::Rax);
            asm.shr32_ri(Reg::Rcx, 6);
            asm.bt64_mdr(Reg::Rbp, OFF_CODE_LINE_BITMAP, Reg::Rcx);
            let smc = asm.jcc_rel32(Cc::B);

            let resume = asm.pos();
            stubs.push(ColdStub::SmcHit {
                from: smc,
                resume,
                next_pc,
                pending_load,
                in_delay_slot,
            });
            stubs.push(ColdStub::SlowStore {
                from: slow,
                resume,
                pc,
                next_pc,
                width: MemWidth::Word,
                store_kind: if pgxp_active && gte_is_sxy {
                    SlowStoreKind::Swc2(rt)
                } else {
                    SlowStoreKind::Other
                },
                pending_load,
                pending_cycles: pre_cycles,
                in_delay_slot,
            });
            emit_commit_pending(asm, pending_load, 0);
            if pgxp_cpu {
                emit_pgxp_commit_pending(asm, stubs, pending_load, pgxp_track);
            }
            None
        }

        _ => unreachable!("unexpected opcode in emit_insn: {}", d.op()),
    }
}

/// Emit common bailout sequence to `EXIT_INTERP_STEP` at `pc`.
fn emit_bail_to_interp_body(
    asm: &mut Asm,
    pc: u32,
    pending_load: Option<u8>,
    pending_cycles: i32,
    in_delay_slot: bool,
) {
    if pending_cycles != 0 {
        asm.add64_ri(Reg::R14, pending_cycles);
    }
    asm.mov32_mi(Reg::Rbp, OFF_PC, pc);
    if in_delay_slot {
        asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
        asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
        asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 1);
        asm.movzx8_rm(Reg::Rax, Reg::Rbp, OFF_BR_TAKEN);
        asm.mov8_mr(Reg::Rbp, OFF_BRANCH_TAKEN, Reg::Rax);
        asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
    } else {
        asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, pc.wrapping_add(4));
        asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        if let Some(preg) = pending_load {
            asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, preg);
            asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_PENDING_VAL);
            asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
        } else {
            asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        }
    }
    asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_INTERP_STEP);
    asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// Emit clean `EXIT_LIMIT_OR_IRQ` sequence after an instruction has already completed.
fn emit_post_insn_exit(asm: &mut Asm, next_pc: u32, in_delay_slot: bool) {
    if in_delay_slot {
        asm.mov32_rm(Reg::Rcx, Reg::Rbp, OFF_BR_TARGET);
        asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rcx);
        asm.add32_ri(Reg::Rcx, 4);
        asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rcx);
    } else {
        asm.mov32_mi(Reg::Rbp, OFF_PC, next_pc);
        asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, next_pc.wrapping_add(4));
    }
    asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
    asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
    asm.mov8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
    asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT_OR_IRQ);
    asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
}

/// Emit all queued cold stubs at the tail of the block and patch jumps.
fn emit_cold_stubs(
    asm: &mut Asm,
    stubs: &[ColdStub],
    ram_mask: u32,
    pgxp_active: bool,
    pgxp_cpu: bool,
) {
    for stub in stubs {
        match *stub {
            ColdStub::NearLimit { from, pc } => {
                asm.patch_here(from);
                asm.mov32_mi(Reg::Rbp, OFF_PC, pc);
                asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, pc.wrapping_add(4));
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_NEAR_LIMIT);
                asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            }
            ColdStub::ICacheMiss {
                from_tag,
                from_valid,
                resume,
                pc,
                phys_pc,
                line_mask,
                pending_load,
                pending_cycles,
                in_delay_slot,
            } => {
                // Fast inline tag-miss refill (99.9% of L1 I-cache misses): `rax` already holds
                // `icache_lines_ptr`, `r12` holds `ram_ptr`, and `phys_pc` is a compile-time constant.
                let line_idx = ((phys_pc >> 4) & 0xFF) as i32;
                let w0 = ((phys_pc >> 2) & 3) as usize;
                let tag = phys_pc & 0xFFFF_F000;
                let line_off = line_idx * 64;
                let ram_base = (phys_pc & ram_mask & !0xF) as i32;
                let new_valid = (0x0Fu8 << w0) & 0x0F;
                let extra_cycles = (2 + (4 - w0)) as i32;

                asm.patch_here(from_tag);
                asm.mov32_mi(Reg::Rax, line_off, tag);
                asm.mov8_mi(Reg::Rax, line_off + 4, new_valid);
                match w0 {
                    0 => {
                        asm.mov64_rm(Reg::Rcx, Reg::R12, ram_base);
                        asm.mov64_mr(Reg::Rax, line_off + 40, Reg::Rcx);
                        asm.mov64_rm(Reg::Rcx, Reg::R12, ram_base + 8);
                        asm.mov64_mr(Reg::Rax, line_off + 48, Reg::Rcx);
                    }
                    1 => {
                        asm.mov32_rm(Reg::Rcx, Reg::R12, ram_base + 4);
                        asm.mov32_mr(Reg::Rax, line_off + 44, Reg::Rcx);
                        asm.mov64_rm(Reg::Rcx, Reg::R12, ram_base + 8);
                        asm.mov64_mr(Reg::Rax, line_off + 48, Reg::Rcx);
                    }
                    2 => {
                        asm.mov64_rm(Reg::Rcx, Reg::R12, ram_base + 8);
                        asm.mov64_mr(Reg::Rax, line_off + 48, Reg::Rcx);
                    }
                    _ => {
                        asm.mov32_rm(Reg::Rcx, Reg::R12, ram_base + 12);
                        asm.mov32_mr(Reg::Rax, line_off + 52, Reg::Rcx);
                    }
                }
                asm.mov64_rm(Reg::Rcx, Reg::Rbp, OFF_ICACHE_DIRTY_PTR);
                asm.or8_mi(Reg::Rcx, line_idx >> 3, 1u8 << (line_idx & 7));
                asm.add64_ri(Reg::R14, extra_cycles);
                asm.jmp_to(resume);

                // Cold tag-matched valid-mask miss (<0.1%): partial-line refill or isolated_write bailout.
                asm.patch_here(from_valid);
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, phys_pc);
                asm.mov32_ri(Reg::Rdx, u32::from(line_mask));
                asm.mov64_ri(Reg::Rax, jit_icache_miss as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.cmp32_ri(Reg::Rax, -1);
                let bail = asm.jcc_rel32(Cc::E);
                asm.add64_rr(Reg::R14, Reg::Rax);
                asm.jmp_to(resume);

                asm.patch_here(bail);
                emit_bail_to_interp_body(asm, pc, pending_load, pending_cycles, in_delay_slot);
            }
            ColdStub::BailToInterp { from, pc, pending_load, pending_cycles, in_delay_slot } => {
                asm.patch_here(from);
                emit_bail_to_interp_body(asm, pc, pending_load, pending_cycles, in_delay_slot);
            }
            ColdStub::SlowLoad {
                from,
                resume,
                pc,
                next_pc,
                width,
                signed,
                rt,
                pending_load,
                pending_cycles,
                in_delay_slot,
                pgxp_load,
            } => {
                asm.patch_here(from);
                // Alignment check before incrementing fetch cycle.
                let misalign = match width {
                    MemWidth::Byte => None,
                    MemWidth::Half => {
                        asm.test32_ri(Reg::Rax, 1);
                        Some(asm.jcc_rel32(Cc::Ne))
                    }
                    MemWidth::Word => {
                        asm.test32_ri(Reg::Rax, 3);
                        Some(asm.jcc_rel32(Cc::Ne))
                    }
                };

                // Safe to flush coalesced cycles + 1 fetch cycle now.
                asm.add64_ri(Reg::R14, pending_cycles + 1);

                // Inline Scratchpad fast path (`0x1F80_0000..0x1F80_03FF` or `0x9F80_0000..0x9F80_03FF`).
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                asm.and32_ri(Reg::Rcx, 0x7FFF_FC00);
                asm.cmp32_ri(Reg::Rcx, 0x1F80_0000);
                let not_sp = asm.jcc_rel32(Cc::Ne);
                asm.and32_ri(Reg::Rax, 0x3FF);
                match (width, signed) {
                    (MemWidth::Byte, true) => asm.movsx8_rm_idx(Reg::Rax, Reg::R13, Reg::Rax),
                    (MemWidth::Byte, false) => asm.movzx8_rm_idx(Reg::Rax, Reg::R13, Reg::Rax),
                    (MemWidth::Half, true) => asm.movsx16_rm_idx(Reg::Rax, Reg::R13, Reg::Rax),
                    (MemWidth::Half, false) => asm.movzx16_rm_idx(Reg::Rax, Reg::R13, Reg::Rax),
                    (MemWidth::Word, _) => asm.mov32_rm_idx(Reg::Rax, Reg::R13, Reg::Rax),
                }
                let sp_finish = if pgxp_load {
                    Some(asm.jmp_rel32())
                } else {
                    asm.jmp_to(resume);
                    None
                };

                // General slow helper (MMIO, BIOS ROM, KSEG1 RAM, 0xFFFE_0130).
                asm.patch_here(not_sp);
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rax);
                let helper = match width {
                    MemWidth::Byte => jit_read8_slow as *const () as usize,
                    MemWidth::Half => jit_read16_slow as *const () as usize,
                    MemWidth::Word => jit_read32_slow as *const () as usize,
                };
                asm.mov64_ri(Reg::Rax, helper as u64);
                asm.call_reg(Reg::Rax);
                match (width, signed) {
                    (MemWidth::Byte, true) => {
                        asm.shl32_ri(Reg::Rax, 24);
                        asm.sar32_ri(Reg::Rax, 24);
                    }
                    (MemWidth::Half, true) => {
                        asm.shl32_ri(Reg::Rax, 16);
                        asm.sar32_ri(Reg::Rax, 16);
                    }
                    _ => {}
                }
                asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
                asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
                let do_exit = asm.jcc_rel32(Cc::Ne);
                if let Some(sp_jmp) = sp_finish {
                    asm.patch_here(sp_jmp);
                    emit_commit_pending(asm, pending_load, rt);
                    if rt != 0 {
                        asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                    }
                    emit_pgxp_load_inline(asm, rt, matches!(width, MemWidth::Half), pending_load);
                }
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, rt);
                    asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
                } else {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                }
                if pgxp_load {
                    emit_pgxp_load_inline(asm, rt, matches!(width, MemWidth::Half), pending_load);
                } else if pgxp_cpu {
                    emit_pgxp_load_invalidate_inline(asm, rt, pending_load);
                }
                emit_post_insn_exit(asm, next_pc, in_delay_slot);

                if let Some(m) = misalign {
                    asm.patch_here(m);
                    emit_bail_to_interp_body(asm, pc, pending_load, pending_cycles, in_delay_slot);
                }
            }
            ColdStub::SlowStore {
                from,
                resume,
                pc,
                next_pc,
                width,
                store_kind,
                pending_load,
                pending_cycles,
                in_delay_slot,
            } => {
                asm.patch_here(from);
                let misalign = match width {
                    MemWidth::Byte => None,
                    MemWidth::Half => {
                        asm.test32_ri(Reg::Rax, 1);
                        Some(asm.jcc_rel32(Cc::Ne))
                    }
                    MemWidth::Word => {
                        asm.test32_ri(Reg::Rax, 3);
                        Some(asm.jcc_rel32(Cc::Ne))
                    }
                };

                asm.add64_ri(Reg::R14, pending_cycles + 1);

                // `SWC2` (`SXY0..SXYP`, PGXP active) defers reading the GTE register until the
                // fast/slow branch so the Main RAM fast path can fuse read + notify into 1 FFI call.
                if let SlowStoreKind::Swc2(rt) = store_kind {
                    asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                    asm.mov32_ri(Reg::Rsi, u32::from(rt));
                    asm.mov64_ri(Reg::Rax, jit_cop2_read_data as *const () as usize as u64);
                    asm.call_reg(Reg::Rax);
                    asm.mov32_rr(Reg::Rdx, Reg::Rax);
                    asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR);
                }

                // Inline Scratchpad fast path.
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                asm.and32_ri(Reg::Rcx, 0x7FFF_FC00);
                asm.cmp32_ri(Reg::Rcx, 0x1F80_0000);
                let not_sp = asm.jcc_rel32(Cc::Ne);
                asm.and32_ri(Reg::Rax, 0x3FF);
                match width {
                    MemWidth::Byte => asm.mov8_mr_idx(Reg::R13, Reg::Rax, Reg::Rdx),
                    MemWidth::Half => asm.mov16_mr_idx(Reg::R13, Reg::Rax, Reg::Rdx),
                    MemWidth::Word => asm.mov32_mr_idx(Reg::R13, Reg::Rax, Reg::Rdx),
                }
                if pgxp_active {
                    match store_kind {
                        SlowStoreKind::Swc2(rt) => {
                            asm.mov32_rr(Reg::Rcx, Reg::Rdx);
                            asm.or32_ri(Reg::Rax, 0x1F80_0000);
                            asm.mov32_rr(Reg::Rdx, Reg::Rax);
                            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                            asm.mov32_ri(Reg::Rsi, u32::from(rt));
                            asm.mov64_ri(
                                Reg::Rax,
                                jit_cop2_swc2_notify as *const () as usize as u64,
                            );
                            asm.call_reg(Reg::Rax);
                        }
                        SlowStoreKind::SwCpu(rt) => {
                            asm.mov32_rr(Reg::Rcx, Reg::Rdx);
                            asm.or32_ri(Reg::Rax, 0x1F80_0000);
                            asm.mov32_rr(Reg::Rdx, Reg::Rax);
                            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                            asm.mov32_ri(Reg::Rsi, u32::from(rt));
                            asm.mov64_ri(Reg::Rax, jit_pgxp_sw as *const () as usize as u64);
                            asm.call_reg(Reg::Rax);
                        }
                        SlowStoreKind::ShCpu(rt) => {
                            asm.mov32_rr(Reg::Rcx, Reg::Rdx);
                            asm.or32_ri(Reg::Rax, 0x1F80_0000);
                            asm.mov32_rr(Reg::Rdx, Reg::Rax);
                            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                            asm.mov32_ri(Reg::Rsi, u32::from(rt));
                            asm.mov64_ri(Reg::Rax, jit_pgxp_sh as *const () as usize as u64);
                            asm.call_reg(Reg::Rax);
                        }
                        SlowStoreKind::Other => {
                            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                            asm.mov32_rr(Reg::Rsi, Reg::Rax);
                            asm.mov64_ri(
                                Reg::Rax,
                                jit_pgxp_invalidate_sp as *const () as usize as u64,
                            );
                            asm.call_reg(Reg::Rax);
                        }
                    }
                }
                asm.jmp_to(resume);

                // General slow helper (MMIO, DMA, KSEG1 RAM, 0xFFFE_0130).
                asm.patch_here(not_sp);
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rax);
                // `edx` already holds the value to write.
                match store_kind {
                    SlowStoreKind::Swc2(rt) if pgxp_active => {
                        asm.mov32_ri(Reg::Rcx, u32::from(rt));
                        asm.mov64_ri(Reg::Rax, jit_swc2_write32_slow as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    SlowStoreKind::SwCpu(rt) if pgxp_cpu => {
                        asm.mov32_ri(Reg::Rcx, u32::from(rt));
                        asm.mov64_ri(Reg::Rax, jit_sw_write32_slow as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    SlowStoreKind::ShCpu(rt) if pgxp_cpu => {
                        asm.mov32_ri(Reg::Rcx, u32::from(rt));
                        asm.mov64_ri(Reg::Rax, jit_sh_write16_slow as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    _ => {
                        let helper = match width {
                            MemWidth::Byte => jit_write8_slow as *const () as usize,
                            MemWidth::Half => jit_write16_slow as *const () as usize,
                            MemWidth::Word => jit_write32_slow as *const () as usize,
                        };
                        asm.mov64_ri(Reg::Rax, helper as u64);
                        asm.call_reg(Reg::Rax);
                    }
                }
                asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
                asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
                let do_exit = asm.jcc_rel32(Cc::Ne);
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, 0);
                if pgxp_cpu {
                    emit_pgxp_commit_pending_inline(asm, pending_load);
                }
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);

                if let Some(m) = misalign {
                    asm.patch_here(m);
                    emit_bail_to_interp_body(asm, pc, pending_load, pending_cycles, in_delay_slot);
                }
            }
            ColdStub::SlowLwc2 { from, resume, next_pc, rt, pending_load, in_delay_slot } => {
                let gte_tracks_pgxp = pgxp_active && (12..=19).contains(&(rt & 31));
                asm.patch_here(from);
                asm.add64_ri(Reg::R14, 1);

                // Scratchpad check.
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                asm.and32_ri(Reg::Rcx, 0x7FFF_FC00);
                asm.cmp32_ri(Reg::Rcx, 0x1F80_0000);
                let not_sp = asm.jcc_rel32(Cc::Ne);
                asm.and32_ri(Reg::Rax, 0x3FF);
                if gte_tracks_pgxp {
                    asm.mov32_rm_idx(Reg::Rcx, Reg::R13, Reg::Rax);
                    asm.or32_ri(Reg::Rax, 0x1F80_0000);
                    asm.mov32_rr(Reg::Rdx, Reg::Rax);
                    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                    asm.mov32_ri(Reg::Rsi, u32::from(rt));
                    asm.mov64_ri(Reg::Rax, jit_cop2_lwc2 as *const () as usize as u64);
                    asm.call_reg(Reg::Rax);
                } else {
                    asm.mov32_rm_idx(Reg::Rdx, Reg::R13, Reg::Rax);
                    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                    asm.mov32_ri(Reg::Rsi, u32::from(rt));
                    asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
                    asm.call_reg(Reg::Rax);
                }
                asm.jmp_to(resume);

                asm.patch_here(not_sp);
                if gte_tracks_pgxp {
                    asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                }
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rax);
                asm.mov64_ri(Reg::Rax, jit_read32_slow as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                if gte_tracks_pgxp {
                    asm.mov32_rr(Reg::Rcx, Reg::Rax);
                    asm.mov32_rm(Reg::Rdx, Reg::Rbp, OFF_SCRATCH_VADDR);
                    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                    asm.mov32_ri(Reg::Rsi, u32::from(rt));
                    asm.mov64_ri(Reg::Rax, jit_cop2_lwc2_vaddr as *const () as usize as u64);
                    asm.call_reg(Reg::Rax);
                } else {
                    asm.mov32_rr(Reg::Rdx, Reg::Rax);
                    asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                    asm.mov32_ri(Reg::Rsi, u32::from(rt));
                    asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
                    asm.call_reg(Reg::Rax);
                }
                asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
                asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
                let do_exit = asm.jcc_rel32(Cc::Ne);
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, 0);
                if pgxp_cpu {
                    emit_pgxp_commit_pending_inline(asm, pending_load);
                }
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
            }
            ColdStub::SmcHit { from, resume, next_pc, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                // Level-2 exact 4-byte word check: if the stored word is just data sharing a
                // 64-byte line with code, resume immediately with zero invalidation or JIT exit.
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                asm.shr32_ri(Reg::Rcx, 2);
                asm.mov64_rm(Reg::R8, Reg::Rbp, OFF_CODE_WORD_BITMAP_PTR);
                asm.bt64_mdr(Reg::R8, 0, Reg::Rcx);
                let not_code = asm.jcc_rel32(Cc::Ae); // CF == 0 (jnc)

                emit_commit_pending(asm, pending_load, 0);
                if pgxp_cpu {
                    asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rcx);
                    emit_pgxp_commit_pending_inline(asm, pending_load);
                    asm.mov32_rm(Reg::Rcx, Reg::Rbp, OFF_SCRATCH_VADDR);
                }
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rcx); // exact 4-byte word index (0..524_287)
                asm.mov64_ri(Reg::Rax, jit_smc_invalidate_word as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);

                asm.patch_here(not_code);
                asm.jmp_to(resume);
            }
            ColdStub::LoadDelayExit { from } => {
                asm.patch_here(from);
                asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LOAD_DELAY);
                asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            }
            ColdStub::SlowExitAfterLoad { from, next_pc, rt, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, rt);
                    asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
                } else {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                }
                if pgxp_cpu {
                    emit_pgxp_load_invalidate_inline(asm, rt, pending_load);
                }
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
            }
            ColdStub::SlowExitAfterStore { from, next_pc, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                emit_commit_pending(asm, pending_load, 0);
                if pgxp_cpu {
                    emit_pgxp_commit_pending_inline(asm, pending_load);
                }
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
            }
            ColdStub::IndirectNonRam { from } => {
                asm.patch_here(from);
                asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rax);
                asm.add32_ri(Reg::Rax, 4);
                asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LIMIT_OR_IRQ);
                asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            }
            ColdStub::Pgxp { from0, from1, resume, kind } => {
                asm.patch_here(from0);
                if let Some(p) = from1 {
                    asm.patch_here(p);
                }
                match kind {
                    PgxpStubKind::CommitPending { preg } => {
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(preg));
                        asm.mov64_ri(
                            Reg::Rax,
                            jit_pgxp_commit_load_delay as *const () as usize as u64,
                        );
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::GprInvalidate { dst, preg } => {
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(preg));
                        asm.mov64_ri(
                            Reg::Rax,
                            jit_pgxp_gpr_invalidate as *const () as usize as u64,
                        );
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::GprMove { dst, src, preg } => {
                        asm.mov32_rr(Reg::Rcx, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(src));
                        asm.mov32_ri(Reg::R8, u32::from(preg));
                        asm.mov64_ri(Reg::Rax, jit_pgxp_gpr_move as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::GprShift { dst, src, shamt, kind, preg } => {
                        asm.mov32_rr(Reg::R8, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(src));
                        asm.mov32_ri(Reg::Rcx, u32::from(shamt));
                        asm.mov32_ri(Reg::R9, u32::from(preg));
                        let helper = match kind {
                            0 => jit_pgxp_gpr_sll as *const () as usize,
                            1 => jit_pgxp_gpr_sra as *const () as usize,
                            _ => jit_pgxp_gpr_srl as *const () as usize,
                        };
                        asm.mov64_ri(Reg::Rax, helper as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::GprFlagOp { dst, src_a, src_b, preg } => {
                        asm.mov32_rr(Reg::R8, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(src_a));
                        asm.mov32_ri(Reg::Rcx, u32::from(src_b));
                        asm.mov32_ri(Reg::R9, u32::from(preg));
                        asm.mov64_ri(Reg::Rax, jit_pgxp_gpr_flag_op as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::GprAddOp { dst, src_a, src_b, preg } => {
                        asm.mov32_rr(Reg::R8, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(src_a));
                        asm.mov32_ri(Reg::Rcx, u32::from(src_b));
                        asm.mov32_ri(Reg::R9, u32::from(preg));
                        asm.mov64_ri(Reg::Rax, jit_pgxp_gpr_add_op as *const () as usize as u64);
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::LoadInvalidate { dst, preg } => {
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(dst));
                        asm.mov32_ri(Reg::Rdx, u32::from(preg));
                        asm.mov64_ri(
                            Reg::Rax,
                            jit_pgxp_load_invalidate as *const () as usize as u64,
                        );
                        asm.call_reg(Reg::Rax);
                    }
                    PgxpStubKind::Load { dst, is_half, preg } => {
                        emit_pgxp_load_inline(
                            asm,
                            dst,
                            is_half,
                            if preg != 0 { Some(preg) } else { None },
                        );
                    }
                    PgxpStubKind::Store { src, is_half } => {
                        asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                        asm.mov32_rr(Reg::Rcx, Reg::Rdx);
                        asm.mov32_rr(Reg::Rdx, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_ri(Reg::Rsi, u32::from(src));
                        let helper = if is_half {
                            jit_pgxp_sh as *const () as usize
                        } else {
                            jit_pgxp_sw as *const () as usize
                        };
                        asm.mov64_ri(Reg::Rax, helper as u64);
                        asm.call_reg(Reg::Rax);
                        asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR);
                    }
                    PgxpStubKind::InvalidateRam => {
                        asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
                        asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                        asm.mov32_rr(Reg::Rsi, Reg::Rax);
                        asm.mov64_ri(
                            Reg::Rax,
                            jit_pgxp_invalidate_ram as *const () as usize as u64,
                        );
                        asm.call_reg(Reg::Rax);
                        asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR);
                    }
                }
                asm.jmp_to(resume);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SysV AMD64 C-ABI runtime helpers invoked by JIT blocks
// ---------------------------------------------------------------------------

/// Refill a missed 16-byte L1 I-cache line directly from Main RAM and return extra stall cycles
/// (`cost - 1`), or `u32::MAX` if word 0 was valid (synthetic non-contiguous `isolated_write` mask).
extern "sysv64" fn jit_icache_miss(ctx: *mut JitContext, phys_pc: u32, _line_mask: u32) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        if cpu.icache.peek_line_word(phys_pc).is_some() {
            return u32::MAX;
        }
        cpu.icache.jit_miss_refill_ram(phys_pc, &bus.ram)
    }
}

extern "sysv64" fn jit_smc_invalidate_word(ctx: *mut JitContext, word: u32) {
    // SAFETY: `ctx` and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let jit = &mut *(*ctx).jit_ptr;
        jit.stats.smc_hits += 1;
        jit.invalidate_word(word as usize);
    }
}

/// Fast in-JIT single-step resolver for a pending load delay slot across a branch boundary.
///
/// Executes L1-cached (or RAM-refilled) non-trapping ALU/shift/RAM-load/RAM-store instructions
/// directly on `ctx.regs` until `load_delay` drains, without exiting native execution or copying
/// 32 GPRs. Returns `1` on success (`ctx.pc` and `ctx.cycles` advanced, `load_delay_reg` cleared),
/// or `0` to fall back to `EXIT_LOAD_DELAY`.
extern "sysv64" fn jit_step_load_delay(ctx: *mut JitContext) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        let pgxp_cpu = bus.pgxp_needs_cpu();
        let pgxp_bitmap = c.pgxp_ram_bitmap_ptr;
        if pgxp_cpu && pgxp_bitmap.is_null() {
            return 0;
        }
        let ram_mask = c.ram_mask;

        for _ in 0..8 {
            let pc = c.pc;
            if !is_jit_ram_pc(pc, ram_mask) || c.cycles.saturating_add(16) >= c.limit {
                return 0;
            }
            let ld_reg = c.load_delay_reg;
            let ld_val = c.load_delay_val;
            let pgxp_mask = c.pgxp_mask;
            if pgxp_cpu && pgxp_mask != 0 {
                // If the pending load itself carries or overwrites a PGXP shadow, bail before fetch.
                let ld_mask = if ld_reg != 0 { (1u32 << (ld_reg & 31)) | 1 } else { 0 };
                if (pgxp_mask & ld_mask) != 0 {
                    return 0;
                }
            }
            let phys = pc & ram_mask;
            let (word, miss_extra) = match cpu.icache.peek_line_word(phys) {
                Some(w) => (w, 0u32),
                None => {
                    let extra = cpu.icache.jit_miss_refill_ram(phys, &bus.ram);
                    let off = phys as usize;
                    let w = u32::from_le_bytes([
                        bus.ram[off],
                        bus.ram[off + 1],
                        bus.ram[off + 2],
                        bus.ram[off + 3],
                    ]);
                    (w, extra)
                }
            };
            let d = DecodedInstr::decode(word);

            if pgxp_cpu && pgxp_mask != 0 {
                let touched_mask = match d.op() {
                    op::NOP | op::SB => 0,
                    op::LB
                    | op::LBU
                    | op::LH
                    | op::LHU
                    | op::LW
                    | op::SH
                    | op::SW
                    | op::LUI
                    | op::SLTI
                    | op::SLTIU => pgxp_reg_bit(d.rt_u8()),
                    op::ADDIU | op::ANDI | op::ORI | op::XORI => {
                        pgxp_reg_bit(d.rs_u8()) | pgxp_reg_bit(d.rt_u8())
                    }
                    op::ADDU | op::SUBU | op::AND | op::OR | op::XOR => {
                        pgxp_reg_bit(d.rs_u8()) | pgxp_reg_bit(d.rt_u8()) | pgxp_reg_bit(d.rd_u8())
                    }
                    op::NOR | op::SLT | op::SLTU | op::SLLV | op::SRLV | op::SRAV => {
                        pgxp_reg_bit(d.rd_u8())
                    }
                    op::SLL | op::SRL | op::SRA => {
                        pgxp_reg_bit(d.rt_u8()) | pgxp_reg_bit(d.rd_u8())
                    }
                    _ => u32::MAX,
                };
                if (pgxp_mask & touched_mask) != 0 {
                    c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                    return 0;
                }
            }

            match d.op() {
                op::LB | op::LBU | op::LH | op::LHU | op::LW => {
                    let vaddr = c.regs[d.rs()].wrapping_add(d.imm());
                    let mask = match d.op() {
                        op::LB | op::LBU => 0x7F80_0000u32,
                        op::LH | op::LHU => 0x7F80_0001u32,
                        _ => 0x7F80_0003u32,
                    };
                    if (vaddr & mask) != 0 {
                        c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                        return 0;
                    }
                    let off = (vaddr & ram_mask) as usize;
                    if pgxp_cpu && matches!(d.op(), op::LW | op::LH | op::LHU) {
                        let widx = off >> 2;
                        // SAFETY: `pgxp_bitmap` is non-null and covers `ram_mask + 1` bytes.
                        let valid = ((*pgxp_bitmap.add(widx >> 6)) & (1u64 << (widx & 63))) != 0;
                        if valid {
                            c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                            return 0;
                        }
                    }
                    let val = match d.op() {
                        op::LB => bus.ram[off] as i8 as i32 as u32,
                        op::LBU => u32::from(bus.ram[off]),
                        op::LH => {
                            i16::from_le_bytes([bus.ram[off], bus.ram[off + 1]]) as i32 as u32
                        }
                        op::LHU => u32::from(u16::from_le_bytes([bus.ram[off], bus.ram[off + 1]])),
                        _ => u32::from_le_bytes([
                            bus.ram[off],
                            bus.ram[off + 1],
                            bus.ram[off + 2],
                            bus.ram[off + 3],
                        ]),
                    };
                    let rt = d.rt_u8();
                    if ld_reg != 0 && ld_reg != rt {
                        c.regs[(ld_reg & 31) as usize] = ld_val;
                    }
                    c.regs[0] = 0;
                    c.cycles = c.cycles.wrapping_add(u64::from(miss_extra) + 5);
                    c.pc = pc.wrapping_add(4);
                    c.next_pc = pc.wrapping_add(8);
                    if rt != 0 {
                        c.load_delay_reg = rt;
                        c.load_delay_val = val;
                        continue;
                    }
                    c.load_delay_reg = 0;
                    c.load_delay_val = 0;
                    return 1;
                }
                _ => {}
            }

            let dst_val: Option<(u8, u32)> = match d.op() {
                op::NOP => Some((0, 0)),
                op::LUI => Some((d.rt_u8(), d.imm())),
                op::ADDIU => Some((d.rt_u8(), c.regs[d.rs()].wrapping_add(d.imm()))),
                op::SLTI => {
                    Some((d.rt_u8(), u32::from((c.regs[d.rs()] as i32) < (d.imm() as i32))))
                }
                op::SLTIU => Some((d.rt_u8(), u32::from(c.regs[d.rs()] < d.imm()))),
                op::ANDI => Some((d.rt_u8(), c.regs[d.rs()] & d.imm())),
                op::ORI => Some((d.rt_u8(), c.regs[d.rs()] | d.imm())),
                op::XORI => Some((d.rt_u8(), c.regs[d.rs()] ^ d.imm())),
                op::ADDU => Some((d.rd_u8(), c.regs[d.rs()].wrapping_add(c.regs[d.rt()]))),
                op::SUBU => Some((d.rd_u8(), c.regs[d.rs()].wrapping_sub(c.regs[d.rt()]))),
                op::AND => Some((d.rd_u8(), c.regs[d.rs()] & c.regs[d.rt()])),
                op::OR => Some((d.rd_u8(), c.regs[d.rs()] | c.regs[d.rt()])),
                op::XOR => Some((d.rd_u8(), c.regs[d.rs()] ^ c.regs[d.rt()])),
                op::NOR => Some((d.rd_u8(), !(c.regs[d.rs()] | c.regs[d.rt()]))),
                op::SLT => {
                    Some((d.rd_u8(), u32::from((c.regs[d.rs()] as i32) < (c.regs[d.rt()] as i32))))
                }
                op::SLTU => Some((d.rd_u8(), u32::from(c.regs[d.rs()] < c.regs[d.rt()]))),
                op::SLL => Some((d.rd_u8(), c.regs[d.rt()] << d.shamt())),
                op::SRL => Some((d.rd_u8(), c.regs[d.rt()] >> d.shamt())),
                op::SRA => Some((d.rd_u8(), ((c.regs[d.rt()] as i32) >> d.shamt()) as u32)),
                op::SLLV => Some((d.rd_u8(), c.regs[d.rt()] << (c.regs[d.rs()] & 31))),
                op::SRLV => Some((d.rd_u8(), c.regs[d.rt()] >> (c.regs[d.rs()] & 31))),
                op::SRAV => {
                    Some((d.rd_u8(), ((c.regs[d.rt()] as i32) >> (c.regs[d.rs()] & 31)) as u32))
                }
                op::SB | op::SH | op::SW => {
                    let vaddr = c.regs[d.rs()].wrapping_add(d.imm());
                    let mask = match d.op() {
                        op::SB => 0x7F80_0000u32,
                        op::SH => 0x7F80_0001u32,
                        _ => 0x7F80_0003u32,
                    };
                    if (vaddr & mask) != 0 {
                        c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                        return 0;
                    }
                    let off = (vaddr & ram_mask) as usize;
                    let line = off >> 6;
                    if (c.code_line_bitmap[line >> 6] & (1u64 << (line & 63))) != 0 {
                        c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                        return 0;
                    }
                    let val = c.regs[d.rt()];
                    match d.op() {
                        op::SB => bus.ram[off] = val as u8,
                        op::SH => {
                            bus.ram[off..off + 2].copy_from_slice(&(val as u16).to_le_bytes());
                        }
                        _ => bus.ram[off..off + 4].copy_from_slice(&val.to_le_bytes()),
                    }
                    if bus.has_pgxp() {
                        let needs_inv = if pgxp_bitmap.is_null() {
                            true
                        } else {
                            let widx = off >> 2;
                            // SAFETY: `pgxp_bitmap` covers `ram_mask + 1` bytes.
                            ((*pgxp_bitmap.add(widx >> 6)) & (1u64 << (widx & 63))) != 0
                        };
                        if needs_inv {
                            if pgxp_cpu && matches!(d.op(), op::SH) {
                                bus.on_cpu_sh(d.rt_u8(), off as u32, u32::from(val as u16));
                            } else {
                                bus.pgxp_invalidate_ram(off);
                            }
                        }
                    }
                    Some((0, 0))
                }
                _ => None,
            };

            let Some((dst, val)) = dst_val else {
                c.cycles = c.cycles.wrapping_add(u64::from(miss_extra));
                return 0;
            };
            if ld_reg != 0 {
                c.regs[(ld_reg & 31) as usize] = ld_val;
            }
            if dst != 0 {
                c.regs[(dst & 31) as usize] = val;
            }
            c.regs[0] = 0;
            c.load_delay_reg = 0;
            c.load_delay_val = 0;
            c.cycles = c.cycles.wrapping_add(u64::from(miss_extra) + 1);
            c.pc = pc.wrapping_add(4);
            c.next_pc = pc.wrapping_add(8);
            return 1;
        }
        0
    }
}

extern "sysv64" fn jit_read8_slow(ctx: *mut JitContext, vaddr: u32) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        if vaddr == 0xFFFE_0130 {
            return u32::from(cpu.icache.control as u8);
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            c.cycles = c.cycles.wrapping_add(4);
            return u32::from(bus.read8(phys));
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            return u32::from(bus.scratchpad_read8(phys));
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(c.cycles);
            c.cycles = c.cycles.wrapping_add(2);
            let val = u32::from(bus.read8(phys));
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                let new_limit = c.target_cycle.min(bus.next_event());
                let tightened = new_limit < c.limit;
                c.limit = new_limit;
                cpu.cop0.set_irq_pending(bus.irq_pending());
                if tightened || cpu.cop0.interrupt_ready() || c.cycles >= c.limit {
                    c.irq_or_slow_exit = 1;
                }
            }
            return val;
        }
        u32::from(bus.read8(phys))
    }
}

extern "sysv64" fn jit_read16_slow(ctx: *mut JitContext, vaddr: u32) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        if vaddr == 0xFFFE_0130 {
            return u32::from(cpu.icache.control as u16);
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            c.cycles = c.cycles.wrapping_add(4);
            return u32::from(bus.read16(phys));
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            return u32::from(bus.scratchpad_read16(phys));
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(c.cycles);
            c.cycles = c.cycles.wrapping_add(2);
            let val = u32::from(bus.read16(phys));
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                let new_limit = c.target_cycle.min(bus.next_event());
                let tightened = new_limit < c.limit;
                c.limit = new_limit;
                cpu.cop0.set_irq_pending(bus.irq_pending());
                if tightened || cpu.cop0.interrupt_ready() || c.cycles >= c.limit {
                    c.irq_or_slow_exit = 1;
                }
            }
            return val;
        }
        u32::from(bus.read16(phys))
    }
}

extern "sysv64" fn jit_read32_slow(ctx: *mut JitContext, vaddr: u32) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        if vaddr == 0xFFFE_0130 {
            return cpu.icache.control;
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            c.cycles = c.cycles.wrapping_add(4);
            return bus.read32(phys);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            return bus.scratchpad_read32(phys);
        }
        if phys >= 0x1F80_1000 {
            bus.set_cycle(c.cycles);
            c.cycles = c.cycles.wrapping_add(2);
            let val = bus.read32(phys);
            if !(0x1FC0_0000..0x1FC8_0000).contains(&phys) {
                let new_limit = c.target_cycle.min(bus.next_event());
                let tightened = new_limit < c.limit;
                c.limit = new_limit;
                cpu.cop0.set_irq_pending(bus.irq_pending());
                if tightened || cpu.cop0.interrupt_ready() || c.cycles >= c.limit {
                    c.irq_or_slow_exit = 1;
                }
            }
            return val;
        }
        bus.read32(phys)
    }
}

/// Helper invoked after any slow RAM or MMIO write to propagate SMC / DMA invalidations and IRQ/limit updates.
#[inline]
unsafe fn finish_slow_write(ctx: *mut JitContext, is_mmio: bool) {
    // SAFETY: No `&mut JitContext` is live while `jit.drain_bus_dirty` updates `jit.ctx.code_page_bitmap`.
    unsafe {
        let jit_ptr = (*ctx).jit_ptr;
        let bus_ptr = (*ctx).bus_ptr;
        let dirty = (*jit_ptr).drain_bus_dirty(&mut *bus_ptr);
        let c = &mut *ctx;
        if dirty {
            c.irq_or_slow_exit = 1;
        }
        if is_mmio {
            let cpu = &mut *c.cpu_ptr;
            let bus = &mut *bus_ptr;
            let new_limit = c.target_cycle.min(bus.next_event());
            let tightened = new_limit < c.limit;
            c.limit = new_limit;
            cpu.cop0.set_irq_pending(bus.irq_pending());
            if tightened || cpu.cop0.interrupt_ready() || c.cycles >= c.limit {
                c.irq_or_slow_exit = 1;
            }
        }
    }
}

extern "sysv64" fn jit_write8_slow(ctx: *mut JitContext, vaddr: u32, val: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let cpu_ptr = (*ctx).cpu_ptr;
        let bus_ptr = (*ctx).bus_ptr;
        if vaddr == 0xFFFE_0130 {
            let cpu = &mut *cpu_ptr;
            cpu.icache.control = (cpu.icache.control & !0xFF) | (val & 0xFF);
            if !cpu.icache.enabled() {
                (*ctx).irq_or_slow_exit = 1;
            }
            return;
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            (*bus_ptr).write8(phys, val as u8);
            finish_slow_write(ctx, false);
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            (*bus_ptr).scratchpad_write8(phys, val as u8);
            return;
        }
        if phys >= 0x1F80_1000 {
            (*bus_ptr).set_cycle((*ctx).cycles);
            (*bus_ptr).write8(phys, val as u8);
            finish_slow_write(ctx, true);
            return;
        }
        (*bus_ptr).write8(phys, val as u8);
    }
}

extern "sysv64" fn jit_write16_slow(ctx: *mut JitContext, vaddr: u32, val: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let cpu_ptr = (*ctx).cpu_ptr;
        let bus_ptr = (*ctx).bus_ptr;
        if vaddr == 0xFFFE_0130 {
            let cpu = &mut *cpu_ptr;
            cpu.icache.control = (cpu.icache.control & !0xFFFF) | (val & 0xFFFF);
            if !cpu.icache.enabled() {
                (*ctx).irq_or_slow_exit = 1;
            }
            return;
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            (*bus_ptr).write16(phys, val as u16);
            finish_slow_write(ctx, false);
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            (*bus_ptr).scratchpad_write16(phys, val as u16);
            return;
        }
        if phys >= 0x1F80_1000 {
            (*bus_ptr).set_cycle((*ctx).cycles);
            (*bus_ptr).write16(phys, val as u16);
            finish_slow_write(ctx, true);
            return;
        }
        (*bus_ptr).write16(phys, val as u16);
    }
}

extern "sysv64" fn jit_write32_slow(ctx: *mut JitContext, vaddr: u32, val: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let cpu_ptr = (*ctx).cpu_ptr;
        let bus_ptr = (*ctx).bus_ptr;
        if vaddr == 0xFFFE_0130 {
            let cpu = &mut *cpu_ptr;
            cpu.icache.control = val;
            if !cpu.icache.enabled() {
                (*ctx).irq_or_slow_exit = 1;
            }
            return;
        }
        let phys = virt_to_phys(vaddr);
        if phys < 0x0080_0000 {
            (*bus_ptr).write32(phys, val);
            finish_slow_write(ctx, false);
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            (*bus_ptr).scratchpad_write32(phys, val);
            return;
        }
        if phys >= 0x1F80_1000 {
            (*bus_ptr).set_cycle((*ctx).cycles);
            (*bus_ptr).write32(phys, val);
            finish_slow_write(ctx, true);
            return;
        }
        (*bus_ptr).write32(phys, val);
    }
}

extern "sysv64" fn jit_lwl(ctx: *mut JitContext, vaddr: u32, cur_val: u32) -> u32 {
    let mem = jit_read32_slow(ctx, vaddr & !3);
    match vaddr & 3 {
        0 => (cur_val & 0x00FF_FFFF) | (mem << 24),
        1 => (cur_val & 0x0000_FFFF) | (mem << 16),
        2 => (cur_val & 0x0000_00FF) | (mem << 8),
        _ => mem,
    }
}

extern "sysv64" fn jit_lwr(ctx: *mut JitContext, vaddr: u32, cur_val: u32) -> u32 {
    let mem = jit_read32_slow(ctx, vaddr & !3);
    match vaddr & 3 {
        0 => mem,
        1 => (cur_val & 0xFF00_0000) | (mem >> 8),
        2 => (cur_val & 0xFFFF_0000) | (mem >> 16),
        _ => (cur_val & 0xFFFF_FF00) | (mem >> 24),
    }
}

extern "sysv64" fn jit_swl(ctx: *mut JitContext, vaddr: u32, reg_val: u32) {
    let aligned = vaddr & !3;
    let cur_mem = jit_read32_slow(ctx, aligned);
    let merged = match vaddr & 3 {
        0 => (cur_mem & 0xFFFF_FF00) | (reg_val >> 24),
        1 => (cur_mem & 0xFFFF_0000) | (reg_val >> 16),
        2 => (cur_mem & 0xFF00_0000) | (reg_val >> 8),
        _ => reg_val,
    };
    jit_write32_slow(ctx, aligned, merged);
}

extern "sysv64" fn jit_swr(ctx: *mut JitContext, vaddr: u32, reg_val: u32) {
    let aligned = vaddr & !3;
    let cur_mem = jit_read32_slow(ctx, aligned);
    let merged = match vaddr & 3 {
        0 => reg_val,
        1 => (cur_mem & 0x0000_00FF) | (reg_val << 8),
        2 => (cur_mem & 0x0000_FFFF) | (reg_val << 16),
        _ => (cur_mem & 0x00FF_FFFF) | (reg_val << 24),
    };
    jit_write32_slow(ctx, aligned, merged);
}

extern "sysv64" fn jit_cop2_read_data(ctx: *mut JitContext, reg: u32) -> u32 {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe { (*(*ctx).bus_ptr).cop2_read_data(reg as u8) }
}

extern "sysv64" fn jit_cop2_read_ctrl(ctx: *mut JitContext, reg: u32) -> u32 {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe { (*(*ctx).bus_ptr).cop2_read_ctrl(reg as u8) }
}

extern "sysv64" fn jit_cop2_write_data(ctx: *mut JitContext, reg: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).cop2_write_data(reg as u8, val);
    }
}

extern "sysv64" fn jit_cop2_write_ctrl(ctx: *mut JitContext, reg: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).cop2_write_ctrl(reg as u8, val);
    }
}

extern "sysv64" fn jit_cop2_command(ctx: *mut JitContext, opcode: u32) -> u32 {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe { (*(*ctx).bus_ptr).cop2_command(opcode).saturating_sub(1) }
}

extern "sysv64" fn jit_pgxp_invalidate_ram(ctx: *mut JitContext, ram_off: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).pgxp_invalidate_ram(ram_off as usize);
    }
}

extern "sysv64" fn jit_pgxp_invalidate_sp(ctx: *mut JitContext, sp_off: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).pgxp_invalidate_scratchpad(sp_off as usize);
    }
}

extern "sysv64" fn jit_cop2_mtc2(ctx: *mut JitContext, reg: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let bus = &mut *(*ctx).bus_ptr;
        bus.cop2_write_data(reg as u8, val);
        bus.on_cop2_mtc2(reg as u8, val);
    }
}

extern "sysv64" fn jit_cop2_lwc2(ctx: *mut JitContext, reg: u32, phys: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let bus = &mut *(*ctx).bus_ptr;
        bus.cop2_write_data(reg as u8, val);
        bus.on_cop2_lwc2(reg as u8, phys, val);
    }
}

extern "sysv64" fn jit_cop2_lwc2_vaddr(ctx: *mut JitContext, reg: u32, vaddr: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let bus = &mut *(*ctx).bus_ptr;
        bus.cop2_write_data(reg as u8, val);
        bus.on_cop2_lwc2(reg as u8, virt_to_phys(vaddr), val);
    }
}

#[inline(always)]
unsafe fn refresh_pgxp_mask(c: &mut JitContext, bus: &BusState) {
    c.pgxp_mask = if !c.pgxp_mask_ptr.is_null() {
        // SAFETY: When non-null, `pgxp_mask_ptr` points to the live `gpr_valid_mask` inside the
        // heap-allocated `Box<dyn PgxpBusHook>` owned by `bus` for the duration of `run_until`.
        unsafe { *c.pgxp_mask_ptr }
    } else {
        bus.pgxp_gpr_shadow_mask()
    };
}

extern "sysv64" fn jit_cop2_swc2_ram(ctx: *mut JitContext, reg: u32, ram_off: u32) -> u32 {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let bus = &mut *(*ctx).bus_ptr;
        let val = bus.cop2_read_data(reg as u8);
        bus.on_cop2_swc2(reg as u8, ram_off, val);
        val
    }
}

extern "sysv64" fn jit_cop2_swc2_notify(ctx: *mut JitContext, reg: u32, phys: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).on_cop2_swc2(reg as u8, phys, val);
    }
}

extern "sysv64" fn jit_swc2_write32_slow(ctx: *mut JitContext, vaddr: u32, val: u32, reg: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let phys = virt_to_phys(vaddr);
        if phys == 0x1F80_1810 {
            (*(*ctx).bus_ptr).on_cop2_swc2(reg as u8, phys, val);
            jit_write32_slow(ctx, vaddr, val);
        } else {
            jit_write32_slow(ctx, vaddr, val);
            (*(*ctx).bus_ptr).on_cop2_swc2(reg as u8, phys, val);
        }
    }
}

extern "sysv64" fn jit_pgxp_commit_load_delay(ctx: *mut JitContext, preg: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_commit_load_delay(preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_invalidate(ctx: *mut JitContext, dst: u32, preg: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_invalidate(dst as u8, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_move(
    ctx: *mut JitContext,
    dst: u32,
    src: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_move(dst as u8, src as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_sll(
    ctx: *mut JitContext,
    dst: u32,
    src: u32,
    shamt: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_sll(dst as u8, src as u8, shamt as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_sra(
    ctx: *mut JitContext,
    dst: u32,
    src: u32,
    shamt: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_sra(dst as u8, src as u8, shamt as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_srl(
    ctx: *mut JitContext,
    dst: u32,
    src: u32,
    shamt: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_srl(dst as u8, src as u8, shamt as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_flag_op(
    ctx: *mut JitContext,
    dst: u32,
    src_a: u32,
    src_b: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_flag_op(dst as u8, src_a as u8, src_b as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_gpr_add_op(
    ctx: *mut JitContext,
    dst: u32,
    src_a: u32,
    src_b: u32,
    val: u32,
    preg: u32,
) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_gpr_add_op(dst as u8, src_a as u8, src_b as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_load_invalidate(ctx: *mut JitContext, dst: u32, preg: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_load_invalidate(dst as u8, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_lw(ctx: *mut JitContext, dst: u32, vaddr: u32, val: u32, preg: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_lw(dst as u8, virt_to_phys(vaddr), val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_pgxp_lh(ctx: *mut JitContext, dst: u32, vaddr: u32, val: u32, preg: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        bus.on_cpu_lh(dst as u8, virt_to_phys(vaddr), val, preg as u8);
        refresh_pgxp_mask(c, bus);
    }
}

extern "sysv64" fn jit_cop2_mfc2_cpu(
    ctx: *mut JitContext,
    dst: u32,
    gte_reg: u32,
    preg: u32,
) -> u32 {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let bus = &mut *c.bus_ptr;
        let val = bus.cop2_read_data(gte_reg as u8);
        bus.on_cpu_mfc2(dst as u8, gte_reg as u8, val, preg as u8);
        refresh_pgxp_mask(c, bus);
        val
    }
}

extern "sysv64" fn jit_cop2_mtc2_cpu(ctx: *mut JitContext, gte_reg: u32, val: u32, src: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let bus = &mut *(*ctx).bus_ptr;
        bus.cop2_write_data(gte_reg as u8, val);
        bus.on_cpu_mtc2(src as u8, gte_reg as u8, val);
    }
}

extern "sysv64" fn jit_pgxp_sw(ctx: *mut JitContext, src: u32, phys: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).on_cpu_sw(src as u8, phys, val);
    }
}

extern "sysv64" fn jit_pgxp_sh(ctx: *mut JitContext, src: u32, phys: u32, val: u32) {
    // SAFETY: `ctx` and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        (*(*ctx).bus_ptr).on_cpu_sh(src as u8, phys, val & 0xFFFF);
    }
}

extern "sysv64" fn jit_sw_write32_slow(ctx: *mut JitContext, vaddr: u32, val: u32, src: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let phys = virt_to_phys(vaddr);
        if phys == 0x1F80_1810 {
            (*(*ctx).bus_ptr).on_cpu_sw(src as u8, phys, val);
            jit_write32_slow(ctx, vaddr, val);
        } else {
            jit_write32_slow(ctx, vaddr, val);
            (*(*ctx).bus_ptr).on_cpu_sw(src as u8, phys, val);
        }
    }
}

extern "sysv64" fn jit_sh_write16_slow(ctx: *mut JitContext, vaddr: u32, val: u32, src: u32) {
    // SAFETY: `ctx`, `cpu_ptr`, `bus_ptr`, and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        jit_write16_slow(ctx, vaddr, val);
        (*(*ctx).bus_ptr).on_cpu_sh(src as u8, virt_to_phys(vaddr), val & 0xFFFF);
    }
}
