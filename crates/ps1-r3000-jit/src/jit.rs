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
use ps1emu_core::{BusState, CpuRunner, MAIN_RAM_BYTES};

use crate::x64::{Asm, Cc, Patch32, Reg};

/// Executable code cache capacity (16 MiB holds several full 2 MiB PS1 code images).
const CODE_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// Number of 32-bit word slots across KUSEG (2 MiB) and KSEG0 (2 MiB): `2 * 512K = 1,048,576`.
const DISPATCH_SLOTS: usize = 1_048_576;

/// Maximum MIPS instructions compiled into a single basic block.
const MAX_BLOCK_INSNS: usize = 64;

/// Number of 4 KiB physical pages in 2 MiB Main RAM.
const RAM_PAGES: usize = MAIN_RAM_BYTES / 4096;

/// Exit reasons written to [`JitContext::exit_reason`] before returning to Rust.
const EXIT_LIMIT_OR_IRQ: u32 = 0;
const EXIT_UNCOMPILED: u32 = 1;
const EXIT_NEAR_LIMIT: u32 = 2;
const EXIT_INTERP_STEP: u32 = 3;
const EXIT_LOAD_DELAY: u32 = 4;

/// Diagnostic counters for JIT profiling and testing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Total basic blocks compiled.
    pub blocks_compiled: u64,
    /// Total 4 KiB page invalidations (SMC, DMA, or BIOS writes).
    pub page_invalidations: u64,
    /// Total full cache flushes (`FlushCache`, reset, savestate load, or buffer full).
    pub full_flushes: u64,
    /// Total interpreter fallback steps taken.
    pub interp_steps: u64,
}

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
    ram_ptr: *mut u8,
    scratchpad_ptr: *mut u8,
    icache_lines_ptr: *const u8,
    dispatch_ptr: *mut *const u8,
    exit_trampoline: *const u8,
    cpu_ptr: *mut Cpu,
    bus_ptr: *mut BusState,
    jit_ptr: *mut R3000Jit,
    /// 512-bit bitmap of 4 KiB physical RAM pages that currently contain compiled code.
    code_page_bitmap: [u64; 8],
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
const OFF_LOAD_DELAY_REG: i32 = offset_of!(JitContext, load_delay_reg) as i32;
const OFF_IN_DELAY_SLOT: i32 = offset_of!(JitContext, in_delay_slot) as i32;
const OFF_BRANCH_TAKEN: i32 = offset_of!(JitContext, branch_taken) as i32;
const OFF_CU2_ENABLED: i32 = offset_of!(JitContext, cu2_enabled) as i32;
const OFF_BR_TAKEN: i32 = offset_of!(JitContext, br_taken) as i32;
const OFF_IRQ_OR_SLOW_EXIT: i32 = offset_of!(JitContext, irq_or_slow_exit) as i32;
const OFF_CYCLES: i32 = offset_of!(JitContext, cycles) as i32;
const OFF_LIMIT: i32 = offset_of!(JitContext, limit) as i32;
const OFF_MULT_DIV_READY: i32 = offset_of!(JitContext, mult_div_ready_cycle) as i32;
const OFF_RAM_PTR: i32 = offset_of!(JitContext, ram_ptr) as i32;
const OFF_SCRATCHPAD_PTR: i32 = offset_of!(JitContext, scratchpad_ptr) as i32;
const OFF_ICACHE_LINES_PTR: i32 = offset_of!(JitContext, icache_lines_ptr) as i32;
const OFF_DISPATCH_PTR: i32 = offset_of!(JitContext, dispatch_ptr) as i32;
const OFF_EXIT_TRAMPOLINE: i32 = offset_of!(JitContext, exit_trampoline) as i32;
const OFF_CODE_PAGE_BITMAP: i32 = offset_of!(JitContext, code_page_bitmap) as i32;

#[inline(always)]
const fn gpr_off(reg: u8) -> i32 {
    (reg as i32) * 4
}

/// Returns `true` when `pc` is a word-aligned address inside the first 2 MiB of `KUSEG` or `KSEG0`.
#[inline(always)]
const fn is_jit_ram_pc(pc: u32) -> bool {
    (pc & 0x7FE0_0003) == 0
}

/// Map a valid JIT RAM `pc` (`KUSEG` or `KSEG0`, 2 MiB) to its unique `dispatch_table` slot.
#[inline(always)]
const fn dispatch_slot(pc: u32) -> usize {
    let hi = ((pc >> 31) as usize) << 19;
    let lo = ((pc & 0x001F_FFFF) >> 2) as usize;
    hi | lo
}

/// Cycle-exact native x86_64 dynamic recompiler for the PlayStation R3000A CPU.
pub struct R3000Jit {
    code: CodeMemory,
    dispatch: Box<[*const u8; DISPATCH_SLOTS]>,
    asm: Asm,
    enter_trampoline: *const u8,
    exit_trampoline: *const u8,
    uncompiled_trampoline: *const u8,
    ctx: JitContext,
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
        let dispatch: Box<[*const u8; DISPATCH_SLOTS]> = vec![core::ptr::null(); DISPATCH_SLOTS]
            .into_boxed_slice()
            .try_into()
            .expect("exact dispatch table size");
        let ctx = JitContext {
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
            ram_ptr: core::ptr::null_mut(),
            scratchpad_ptr: core::ptr::null_mut(),
            icache_lines_ptr: core::ptr::null(),
            dispatch_ptr: core::ptr::null_mut(),
            exit_trampoline: core::ptr::null(),
            cpu_ptr: core::ptr::null_mut(),
            bus_ptr: core::ptr::null_mut(),
            jit_ptr: core::ptr::null_mut(),
            code_page_bitmap: [0; 8],
        };
        let mut jit = Self {
            code,
            dispatch,
            asm: Asm::new(4096),
            enter_trampoline: core::ptr::null(),
            exit_trampoline: core::ptr::null(),
            uncompiled_trampoline: core::ptr::null(),
            ctx,
            stats: JitStats::default(),
        };
        jit.emit_trampolines();
        jit.dispatch.fill(jit.uncompiled_trampoline);
        Ok(jit)
    }

    /// Return diagnostic JIT statistics.
    #[must_use]
    pub fn stats(&self) -> JitStats {
        self.stats
    }

    /// Emit `enter_trampoline`, `exit_trampoline`, and `uncompiled_trampoline` at the start
    /// of the code buffer.
    fn emit_trampolines(&mut self) {
        self.code.reset();

        // 1. exit_trampoline:
        //    Stores `r14` back to `ctx.cycles`, restores stack and callee-saved regs, returns.
        self.asm.clear();
        self.asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
        self.asm.add64_ri(Reg::Rsp, 8);
        self.asm.pop(Reg::R15);
        self.asm.pop(Reg::R14);
        self.asm.pop(Reg::R13);
        self.asm.pop(Reg::R12);
        self.asm.pop(Reg::Rbp);
        self.asm.pop(Reg::Rbx);
        self.asm.ret();
        self.exit_trampoline = self.code.push(&self.asm.buf).expect("exit trampoline fits");
        self.code.align(16);

        // 2. uncompiled_trampoline:
        //    Called via `dispatch[slot]` when a chained target has not yet been compiled.
        //    `ctx.pc` already holds the target PC.
        self.asm.clear();
        self.asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_UNCOMPILED);
        self.asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
        self.asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
        self.asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
        self.asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
        self.uncompiled_trampoline =
            self.code.push(&self.asm.buf).expect("uncompiled trampoline fits");
        self.code.align(16);

        // 3. enter_trampoline(rdi = *mut JitContext, rsi = *const u8 entry):
        //    Saves callee-saved regs, aligns stack to 16 bytes, loads pinned state, jumps to entry.
        self.asm.clear();
        self.asm.push(Reg::Rbx);
        self.asm.push(Reg::Rbp);
        self.asm.push(Reg::R12);
        self.asm.push(Reg::R13);
        self.asm.push(Reg::R14);
        self.asm.push(Reg::R15);
        self.asm.sub64_ri(Reg::Rsp, 8);
        self.asm.mov64_rr(Reg::Rbp, Reg::Rdi);
        self.asm.mov64_rm(Reg::R12, Reg::Rbp, OFF_RAM_PTR);
        self.asm.mov64_rm(Reg::R13, Reg::Rbp, OFF_SCRATCHPAD_PTR);
        self.asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
        self.asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
        self.asm.mov64_rm(Reg::Rbx, Reg::Rbp, OFF_DISPATCH_PTR);
        self.asm.jmp_reg(Reg::Rsi);
        self.enter_trampoline = self.code.push(&self.asm.buf).expect("enter trampoline fits");
        self.code.align(16);
    }

    /// Invalidate all compiled blocks belonging to 4 KiB physical page `page` (`0..512`).
    #[inline]
    fn invalidate_page(&mut self, page: usize) {
        if page >= RAM_PAGES {
            return;
        }
        let word = page >> 6;
        let bit = 1u64 << (page & 63);
        if (self.ctx.code_page_bitmap[word] & bit) == 0 {
            return;
        }
        self.ctx.code_page_bitmap[word] &= !bit;
        let base = page * 1024;
        self.dispatch[base..base + 1024].fill(self.uncompiled_trampoline);
        let kseg0_base = (DISPATCH_SLOTS / 2) + base;
        self.dispatch[kseg0_base..kseg0_base + 1024].fill(self.uncompiled_trampoline);
        self.stats.page_invalidations += 1;
    }

    /// Drain pending bus RAM dirty pages / full flush flags into JIT dispatch state.
    /// Returns `true` if any compiled code page was invalidated.
    #[inline]
    fn drain_bus_dirty(&mut self, bus: &mut BusState) -> bool {
        let (flush_all, dirty_pages) = bus.take_jit_dirty();
        if flush_all {
            self.invalidate_all();
            return true;
        }
        let mut hit = false;
        for (w, &mask) in dirty_pages.iter().enumerate() {
            let mut m = mask & self.ctx.code_page_bitmap[w];
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                self.invalidate_page((w << 6) | b);
                hit = true;
                m &= m - 1;
            }
        }
        hit
    }

    /// Compile the basic block starting at `start_pc`, returning its entry pointer or `None`
    /// if the first instruction requires direct interpreter execution.
    fn compile_block(&mut self, start_pc: u32, cpu: &Cpu, bus: &BusState) -> Option<*const u8> {
        debug_assert!(is_jit_ram_pc(start_pc));

        let ram = bus.ram.as_slice();
        let page = ((start_pc & 0x001F_FFFF) >> 12) as usize;
        let page_end_pc = (start_pc & !0xFFF) + 0x1000;

        // Pass 1: collect decoded instructions for this basic block within the single 4 KiB page.
        let mut insns: [(u32, DecodedInstr); MAX_BLOCK_INSNS] =
            [(0, DecodedInstr::NOP); MAX_BLOCK_INSNS];
        let mut count: usize = 0;
        let mut ends_with_branch = false;

        let mut cur_pc = start_pc;
        while count < MAX_BLOCK_INSNS && cur_pc < page_end_pc {
            let phys = cur_pc & 0x001F_FFFF;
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
                let d_phys = delay_pc & 0x001F_FFFF;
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
            let line = (pc & 0x001F_FFFF) >> 4;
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
                let line = (insns[i].0 & 0x001F_FFFF) >> 4;
                let mut mask = 0u8;
                let mut j = i;
                while j < count && ((insns[j].0 & 0x001F_FFFF) >> 4) == line {
                    let wi = ((insns[j].0 >> 2) & 3) as u8;
                    mask |= 1u8 << wi;
                    j += 1;
                }
                line_entry_mask[i] = mask;
                i = j;
            }
        }

        // Pass 2: emit x86_64 code for the block.
        self.asm.clear();
        let mut stubs: Vec<ColdStub> = Vec::with_capacity(16);

        // Block-entry budget check: if `r14 + max_cycles >= r15`, bail to `EXIT_NEAR_LIMIT`
        // so single-step execution crosses the peripheral event boundary at the exact cycle.
        self.asm.lea64_rm(Reg::Rax, Reg::R14, max_cycles as i32);
        self.asm.cmp64_rr(Reg::Rax, Reg::R15);
        let near_limit_patch = self.asm.jcc_rel32(Cc::Ae);
        stubs.push(ColdStub::NearLimit { from: near_limit_patch, pc: start_pc });

        let mut pending_load: Option<u8> = None;
        let main_count = if ends_with_branch { count - 2 } else { count };

        for i in 0..main_count {
            let (pc, d) = insns[i];
            if line_entry_mask[i] != 0 {
                emit_icache_line_check(
                    &mut self.asm,
                    &mut stubs,
                    pc,
                    line_entry_mask[i],
                    pending_load,
                    false,
                );
            }
            pending_load = emit_insn(
                &mut self.asm,
                &mut stubs,
                pc,
                pc.wrapping_add(4),
                d,
                pending_load,
                false,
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
                    line_entry_mask[count - 2],
                    pending_load,
                    false,
                );
            }

            // Evaluate branch condition / target BEFORE committing `pending_load` or writing link.
            let branch_kind = emit_branch_eval(&mut self.asm, br_pc, br_d, pending_load);
            // Branch instruction consumes 1 cycle and commits any pending load.
            self.asm.add64_ri(Reg::R14, 1);

            // Execute the branch delay slot instruction.
            if line_entry_mask[count - 1] != 0 {
                emit_icache_line_check(
                    &mut self.asm,
                    &mut stubs,
                    delay_pc,
                    line_entry_mask[count - 1],
                    None,
                    true,
                );
            }
            let delay_load = emit_insn(
                &mut self.asm,
                &mut stubs,
                delay_pc,
                delay_pc.wrapping_add(4),
                delay_d,
                None,
                true,
            );

            // Exit / chain to branch target (or fallthrough).
            if let Some(ld_reg) = delay_load {
                // Delay slot scheduled a load: exit for 1 step so the target sees `load_delay`.
                self.asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                self.asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rax);
                self.asm.add32_ri(Reg::Rax, 4);
                self.asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
                self.asm.mov32_rm(Reg::Rcx, Reg::Rbp, OFF_PENDING_VAL);
                self.asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rcx);
                self.asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, ld_reg);
                self.asm.mov8_mi(Reg::Rbp, OFF_IN_DELAY_SLOT, 0);
                self.asm.mov8_mi(Reg::Rbp, OFF_BRANCH_TAKEN, 0);
                self.asm.mov32_mi(Reg::Rbp, OFF_EXIT_REASON, EXIT_LOAD_DELAY);
                self.asm.jmp_mem64(Reg::Rbp, OFF_EXIT_TRAMPOLINE);
            } else {
                match branch_kind {
                    BranchKind::DirectAlways(target_pc) => {
                        emit_direct_chain(&mut self.asm, target_pc);
                    }
                    BranchKind::DirectCond { taken_pc, not_taken_pc } => {
                        self.asm.cmp8_mi(Reg::Rbp, OFF_BR_TAKEN, 0);
                        let not_taken_jmp = self.asm.jcc_rel32(Cc::E);
                        emit_direct_chain(&mut self.asm, taken_pc);
                        self.asm.patch_here(not_taken_jmp);
                        emit_direct_chain(&mut self.asm, not_taken_pc);
                    }
                    BranchKind::Indirect => {
                        self.asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_BR_TARGET);
                        emit_indirect_chain(&mut self.asm, &mut stubs);
                    }
                }
            }
        } else {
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
                emit_direct_chain(&mut self.asm, next_pc);
            }
        }

        // Emit all out-of-line cold stubs at the end of the block.
        emit_cold_stubs(&mut self.asm, &stubs);

        // Push compiled bytes into executable memory, resetting cache if full.
        let ptr = match self.code.push(&self.asm.buf) {
            Some(p) => p,
            None => {
                self.invalidate_all();
                self.code.push(&self.asm.buf).expect("single block fits in empty code cache")
            }
        };
        self.code.align(16);

        let slot = dispatch_slot(start_pc);
        self.dispatch[slot] = ptr;
        self.ctx.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
        self.stats.blocks_compiled += 1;
        Some(ptr)
    }

    /// Execute one interpreter step and keep JIT invalidations in sync.
    #[inline]
    fn step_interp(&mut self, cpu: &mut Cpu, bus: &mut BusState) {
        cpu.step(bus);
        self.stats.interp_steps += 1;
        self.drain_bus_dirty(bus);
    }
}

impl CpuRunner for R3000Jit {
    fn invalidate_all(&mut self) {
        self.emit_trampolines();
        self.dispatch.fill(self.uncompiled_trampoline);
        self.ctx.code_page_bitmap = [0; 8];
        self.stats.full_flushes += 1;
    }

    fn run_until(&mut self, cpu: &mut Cpu, bus: &mut BusState, target_cycle: u64) {
        self.drain_bus_dirty(bus);

        let mut limit = target_cycle.min(bus.next_event());
        if cpu.cycles >= limit {
            return;
        }

        cpu.cop0.set_irq_pending(bus.irq_pending());

        while cpu.cycles < limit {
            let can_jit = !cpu.cop0.interrupt_ready()
                && !cpu.cop0.in_user_mode()
                && !cpu.cop0.cache_isolated()
                && cpu.icache.enabled()
                && !cpu.in_delay_slot
                && cpu.load_delay.0 == 0
                && is_jit_ram_pc(cpu.pc);

            if !can_jit {
                self.step_interp(cpu, bus);
                limit = target_cycle.min(bus.next_event());
                cpu.cop0.set_irq_pending(bus.irq_pending());
                continue;
            }

            let slot = dispatch_slot(cpu.pc);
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

            // Populate JitContext for native entry.
            self.ctx.regs = cpu.regs;
            self.ctx.pc = cpu.pc;
            self.ctx.next_pc = cpu.next_pc;
            self.ctx.hi = cpu.hi;
            self.ctx.lo = cpu.lo;
            self.ctx.load_delay_reg = 0;
            self.ctx.load_delay_val = 0;
            self.ctx.in_delay_slot = 0;
            self.ctx.branch_taken = 0;
            self.ctx.cu2_enabled = u8::from(cpu.cop0.cop2_usable());
            self.ctx.irq_or_slow_exit = 0;
            self.ctx.exit_reason = EXIT_LIMIT_OR_IRQ;
            self.ctx.cycles = cpu.cycles;
            self.ctx.limit = limit;
            self.ctx.target_cycle = target_cycle;
            self.ctx.mult_div_ready_cycle = cpu.mult_div_ready_cycle;
            self.ctx.ram_ptr = bus.ram.as_mut_ptr();
            self.ctx.scratchpad_ptr = bus.scratchpad.as_mut_ptr();
            self.ctx.icache_lines_ptr = cpu.icache.lines_ptr();
            self.ctx.dispatch_ptr = self.dispatch.as_mut_ptr();
            self.ctx.exit_trampoline = self.exit_trampoline;
            self.ctx.cpu_ptr = core::ptr::from_mut(cpu);
            self.ctx.bus_ptr = core::ptr::from_mut(bus);

            let jit_raw = core::ptr::from_mut(self);
            let enter_addr = self.enter_trampoline;
            // SAFETY: `enter_addr` points to our generated SysV AMD64 trampoline in RW->RX
            // `CodeMemory` with signature `extern "sysv64" fn(*mut JitContext, *const u8)`.
            // Deriving `ctx_ptr` from `jit_raw` preserves provenance so C-ABI helpers can
            // access `jit_ptr` cleanly without overlapping `&mut` borrows.
            unsafe {
                let ctx_ptr = core::ptr::addr_of_mut!((*jit_raw).ctx);
                (*ctx_ptr).jit_ptr = jit_raw;
                let enter: extern "sysv64" fn(*mut JitContext, *const u8) =
                    core::mem::transmute(enter_addr);
                enter(ctx_ptr, entry);
            }

            // Clear ephemeral pointers before resuming Rust logic.
            self.ctx.cpu_ptr = core::ptr::null_mut();
            self.ctx.bus_ptr = core::ptr::null_mut();
            self.ctx.jit_ptr = core::ptr::null_mut();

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
                EXIT_UNCOMPILED => {
                    // Loop immediately compiles `cpu.pc` and re-enters native execution.
                }
                EXIT_NEAR_LIMIT => {
                    // Cross the event boundary cycle-accurately using the interpreter.
                    while cpu.cycles < limit {
                        self.step_interp(cpu, bus);
                        limit = target_cycle.min(bus.next_event());
                        cpu.cop0.set_irq_pending(bus.irq_pending());
                        if cpu.cycles >= limit {
                            break;
                        }
                        // If a branch jumped into a different event horizon well below limit,
                        // break back to JIT cleanly.
                        if cpu.cycles.saturating_add(256) < limit {
                            break;
                        }
                    }
                }
                EXIT_INTERP_STEP | EXIT_LOAD_DELAY if cpu.cycles < limit => {
                    self.step_interp(cpu, bus);
                    limit = target_cycle.min(bus.next_event());
                    cpu.cop0.set_irq_pending(bus.irq_pending());
                }
                _ => {
                    // EXIT_LIMIT_OR_IRQ: outer loop re-checks `cycles < limit` and IRQ/mode state.
                }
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
        in_delay_slot: bool,
    },
    BailToInterp {
        from: Patch32,
        pc: u32,
        pending_load: Option<u8>,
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
        in_delay_slot: bool,
    },
    SlowStore {
        from: Patch32,
        resume: usize,
        pc: u32,
        next_pc: u32,
        width: MemWidth,
        pending_load: Option<u8>,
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
        next_pc: u32,
        pending_load: Option<u8>,
        in_delay_slot: bool,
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

/// Emit an inline L1 I-cache tag + valid-mask check for a 16-byte line entered at `pc`.
fn emit_icache_line_check(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    pc: u32,
    line_mask: u8,
    pending_load: Option<u8>,
    in_delay_slot: bool,
) {
    let phys_pc = pc & 0x001F_FFFF;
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
        in_delay_slot,
    });
}

/// Emit direct chain to a compile-time constant `target_pc`.
fn emit_direct_chain(asm: &mut Asm, target_pc: u32) {
    if is_jit_ram_pc(target_pc) {
        let slot_off = (dispatch_slot(target_pc) * 8) as i32;
        asm.mov32_mi(Reg::Rbp, OFF_PC, target_pc);
        asm.mov32_mi(Reg::Rbp, OFF_NEXT_PC, target_pc.wrapping_add(4));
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
fn emit_indirect_chain(asm: &mut Asm, stubs: &mut Vec<ColdStub>) {
    asm.test32_ri(Reg::Rax, 0x7FE0_0003);
    let non_ram = asm.jcc_rel32(Cc::Ne);
    stubs.push(ColdStub::IndirectNonRam { from: non_ram });

    // slot = ((eax >> 31) << 19) | ((eax & 0x001F_FFFF) >> 2)
    asm.mov32_rr(Reg::Rcx, Reg::Rax);
    asm.shr32_ri(Reg::Rcx, 2);
    asm.and32_ri(Reg::Rcx, 0x0007_FFFF);
    asm.mov32_rr(Reg::Rdx, Reg::Rax);
    asm.shr32_ri(Reg::Rdx, 12);
    asm.and32_ri(Reg::Rdx, 0x0008_0000);
    asm.or32_rr(Reg::Rcx, Reg::Rdx);

    asm.mov32_mr(Reg::Rbp, OFF_PC, Reg::Rax);
    asm.add32_ri(Reg::Rax, 4);
    asm.mov32_mr(Reg::Rbp, OFF_NEXT_PC, Reg::Rax);
    asm.jmp_mem64_sib(Reg::Rbx, Reg::Rcx, 8, 0);
}

/// Evaluate a branch or jump instruction, storing `br_target` and `br_taken` in `JitContext`,
/// committing `pending_load`, and writing any link register (`JAL`/`JALR`/`BLTZAL`/`BGEZAL`).
fn emit_branch_eval(
    asm: &mut Asm,
    br_pc: u32,
    d: DecodedInstr,
    pending_load: Option<u8>,
) -> BranchKind {
    let delay_pc = br_pc.wrapping_add(4);
    let fallthrough_pc = br_pc.wrapping_add(8);

    match d.op() {
        op::J => {
            let target = (delay_pc & 0xF000_0000) | d.imm();
            asm.mov32_mi(Reg::Rbp, OFF_BR_TARGET, target);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 0);
            BranchKind::DirectAlways(target)
        }
        op::JAL => {
            let target = (delay_pc & 0xF000_0000) | d.imm();
            asm.mov32_mi(Reg::Rbp, OFF_BR_TARGET, target);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 31);
            asm.mov32_mi(Reg::Rbp, gpr_off(31), fallthrough_pc);
            BranchKind::DirectAlways(target)
        }
        op::JR => {
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.mov32_mr(Reg::Rbp, OFF_BR_TARGET, Reg::Rax);
            asm.mov8_mi(Reg::Rbp, OFF_BR_TAKEN, 1);
            emit_commit_pending(asm, pending_load, 0);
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
            BranchKind::Indirect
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
            } else {
                emit_commit_pending(asm, pending_load, 0);
            }

            BranchKind::DirectCond { taken_pc, not_taken_pc: fallthrough_pc }
        }
        _ => unreachable!("non-branch passed to emit_branch_eval"),
    }
}

/// Emit a single non-branch MIPS instruction. Returns the new `pending_load` register (if any).
fn emit_insn(
    asm: &mut Asm,
    stubs: &mut Vec<ColdStub>,
    pc: u32,
    next_pc: u32,
    d: DecodedInstr,
    pending_load: Option<u8>,
    in_delay_slot: bool,
) -> Option<u8> {
    match d.op() {
        op::NOP => {
            asm.add64_ri(Reg::R14, 1);
            emit_commit_pending(asm, pending_load, 0);
            None
        }

        // --- Shifts ---
        op::SLL => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rt_u8());
            asm.shl32_ri(Reg::Rax, d.shamt() as u8);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }
        op::SRL => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rt_u8());
            asm.shr32_ri(Reg::Rax, d.shamt() as u8);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }
        op::SRA => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rt_u8());
            asm.sar32_ri(Reg::Rax, d.shamt() as u8);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }
        op::SLLV | op::SRLV | op::SRAV => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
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
            None
        }

        // --- HI/LO & Multiply/Divide ---
        op::MFHI | op::MFLO => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            asm.mov64_rm(Reg::Rax, Reg::Rbp, OFF_MULT_DIV_READY);
            asm.cmp64_rr(Reg::R14, Reg::Rax);
            asm.cmov64(Cc::B, Reg::R14, Reg::Rax);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                let src_off = if d.op() == op::MFHI { OFF_HI } else { OFF_LO };
                asm.mov32_rm(Reg::Rax, Reg::Rbp, src_off);
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }
        op::MTHI | op::MTLO => {
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            let dst_off = if d.op() == op::MTHI { OFF_HI } else { OFF_LO };
            asm.mov32_mr(Reg::Rbp, dst_off, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            None
        }
        op::MULT | op::MULTU => {
            asm.add64_ri(Reg::R14, 1);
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
            None
        }
        op::DIV => {
            asm.add64_ri(Reg::R14, 1);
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
            None
        }
        op::DIVU => {
            asm.add64_ri(Reg::R14, 1);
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
            None
        }

        // --- R-type ALU ---
        op::ADD | op::SUB => {
            let rd = d.rd_u8();
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            if d.op() == op::ADD {
                asm.add32_rr(Reg::Rax, Reg::Rcx);
            } else {
                asm.sub32_rr(Reg::Rax, Reg::Rcx);
            }
            let ovf = asm.jcc_rel32(Cc::O);
            stubs.push(ColdStub::BailToInterp { from: ovf, pc, pending_load, in_delay_slot });
            asm.add64_ri(Reg::R14, 1);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }
        op::ADDU | op::SUBU | op::AND | op::OR | op::XOR | op::NOR => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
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
            None
        }
        op::SLT | op::SLTU => {
            let rd = d.rd_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            emit_load_gpr(asm, Reg::Rcx, d.rt_u8());
            asm.cmp32_rr(Reg::Rax, Reg::Rcx);
            asm.setcc_zext32(if d.op() == op::SLT { Cc::L } else { Cc::B }, Reg::Rax);
            emit_commit_pending(asm, pending_load, rd);
            if rd != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rd), Reg::Rax);
            }
            None
        }

        // --- I-type ALU ---
        op::ADDI => {
            let rt = d.rt_u8();
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.add32_ri(Reg::Rax, d.imm() as i32);
            let ovf = asm.jcc_rel32(Cc::O);
            stubs.push(ColdStub::BailToInterp { from: ovf, pc, pending_load, in_delay_slot });
            asm.add64_ri(Reg::R14, 1);
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            None
        }
        op::ADDIU => {
            let rt = d.rt_u8();
            asm.add64_ri(Reg::R14, 1);
            if d.rs_u8() == 0 {
                asm.mov32_ri(Reg::Rax, d.imm());
            } else {
                emit_load_gpr(asm, Reg::Rax, d.rs_u8());
                if d.imm() != 0 {
                    asm.add32_ri(Reg::Rax, d.imm() as i32);
                }
            }
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            None
        }
        op::SLTI | op::SLTIU => {
            let rt = d.rt_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            asm.cmp32_ri(Reg::Rax, d.imm() as i32);
            asm.setcc_zext32(if d.op() == op::SLTI { Cc::L } else { Cc::B }, Reg::Rax);
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, gpr_off(rt), Reg::Rax);
            }
            None
        }
        op::ANDI | op::ORI | op::XORI => {
            let rt = d.rt_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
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
            None
        }
        op::LUI => {
            let rt = d.rt_u8();
            asm.add64_ri(Reg::R14, 1);
            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mi(Reg::Rbp, gpr_off(rt), d.imm());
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
            asm.test32_ri(Reg::Rax, test_mask);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM path: +1 fetch + 4 RAM load cycles = +5 cycles.
            asm.and32_ri(Reg::Rax, 0x001F_FFFF);
            asm.add64_ri(Reg::R14, 5);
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
                in_delay_slot,
            });

            emit_commit_pending(asm, pending_load, rt);
            if rt != 0 {
                asm.mov32_mr(Reg::Rbp, OFF_PENDING_VAL, Reg::Rax);
                Some(rt)
            } else {
                None
            }
        }

        op::LWL | op::LWR => {
            let rt = d.rt_u8();
            asm.add64_ri(Reg::R14, 1);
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
                Some(rt)
            } else {
                None
            }
        }

        // --- Stores ---
        op::SB | op::SH | op::SW => {
            let (width, test_mask) = match d.op() {
                op::SB => (MemWidth::Byte, 0x7F80_0000u32),
                op::SH => (MemWidth::Half, 0x7F80_0001u32),
                op::SW => (MemWidth::Word, 0x7F80_0003u32),
                _ => unreachable!(),
            };
            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            emit_load_gpr(asm, Reg::Rdx, d.rt_u8());
            asm.test32_ri(Reg::Rax, test_mask);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM store + exact 4 KiB SMC bitmap check.
            asm.and32_ri(Reg::Rax, 0x001F_FFFF);
            asm.add64_ri(Reg::R14, 1);
            match width {
                MemWidth::Byte => asm.mov8_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
                MemWidth::Half => asm.mov16_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
                MemWidth::Word => asm.mov32_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx),
            }
            asm.mov32_rr(Reg::Rcx, Reg::Rax);
            asm.shr32_ri(Reg::Rcx, 12);
            asm.bt64_mdr(Reg::Rbp, OFF_CODE_PAGE_BITMAP, Reg::Rcx);
            let smc = asm.jcc_rel32(Cc::B); // CF == 1 (jc)
            stubs.push(ColdStub::SmcHit { from: smc, next_pc, pending_load, in_delay_slot });

            let resume = asm.pos();
            stubs.push(ColdStub::SlowStore {
                from: slow,
                resume,
                pc,
                next_pc,
                width,
                pending_load,
                in_delay_slot,
            });

            emit_commit_pending(asm, pending_load, 0);
            None
        }

        op::SWL | op::SWR => {
            asm.add64_ri(Reg::R14, 1);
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
            None
        }

        // --- COP2 (GTE) ---
        op::COP2_CMD => {
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp { from: no_cu2, pc, pending_load, in_delay_slot });

            asm.add64_ri(Reg::R14, 1);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, d.imm());
            asm.mov64_ri(Reg::Rax, jit_cop2_command as *const () as usize as u64);
            asm.call_reg(Reg::Rax);
            asm.add64_rr(Reg::R14, Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            None
        }
        op::MFC2 | op::CFC2 => {
            let rt = d.rt_u8();
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp { from: no_cu2, pc, pending_load, in_delay_slot });

            asm.add64_ri(Reg::R14, 1);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, u32::from(d.rd_u8()));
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
                Some(rt)
            } else {
                None
            }
        }
        op::MTC2 | op::CTC2 => {
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp { from: no_cu2, pc, pending_load, in_delay_slot });

            asm.add64_ri(Reg::R14, 1);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, u32::from(d.rd_u8()));
            emit_load_gpr(asm, Reg::Rdx, d.rt_u8());
            let helper = if d.op() == op::MTC2 {
                jit_cop2_write_data as *const () as usize
            } else {
                jit_cop2_write_ctrl as *const () as usize
            };
            asm.mov64_ri(Reg::Rax, helper as u64);
            asm.call_reg(Reg::Rax);
            emit_commit_pending(asm, pending_load, 0);
            None
        }
        op::LWC2 => {
            let rt = d.rt_u8();
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp { from: no_cu2, pc, pending_load, in_delay_slot });

            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            asm.test32_ri(Reg::Rax, 3);
            let misalign = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::BailToInterp { from: misalign, pc, pending_load, in_delay_slot });

            asm.test32_ri(Reg::Rax, 0x7F80_0000);
            let slow = asm.jcc_rel32(Cc::Ne);

            // Fast Main RAM read -> COP2 data register write.
            asm.and32_ri(Reg::Rax, 0x001F_FFFF);
            asm.add64_ri(Reg::R14, 5);
            asm.mov32_rm_idx(Reg::Rdx, Reg::R12, Reg::Rax);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, u32::from(rt));
            asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
            asm.call_reg(Reg::Rax);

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
            None
        }
        op::SWC2 => {
            let rt = d.rt_u8();
            asm.cmp8_mi(Reg::Rbp, OFF_CU2_ENABLED, 0);
            let no_cu2 = asm.jcc_rel32(Cc::E);
            stubs.push(ColdStub::BailToInterp { from: no_cu2, pc, pending_load, in_delay_slot });

            emit_load_gpr(asm, Reg::Rax, d.rs_u8());
            if d.imm() != 0 {
                asm.add32_ri(Reg::Rax, d.imm() as i32);
            }
            asm.test32_ri(Reg::Rax, 3);
            let misalign = asm.jcc_rel32(Cc::Ne);
            stubs.push(ColdStub::BailToInterp { from: misalign, pc, pending_load, in_delay_slot });

            asm.mov32_mr(Reg::Rbp, OFF_SCRATCH_VADDR, Reg::Rax);
            asm.mov64_rr(Reg::Rdi, Reg::Rbp);
            asm.mov32_ri(Reg::Rsi, u32::from(rt));
            asm.mov64_ri(Reg::Rax, jit_cop2_read_data as *const () as usize as u64);
            asm.call_reg(Reg::Rax);
            asm.mov32_rr(Reg::Rdx, Reg::Rax); // val
            asm.mov32_rm(Reg::Rax, Reg::Rbp, OFF_SCRATCH_VADDR); // vaddr

            asm.test32_ri(Reg::Rax, 0x7F80_0000);
            let slow = asm.jcc_rel32(Cc::Ne);

            asm.and32_ri(Reg::Rax, 0x001F_FFFF);
            asm.add64_ri(Reg::R14, 1);
            asm.mov32_mr_idx(Reg::R12, Reg::Rax, Reg::Rdx);
            asm.mov32_rr(Reg::Rcx, Reg::Rax);
            asm.shr32_ri(Reg::Rcx, 12);
            asm.bt64_mdr(Reg::Rbp, OFF_CODE_PAGE_BITMAP, Reg::Rcx);
            let smc = asm.jcc_rel32(Cc::B);
            stubs.push(ColdStub::SmcHit { from: smc, next_pc, pending_load, in_delay_slot });

            let resume = asm.pos();
            stubs.push(ColdStub::SlowStore {
                from: slow,
                resume,
                pc,
                next_pc,
                width: MemWidth::Word,
                pending_load,
                in_delay_slot,
            });
            emit_commit_pending(asm, pending_load, 0);
            None
        }

        _ => unreachable!("unexpected opcode in emit_insn: {}", d.op()),
    }
}

/// Emit common bailout sequence to `EXIT_INTERP_STEP` at `pc`.
fn emit_bail_to_interp_body(asm: &mut Asm, pc: u32, pending_load: Option<u8>, in_delay_slot: bool) {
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
fn emit_cold_stubs(asm: &mut Asm, stubs: &[ColdStub]) {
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
                in_delay_slot,
            } => {
                asm.patch_here(from_tag);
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
                emit_bail_to_interp_body(asm, pc, pending_load, in_delay_slot);
            }
            ColdStub::BailToInterp { from, pc, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                emit_bail_to_interp_body(asm, pc, pending_load, in_delay_slot);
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
                in_delay_slot,
            } => {
                asm.patch_here(from);
                // Alignment check before incrementing cycles.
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

                // Safe to increment fetch cycle now.
                asm.add64_ri(Reg::R14, 1);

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
                asm.jmp_to(resume);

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
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, rt);
                if rt != 0 {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, rt);
                    asm.mov32_mr(Reg::Rbp, OFF_LOAD_DELAY_VAL, Reg::Rax);
                } else {
                    asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                }
                emit_post_insn_exit(asm, next_pc, in_delay_slot);

                if let Some(m) = misalign {
                    asm.patch_here(m);
                    emit_bail_to_interp_body(asm, pc, pending_load, in_delay_slot);
                }
            }
            ColdStub::SlowStore {
                from,
                resume,
                pc,
                next_pc,
                width,
                pending_load,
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

                asm.add64_ri(Reg::R14, 1);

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
                asm.jmp_to(resume);

                // General slow helper (MMIO, DMA, KSEG1 RAM, 0xFFFE_0130).
                asm.patch_here(not_sp);
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rax);
                // `edx` already holds the value to write.
                let helper = match width {
                    MemWidth::Byte => jit_write8_slow as *const () as usize,
                    MemWidth::Half => jit_write16_slow as *const () as usize,
                    MemWidth::Word => jit_write32_slow as *const () as usize,
                };
                asm.mov64_ri(Reg::Rax, helper as u64);
                asm.call_reg(Reg::Rax);
                asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
                asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
                let do_exit = asm.jcc_rel32(Cc::Ne);
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, 0);
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);

                if let Some(m) = misalign {
                    asm.patch_here(m);
                    emit_bail_to_interp_body(asm, pc, pending_load, in_delay_slot);
                }
            }
            ColdStub::SlowLwc2 { from, resume, next_pc, rt, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                asm.add64_ri(Reg::R14, 1);

                // Scratchpad check.
                asm.mov32_rr(Reg::Rcx, Reg::Rax);
                asm.and32_ri(Reg::Rcx, 0x7FFF_FC00);
                asm.cmp32_ri(Reg::Rcx, 0x1F80_0000);
                let not_sp = asm.jcc_rel32(Cc::Ne);
                asm.and32_ri(Reg::Rax, 0x3FF);
                asm.mov32_rm_idx(Reg::Rdx, Reg::R13, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.jmp_to(resume);

                asm.patch_here(not_sp);
                asm.mov64_mr(Reg::Rbp, OFF_CYCLES, Reg::R14);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rax);
                asm.mov64_ri(Reg::Rax, jit_read32_slow as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov32_rr(Reg::Rdx, Reg::Rax);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_ri(Reg::Rsi, u32::from(rt));
                asm.mov64_ri(Reg::Rax, jit_cop2_write_data as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov64_rm(Reg::R14, Reg::Rbp, OFF_CYCLES);
                asm.mov64_rm(Reg::R15, Reg::Rbp, OFF_LIMIT);
                asm.cmp8_mi(Reg::Rbp, OFF_IRQ_OR_SLOW_EXIT, 0);
                let do_exit = asm.jcc_rel32(Cc::Ne);
                asm.jmp_to(resume);

                asm.patch_here(do_exit);
                emit_commit_pending(asm, pending_load, 0);
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
            }
            ColdStub::SmcHit { from, next_pc, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                emit_commit_pending(asm, pending_load, 0);
                asm.mov64_rr(Reg::Rdi, Reg::Rbp);
                asm.mov32_rr(Reg::Rsi, Reg::Rcx); // page index (0..511)
                asm.mov64_ri(Reg::Rax, jit_smc_invalidate as *const () as usize as u64);
                asm.call_reg(Reg::Rax);
                asm.mov8_mi(Reg::Rbp, OFF_LOAD_DELAY_REG, 0);
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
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
                emit_post_insn_exit(asm, next_pc, in_delay_slot);
            }
            ColdStub::SlowExitAfterStore { from, next_pc, pending_load, in_delay_slot } => {
                asm.patch_here(from);
                emit_commit_pending(asm, pending_load, 0);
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
        }
    }
}

// ---------------------------------------------------------------------------
// SysV AMD64 C-ABI runtime helpers invoked by JIT blocks
// ---------------------------------------------------------------------------

/// Refill a missed 16-byte L1 I-cache line and return extra stall cycles (`cost - 1`),
/// or `u32::MAX` if word 0 was valid (synthetic non-contiguous `isolated_write` mask).
extern "sysv64" fn jit_icache_miss(ctx: *mut JitContext, phys_pc: u32, _line_mask: u32) -> u32 {
    // SAFETY: `ctx`, `cpu_ptr`, and `bus_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let c = &mut *ctx;
        let cpu = &mut *c.cpu_ptr;
        let bus = &mut *c.bus_ptr;
        if cpu.icache.peek_line_word(phys_pc).is_some() {
            return u32::MAX;
        }
        cpu.icache.jit_miss_refill(phys_pc, bus)
    }
}

extern "sysv64" fn jit_smc_invalidate(ctx: *mut JitContext, page: u32) {
    // SAFETY: `ctx` and `jit_ptr` are valid for the synchronous `run_until` call.
    unsafe {
        let jit = &mut *(*ctx).jit_ptr;
        jit.invalidate_page(page as usize);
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
