//! Pluggable Precision Geometry Transform Pipeline (PGXP) bus hook trait.
//!
//! Keeps `crates/ps1emu-core` pure and free of PGXP implementation logic while allowing
//! the optional `extras/ps1-pgxp` crate to observe GTE projection, RAM/scratchpad vertex
//! transfers, DMA2/GP0 packets, and optional CPU register moves with zero overhead when
//! detached (`None`).

use ps1_gpu::PgxpVert;
use ps1_gte::GtePrecisionHook;

/// Bus-level PGXP hook attached to [`crate::System`] as `Option<Box<dyn PgxpBusHook>>`.
///
/// When `None` (the default), all CPU, JIT, GTE, bus, and GPU hot paths run completely
/// untouched.
pub trait PgxpBusHook: GtePrecisionHook + Send {
    /// Returns `true` when CPU GPR shadow tracking (`Memory + CPU` mode) is active.
    fn needs_cpu_tracking(&self) -> bool;

    /// Bitmask of currently valid CPU GPR shadows for fast JIT guard checks.
    ///
    /// Bits `1..=31` reflect `gpr_shadow[1..=31].is_valid()` and bit `0` reflects whether
    /// a valid pending MIPS load-delay shadow is in flight.
    fn gpr_shadow_mask(&self) -> u32 {
        0
    }

    /// Raw pointer to the live 32-bit `gpr_shadow_mask` word inside this hook for zero-vtable
    /// mask refresh inside JIT runtime helpers. Returns `null` if unavailable.
    fn gpr_shadow_mask_ptr(&self) -> *const u32 {
        core::ptr::null()
    }

    /// Raw pointer and covered 32-bit word count of a packed Main RAM shadow-validity bitmap
    /// (`1 bit` per 32-bit Main RAM word, word `idx >> 6`, bit `idx & 63`) for zero-FFI JIT
    /// fast-path checks on Main RAM loads and stores. Returns `(null, 0)` if unavailable.
    fn ram_valid_bitmap(&self) -> (*const u64, usize) {
        (core::ptr::null(), 0)
    }

    /// Packed Main RAM shadow-validity bitmap slice (`1 bit` per 32-bit Main RAM word,
    /// `slice[idx >> 6] & (1u64 << (idx & 63))`) for safe fast-path checks in DMA2 and core code.
    /// Returns an empty slice if unavailable.
    fn ram_valid_bitmap_slice(&self) -> &[u64] {
        &[]
    }

    /// Returns `true` when `lookup_dma_vertex` may still return a vertex from a screen-coordinate
    /// vertex cache even when the Main RAM shadow bitmap bit for that word is clear.
    fn uses_vertex_cache(&self) -> bool {
        false
    }

    /// Clear all transient shadow memory, register shadows, and caches (on reset or load state).
    fn reset(&mut self);

    /// Clear CPU GPR and pending load-delay shadows while preserving RAM, Scratchpad, and GTE
    /// shadows (called across BIOS exception TCB save/restore boundaries).
    fn clear_gpr_shadows(&mut self) {}

    /// Called once per completed video frame (for example, to clear per-frame vertex caches).
    fn on_frame_end(&mut self) {}

    /// Invalidate the 32-bit shadow word containing Main RAM byte offset `ram_offset`.
    fn invalidate_ram_word(&mut self, ram_offset: usize);

    /// Invalidate all 32-bit shadow words overlapping Main RAM range `[start..start + len]`.
    fn invalidate_ram_range(&mut self, start: usize, len: usize);

    /// Invalidate the 32-bit shadow word containing Scratchpad byte offset `sp_offset`.
    fn invalidate_scratchpad_word(&mut self, sp_offset: usize);

    /// Notify after `MTC2` wrote `value` to GTE data register `gte_reg` (when CPU tracking is off).
    fn on_mtc2(&mut self, gte_reg: u8, value: u32);

    /// Notify that `SWC2` stored GTE data register `gte_reg` (`value`) to physical address `phys_addr`.
    fn on_swc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32);

    /// Notify that `LWC2` loaded `value` from physical address `phys_addr` into GTE data register `gte_reg`.
    fn on_lwc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32);

    /// Resolve a high-precision vertex for a 32-bit GP0 packet word read from Main RAM
    /// during DMA2 (`ram_offset` is word-aligned within Main RAM).
    fn lookup_dma_vertex(&self, ram_offset: usize, word: u32) -> Option<PgxpVert>;

    /// Resolve a high-precision vertex for a direct CPU write to `GP0` (`0x1F80_1810`).
    fn lookup_direct_gp0(&mut self, word: u32) -> Option<PgxpVert>;

    /// Commit any pending MIPS load-delay shadow to GPR `pending_reg` (`Memory + CPU` mode).
    fn on_cpu_commit_load_delay(&mut self, pending_reg: u8);

    /// Propagate a verbatim GPR copy `dst <- src` (`ADDU`/`OR`/`MOVE`), committing `pending_reg`
    /// in exact MIPS pipeline order (`Memory + CPU` mode).
    fn on_cpu_gpr_move(&mut self, dst: u8, src: u8, val: u32, pending_reg: u8);

    /// Propagate a left-shifted GPR `dst <- src << shamt` (`SLL`, `Memory + CPU` mode).
    fn on_cpu_gpr_sll(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8);

    /// Propagate an arithmetic right shift `dst <- (src as i32) >> shamt` (`SRA`,
    /// `Memory + CPU` mode).
    fn on_cpu_gpr_sra(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8);

    /// Propagate a logical right shift `dst <- src >> shamt` (`SRL`, `Memory + CPU` mode).
    fn on_cpu_gpr_srl(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        let _ = (src, shamt, val);
        self.on_cpu_gpr_invalidate(dst, pending_reg);
    }

    /// Propagate a bitwise low-bit flag update or X/Y halfword pack/extract (`Memory + CPU` mode).
    fn on_cpu_gpr_flag_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8);

    /// Propagate an additive/subtractive operation (`ADD`/`ADDU`/`ADDI`/`ADDIU`/`SUB`/`SUBU`)
    /// supporting shifted flags, X/Y recombine, and screen-offset tracking (`Memory + CPU` mode).
    fn on_cpu_gpr_add_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8) {
        self.on_cpu_gpr_flag_op(dst, src_a, src_b, val, pending_reg);
    }

    /// Invalidate GPR shadow `dst` after a non-copy ALU write, committing `pending_reg`
    /// (`Memory + CPU` mode).
    fn on_cpu_gpr_invalidate(&mut self, dst: u8, pending_reg: u8);

    /// Schedule a load-delay shadow into `dst` from GTE data register `gte_reg` (`MFC2`,
    /// `Memory + CPU` mode).
    fn on_cpu_mfc2(&mut self, dst: u8, gte_reg: u8, val: u32, pending_reg: u8);

    /// Copy GPR shadow `src` into GTE data register `gte_reg` (`MTC2`, before load-delay commit,
    /// `Memory + CPU` mode).
    fn on_cpu_mtc2(&mut self, src: u8, gte_reg: u8, val: u32);

    /// Schedule a load-delay shadow into `dst` from physical address `phys_addr` (`LW`,
    /// `Memory + CPU` mode).
    fn on_cpu_lw(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8);

    /// Schedule a partial 16-bit load-delay shadow into `dst` from `phys_addr` (`LH`/`LHU`,
    /// `Memory + CPU` mode).
    fn on_cpu_lh(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8) {
        let _ = (phys_addr, val);
        self.on_cpu_load_invalidate(dst, pending_reg);
    }

    /// Schedule an invalid load-delay shadow into `dst` (`Memory + CPU` mode).
    fn on_cpu_load_invalidate(&mut self, dst: u8, pending_reg: u8);

    /// Propagate GPR shadow `src` to physical address `phys_addr` (`SW`, before load-delay commit,
    /// `Memory + CPU` mode).
    fn on_cpu_sw(&mut self, src: u8, phys_addr: u32, val: u32);

    /// Propagate or invalidate a 16-bit halfword shadow at `phys_addr` (`SH`, before load-delay
    /// commit, `Memory + CPU` mode).
    fn on_cpu_sh(&mut self, src: u8, phys_addr: u32, val: u32) {
        let _ = (src, val);
        if phys_addr < 0x0080_0000 {
            self.invalidate_ram_word(phys_addr as usize);
        } else if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            self.invalidate_scratchpad_word((phys_addr & 0x3FF) as usize);
        }
    }
}
