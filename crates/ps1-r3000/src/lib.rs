//! MIPS R3000A CPU core, COP0 system control coprocessor, 4 KiB instruction cache,
//! and the zero-cost monomorphized [`Bus`] boundary for PlayStation emulation.
#![forbid(unsafe_code)]

pub mod cop0;
pub mod decode;
mod exec;
pub mod icache;

pub use cop0::Cop0;
pub use exec::virt_to_phys;
pub use icache::ICache;

/// Master PlayStation CPU clock frequency in Hz (`44_100 * 768`).
pub const CPU_CLOCK_HZ: u32 = 33_868_800;

/// R3000A reset program counter (`KSEG1` start of BIOS ROM).
pub const RESET_PC: u32 = 0xBFC0_0000;

/// Exception vector in RAM (`SR.BEV == 0`).
pub const EXCEPTION_VECTOR_RAM: u32 = 0x8000_0080;

/// Boot exception vector in ROM (`SR.BEV == 1`).
pub const EXCEPTION_VECTOR_ROM: u32 = 0xBFC0_0180;

/// MIPS R3000A exception codes written to COP0 `Cause[6:2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Exception {
    /// Hardware or software interrupt (`Int`).
    Interrupt = 0x00,
    /// Address error on data load or instruction fetch (`AdEL`).
    AddressErrorLoad = 0x04,
    /// Address error on data store (`AdES`).
    AddressErrorStore = 0x05,
    /// Bus error on instruction fetch (`IBE`).
    BusErrorFetch = 0x06,
    /// Bus error on data load/store (`DBE`).
    BusErrorData = 0x07,
    /// `SYSCALL` instruction (`Sys`).
    Syscall = 0x08,
    /// `BREAK` instruction (`Bp`).
    Breakpoint = 0x09,
    /// Reserved / illegal instruction (`RI`).
    ReservedInstruction = 0x0A,
    /// Coprocessor unusable (`CpU`).
    CoprocessorUnusable = 0x0B,
    /// Arithmetic signed overflow (`Ov`).
    Overflow = 0x0C,
}

/// Memory, coprocessor 2 (GTE), interrupt, and event-horizon interface between
/// [`Cpu`] and the PlayStation motherboard.
///
/// Implementations are passed generically (`&mut impl Bus`) so hot RAM/scratchpad
/// paths inline directly into the CPU execution loop with no virtual dispatch.
pub trait Bus {
    /// Bitmask applied to Main RAM physical addresses (`0x001F_FFFF` for stock 2 MiB,
    /// `0x007F_FFFF` for expanded 8 MiB).
    #[inline(always)]
    fn ram_mask(&self) -> u32 {
        0x001F_FFFF
    }

    /// Fetch a 32-bit instruction word from physical address `phys_addr` (4-byte aligned).
    fn fetch32(&mut self, phys_addr: u32) -> u32 {
        self.read32(phys_addr)
    }

    /// Fetch a 4-word (16-byte aligned) instruction cache line starting at `base_addr`.
    #[inline(always)]
    fn fetch_line4(&mut self, base_addr: u32) -> [u32; 4] {
        [
            self.fetch32(base_addr),
            self.fetch32(base_addr + 4),
            self.fetch32(base_addr + 8),
            self.fetch32(base_addr + 12),
        ]
    }

    /// Read an 8-bit value from Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_read8(&mut self, phys_addr: u32) -> u8 {
        self.read8(phys_addr)
    }

    /// Read a 16-bit little-endian value from Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_read16(&mut self, phys_addr: u32) -> u16 {
        self.read16(phys_addr)
    }

    /// Read a 32-bit little-endian value from Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_read32(&mut self, phys_addr: u32) -> u32 {
        self.read32(phys_addr)
    }

    /// Write an 8-bit value to Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_write8(&mut self, phys_addr: u32, value: u8) {
        self.write8(phys_addr, value);
    }

    /// Write a 16-bit little-endian value to Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_write16(&mut self, phys_addr: u32, value: u16) {
        self.write16(phys_addr, value);
    }

    /// Write a 32-bit little-endian value to Main RAM (`phys_addr < 0x0080_0000`, caller-verified).
    #[inline(always)]
    fn ram_write32(&mut self, phys_addr: u32, value: u32) {
        self.write32(phys_addr, value);
    }

    /// Read an 8-bit value from Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_read8(&mut self, phys_addr: u32) -> u8 {
        self.read8(phys_addr)
    }

    /// Read a 16-bit little-endian value from Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_read16(&mut self, phys_addr: u32) -> u16 {
        self.read16(phys_addr)
    }

    /// Read a 32-bit little-endian value from Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_read32(&mut self, phys_addr: u32) -> u32 {
        self.read32(phys_addr)
    }

    /// Write an 8-bit value to Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_write8(&mut self, phys_addr: u32, value: u8) {
        self.write8(phys_addr, value);
    }

    /// Write a 16-bit little-endian value to Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_write16(&mut self, phys_addr: u32, value: u16) {
        self.write16(phys_addr, value);
    }

    /// Write a 32-bit little-endian value to Scratchpad (`0x1F80_0000..0x1F80_0400`, caller-verified).
    #[inline(always)]
    fn scratchpad_write32(&mut self, phys_addr: u32, value: u32) {
        self.write32(phys_addr, value);
    }

    /// Read an 8-bit value from physical address `phys_addr`.
    fn read8(&mut self, phys_addr: u32) -> u8;

    /// Read a 16-bit little-endian value from physical address `phys_addr` (2-byte aligned).
    fn read16(&mut self, phys_addr: u32) -> u16;

    /// Read a 32-bit little-endian value from physical address `phys_addr` (4-byte aligned).
    fn read32(&mut self, phys_addr: u32) -> u32;

    /// Write an 8-bit value to physical address `phys_addr`.
    fn write8(&mut self, phys_addr: u32, value: u8);

    /// Write a 16-bit little-endian value to physical address `phys_addr` (2-byte aligned).
    fn write16(&mut self, phys_addr: u32, value: u16);

    /// Write a 32-bit little-endian value to physical address `phys_addr` (4-byte aligned).
    fn write32(&mut self, phys_addr: u32, value: u32);

    /// Returns `true` when any unmasked hardware IRQ line is asserted (`(I_STAT & I_MASK) != 0`).
    ///
    /// Must be a cheap flag check and never trigger peripheral catch-up.
    #[inline]
    fn irq_pending(&self) -> bool {
        false
    }

    /// Earliest CPU cycle at which any scheduled peripheral event must be serviced.
    #[inline]
    fn next_event(&self) -> u64 {
        u64::MAX
    }

    /// Synchronize the bus's current CPU cycle counter before an MMIO access.
    #[inline]
    fn set_cycle(&mut self, _cycle: u64) {}

    /// Read a COP2 (GTE) data register (`0..=31`).
    #[inline]
    fn cop2_read_data(&mut self, _reg: u8) -> u32 {
        0
    }

    /// Write a COP2 (GTE) data register (`0..=31`).
    #[inline]
    fn cop2_write_data(&mut self, _reg: u8, _value: u32) {}

    /// Read a COP2 (GTE) control register (`0..=31`).
    #[inline]
    fn cop2_read_ctrl(&mut self, _reg: u8) -> u32 {
        0
    }

    /// Write a COP2 (GTE) control register (`0..=31`).
    #[inline]
    fn cop2_write_ctrl(&mut self, _reg: u8, _value: u32) {}

    /// Execute a COP2 (GTE) command word (full 32-bit opcode) and return its cycle cost.
    #[inline]
    fn cop2_command(&mut self, _opcode: u32) -> u32 {
        1
    }

    /// Optional hook for built-in BIOS trap instructions executed from the BIOS ROM window.
    ///
    /// Returns `true` if the bus handled the trap and updated CPU state directly.
    #[inline]
    fn on_bios_trap(&mut self, _cpu: &mut Cpu, _code: u32) -> bool {
        false
    }

    /// Returns `true` when an attached extra requests per-instruction CPU GPR tracking
    /// (e.g., PGXP `Memory + CPU` mode).
    ///
    /// When `false` (the default), the CPU executes the monomorphized fast loop with zero
    /// tracking code emitted.
    #[inline(always)]
    fn cpu_shadow_tracking_enabled(&self) -> bool {
        false
    }

    /// Notify the bus after `MTC2` wrote `value` to COP2 data register `gte_reg` (when CPU
    /// GPR shadow tracking is off).
    #[inline(always)]
    fn on_cop2_mtc2(&mut self, _gte_reg: u8, _value: u32) {}

    /// Notify the bus that `SWC2` is storing COP2 data register `gte_reg` (`value`) to
    /// physical address `phys_addr`.
    #[inline(always)]
    fn on_cop2_swc2(&mut self, _gte_reg: u8, _phys_addr: u32, _value: u32) {}

    /// Notify the bus that `LWC2` loaded `value` from physical address `phys_addr` into
    /// COP2 data register `gte_reg`.
    #[inline(always)]
    fn on_cop2_lwc2(&mut self, _gte_reg: u8, _phys_addr: u32, _value: u32) {}

    /// Commit any pending load-delay shadow to GPR `pending_reg` (called only when
    /// [`Bus::cpu_shadow_tracking_enabled`] is `true`).
    #[inline(always)]
    fn on_cpu_commit_load_delay(&mut self, _pending_reg: u8) {}

    /// Propagate a verbatim GPR copy `dst <- src` (such as `ADDU`/`OR`/`MOVE`), committing
    /// any pending load-delay shadow on `pending_reg` in exact MIPS pipeline order.
    #[inline(always)]
    fn on_cpu_gpr_move(&mut self, _dst: u8, _src: u8, _val: u32, _pending_reg: u8) {}

    /// Propagate a left-shifted GPR `dst <- src << shamt` (`SLL` with `shamt > 0`), committing
    /// `pending_reg`. Used when games shift a packed `SXY` word left to pack clip flags into the
    /// low bits.
    #[inline(always)]
    fn on_cpu_gpr_sll(&mut self, _dst: u8, _src: u8, _shamt: u8, _val: u32, _pending_reg: u8) {}

    /// Propagate an arithmetic right shift `dst <- (src as i32) >> shamt` (`SRA` with
    /// `shamt > 0`), committing `pending_reg`. Restores a previously left-shifted `SXY` shadow
    /// or extracts a high-16 `Y` component at `shamt == 16`.
    #[inline(always)]
    fn on_cpu_gpr_sra(&mut self, _dst: u8, _src: u8, _shamt: u8, _val: u32, _pending_reg: u8) {}

    /// Propagate a logical right shift `dst <- src >> shamt` (`SRL` with `shamt > 0`), committing
    /// `pending_reg`. Used when games extract a high-16 `Y` coordinate via `SRL 16`.
    #[inline(always)]
    fn on_cpu_gpr_srl(&mut self, _dst: u8, _src: u8, _shamt: u8, _val: u32, _pending_reg: u8) {}

    /// Propagate a bitwise low-bit flag update or X/Y halfword pack/extract (`ORI`/`ANDI`/`XORI`/
    /// `OR`/`AND`/`XOR`), committing `pending_reg`.
    #[inline(always)]
    fn on_cpu_gpr_flag_op(
        &mut self,
        _dst: u8,
        _src_a: u8,
        _src_b: u8,
        _val: u32,
        _pending_reg: u8,
    ) {
    }

    /// Propagate an additive/subtractive GPR operation (`ADD`/`ADDU`/`ADDI`/`ADDIU`/`SUB`/`SUBU`)
    /// supporting shifted flags, X/Y recombine, and screen-offset tracking, committing
    /// `pending_reg`.
    #[inline(always)]
    fn on_cpu_gpr_add_op(&mut self, _dst: u8, _src_a: u8, _src_b: u8, _val: u32, _pending_reg: u8) {
    }

    /// Invalidate GPR shadow `dst` after a non-copy register write, committing `pending_reg`.
    #[inline(always)]
    fn on_cpu_gpr_invalidate(&mut self, _dst: u8, _pending_reg: u8) {}

    /// Schedule a load-delay shadow into `dst` from COP2 data register `gte_reg` (`MFC2`).
    #[inline(always)]
    fn on_cpu_mfc2(&mut self, _dst: u8, _gte_reg: u8, _val: u32, _pending_reg: u8) {}

    /// Copy GPR shadow `src` into COP2 data register `gte_reg` (`MTC2`, before load-delay commit).
    #[inline(always)]
    fn on_cpu_mtc2(&mut self, _src: u8, _gte_reg: u8, _val: u32) {}

    /// Schedule a load-delay shadow into `dst` from physical address `phys_addr` (`LW`).
    #[inline(always)]
    fn on_cpu_lw(&mut self, _dst: u8, _phys_addr: u32, _val: u32, _pending_reg: u8) {}

    /// Schedule a partial 16-bit load-delay shadow into `dst` from `phys_addr` (`LH`/`LHU`).
    #[inline(always)]
    fn on_cpu_lh(&mut self, _dst: u8, _phys_addr: u32, _val: u32, _pending_reg: u8) {}

    /// Schedule an invalid load-delay shadow into `dst` (`LB`/`LBU`/`LWL`/`LWR`/`MFC0`/`CFC2`).
    #[inline(always)]
    fn on_cpu_load_invalidate(&mut self, _dst: u8, _pending_reg: u8) {}

    /// Propagate GPR shadow `src` to physical address `phys_addr` (`SW`, before load-delay commit).
    #[inline(always)]
    fn on_cpu_sw(&mut self, _src: u8, _phys_addr: u32, _val: u32) {}

    /// Propagate or invalidate a 16-bit halfword shadow at `phys_addr` (`SH`, before load-delay commit).
    #[inline(always)]
    fn on_cpu_sh(&mut self, _src: u8, _phys_addr: u32, _val: u32) {}
}

/// MIPS R3000A processor state.
#[derive(Clone, Debug)]
pub struct Cpu {
    /// General-purpose registers `$0..=$31` (`$0` is always zero).
    pub regs: [u32; 32],
    /// Current program counter.
    pub pc: u32,
    /// Next program counter (holds branch target during a branch delay slot).
    pub next_pc: u32,
    /// `true` when the instruction at `pc` is executing in a branch delay slot.
    pub in_delay_slot: bool,
    /// `true` when the preceding branch was taken (sets `Cause.BT` and `TAR` on exception).
    pub branch_taken: bool,
    /// Pending load delay slot `(register_index, value)` (`0` means no pending load).
    pub load_delay: (u8, u32),
    /// Multiply/divide high result register.
    pub hi: u32,
    /// Multiply/divide low result register.
    pub lo: u32,
    /// Cycle at which the in-flight `MULT`/`DIV` finishes and `MFHI`/`MFLO` will not stall.
    pub mult_div_ready_cycle: u64,
    /// System control coprocessor (COP0).
    pub cop0: Cop0,
    /// 4 KiB direct-mapped instruction cache and `0xFFFE_0130` cache control register.
    pub icache: ICache,
    /// Total elapsed CPU cycles since reset.
    pub cycles: u64,
    /// Derived negative-cache hint: last taken backward branch PC proven not to be an idle loop.
    pub(crate) last_non_idle_br_pc: u32,
}

forge_state::state_struct!(Cpu {
    regs,
    pc,
    next_pc,
    in_delay_slot,
    branch_taken,
    load_delay,
    hi,
    lo,
    mult_div_ready_cycle,
    cop0,
    icache,
    cycles,
} skip { last_non_idle_br_pc });

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    /// Create a freshly reset R3000A CPU at [`RESET_PC`].
    pub fn new() -> Self {
        Self {
            regs: [0; 32],
            pc: RESET_PC,
            next_pc: RESET_PC.wrapping_add(4),
            in_delay_slot: false,
            branch_taken: false,
            load_delay: (0, 0),
            hi: 0,
            lo: 0,
            mult_div_ready_cycle: 0,
            cop0: Cop0::new(),
            icache: ICache::new(),
            cycles: 0,
            last_non_idle_br_pc: 0,
        }
    }

    /// Reset CPU registers, COP0, I-cache, and program counter to power-on state.
    pub fn reset(&mut self) {
        self.regs.fill(0);
        self.pc = RESET_PC;
        self.next_pc = RESET_PC.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;
        self.load_delay = (0, 0);
        self.hi = 0;
        self.lo = 0;
        self.mult_div_ready_cycle = 0;
        self.cop0 = Cop0::new();
        self.icache.reset();
        self.cycles = 0;
        self.last_non_idle_br_pc = 0;
    }

    /// Jump directly to `pc` (clearing branch and load delay pipeline state).
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = pc;
        self.next_pc = pc.wrapping_add(4);
        self.in_delay_slot = false;
        self.branch_taken = false;
        self.load_delay = (0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlatBus {
        mem: Vec<u8>,
        irq: bool,
    }

    impl FlatBus {
        fn new(size: usize) -> Self {
            Self { mem: vec![0; size], irq: false }
        }

        fn write_word(&mut self, addr: u32, val: u32) {
            let a = (addr as usize) & (self.mem.len() - 1);
            self.mem[a..a + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl Bus for FlatBus {
        fn read8(&mut self, phys_addr: u32) -> u8 {
            self.mem[(phys_addr as usize) & (self.mem.len() - 1)]
        }

        fn read16(&mut self, phys_addr: u32) -> u16 {
            let a = (phys_addr as usize) & (self.mem.len() - 1);
            u16::from_le_bytes([self.mem[a], self.mem[a + 1]])
        }

        fn read32(&mut self, phys_addr: u32) -> u32 {
            let a = (phys_addr as usize) & (self.mem.len() - 1);
            u32::from_le_bytes([self.mem[a], self.mem[a + 1], self.mem[a + 2], self.mem[a + 3]])
        }

        fn write8(&mut self, phys_addr: u32, value: u8) {
            let a = (phys_addr as usize) & (self.mem.len() - 1);
            self.mem[a] = value;
        }

        fn write16(&mut self, phys_addr: u32, value: u16) {
            let a = (phys_addr as usize) & (self.mem.len() - 1);
            self.mem[a..a + 2].copy_from_slice(&value.to_le_bytes());
        }

        fn write32(&mut self, phys_addr: u32, value: u32) {
            let a = (phys_addr as usize) & (self.mem.len() - 1);
            self.mem[a..a + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn irq_pending(&self) -> bool {
            self.irq
        }
    }

    #[test]
    fn cpu_resets_to_bios_vector() {
        let cpu = Cpu::new();
        assert_eq!(cpu.pc, RESET_PC);
        assert_eq!(cpu.regs[0], 0);
        assert_eq!(cpu.cycles, 0);
        assert_eq!(cpu.cop0.prid, cop0::PRID_PS1);
    }

    #[test]
    fn load_delay_slot_exposes_old_value_to_next_instruction() {
        let mut bus = FlatBus::new(4096);
        // [0x100] = 0x1234_5678
        bus.write_word(0x100, 0x1234_5678);
        // 0x000: lw $2, 0x100($0)
        bus.write_word(0x000, 0x8C02_0100);
        // 0x004: addu $3, $2, $0   (must see OLD $2 = 0xAAAA_BBBB)
        bus.write_word(0x004, 0x0040_1821);
        // 0x008: addu $4, $2, $0   (must see NEW $2 = 0x1234_5678)
        bus.write_word(0x008, 0x0040_2021);

        let mut cpu = Cpu::new();
        cpu.set_pc(0x8000_0000);
        cpu.regs[2] = 0xAAAA_BBBB;
        cpu.step(&mut bus);
        cpu.step(&mut bus);
        cpu.step(&mut bus);

        assert_eq!(cpu.regs[2], 0x1234_5678);
        assert_eq!(cpu.regs[3], 0xAAAA_BBBB);
        assert_eq!(cpu.regs[4], 0x1234_5678);
    }

    #[test]
    fn lwl_lwr_pair_merges_without_intervening_nop() {
        let mut bus = FlatBus::new(4096);
        // Unaligned 32-bit little-endian value 0x1122_3344 at address 0x101..0x104:
        // [0x100] = 0x44, [0x101] = 0x44?, let's write exact bytes:
        // addr 0x101 = 0x44, 0x102 = 0x33, 0x103 = 0x22, 0x104 = 0x11
        bus.write8(0x101, 0x44);
        bus.write8(0x102, 0x33);
        bus.write8(0x103, 0x22);
        bus.write8(0x104, 0x11);

        // 0x000: lwl $2, 0x104($0)
        bus.write_word(0x000, 0x8802_0104);
        // 0x004: lwr $2, 0x101($0)
        bus.write_word(0x004, 0x9802_0101);
        // 0x008: nop
        bus.write_word(0x008, 0x0000_0000);

        let mut cpu = Cpu::new();
        cpu.set_pc(0x8000_0000);
        cpu.regs[2] = 0xDEAD_BEEF;
        cpu.step(&mut bus);
        cpu.step(&mut bus);
        cpu.step(&mut bus);

        assert_eq!(cpu.regs[2], 0x1122_3344);
    }

    #[test]
    fn isolate_cache_flushes_stale_instruction_cache_line() {
        let mut bus = FlatBus::new(4096);
        // 0x000: ori $2, $0, 1
        bus.write_word(0x000, 0x3402_0001);
        // Enable I-cache
        let mut cpu = Cpu::new();
        cpu.icache.control = 1 << 11;
        cpu.set_pc(0x8000_0000);
        cpu.step(&mut bus);
        assert_eq!(cpu.regs[2], 1);

        // Overwrite RAM at 0x000 with `ori $2, $0, 2` WITHOUT flushing I-cache.
        bus.write_word(0x000, 0x3402_0002);
        cpu.set_pc(0x8000_0000);
        cpu.step(&mut bus);
        // Stale I-cache line must still execute `ori $2, $0, 1`!
        assert_eq!(cpu.regs[2], 1);

        // Flush via SR.IsC + TAG bit, followed by data-only zeroing (which must keep valid=0).
        cpu.cop0.sr |= cop0::SR_ISC;
        cpu.icache.control = (1 << 11) | (1 << 2);
        cpu.icache.isolated_write(0x000, 0);
        cpu.icache.control = 1 << 11;
        cpu.icache.isolated_write(0x000, 0);
        cpu.cop0.sr &= !cop0::SR_ISC;

        cpu.set_pc(0x8000_0000);
        cpu.step(&mut bus);
        assert_eq!(cpu.regs[2], 2);
    }

    #[test]
    fn external_interrupt_sets_epc_cause_and_rfe_restores_mode() {
        let mut bus = FlatBus::new(4096);
        // Exception handler at 0x80: rfe
        bus.write_word(0x080, 0x4200_0010);

        let mut cpu = Cpu::new();
        cpu.cop0.sr = (1 << 10) | cop0::SR_IEC; // IM2 + IEc, BEV = 0
        cpu.set_pc(0x8000_0200);
        bus.irq = true;

        cpu.step(&mut bus);
        assert_eq!(cpu.pc, EXCEPTION_VECTOR_RAM);
        assert_eq!(cpu.cop0.epc, 0x8000_0200);
        assert_eq!((cpu.cop0.cause >> 2) & 0x1F, Exception::Interrupt as u32);
        assert_eq!(cpu.cop0.sr & cop0::SR_IEC, 0);

        bus.irq = false;
        cpu.step(&mut bus); // executes RFE at 0x8000_0080
        assert_eq!(cpu.cop0.sr & cop0::SR_IEC, cop0::SR_IEC);
    }

    #[derive(Clone)]
    struct RichTestBus {
        mem: Vec<u8>,
        scratchpad: [u8; 1024],
        bios: Vec<u8>,
        cop2_data: [u32; 32],
        cop2_ctrl: [u32; 32],
        cop2_cmds: Vec<u32>,
        i_stat: u32,
        i_mask: u32,
        next_evt: u64,
        last_cycle: u64,
        trap_count: u32,
    }

    impl RichTestBus {
        fn new() -> Self {
            Self {
                mem: vec![0; 64 * 1024],
                scratchpad: [0; 1024],
                bios: vec![0; 4096],
                cop2_data: [0; 32],
                cop2_ctrl: [0; 32],
                cop2_cmds: Vec::new(),
                i_stat: 0,
                i_mask: 0,
                next_evt: u64::MAX,
                last_cycle: 0,
                trap_count: 0,
            }
        }

        fn write_ram_word(&mut self, addr: u32, val: u32) {
            let a = (addr as usize) & (self.mem.len() - 1);
            self.mem[a..a + 4].copy_from_slice(&val.to_le_bytes());
        }

        fn write_bios_word(&mut self, off: u32, val: u32) {
            let a = (off as usize) & (self.bios.len() - 1);
            self.bios[a..a + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    impl Bus for RichTestBus {
        fn fetch32(&mut self, phys_addr: u32) -> u32 {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                return u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap());
            }
            if (0x1FC0_0000..0x1FC8_0000).contains(&phys_addr) {
                let a = (phys_addr as usize) & (self.bios.len() - 1);
                return u32::from_le_bytes(self.bios[a..a + 4].try_into().unwrap());
            }
            0
        }

        fn read8(&mut self, phys_addr: u32) -> u8 {
            if phys_addr < 0x0080_0000 {
                return self.mem[(phys_addr as usize) & (self.mem.len() - 1)];
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                return self.scratchpad[(phys_addr & 0x3FF) as usize];
            }
            (self.read32(phys_addr & !3) >> ((phys_addr & 3) * 8)) as u8
        }

        fn read16(&mut self, phys_addr: u32) -> u16 {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                return u16::from_le_bytes([self.mem[a], self.mem[a + 1]]);
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                let a = (phys_addr & 0x3FE) as usize;
                return u16::from_le_bytes([self.scratchpad[a], self.scratchpad[a + 1]]);
            }
            (self.read32(phys_addr & !3) >> ((phys_addr & 2) * 8)) as u16
        }

        fn read32(&mut self, phys_addr: u32) -> u32 {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                return u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap());
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                let a = (phys_addr & 0x3FC) as usize;
                return u32::from_le_bytes(self.scratchpad[a..a + 4].try_into().unwrap());
            }
            match phys_addr {
                0x1F80_1070 => self.i_stat,
                0x1F80_1074 => self.i_mask,
                _ => 0,
            }
        }

        fn write8(&mut self, phys_addr: u32, value: u8) {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                self.mem[a] = value;
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                self.scratchpad[(phys_addr & 0x3FF) as usize] = value;
            }
        }

        fn write16(&mut self, phys_addr: u32, value: u16) {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                self.mem[a..a + 2].copy_from_slice(&value.to_le_bytes());
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                let a = (phys_addr & 0x3FE) as usize;
                self.scratchpad[a..a + 2].copy_from_slice(&value.to_le_bytes());
            }
        }

        fn write32(&mut self, phys_addr: u32, value: u32) {
            if phys_addr < 0x0080_0000 {
                let a = (phys_addr as usize) & (self.mem.len() - 1);
                self.mem[a..a + 4].copy_from_slice(&value.to_le_bytes());
                return;
            }
            if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
                let a = (phys_addr & 0x3FC) as usize;
                self.scratchpad[a..a + 4].copy_from_slice(&value.to_le_bytes());
                return;
            }
            match phys_addr {
                0x1F80_1070 => self.i_stat = value,
                0x1F80_1074 => self.i_mask = value,
                0x1F80_1100 => {
                    // Schedule an artificial event horizon 25 cycles from current cycle.
                    self.next_evt = self.last_cycle.saturating_add(25);
                }
                _ => {}
            }
        }

        fn irq_pending(&self) -> bool {
            (self.i_stat & self.i_mask) != 0
        }

        fn next_event(&self) -> u64 {
            self.next_evt
        }

        fn set_cycle(&mut self, cycle: u64) {
            self.last_cycle = cycle;
        }

        fn cop2_read_data(&mut self, reg: u8) -> u32 {
            self.cop2_data[(reg & 31) as usize]
        }

        fn cop2_write_data(&mut self, reg: u8, value: u32) {
            self.cop2_data[(reg & 31) as usize] = value;
        }

        fn cop2_read_ctrl(&mut self, reg: u8) -> u32 {
            self.cop2_ctrl[(reg & 31) as usize]
        }

        fn cop2_write_ctrl(&mut self, reg: u8, value: u32) {
            self.cop2_ctrl[(reg & 31) as usize] = value;
        }

        fn cop2_command(&mut self, opcode: u32) -> u32 {
            self.cop2_cmds.push(opcode);
            self.cop2_data[0] = self.cop2_data[0].wrapping_add(opcode & 0x3F);
            7
        }

        fn on_bios_trap(&mut self, cpu: &mut Cpu, code: u32) -> bool {
            if code == 0x123 {
                self.trap_count += 1;
                cpu.regs[2] = cpu.regs[2].wrapping_add(0x100);
                let ret = cpu.regs[31];
                cpu.set_pc(ret);
                return true;
            }
            false
        }
    }

    fn save_cpu_bytes(cpu: &mut Cpu) -> Vec<u8> {
        let mut io = forge_state::StateIo::save();
        forge_state::Stateful::state(cpu, &mut io);
        io.into_bytes()
    }

    fn assert_cpus_bit_exact(a: &mut Cpu, b: &mut Cpu) {
        assert_eq!(a.regs, b.regs, "GPR mismatch");
        assert_eq!(a.pc, b.pc, "PC mismatch");
        assert_eq!(a.next_pc, b.next_pc, "next_pc mismatch");
        assert_eq!(a.in_delay_slot, b.in_delay_slot, "in_delay_slot mismatch");
        assert_eq!(a.branch_taken, b.branch_taken, "branch_taken mismatch");
        assert_eq!(a.load_delay, b.load_delay, "load_delay mismatch");
        assert_eq!(a.hi, b.hi, "hi mismatch");
        assert_eq!(a.lo, b.lo, "lo mismatch");
        assert_eq!(a.mult_div_ready_cycle, b.mult_div_ready_cycle, "mult_div_ready_cycle mismatch");
        assert_eq!(a.cycles, b.cycles, "cycles mismatch");
        assert_eq!(a.cop0.sr, b.cop0.sr, "SR mismatch");
        assert_eq!(a.cop0.cause, b.cop0.cause, "Cause mismatch");
        assert_eq!(a.cop0.epc, b.cop0.epc, "EPC mismatch");
        assert_eq!(a.cop0.tar, b.cop0.tar, "TAR mismatch");
        assert_eq!(a.cop0.bad_vaddr, b.cop0.bad_vaddr, "BadVAddr mismatch");
        assert_eq!(save_cpu_bytes(a), save_cpu_bytes(b), "serialized CPU savestate mismatch");
    }

    #[test]
    fn run_until_matches_step_across_all_opcode_families() {
        let mut bus_a = RichTestBus::new();

        // Install a minimal exception handler at 0x8000_0080 that advances EPC past the
        // faulting instruction (or skips GTE cmd on IRQ), clears I_STAT, and returns via RFE.
        let handler: &[u32] = &[
            0x401A_6800, // mfc0 $k0, Cause
            0x401B_7000, // mfc0 $k1, EPC
            0x335A_007C, // andi $k0, $k0, 0x7C
            0x1340_0003, // beq  $k0, $0, irq_path (+3)
            0x277B_0004, // addiu $k1, $k1, 4 (delay slot: skip faulting insn)
            0x0360_0008, // jr   $k1
            0x4200_0010, // rfe
            // irq_path:
            0x3C1A_1F80, // lui  $k0, 0x1F80
            0xAF40_1070, // sw   $0, 0x1070($k0) (clear I_STAT)
            0x0360_0008, // jr   $k1
            0x4200_0010, // rfe
        ];
        for (i, &w) in handler.iter().enumerate() {
            bus_a.write_ram_word(0x0080 + (i as u32) * 4, w);
        }

        // BIOS trap stub at 0xBFC0_0100: break 0x123
        bus_a.write_bios_word(0x0100, (0x123 << 6) | 0x0D);

        // Main test program at 0x8000_0200 covering ALU, shifts, branches, loads/stores,
        // LWL/LWR/SWL/SWR, scratchpad, MULT/DIV stalls, COP0, COP2, exceptions, MMIO, and traps.
        let prog: &[u32] = &[
            // ALU immediates + $0 destination folding
            0x3C01_1234, // lui   $1, 0x1234
            0x3421_5678, // ori   $1, $1, 0x5678
            0x2402_FFFC, // addiu $2, $0, -4
            0x2400_1234, // addiu $0, $0, 0x1234 (folded to NOP)
            0x3C00_FFFF, // lui   $0, 0xFFFF (folded to NOP)
            0x3023_0FF0, // andi  $3, $1, 0x0FF0
            0x3824_AAAA, // xori  $4, $1, 0xAAAA
            0x2845_0000, // slti  $5, $2, 0
            0x2C46_0001, // sltiu $6, $2, 1
            // R-type ALU + shifts
            0x0022_3821, // addu  $7, $1, $2
            0x0022_0021, // addu  $0, $1, $2 (folded to NOP)
            0x00E1_4023, // subu  $8, $7, $1
            0x0023_4824, // and   $9, $1, $3
            0x0024_5025, // or    $10, $1, $4
            0x0024_5826, // xor   $11, $1, $4
            0x0024_6027, // nor   $12, $1, $4
            0x0041_682A, // slt   $13, $2, $1
            0x0041_702B, // sltu  $14, $2, $1
            0x0001_7900, // sll   $15, $1, 4
            0x0001_8102, // srl   $16, $1, 4
            0x0002_8903, // sra   $17, $2, 4
            0x00A1_9004, // sllv  $18, $1, $5
            0x00A1_9806, // srlv  $19, $1, $5
            0x00A2_A007, // srav  $20, $2, $5
            // MULT / DIV + stall checks (including mfhi $0 stall)
            0x0022_0018, // mult  $1, $2
            0x0000_0010, // mfhi  $0 (must still stall!)
            0x0000_A810, // mfhi  $21
            0x0000_B012, // mflo  $22
            0x0023_0019, // multu $1, $3
            0x0000_B812, // mflo  $23
            0x0023_001A, // div   $1, $3
            0x0000_C010, // mfhi  $24
            0x0000_C812, // mflo  $25
            0x0020_001B, // divu  $1, $0 (divide by zero edge case)
            0x0000_C010, // mfhi  $24
            0x0000_C812, // mflo  $25
            // Main RAM + Scratchpad stores & loads (including LWL/LWR/SWL/SWR + load delay)
            0x3C1C_8000, // lui   $gp, 0x8000
            0xAF81_1000, // sw    $1, 0x1000($gp)
            0xA781_1004, // sh    $1, 0x1004($gp)
            0xA381_1006, // sb    $1, 0x1006($gp)
            0xAB81_1009, // swl   $1, 0x1009($gp)
            0xBB81_1006, // swr   $1, 0x1006($gp)
            0x8F87_1000, // lw    $7, 0x1000($gp)
            0x00E0_4021, // addu  $8, $7, $0 (sees OLD $7!)
            0x8789_1004, // lh    $9, 0x1004($gp)
            0x978A_1004, // lhu   $10, 0x1004($gp)
            0x838B_1006, // lb    $11, 0x1006($gp)
            0x938C_1006, // lbu   $12, 0x1006($gp)
            0x8B8D_1009, // lwl   $13, 0x1009($gp)
            0x9B8D_1006, // lwr   $13, 0x1006($gp) (merges into pending $13!)
            0x0000_0000, // nop
            // Scratchpad accesses
            0x3C1D_1F80, // lui   $sp, 0x1F80
            0xAFA1_0010, // sw    $1, 0x10($sp)
            0x8FA3_0010, // lw    $3, 0x10($sp)
            0x0000_0000, // nop
            // COP2 (GTE) transfers, LWC2/SWC2, and command
            0x4881_0000, // mtc2  $1, $0
            0x48C2_0800, // ctc2  $2, $1
            0x4A18_0012, // cop2 cmd (MVMVA)
            0x4804_0000, // mfc2  $4, $0
            0x4845_0800, // cfc2  $5, $1
            0xCB81_1000, // lwc2  $1, 0x1000($gp)
            0xEB81_1020, // swc2  $1, 0x1020($gp)
            // Branches + links
            0x0440_0002,                // bltz  $2, +2 (taken)
            0x24E7_0001,                // addiu $7, $7, 1 (delay slot)
            0x24E7_00FF,                // skipped
            0x0421_0002,                // bgez  $1, +2 (taken)
            0x0000_0000,                // nop
            0x24E7_00FF,                // skipped
            0x0440_0001 | (0x10 << 16), // bltzal $2, +1 (links $31)
            0x0000_0000,                // nop
            0x0420_0001 | (0x11 << 16), // bgezal $1, +1 (links $31)
            0x0000_0000,                // nop
            // Signed overflow exception (ADD $0, 0x7FFF_FFFF, 1) -> handler skips it
            0x3C0E_7FFF, // lui   $14, 0x7FFF
            0x35CE_FFFF, // ori   $14, $14, 0xFFFF
            0x21C0_0001, // addi  $0, $14, 1 (MUST still trap Overflow even though rt == $0!)
            // SYSCALL exception -> handler skips it
            0x0000_000C, // syscall
            // BIOS trap via JALR to 0xBFC0_0100
            0x3C0F_BFC0, // lui   $15, 0xBFC0
            0x35EF_0100, // ori   $15, $15, 0x0100
            0x01E0_F809, // jalr  $31, $15
            0x0000_0000, // nop
            // MMIO write lowering next_event + raising IRQ while I_MASK enabled
            0x2410_0001, // addiu $16, $0, 1
            0xAFB0_1100, // sw    $16, 0x1100($sp) (schedules next_event)
            0xAFB0_1074, // sw    $16, 0x1074($sp) (I_MASK = 1)
            0xAFB0_1070, // sw    $16, 0x1070($sp) (I_STAT = 1 -> IRQ fires on next insn!)
            0x24E7_0005, // addiu $7, $7, 5
            // Short loop (10 iterations) exercising hot I-cache hits
            0x2411_000A, // addiu $17, $0, 10
            0x2631_FFFF, // loop: addiu $17, $17, -1
            0x1620_FFFE, // bne   $17, $0, loop
            0x00E1_3821, // addu  $7, $7, $1 (delay slot)
        ];
        for (i, &w) in prog.iter().enumerate() {
            bus_a.write_ram_word(0x0200 + (i as u32) * 4, w);
        }

        let mut bus_b = bus_a.clone();
        let mut cpu_a = Cpu::new();
        let mut cpu_b = Cpu::new();
        for cpu in [&mut cpu_a, &mut cpu_b] {
            cpu.set_pc(0x8000_0200);
            // Enable COP2 + IM2 + IEc, BEV = 0
            cpu.cop0.sr = cop0::SR_CU2 | (1 << 10) | cop0::SR_IEC;
            // Enable I-cache
            cpu.icache.control = 1 << 11;
        }

        // Run CPU A with run_until across event horizons, and CPU B instruction-by-instruction.
        for slice in 1..=20u64 {
            let target = slice * 40;
            cpu_a.run_until(&mut bus_a, target);
            while cpu_b.cycles < target.min(bus_b.next_event()) {
                cpu_b.step(&mut bus_b);
            }
            // Clear scheduled event if reached so subsequent slices continue.
            if cpu_a.cycles >= bus_a.next_event() {
                bus_a.next_evt = u64::MAX;
            }
            if cpu_b.cycles >= bus_b.next_event() {
                bus_b.next_evt = u64::MAX;
            }
            assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
            assert_eq!(bus_a.mem, bus_b.mem);
            assert_eq!(bus_a.scratchpad, bus_b.scratchpad);
            assert_eq!(bus_a.cop2_data, bus_b.cop2_data);
            assert_eq!(bus_a.cop2_ctrl, bus_b.cop2_ctrl);
            assert_eq!(bus_a.cop2_cmds, bus_b.cop2_cmds);
            assert_eq!(bus_a.trap_count, bus_b.trap_count);
        }
        assert!(bus_a.trap_count >= 1, "BIOS trap should have executed");
        assert!(!bus_a.cop2_cmds.is_empty(), "COP2 command should have executed");
    }

    #[test]
    fn gte_at_irq_quirk_matches_between_run_until_and_step() {
        let mut bus_a = RichTestBus::new();
        // 0x8000_0200: write I_MASK = 1, write I_STAT = 1, then COP2 command
        let prog: &[u32] = &[
            0x3C01_1F80, // lui   $1, 0x1F80
            0x2402_0001, // addiu $2, $0, 1
            0xAC22_1074, // sw    $2, 0x1074($1) (I_MASK = 1)
            0xAC22_1070, // sw    $2, 0x1070($1) (I_STAT = 1)
            0x4A18_0012, // cop2 cmd -> IRQ fires HERE; GTE quirk executes cmd while EPC points here
        ];
        for (i, &w) in prog.iter().enumerate() {
            bus_a.write_ram_word(0x0200 + (i as u32) * 4, w);
        }
        let mut bus_b = bus_a.clone();

        let mut cpu_a = Cpu::new();
        let mut cpu_b = Cpu::new();
        for cpu in [&mut cpu_a, &mut cpu_b] {
            cpu.set_pc(0x8000_0200);
            cpu.cop0.sr = cop0::SR_CU2 | (1 << 10) | cop0::SR_IEC;
            cpu.icache.control = 1 << 11;
        }

        // 4 setup instructions take 7 + 1 + 1 + 1 = 10 cycles; the IRQ + GTE quirk adds 8 cycles
        // (landing at 18 >= 15), stopping right at EXCEPTION_VECTOR_RAM.
        cpu_a.run_until(&mut bus_a, 15);
        while cpu_b.cycles < 15 {
            cpu_b.step(&mut bus_b);
        }

        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
        assert_eq!(cpu_a.pc, EXCEPTION_VECTOR_RAM);
        assert_eq!(cpu_a.cop0.epc, 0x8000_0210);
        assert_eq!(bus_a.cop2_cmds, vec![0x4A18_0012]);
        assert_eq!(bus_b.cop2_cmds, vec![0x4A18_0012]);
    }

    #[test]
    fn icache_savestate_roundtrip_rebuilds_decoded_cache() {
        let mut bus = FlatBus::new(4096);
        // 0x000: ori $2, $0, 0x1111; addiu $3, $2, 0x2222; nop
        bus.write_word(0x000, 0x3402_1111);
        bus.write_word(0x004, 0x2443_2222);
        bus.write_word(0x008, 0x0000_0000);

        let mut cpu_orig = Cpu::new();
        cpu_orig.icache.control = 1 << 11;
        cpu_orig.set_pc(0x8000_0000);
        // Populate I-cache line 0 via run_until.
        cpu_orig.run_until(&mut bus, 10);
        assert_eq!(cpu_orig.regs[2], 0x1111);
        assert_eq!(cpu_orig.regs[3], 0x3333);

        // Save CPU state while I-cache holds the original words, then overwrite RAM
        // with completely different instructions without flushing the I-cache.
        cpu_orig.set_pc(0x8000_0000);
        cpu_orig.regs[2] = 0;
        cpu_orig.regs[3] = 0;
        let saved = save_cpu_bytes(&mut cpu_orig);

        bus.write_word(0x000, 0x3402_9999);
        bus.write_word(0x004, 0x2443_8888);

        let mut cpu_loaded = Cpu::new();
        let mut io = forge_state::StateIo::load(saved);
        forge_state::Stateful::state(&mut cpu_loaded, &mut io);
        assert!(io.failed().is_none(), "CPU savestate load must succeed");

        let mut bus_loaded = FlatBus::new(4096);
        bus_loaded.mem = bus.mem.clone();

        // Both original and loaded CPUs must execute the cached (decoded) instructions,
        // NOT the overwritten RAM instructions and NOT default NOPs.
        let target = cpu_orig.cycles + 3;
        cpu_orig.run_until(&mut bus, target);
        cpu_loaded.run_until(&mut bus_loaded, target);

        assert_eq!(cpu_loaded.regs[2], 0x1111);
        assert_eq!(cpu_loaded.regs[3], 0x3333);
        assert_cpus_bit_exact(&mut cpu_orig, &mut cpu_loaded);
    }

    #[test]
    fn isolated_data_write_updates_predecoded_icache_entry() {
        let mut bus = FlatBus::new(4096);
        // Initial RAM instruction: ori $2, $0, 1
        bus.write_word(0x000, 0x3402_0001);

        let mut cpu = Cpu::new();
        cpu.icache.control = 1 << 11;
        cpu.set_pc(0x8000_0000);
        cpu.run_until(&mut bus, 7);
        assert_eq!(cpu.regs[2], 1);

        // Overwrite cached word directly via SR.IsC (data-only isolated write, TAG=0)
        // with `ori $2, $0, 0x42`, leaving valid bits intact.
        cpu.cop0.sr |= cop0::SR_ISC;
        cpu.icache.isolated_write(0x000, 0x3402_0042);
        cpu.cop0.sr &= !cop0::SR_ISC;

        cpu.set_pc(0x8000_0000);
        let target = cpu.cycles + 1;
        cpu.run_until(&mut bus, target);
        assert_eq!(cpu.regs[2], 0x42);
    }

    #[test]
    fn l2_decode_cache_handles_thrash_partial_refill_smc_and_savestate() {
        let mut bus_a = FlatBus::new(16 * 1024);
        // Place two lines that collide in the 4 KiB L1 I-cache (line 0: 0x0000 and 0x1000)
        // but occupy distinct slots in the 64 KiB L2 decode cache.
        // Line at 0x0000:
        //   0x0000: ori   $2, $0, 0x0010
        //   0x0004: addiu $2, $2, 1
        //   0x0008: addiu $2, $2, 2
        //   0x000C: addiu $2, $2, 3
        bus_a.write_word(0x0000, 0x3402_0010);
        bus_a.write_word(0x0004, 0x2442_0001);
        bus_a.write_word(0x0008, 0x2442_0002);
        bus_a.write_word(0x000C, 0x2442_0003);
        bus_a.write_word(0x0010, 0x0000_0000);

        // Colliding L1 line at 0x1000 (entered at word 2 for partial-line refill!):
        //   0x1000: ori   $3, $0, 0x00AA
        //   0x1004: addiu $3, $3, 1
        //   0x1008: ori   $3, $0, 0x0020
        //   0x100C: addiu $3, $3, 5
        bus_a.write_word(0x1000, 0x3403_00AA);
        bus_a.write_word(0x1004, 0x2463_0001);
        bus_a.write_word(0x1008, 0x3403_0020);
        bus_a.write_word(0x100C, 0x2463_0005);
        bus_a.write_word(0x1010, 0x0000_0000);

        let mut bus_b = FlatBus::new(16 * 1024);
        bus_b.mem = bus_a.mem.clone();

        let mut cpu_a = Cpu::new();
        let mut cpu_b = Cpu::new();
        for cpu in [&mut cpu_a, &mut cpu_b] {
            cpu.icache.control = 1 << 11;
            cpu.set_pc(0x8000_0000);
        }

        // 1. Execute full line at 0x0000 (populates L1 line 0 and L2 slot 0).
        // Cost: 7 + 1 + 1 + 1 = 10 cycles.
        cpu_a.run_until(&mut bus_a, 10);
        while cpu_b.cycles < 10 {
            cpu_b.step(&mut bus_b);
        }
        assert_eq!(cpu_a.regs[2], 0x16);
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

        // 2. Jump into word 2 of colliding L1 line 0x1008 (partial-line refill of words 2..4,
        //    evicting 0x0000 from L1 while 0x0000 remains in L2!).
        // Cost: (3 + 2) + 1 = 6 cycles.
        cpu_a.set_pc(0x8000_1008);
        cpu_b.set_pc(0x8000_1008);
        let target = cpu_a.cycles + 6;
        cpu_a.run_until(&mut bus_a, target);
        while cpu_b.cycles < target {
            cpu_b.step(&mut bus_b);
        }
        assert_eq!(cpu_a.regs[3], 0x25);
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

        // 3. Re-enter 0x1000 (same L1 tag, word 0 invalid -> full refill 0..4, reusing L2 words 2..4
        //    and decoding words 0..2). Cost: 7 + 1 + 1 + 1 = 10 cycles.
        cpu_a.set_pc(0x8000_1000);
        cpu_b.set_pc(0x8000_1000);
        let target = cpu_a.cycles + 10;
        cpu_a.run_until(&mut bus_a, target);
        while cpu_b.cycles < target {
            cpu_b.step(&mut bus_b);
        }
        assert_eq!(cpu_a.regs[3], 0x25);
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

        // 4. Return to 0x8000_0000 (L1 miss -> full L2 decode cache hit!).
        cpu_a.regs[2] = 0;
        cpu_b.regs[2] = 0;
        cpu_a.set_pc(0x8000_0000);
        cpu_b.set_pc(0x8000_0000);
        let target = cpu_a.cycles + 10;
        cpu_a.run_until(&mut bus_a, target);
        while cpu_b.cycles < target {
            cpu_b.step(&mut bus_b);
        }
        assert_eq!(cpu_a.regs[2], 0x16);
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

        // 5. Self-modifying code: overwrite word 1 at 0x0004 in RAM with `addiu $2, $2, 0x40`,
        //    flush L1 line 0 via SR.IsC + TAG_TEST, and verify L2 detects the raw-word mismatch
        //    and executes the new instruction (NOT the stale L2 decode!).
        bus_a.write_word(0x0004, 0x2442_0040);
        bus_b.write_word(0x0004, 0x2442_0040);
        for cpu in [&mut cpu_a, &mut cpu_b] {
            cpu.cop0.sr |= cop0::SR_ISC;
            cpu.icache.control = (1 << 11) | (1 << 2);
            cpu.icache.isolated_write(0x0000, 0);
            cpu.icache.control = 1 << 11;
            cpu.cop0.sr &= !cop0::SR_ISC;
            cpu.regs[2] = 0;
            cpu.set_pc(0x8000_0000);
        }
        let target = cpu_a.cycles + 10;
        cpu_a.run_until(&mut bus_a, target);
        while cpu_b.cycles < target {
            cpu_b.step(&mut bus_b);
        }
        assert_eq!(cpu_a.regs[2], 0x55); // 0x10 + 0x40 + 2 + 3 = 0x55
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

        // 6. Savestate round-trip: save CPU, load into fresh CPU, overwrite RAM word 2,
        //    evict L1 line 0 and verify loaded CPU (whose L2 was cleared on load) decodes
        //    the current RAM contents accurately and matches original bytes.
        let saved = save_cpu_bytes(&mut cpu_a);
        let mut cpu_loaded = Cpu::new();
        let mut io = forge_state::StateIo::load(saved);
        forge_state::Stateful::state(&mut cpu_loaded, &mut io);
        assert!(io.failed().is_none(), "CPU savestate load must succeed");
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_loaded);

        bus_a.write_word(0x0008, 0x2442_0010);
        for cpu in [&mut cpu_a, &mut cpu_loaded] {
            cpu.set_pc(0x8000_1000); // evict L1 line 0
        }
        let mut bus_loaded = FlatBus::new(16 * 1024);
        bus_loaded.mem = bus_a.mem.clone();
        let target = cpu_a.cycles + 10;
        cpu_a.run_until(&mut bus_a, target);
        cpu_loaded.run_until(&mut bus_loaded, target);

        for cpu in [&mut cpu_a, &mut cpu_loaded] {
            cpu.regs[2] = 0;
            cpu.set_pc(0x8000_0000);
        }
        let target = cpu_a.cycles + 10;
        cpu_a.run_until(&mut bus_a, target);
        cpu_loaded.run_until(&mut bus_loaded, target);
        assert_eq!(cpu_loaded.regs[2], 0x63); // 0x10 + 0x40 + 0x10 + 3 = 0x63
        assert_cpus_bit_exact(&mut cpu_a, &mut cpu_loaded);
    }

    #[test]
    fn intra_line_burst_handles_tight_loop_misaligned_jr_and_midline_cache_control() {
        // 1. Tight 3-instruction loop entirely within one 16-byte cache line (0x8000_0100..0x10F).
        {
            let mut bus_a = FlatBus::new(4096);
            // 0x100: addiu $2, $2, -1
            // 0x104: bne   $2, $0, -2 (back to 0x100)
            // 0x108: addu  $3, $3, $2 (delay slot)
            // 0x10C: ori   $4, $0, 0x7777 (exit marker)
            bus_a.write_word(0x100, 0x2442_FFFF);
            bus_a.write_word(0x104, 0x1440_FFFE);
            bus_a.write_word(0x108, 0x0062_1821);
            bus_a.write_word(0x10C, 0x3404_7777);
            let mut bus_b = FlatBus::new(4096);
            bus_b.mem = bus_a.mem.clone();

            let mut cpu_a = Cpu::new();
            let mut cpu_b = Cpu::new();
            for cpu in [&mut cpu_a, &mut cpu_b] {
                cpu.icache.control = 1 << 11;
                cpu.regs[2] = 20;
                cpu.set_pc(0x8000_0100);
            }

            // 7 + 1 + 1 = 9 cycles for first iter, then 19 * 3 = 57 cycles, + 1 for exit marker = 67.
            cpu_a.run_until(&mut bus_a, 67);
            while cpu_b.cycles < 67 {
                cpu_b.step(&mut bus_b);
            }
            assert_eq!(cpu_a.regs[2], 0);
            assert_eq!(cpu_a.regs[3], (0..20u32).sum::<u32>());
            assert_eq!(cpu_a.regs[4], 0x7777);
            assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
        }

        // 2. Misaligned JR targeting an address inside the SAME 16-byte cache line (0x8000_0202)
        //    must break out of the burst loop and trap AddressErrorLoad!
        {
            let mut bus_a = FlatBus::new(4096);
            // Exception handler at 0x80: ori $10, $0, 0xBEEF
            bus_a.write_word(0x080, 0x340A_BEEF);
            // Line at 0x200:
            //   0x200: jr    $5        ($5 = 0x8000_0202, misaligned inside same 16-byte line!)
            //   0x204: ori   $6, $0, 1 (delay slot inside same line)
            //   0x208: ori   $7, $0, 9 (must NOT execute!)
            //   0x20C: nop
            bus_a.write_word(0x200, 0x00A0_0008);
            bus_a.write_word(0x204, 0x3406_0001);
            bus_a.write_word(0x208, 0x3407_0009);
            bus_a.write_word(0x20C, 0x0000_0000);
            let mut bus_b = FlatBus::new(4096);
            bus_b.mem = bus_a.mem.clone();

            let mut cpu_a = Cpu::new();
            let mut cpu_b = Cpu::new();
            for cpu in [&mut cpu_a, &mut cpu_b] {
                cpu.cop0.sr = 0; // BEV = 0 -> vector 0x8000_0080
                cpu.icache.control = 1 << 11;
                cpu.regs[5] = 0x8000_0202;
                cpu.set_pc(0x8000_0200);
            }

            // 7 (refill + jr) + 1 (delay slot) + 1 (AdEL trap) + 7 (handler refill + ori) = 16 cycles.
            cpu_a.run_until(&mut bus_a, 16);
            while cpu_b.cycles < 16 {
                cpu_b.step(&mut bus_b);
            }
            assert_eq!(cpu_a.regs[6], 1);
            assert_eq!(cpu_a.regs[7], 0);
            assert_eq!(cpu_a.regs[10], 0xBEEF);
            assert_eq!(cpu_a.cop0.bad_vaddr, 0x8000_0202);
            assert_eq!((cpu_a.cop0.cause >> 2) & 0x1F, Exception::AddressErrorLoad as u32);
            assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
        }

        // 3. Disabling I-cache via `0xFFFE_0130` mid-line AND isolating cache via `MTC0 SR.IsC`
        //    mid-line must immediately exit the intra-line burst loop and charge accurate cycles!
        {
            let mut bus_a = FlatBus::new(4096);
            // Line at 0x300:
            //   0x300: sw    $0, 0x0130($5)  ($5 = 0xFFFE_0000 -> disables I-cache!)
            //   0x304: ori   $6, $0, 0x11    (must fetch uncached: 4 cycles, NOT 1!)
            //   0x308: sw    $7, 0x0130($5)  ($7 = 1<<11 -> re-enables I-cache!)
            //   0x30C: mtc0  $8, $12         ($8 = SR_ISC -> isolates cache!)
            //   0x310: sw    $9, 0x0000($10) (isolated write to cache line 0, NOT RAM!)
            //   0x314: mtc0  $0, $12         (clear SR_ISC)
            //   0x318: nop
            bus_a.write_word(0x300, 0xACA0_0130);
            bus_a.write_word(0x304, 0x3406_0011);
            bus_a.write_word(0x308, 0xACA7_0130);
            bus_a.write_word(0x30C, 0x4088_6000);
            bus_a.write_word(0x310, 0xAD49_0000);
            bus_a.write_word(0x314, 0x4080_6000);
            bus_a.write_word(0x318, 0x0000_0000);
            let mut bus_b = FlatBus::new(4096);
            bus_b.mem = bus_a.mem.clone();

            let mut cpu_a = Cpu::new();
            let mut cpu_b = Cpu::new();
            for cpu in [&mut cpu_a, &mut cpu_b] {
                cpu.cop0.sr = 0;
                cpu.icache.control = 1 << 11;
                cpu.regs[5] = 0xFFFE_0000;
                cpu.regs[7] = 1 << 11;
                cpu.regs[8] = cop0::SR_ISC;
                cpu.regs[9] = 0x340B_0042; // `ori $11, $0, 0x42`
                cpu.regs[10] = 0x8000_0000;
                cpu.set_pc(0x8000_0300);
            }

            cpu_a.run_until(&mut bus_a, 40);
            while cpu_b.cycles < 40 {
                cpu_b.step(&mut bus_b);
            }
            assert_eq!(cpu_a.regs[6], 0x11);
            // RAM at 0x0000 must still be 0 because `sw $9, 0($10)` ran with SR.IsC=1!
            assert_eq!(bus_a.read32(0x0000), 0);
            assert_eq!(bus_a.mem, bus_b.mem);
            assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
        }
    }

    #[test]
    fn idle_loop_fast_forward_matches_step_bit_for_bit() {
        // 1. Pure RAM-polling loop (`lw $2, 4($4); nop; slt $2, $2, $5; bne $2, $0, -4; nop`),
        //    tested across every remainder mod iteration cycles (9) plus a mid-wait RAM update.
        {
            let mut template = FlatBus::new(4096);
            template.write_word(0x404, 10); // polled counter
            template.write_word(0x100, 0x8C82_0004); // lw   $2, 4($4)
            template.write_word(0x104, 0x0000_0000); // nop
            template.write_word(0x108, 0x0045_102A); // slt  $2, $2, $5
            template.write_word(0x10C, 0x1440_FFFC); // bne  $2, $0, -4 (-> 0x100)
            template.write_word(0x110, 0x0000_0000); // nop
            template.write_word(0x114, 0x3406_1234); // ori  $6, $0, 0x1234 (exit marker)

            for horizon in [40u64, 41, 42, 43, 44, 45, 46, 47, 48, 250, 500] {
                let mut bus_a = FlatBus::new(4096);
                bus_a.mem = template.mem.clone();
                let mut bus_b = FlatBus::new(4096);
                bus_b.mem = template.mem.clone();

                let mut cpu_a = Cpu::new();
                let mut cpu_b = Cpu::new();
                for cpu in [&mut cpu_a, &mut cpu_b] {
                    cpu.cop0.sr = 0;
                    cpu.icache.control = 1 << 11;
                    cpu.regs[4] = 0x8000_0400;
                    cpu.regs[5] = 15;
                    cpu.set_pc(0x8000_0100);
                }

                cpu_a.run_until(&mut bus_a, horizon);
                while cpu_b.cycles < horizon {
                    cpu_b.step(&mut bus_b);
                }
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

                // Simulate an IRQ incrementing the polled counter while still < target:
                // must NOT permanently disable skipping, and must remain bit-exact!
                bus_a.write_word(0x404, 12);
                bus_b.write_word(0x404, 12);
                let horizon2 = horizon + 200;
                cpu_a.run_until(&mut bus_a, horizon2);
                while cpu_b.cycles < horizon2 {
                    cpu_b.step(&mut bus_b);
                }
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);

                // Now satisfy the wait condition and verify clean exit.
                bus_a.write_word(0x404, 15);
                bus_b.write_word(0x404, 15);
                let horizon3 = horizon2 + 50;
                cpu_a.run_until(&mut bus_a, horizon3);
                while cpu_b.cycles < horizon3 {
                    cpu_b.step(&mut bus_b);
                }
                assert_eq!(cpu_a.regs[6], 0x1234);
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
            }
        }

        // 2. KSEG1 infinite spin (`beq $0, $0, -1; nop`).
        {
            let mut bus_a = FlatBus::new(4096);
            bus_a.write_word(0x100, 0x1000_FFFF); // beq $0, $0, -1
            bus_a.write_word(0x104, 0x0000_0000); // nop
            let mut bus_b = FlatBus::new(4096);
            bus_b.mem = bus_a.mem.clone();

            for horizon in [25u64, 28, 32, 33, 500] {
                let mut cpu_a = Cpu::new();
                let mut cpu_b = Cpu::new();
                for cpu in [&mut cpu_a, &mut cpu_b] {
                    cpu.set_pc(0xA000_0100);
                }
                cpu_a.run_until(&mut bus_a, horizon);
                while cpu_b.cycles < horizon {
                    cpu_b.step(&mut bus_b);
                }
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
            }
        }

        // 3. Single-word linear-counter wait loop with forward skip branch (Sony PsyQ `VSync` shape):
        //    verifies exact counter value, exact cycles, and exact timeout trigger at `counter == -1`.
        {
            let mut template = FlatBus::new(4096);
            template.write_word(0x400, 10); // vsync counter (< target 20)
            // Stack at 0x8000_0500, timeout word at 0x510.
            // 0x100: addiu $3, $0, -1       (v1 = -1)
            // 0x104: lw    $2, 0x10($29)    (load timeout)
            // 0x108: nop
            // 0x10C: addiu $2, $2, -1       (decrement timeout)
            // 0x110: sw    $2, 0x10($29)    (store timeout)
            // 0x114: lw    $2, 0x10($29)    (reload timeout)
            // 0x118: nop
            // 0x11C: bne   $2, $3, +3       (skip 2-word panic block -> 0x12C)
            // 0x120: nop
            // 0x124: ori   $7, $0, 0xDEAD   (timeout panic marker!)
            // 0x128: beq   $0, $0, +5       (exit loop -> 0x140)
            // 0x12C: lw    $2, 0($4)        (check_vsync: load vsync counter)
            // 0x130: nop
            // 0x134: slt   $2, $2, $5       (vsync < target)
            // 0x138: bne   $2, $0, -15      (-> 0x100)
            // 0x13C: nop
            // 0x140: ori   $8, $0, 0xCAFE   (done)
            template.write_word(0x100, 0x2403_FFFF);
            template.write_word(0x104, 0x8FA2_0010);
            template.write_word(0x108, 0x0000_0000);
            template.write_word(0x10C, 0x2442_FFFF);
            template.write_word(0x110, 0xAFA2_0010);
            template.write_word(0x114, 0x8FA2_0010);
            template.write_word(0x118, 0x0000_0000);
            template.write_word(0x11C, 0x1443_0003);
            template.write_word(0x120, 0x0000_0000);
            template.write_word(0x124, 0x3407_DEAD);
            template.write_word(0x128, 0x1000_0005);
            template.write_word(0x12C, 0x8C82_0000);
            template.write_word(0x130, 0x0000_0000);
            template.write_word(0x134, 0x0045_102A);
            template.write_word(0x138, 0x1440_FFF1);
            template.write_word(0x13C, 0x0000_0000);
            template.write_word(0x140, 0x3408_CAFE);

            // (a) Large timeout (1000): skips cleanly up to horizon without triggering panic.
            for horizon in [120u64, 121, 130, 145, 1000] {
                let mut bus_a = FlatBus::new(4096);
                bus_a.mem = template.mem.clone();
                bus_a.write_word(0x510, 1000);
                let mut bus_b = FlatBus::new(4096);
                bus_b.mem = bus_a.mem.clone();

                let mut cpu_a = Cpu::new();
                let mut cpu_b = Cpu::new();
                for cpu in [&mut cpu_a, &mut cpu_b] {
                    cpu.cop0.sr = 0;
                    cpu.icache.control = 1 << 11;
                    cpu.regs[4] = 0x8000_0400;
                    cpu.regs[5] = 20;
                    cpu.regs[29] = 0x8000_0500;
                    cpu.set_pc(0x8000_0100);
                }
                cpu_a.run_until(&mut bus_a, horizon);
                while cpu_b.cycles < horizon {
                    cpu_b.step(&mut bus_b);
                }
                assert_eq!(cpu_a.regs[7], 0);
                assert_eq!(bus_a.mem, bus_b.mem);
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
            }

            // (b) Small timeout (4): must stop skipping right before `-1` and trigger panic
            //     at the exact same cycle as `Cpu::step`.
            {
                let mut bus_a = FlatBus::new(4096);
                bus_a.mem = template.mem.clone();
                bus_a.write_word(0x510, 4);
                let mut bus_b = FlatBus::new(4096);
                bus_b.mem = bus_a.mem.clone();

                let mut cpu_a = Cpu::new();
                let mut cpu_b = Cpu::new();
                for cpu in [&mut cpu_a, &mut cpu_b] {
                    cpu.cop0.sr = 0;
                    cpu.icache.control = 1 << 11;
                    cpu.regs[4] = 0x8000_0400;
                    cpu.regs[5] = 20;
                    cpu.regs[29] = 0x8000_0500;
                    cpu.set_pc(0x8000_0100);
                }
                cpu_a.run_until(&mut bus_a, 400);
                while cpu_b.cycles < 400 {
                    cpu_b.step(&mut bus_b);
                }
                assert_eq!(cpu_a.regs[7], 0xDEAD);
                assert_eq!(cpu_a.regs[8], 0xCAFE);
                assert_eq!(bus_a.read32(0x510), 0xFFFF_FFFF);
                assert_eq!(bus_a.mem, bus_b.mem);
                assert_cpus_bit_exact(&mut cpu_a, &mut cpu_b);
            }
        }
    }
}
