//! MIPS R3000A CPU core, COP0 system control coprocessor, 4 KiB instruction cache,
//! and the zero-cost monomorphized [`Bus`] boundary for PlayStation emulation.
#![forbid(unsafe_code)]

pub mod cop0;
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
    /// Fetch a 32-bit instruction word from physical address `phys_addr` (4-byte aligned).
    fn fetch32(&mut self, phys_addr: u32) -> u32 {
        self.read32(phys_addr)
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
});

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
}
