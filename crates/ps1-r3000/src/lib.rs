//! MIPS R3000A CPU core, COP0 system control coprocessor, 4 KiB instruction cache,
//! and the zero-cost monomorphized [`Bus`] boundary for PlayStation emulation.
#![forbid(unsafe_code)]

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
    /// Multiply/divide high result register.
    pub hi: u32,
    /// Multiply/divide low result register.
    pub lo: u32,
    /// Total elapsed CPU cycles since reset.
    pub cycles: u64,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    /// Create a freshly reset R3000A CPU at [`RESET_PC`].
    pub fn new() -> Self {
        Self { regs: [0; 32], pc: RESET_PC, hi: 0, lo: 0, cycles: 0 }
    }

    /// Reset CPU registers and program counter to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_resets_to_bios_vector() {
        let cpu = Cpu::new();
        assert_eq!(cpu.pc, RESET_PC);
        assert_eq!(cpu.regs[0], 0);
        assert_eq!(cpu.cycles, 0);
    }
}
