//! The PlayStation as a library.
//!
//! Every mode of the one binary (standalone, `--core`, the C API and libretro)
//! uses it through emuforge's own interface, and so do the lab and the tests.
//! The core has no window, sound device, gamepad, clock or file dialog: a mode
//! gives it input and shows what it makes. The same settings, game and input
//! give the same output on every machine.
#![forbid(unsafe_code)]

use ps1_bios::Bios;
use ps1_cdrom::Cdrom;
use ps1_gpu::Gpu;
use ps1_gte::Gte;
use ps1_mdec::Mdec;
use ps1_r3000::Cpu;
use ps1_spu::Spu;

/// Main RAM size in bytes (2 MiB).
pub const MAIN_RAM_BYTES: usize = 2 * 1024 * 1024;

/// Scratchpad (data-cache SRAM) size in bytes (1 KiB at `0x1F80_0000..0x1F80_03FF`).
pub const SCRATCHPAD_BYTES: usize = 1024;

/// Video timing region of the console.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Region {
    /// 60 Hz NTSC (North America / Japan): 263 scanlines/frame, 53.693175 MHz GPU clock.
    #[default]
    Ntsc,
    /// 50 Hz PAL (Europe / Australia): 314 scanlines/frame, 53.203425 MHz GPU clock.
    Pal,
}

/// Hardware interrupt lines routed to `I_STAT` (`0x1F80_1070`) and `I_MASK` (`0x1F80_1074`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Irq {
    /// IRQ0: vertical blank.
    VBlank = 0,
    /// IRQ1: GPU command interrupt (`GP0(0x1F)`).
    Gpu = 1,
    /// IRQ2: CD-ROM controller.
    Cdrom = 2,
    /// IRQ3: DMA controller.
    Dma = 3,
    /// IRQ4: Root counter / Timer 0.
    Timer0 = 4,
    /// IRQ5: Root counter / Timer 1.
    Timer1 = 5,
    /// IRQ6: Root counter / Timer 2.
    Timer2 = 6,
    /// IRQ7: Controller and memory card (SIO0).
    ControllerAndMemCard = 7,
    /// IRQ8: Serial link port (SIO1).
    Sio = 8,
    /// IRQ9: Sound processing unit (SPU).
    Spu = 9,
    /// IRQ10: Lightpen / PIO expansion.
    Lightpen = 10,
}

impl Irq {
    /// Bitmask of this interrupt line in `I_STAT` and `I_MASK`.
    #[inline]
    pub const fn mask(self) -> u16 {
        1u16 << (self as u8)
    }
}

/// The seven PlayStation DMA channels (`0x1F80_1080..=0x1F80_10EF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DmaChannel {
    /// Channel 0: Main RAM -> MDEC input.
    MdecIn = 0,
    /// Channel 1: MDEC output -> Main RAM.
    MdecOut = 1,
    /// Channel 2: GPU command lists and VRAM blits.
    Gpu = 2,
    /// Channel 3: CD-ROM sector data -> Main RAM.
    Cdrom = 3,
    /// Channel 4: Main RAM <-> SPU RAM.
    Spu = 4,
    /// Channel 5: Expansion port (PIO).
    Pio = 5,
    /// Channel 6: Ordering table clear (OTC).
    Otc = 6,
}

/// What has to be the same for two runs to be the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PowerOn {
    /// What every byte of RAM holds when the console is turned on.
    pub ram_fill: u8,
    /// What the console's random numbers, if it has any, start from.
    pub seed: u64,
}

/// Complete PlayStation hardware instance.
#[derive(Clone)]
pub struct System {
    /// MIPS R3000A CPU.
    pub cpu: Cpu,
    /// Geometry Transformation Engine (COP2).
    pub gte: Gte,
    /// PlayStation GPU and 1 MiB VRAM.
    pub gpu: Gpu,
    /// Sound Processing Unit and 512 KiB SPU RAM.
    pub spu: Spu,
    /// CD-ROM controller.
    pub cdrom: Cdrom,
    /// Macroblock decoder.
    pub mdec: Mdec,
    /// Built-in BIOS ROM and kernel state.
    pub bios: Bios,
    /// 2 MiB Main RAM.
    pub ram: Box<[u8; MAIN_RAM_BYTES]>,
    /// 1 KiB Scratchpad SRAM.
    pub scratchpad: Box<[u8; SCRATCHPAD_BYTES]>,
    /// Video timing region.
    pub region: Region,
    /// Power-on deterministic configuration.
    pub power_on: PowerOn,
}

impl Default for System {
    fn default() -> Self {
        Self::new(Region::Ntsc, PowerOn::default())
    }
}

impl System {
    /// Allocate and reset a PlayStation console instance.
    pub fn new(region: Region, power_on: PowerOn) -> Self {
        Self {
            cpu: Cpu::new(),
            gte: Gte::new(),
            gpu: Gpu::new(),
            spu: Spu::new(),
            cdrom: Cdrom::new(),
            mdec: Mdec::new(),
            bios: Bios::new(),
            ram: vec![power_on.ram_fill; MAIN_RAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .expect("exact Main RAM size"),
            scratchpad: vec![0u8; SCRATCHPAD_BYTES]
                .into_boxed_slice()
                .try_into()
                .expect("exact scratchpad size"),
            region,
            power_on,
        }
    }

    /// Reset all subsystems back to power-on state without reallocating buffers.
    pub fn reset(&mut self) {
        self.cpu.reset();
        self.gte.reset();
        self.gpu.reset();
        self.spu.reset();
        self.cdrom.reset();
        self.mdec.reset();
        self.ram.fill(self.power_on.ram_fill);
        self.scratchpad.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_consoles_are_turned_on_alike_by_default() {
        assert_eq!(PowerOn::default(), PowerOn { ram_fill: 0, seed: 0 });
    }

    #[test]
    fn system_allocates_exact_hardware_memories() {
        let sys = System::default();
        assert_eq!(sys.ram.len(), MAIN_RAM_BYTES);
        assert_eq!(sys.scratchpad.len(), SCRATCHPAD_BYTES);
        assert_eq!(sys.gpu.vram().len(), ps1_gpu::VRAM_HALFWORD_COUNT);
        assert_eq!(sys.spu.ram().len(), ps1_spu::SPU_RAM_BYTES);
        assert_eq!(sys.bios.rom().len(), ps1_bios::BIOS_ROM_BYTES);
        assert_eq!(Irq::VBlank.mask(), 1 << 0);
        assert_eq!(Irq::Lightpen.mask(), 1 << 10);
    }
}
