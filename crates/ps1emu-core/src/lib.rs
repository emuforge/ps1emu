//! The PlayStation as a library.
//!
//! Every mode of the one binary (standalone, `--core`, the C API and libretro)
//! uses it through emuforge's own interface, and so do the lab and the tests.
//! The core has no window, sound device, gamepad, clock or file dialog: a mode
//! gives it input and shows what it makes. The same settings, game and input
//! give the same output on every machine.
#![forbid(unsafe_code)]

pub mod bus;
pub mod dma;
pub mod exe;
pub mod sio;
pub mod timers;

pub use bus::BusState;
pub use exe::PsxExeHeader;
pub use sio::{Controller, ControllerKind, MEMCARD_BYTES, MemoryCard, Sio0, buttons};

use ps1_r3000::{Bus, Cpu};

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
pub struct System {
    /// MIPS R3000A CPU.
    pub cpu: Cpu,
    /// System bus owning RAM, scratchpad, GTE, GPU, SPU, CD-ROM, MDEC, DMA, Timers, and BIOS.
    pub bus: BusState,
}

impl Default for System {
    fn default() -> Self {
        Self::new(Region::Ntsc, PowerOn::default())
    }
}

impl System {
    /// Allocate and reset a PlayStation console instance.
    pub fn new(region: Region, power_on: PowerOn) -> Self {
        Self { cpu: Cpu::new(), bus: BusState::new(region, power_on) }
    }

    /// Reset all subsystems back to power-on state without reallocating buffers.
    pub fn reset(&mut self) {
        self.cpu.reset();
        self.bus.reset();
    }

    /// Insert a `forge-disc` CD image into the CD-ROM drive.
    pub fn insert_disc(&mut self, disc: ps1_cdrom::Disc) {
        self.bus.cdrom.insert_disc(disc);
    }

    /// Run the console for at least `cycles` CPU cycles, servicing peripheral events
    /// at the single `next_event` horizon.
    pub fn run_cycles(&mut self, cycles: u64) {
        let target = self.cpu.cycles.saturating_add(cycles);
        while self.cpu.cycles < target {
            self.cpu.run_until(&mut self.bus, target);
            if self.cpu.cycles >= self.bus.next_event() {
                self.bus.service_events(self.cpu.cycles);
            }
        }
        self.bus.service_events(self.cpu.cycles);
    }

    /// Run the console until one full video frame completes.
    pub fn step_frame(&mut self) {
        self.bus.audio_samples.clear();
        let start_frame = self.bus.frame_count;
        let max_cycles = u64::from(self.bus.lines_per_frame())
            * BusState::cycles_per_line_for(self.bus.region)
            + 10_000;
        let deadline = self.cpu.cycles.saturating_add(max_cycles);
        while self.bus.frame_count == start_frame && self.cpu.cycles < deadline {
            self.cpu.run_until(&mut self.bus, deadline);
            if self.cpu.cycles >= self.bus.next_event() {
                self.bus.service_events(self.cpu.cycles);
            }
        }
        self.bus.current_cycle = self.cpu.cycles;
        self.bus.catch_up_spu();
    }

    /// Drain captured TTY console bytes produced by `printf`/`putchar` or DUART TX.
    pub fn take_tty(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.bus.kernel.tty)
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
        assert_eq!(sys.bus.ram.len(), MAIN_RAM_BYTES);
        assert_eq!(sys.bus.scratchpad.len(), SCRATCHPAD_BYTES);
        assert_eq!(sys.bus.gpu.vram().len(), ps1_gpu::VRAM_HALFWORD_COUNT);
        assert_eq!(sys.bus.spu.ram().len(), ps1_spu::SPU_RAM_BYTES);
        assert_eq!(sys.bus.bios.rom().len(), ps1_bios::BIOS_ROM_BYTES);
        assert_eq!(Irq::VBlank.mask(), 1 << 0);
        assert_eq!(Irq::Lightpen.mask(), 1 << 10);
    }

    #[test]
    fn dma6_otc_builds_reverse_linked_list_ending_with_ffffff() {
        let mut sys = System::default();
        // Enable DMA6 master bit in DPCR, then write 4 entries down from 0x100C -> 0x1000.
        sys.bus.write32(0x1F80_10F0, 0x0800_0000);
        sys.bus.write32(0x1F80_10E0, 0x0000_100C); // D6_MADR
        sys.bus.write32(0x1F80_10E4, 4); // D6_BCR = 4 words
        sys.bus.write32(0x1F80_10E8, 0x1100_0002); // D6_CHCR start + trigger

        assert_eq!(sys.bus.read32(0x0000_100C), 0x0000_1008);
        assert_eq!(sys.bus.read32(0x0000_1008), 0x0000_1004);
        assert_eq!(sys.bus.read32(0x0000_1004), 0x0000_1000);
        assert_eq!(sys.bus.read32(0x0000_1000), 0x00FF_FFFF);
        assert_eq!(sys.bus.read32(0x1F80_10E8) & (1 << 24), 0);
    }

    #[test]
    fn timer2_counts_sysclk_and_raises_irq6_on_target() {
        let mut sys = System::default();
        sys.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Target = 100, ZRET=1 (bit 3), CMP IRQ=1 (bit 4), free-run sysclk.
        sys.bus.write32(0x1F80_1128, 100);
        sys.bus.write32(0x1F80_1124, (1 << 3) | (1 << 4));
        sys.bus.write32(0x1F80_1074, u32::from(Irq::Timer2.mask()));

        sys.run_cycles(150);
        assert_ne!(sys.bus.i_stat & Irq::Timer2.mask(), 0);
    }

    #[test]
    fn dma4_spu_roundtrips_main_ram_through_spu_ram() {
        let mut sys = System::default();
        // Spin CPU in idle loop so cold-boot ROM does not overwrite test RAM.
        sys.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Fill 16 bytes at Main RAM 0x2000.
        for i in 0u32..4 {
            sys.bus.write32(0x0000_2000 + i * 4, 0xCAFE_0000 | i);
        }
        // Enable DMA4 master bit in DPCR (bit 19).
        sys.bus.write32(0x1F80_10F0, 0x0008_0000);
        // Set SPU transfer address to 0x1000 (0x0200 * 8) and SPUCNT DMA write mode (bits 5:4 = 2).
        sys.bus.write16(0x1F80_1DA6, 0x0200);
        sys.bus.write16(0x1F80_1DAA, 0xC020);
        // DMA4 RAM -> SPU: 1 block of 4 words.
        sys.bus.write32(0x1F80_10C0, 0x0000_2000);
        sys.bus.write32(0x1F80_10C4, 0x0001_0004);
        sys.bus.write32(0x1F80_10C8, 0x0100_0201);
        assert_ne!(sys.bus.read32(0x1F80_10C8) & (1 << 24), 0);
        sys.run_cycles(128);
        assert_eq!(sys.bus.read32(0x1F80_10C8) & (1 << 24), 0);

        // Read back from SPU RAM 0x1000 into Main RAM 0x3000 via DMA4 SPU -> RAM.
        sys.bus.write16(0x1F80_1DA6, 0x0200);
        sys.bus.write16(0x1F80_1DAA, 0xC030);
        sys.bus.write32(0x1F80_10C0, 0x0000_3000);
        sys.bus.write32(0x1F80_10C4, 0x0001_0004);
        sys.bus.write32(0x1F80_10C8, 0x0100_0200);
        sys.run_cycles(128);

        for i in 0u32..4 {
            assert_eq!(sys.bus.read32(0x0000_3000 + i * 4), 0xCAFE_0000 | i);
        }
    }
}
