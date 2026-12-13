//! PlayStation 7-channel DMA controller (`0x1F80_1080..=0x1F80_10FF`).
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), DMA Channels.

use crate::DmaChannel;

/// Per-channel DMA registers (`MADR`, `BCR`, `CHCR`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Channel {
    /// `D#_MADR`: 24-bit base memory address.
    pub madr: u32,
    /// `D#_BCR`: Block control (`BC` in Burst mode, `BS | (BA << 16)` in Slice mode).
    pub bcr: u32,
    /// `D#_CHCR`: Channel control register.
    pub chcr: u32,
}

impl Channel {
    /// Transfer direction: `true` = RAM to device, `false` = device to RAM.
    #[inline]
    pub const fn from_ram(&self) -> bool {
        (self.chcr & 1) != 0
    }

    /// Address step per 32-bit word: `-4` when bit 1 is set, else `+4`.
    #[inline]
    pub const fn step(&self) -> i32 {
        if (self.chcr & 2) != 0 { -4 } else { 4 }
    }

    /// Transfer sync mode (`0` = Burst, `1` = Slice, `2` = Linked-List, `3` = Reserved).
    #[inline]
    pub const fn sync_mode(&self) -> u32 {
        (self.chcr >> 9) & 3
    }

    /// `true` when bit 8 (chopping enable in Burst mode) is set.
    #[inline]
    pub const fn chopping(&self) -> bool {
        (self.chcr & (1 << 8)) != 0
    }

    /// `true` when bit 24 (Start/Busy) is set.
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.chcr & (1 << 24)) != 0
    }

    /// `true` when bit 28 (Force start / trigger without waiting for DREQ) is set.
    #[inline]
    pub const fn trigger(&self) -> bool {
        (self.chcr & (1 << 28)) != 0
    }
}

/// Complete 7-channel DMA controller state.
#[derive(Clone, Debug)]
pub struct Dma {
    /// Channels 0..=6.
    pub channels: [Channel; 7],
    /// `DPCR` (`0x1F80_10F0`): DMA priority and master enable register.
    pub dpcr: u32,
    /// `DICR` (`0x1F80_10F4`): DMA interrupt control register (without computed bit 31).
    dicr: u32,
    /// Previous state of `DICR` bit 31 for 0-to-1 IRQ3 edge detection.
    master_irq_flag: bool,
    /// Pending IRQ3 edge to be latched into `I_STAT`.
    irq_requested: bool,
}

forge_state::state_struct!(Channel { madr, bcr, chcr });
forge_state::state_struct!(Dma { channels, dpcr, dicr, master_irq_flag, irq_requested });

impl Default for Dma {
    fn default() -> Self {
        Self::new()
    }
}

impl Dma {
    /// Create a freshly reset DMA controller (`DPCR = 0x0765_4321`, `D6_CHCR = 0x0000_0002`).
    pub fn new() -> Self {
        let mut channels = [Channel::default(); 7];
        // DMA6/OTC bit 1 (decrement) is hardwired to 1.
        channels[DmaChannel::Otc as usize].chcr = 0x0000_0002;
        Self { channels, dpcr: 0x0765_4321, dicr: 0, master_irq_flag: false, irq_requested: false }
    }

    /// Reset all DMA registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` if channel `ch` is master-enabled in `DPCR`.
    #[inline]
    pub fn channel_master_enabled(&self, ch: usize) -> bool {
        (self.dpcr & (1 << (ch * 4 + 3))) != 0
    }

    /// Compute `DICR` bit 31: `b15 == 1 || (b23 == 1 && (b24..=30) != 0)`.
    #[inline]
    fn compute_master_flag(dicr: u32) -> bool {
        let bus_error = (dicr & (1 << 15)) != 0;
        let master_en = (dicr & (1 << 23)) != 0;
        let flags = (dicr >> 24) & 0x7F;
        bus_error || (master_en && flags != 0)
    }

    /// Refresh `DICR` bit 31 and assert an IRQ3 edge on 0-to-1 transition.
    fn update_irq(&mut self) {
        let new_master = Self::compute_master_flag(self.dicr);
        if !self.master_irq_flag && new_master {
            self.irq_requested = true;
        }
        self.master_irq_flag = new_master;
    }

    /// Read a 32-bit DMA register at offset `offset` from `0x1F80_1080` (`0x00..=0x7F`).
    pub fn read32(&self, offset: u32) -> u32 {
        let major = (offset >> 4) & 7;
        let minor = offset & 0xF;
        if major < 7 {
            let ch = &self.channels[major as usize];
            match minor {
                0x0 => ch.madr,
                0x4 => ch.bcr,
                0x8 | 0xC => ch.chcr,
                _ => 0,
            }
        } else {
            match minor {
                0x0 => self.dpcr,
                0x4 => self.dicr | if self.master_irq_flag { 1 << 31 } else { 0 },
                0x8 => 0x7FFA_C68B,
                0xC => 0x00FF_FFF7,
                _ => 0,
            }
        }
    }

    /// Write a 32-bit DMA register at offset `offset` from `0x1F80_1080`.
    ///
    /// Returns `Some(channel_index)` when a channel becomes active and should transfer.
    pub fn write32(&mut self, offset: u32, value: u32) -> Option<usize> {
        let major = (offset >> 4) & 7;
        let minor = offset & 0xF;
        if major < 7 {
            let idx = major as usize;
            let ch = &mut self.channels[idx];
            match minor {
                0x0 => ch.madr = value & 0x00FF_FFFF,
                0x4 => ch.bcr = value,
                0x8 | 0xC => {
                    if idx == DmaChannel::Otc as usize {
                        // DMA6/OTC: only bits 24, 28, 30 are writable; bit 1 is hardwired to 1.
                        ch.chcr = (value & 0x5100_0000) | 0x0000_0002;
                    } else {
                        ch.chcr = value & 0x7177_0703;
                    }
                    if self.should_start(idx) {
                        return Some(idx);
                    }
                }
                _ => {}
            }
            None
        } else {
            match minor {
                0x0 => {
                    let prev = self.dpcr;
                    self.dpcr = value;
                    // Only a 0 -> 1 master-enable transition triggers an already-armed CHCR;
                    // writing DPCR while another channel is already in-flight must not restart it.
                    for idx in 0..7 {
                        let mask = 1u32 << (idx * 4 + 3);
                        if (prev & mask) == 0 && (value & mask) != 0 && self.should_start(idx) {
                            return Some(idx);
                        }
                    }
                    None
                }
                0x4 => {
                    // Bits 0..=6 and 15..=23 are R/W; bits 24..=30 are write-1-to-clear.
                    let ack = value & 0x7F00_0000;
                    let old_flags = self.dicr & 0x7F00_0000;
                    let new_flags = old_flags & !ack;
                    self.dicr = (value & 0x00FF_807F) | new_flags;
                    self.update_irq();
                    None
                }
                _ => None,
            }
        }
    }

    /// Returns `true` if channel `idx` is armed and ready to execute.
    fn should_start(&self, idx: usize) -> bool {
        if !self.channel_master_enabled(idx) {
            return false;
        }
        let ch = &self.channels[idx];
        if !ch.enabled() {
            return false;
        }
        match ch.sync_mode() {
            // Burst mode starts on bit 28 (trigger), or immediately when a DREQ-capable
            // peripheral (CD-ROM / SPU) already asserts its transfer request.
            0 => {
                ch.trigger() || idx == DmaChannel::Spu as usize || idx == DmaChannel::Cdrom as usize
            }
            // Slice and Linked-list start as soon as bit 24 is set.
            1 | 2 => true,
            _ => false,
        }
    }

    /// Complete a transfer on channel `idx`, clearing busy/trigger bits and setting `DICR` flag.
    pub fn finish_channel(&mut self, idx: usize) {
        self.channels[idx].chcr &= !((1 << 24) | (1 << 28));
        // Hardware sets DICR flag bit (24 + idx) only if channel mask (16 + idx) is set.
        // Wait: psx-spx notes DICR flag bit is set when channel mask (16 + idx) is enabled
        // (and master enable bit 23 also gates bit 31). Check both per psx-spx:
        // "they are set ONLY if BOTH bit (16+n) AND bit 23 are enabled".
        let ch_mask = (self.dicr & (1 << (16 + idx))) != 0;
        let master_en = (self.dicr & (1 << 23)) != 0;
        if ch_mask && master_en {
            self.dicr |= 1 << (24 + idx);
        }
        self.update_irq();
    }

    /// Signal a DMA bus error (`DICR` bit 15) and halt channel `idx`.
    pub fn signal_bus_error(&mut self, idx: usize) {
        self.channels[idx].chcr &= !((1 << 24) | (1 << 28));
        self.dicr |= 1 << 15;
        self.update_irq();
    }

    /// Returns and clears any pending DMA IRQ3 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }
}
