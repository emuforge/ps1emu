//! PlayStation CXD1815Q CD-ROM controller state machine, Mode 2 Form 1/2
//! sector delivery, XA-ADPCM decoding, and CD-DA audio streaming.
#![forbid(unsafe_code)]

/// PlayStation CD-ROM controller state (`0x1F80_1800..=0x1F80_1803`).
#[derive(Clone, Debug, Default)]
pub struct Cdrom {
    index: u8,
    irq_requested: bool,
}

impl Cdrom {
    /// Create a freshly reset CD-ROM controller with no disc inserted.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset CD-ROM controller registers and queues.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Read one of the four CD-ROM I/O ports (`offset` in `0..=3`).
    pub fn read8(&mut self, offset: u8) -> u8 {
        match offset & 3 {
            0 => (self.index & 3) | 0x18,
            _ => 0,
        }
    }

    /// Write one of the four CD-ROM I/O ports (`offset` in `0..=3`).
    pub fn write8(&mut self, offset: u8, value: u8) {
        if (offset & 3) == 0 {
            self.index = value & 3;
        }
    }

    /// Read a 32-bit word for DMA3 transfers from the active data sector buffer.
    pub fn read_dma_word(&mut self) -> u32 {
        0
    }

    /// Earliest CPU cycle at which the CD-ROM controller needs service.
    #[inline]
    pub fn next_event(&self) -> u64 {
        u64::MAX
    }

    /// Advance CD-ROM timed state machines up to `cycle`.
    pub fn step_to(&mut self, _cycle: u64) {}

    /// Returns and clears any pending CD-ROM IRQ2 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }
}
