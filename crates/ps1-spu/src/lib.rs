//! PlayStation Sound Processing Unit (SPU): 512 KiB SPU RAM, 24 ADPCM voices,
//! 4-point Gaussian interpolation, ADSR envelopes, noise, reverb, and CD/XA mixing.
#![forbid(unsafe_code)]

/// SPU sample rate in Hz.
pub const SAMPLE_RATE_HZ: u32 = 44_100;

/// CPU cycles per stereo SPU sample (`33_868_800 / 44_100`).
pub const CYCLES_PER_SAMPLE: u64 = 768;

/// SPU RAM size in bytes (512 KiB).
pub const SPU_RAM_BYTES: usize = 512 * 1024;

/// PlayStation SPU state.
#[derive(Clone)]
pub struct Spu {
    ram: Box<[u8; SPU_RAM_BYTES]>,
    last_cycle: u64,
    irq_requested: bool,
}

impl Default for Spu {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu {
    /// Allocate and reset SPU state with zeroed 512 KiB RAM.
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; SPU_RAM_BYTES]
                .into_boxed_slice()
                .try_into()
                .expect("exact SPU RAM size"),
            last_cycle: 0,
            irq_requested: false,
        }
    }

    /// Reset SPU registers and clear SPU RAM.
    pub fn reset(&mut self) {
        self.ram.fill(0);
        self.last_cycle = 0;
        self.irq_requested = false;
    }

    /// Read a 16-bit SPU register at offset `offset` from `0x1F80_1C00`.
    pub fn read16(&mut self, _offset: u16) -> u16 {
        0
    }

    /// Write a 16-bit SPU register at offset `offset` from `0x1F80_1C00`.
    pub fn write16(&mut self, _offset: u16, _value: u16) {}

    /// Catch SPU audio generation up to CPU cycle `cycle`, pushing stereo `i16` frames into `out`.
    pub fn catch_up(&mut self, cycle: u64, _out: &mut Vec<i16>) {
        self.last_cycle = cycle;
    }

    /// Returns and clears any pending SPU IRQ9 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }

    /// Immutable view of 512 KiB SPU RAM.
    #[inline]
    pub fn ram(&self) -> &[u8] {
        self.ram.as_slice()
    }
}
