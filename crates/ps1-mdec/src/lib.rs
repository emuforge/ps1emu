//! PlayStation Macroblock Decoder (MDEC): RLE decoding, dequantization,
//! 2D IDCT, and YCbCr to 15-bit / 24-bit RGB output.
#![forbid(unsafe_code)]

/// PlayStation MDEC state (`0x1F80_1820` command/data, `0x1F80_1824` control/status).
#[derive(Clone, Debug)]
pub struct Mdec {
    status: u32,
}

impl Default for Mdec {
    fn default() -> Self {
        Self::new()
    }
}

impl Mdec {
    /// Create a freshly reset MDEC unit.
    pub fn new() -> Self {
        Self { status: 0x8004_0000 }
    }

    /// Reset MDEC state and FIFOs.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Write a 32-bit word to MDEC command/parameter register (`0x1F80_1820`).
    pub fn write_command(&mut self, _word: u32) {}

    /// Write a 32-bit word to MDEC control register (`0x1F80_1824`).
    pub fn write_control(&mut self, word: u32) {
        if (word & (1 << 31)) != 0 {
            self.reset();
        }
    }

    /// Read a 32-bit decoded pixel word from MDEC data out (`0x1F80_1820`).
    pub fn read_data(&mut self) -> u32 {
        0
    }

    /// Read MDEC status register (`0x1F80_1824`).
    #[inline]
    pub fn read_status(&self) -> u32 {
        self.status
    }
}
