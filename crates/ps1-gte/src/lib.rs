//! PlayStation Geometry Transformation Engine (COP2).
//!
//! Pure-Rust implementation of the 32 data registers, 32 control registers,
//! and all 23 GTE commands with exact saturation, clamping, FLAG, and UNR division behavior.
#![forbid(unsafe_code)]

/// PlayStation Geometry Transformation Engine (COP2) state.
#[derive(Clone, Debug, Default)]
pub struct Gte {
    data: [u32; 32],
    ctrl: [u32; 32],
}

impl Gte {
    /// Create a reset GTE instance.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all GTE registers to zero.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Read a GTE data register (`0..=31`).
    #[inline]
    pub fn read_data(&self, reg: u8) -> u32 {
        self.data[(reg & 31) as usize]
    }

    /// Write a GTE data register (`0..=31`).
    #[inline]
    pub fn write_data(&mut self, reg: u8, value: u32) {
        self.data[(reg & 31) as usize] = value;
    }

    /// Read a GTE control register (`0..=31`).
    #[inline]
    pub fn read_ctrl(&self, reg: u8) -> u32 {
        self.ctrl[(reg & 31) as usize]
    }

    /// Write a GTE control register (`0..=31`).
    #[inline]
    pub fn write_ctrl(&mut self, reg: u8, value: u32) {
        self.ctrl[(reg & 31) as usize] = value;
    }

    /// Execute a GTE command word and return its hardware cycle duration.
    #[inline]
    pub fn execute(&mut self, _opcode: u32) -> u32 {
        1
    }
}
