//! Built-in MPL-2.0 PlayStation BIOS replacement (`512 KiB` emitted MIPS R3000A ROM
//! image plus Rust service handlers).
//!
//! No proprietary BIOS file is shipped or required. See `docs/hw/bios.md` for
//! the provenance and observation log of every implemented service.
#![forbid(unsafe_code)]

/// PlayStation BIOS ROM window size in bytes (512 KiB at `0x1FC0_0000`).
pub const BIOS_ROM_BYTES: usize = 512 * 1024;

/// Built-in PlayStation BIOS ROM image and kernel state.
#[derive(Clone)]
pub struct Bios {
    rom: Box<[u8; BIOS_ROM_BYTES]>,
}

impl Default for Bios {
    fn default() -> Self {
        Self::new()
    }
}

impl Bios {
    /// Generate the built-in 512 KiB BIOS ROM image.
    pub fn new() -> Self {
        Self {
            rom: vec![0u8; BIOS_ROM_BYTES]
                .into_boxed_slice()
                .try_into()
                .expect("exact BIOS ROM size"),
        }
    }

    /// Immutable view of the 512 KiB BIOS ROM bytes.
    #[inline]
    pub fn rom(&self) -> &[u8; BIOS_ROM_BYTES] {
        &self.rom
    }

    /// Mutable view of the 512 KiB BIOS ROM bytes (for emitting boot/kernel stubs).
    #[inline]
    pub fn rom_mut(&mut self) -> &mut [u8; BIOS_ROM_BYTES] {
        &mut self.rom
    }
}
