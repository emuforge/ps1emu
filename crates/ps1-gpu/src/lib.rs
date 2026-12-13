//! PlayStation GPU: 1 MiB VRAM (1024x512x16-bit), GP0/GP1 command processing,
//! GPUSTAT, and exact 1x software rasterizer.
#![forbid(unsafe_code)]

/// VRAM width in 16-bit pixels.
pub const VRAM_WIDTH: usize = 1024;

/// VRAM height in scanlines.
pub const VRAM_HEIGHT: usize = 512;

/// Total VRAM size in 16-bit halfwords (`512 * 1024 = 524_288`, 1 MiB).
pub const VRAM_HALFWORD_COUNT: usize = VRAM_WIDTH * VRAM_HEIGHT;

/// PlayStation GPU state.
#[derive(Clone)]
pub struct Gpu {
    vram: Box<[u16; VRAM_HALFWORD_COUNT]>,
    gpuread: u32,
    gpustat: u32,
    irq_requested: bool,
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpu {
    /// Allocate and reset GPU state with zeroed 1 MiB VRAM.
    pub fn new() -> Self {
        Self {
            vram: vec![0u16; VRAM_HALFWORD_COUNT]
                .into_boxed_slice()
                .try_into()
                .expect("exact VRAM size"),
            gpuread: 0,
            gpustat: 0x1480_2000,
            irq_requested: false,
        }
    }

    /// Reset GPU registers and clear VRAM.
    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.gpuread = 0;
        self.gpustat = 0x1480_2000;
        self.irq_requested = false;
    }

    /// Write a 32-bit command or data word to `GP0` (`0x1F80_1810`).
    pub fn write_gp0(&mut self, _word: u32) {}

    /// Write a 32-bit display control command to `GP1` (`0x1F80_1814`).
    pub fn write_gp1(&mut self, _word: u32) {}

    /// Read from `GPUREAD` (`0x1F80_1810`).
    pub fn read_gpuread(&mut self) -> u32 {
        self.gpuread
    }

    /// Read `GPUSTAT` (`0x1F80_1814`).
    #[inline]
    pub fn read_gpustat(&self) -> u32 {
        self.gpustat
    }

    /// Immutable view of 1 MiB VRAM as 16-bit halfwords.
    #[inline]
    pub fn vram(&self) -> &[u16] {
        self.vram.as_slice()
    }

    /// Returns and clears any pending GPU IRQ1 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }
}
