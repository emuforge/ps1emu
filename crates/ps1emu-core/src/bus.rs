//! PlayStation system bus, memory map, interrupt controller (`I_STAT`/`I_MASK`),
//! DMA execution engine, scanline timing, and single-horizon event scheduler.
//!
//! Hot reads and writes to Main RAM (`0x0000_0000..0x007F_FFFF`, 2 MiB mirrored)
//! and Scratchpad (`0x1F80_0000..0x1F80_03FF`) resolve inline without entering
//! peripheral dispatch.

use ps1_bios::{Bios, BiosHost};
use ps1_cdrom::{CdRegion, Cdrom};
use ps1_gpu::Gpu;
use ps1_gte::Gte;
use ps1_mdec::Mdec;
use ps1_r3000::{Bus, Cpu};
use ps1_spu::Spu;

use crate::dma::Dma;
use crate::exe::{KernelStub, handle_sideload_trap};
use crate::sio::{ControllerKind, Sio0};
use crate::timers::Timers;
use crate::{
    DmaChannel, EXPANDED_RAM_BYTES, Irq, MAIN_RAM_BYTES, PgxpBusHook, PowerOn, Region,
    SCRATCHPAD_BYTES,
};

/// Approximate CPU cycles per NTSC scanline (`33_868_800 / (59.94 * 263) ≈ 2153`).
pub const NTSC_CYCLES_PER_LINE: u64 = 2153;
/// NTSC visible + blanking scanlines per frame.
pub const NTSC_LINES_PER_FRAME: u32 = 263;
/// NTSC VBlank start scanline.
pub const NTSC_VBLANK_LINE: u32 = 240;

/// Approximate CPU cycles per PAL scanline (`33_868_800 / (50.0 * 314) ≈ 2157`).
pub const PAL_CYCLES_PER_LINE: u64 = 2157;
/// PAL visible + blanking scanlines per frame.
pub const PAL_LINES_PER_FRAME: u32 = 314;
/// PAL VBlank start scanline.
pub const PAL_VBLANK_LINE: u32 = 256;

/// All motherboard devices and memories behind the [`Bus`] trait.
pub struct BusState {
    /// Main RAM (`MAIN_RAM_BYTES` = 2 MiB stock, or `EXPANDED_RAM_BYTES` = 8 MiB expanded).
    pub ram: Box<[u8]>,
    /// Active Main RAM address wrap mask (`0x001F_FFFF` for 2 MiB, `0x007F_FFFF` for 8 MiB).
    ram_mask: u32,
    /// 1 KiB Scratchpad SRAM (`0x1F80_0000..0x1F80_03FF`).
    pub scratchpad: Box<[u8; SCRATCHPAD_BYTES]>,
    /// Built-in 512 KiB BIOS ROM (`0x1FC0_0000..0x1FC7_FFFF`).
    pub bios: Bios,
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
    /// 7-channel DMA controller.
    pub dma: Dma,
    /// SIO0 serial controller and memory card interface.
    pub sio0: Sio0,
    /// 3 root counter timers.
    pub timers: Timers,
    /// Sideload kernel stub (TTY output + basic BIOS services).
    pub kernel: KernelStub,

    /// Interrupt status register `I_STAT` (`0x1F80_1070`, bits 0..=10).
    pub i_stat: u16,
    /// Interrupt mask register `I_MASK` (`0x1F80_1074`, bits 0..=10).
    pub i_mask: u16,
    /// Memory Control 1 registers (`0x1F80_1000..=0x1F80_1020`, 9 x 32-bit).
    pub mem_ctrl: [u32; 9],
    /// Memory Control 2 (`DRAM_CTRL` `0x1F80_1060`).
    pub ram_size: u32,

    /// Console video region.
    pub region: Region,
    /// Current CPU cycle synced on MMIO access and event servicing.
    pub current_cycle: u64,
    /// Current video scanline (`0..lines_per_frame`).
    pub scanline: u32,
    /// Next CPU cycle at which the scanline advances.
    pub next_scanline_cycle: u64,
    /// Cached earliest CPU cycle across all scheduled peripheral events.
    pub next_event_cycle: u64,
    /// Scheduled CPU cycle when an active slice-mode DMA4 (SPU) transfer completes.
    pub spu_dma_done_cycle: u64,
    /// Total completed frames since reset.
    pub frame_count: u64,
    /// Audio buffer filled lazily by SPU catch-up.
    pub audio_samples: Vec<i16>,
    /// Power-on configuration.
    pub power_on: PowerOn,
    /// Developer-only: when true, record data reads from BIOS ROM (`0x1FC0_0000..0x1FC8_0000`).
    pub watch_bios_reads: bool,
    /// Developer-only: recorded BIOS ROM byte offsets read while `watch_bios_reads` is active.
    pub watched_bios_reads: Vec<u32>,
    /// Derived 4 KiB Main RAM page dirty bitmap fallback (`2048` pages = `8 MiB`) for native JIT invalidation.
    jit_dirty_pages: [u64; 32],
    /// Fast flag set whenever any bit in `jit_dirty_pages` is non-zero.
    jit_dirty_pages_any: bool,
    /// Derived fine-grained `(ram_offset, byte_len)` dirty ranges for O(1) 64-byte JIT invalidation.
    jit_dirty_ranges: [(u32, u32); 16],
    /// Number of valid entries in `jit_dirty_ranges`.
    jit_dirty_range_count: u8,
    /// Derived full-invalidation flag set by BIOS `FlushCache`, reset, or savestate load.
    jit_flush_all: bool,
    /// Optional external PGXP bus hook (not serialized; zero cost when `None`).
    pgxp: Option<Box<dyn PgxpBusHook>>,
}

impl forge_state::Stateful for BusState {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let Self {
            ram,
            ram_mask: _,
            scratchpad,
            bios,
            gte,
            gpu,
            spu,
            cdrom,
            mdec,
            dma,
            sio0,
            timers,
            kernel,
            i_stat,
            i_mask,
            mem_ctrl,
            ram_size,
            region,
            current_cycle,
            scanline,
            next_scanline_cycle,
            next_event_cycle,
            spu_dma_done_cycle,
            frame_count,
            audio_samples: _,
            power_on,
            watch_bios_reads: _,
            watched_bios_reads: _,
            jit_dirty_pages: _,
            jit_dirty_pages_any: _,
            jit_dirty_ranges: _,
            jit_dirty_range_count: _,
            jit_flush_all: _,
            pgxp: _,
        } = self;
        // Always serialize the low 2 MiB inline so legacy v1/v2 layouts stay bit-exact.
        io.bytes(&mut ram[..MAIN_RAM_BYTES]);
        io.io(scratchpad);
        io.io(bios);
        io.io(gte);
        io.io(gpu);
        io.io(spu);
        io.io(cdrom);
        io.io(mdec);
        io.io(dma);
        io.io(sio0);
        io.io(timers);
        io.io(kernel);
        io.io(i_stat);
        io.io(i_mask);
        io.io(mem_ctrl);
        io.io(ram_size);
        io.io(region);
        io.io(current_cycle);
        io.io(scanline);
        io.io(next_scanline_cycle);
        io.io(next_event_cycle);
        io.io(spu_dma_done_cycle);
        io.io(frame_count);
        io.io(power_on);
    }
}

impl BusState {
    #[inline]
    const fn normalize_ram_bytes(ram_bytes: usize) -> usize {
        if ram_bytes > MAIN_RAM_BYTES { EXPANDED_RAM_BYTES } else { MAIN_RAM_BYTES }
    }

    #[inline]
    const fn default_ram_size_reg(ram_bytes: usize) -> u32 {
        if ram_bytes > MAIN_RAM_BYTES { 0x0000_0888 } else { 0x0000_0B88 }
    }

    /// Allocate and reset all PlayStation memories and peripherals with stock 2 MiB Main RAM.
    pub fn new(region: Region, power_on: PowerOn) -> Self {
        Self::new_with_ram(region, power_on, MAIN_RAM_BYTES)
    }

    /// Allocate and reset all PlayStation memories and peripherals with the requested Main RAM
    /// size (`MAIN_RAM_BYTES` for stock 2 MiB or `EXPANDED_RAM_BYTES` for expanded 8 MiB).
    pub fn new_with_ram(region: Region, power_on: PowerOn, ram_bytes: usize) -> Self {
        let size = Self::normalize_ram_bytes(ram_bytes);
        let mut bus = Self {
            ram: vec![power_on.ram_fill; size].into_boxed_slice(),
            ram_mask: (size - 1) as u32,
            scratchpad: vec![0u8; SCRATCHPAD_BYTES]
                .into_boxed_slice()
                .try_into()
                .expect("exact scratchpad size"),
            bios: Bios::new(),
            gte: Gte::new(),
            gpu: Gpu::new(),
            spu: Spu::new(),
            cdrom: Cdrom::new(),
            mdec: Mdec::new(),
            dma: Dma::new(),
            sio0: Sio0::new(),
            timers: Timers::new(),
            kernel: KernelStub::new(),
            i_stat: 0,
            i_mask: 0,
            mem_ctrl: [
                0x1F00_0000,
                0x1F80_2000,
                0x0013_243F,
                0x0000_3022,
                0x0013_243F,
                0x2009_31E1,
                0x0002_0843,
                0x0007_0777,
                0x0003_1125,
            ],
            ram_size: Self::default_ram_size_reg(size),
            region,
            current_cycle: 0,
            scanline: 0,
            next_scanline_cycle: Self::cycles_per_line_for(region),
            next_event_cycle: Self::cycles_per_line_for(region),
            spu_dma_done_cycle: u64::MAX,
            frame_count: 0,
            audio_samples: Vec::with_capacity(4096),
            power_on,
            watch_bios_reads: false,
            watched_bios_reads: Vec::new(),
            jit_dirty_pages: [0; 32],
            jit_dirty_pages_any: false,
            jit_dirty_ranges: [(0, 0); 16],
            jit_dirty_range_count: 0,
            jit_flush_all: true,
            pgxp: None,
        };
        bus.cdrom.set_region(match region {
            Region::Ntsc => CdRegion::NtscU,
            Region::Pal => CdRegion::Pal,
        });
        bus.recompute_next_event();
        bus
    }

    /// Active Main RAM capacity in bytes (`2 MiB` stock or `8 MiB` expanded).
    #[must_use]
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.ram.len()
    }

    /// Active physical Main RAM address wrap mask (`0x001F_FFFF` for 2 MiB, `0x007F_FFFF` for 8 MiB).
    #[must_use]
    #[inline]
    pub const fn ram_mask(&self) -> u32 {
        self.ram_mask
    }

    /// Reconfigure Main RAM capacity (`MAIN_RAM_BYTES` or `EXPANDED_RAM_BYTES`), filling
    /// Main RAM with `power_on.ram_fill` and flushing JIT invalidation state.
    pub fn set_ram_bytes(&mut self, ram_bytes: usize) {
        let size = Self::normalize_ram_bytes(ram_bytes);
        if self.ram.len() != size {
            self.ram = vec![self.power_on.ram_fill; size].into_boxed_slice();
        } else {
            self.ram.fill(self.power_on.ram_fill);
        }
        self.ram_mask = (size - 1) as u32;
        self.ram_size = Self::default_ram_size_reg(size);
        self.jit_dirty_pages = [0; 32];
        self.jit_dirty_pages_any = false;
        self.jit_dirty_range_count = 0;
        self.jit_flush_all = true;
    }

    /// Resize Main RAM to `ram_bytes` while preserving the low 2 MiB (used by savestate load).
    pub(crate) fn set_ram_bytes_preserve_low(&mut self, ram_bytes: usize) {
        let size = Self::normalize_ram_bytes(ram_bytes);
        if self.ram.len() != size {
            let mut next = vec![0u8; size].into_boxed_slice();
            next[..MAIN_RAM_BYTES].copy_from_slice(&self.ram[..MAIN_RAM_BYTES]);
            self.ram = next;
        }
        self.ram_mask = (size - 1) as u32;
        self.jit_dirty_pages = [0; 32];
        self.jit_dirty_pages_any = false;
        self.jit_dirty_range_count = 0;
        self.jit_flush_all = true;
    }

    /// Serialize or restore optional expanded 8 MiB Main RAM metadata and upper 6 MiB payload.
    pub(crate) fn state_expanded_ram(&mut self, io: &mut forge_state::StateIo) {
        let mut is_8m = self.ram.len() > MAIN_RAM_BYTES;
        io.io(&mut is_8m);
        if io.loading() {
            let target = if is_8m { EXPANDED_RAM_BYTES } else { MAIN_RAM_BYTES };
            self.set_ram_bytes_preserve_low(target);
        }
        if is_8m {
            io.bytes(&mut self.ram[MAIN_RAM_BYTES..EXPANDED_RAM_BYTES]);
        }
    }

    /// Reset all peripherals and memories without reallocating buffers.
    pub fn reset(&mut self) {
        self.ram.fill(self.power_on.ram_fill);
        self.scratchpad.fill(0);
        self.bios.reset();
        self.gte.reset();
        self.gpu.reset();
        self.spu.reset();
        self.cdrom.reset();
        self.mdec.reset();
        self.dma.reset();
        self.sio0.reset();
        self.timers.reset();
        self.kernel.reset();
        self.i_stat = 0;
        self.i_mask = 0;
        self.ram_size = Self::default_ram_size_reg(self.ram.len());
        self.current_cycle = 0;
        self.scanline = 0;
        self.next_scanline_cycle = Self::cycles_per_line_for(self.region);
        self.spu_dma_done_cycle = u64::MAX;
        self.frame_count = 0;
        self.audio_samples.clear();
        self.jit_dirty_pages = [0; 32];
        self.jit_dirty_pages_any = false;
        self.jit_dirty_range_count = 0;
        self.jit_flush_all = true;
        self.reset_pgxp();
        self.recompute_next_event();
    }

    /// Attach or detach a PGXP bus hook.
    pub fn set_pgxp(&mut self, hook: Option<Box<dyn PgxpBusHook>>) {
        self.pgxp = hook;
    }

    /// Returns `true` when a PGXP hook is attached.
    #[inline(always)]
    pub fn has_pgxp(&self) -> bool {
        self.pgxp.is_some()
    }

    /// Returns `true` when the attached PGXP hook requires per-instruction CPU GPR tracking.
    #[inline(always)]
    pub fn pgxp_needs_cpu(&self) -> bool {
        self.pgxp.as_deref().is_some_and(PgxpBusHook::needs_cpu_tracking)
    }

    /// Bitmask of currently valid PGXP CPU GPR shadows (bits `1..=31` = GPRs, bit `0` = pending load).
    #[inline(always)]
    pub fn pgxp_gpr_shadow_mask(&self) -> u32 {
        self.pgxp.as_deref().map_or(0, PgxpBusHook::gpr_shadow_mask)
    }

    /// Raw pointer to the live PGXP `gpr_shadow_mask` word, or `null` when unavailable.
    #[inline(always)]
    pub fn pgxp_gpr_shadow_mask_ptr(&self) -> *const u32 {
        self.pgxp.as_deref().map_or(core::ptr::null(), PgxpBusHook::gpr_shadow_mask_ptr)
    }

    /// Raw pointer and covered 32-bit word count of the PGXP Main RAM shadow-validity bitmap,
    /// or `(null, 0)` when no PGXP hook or bitmap is attached.
    #[inline(always)]
    pub fn pgxp_ram_valid_bitmap(&self) -> (*const u64, usize) {
        self.pgxp.as_deref().map_or((core::ptr::null(), 0), PgxpBusHook::ram_valid_bitmap)
    }

    /// Reset any attached PGXP shadow state.
    pub fn reset_pgxp(&mut self) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.reset();
        }
    }

    /// Invalidate the 32-bit PGXP shadow word covering Main RAM byte offset `ram_offset`.
    #[cold]
    #[inline(never)]
    pub fn pgxp_invalidate_ram(&mut self, ram_offset: usize) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.invalidate_ram_word(ram_offset);
        }
    }

    /// Invalidate all PGXP shadow words overlapping Main RAM byte range `[start..start + len]`.
    #[cold]
    #[inline(never)]
    pub fn pgxp_invalidate_ram_range(&mut self, start: usize, len: usize) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.invalidate_ram_range(start, len);
        }
    }

    /// Invalidate the 32-bit PGXP shadow word covering Scratchpad byte offset `sp_offset`.
    #[cold]
    #[inline(never)]
    pub fn pgxp_invalidate_scratchpad(&mut self, sp_offset: usize) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.invalidate_scratchpad_word(sp_offset);
        }
    }

    /// Mark a physical Main RAM byte range `[start..start + len]` dirty for JIT invalidation.
    #[inline]
    pub fn mark_ram_dirty(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let ram_len = self.ram.len();
        let ram_mask = self.ram_mask as usize;
        let s = (start & ram_mask) as u32;
        let l = len.min(ram_len) as u32;
        let count = self.jit_dirty_range_count as usize;
        if count < self.jit_dirty_ranges.len() {
            self.jit_dirty_ranges[count] = (s, l);
            self.jit_dirty_range_count = (count + 1) as u8;
            return;
        }
        let total_pages = ram_len >> 12;
        let first = (s as usize) >> 12;
        let last = ((start + len - 1) & ram_mask) >> 12;
        self.jit_dirty_pages_any = true;
        if first <= last {
            for p in first..=last {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        } else {
            for p in first..total_pages {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
            for p in 0..=last {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        }
    }

    /// Mark every compiled JIT block invalid (used on `FlushCache`, `reset`, `load_state`).
    #[inline]
    pub fn mark_jit_flush_all(&mut self) {
        self.jit_flush_all = true;
    }

    /// Fast check whether any JIT invalidation work is pending.
    #[inline(always)]
    pub fn has_jit_dirty(&self) -> bool {
        self.jit_flush_all || self.jit_dirty_range_count != 0 || self.jit_dirty_pages_any
    }

    /// Drain pending JIT invalidation state: `(flush_all, ranges, range_count, overflow_4k_pages)`.
    #[inline]
    pub fn take_jit_dirty(&mut self) -> (bool, [(u32, u32); 16], usize, [u64; 32]) {
        let all = core::mem::take(&mut self.jit_flush_all);
        let count = core::mem::take(&mut self.jit_dirty_range_count) as usize;
        let ranges = self.jit_dirty_ranges;
        let pages = if core::mem::take(&mut self.jit_dirty_pages_any) {
            core::mem::take(&mut self.jit_dirty_pages)
        } else {
            [0; 32]
        };
        (all, ranges, count, pages)
    }

    /// Clone full motherboard state while sharing the underlying CD-ROM disc handle
    /// (for developer `forge-firmware` boundary comparison).
    #[must_use]
    pub fn clone_shared(&self) -> Self {
        Self {
            ram: self.ram.clone(),
            ram_mask: self.ram_mask,
            scratchpad: self.scratchpad.clone(),
            bios: self.bios.clone(),
            gte: self.gte.clone(),
            gpu: self.gpu.clone(),
            spu: self.spu.clone(),
            cdrom: self.cdrom.clone_shared(),
            mdec: self.mdec.clone(),
            dma: self.dma.clone(),
            sio0: self.sio0.clone(),
            timers: self.timers.clone(),
            kernel: self.kernel.clone(),
            i_stat: self.i_stat,
            i_mask: self.i_mask,
            mem_ctrl: self.mem_ctrl,
            ram_size: self.ram_size,
            region: self.region,
            current_cycle: self.current_cycle,
            scanline: self.scanline,
            next_scanline_cycle: self.next_scanline_cycle,
            next_event_cycle: self.next_event_cycle,
            spu_dma_done_cycle: self.spu_dma_done_cycle,
            frame_count: self.frame_count,
            audio_samples: Vec::new(),
            power_on: self.power_on,
            watch_bios_reads: false,
            watched_bios_reads: Vec::new(),
            jit_dirty_pages: [0; 32],
            jit_dirty_pages_any: false,
            jit_dirty_ranges: [(0, 0); 16],
            jit_dirty_range_count: 0,
            jit_flush_all: true,
            pgxp: None,
        }
    }

    /// CPU cycles per scanline for `region`.
    #[inline]
    pub const fn cycles_per_line_for(region: Region) -> u64 {
        match region {
            Region::Ntsc => NTSC_CYCLES_PER_LINE,
            Region::Pal => PAL_CYCLES_PER_LINE,
        }
    }

    /// Total visible plus blanking scanlines per frame for the configured region.
    #[inline]
    pub const fn lines_per_frame(&self) -> u32 {
        match self.region {
            Region::Ntsc => NTSC_LINES_PER_FRAME,
            Region::Pal => PAL_LINES_PER_FRAME,
        }
    }

    /// Scanline index at which vertical blank begins for the configured region.
    #[inline]
    pub const fn vblank_line(&self) -> u32 {
        match self.region {
            Region::Ntsc => NTSC_VBLANK_LINE,
            Region::Pal => PAL_VBLANK_LINE,
        }
    }

    /// Recompute the single `next_event_cycle` horizon across scanlines, timers, DMA4, SIO0, and CD-ROM.
    #[inline]
    pub fn recompute_next_event(&mut self) {
        self.next_event_cycle = self
            .next_scanline_cycle
            .min(self.timers.next_event())
            .min(self.cdrom.next_event())
            .min(self.sio0.next_event())
            .min(self.spu_dma_done_cycle);
    }

    /// Latch a hardware IRQ line into `I_STAT`.
    #[inline]
    pub fn raise_irq(&mut self, irq: Irq) {
        self.i_stat |= irq.mask();
    }

    /// Lazily catch up SPU audio mixing to `current_cycle` and propagate IRQ9.
    #[inline]
    pub fn catch_up_spu(&mut self) {
        // Keep the audio scratch buffer bounded during headless multi-second runs.
        if self.audio_samples.len() > 32_768 {
            self.audio_samples.clear();
        }
        self.spu.catch_up(self.current_cycle, &mut self.audio_samples);
        if self.spu.take_irq() {
            self.raise_irq(Irq::Spu);
        }
    }

    /// Service all scheduled peripheral events up to CPU cycle `now`.
    pub fn service_events(&mut self, now: u64) {
        self.current_cycle = now;

        while now >= self.next_scanline_cycle {
            let line_cycle = self.next_scanline_cycle;
            self.timers.on_hblank(line_cycle);

            self.scanline += 1;
            if self.scanline == self.vblank_line() {
                self.timers.on_vblank_start(line_cycle);
                self.raise_irq(Irq::VBlank);
            } else if self.scanline >= self.lines_per_frame() {
                self.scanline = 0;
                self.frame_count += 1;
                self.timers.on_vblank_end(line_cycle);
                if let Some(pgxp) = self.pgxp.as_mut() {
                    pgxp.on_frame_end();
                }
            }
            self.gpu.set_scanline_status(
                self.scanline,
                self.scanline >= self.vblank_line(),
                self.scanline == self.vblank_line(),
            );

            self.next_scanline_cycle += Self::cycles_per_line_for(self.region);
        }

        self.timers.catch_up(now);
        let timer_irqs = self.timers.take_irqs();
        if timer_irqs != 0 {
            self.i_stat |= timer_irqs;
        }

        self.cdrom.step_to(now);
        let spu = &mut self.spu;
        self.cdrom.drain_audio(|l, r| spu.push_cd_audio(l, r));
        if self.cdrom.take_irq() {
            self.raise_irq(Irq::Cdrom);
        }
        self.sio0.step_to(now);
        if self.sio0.take_irq() {
            self.raise_irq(Irq::ControllerAndMemCard);
        }
        if now >= self.spu_dma_done_cycle {
            self.spu_dma_done_cycle = u64::MAX;
            self.dma.finish_channel(DmaChannel::Spu as usize);
            if self.dma.take_irq() {
                self.raise_irq(Irq::Dma);
            }
        }
        if self.spu.irq_armed() {
            self.catch_up_spu();
        }
        if self.gpu.take_irq() {
            self.raise_irq(Irq::Gpu);
        }
        if self.spu.take_irq() {
            self.raise_irq(Irq::Spu);
        }

        self.recompute_next_event();
    }

    #[inline(always)]
    fn ram_write32(&mut self, addr: u32, val: u32) {
        let idx = (addr & self.ram_mask & !3) as usize;
        let [b0, b1, b2, b3] = val.to_le_bytes();
        self.ram[idx] = b0;
        self.ram[idx + 1] = b1;
        self.ram[idx + 2] = b2;
        self.ram[idx + 3] = b3;
        self.mark_ram_dirty(idx, 4);
        if self.pgxp.is_some() {
            self.pgxp_invalidate_ram(idx);
        }
    }

    /// Execute an active DMA channel transfer.
    fn run_dma(&mut self, ch_idx: usize) {
        let ch = self.dma.channels[ch_idx];
        let ram_len = self.ram.len();
        let ram_mask = self.ram_mask;
        let word_mask = ram_mask & !3;
        match ch_idx {
            // DMA6: OTC (reverse linked-list ordering table clear)
            x if x == DmaChannel::Otc as usize => {
                let mut words = ch.bcr & 0xFFFF;
                if words == 0 {
                    words = 0x1_0000;
                }
                let mut addr = ch.madr & 0x00FF_FFFC;
                let byte_len = (words as usize) * 4;
                let start_off = (addr & word_mask) as usize;
                // Fast path: entire reverse clear lies strictly within Main RAM
                // inside the 8 MiB RAM window without wrapping past offset 0.
                if addr < 0x0080_0000 && start_off + 4 >= byte_len {
                    let lo = start_off + 4 - byte_len;
                    let slice = &mut self.ram[lo..start_off + 4];
                    let chunks = slice.as_chunks_mut::<4>().0;
                    // Entry 0 (lowest address, last written) gets end-of-table marker 0x00FF_FFFF;
                    // every subsequent entry at `lo + j*4` points to `lo + (j-1)*4`.
                    chunks[0] = 0x00FF_FFFFu32.to_le_bytes();
                    let mut prev = lo as u32;
                    for slot in &mut chunks[1..] {
                        *slot = prev.to_le_bytes();
                        prev += 4;
                    }
                    self.mark_ram_dirty(lo, byte_len);
                    if self.pgxp.is_some() {
                        self.pgxp_invalidate_ram_range(lo, byte_len);
                    }
                    addr = addr.wrapping_sub(words * 4) & 0x00FF_FFFF;
                } else {
                    for i in 0..words {
                        let next_addr = addr.wrapping_sub(4) & 0x00FF_FFFF;
                        let val = if i + 1 == words { 0x00FF_FFFF } else { next_addr & ram_mask };
                        // Only write if address is within the 8 MiB RAM window.
                        if addr < 0x0080_0000 {
                            self.ram_write32(addr, val);
                        }
                        addr = next_addr;
                    }
                }
                if ch.chopping() {
                    self.dma.channels[ch_idx].madr = addr & 0x00FF_FFFF;
                    self.dma.channels[ch_idx].bcr &= 0xFFFF_0000;
                }
                self.dma.finish_channel(ch_idx);
            }
            // DMA2: GPU (Linked-list command chain or Slice VRAM blit)
            x if x == DmaChannel::Gpu as usize => {
                match ch.sync_mode() {
                    2 => {
                        // Linked-list mode (ordering table -> GP0)
                        let mut addr = ch.madr & 0x00FF_FFFC;
                        let pgxp = self.pgxp.as_deref();
                        let bmp: &[u64] = pgxp.map_or(&[], |p| {
                            if p.uses_vertex_cache() { &[] } else { p.ram_valid_bitmap_slice() }
                        });
                        let use_bitmap = bmp.len() >= (ram_len >> 8);
                        // Guard against cyclic lists in buggy tests (`dma/chain-looping`).
                        for _ in 0..65_536 {
                            if addr >= 0x0080_0000 {
                                self.dma.channels[ch_idx].madr = addr;
                                self.dma.signal_bus_error(ch_idx);
                                break;
                            }
                            let hdr_off = (addr & word_mask) as usize;
                            let header = u32::from_le_bytes([
                                self.ram[hdr_off],
                                self.ram[hdr_off + 1],
                                self.ram[hdr_off + 2],
                                self.ram[hdr_off + 3],
                            ]);
                            let count = (header >> 24) as usize;
                            if count > 0 {
                                let start = (addr.wrapping_add(4) & word_mask) as usize;
                                let byte_len = count * 4;
                                if let Some(p) = pgxp {
                                    if use_bitmap && start + byte_len <= ram_len {
                                        let first_w = start >> 2;
                                        let bit_off = first_w & 63;
                                        if bit_off + count <= 64 {
                                            let mask = if count == 64 {
                                                u64::MAX
                                            } else {
                                                ((1u64 << count) - 1) << bit_off
                                            };
                                            let bits = bmp[first_w >> 6] & mask;
                                            if bits == 0 {
                                                self.gpu.write_gp0_bytes(
                                                    &self.ram[start..start + byte_len],
                                                );
                                            } else {
                                                let pkt_bits = bits >> bit_off;
                                                let pkt = &self.ram[start..start + byte_len];
                                                for (k, wb) in
                                                    pkt.as_chunks::<4>().0.iter().enumerate()
                                                {
                                                    let word = u32::from_le_bytes(*wb);
                                                    let vert = if ((pkt_bits >> k) & 1) != 0 {
                                                        p.lookup_dma_vertex(start + k * 4, word)
                                                    } else {
                                                        None
                                                    };
                                                    self.gpu.write_gp0_pgxp(word, vert);
                                                }
                                            }
                                        } else {
                                            let pkt = &self.ram[start..start + byte_len];
                                            let mut any_shadow = false;
                                            for k in 0..count {
                                                let w = first_w + k;
                                                if (bmp[w >> 6] & (1u64 << (w & 63))) != 0 {
                                                    any_shadow = true;
                                                    break;
                                                }
                                            }
                                            if !any_shadow {
                                                self.gpu.write_gp0_bytes(pkt);
                                            } else {
                                                for (k, wb) in
                                                    pkt.as_chunks::<4>().0.iter().enumerate()
                                                {
                                                    let word = u32::from_le_bytes(*wb);
                                                    let w = first_w + k;
                                                    let has_bit =
                                                        (bmp[w >> 6] & (1u64 << (w & 63))) != 0;
                                                    let vert = if has_bit {
                                                        p.lookup_dma_vertex(start + k * 4, word)
                                                    } else {
                                                        None
                                                    };
                                                    self.gpu.write_gp0_pgxp(word, vert);
                                                }
                                            }
                                        }
                                    } else {
                                        let mut cur = addr;
                                        for _ in 0..count {
                                            cur = cur.wrapping_add(4) & word_mask;
                                            let word_off = cur as usize;
                                            let word = u32::from_le_bytes([
                                                self.ram[word_off],
                                                self.ram[word_off + 1],
                                                self.ram[word_off + 2],
                                                self.ram[word_off + 3],
                                            ]);
                                            let vert = if use_bitmap {
                                                let w = word_off >> 2;
                                                if (bmp[w >> 6] & (1u64 << (w & 63))) != 0 {
                                                    p.lookup_dma_vertex(word_off, word)
                                                } else {
                                                    None
                                                }
                                            } else {
                                                p.lookup_dma_vertex(word_off, word)
                                            };
                                            self.gpu.write_gp0_pgxp(word, vert);
                                        }
                                    }
                                } else if start + byte_len <= ram_len {
                                    self.gpu.write_gp0_bytes(&self.ram[start..start + byte_len]);
                                } else {
                                    let mut cur = addr;
                                    for _ in 0..count {
                                        cur = cur.wrapping_add(4) & word_mask;
                                        let word_off = cur as usize;
                                        let word = u32::from_le_bytes([
                                            self.ram[word_off],
                                            self.ram[word_off + 1],
                                            self.ram[word_off + 2],
                                            self.ram[word_off + 3],
                                        ]);
                                        self.gpu.write_gp0(word);
                                    }
                                }
                            }
                            let next = header & 0x00FF_FFFF;
                            self.dma.channels[ch_idx].madr = next;
                            if (next & 0x0080_0000) != 0 {
                                self.dma.finish_channel(ch_idx);
                                break;
                            }
                            addr = next & 0x00FF_FFFC;
                        }
                    }
                    1 => {
                        // Slice mode: RAM <-> GPU VRAM
                        let bs = (ch.bcr & 0xFFFF).max(1);
                        let ba = (ch.bcr >> 16) & 0xFFFF;
                        let total = bs * if ba == 0 { 0x1_0000 } else { ba };
                        let step = ch.step();
                        let mut addr = ch.madr & 0x00FF_FFFC;
                        let byte_len = (total as usize) * 4;
                        let start = (addr & word_mask) as usize;
                        if ch.from_ram() {
                            // Bulk VRAM uploads (`GP0(A0h)`) carry raw pixels/CLUTs, never PGXP
                            // vertices, so always take the bulk `write_gp0_bytes` fast path when
                            // the entire transfer stays inside `CpuToVram`.
                            let bulk_ok = step == 4
                                && start + byte_len <= ram_len
                                && (self.pgxp.is_none()
                                    || self.gpu.remaining_vram_upload_words() >= total as usize);
                            if bulk_ok {
                                self.gpu.write_gp0_bytes(&self.ram[start..start + byte_len]);
                                addr = addr.wrapping_add(total * 4) & 0x00FF_FFFC;
                            } else if let Some(p) = self.pgxp.as_deref() {
                                let bmp: &[u64] = if p.uses_vertex_cache() {
                                    &[]
                                } else {
                                    p.ram_valid_bitmap_slice()
                                };
                                let use_bitmap = bmp.len() >= (ram_len >> 8);
                                for _ in 0..total {
                                    let word_off = (addr & word_mask) as usize;
                                    let word = u32::from_le_bytes([
                                        self.ram[word_off],
                                        self.ram[word_off + 1],
                                        self.ram[word_off + 2],
                                        self.ram[word_off + 3],
                                    ]);
                                    let vert = if use_bitmap {
                                        let w = word_off >> 2;
                                        if (bmp[w >> 6] & (1u64 << (w & 63))) != 0 {
                                            p.lookup_dma_vertex(word_off, word)
                                        } else {
                                            None
                                        }
                                    } else {
                                        p.lookup_dma_vertex(word_off, word)
                                    };
                                    self.gpu.write_gp0_pgxp(word, vert);
                                    addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                                }
                            } else {
                                for _ in 0..total {
                                    let word = self.ram_read32(addr);
                                    self.gpu.write_gp0(word);
                                    addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                                }
                            }
                        } else {
                            for _ in 0..total {
                                let word = self.gpu.read_gpuread();
                                self.ram_write32(addr, word);
                                addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                            }
                        }
                        self.dma.channels[ch_idx].madr = addr;
                        self.dma.channels[ch_idx].bcr &= 0xFFFF;
                        self.dma.finish_channel(ch_idx);
                    }
                    _ => {
                        self.dma.finish_channel(ch_idx);
                    }
                }
            }
            // DMA3: CD-ROM -> RAM
            x if x == DmaChannel::Cdrom as usize => {
                let mut words = ch.bcr & 0xFFFF;
                if words == 0 {
                    words = 0x1_0000;
                }
                let step = ch.step();
                let mut addr = ch.madr & 0x00FF_FFFC;
                let byte_len = (words as usize) * 4;
                let start = (addr & word_mask) as usize;
                if step == 4 && start + byte_len <= ram_len {
                    self.cdrom.read_dma_slice(&mut self.ram[start..start + byte_len]);
                    self.mark_ram_dirty(start, byte_len);
                    if self.pgxp.is_some() {
                        self.pgxp_invalidate_ram_range(start, byte_len);
                    }
                } else {
                    for _ in 0..words {
                        let word = self.cdrom.read_dma_word();
                        self.ram_write32(addr, word);
                        addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                    }
                }
                self.dma.finish_channel(ch_idx);
            }
            // DMA0 (MDECin), DMA1 (MDECout), DMA4 (SPU), DMA5 (PIO)
            _ => {
                if ch_idx == DmaChannel::MdecOut as usize && !self.mdec.has_output() {
                    return;
                }
                let bs = (ch.bcr & 0xFFFF).max(1);
                let ba = (ch.bcr >> 16) & 0xFFFF;
                let words = match ch.sync_mode() {
                    0 => {
                        if (ch.bcr & 0xFFFF) == 0 {
                            0x1_0000
                        } else {
                            ch.bcr & 0xFFFF
                        }
                    }
                    1 => bs * if ba == 0 { 0x1_0000 } else { ba },
                    _ => 0,
                };
                let step = ch.step();
                let mut addr = ch.madr & 0x00FF_FFFC;
                if ch_idx == DmaChannel::MdecIn as usize && ch.from_ram() {
                    for _ in 0..words {
                        let word = self.ram_read32(addr);
                        self.mdec.write_command(word);
                        addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                    }
                } else if ch_idx == DmaChannel::MdecOut as usize && !ch.from_ram() {
                    for _ in 0..words {
                        let word = self.mdec.read_data();
                        self.ram_write32(addr, word);
                        addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                    }
                } else if ch_idx == DmaChannel::Spu as usize {
                    if self.spu_dma_done_cycle != u64::MAX {
                        return;
                    }
                    self.catch_up_spu();
                    let byte_len = (words as usize) * 4;
                    let start = (addr & word_mask) as usize;
                    if ch.from_ram() {
                        if step == 4 && start + byte_len <= ram_len {
                            self.spu.write_dma_bytes(&self.ram[start..start + byte_len]);
                            addr = addr.wrapping_add(words * 4) & 0x00FF_FFFC;
                        } else {
                            for _ in 0..words {
                                let word = self.ram_read32(addr);
                                self.spu.write_dma_word(word);
                                addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                            }
                        }
                    } else if step == 4 && start + byte_len <= ram_len {
                        self.spu.read_dma_bytes(&mut self.ram[start..start + byte_len]);
                        self.mark_ram_dirty(start, byte_len);
                        if self.pgxp.is_some() {
                            self.pgxp_invalidate_ram_range(start, byte_len);
                        }
                        addr = addr.wrapping_add(words * 4) & 0x00FF_FFFC;
                    } else {
                        for _ in 0..words {
                            let word = self.spu.read_dma_word();
                            self.ram_write32(addr, word);
                            addr = addr.wrapping_add_signed(step) & 0x00FF_FFFC;
                        }
                    }
                    if self.spu.take_irq() {
                        self.raise_irq(Irq::Spu);
                    }
                }
                if ch.sync_mode() == 1 {
                    self.dma.channels[ch_idx].madr = addr;
                    self.dma.channels[ch_idx].bcr &= 0xFFFF;
                }
                if ch_idx == DmaChannel::Spu as usize && ch.sync_mode() == 1 {
                    // Hardware DMA4 slice transfers pace at ~16 CPU cycles per 32-bit word
                    // (~4 cycles/byte), allowing CPU execution between blocks.
                    let delay = u64::from(words).saturating_mul(16).max(16);
                    self.spu_dma_done_cycle = self.current_cycle.saturating_add(delay);
                    self.recompute_next_event();
                } else {
                    self.dma.finish_channel(ch_idx);
                }

                if ch_idx == DmaChannel::MdecIn as usize
                    && self.mdec.has_output()
                    && self.dma.channel_master_enabled(DmaChannel::MdecOut as usize)
                    && self.dma.channels[DmaChannel::MdecOut as usize].enabled()
                {
                    self.run_dma(DmaChannel::MdecOut as usize);
                }
            }
        }

        if self.dma.take_irq() {
            self.raise_irq(Irq::Dma);
        }
    }

    #[cold]
    fn read_io32(&mut self, phys_addr: u32) -> u32 {
        match phys_addr {
            0x1F80_1000..=0x1F80_1023 => {
                let idx = ((phys_addr - 0x1F80_1000) >> 2) as usize;
                self.mem_ctrl.get(idx).copied().unwrap_or(0)
            }
            // SIO0 (Controllers & Memory Cards)
            0x1F80_1040 => {
                self.sio0.step_to(self.current_cycle);
                self.sio0.read_data32()
            }
            0x1F80_1044 => {
                self.sio0.step_to(self.current_cycle);
                self.sio0.read_stat()
            }
            0x1F80_1048 => {
                self.sio0.step_to(self.current_cycle);
                u32::from(self.sio0.read16(0x8)) | (u32::from(self.sio0.read16(0xA)) << 16)
            }
            0x1F80_104C => {
                self.sio0.step_to(self.current_cycle);
                u32::from(self.sio0.read16(0xE)) << 16
            }
            // SIO1 serial link basic status (TX ready)
            0x1F80_1054 => 0x0000_0005,
            0x1F80_1060 => self.ram_size,
            0x1F80_1070 => u32::from(self.i_stat),
            0x1F80_1074 => u32::from(self.i_mask),
            0x1F80_1080..=0x1F80_10FF => self.dma.read32(phys_addr - 0x1F80_1080),
            0x1F80_1100..=0x1F80_112F => {
                let val = self.timers.read32(phys_addr - 0x1F80_1100, self.current_cycle);
                let irqs = self.timers.take_irqs();
                if irqs != 0 {
                    self.i_stat |= irqs;
                }
                val
            }
            0x1F80_1800..=0x1F80_1803 => {
                self.cdrom.step_to(self.current_cycle);
                let val = u32::from(self.cdrom.read8((phys_addr & 3) as u8));
                if self.cdrom.take_irq() {
                    self.raise_irq(Irq::Cdrom);
                }
                val
            }
            0x1F80_1810 => self.gpu.read_gpuread(),
            0x1F80_1814 => self.gpu.read_gpustat(),
            0x1F80_1820 => self.mdec.read_data(),
            0x1F80_1824 => self.mdec.read_status(),
            0x1F80_1C00..=0x1F80_1FFF => {
                self.catch_up_spu();
                let off = (phys_addr - 0x1F80_1C00) as u16;
                let lo = u32::from(self.spu.read16(off));
                let hi = u32::from(self.spu.read16(off + 2));
                lo | (hi << 16)
            }
            _ => 0xFFFF_FFFF,
        }
    }

    #[cold]
    fn write_io32(&mut self, phys_addr: u32, value: u32) {
        match phys_addr {
            0x1F80_1000..=0x1F80_1023 => {
                let idx = ((phys_addr - 0x1F80_1000) >> 2) as usize;
                if let Some(slot) = self.mem_ctrl.get_mut(idx) {
                    *slot = value;
                }
            }
            0x1F80_1040 => {
                self.sio0.step_to(self.current_cycle);
                self.sio0.write_data8(value as u8);
                if self.sio0.take_irq() {
                    self.raise_irq(Irq::ControllerAndMemCard);
                }
                self.recompute_next_event();
            }
            0x1F80_1048 => {
                self.sio0.step_to(self.current_cycle);
                self.sio0.write16(0x8, value as u16);
                self.sio0.write16(0xA, (value >> 16) as u16);
                if self.sio0.take_irq() {
                    self.raise_irq(Irq::ControllerAndMemCard);
                }
                self.recompute_next_event();
            }
            0x1F80_104C => {
                self.sio0.step_to(self.current_cycle);
                self.sio0.write16(0xE, (value >> 16) as u16);
            }
            0x1F80_1060 => self.ram_size = value,
            0x1F80_1070 => self.i_stat &= value as u16,
            0x1F80_1074 => self.i_mask = (value as u16) & 0x07FF,
            0x1F80_1080..=0x1F80_10FF => {
                if let Some(ch) = self.dma.write32(phys_addr - 0x1F80_1080, value) {
                    self.run_dma(ch);
                } else {
                    if !self.dma.channels[DmaChannel::Spu as usize].enabled()
                        && self.spu_dma_done_cycle != u64::MAX
                    {
                        self.spu_dma_done_cycle = u64::MAX;
                        self.recompute_next_event();
                    }
                    if self.dma.take_irq() {
                        self.raise_irq(Irq::Dma);
                    }
                }
            }
            0x1F80_1100..=0x1F80_112F => {
                self.timers.write32(phys_addr - 0x1F80_1100, value, self.current_cycle);
                let irqs = self.timers.take_irqs();
                if irqs != 0 {
                    self.i_stat |= irqs;
                }
                self.recompute_next_event();
            }
            0x1F80_1800..=0x1F80_1803 => {
                self.cdrom.step_to(self.current_cycle);
                self.cdrom.write8((phys_addr & 3) as u8, value as u8);
                if self.cdrom.take_irq() {
                    self.raise_irq(Irq::Cdrom);
                }
                self.recompute_next_event();
            }
            0x1F80_1810 => {
                if let Some(pgxp) = self.pgxp.as_mut() {
                    let vert = pgxp.lookup_direct_gp0(value);
                    self.gpu.write_gp0_pgxp(value, vert);
                } else {
                    self.gpu.write_gp0(value);
                }
            }
            0x1F80_1814 => {
                self.gpu.write_gp1(value);
                self.timers.set_dotclock_div(self.gpu.dotclock_div());
            }
            0x1F80_1820 => self.mdec.write_command(value),
            0x1F80_1824 => self.mdec.write_control(value),
            0x1F80_1C00..=0x1F80_1FFF => {
                self.catch_up_spu();
                let off = (phys_addr - 0x1F80_1C00) as u16;
                self.spu.write16(off, value as u16);
                self.spu.write16(off + 2, (value >> 16) as u16);
                if self.spu.take_irq() {
                    self.raise_irq(Irq::Spu);
                }
            }
            // DEV8 DUART TX debug output (`0x1F80_2023`) or POST (`0x1F80_2041`)
            0x1F80_2023 => self.kernel.tty.push(value as u8),
            _ => {}
        }
    }
    #[cold]
    #[inline(never)]
    fn fetch32_slow(&mut self, phys_addr: u32) -> u32 {
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys_addr) {
            let idx = (phys_addr & 0x0007_FFFC) as usize;
            let rom = self.bios.rom();
            return u32::from_le_bytes([rom[idx], rom[idx + 1], rom[idx + 2], rom[idx + 3]]);
        }
        self.read_io32(phys_addr)
    }

    #[cold]
    #[inline(never)]
    fn read8_slow(&mut self, phys_addr: u32) -> u8 {
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys_addr) {
            let off = phys_addr & 0x0007_FFFF;
            if self.watch_bios_reads {
                self.watched_bios_reads.push(off);
            }
            return self.bios.rom()[off as usize];
        }
        if phys_addr == 0x1F80_1040 {
            self.sio0.step_to(self.current_cycle);
            return self.sio0.read_data8();
        }
        if (0x1F80_1800..=0x1F80_1803).contains(&phys_addr) {
            self.cdrom.step_to(self.current_cycle);
            let val = self.cdrom.read8((phys_addr & 3) as u8);
            if self.cdrom.take_irq() {
                self.raise_irq(Irq::Cdrom);
            }
            return val;
        }
        let word = self.read_io32(phys_addr & !3);
        (word >> ((phys_addr & 3) * 8)) as u8
    }

    #[cold]
    #[inline(never)]
    fn read16_slow(&mut self, phys_addr: u32) -> u16 {
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys_addr) {
            let off = phys_addr & 0x0007_FFFE;
            if self.watch_bios_reads {
                self.watched_bios_reads.push(off);
                self.watched_bios_reads.push(off + 1);
            }
            let idx = off as usize;
            let rom = self.bios.rom();
            return u16::from_le_bytes([rom[idx], rom[idx + 1]]);
        }
        if (0x1F80_1040..=0x1F80_104E).contains(&phys_addr) {
            self.sio0.step_to(self.current_cycle);
            return self.sio0.read16(phys_addr - 0x1F80_1040);
        }
        if phys_addr == 0x1F80_1802 {
            self.cdrom.step_to(self.current_cycle);
            return self.cdrom.read_data16();
        }
        if (0x1F80_1C00..=0x1F80_1FFF).contains(&phys_addr) {
            self.catch_up_spu();
            return self.spu.read16((phys_addr - 0x1F80_1C00) as u16);
        }
        let word = self.read_io32(phys_addr & !3);
        (word >> ((phys_addr & 2) * 8)) as u16
    }

    #[cold]
    #[inline(never)]
    fn read32_slow(&mut self, phys_addr: u32) -> u32 {
        if (0x1FC0_0000..0x1FC8_0000).contains(&phys_addr) {
            let off = phys_addr & 0x0007_FFFC;
            if self.watch_bios_reads {
                for b in 0..4 {
                    self.watched_bios_reads.push(off + b);
                }
            }
            let idx = off as usize;
            let rom = self.bios.rom();
            return u32::from_le_bytes([rom[idx], rom[idx + 1], rom[idx + 2], rom[idx + 3]]);
        }
        self.read_io32(phys_addr)
    }

    /// The bits of the register at `aligned` that a byte or halfword write to another
    /// part of it carries over. `DICR`'s flags are cleared by writing 1, so a narrow write
    /// that does not cover them must not write them back.
    #[inline]
    const fn narrow_write_keep_mask(aligned: u32) -> u32 {
        if aligned == 0x1F80_10F4 { 0x00FF_FFFF } else { 0xFFFF_FFFF }
    }

    #[cold]
    #[inline(never)]
    fn write8_slow(&mut self, phys_addr: u32, value: u8) {
        if phys_addr == 0x1F80_1040 {
            self.sio0.step_to(self.current_cycle);
            self.sio0.write_data8(value);
            if self.sio0.take_irq() {
                self.raise_irq(Irq::ControllerAndMemCard);
            }
            self.recompute_next_event();
            return;
        }
        if (0x1F80_1800..=0x1F80_1803).contains(&phys_addr) {
            self.cdrom.step_to(self.current_cycle);
            self.cdrom.write8((phys_addr & 3) as u8, value);
            if self.cdrom.take_irq() {
                self.raise_irq(Irq::Cdrom);
            }
            self.recompute_next_event();
            return;
        }
        if phys_addr == 0x1F80_2023 {
            self.kernel.tty.push(value);
            return;
        }
        // Hardware places full 32-bit value or shifts byte into aligned IO port.
        let shift = (phys_addr & 3) * 8;
        let aligned = phys_addr & !3;
        let cur = self.read_io32(aligned) & Self::narrow_write_keep_mask(aligned);
        let merged = (cur & !(0xFF << shift)) | (u32::from(value) << shift);
        self.write_io32(aligned, merged);
    }

    #[cold]
    #[inline(never)]
    fn write16_slow(&mut self, phys_addr: u32, value: u16) {
        if (0x1F80_1040..=0x1F80_104E).contains(&phys_addr) {
            self.sio0.step_to(self.current_cycle);
            self.sio0.write16(phys_addr - 0x1F80_1040, value);
            if self.sio0.take_irq() {
                self.raise_irq(Irq::ControllerAndMemCard);
            }
            self.recompute_next_event();
            return;
        }
        if (0x1F80_1C00..=0x1F80_1FFF).contains(&phys_addr) {
            self.catch_up_spu();
            self.spu.write16((phys_addr - 0x1F80_1C00) as u16, value);
            if self.spu.take_irq() {
                self.raise_irq(Irq::Spu);
            }
            return;
        }
        let aligned = phys_addr & !3;
        if aligned == 0x1F80_1070
            || aligned == 0x1F80_1074
            || (0x1F80_1100..=0x1F80_112F).contains(&aligned)
        {
            self.write_io32(aligned, u32::from(value));
            return;
        }
        let shift = (phys_addr & 2) * 8;
        let cur = self.read_io32(aligned) & Self::narrow_write_keep_mask(aligned);
        let merged = (cur & !(0xFFFF << shift)) | (u32::from(value) << shift);
        self.write_io32(aligned, merged);
    }
}

impl Bus for BusState {
    #[inline(always)]
    fn ram_mask(&self) -> u32 {
        self.ram_mask
    }

    #[inline(always)]
    fn fetch32(&mut self, phys_addr: u32) -> u32 {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask & !3) as usize;
            return u32::from_le_bytes([
                self.ram[idx],
                self.ram[idx + 1],
                self.ram[idx + 2],
                self.ram[idx + 3],
            ]);
        }
        self.fetch32_slow(phys_addr)
    }

    #[inline(always)]
    fn fetch_line4(&mut self, base_addr: u32) -> [u32; 4] {
        if base_addr < 0x0080_0000 {
            let idx = (base_addr & self.ram_mask & !0xF) as usize;
            let s = &self.ram[idx..idx + 16];
            return [
                u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
                u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
                u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
            ];
        }
        if (0x1FC0_0000..0x1FC8_0000).contains(&base_addr) {
            let idx = (base_addr & 0x0007_FFF0) as usize;
            let s = &self.bios.rom()[idx..idx + 16];
            return [
                u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
                u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
                u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
            ];
        }
        [
            self.fetch32_slow(base_addr),
            self.fetch32_slow(base_addr + 4),
            self.fetch32_slow(base_addr + 8),
            self.fetch32_slow(base_addr + 12),
        ]
    }

    #[inline(always)]
    fn ram_read8(&mut self, phys_addr: u32) -> u8 {
        self.ram[(phys_addr & self.ram_mask) as usize]
    }

    #[inline(always)]
    fn ram_read16(&mut self, phys_addr: u32) -> u16 {
        let idx = (phys_addr & self.ram_mask & !1) as usize;
        u16::from_le_bytes([self.ram[idx], self.ram[idx + 1]])
    }

    #[inline(always)]
    fn ram_read32(&mut self, phys_addr: u32) -> u32 {
        let idx = (phys_addr & self.ram_mask & !3) as usize;
        u32::from_le_bytes([self.ram[idx], self.ram[idx + 1], self.ram[idx + 2], self.ram[idx + 3]])
    }

    #[inline(always)]
    fn ram_write8(&mut self, phys_addr: u32, value: u8) {
        let idx = (phys_addr & self.ram_mask) as usize;
        self.ram[idx] = value;
        let page = idx >> 12;
        self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
        self.jit_dirty_pages_any = true;
        if self.pgxp.is_some() {
            self.pgxp_invalidate_ram(idx);
        }
    }

    #[inline(always)]
    fn ram_write16(&mut self, phys_addr: u32, value: u16) {
        let idx = (phys_addr & self.ram_mask & !1) as usize;
        let b = value.to_le_bytes();
        self.ram[idx] = b[0];
        self.ram[idx + 1] = b[1];
        let page = idx >> 12;
        self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
        self.jit_dirty_pages_any = true;
        if self.pgxp.is_some() && !self.pgxp_needs_cpu() {
            self.pgxp_invalidate_ram(idx);
        }
    }

    #[inline(always)]
    fn ram_write32(&mut self, phys_addr: u32, value: u32) {
        let idx = (phys_addr & self.ram_mask & !3) as usize;
        let b = value.to_le_bytes();
        self.ram[idx] = b[0];
        self.ram[idx + 1] = b[1];
        self.ram[idx + 2] = b[2];
        self.ram[idx + 3] = b[3];
        let page = idx >> 12;
        self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
        self.jit_dirty_pages_any = true;
        if self.pgxp.is_some() {
            self.pgxp_invalidate_ram(idx);
        }
    }

    #[inline(always)]
    fn scratchpad_read8(&mut self, phys_addr: u32) -> u8 {
        self.scratchpad[(phys_addr & 0x3FF) as usize]
    }

    #[inline(always)]
    fn scratchpad_read16(&mut self, phys_addr: u32) -> u16 {
        let idx = (phys_addr & 0x3FE) as usize;
        u16::from_le_bytes([self.scratchpad[idx], self.scratchpad[idx + 1]])
    }

    #[inline(always)]
    fn scratchpad_read32(&mut self, phys_addr: u32) -> u32 {
        let idx = (phys_addr & 0x3FC) as usize;
        u32::from_le_bytes([
            self.scratchpad[idx],
            self.scratchpad[idx + 1],
            self.scratchpad[idx + 2],
            self.scratchpad[idx + 3],
        ])
    }

    #[inline(always)]
    fn scratchpad_write8(&mut self, phys_addr: u32, value: u8) {
        let idx = (phys_addr & 0x3FF) as usize;
        self.scratchpad[idx] = value;
        if self.pgxp.is_some() {
            self.pgxp_invalidate_scratchpad(idx);
        }
    }

    #[inline(always)]
    fn scratchpad_write16(&mut self, phys_addr: u32, value: u16) {
        let idx = (phys_addr & 0x3FE) as usize;
        let b = value.to_le_bytes();
        self.scratchpad[idx] = b[0];
        self.scratchpad[idx + 1] = b[1];
        if self.pgxp.is_some() && !self.pgxp_needs_cpu() {
            self.pgxp_invalidate_scratchpad(idx);
        }
    }

    #[inline(always)]
    fn scratchpad_write32(&mut self, phys_addr: u32, value: u32) {
        let idx = (phys_addr & 0x3FC) as usize;
        let b = value.to_le_bytes();
        self.scratchpad[idx] = b[0];
        self.scratchpad[idx + 1] = b[1];
        self.scratchpad[idx + 2] = b[2];
        self.scratchpad[idx + 3] = b[3];
        if self.pgxp.is_some() {
            self.pgxp_invalidate_scratchpad(idx);
        }
    }

    #[inline(always)]
    fn read8(&mut self, phys_addr: u32) -> u8 {
        if phys_addr < 0x0080_0000 {
            return self.ram[(phys_addr & self.ram_mask) as usize];
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            return self.scratchpad[(phys_addr & 0x3FF) as usize];
        }
        self.read8_slow(phys_addr)
    }

    #[inline(always)]
    fn read16(&mut self, phys_addr: u32) -> u16 {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask & !1) as usize;
            return u16::from_le_bytes([self.ram[idx], self.ram[idx + 1]]);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            let idx = (phys_addr & 0x3FE) as usize;
            return u16::from_le_bytes([self.scratchpad[idx], self.scratchpad[idx + 1]]);
        }
        self.read16_slow(phys_addr)
    }

    #[inline(always)]
    fn read32(&mut self, phys_addr: u32) -> u32 {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask & !3) as usize;
            return u32::from_le_bytes([
                self.ram[idx],
                self.ram[idx + 1],
                self.ram[idx + 2],
                self.ram[idx + 3],
            ]);
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            let idx = (phys_addr & 0x3FC) as usize;
            return u32::from_le_bytes([
                self.scratchpad[idx],
                self.scratchpad[idx + 1],
                self.scratchpad[idx + 2],
                self.scratchpad[idx + 3],
            ]);
        }
        self.read32_slow(phys_addr)
    }

    #[inline(always)]
    fn write8(&mut self, phys_addr: u32, value: u8) {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask) as usize;
            self.ram[idx] = value;
            let page = idx >> 12;
            self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
            self.jit_dirty_pages_any = true;
            if self.pgxp.is_some() {
                self.pgxp_invalidate_ram(idx);
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            let idx = (phys_addr & 0x3FF) as usize;
            self.scratchpad[idx] = value;
            if self.pgxp.is_some() {
                self.pgxp_invalidate_scratchpad(idx);
            }
            return;
        }
        self.write8_slow(phys_addr, value);
    }

    #[inline(always)]
    fn write16(&mut self, phys_addr: u32, value: u16) {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask & !1) as usize;
            let [b0, b1] = value.to_le_bytes();
            self.ram[idx] = b0;
            self.ram[idx + 1] = b1;
            let page = idx >> 12;
            self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
            self.jit_dirty_pages_any = true;
            if self.pgxp.is_some() && !self.pgxp_needs_cpu() {
                self.pgxp_invalidate_ram(idx);
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            let idx = (phys_addr & 0x3FE) as usize;
            let [b0, b1] = value.to_le_bytes();
            self.scratchpad[idx] = b0;
            self.scratchpad[idx + 1] = b1;
            if self.pgxp.is_some() && !self.pgxp_needs_cpu() {
                self.pgxp_invalidate_scratchpad(idx);
            }
            return;
        }
        self.write16_slow(phys_addr, value);
    }

    #[inline(always)]
    fn write32(&mut self, phys_addr: u32, value: u32) {
        if phys_addr < 0x0080_0000 {
            let idx = (phys_addr & self.ram_mask & !3) as usize;
            let [b0, b1, b2, b3] = value.to_le_bytes();
            self.ram[idx] = b0;
            self.ram[idx + 1] = b1;
            self.ram[idx + 2] = b2;
            self.ram[idx + 3] = b3;
            let page = idx >> 12;
            self.jit_dirty_pages[page >> 6] |= 1u64 << (page & 63);
            self.jit_dirty_pages_any = true;
            if self.pgxp.is_some() {
                self.pgxp_invalidate_ram(idx);
            }
            return;
        }
        if (0x1F80_0000..0x1F80_0400).contains(&phys_addr) {
            let idx = (phys_addr & 0x3FC) as usize;
            let [b0, b1, b2, b3] = value.to_le_bytes();
            self.scratchpad[idx] = b0;
            self.scratchpad[idx + 1] = b1;
            self.scratchpad[idx + 2] = b2;
            self.scratchpad[idx + 3] = b3;
            if self.pgxp.is_some() {
                self.pgxp_invalidate_scratchpad(idx);
            }
            return;
        }
        self.write_io32(phys_addr, value);
    }

    #[inline(always)]
    fn irq_pending(&self) -> bool {
        (self.i_stat & self.i_mask) != 0
    }

    #[inline(always)]
    fn next_event(&self) -> u64 {
        self.next_event_cycle
    }

    #[inline(always)]
    fn set_cycle(&mut self, cycle: u64) {
        self.current_cycle = cycle;
    }

    #[inline(always)]
    fn cop2_read_data(&mut self, reg: u8) -> u32 {
        self.gte.read_data(reg)
    }

    #[inline(always)]
    fn cop2_write_data(&mut self, reg: u8, value: u32) {
        self.gte.write_data(reg, value);
    }

    #[inline(always)]
    fn cop2_read_ctrl(&mut self, reg: u8) -> u32 {
        self.gte.read_ctrl(reg)
    }

    #[inline(always)]
    fn cop2_write_ctrl(&mut self, reg: u8, value: u32) {
        self.gte.write_ctrl(reg, value);
    }

    #[inline(always)]
    fn cop2_command(&mut self, opcode: u32) -> u32 {
        if let Some(pgxp) = self.pgxp.as_deref_mut() {
            self.gte.execute_with_hook(opcode, pgxp)
        } else {
            self.gte.execute(opcode)
        }
    }

    #[inline(always)]
    fn cpu_shadow_tracking_enabled(&self) -> bool {
        self.pgxp_needs_cpu()
    }

    #[inline(always)]
    fn on_cop2_mtc2(&mut self, gte_reg: u8, value: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_mtc2(gte_reg, value);
        }
    }

    #[inline(always)]
    fn on_cop2_swc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_swc2(gte_reg, phys_addr, value);
        }
    }

    #[inline(always)]
    fn on_cop2_lwc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_lwc2(gte_reg, phys_addr, value);
        }
    }

    #[inline(always)]
    fn on_cpu_commit_load_delay(&mut self, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_commit_load_delay(pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_move(&mut self, dst: u8, src: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_move(dst, src, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_sll(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_sll(dst, src, shamt, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_sra(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_sra(dst, src, shamt, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_srl(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_srl(dst, src, shamt, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_flag_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_flag_op(dst, src_a, src_b, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_add_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_add_op(dst, src_a, src_b, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_gpr_invalidate(&mut self, dst: u8, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_gpr_invalidate(dst, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_mfc2(&mut self, dst: u8, gte_reg: u8, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_mfc2(dst, gte_reg, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_mtc2(&mut self, src: u8, gte_reg: u8, val: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_mtc2(src, gte_reg, val);
        }
    }

    #[inline(always)]
    fn on_cpu_lw(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_lw(dst, phys_addr, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_lh(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_lh(dst, phys_addr, val, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_load_invalidate(&mut self, dst: u8, pending_reg: u8) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_load_invalidate(dst, pending_reg);
        }
    }

    #[inline(always)]
    fn on_cpu_sw(&mut self, src: u8, phys_addr: u32, val: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_sw(src, phys_addr, val);
        }
    }

    #[inline(always)]
    fn on_cpu_sh(&mut self, src: u8, phys_addr: u32, val: u32) {
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.on_cpu_sh(src, phys_addr, val);
        }
    }

    fn on_bios_trap(&mut self, cpu: &mut Cpu, code: u32) -> bool {
        if self.bios.traps_enabled() && (code & 0xF_0000) == ps1_bios::rom::TRAP_MAGIC_MASK {
            let bios = &mut self.bios;
            let mut view = BusHostView {
                cpu,
                ram: &mut self.ram,
                scratchpad: &mut self.scratchpad,
                gpu: &mut self.gpu,
                spu: &mut self.spu,
                cdrom: &mut self.cdrom,
                dma: &mut self.dma,
                sio0: &mut self.sio0,
                timers: &mut self.timers,
                i_stat: &mut self.i_stat,
                i_mask: &mut self.i_mask,
                ram_size: &mut self.ram_size,
                current_cycle: self.current_cycle,
                tty: &mut self.kernel.tty,
                events_dirty: false,
                jit_dirty_pages: &mut self.jit_dirty_pages,
                jit_dirty_pages_any: &mut self.jit_dirty_pages_any,
                jit_dirty_ranges: &mut self.jit_dirty_ranges,
                jit_dirty_range_count: &mut self.jit_dirty_range_count,
                jit_flush_all: &mut self.jit_flush_all,
                pgxp: &mut self.pgxp,
            };
            let pre_a0 = view.cpu.regs[4];
            let handled = bios.handle_trap(&mut view, code);
            let dirty = view.events_dirty;
            if let Some(pgxp) = self.pgxp.as_mut() {
                if code == ps1_bios::rom::TRAP_EXC_RFE
                    || (code == ps1_bios::rom::TRAP_EXC_ENTER
                        && (cpu.regs[29] == ps1_bios::rom::KERNEL_EXC_STACK || pre_a0 == 3))
                {
                    pgxp.clear_gpr_shadows();
                } else if code == ps1_bios::rom::TRAP_EXC_ENTER {
                    pgxp.on_cpu_gpr_invalidate(2, 0);
                    pgxp.on_cpu_gpr_invalidate(26, 0);
                }
            }
            if dirty {
                self.recompute_next_event();
            }
            return handled;
        }
        handle_sideload_trap(cpu, &mut self.ram, &mut self.kernel, &mut self.i_stat, code)
    }
}

/// Zero-allocation borrow view splitting `self.bios` from the rest of [`BusState`]
/// so `ps1-bios` service handlers can access hardware via [`BiosHost`].
struct BusHostView<'a> {
    cpu: &'a mut Cpu,
    ram: &'a mut [u8],
    scratchpad: &'a mut [u8; SCRATCHPAD_BYTES],
    gpu: &'a mut Gpu,
    spu: &'a mut Spu,
    cdrom: &'a mut Cdrom,
    dma: &'a mut Dma,
    sio0: &'a mut Sio0,
    timers: &'a mut Timers,
    i_stat: &'a mut u16,
    i_mask: &'a mut u16,
    ram_size: &'a mut u32,
    current_cycle: u64,
    tty: &'a mut Vec<u8>,
    events_dirty: bool,
    jit_dirty_pages: &'a mut [u64; 32],
    jit_dirty_pages_any: &'a mut bool,
    jit_dirty_ranges: &'a mut [(u32, u32); 16],
    jit_dirty_range_count: &'a mut u8,
    jit_flush_all: &'a mut bool,
    pgxp: &'a mut Option<Box<dyn PgxpBusHook>>,
}

impl BiosHost for BusHostView<'_> {
    #[inline]
    fn regs(&self) -> &[u32; 32] {
        &self.cpu.regs
    }

    #[inline]
    fn regs_mut(&mut self) -> &mut [u32; 32] {
        &mut self.cpu.regs
    }

    #[inline]
    fn hi_lo(&self) -> (u32, u32) {
        (self.cpu.hi, self.cpu.lo)
    }

    #[inline]
    fn set_hi_lo(&mut self, hi: u32, lo: u32) {
        self.cpu.hi = hi;
        self.cpu.lo = lo;
    }

    #[inline]
    fn pc(&self) -> u32 {
        self.cpu.pc
    }

    #[inline]
    fn set_pc(&mut self, pc: u32) {
        self.cpu.set_pc(pc);
    }

    #[inline]
    fn sr(&self) -> u32 {
        self.cpu.cop0.sr
    }

    #[inline]
    fn set_sr(&mut self, sr: u32) {
        self.cpu.cop0.sr = sr;
    }

    #[inline]
    fn cause(&self) -> u32 {
        self.cpu.cop0.cause
    }

    #[inline]
    fn epc(&self) -> u32 {
        self.cpu.cop0.epc
    }

    #[inline]
    fn set_epc(&mut self, epc: u32) {
        self.cpu.cop0.epc = epc;
    }

    fn flush_icache(&mut self) {
        self.cpu.icache.flush_l1();
        self.cpu.icache.control = 0x0001_E988;
        *self.jit_flush_all = true;
    }

    #[inline]
    fn ram(&self) -> &[u8] {
        self.ram
    }

    #[inline]
    fn ram_mut(&mut self) -> &mut [u8] {
        self.ram
    }

    #[inline]
    fn mark_ram_dirty(&mut self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        if let Some(pgxp) = self.pgxp.as_mut() {
            pgxp.invalidate_ram_range(start, len);
        }
        let ram_len = self.ram.len();
        let ram_mask = ram_len - 1;
        let s = (start & ram_mask) as u32;
        let l = len.min(ram_len) as u32;
        let count = *self.jit_dirty_range_count as usize;
        if count < self.jit_dirty_ranges.len() {
            self.jit_dirty_ranges[count] = (s, l);
            *self.jit_dirty_range_count = (count + 1) as u8;
            return;
        }
        let total_pages = ram_len >> 12;
        let first = (s as usize) >> 12;
        let last = ((start + len - 1) & ram_mask) >> 12;
        *self.jit_dirty_pages_any = true;
        if first <= last {
            for p in first..=last {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        } else {
            for p in first..total_pages {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
            for p in 0..=last {
                self.jit_dirty_pages[p >> 6] |= 1u64 << (p & 63);
            }
        }
    }

    #[inline]
    fn scratchpad(&self) -> &[u8] {
        &self.scratchpad[..]
    }

    #[inline]
    fn scratchpad_mut(&mut self) -> &mut [u8] {
        &mut self.scratchpad[..]
    }

    #[inline]
    fn i_stat(&self) -> u16 {
        *self.i_stat
    }

    #[inline]
    fn set_i_stat(&mut self, val: u16) {
        *self.i_stat = val;
    }

    #[inline]
    fn i_mask(&self) -> u16 {
        *self.i_mask
    }

    #[inline]
    fn set_i_mask(&mut self, val: u16) {
        *self.i_mask = val & 0x07FF;
    }

    fn io_read32(&mut self, phys_addr: u32) -> u32 {
        match phys_addr {
            0x1F80_1060 => *self.ram_size,
            0x1F80_1070 => u32::from(*self.i_stat),
            0x1F80_1074 => u32::from(*self.i_mask),
            0x1F80_1080..=0x1F80_10FF => self.dma.read32(phys_addr - 0x1F80_1080),
            0x1F80_1100..=0x1F80_112F => {
                self.timers.read32(phys_addr - 0x1F80_1100, self.current_cycle)
            }
            0x1F80_1810 => self.gpu.read_gpuread(),
            0x1F80_1814 => self.gpu.read_gpustat(),
            0x1F80_1C00..=0x1F80_1FFF => {
                let off = (phys_addr - 0x1F80_1C00) as u16;
                u32::from(self.spu.read16(off)) | (u32::from(self.spu.read16(off + 2)) << 16)
            }
            _ => 0,
        }
    }

    fn io_write32(&mut self, phys_addr: u32, val: u32) {
        match phys_addr {
            0x1F80_1060 => *self.ram_size = val,
            0x1F80_1070 => *self.i_stat &= val as u16,
            0x1F80_1074 => *self.i_mask = (val as u16) & 0x07FF,
            0x1F80_1080..=0x1F80_10FF => {
                if let Some(ch_idx) = self.dma.write32(phys_addr - 0x1F80_1080, val) {
                    // Handle GPU linked-list DMA2 invoked via A(4Bh) send_gpu_linked_list.
                    if ch_idx == DmaChannel::Gpu as usize
                        && self.dma.channels[ch_idx].sync_mode() == 2
                    {
                        let ram_len = self.ram.len();
                        let word_mask = ((ram_len - 1) as u32) & !3;
                        let mut addr = self.dma.channels[ch_idx].madr & 0x00FF_FFFC;
                        for _ in 0..65_536 {
                            if addr >= 0x0080_0000 {
                                self.dma.signal_bus_error(ch_idx);
                                break;
                            }
                            let idx = (addr & word_mask) as usize;
                            let header =
                                u32::from_le_bytes(self.ram[idx..idx + 4].try_into().unwrap());
                            let count = (header >> 24) as usize;
                            if count > 0 {
                                if let Some(pgxp) = self.pgxp.as_deref() {
                                    let mut cur = addr;
                                    for _ in 0..count {
                                        cur = cur.wrapping_add(4) & word_mask;
                                        let widx = cur as usize;
                                        let w = u32::from_le_bytes(
                                            self.ram[widx..widx + 4].try_into().unwrap(),
                                        );
                                        let vert = pgxp.lookup_dma_vertex(widx, w);
                                        self.gpu.write_gp0_pgxp(w, vert);
                                    }
                                } else {
                                    let start = (addr.wrapping_add(4) & word_mask) as usize;
                                    let byte_len = count * 4;
                                    if start + byte_len <= ram_len {
                                        self.gpu
                                            .write_gp0_bytes(&self.ram[start..start + byte_len]);
                                    } else {
                                        let mut cur = addr;
                                        for _ in 0..count {
                                            cur = cur.wrapping_add(4) & word_mask;
                                            let widx = cur as usize;
                                            let w = u32::from_le_bytes(
                                                self.ram[widx..widx + 4].try_into().unwrap(),
                                            );
                                            self.gpu.write_gp0(w);
                                        }
                                    }
                                }
                            }
                            let next = header & 0x00FF_FFFF;
                            self.dma.channels[ch_idx].madr = next;
                            if (next & 0x0080_0000) != 0 {
                                self.dma.finish_channel(ch_idx);
                                break;
                            }
                            addr = next & 0x00FF_FFFC;
                        }
                    } else {
                        self.dma.finish_channel(ch_idx);
                    }
                    if self.dma.take_irq() {
                        *self.i_stat |= Irq::Dma.mask();
                    }
                }
            }
            0x1F80_1100..=0x1F80_112F => {
                self.timers.write32(phys_addr - 0x1F80_1100, val, self.current_cycle);
                self.events_dirty = true;
            }
            0x1F80_1800..=0x1F80_1803 => {
                self.cdrom.step_to(self.current_cycle);
                self.cdrom.write8((phys_addr & 3) as u8, val as u8);
                self.events_dirty = true;
            }
            0x1F80_1810 => {
                if let Some(pgxp) = self.pgxp.as_mut() {
                    let vert = pgxp.lookup_direct_gp0(val);
                    self.gpu.write_gp0_pgxp(val, vert);
                } else {
                    self.gpu.write_gp0(val);
                }
            }
            0x1F80_1814 => {
                self.gpu.write_gp1(val);
                self.timers.set_dotclock_div(self.gpu.dotclock_div());
                self.events_dirty = true;
            }
            0x1F80_1C00..=0x1F80_1FFF => {
                let off = (phys_addr - 0x1F80_1C00) as u16;
                self.spu.write16(off, val as u16);
                self.spu.write16(off + 2, (val >> 16) as u16);
            }
            _ => {}
        }
    }

    fn io_read16(&mut self, phys_addr: u32) -> u16 {
        if (0x1F80_1C00..=0x1F80_1FFF).contains(&phys_addr) {
            self.spu.read16((phys_addr - 0x1F80_1C00) as u16)
        } else {
            self.io_read32(phys_addr & !3) as u16
        }
    }

    fn io_write16(&mut self, phys_addr: u32, val: u16) {
        if (0x1F80_1C00..=0x1F80_1FFF).contains(&phys_addr) {
            self.spu.write16((phys_addr - 0x1F80_1C00) as u16, val);
        } else {
            self.io_write32(phys_addr & !3, u32::from(val));
        }
    }

    #[inline]
    fn cdrom_has_disc(&self) -> bool {
        self.cdrom.has_disc()
    }

    #[inline]
    fn cdrom_read_raw_sector(&mut self, lba: u32, buf: &mut [u8; 2352]) -> bool {
        self.cdrom.read_raw_sector(lba, buf)
    }

    fn cdrom_settle(&mut self) {
        self.cdrom.settle();
    }

    fn pad_poll(&self, port: usize) -> Option<(u8, u16, [u8; 4])> {
        let pad = self.sio0.controllers.get(port)?;
        if pad.kind == ControllerKind::None {
            return None;
        }
        let id_lo =
            if pad.kind == ControllerKind::DualShock && pad.analog_mode { 0x73 } else { 0x41 };
        Some((id_lo, pad.buttons, pad.axes))
    }

    fn memcard_present(&self, port: usize) -> bool {
        self.sio0.memcards.get(port).is_some_and(Option::is_some)
    }

    fn memcard_is_fresh(&self, port: usize) -> bool {
        self.sio0
            .memcards
            .get(port)
            .and_then(Option::as_ref)
            .is_some_and(|mc| (mc.flag & 0x08) != 0)
    }

    fn memcard_clear_fresh(&mut self, port: usize) {
        if let Some(Some(mc)) = self.sio0.memcards.get_mut(port) {
            mc.flag &= !0x08;
        }
    }

    fn memcard_read_frame(&self, port: usize, frame: usize, dst: &mut [u8; 128]) -> bool {
        let Some(Some(mc)) = self.sio0.memcards.get(port) else {
            return false;
        };
        let off = frame * 128;
        if off + 128 > mc.data.len() {
            return false;
        }
        dst.copy_from_slice(&mc.data[off..off + 128]);
        true
    }

    fn memcard_write_frame(&mut self, port: usize, frame: usize, src: &[u8; 128]) -> bool {
        let Some(Some(mc)) = self.sio0.memcards.get_mut(port) else {
            return false;
        };
        let off = frame * 128;
        if off + 128 > mc.data.len() {
            return false;
        }
        mc.data[off..off + 128].copy_from_slice(src);
        mc.flag &= !0x08;
        mc.dirty = true;
        true
    }

    #[inline]
    fn tty_write(&mut self, byte: u8) {
        self.tty.push(byte);
    }
}
