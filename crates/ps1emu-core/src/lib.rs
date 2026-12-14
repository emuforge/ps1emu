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
pub use ps1_mdec::YuvToRgbHook;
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

forge_state::state_enum!(Region { Ntsc, Pal });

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

forge_state::state_struct!(PowerOn { ram_fill, seed });

/// External native CPU execution backend (such as `ps1-r3000-jit`) attached to [`System`].
///
/// When `None`, [`System`] executes the pure-Rust [`ps1_r3000::Cpu`] interpreter with zero
/// dispatch overhead.
pub trait CpuRunner: Send {
    /// Execute instructions on `cpu` against `bus` until `cpu.cycles >= target_cycle.min(bus.next_event())`
    /// or an event requires returning to the scheduler.
    fn run_until(&mut self, cpu: &mut Cpu, bus: &mut BusState, target_cycle: u64);

    /// Invalidate all compiled code (called on `reset`, `load_state`, or EXE sideload).
    fn invalidate_all(&mut self);

    /// Optional human-readable diagnostic summary for developer tooling.
    fn debug_summary(&self) -> Option<String> {
        None
    }
}

/// Complete PlayStation hardware instance.
pub struct System {
    /// MIPS R3000A CPU.
    pub cpu: Cpu,
    /// System bus owning RAM, scratchpad, GTE, GPU, SPU, CD-ROM, MDEC, DMA, Timers, and BIOS.
    pub bus: BusState,
    /// Optional native CPU execution backend (not serialized; zero cost when `None`).
    cpu_runner: Option<Box<dyn CpuRunner>>,
}

impl Default for System {
    fn default() -> Self {
        Self::new(Region::Ntsc, PowerOn::default())
    }
}

impl System {
    /// Allocate and reset a PlayStation console instance.
    pub fn new(region: Region, power_on: PowerOn) -> Self {
        Self { cpu: Cpu::new(), bus: BusState::new(region, power_on), cpu_runner: None }
    }

    /// Attach or detach a native [`CpuRunner`] (such as `ps1-r3000-jit`).
    pub fn set_cpu_runner(&mut self, runner: Option<Box<dyn CpuRunner>>) {
        if runner.is_none() {
            self.cpu.icache.sync_decoded_if_dirty();
        }
        self.cpu_runner = runner;
        self.bus.mark_jit_flush_all();
    }

    /// Returns `true` when an external native CPU runner (JIT) is attached.
    #[must_use]
    #[inline]
    pub fn has_cpu_runner(&self) -> bool {
        self.cpu_runner.is_some()
    }

    /// Optional diagnostic summary from an attached native CPU runner.
    #[must_use]
    pub fn cpu_runner_summary(&self) -> Option<String> {
        self.cpu_runner.as_deref().and_then(CpuRunner::debug_summary)
    }

    /// Reset all subsystems back to power-on state without reallocating buffers.
    pub fn reset(&mut self) {
        self.cpu.reset();
        self.bus.reset();
        if let Some(runner) = self.cpu_runner.as_mut() {
            runner.invalidate_all();
        }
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
            if let Some(runner) = self.cpu_runner.as_mut() {
                runner.run_until(&mut self.cpu, &mut self.bus, target);
            } else {
                self.cpu.run_until(&mut self.bus, target);
            }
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
            if let Some(runner) = self.cpu_runner.as_mut() {
                runner.run_until(&mut self.cpu, &mut self.bus, deadline);
            } else {
                self.cpu.run_until(&mut self.bus, deadline);
            }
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

    /// Execute one CPU instruction and service any due peripheral events.
    /// Returns `true` if the CPU entered a hardware exception vector (`0x8000_0080` or `0xBFC0_0180`).
    pub fn step_instruction(&mut self) -> bool {
        self.cpu.icache.sync_line_if_dirty(self.cpu.pc & 0x7FFF_FFFF);
        let prev_pc = self.cpu.pc;
        self.cpu.step(&mut self.bus);
        if self.cpu.cycles >= self.bus.next_event() {
            self.bus.service_events(self.cpu.cycles);
        }
        let pc = self.cpu.pc;
        (pc == ps1_r3000::EXCEPTION_VECTOR_RAM || pc == ps1_r3000::EXCEPTION_VECTOR_ROM)
            && prev_pc != pc
    }

    /// Clone full console state while sharing the underlying CD-ROM disc handle
    /// (for developer `forge-firmware` boundary comparison).
    #[must_use]
    pub fn clone_shared(&self) -> Self {
        Self { cpu: self.cpu.clone(), bus: self.bus.clone_shared(), cpu_runner: None }
    }

    /// Exact video frame rate in Hz matching CPU cycles per frame and `44_100 Hz` SPU timing.
    #[must_use]
    pub fn frame_rate(&self) -> f64 {
        let cycles_per_frame = f64::from(self.bus.lines_per_frame())
            * BusState::cycles_per_line_for(self.bus.region) as f64;
        f64::from(ps1_r3000::CPU_CLOCK_HZ) / cycles_per_frame
    }

    /// Output audio sample rate in Hz (`44_100.0`).
    #[must_use]
    pub const fn sound_rate(&self) -> f64 {
        ps1_spu::SAMPLE_RATE_HZ as f64
    }

    /// Interleaved stereo 16-bit PCM audio samples generated during the last frame.
    #[must_use]
    pub fn audio(&self) -> &[i16] {
        &self.bus.audio_samples
    }

    /// Active display resolution `(width, height)` in pixels.
    #[must_use]
    pub const fn display_resolution(&self) -> (usize, usize) {
        self.bus.gpu.display_resolution()
    }

    /// Active output display resolution `(width, height)` in pixels, accounting for any
    /// attached hardware GPU backend's render scale.
    #[must_use]
    pub fn output_resolution(&self) -> (usize, usize) {
        self.bus.gpu.output_resolution()
    }

    /// Snapshot of GP1 display state (resolution, interlace, field parity) for presentation.
    #[must_use]
    #[inline]
    pub const fn display_info(&self) -> ps1_gpu::DisplayInfo {
        self.bus.gpu.display_info()
    }

    /// Enable or disable forced progressive presentation on the GPU (default `false`).
    #[inline]
    pub fn set_force_progressive(&mut self, force: bool) {
        self.bus.gpu.set_force_progressive(force);
    }

    /// Returns `true` when forced progressive presentation is enabled on the GPU.
    #[must_use]
    #[inline]
    pub const fn force_progressive(&self) -> bool {
        self.bus.gpu.force_progressive()
    }

    /// Attach or detach a hardware [`ps1_gpu::GpuBackend`] (e.g. Vulkan).
    pub fn set_gpu_backend(&mut self, backend: Option<Box<dyn ps1_gpu::GpuBackend>>) {
        self.bus.gpu.set_backend(backend);
    }

    /// Update runtime rendering configuration on an attached hardware GPU backend.
    pub fn set_render_config(&mut self, config: ps1_gpu::RenderConfig) {
        self.bus.gpu.set_render_config(config);
    }

    /// Current runtime rendering configuration.
    #[must_use]
    pub fn render_config(&self) -> ps1_gpu::RenderConfig {
        self.bus.gpu.render_config()
    }

    /// Attach or detach a custom MDEC YCbCr-to-RGB conversion hook (such as bilinear
    /// chroma upsampling). When `None`, MDEC runs its exact hardware 2x2 nearest path.
    pub fn set_mdec_yuv_hook(&mut self, hook: Option<YuvToRgbHook>) {
        self.bus.mdec.set_yuv_hook(hook);
    }

    /// Returns `true` when a custom MDEC YCbCr-to-RGB conversion hook is attached.
    #[must_use]
    #[inline]
    pub fn has_mdec_yuv_hook(&self) -> bool {
        self.bus.mdec.has_yuv_hook()
    }

    /// Render the active display region into `out` as `RGBA8888`, using the attached hardware
    /// GPU backend when present or the exact 1x software readout otherwise.
    pub fn present_rgba(&mut self, out: &mut Vec<u8>) -> (usize, usize) {
        self.bus.gpu.present_rgba(out)
    }

    /// Render the active display region directly into a caller-provided `RGBA8888` slice,
    /// using the attached hardware GPU backend when present or the exact 1x software readout
    /// otherwise.
    pub fn present_rgba_into(&mut self, out: &mut [u8]) -> (usize, usize) {
        self.bus.gpu.present_rgba_into(out)
    }

    /// Render the active display region into `out` as `RGB888`, using the attached hardware
    /// GPU backend when present or the exact 1x software readout otherwise.
    pub fn present_rgb24(&mut self, out: &mut Vec<u8>) -> (usize, usize) {
        self.bus.gpu.present_rgb24(out)
    }

    /// Render the active display region into `out` as `RGBA8888`, returning `(width, height)`.
    pub fn read_display_rgba(&self, out: &mut Vec<u8>) -> (usize, usize) {
        self.bus.gpu.read_display_rgba(out)
    }

    /// Render the active display region directly into a caller-provided `RGBA8888` slice
    /// of length at least `width * height * 4`, returning `(width, height)`.
    pub fn read_display_rgba_into(&self, out: &mut [u8]) -> (usize, usize) {
        self.bus.gpu.read_display_rgba_into(out)
    }

    /// Render the active display region into `out` as `RGB888`, returning `(width, height)`.
    pub fn read_display_rgb24(&self, out: &mut Vec<u8>) -> (usize, usize) {
        self.bus.gpu.read_display_rgb24(out)
    }

    /// Immutable view of 2 MiB Main RAM.
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        self.bus.ram.as_slice()
    }

    /// Mutable view of 2 MiB Main RAM (for cheats, achievements, and memory tools).
    #[must_use]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        self.bus.mark_jit_flush_all();
        self.bus.ram.as_mut_slice()
    }

    /// Set the controller hardware type connected to `port` (`0` or `1`).
    pub fn set_controller_kind(&mut self, port: usize, kind: ControllerKind) {
        if let Some(ctrl) = self.bus.sio0.controllers.get_mut(port) {
            ctrl.kind = kind;
            if kind != ControllerKind::DualShock {
                ctrl.analog_mode = false;
                ctrl.config_mode = false;
                ctrl.small_motor = false;
                ctrl.large_motor = 0;
            }
        }
    }

    /// Update active-low 16-bit buttons (`0 = pressed`, `1 = released`) and DualShock analog axes
    /// (`[right_x, right_y, left_x, left_y]`, centered at `0x80`) for `port` (`0` or `1`).
    pub fn set_controller_state(&mut self, port: usize, buttons: u16, axes: [u8; 4]) {
        if let Some(ctrl) = self.bus.sio0.controllers.get_mut(port) {
            ctrl.buttons = buttons;
            ctrl.axes = axes;
        }
    }

    /// Enable or disable DualShock analog mode (red LED) on `port` (`0` or `1`) unless locked.
    pub fn set_analog_mode(&mut self, port: usize, analog: bool) {
        if let Some(ctrl) = self.bus.sio0.controllers.get_mut(port)
            && ctrl.kind == ControllerKind::DualShock
            && !ctrl.analog_locked
        {
            ctrl.analog_mode = analog;
        }
    }

    /// Current rumble motor intensities `[strong_low, weak_high]` (`0.0..=1.0`) for `port`.
    #[must_use]
    pub fn rumble_motors(&self, port: usize) -> [f32; 2] {
        let Some(ctrl) = self.bus.sio0.controllers.get(port) else {
            return [0.0, 0.0];
        };
        if ctrl.kind != ControllerKind::DualShock {
            return [0.0, 0.0];
        }
        [f32::from(ctrl.large_motor) / 255.0, if ctrl.small_motor { 1.0 } else { 0.0 }]
    }

    /// Return the 128 KiB memory card image for `port` (`0` or `1`) if present and written.
    #[must_use]
    pub fn memcard_bytes(&self, port: usize) -> Option<&[u8]> {
        let card = self.bus.sio0.memcards.get(port)?.as_ref()?;
        if card.dirty { Some(card.data.as_slice()) } else { None }
    }

    /// Load a saved 128 KiB memory card image into `port` (`0` or `1`).
    pub fn load_memcard(&mut self, port: usize, bytes: &[u8]) -> bool {
        let Some(slot) = self.bus.sio0.memcards.get_mut(port) else {
            return false;
        };
        if let Some(mut card) = MemoryCard::from_bytes(bytes) {
            card.flag &= !0x08;
            card.dirty = true;
            *slot = Some(card);
            true
        } else {
            false
        }
    }

    /// Serialize the complete PlayStation hardware state using `forge-state`.
    #[must_use]
    pub fn save_state(&mut self) -> Vec<u8> {
        let mut io = forge_state::StateIo::save();
        forge_state::Stateful::state(self, &mut io);
        io.into_bytes()
    }

    /// Restore the complete PlayStation hardware state from bytes produced by [`System::save_state`].
    ///
    /// Validates the section structure and header before mutating machine state.
    ///
    /// # Errors
    /// Returns an error if the state is malformed, truncated, or for a different version.
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        let tags =
            forge_state::check(bytes).map_err(|e| format!("invalid ps1emu savestate: {e}"))?;
        if tags != [*b"PS10"] {
            return Err("savestate is not a ps1emu state".into());
        }
        let mut io = forge_state::StateIo::load(bytes.to_vec());
        forge_state::Stateful::state(self, &mut io);
        if let Some(err) = io.failed() {
            return Err(format!("failed to load ps1emu savestate: {err}"));
        }
        self.bus.audio_samples.clear();
        self.bus.mark_jit_flush_all();
        if let Some(runner) = self.cpu_runner.as_mut() {
            runner.invalidate_all();
        }
        Ok(())
    }
}

impl forge_state::Stateful for System {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        io.section(*b"PS10", 2, |io, version| {
            io.io(&mut self.cpu);
            io.io(&mut self.bus);
            if version >= 2 {
                self.bus.cdrom.state_subq(io);
            } else {
                self.bus.cdrom.reset_subq_latch();
            }
        });
    }
}

/// Build canonical identification bytes from a PlayStation CD-ROM's TOC and first 20 sectors
/// (license, ISO-9660 Primary Volume Descriptor, and root directory) for deterministic SHA-1 IDs
/// across `.chd`, `.cue`/`.bin`, `.zip`, and renamed CHD images.
#[must_use]
pub fn disc_id_data(disc: &mut ps1_cdrom::Disc) -> Vec<u8> {
    let tracks = disc.tracks();
    let mut data = Vec::with_capacity(tracks.len() * 14 + 20 * 2048);
    for t in tracks {
        let is_audio = u8::from(t.kind == ps1_cdrom::TrackKind::Audio);
        data.extend([t.number, is_audio]);
        for pos in [t.pause, t.start, t.end] {
            data.extend(pos.to_be_bytes());
        }
    }
    let data_start =
        tracks.iter().find(|t| t.kind == ps1_cdrom::TrackKind::Data).map_or(0, |t| t.start);
    let mut raw = [0u8; ps1_cdrom::SECTOR];
    for i in 0..20u32 {
        if disc.read(data_start + i, &mut raw).is_ok() {
            // Mode 2 Form 1 user data starts at byte 24; Mode 1 at byte 16.
            let mode = raw[15];
            let off = if mode == 2 { 24 } else { 16 };
            data.extend_from_slice(&raw[off..off + 2048]);
        }
    }
    data
}

/// Detect NTSC vs PAL from a PlayStation CD-ROM's license sector (`SCEA`/`SCEI` vs `SCEE`).
#[must_use]
pub fn detect_disc_region(disc: &mut ps1_cdrom::Disc) -> Option<Region> {
    let mut raw = [0u8; ps1_cdrom::SECTOR];
    if disc.read(4, &mut raw).is_ok() {
        let text = &raw[24..24 + 256];
        if text.windows(6).any(|w| w.eq_ignore_ascii_case(b"Europe"))
            || text.windows(4).any(|w| w == b"SCEE")
        {
            return Some(Region::Pal);
        }
        if text.windows(7).any(|w| w.eq_ignore_ascii_case(b"America"))
            || text.windows(5).any(|w| w.eq_ignore_ascii_case(b"Japan"))
            || text.windows(4).any(|w| w == b"SCEA" || w == b"SCEI")
        {
            return Some(Region::Ntsc);
        }
    }
    None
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

    #[test]
    fn savestate_roundtrip_is_bit_exact() {
        let mut a = System::default();
        a.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Dirty RAM, GPU VRAM, and timers so non-zero state is exercised.
        a.bus.write32(0x0000_4000, 0xDEAD_BEEF);
        a.bus.gpu.write_gp0(0x0200_00FF);
        a.bus.gpu.write_gp0((4 << 16) | 8);
        a.bus.gpu.write_gp0((4 << 16) | 8);
        a.bus.write32(0x1F80_1128, 200);
        a.bus.write32(0x1F80_1124, (1 << 3) | (1 << 4));
        a.step_frame();

        let state = a.save_state();
        let mut b = System::default();
        b.load_state(&state).expect("savestate loads");

        for _ in 0..3 {
            a.step_frame();
            b.step_frame();
        }

        assert_eq!(a.cpu.pc, b.cpu.pc);
        assert_eq!(a.cpu.cycles, b.cpu.cycles);
        assert_eq!(a.cpu.regs, b.cpu.regs);
        assert_eq!(a.ram(), b.ram());
        assert_eq!(a.bus.gpu.vram(), b.bus.gpu.vram());
        assert_eq!(a.bus.spu.ram(), b.bus.spu.ram());
        assert_eq!(a.audio(), b.audio());

        // Corrupted or truncated savestates fail without panicking.
        assert!(b.load_state(&state[..state.len() / 2]).is_err());
        assert!(b.load_state(b"NOPE0000").is_err());
    }

    #[test]
    fn timer2_repeat_target_irq_fires_once_per_period() {
        let mut sys = System::default();
        sys.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Timer 2: SysClk/8, target = 100, ZRET=1, CMP_IRQ=1, REPEAT=1.
        // Period = (100 + 1) * 8 = 808 cycles -> ~12 IRQs in 10,000 cycles (NOT 24!).
        sys.bus.write32(0x1F80_1128, 100);
        sys.bus.write32(0x1F80_1124, (1 << 9) | (1 << 6) | (1 << 4) | (1 << 3));

        let mut irq_count = 0u32;
        while sys.cpu.cycles < 10_000 {
            sys.run_cycles(10);
            if (sys.bus.i_stat & Irq::Timer2.mask()) != 0 {
                irq_count += 1;
                sys.bus.write32(0x1F80_1070, !u32::from(Irq::Timer2.mask()));
            }
        }
        let expected = (sys.cpu.cycles / 808) as u32;
        assert!(
            irq_count.abs_diff(expected) <= 1,
            "expected ~{expected} Timer2 IRQs over {} cycles, got {irq_count}",
            sys.cpu.cycles
        );
    }

    #[test]
    fn dma4_dpcr_write_does_not_retrigger_in_flight_spu_transfer() {
        let mut sys = System::default();
        sys.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Put sentinel bytes in SPU RAM at 0x20000 that must NOT be overwritten.
        sys.bus.write16(0x1F80_1DA6, 0x4000); // 0x20000
        sys.bus.write16(0x1F80_1DA8, 0x55AA);
        sys.bus.write16(0x1F80_1DAA, 0xC010); // manual write
        assert_eq!(sys.bus.spu.ram()[0x20000], 0xAA);
        assert_eq!(sys.bus.spu.ram()[0x20001], 0x55);

        // Start a 16-word (64-byte) slice-mode DMA4 write at SPU RAM 0x1000.
        sys.bus.write32(0x0000_2000, 0x1234_5678);
        sys.bus.write32(0x1F80_10F0, 0x0008_0000); // enable DMA4
        sys.bus.write16(0x1F80_1DA6, 0x0200); // 0x1000
        sys.bus.write16(0x1F80_1DAA, 0xC020); // DMA write
        sys.bus.write32(0x1F80_10C0, 0x0000_2000);
        sys.bus.write32(0x1F80_10C4, 0x0001_0010); // 1 block x 16 words
        sys.bus.write32(0x1F80_10C8, 0x0100_0201); // start slice mode

        // While DMA4 is still in-flight (CHCR.24=1, BCR.BA=0), write DPCR to enable DMA2.
        sys.bus.write32(0x1F80_10F0, 0x0008_0800);
        sys.run_cycles(512);

        // DMA4 must finish cleanly without re-running BA=0 (65536 blocks) over SPU RAM!
        assert_eq!(sys.bus.read32(0x1F80_10C8) & (1 << 24), 0);
        assert_eq!(sys.bus.spu.ram()[0x20000], 0xAA);
        assert_eq!(sys.bus.spu.ram()[0x20001], 0x55);
    }

    #[test]
    fn spu_irq9_fires_mid_frame_for_ping_pong_voice_timers() {
        let mut sys = System::default();
        sys.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        // Build a 16-block (256-byte, 448-sample) silent looping ADPCM buffer at 0x1000..0x1100.
        // Voice 0 plays at 44.1 kHz (pitch 0x1000), crossing 0x1000 and 0x1080 ~3 times per frame.
        sys.bus.write16(0x1F80_1DA6, 0x0200); // TSA = 0x1000
        sys.bus.write16(0x1F80_1DAA, 0xC010); // manual write
        for blk in 0..16u16 {
            let flags = match blk {
                0 => 0x06u16,  // loop start + repeat
                15 => 0x03u16, // loop end + repeat
                _ => 0x02u16,
            };
            sys.bus.write16(0x1F80_1DA8, flags << 8);
            for _ in 0..7 {
                sys.bus.write16(0x1F80_1DA8, 0);
            }
        }
        // Start voice 0 at 0x1000, pitch 0x1000, arm IRQ9 at 0x1080.
        sys.bus.write16(0x1F80_1C04, 0x1000);
        sys.bus.write16(0x1F80_1C06, 0x0200);
        sys.bus.write16(0x1F80_1C08, 0x000F);
        sys.bus.write16(0x1F80_1C0A, 0x0000);
        sys.bus.write16(0x1F80_1C0E, 0x0200);
        sys.bus.write16(0x1F80_1DA4, 0x0210); // IRQA = 0x1080
        sys.bus.write16(0x1F80_1DAA, 0xC040); // SPU enable + unmute + IRQ9 enable
        sys.bus.write16(0x1F80_1D88, 0x0001); // KON voice 0

        // Run ~1 NTSC frame in small steps, alternating IRQA between 0x1080 and 0x1000 on each IRQ9.
        let mut irqa = 0x0210u16;
        let mut irq9_hits = 0u32;
        for _ in 0..263 {
            sys.run_cycles(2153);
            if (sys.bus.i_stat & Irq::Spu.mask()) != 0 {
                irq9_hits += 1;
                sys.bus.write32(0x1F80_1070, !u32::from(Irq::Spu.mask()));
                sys.bus.write16(0x1F80_1DAA, 0xC000); // ack SPU IRQ flag
                irqa = if irqa == 0x0210 { 0x0200 } else { 0x0210 };
                sys.bus.write16(0x1F80_1DA4, irqa);
                sys.bus.write16(0x1F80_1DAA, 0xC040); // re-arm IRQ9
            }
        }
        assert!(
            irq9_hits >= 3,
            "expected >=3 mid-frame SPU IRQ9 ping-pong ticks in one NTSC frame, got {irq9_hits}"
        );
    }

    #[test]
    fn savestate_v2_preserves_subq_latch_and_loads_legacy_v1_states() {
        let mut sys = System::default();
        // Save a legacy PS10 v1 payload (cpu + bus, without trailing subq fields).
        let mut v1_io = forge_state::StateIo::save();
        v1_io.section(*b"PS10", 1, |io, _| {
            io.io(&mut sys.cpu);
            io.io(&mut sys.bus);
        });
        let v1_bytes = v1_io.into_bytes();

        // Populate the SubQ latch and save a v2 state.
        let mut subq_io = forge_state::StateIo::save();
        subq_io.io(&mut [1u8, 1, 0, 3, 8, 0, 3, 10]);
        subq_io.io(&mut true);
        let mut load_subq = forge_state::StateIo::load(subq_io.into_bytes());
        sys.bus.cdrom.state_subq(&mut load_subq);
        let v2_bytes = sys.save_state();

        // Restoring v2 preserves the latched SubQ state.
        let mut restored_v2 = System::default();
        restored_v2.load_state(&v2_bytes).expect("v2 load");
        assert_eq!(restored_v2.save_state(), v2_bytes);

        // Restoring legacy v1 succeeds and clears any stale SubQ latch.
        restored_v2.load_state(&v1_bytes).expect("v1 load");
        let mut probe_subq = forge_state::StateIo::save();
        restored_v2.bus.cdrom.state_subq(&mut probe_subq);
        assert_eq!(probe_subq.into_bytes(), vec![0u8; 9]);
    }

    #[test]
    fn mdec_yuv_hook_toggles_live_without_breaking_savestate_determinism() {
        fn noop_hook(
            _cr: &[i32; 64],
            _cb: &[i32; 64],
            _y: &[i32; 64],
            _xx: usize,
            _yy: usize,
            _signed: bool,
            _rgb: &mut [[u8; 3]; 256],
        ) {
        }

        let mut a = System::default();
        let mut b = System::default();
        a.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        b.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);

        assert!(!a.has_mdec_yuv_hook());
        a.set_mdec_yuv_hook(Some(noop_hook));
        assert!(a.has_mdec_yuv_hook());

        // Reset preserves the live MDEC hook setting.
        a.reset();
        a.cpu.set_pc(ps1_bios::rom::IDLE_LOOP_PC);
        assert!(a.has_mdec_yuv_hook());

        // Detaching returns to exact stock determinism and identical savestates.
        a.set_mdec_yuv_hook(None);
        assert!(!a.has_mdec_yuv_hook());
        a.step_frame();
        b.step_frame();
        assert_eq!(a.save_state(), b.save_state());
    }
}
