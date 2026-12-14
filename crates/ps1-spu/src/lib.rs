//! PlayStation Sound Processing Unit (SPU): 512 KiB SPU RAM, 24 ADPCM voices,
//! 4-point Gaussian interpolation, ADSR envelopes, volume sweep, pitch modulation,
//! noise generator, 22.05 kHz stereo hardware reverb, capture buffers, CD/XA
//! mixing, DMA4/manual RAM transfers, and IRQ9.
//!
//! Runs lazily in 44.1 kHz sample batches (`768` CPU cycles per stereo sample)
//! so the CPU loop incurs zero per-instruction audio overhead.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Sound
//! Processing Unit (SPU).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// SPU sample rate in Hz.
pub const SAMPLE_RATE_HZ: u32 = 44_100;

/// CPU cycles per stereo SPU sample (`33_868_800 / 44_100`).
pub const CYCLES_PER_SAMPLE: u64 = 768;

/// SPU RAM size in bytes (512 KiB).
pub const SPU_RAM_BYTES: usize = 512 * 1024;

/// 5 standard PS1 BRR ADPCM prediction filter pairs `(f0, f1)` scaled by 64.
const ADPCM_FILTERS: [(i32, i32); 5] = [(0, 0), (60, 0), (115, -52), (98, -55), (122, -60)];

/// Pre-packed 4-point Gaussian interpolation weights `[g(0xFF-f), g(0x1FF-f), g(0x100+f), g(f)]`
/// for each fractional phase `f in 0..256`.
const GAUSS_QUAD: [[i16; 4]; 256] = {
    let g = &ps1_tables::GAUSS;
    let mut t = [[0i16; 4]; 256];
    let mut f = 0;
    while f < 256 {
        t[f] = [g[0x0FF - f], g[0x1FF - f], g[0x100 + f], g[f]];
        f += 1;
    }
    t
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AdsrPhase {
    #[default]
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Clone, Copy, Debug, Default)]
struct VolumeChannel {
    reg: u16,
    current: i16,
    counter: u32,
}

impl VolumeChannel {
    fn write(&mut self, val: u16) {
        self.reg = val;
        if (val & 0x8000) == 0 {
            // Direct mode: 15-bit signed volume * 2 -> i16.
            self.current = ((val << 1) as i16) & !1;
        }
    }

    #[inline]
    fn step(&mut self) {
        if (self.reg & 0x8000) == 0 {
            return;
        }
        self.step_sweep();
    }

    #[cold]
    fn step_sweep(&mut self) {
        let exponential = (self.reg & (1 << 14)) != 0;
        let decreasing = (self.reg & (1 << 13)) != 0;
        let negative = (self.reg & (1 << 12)) != 0;
        let shift = u32::from((self.reg >> 2) & 0x1F);
        let step_val = i32::from(self.reg & 3);
        let (next_val, next_ctr) = step_envelope(
            self.current,
            self.counter,
            shift,
            step_val,
            exponential,
            decreasing,
            negative,
        );
        self.current = next_val;
        self.counter = next_ctr;
    }
}

/// Step an SPU ADSR or volume-sweep envelope by one 44.1 kHz sample clock.
#[inline]
fn step_envelope(
    level: i16,
    mut counter: u32,
    shift: u32,
    step_val: i32,
    exponential: bool,
    decreasing: bool,
    negative: bool,
) -> (i16, u32) {
    let mut inc = 0x8000u32 >> shift.saturating_sub(11).min(31);
    let exp_inc_high = exponential && !decreasing && level > 0x6000;
    if exp_inc_high {
        if shift >= 11 {
            inc >>= 2;
        } else if shift == 10 {
            inc >>= 1;
        }
    }
    if ((step_val as u32) | (shift << 2)) != 0x7F {
        inc = inc.max(1);
    }

    counter = counter.wrapping_add(inc);
    if (counter & 0x8000) == 0 {
        return (level, counter);
    }
    counter = 0;

    let mut step = 7 - step_val;
    if decreasing ^ negative {
        step = !step;
    }
    step <<= 11u32.saturating_sub(shift);
    if exp_inc_high {
        if shift < 10 {
            step >>= 2;
        } else if shift == 10 {
            step >>= 1;
        }
    } else if exponential && decreasing {
        step = (step * i32::from(level)) >> 15;
    }

    let sum = i32::from(level) + step;
    let clamped = if !decreasing {
        sum.clamp(-0x8000, 0x7FFF)
    } else if negative {
        sum.clamp(-0x8000, 0)
    } else {
        sum.clamp(0, 0x7FFF)
    };
    (clamped as i16, counter)
}

/// One of the 24 hardware SPU voices.
#[derive(Clone, Debug)]
struct Voice {
    vol_left: VolumeChannel,
    vol_right: VolumeChannel,
    pitch: u16,
    start_addr: u16,
    repeat_addr: u16,
    adsr1: u16,
    adsr2: u16,
    envx: i16,
    adsr_phase: AdsrPhase,
    adsr_counter: u32,

    // Playback state
    cur_addr: u32,
    pitch_counter: u32,
    /// Contiguous `[prev_tail[0..3], decoded[0..28]]` for branchless 4-point Gaussian lookup.
    samples: [i16; 31],
    hist1: i32,
    hist2: i32,
    block_flags: u8,
    has_block: bool,
    last_out: i16,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            vol_left: VolumeChannel::default(),
            vol_right: VolumeChannel::default(),
            pitch: 0,
            start_addr: 0,
            repeat_addr: 0,
            adsr1: 0,
            adsr2: 0,
            envx: 0,
            adsr_phase: AdsrPhase::Off,
            adsr_counter: 0,
            cur_addr: 0,
            pitch_counter: 0,
            samples: [0; 31],
            hist1: 0,
            hist2: 0,
            block_flags: 0,
            has_block: false,
            last_out: 0,
        }
    }
}

impl Voice {
    fn key_on(&mut self) {
        self.cur_addr = (u32::from(self.start_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
        self.pitch_counter = 0;
        self.adsr_phase = AdsrPhase::Attack;
        self.adsr_counter = 0;
        self.envx = 0;
        self.hist1 = 0;
        self.hist2 = 0;
        self.samples = [0; 31];
        self.has_block = false;
    }

    fn key_off(&mut self) {
        if self.adsr_phase != AdsrPhase::Off {
            self.adsr_phase = AdsrPhase::Release;
            self.adsr_counter = 0;
        }
    }

    #[inline]
    fn step_adsr(&mut self) {
        match self.adsr_phase {
            AdsrPhase::Off => {}
            AdsrPhase::Attack => {
                let exp = (self.adsr1 & (1 << 15)) != 0;
                let shift = u32::from((self.adsr1 >> 10) & 0x1F);
                let step = i32::from((self.adsr1 >> 8) & 3);
                let (lvl, ctr) =
                    step_envelope(self.envx, self.adsr_counter, shift, step, exp, false, false);
                self.envx = lvl;
                self.adsr_counter = ctr;
                if self.envx == 0x7FFF {
                    self.adsr_phase = AdsrPhase::Decay;
                    self.adsr_counter = 0;
                }
            }
            AdsrPhase::Decay => {
                let shift = u32::from((self.adsr1 >> 4) & 0x0F);
                let sustain_level = ((i32::from(self.adsr1 & 0x0F) + 1) * 0x800).min(0x7FFF) as i16;
                let (lvl, ctr) =
                    step_envelope(self.envx, self.adsr_counter, shift, 0, true, true, false);
                self.envx = lvl;
                self.adsr_counter = ctr;
                if self.envx <= sustain_level {
                    self.adsr_phase = AdsrPhase::Sustain;
                    self.adsr_counter = 0;
                }
            }
            AdsrPhase::Sustain => {
                if ((self.adsr2 >> 6) & 0x7F) == 0x7F && (self.adsr_counter & 0x8000) == 0 {
                    return;
                }
                let exp = (self.adsr2 & (1 << 15)) != 0;
                let dec = (self.adsr2 & (1 << 14)) != 0;
                let shift = u32::from((self.adsr2 >> 8) & 0x1F);
                let step = i32::from((self.adsr2 >> 6) & 3);
                let (lvl, ctr) =
                    step_envelope(self.envx, self.adsr_counter, shift, step, exp, dec, false);
                self.envx = lvl;
                self.adsr_counter = ctr;
            }
            AdsrPhase::Release => {
                let exp = (self.adsr2 & (1 << 5)) != 0;
                let shift = u32::from(self.adsr2 & 0x1F);
                let (lvl, ctr) =
                    step_envelope(self.envx, self.adsr_counter, shift, 0, exp, true, false);
                self.envx = lvl;
                self.adsr_counter = ctr;
                if self.envx <= 0 {
                    self.envx = 0;
                    self.adsr_phase = AdsrPhase::Off;
                }
            }
        }
    }
}

/// Pre-reduced reverb work-area byte offsets (`rel_bytes.rem_euclid(size)`),
/// rebuilt lazily when `reverb_regs` or `reverb_base` changes.
#[derive(Clone, Copy, Debug)]
struct ReverbCache {
    dirty: bool,
    base: u32,
    size: u32,
    d_lsame: u32,
    m_lsame_m2: u32,
    d_rsame: u32,
    m_rsame_m2: u32,
    m_lsame: u32,
    m_rsame: u32,
    d_rdiff: u32,
    m_ldiff_m2: u32,
    d_ldiff: u32,
    m_rdiff_m2: u32,
    m_ldiff: u32,
    m_rdiff: u32,
    m_lcomb1: u32,
    m_lcomb2: u32,
    m_lcomb3: u32,
    m_lcomb4: u32,
    m_rcomb1: u32,
    m_rcomb2: u32,
    m_rcomb3: u32,
    m_rcomb4: u32,
    m_lapf1_sub: u32,
    m_lapf1: u32,
    m_rapf1_sub: u32,
    m_rapf1: u32,
    m_lapf2_sub: u32,
    m_lapf2: u32,
    m_rapf2_sub: u32,
    m_rapf2: u32,
}

impl Default for ReverbCache {
    fn default() -> Self {
        Self {
            dirty: true,
            base: 0,
            size: SPU_RAM_BYTES as u32,
            d_lsame: 0,
            m_lsame_m2: 0,
            d_rsame: 0,
            m_rsame_m2: 0,
            m_lsame: 0,
            m_rsame: 0,
            d_rdiff: 0,
            m_ldiff_m2: 0,
            d_ldiff: 0,
            m_rdiff_m2: 0,
            m_ldiff: 0,
            m_rdiff: 0,
            m_lcomb1: 0,
            m_lcomb2: 0,
            m_lcomb3: 0,
            m_lcomb4: 0,
            m_rcomb1: 0,
            m_rcomb2: 0,
            m_rcomb3: 0,
            m_rcomb4: 0,
            m_lapf1_sub: 0,
            m_lapf1: 0,
            m_rapf1_sub: 0,
            m_rapf1: 0,
            m_lapf2_sub: 0,
            m_lapf2: 0,
            m_rapf2_sub: 0,
            m_rapf2: 0,
        }
    }
}

/// PlayStation SPU state.
#[derive(Clone)]
pub struct Spu {
    ram: Box<[u8; SPU_RAM_BYTES]>,
    voices: [Voice; 24],

    main_vol_left: VolumeChannel,
    main_vol_right: VolumeChannel,
    reverb_vol_left: i16,
    reverb_vol_right: i16,
    cd_vol_left: i16,
    cd_vol_right: i16,
    ext_vol_left: i16,
    ext_vol_right: i16,

    kon: u32,
    kof: u32,
    pmon: u32,
    non: u32,
    eon: u32,
    endx: u32,

    reverb_base: u16,
    reverb_addr: u32,
    reverb_regs: [i16; 32],
    reverb_phase: bool,
    reverb_out_left: i16,
    reverb_out_right: i16,
    reverb_cache: ReverbCache,

    irq_addr: u16,
    transfer_start_addr: u16,
    transfer_cur_addr: u32,
    transfer_fifo: VecDeque<u16>,
    spu_cnt: u16,
    ram_ctrl: u16,
    irq_flag: bool,
    irq_edge: bool,

    noise_level: i16,
    noise_timer: i32,
    capture_pos: usize,

    cd_audio_fifo: VecDeque<(i16, i16)>,
    last_cycle: u64,
    cycle_rem: u64,
}

forge_state::state_enum!(AdsrPhase { Off, Attack, Decay, Sustain, Release });
forge_state::state_struct!(VolumeChannel { reg, current, counter });

impl forge_state::Stateful for Voice {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let Self {
            vol_left,
            vol_right,
            pitch,
            start_addr,
            repeat_addr,
            adsr1,
            adsr2,
            envx,
            adsr_phase,
            adsr_counter,
            cur_addr,
            pitch_counter,
            samples,
            hist1,
            hist2,
            block_flags,
            has_block,
            last_out,
        } = self;
        vol_left.state(io);
        vol_right.state(io);
        pitch.state(io);
        start_addr.state(io);
        repeat_addr.state(io);
        adsr1.state(io);
        adsr2.state(io);
        envx.state(io);
        adsr_phase.state(io);
        adsr_counter.state(io);
        cur_addr.state(io);
        pitch_counter.state(io);
        i16::states(&mut samples[3..31], io);
        i16::states(&mut samples[0..3], io);
        hist1.state(io);
        hist2.state(io);
        block_flags.state(io);
        has_block.state(io);
        last_out.state(io);
    }
}

impl forge_state::Stateful for Spu {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let Self {
            ram,
            voices,
            main_vol_left,
            main_vol_right,
            reverb_vol_left,
            reverb_vol_right,
            cd_vol_left,
            cd_vol_right,
            ext_vol_left,
            ext_vol_right,
            kon,
            kof,
            pmon,
            non,
            eon,
            endx,
            reverb_base,
            reverb_addr,
            reverb_regs,
            reverb_phase,
            reverb_out_left,
            reverb_out_right,
            reverb_cache,
            irq_addr,
            transfer_start_addr,
            transfer_cur_addr,
            transfer_fifo,
            spu_cnt,
            ram_ctrl,
            irq_flag,
            irq_edge,
            noise_level,
            noise_timer,
            capture_pos,
            cd_audio_fifo,
            last_cycle,
            cycle_rem,
        } = self;
        ram.state(io);
        voices.state(io);
        main_vol_left.state(io);
        main_vol_right.state(io);
        reverb_vol_left.state(io);
        reverb_vol_right.state(io);
        cd_vol_left.state(io);
        cd_vol_right.state(io);
        ext_vol_left.state(io);
        ext_vol_right.state(io);
        kon.state(io);
        kof.state(io);
        pmon.state(io);
        non.state(io);
        eon.state(io);
        endx.state(io);
        reverb_base.state(io);
        reverb_addr.state(io);
        reverb_regs.state(io);
        reverb_phase.state(io);
        reverb_out_left.state(io);
        reverb_out_right.state(io);
        irq_addr.state(io);
        transfer_start_addr.state(io);
        transfer_cur_addr.state(io);
        transfer_fifo.state(io);
        spu_cnt.state(io);
        ram_ctrl.state(io);
        irq_flag.state(io);
        irq_edge.state(io);
        noise_level.state(io);
        noise_timer.state(io);
        capture_pos.state(io);
        cd_audio_fifo.state(io);
        last_cycle.state(io);
        cycle_rem.state(io);
        if io.loading() {
            reverb_cache.dirty = true;
        }
    }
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
            voices: core::array::from_fn(|_| Voice::default()),
            main_vol_left: VolumeChannel::default(),
            main_vol_right: VolumeChannel::default(),
            reverb_vol_left: 0,
            reverb_vol_right: 0,
            cd_vol_left: 0,
            cd_vol_right: 0,
            ext_vol_left: 0,
            ext_vol_right: 0,
            kon: 0,
            kof: 0,
            pmon: 0,
            non: 0,
            eon: 0,
            endx: 0,
            reverb_base: 0,
            reverb_addr: 0,
            reverb_regs: [0; 32],
            reverb_phase: false,
            reverb_out_left: 0,
            reverb_out_right: 0,
            reverb_cache: ReverbCache::default(),
            irq_addr: 0,
            transfer_start_addr: 0,
            transfer_cur_addr: 0,
            transfer_fifo: VecDeque::with_capacity(64),
            spu_cnt: 0,
            ram_ctrl: 4,
            irq_flag: false,
            irq_edge: false,
            noise_level: 1,
            noise_timer: 0,
            capture_pos: 0,
            cd_audio_fifo: VecDeque::with_capacity(2048),
            last_cycle: 0,
            cycle_rem: 0,
        }
    }

    /// Reset SPU registers and clear 512 KiB SPU RAM.
    pub fn reset(&mut self) {
        self.ram.fill(0);
        for v in &mut self.voices {
            *v = Voice::default();
        }
        self.main_vol_left = VolumeChannel::default();
        self.main_vol_right = VolumeChannel::default();
        self.reverb_vol_left = 0;
        self.reverb_vol_right = 0;
        self.cd_vol_left = 0;
        self.cd_vol_right = 0;
        self.ext_vol_left = 0;
        self.ext_vol_right = 0;
        self.kon = 0;
        self.kof = 0;
        self.pmon = 0;
        self.non = 0;
        self.eon = 0;
        self.endx = 0;
        self.reverb_base = 0;
        self.reverb_addr = 0;
        self.reverb_regs.fill(0);
        self.reverb_phase = false;
        self.reverb_out_left = 0;
        self.reverb_out_right = 0;
        self.reverb_cache = ReverbCache::default();
        self.irq_addr = 0;
        self.transfer_start_addr = 0;
        self.transfer_cur_addr = 0;
        self.transfer_fifo.clear();
        self.spu_cnt = 0;
        self.ram_ctrl = 4;
        self.irq_flag = false;
        self.irq_edge = false;
        self.noise_level = 1;
        self.noise_timer = 0;
        self.capture_pos = 0;
        self.cd_audio_fifo.clear();
        self.last_cycle = 0;
        self.cycle_rem = 0;
    }

    /// Push a stereo 44.1 kHz sample from the CD-ROM (CD-DA or XA-ADPCM) into the SPU mixer.
    pub fn push_cd_audio(&mut self, left: i16, right: i16) {
        // A single 18.9 kHz mono XA-ADPCM sector expands to 9,408 stereo 44.1 kHz frames.
        if self.cd_audio_fifo.len() < 32_768 {
            self.cd_audio_fifo.push_back((left, right));
        }
    }

    /// Bulk-push stereo 44.1 kHz samples from the CD-ROM into the SPU mixer.
    pub fn push_cd_audio_slice(&mut self, samples: &[(i16, i16)]) {
        let cap = 32_768usize.saturating_sub(self.cd_audio_fifo.len());
        let n = samples.len().min(cap);
        if n > 0 {
            self.cd_audio_fifo.extend(samples[..n].iter().copied());
        }
    }

    /// True when SPU IRQ9 is enabled (`SPUCNT.15` + `SPUCNT.6`) and not yet latched,
    /// so mid-frame SPU catch-up can deliver time-sensitive IRQ9 ticks (e.g. voice timers).
    #[inline]
    pub const fn irq_armed(&self) -> bool {
        (self.spu_cnt & 0x8040) == 0x8040 && !self.irq_flag
    }

    /// Check if byte address `addr` hits the SPU IRQ9 address (`IRQA * 8`).
    #[inline]
    fn check_irq(&mut self, addr: u32) {
        if (self.spu_cnt & 0x8040) == 0x8040 {
            let target = (u32::from(self.irq_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
            if (addr & !7) == (target & !7) && !self.irq_flag {
                self.irq_flag = true;
                self.irq_edge = true;
            }
        }
    }

    /// Write a 16-bit halfword into SPU RAM at byte address `addr` (masked to 512 KiB).
    #[inline]
    fn ram_write16(&mut self, addr: u32, val: u16) {
        let a = (addr as usize) & (SPU_RAM_BYTES - 2);
        let bytes = val.to_le_bytes();
        self.ram[a] = bytes[0];
        self.ram[a + 1] = bytes[1];
        self.check_irq(a as u32);
    }

    /// Read a 16-bit halfword from SPU RAM at byte address `addr` (masked to 512 KiB).
    #[inline]
    fn ram_read16(&mut self, addr: u32) -> u16 {
        let a = (addr as usize) & (SPU_RAM_BYTES - 2);
        self.check_irq(a as u32);
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
    }

    /// Bulk-write a contiguous 4-byte-aligned byte slice via DMA4 (RAM -> SPU RAM),
    /// matching repeated `write_dma_word` calls including IRQ9 checks.
    pub fn write_dma_bytes(&mut self, src: &[u8]) {
        let len = src.len();
        let addr = (self.transfer_cur_addr as usize) & (SPU_RAM_BYTES - 2);
        if (self.transfer_cur_addr & 1) == 0 && addr + len <= SPU_RAM_BYTES {
            if (self.spu_cnt & 0x8040) == 0x8040 && !self.irq_flag {
                let target =
                    ((u32::from(self.irq_addr) << 3) & (SPU_RAM_BYTES as u32 - 1)) as usize;
                // `ram_write16` triggers IRQ when `(addr & !7) == (target & !7)`.
                let t_lo = target & !7;
                let t_hi = t_lo + 8;
                if addr < t_hi && addr + len > t_lo {
                    self.irq_flag = true;
                    self.irq_edge = true;
                }
            }
            self.ram[addr..addr + len].copy_from_slice(src);
            self.transfer_cur_addr =
                self.transfer_cur_addr.wrapping_add(len as u32) & (SPU_RAM_BYTES as u32 - 1);
            return;
        }
        for wb in src.as_chunks::<4>().0 {
            self.write_dma_word(u32::from_le_bytes(*wb));
        }
    }

    /// Bulk-read a contiguous 4-byte-aligned byte slice via DMA4 (SPU RAM -> RAM),
    /// matching repeated `read_dma_word` calls including IRQ9 checks.
    pub fn read_dma_bytes(&mut self, dst: &mut [u8]) {
        let len = dst.len();
        let addr = (self.transfer_cur_addr as usize) & (SPU_RAM_BYTES - 2);
        if (self.transfer_cur_addr & 1) == 0 && addr + len <= SPU_RAM_BYTES {
            if (self.spu_cnt & 0x8040) == 0x8040 && !self.irq_flag {
                let target =
                    ((u32::from(self.irq_addr) << 3) & (SPU_RAM_BYTES as u32 - 1)) as usize;
                let t_lo = target & !7;
                let t_hi = t_lo + 8;
                if addr < t_hi && addr + len > t_lo {
                    self.irq_flag = true;
                    self.irq_edge = true;
                }
            }
            dst.copy_from_slice(&self.ram[addr..addr + len]);
            self.transfer_cur_addr =
                self.transfer_cur_addr.wrapping_add(len as u32) & (SPU_RAM_BYTES as u32 - 1);
            return;
        }
        for wb in dst.as_chunks_mut::<4>().0 {
            *wb = self.read_dma_word().to_le_bytes();
        }
    }

    /// Write one 32-bit word via DMA4 (RAM -> SPU RAM).
    pub fn write_dma_word(&mut self, word: u32) {
        let lo = word as u16;
        let hi = (word >> 16) as u16;
        let addr0 = self.transfer_cur_addr;
        self.ram_write16(addr0, lo);
        let addr1 = addr0.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
        self.ram_write16(addr1, hi);
        self.transfer_cur_addr = addr1.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
    }

    /// Read one 32-bit word via DMA4 (SPU RAM -> RAM).
    pub fn read_dma_word(&mut self) -> u32 {
        let addr0 = self.transfer_cur_addr;
        let lo = self.ram_read16(addr0);
        let addr1 = addr0.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
        let hi = self.ram_read16(addr1);
        self.transfer_cur_addr = addr1.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
        u32::from(lo) | (u32::from(hi) << 16)
    }

    /// Drain manual-write FIFO (`0x1F80_1DA8`) into SPU RAM.
    fn drain_manual_fifo(&mut self) {
        while let Some(half) = self.transfer_fifo.pop_front() {
            let addr = self.transfer_cur_addr;
            self.ram_write16(addr, half);
            self.transfer_cur_addr = addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
        }
    }

    /// Read a 16-bit SPU register at offset `offset` from `0x1F80_1C00`.
    pub fn read16(&mut self, offset: u16) -> u16 {
        let off = offset & 0x3FE;
        if off < 0x180 {
            let v = &self.voices[(off >> 4) as usize];
            return match off & 0xE {
                0x0 => v.vol_left.reg,
                0x2 => v.vol_right.reg,
                0x4 => v.pitch,
                0x6 => v.start_addr,
                0x8 => v.adsr1,
                0xA => v.adsr2,
                0xC => v.envx as u16,
                _ => v.repeat_addr,
            };
        }
        if (0x1C0..0x200).contains(&off) {
            return self.reverb_regs[((off - 0x1C0) >> 1) as usize] as u16;
        }
        if (0x200..0x260).contains(&off) {
            let idx = ((off - 0x200) >> 2) as usize;
            return if (off & 2) == 0 {
                self.voices[idx].vol_left.current as u16
            } else {
                self.voices[idx].vol_right.current as u16
            };
        }

        match off {
            0x180 => self.main_vol_left.reg,
            0x182 => self.main_vol_right.reg,
            0x184 => self.reverb_vol_left as u16,
            0x186 => self.reverb_vol_right as u16,
            0x188 => self.kon as u16,
            0x18A => (self.kon >> 16) as u16,
            0x18C => self.kof as u16,
            0x18E => (self.kof >> 16) as u16,
            0x190 => self.pmon as u16,
            0x192 => (self.pmon >> 16) as u16,
            0x194 => self.non as u16,
            0x196 => (self.non >> 16) as u16,
            0x198 => self.eon as u16,
            0x19A => (self.eon >> 16) as u16,
            0x19C => self.endx as u16,
            0x19E => (self.endx >> 16) as u16,
            0x1A2 => self.reverb_base,
            0x1A4 => self.irq_addr,
            0x1A6 => self.transfer_start_addr,
            0x1AA => self.spu_cnt,
            0x1AC => self.ram_ctrl,
            0x1AE => {
                let mode = self.spu_cnt & 0x3F;
                let xfer_mode = (self.spu_cnt >> 4) & 3;
                let dma_req = u16::from(xfer_mode == 2 || xfer_mode == 3) << 7;
                let dma_w = u16::from(xfer_mode == 2) << 8;
                let dma_r = u16::from(xfer_mode == 3) << 9;
                let irq = u16::from(self.irq_flag) << 6;
                let cap_half = u16::from(self.capture_pos >= 0x200) << 11;
                mode | irq | dma_req | dma_w | dma_r | cap_half
            }
            0x1B0 => self.cd_vol_left as u16,
            0x1B2 => self.cd_vol_right as u16,
            0x1B4 => self.ext_vol_left as u16,
            0x1B6 => self.ext_vol_right as u16,
            0x1B8 => self.main_vol_left.current as u16,
            0x1BA => self.main_vol_right.current as u16,
            _ => 0,
        }
    }

    /// Write a 16-bit SPU register at offset `offset` from `0x1F80_1C00`.
    pub fn write16(&mut self, offset: u16, value: u16) {
        let off = offset & 0x3FE;
        if off < 0x180 {
            let v = &mut self.voices[(off >> 4) as usize];
            match off & 0xE {
                0x0 => v.vol_left.write(value),
                0x2 => v.vol_right.write(value),
                0x4 => v.pitch = value,
                0x6 => v.start_addr = value,
                0x8 => v.adsr1 = value,
                0xA => v.adsr2 = value,
                0xC => v.envx = value as i16,
                _ => v.repeat_addr = value,
            }
            return;
        }
        if (0x1C0..0x200).contains(&off) {
            self.reverb_regs[((off - 0x1C0) >> 1) as usize] = value as i16;
            self.reverb_cache.dirty = true;
            return;
        }

        match off {
            0x180 => self.main_vol_left.write(value),
            0x182 => self.main_vol_right.write(value),
            0x184 => self.reverb_vol_left = value as i16,
            0x186 => self.reverb_vol_right = value as i16,
            0x188 => {
                self.kon = (self.kon & 0xFFFF_0000) | u32::from(value);
                for i in 0..16 {
                    if (value & (1 << i)) != 0 {
                        self.voices[i].key_on();
                        self.endx &= !(1 << i);
                    }
                }
            }
            0x18A => {
                self.kon = (self.kon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16);
                for i in 0..8 {
                    if (value & (1 << i)) != 0 {
                        self.voices[16 + i].key_on();
                        self.endx &= !(1 << (16 + i));
                    }
                }
            }
            0x18C => {
                self.kof = (self.kof & 0xFFFF_0000) | u32::from(value);
                for (i, v) in self.voices.iter_mut().enumerate().take(16) {
                    if (value & (1 << i)) != 0 {
                        v.key_off();
                    }
                }
            }
            0x18E => {
                self.kof = (self.kof & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16);
                for i in 0..8 {
                    if (value & (1 << i)) != 0 {
                        self.voices[16 + i].key_off();
                    }
                }
            }
            0x190 => self.pmon = (self.pmon & 0xFFFF_0000) | u32::from(value & !1),
            0x192 => self.pmon = (self.pmon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16),
            0x194 => self.non = (self.non & 0xFFFF_0000) | u32::from(value),
            0x196 => self.non = (self.non & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16),
            0x198 => self.eon = (self.eon & 0xFFFF_0000) | u32::from(value),
            0x19A => self.eon = (self.eon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16),
            0x1A2 => {
                self.reverb_base = value;
                self.reverb_addr = (u32::from(value) << 3) & (SPU_RAM_BYTES as u32 - 2);
                self.reverb_cache.dirty = true;
            }
            0x1A4 => self.irq_addr = value,
            0x1A6 => {
                self.transfer_start_addr = value;
                self.transfer_cur_addr = (u32::from(value) << 3) & (SPU_RAM_BYTES as u32 - 1);
            }
            0x1A8 => {
                if self.transfer_fifo.len() < 32 {
                    self.transfer_fifo.push_back(value);
                }
                if ((self.spu_cnt >> 4) & 3) == 1 {
                    self.drain_manual_fifo();
                }
            }
            0x1AA => {
                self.spu_cnt = value;
                if (value & (1 << 6)) == 0 {
                    self.irq_flag = false;
                    self.irq_edge = false;
                }
                if ((value >> 4) & 3) == 1 {
                    self.drain_manual_fifo();
                }
            }
            0x1AC => self.ram_ctrl = value,
            0x1B0 => self.cd_vol_left = value as i16,
            0x1B2 => self.cd_vol_right = value as i16,
            0x1B4 => self.ext_vol_left = value as i16,
            0x1B6 => self.ext_vol_right = value as i16,
            _ => {}
        }
    }

    /// Decode one 16-byte BRR ADPCM block for `v` at its `cur_addr` without IRQ checks.
    #[inline]
    fn decode_adpcm_block_no_irq(v: &mut Voice, ram: &[u8; SPU_RAM_BYTES]) {
        let addr = v.cur_addr as usize & (SPU_RAM_BYTES - 16);
        let blk: &[u8; 16] = ram[addr..addr + 16].try_into().expect("16-byte ADPCM block");
        let header = blk[0];
        let flags = blk[1];
        let mut shift = header & 0x0F;
        if shift > 12 {
            shift = 9;
        }
        let filter = usize::from((header >> 4) & 7).min(4);

        v.samples[0] = v.samples[28];
        v.samples[1] = v.samples[29];
        v.samples[2] = v.samples[30];
        v.block_flags = flags;
        if (flags & 4) != 0 {
            v.repeat_addr = (addr >> 3) as u16;
        }

        let mut h1 = v.hist1;
        let mut h2 = v.hist2;
        if h1 == 0 && h2 == 0 {
            let d0 = u64::from_le_bytes(blk[2..10].try_into().expect("8 bytes"));
            let d1 = u64::from_le_bytes(blk[8..16].try_into().expect("8 bytes"));
            if (d0 | d1) == 0 {
                v.samples[3..31].fill(0);
                v.has_block = true;
                return;
            }
        }

        let data = &blk[2..16];
        let dst = &mut v.samples[3..31];
        if filter == 0 {
            for (&b, pair) in data.iter().zip(dst.as_chunks_mut::<2>().0) {
                let s_lo = i32::from((b as i16) << 12) >> shift;
                let s_hi = i32::from(((b & 0xF0) as i16) << 8) >> shift;
                pair[0] = s_lo as i16;
                pair[1] = s_hi as i16;
            }
            v.hist2 = i32::from(dst[26]);
            v.hist1 = i32::from(dst[27]);
        } else if filter == 1 {
            // Filter 1 has (f0, f1) = (60, 0), so `h2` is unused inside the loop.
            for (&b, pair) in data.iter().zip(dst.as_chunks_mut::<2>().0) {
                let c_lo = ((i32::from((b as i16) << 12) >> shift) + ((h1 * 60 + 32) >> 6))
                    .clamp(-0x8000, 0x7FFF);
                pair[0] = c_lo as i16;
                let c_hi = ((i32::from(((b & 0xF0) as i16) << 8) >> shift)
                    + ((c_lo * 60 + 32) >> 6))
                    .clamp(-0x8000, 0x7FFF);
                pair[1] = c_hi as i16;
                h2 = c_lo;
                h1 = c_hi;
            }
            v.hist1 = h1;
            v.hist2 = h2;
        } else {
            let (f0, f1) = ADPCM_FILTERS[filter];
            for (&b, pair) in data.iter().zip(dst.as_chunks_mut::<2>().0) {
                let s_lo = (i32::from((b as i16) << 12) >> shift) + ((h1 * f0 + h2 * f1 + 32) >> 6);
                let c_lo = s_lo.clamp(-0x8000, 0x7FFF);
                pair[0] = c_lo as i16;
                let s_hi = (i32::from(((b & 0xF0) as i16) << 8) >> shift)
                    + ((c_lo * f0 + h1 * f1 + 32) >> 6);
                let c_hi = s_hi.clamp(-0x8000, 0x7FFF);
                pair[1] = c_hi as i16;
                h2 = c_lo;
                h1 = c_hi;
            }
            v.hist1 = h1;
            v.hist2 = h2;
        }
        v.has_block = true;
    }

    /// Decode one 16-byte BRR ADPCM block for voice `v_idx` at its `cur_addr`.
    fn decode_adpcm_block<const CHECK_IRQ: bool>(&mut self, v_idx: usize, irq_target: u32) {
        let addr = self.voices[v_idx].cur_addr as usize & (SPU_RAM_BYTES - 16);
        if CHECK_IRQ && !self.irq_flag && (irq_target & !15) == addr as u32 {
            self.irq_flag = true;
            self.irq_edge = true;
        }
        Self::decode_adpcm_block_no_irq(&mut self.voices[v_idx], &self.ram);
    }

    #[inline]
    fn advance_voice_block_no_irq(
        v: &mut Voice,
        ram: &[u8; SPU_RAM_BYTES],
        endx: &mut u32,
        bit: u32,
    ) {
        v.pitch_counter -= 28 << 12;
        let flags = v.block_flags;
        if (flags & 1) != 0 {
            *endx |= bit;
            v.cur_addr = (u32::from(v.repeat_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
            if (flags & 2) == 0 {
                v.adsr_phase = AdsrPhase::Off;
                v.envx = 0;
            }
        } else {
            v.cur_addr = v.cur_addr.wrapping_add(16) & (SPU_RAM_BYTES as u32 - 1);
        }
        Self::decode_adpcm_block_no_irq(v, ram);
    }

    #[inline]
    fn advance_voice_block<const CHECK_IRQ: bool>(&mut self, i: usize, irq_target: u32) {
        let v = &mut self.voices[i];
        v.pitch_counter -= 28 << 12;
        let flags = v.block_flags;
        if (flags & 1) != 0 {
            // Loop End bit
            self.endx |= 1 << i;
            v.cur_addr = (u32::from(v.repeat_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
            if (flags & 2) == 0 {
                // End + Mute
                v.adsr_phase = AdsrPhase::Off;
                v.envx = 0;
            }
        } else {
            v.cur_addr = v.cur_addr.wrapping_add(16) & (SPU_RAM_BYTES as u32 - 1);
        }
        self.decode_adpcm_block::<CHECK_IRQ>(i, irq_target);
    }

    /// Render a chunk of samples for a steady-state ADPCM voice (constant `envx`, fixed volume,
    /// no PMON, no noise, no capture/PMON output) into the mix buffers.
    #[allow(clippy::too_many_arguments)]
    fn render_adpcm_steady<const EON: bool>(
        v: &mut Voice,
        ram: &[u8; SPU_RAM_BYTES],
        endx: &mut u32,
        bit: u32,
        mix_l: &mut [i32],
        mix_r: &mut [i32],
        rev_l: &mut [i32],
        rev_r: &mut [i32],
    ) {
        let len = mix_l.len();
        assert!(mix_r.len() >= len);
        if EON {
            assert!(rev_l.len() >= len && rev_r.len() >= len);
        }
        let step = u32::from(v.pitch).min(0x4000);
        let envx = i32::from(v.envx);
        let vol_l = i32::from(v.vol_left.current);
        let vol_r = i32::from(v.vol_right.current);

        if step == 0 {
            let idx = ((v.pitch_counter >> 12) as usize).min(27);
            let frac = ((v.pitch_counter >> 4) & 0xFF) as usize;
            let [g0, g1, g2, g3] = GAUSS_QUAD[frac];
            let win = &v.samples[idx..idx + 4];
            let raw = (((i32::from(g0) * i32::from(win[0])) >> 15)
                + ((i32::from(g1) * i32::from(win[1])) >> 15)
                + ((i32::from(g2) * i32::from(win[2])) >> 15)
                + ((i32::from(g3) * i32::from(win[3])) >> 15))
                .clamp(-0x8000, 0x7FFF);
            let es = ((raw * envx) >> 15) as i16;
            v.last_out = es;
            let es32 = i32::from(es);
            let vl = (es32 * vol_l) >> 15;
            let vr = (es32 * vol_r) >> 15;
            for k in 0..len {
                mix_l[k] += vl;
                mix_r[k] += vr;
                if EON {
                    rev_l[k] += vl;
                    rev_r[k] += vr;
                }
            }
            return;
        }

        let mut pc = v.pitch_counter;
        let mut last_out = v.last_out;
        let mut k = 0usize;
        while k < len {
            let samples = &v.samples;
            while k < len && pc < (28 << 12) {
                let idx = (pc >> 12) as usize;
                let frac = ((pc >> 4) & 0xFF) as usize;
                let [g0, g1, g2, g3] = GAUSS_QUAD[frac];
                let win = &samples[idx..idx + 4];
                let raw = (((i32::from(g0) * i32::from(win[0])) >> 15)
                    + ((i32::from(g1) * i32::from(win[1])) >> 15)
                    + ((i32::from(g2) * i32::from(win[2])) >> 15)
                    + ((i32::from(g3) * i32::from(win[3])) >> 15))
                    .clamp(-0x8000, 0x7FFF);
                let es = ((raw * envx) >> 15) as i16;
                last_out = es;
                let es32 = i32::from(es);
                let vl = (es32 * vol_l) >> 15;
                let vr = (es32 * vol_r) >> 15;
                mix_l[k] += vl;
                mix_r[k] += vr;
                if EON {
                    rev_l[k] += vl;
                    rev_r[k] += vr;
                }
                pc += step;
                k += 1;
            }
            if pc >= (28 << 12) {
                v.pitch_counter = pc;
                Self::advance_voice_block_no_irq(v, ram, endx, bit);
                pc = v.pitch_counter;
                if v.adsr_phase == AdsrPhase::Off && v.envx == 0 {
                    // Hit End+Mute mid-chunk: advance remaining silent samples cheaply.
                    while k < len {
                        let rem = (((28 << 12) - 1 - pc) / step) as usize + 1;
                        let advance = rem.min(len - k);
                        pc += (advance as u32) * step;
                        last_out = 0;
                        k += advance;
                        if pc >= (28 << 12) {
                            v.pitch_counter = pc;
                            Self::advance_voice_block_no_irq(v, ram, endx, bit);
                            pc = v.pitch_counter;
                        }
                    }
                    break;
                }
            }
        }
        v.pitch_counter = pc;
        v.last_out = last_out;
    }

    /// Render a chunk of samples for an ADPCM voice with changing ADSR (or capture output),
    /// fixed volume, no PMON, no noise.
    #[allow(clippy::too_many_arguments)]
    fn render_adpcm_adsr<const EON: bool, const HAS_CAP: bool>(
        v: &mut Voice,
        ram: &[u8; SPU_RAM_BYTES],
        endx: &mut u32,
        bit: u32,
        mix_l: &mut [i32],
        mix_r: &mut [i32],
        rev_l: &mut [i32],
        rev_r: &mut [i32],
        cap_out: &mut [i16],
    ) {
        let len = mix_l.len();
        assert!(mix_r.len() >= len);
        if EON {
            assert!(rev_l.len() >= len && rev_r.len() >= len);
        }
        if HAS_CAP {
            assert!(cap_out.len() >= len);
        }
        let step = u32::from(v.pitch).min(0x4000);
        let vol_l = i32::from(v.vol_left.current);
        let vol_r = i32::from(v.vol_right.current);
        let mut pc = v.pitch_counter;
        let mut last_out = v.last_out;

        for j in 0..len {
            if v.adsr_phase == AdsrPhase::Off && v.envx == 0 {
                last_out = 0;
                if HAS_CAP {
                    cap_out[j] = 0;
                }
                if step == 0 {
                    continue;
                }
                pc = pc.wrapping_add(step);
                if pc >= (28 << 12) {
                    v.pitch_counter = pc;
                    Self::advance_voice_block_no_irq(v, ram, endx, bit);
                    pc = v.pitch_counter;
                }
                continue;
            }

            let env_sample = if v.envx == 0 {
                0i16
            } else {
                let idx = ((pc >> 12) as usize).min(27);
                let frac = ((pc >> 4) & 0xFF) as usize;
                let [g0, g1, g2, g3] = GAUSS_QUAD[frac];
                let raw = (((i32::from(g0) * i32::from(v.samples[idx])) >> 15)
                    + ((i32::from(g1) * i32::from(v.samples[idx + 1])) >> 15)
                    + ((i32::from(g2) * i32::from(v.samples[idx + 2])) >> 15)
                    + ((i32::from(g3) * i32::from(v.samples[idx + 3])) >> 15))
                    .clamp(-0x8000, 0x7FFF);
                let es = ((raw * i32::from(v.envx)) >> 15) as i16;
                let es32 = i32::from(es);
                let vl = (es32 * vol_l) >> 15;
                let vr = (es32 * vol_r) >> 15;
                mix_l[j] += vl;
                mix_r[j] += vr;
                if EON {
                    rev_l[j] += vl;
                    rev_r[j] += vr;
                }
                es
            };
            last_out = env_sample;
            if HAS_CAP {
                cap_out[j] = env_sample;
            }
            v.step_adsr();
            pc = pc.wrapping_add(step);
            if pc >= (28 << 12) {
                v.pitch_counter = pc;
                Self::advance_voice_block_no_irq(v, ram, endx, bit);
                pc = v.pitch_counter;
            }
        }
        v.pitch_counter = pc;
        v.last_out = last_out;
    }

    /// Render a chunk of samples for a general voice (supports noise, PMON, volume sweep, capture).
    #[allow(clippy::too_many_arguments)]
    fn render_voice_general(
        v: &mut Voice,
        ram: &[u8; SPU_RAM_BYTES],
        endx: &mut u32,
        bit: u32,
        is_noise: bool,
        has_sweep: bool,
        is_eon: bool,
        use_pmon: bool,
        save_pmon: bool,
        noise_buf: &[i16],
        pmon_buf: &mut [i16],
        mix_l: &mut [i32],
        mix_r: &mut [i32],
        rev_l: &mut [i32],
        rev_r: &mut [i32],
        mut cap_out: Option<&mut [i16]>,
    ) {
        let len = mix_l.len();
        for j in 0..len {
            let prev_voice_out = if use_pmon { pmon_buf[j] } else { 0 };
            if has_sweep {
                v.vol_left.step();
                v.vol_right.step();
            }

            let env_sample = if v.adsr_phase == AdsrPhase::Off && v.envx == 0 {
                0i16
            } else if v.envx == 0 {
                v.step_adsr();
                0i16
            } else {
                let raw_sample = if is_noise {
                    noise_buf[j]
                } else {
                    let idx = ((v.pitch_counter >> 12) as usize).min(27);
                    let frac = ((v.pitch_counter >> 4) & 0xFF) as usize;
                    let [g0, g1, g2, g3] = GAUSS_QUAD[frac];
                    let win = &v.samples[idx..idx + 4];
                    let out = ((i32::from(g0) * i32::from(win[0])) >> 15)
                        + ((i32::from(g1) * i32::from(win[1])) >> 15)
                        + ((i32::from(g2) * i32::from(win[2])) >> 15)
                        + ((i32::from(g3) * i32::from(win[3])) >> 15);
                    out.clamp(-0x8000, 0x7FFF) as i16
                };
                let es = ((i32::from(raw_sample) * i32::from(v.envx)) >> 15) as i16;
                let es32 = i32::from(es);
                let vl = (es32 * i32::from(v.vol_left.current)) >> 15;
                let vr = (es32 * i32::from(v.vol_right.current)) >> 15;
                mix_l[j] += vl;
                mix_r[j] += vr;
                if is_eon {
                    rev_l[j] += vl;
                    rev_r[j] += vr;
                }
                v.step_adsr();
                es
            };

            v.last_out = env_sample;
            if save_pmon {
                pmon_buf[j] = env_sample;
            }
            if let Some(cap) = cap_out.as_deref_mut() {
                cap[j] = env_sample;
            }

            let step_clamped = if prev_voice_out != 0 {
                let factor = i32::from(prev_voice_out) + 0x8000;
                let step = ((i32::from(v.pitch as i16) * factor) >> 15) & 0xFFFF;
                (step as u32).min(0x4000)
            } else {
                u32::from(v.pitch).min(0x4000)
            };
            v.pitch_counter = v.pitch_counter.wrapping_add(step_clamped);
            if v.pitch_counter >= (28 << 12) {
                Self::advance_voice_block_no_irq(v, ram, endx, bit);
            }
        }
    }

    fn rebuild_reverb_cache(&mut self) {
        let base = (u32::from(self.reverb_base) << 3) as i32;
        let size = (SPU_RAM_BYTES as i32 - base).max(2);
        let r = self.reverb_regs;
        let reg_bytes = |idx: usize| -> i32 { i32::from(r[idx] as u16) << 3 };
        let reduce = |rel: i32| -> u32 { rel.rem_euclid(size) as u32 };

        let d_apf1 = reg_bytes(0);
        let d_apf2 = reg_bytes(1);
        let m_lsame = reg_bytes(10);
        let m_rsame = reg_bytes(11);
        let m_ldiff = reg_bytes(18);
        let m_rdiff = reg_bytes(19);
        let m_lapf1 = reg_bytes(26);
        let m_rapf1 = reg_bytes(27);
        let m_lapf2 = reg_bytes(28);
        let m_rapf2 = reg_bytes(29);

        self.reverb_cache = ReverbCache {
            dirty: false,
            base: base as u32,
            size: size as u32,
            d_lsame: reduce(reg_bytes(16)),
            m_lsame_m2: reduce(m_lsame - 2),
            d_rsame: reduce(reg_bytes(17)),
            m_rsame_m2: reduce(m_rsame - 2),
            m_lsame: reduce(m_lsame),
            m_rsame: reduce(m_rsame),
            d_rdiff: reduce(reg_bytes(25)),
            m_ldiff_m2: reduce(m_ldiff - 2),
            d_ldiff: reduce(reg_bytes(24)),
            m_rdiff_m2: reduce(m_rdiff - 2),
            m_ldiff: reduce(m_ldiff),
            m_rdiff: reduce(m_rdiff),
            m_lcomb1: reduce(reg_bytes(12)),
            m_lcomb2: reduce(reg_bytes(14)),
            m_lcomb3: reduce(reg_bytes(20)),
            m_lcomb4: reduce(reg_bytes(22)),
            m_rcomb1: reduce(reg_bytes(13)),
            m_rcomb2: reduce(reg_bytes(15)),
            m_rcomb3: reduce(reg_bytes(21)),
            m_rcomb4: reduce(reg_bytes(23)),
            m_lapf1_sub: reduce(m_lapf1 - d_apf1),
            m_lapf1: reduce(m_lapf1),
            m_rapf1_sub: reduce(m_rapf1 - d_apf1),
            m_rapf1: reduce(m_rapf1),
            m_lapf2_sub: reduce(m_lapf2 - d_apf2),
            m_lapf2: reduce(m_lapf2),
            m_rapf2_sub: reduce(m_rapf2 - d_apf2),
            m_rapf2: reduce(m_rapf2),
        };
    }

    #[inline(always)]
    fn reverb_addr_for(base: u32, size: u32, cur_off: u32, rel_mod: u32) -> usize {
        let mut off = cur_off + rel_mod;
        if off >= size {
            off -= size;
        }
        ((base + off) as usize) & (SPU_RAM_BYTES - 2)
    }

    #[inline(always)]
    fn reverb_read_cached<const CHECK_IRQ: bool>(
        &mut self,
        base: u32,
        size: u32,
        cur_off: u32,
        rel_mod: u32,
        irq_target: u32,
    ) -> i32 {
        let a = Self::reverb_addr_for(base, size, cur_off, rel_mod);
        if CHECK_IRQ && !self.irq_flag && ((a as u32) & !7) == irq_target {
            self.irq_flag = true;
            self.irq_edge = true;
        }
        i32::from(i16::from_le_bytes([self.ram[a], self.ram[a + 1]]))
    }

    #[inline(always)]
    fn reverb_write_cached<const CHECK_IRQ: bool>(
        &mut self,
        base: u32,
        size: u32,
        cur_off: u32,
        rel_mod: u32,
        val: i32,
        irq_target: u32,
    ) {
        let a = Self::reverb_addr_for(base, size, cur_off, rel_mod);
        let bytes = (val.clamp(-0x8000, 0x7FFF) as i16).to_le_bytes();
        self.ram[a] = bytes[0];
        self.ram[a + 1] = bytes[1];
        if CHECK_IRQ && !self.irq_flag && ((a as u32) & !7) == irq_target {
            self.irq_flag = true;
            self.irq_edge = true;
        }
    }

    fn step_reverb<const CHECK_IRQ: bool, const REVERB_WRITE: bool>(
        &mut self,
        in_l: i32,
        in_r: i32,
        irq_target: u32,
    ) {
        let c = self.reverb_cache;
        let base = c.base;
        let size = c.size;
        let cur_off = if self.reverb_addr >= base && (self.reverb_addr - base) < size {
            self.reverb_addr - base
        } else {
            (self.reverb_addr as i32 - base as i32).rem_euclid(size as i32) as u32
        };

        let r = self.reverb_regs;
        let mul = |a: i32, b: i16| -> i32 { (a * i32::from(b)) >> 15 };

        let v_iir = r[2];
        let v_comb1 = r[3];
        let v_comb2 = r[4];
        let v_comb3 = r[5];
        let v_comb4 = r[6];
        let v_wall = r[7];
        let v_apf1 = r[8];
        let v_apf2 = r[9];

        if REVERB_WRITE || CHECK_IRQ {
            let lin = mul(in_l, r[30]);
            let rin = mul(in_r, r[31]);

            let d_lsame =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.d_lsame, irq_target);
            let prev_lsame =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lsame_m2, irq_target);
            let same_l = mul(lin + mul(d_lsame, v_wall) - prev_lsame, v_iir) + prev_lsame;

            let d_rsame =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.d_rsame, irq_target);
            let prev_rsame =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rsame_m2, irq_target);
            let same_r = mul(rin + mul(d_rsame, v_wall) - prev_rsame, v_iir) + prev_rsame;

            if REVERB_WRITE {
                self.reverb_write_cached::<CHECK_IRQ>(
                    base, size, cur_off, c.m_lsame, same_l, irq_target,
                );
                self.reverb_write_cached::<CHECK_IRQ>(
                    base, size, cur_off, c.m_rsame, same_r, irq_target,
                );
            }

            let d_rdiff =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.d_rdiff, irq_target);
            let prev_ldiff =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_ldiff_m2, irq_target);
            let diff_l = mul(lin + mul(d_rdiff, v_wall) - prev_ldiff, v_iir) + prev_ldiff;

            let d_ldiff =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.d_ldiff, irq_target);
            let prev_rdiff =
                self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rdiff_m2, irq_target);
            let diff_r = mul(rin + mul(d_ldiff, v_wall) - prev_rdiff, v_iir) + prev_rdiff;

            if REVERB_WRITE {
                self.reverb_write_cached::<CHECK_IRQ>(
                    base, size, cur_off, c.m_ldiff, diff_l, irq_target,
                );
                self.reverb_write_cached::<CHECK_IRQ>(
                    base, size, cur_off, c.m_rdiff, diff_r, irq_target,
                );
            }
        }

        let mut lout = mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lcomb1, irq_target),
            v_comb1,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lcomb2, irq_target),
            v_comb2,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lcomb3, irq_target),
            v_comb3,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lcomb4, irq_target),
            v_comb4,
        );
        let mut rout = mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rcomb1, irq_target),
            v_comb1,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rcomb2, irq_target),
            v_comb2,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rcomb3, irq_target),
            v_comb3,
        ) + mul(
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rcomb4, irq_target),
            v_comb4,
        );

        let apf1_l =
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lapf1_sub, irq_target);
        lout -= mul(apf1_l, v_apf1);
        if REVERB_WRITE {
            self.reverb_write_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lapf1, lout, irq_target);
        }
        lout = mul(lout, v_apf1) + apf1_l;

        let apf1_r =
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rapf1_sub, irq_target);
        rout -= mul(apf1_r, v_apf1);
        if REVERB_WRITE {
            self.reverb_write_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rapf1, rout, irq_target);
        }
        rout = mul(rout, v_apf1) + apf1_r;

        let apf2_l =
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lapf2_sub, irq_target);
        lout -= mul(apf2_l, v_apf2);
        if REVERB_WRITE {
            self.reverb_write_cached::<CHECK_IRQ>(base, size, cur_off, c.m_lapf2, lout, irq_target);
        }
        lout = mul(lout, v_apf2) + apf2_l;

        let apf2_r =
            self.reverb_read_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rapf2_sub, irq_target);
        rout -= mul(apf2_r, v_apf2);
        if REVERB_WRITE {
            self.reverb_write_cached::<CHECK_IRQ>(base, size, cur_off, c.m_rapf2, rout, irq_target);
        }
        rout = mul(rout, v_apf2) + apf2_r;

        self.reverb_out_left = mul(lout.clamp(-0x8000, 0x7FFF), self.reverb_vol_left) as i16;
        self.reverb_out_right = mul(rout.clamp(-0x8000, 0x7FFF), self.reverb_vol_right) as i16;

        let next = self.reverb_addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
        self.reverb_addr = if next < base { base } else { next };
    }

    fn catch_up_samples<const CHECK_IRQ: bool>(&mut self, samples: usize, out: &mut Vec<i16>) {
        // Hoist per-batch invariants (registers never change inside catch_up).
        let spu_cnt = self.spu_cnt;
        let noise_step = 4 + i32::from((spu_cnt >> 8) & 3);
        let noise_reload = 0x2_0000i32 >> u32::from((spu_cnt >> 10) & 0x0F);
        let main_vol_sweep = ((self.main_vol_left.reg | self.main_vol_right.reg) & 0x8000) != 0;
        let non = self.non;
        let pmon = self.pmon & !1;
        let cd_en = (spu_cnt & 1) != 0;
        let reverb_write_en = (spu_cnt & (1 << 7)) != 0;
        let cd_rev = reverb_write_en && (spu_cnt & (1 << 2)) != 0;
        let eon = if reverb_write_en { self.eon } else { 0 };
        let reverb_active =
            reverb_write_en || self.reverb_vol_left != 0 || self.reverb_vol_right != 0 || CHECK_IRQ;
        let reverb_base_bytes = u32::from(self.reverb_base) << 3;
        let muted = (spu_cnt & 0xC000) != 0xC000;
        let irq_target = (u32::from(self.irq_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
        let irq_in_cap = CHECK_IRQ && irq_target < 0x1000;
        let irq_cap_mask = irq_target & 0x3F8;

        if reverb_active && self.reverb_cache.dirty {
            self.rebuild_reverb_cache();
        }

        // Identify voices that need per-sample work vs completely static silent voices.
        let mut active_mask = 0u32;
        let mut vol_sweep_mask = 0u32;
        for (i, v) in self.voices.iter_mut().enumerate() {
            let bit = 1u32 << i;
            let has_sweep = ((v.vol_left.reg | v.vol_right.reg) & 0x8000) != 0;
            if has_sweep {
                vol_sweep_mask |= bit;
            }
            if !v.has_block
                || v.adsr_phase != AdsrPhase::Off
                || v.envx != 0
                || v.pitch != 0
                || v.pitch_counter >= (28 << 12)
                || has_sweep
            {
                active_mask |= bit;
            } else {
                v.last_out = 0;
            }
        }

        let start = out.len();
        out.resize(start + samples * 2, 0);

        // Determine if chunked voice-outer execution is safe: either IRQ9 is unarmed, or
        // `irq_target` is guaranteed outside capture RAM and active reverb RAM (per-voice
        // reachability is checked per chunk below).
        let irq_global_safe =
            !CHECK_IRQ || (!irq_in_cap && (!reverb_active || irq_target < reverb_base_bytes));

        if irq_global_safe && samples >= 4 && active_mask != 0 {
            const CHUNK: usize = 128;
            let ram_safe_end =
                if reverb_write_en { reverb_base_bytes } else { SPU_RAM_BYTES as u32 };
            let irq_block = irq_target & !15;

            let mut mix_l = [0i32; CHUNK];
            let mut mix_r = [0i32; CHUNK];
            let mut rev_l = [0i32; CHUNK];
            let mut rev_r = [0i32; CHUNK];
            let mut v1_cap = [0i16; CHUNK];
            let mut v3_cap = [0i16; CHUNK];
            let mut noise_buf = [0i16; CHUNK];
            let mut pmon_buf = [0i16; CHUNK];

            let mut offset = 0usize;
            while offset < samples {
                let chunk_len = (samples - offset).min(CHUNK);

                // Check whether all active voices stay clear of capture buffers (0x0000..0x0FFF),
                // active reverb RAM, and (when CHECK_IRQ) `irq_target` for this chunk.
                let mut ram_safe = chunk_len >= 4 && ram_safe_end >= 0x1000;
                if ram_safe {
                    let mut m = active_mask;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let bit = 1u32 << i;
                        let v = &self.voices[i];
                        let use_pmon = (pmon & bit) != 0;
                        let max_step =
                            if use_pmon { 0x4000u32 } else { u32::from(v.pitch).min(0x4000) };
                        let max_pc =
                            u64::from(v.pitch_counter) + (chunk_len as u64) * u64::from(max_step);
                        if v.has_block && max_pc < (28 << 12) {
                            // Voice stays inside its already-decoded 28-sample block: zero RAM reads.
                            continue;
                        }
                        let adv_blocks = ((max_pc >> 12) / 28) as u32;
                        let span = adv_blocks.saturating_add(1).saturating_mul(16);
                        let cur = v.cur_addr & (SPU_RAM_BYTES as u32 - 16);
                        if cur < 0x1000
                            || cur.saturating_add(span) > ram_safe_end
                            || (CHECK_IRQ
                                && irq_block >= cur
                                && irq_block < cur.saturating_add(span))
                        {
                            ram_safe = false;
                            break;
                        }
                        // Check whether any block reachable from `cur` can jump to `repeat_addr`
                        // before a `flags & 4` (loop start) updates `repeat_addr` to a safe address.
                        let rep = (u32::from(v.repeat_addr) << 3) & (SPU_RAM_BYTES as u32 - 16);
                        let rep_safe = rep >= 0x1000
                            && rep.saturating_add(span) <= ram_safe_end
                            && (!CHECK_IRQ
                                || irq_block < rep
                                || irq_block >= rep.saturating_add(span));
                        if !rep_safe {
                            let mut can_jump_old_rep = false;
                            let mut overridden = false;
                            if v.has_block {
                                if (v.block_flags & 1) != 0 {
                                    can_jump_old_rep = true;
                                }
                            } else {
                                let fl = self.ram[(cur as usize) + 1];
                                if (fl & 4) != 0 {
                                    overridden = true;
                                } else if (fl & 1) != 0 && adv_blocks > 0 {
                                    can_jump_old_rep = true;
                                }
                            }
                            if !can_jump_old_rep && !overridden {
                                for b in 1..=adv_blocks {
                                    let baddr = (cur + b * 16) as usize;
                                    let fl = self.ram[baddr + 1];
                                    if (fl & 4) != 0 {
                                        break;
                                    }
                                    if (fl & 1) != 0 && b < adv_blocks {
                                        can_jump_old_rep = true;
                                        break;
                                    }
                                }
                            }
                            if can_jump_old_rep {
                                ram_safe = false;
                                break;
                            }
                        }
                    }
                }

                if !ram_safe {
                    // Fall back to exact sample-by-sample execution for this chunk.
                    let slice = &mut out[start + offset * 2..start + (offset + chunk_len) * 2];
                    self.catch_up_sample_by_sample::<CHECK_IRQ>(
                        slice,
                        &mut active_mask,
                        vol_sweep_mask,
                        noise_step,
                        noise_reload,
                        main_vol_sweep,
                        non,
                        pmon,
                        eon,
                        cd_en,
                        cd_rev,
                        reverb_write_en,
                        reverb_active,
                        reverb_base_bytes,
                        muted,
                        irq_target,
                        irq_in_cap,
                        irq_cap_mask,
                    );
                    offset += chunk_len;
                    continue;
                }

                // Step noise generator for the chunk.
                if (non & active_mask) != 0 {
                    for slot in &mut noise_buf[..chunk_len] {
                        self.noise_timer -= noise_step;
                        if self.noise_timer < 0 {
                            let n = self.noise_level as u16;
                            let parity = ((n >> 15) ^ (n >> 12) ^ (n >> 11) ^ (n >> 10) ^ 1) & 1;
                            self.noise_level = ((n << 1) | parity) as i16;
                            self.noise_timer += noise_reload;
                            if self.noise_timer < 0 {
                                self.noise_timer += noise_reload;
                            }
                        }
                        *slot = self.noise_level;
                    }
                } else {
                    let total_dec = (chunk_len as i32) * noise_step;
                    if self.noise_timer >= total_dec {
                        self.noise_timer -= total_dec;
                    } else {
                        for _ in 0..chunk_len {
                            self.noise_timer -= noise_step;
                            if self.noise_timer < 0 {
                                let n = self.noise_level as u16;
                                let parity =
                                    ((n >> 15) ^ (n >> 12) ^ (n >> 11) ^ (n >> 10) ^ 1) & 1;
                                self.noise_level = ((n << 1) | parity) as i16;
                                self.noise_timer += noise_reload;
                                if self.noise_timer < 0 {
                                    self.noise_timer += noise_reload;
                                }
                            }
                        }
                    }
                }

                mix_l[..chunk_len].fill(0);
                mix_r[..chunk_len].fill(0);
                if reverb_write_en {
                    rev_l[..chunk_len].fill(0);
                    rev_r[..chunk_len].fill(0);
                }
                v1_cap[..chunk_len].fill(0);
                v3_cap[..chunk_len].fill(0);

                let prev_active_mask = active_mask;
                let mut mask = active_mask;
                while mask != 0 {
                    let i = mask.trailing_zeros() as usize;
                    let bit = 1u32 << i;
                    mask &= mask - 1;

                    let v = &mut self.voices[i];
                    if !v.has_block {
                        Self::decode_adpcm_block_no_irq(v, &self.ram);
                    }

                    let has_sweep = (vol_sweep_mask & bit) != 0;
                    let is_noise = (non & bit) != 0;
                    let is_eon = (eon & bit) != 0;
                    let use_pmon = (pmon & bit) != 0 && (prev_active_mask & (bit >> 1)) != 0;
                    let save_pmon = i < 23 && (pmon & (bit << 1)) != 0;

                    if !has_sweep
                        && !use_pmon
                        && !save_pmon
                        && v.adsr_phase == AdsrPhase::Off
                        && v.envx == 0
                    {
                        // Silent voice fast-advance across the entire chunk (0 per-sample work!).
                        v.last_out = 0;
                        let step = u32::from(v.pitch).min(0x4000);
                        if step == 0 && v.pitch_counter < (28 << 12) {
                            active_mask &= !bit;
                        } else if step > 0 && v.pitch_counter < (28 << 12) {
                            let mut pc = v.pitch_counter;
                            let mut k = 0usize;
                            while k < chunk_len {
                                let rem = (((28 << 12) - 1 - pc) / step) as usize + 1;
                                let advance = rem.min(chunk_len - k);
                                pc += (advance as u32) * step;
                                k += advance;
                                if pc >= (28 << 12) {
                                    v.pitch_counter = pc;
                                    Self::advance_voice_block_no_irq(
                                        v,
                                        &self.ram,
                                        &mut self.endx,
                                        bit,
                                    );
                                    pc = v.pitch_counter;
                                }
                            }
                            v.pitch_counter = pc;
                        } else {
                            for _ in 0..chunk_len {
                                v.pitch_counter = v.pitch_counter.wrapping_add(step);
                                if v.pitch_counter >= (28 << 12) {
                                    Self::advance_voice_block_no_irq(
                                        v,
                                        &self.ram,
                                        &mut self.endx,
                                        bit,
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    if !has_sweep
                        && !is_noise
                        && !use_pmon
                        && !save_pmon
                        && v.pitch_counter < (28 << 12)
                    {
                        let is_steady = v.envx != 0
                            && (v.adsr_phase == AdsrPhase::Off
                                || (v.adsr_phase == AdsrPhase::Sustain
                                    && ((v.adsr2 >> 6) & 0x7F) == 0x7F
                                    && (v.adsr_counter & 0x8000) == 0));
                        if is_steady && i != 1 && i != 3 {
                            if is_eon {
                                Self::render_adpcm_steady::<true>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                );
                            } else {
                                Self::render_adpcm_steady::<false>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                );
                            }
                        } else if i == 1 {
                            if is_eon {
                                Self::render_adpcm_adsr::<true, true>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                    &mut v1_cap[..chunk_len],
                                );
                            } else {
                                Self::render_adpcm_adsr::<false, true>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                    &mut v1_cap[..chunk_len],
                                );
                            }
                        } else if i == 3 {
                            if is_eon {
                                Self::render_adpcm_adsr::<true, true>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                    &mut v3_cap[..chunk_len],
                                );
                            } else {
                                Self::render_adpcm_adsr::<false, true>(
                                    v,
                                    &self.ram,
                                    &mut self.endx,
                                    bit,
                                    &mut mix_l[..chunk_len],
                                    &mut mix_r[..chunk_len],
                                    &mut rev_l[..chunk_len],
                                    &mut rev_r[..chunk_len],
                                    &mut v3_cap[..chunk_len],
                                );
                            }
                        } else if is_eon {
                            Self::render_adpcm_adsr::<true, false>(
                                v,
                                &self.ram,
                                &mut self.endx,
                                bit,
                                &mut mix_l[..chunk_len],
                                &mut mix_r[..chunk_len],
                                &mut rev_l[..chunk_len],
                                &mut rev_r[..chunk_len],
                                &mut [],
                            );
                        } else {
                            Self::render_adpcm_adsr::<false, false>(
                                v,
                                &self.ram,
                                &mut self.endx,
                                bit,
                                &mut mix_l[..chunk_len],
                                &mut mix_r[..chunk_len],
                                &mut rev_l[..chunk_len],
                                &mut rev_r[..chunk_len],
                                &mut [],
                            );
                        }
                    } else {
                        let cap_out = if i == 1 {
                            Some(&mut v1_cap[..chunk_len])
                        } else if i == 3 {
                            Some(&mut v3_cap[..chunk_len])
                        } else {
                            None
                        };
                        Self::render_voice_general(
                            v,
                            &self.ram,
                            &mut self.endx,
                            bit,
                            is_noise,
                            has_sweep,
                            is_eon,
                            use_pmon,
                            save_pmon,
                            &noise_buf[..chunk_len],
                            &mut pmon_buf[..chunk_len],
                            &mut mix_l[..chunk_len],
                            &mut mix_r[..chunk_len],
                            &mut rev_l[..chunk_len],
                            &mut rev_r[..chunk_len],
                            cap_out,
                        );
                    }
                }

                // Post-voice mix: CD audio, capture buffers, reverb, and main volume output.
                let has_cd = !self.cd_audio_fifo.is_empty();
                let out_slice = &mut out[start + offset * 2..start + (offset + chunk_len) * 2];
                for (k, frame) in out_slice.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    if main_vol_sweep {
                        self.main_vol_left.step();
                        self.main_vol_right.step();
                    }

                    let (cd_l, cd_r) = if has_cd {
                        self.cd_audio_fifo.pop_front().unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };

                    let cap = self.capture_pos & 0x3FE;
                    let b0 = (cd_l as u16).to_le_bytes();
                    self.ram[cap] = b0[0];
                    self.ram[cap + 1] = b0[1];
                    let b1 = (cd_r as u16).to_le_bytes();
                    self.ram[0x400 + cap] = b1[0];
                    self.ram[0x400 + cap + 1] = b1[1];
                    let b2 = (v1_cap[k] as u16).to_le_bytes();
                    self.ram[0x800 + cap] = b2[0];
                    self.ram[0x800 + cap + 1] = b2[1];
                    let b3 = (v3_cap[k] as u16).to_le_bytes();
                    self.ram[0xC00 + cap] = b3[0];
                    self.ram[0xC00 + cap + 1] = b3[1];
                    self.capture_pos = (self.capture_pos + 2) & 0x3FF;

                    let mut ml = mix_l[k];
                    let mut mr = mix_r[k];
                    let mut rl = rev_l[k];
                    let mut rr = rev_r[k];
                    if cd_en && (cd_l != 0 || cd_r != 0) {
                        let cdl = (i32::from(cd_l) * i32::from(self.cd_vol_left)) >> 15;
                        let cdr = (i32::from(cd_r) * i32::from(self.cd_vol_right)) >> 15;
                        ml += cdl;
                        mr += cdr;
                        if cd_rev {
                            rl += cdl;
                            rr += cdr;
                        }
                    }

                    self.reverb_phase = !self.reverb_phase;
                    if self.reverb_phase {
                        if !reverb_active {
                            self.reverb_out_left = 0;
                            self.reverb_out_right = 0;
                            let next =
                                self.reverb_addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
                            self.reverb_addr =
                                if next < reverb_base_bytes { reverb_base_bytes } else { next };
                        } else if reverb_write_en {
                            self.step_reverb::<false, true>(
                                rl.clamp(-0x8000, 0x7FFF),
                                rr.clamp(-0x8000, 0x7FFF),
                                irq_target,
                            );
                        } else {
                            self.step_reverb::<false, false>(0, 0, irq_target);
                        }
                    }

                    if !muted {
                        let dry_l = (ml.clamp(-0x8000, 0x7FFF)
                            * i32::from(self.main_vol_left.current))
                            >> 15;
                        let dry_r = (mr.clamp(-0x8000, 0x7FFF)
                            * i32::from(self.main_vol_right.current))
                            >> 15;
                        frame[0] =
                            (dry_l + i32::from(self.reverb_out_left)).clamp(-0x8000, 0x7FFF) as i16;
                        frame[1] = (dry_r + i32::from(self.reverb_out_right)).clamp(-0x8000, 0x7FFF)
                            as i16;
                    }
                }

                offset += chunk_len;
            }
            return;
        }

        self.catch_up_sample_by_sample::<CHECK_IRQ>(
            &mut out[start..],
            &mut active_mask,
            vol_sweep_mask,
            noise_step,
            noise_reload,
            main_vol_sweep,
            non,
            pmon,
            eon,
            cd_en,
            cd_rev,
            reverb_write_en,
            reverb_active,
            reverb_base_bytes,
            muted,
            irq_target,
            irq_in_cap,
            irq_cap_mask,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn catch_up_sample_by_sample<const CHECK_IRQ: bool>(
        &mut self,
        out_slice: &mut [i16],
        active_mask: &mut u32,
        vol_sweep_mask: u32,
        noise_step: i32,
        noise_reload: i32,
        main_vol_sweep: bool,
        non: u32,
        pmon: u32,
        eon: u32,
        cd_en: bool,
        cd_rev: bool,
        reverb_write_en: bool,
        reverb_active: bool,
        reverb_base_bytes: u32,
        muted: bool,
        irq_target: u32,
        irq_in_cap: bool,
        irq_cap_mask: u32,
    ) {
        for frame in out_slice.as_chunks_mut::<2>().0 {
            // Step noise generator.
            self.noise_timer -= noise_step;
            if self.noise_timer < 0 {
                let n = self.noise_level as u16;
                let parity = ((n >> 15) ^ (n >> 12) ^ (n >> 11) ^ (n >> 10) ^ 1) & 1;
                self.noise_level = ((n << 1) | parity) as i16;
                self.noise_timer += noise_reload;
                if self.noise_timer < 0 {
                    self.noise_timer += noise_reload;
                }
            }

            if main_vol_sweep {
                self.main_vol_left.step();
                self.main_vol_right.step();
            }

            let mut mix_l = 0i32;
            let mut mix_r = 0i32;
            let mut rev_in_l = 0i32;
            let mut rev_in_r = 0i32;

            let mut mask = *active_mask;
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                let bit = 1u32 << i;
                mask &= mask - 1;

                if !self.voices[i].has_block {
                    self.decode_adpcm_block::<CHECK_IRQ>(i, irq_target);
                }

                let prev_voice_out =
                    if (pmon & bit) != 0 { self.voices[i - 1].last_out } else { 0 };

                let v = &mut self.voices[i];
                if (vol_sweep_mask & bit) != 0 {
                    v.vol_left.step();
                    v.vol_right.step();
                }

                if v.adsr_phase == AdsrPhase::Off && v.envx == 0 {
                    v.last_out = 0;
                    if v.pitch == 0 && v.pitch_counter < (28 << 12) {
                        if (vol_sweep_mask & bit) == 0 {
                            *active_mask &= !bit;
                        }
                        continue;
                    }
                    let step_clamped = if prev_voice_out != 0 {
                        let factor = i32::from(prev_voice_out) + 0x8000;
                        let step = ((i32::from(v.pitch as i16) * factor) >> 15) & 0xFFFF;
                        (step as u32).min(0x4000)
                    } else {
                        u32::from(v.pitch).min(0x4000)
                    };
                    v.pitch_counter = v.pitch_counter.wrapping_add(step_clamped);
                    if v.pitch_counter >= (28 << 12) {
                        self.advance_voice_block::<CHECK_IRQ>(i, irq_target);
                    }
                    continue;
                }

                let env_sample = if v.envx == 0 {
                    0i16
                } else {
                    let raw_sample = if (non & bit) != 0 {
                        self.noise_level
                    } else {
                        let idx = ((v.pitch_counter >> 12) as usize).min(27);
                        let frac = ((v.pitch_counter >> 4) & 0xFF) as usize;
                        let [g0, g1, g2, g3] = GAUSS_QUAD[frac];
                        let win = &v.samples[idx..idx + 4];
                        let out = ((i32::from(g0) * i32::from(win[0])) >> 15)
                            + ((i32::from(g1) * i32::from(win[1])) >> 15)
                            + ((i32::from(g2) * i32::from(win[2])) >> 15)
                            + ((i32::from(g3) * i32::from(win[3])) >> 15);
                        out.clamp(-0x8000, 0x7FFF) as i16
                    };
                    let es = ((i32::from(raw_sample) * i32::from(v.envx)) >> 15) as i16;
                    let es32 = i32::from(es);
                    let vl = (es32 * i32::from(v.vol_left.current)) >> 15;
                    let vr = (es32 * i32::from(v.vol_right.current)) >> 15;
                    mix_l += vl;
                    mix_r += vr;
                    if (eon & bit) != 0 {
                        rev_in_l += vl;
                        rev_in_r += vr;
                    }
                    es
                };

                v.last_out = env_sample;
                v.step_adsr();

                let step_clamped = if prev_voice_out != 0 {
                    let factor = i32::from(prev_voice_out) + 0x8000;
                    let step = ((i32::from(v.pitch as i16) * factor) >> 15) & 0xFFFF;
                    (step as u32).min(0x4000)
                } else {
                    u32::from(v.pitch).min(0x4000)
                };
                v.pitch_counter = v.pitch_counter.wrapping_add(step_clamped);
                if v.pitch_counter >= (28 << 12) {
                    self.advance_voice_block::<CHECK_IRQ>(i, irq_target);
                }
            }

            // CD-ROM / XA audio input.
            let (cd_l, cd_r) = self.cd_audio_fifo.pop_front().unwrap_or((0, 0));

            // Write 4 capture buffers in first 4 KiB of SPU RAM.
            let cap = self.capture_pos & 0x3FE;
            let voice1_cap = self.voices[1].last_out;
            let voice3_cap = self.voices[3].last_out;
            let b0 = (cd_l as u16).to_le_bytes();
            self.ram[cap] = b0[0];
            self.ram[cap + 1] = b0[1];
            let b1 = (cd_r as u16).to_le_bytes();
            self.ram[0x400 + cap] = b1[0];
            self.ram[0x400 + cap + 1] = b1[1];
            let b2 = (voice1_cap as u16).to_le_bytes();
            self.ram[0x800 + cap] = b2[0];
            self.ram[0x800 + cap + 1] = b2[1];
            let b3 = (voice3_cap as u16).to_le_bytes();
            self.ram[0xC00 + cap] = b3[0];
            self.ram[0xC00 + cap + 1] = b3[1];
            if irq_in_cap && !self.irq_flag && ((cap as u32) & !7) == irq_cap_mask {
                self.irq_flag = true;
                self.irq_edge = true;
            }
            self.capture_pos = (self.capture_pos + 2) & 0x3FF;

            if cd_en && (cd_l != 0 || cd_r != 0) {
                let cdl = (i32::from(cd_l) * i32::from(self.cd_vol_left)) >> 15;
                let cdr = (i32::from(cd_r) * i32::from(self.cd_vol_right)) >> 15;
                mix_l += cdl;
                mix_r += cdr;
                if cd_rev {
                    rev_in_l += cdl;
                    rev_in_r += cdr;
                }
            }

            // Reverb runs at 22.05 kHz (every 2nd 44.1 kHz cycle).
            self.reverb_phase = !self.reverb_phase;
            if self.reverb_phase {
                if !reverb_active {
                    self.reverb_out_left = 0;
                    self.reverb_out_right = 0;
                    let next = self.reverb_addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
                    self.reverb_addr =
                        if next < reverb_base_bytes { reverb_base_bytes } else { next };
                } else if reverb_write_en {
                    self.step_reverb::<CHECK_IRQ, true>(
                        rev_in_l.clamp(-0x8000, 0x7FFF),
                        rev_in_r.clamp(-0x8000, 0x7FFF),
                        irq_target,
                    );
                } else {
                    self.step_reverb::<CHECK_IRQ, false>(
                        rev_in_l.clamp(-0x8000, 0x7FFF),
                        rev_in_r.clamp(-0x8000, 0x7FFF),
                        irq_target,
                    );
                }
            }

            if !muted {
                let dry_l =
                    (mix_l.clamp(-0x8000, 0x7FFF) * i32::from(self.main_vol_left.current)) >> 15;
                let dry_r =
                    (mix_r.clamp(-0x8000, 0x7FFF) * i32::from(self.main_vol_right.current)) >> 15;
                frame[0] = (dry_l + i32::from(self.reverb_out_left)).clamp(-0x8000, 0x7FFF) as i16;
                frame[1] = (dry_r + i32::from(self.reverb_out_right)).clamp(-0x8000, 0x7FFF) as i16;
            }
        }
    }

    /// Catch SPU audio generation up to CPU cycle `cycle`, pushing stereo `i16` frames into `out`.
    pub fn catch_up(&mut self, cycle: u64, out: &mut Vec<i16>) {
        let delta = cycle.saturating_sub(self.last_cycle);
        self.last_cycle = cycle;
        let total = self.cycle_rem + delta;
        let samples = total / CYCLES_PER_SAMPLE;
        self.cycle_rem = total % CYCLES_PER_SAMPLE;
        if samples == 0 {
            return;
        }
        if self.irq_armed() {
            self.catch_up_samples::<true>(samples as usize, out);
        } else {
            self.catch_up_samples::<false>(samples as usize, out);
        }
    }

    /// Returns and clears any pending SPU IRQ9 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_edge)
    }

    /// Immutable view of 512 KiB SPU RAM.
    #[inline]
    pub fn ram(&self) -> &[u8] {
        self.ram.as_slice()
    }

    /// Format a compact diagnostic summary of SPU control, reverb, and active voices.
    pub fn debug_summary(&self) -> String {
        use std::fmt::Write;
        let mut page_nz = [0usize; 8];
        for (p, slot) in page_nz.iter_mut().enumerate() {
            *slot = self.ram[p * 65536..(p + 1) * 65536].iter().filter(|&&b| b != 0).count();
        }
        let mut s = format!(
            "spu: cnt=0x{:04X} irqa=0x{:05X} irqf={} mvol=({},{}) cdvol=({},{}) rvol=({},{}) rbase=0x{:05X} cd_fifo={} eon=0x{:06X} non=0x{:06X} pmon=0x{:06X} endx=0x{:06X} ram_nz={:?}\n",
            self.spu_cnt,
            u32::from(self.irq_addr) << 3,
            self.irq_flag,
            self.main_vol_left.current,
            self.main_vol_right.current,
            self.cd_vol_left,
            self.cd_vol_right,
            self.reverb_vol_left,
            self.reverb_vol_right,
            u32::from(self.reverb_base) << 3,
            self.cd_audio_fifo.len(),
            self.eon,
            self.non,
            self.pmon,
            self.endx,
            page_nz,
        );
        for (i, v) in self.voices.iter().enumerate() {
            if v.adsr_phase != AdsrPhase::Off || v.envx != 0 {
                let a = (v.cur_addr as usize) & (SPU_RAM_BYTES - 16);
                let blk = &self.ram[a..a + 16];
                let _ = writeln!(
                    s,
                    "  v{:02}: phase={:?} envx={} pitch=0x{:04X} vol=({},{}) start=0x{:05X} cur=0x{:05X} rep=0x{:05X} flags=0x{:02X} adsr=({:04X},{:04X}) hdr={:02X} {:02X} data={:02X}{:02X}{:02X}{:02X} dec=[{},{},{},{}]",
                    i,
                    v.adsr_phase,
                    v.envx,
                    v.pitch,
                    v.vol_left.current,
                    v.vol_right.current,
                    u32::from(v.start_addr) << 3,
                    v.cur_addr,
                    u32::from(v.repeat_addr) << 3,
                    v.block_flags,
                    v.adsr1,
                    v.adsr2,
                    blk[0],
                    blk[1],
                    blk[2],
                    blk[3],
                    blk[4],
                    blk[5],
                    v.samples[3],
                    v.samples[4],
                    v.samples[5],
                    v.samples[6],
                );
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_fifo_write_and_dma_read_roundtrip_spu_ram() {
        let mut spu = Spu::new();
        spu.write16(0x1AC, 4); // RAM_CTRL = 512 KiB
        spu.write16(0x1A6, 0x0200); // TSA = 0x1000
        spu.write16(0x1A8, 0x1234);
        spu.write16(0x1A8, 0x5678);
        spu.write16(0x1AA, 0x8010); // SPU enable + Manual Write

        spu.write16(0x1A6, 0x0200); // reset TSA to 0x1000
        assert_eq!(spu.read_dma_word(), 0x5678_1234);
    }

    #[test]
    fn spu_irq9_fires_when_dma_accesses_irq_address() {
        let mut spu = Spu::new();
        spu.write16(0x1A4, 0x0200); // IRQA = 0x1000
        spu.write16(0x1AA, 0x8040 | 0x0020); // SPU enable + IRQ9 enable + DMA write
        spu.write16(0x1A6, 0x0200); // TSA = 0x1000
        spu.write_dma_word(0xDEAD_BEEF);
        assert!(spu.take_irq());
        assert_ne!(spu.read16(0x1AE) & (1 << 6), 0);
    }

    #[test]
    fn spu_catch_up_generates_exact_44100hz_sample_count() {
        let mut spu = Spu::new();
        let mut out = Vec::new();
        spu.catch_up(768 * 100 + 500, &mut out);
        assert_eq!(out.len(), 200); // 100 stereo pairs
        spu.catch_up(768 * 101, &mut out);
        assert_eq!(out.len(), 202); // 1 more stereo pair from remainder
    }

    #[test]
    fn cd_audio_fifo_holds_full_18900hz_mono_xa_sector_without_truncation() {
        let mut spu = Spu::new();
        spu.write16(0x1AA, 0xC001); // SPU enable, unmute, CD audio enable
        spu.write16(0x180, 0x3FFF); // main vol L
        spu.write16(0x182, 0x3FFF); // main vol R
        spu.write16(0x1B0, 0x7FFF); // CD vol L
        spu.write16(0x1B2, 0x7FFF); // CD vol R
        // Push 9,408 samples (18.9 kHz mono XA sector expanded to 44.1 kHz).
        for i in 0..9_408i16 {
            spu.push_cd_audio(if i == 9_407 { 16_000 } else { 100 }, 100);
        }
        let mut out = Vec::new();
        spu.catch_up(CYCLES_PER_SAMPLE * 9_408, &mut out);
        assert_eq!(out.len(), 9_408 * 2);
        // The final sample (index 9407) must survive instead of being silently dropped.
        assert!(out[9_407 * 2] > 5_000, "tail XA sample was truncated: {}", out[9_407 * 2]);
    }

    // Verbatim reference implementation of the pre-optimization SPU for bit-exact equivalence tests.
    mod reference {
        use super::{ADPCM_FILTERS, AdsrPhase, CYCLES_PER_SAMPLE, SPU_RAM_BYTES, VolumeChannel};
        use std::collections::VecDeque;

        fn ref_step_envelope(
            level: i16,
            mut counter: u32,
            shift: u32,
            step_val: i32,
            exponential: bool,
            decreasing: bool,
            negative: bool,
        ) -> (i16, u32) {
            let mut step = 7 - step_val;
            if decreasing ^ negative {
                step = !step;
            }
            step <<= 11u32.saturating_sub(shift);

            let mut inc = 0x8000u32 >> shift.saturating_sub(11).min(31);
            if exponential && !decreasing && level > 0x6000 {
                if shift < 10 {
                    step >>= 2;
                } else if shift >= 11 {
                    inc >>= 2;
                } else {
                    step >>= 1;
                    inc >>= 1;
                }
            } else if exponential && decreasing {
                step = (step * i32::from(level)) >> 15;
            }

            if ((step_val as u32) | (shift << 2)) != 0x7F {
                inc = inc.max(1);
            }

            counter = counter.wrapping_add(inc);
            if (counter & 0x8000) == 0 {
                return (level, counter);
            }
            counter = 0;

            let sum = i32::from(level) + step;
            let clamped = if !decreasing {
                sum.clamp(-0x8000, 0x7FFF)
            } else if negative {
                sum.clamp(-0x8000, 0)
            } else {
                sum.clamp(0, 0x7FFF)
            };
            (clamped as i16, counter)
        }

        fn ref_vol_step(vc: &mut VolumeChannel) {
            if (vc.reg & 0x8000) == 0 {
                return;
            }
            let exponential = (vc.reg & (1 << 14)) != 0;
            let decreasing = (vc.reg & (1 << 13)) != 0;
            let negative = (vc.reg & (1 << 12)) != 0;
            let shift = u32::from((vc.reg >> 2) & 0x1F);
            let step_val = i32::from(vc.reg & 3);
            let (next_val, next_ctr) = ref_step_envelope(
                vc.current,
                vc.counter,
                shift,
                step_val,
                exponential,
                decreasing,
                negative,
            );
            vc.current = next_val;
            vc.counter = next_ctr;
        }

        #[derive(Clone)]
        pub struct RefVoice {
            pub vol_left: VolumeChannel,
            pub vol_right: VolumeChannel,
            pub pitch: u16,
            pub start_addr: u16,
            pub repeat_addr: u16,
            pub adsr1: u16,
            pub adsr2: u16,
            pub envx: i16,
            pub adsr_phase: AdsrPhase,
            pub adsr_counter: u32,
            pub cur_addr: u32,
            pub pitch_counter: u32,
            pub decoded: [i16; 28],
            pub prev_tail: [i16; 3],
            pub hist1: i32,
            pub hist2: i32,
            pub block_flags: u8,
            pub has_block: bool,
            pub last_out: i16,
        }

        impl Default for RefVoice {
            fn default() -> Self {
                Self {
                    vol_left: VolumeChannel::default(),
                    vol_right: VolumeChannel::default(),
                    pitch: 0,
                    start_addr: 0,
                    repeat_addr: 0,
                    adsr1: 0,
                    adsr2: 0,
                    envx: 0,
                    adsr_phase: AdsrPhase::Off,
                    adsr_counter: 0,
                    cur_addr: 0,
                    pitch_counter: 0,
                    decoded: [0; 28],
                    prev_tail: [0; 3],
                    hist1: 0,
                    hist2: 0,
                    block_flags: 0,
                    has_block: false,
                    last_out: 0,
                }
            }
        }

        impl RefVoice {
            fn key_on(&mut self) {
                self.cur_addr = (u32::from(self.start_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
                self.pitch_counter = 0;
                self.adsr_phase = AdsrPhase::Attack;
                self.adsr_counter = 0;
                self.envx = 0;
                self.hist1 = 0;
                self.hist2 = 0;
                self.prev_tail = [0; 3];
                self.decoded = [0; 28];
                self.has_block = false;
            }

            fn key_off(&mut self) {
                if self.adsr_phase != AdsrPhase::Off {
                    self.adsr_phase = AdsrPhase::Release;
                    self.adsr_counter = 0;
                }
            }

            fn step_adsr(&mut self) {
                match self.adsr_phase {
                    AdsrPhase::Off => {}
                    AdsrPhase::Attack => {
                        let exp = (self.adsr1 & (1 << 15)) != 0;
                        let shift = u32::from((self.adsr1 >> 10) & 0x1F);
                        let step = i32::from((self.adsr1 >> 8) & 3);
                        let (lvl, ctr) = ref_step_envelope(
                            self.envx,
                            self.adsr_counter,
                            shift,
                            step,
                            exp,
                            false,
                            false,
                        );
                        self.envx = lvl;
                        self.adsr_counter = ctr;
                        if self.envx == 0x7FFF {
                            self.adsr_phase = AdsrPhase::Decay;
                            self.adsr_counter = 0;
                        }
                    }
                    AdsrPhase::Decay => {
                        let shift = u32::from((self.adsr1 >> 4) & 0x0F);
                        let sustain_level =
                            ((i32::from(self.adsr1 & 0x0F) + 1) * 0x800).min(0x7FFF) as i16;
                        let (lvl, ctr) = ref_step_envelope(
                            self.envx,
                            self.adsr_counter,
                            shift,
                            0,
                            true,
                            true,
                            false,
                        );
                        self.envx = lvl;
                        self.adsr_counter = ctr;
                        if self.envx <= sustain_level {
                            self.adsr_phase = AdsrPhase::Sustain;
                            self.adsr_counter = 0;
                        }
                    }
                    AdsrPhase::Sustain => {
                        let exp = (self.adsr2 & (1 << 15)) != 0;
                        let dec = (self.adsr2 & (1 << 14)) != 0;
                        let shift = u32::from((self.adsr2 >> 8) & 0x1F);
                        let step = i32::from((self.adsr2 >> 6) & 3);
                        let (lvl, ctr) = ref_step_envelope(
                            self.envx,
                            self.adsr_counter,
                            shift,
                            step,
                            exp,
                            dec,
                            false,
                        );
                        self.envx = lvl;
                        self.adsr_counter = ctr;
                    }
                    AdsrPhase::Release => {
                        let exp = (self.adsr2 & (1 << 5)) != 0;
                        let shift = u32::from(self.adsr2 & 0x1F);
                        let (lvl, ctr) = ref_step_envelope(
                            self.envx,
                            self.adsr_counter,
                            shift,
                            0,
                            exp,
                            true,
                            false,
                        );
                        self.envx = lvl;
                        self.adsr_counter = ctr;
                        if self.envx <= 0 {
                            self.envx = 0;
                            self.adsr_phase = AdsrPhase::Off;
                        }
                    }
                }
            }
        }

        #[derive(Clone)]
        pub struct RefSpu {
            pub ram: Box<[u8; SPU_RAM_BYTES]>,
            pub voices: [RefVoice; 24],
            pub main_vol_left: VolumeChannel,
            pub main_vol_right: VolumeChannel,
            pub reverb_vol_left: i16,
            pub reverb_vol_right: i16,
            pub cd_vol_left: i16,
            pub cd_vol_right: i16,
            pub ext_vol_left: i16,
            pub ext_vol_right: i16,
            pub kon: u32,
            pub kof: u32,
            pub pmon: u32,
            pub non: u32,
            pub eon: u32,
            pub endx: u32,
            pub reverb_base: u16,
            pub reverb_addr: u32,
            pub reverb_regs: [i16; 32],
            pub reverb_phase: bool,
            pub reverb_out_left: i16,
            pub reverb_out_right: i16,
            pub irq_addr: u16,
            pub transfer_start_addr: u16,
            pub transfer_cur_addr: u32,
            pub transfer_fifo: VecDeque<u16>,
            pub spu_cnt: u16,
            pub ram_ctrl: u16,
            pub irq_flag: bool,
            pub irq_edge: bool,
            pub noise_level: i16,
            pub noise_timer: i32,
            pub capture_pos: usize,
            pub cd_audio_fifo: VecDeque<(i16, i16)>,
            pub last_cycle: u64,
            pub cycle_rem: u64,
        }

        forge_state::state_struct!(RefVoice {
            vol_left,
            vol_right,
            pitch,
            start_addr,
            repeat_addr,
            adsr1,
            adsr2,
            envx,
            adsr_phase,
            adsr_counter,
            cur_addr,
            pitch_counter,
            decoded,
            prev_tail,
            hist1,
            hist2,
            block_flags,
            has_block,
            last_out,
        });
        forge_state::state_struct!(RefSpu {
            ram,
            voices,
            main_vol_left,
            main_vol_right,
            reverb_vol_left,
            reverb_vol_right,
            cd_vol_left,
            cd_vol_right,
            ext_vol_left,
            ext_vol_right,
            kon,
            kof,
            pmon,
            non,
            eon,
            endx,
            reverb_base,
            reverb_addr,
            reverb_regs,
            reverb_phase,
            reverb_out_left,
            reverb_out_right,
            irq_addr,
            transfer_start_addr,
            transfer_cur_addr,
            transfer_fifo,
            spu_cnt,
            ram_ctrl,
            irq_flag,
            irq_edge,
            noise_level,
            noise_timer,
            capture_pos,
            cd_audio_fifo,
            last_cycle,
            cycle_rem,
        });

        impl RefSpu {
            pub fn new() -> Self {
                Self {
                    ram: vec![0u8; SPU_RAM_BYTES]
                        .into_boxed_slice()
                        .try_into()
                        .expect("exact SPU RAM size"),
                    voices: core::array::from_fn(|_| RefVoice::default()),
                    main_vol_left: VolumeChannel::default(),
                    main_vol_right: VolumeChannel::default(),
                    reverb_vol_left: 0,
                    reverb_vol_right: 0,
                    cd_vol_left: 0,
                    cd_vol_right: 0,
                    ext_vol_left: 0,
                    ext_vol_right: 0,
                    kon: 0,
                    kof: 0,
                    pmon: 0,
                    non: 0,
                    eon: 0,
                    endx: 0,
                    reverb_base: 0,
                    reverb_addr: 0,
                    reverb_regs: [0; 32],
                    reverb_phase: false,
                    reverb_out_left: 0,
                    reverb_out_right: 0,
                    irq_addr: 0,
                    transfer_start_addr: 0,
                    transfer_cur_addr: 0,
                    transfer_fifo: VecDeque::with_capacity(64),
                    spu_cnt: 0,
                    ram_ctrl: 4,
                    irq_flag: false,
                    irq_edge: false,
                    noise_level: 1,
                    noise_timer: 0,
                    capture_pos: 0,
                    cd_audio_fifo: VecDeque::with_capacity(2048),
                    last_cycle: 0,
                    cycle_rem: 0,
                }
            }

            pub fn push_cd_audio(&mut self, left: i16, right: i16) {
                if self.cd_audio_fifo.len() < 32_768 {
                    self.cd_audio_fifo.push_back((left, right));
                }
            }

            fn check_irq(&mut self, addr: u32) {
                if (self.spu_cnt & 0x8040) == 0x8040 {
                    let target = (u32::from(self.irq_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
                    if (addr & !7) == (target & !7) && !self.irq_flag {
                        self.irq_flag = true;
                        self.irq_edge = true;
                    }
                }
            }

            fn ram_write16(&mut self, addr: u32, val: u16) {
                let a = (addr as usize) & (SPU_RAM_BYTES - 2);
                self.ram[a..a + 2].copy_from_slice(&val.to_le_bytes());
                self.check_irq(a as u32);
            }

            fn ram_read16(&mut self, addr: u32) -> u16 {
                let a = (addr as usize) & (SPU_RAM_BYTES - 2);
                self.check_irq(a as u32);
                u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
            }

            pub fn write_dma_word(&mut self, word: u32) {
                let lo = word as u16;
                let hi = (word >> 16) as u16;
                let addr0 = self.transfer_cur_addr;
                self.ram_write16(addr0, lo);
                let addr1 = addr0.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
                self.ram_write16(addr1, hi);
                self.transfer_cur_addr = addr1.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
            }

            fn drain_manual_fifo(&mut self) {
                while let Some(half) = self.transfer_fifo.pop_front() {
                    let addr = self.transfer_cur_addr;
                    self.ram_write16(addr, half);
                    self.transfer_cur_addr = addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 1);
                }
            }

            pub fn write16(&mut self, offset: u16, value: u16) {
                let off = offset & 0x3FE;
                if off < 0x180 {
                    let v = &mut self.voices[(off >> 4) as usize];
                    match off & 0xE {
                        0x0 => v.vol_left.write(value),
                        0x2 => v.vol_right.write(value),
                        0x4 => v.pitch = value,
                        0x6 => v.start_addr = value,
                        0x8 => v.adsr1 = value,
                        0xA => v.adsr2 = value,
                        0xC => v.envx = value as i16,
                        _ => v.repeat_addr = value,
                    }
                    return;
                }
                if (0x1C0..0x200).contains(&off) {
                    self.reverb_regs[((off - 0x1C0) >> 1) as usize] = value as i16;
                    return;
                }
                match off {
                    0x180 => self.main_vol_left.write(value),
                    0x182 => self.main_vol_right.write(value),
                    0x184 => self.reverb_vol_left = value as i16,
                    0x186 => self.reverb_vol_right = value as i16,
                    0x188 => {
                        self.kon = (self.kon & 0xFFFF_0000) | u32::from(value);
                        for i in 0..16 {
                            if (value & (1 << i)) != 0 {
                                self.voices[i].key_on();
                                self.endx &= !(1 << i);
                            }
                        }
                    }
                    0x18A => {
                        self.kon = (self.kon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16);
                        for i in 0..8 {
                            if (value & (1 << i)) != 0 {
                                self.voices[16 + i].key_on();
                                self.endx &= !(1 << (16 + i));
                            }
                        }
                    }
                    0x18C => {
                        self.kof = (self.kof & 0xFFFF_0000) | u32::from(value);
                        for (i, v) in self.voices.iter_mut().enumerate().take(16) {
                            if (value & (1 << i)) != 0 {
                                v.key_off();
                            }
                        }
                    }
                    0x18E => {
                        self.kof = (self.kof & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16);
                        for i in 0..8 {
                            if (value & (1 << i)) != 0 {
                                self.voices[16 + i].key_off();
                            }
                        }
                    }
                    0x190 => self.pmon = (self.pmon & 0xFFFF_0000) | u32::from(value & !1),
                    0x192 => {
                        self.pmon = (self.pmon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16);
                    }
                    0x194 => self.non = (self.non & 0xFFFF_0000) | u32::from(value),
                    0x196 => self.non = (self.non & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16),
                    0x198 => self.eon = (self.eon & 0xFFFF_0000) | u32::from(value),
                    0x19A => self.eon = (self.eon & 0x0000_FFFF) | (u32::from(value & 0xFF) << 16),
                    0x1A2 => {
                        self.reverb_base = value;
                        self.reverb_addr = (u32::from(value) << 3) & (SPU_RAM_BYTES as u32 - 2);
                    }
                    0x1A4 => self.irq_addr = value,
                    0x1A6 => {
                        self.transfer_start_addr = value;
                        self.transfer_cur_addr =
                            (u32::from(value) << 3) & (SPU_RAM_BYTES as u32 - 1);
                    }
                    0x1A8 => {
                        if self.transfer_fifo.len() < 32 {
                            self.transfer_fifo.push_back(value);
                        }
                        if ((self.spu_cnt >> 4) & 3) == 1 {
                            self.drain_manual_fifo();
                        }
                    }
                    0x1AA => {
                        self.spu_cnt = value;
                        if (value & (1 << 6)) == 0 {
                            self.irq_flag = false;
                            self.irq_edge = false;
                        }
                        if ((value >> 4) & 3) == 1 {
                            self.drain_manual_fifo();
                        }
                    }
                    0x1AC => self.ram_ctrl = value,
                    0x1B0 => self.cd_vol_left = value as i16,
                    0x1B2 => self.cd_vol_right = value as i16,
                    0x1B4 => self.ext_vol_left = value as i16,
                    0x1B6 => self.ext_vol_right = value as i16,
                    _ => {}
                }
            }

            fn decode_adpcm_block(&mut self, v_idx: usize) {
                let addr = self.voices[v_idx].cur_addr as usize & (SPU_RAM_BYTES - 16);
                self.check_irq(addr as u32);
                self.check_irq((addr + 8) as u32);

                let header = self.ram[addr];
                let flags = self.ram[addr + 1];
                let mut shift = header & 0x0F;
                if shift > 12 {
                    shift = 9;
                }
                let filter = usize::from((header >> 4) & 7).min(4);
                let (f0, f1) = ADPCM_FILTERS[filter];

                let v = &mut self.voices[v_idx];
                v.prev_tail = [v.decoded[25], v.decoded[26], v.decoded[27]];
                v.block_flags = flags;
                if (flags & 4) != 0 {
                    v.repeat_addr = (addr >> 3) as u16;
                }

                let mut h1 = v.hist1;
                let mut h2 = v.hist2;
                for byte_i in 0..14 {
                    let b = self.ram[addr + 2 + byte_i];
                    for nib_i in 0..2 {
                        let raw = if nib_i == 0 { b & 0xF } else { b >> 4 };
                        let s4 = ((raw as i16) << 12) as i32;
                        let mut sample = s4 >> shift;
                        sample += (h1 * f0 + h2 * f1 + 32) >> 6;
                        let clamped = sample.clamp(-0x8000, 0x7FFF);
                        v.decoded[byte_i * 2 + nib_i] = clamped as i16;
                        h2 = h1;
                        h1 = clamped;
                    }
                }
                v.hist1 = h1;
                v.hist2 = h2;
                v.has_block = true;
            }

            fn step_noise(&mut self) {
                let shift = u32::from((self.spu_cnt >> 10) & 0x0F);
                let step = 4 + i32::from((self.spu_cnt >> 8) & 3);
                self.noise_timer -= step;
                if self.noise_timer < 0 {
                    let n = self.noise_level as u16;
                    let parity = ((n >> 15) ^ (n >> 12) ^ (n >> 11) ^ (n >> 10) ^ 1) & 1;
                    self.noise_level = ((n << 1) | parity) as i16;
                    let reload = (0x2_0000i32) >> shift;
                    self.noise_timer += reload;
                    if self.noise_timer < 0 {
                        self.noise_timer += reload;
                    }
                }
            }

            fn reverb_read(&mut self, rel_bytes: i32) -> i32 {
                let base = (u32::from(self.reverb_base) << 3) as i32;
                let size = (SPU_RAM_BYTES as i32 - base).max(2);
                let offset = (self.reverb_addr as i32 - base + rel_bytes).rem_euclid(size);
                let addr = ((base + offset) as u32) & (SPU_RAM_BYTES as u32 - 2);
                i32::from(self.ram_read16(addr) as i16)
            }

            fn reverb_write(&mut self, rel_bytes: i32, val: i32) {
                if (self.spu_cnt & (1 << 7)) == 0 {
                    return;
                }
                let base = (u32::from(self.reverb_base) << 3) as i32;
                let size = (SPU_RAM_BYTES as i32 - base).max(2);
                let offset = (self.reverb_addr as i32 - base + rel_bytes).rem_euclid(size);
                let addr = ((base + offset) as u32) & (SPU_RAM_BYTES as u32 - 2);
                self.ram_write16(addr, val.clamp(-0x8000, 0x7FFF) as i16 as u16);
            }

            fn step_reverb(&mut self, in_l: i32, in_r: i32) {
                let r = self.reverb_regs;
                let reg_bytes = |idx: usize| -> i32 { i32::from(r[idx] as u16) << 3 };
                let mul = |a: i32, b: i16| -> i32 { (a * i32::from(b)) >> 15 };

                let d_apf1 = reg_bytes(0);
                let d_apf2 = reg_bytes(1);
                let v_iir = r[2];
                let v_comb1 = r[3];
                let v_comb2 = r[4];
                let v_comb3 = r[5];
                let v_comb4 = r[6];
                let v_wall = r[7];
                let v_apf1 = r[8];
                let v_apf2 = r[9];
                let m_lsame = reg_bytes(10);
                let m_rsame = reg_bytes(11);
                let m_lcomb1 = reg_bytes(12);
                let m_rcomb1 = reg_bytes(13);
                let m_lcomb2 = reg_bytes(14);
                let m_rcomb2 = reg_bytes(15);
                let d_lsame = reg_bytes(16);
                let d_rsame = reg_bytes(17);
                let m_ldiff = reg_bytes(18);
                let m_rdiff = reg_bytes(19);
                let m_lcomb3 = reg_bytes(20);
                let m_rcomb3 = reg_bytes(21);
                let m_lcomb4 = reg_bytes(22);
                let m_rcomb4 = reg_bytes(23);
                let d_ldiff = reg_bytes(24);
                let d_rdiff = reg_bytes(25);
                let m_lapf1 = reg_bytes(26);
                let m_rapf1 = reg_bytes(27);
                let m_lapf2 = reg_bytes(28);
                let m_rapf2 = reg_bytes(29);
                let v_lin = r[30];
                let v_rin = r[31];

                let lin = mul(in_l, v_lin);
                let rin = mul(in_r, v_rin);

                let same_l = mul(
                    lin + mul(self.reverb_read(d_lsame), v_wall) - self.reverb_read(m_lsame - 2),
                    v_iir,
                ) + self.reverb_read(m_lsame - 2);
                let same_r = mul(
                    rin + mul(self.reverb_read(d_rsame), v_wall) - self.reverb_read(m_rsame - 2),
                    v_iir,
                ) + self.reverb_read(m_rsame - 2);
                self.reverb_write(m_lsame, same_l);
                self.reverb_write(m_rsame, same_r);

                let diff_l = mul(
                    lin + mul(self.reverb_read(d_rdiff), v_wall) - self.reverb_read(m_ldiff - 2),
                    v_iir,
                ) + self.reverb_read(m_ldiff - 2);
                let diff_r = mul(
                    rin + mul(self.reverb_read(d_ldiff), v_wall) - self.reverb_read(m_rdiff - 2),
                    v_iir,
                ) + self.reverb_read(m_rdiff - 2);
                self.reverb_write(m_ldiff, diff_l);
                self.reverb_write(m_rdiff, diff_r);

                let mut lout = mul(self.reverb_read(m_lcomb1), v_comb1)
                    + mul(self.reverb_read(m_lcomb2), v_comb2)
                    + mul(self.reverb_read(m_lcomb3), v_comb3)
                    + mul(self.reverb_read(m_lcomb4), v_comb4);
                let mut rout = mul(self.reverb_read(m_rcomb1), v_comb1)
                    + mul(self.reverb_read(m_rcomb2), v_comb2)
                    + mul(self.reverb_read(m_rcomb3), v_comb3)
                    + mul(self.reverb_read(m_rcomb4), v_comb4);

                let apf1_l = self.reverb_read(m_lapf1 - d_apf1);
                lout -= mul(apf1_l, v_apf1);
                self.reverb_write(m_lapf1, lout);
                lout = mul(lout, v_apf1) + apf1_l;

                let apf1_r = self.reverb_read(m_rapf1 - d_apf1);
                rout -= mul(apf1_r, v_apf1);
                self.reverb_write(m_rapf1, rout);
                rout = mul(rout, v_apf1) + apf1_r;

                let apf2_l = self.reverb_read(m_lapf2 - d_apf2);
                lout -= mul(apf2_l, v_apf2);
                self.reverb_write(m_lapf2, lout);
                lout = mul(lout, v_apf2) + apf2_l;

                let apf2_r = self.reverb_read(m_rapf2 - d_apf2);
                rout -= mul(apf2_r, v_apf2);
                self.reverb_write(m_rapf2, rout);
                rout = mul(rout, v_apf2) + apf2_r;

                self.reverb_out_left =
                    mul(lout.clamp(-0x8000, 0x7FFF), self.reverb_vol_left) as i16;
                self.reverb_out_right =
                    mul(rout.clamp(-0x8000, 0x7FFF), self.reverb_vol_right) as i16;

                let next = self.reverb_addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
                let base = u32::from(self.reverb_base) << 3;
                self.reverb_addr = if next < base { base } else { next };
            }

            fn step_sample(&mut self) -> (i16, i16) {
                self.step_noise();
                ref_vol_step(&mut self.main_vol_left);
                ref_vol_step(&mut self.main_vol_right);

                let mut mix_l = 0i32;
                let mut mix_r = 0i32;
                let mut rev_in_l = 0i32;
                let mut rev_in_r = 0i32;
                let mut prev_voice_out = 0i16;
                let mut voice1_cap = 0i16;
                let mut voice3_cap = 0i16;

                for i in 0..24 {
                    if !self.voices[i].has_block {
                        self.decode_adpcm_block(i);
                    }

                    let raw_sample = if (self.non & (1 << i)) != 0 {
                        self.noise_level
                    } else {
                        let v = &self.voices[i];
                        let idx = (v.pitch_counter >> 12) as usize;
                        let frac = ((v.pitch_counter >> 4) & 0xFF) as usize;
                        let sample_at = |pos: isize| -> i32 {
                            if pos < 0 {
                                i32::from(v.prev_tail[(3 + pos) as usize])
                            } else {
                                i32::from(v.decoded[(pos as usize).min(27)])
                            }
                        };
                        let s0 = sample_at(idx as isize - 3);
                        let s1 = sample_at(idx as isize - 2);
                        let s2 = sample_at(idx as isize - 1);
                        let s3 = sample_at(idx as isize);

                        let g = &ps1_tables::GAUSS;
                        let out = ((i32::from(g[0x0FF - frac]) * s0) >> 15)
                            + ((i32::from(g[0x1FF - frac]) * s1) >> 15)
                            + ((i32::from(g[0x100 + frac]) * s2) >> 15)
                            + ((i32::from(g[frac]) * s3) >> 15);
                        out.clamp(-0x8000, 0x7FFF) as i16
                    };

                    let v = &mut self.voices[i];
                    ref_vol_step(&mut v.vol_left);
                    ref_vol_step(&mut v.vol_right);

                    let env_sample = ((i32::from(raw_sample) * i32::from(v.envx)) >> 15) as i16;
                    v.last_out = env_sample;
                    if i == 1 {
                        voice1_cap = env_sample;
                    } else if i == 3 {
                        voice3_cap = env_sample;
                    }

                    let vl = (i32::from(env_sample) * i32::from(v.vol_left.current)) >> 15;
                    let vr = (i32::from(env_sample) * i32::from(v.vol_right.current)) >> 15;
                    mix_l += vl;
                    mix_r += vr;
                    if (self.eon & (1 << i)) != 0 {
                        rev_in_l += vl;
                        rev_in_r += vr;
                    }

                    v.step_adsr();

                    let mut step = i32::from(v.pitch);
                    if i > 0 && (self.pmon & (1 << i)) != 0 {
                        let factor = i32::from(prev_voice_out) + 0x8000;
                        step = ((i32::from(v.pitch as i16) * factor) >> 15) & 0xFFFF;
                    }
                    let step_clamped = (step as u32).min(0x4000);
                    v.pitch_counter = v.pitch_counter.wrapping_add(step_clamped);
                    prev_voice_out = env_sample;

                    if (v.pitch_counter >> 12) >= 28 {
                        v.pitch_counter -= 28 << 12;
                        let flags = v.block_flags;
                        if (flags & 1) != 0 {
                            self.endx |= 1 << i;
                            v.cur_addr =
                                (u32::from(v.repeat_addr) << 3) & (SPU_RAM_BYTES as u32 - 1);
                            if (flags & 2) == 0 {
                                v.adsr_phase = AdsrPhase::Off;
                                v.envx = 0;
                            }
                        } else {
                            v.cur_addr = v.cur_addr.wrapping_add(16) & (SPU_RAM_BYTES as u32 - 1);
                        }
                        self.decode_adpcm_block(i);
                    }
                }

                let (cd_l, cd_r) = self.cd_audio_fifo.pop_front().unwrap_or((0, 0));
                let cap = (self.capture_pos & 0x3FE) as u32;
                self.ram_write16(cap, cd_l as u16);
                self.ram_write16(0x400 + cap, cd_r as u16);
                self.ram_write16(0x800 + cap, voice1_cap as u16);
                self.ram_write16(0xC00 + cap, voice3_cap as u16);
                self.capture_pos = (self.capture_pos + 2) & 0x3FF;

                if (self.spu_cnt & 1) != 0 {
                    let cdl = (i32::from(cd_l) * i32::from(self.cd_vol_left)) >> 15;
                    let cdr = (i32::from(cd_r) * i32::from(self.cd_vol_right)) >> 15;
                    mix_l += cdl;
                    mix_r += cdr;
                    if (self.spu_cnt & (1 << 2)) != 0 {
                        rev_in_l += cdl;
                        rev_in_r += cdr;
                    }
                }

                self.reverb_phase = !self.reverb_phase;
                if self.reverb_phase {
                    self.step_reverb(
                        rev_in_l.clamp(-0x8000, 0x7FFF),
                        rev_in_r.clamp(-0x8000, 0x7FFF),
                    );
                }

                let muted = (self.spu_cnt & (1 << 14)) == 0 || (self.spu_cnt & (1 << 15)) == 0;
                let out_l = if muted {
                    0
                } else {
                    let dry = (mix_l.clamp(-0x8000, 0x7FFF)
                        * i32::from(self.main_vol_left.current))
                        >> 15;
                    (dry + i32::from(self.reverb_out_left)).clamp(-0x8000, 0x7FFF) as i16
                };
                let out_r = if muted {
                    0
                } else {
                    let dry = (mix_r.clamp(-0x8000, 0x7FFF)
                        * i32::from(self.main_vol_right.current))
                        >> 15;
                    (dry + i32::from(self.reverb_out_right)).clamp(-0x8000, 0x7FFF) as i16
                };
                (out_l, out_r)
            }

            pub fn catch_up(&mut self, cycle: u64, out: &mut Vec<i16>) {
                let delta = cycle.saturating_sub(self.last_cycle);
                self.last_cycle = cycle;
                let total = self.cycle_rem + delta;
                let samples = total / CYCLES_PER_SAMPLE;
                self.cycle_rem = total % CYCLES_PER_SAMPLE;
                for _ in 0..samples {
                    let (l, r) = self.step_sample();
                    out.push(l);
                    out.push(r);
                }
            }

            pub fn take_irq(&mut self) -> bool {
                core::mem::take(&mut self.irq_edge)
            }
        }
    }

    fn assert_spu_equivalent(
        opt: &mut Spu,
        ref_spu: &mut reference::RefSpu,
        out_opt: &[i16],
        out_ref: &[i16],
        label: &str,
    ) {
        assert_eq!(out_opt, out_ref, "{label}: stereo output samples differ");
        assert_eq!(opt.ram(), ref_spu.ram.as_slice(), "{label}: SPU RAM differs");
        assert_eq!(opt.endx, ref_spu.endx, "{label}: endx differs");
        assert_eq!(opt.irq_flag, ref_spu.irq_flag, "{label}: irq_flag differs");
        assert_eq!(opt.irq_edge, ref_spu.irq_edge, "{label}: irq_edge differs");
        assert_eq!(opt.capture_pos, ref_spu.capture_pos, "{label}: capture_pos differs");
        assert_eq!(opt.reverb_addr, ref_spu.reverb_addr, "{label}: reverb_addr differs");
        assert_eq!(
            opt.reverb_out_left, ref_spu.reverb_out_left,
            "{label}: reverb_out_left differs"
        );
        assert_eq!(
            opt.reverb_out_right, ref_spu.reverb_out_right,
            "{label}: reverb_out_right differs"
        );
        assert_eq!(opt.noise_level, ref_spu.noise_level, "{label}: noise_level differs");
        assert_eq!(opt.noise_timer, ref_spu.noise_timer, "{label}: noise_timer differs");
        for i in 0..24 {
            let vo = &opt.voices[i];
            let vr = &ref_spu.voices[i];
            assert_eq!(vo.cur_addr, vr.cur_addr, "{label}: voice {i} cur_addr");
            assert_eq!(vo.pitch_counter, vr.pitch_counter, "{label}: voice {i} pitch_counter");
            assert_eq!(vo.envx, vr.envx, "{label}: voice {i} envx");
            assert_eq!(vo.adsr_phase, vr.adsr_phase, "{label}: voice {i} adsr_phase");
            assert_eq!(vo.adsr_counter, vr.adsr_counter, "{label}: voice {i} adsr_counter");
            assert_eq!(vo.repeat_addr, vr.repeat_addr, "{label}: voice {i} repeat_addr");
            assert_eq!(vo.block_flags, vr.block_flags, "{label}: voice {i} block_flags");
            assert_eq!(vo.has_block, vr.has_block, "{label}: voice {i} has_block");
            assert_eq!(vo.last_out, vr.last_out, "{label}: voice {i} last_out");
            assert_eq!(vo.hist1, vr.hist1, "{label}: voice {i} hist1");
            assert_eq!(vo.hist2, vr.hist2, "{label}: voice {i} hist2");
            assert_eq!(&vo.samples[0..3], &vr.prev_tail, "{label}: voice {i} prev_tail");
            assert_eq!(&vo.samples[3..31], &vr.decoded, "{label}: voice {i} decoded");
        }

        let mut io_opt = forge_state::StateIo::save();
        forge_state::Stateful::state(opt, &mut io_opt);
        let mut io_ref = forge_state::StateIo::save();
        forge_state::Stateful::state(ref_spu, &mut io_ref);
        assert_eq!(io_opt.into_bytes(), io_ref.into_bytes(), "{label}: forge-state bytes differ");

        let mut probe_opt = forge_state::StateIo::probe();
        forge_state::Stateful::state(opt, &mut probe_opt);
        let mut probe_ref = forge_state::StateIo::probe();
        forge_state::Stateful::state(ref_spu, &mut probe_ref);
        assert_eq!(probe_opt.shape(), probe_ref.shape(), "{label}: forge-state shape differs");
    }

    fn write_both(opt: &mut Spu, ref_spu: &mut reference::RefSpu, offset: u16, val: u16) {
        opt.write16(offset, val);
        ref_spu.write16(offset, val);
    }

    fn write_adpcm_block(
        opt: &mut Spu,
        ref_spu: &mut reference::RefSpu,
        byte_addr: u32,
        block: &[u8; 16],
    ) {
        let tsa = (byte_addr >> 3) as u16;
        write_both(opt, ref_spu, 0x1A6, tsa);
        for chunk in block.as_chunks::<4>().0 {
            let word = u32::from_le_bytes(*chunk);
            opt.write_dma_word(word);
            ref_spu.write_dma_word(word);
        }
    }

    #[test]
    fn equivalence_comprehensive_voices_reverb_cd_and_savestate() {
        let mut opt = Spu::new();
        let mut ref_spu = reference::RefSpu::new();

        // Load diverse ADPCM blocks into SPU RAM (filters 0..=4, shifts 0..=15, zero blocks, loops).
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };

        // Sample A (0x01000): 4 blocks with filter 0..3, block 1 sets loop start, block 3 loops back.
        for blk_i in 0..4u32 {
            let mut b = [0u8; 16];
            let filter = (blk_i as u8) % 5;
            let shift = (blk_i as u8 * 3) & 0x0F; // includes shift 9 and 12
            b[0] = (filter << 4) | shift;
            b[1] = match blk_i {
                1 => 4, // Loop Start
                3 => 3, // Loop End + Loop
                _ => 0,
            };
            for slot in &mut b[2..16] {
                *slot = next_u8();
            }
            write_adpcm_block(&mut opt, &mut ref_spu, 0x01000 + blk_i * 16, &b);
        }

        // Sample B (0x02000): 2 blocks ending with End+Mute pointing to a zero-block silent loop at 0x02020.
        let mut b0 = [0u8; 16];
        b0[0] = (4 << 4) | 2; // filter 4, shift 2
        b0[1] = 0;
        for slot in &mut b0[2..16] {
            *slot = next_u8();
        }
        write_adpcm_block(&mut opt, &mut ref_spu, 0x02000, &b0);

        let mut b1 = [0u8; 16];
        b1[0] = (2 << 4) | 15; // shift > 12 -> clamps to 9
        b1[1] = 1; // Loop End + Mute (flags & 2 == 0)
        for slot in &mut b1[2..16] {
            *slot = next_u8();
        }
        write_adpcm_block(&mut opt, &mut ref_spu, 0x02010, &b1);

        // Silent zero block at 0x02020 (all 14 data bytes = 0, Loop Start + Loop End + Mute).
        let silent_blk = [0x00, 0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        write_adpcm_block(&mut opt, &mut ref_spu, 0x02020, &silent_blk);

        // Sample C (0x03000): Filter-0 PCM-like block with Loop Start + Loop End + Loop.
        let mut b_f0 = [0u8; 16];
        b_f0[0] = 0x01; // filter 0, shift 1
        b_f0[1] = 7; // Loop Start + Loop End + Loop
        for slot in &mut b_f0[2..16] {
            *slot = next_u8();
        }
        write_adpcm_block(&mut opt, &mut ref_spu, 0x03000, &b_f0);

        // Configure reverb registers (realistic Hall-style taps + overlapping/negative diffs).
        let reverb_regs: [u16; 32] = [
            0x013D, 0x00D1, 0x7E00, 0x5000, 0xB400, 0xB000, 0x4C00, 0xB000, 0x6000, 0x5400, 0x01ED,
            0x013D, 0x0229, 0x0177, 0x01C7, 0x0115, 0x013F, 0x008F, 0x00EB, 0x003D, 0x0195, 0x00E3,
            0x014B, 0x0099, 0x008D, 0x001D, 0x0075, 0x003B, 0x0039, 0x001B, 0x6000, 0x6000,
        ];
        for (idx, &val) in reverb_regs.iter().enumerate() {
            write_both(&mut opt, &mut ref_spu, 0x1C0 + (idx as u16) * 2, val);
        }
        write_both(&mut opt, &mut ref_spu, 0x1A2, 0xE000); // reverb base = 0x70000
        write_both(&mut opt, &mut ref_spu, 0x184, 0x3800); // reverb vol L
        write_both(&mut opt, &mut ref_spu, 0x186, 0x3400); // reverb vol R

        // Main volume: left sweeping up exp, right direct.
        write_both(&mut opt, &mut ref_spu, 0x180, 0xC020);
        write_both(&mut opt, &mut ref_spu, 0x182, 0x3C00);
        // CD volume L/R.
        write_both(&mut opt, &mut ref_spu, 0x1B0, 0x4000);
        write_both(&mut opt, &mut ref_spu, 0x1B2, 0x3800);

        // Configure voices 0..15 with diverse modes; leave 16..23 mostly idle/silent with some edge cases.
        // Voice 0: ADPCM Sample A, linear attack/decay/infinite sustain, pitch 0x1337.
        write_both(&mut opt, &mut ref_spu, 0x00, 0x3FFF);
        write_both(&mut opt, &mut ref_spu, 0x02, 0x3000);
        write_both(&mut opt, &mut ref_spu, 0x04, 0x1337);
        write_both(&mut opt, &mut ref_spu, 0x06, 0x0200); // 0x01000
        write_both(&mut opt, &mut ref_spu, 0x08, 0x1234);
        write_both(&mut opt, &mut ref_spu, 0x0A, 0x1FC5); // infinite sustain (0x7F in bits 6..12)

        // Voice 1: PMON modulated by voice 0! Captures to voice1_cap! Exp attack crossing 0x6000.
        write_both(&mut opt, &mut ref_spu, 0x10, 0x2800);
        write_both(&mut opt, &mut ref_spu, 0x12, 0x3800);
        write_both(&mut opt, &mut ref_spu, 0x14, 0x2400);
        write_both(&mut opt, &mut ref_spu, 0x16, 0x0600); // 0x03000 (filter 0)
        write_both(&mut opt, &mut ref_spu, 0x18, 0xA85F); // exp attack shift=10
        write_both(&mut opt, &mut ref_spu, 0x1A, 0xC888); // exp dec sustain

        // Voice 2: End+Mute voice that transitions into silent loop with pitch > 0.
        write_both(&mut opt, &mut ref_spu, 0x20, 0x3000);
        write_both(&mut opt, &mut ref_spu, 0x22, 0x3000);
        write_both(&mut opt, &mut ref_spu, 0x24, 0x2000);
        write_both(&mut opt, &mut ref_spu, 0x26, 0x0400); // 0x02000
        write_both(&mut opt, &mut ref_spu, 0x28, 0x040F); // fast attack
        write_both(&mut opt, &mut ref_spu, 0x2A, 0x1FC0);
        write_both(&mut opt, &mut ref_spu, 0x2E, 0x0404); // repeat_addr -> 0x02020 silent block

        // Voice 3: Noise voice! Captures to voice3_cap! Volume sweep enabled!
        write_both(&mut opt, &mut ref_spu, 0x30, 0xA018); // sweep dec
        write_both(&mut opt, &mut ref_spu, 0x32, 0x9014); // sweep neg inc
        write_both(&mut opt, &mut ref_spu, 0x34, 0x1000);
        write_both(&mut opt, &mut ref_spu, 0x36, 0x0200);
        write_both(&mut opt, &mut ref_spu, 0x38, 0x0C3F);
        write_both(&mut opt, &mut ref_spu, 0x3A, 0x4543);

        // Voice 4: PMON with high bit set in pitch (0x8123 -> negative i16) modulated by voice 3.
        write_both(&mut opt, &mut ref_spu, 0x40, 0x3000);
        write_both(&mut opt, &mut ref_spu, 0x42, 0x2000);
        write_both(&mut opt, &mut ref_spu, 0x44, 0x8123);
        write_both(&mut opt, &mut ref_spu, 0x46, 0x0200);
        write_both(&mut opt, &mut ref_spu, 0x48, 0x2C2F); // exp attack shift=11
        write_both(&mut opt, &mut ref_spu, 0x4A, 0x8204);

        // Voice 5: pitch = 0 active voice (never advances block, ADSR still runs).
        write_both(&mut opt, &mut ref_spu, 0x50, 0x2000);
        write_both(&mut opt, &mut ref_spu, 0x52, 0x2000);
        write_both(&mut opt, &mut ref_spu, 0x54, 0x0000);
        write_both(&mut opt, &mut ref_spu, 0x56, 0x0200);
        write_both(&mut opt, &mut ref_spu, 0x58, 0x080F);
        write_both(&mut opt, &mut ref_spu, 0x5A, 0x1FC0);

        // Voice 6: Off phase, but direct envx written via 0xC register (non-zero envx while Off!).
        write_both(&mut opt, &mut ref_spu, 0x60, 0x2500);
        write_both(&mut opt, &mut ref_spu, 0x62, 0x2500);
        write_both(&mut opt, &mut ref_spu, 0x64, 0x1555);
        write_both(&mut opt, &mut ref_spu, 0x66, 0x0200);
        write_both(&mut opt, &mut ref_spu, 0x6C, 0x4000); // direct envx write while Off!

        // Voice 7: Off phase, envx = 0, pitch = 0, volume sweep active.
        write_both(&mut opt, &mut ref_spu, 0x70, 0x8010);

        // Voice 8: Off phase, envx = 0, pitch = 0x1800 (silent voice advancing blocks!).
        write_both(&mut opt, &mut ref_spu, 0x84, 0x1800);
        write_both(&mut opt, &mut ref_spu, 0x86, 0x0200);

        // Enable PMON on voices 1, 4, 8 (and try bit 0 which must be masked off).
        write_both(&mut opt, &mut ref_spu, 0x190, 0x0113);
        // Enable NON on voice 3.
        write_both(&mut opt, &mut ref_spu, 0x194, 0x0008);
        // Enable EON on voices 0, 1, 3, 4, 6.
        write_both(&mut opt, &mut ref_spu, 0x198, 0x005B);

        // Key-On voices 0..=5.
        write_both(&mut opt, &mut ref_spu, 0x188, 0x003F);
        // SPUCNT: enable(15) + unmute(14) + noise shift/step + reverb master(7) + cd_rev(2) + cd_en(0).
        write_both(&mut opt, &mut ref_spu, 0x1AA, 0xCE85);

        // Push CD audio samples.
        for s in 0..800i32 {
            let l = ((s * 97) % 32767 - 16000) as i16;
            let r = ((s * 131) % 32767 - 16000) as i16;
            opt.push_cd_audio(l, r);
            ref_spu.push_cd_audio(l, r);
        }

        let mut out_opt = Vec::new();
        let mut out_ref = Vec::new();
        let mut cyc = 0u64;

        // Phase 1: 400 samples with active reverb + CD + all voice types.
        cyc += CYCLES_PER_SAMPLE * 400 + 300;
        opt.catch_up(cyc, &mut out_opt);
        ref_spu.catch_up(cyc, &mut out_ref);
        assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "phase1_active_reverb");

        // Phase 2: Key-Off voices 0 and 1 (test Release -> Off), disable reverb write while keeping reverb_vol != 0.
        write_both(&mut opt, &mut ref_spu, 0x18C, 0x0003);
        write_both(&mut opt, &mut ref_spu, 0x1AA, 0xCE05); // bit 7 = 0 (reverb write OFF)
        cyc += CYCLES_PER_SAMPLE * 300 + 500;
        opt.catch_up(cyc, &mut out_opt);
        ref_spu.catch_up(cyc, &mut out_ref);
        assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "phase2_reverb_readonly");

        // Phase 3: Reverb write OFF and reverb vol = 0 (full reverb skip fast path), plus muted check.
        write_both(&mut opt, &mut ref_spu, 0x184, 0x0000);
        write_both(&mut opt, &mut ref_spu, 0x186, 0x0000);
        cyc += CYCLES_PER_SAMPLE * 200;
        opt.catch_up(cyc, &mut out_opt);
        ref_spu.catch_up(cyc, &mut out_ref);
        assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "phase3_reverb_skip");

        // Phase 4: Muted output (SPUCNT bit 14 = 0), change reverb base + regs and re-enable reverb!
        write_both(&mut opt, &mut ref_spu, 0x1A2, 0xFFFE); // tiny wrap-around reverb work area (16 bytes!)
        write_both(&mut opt, &mut ref_spu, 0x184, 0x5000);
        write_both(&mut opt, &mut ref_spu, 0x186, 0x5000);
        write_both(&mut opt, &mut ref_spu, 0x1AA, 0x8E85); // muted (bit 14 = 0), reverb write ON
        cyc += CYCLES_PER_SAMPLE * 150;
        opt.catch_up(cyc, &mut out_opt);
        ref_spu.catch_up(cyc, &mut out_ref);
        assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "phase4_muted_tiny_rev");

        // Phase 5: Savestate cross-load (RefSpu -> Spu) and verify reverb_cache invalidation + continuation!
        let mut save_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut ref_spu, &mut save_io);
        let saved_bytes = save_io.into_bytes();

        let mut loaded_opt = Spu::new();
        let mut load_io = forge_state::StateIo::load(saved_bytes);
        forge_state::Stateful::state(&mut loaded_opt, &mut load_io);
        assert_eq!(load_io.failed(), None);

        // Unmute and run both loaded_opt and ref_spu further.
        write_both(&mut loaded_opt, &mut ref_spu, 0x1AA, 0xCE85);
        out_opt.clear();
        out_ref.clear();
        cyc += CYCLES_PER_SAMPLE * 250;
        loaded_opt.catch_up(cyc, &mut out_opt);
        ref_spu.catch_up(cyc, &mut out_ref);
        assert_spu_equivalent(
            &mut loaded_opt,
            &mut ref_spu,
            &out_opt,
            &out_ref,
            "phase5_savestate_roundtrip",
        );
    }

    #[test]
    fn equivalence_irq9_voice_capture_and_reverb_triggers() {
        // Test 1: IRQ9 triggered by odd 8-byte half of a 16-byte ADPCM block (addr + 8).
        {
            let mut opt = Spu::new();
            let mut ref_spu = reference::RefSpu::new();
            write_both(&mut opt, &mut ref_spu, 0x04, 0x2000);
            write_both(&mut opt, &mut ref_spu, 0x06, 0x0400); // voice 0 starts at 0x2000
            write_both(&mut opt, &mut ref_spu, 0x188, 0x0001); // KON voice 0
            write_both(&mut opt, &mut ref_spu, 0x1A4, 0x0403); // IRQA = 0x2018 (second block + 8!)
            write_both(&mut opt, &mut ref_spu, 0x1AA, 0xC040); // enable + unmute + IRQ9

            let mut out_opt = Vec::new();
            let mut out_ref = Vec::new();
            opt.catch_up(CYCLES_PER_SAMPLE * 40, &mut out_opt);
            ref_spu.catch_up(CYCLES_PER_SAMPLE * 40, &mut out_ref);
            assert!(opt.irq_flag, "IRQ9 should trigger on addr + 8");
            assert_eq!(opt.take_irq(), ref_spu.take_irq());
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "irq9_voice_plus8");
        }

        // Test 2: IRQ9 triggered by capture buffer in each of the 4 capture regions (0x000..0xFFF).
        for region in 0..4u16 {
            let mut opt = Spu::new();
            let mut ref_spu = reference::RefSpu::new();
            let irqa = (region * 0x400 + 0x038) >> 3;
            write_both(&mut opt, &mut ref_spu, 0x1A4, irqa);
            write_both(&mut opt, &mut ref_spu, 0x1AA, 0xC040);

            let mut out_opt = Vec::new();
            let mut out_ref = Vec::new();
            // First 20 samples: capture_pos reaches 0x028 < 0x038 -> no IRQ yet.
            opt.catch_up(CYCLES_PER_SAMPLE * 20, &mut out_opt);
            ref_spu.catch_up(CYCLES_PER_SAMPLE * 20, &mut out_ref);
            assert!(!opt.irq_flag, "region {region}: IRQ fired too early");
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "irq9_cap_before");

            // Next 20 samples: crosses 0x038 -> IRQ must fire!
            opt.catch_up(CYCLES_PER_SAMPLE * 40, &mut out_opt);
            ref_spu.catch_up(CYCLES_PER_SAMPLE * 40, &mut out_ref);
            assert!(opt.irq_flag, "region {region}: IRQ failed to fire");
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "irq9_cap_hit");
        }

        // Test 3: IRQ9 triggered by reverb read even when reverb master write is OFF and reverb vol = 0.
        {
            let mut opt = Spu::new();
            let mut ref_spu = reference::RefSpu::new();
            write_both(&mut opt, &mut ref_spu, 0x1A2, 0xE000); // base = 0x70000
            write_both(&mut opt, &mut ref_spu, 0x1D4, 0x0010); // m_lsame = 0x80
            write_both(&mut opt, &mut ref_spu, 0x1E0, 0x0020); // d_lsame = 0x100
            write_both(&mut opt, &mut ref_spu, 0x1A4, 0xE020); // IRQA = 0x70100 (d_lsame!)
            write_both(&mut opt, &mut ref_spu, 0x184, 0x0000); // reverb vol L = 0
            write_both(&mut opt, &mut ref_spu, 0x186, 0x0000); // reverb vol R = 0
            write_both(&mut opt, &mut ref_spu, 0x1AA, 0xC040); // reverb write OFF, IRQ9 ON

            let mut out_opt = Vec::new();
            let mut out_ref = Vec::new();
            opt.catch_up(CYCLES_PER_SAMPLE * 4, &mut out_opt);
            ref_spu.catch_up(CYCLES_PER_SAMPLE * 4, &mut out_ref);
            assert!(opt.irq_flag, "IRQ9 must still fire from reverb read when reverb vol=0");
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "irq9_reverb_read");
        }
    }

    #[test]
    fn equivalence_chunked_edge_cases_and_fuzz() {
        // Test 1: Chained PMON (0 -> 1 -> 2 -> 3), static voice -> PMON voice (4 -> 5),
        // voice playing from capture buffer (0x0000..0x0FFF) and from reverb work area.
        {
            let mut opt = Spu::new();
            let mut ref_spu = reference::RefSpu::new();

            let blk = [
                0x32u8, 0x07, 0x1F, 0x2E, 0x3D, 0x4C, 0x5B, 0x6A, 0x79, 0x88, 0x97, 0xA6, 0xB5,
                0xC4, 0xD3, 0xE2,
            ];
            write_adpcm_block(&mut opt, &mut ref_spu, 0x01000, &blk);
            // End+Mute block at 0x01010 -> loops to silent block at 0x01020.
            let mut blk_end = blk;
            blk_end[1] = 0x01;
            write_adpcm_block(&mut opt, &mut ref_spu, 0x01010, &blk_end);
            let blk_zero = [0x00, 0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            write_adpcm_block(&mut opt, &mut ref_spu, 0x01020, &blk_zero);

            write_both(&mut opt, &mut ref_spu, 0x1A2, 0xE000);
            write_both(&mut opt, &mut ref_spu, 0x180, 0x3FFF);
            write_both(&mut opt, &mut ref_spu, 0x182, 0x3FFF);
            write_both(&mut opt, &mut ref_spu, 0x184, 0x2000);
            write_both(&mut opt, &mut ref_spu, 0x186, 0x2000);
            write_both(&mut opt, &mut ref_spu, 0x1AA, 0xC080);

            // Voices 0..=3 chained PMON, voice 4 static, voice 5 PMON from static voice 4,
            // voice 6 steady-state hitting End+Mute mid-chunk.
            for i in [0u16, 1, 2, 3, 5, 6] {
                let b = i * 16;
                write_both(&mut opt, &mut ref_spu, b, 0x2800);
                write_both(&mut opt, &mut ref_spu, b + 2, 0x2400);
                write_both(&mut opt, &mut ref_spu, b + 4, 0x1200 + i * 0x200);
                write_both(&mut opt, &mut ref_spu, b + 6, if i == 6 { 0x0202 } else { 0x0200 });
                write_both(&mut opt, &mut ref_spu, b + 8, 0x040F);
                write_both(&mut opt, &mut ref_spu, b + 10, 0x1FC0);
                write_both(&mut opt, &mut ref_spu, b + 14, 0x0204);
            }
            // PMON on voices 1, 2, 3, 5; EON on voices 0, 2, 6.
            write_both(&mut opt, &mut ref_spu, 0x190, 0x002E);
            write_both(&mut opt, &mut ref_spu, 0x198, 0x0045);
            write_both(&mut opt, &mut ref_spu, 0x188, 0x006F); // KON 0,1,2,3,5,6 (4 stays idle)

            let mut out_opt = Vec::new();
            let mut out_ref = Vec::new();
            let mut cyc = CYCLES_PER_SAMPLE * 300;
            opt.catch_up(cyc, &mut out_opt);
            ref_spu.catch_up(cyc, &mut out_ref);
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "chained_pmon");

            // Now point voice 7 directly into the capture buffer (0x0800) and voice 8 into reverb RAM (0x70000).
            for (v_idx, start_addr) in [(7u16, 0x0100u16), (8u16, 0xE000u16)] {
                let b = v_idx * 16;
                write_both(&mut opt, &mut ref_spu, b, 0x3000);
                write_both(&mut opt, &mut ref_spu, b + 2, 0x3000);
                write_both(&mut opt, &mut ref_spu, b + 4, 0x1000);
                write_both(&mut opt, &mut ref_spu, b + 6, start_addr);
                write_both(&mut opt, &mut ref_spu, b + 8, 0x040F);
                write_both(&mut opt, &mut ref_spu, b + 10, 0x1FC0);
            }
            write_both(&mut opt, &mut ref_spu, 0x188, 0x0180); // KON 7 and 8
            cyc += CYCLES_PER_SAMPLE * 260;
            opt.catch_up(cyc, &mut out_opt);
            ref_spu.catch_up(cyc, &mut out_ref);
            assert_spu_equivalent(&mut opt, &mut ref_spu, &out_opt, &out_ref, "cap_rev_ram_voice");
        }

        // Test 2: Deterministic randomized fuzz across variable batch sizes (0..200 samples).
        let mut opt = Spu::new();
        let mut ref_spu = reference::RefSpu::new();
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // Populate ADPCM region 0x01000..0x02000 with deterministic blocks.
        for blk_i in 0..256u32 {
            let mut b = [0u8; 16];
            let filter = (next_u32() % 6) as u8;
            let shift = (next_u32() & 0x0F) as u8;
            b[0] = (filter << 4) | shift;
            b[1] = match next_u32() % 8 {
                0 => 1, // End + Mute
                1 => 3, // End + Loop
                2 => 4, // Loop Start
                3 => 7, // Loop Start + End + Loop
                _ => 0,
            };
            if (next_u32() % 5) != 0 {
                for slot in &mut b[2..16] {
                    *slot = next_u32() as u8;
                }
            }
            write_adpcm_block(&mut opt, &mut ref_spu, 0x01000 + blk_i * 16, &b);
        }

        write_both(&mut opt, &mut ref_spu, 0x1A2, 0xE000);
        write_both(&mut opt, &mut ref_spu, 0x180, 0x3800);
        write_both(&mut opt, &mut ref_spu, 0x182, 0x3800);
        write_both(&mut opt, &mut ref_spu, 0x184, 0x2800);
        write_both(&mut opt, &mut ref_spu, 0x186, 0x2800);
        write_both(&mut opt, &mut ref_spu, 0x1B0, 0x3000);
        write_both(&mut opt, &mut ref_spu, 0x1B2, 0x3000);
        for idx in 0..32u16 {
            let val = if idx < 2 || (10..30).contains(&idx) {
                (next_u32() & 0x03FF) as u16
            } else {
                next_u32() as u16
            };
            write_both(&mut opt, &mut ref_spu, 0x1C0 + idx * 2, val);
        }

        let batch_sizes = [0u64, 1, 2, 3, 4, 17, 63, 64, 65, 127, 128, 129, 200];
        let mut cyc = 0u64;
        let mut out_opt = Vec::new();
        let mut out_ref = Vec::new();

        for round in 0..40usize {
            // Randomly reconfigure a couple of voices and global controls.
            for _ in 0..4 {
                let v_idx = (next_u32() % 24) as u16;
                let base = v_idx * 16;
                let vol_l = (next_u32() & 0xFFFF) as u16;
                let vol_r = (next_u32() & 0xFFFF) as u16;
                let pitch = if (next_u32() % 6) == 0 { 0 } else { (next_u32() & 0xFFFF) as u16 };
                let start = 0x0200 + ((next_u32() % 200) as u16) * 2;
                let adsr1 = next_u32() as u16;
                let adsr2 = if (next_u32() % 2) == 0 {
                    0x1FC0 | ((next_u32() & 0x3F) as u16) // infinite sustain
                } else {
                    next_u32() as u16
                };
                write_both(&mut opt, &mut ref_spu, base, vol_l);
                write_both(&mut opt, &mut ref_spu, base + 2, vol_r);
                write_both(&mut opt, &mut ref_spu, base + 4, pitch);
                write_both(&mut opt, &mut ref_spu, base + 6, start);
                write_both(&mut opt, &mut ref_spu, base + 8, adsr1);
                write_both(&mut opt, &mut ref_spu, base + 10, adsr2);
                write_both(&mut opt, &mut ref_spu, base + 14, start);
                if (next_u32() % 8) == 0 {
                    write_both(&mut opt, &mut ref_spu, base + 12, next_u32() as u16);
                }
            }
            write_both(&mut opt, &mut ref_spu, 0x190, (next_u32() & 0x00FF) as u16);
            write_both(&mut opt, &mut ref_spu, 0x194, (next_u32() & 0x00FF) as u16);
            write_both(&mut opt, &mut ref_spu, 0x198, next_u32() as u16);
            write_both(&mut opt, &mut ref_spu, 0x19A, (next_u32() & 0xFF) as u16);
            write_both(&mut opt, &mut ref_spu, 0x188, (next_u32() & 0xFFFF) as u16);
            write_both(&mut opt, &mut ref_spu, 0x18A, (next_u32() & 0x00FF) as u16);
            write_both(&mut opt, &mut ref_spu, 0x18C, (next_u32() & 0x00FF) as u16);

            let cnt = 0xC000
                | (((next_u32() & 0x3F) as u16) << 8)
                | (if (round & 1) == 0 { 0x80 } else { 0 })
                | (if (round & 3) == 0 { 0x40 } else { 0 })
                | (if (round & 2) == 0 { 0x05 } else { 0 });
            write_both(&mut opt, &mut ref_spu, 0x1A4, 0x0200 + ((next_u32() % 200) as u16) * 2);
            write_both(&mut opt, &mut ref_spu, 0x1AA, cnt);

            for _ in 0..(next_u32() % 20) {
                let l = next_u32() as i16;
                let r = next_u32() as i16;
                opt.push_cd_audio(l, r);
                ref_spu.push_cd_audio(l, r);
            }

            let n = batch_sizes[round % batch_sizes.len()];
            cyc += CYCLES_PER_SAMPLE * n + u64::from(next_u32() % 768);
            out_opt.clear();
            out_ref.clear();
            opt.catch_up(cyc, &mut out_opt);
            ref_spu.catch_up(cyc, &mut out_ref);
            assert_spu_equivalent(
                &mut opt,
                &mut ref_spu,
                &out_opt,
                &out_ref,
                &format!("fuzz_round_{round}_n{n}"),
            );
        }
    }
}
