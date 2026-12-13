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

/// Generate a 512-entry 4-point Gaussian interpolation table normalized to `0x7F80`
/// across each 4-tap group `(g[0x000+i], g[0x0FF-i], g[0x100+i], g[0x1FF-i])`.
fn build_gauss_table() -> Box<[i16; 512]> {
    let mut table = vec![0i16; 512].into_boxed_slice();
    // Gaussian window exp(-2.0 * x^2) over x in [-2.0, +2.0] sampled at 512 half-steps.
    let mut raw = [0.0f64; 512];
    for (idx, slot) in raw.iter_mut().enumerate() {
        // idx = 0 -> x = -2.0, idx = 511 -> x = 0.0
        let x = -2.0 + (idx as f64 + 0.5) * (2.0 / 512.0);
        *slot = (-1.65 * x * x).exp();
    }
    for i in 0..256 {
        let i0 = i;
        let i1 = 0x0FF - i;
        let i2 = 0x100 + i;
        let i3 = 0x1FF - i;
        let sum = raw[i0] + raw[i1] + raw[i2] + raw[i3];
        let scale = 32640.0 / sum; // ~0x7F80 so 4-tap sum never overflows i16
        table[i0] = (raw[i0] * scale).round() as i16;
        table[i1] = (raw[i1] * scale).round() as i16;
        table[i2] = (raw[i2] * scale).round() as i16;
        table[i3] = (raw[i3] * scale).round() as i16;
    }
    table.try_into().expect("exact 512-entry gauss table")
}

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

    fn step(&mut self) {
        if (self.reg & 0x8000) == 0 {
            return;
        }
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
    decoded: [i16; 28],
    prev_tail: [i16; 3], // last 3 samples from previous ADPCM block for Gaussian interpolation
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

impl Voice {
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

/// PlayStation SPU state.
#[derive(Clone)]
pub struct Spu {
    ram: Box<[u8; SPU_RAM_BYTES]>,
    gauss: Box<[i16; 512]>,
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
forge_state::state_struct!(Voice {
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
forge_state::state_struct!(Spu {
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
} skip { gauss });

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
            gauss: build_gauss_table(),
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
        self.ram[a..a + 2].copy_from_slice(&val.to_le_bytes());
        self.check_irq(a as u32);
    }

    /// Read a 16-bit halfword from SPU RAM at byte address `addr` (masked to 512 KiB).
    #[inline]
    fn ram_read16(&mut self, addr: u32) -> u16 {
        let a = (addr as usize) & (SPU_RAM_BYTES - 2);
        self.check_irq(a as u32);
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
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

    /// Decode one 16-byte BRR ADPCM block for voice `v_idx` at its `cur_addr`.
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
                let s4 = ((raw as i16) << 12) as i32; // signed 4-bit aligned to top of 16-bit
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

        self.reverb_out_left = mul(lout.clamp(-0x8000, 0x7FFF), self.reverb_vol_left) as i16;
        self.reverb_out_right = mul(rout.clamp(-0x8000, 0x7FFF), self.reverb_vol_right) as i16;

        let next = self.reverb_addr.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
        let base = u32::from(self.reverb_base) << 3;
        self.reverb_addr = if next < base { base } else { next };
    }

    /// Generate one 44.1 kHz stereo sample pair `(left, right)`.
    fn step_sample(&mut self) -> (i16, i16) {
        self.step_noise();
        self.main_vol_left.step();
        self.main_vol_right.step();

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

                let g = &self.gauss;
                let out = ((i32::from(g[0x0FF - frac]) * s0) >> 15)
                    + ((i32::from(g[0x1FF - frac]) * s1) >> 15)
                    + ((i32::from(g[0x100 + frac]) * s2) >> 15)
                    + ((i32::from(g[frac]) * s3) >> 15);
                out.clamp(-0x8000, 0x7FFF) as i16
            };

            let v = &mut self.voices[i];
            v.vol_left.step();
            v.vol_right.step();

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

            // Advance pitch counter (with optional PMON pitch modulation from voice i-1).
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
                self.decode_adpcm_block(i);
            }
        }

        // CD-ROM / XA audio input.
        let (cd_l, cd_r) = self.cd_audio_fifo.pop_front().unwrap_or((0, 0));

        // Write 4 capture buffers in first 4 KiB of SPU RAM.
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

        // Reverb runs at 22.05 kHz (every 2nd 44.1 kHz cycle).
        self.reverb_phase = !self.reverb_phase;
        if self.reverb_phase {
            self.step_reverb(rev_in_l.clamp(-0x8000, 0x7FFF), rev_in_r.clamp(-0x8000, 0x7FFF));
        }

        let muted = (self.spu_cnt & (1 << 14)) == 0 || (self.spu_cnt & (1 << 15)) == 0;
        let out_l = if muted {
            0
        } else {
            let dry = (mix_l.clamp(-0x8000, 0x7FFF) * i32::from(self.main_vol_left.current)) >> 15;
            (dry + i32::from(self.reverb_out_left)).clamp(-0x8000, 0x7FFF) as i16
        };
        let out_r = if muted {
            0
        } else {
            let dry = (mix_r.clamp(-0x8000, 0x7FFF) * i32::from(self.main_vol_right.current)) >> 15;
            (dry + i32::from(self.reverb_out_right)).clamp(-0x8000, 0x7FFF) as i16
        };
        (out_l, out_r)
    }

    /// Catch SPU audio generation up to CPU cycle `cycle`, pushing stereo `i16` frames into `out`.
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
                    v.decoded[0],
                    v.decoded[1],
                    v.decoded[2],
                    v.decoded[3],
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
}
