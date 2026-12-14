//! PGXP (Precision Geometry Transform Pipeline) optional extra for `ps1emu`.
//!
//! Tracks high-precision floating-point `(x, y, z)` screen coordinates produced by the
//! PlayStation GTE (`RTPS` / `RTPT`) through GTE `SXY`/`SZ` FIFOs, Main RAM and
//! Scratchpad shadow memory, optional CPU register moves (`Memory + CPU` mode), and
//! DMA2 / direct GP0 transfers into `ps1-gpu` draw commands.
//!
//! When [`PgxpMode::Off`] (the default), no shadow memory is allocated and no hooks run.
#![forbid(unsafe_code)]

use ps1_gpu::PgxpVert;
use ps1_gte::{GtePreciseVertex, GtePrecisionHook};
use ps1emu_core::{MAIN_RAM_BYTES, PgxpBusHook, SCRATCHPAD_BYTES};

/// Default Main RAM word capacity (2 MiB / 4 = 524,288 words).
pub const DEFAULT_RAM_WORDS: usize = MAIN_RAM_BYTES / 4;

/// Maximum supported Main RAM word capacity (8 MiB / 4 = 2,097,152 words).
pub const MAX_RAM_WORDS: usize = (8 * 1024 * 1024) / 4;

/// Scratchpad word count (1 KiB / 4 = 256 words).
pub const SCRATCHPAD_WORDS: usize = SCRATCHPAD_BYTES / 4;

/// Compact power-of-two vertex cache entry count for fallback `(sx, sy)` lookup.
const VERTEX_CACHE_SIZE: usize = 4096;

/// Default maximum allowed difference (in 1x pixels) between float `(x, y)` and
/// integer `(sx, sy)` for unclamped vertices.
const DEFAULT_TOLERANCE: f32 = 2.0;

/// Bitmask indicating the low-16 `x` coordinate in [`PgxpValue`] is valid.
pub const PGXP_FLAG_VALID_X: u32 = 1 << 0;

/// Bitmask indicating `z` in [`PgxpValue`] is valid and positive.
pub const PGXP_FLAG_VALID_Z: u32 = 1 << 1;

/// Bitmask indicating the integer GTE `SXY` output was clamped to `[-1024, 1023]` while
/// [`PgxpConfig::preserve_projection`] retained unclamped floating-point coordinates.
pub const PGXP_FLAG_CLAMPED: u32 = 1 << 2;

/// Bitmask indicating the high-16 `y` coordinate in [`PgxpValue`] is valid.
pub const PGXP_FLAG_VALID_Y: u32 = 1 << 3;

/// Bitmask indicating a single-component `y` value is currently stored in the low 16 bits of
/// a GPR (for example, after `SRA 16`, `SRL 16`, or `LH`/`LHU` from `addr + 2`).
const PGXP_FLAG_HALF_Y_LO: u32 = 1 << 4;

/// Bitmask indicating a single-component `x` value is temporarily shifted into the high 16 bits
/// of a GPR (for example, during a `SLL 16; SRA 16` 16-bit sign-extension sequence).
const PGXP_FLAG_X_IN_HI: u32 = 1 << 5;

/// Bitmask indicating both `x` and `y` in [`PgxpValue`] are valid.
pub const PGXP_FLAG_VALID_XY: u32 = PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Y;

/// Bitmask indicating all coordinates (`x`, `y`, `z`) in [`PgxpValue`] are valid.
pub const PGXP_FLAG_VALID_ALL: u32 = PGXP_FLAG_VALID_XY | PGXP_FLAG_VALID_Z;

/// Bit shift of the 4-bit left-shift count packed in [`PgxpValue::flags`] when a game
/// shifts a packed `SXY` word left (`SLL`) to store flag bits in the low bits before
/// restoring it with `SRA`.
const PGXP_SHIFT_POS: u32 = 8;

/// Bitmask of the 4-bit left-shift count in [`PgxpValue::flags`].
const PGXP_SHIFT_MASK: u32 = 0xF << PGXP_SHIFT_POS;

/// PGXP geometry tracking mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PgxpMode {
    /// Disabled (default): no shadow tables are allocated and no hooks execute.
    #[default]
    Off,
    /// Memory-Only mode: tracks high-precision GTE `RTPS`/`RTPT` vertices across GTE
    /// `SXY`/`SZ` FIFOs, `SWC2`/`LWC2`, Main RAM / Scratchpad, and DMA2 / GP0 transfers.
    /// Compatible with both the interpreter and native `ps1-r3000-jit`.
    Memory,
    /// Memory + CPU mode: additionally tracks vertex values moved across MIPS CPU
    /// general-purpose registers (`MFC2`, `MTC2`, `LW`, `SW`, `ADDU`/`OR`/`MOVE`).
    MemoryCpu,
}

impl PgxpMode {
    /// Human-readable setting choice labels matching [`Self::from_choice_index`].
    pub const CHOICES: [&'static str; 3] = ["Off", "Memory", "Memory + CPU"];

    /// Convert a UI setting index (`0 = Off`, `1 = Memory`, `2 = Memory + CPU`) to [`PgxpMode`].
    #[must_use]
    #[inline]
    pub const fn from_choice_index(idx: usize) -> Self {
        match idx {
            1 => Self::Memory,
            2 => Self::MemoryCpu,
            _ => Self::Off,
        }
    }

    /// Returns `true` when PGXP is completely disabled.
    #[must_use]
    #[inline]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns `true` when per-instruction CPU GPR tracking is required (`MemoryCpu`).
    #[must_use]
    #[inline]
    pub const fn needs_cpu_tracking(self) -> bool {
        matches!(self, Self::MemoryCpu)
    }
}

/// Configuration options for [`PgxpState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PgxpConfig {
    /// Active PGXP tracking mode (`Off`, `Memory`, or `MemoryCpu`).
    pub mode: PgxpMode,
    /// Enable perspective-correct UV and Gouraud color interpolation using `1/z`.
    pub perspective_correct: bool,
    /// Re-evaluate GTE `NCLIP` with high-precision float screen coordinates so thin
    /// triangles do not prematurely pop out.
    pub culling_correction: bool,
    /// Preserve full floating-point projection coordinates during `RTPS`/`RTPT` before
    /// PlayStation integer screen clamping (`[-1024, 1023]`).
    pub preserve_projection: bool,
    /// Enable fallback vertex cache matching by packed integer `(sx, sy)` coordinates when
    /// a vertex bypasses direct RAM shadow tracking.
    pub vertex_cache: bool,
    /// Enable optional PGXP Z-buffer depth testing to resolve Z-fighting (off by default).
    pub depth_buffer: bool,
}

impl Default for PgxpConfig {
    fn default() -> Self {
        Self {
            mode: PgxpMode::Off,
            perspective_correct: true,
            culling_correction: true,
            preserve_projection: true,
            vertex_cache: false,
            depth_buffer: false,
        }
    }
}

/// Single high-precision vertex entry stored in PGXP shadow memory, GTE FIFOs, or CPU GPRs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PgxpValue {
    /// High-precision sub-pixel screen-space X coordinate.
    pub x: f32,
    /// High-precision sub-pixel screen-space Y coordinate.
    pub y: f32,
    /// High-precision positive view-space Z depth.
    pub z: f32,
    /// Validity and source bitmask (`PGXP_FLAG_*`).
    pub flags: u32,
    /// Packed 32-bit integer `(sx as u16) | ((sy as u16) << 16)` produced by GTE `RTPS`/`RTPT`.
    pub raw_xy: u32,
}

impl PgxpValue {
    /// Empty / invalid shadow entry.
    pub const INVALID: Self = Self { x: 0.0, y: 0.0, z: 0.0, flags: 0, raw_xy: 0 };

    /// Returns `true` when this shadow entry carries valid finite `(x, y)` and positive `z`.
    #[must_use]
    #[inline]
    pub fn is_valid(&self) -> bool {
        (self.flags & PGXP_FLAG_VALID_ALL) == PGXP_FLAG_VALID_ALL
            && (self.flags & (PGXP_FLAG_HALF_Y_LO | PGXP_FLAG_X_IN_HI)) == 0
            && self.x.is_finite()
            && self.y.is_finite()
            && self.z.is_finite()
            && self.z > 0.0
    }

    /// Returns `true` when this shadow entry carries either a complete `(x, y, z)` vertex or
    /// a valid single-component `x`/`y` halfword shadow with positive `z`.
    #[must_use]
    #[inline]
    fn has_any_valid(&self) -> bool {
        (self.flags & PGXP_FLAG_VALID_Z) != 0
            && (self.flags & PGXP_FLAG_VALID_XY) != 0
            && self.z.is_finite()
            && self.z > 0.0
            && ((self.flags & PGXP_FLAG_VALID_X) == 0 || self.x.is_finite())
            && ((self.flags & PGXP_FLAG_VALID_Y) == 0 || self.y.is_finite())
    }

    /// Returns `true` when this unshifted entry has a valid `x` component in its low 16 bits.
    #[inline]
    fn has_x_lo(&self) -> bool {
        (self.flags & (PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z))
            == (PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z)
            && (self.flags & (PGXP_FLAG_HALF_Y_LO | PGXP_FLAG_X_IN_HI)) == 0
            && self.shift() == 0
            && self.x.is_finite()
            && self.z.is_finite()
            && self.z > 0.0
    }

    /// Returns `true` when this unshifted entry has a valid `y` component in its high 16 bits.
    #[inline]
    fn has_y_hi(&self) -> bool {
        (self.flags & (PGXP_FLAG_VALID_Y | PGXP_FLAG_VALID_Z))
            == (PGXP_FLAG_VALID_Y | PGXP_FLAG_VALID_Z)
            && (self.flags & (PGXP_FLAG_HALF_Y_LO | PGXP_FLAG_X_IN_HI)) == 0
            && self.shift() == 0
            && self.y.is_finite()
            && self.z.is_finite()
            && self.z > 0.0
    }

    /// Returns `true` when this unshifted entry carries a `y` component in its low 16 bits.
    #[inline]
    fn has_y_lo(&self) -> bool {
        (self.flags & (PGXP_FLAG_VALID_Y | PGXP_FLAG_VALID_Z | PGXP_FLAG_HALF_Y_LO))
            == (PGXP_FLAG_VALID_Y | PGXP_FLAG_VALID_Z | PGXP_FLAG_HALF_Y_LO)
            && self.shift() == 0
            && self.y.is_finite()
            && self.z.is_finite()
            && self.z > 0.0
    }

    /// Return the current left-shift count (`0..=15`) tracked for packed-flag `SLL`/`SRA` sequences.
    #[inline]
    const fn shift(&self) -> u8 {
        ((self.flags & PGXP_SHIFT_MASK) >> PGXP_SHIFT_POS) as u8
    }

    /// Return a copy of this shadow entry with its tracked left-shift count updated to `shift`
    /// and its expected packed 32-bit word set to `raw_xy`.
    #[inline]
    const fn with_shift(self, shift: u8, raw_xy: u32) -> Self {
        Self {
            x: self.x,
            y: self.y,
            z: self.z,
            flags: (self.flags & !PGXP_SHIFT_MASK) | (((shift as u32) & 0xF) << PGXP_SHIFT_POS),
            raw_xy,
        }
    }

    /// Validate this shadow entry against a 32-bit GP0 vertex `word` within `tolerance` pixels.
    ///
    /// Rejects stale, shifted, overwritten, non-positive-Z, or out-of-tolerance entries so 2D
    /// sprites and HUD overlays cleanly fall back to exact PlayStation integer coordinates.
    #[must_use]
    #[inline]
    pub fn validate(&self, word: u32, tolerance: f32) -> Option<PgxpVert> {
        if !self.is_valid() || self.shift() != 0 || self.raw_xy != word {
            return None;
        }
        if (self.flags & PGXP_FLAG_CLAMPED) == 0 {
            let sx = f32::from(word as i16);
            let sy = f32::from((word >> 16) as i16);
            if (self.x - sx).abs() > tolerance || (self.y - sy).abs() > tolerance {
                return None;
            }
        }
        Some(PgxpVert { x: self.x, y: self.y, z: self.z, valid: true })
    }
}

#[inline(always)]
const fn pack_sxy_pair(xy: [i16; 2]) -> u32 {
    (xy[0] as u16 as u32) | ((xy[1] as u16 as u32) << 16)
}

#[inline(always)]
const fn cache_slot(raw_xy: u32) -> usize {
    // Knuth multiplicative hash mapped to VERTEX_CACHE_SIZE power-of-two slots.
    ((raw_xy.wrapping_mul(0x9E37_79B1)) >> 20) as usize & (VERTEX_CACHE_SIZE - 1)
}

/// Evaluate PGXP shadow propagation for bitwise / flag / halfword-pack operations
/// (`AND`/`ANDI`/`OR`/`ORI`/`XOR`/`XORI`, plus shifted-flag and X/Y recombine paths of `ADD`/`ADDU`).
#[inline(always)]
fn eval_bitwise_shadow(a: PgxpValue, b: PgxpValue, src_a: u8, src_b: u8, val: u32) -> PgxpValue {
    // 1. Shifted low-bit flag packing (`SLL` + flag op + `SRA`).
    let a_shifted = a.is_valid() && a.shift() > 0;
    let b_shifted = b.is_valid() && b.shift() > 0;
    let shifted_cand = match (a_shifted, b_shifted) {
        (true, false) => Some(a),
        (false, true) => Some(b),
        (true, true) if src_a == src_b => Some(a),
        _ => None,
    };
    if let Some(src_val) = shifted_cand {
        let k = src_val.shift();
        if ((val as i32) >> k) == ((src_val.raw_xy as i32) >> k) {
            return src_val.with_shift(k, val);
        }
        return PgxpValue::INVALID;
    }

    // 2. Recombine an unshifted low-16 X shadow and an unshifted high-16 Y shadow (`OR`/`ADDU`).
    if src_b != 0 && src_a != src_b {
        if a.has_x_lo()
            && b.has_y_hi()
            && (a.raw_xy & 0xFFFF) == (val & 0xFFFF)
            && (b.raw_xy & 0xFFFF_0000) == (val & 0xFFFF_0000)
        {
            return PgxpValue {
                x: a.x,
                y: b.y,
                z: a.z,
                flags: PGXP_FLAG_VALID_ALL | ((a.flags | b.flags) & PGXP_FLAG_CLAMPED),
                raw_xy: val,
            };
        }
        if b.has_x_lo()
            && a.has_y_hi()
            && (b.raw_xy & 0xFFFF) == (val & 0xFFFF)
            && (a.raw_xy & 0xFFFF_0000) == (val & 0xFFFF_0000)
        {
            return PgxpValue {
                x: b.x,
                y: a.y,
                z: b.z,
                flags: PGXP_FLAG_VALID_ALL | ((a.flags | b.flags) & PGXP_FLAG_CLAMPED),
                raw_xy: val,
            };
        }
    }

    // 3. Extract low-16 X (`ANDI 0xFFFF` / `AND`) or high-16 Y (`AND 0xFFFF_0000`) from a single operand.
    let a_any = a.has_any_valid() && a.shift() == 0;
    let b_any = b.has_any_valid() && b.shift() == 0;
    let single = match (a_any, b_any) {
        (true, false) => Some(a),
        (false, true) => Some(b),
        _ => None,
    };
    if let Some(s) = single {
        if s.has_x_lo() && val == (s.raw_xy & 0xFFFF) {
            return PgxpValue {
                x: s.x,
                y: 0.0,
                z: s.z,
                flags: PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z | (s.flags & PGXP_FLAG_CLAMPED),
                raw_xy: val,
            };
        }
        if s.has_y_hi() && val == (s.raw_xy & 0xFFFF_0000) {
            return PgxpValue {
                x: 0.0,
                y: s.y,
                z: s.z,
                flags: PGXP_FLAG_VALID_Y | PGXP_FLAG_VALID_Z | (s.flags & PGXP_FLAG_CLAMPED),
                raw_xy: val,
            };
        }
    }

    PgxpValue::INVALID
}

/// Apply an integer screen-offset adjustment (`ADD`/`ADDU`/`ADDI`/`ADDIU`/`SUB`/`SUBU`) to an
/// unshifted full vertex or single X/Y coordinate component while preserving sub-pixel fractions.
#[inline(always)]
fn apply_screen_offset(v: PgxpValue, val: u32) -> PgxpValue {
    if v.is_valid() {
        let old_x = v.raw_xy as i16;
        let old_y = (v.raw_xy >> 16) as i16;
        let new_x = val as i16;
        let new_y = (val >> 16) as i16;
        let dx = i32::from(new_x) - i32::from(old_x);
        let dy = i32::from(new_y) - i32::from(old_y);
        if dx.abs() <= 1024 && dy.abs() <= 1024 && new_x.abs() <= 2048 && new_y.abs() <= 2048 {
            return PgxpValue {
                x: v.x + dx as f32,
                y: v.y + dy as f32,
                z: v.z,
                flags: v.flags,
                raw_xy: val,
            };
        }
        return PgxpValue::INVALID;
    }
    if v.has_x_lo() && (v.flags & PGXP_FLAG_VALID_Y) == 0 {
        let old_x = v.raw_xy as i16;
        let new_x = val as i16;
        let dx = i32::from(new_x) - i32::from(old_x);
        if dx.abs() <= 1024 && new_x.abs() <= 2048 {
            return PgxpValue { x: v.x + dx as f32, y: 0.0, z: v.z, flags: v.flags, raw_xy: val };
        }
        return PgxpValue::INVALID;
    }
    if v.has_y_lo() {
        let old_y = v.raw_xy as i16;
        let new_y = val as i16;
        let dy = i32::from(new_y) - i32::from(old_y);
        if dy.abs() <= 1024 && new_y.abs() <= 2048 {
            return PgxpValue { x: 0.0, y: v.y + dy as f32, z: v.z, flags: v.flags, raw_xy: val };
        }
    }
    PgxpValue::INVALID
}

/// Complete PGXP runtime state implementing [`GtePrecisionHook`] and [`PgxpBusHook`].
///
/// Shadow buffers (`ram_shadow`, `scratchpad_shadow`, `vertex_cache`) are allocated lazily
/// only when [`PgxpConfig::mode`] is not [`PgxpMode::Off`], and freed immediately when set
/// back to [`PgxpMode::Off`].
#[derive(Clone, Debug)]
pub struct PgxpState {
    config: PgxpConfig,
    ram_words: usize,
    ram_shadow: Vec<PgxpValue>,
    /// Packed 1-bit-per-word validity bitmap mirroring `ram_shadow[i].is_valid()`
    /// (64 KiB for 2 MiB Main RAM, 256 KiB for 8 MiB Main RAM) so `ps1-r3000-jit`
    /// can skip PGXP FFI calls on Main RAM loads/stores that do not touch tracked vertices.
    ram_valid_bitmap: Vec<u64>,
    scratchpad_shadow: Vec<PgxpValue>,
    sxy_shadow: [PgxpValue; 3],
    sz_shadow: [f32; 4],
    gpr_shadow: [PgxpValue; 32],
    pending_gpr_load: (u8, PgxpValue),
    /// Bitmask of valid GPR shadows (bits `1..=31`) and valid pending load shadow (bit `0`).
    gpr_valid_mask: u32,
    vertex_cache: Vec<PgxpValue>,
    direct_gp0_pending: Option<PgxpValue>,
    tolerance: f32,
}

impl Default for PgxpState {
    fn default() -> Self {
        Self::off()
    }
}

impl PgxpState {
    /// Create a disabled (`PgxpMode::Off`) PGXP instance with zero heap allocation.
    #[must_use]
    pub fn off() -> Self {
        Self::new(PgxpConfig::default())
    }

    /// Create a PGXP instance with the given [`PgxpConfig`].
    ///
    /// Allocates shadow memory immediately if `config.mode != PgxpMode::Off`; allocates
    /// nothing when `config.mode == PgxpMode::Off`.
    #[must_use]
    pub fn new(config: PgxpConfig) -> Self {
        let mut state = Self {
            config: PgxpConfig { mode: PgxpMode::Off, ..config },
            ram_words: DEFAULT_RAM_WORDS,
            ram_shadow: Vec::new(),
            ram_valid_bitmap: Vec::new(),
            scratchpad_shadow: Vec::new(),
            sxy_shadow: [PgxpValue::INVALID; 3],
            sz_shadow: [0.0; 4],
            gpr_shadow: [PgxpValue::INVALID; 32],
            pending_gpr_load: (0, PgxpValue::INVALID),
            gpr_valid_mask: 0,
            vertex_cache: Vec::new(),
            direct_gp0_pending: None,
            tolerance: DEFAULT_TOLERANCE,
        };
        state.set_config(config);
        state
    }

    /// Return the active [`PgxpConfig`].
    #[must_use]
    #[inline]
    pub const fn config(&self) -> PgxpConfig {
        self.config
    }

    /// Update configuration, lazily allocating shadow tables when enabled and freeing them
    /// completely when set back to [`PgxpMode::Off`].
    pub fn set_config(&mut self, config: PgxpConfig) {
        self.config = config;
        if config.mode.is_off() {
            self.ram_shadow = Vec::new();
            self.ram_valid_bitmap = Vec::new();
            self.scratchpad_shadow = Vec::new();
            self.vertex_cache = Vec::new();
            self.clear_registers();
            return;
        }
        if self.ram_shadow.len() != self.ram_words {
            self.ram_shadow = vec![PgxpValue::INVALID; self.ram_words];
            self.ram_valid_bitmap = vec![0u64; self.ram_words.div_ceil(64)];
        }
        if self.scratchpad_shadow.len() != SCRATCHPAD_WORDS {
            self.scratchpad_shadow = vec![PgxpValue::INVALID; SCRATCHPAD_WORDS];
        }
        if config.vertex_cache {
            if self.vertex_cache.len() != VERTEX_CACHE_SIZE {
                self.vertex_cache = vec![PgxpValue::INVALID; VERTEX_CACHE_SIZE];
            }
        } else {
            self.vertex_cache = Vec::new();
        }
        if !config.mode.needs_cpu_tracking() {
            self.gpr_shadow.fill(PgxpValue::INVALID);
            self.pending_gpr_load = (0, PgxpValue::INVALID);
            self.gpr_valid_mask = 0;
        }
    }

    /// Resize Main RAM shadow coverage (for example, 2 MiB standard or 8 MiB devkit RAM).
    ///
    /// Does not allocate if PGXP is currently [`PgxpMode::Off`]; remembers the target size
    /// for the next time PGXP is enabled.
    pub fn set_ram_bytes(&mut self, bytes: usize) {
        let words = (bytes / 4).clamp(DEFAULT_RAM_WORDS, MAX_RAM_WORDS).next_power_of_two();
        let words = words.min(MAX_RAM_WORDS);
        self.ram_words = words;
        if !self.config.mode.is_off() && self.ram_shadow.len() != words {
            self.ram_shadow.resize(words, PgxpValue::INVALID);
            self.ram_valid_bitmap.resize(words.div_ceil(64), 0u64);
        }
    }

    /// Returns `true` when PGXP shadow tables are currently allocated.
    #[must_use]
    #[inline]
    pub fn is_allocated(&self) -> bool {
        !self.ram_shadow.is_empty()
    }

    /// Total heap bytes currently held by PGXP shadow tables and vertex cache.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        (self.ram_shadow.capacity()
            + self.scratchpad_shadow.capacity()
            + self.vertex_cache.capacity())
            * core::mem::size_of::<PgxpValue>()
            + self.ram_valid_bitmap.capacity() * core::mem::size_of::<u64>()
    }

    /// Set the coordinate validation tolerance in 1x PlayStation pixels.
    pub fn set_tolerance(&mut self, tolerance: f32) {
        self.tolerance = tolerance.max(0.0);
    }

    /// Clear all GTE, CPU GPR, and direct-GP0 shadow registers.
    fn clear_registers(&mut self) {
        self.sxy_shadow.fill(PgxpValue::INVALID);
        self.sz_shadow.fill(0.0);
        self.gpr_shadow.fill(PgxpValue::INVALID);
        self.pending_gpr_load = (0, PgxpValue::INVALID);
        self.gpr_valid_mask = 0;
        self.direct_gp0_pending = None;
    }

    /// Clear the fallback vertex cache without deallocating it.
    pub fn clear_vertex_cache(&mut self) {
        self.vertex_cache.fill(PgxpValue::INVALID);
    }

    /// Read a shadow entry from Main RAM or Scratchpad by physical address.
    #[inline(always)]
    fn read_mem_shadow(&self, phys_addr: u32) -> PgxpValue {
        if phys_addr < 0x0080_0000 {
            if !self.ram_shadow.is_empty() {
                let mask = self.ram_shadow.len() - 1;
                let word_idx = ((phys_addr >> 2) as usize) & mask;
                if (self.ram_valid_bitmap[word_idx >> 6] & (1u64 << (word_idx & 63))) == 0 {
                    return PgxpValue::INVALID;
                }
                return self.ram_shadow[word_idx];
            }
        } else if (0x1F80_0000..0x1F80_0400).contains(&phys_addr)
            && !self.scratchpad_shadow.is_empty()
        {
            let word_idx = ((phys_addr & 0x3FC) >> 2) as usize;
            return self.scratchpad_shadow[word_idx];
        }
        PgxpValue::INVALID
    }

    /// Clear `ram_valid_bitmap` bits and invalidate only previously-valid `ram_shadow` entries
    /// in inclusive word range `first..=last`.
    #[inline]
    fn clear_ram_valid_range(&mut self, first: usize, last: usize) {
        let first_word = first >> 6;
        let last_word = last >> 6;
        let mut clear_masked = |bw: usize, mask: u64| {
            let mut bits = self.ram_valid_bitmap[bw] & mask;
            if bits != 0 {
                self.ram_valid_bitmap[bw] &= !bits;
                let base = bw << 6;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    self.ram_shadow[base + tz].flags = 0;
                    bits &= bits - 1;
                }
            }
        };
        if first_word == last_word {
            let count = (last - first + 1) as u32;
            let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << (first & 63) };
            clear_masked(first_word, mask);
            return;
        }
        let first_mask = !0u64 << (first & 63);
        clear_masked(first_word, first_mask);
        for bw in first_word + 1..last_word {
            clear_masked(bw, u64::MAX);
        }
        let last_bits = (last & 63) as u32 + 1;
        let last_mask = if last_bits == 64 { u64::MAX } else { (1u64 << last_bits) - 1 };
        clear_masked(last_word, last_mask);
    }

    /// Write a shadow entry to Main RAM or Scratchpad by physical address.
    #[inline(always)]
    fn write_mem_shadow(&mut self, phys_addr: u32, val: PgxpValue) {
        if phys_addr < 0x0080_0000 {
            if !self.ram_shadow.is_empty() {
                let mask = self.ram_shadow.len() - 1;
                let word_idx = ((phys_addr >> 2) as usize) & mask;
                let bw = word_idx >> 6;
                let bit = 1u64 << (word_idx & 63);
                if val.has_any_valid() {
                    self.ram_shadow[word_idx] = val;
                    self.ram_valid_bitmap[bw] |= bit;
                } else if (self.ram_valid_bitmap[bw] & bit) != 0 {
                    self.ram_valid_bitmap[bw] &= !bit;
                    self.ram_shadow[word_idx].flags = 0;
                }
            }
        } else if (0x1F80_0000..0x1F80_0400).contains(&phys_addr)
            && !self.scratchpad_shadow.is_empty()
        {
            let word_idx = ((phys_addr & 0x3FC) >> 2) as usize;
            self.scratchpad_shadow[word_idx] = val;
        }
    }

    /// Read the shadow [`PgxpValue`] associated with GTE data register `reg` (`12..=15`).
    #[inline]
    fn read_gte_shadow(&self, reg: u8) -> PgxpValue {
        match reg & 31 {
            12 => self.sxy_shadow[0],
            13 => self.sxy_shadow[1],
            14 | 15 => self.sxy_shadow[2],
            _ => PgxpValue::INVALID,
        }
    }

    /// Write a shadow [`PgxpValue`] to GTE data register `reg` (handling `SXYP` push on `15`).
    #[inline]
    fn write_gte_shadow(&mut self, reg: u8, val: PgxpValue, raw_value: u32) {
        match reg & 31 {
            12 => self.sxy_shadow[0] = val,
            13 => self.sxy_shadow[1] = val,
            14 => self.sxy_shadow[2] = val,
            15 => {
                self.sxy_shadow[0] = self.sxy_shadow[1];
                self.sxy_shadow[1] = self.sxy_shadow[2];
                self.sxy_shadow[2] = val;
            }
            16 => self.sz_shadow[0] = f32::from(raw_value as u16),
            17 => self.sz_shadow[1] = f32::from(raw_value as u16),
            18 => self.sz_shadow[2] = f32::from(raw_value as u16),
            19 => self.sz_shadow[3] = f32::from(raw_value as u16),
            _ => {}
        }
    }

    /// Look up a validated [`PgxpVert`] in the fallback vertex cache by packed integer `word`.
    #[must_use]
    #[inline]
    pub fn lookup_vertex_cache(&self, word: u32) -> Option<PgxpVert> {
        if !self.config.vertex_cache || self.vertex_cache.is_empty() {
            return None;
        }
        self.vertex_cache[cache_slot(word)].validate(word, self.tolerance)
    }

    /// Look up a validated [`PgxpVert`] from Main RAM / Scratchpad shadow memory (falling back
    /// to the vertex cache when enabled).
    #[must_use]
    #[inline]
    pub fn lookup_ram(&self, phys_addr: u32, word: u32) -> Option<PgxpVert> {
        if self.config.mode.is_off() {
            return None;
        }
        if let Some(v) = self.read_mem_shadow(phys_addr).validate(word, self.tolerance) {
            return Some(v);
        }
        self.lookup_vertex_cache(word)
    }

    /// Clear `gpr_shadow[reg]` only if its validity bit is currently set.
    #[inline(always)]
    fn clear_gpr_shadow(&mut self, reg: u8) {
        let idx = (reg & 31) as usize;
        let bit = 1u32 << idx;
        if idx != 0 && (self.gpr_valid_mask & bit) != 0 {
            self.gpr_valid_mask &= !bit;
            self.gpr_shadow[idx].flags = 0;
        }
    }

    /// Write `val` into `gpr_shadow[reg]` and keep `gpr_valid_mask` in sync.
    #[inline(always)]
    fn set_gpr_shadow(&mut self, reg: u8, val: PgxpValue) {
        let idx = (reg & 31) as usize;
        if idx == 0 {
            return;
        }
        let bit = 1u32 << idx;
        if val.has_any_valid() {
            self.gpr_shadow[idx] = val;
            self.gpr_valid_mask |= bit;
        } else if (self.gpr_valid_mask & bit) != 0 {
            self.gpr_valid_mask &= !bit;
            self.gpr_shadow[idx].flags = 0;
        }
    }

    /// Update `pending_gpr_load` and keep bit `0` of `gpr_valid_mask` in sync.
    #[inline(always)]
    fn set_pending_gpr_load(&mut self, reg: u8, val: PgxpValue) {
        let idx = reg & 31;
        if idx != 0 && val.has_any_valid() {
            self.pending_gpr_load = (idx, val);
            self.gpr_valid_mask |= 1;
        } else if idx != 0 && (self.gpr_valid_mask & (1u32 << idx)) != 0 {
            self.pending_gpr_load.0 = idx;
            self.pending_gpr_load.1.flags = 0;
            self.gpr_valid_mask &= !1;
        } else {
            self.pending_gpr_load.0 = 0;
            self.gpr_valid_mask &= !1;
        }
    }

    /// Commit any pending MIPS load-delay shadow to `pending_reg` unless skipped.
    #[inline(always)]
    fn commit_pending_unless(&mut self, pending_reg: u8, skip_reg: u8) {
        let preg = self.pending_gpr_load.0;
        if preg == 0 {
            return;
        }
        self.pending_gpr_load.0 = 0;
        let had_valid = (self.gpr_valid_mask & 1) != 0;
        self.gpr_valid_mask &= !1;
        if pending_reg != 0 && preg == pending_reg && preg != skip_reg {
            if had_valid {
                let pval = self.pending_gpr_load.1;
                self.set_gpr_shadow(preg, pval);
            } else {
                self.clear_gpr_shadow(preg);
            }
        }
    }
}

impl GtePrecisionHook for PgxpState {
    fn on_rtps_vertex(&mut self, v: GtePreciseVertex) {
        if self.config.mode.is_off() {
            return;
        }
        let sxy_clamped = (v.gte_flag & ((1 << 14) | (1 << 13))) != 0;
        let (x, y, clamped_flag) = if self.config.preserve_projection {
            (v.x, v.y, if sxy_clamped { PGXP_FLAG_CLAMPED } else { 0 })
        } else {
            (v.x.clamp(-1024.0, 1023.0), v.y.clamp(-1024.0, 1023.0), 0)
        };

        let mut flags = clamped_flag;
        if x.is_finite() && y.is_finite() {
            flags |= PGXP_FLAG_VALID_XY;
        }
        if v.z.is_finite() && v.z > 0.0 {
            flags |= PGXP_FLAG_VALID_Z;
        }

        let entry = PgxpValue { x, y, z: v.z, flags, raw_xy: v.raw_sxy };
        self.sxy_shadow[0] = self.sxy_shadow[1];
        self.sxy_shadow[1] = self.sxy_shadow[2];
        self.sxy_shadow[2] = entry;

        self.sz_shadow[0] = self.sz_shadow[1];
        self.sz_shadow[1] = self.sz_shadow[2];
        self.sz_shadow[2] = self.sz_shadow[3];
        self.sz_shadow[3] = v.z;

        if self.config.vertex_cache && !self.vertex_cache.is_empty() && entry.is_valid() {
            self.vertex_cache[cache_slot(v.raw_sxy)] = entry;
        }
    }

    fn on_nclip(&mut self, sxy: [[i16; 2]; 3]) -> Option<i64> {
        if self.config.mode.is_off() || !self.config.culling_correction {
            return None;
        }
        let v0 = self.sxy_shadow[0].validate(pack_sxy_pair(sxy[0]), self.tolerance)?;
        let v1 = self.sxy_shadow[1].validate(pack_sxy_pair(sxy[1]), self.tolerance)?;
        let v2 = self.sxy_shadow[2].validate(pack_sxy_pair(sxy[2]), self.tolerance)?;

        let x0 = f64::from(v0.x);
        let y0 = f64::from(v0.y);
        let x1 = f64::from(v1.x);
        let y1 = f64::from(v1.y);
        let x2 = f64::from(v2.x);
        let y2 = f64::from(v2.y);

        let area = x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1);
        if !area.is_finite() {
            return None;
        }
        if area > 0.0 {
            Some((area.round() as i64).max(1))
        } else if area < 0.0 {
            Some((area.round() as i64).min(-1))
        } else {
            Some(0)
        }
    }
}

impl PgxpBusHook for PgxpState {
    #[inline]
    fn needs_cpu_tracking(&self) -> bool {
        self.config.mode.needs_cpu_tracking()
    }

    #[inline]
    fn gpr_shadow_mask(&self) -> u32 {
        self.gpr_valid_mask
    }

    #[inline]
    fn gpr_shadow_mask_ptr(&self) -> *const u32 {
        core::ptr::from_ref(&self.gpr_valid_mask)
    }

    #[inline]
    fn ram_valid_bitmap(&self) -> (*const u64, usize) {
        if self.ram_valid_bitmap.is_empty() {
            (core::ptr::null(), 0)
        } else {
            (self.ram_valid_bitmap.as_ptr(), self.ram_shadow.len())
        }
    }

    #[inline]
    fn ram_valid_bitmap_slice(&self) -> &[u64] {
        &self.ram_valid_bitmap
    }

    #[inline]
    fn uses_vertex_cache(&self) -> bool {
        self.config.vertex_cache && !self.vertex_cache.is_empty()
    }

    fn reset(&mut self) {
        self.ram_shadow.fill(PgxpValue::INVALID);
        self.ram_valid_bitmap.fill(0);
        self.scratchpad_shadow.fill(PgxpValue::INVALID);
        self.vertex_cache.fill(PgxpValue::INVALID);
        self.clear_registers();
    }

    fn clear_gpr_shadows(&mut self) {
        if self.gpr_valid_mask != 0 {
            self.gpr_shadow.fill(PgxpValue::INVALID);
            self.pending_gpr_load = (0, PgxpValue::INVALID);
            self.gpr_valid_mask = 0;
        }
    }

    fn on_frame_end(&mut self) {
        if !self.vertex_cache.is_empty() {
            self.vertex_cache.fill(PgxpValue::INVALID);
        }
    }

    #[inline]
    fn invalidate_ram_word(&mut self, ram_offset: usize) {
        if !self.ram_shadow.is_empty() {
            let mask = self.ram_shadow.len() - 1;
            let word_idx = (ram_offset >> 2) & mask;
            let bw = word_idx >> 6;
            let bit = 1u64 << (word_idx & 63);
            if (self.ram_valid_bitmap[bw] & bit) != 0 {
                self.ram_valid_bitmap[bw] &= !bit;
                self.ram_shadow[word_idx].flags = 0;
            }
        }
    }

    fn invalidate_ram_range(&mut self, start: usize, len: usize) {
        if self.ram_shadow.is_empty() || len == 0 {
            return;
        }
        let words = self.ram_shadow.len();
        let mask = words - 1;
        if len >= words * 4 {
            self.clear_ram_valid_range(0, words - 1);
            return;
        }
        let first = (start >> 2) & mask;
        let last = ((start + len - 1) >> 2) & mask;
        if first <= last {
            self.clear_ram_valid_range(first, last);
        } else {
            self.clear_ram_valid_range(first, words - 1);
            self.clear_ram_valid_range(0, last);
        }
    }

    #[inline]
    fn invalidate_scratchpad_word(&mut self, sp_offset: usize) {
        if !self.scratchpad_shadow.is_empty() {
            self.scratchpad_shadow[(sp_offset >> 2) & (SCRATCHPAD_WORDS - 1)] = PgxpValue::INVALID;
        }
    }

    #[inline]
    fn on_mtc2(&mut self, gte_reg: u8, value: u32) {
        if self.config.mode.is_off() {
            return;
        }
        self.write_gte_shadow(gte_reg, PgxpValue::INVALID, value);
    }

    #[inline]
    fn on_swc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32) {
        if self.config.mode.is_off() {
            return;
        }
        let src = self.read_gte_shadow(gte_reg);
        let entry = if src.is_valid() && src.raw_xy == value { src } else { PgxpValue::INVALID };
        if phys_addr == 0x1F80_1810 {
            self.direct_gp0_pending = if entry.is_valid() { Some(entry) } else { None };
        } else {
            self.write_mem_shadow(phys_addr, entry);
        }
    }

    #[inline]
    fn on_lwc2(&mut self, gte_reg: u8, phys_addr: u32, value: u32) {
        if self.config.mode.is_off() {
            return;
        }
        let mem = self.read_mem_shadow(phys_addr);
        let entry = if mem.is_valid() && mem.raw_xy == value { mem } else { PgxpValue::INVALID };
        self.write_gte_shadow(gte_reg, entry, value);
    }

    #[inline]
    fn lookup_dma_vertex(&self, ram_offset: usize, word: u32) -> Option<PgxpVert> {
        if self.config.mode.is_off() {
            return None;
        }
        if !self.ram_shadow.is_empty() {
            let mask = self.ram_shadow.len() - 1;
            if let Some(v) =
                self.ram_shadow[(ram_offset >> 2) & mask].validate(word, self.tolerance)
            {
                return Some(v);
            }
        }
        self.lookup_vertex_cache(word)
    }

    #[inline]
    fn lookup_direct_gp0(&mut self, word: u32) -> Option<PgxpVert> {
        if self.config.mode.is_off() {
            return None;
        }
        if let Some(pending) = self.direct_gp0_pending.take()
            && let Some(v) = pending.validate(word, self.tolerance)
        {
            return Some(v);
        }
        self.lookup_vertex_cache(word)
    }

    #[inline]
    fn on_cpu_commit_load_delay(&mut self, pending_reg: u8) {
        self.commit_pending_unless(pending_reg, 0);
    }

    #[inline]
    fn on_cpu_gpr_move(&mut self, dst: u8, src: u8, val: u32, pending_reg: u8) {
        let src_bit = (1u32 << (src & 31)) & !1;
        if (self.gpr_valid_mask & src_bit) == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let src_val = self.gpr_shadow[(src & 31) as usize];
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            if src_val.raw_xy == val {
                self.set_gpr_shadow(dst, src_val);
            } else {
                self.clear_gpr_shadow(dst);
            }
        }
    }

    #[inline]
    fn on_cpu_gpr_sll(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        let src_bit = (1u32 << (src & 31)) & !1;
        if (self.gpr_valid_mask & src_bit) == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let src_val = self.gpr_shadow[(src & 31) as usize];
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry = if shamt == 16 && src_val.raw_xy.wrapping_shl(16) == val {
                if src_val.has_y_lo() {
                    // Shift extracted low-16 Y back into high 16 bits for `OR` repacking.
                    PgxpValue {
                        x: 0.0,
                        y: src_val.y,
                        z: src_val.z,
                        flags: PGXP_FLAG_VALID_Y
                            | PGXP_FLAG_VALID_Z
                            | (src_val.flags & PGXP_FLAG_CLAMPED),
                        raw_xy: val,
                    }
                } else if src_val.has_x_lo() {
                    // `SLL 16` before `SRA 16` to sign-extend X in the low 16 bits.
                    PgxpValue {
                        x: src_val.x,
                        y: 0.0,
                        z: src_val.z,
                        flags: PGXP_FLAG_VALID_X
                            | PGXP_FLAG_VALID_Z
                            | PGXP_FLAG_X_IN_HI
                            | (src_val.flags & PGXP_FLAG_CLAMPED),
                        raw_xy: val,
                    }
                } else {
                    PgxpValue::INVALID
                }
            } else {
                let new_shift = src_val.shift().saturating_add(shamt);
                if src_val.is_valid()
                    && shamt > 0
                    && new_shift <= 15
                    && src_val.raw_xy.wrapping_shl(u32::from(shamt)) == val
                    && ((val as i32) >> shamt) as u32 == src_val.raw_xy
                {
                    src_val.with_shift(new_shift, val)
                } else {
                    PgxpValue::INVALID
                }
            };
            self.set_gpr_shadow(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_gpr_sra(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        let src_bit = (1u32 << (src & 31)) & !1;
        if (self.gpr_valid_mask & src_bit) == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let src_val = self.gpr_shadow[(src & 31) as usize];
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let cur_shift = src_val.shift();
            let entry = if shamt == 16 && ((src_val.raw_xy as i32) >> 16) as u32 == val {
                if (src_val.flags & PGXP_FLAG_X_IN_HI) != 0
                    && (src_val.flags & (PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z))
                        == (PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z)
                    && cur_shift == 0
                {
                    // Finish `SLL 16; SRA 16` sign-extension of X into the low 16 bits.
                    PgxpValue {
                        x: src_val.x,
                        y: 0.0,
                        z: src_val.z,
                        flags: PGXP_FLAG_VALID_X
                            | PGXP_FLAG_VALID_Z
                            | (src_val.flags & PGXP_FLAG_CLAMPED),
                        raw_xy: val,
                    }
                } else if src_val.has_y_hi() {
                    // Extract signed high-16 Y component into the low 16 bits.
                    PgxpValue {
                        x: 0.0,
                        y: src_val.y,
                        z: src_val.z,
                        flags: PGXP_FLAG_VALID_Y
                            | PGXP_FLAG_VALID_Z
                            | PGXP_FLAG_HALF_Y_LO
                            | (src_val.flags & PGXP_FLAG_CLAMPED),
                        raw_xy: val,
                    }
                } else {
                    PgxpValue::INVALID
                }
            } else if src_val.is_valid()
                && shamt > 0
                && shamt <= cur_shift
                && ((src_val.raw_xy as i32) >> shamt) as u32 == val
            {
                src_val.with_shift(cur_shift - shamt, val)
            } else {
                PgxpValue::INVALID
            };
            self.set_gpr_shadow(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_gpr_srl(&mut self, dst: u8, src: u8, shamt: u8, val: u32, pending_reg: u8) {
        let src_bit = (1u32 << (src & 31)) & !1;
        if (self.gpr_valid_mask & src_bit) == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let src_val = self.gpr_shadow[(src & 31) as usize];
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry = if shamt == 16 && src_val.has_y_hi() && (src_val.raw_xy >> 16) == val {
                // Extract unsigned high-16 Y component into the low 16 bits.
                PgxpValue {
                    x: 0.0,
                    y: src_val.y,
                    z: src_val.z,
                    flags: PGXP_FLAG_VALID_Y
                        | PGXP_FLAG_VALID_Z
                        | PGXP_FLAG_HALF_Y_LO
                        | (src_val.flags & PGXP_FLAG_CLAMPED),
                    raw_xy: val,
                }
            } else {
                PgxpValue::INVALID
            };
            self.set_gpr_shadow(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_gpr_flag_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8) {
        let a_bit = (1u32 << (src_a & 31)) & !1;
        let b_bit = (1u32 << (src_b & 31)) & !1;
        let active = self.gpr_valid_mask & (a_bit | b_bit);
        if active == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let a = if (active & a_bit) != 0 {
            self.gpr_shadow[(src_a & 31) as usize]
        } else {
            PgxpValue::INVALID
        };
        let b = if (active & b_bit) != 0 {
            self.gpr_shadow[(src_b & 31) as usize]
        } else {
            PgxpValue::INVALID
        };
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry = eval_bitwise_shadow(a, b, src_a, src_b, val);
            self.set_gpr_shadow(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_gpr_add_op(&mut self, dst: u8, src_a: u8, src_b: u8, val: u32, pending_reg: u8) {
        let a_bit = (1u32 << (src_a & 31)) & !1;
        let b_bit = (1u32 << (src_b & 31)) & !1;
        let active = self.gpr_valid_mask & (a_bit | b_bit);
        if active == 0 {
            self.commit_pending_unless(pending_reg, dst);
            self.clear_gpr_shadow(dst);
            return;
        }
        let a = if (active & a_bit) != 0 {
            self.gpr_shadow[(src_a & 31) as usize]
        } else {
            PgxpValue::INVALID
        };
        let b = if (active & b_bit) != 0 {
            self.gpr_shadow[(src_b & 31) as usize]
        } else {
            PgxpValue::INVALID
        };
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let mut entry = eval_bitwise_shadow(a, b, src_a, src_b, val);
            if !entry.has_any_valid() {
                // Screen-offset adjustment when exactly one operand carries an unshifted vertex
                // or single X/Y coordinate component.
                let a_ok = a.has_any_valid() && a.shift() == 0;
                let b_ok = b.has_any_valid() && b.shift() == 0;
                let single = match (a_ok, b_ok) {
                    (true, false) => Some(a),
                    (false, true) => Some(b),
                    _ => None,
                };
                if let Some(v) = single {
                    entry = apply_screen_offset(v, val);
                }
            }
            self.set_gpr_shadow(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_gpr_invalidate(&mut self, dst: u8, pending_reg: u8) {
        self.commit_pending_unless(pending_reg, dst);
        self.clear_gpr_shadow(dst);
    }

    #[inline]
    fn on_cpu_mfc2(&mut self, dst: u8, gte_reg: u8, val: u32, pending_reg: u8) {
        let src = self.read_gte_shadow(gte_reg);
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry = if src.is_valid() && src.raw_xy == val { src } else { PgxpValue::INVALID };
            self.set_pending_gpr_load(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_mtc2(&mut self, src: u8, gte_reg: u8, val: u32) {
        let src_bit = (1u32 << (src & 31)) & !1;
        let entry = if (self.gpr_valid_mask & src_bit) != 0 {
            let gpr = self.gpr_shadow[(src & 31) as usize];
            if gpr.is_valid() && gpr.shift() == 0 && gpr.raw_xy == val {
                gpr
            } else {
                PgxpValue::INVALID
            }
        } else {
            PgxpValue::INVALID
        };
        self.write_gte_shadow(gte_reg, entry, val);
    }

    #[inline]
    fn on_cpu_lw(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8) {
        let mem = self.read_mem_shadow(phys_addr);
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry =
                if mem.has_any_valid() && mem.raw_xy == val { mem } else { PgxpValue::INVALID };
            self.set_pending_gpr_load(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_lh(&mut self, dst: u8, phys_addr: u32, val: u32, pending_reg: u8) {
        let mem = self.read_mem_shadow(phys_addr & !3);
        let hi_half = (phys_addr & 2) != 0;
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            let entry = if !hi_half && mem.has_x_lo() && (mem.raw_xy as u16) == (val as u16) {
                PgxpValue {
                    x: mem.x,
                    y: 0.0,
                    z: mem.z,
                    flags: PGXP_FLAG_VALID_X | PGXP_FLAG_VALID_Z | (mem.flags & PGXP_FLAG_CLAMPED),
                    raw_xy: val,
                }
            } else if hi_half && mem.has_y_hi() && ((mem.raw_xy >> 16) as u16) == (val as u16) {
                PgxpValue {
                    x: 0.0,
                    y: mem.y,
                    z: mem.z,
                    flags: PGXP_FLAG_VALID_Y
                        | PGXP_FLAG_VALID_Z
                        | PGXP_FLAG_HALF_Y_LO
                        | (mem.flags & PGXP_FLAG_CLAMPED),
                    raw_xy: val,
                }
            } else {
                PgxpValue::INVALID
            };
            self.set_pending_gpr_load(dst, entry);
        }
    }

    #[inline]
    fn on_cpu_load_invalidate(&mut self, dst: u8, pending_reg: u8) {
        self.commit_pending_unless(pending_reg, dst);
        if dst != 0 {
            self.set_pending_gpr_load(dst, PgxpValue::INVALID);
        }
    }

    #[inline]
    fn on_cpu_sw(&mut self, src: u8, phys_addr: u32, val: u32) {
        let src_bit = (1u32 << (src & 31)) & !1;
        if (self.gpr_valid_mask & src_bit) == 0 {
            if phys_addr == 0x1F80_1810 {
                self.direct_gp0_pending = None;
            } else {
                self.write_mem_shadow(phys_addr, PgxpValue::INVALID);
            }
            return;
        }
        let gpr = self.gpr_shadow[(src & 31) as usize];
        if phys_addr == 0x1F80_1810 {
            let entry = if gpr.is_valid() && gpr.raw_xy == val { Some(gpr) } else { None };
            self.direct_gp0_pending = entry;
        } else {
            let entry =
                if gpr.has_any_valid() && gpr.raw_xy == val { gpr } else { PgxpValue::INVALID };
            self.write_mem_shadow(phys_addr, entry);
        }
    }

    #[inline]
    fn on_cpu_sh(&mut self, src: u8, phys_addr: u32, val: u32) {
        let word_addr = phys_addr & !3;
        let hi_half = (phys_addr & 2) != 0;
        let src_bit = (1u32 << (src & 31)) & !1;
        let gpr = if (self.gpr_valid_mask & src_bit) != 0 {
            self.gpr_shadow[(src & 31) as usize]
        } else {
            PgxpValue::INVALID
        };
        let mut mem = self.read_mem_shadow(word_addr);
        if !gpr.has_any_valid() && !mem.has_any_valid() {
            return;
        }
        if mem.shift() != 0 || (mem.flags & (PGXP_FLAG_HALF_Y_LO | PGXP_FLAG_X_IN_HI)) != 0 {
            mem = PgxpValue::INVALID;
        }
        if !hi_half {
            if gpr.has_x_lo() && (gpr.raw_xy as u16) == (val as u16) {
                mem.x = gpr.x;
                if (mem.flags & PGXP_FLAG_VALID_Y) == 0 || mem.z <= 0.0 || !mem.z.is_finite() {
                    mem.z = gpr.z;
                }
                mem.flags = (mem.flags & (PGXP_FLAG_VALID_Y | PGXP_FLAG_CLAMPED))
                    | PGXP_FLAG_VALID_X
                    | PGXP_FLAG_VALID_Z
                    | (gpr.flags & PGXP_FLAG_CLAMPED);
                mem.raw_xy = (mem.raw_xy & 0xFFFF_0000) | (val & 0xFFFF);
            } else {
                mem.flags &= !PGXP_FLAG_VALID_X;
                if (mem.flags & PGXP_FLAG_VALID_Y) == 0 {
                    mem = PgxpValue::INVALID;
                }
            }
        } else if gpr.has_y_lo() && (gpr.raw_xy as u16) == (val as u16) {
            mem.y = gpr.y;
            if (mem.flags & PGXP_FLAG_VALID_X) == 0 || mem.z <= 0.0 || !mem.z.is_finite() {
                mem.z = gpr.z;
            }
            mem.flags = (mem.flags & (PGXP_FLAG_VALID_X | PGXP_FLAG_CLAMPED))
                | PGXP_FLAG_VALID_Y
                | PGXP_FLAG_VALID_Z
                | (gpr.flags & PGXP_FLAG_CLAMPED);
            mem.raw_xy = (mem.raw_xy & 0x0000_FFFF) | ((val & 0xFFFF) << 16);
        } else {
            mem.flags &= !PGXP_FLAG_VALID_Y;
            if (mem.flags & PGXP_FLAG_VALID_X) == 0 {
                mem = PgxpValue::INVALID;
            }
        }
        self.write_mem_shadow(word_addr, mem);
    }
}

#[cfg(test)]
mod tests {
    use core::any::Any;
    use std::sync::{Arc, Mutex};

    use ps1_gpu::{DisplayInfo, GpuBackend, GpuDrawCmd, RenderConfig, VRAM_HALFWORD_COUNT};
    use ps1_gte::Gte;
    use ps1emu_core::System;

    use super::*;

    type RecordedTriangle = (Option<[PgxpVert; 3]>, [(i32, i32); 3]);

    /// Test backend that records every `GpuDrawCmd::Triangle` pushed by `Gpu`.
    struct RecordingBackend {
        triangles: Arc<Mutex<Vec<RecordedTriangle>>>,
        config: RenderConfig,
    }

    impl GpuBackend for RecordingBackend {
        fn push_cmd(&mut self, cmd: GpuDrawCmd) {
            if let GpuDrawCmd::Triangle { v, pgxp, .. } = cmd {
                self.triangles
                    .lock()
                    .unwrap()
                    .push((pgxp, [(v[0].x, v[0].y), (v[1].x, v[1].y), (v[2].x, v[2].y)]));
            }
        }

        fn upload_rect_bytes(
            &mut self,
            _dst_x: u16,
            _dst_y: u16,
            _w: u16,
            _h: u16,
            _set_mask_bit: bool,
            _check_mask_bit: bool,
            _bytes: &[u8],
        ) {
        }

        fn upload_full_vram(&mut self, _vram: &[u16; VRAM_HALFWORD_COUNT]) {}

        fn sync_vram_to_cpu(&mut self, _vram: &mut [u16; VRAM_HALFWORD_COUNT]) {}

        fn set_config(&mut self, config: RenderConfig) {
            self.config = config;
        }

        fn config(&self) -> RenderConfig {
            self.config
        }

        fn read_display_rgba_into(&mut self, info: DisplayInfo, _out: &mut [u8]) -> (usize, usize) {
            (info.width, info.height)
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    // Minimal MIPS R3000A instruction encoders for self-contained end-to-end tests.
    const fn insn_lui(rt: u32, imm: u16) -> u32 {
        (0x0F << 26) | (rt << 16) | (imm as u32)
    }
    const fn insn_ori(rt: u32, rs: u32, imm: u16) -> u32 {
        (0x0D << 26) | (rs << 21) | (rt << 16) | (imm as u32)
    }
    const fn insn_addiu(rt: u32, rs: u32, imm: i16) -> u32 {
        (0x09 << 26) | (rs << 21) | (rt << 16) | ((imm as u16) as u32)
    }
    const fn insn_addu(rd: u32, rs: u32, rt: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | 0x21
    }
    const fn insn_or(rd: u32, rs: u32, rt: u32) -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | 0x25
    }
    const fn insn_lw(rt: u32, rs: u32, off: i16) -> u32 {
        (0x23 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
    }
    const fn insn_sw(rt: u32, rs: u32, off: i16) -> u32 {
        (0x2B << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
    }
    const fn insn_mfc2(rt: u32, rd: u32) -> u32 {
        (0x12 << 26) | (rt << 16) | (rd << 11)
    }
    const fn insn_swc2(rt: u32, rs: u32, off: i16) -> u32 {
        (0x3A << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
    }
    const fn insn_rtpt() -> u32 {
        0x4A28_0030 // RTPT sf=1, lm=0
    }
    const fn insn_beq_self() -> u32 {
        0x1000_FFFF // beq $0, $0, -1
    }

    fn write_code(sys: &mut System, base: u32, words: &[u32]) {
        let ram = sys.ram_mut();
        let off = (base & 0x001F_FFFF) as usize;
        for (i, &w) in words.iter().enumerate() {
            ram[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    /// Configure GTE with identity rotation, `H = 256`, `OFX = 160.25`, `OFY = 120.75`,
    /// and three vertices at `z = 256.5`, `300.25`, `400.0` so every vertex produces
    /// distinct sub-pixel `(fx, fy, fz)` coordinates.
    fn setup_subpixel_gte(gte: &mut Gte) -> [(f32, f32, f32); 3] {
        // Identity rotation (4096 = 1.0 in 1.3.12)
        gte.write_ctrl(0, 0x0000_1000); // RT11=4096, RT12=0
        gte.write_ctrl(1, 0x0000_0000); // RT13=0, RT21=0
        gte.write_ctrl(2, 0x0000_1000); // RT22=4096, RT23=0
        gte.write_ctrl(3, 0x0000_0000); // RT31=0, RT32=0
        gte.write_ctrl(4, 0x0000_1000); // RT33=4096
        // Translation (0, 0, 256)
        gte.write_ctrl(5, 0);
        gte.write_ctrl(6, 0);
        gte.write_ctrl(7, 256);
        // OFX = 160.25 (160 << 16 | 0x4000), OFY = 120.75 (120 << 16 | 0xC000), H = 256
        let ofx: i32 = (160 << 16) | 0x4000;
        let ofy: i32 = (120 << 16) | 0xC000;
        gte.write_ctrl(24, ofx as u32);
        gte.write_ctrl(25, ofy as u32);
        gte.write_ctrl(26, 256);

        // V0 = (-40, -30, 0)   -> z = 256,   fx = 120.25,          fy = 90.75
        // V1 = ( 50, -20, 44)  -> z = 300,   fx = 50*(256/300)+160.25 = 202.91667, fy = -20*(256/300)+120.75 = 103.68333
        // V2 = ( 10,  60, 144) -> z = 400,   fx = 10*(256/400)+160.25 = 166.65,    fy =  60*(256/400)+120.75 = 159.15
        gte.write_data(0, ((-40i16 as u16) as u32) | (((-30i16 as u16) as u32) << 16));
        gte.write_data(1, 0);
        gte.write_data(2, ((50i16 as u16) as u32) | (((-20i16 as u16) as u32) << 16));
        gte.write_data(3, 44);
        gte.write_data(4, ((10i16 as u16) as u32) | (((60i16 as u16) as u32) << 16));
        gte.write_data(5, 144);

        [
            (-40.0 + 160.25, -30.0 + 120.75, 256.0),
            (50.0 * (256.0 / 300.0) + 160.25, -20.0 * (256.0 / 300.0) + 120.75, 300.0),
            (10.0 * (256.0 / 400.0) + 160.25, 60.0 * (256.0 / 400.0) + 120.75, 400.0),
        ]
    }

    #[test]
    fn pgxp_off_allocates_zero_shadow_memory_and_frees_on_disable() {
        let mut pgxp = PgxpState::off();
        assert!(!pgxp.is_allocated());
        assert_eq!(pgxp.allocated_bytes(), 0);

        // Enable Memory mode -> allocates RAM + scratchpad + vertex cache.
        pgxp.set_config(PgxpConfig { mode: PgxpMode::Memory, ..PgxpConfig::default() });
        assert!(pgxp.is_allocated());
        assert!(pgxp.allocated_bytes() > 0);

        // Resize to 8 MiB RAM works cleanly.
        pgxp.set_ram_bytes(8 * 1024 * 1024);
        assert_eq!(pgxp.ram_shadow.len(), MAX_RAM_WORDS);

        // Turn back off -> frees all heap allocations.
        pgxp.set_config(PgxpConfig { mode: PgxpMode::Off, ..PgxpConfig::default() });
        assert!(!pgxp.is_allocated());
        assert_eq!(pgxp.allocated_bytes(), 0);
    }

    #[test]
    fn pgxp_memory_mode_tracks_rtpt_through_swc2_ram_and_dma2_to_gpu() {
        let mut sys = System::default();
        sys.cpu.cop0.sr |= 1 << 30; // Enable COP2 (CU2)
        sys.cpu.icache.control = 1 << 11; // Enable I-cache

        let recorded = Arc::new(Mutex::new(Vec::new()));
        sys.set_gpu_backend(Some(Box::new(RecordingBackend {
            triangles: Arc::clone(&recorded),
            config: RenderConfig::default(),
        })));
        sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            vertex_cache: false, // force direct RAM shadow tracking only!
            ..PgxpConfig::default()
        }))));

        // Set GPU drawing offset (+10, +20) to verify PGXP applies draw_offset too.
        sys.bus.gpu.write_gp0(0xE300_0000);
        sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        sys.bus.gpu.write_gp0(0xE500_0000 | (20 << 11) | 10);

        let expected = setup_subpixel_gte(&mut sys.bus.gte);

        // Program at 0x8001_0000 builds a linked-list GP0 flat-triangle packet at 0x8002_0000:
        //   [0x20000] = 0x04FF_FFFF (4 words, end of OT)
        //   [0x20004] = 0x2000_00FF (GP0 flat shaded triangle, red)
        //   [0x20008] = SXY0 (via SWC2 $12)
        //   [0x2000C] = SXY1 (via SWC2 $13)
        //   [0x20010] = SXY2 (via SWC2 $14)
        // Then triggers DMA2 linked-list transfer to GP0!
        let prog = [
            insn_rtpt(),
            insn_lui(4, 0x8002),      // $a0 = 0x8002_0000 (packet base)
            insn_lui(8, 0x04FF),      // $t0 = 0x04FF_0000
            insn_ori(8, 8, 0xFFFF),   // $t0 = 0x04FF_FFFF (4 words + end marker)
            insn_sw(8, 4, 0),         // [pkt+0] = header
            insn_lui(9, 0x2000),      // $t1 = 0x2000_0000
            insn_ori(9, 9, 0x00FF),   // $t1 = 0x2000_00FF (GP0 flat triangle)
            insn_sw(9, 4, 4),         // [pkt+4] = cmd
            insn_swc2(12, 4, 8),      // [pkt+8]  = SXY0
            insn_swc2(13, 4, 12),     // [pkt+12] = SXY1
            insn_swc2(14, 4, 16),     // [pkt+16] = SXY2
            insn_lui(10, 0x1F80),     // $t2 = 0x1F80_0000 (I/O base)
            insn_lui(11, 0x0000),     // DPCR = enable DMA2 (bit 11 = 0x0800)
            insn_ori(11, 11, 0x0800), //
            insn_sw(11, 10, 0x10F0),  // DPCR
            insn_lui(12, 0x0002),     // D2_MADR = 0x0002_0000
            insn_sw(12, 10, 0x10A0),  //
            insn_sw(0, 10, 0x10A4),   // D2_BCR = 0
            insn_lui(13, 0x0100),     // D2_CHCR = 0x0100_0401 (linked-list start)
            insn_ori(13, 13, 0x0401), //
            insn_sw(13, 10, 0x10A8),  // trigger DMA2!
            insn_beq_self(),          // halt
            0,                        // nop
        ];
        write_code(&mut sys, 0x8001_0000, &prog);
        sys.cpu.set_pc(0x8001_0000);
        sys.run_cycles(200);

        let tris = recorded.lock().unwrap();
        assert_eq!(tris.len(), 1, "expected 1 triangle dispatched via DMA2");
        let pgxp_verts = tris[0].0.expect("expected valid PGXP vertices on triangle");
        for (i, &(ex, ey, ez)) in expected.iter().enumerate() {
            assert!(pgxp_verts[i].valid);
            assert!(
                (pgxp_verts[i].x - (ex + 10.0)).abs() < 1e-3,
                "v{i}.x mismatch: got {}, expected {}",
                pgxp_verts[i].x,
                ex + 10.0
            );
            assert!(
                (pgxp_verts[i].y - (ey + 20.0)).abs() < 1e-3,
                "v{i}.y mismatch: got {}, expected {}",
                pgxp_verts[i].y,
                ey + 20.0
            );
            assert!(
                (pgxp_verts[i].z - ez).abs() < 1e-3,
                "v{i}.z mismatch: got {}, expected {ez}",
                pgxp_verts[i].z
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    #[test]
    fn pgxp_memory_mode_works_with_r3000_jit() {
        let mut sys = System::default();
        sys.cpu.cop0.sr |= 1 << 30;
        sys.cpu.icache.control = 1 << 11;

        let recorded = Arc::new(Mutex::new(Vec::new()));
        sys.set_gpu_backend(Some(Box::new(RecordingBackend {
            triangles: Arc::clone(&recorded),
            config: RenderConfig::default(),
        })));
        let jit = ps1_r3000_jit::R3000Jit::new().expect("allocate JIT");
        sys.set_cpu_runner(Some(Box::new(jit)));
        sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            vertex_cache: false,
            ..PgxpConfig::default()
        }))));

        sys.bus.gpu.write_gp0(0xE300_0000);
        sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        sys.bus.gpu.write_gp0(0xE500_0000);
        let expected = setup_subpixel_gte(&mut sys.bus.gte);

        let prog = [
            insn_rtpt(),
            insn_lui(4, 0x8002),
            insn_lui(8, 0x04FF),
            insn_ori(8, 8, 0xFFFF),
            insn_sw(8, 4, 0),
            insn_lui(9, 0x2000),
            insn_ori(9, 9, 0x00FF),
            insn_sw(9, 4, 4),
            insn_swc2(12, 4, 8),
            insn_swc2(13, 4, 12),
            insn_swc2(14, 4, 16),
            insn_lui(10, 0x1F80),
            insn_ori(11, 0, 0x0800),
            insn_sw(11, 10, 0x10F0),
            insn_lui(12, 0x0002),
            insn_sw(12, 10, 0x10A0),
            insn_sw(0, 10, 0x10A4),
            insn_lui(13, 0x0100),
            insn_ori(13, 13, 0x0401),
            insn_sw(13, 10, 0x10A8),
            insn_beq_self(),
            0,
        ];
        write_code(&mut sys, 0x8001_0000, &prog);
        sys.cpu.set_pc(0x8001_0000);
        sys.run_cycles(200);

        let tris = recorded.lock().unwrap();
        assert_eq!(tris.len(), 1);
        let pgxp_verts = tris[0].0.expect("JIT + PGXP Memory must deliver float vertices");
        for (i, &(ex, ey, ez)) in expected.iter().enumerate() {
            assert!((pgxp_verts[i].x - ex).abs() < 1e-3);
            assert!((pgxp_verts[i].y - ey).abs() < 1e-3);
            assert!((pgxp_verts[i].z - ez).abs() < 1e-3);
        }
    }

    #[test]
    fn pgxp_stale_ram_overwrite_invalidates_shadow_and_falls_back_to_integer() {
        let mut sys = System::default();
        sys.cpu.cop0.sr |= 1 << 30;
        sys.cpu.icache.control = 1 << 11;

        let recorded = Arc::new(Mutex::new(Vec::new()));
        sys.set_gpu_backend(Some(Box::new(RecordingBackend {
            triangles: Arc::clone(&recorded),
            config: RenderConfig::default(),
        })));
        sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            vertex_cache: false,
            ..PgxpConfig::default()
        }))));

        sys.bus.gpu.write_gp0(0xE300_0000);
        sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        sys.bus.gpu.write_gp0(0xE500_0000);
        let _ = setup_subpixel_gte(&mut sys.bus.gte);

        // Store SXY0..2 via SWC2, then overwrite vertex 1 with a 2D CPU SW before DMA2!
        let prog = [
            insn_rtpt(),
            insn_lui(4, 0x8002),
            insn_lui(8, 0x04FF),
            insn_ori(8, 8, 0xFFFF),
            insn_sw(8, 4, 0),
            insn_lui(9, 0x2000),
            insn_ori(9, 9, 0x00FF),
            insn_sw(9, 4, 4),
            insn_swc2(12, 4, 8),
            insn_swc2(13, 4, 12),
            insn_swc2(14, 4, 16),
            // Overwrite [pkt+12] with unrelated 2D coordinate (x=50, y=60) via CPU SW!
            insn_lui(14, 60),
            insn_ori(14, 14, 50),
            insn_sw(14, 4, 12),
            // Trigger DMA2.
            insn_lui(10, 0x1F80),
            insn_ori(11, 0, 0x0800),
            insn_sw(11, 10, 0x10F0),
            insn_lui(12, 0x0002),
            insn_sw(12, 10, 0x10A0),
            insn_sw(0, 10, 0x10A4),
            insn_lui(13, 0x0100),
            insn_ori(13, 13, 0x0401),
            insn_sw(13, 10, 0x10A8),
            insn_beq_self(),
            0,
        ];
        write_code(&mut sys, 0x8001_0000, &prog);
        sys.cpu.set_pc(0x8001_0000);
        sys.run_cycles(200);

        let tris = recorded.lock().unwrap();
        assert_eq!(tris.len(), 1);
        let verts = tris[0].0.expect(
            "untouched PGXP vertices must stay attached while invalidated vertex falls back",
        );
        assert!(verts[0].valid, "untouched vertex 0 must retain valid PGXP");
        assert!(!verts[1].valid, "overwritten RAM vertex must invalidate its PGXP shadow entry");
        assert!(verts[2].valid, "untouched vertex 2 must retain valid PGXP");
        assert_eq!(tris[0].1[1], (50, 60));
    }

    #[test]
    fn pgxp_nclip_culling_correction_preserves_subpixel_winding_sign() {
        let mut gte = Gte::new();
        // Set up three vertices whose integer screen coordinates are collinear (NCLIP == 0),
        // while their true sub-pixel float coordinates have positive area:
        //   v0 = (100.1, 100.1), v1 = (100.9, 100.1), v2 = (100.1, 100.9)
        //   Integer SXY for all 3 = (100, 100) -> integer NCLIP = 0!
        //   Float area = (100.1 - 100.9)*(100.1 - 100.9)? Let's use:
        //   NCLIP = x0*(y1 - y2) + x1*(y2 - y0) + x2*(y0 - y1)
        //   With v0=(100.1, 100.1), v1=(100.9, 100.1), v2=(100.1, 100.9):
        //   NCLIP = 100.1*(100.1-100.9) + 100.9*(100.9-100.1) + 100.1*(100.1-100.1)
        //         = (100.9 - 100.1) * (100.9 - 100.1) = +0.64 > 0!
        gte.write_ctrl(0, 0x0000_1000);
        gte.write_ctrl(2, 0x0000_1000);
        gte.write_ctrl(4, 0x0000_1000);
        gte.write_ctrl(7, 256); // TRZ = 256
        gte.write_ctrl(26, 256); // H = 256
        gte.write_ctrl(24, (100 << 16) | 0x1999); // OFX = 100.1
        gte.write_ctrl(25, (100 << 16) | 0x1999); // OFY = 100.1

        // Use TRZ = 2560, H = 256 -> scale = 0.1!
        // V0 = (0, 0, 0) -> (100.1, 100.1)
        // V1 = (8, 0, 0) -> (100.9, 100.1)
        // V2 = (0, 8, 0) -> (100.1, 100.9)
        gte.write_ctrl(7, 2560);
        gte.write_data(0, 0);
        gte.write_data(1, 0);
        gte.write_data(2, 8);
        gte.write_data(3, 0);
        gte.write_data(4, 8 << 16);
        gte.write_data(5, 0);

        let mut pgxp_no_cull = PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            culling_correction: false,
            ..PgxpConfig::default()
        });
        let mut gte_a = gte.clone();
        gte_a.execute_with_hook(0x4A28_0030, &mut pgxp_no_cull); // RTPT
        gte_a.execute_with_hook(0x4A00_0006, &mut pgxp_no_cull); // NCLIP
        assert_eq!(gte_a.read_data(24) as i32, 0, "integer NCLIP collapses subpixel triangle to 0");

        let mut pgxp_cull = PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            culling_correction: true,
            ..PgxpConfig::default()
        });
        let mut gte_b = gte;
        gte_b.execute_with_hook(0x4A28_0030, &mut pgxp_cull); // RTPT
        gte_b.execute_with_hook(0x4A00_0006, &mut pgxp_cull); // NCLIP
        assert!(
            (gte_b.read_data(24) as i32) > 0,
            "PGXP culling correction must preserve positive winding sign, got {}",
            gte_b.read_data(24) as i32
        );
    }

    #[test]
    fn pgxp_memory_cpu_mode_tracks_mfc2_moves_scratchpad_lw_sw_and_load_delay() {
        let mut sys = System::default();
        sys.cpu.cop0.sr |= 1 << 30;
        sys.cpu.icache.control = 1 << 11;

        let recorded = Arc::new(Mutex::new(Vec::new()));
        sys.set_gpu_backend(Some(Box::new(RecordingBackend {
            triangles: Arc::clone(&recorded),
            config: RenderConfig::default(),
        })));
        sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
            mode: PgxpMode::MemoryCpu,
            vertex_cache: false, // force pure CPU GPR + memory tracking!
            ..PgxpConfig::default()
        }))));

        sys.bus.gpu.write_gp0(0xE300_0000);
        sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        sys.bus.gpu.write_gp0(0xE500_0000);
        let expected = setup_subpixel_gte(&mut sys.bus.gte);

        // Program exercises:
        // - RTPT -> MFC2 ($t0, $t1, $t2)
        // - Load delay check: reading $t0 immediately after MFC2 into $t7 sees old $t0 (invalid)
        // - ADDU move ($s0 = $t0 + $0)
        // - OR move ($s1 = $t1 | $0) -> Scratchpad SW -> Scratchpad LW -> NOP -> RAM SW
        // - ADDIU 0 move ($s2 = $t2 + 0)
        // - DMA2 linked list -> GPU
        let prog = [
            insn_rtpt(),
            insn_lui(4, 0x8002),   // $a0 = 0x8002_0000 (RAM packet)
            insn_lui(5, 0x1F80),   // $a1 = 0x1F80_0000 (Scratchpad + I/O base)
            insn_mfc2(8, 12),      // $t0 <- SXY0 (load delay)
            insn_addu(15, 8, 0),   // $t7 <- OLD $t0 (load delay slot: commits $t0 after reading)
            insn_mfc2(9, 13),      // $t1 <- SXY1 (load delay)
            insn_mfc2(10, 14),     // $t2 <- SXY2 (commits $t1, starts $t2 load delay)
            insn_addu(16, 8, 0),   // $s0 <- $t0 via ADDU (commits $t2!)
            insn_or(17, 9, 0),     // $s1 <- $t1 via OR
            insn_addiu(18, 10, 0), // $s2 <- $t2 via ADDIU 0
            // Bounce $s1 through Scratchpad via SW + LW!
            insn_sw(17, 5, 0x0010), // scratchpad[0x10] = $s1
            insn_lw(19, 5, 0x0010), // $s3 <- scratchpad[0x10] (load delay)
            0,                      // nop (commits $s3)
            // Build DMA2 linked-list packet at 0x8002_0000
            insn_lui(20, 0x04FF),
            insn_ori(20, 20, 0xFFFF),
            insn_sw(20, 4, 0),
            insn_lui(21, 0x2000),
            insn_ori(21, 21, 0x00FF),
            insn_sw(21, 4, 4),
            insn_sw(16, 4, 8),  // [pkt+8]  = $s0 (SXY0)
            insn_sw(19, 4, 12), // [pkt+12] = $s3 (SXY1 via scratchpad)
            insn_sw(18, 4, 16), // [pkt+16] = $s2 (SXY2)
            // Trigger DMA2
            insn_ori(22, 0, 0x0800),
            insn_sw(22, 5, 0x10F0), // DPCR
            insn_lui(23, 0x0002),
            insn_sw(23, 5, 0x10A0), // D2_MADR
            insn_sw(0, 5, 0x10A4),  // D2_BCR
            insn_lui(24, 0x0100),
            insn_ori(24, 24, 0x0401),
            insn_sw(24, 5, 0x10A8), // D2_CHCR
            insn_beq_self(),
            0,
        ];
        write_code(&mut sys, 0x8001_0000, &prog);
        sys.cpu.set_pc(0x8001_0000);
        sys.run_cycles(250);

        let tris = recorded.lock().unwrap();
        assert_eq!(tris.len(), 1);
        let pgxp_verts = tris[0]
            .0
            .expect("MemoryCpu mode must track MFC2 -> ADDU/OR/ADDIU -> Scratchpad LW/SW -> DMA2");
        for (i, &(ex, ey, ez)) in expected.iter().enumerate() {
            assert!((pgxp_verts[i].x - ex).abs() < 1e-3, "v{i}.x mismatch");
            assert!((pgxp_verts[i].y - ey).abs() < 1e-3, "v{i}.y mismatch");
            assert!((pgxp_verts[i].z - ez).abs() < 1e-3, "v{i}.z mismatch");
        }
    }

    #[test]
    fn pgxp_vertex_cache_fallback_and_preserve_projection_work() {
        let mut pgxp = PgxpState::new(PgxpConfig {
            mode: PgxpMode::Memory,
            vertex_cache: true,
            preserve_projection: true,
            ..PgxpConfig::default()
        });

        // Push a vertex that exceeded integer clamp (+1023) so FLAG.14 is set.
        let clamped_raw = pack_sxy_pair([1023, 50]);
        pgxp.on_rtps_vertex(GtePreciseVertex {
            x: 1150.75,
            y: 50.25,
            z: 128.0,
            raw_sxy: clamped_raw,
            raw_sz: 128,
            gte_flag: 1 << 14,
        });

        // Direct lookup via vertex cache (even though RAM shadow was never written via SWC2).
        let cached = pgxp
            .lookup_dma_vertex(0x0004_0000, clamped_raw)
            .expect("vertex cache must resolve matching packed XY");
        assert!((cached.x - 1150.75).abs() < 1e-3, "preserve_projection keeps unclamped X");
        assert!((cached.y - 50.25).abs() < 1e-3);
        assert!((cached.z - 128.0).abs() < 1e-3);

        // End of frame clears vertex cache so stale entries do not leak into next frame.
        pgxp.on_frame_end();
        assert!(pgxp.lookup_dma_vertex(0x0004_0000, clamped_raw).is_none());

        // With preserve_projection = false, X clamps to 1023.0.
        pgxp.set_config(PgxpConfig {
            mode: PgxpMode::Memory,
            vertex_cache: true,
            preserve_projection: false,
            ..PgxpConfig::default()
        });
        pgxp.on_rtps_vertex(GtePreciseVertex {
            x: 1150.75,
            y: 50.25,
            z: 128.0,
            raw_sxy: clamped_raw,
            raw_sz: 128,
            gte_flag: 1 << 14,
        });
        let clamped = pgxp.lookup_vertex_cache(clamped_raw).expect("cached");
        assert_eq!(clamped.x, 1023.0);
        assert!((clamped.y - 50.25).abs() < 1e-3);
    }

    #[test]
    fn pgxp_rejects_non_positive_z_and_out_of_tolerance_entries() {
        let bad_z = PgxpValue {
            x: 100.25,
            y: 50.5,
            z: 0.0,
            flags: PGXP_FLAG_VALID_XY,
            raw_xy: pack_sxy_pair([100, 50]),
        };
        assert!(bad_z.validate(pack_sxy_pair([100, 50]), 2.0).is_none());

        let drifted = PgxpValue {
            x: 110.0,
            y: 50.0,
            z: 64.0,
            flags: PGXP_FLAG_VALID_ALL,
            raw_xy: pack_sxy_pair([100, 50]),
        };
        assert!(drifted.validate(pack_sxy_pair([100, 50]), 2.0).is_none());
    }

    #[test]
    fn pgxp_memory_cpu_mode_tracks_sll_flag_packing_and_sra_unpacking() {
        const fn insn_sll(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6)
        }
        const fn insn_sra(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6) | 0x03
        }
        const fn insn_and(rd: u32, rs: u32, rt: u32) -> u32 {
            (rs << 21) | (rt << 16) | (rd << 11) | 0x24
        }

        let mut sys = System::default();
        sys.cpu.cop0.sr |= 1 << 30;
        sys.cpu.icache.control = 1 << 11;

        let recorded = Arc::new(Mutex::new(Vec::new()));
        sys.set_gpu_backend(Some(Box::new(RecordingBackend {
            triangles: Arc::clone(&recorded),
            config: RenderConfig::default(),
        })));
        sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
            mode: PgxpMode::MemoryCpu,
            vertex_cache: false,
            ..PgxpConfig::default()
        }))));

        sys.bus.gpu.write_gp0(0xE300_0000);
        sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        sys.bus.gpu.write_gp0(0xE500_0000);
        let expected = setup_subpixel_gte(&mut sys.bus.gte);

        // Exercises SLL 5 -> low-bit flag packing (ADDIU / ORI) -> SW -> LW -> SRA 5 -> DMA2,
        // plus verifying that AND across two distinct packed vertices or carrying past bit 4
        // invalidates cleanly.
        let prog = [
            insn_rtpt(),
            insn_lui(4, 0x8002), // $a0 = 0x8002_0000 (DMA packet + vertex buffer)
            insn_lui(5, 0x1F80), // $a1 = 0x1F80_0000 (I/O)
            insn_mfc2(8, 12),    // $t0 <- SXY0
            insn_mfc2(9, 13),    // $t1 <- SXY1
            insn_mfc2(10, 14),   // $t2 <- SXY2
            0,                   // nop (commit $t2)
            // Shift left by 5 and pack frustum-clipping flag bits into bits 0..4.
            insn_sll(11, 8, 5),       // $t3 = SXY0 << 5
            insn_addiu(11, 11, 1),    // bit 0 flag
            insn_addiu(11, 11, 4),    // bit 2 flag (total flags = 5 < 32)
            insn_sll(12, 9, 5),       // $t4 = SXY1 << 5
            insn_ori(12, 12, 0x13),   // low 5-bit flags
            insn_sll(13, 10, 5),      // $t5 = SXY2 << 5
            insn_addiu(13, 13, 0x0F), // low 4-bit flags
            // Store packed words to RAM and reload them.
            insn_sw(11, 4, 0x0100),
            insn_sw(12, 4, 0x0104),
            insn_sw(13, 4, 0x0108),
            insn_lw(16, 4, 0x0100), // $s0
            insn_lw(17, 4, 0x0104), // $s1
            insn_lw(18, 4, 0x0108), // $s2
            0,                      // nop (commit $s2)
            // Combine two distinct packed vertices with AND (clip test) -> must invalidate $s4.
            insn_and(20, 16, 17),
            // Carry past bit 4 into coordinate bits -> must invalidate $s5.
            insn_addiu(21, 16, 32),
            // Unpack with SRA 5 back to exact SXY0..SXY2.
            insn_sra(16, 16, 5),
            insn_sra(17, 17, 5),
            insn_sra(18, 18, 5),
            insn_sra(20, 20, 5),
            insn_sra(21, 21, 5),
            // Build DMA2 linked-list packet #1 (valid unpacked vertices) -> packet #2 (corrupted).
            insn_lui(22, 0x0402),
            insn_ori(22, 22, 0x0040), // next = 0x0002_0040, len = 4
            insn_sw(22, 4, 0),
            insn_lui(23, 0x2000),
            insn_ori(23, 23, 0x00FF),
            insn_sw(23, 4, 4),
            insn_sw(16, 4, 8),
            insn_sw(17, 4, 12),
            insn_sw(18, 4, 16),
            // Packet #2 at 0x8002_0040 uses $s4 (AND of two vertices) and $s5 (carry-corrupted).
            insn_lui(22, 0x04FF),
            insn_ori(22, 22, 0xFFFF),
            insn_sw(22, 4, 0x40),
            insn_sw(23, 4, 0x44),
            insn_sw(20, 4, 0x48),
            insn_sw(21, 4, 0x4C),
            insn_sw(20, 4, 0x50),
            // Trigger DMA2
            insn_ori(24, 0, 0x0800),
            insn_sw(24, 5, 0x10F0),
            insn_lui(25, 0x0002),
            insn_sw(25, 5, 0x10A0),
            insn_sw(0, 5, 0x10A4),
            insn_lui(26, 0x0100),
            insn_ori(26, 26, 0x0401),
            insn_sw(26, 5, 0x10A8),
            insn_beq_self(),
            0,
        ];
        write_code(&mut sys, 0x8001_0000, &prog);
        sys.cpu.set_pc(0x8001_0000);
        sys.run_cycles(300);

        let tris = recorded.lock().unwrap();
        assert_eq!(tris.len(), 2);
        let pgxp_verts = tris[0]
            .0
            .expect("SLL 5 + low-bit flag packing + RAM + SRA 5 must preserve PGXP coordinates");
        for (i, &(ex, ey, ez)) in expected.iter().enumerate() {
            assert!(pgxp_verts[i].valid, "v{i} must be valid");
            assert!((pgxp_verts[i].x - ex).abs() < 1e-3, "v{i}.x mismatch");
            assert!((pgxp_verts[i].y - ey).abs() < 1e-3, "v{i}.y mismatch");
            assert!((pgxp_verts[i].z - ez).abs() < 1e-3, "v{i}.z mismatch");
        }
        assert!(
            tris[1].0.is_none(),
            "AND of distinct shifted vertices and carry past shift bits must invalidate PGXP"
        );

        // Shifted shadow entry must never validate directly against a raw GP0 word.
        let shifted = PgxpValue {
            x: 100.25,
            y: 50.5,
            z: 64.0,
            flags: PGXP_FLAG_VALID_ALL,
            raw_xy: pack_sxy_pair([100, 50]),
        }
        .with_shift(5, pack_sxy_pair([100, 50]) << 5);
        assert!(shifted.validate(pack_sxy_pair([100, 50]) << 5, 2.0).is_none());
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    #[test]
    fn pgxp_memory_cpu_mode_works_with_r3000_jit_and_matches_interpreter() {
        const fn insn_sll(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6)
        }
        const fn insn_sra(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6) | 0x03
        }
        const fn insn_and(rd: u32, rs: u32, rt: u32) -> u32 {
            (rs << 21) | (rt << 16) | (rd << 11) | 0x24
        }
        const fn insn_lb(rt: u32, rs: u32, off: i16) -> u32 {
            (0x20 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
        }
        const fn insn_mtc2(rt: u32, rd: u32) -> u32 {
            (0x12 << 26) | (0x04 << 21) | (rt << 16) | (rd << 11)
        }

        let run_case = |use_jit: bool| -> Vec<RecordedTriangle> {
            let mut sys = System::default();
            sys.cpu.cop0.sr |= 1 << 30;
            sys.cpu.icache.control = 1 << 11;

            let recorded = Arc::new(Mutex::new(Vec::new()));
            sys.set_gpu_backend(Some(Box::new(RecordingBackend {
                triangles: Arc::clone(&recorded),
                config: RenderConfig::default(),
            })));
            if use_jit {
                let jit = ps1_r3000_jit::R3000Jit::new().expect("allocate JIT");
                sys.set_cpu_runner(Some(Box::new(jit)));
            }
            sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
                mode: PgxpMode::MemoryCpu,
                vertex_cache: false,
                ..PgxpConfig::default()
            }))));

            sys.bus.gpu.write_gp0(0xE300_0000);
            sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
            sys.bus.gpu.write_gp0(0xE500_0000);
            let _ = setup_subpixel_gte(&mut sys.bus.gte);

            let prog = [
                insn_rtpt(),
                insn_lui(4, 0x8002), // $a0 = 0x8002_0000
                insn_lui(5, 0x1F80), // $a1 = 0x1F80_0000 (Scratchpad + I/O)
                // MFC2 + load delay slot read of stale $t0
                insn_mfc2(8, 12),
                insn_addu(15, 8, 0), // reads OLD $t0 (invalid), commits $t0
                insn_mfc2(9, 13),
                insn_mfc2(10, 14),
                // Move $t0 via ADDU, $t1 via OR, $t2 via ADDIU 0 (commits $t2)
                insn_addu(16, 8, 0),
                insn_or(17, 9, 0),
                insn_addiu(18, 10, 0),
                // Bounce $s0 through SLL 5 -> ADDIU flag -> Scratchpad SW/LW -> SRA 5
                insn_sll(11, 16, 5),
                insn_addiu(11, 11, 5),
                insn_sw(11, 5, 0x0010),
                insn_lw(16, 5, 0x0010),
                0,
                insn_sra(16, 16, 5),
                // Bounce $s1 through MTC2 -> SWC2 -> LW
                insn_mtc2(17, 12),
                insn_swc2(12, 4, 0x0100),
                insn_lw(17, 4, 0x0100),
                0,
                // Bounce $s2 through SLL 5 -> ORI flag -> RAM SW/LW -> SRA 5
                insn_sll(12, 18, 5),
                insn_ori(12, 12, 0x13),
                insn_sw(12, 4, 0x0104),
                insn_lw(18, 4, 0x0104),
                0,
                insn_sra(18, 18, 5),
                // Corrupt $t6 via LB (must invalidate previously valid shadow) and $t7 via AND
                insn_or(14, 16, 0),
                insn_lb(14, 4, 0x0104),
                0,
                insn_and(20, 11, 12),
                insn_sra(20, 20, 5),
                // Packet #1 (all 3 valid) -> Packet #2 ($t6 LB-invalidated, $t7 AND-invalidated)
                insn_lui(22, 0x0402),
                insn_ori(22, 22, 0x0040),
                insn_sw(22, 4, 0),
                insn_lui(23, 0x2000),
                insn_ori(23, 23, 0x00FF),
                insn_sw(23, 4, 4),
                insn_sw(16, 4, 8),
                insn_sw(17, 4, 12),
                insn_sw(18, 4, 16),
                insn_lui(22, 0x04FF),
                insn_ori(22, 22, 0xFFFF),
                insn_sw(22, 4, 0x40),
                insn_sw(23, 4, 0x44),
                insn_sw(14, 4, 0x48),
                insn_sw(20, 4, 0x4C),
                insn_sw(15, 4, 0x50),
                // Trigger DMA2
                insn_ori(24, 0, 0x0800),
                insn_sw(24, 5, 0x10F0),
                insn_lui(25, 0x0002),
                insn_sw(25, 5, 0x10A0),
                insn_sw(0, 5, 0x10A4),
                insn_lui(26, 0x0100),
                insn_ori(26, 26, 0x0401),
                insn_sw(26, 5, 0x10A8),
                insn_beq_self(),
                0,
            ];
            write_code(&mut sys, 0x8001_0000, &prog);
            sys.cpu.set_pc(0x8001_0000);
            sys.run_cycles(400);

            if use_jit {
                let summary = sys.cpu_runner_summary().expect("JIT summary");
                assert!(
                    !summary.contains("blocks=0 "),
                    "PGXP Memory + CPU must compile and execute JIT blocks, got: {summary}"
                );
            }
            recorded.lock().unwrap().clone()
        };

        let interp_tris = run_case(false);
        let jit_tris = run_case(true);
        assert_eq!(interp_tris.len(), 2);
        assert_eq!(jit_tris, interp_tris, "JIT PGXP Memory + CPU must match interpreter exactly");
        assert!(jit_tris[0].0.is_some(), "triangle 0 must carry valid PGXP vertices");
        assert!(jit_tris[1].0.is_none(), "triangle 1 invalidated vertices must drop PGXP");
    }

    #[test]
    fn pgxp_memory_cpu_tracks_halfword_split_repack_and_screen_offsets() {
        const fn insn_andi(rt: u32, rs: u32, imm: u16) -> u32 {
            (0x0C << 26) | (rs << 21) | (rt << 16) | (imm as u32)
        }
        const fn insn_sll(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6)
        }
        const fn insn_srl(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6) | 0x02
        }
        const fn insn_sra(rd: u32, rt: u32, sh: u32) -> u32 {
            (rt << 16) | (rd << 11) | (sh << 6) | 0x03
        }
        const fn insn_lh(rt: u32, rs: u32, off: i16) -> u32 {
            (0x21 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
        }
        const fn insn_lhu(rt: u32, rs: u32, off: i16) -> u32 {
            (0x25 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
        }
        const fn insn_sh(rt: u32, rs: u32, off: i16) -> u32 {
            (0x29 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
        }

        let run_case = |use_jit: bool| -> (Vec<RecordedTriangle>, [(f32, f32, f32); 3]) {
            let mut sys = System::default();
            sys.cpu.cop0.sr |= 1 << 30;
            sys.cpu.icache.control = 1 << 11;

            let recorded = Arc::new(Mutex::new(Vec::new()));
            sys.set_gpu_backend(Some(Box::new(RecordingBackend {
                triangles: Arc::clone(&recorded),
                config: RenderConfig::default(),
            })));
            #[cfg(all(target_arch = "x86_64", unix))]
            if use_jit {
                let jit = ps1_r3000_jit::R3000Jit::new().expect("allocate JIT");
                sys.set_cpu_runner(Some(Box::new(jit)));
            }
            let _ = use_jit;
            sys.set_pgxp(Some(Box::new(PgxpState::new(PgxpConfig {
                mode: PgxpMode::MemoryCpu,
                vertex_cache: false,
                ..PgxpConfig::default()
            }))));

            sys.bus.gpu.write_gp0(0xE300_0000);
            sys.bus.gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
            sys.bus.gpu.write_gp0(0xE500_0000);
            let expected = setup_subpixel_gte(&mut sys.bus.gte);

            // Transform 3 vertices with RTPT, then exercise all 3 advanced CPU vertex pipelines:
            // - V0: SWC2 to RAM -> LH (+0) & LHU (+2) -> ADDIU (+8, -4) -> SH (+0) & SH (+2) into GP0 pkt!
            // - V1: MFC2 -> ANDI 0xFFFF (X) & SRA 16 (Y) -> ADDIU (+6, +5) -> ANDI 0xFFFF & SLL 16 -> OR -> SW!
            // - V2: MFC2 -> packed 32-bit ADDU (+10, -2) -> SLL 16; SRA 16 (X) & SRL 16 (Y) -> SLL 16 -> OR -> SW!
            let prog = [
                insn_rtpt(),
                insn_lui(4, 0x8002), // $a0 = packet base 0x8002_0000
                insn_lui(5, 0x1F80), // $a1 = I/O base
                // V0 via SWC2 -> LH/LHU -> ADDIU -> SH/SH
                insn_swc2(12, 4, 0x0100),
                insn_lh(8, 4, 0x0100),
                insn_lhu(9, 4, 0x0102),
                0,
                insn_addiu(8, 8, 8),  // x0 + 8
                insn_addiu(9, 9, -4), // y0 - 4
                insn_sh(8, 4, 8),
                insn_sh(9, 4, 10),
                // V1 via MFC2 -> ANDI 0xFFFF / SRA 16 -> ADDIU -> SLL 16 -> OR -> SW
                insn_mfc2(10, 13),
                0,
                insn_andi(11, 10, 0xFFFF),
                insn_sra(12, 10, 16),
                insn_addiu(11, 11, 6), // x1 + 6
                insn_addiu(12, 12, 5), // y1 + 5
                insn_andi(11, 11, 0xFFFF),
                insn_sll(12, 12, 16),
                insn_or(13, 11, 12),
                insn_sw(13, 4, 12),
                // V2 via MFC2 -> packed ADDU (+10, -2) -> SLL 16/SRA 16 (X) & SRL 16 (Y) -> SLL 16 -> OR -> SW
                insn_mfc2(14, 14),
                insn_lui(15, 0xFFFE), // -2 in high 16
                insn_ori(15, 15, 10), // +10 in low 16
                insn_addu(14, 14, 15),
                insn_sll(16, 14, 16),
                insn_sra(16, 16, 16),
                insn_andi(16, 16, 0xFFFF),
                insn_srl(17, 14, 16),
                insn_sll(17, 17, 16),
                insn_or(18, 16, 17),
                insn_sw(18, 4, 16),
                // Write header & flat triangle command
                insn_lui(22, 0x04FF),
                insn_ori(22, 22, 0xFFFF),
                insn_sw(22, 4, 0),
                insn_lui(23, 0x2000),
                insn_ori(23, 23, 0x00FF),
                insn_sw(23, 4, 4),
                // Trigger DMA2
                insn_ori(24, 0, 0x0800),
                insn_sw(24, 5, 0x10F0),
                insn_lui(25, 0x0002),
                insn_sw(25, 5, 0x10A0),
                insn_sw(0, 5, 0x10A4),
                insn_lui(26, 0x0100),
                insn_ori(26, 26, 0x0401),
                insn_sw(26, 5, 0x10A8),
                insn_beq_self(),
                0,
            ];
            write_code(&mut sys, 0x8001_0000, &prog);
            sys.cpu.set_pc(0x8001_0000);
            sys.run_cycles(400);

            (recorded.lock().unwrap().clone(), expected)
        };

        let (interp_tris, expected) = run_case(false);
        assert_eq!(interp_tris.len(), 1);
        let pv = interp_tris[0]
            .0
            .expect("expected full PGXP vertices across halfword/repack/offset ops");
        let offsets = [(8.0f32, -4.0f32), (6.0, 5.0), (10.0, -2.0)];
        for (i, (&(ex, ey, ez), &(dx, dy))) in expected.iter().zip(offsets.iter()).enumerate() {
            assert!(pv[i].valid, "v{i} invalid: pv={pv:?}");
            assert!(
                (pv[i].x - (ex + dx)).abs() < 1e-3,
                "v{i}.x mismatch: got {}, expected {}",
                pv[i].x,
                ex + dx
            );
            assert!(
                (pv[i].y - (ey + dy)).abs() < 1e-3,
                "v{i}.y mismatch: got {}, expected {}",
                pv[i].y,
                ey + dy
            );
            assert!((pv[i].z - ez).abs() < 1e-3, "v{i}.z mismatch: got {}, expected {ez}", pv[i].z);
        }

        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let (jit_tris, _) = run_case(true);
            assert_eq!(
                jit_tris, interp_tris,
                "JIT must match interpreter bit-for-bit on halfword/repack/offset PGXP ops"
            );
        }
    }

    #[test]
    fn clear_gpr_shadows_clears_gprs_while_preserving_ram_and_gte_shadows() {
        let mut pgxp = PgxpState::new(PgxpConfig {
            mode: PgxpMode::MemoryCpu,
            perspective_correct: true,
            culling_correction: false,
            depth_buffer: false,
            preserve_projection: false,
            vertex_cache: false,
        });
        let raw_xy = pack_sxy_pair([120, 80]);
        pgxp.on_rtps_vertex(GtePreciseVertex {
            x: 120.25,
            y: 80.75,
            z: 64.0,
            raw_sxy: raw_xy,
            raw_sz: 64,
            gte_flag: 0,
        });
        pgxp.on_swc2(14, 0x0001_0000, raw_xy);
        pgxp.on_cpu_mfc2(8, 14, raw_xy, 0);
        pgxp.on_cpu_commit_load_delay(8);
        assert_ne!(pgxp.gpr_shadow_mask(), 0);

        pgxp.clear_gpr_shadows();
        assert_eq!(pgxp.gpr_shadow_mask(), 0, "GPR shadow mask must be cleared");
        assert!(!pgxp.gpr_shadow[8].is_valid(), "GPR shadow must be invalidated");
        assert!(pgxp.sxy_shadow[2].is_valid(), "GTE SXY shadow must remain intact across IRQ");
        let dma = pgxp
            .lookup_dma_vertex(0x0001_0000, raw_xy)
            .expect("Main RAM vertex shadow must remain intact across IRQ");
        assert!((dma.x - 120.25).abs() < 1e-4);
        assert!((dma.y - 80.75).abs() < 1e-4);
    }
}
