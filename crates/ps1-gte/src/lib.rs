//! PlayStation Geometry Transformation Engine (COP2).
//!
//! Pure-Rust implementation of the 32 GTE data registers, 32 control registers,
//! and all 23 GTE commands with exact 44-bit MAC saturation, IR/SZ/SXY/Color
//! clamping, FLAG calculation, hardware quirks (`H` sign-extension, `MVMVA`
//! `mx=3`/`cv=2`), and Unsigned Newton-Raphson (`UNR`) division.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Geometry
//! Transformation Engine (GTE).
#![forbid(unsafe_code)]

/// Generate the 257-entry GTE Unsigned Newton-Raphson reciprocal table from the
/// published formula `max(0, (0x40000 / (i + 0x100) + 1) / 2 - 0x101)`.
const fn build_unr_table() -> [u8; 257] {
    let mut table = [0u8; 257];
    let mut i = 0usize;
    while i < 257 {
        let val = (0x40000usize / (i + 0x100)).div_ceil(2).saturating_sub(0x101);
        table[i] = val as u8;
        i += 1;
    }
    table
}

/// Precomputed 257-entry GTE UNR lookup table.
const UNR_TABLE: [u8; 257] = build_unr_table();

/// `FLAG` bit mask that drives bit 31 (bits 30..=23 and 18..=13).
const FLAG_ERROR_MASK: u32 = 0x7F87_E000;

/// High-precision floating-point vertex produced alongside integer GTE `RTPS`/`RTPT` projection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GtePreciseVertex {
    /// Sub-pixel screen-space X coordinate before PlayStation integer truncation/clamping.
    pub x: f32,
    /// Sub-pixel screen-space Y coordinate before PlayStation integer truncation/clamping.
    pub y: f32,
    /// View-space Z depth (`raw_z / 4096.0`, positive in front of the camera).
    pub z: f32,
    /// Packed 32-bit integer `SXY` word (`(sx as u16) | ((sy as u16) << 16)`) pushed to `SXY2`.
    pub raw_sxy: u32,
    /// Clamped 16-bit integer `SZ3` value pushed to the GTE Z FIFO.
    pub raw_sz: u16,
    /// Per-vertex GTE `FLAG` bits (divide overflow bit 17, SXY clamp bits 14/13, etc.).
    pub gte_flag: u32,
}

/// Optional high-precision geometry observer for [`Gte::execute_with_hook`].
///
/// External extras (such as `ps1-pgxp`) implement this trait to capture exact
/// floating-point projection output from `RTPS`/`RTPT` and optionally override
/// `NCLIP` culling signs, while [`Gte::execute`] stays completely untouched.
pub trait GtePrecisionHook {
    /// Called each time `RTPS` or `RTPT` pushes a projected vertex onto `SXY2`/`SZ3`.
    fn on_rtps_vertex(&mut self, vertex: GtePreciseVertex);

    /// Called on `NCLIP` (`0x06`) with the current integer `SXY0..=SXY2` FIFO.
    ///
    /// Returning `Some(mac0)` overrides the integer cross-product written to `MAC0`
    /// (preserving high-precision culling sign on sub-pixel triangles).
    fn on_nclip(&mut self, sxy: [[i16; 2]; 3]) -> Option<i64>;
}

/// PlayStation Geometry Transformation Engine (COP2) state.
#[derive(Clone, Debug)]
pub struct Gte {
    /// Input vectors `V0`, `V1`, `V2` (`[x, y, z]`).
    v: [[i16; 3]; 3],
    /// Primary color/code register `[R, G, B, CODE]`.
    rgbc: [u8; 4],
    /// Average Z value (`OTZ`).
    otz: u16,
    /// Intermediate accumulators `IR0`, `IR1`, `IR2`, `IR3`.
    ir: [i16; 4],
    /// Screen XY FIFO (`SXY0`, `SXY1`, `SXY2`), each `[sx, sy]`.
    sxy: [[i16; 2]; 3],
    /// Screen Z FIFO (`SZ0`, `SZ1`, `SZ2`, `SZ3`).
    sz: [u16; 4],
    /// Color FIFO (`RGB0`, `RGB1`, `RGB2`), each `[R, G, B, CODE]`.
    rgb: [[u8; 4]; 3],
    /// Reserved register `RES1` (`cop2r23`, read/write scratch).
    res1: u32,
    /// 32-bit math accumulators `MAC0`, `MAC1`, `MAC2`, `MAC3`.
    mac: [i32; 4],
    /// Leading zero/one count source (`LZCS`).
    lzcs: u32,
    /// Leading zero/one count result (`LZCR`).
    lzcr: u32,

    /// 3x3 Rotation matrix (`RT`).
    rt: [[i16; 3]; 3],
    /// Translation vector (`TRX`, `TRY`, `TRZ`).
    tr: [i32; 3],
    /// 3x3 Light source matrix (`LLM`).
    llm: [[i16; 3]; 3],
    /// Background color (`RBK`, `GBK`, `BBK`).
    bk: [i32; 3],
    /// 3x3 Light color matrix (`LCM`).
    lcm: [[i16; 3]; 3],
    /// Far color (`RFC`, `GFC`, `BFC`).
    fc: [i32; 3],
    /// Screen offset (`OFX`, `OFY`).
    ofx: i32,
    ofy: i32,
    /// Projection plane distance (`H`, unsigned 16-bit, sign-extended on CPU read).
    h: u16,
    /// Depth cueing coefficient (`DQA`).
    dqa: i16,
    /// Depth cueing offset (`DQB`).
    dqb: i32,
    /// Average Z scale factors (`ZSF3`, `ZSF4`).
    zsf3: i16,
    zsf4: i16,
    /// Calculation error / saturation flags (`FLAG`).
    flag: u32,
}

forge_state::state_struct!(Gte {
    v,
    rgbc,
    otz,
    ir,
    sxy,
    sz,
    rgb,
    res1,
    mac,
    lzcs,
    lzcr,
    rt,
    tr,
    llm,
    bk,
    lcm,
    fc,
    ofx,
    ofy,
    h,
    dqa,
    dqb,
    zsf3,
    zsf4,
    flag,
});

impl Default for Gte {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn pack_i16_pair(lo: i16, hi: i16) -> u32 {
    u32::from(lo as u16) | (u32::from(hi as u16) << 16)
}

#[inline(always)]
fn unpack_i16_pair(val: u32) -> (i16, i16) {
    (val as i16, (val >> 16) as i16)
}

#[inline(always)]
fn count_leading_sign_bits(val: u32) -> u32 {
    let mask = ((val as i32) >> 31) as u32;
    (val ^ mask).leading_zeros()
}

#[inline(always)]
fn check_mac123_flag(flag: &mut u32, idx: usize, val: i64) -> i64 {
    let wrapped = (val << 20) >> 20;
    if wrapped != val {
        *flag |= if val > 0 { 1 << (30 - idx) } else { 1 << (27 - idx) };
    }
    wrapped
}

#[cold]
fn mac_row_checked(idx: usize, base: i64, p0: i64, p1: i64, p2: i64) -> (i64, u32) {
    let mut flag = 0u32;
    let mut acc = check_mac123_flag(&mut flag, idx, base + p0);
    acc = check_mac123_flag(&mut flag, idx, acc + p1);
    let res = check_mac123_flag(&mut flag, idx, acc + p2);
    (res, flag)
}

impl Gte {
    /// Create a freshly reset GTE instance.
    pub fn new() -> Self {
        Self {
            v: [[0; 3]; 3],
            rgbc: [0; 4],
            otz: 0,
            ir: [0; 4],
            sxy: [[0; 2]; 3],
            sz: [0; 4],
            rgb: [[0; 4]; 3],
            res1: 0,
            mac: [0; 4],
            lzcs: 0,
            lzcr: 32,
            rt: [[0; 3]; 3],
            tr: [0; 3],
            llm: [[0; 3]; 3],
            bk: [0; 3],
            lcm: [[0; 3]; 3],
            fc: [0; 3],
            ofx: 0,
            ofy: 0,
            h: 0,
            dqa: 0,
            dqb: 0,
            zsf3: 0,
            zsf4: 0,
            flag: 0,
        }
    }

    /// Reset all GTE registers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Read a GTE data register (`0..=31`).
    #[inline]
    pub fn read_data(&self, reg: u8) -> u32 {
        match reg & 31 {
            0 => pack_i16_pair(self.v[0][0], self.v[0][1]),
            1 => self.v[0][2] as i32 as u32,
            2 => pack_i16_pair(self.v[1][0], self.v[1][1]),
            3 => self.v[1][2] as i32 as u32,
            4 => pack_i16_pair(self.v[2][0], self.v[2][1]),
            5 => self.v[2][2] as i32 as u32,
            6 => u32::from_le_bytes(self.rgbc),
            7 => u32::from(self.otz),
            8 => self.ir[0] as i32 as u32,
            9 => self.ir[1] as i32 as u32,
            10 => self.ir[2] as i32 as u32,
            11 => self.ir[3] as i32 as u32,
            12 => pack_i16_pair(self.sxy[0][0], self.sxy[0][1]),
            13 => pack_i16_pair(self.sxy[1][0], self.sxy[1][1]),
            14 | 15 => pack_i16_pair(self.sxy[2][0], self.sxy[2][1]),
            16 => u32::from(self.sz[0]),
            17 => u32::from(self.sz[1]),
            18 => u32::from(self.sz[2]),
            19 => u32::from(self.sz[3]),
            20 => u32::from_le_bytes(self.rgb[0]),
            21 => u32::from_le_bytes(self.rgb[1]),
            22 => u32::from_le_bytes(self.rgb[2]),
            23 => self.res1,
            24 => self.mac[0] as u32,
            25 => self.mac[1] as u32,
            26 => self.mac[2] as u32,
            27 => self.mac[3] as u32,
            28 | 29 => {
                let r = (self.ir[1] >> 7).clamp(0, 0x1F) as u32;
                let g = (self.ir[2] >> 7).clamp(0, 0x1F) as u32;
                let b = (self.ir[3] >> 7).clamp(0, 0x1F) as u32;
                r | (g << 5) | (b << 10)
            }
            30 => self.lzcs,
            31 => self.lzcr,
            _ => unreachable!(),
        }
    }

    /// Write a GTE data register (`0..=31`).
    #[inline]
    pub fn write_data(&mut self, reg: u8, value: u32) {
        match reg & 31 {
            0 => {
                let (x, y) = unpack_i16_pair(value);
                self.v[0][0] = x;
                self.v[0][1] = y;
            }
            1 => self.v[0][2] = value as i16,
            2 => {
                let (x, y) = unpack_i16_pair(value);
                self.v[1][0] = x;
                self.v[1][1] = y;
            }
            3 => self.v[1][2] = value as i16,
            4 => {
                let (x, y) = unpack_i16_pair(value);
                self.v[2][0] = x;
                self.v[2][1] = y;
            }
            5 => self.v[2][2] = value as i16,
            6 => self.rgbc = value.to_le_bytes(),
            7 => self.otz = value as u16,
            8 => self.ir[0] = value as i16,
            9 => self.ir[1] = value as i16,
            10 => self.ir[2] = value as i16,
            11 => self.ir[3] = value as i16,
            12 => {
                let (x, y) = unpack_i16_pair(value);
                self.sxy[0] = [x, y];
            }
            13 => {
                let (x, y) = unpack_i16_pair(value);
                self.sxy[1] = [x, y];
            }
            14 => {
                let (x, y) = unpack_i16_pair(value);
                self.sxy[2] = [x, y];
            }
            15 => {
                let (x, y) = unpack_i16_pair(value);
                self.push_sxy(x, y);
            }
            16 => self.sz[0] = value as u16,
            17 => self.sz[1] = value as u16,
            18 => self.sz[2] = value as u16,
            19 => self.sz[3] = value as u16,
            20 => self.rgb[0] = value.to_le_bytes(),
            21 => self.rgb[1] = value.to_le_bytes(),
            22 => self.rgb[2] = value.to_le_bytes(),
            23 => self.res1 = value,
            24 => self.mac[0] = value as i32,
            25 => self.mac[1] = value as i32,
            26 => self.mac[2] = value as i32,
            27 => self.mac[3] = value as i32,
            28 => {
                self.ir[1] = ((value & 0x1F) << 7) as i16;
                self.ir[2] = (((value >> 5) & 0x1F) << 7) as i16;
                self.ir[3] = (((value >> 10) & 0x1F) << 7) as i16;
            }
            // ORGB (29) and LZCR (31) are read-only.
            29 | 31 => {}
            30 => {
                self.lzcs = value;
                self.lzcr = count_leading_sign_bits(value);
            }
            _ => unreachable!(),
        }
    }

    /// Read a GTE control register (`0..=31`).
    #[inline]
    pub fn read_ctrl(&self, reg: u8) -> u32 {
        match reg & 31 {
            0 => pack_i16_pair(self.rt[0][0], self.rt[0][1]),
            1 => pack_i16_pair(self.rt[0][2], self.rt[1][0]),
            2 => pack_i16_pair(self.rt[1][1], self.rt[1][2]),
            3 => pack_i16_pair(self.rt[2][0], self.rt[2][1]),
            4 => self.rt[2][2] as i32 as u32,
            5 => self.tr[0] as u32,
            6 => self.tr[1] as u32,
            7 => self.tr[2] as u32,
            8 => pack_i16_pair(self.llm[0][0], self.llm[0][1]),
            9 => pack_i16_pair(self.llm[0][2], self.llm[1][0]),
            10 => pack_i16_pair(self.llm[1][1], self.llm[1][2]),
            11 => pack_i16_pair(self.llm[2][0], self.llm[2][1]),
            12 => self.llm[2][2] as i32 as u32,
            13 => self.bk[0] as u32,
            14 => self.bk[1] as u32,
            15 => self.bk[2] as u32,
            16 => pack_i16_pair(self.lcm[0][0], self.lcm[0][1]),
            17 => pack_i16_pair(self.lcm[0][2], self.lcm[1][0]),
            18 => pack_i16_pair(self.lcm[1][1], self.lcm[1][2]),
            19 => pack_i16_pair(self.lcm[2][0], self.lcm[2][1]),
            20 => self.lcm[2][2] as i32 as u32,
            21 => self.fc[0] as u32,
            22 => self.fc[1] as u32,
            23 => self.fc[2] as u32,
            24 => self.ofx as u32,
            25 => self.ofy as u32,
            // Hardware quirk: H is unsigned 16-bit in calculations, but sign-extended on CPU read.
            26 => (self.h as i16) as i32 as u32,
            27 => self.dqa as i32 as u32,
            28 => self.dqb as u32,
            29 => self.zsf3 as i32 as u32,
            30 => self.zsf4 as i32 as u32,
            31 => self.flag,
            _ => unreachable!(),
        }
    }

    /// Write a GTE control register (`0..=31`).
    #[inline]
    pub fn write_ctrl(&mut self, reg: u8, value: u32) {
        match reg & 31 {
            0 => {
                let (a, b) = unpack_i16_pair(value);
                self.rt[0][0] = a;
                self.rt[0][1] = b;
            }
            1 => {
                let (a, b) = unpack_i16_pair(value);
                self.rt[0][2] = a;
                self.rt[1][0] = b;
            }
            2 => {
                let (a, b) = unpack_i16_pair(value);
                self.rt[1][1] = a;
                self.rt[1][2] = b;
            }
            3 => {
                let (a, b) = unpack_i16_pair(value);
                self.rt[2][0] = a;
                self.rt[2][1] = b;
            }
            4 => self.rt[2][2] = value as i16,
            5 => self.tr[0] = value as i32,
            6 => self.tr[1] = value as i32,
            7 => self.tr[2] = value as i32,
            8 => {
                let (a, b) = unpack_i16_pair(value);
                self.llm[0][0] = a;
                self.llm[0][1] = b;
            }
            9 => {
                let (a, b) = unpack_i16_pair(value);
                self.llm[0][2] = a;
                self.llm[1][0] = b;
            }
            10 => {
                let (a, b) = unpack_i16_pair(value);
                self.llm[1][1] = a;
                self.llm[1][2] = b;
            }
            11 => {
                let (a, b) = unpack_i16_pair(value);
                self.llm[2][0] = a;
                self.llm[2][1] = b;
            }
            12 => self.llm[2][2] = value as i16,
            13 => self.bk[0] = value as i32,
            14 => self.bk[1] = value as i32,
            15 => self.bk[2] = value as i32,
            16 => {
                let (a, b) = unpack_i16_pair(value);
                self.lcm[0][0] = a;
                self.lcm[0][1] = b;
            }
            17 => {
                let (a, b) = unpack_i16_pair(value);
                self.lcm[0][2] = a;
                self.lcm[1][0] = b;
            }
            18 => {
                let (a, b) = unpack_i16_pair(value);
                self.lcm[1][1] = a;
                self.lcm[1][2] = b;
            }
            19 => {
                let (a, b) = unpack_i16_pair(value);
                self.lcm[2][0] = a;
                self.lcm[2][1] = b;
            }
            20 => self.lcm[2][2] = value as i16,
            21 => self.fc[0] = value as i32,
            22 => self.fc[1] = value as i32,
            23 => self.fc[2] = value as i32,
            24 => self.ofx = value as i32,
            25 => self.ofy = value as i32,
            26 => self.h = value as u16,
            27 => self.dqa = value as i16,
            28 => self.dqb = value as i32,
            29 => self.zsf3 = value as i16,
            30 => self.zsf4 = value as i16,
            31 => {
                self.flag = value & 0x7FFF_F000;
                self.update_flag_bit31();
            }
            _ => unreachable!(),
        }
    }

    /// Execute a GTE command word (full 32-bit `COP2 imm25` opcode) and return its
    /// hardware execution cycle count.
    pub fn execute(&mut self, opcode: u32) -> u32 {
        let sf_bit = (opcode & (1 << 19)) != 0;
        let sf = if sf_bit { 12u32 } else { 0u32 };
        let lm = (opcode & (1 << 10)) != 0;
        let cmd = opcode & 0x3F;

        self.flag = 0;

        let cycles = match cmd {
            0x30 => {
                if sf_bit && !lm {
                    self.rtpt_const::<12, false>();
                } else {
                    self.rtpt_slow(sf_bit, lm);
                }
                23
            }
            0x01 => {
                if sf_bit && !lm {
                    self.rtps_const::<12, false>();
                } else {
                    self.rtps_slow(sf_bit, lm);
                }
                15
            }
            0x06 => {
                self.nclip();
                8
            }
            0x12 => {
                let mx = ((opcode >> 17) & 3) as u8;
                let v = ((opcode >> 15) & 3) as u8;
                let cv = ((opcode >> 13) & 3) as u8;
                if sf_bit && !lm {
                    self.mvmva_const::<12, false>(mx, v, cv);
                } else {
                    self.mvmva_slow(sf_bit, lm, mx, v, cv);
                }
                8
            }
            0x2D => {
                self.avsz3();
                5
            }
            0x2E => {
                self.avsz4();
                6
            }
            0x16 => {
                if sf_bit && lm {
                    self.ncdt_const::<12, true>();
                } else {
                    self.ncdt_slow(sf_bit, lm);
                }
                44
            }
            0x3F => {
                if sf_bit && lm {
                    self.ncct_const::<12, true>();
                } else {
                    self.ncct_slow(sf_bit, lm);
                }
                39
            }
            0x13 => {
                if sf_bit && lm {
                    self.ncds_const::<12, true>();
                } else {
                    self.ncds_slow(sf_bit, lm);
                }
                19
            }
            0x1B => {
                if sf_bit && lm {
                    self.nccs_const::<12, true>();
                } else {
                    self.nccs_slow(sf_bit, lm);
                }
                17
            }
            0x0C => {
                self.op(sf, lm);
                6
            }
            0x10 => {
                self.dpcs_single(sf, lm);
                8
            }
            0x11 => {
                self.intpl(sf, lm);
                8
            }
            0x14 => {
                self.cdp(sf, lm);
                13
            }
            0x1C => {
                self.cc(sf, lm);
                11
            }
            0x1E => {
                self.ncs(sf, lm);
                14
            }
            0x20 => {
                self.nct(sf, lm);
                30
            }
            0x28 => {
                self.sqr(sf, lm);
                5
            }
            0x29 => {
                self.dcpl(sf, lm);
                8
            }
            0x2A => {
                self.dpct(sf, lm);
                17
            }
            0x3D => {
                self.gpf(sf, lm);
                5
            }
            0x3E => {
                self.gpl(sf, lm);
                5
            }
            _ => 1,
        };

        self.update_flag_bit31();
        cycles
    }

    /// Execute a GTE command word while reporting high-precision `RTPS`/`RTPT` projection
    /// output and consulting `hook` for `NCLIP` culling correction.
    ///
    /// All commands other than `RTPS` (`0x01`), `RTPT` (`0x30`), and `NCLIP` (`0x06`)
    /// delegate directly to [`Gte::execute`].
    pub fn execute_with_hook(&mut self, opcode: u32, hook: &mut dyn GtePrecisionHook) -> u32 {
        let cmd = opcode & 0x3F;
        match cmd {
            0x01 => {
                let sf_bit = (opcode & (1 << 19)) != 0;
                let lm = (opcode & (1 << 10)) != 0;
                self.flag = 0;
                self.rtps_hooked(sf_bit, lm, hook);
                self.update_flag_bit31();
                15
            }
            0x30 => {
                let sf_bit = (opcode & (1 << 19)) != 0;
                let lm = (opcode & (1 << 10)) != 0;
                self.flag = 0;
                self.rtpt_hooked(sf_bit, lm, hook);
                self.update_flag_bit31();
                23
            }
            0x06 => {
                self.flag = 0;
                if let Some(mac0_override) = hook.on_nclip(self.sxy) {
                    self.set_mac0(mac0_override);
                } else {
                    self.nclip();
                }
                self.update_flag_bit31();
                8
            }
            _ => self.execute(opcode),
        }
    }

    #[inline(always)]
    fn update_flag_bit31(&mut self) {
        if (self.flag & FLAG_ERROR_MASK) != 0 {
            self.flag |= 1 << 31;
        }
    }

    /// Check 44-bit signed overflow on `MAC1..=MAC3` (`idx` in `0..3`) and sign-extend wrap to 44 bits.
    #[inline(always)]
    fn check_mac123(&mut self, idx: usize, val: i64) -> i64 {
        let wrapped = (val << 20) >> 20;
        if wrapped != val {
            self.flag |= if val > 0 { 1 << (30 - idx) } else { 1 << (27 - idx) };
        }
        wrapped
    }

    /// Check 32-bit signed overflow on `MAC0` and store `MAC0`.
    #[inline(always)]
    fn set_mac0(&mut self, val: i64) -> i64 {
        let trunc = val as i32;
        if i64::from(trunc) != val {
            self.flag |= if val > 0 { 1 << 16 } else { 1 << 15 };
        }
        self.mac[0] = trunc;
        val
    }

    /// Store `MAC1..=MAC3` (`idx` in `0..3`) after 44-bit check and shift `sf`.
    /// Returns the stored 32-bit signed `MAC` value (which feeds `IR` clamping).
    #[inline(always)]
    fn set_mac123(&mut self, idx: usize, val: i64, sf: u32) -> i32 {
        let wrapped = self.check_mac123(idx, val);
        let mac = (wrapped >> sf) as i32;
        self.mac[idx + 1] = mac;
        mac
    }

    /// Store `MAC1..=MAC3` (`idx` in `0..3`) for expressions mathematically bounded
    /// strictly inside the signed 44-bit range `[-2^43, 2^43 - 1]`.
    #[inline(always)]
    fn store_mac123(&mut self, idx: usize, val: i64, sf: u32) -> i32 {
        let mac = (val >> sf) as i32;
        self.mac[idx + 1] = mac;
        mac
    }

    /// Saturate and store `IR1..=IR3` (`idx` in `0..3`).
    #[inline(always)]
    fn set_ir123(&mut self, idx: usize, val: i32, lm: bool) {
        let min = if lm { 0 } else { -0x8000 };
        let range = (0x7FFF - min) as u32;
        let clamped = if (val.wrapping_sub(min) as u32) > range {
            self.flag |= 1 << (24 - idx);
            if val < min { min } else { 0x7FFF }
        } else {
            val
        };
        self.ir[idx + 1] = clamped as i16;
    }

    /// Saturate to `0..=0xFFFF` with `FLAG.18` (used for `SZ3` and `OTZ`).
    #[inline(always)]
    fn clamp_u16_z(&mut self, val: i64) -> u16 {
        if (val as u64) > 0xFFFF {
            self.flag |= 1 << 18;
            if val < 0 { 0 } else { 0xFFFF }
        } else {
            val as u16
        }
    }

    #[inline(always)]
    fn push_sxy(&mut self, sx: i16, sy: i16) {
        self.sxy[0] = self.sxy[1];
        self.sxy[1] = self.sxy[2];
        self.sxy[2] = [sx, sy];
    }

    /// Push `[MAC1 >> 4, MAC2 >> 4, MAC3 >> 4, RGBC.CODE]` into `RGB0..=RGB2`.
    #[inline(always)]
    fn push_color_from_mac(&mut self) {
        let r = self.clamp_color(0, self.mac[1] >> 4);
        let g = self.clamp_color(1, self.mac[2] >> 4);
        let b = self.clamp_color(2, self.mac[3] >> 4);
        self.rgb[0] = self.rgb[1];
        self.rgb[1] = self.rgb[2];
        self.rgb[2] = [r, g, b, self.rgbc[3]];
    }

    #[inline(always)]
    fn clamp_color(&mut self, idx: usize, val: i32) -> u8 {
        if (val as u32) > 0xFF {
            self.flag |= 1 << (21 - idx);
            if val < 0 { 0 } else { 0xFF }
        } else {
            val as u8
        }
    }

    /// GTE Unsigned Newton-Raphson division `H / SZ3` returning a 17-bit result (`0..=0x1FFFF`).
    #[cfg(test)]
    #[inline(always)]
    fn unr_divide(&mut self, h: u16, sz3: u16) -> u32 {
        let mut flag = self.flag;
        let res = Self::unr_divide_local(&mut flag, h, sz3);
        self.flag = flag;
        res
    }

    /// Compute `m[0]*v[0] + m[1]*v[1] + m[2]*v[2]` without a translation term.
    /// Bounded within `+-3 * 2^30`, which cannot overflow the 44-bit MAC range.
    #[inline(always)]
    fn mac_row_no_tx(m: [i16; 3], v: [i16; 3]) -> i64 {
        let p0 = i64::from(i32::from(m[0]) * i32::from(v[0]));
        let p1 = i64::from(i32::from(m[1]) * i32::from(v[1]));
        let p2 = i64::from(i32::from(m[2]) * i32::from(v[2]));
        p0 + p1 + p2
    }

    /// Compute one row `tx * 0x1000 + m[0]*v[0] + m[1]*v[1] + m[2]*v[2]` with
    /// per-addition 44-bit MAC overflow checks.
    #[inline(always)]
    fn mac_row(&mut self, idx: usize, tx: i32, m: [i16; 3], v: [i16; 3]) -> i64 {
        let p0 = i64::from(i32::from(m[0]) * i32::from(v[0]));
        let p1 = i64::from(i32::from(m[1]) * i32::from(v[1]));
        let p2 = i64::from(i32::from(m[2]) * i32::from(v[2]));
        let base = i64::from(tx) << 12;
        // Each product `m[k]*v[k]` lies in `[-2^30 + 32768, 2^30]`, so the cumulative
        // excursion from `base` is at most `3 * 2^30 = 0xC_0000 << 12`. Whenever `tx` is
        // in `[-0x7FF4_0000, 0x7FF3_FFFF]`, none of the 3 additions can overflow 44 bits.
        if (tx.wrapping_add(0x7FF4_0000) as u32) <= 0xFFE7_FFFF {
            base + p0 + p1 + p2
        } else {
            let (res, ovf) = mac_row_checked(idx, base, p0, p1, p2);
            self.flag |= ovf;
            res
        }
    }

    /// Interpolate `[MAC1..3]` toward Far Color: `MAC + (FC - MAC) * IR0` followed by `>> sf`.
    #[inline(always)]
    fn interpolate_far_color(&mut self, sf: u32, lm: bool) {
        let ir0 = i64::from(self.ir[0]);
        for i in 0..3 {
            let base = i64::from(self.mac[i + 1]);
            let fc = i64::from(self.fc[i]) << 12;
            let diff = self.set_mac123(i, fc - base, sf);
            // Intermediate IR = (FC - MAC) always uses lm = 0.
            self.set_ir123(i, diff, false);
            // `ir[i+1] * ir0 + base` is bounded within `+-3 * 2^30`, cannot overflow 44 bits.
            let res = self.store_mac123(i, i64::from(self.ir[i + 1]) * ir0 + base, sf);
            self.set_ir123(i, res, lm);
        }
    }

    #[inline(always)]
    fn clamp_ir123_local<const LM: bool>(flag: &mut u32, idx: usize, val: i32) -> i16 {
        if LM {
            *flag |= u32::from((val as u32) > 0x7FFF) << (24 - idx);
            val.clamp(0, 0x7FFF) as i16
        } else {
            *flag |= u32::from(i32::from(val as i16) != val) << (24 - idx);
            val.clamp(-0x8000, 0x7FFF) as i16
        }
    }

    #[inline(always)]
    fn check_mac0_local(flag: &mut u32, val: i64) -> (i32, i64) {
        let trunc = val as i32;
        if i64::from(trunc) != val {
            *flag |= if val > 0 { 1 << 16 } else { 1 << 15 };
        }
        (trunc, val)
    }

    #[inline(always)]
    fn clamp_u16_z_local(flag: &mut u32, val: i64) -> u16 {
        *flag |= u32::from((val as u64) > 0xFFFF) << 18;
        val.clamp(0, 0xFFFF) as u16
    }

    #[inline(always)]
    fn clamp_sxy_local(flag: &mut u32, sx: i64, sy: i64) -> [i16; 2] {
        *flag |= u32::from((sx.wrapping_add(0x400) as u64) > 0x7FF) << 14;
        *flag |= u32::from((sy.wrapping_add(0x400) as u64) > 0x7FF) << 13;
        [sx.clamp(-0x400, 0x3FF) as i16, sy.clamp(-0x400, 0x3FF) as i16]
    }

    #[inline(always)]
    fn unr_divide_local(flag: &mut u32, h: u16, sz3: u16) -> u32 {
        let h32 = u32::from(h);
        let z32 = u32::from(sz3);
        if h32 < (z32 << 1) {
            let z = sz3.leading_zeros();
            let n = u64::from(h32 << z);
            let d0 = u32::from(sz3 << z) | 0x8000;
            let idx = ((d0 - 0x7FC0) >> 7) as usize;
            let u = u32::from(UNR_TABLE[idx]) + 0x101;
            let d1 = (0x200_0080u32.wrapping_sub(d0 * u)) >> 8;
            let d2 = (0x000_0080u32 + (d1 * u)) >> 8;
            let res = ((n * u64::from(d2)) + 0x8000) >> 16;
            res.min(0x1_FFFF) as u32
        } else {
            *flag |= 1 << 17;
            0x1_FFFF
        }
    }

    #[inline(always)]
    fn mac_row_local(
        flag: &mut u32,
        idx: usize,
        tx: i32,
        tx_safe: bool,
        m: [i16; 3],
        v: [i16; 3],
    ) -> i64 {
        let p0 = i64::from(i32::from(m[0]) * i32::from(v[0]));
        let p1 = i64::from(i32::from(m[1]) * i32::from(v[1]));
        let p2 = i64::from(i32::from(m[2]) * i32::from(v[2]));
        let base = i64::from(tx) << 12;
        if tx_safe {
            base + p0 + p1 + p2
        } else {
            let (res, ovf) = mac_row_checked(idx, base, p0, p1, p2);
            *flag |= ovf;
            res
        }
    }

    #[inline(always)]
    fn tx3_all_safe(tx: [i32; 3]) -> bool {
        (tx[0].wrapping_add(0x7FF4_0000) as u32) <= 0xFFE7_FFFF
            && (tx[1].wrapping_add(0x7FF4_0000) as u32) <= 0xFFE7_FFFF
            && (tx[2].wrapping_add(0x7FF4_0000) as u32) <= 0xFFE7_FFFF
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn rtps_vertex_local<const SF: u32, const LM: bool>(
        flag: &mut u32,
        rt: &[[i16; 3]; 3],
        tr: [i32; 3],
        tr_safe: bool,
        h: u16,
        ofx: i64,
        ofy: i64,
        v: [i16; 3],
    ) -> (i32, i32, i32, i16, i16, i16, u16, [i16; 2], i64) {
        let raw_x = Self::mac_row_local(flag, 0, tr[0], tr_safe, rt[0], v);
        let mac1 = (raw_x >> SF) as i32;
        let ir1 = Self::clamp_ir123_local::<LM>(flag, 0, mac1);

        let raw_y = Self::mac_row_local(flag, 1, tr[1], tr_safe, rt[1], v);
        let mac2 = (raw_y >> SF) as i32;
        let ir2 = Self::clamp_ir123_local::<LM>(flag, 1, mac2);

        let raw_z = Self::mac_row_local(flag, 2, tr[2], tr_safe, rt[2], v);
        let mac3 = (raw_z >> SF) as i32;
        let flag_val = raw_z >> 12;
        if i64::from(flag_val as i16) != flag_val {
            *flag |= 1 << 22;
        }
        let min = if LM { 0 } else { -0x8000 };
        let ir3 = mac3.clamp(min, 0x7FFF) as i16;

        let sz3 = Self::clamp_u16_z_local(flag, flag_val);
        let div = i64::from(Self::unr_divide_local(flag, h, sz3));

        let (_, sx_mac) = Self::check_mac0_local(flag, div * i64::from(ir1) + ofx);
        let (_, sy_mac) = Self::check_mac0_local(flag, div * i64::from(ir2) + ofy);
        let xy = Self::clamp_sxy_local(flag, sx_mac >> 16, sy_mac >> 16);

        (mac1, mac2, mac3, ir1, ir2, ir3, sz3, xy, div)
    }

    #[cold]
    #[inline(never)]
    fn rtps_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, true) => self.rtps_const::<12, true>(),
            (false, false) => self.rtps_const::<0, false>(),
            (false, true) => self.rtps_const::<0, true>(),
            (true, false) => self.rtps_const::<12, false>(),
        }
    }

    #[cold]
    #[inline(never)]
    fn rtpt_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, true) => self.rtpt_const::<12, true>(),
            (false, false) => self.rtpt_const::<0, false>(),
            (false, true) => self.rtpt_const::<0, true>(),
            (true, false) => self.rtpt_const::<12, false>(),
        }
    }

    #[cold]
    #[inline(never)]
    fn mvmva_slow(&mut self, sf_bit: bool, lm: bool, mx: u8, v: u8, cv: u8) {
        match (sf_bit, lm) {
            (true, true) => self.mvmva_const::<12, true>(mx, v, cv),
            (false, false) => self.mvmva_const::<0, false>(mx, v, cv),
            (false, true) => self.mvmva_const::<0, true>(mx, v, cv),
            (true, false) => self.mvmva_const::<12, false>(mx, v, cv),
        }
    }

    #[cold]
    #[inline(never)]
    fn ncdt_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, false) => self.ncdt_const::<12, false>(),
            (false, true) => self.ncdt_const::<0, true>(),
            (false, false) => self.ncdt_const::<0, false>(),
            (true, true) => self.ncdt_const::<12, true>(),
        }
    }

    #[cold]
    #[inline(never)]
    fn ncct_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, false) => self.ncct_const::<12, false>(),
            (false, true) => self.ncct_const::<0, true>(),
            (false, false) => self.ncct_const::<0, false>(),
            (true, true) => self.ncct_const::<12, true>(),
        }
    }

    #[cold]
    #[inline(never)]
    fn ncds_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, false) => self.ncds_const::<12, false>(),
            (false, true) => self.ncds_const::<0, true>(),
            (false, false) => self.ncds_const::<0, false>(),
            (true, true) => self.ncds_const::<12, true>(),
        }
    }

    #[cold]
    #[inline(never)]
    fn nccs_slow(&mut self, sf_bit: bool, lm: bool) {
        match (sf_bit, lm) {
            (true, false) => self.nccs_const::<12, false>(),
            (false, true) => self.nccs_const::<0, true>(),
            (false, false) => self.nccs_const::<0, false>(),
            (true, true) => self.nccs_const::<12, true>(),
        }
    }

    #[inline(always)]
    fn rtps_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let rt = self.rt;
        let tr = self.tr;
        let tr_safe = Self::tx3_all_safe(tr);
        let (mac1, mac2, mac3, ir1, ir2, ir3, sz3, xy, div) = Self::rtps_vertex_local::<SF, LM>(
            &mut flag,
            &rt,
            tr,
            tr_safe,
            self.h,
            i64::from(self.ofx),
            i64::from(self.ofy),
            self.v[0],
        );
        self.mac[1] = mac1;
        self.mac[2] = mac2;
        self.mac[3] = mac3;
        self.ir[1] = ir1;
        self.ir[2] = ir2;
        self.ir[3] = ir3;
        self.sz[0] = self.sz[1];
        self.sz[1] = self.sz[2];
        self.sz[2] = self.sz[3];
        self.sz[3] = sz3;
        self.sxy[0] = self.sxy[1];
        self.sxy[1] = self.sxy[2];
        self.sxy[2] = xy;
        let (dq_trunc, dq_mac) =
            Self::check_mac0_local(&mut flag, div * i64::from(self.dqa) + i64::from(self.dqb));
        self.mac[0] = dq_trunc;
        let ir0_val = dq_mac >> 12;
        self.ir[0] = if (ir0_val as u64) > 0x1000 {
            flag |= 1 << 12;
            if ir0_val < 0 { 0 } else { 0x1000 }
        } else {
            ir0_val as i16
        };
        self.flag = flag;
    }

    #[inline(always)]
    fn rtpt_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let rt = self.rt;
        let tr = self.tr;
        let tr_safe = Self::tx3_all_safe(tr);
        let h = self.h;
        let ofx = i64::from(self.ofx);
        let ofy = i64::from(self.ofy);

        let (_, _, _, _, _, _, sz0, xy0, _) =
            Self::rtps_vertex_local::<SF, LM>(&mut flag, &rt, tr, tr_safe, h, ofx, ofy, self.v[0]);
        let (_, _, _, _, _, _, sz1, xy1, _) =
            Self::rtps_vertex_local::<SF, LM>(&mut flag, &rt, tr, tr_safe, h, ofx, ofy, self.v[1]);
        let (mac1, mac2, mac3, ir1, ir2, ir3, sz2, xy2, div) =
            Self::rtps_vertex_local::<SF, LM>(&mut flag, &rt, tr, tr_safe, h, ofx, ofy, self.v[2]);

        self.mac[1] = mac1;
        self.mac[2] = mac2;
        self.mac[3] = mac3;
        self.ir[1] = ir1;
        self.ir[2] = ir2;
        self.ir[3] = ir3;
        self.sz = [self.sz[3], sz0, sz1, sz2];
        self.sxy = [xy0, xy1, xy2];

        let (dq_trunc, dq_mac) =
            Self::check_mac0_local(&mut flag, div * i64::from(self.dqa) + i64::from(self.dqb));
        self.mac[0] = dq_trunc;
        let ir0_val = dq_mac >> 12;
        self.ir[0] = if (ir0_val as u64) > 0x1000 {
            flag |= 1 << 12;
            if ir0_val < 0 { 0 } else { 0x1000 }
        } else {
            ir0_val as i16
        };
        self.flag = flag;
    }

    #[inline(always)]
    fn nclip(&mut self) {
        let sx0 = i64::from(self.sxy[0][0]);
        let sy0 = i64::from(self.sxy[0][1]);
        let sx1 = i64::from(self.sxy[1][0]);
        let sy1 = i64::from(self.sxy[1][1]);
        let sx2 = i64::from(self.sxy[2][0]);
        let sy2 = i64::from(self.sxy[2][1]);
        let val = sx0 * (sy1 - sy2) + sx1 * (sy2 - sy0) + sx2 * (sy0 - sy1);
        self.set_mac0(val);
    }

    #[allow(clippy::too_many_arguments)]
    fn rtps_vertex_precise(
        flag: &mut u32,
        sf: u32,
        lm: bool,
        rt: &[[i16; 3]; 3],
        tr: [i32; 3],
        tr_safe: bool,
        h: u16,
        ofx: i64,
        ofy: i64,
        v: [i16; 3],
    ) -> (i32, i32, i32, i16, i16, i16, u16, [i16; 2], i64, GtePreciseVertex) {
        let mut v_flag = 0u32;

        let raw_x = Self::mac_row_local(&mut v_flag, 0, tr[0], tr_safe, rt[0], v);
        let mac1 = (raw_x >> sf) as i32;
        let ir1 = if lm {
            Self::clamp_ir123_local::<true>(&mut v_flag, 0, mac1)
        } else {
            Self::clamp_ir123_local::<false>(&mut v_flag, 0, mac1)
        };

        let raw_y = Self::mac_row_local(&mut v_flag, 1, tr[1], tr_safe, rt[1], v);
        let mac2 = (raw_y >> sf) as i32;
        let ir2 = if lm {
            Self::clamp_ir123_local::<true>(&mut v_flag, 1, mac2)
        } else {
            Self::clamp_ir123_local::<false>(&mut v_flag, 1, mac2)
        };

        let raw_z = Self::mac_row_local(&mut v_flag, 2, tr[2], tr_safe, rt[2], v);
        let mac3 = (raw_z >> sf) as i32;
        let flag_val = raw_z >> 12;
        if i64::from(flag_val as i16) != flag_val {
            v_flag |= 1 << 22;
        }
        let min = if lm { 0 } else { -0x8000 };
        let ir3 = mac3.clamp(min, 0x7FFF) as i16;

        let sz3 = Self::clamp_u16_z_local(&mut v_flag, flag_val);
        let div = i64::from(Self::unr_divide_local(&mut v_flag, h, sz3));

        let (_, sx_mac) = Self::check_mac0_local(&mut v_flag, div * i64::from(ir1) + ofx);
        let (_, sy_mac) = Self::check_mac0_local(&mut v_flag, div * i64::from(ir2) + ofy);
        let xy = Self::clamp_sxy_local(&mut v_flag, sx_mac >> 16, sy_mac >> 16);

        *flag |= v_flag;

        // Compute exact floating-point projection from un-truncated view-space coordinates.
        let scale = if sf == 12 { 1.0 / 4096.0 } else { 1.0 };
        let min_ir = if lm { 0.0 } else { -32768.0 };
        let vx = ((raw_x as f64) * scale).clamp(min_ir, 32767.0);
        let vy = ((raw_y as f64) * scale).clamp(min_ir, 32767.0);
        let vz = (raw_z as f64) / 4096.0;
        let ofx_f = (ofx as f64) / 65536.0;
        let ofy_f = (ofy as f64) / 65536.0;

        let (fx, fy, fz) = if (v_flag & (1 << 17)) == 0 && vz > 0.0 {
            let proj = f64::from(h) / vz;
            ((vx * proj + ofx_f) as f32, (vy * proj + ofy_f) as f32, vz as f32)
        } else {
            let proj = (div as f64) / 65536.0;
            let fx = (f64::from(ir1) * proj + ofx_f) as f32;
            let fy = (f64::from(ir2) * proj + ofy_f) as f32;
            let fz = if vz > 0.0 { vz as f32 } else { f32::from(sz3) };
            (fx, fy, fz)
        };

        let precise = GtePreciseVertex {
            x: fx,
            y: fy,
            z: fz,
            raw_sxy: pack_i16_pair(xy[0], xy[1]),
            raw_sz: sz3,
            gte_flag: v_flag,
        };

        (mac1, mac2, mac3, ir1, ir2, ir3, sz3, xy, div, precise)
    }

    fn rtps_hooked(&mut self, sf_bit: bool, lm: bool, hook: &mut dyn GtePrecisionHook) {
        let sf = if sf_bit { 12u32 } else { 0u32 };
        let mut flag = 0u32;
        let rt = self.rt;
        let tr = self.tr;
        let tr_safe = Self::tx3_all_safe(tr);
        let (mac1, mac2, mac3, ir1, ir2, ir3, sz3, xy, div, precise) = Self::rtps_vertex_precise(
            &mut flag,
            sf,
            lm,
            &rt,
            tr,
            tr_safe,
            self.h,
            i64::from(self.ofx),
            i64::from(self.ofy),
            self.v[0],
        );
        self.mac[1] = mac1;
        self.mac[2] = mac2;
        self.mac[3] = mac3;
        self.ir[1] = ir1;
        self.ir[2] = ir2;
        self.ir[3] = ir3;
        self.sz[0] = self.sz[1];
        self.sz[1] = self.sz[2];
        self.sz[2] = self.sz[3];
        self.sz[3] = sz3;
        self.sxy[0] = self.sxy[1];
        self.sxy[1] = self.sxy[2];
        self.sxy[2] = xy;
        let (dq_trunc, dq_mac) =
            Self::check_mac0_local(&mut flag, div * i64::from(self.dqa) + i64::from(self.dqb));
        self.mac[0] = dq_trunc;
        let ir0_val = dq_mac >> 12;
        self.ir[0] = if (ir0_val as u64) > 0x1000 {
            flag |= 1 << 12;
            if ir0_val < 0 { 0 } else { 0x1000 }
        } else {
            ir0_val as i16
        };
        self.flag = flag;
        hook.on_rtps_vertex(precise);
    }

    fn rtpt_hooked(&mut self, sf_bit: bool, lm: bool, hook: &mut dyn GtePrecisionHook) {
        let sf = if sf_bit { 12u32 } else { 0u32 };
        let mut flag = 0u32;
        let rt = self.rt;
        let tr = self.tr;
        let tr_safe = Self::tx3_all_safe(tr);
        let h = self.h;
        let ofx = i64::from(self.ofx);
        let ofy = i64::from(self.ofy);

        let (_, _, _, _, _, _, sz0, xy0, _, p0) =
            Self::rtps_vertex_precise(&mut flag, sf, lm, &rt, tr, tr_safe, h, ofx, ofy, self.v[0]);
        let (_, _, _, _, _, _, sz1, xy1, _, p1) =
            Self::rtps_vertex_precise(&mut flag, sf, lm, &rt, tr, tr_safe, h, ofx, ofy, self.v[1]);
        let (mac1, mac2, mac3, ir1, ir2, ir3, sz2, xy2, div, p2) =
            Self::rtps_vertex_precise(&mut flag, sf, lm, &rt, tr, tr_safe, h, ofx, ofy, self.v[2]);

        self.mac[1] = mac1;
        self.mac[2] = mac2;
        self.mac[3] = mac3;
        self.ir[1] = ir1;
        self.ir[2] = ir2;
        self.ir[3] = ir3;
        self.sz = [self.sz[3], sz0, sz1, sz2];
        self.sxy = [xy0, xy1, xy2];

        let (dq_trunc, dq_mac) =
            Self::check_mac0_local(&mut flag, div * i64::from(self.dqa) + i64::from(self.dqb));
        self.mac[0] = dq_trunc;
        let ir0_val = dq_mac >> 12;
        self.ir[0] = if (ir0_val as u64) > 0x1000 {
            flag |= 1 << 12;
            if ir0_val < 0 { 0 } else { 0x1000 }
        } else {
            ir0_val as i16
        };
        self.flag = flag;
        hook.on_rtps_vertex(p0);
        hook.on_rtps_vertex(p1);
        hook.on_rtps_vertex(p2);
    }

    #[inline(always)]
    fn avsz3(&mut self) {
        let sum = i64::from(self.sz[1]) + i64::from(self.sz[2]) + i64::from(self.sz[3]);
        let mac0 = self.set_mac0(i64::from(self.zsf3) * sum);
        self.otz = self.clamp_u16_z(mac0 >> 12);
    }

    #[inline(always)]
    fn avsz4(&mut self) {
        let sum = i64::from(self.sz[0])
            + i64::from(self.sz[1])
            + i64::from(self.sz[2])
            + i64::from(self.sz[3]);
        let mac0 = self.set_mac0(i64::from(self.zsf4) * sum);
        self.otz = self.clamp_u16_z(mac0 >> 12);
    }

    #[cold]
    fn mvmva_mx3(&mut self, sf: u32, vec: [i16; 3], cv: u8, lm: bool) {
        // Hardware bug for mx=3: garbage matrix built from RGBC.R, IR0, RT13, RT22.
        let r16 = (i16::from(self.rgbc[0])) << 4;
        let matrix = [
            [-r16, r16, self.ir[0]],
            [self.rt[0][2], self.rt[0][2], self.rt[0][2]],
            [self.rt[1][1], self.rt[1][1], self.rt[1][1]],
        ];
        match cv {
            0 => {
                let tx = self.tr;
                for i in 0..3 {
                    let raw = self.mac_row(i, tx[i], matrix[i], vec);
                    let mac = (raw >> sf) as i32;
                    self.mac[i + 1] = mac;
                    self.set_ir123(i, mac, lm);
                }
            }
            1 => {
                let tx = self.bk;
                for i in 0..3 {
                    let raw = self.mac_row(i, tx[i], matrix[i], vec);
                    let mac = (raw >> sf) as i32;
                    self.mac[i + 1] = mac;
                    self.set_ir123(i, mac, lm);
                }
            }
            2 => self.mvmva_cv2(sf, matrix, vec, lm),
            _ => {
                for i in 0..3 {
                    let raw = Self::mac_row_no_tx(matrix[i], vec);
                    let mac = (raw >> sf) as i32;
                    self.mac[i + 1] = mac;
                    self.set_ir123(i, mac, lm);
                }
            }
        }
    }

    #[inline(always)]
    fn mvmva_const<const SF: u32, const LM: bool>(&mut self, mx: u8, v_sel: u8, cv: u8) {
        let vec: [i16; 3] = match v_sel {
            0 => self.v[0],
            1 => self.v[1],
            2 => self.v[2],
            _ => [self.ir[1], self.ir[2], self.ir[3]],
        };
        if mx == 3 {
            self.mvmva_mx3(SF, vec, cv, LM);
            return;
        }
        let matrix: &[[i16; 3]; 3] = match mx {
            0 => &self.rt,
            1 => &self.llm,
            _ => &self.lcm,
        };
        if cv == 2 {
            let m = *matrix;
            self.mvmva_cv2(SF, m, vec, LM);
            return;
        }
        let mut flag = 0u32;
        if cv == 3 {
            let mut mac = [0i32; 3];
            let mut ir = [0i16; 3];
            for i in 0..3 {
                let raw = Self::mac_row_no_tx(matrix[i], vec);
                let m = (raw >> SF) as i32;
                mac[i] = m;
                ir[i] = Self::clamp_ir123_local::<LM>(&mut flag, i, m);
            }
            self.mac[1..=3].copy_from_slice(&mac);
            self.ir[1..=3].copy_from_slice(&ir);
            self.flag = flag;
        } else {
            let tx = if cv == 0 { self.tr } else { self.bk };
            let tx_safe = Self::tx3_all_safe(tx);
            let mut mac = [0i32; 3];
            let mut ir = [0i16; 3];
            for i in 0..3 {
                let raw = Self::mac_row_local(&mut flag, i, tx[i], tx_safe, matrix[i], vec);
                let m = (raw >> SF) as i32;
                mac[i] = m;
                ir[i] = Self::clamp_ir123_local::<LM>(&mut flag, i, m);
            }
            self.mac[1..=3].copy_from_slice(&mac);
            self.ir[1..=3].copy_from_slice(&ir);
            self.flag = flag;
        }
    }

    #[cold]
    fn mvmva_cv2(&mut self, sf: u32, matrix: [[i16; 3]; 3], vec: [i16; 3], lm: bool) {
        // Hardware bug for cv=2 (Far Color): first term (FC*0x1000 + m[0]*v[0])
        // updates MAC/IR overflow flags (lm=0) and is then discarded; final MAC/IR
        // equals (m[1]*v[1] + m[2]*v[2]) >> sf.
        for i in 0..3 {
            let first = self.check_mac123(
                i,
                (i64::from(self.fc[i]) << 12)
                    + i64::from(i32::from(matrix[i][0]) * i32::from(vec[0])),
            );
            let first_shifted = first >> sf;
            self.flag |= u32::from(i64::from(first_shifted as i16) != first_shifted) << (24 - i);

            let tail = i64::from(i32::from(matrix[i][1]) * i32::from(vec[1]))
                + i64::from(i32::from(matrix[i][2]) * i32::from(vec[2]));
            let mac = (tail >> sf) as i32;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
    }

    #[inline(always)]
    fn op(&mut self, sf: u32, lm: bool) {
        let d1 = i64::from(self.rt[0][0]);
        let d2 = i64::from(self.rt[1][1]);
        let d3 = i64::from(self.rt[2][2]);
        let ir1 = i64::from(self.ir[1]);
        let ir2 = i64::from(self.ir[2]);
        let ir3 = i64::from(self.ir[3]);

        // Each cross-product difference lies within +-2^31, cannot overflow 44 bits.
        let m1 = self.store_mac123(0, ir3 * d2 - ir2 * d3, sf);
        let m2 = self.store_mac123(1, ir1 * d3 - ir3 * d1, sf);
        let m3 = self.store_mac123(2, ir2 * d1 - ir1 * d2, sf);
        self.set_ir123(0, m1, lm);
        self.set_ir123(1, m2, lm);
        self.set_ir123(2, m3, lm);
    }

    #[inline(always)]
    fn sqr(&mut self, sf: u32, lm: bool) {
        for i in 0..3 {
            let v = i64::from(self.ir[i + 1]);
            // `v * v` is in `[0, 2^30]`, cannot overflow 44 bits.
            let res = self.store_mac123(i, v * v, sf);
            self.set_ir123(i, res, lm);
        }
    }

    #[inline(always)]
    fn dpcs<const USE_FIFO: bool>(&mut self, sf: u32, lm: bool) {
        let src = if USE_FIFO { self.rgb[0] } else { self.rgbc };
        for i in 0..3 {
            self.mac[i + 1] = i32::from(src[i]) << 16;
        }
        self.interpolate_far_color(sf, lm);
        self.push_color_from_mac();
    }

    fn dpcs_single(&mut self, sf: u32, lm: bool) {
        self.dpcs::<false>(sf, lm);
    }

    fn dpct(&mut self, sf: u32, lm: bool) {
        self.dpcs::<true>(sf, lm);
        self.dpcs::<true>(sf, lm);
        self.dpcs::<true>(sf, lm);
    }

    fn intpl(&mut self, sf: u32, lm: bool) {
        for i in 0..3 {
            self.mac[i + 1] = i32::from(self.ir[i + 1]) << 12;
        }
        self.interpolate_far_color(sf, lm);
        self.push_color_from_mac();
    }

    fn dcpl(&mut self, sf: u32, lm: bool) {
        for i in 0..3 {
            let prod = (i32::from(self.rgbc[i]) * i32::from(self.ir[i + 1])) << 4;
            self.mac[i + 1] = prod;
        }
        self.interpolate_far_color(sf, lm);
        self.push_color_from_mac();
    }

    #[inline(always)]
    fn ncs_single<const V_IDX: usize>(&mut self, sf: u32, lm: bool) {
        let v = self.v[V_IDX];
        for i in 0..3 {
            let raw = Self::mac_row_no_tx(self.llm[i], v);
            let mac = (raw >> sf) as i32;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
        for i in 0..3 {
            let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
            let mac = (raw >> sf) as i32;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        self.push_color_from_mac();
    }

    fn ncs(&mut self, sf: u32, lm: bool) {
        self.ncs_single::<0>(sf, lm);
    }

    fn nct(&mut self, sf: u32, lm: bool) {
        self.ncs_single::<0>(sf, lm);
        self.ncs_single::<1>(sf, lm);
        self.ncs_single::<2>(sf, lm);
    }

    #[inline(always)]
    fn clamp_color_local(flag: &mut u32, idx: usize, val: i32) -> u8 {
        *flag |= u32::from((val as u32) > 0xFF) << (21 - idx);
        val.clamp(0, 0xFF) as u8
    }

    #[inline(always)]
    fn nccs_vertex_local<const SF: u32, const LM: bool>(
        flag: &mut u32,
        llm: &[[i16; 3]; 3],
        lcm: &[[i16; 3]; 3],
        bk: [i32; 3],
        bk_safe: bool,
        rgbc: [u8; 4],
        v: [i16; 3],
    ) -> ([i32; 3], [i16; 3], [u8; 4]) {
        let mut ir = [0i16; 3];
        for i in 0..3 {
            let raw = Self::mac_row_no_tx(llm[i], v);
            let m = (raw >> SF) as i32;
            ir[i] = Self::clamp_ir123_local::<LM>(flag, i, m);
        }
        let mut ir2 = [0i16; 3];
        for i in 0..3 {
            let raw = Self::mac_row_local(flag, i, bk[i], bk_safe, lcm[i], ir);
            let m = (raw >> SF) as i32;
            ir2[i] = Self::clamp_ir123_local::<LM>(flag, i, m);
        }
        let mut mac = [0i32; 3];
        let mut ir3 = [0i16; 3];
        let mut rgb = [0u8; 4];
        for i in 0..3 {
            let prod = (i32::from(rgbc[i]) * i32::from(ir2[i])) << 4;
            let m = prod >> SF;
            mac[i] = m;
            ir3[i] = Self::clamp_ir123_local::<LM>(flag, i, m);
            rgb[i] = Self::clamp_color_local(flag, i, m >> 4);
        }
        rgb[3] = rgbc[3];
        (mac, ir3, rgb)
    }

    fn nccs_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let bk = self.bk;
        let bk_safe = Self::tx3_all_safe(bk);
        let (mac, ir, c0) = Self::nccs_vertex_local::<SF, LM>(
            &mut flag, &self.llm, &self.lcm, bk, bk_safe, self.rgbc, self.v[0],
        );
        self.mac[1..=3].copy_from_slice(&mac);
        self.ir[1..=3].copy_from_slice(&ir);
        self.rgb[0] = self.rgb[1];
        self.rgb[1] = self.rgb[2];
        self.rgb[2] = c0;
        self.flag = flag;
    }

    fn ncct_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let llm = self.llm;
        let lcm = self.lcm;
        let bk = self.bk;
        let bk_safe = Self::tx3_all_safe(bk);
        let rgbc = self.rgbc;
        let (_, _, c0) =
            Self::nccs_vertex_local::<SF, LM>(&mut flag, &llm, &lcm, bk, bk_safe, rgbc, self.v[0]);
        let (_, _, c1) =
            Self::nccs_vertex_local::<SF, LM>(&mut flag, &llm, &lcm, bk, bk_safe, rgbc, self.v[1]);
        let (mac, ir, c2) =
            Self::nccs_vertex_local::<SF, LM>(&mut flag, &llm, &lcm, bk, bk_safe, rgbc, self.v[2]);
        self.mac[1..=3].copy_from_slice(&mac);
        self.ir[1..=3].copy_from_slice(&ir);
        self.rgb = [c0, c1, c2];
        self.flag = flag;
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn ncds_vertex_local<const SF: u32, const LM: bool>(
        flag: &mut u32,
        llm: &[[i16; 3]; 3],
        lcm: &[[i16; 3]; 3],
        bk: [i32; 3],
        bk_safe: bool,
        fc: [i32; 3],
        ir0: i64,
        rgbc: [u8; 4],
        v: [i16; 3],
    ) -> ([i32; 3], [i16; 3], [u8; 4]) {
        let mut ir = [0i16; 3];
        for i in 0..3 {
            let raw = Self::mac_row_no_tx(llm[i], v);
            let m = (raw >> SF) as i32;
            ir[i] = Self::clamp_ir123_local::<LM>(flag, i, m);
        }
        let mut ir2 = [0i16; 3];
        for i in 0..3 {
            let raw = Self::mac_row_local(flag, i, bk[i], bk_safe, lcm[i], ir);
            let m = (raw >> SF) as i32;
            ir2[i] = Self::clamp_ir123_local::<LM>(flag, i, m);
        }
        let mut mac = [0i32; 3];
        let mut ir3 = [0i16; 3];
        let mut rgb = [0u8; 4];
        for i in 0..3 {
            let base = i64::from((i32::from(rgbc[i]) * i32::from(ir2[i])) << 4);
            let diff_raw = (i64::from(fc[i]) << 12) - base;
            let wrapped = (diff_raw << 20) >> 20;
            if wrapped != diff_raw {
                *flag |= if diff_raw > 0 { 1 << (30 - i) } else { 1 << (27 - i) };
            }
            let diff_mac = (wrapped >> SF) as i32;
            let diff_ir = Self::clamp_ir123_local::<false>(flag, i, diff_mac);
            let final_mac = ((i64::from(diff_ir) * ir0 + base) >> SF) as i32;
            mac[i] = final_mac;
            ir3[i] = Self::clamp_ir123_local::<LM>(flag, i, final_mac);
            rgb[i] = Self::clamp_color_local(flag, i, final_mac >> 4);
        }
        rgb[3] = rgbc[3];
        (mac, ir3, rgb)
    }

    fn ncds_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let bk = self.bk;
        let bk_safe = Self::tx3_all_safe(bk);
        let (mac, ir, c0) = Self::ncds_vertex_local::<SF, LM>(
            &mut flag,
            &self.llm,
            &self.lcm,
            bk,
            bk_safe,
            self.fc,
            i64::from(self.ir[0]),
            self.rgbc,
            self.v[0],
        );
        self.mac[1..=3].copy_from_slice(&mac);
        self.ir[1..=3].copy_from_slice(&ir);
        self.rgb[0] = self.rgb[1];
        self.rgb[1] = self.rgb[2];
        self.rgb[2] = c0;
        self.flag = flag;
    }

    fn ncdt_const<const SF: u32, const LM: bool>(&mut self) {
        let mut flag = 0u32;
        let llm = self.llm;
        let lcm = self.lcm;
        let bk = self.bk;
        let bk_safe = Self::tx3_all_safe(bk);
        let fc = self.fc;
        let ir0 = i64::from(self.ir[0]);
        let rgbc = self.rgbc;
        let (_, _, c0) = Self::ncds_vertex_local::<SF, LM>(
            &mut flag, &llm, &lcm, bk, bk_safe, fc, ir0, rgbc, self.v[0],
        );
        let (_, _, c1) = Self::ncds_vertex_local::<SF, LM>(
            &mut flag, &llm, &lcm, bk, bk_safe, fc, ir0, rgbc, self.v[1],
        );
        let (mac, ir, c2) = Self::ncds_vertex_local::<SF, LM>(
            &mut flag, &llm, &lcm, bk, bk_safe, fc, ir0, rgbc, self.v[2],
        );
        self.mac[1..=3].copy_from_slice(&mac);
        self.ir[1..=3].copy_from_slice(&ir);
        self.rgb = [c0, c1, c2];
        self.flag = flag;
    }

    #[inline(always)]
    fn cc_inline(&mut self, sf: u32, lm: bool) {
        let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
        for i in 0..3 {
            let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
            let mac = (raw >> sf) as i32;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        for i in 0..3 {
            // `rgbc[i] * ir[i+1] << 4` is within `+-2^28`, cannot overflow 44 bits.
            let prod = (i32::from(self.rgbc[i]) * i32::from(self.ir[i + 1])) << 4;
            let mac = prod >> sf;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        self.push_color_from_mac();
    }

    fn cc(&mut self, sf: u32, lm: bool) {
        self.cc_inline(sf, lm);
    }

    #[inline(always)]
    fn cdp_inline(&mut self, sf: u32, lm: bool) {
        let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
        for i in 0..3 {
            let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
            let mac = (raw >> sf) as i32;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        for i in 0..3 {
            let prod = (i32::from(self.rgbc[i]) * i32::from(self.ir[i + 1])) << 4;
            self.mac[i + 1] = prod;
        }
        self.interpolate_far_color(sf, lm);
        self.push_color_from_mac();
    }

    fn cdp(&mut self, sf: u32, lm: bool) {
        self.cdp_inline(sf, lm);
    }

    #[inline(always)]
    fn gpf(&mut self, sf: u32, lm: bool) {
        let ir0 = i32::from(self.ir[0]);
        for i in 0..3 {
            // `ir[i+1] * ir0` is in `[-2^30 + 32768, 2^30]`, fits in `i32` and cannot overflow 44 bits.
            let mac = (i32::from(self.ir[i + 1]) * ir0) >> sf;
            self.mac[i + 1] = mac;
            self.set_ir123(i, mac, lm);
        }
        self.push_color_from_mac();
    }

    #[inline(always)]
    fn gpl(&mut self, sf: u32, lm: bool) {
        let ir0 = i64::from(self.ir[0]);
        for i in 0..3 {
            let base = i64::from(self.mac[i + 1]) << sf;
            let res = self.set_mac123(i, i64::from(self.ir[i + 1]) * ir0 + base, sf);
            self.set_ir123(i, res, lm);
        }
        self.push_color_from_mac();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unr_table_matches_published_endpoints_and_overflow_cases() {
        assert_eq!(UNR_TABLE[0], 0xFF);
        assert_eq!(UNR_TABLE[1], 0xFD);
        assert_eq!(UNR_TABLE[0x40], 0x99);
        assert_eq!(UNR_TABLE[0x80], 0x54);
        assert_eq!(UNR_TABLE[0xC0], 0x24);
        assert_eq!(UNR_TABLE[0xFF], 0x00);
        assert_eq!(UNR_TABLE[0x100], 0x00);

        let mut gte = Gte::new();
        // Division overflow when H >= 2*SZ3 sets FLAG bit 17 and returns 0x1FFFF.
        assert_eq!(gte.unr_divide(0x100, 0x80), 0x1_FFFF);
        assert_ne!(gte.flag & (1 << 17), 0);

        // Edge case from psx-spx: FE3Fh / 7F20h clamps to 1FFFFh WITHOUT setting FLAG.17.
        gte.flag = 0;
        assert_eq!(gte.unr_divide(0xFE3F, 0x7F20), 0x1_FFFF);
        assert_eq!(gte.flag & (1 << 17), 0);
    }

    #[test]
    fn rtps_projects_identity_vertex_and_shifts_fifos() {
        let mut gte = Gte::new();
        // Identity rotation matrix (1.0 in 1.3.12 = 0x1000).
        gte.write_ctrl(0, 0x0000_1000); // RT11=0x1000, RT12=0
        gte.write_ctrl(2, 0x0000_1000); // RT22=0x1000, RT23=0
        gte.write_ctrl(4, 0x1000); // RT33=0x1000
        // TR = (0, 0, 0x100), OFX = 160<<16, OFY = 120<<16, H = 0x100
        gte.write_ctrl(7, 0x100);
        gte.write_ctrl(24, 160 << 16);
        gte.write_ctrl(25, 120 << 16);
        gte.write_ctrl(26, 0x100);
        // V0 = (10, -20, 0)
        gte.write_data(0, pack_i16_pair(10, -20));
        gte.write_data(1, 0);

        // RTPS with sf=1 (0x0180001 | 0x4A000000)
        let cycles = gte.execute(0x4A18_0001);
        assert_eq!(cycles, 15);
        assert_eq!(gte.read_data(19), 0x100); // SZ3 = 256
        // With H = SZ3 = 0x100, H/SZ3 ~ 1.0 (0x10000), so SX2 = 160 + 10 = 170, SY2 = 120 - 20 = 100.
        assert_eq!(gte.read_data(14), pack_i16_pair(170, 100));
        assert_eq!(gte.read_ctrl(31), 0);
    }

    #[test]
    fn nclip_computes_2d_cross_product_in_mac0() {
        let mut gte = Gte::new();
        gte.write_data(12, pack_i16_pair(0, 0));
        gte.write_data(13, pack_i16_pair(10, 0));
        gte.write_data(14, pack_i16_pair(0, 20));
        gte.execute(0x4B40_0006); // NCLIP
        assert_eq!(gte.read_data(24) as i32, 200);
    }

    #[test]
    fn irgb_orgb_lzcs_lzcr_and_h_read_quirk_match_hardware() {
        let mut gte = Gte::new();
        // IRGB -> IR1..3 -> ORGB
        gte.write_data(28, 0x7FFF);
        assert_eq!(gte.read_data(9), 0x0F80);
        assert_eq!(gte.read_data(10), 0x0F80);
        assert_eq!(gte.read_data(11), 0x0F80);
        assert_eq!(gte.read_data(29), 0x7FFF);

        // LZCS / LZCR
        gte.write_data(30, 0x0000_000F);
        assert_eq!(gte.read_data(31), 28);
        gte.write_data(30, 0xFFFF_FFF0);
        assert_eq!(gte.read_data(31), 28);
        gte.write_data(30, 0);
        assert_eq!(gte.read_data(31), 32);

        // H sign-extension read quirk
        gte.write_ctrl(26, 0x8000);
        assert_eq!(gte.read_ctrl(26), 0xFFFF_8000);

        // SXYP pushes SXY FIFO
        gte.write_data(15, pack_i16_pair(1, 2));
        gte.write_data(15, pack_i16_pair(3, 4));
        gte.write_data(15, pack_i16_pair(5, 6));
        assert_eq!(gte.read_data(12), pack_i16_pair(1, 2));
        assert_eq!(gte.read_data(13), pack_i16_pair(3, 4));
        assert_eq!(gte.read_data(14), pack_i16_pair(5, 6));
    }

    // Verbatim copy of the original reference GTE implementation for bit-exact equivalence tests.
    const REF_MAC44_MAX: i64 = (1i64 << 43) - 1;
    const REF_MAC44_MIN: i64 = -(1i64 << 43);

    #[derive(Clone, Debug)]
    struct RefGte {
        v: [[i16; 3]; 3],
        rgbc: [u8; 4],
        otz: u16,
        ir: [i16; 4],
        sxy: [[i16; 2]; 3],
        sz: [u16; 4],
        rgb: [[u8; 4]; 3],
        res1: u32,
        mac: [i32; 4],
        lzcs: u32,
        lzcr: u32,
        rt: [[i16; 3]; 3],
        tr: [i32; 3],
        llm: [[i16; 3]; 3],
        bk: [i32; 3],
        lcm: [[i16; 3]; 3],
        fc: [i32; 3],
        ofx: i32,
        ofy: i32,
        h: u16,
        dqa: i16,
        dqb: i32,
        zsf3: i16,
        zsf4: i16,
        flag: u32,
    }

    forge_state::state_struct!(RefGte {
        v,
        rgbc,
        otz,
        ir,
        sxy,
        sz,
        rgb,
        res1,
        mac,
        lzcs,
        lzcr,
        rt,
        tr,
        llm,
        bk,
        lcm,
        fc,
        ofx,
        ofy,
        h,
        dqa,
        dqb,
        zsf3,
        zsf4,
        flag,
    });

    impl RefGte {
        fn new() -> Self {
            Self {
                v: [[0; 3]; 3],
                rgbc: [0; 4],
                otz: 0,
                ir: [0; 4],
                sxy: [[0; 2]; 3],
                sz: [0; 4],
                rgb: [[0; 4]; 3],
                res1: 0,
                mac: [0; 4],
                lzcs: 0,
                lzcr: 32,
                rt: [[0; 3]; 3],
                tr: [0; 3],
                llm: [[0; 3]; 3],
                bk: [0; 3],
                lcm: [[0; 3]; 3],
                fc: [0; 3],
                ofx: 0,
                ofy: 0,
                h: 0,
                dqa: 0,
                dqb: 0,
                zsf3: 0,
                zsf4: 0,
                flag: 0,
            }
        }

        fn read_data(&self, reg: u8) -> u32 {
            match reg & 31 {
                0 => pack_i16_pair(self.v[0][0], self.v[0][1]),
                1 => self.v[0][2] as i32 as u32,
                2 => pack_i16_pair(self.v[1][0], self.v[1][1]),
                3 => self.v[1][2] as i32 as u32,
                4 => pack_i16_pair(self.v[2][0], self.v[2][1]),
                5 => self.v[2][2] as i32 as u32,
                6 => u32::from_le_bytes(self.rgbc),
                7 => u32::from(self.otz),
                8 => self.ir[0] as i32 as u32,
                9 => self.ir[1] as i32 as u32,
                10 => self.ir[2] as i32 as u32,
                11 => self.ir[3] as i32 as u32,
                12 => pack_i16_pair(self.sxy[0][0], self.sxy[0][1]),
                13 => pack_i16_pair(self.sxy[1][0], self.sxy[1][1]),
                14 | 15 => pack_i16_pair(self.sxy[2][0], self.sxy[2][1]),
                16 => u32::from(self.sz[0]),
                17 => u32::from(self.sz[1]),
                18 => u32::from(self.sz[2]),
                19 => u32::from(self.sz[3]),
                20 => u32::from_le_bytes(self.rgb[0]),
                21 => u32::from_le_bytes(self.rgb[1]),
                22 => u32::from_le_bytes(self.rgb[2]),
                23 => self.res1,
                24 => self.mac[0] as u32,
                25 => self.mac[1] as u32,
                26 => self.mac[2] as u32,
                27 => self.mac[3] as u32,
                28 | 29 => {
                    let r = (self.ir[1] >> 7).clamp(0, 0x1F) as u32;
                    let g = (self.ir[2] >> 7).clamp(0, 0x1F) as u32;
                    let b = (self.ir[3] >> 7).clamp(0, 0x1F) as u32;
                    r | (g << 5) | (b << 10)
                }
                30 => self.lzcs,
                31 => self.lzcr,
                _ => unreachable!(),
            }
        }

        fn write_data(&mut self, reg: u8, value: u32) {
            match reg & 31 {
                0 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.v[0][0] = x;
                    self.v[0][1] = y;
                }
                1 => self.v[0][2] = value as i16,
                2 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.v[1][0] = x;
                    self.v[1][1] = y;
                }
                3 => self.v[1][2] = value as i16,
                4 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.v[2][0] = x;
                    self.v[2][1] = y;
                }
                5 => self.v[2][2] = value as i16,
                6 => self.rgbc = value.to_le_bytes(),
                7 => self.otz = value as u16,
                8 => self.ir[0] = value as i16,
                9 => self.ir[1] = value as i16,
                10 => self.ir[2] = value as i16,
                11 => self.ir[3] = value as i16,
                12 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.sxy[0] = [x, y];
                }
                13 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.sxy[1] = [x, y];
                }
                14 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.sxy[2] = [x, y];
                }
                15 => {
                    let (x, y) = unpack_i16_pair(value);
                    self.push_sxy(x, y);
                }
                16 => self.sz[0] = value as u16,
                17 => self.sz[1] = value as u16,
                18 => self.sz[2] = value as u16,
                19 => self.sz[3] = value as u16,
                20 => self.rgb[0] = value.to_le_bytes(),
                21 => self.rgb[1] = value.to_le_bytes(),
                22 => self.rgb[2] = value.to_le_bytes(),
                23 => self.res1 = value,
                24 => self.mac[0] = value as i32,
                25 => self.mac[1] = value as i32,
                26 => self.mac[2] = value as i32,
                27 => self.mac[3] = value as i32,
                28 => {
                    self.ir[1] = ((value & 0x1F) << 7) as i16;
                    self.ir[2] = (((value >> 5) & 0x1F) << 7) as i16;
                    self.ir[3] = (((value >> 10) & 0x1F) << 7) as i16;
                }
                29 | 31 => {}
                30 => {
                    self.lzcs = value;
                    self.lzcr = if (value as i32) < 0 {
                        value.leading_ones()
                    } else {
                        value.leading_zeros()
                    };
                }
                _ => unreachable!(),
            }
        }

        fn read_ctrl(&self, reg: u8) -> u32 {
            match reg & 31 {
                0 => pack_i16_pair(self.rt[0][0], self.rt[0][1]),
                1 => pack_i16_pair(self.rt[0][2], self.rt[1][0]),
                2 => pack_i16_pair(self.rt[1][1], self.rt[1][2]),
                3 => pack_i16_pair(self.rt[2][0], self.rt[2][1]),
                4 => self.rt[2][2] as i32 as u32,
                5 => self.tr[0] as u32,
                6 => self.tr[1] as u32,
                7 => self.tr[2] as u32,
                8 => pack_i16_pair(self.llm[0][0], self.llm[0][1]),
                9 => pack_i16_pair(self.llm[0][2], self.llm[1][0]),
                10 => pack_i16_pair(self.llm[1][1], self.llm[1][2]),
                11 => pack_i16_pair(self.llm[2][0], self.llm[2][1]),
                12 => self.llm[2][2] as i32 as u32,
                13 => self.bk[0] as u32,
                14 => self.bk[1] as u32,
                15 => self.bk[2] as u32,
                16 => pack_i16_pair(self.lcm[0][0], self.lcm[0][1]),
                17 => pack_i16_pair(self.lcm[0][2], self.lcm[1][0]),
                18 => pack_i16_pair(self.lcm[1][1], self.lcm[1][2]),
                19 => pack_i16_pair(self.lcm[2][0], self.lcm[2][1]),
                20 => self.lcm[2][2] as i32 as u32,
                21 => self.fc[0] as u32,
                22 => self.fc[1] as u32,
                23 => self.fc[2] as u32,
                24 => self.ofx as u32,
                25 => self.ofy as u32,
                26 => (self.h as i16) as i32 as u32,
                27 => self.dqa as i32 as u32,
                28 => self.dqb as u32,
                29 => self.zsf3 as i32 as u32,
                30 => self.zsf4 as i32 as u32,
                31 => self.flag,
                _ => unreachable!(),
            }
        }

        fn write_ctrl(&mut self, reg: u8, value: u32) {
            match reg & 31 {
                0 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.rt[0][0] = a;
                    self.rt[0][1] = b;
                }
                1 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.rt[0][2] = a;
                    self.rt[1][0] = b;
                }
                2 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.rt[1][1] = a;
                    self.rt[1][2] = b;
                }
                3 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.rt[2][0] = a;
                    self.rt[2][1] = b;
                }
                4 => self.rt[2][2] = value as i16,
                5 => self.tr[0] = value as i32,
                6 => self.tr[1] = value as i32,
                7 => self.tr[2] = value as i32,
                8 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.llm[0][0] = a;
                    self.llm[0][1] = b;
                }
                9 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.llm[0][2] = a;
                    self.llm[1][0] = b;
                }
                10 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.llm[1][1] = a;
                    self.llm[1][2] = b;
                }
                11 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.llm[2][0] = a;
                    self.llm[2][1] = b;
                }
                12 => self.llm[2][2] = value as i16,
                13 => self.bk[0] = value as i32,
                14 => self.bk[1] = value as i32,
                15 => self.bk[2] = value as i32,
                16 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.lcm[0][0] = a;
                    self.lcm[0][1] = b;
                }
                17 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.lcm[0][2] = a;
                    self.lcm[1][0] = b;
                }
                18 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.lcm[1][1] = a;
                    self.lcm[1][2] = b;
                }
                19 => {
                    let (a, b) = unpack_i16_pair(value);
                    self.lcm[2][0] = a;
                    self.lcm[2][1] = b;
                }
                20 => self.lcm[2][2] = value as i16,
                21 => self.fc[0] = value as i32,
                22 => self.fc[1] = value as i32,
                23 => self.fc[2] = value as i32,
                24 => self.ofx = value as i32,
                25 => self.ofy = value as i32,
                26 => self.h = value as u16,
                27 => self.dqa = value as i16,
                28 => self.dqb = value as i32,
                29 => self.zsf3 = value as i16,
                30 => self.zsf4 = value as i16,
                31 => {
                    self.flag = value & 0x7FFF_F000;
                    self.update_flag_bit31();
                }
                _ => unreachable!(),
            }
        }

        fn execute(&mut self, opcode: u32) -> u32 {
            let sf = if (opcode & (1 << 19)) != 0 { 12u32 } else { 0u32 };
            let lm = (opcode & (1 << 10)) != 0;
            let cmd = opcode & 0x3F;

            self.flag = 0;

            let cycles = match cmd {
                0x01 => {
                    self.rtps_single(0, sf, lm, true);
                    15
                }
                0x06 => {
                    self.nclip();
                    8
                }
                0x0C => {
                    self.op(sf, lm);
                    6
                }
                0x10 => {
                    self.dpcs(sf, lm, false);
                    8
                }
                0x11 => {
                    self.intpl(sf, lm);
                    8
                }
                0x12 => {
                    let mx = ((opcode >> 17) & 3) as u8;
                    let v = ((opcode >> 15) & 3) as u8;
                    let cv = ((opcode >> 13) & 3) as u8;
                    self.mvmva(sf, mx, v, cv, lm);
                    8
                }
                0x13 => {
                    self.ncds_single(0, sf, lm);
                    19
                }
                0x14 => {
                    self.cdp(sf, lm);
                    13
                }
                0x16 => {
                    self.ncds_single(0, sf, lm);
                    self.ncds_single(1, sf, lm);
                    self.ncds_single(2, sf, lm);
                    44
                }
                0x1B => {
                    self.nccs_single(0, sf, lm);
                    17
                }
                0x1C => {
                    self.cc(sf, lm);
                    11
                }
                0x1E => {
                    self.ncs_single(0, sf, lm);
                    14
                }
                0x20 => {
                    self.ncs_single(0, sf, lm);
                    self.ncs_single(1, sf, lm);
                    self.ncs_single(2, sf, lm);
                    30
                }
                0x28 => {
                    self.sqr(sf, lm);
                    5
                }
                0x29 => {
                    self.dcpl(sf, lm);
                    8
                }
                0x2A => {
                    self.dpcs(sf, lm, true);
                    self.dpcs(sf, lm, true);
                    self.dpcs(sf, lm, true);
                    17
                }
                0x2D => {
                    self.avsz3();
                    5
                }
                0x2E => {
                    self.avsz4();
                    6
                }
                0x30 => {
                    self.rtps_single(0, sf, lm, false);
                    self.rtps_single(1, sf, lm, false);
                    self.rtps_single(2, sf, lm, true);
                    23
                }
                0x3D => {
                    self.gpf(sf, lm);
                    5
                }
                0x3E => {
                    self.gpl(sf, lm);
                    5
                }
                0x3F => {
                    self.nccs_single(0, sf, lm);
                    self.nccs_single(1, sf, lm);
                    self.nccs_single(2, sf, lm);
                    39
                }
                _ => 1,
            };

            self.update_flag_bit31();
            cycles
        }

        fn update_flag_bit31(&mut self) {
            if (self.flag & FLAG_ERROR_MASK) != 0 {
                self.flag |= 1 << 31;
            }
        }

        fn check_mac123(&mut self, idx: usize, val: i64) -> i64 {
            if val > REF_MAC44_MAX {
                self.flag |= 1 << (30 - idx);
            } else if val < REF_MAC44_MIN {
                self.flag |= 1 << (27 - idx);
            }
            (val << 20) >> 20
        }

        fn set_mac0(&mut self, val: i64) -> i64 {
            if val > i64::from(i32::MAX) {
                self.flag |= 1 << 16;
            } else if val < i64::from(i32::MIN) {
                self.flag |= 1 << 15;
            }
            self.mac[0] = val as i32;
            val
        }

        fn set_mac123(&mut self, idx: usize, val: i64, sf: u32) -> i64 {
            let wrapped = self.check_mac123(idx, val);
            let mac = (wrapped >> sf) as i32;
            self.mac[idx + 1] = mac;
            i64::from(mac)
        }

        fn set_ir123(&mut self, idx: usize, val: i64, lm: bool) {
            let min = if lm { 0 } else { -0x8000 };
            let clamped = if val < min {
                self.flag |= 1 << (24 - idx);
                min
            } else if val > 0x7FFF {
                self.flag |= 1 << (24 - idx);
                0x7FFF
            } else {
                val
            };
            self.ir[idx + 1] = clamped as i16;
        }

        fn set_ir0(&mut self, val: i64) {
            let clamped = if val < 0 {
                self.flag |= 1 << 12;
                0
            } else if val > 0x1000 {
                self.flag |= 1 << 12;
                0x1000
            } else {
                val
            };
            self.ir[0] = clamped as i16;
        }

        fn clamp_u16_z(&mut self, val: i64) -> u16 {
            if val < 0 {
                self.flag |= 1 << 18;
                0
            } else if val > 0xFFFF {
                self.flag |= 1 << 18;
                0xFFFF
            } else {
                val as u16
            }
        }

        fn push_sz(&mut self, val: i64) -> u16 {
            let clamped = self.clamp_u16_z(val);
            self.sz[0] = self.sz[1];
            self.sz[1] = self.sz[2];
            self.sz[2] = self.sz[3];
            self.sz[3] = clamped;
            clamped
        }

        fn push_sxy_clamped(&mut self, sx: i64, sy: i64) {
            let cx = if sx < -0x400 {
                self.flag |= 1 << 14;
                -0x400
            } else if sx > 0x3FF {
                self.flag |= 1 << 14;
                0x3FF
            } else {
                sx as i16
            };
            let cy = if sy < -0x400 {
                self.flag |= 1 << 13;
                -0x400
            } else if sy > 0x3FF {
                self.flag |= 1 << 13;
                0x3FF
            } else {
                sy as i16
            };
            self.push_sxy(cx, cy);
        }

        fn push_sxy(&mut self, sx: i16, sy: i16) {
            self.sxy[0] = self.sxy[1];
            self.sxy[1] = self.sxy[2];
            self.sxy[2] = [sx, sy];
        }

        fn push_color_from_mac(&mut self) {
            let r = self.clamp_color(0, i64::from(self.mac[1]) >> 4);
            let g = self.clamp_color(1, i64::from(self.mac[2]) >> 4);
            let b = self.clamp_color(2, i64::from(self.mac[3]) >> 4);
            self.rgb[0] = self.rgb[1];
            self.rgb[1] = self.rgb[2];
            self.rgb[2] = [r, g, b, self.rgbc[3]];
        }

        fn clamp_color(&mut self, idx: usize, val: i64) -> u8 {
            if val < 0 {
                self.flag |= 1 << (21 - idx);
                0
            } else if val > 0xFF {
                self.flag |= 1 << (21 - idx);
                0xFF
            } else {
                val as u8
            }
        }

        fn unr_divide(&mut self, h: u16, sz3: u16) -> u32 {
            let h32 = u32::from(h);
            let z32 = u32::from(sz3);
            if h32 < z32 * 2 {
                let z = sz3.leading_zeros();
                let n = u64::from(h32 << z);
                let mut d = u64::from(z32 << z);
                let idx = ((d - 0x7FC0) >> 7) as usize;
                let u = u64::from(UNR_TABLE[idx]) + 0x101;
                d = (0x200_0080u64.wrapping_sub(d * u)) >> 8;
                d = (0x000_0080u64 + (d * u)) >> 8;
                let res = ((n * d) + 0x8000) >> 16;
                res.min(0x1_FFFF) as u32
            } else {
                self.flag |= 1 << 17;
                0x1_FFFF
            }
        }

        fn mac_row(&mut self, idx: usize, tx: i32, m: [i16; 3], v: [i16; 3]) -> i64 {
            let mut acc = (i64::from(tx)) << 12;
            acc = self.check_mac123(idx, acc + i64::from(m[0]) * i64::from(v[0]));
            acc = self.check_mac123(idx, acc + i64::from(m[1]) * i64::from(v[1]));
            self.check_mac123(idx, acc + i64::from(m[2]) * i64::from(v[2]))
        }

        fn interpolate_far_color(&mut self, sf: u32, lm: bool) {
            let ir0 = i64::from(self.ir[0]);
            for i in 0..3 {
                let base = i64::from(self.mac[i + 1]);
                let fc = i64::from(self.fc[i]) << 12;
                let diff = self.set_mac123(i, fc - base, sf);
                self.set_ir123(i, diff, false);
                let res = self.set_mac123(i, i64::from(self.ir[i + 1]) * ir0 + base, sf);
                self.set_ir123(i, res, lm);
            }
        }

        fn rtps_single(&mut self, v_idx: usize, sf: u32, lm: bool, calc_dq: bool) {
            let v = self.v[v_idx];
            let mut raw_z = 0i64;
            for i in 0..3 {
                let raw = self.mac_row(i, self.tr[i], self.rt[i], v);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                if i < 2 {
                    self.set_ir123(i, i64::from(mac), lm);
                } else {
                    raw_z = raw;
                    let flag_val = raw >> 12;
                    if !(-0x8000..=0x7FFF).contains(&flag_val) {
                        self.flag |= 1 << 22;
                    }
                    let min = if lm { 0 } else { -0x8000 };
                    self.ir[3] = i64::from(mac).clamp(min, 0x7FFF) as i16;
                }
            }

            let sz3 = self.push_sz(raw_z >> 12);
            let div = i64::from(self.unr_divide(self.h, sz3));

            let sx_mac = self.set_mac0(div * i64::from(self.ir[1]) + i64::from(self.ofx));
            let sy_mac = self.set_mac0(div * i64::from(self.ir[2]) + i64::from(self.ofy));
            self.push_sxy_clamped(sx_mac >> 16, sy_mac >> 16);

            if calc_dq {
                let dq_mac = self.set_mac0(div * i64::from(self.dqa) + i64::from(self.dqb));
                self.set_ir0(dq_mac >> 12);
            }
        }

        fn nclip(&mut self) {
            let sx0 = i64::from(self.sxy[0][0]);
            let sy0 = i64::from(self.sxy[0][1]);
            let sx1 = i64::from(self.sxy[1][0]);
            let sy1 = i64::from(self.sxy[1][1]);
            let sx2 = i64::from(self.sxy[2][0]);
            let sy2 = i64::from(self.sxy[2][1]);
            let val = sx0 * sy1 + sx1 * sy2 + sx2 * sy0 - sx0 * sy2 - sx1 * sy0 - sx2 * sy1;
            self.set_mac0(val);
        }

        fn avsz3(&mut self) {
            let sum = i64::from(self.sz[1]) + i64::from(self.sz[2]) + i64::from(self.sz[3]);
            let mac0 = self.set_mac0(i64::from(self.zsf3) * sum);
            self.otz = self.clamp_u16_z(mac0 >> 12);
        }

        fn avsz4(&mut self) {
            let sum = i64::from(self.sz[0])
                + i64::from(self.sz[1])
                + i64::from(self.sz[2])
                + i64::from(self.sz[3]);
            let mac0 = self.set_mac0(i64::from(self.zsf4) * sum);
            self.otz = self.clamp_u16_z(mac0 >> 12);
        }

        fn mvmva(&mut self, sf: u32, mx: u8, v_sel: u8, cv: u8, lm: bool) {
            let matrix: [[i16; 3]; 3] = match mx {
                0 => self.rt,
                1 => self.llm,
                2 => self.lcm,
                _ => {
                    let r16 = (i16::from(self.rgbc[0])) << 4;
                    [
                        [-r16, r16, self.ir[0]],
                        [self.rt[0][2], self.rt[0][2], self.rt[0][2]],
                        [self.rt[1][1], self.rt[1][1], self.rt[1][1]],
                    ]
                }
            };

            let vec: [i16; 3] = match v_sel {
                0 => self.v[0],
                1 => self.v[1],
                2 => self.v[2],
                _ => [self.ir[1], self.ir[2], self.ir[3]],
            };

            if cv == 2 {
                for i in 0..3 {
                    let first = self.check_mac123(
                        i,
                        (i64::from(self.fc[i]) << 12) + i64::from(matrix[i][0]) * i64::from(vec[0]),
                    );
                    let first_shifted = first >> sf;
                    if !(-0x8000..=0x7FFF).contains(&first_shifted) {
                        self.flag |= 1 << (24 - i);
                    }

                    let tail = self.check_mac123(
                        i,
                        i64::from(matrix[i][1]) * i64::from(vec[1])
                            + i64::from(matrix[i][2]) * i64::from(vec[2]),
                    );
                    let mac = (tail >> sf) as i32;
                    self.mac[i + 1] = mac;
                    self.set_ir123(i, i64::from(mac), lm);
                }
                return;
            }

            let tx = match cv {
                0 => self.tr,
                1 => self.bk,
                _ => [0, 0, 0],
            };

            for i in 0..3 {
                let raw = self.mac_row(i, tx[i], matrix[i], vec);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
        }

        fn op(&mut self, sf: u32, lm: bool) {
            let d1 = i64::from(self.rt[0][0]);
            let d2 = i64::from(self.rt[1][1]);
            let d3 = i64::from(self.rt[2][2]);
            let ir1 = i64::from(self.ir[1]);
            let ir2 = i64::from(self.ir[2]);
            let ir3 = i64::from(self.ir[3]);

            let m1 = self.set_mac123(0, ir3 * d2 - ir2 * d3, sf);
            let m2 = self.set_mac123(1, ir1 * d3 - ir3 * d1, sf);
            let m3 = self.set_mac123(2, ir2 * d1 - ir1 * d2, sf);
            self.set_ir123(0, m1, lm);
            self.set_ir123(1, m2, lm);
            self.set_ir123(2, m3, lm);
        }

        fn sqr(&mut self, sf: u32, lm: bool) {
            for i in 0..3 {
                let v = i64::from(self.ir[i + 1]);
                let res = self.set_mac123(i, v * v, sf);
                self.set_ir123(i, res, lm);
            }
        }

        fn dpcs(&mut self, sf: u32, lm: bool, use_fifo: bool) {
            let src = if use_fifo { self.rgb[0] } else { self.rgbc };
            for i in 0..3 {
                self.mac[i + 1] = i32::from(src[i]) << 16;
            }
            self.interpolate_far_color(sf, lm);
            self.push_color_from_mac();
        }

        fn intpl(&mut self, sf: u32, lm: bool) {
            for i in 0..3 {
                self.mac[i + 1] = i32::from(self.ir[i + 1]) << 12;
            }
            self.interpolate_far_color(sf, lm);
            self.push_color_from_mac();
        }

        fn dcpl(&mut self, sf: u32, lm: bool) {
            for i in 0..3 {
                let prod = (i64::from(self.rgbc[i]) * i64::from(self.ir[i + 1])) << 4;
                self.set_mac123(i, prod, 0);
            }
            self.interpolate_far_color(sf, lm);
            self.push_color_from_mac();
        }

        fn ncs_single(&mut self, v_idx: usize, sf: u32, lm: bool) {
            let v = self.v[v_idx];
            for i in 0..3 {
                let raw = self.mac_row(i, 0, self.llm[i], v);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
            for i in 0..3 {
                let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            self.push_color_from_mac();
        }

        fn nccs_single(&mut self, v_idx: usize, sf: u32, lm: bool) {
            let v = self.v[v_idx];
            for i in 0..3 {
                let raw = self.mac_row(i, 0, self.llm[i], v);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            self.cc(sf, lm);
        }

        fn ncds_single(&mut self, v_idx: usize, sf: u32, lm: bool) {
            let v = self.v[v_idx];
            for i in 0..3 {
                let raw = self.mac_row(i, 0, self.llm[i], v);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            self.cdp(sf, lm);
        }

        fn cc(&mut self, sf: u32, lm: bool) {
            let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
            for i in 0..3 {
                let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            for i in 0..3 {
                let prod = (i64::from(self.rgbc[i]) * i64::from(self.ir[i + 1])) << 4;
                let mac = self.set_mac123(i, prod, sf);
                self.set_ir123(i, mac, lm);
            }
            self.push_color_from_mac();
        }

        fn cdp(&mut self, sf: u32, lm: bool) {
            let ir_vec = [self.ir[1], self.ir[2], self.ir[3]];
            for i in 0..3 {
                let raw = self.mac_row(i, self.bk[i], self.lcm[i], ir_vec);
                let mac = (raw >> sf) as i32;
                self.mac[i + 1] = mac;
                self.set_ir123(i, i64::from(mac), lm);
            }
            for i in 0..3 {
                let prod = (i64::from(self.rgbc[i]) * i64::from(self.ir[i + 1])) << 4;
                self.set_mac123(i, prod, 0);
            }
            self.interpolate_far_color(sf, lm);
            self.push_color_from_mac();
        }

        fn gpf(&mut self, sf: u32, lm: bool) {
            let ir0 = i64::from(self.ir[0]);
            for i in 0..3 {
                let res = self.set_mac123(i, i64::from(self.ir[i + 1]) * ir0, sf);
                self.set_ir123(i, res, lm);
            }
            self.push_color_from_mac();
        }

        fn gpl(&mut self, sf: u32, lm: bool) {
            let ir0 = i64::from(self.ir[0]);
            for i in 0..3 {
                let base = i64::from(self.mac[i + 1]) << sf;
                let res = self.set_mac123(i, i64::from(self.ir[i + 1]) * ir0 + base, sf);
                self.set_ir123(i, res, lm);
            }
            self.push_color_from_mac();
        }
    }

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_u32(&mut self) -> u32 {
            self.next() as u32
        }
    }

    fn save_bytes<T: forge_state::Stateful>(v: &mut T) -> Vec<u8> {
        let mut io = forge_state::StateIo::save();
        v.state(&mut io);
        io.into_bytes()
    }

    fn assert_gte_eq(opt: &mut Gte, ref_g: &mut RefGte, context: &str) {
        for r in 0..32u8 {
            assert_eq!(opt.read_data(r), ref_g.read_data(r), "{context}: data reg {r} mismatch");
            assert_eq!(opt.read_ctrl(r), ref_g.read_ctrl(r), "{context}: ctrl reg {r} mismatch");
        }
        assert_eq!(save_bytes(opt), save_bytes(ref_g), "{context}: savestate mismatch");
    }

    #[test]
    fn unr_divide_matches_reference_exhaustively_for_all_sz3() {
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);
        let mut opt = Gte::new();
        let mut ref_g = RefGte::new();

        for sz3 in 0..=u16::MAX {
            let z2 = u32::from(sz3) * 2;
            let candidates = [
                0u16,
                1,
                sz3,
                z2.saturating_sub(1).min(0xFFFF) as u16,
                z2.min(0xFFFF) as u16,
                0xFE3F,
                0xFFFF,
                rng.next_u32() as u16,
            ];
            for h in candidates {
                opt.flag = 0;
                ref_g.flag = 0;
                let a = opt.unr_divide(h, sz3);
                let b = ref_g.unr_divide(h, sz3);
                assert_eq!(a, b, "unr_divide({h:#x}, {sz3:#x}) result mismatch");
                assert_eq!(opt.flag, ref_g.flag, "unr_divide({h:#x}, {sz3:#x}) flag mismatch");
            }
        }
    }

    #[test]
    fn gte_all_commands_and_edge_overflows_match_reference() {
        let mut rng = XorShift64(0xC0FF_EE12_3456_789A);
        let mut opt = Gte::new();
        let mut ref_g = RefGte::new();

        const CMDS: [u32; 23] = [
            0x01, 0x06, 0x0C, 0x10, 0x11, 0x12, 0x13, 0x14, 0x16, 0x1B, 0x1C, 0x1E, 0x20, 0x28,
            0x29, 0x2A, 0x2D, 0x2E, 0x30, 0x3D, 0x3E, 0x3F, 0x00,
        ];

        const EXTREME_I32: [u32; 12] = [
            0,
            1,
            0xFFFF_FFFF,
            0x7FFF_FFFF,
            0x8000_0000,
            0x7FF3_FFFF,
            0x7FF4_0000,
            (-0x7FF4_0000i32) as u32,
            (-0x7FF4_0001i32) as u32,
            0x7FFF_0000,
            0x8000_8000,
            0x0001_0000,
        ];

        let mut seen_flags = 0u32;

        // Pass 1: randomized registers across all commands and (sf, lm) modes.
        for iter in 0..400u32 {
            let extreme = (iter & 3) == 0;
            for r in 0..32u8 {
                let val = if extreme {
                    EXTREME_I32[rng.next() as usize % EXTREME_I32.len()]
                } else {
                    rng.next_u32()
                };
                opt.write_data(r, val);
                ref_g.write_data(r, val);
            }
            for r in 0..32u8 {
                let val = if extreme {
                    EXTREME_I32[rng.next() as usize % EXTREME_I32.len()]
                } else {
                    rng.next_u32()
                };
                opt.write_ctrl(r, val);
                ref_g.write_ctrl(r, val);
            }
            assert_gte_eq(&mut opt, &mut ref_g, "after reg writes");

            let cmd = CMDS[iter as usize % CMDS.len()];
            let sf_bit = ((iter >> 1) & 1) << 19;
            let lm_bit = ((iter >> 2) & 1) << 10;
            let extra = if cmd == 0x12 { (rng.next_u32() & 0x3F) << 13 } else { 0 };
            let opcode = 0x4A00_0000 | sf_bit | lm_bit | extra | cmd;

            let c_opt = opt.execute(opcode);
            let c_ref = ref_g.execute(opcode);
            assert_eq!(c_opt, c_ref, "opcode {opcode:#010x}: cycle count mismatch");
            seen_flags |= opt.read_ctrl(31);
            assert_gte_eq(&mut opt, &mut ref_g, "after execute");
        }

        // Pass 2: exhaustive MVMVA (mx, v, cv, sf, lm) combinations with extreme TR/BK/FC values.
        for mx in 0..4u32 {
            for v_sel in 0..4u32 {
                for cv in 0..4u32 {
                    for sf_bit in [0u32, 1 << 19] {
                        for lm_bit in [0u32, 1 << 10] {
                            for r in 0..32u8 {
                                let v = if (rng.next() & 1) == 0 {
                                    EXTREME_I32[rng.next() as usize % EXTREME_I32.len()]
                                } else {
                                    rng.next_u32()
                                };
                                opt.write_data(r, v);
                                ref_g.write_data(r, v);
                                let c = if (rng.next() & 1) == 0 {
                                    EXTREME_I32[rng.next() as usize % EXTREME_I32.len()]
                                } else {
                                    rng.next_u32()
                                };
                                opt.write_ctrl(r, c);
                                ref_g.write_ctrl(r, c);
                            }
                            let opcode = 0x4A00_0000
                                | sf_bit
                                | lm_bit
                                | (mx << 17)
                                | (v_sel << 15)
                                | (cv << 13)
                                | 0x12;
                            assert_eq!(opt.execute(opcode), ref_g.execute(opcode));
                            seen_flags |= opt.read_ctrl(31);
                            assert_gte_eq(&mut opt, &mut ref_g, "exhaustive mvmva");
                        }
                    }
                }
            }
        }

        // Verify that our randomized + extreme suite actually exercised every single hardware FLAG bit.
        assert_eq!(
            seen_flags, 0xFFFF_F000,
            "expected all GTE FLAG bits (31..=12) to be exercised, got {seen_flags:#010x}"
        );
    }
}
