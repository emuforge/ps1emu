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

/// 44-bit signed maximum (`+2^43 - 1`).
const MAC44_MAX: i64 = (1i64 << 43) - 1;
/// 44-bit signed minimum (`-2^43`).
const MAC44_MIN: i64 = -(1i64 << 43);

/// `FLAG` bit mask that drives bit 31 (bits 30..=23 and 18..=13).
const FLAG_ERROR_MASK: u32 = 0x7F87_E000;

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
    if (val as i32) < 0 { val.leading_ones() } else { val.leading_zeros() }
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

    #[inline(always)]
    fn update_flag_bit31(&mut self) {
        if (self.flag & FLAG_ERROR_MASK) != 0 {
            self.flag |= 1 << 31;
        }
    }

    /// Check 44-bit signed overflow on `MAC1..=MAC3` (`idx` in `0..3`) and sign-extend wrap to 44 bits.
    #[inline(always)]
    fn check_mac123(&mut self, idx: usize, val: i64) -> i64 {
        if val > MAC44_MAX {
            self.flag |= 1 << (30 - idx);
        } else if val < MAC44_MIN {
            self.flag |= 1 << (27 - idx);
        }
        (val << 20) >> 20
    }

    /// Check 32-bit signed overflow on `MAC0` and store `MAC0`.
    #[inline(always)]
    fn set_mac0(&mut self, val: i64) -> i64 {
        if val > i64::from(i32::MAX) {
            self.flag |= 1 << 16;
        } else if val < i64::from(i32::MIN) {
            self.flag |= 1 << 15;
        }
        self.mac[0] = val as i32;
        val
    }

    /// Store `MAC1..=MAC3` (`idx` in `0..3`) after 44-bit check and shift `sf`.
    /// Returns the stored 32-bit signed `MAC` value (which feeds `IR` clamping).
    #[inline(always)]
    fn set_mac123(&mut self, idx: usize, val: i64, sf: u32) -> i64 {
        let wrapped = self.check_mac123(idx, val);
        let mac = (wrapped >> sf) as i32;
        self.mac[idx + 1] = mac;
        i64::from(mac)
    }

    /// Saturate and store `IR1..=IR3` (`idx` in `0..3`).
    #[inline(always)]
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

    /// Saturate and store `IR0` to `0..=0x1000`.
    #[inline(always)]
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

    /// Saturate to `0..=0xFFFF` with `FLAG.18` (used for `SZ3` and `OTZ`).
    #[inline(always)]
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

    /// Push a screen Z value into `SZ0..=SZ3`.
    #[inline(always)]
    fn push_sz(&mut self, val: i64) -> u16 {
        let clamped = self.clamp_u16_z(val);
        self.sz[0] = self.sz[1];
        self.sz[1] = self.sz[2];
        self.sz[2] = self.sz[3];
        self.sz[3] = clamped;
        clamped
    }

    /// Saturate and push screen XY coordinates into `SXY0..=SXY2`.
    #[inline(always)]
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

    #[inline(always)]
    fn push_sxy(&mut self, sx: i16, sy: i16) {
        self.sxy[0] = self.sxy[1];
        self.sxy[1] = self.sxy[2];
        self.sxy[2] = [sx, sy];
    }

    /// Push `[MAC1 >> 4, MAC2 >> 4, MAC3 >> 4, RGBC.CODE]` into `RGB0..=RGB2`.
    #[inline(always)]
    fn push_color_from_mac(&mut self) {
        let r = self.clamp_color(0, i64::from(self.mac[1]) >> 4);
        let g = self.clamp_color(1, i64::from(self.mac[2]) >> 4);
        let b = self.clamp_color(2, i64::from(self.mac[3]) >> 4);
        self.rgb[0] = self.rgb[1];
        self.rgb[1] = self.rgb[2];
        self.rgb[2] = [r, g, b, self.rgbc[3]];
    }

    #[inline(always)]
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

    /// GTE Unsigned Newton-Raphson division `H / SZ3` returning a 17-bit result (`0..=0x1FFFF`).
    #[inline]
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

    /// Compute one row `tx * 0x1000 + m[0]*v[0] + m[1]*v[1] + m[2]*v[2]` with
    /// per-addition 44-bit MAC overflow checks.
    #[inline(always)]
    fn mac_row(&mut self, idx: usize, tx: i32, m: [i16; 3], v: [i16; 3]) -> i64 {
        let mut acc = (i64::from(tx)) << 12;
        acc = self.check_mac123(idx, acc + i64::from(m[0]) * i64::from(v[0]));
        acc = self.check_mac123(idx, acc + i64::from(m[1]) * i64::from(v[1]));
        self.check_mac123(idx, acc + i64::from(m[2]) * i64::from(v[2]))
    }

    /// Interpolate `[MAC1..3]` toward Far Color: `MAC + (FC - MAC) * IR0` followed by `>> sf`.
    #[inline]
    fn interpolate_far_color(&mut self, sf: u32, lm: bool) {
        let ir0 = i64::from(self.ir[0]);
        for i in 0..3 {
            let base = i64::from(self.mac[i + 1]);
            let fc = i64::from(self.fc[i]) << 12;
            let diff = self.set_mac123(i, fc - base, sf);
            // Intermediate IR = (FC - MAC) always uses lm = 0.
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
                // Hardware quirk for RTPS/RTPT IR3: FLAG.22 checks (raw >> 12) with lm = 0,
                // while stored IR3 clamps `MAC3` with the opcode's `lm` bit.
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
                // Hardware bug for mx=3: garbage matrix built from RGBC.R, IR0, RT13, RT22.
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
            // Hardware bug for cv=2 (Far Color): first term (FC*0x1000 + m[0]*v[0])
            // updates MAC/IR overflow flags (lm=0) and is then discarded; final MAC/IR
            // equals (m[1]*v[1] + m[2]*v[2]) >> sf.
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
}
