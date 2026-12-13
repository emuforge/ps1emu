//! CD-ROM XA-ADPCM audio decoder and 37.8/18.9 kHz to 44.1 kHz zig-zag resampler.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), CDROM XA Audio
//! ADPCM Compression and 25-point Zigzag Interpolation.

/// Published XA-ADPCM positive predictor weights (4 filters, scaled by 64).
const XA_POS_FILTER: [i32; 4] = [0, 60, 115, 98];
/// Published XA-ADPCM negative predictor weights (4 filters, scaled by 64).
const XA_NEG_FILTER: [i32; 4] = [0, 0, -52, -55];

/// 7-phase x 29-tap zig-zag interpolation table converting 6 input samples at
/// 37,800 Hz into 7 output samples at 44,100 Hz (scaled by `0x8000`).
const ZIGZAG_TABLE: [[i32; 29]; 7] = [
    [
        0, 0, 0, 0, 0, -0x0002, 0x000A, -0x0022, 0x0041, -0x0054, 0x0034, 0x0009, -0x010A, 0x0400,
        -0x0A78, 0x234C, 0x6794, -0x1780, 0x0BCD, -0x0623, 0x0350, -0x016D, 0x006B, 0x000A,
        -0x0010, 0x0011, -0x0008, 0x0003, -0x0001,
    ],
    [
        0, 0, 0, -0x0002, 0, 0x0003, -0x0013, 0x003C, -0x004B, 0x00A2, -0x00E3, 0x0132, -0x0043,
        -0x0267, 0x0C9D, 0x74BB, -0x11B4, 0x09B8, -0x05BF, 0x0372, -0x01A8, 0x00A6, -0x001B,
        0x0005, 0x0006, -0x0008, 0x0003, -0x0001, 0,
    ],
    [
        0, 0, -0x0001, 0x0003, -0x0002, -0x0005, 0x001F, -0x004A, 0x00B3, -0x0192, 0x02B1, -0x039E,
        0x04F8, -0x05A6, 0x7939, -0x05A6, 0x04F8, -0x039E, 0x02B1, -0x0192, 0x00B3, -0x004A,
        0x001F, -0x0005, -0x0002, 0x0003, -0x0001, 0, 0,
    ],
    [
        0, -0x0001, 0x0003, -0x0008, 0x0006, 0x0005, -0x001B, 0x00A6, -0x01A8, 0x0372, -0x05BF,
        0x09B8, -0x11B4, 0x74BB, 0x0C9D, -0x0267, -0x0043, 0x0132, -0x00E3, 0x00A2, -0x004B,
        0x003C, -0x0013, 0x0003, 0, -0x0002, 0, 0, 0,
    ],
    [
        -0x0001, 0x0003, -0x0008, 0x0011, -0x0010, 0x000A, 0x006B, -0x016D, 0x0350, -0x0623,
        0x0BCD, -0x1780, 0x6794, 0x234C, -0x0A78, 0x0400, -0x010A, 0x0009, 0x0034, -0x0054, 0x0041,
        -0x0022, 0x000A, -0x0002, 0, 0, 0, 0, 0,
    ],
    [
        0x0002, -0x0008, 0x0010, -0x0023, 0x002B, 0x001A, -0x00EB, 0x027B, -0x0548, 0x0AFA,
        -0x16FA, 0x53E0, 0x3C07, -0x1249, 0x080E, -0x0347, 0x015B, -0x0044, -0x0017, 0x0046,
        -0x0023, 0x0011, -0x0005, 0, 0, 0, 0, 0, 0,
    ],
    [
        -0x0005, 0x0011, -0x0023, 0x0046, -0x0017, -0x0044, 0x015B, -0x0347, 0x080E, -0x1249,
        0x3C07, 0x53E0, -0x16FA, 0x0AFA, -0x0548, 0x027B, -0x00EB, 0x001A, 0x002B, -0x0023, 0x0010,
        -0x0008, 0x0002, 0, 0, 0, 0, 0, 0,
    ],
];

/// Stateful XA-ADPCM decoder and 6:7 polyphase resampler.
#[derive(Clone, Debug)]
pub(crate) struct XaDecoder {
    old: [i32; 2],
    older: [i32; 2],
    ring_l: [i16; 32],
    ring_r: [i16; 32],
    ring_pos: usize,
    sixstep: u8,
}

forge_state::state_struct!(XaDecoder { old, older, ring_l, ring_r, ring_pos, sixstep });

impl Default for XaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl XaDecoder {
    /// Create a freshly reset XA-ADPCM decoder.
    pub(crate) fn new() -> Self {
        Self {
            old: [0; 2],
            older: [0; 2],
            ring_l: [0; 32],
            ring_r: [0; 32],
            ring_pos: 0,
            sixstep: 6,
        }
    }

    /// Reset predictor history and resampling ring buffers (e.g. on seek or reset).
    pub(crate) fn reset(&mut self) {
        self.old = [0; 2];
        self.older = [0; 2];
        self.ring_l.fill(0);
        self.ring_r.fill(0);
        self.ring_pos = 0;
        self.sixstep = 6;
    }

    /// Decode a `0x900`-byte XA-ADPCM payload (18 groups of 128 bytes) according to
    /// `coding_info`, resample to 44,100 Hz, mix through `atv`, and append interleaved
    /// stereo `(L, R)` samples into `out`.
    pub(crate) fn decode_sector(
        &mut self,
        payload: &[u8],
        coding_info: u8,
        atv: [u8; 4],
        muted: bool,
        out: &mut Vec<(i16, i16)>,
    ) {
        if payload.len() < 18 * 128 {
            return;
        }
        let stereo = (coding_info & 0x01) != 0;
        let half_rate = (coding_info & 0x04) != 0; // 1 = 18,900 Hz, 0 = 37,800 Hz
        let bits8 = (coding_info & 0x10) != 0;

        for group in payload[..18 * 128].as_chunks::<128>().0 {
            if bits8 {
                if stereo {
                    for blk in 0..2 {
                        let left = self.decode_block_8bit(group, blk * 2, 0);
                        let right = self.decode_block_8bit(group, blk * 2 + 1, 1);
                        for i in 0..28 {
                            self.push_37800_or_18900(left[i], right[i], half_rate, atv, muted, out);
                        }
                    }
                } else {
                    for blk in 0..4 {
                        let mono = self.decode_block_8bit(group, blk, 0);
                        for sample in mono {
                            self.push_37800_or_18900(sample, sample, half_rate, atv, muted, out);
                        }
                    }
                }
            } else if stereo {
                for blk in 0..4 {
                    let left = self.decode_block_4bit(group, blk, 0, 0);
                    let right = self.decode_block_4bit(group, blk, 1, 1);
                    for i in 0..28 {
                        self.push_37800_or_18900(left[i], right[i], half_rate, atv, muted, out);
                    }
                }
            } else {
                for blk in 0..4 {
                    for nib in 0..2 {
                        let mono = self.decode_block_4bit(group, blk, nib, 0);
                        for sample in mono {
                            self.push_37800_or_18900(sample, sample, half_rate, atv, muted, out);
                        }
                    }
                }
            }
        }
    }

    fn decode_block_4bit(
        &mut self,
        group: &[u8],
        blk: usize,
        nibble: usize,
        ch: usize,
    ) -> [i16; 28] {
        let hdr = group[4 + blk * 2 + nibble];
        let mut shift_raw = hdr & 0x0F;
        if shift_raw > 12 {
            shift_raw = 9;
        }
        let shift = 12 - shift_raw;
        let filter = usize::from((hdr >> 4) & 3);
        let f0 = XA_POS_FILTER[filter];
        let f1 = XA_NEG_FILTER[filter];

        let mut old = self.old[ch];
        let mut older = self.older[ch];
        let mut out = [0i16; 28];
        for (j, slot) in out.iter_mut().enumerate() {
            let byte = group[16 + blk + j * 4];
            let raw_nib = (byte >> (nibble * 4)) & 0x0F;
            let signed_nib = i32::from((raw_nib << 4) as i8 >> 4);
            let sample = ((signed_nib << shift) + ((old * f0 + older * f1 + 32) >> 6))
                .clamp(-0x8000, 0x7FFF);
            *slot = sample as i16;
            older = old;
            old = sample;
        }
        self.old[ch] = old;
        self.older[ch] = older;
        out
    }

    fn decode_block_8bit(&mut self, group: &[u8], blk: usize, ch: usize) -> [i16; 28] {
        let hdr = group[4 + blk];
        let mut shift_raw = hdr & 0x0F;
        if shift_raw > 12 {
            shift_raw = 9;
        }
        let filter = usize::from((hdr >> 4) & 3);
        let f0 = XA_POS_FILTER[filter];
        let f1 = XA_NEG_FILTER[filter];

        let mut old = self.old[ch];
        let mut older = self.older[ch];
        let mut out = [0i16; 28];
        for (j, slot) in out.iter_mut().enumerate() {
            let byte = i32::from(group[16 + blk + j * 4] as i8);
            let scaled = (byte << 8) >> shift_raw;
            let sample = (scaled + ((old * f0 + older * f1 + 32) >> 6)).clamp(-0x8000, 0x7FFF);
            *slot = sample as i16;
            older = old;
            old = sample;
        }
        self.old[ch] = old;
        self.older[ch] = older;
        out
    }

    #[inline]
    fn push_37800_or_18900(
        &mut self,
        left: i16,
        right: i16,
        half_rate: bool,
        atv: [u8; 4],
        muted: bool,
        out: &mut Vec<(i16, i16)>,
    ) {
        self.push_37800(left, right, atv, muted, out);
        if half_rate {
            self.push_37800(left, right, atv, muted, out);
        }
    }

    fn push_37800(
        &mut self,
        left: i16,
        right: i16,
        atv: [u8; 4],
        muted: bool,
        out: &mut Vec<(i16, i16)>,
    ) {
        self.ring_l[self.ring_pos & 31] = left;
        self.ring_r[self.ring_pos & 31] = right;
        self.ring_pos = self.ring_pos.wrapping_add(1);
        self.sixstep -= 1;
        if self.sixstep == 0 {
            self.sixstep = 6;
            for table in &ZIGZAG_TABLE {
                let l = Self::zigzag_sample(&self.ring_l, self.ring_pos, table);
                let r = Self::zigzag_sample(&self.ring_r, self.ring_pos, table);
                out.push(mix_cd_volume(l, r, atv, muted));
            }
        }
    }

    #[inline]
    fn zigzag_sample(ring: &[i16; 32], pos: usize, table: &[i32; 29]) -> i16 {
        let mut sum: i32 = 0;
        for (idx, &coeff) in table.iter().enumerate() {
            let s = i32::from(ring[pos.wrapping_sub(idx + 1) & 31]);
            sum += (s * coeff) >> 15;
        }
        sum.clamp(-0x8000, 0x7FFF) as i16
    }
}

/// Mix CD stereo sample `(left, right)` through the CXD1815Q `ATV0..ATV3` matrix.
///
/// `atv = [ATV0 (L->L), ATV1 (L->R), ATV2 (R->R), ATV3 (R->L)]`, where `0x80` is unity gain.
#[inline]
pub(crate) fn mix_cd_volume(left: i16, right: i16, atv: [u8; 4], muted: bool) -> (i16, i16) {
    if muted {
        return (0, 0);
    }
    let l = i32::from(left);
    let r = i32::from(right);
    let out_l = ((l * i32::from(atv[0]) + r * i32::from(atv[3])) >> 7).clamp(-0x8000, 0x7FFF);
    let out_r = ((l * i32::from(atv[1]) + r * i32::from(atv[2])) >> 7).clamp(-0x8000, 0x7FFF);
    (out_l as i16, out_r as i16)
}
