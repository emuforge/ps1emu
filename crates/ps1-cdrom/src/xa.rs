//! CD-ROM XA-ADPCM audio decoder and 37.8/18.9 kHz to 44.1 kHz zig-zag resampler.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), CDROM XA Audio
//! ADPCM Compression and 25-point Zigzag Interpolation.

/// Published XA-ADPCM positive predictor weights (4 filters, scaled by 64).
const XA_POS_FILTER: [i32; 4] = [0, 60, 115, 98];
/// Published XA-ADPCM negative predictor weights (4 filters, scaled by 64).
const XA_NEG_FILTER: [i32; 4] = [0, 0, -52, -55];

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

        // Pre-reserve exact output sample count so `out` never reallocates mid-sector.
        let base_samples = match (bits8, stereo) {
            (true, true) => 18 * 2 * 28,
            (true, false) | (false, true) => 18 * 4 * 28,
            (false, false) => 18 * 8 * 28,
        };
        let in_37800 = if half_rate { base_samples * 2 } else { base_samples };
        let steps = (in_37800 + 6usize.saturating_sub(usize::from(self.sixstep))) / 6;
        out.reserve(steps * 7);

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
        group: &[u8; 128],
        blk: usize,
        nibble: usize,
        ch: usize,
    ) -> [i16; 28] {
        let blk = blk & 3;
        let nibble = nibble & 1;
        let hdr = group[4 + blk * 2 + nibble];
        let mut shift_raw = hdr & 0x0F;
        if shift_raw > 12 {
            shift_raw = 9;
        }
        let shift = 12 - shift_raw;
        let filter = usize::from((hdr >> 4) & 3);
        let f0 = XA_POS_FILTER[filter];
        let f1 = XA_NEG_FILTER[filter];
        let pre_shift = 4 - nibble * 4;

        let mut old = self.old[ch];
        let mut older = self.older[ch];
        let mut out = [0i16; 28];
        for (j, slot) in out.iter_mut().enumerate() {
            let byte = group[16 + blk + j * 4];
            let signed_nib = i32::from((byte << pre_shift) as i8 >> 4);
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

    fn decode_block_8bit(&mut self, group: &[u8; 128], blk: usize, ch: usize) -> [i16; 28] {
        let blk = blk & 3;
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

    #[inline]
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
            if muted {
                out.extend_from_slice(&[(0, 0); 7]);
                return;
            }
            // Unwrap the 29-sample ring history once across all 7 zigzag phases into a
            // 32-lane zero-padded buffer so each phase auto-vectorizes without a scalar tail.
            let mut hist_l = [0i32; 32];
            let mut hist_r = [0i32; 32];
            let pos = self.ring_pos;
            let mut same_lr = true;
            for idx in 0..29 {
                let ri = pos.wrapping_sub(idx + 1) & 31;
                let l = i32::from(self.ring_l[ri]);
                let r = i32::from(self.ring_r[ri]);
                hist_l[idx] = l;
                hist_r[idx] = r;
                same_lr &= l == r;
            }
            let mut batch = [(0i16, 0i16); 7];
            if same_lr {
                for (dst, table) in batch.iter_mut().zip(&XA_ZIGZAG_32) {
                    let s = Self::zigzag_dot(&hist_l, table);
                    *dst = mix_cd_volume(s, s, atv, false);
                }
            } else {
                for (dst, table) in batch.iter_mut().zip(&XA_ZIGZAG_32) {
                    let l = Self::zigzag_dot(&hist_l, table);
                    let r = Self::zigzag_dot(&hist_r, table);
                    *dst = mix_cd_volume(l, r, atv, false);
                }
            }
            out.extend_from_slice(&batch);
        }
    }

    #[inline]
    fn zigzag_dot(hist: &[i32; 32], table: &[i32; 32]) -> i16 {
        let mut sum: i32 = 0;
        for i in 0..32 {
            sum += (hist[i] * table[i]) >> 15;
        }
        sum.clamp(-0x8000, 0x7FFF) as i16
    }
}

/// Pre-widened, 32-lane zero-padded zigzag interpolation tables for clean SIMD vectorization.
const XA_ZIGZAG_32: [[i32; 32]; 7] = {
    let mut out = [[0i32; 32]; 7];
    let mut p = 0;
    while p < 7 {
        let mut i = 0;
        while i < 29 {
            out[p][i] = ps1_tables::XA_ZIGZAG[p][i] as i32;
            i += 1;
        }
        p += 1;
    }
    out
};

/// Mix CD stereo sample `(left, right)` through the CXD1815Q `ATV0..ATV3` matrix.
///
/// `atv = [ATV0 (L->L), ATV1 (L->R), ATV2 (R->R), ATV3 (R->L)]`, where `0x80` is unity gain.
#[inline]
pub(crate) fn mix_cd_volume(left: i16, right: i16, atv: [u8; 4], muted: bool) -> (i16, i16) {
    if muted {
        return (0, 0);
    }
    if atv == [0x80, 0x00, 0x80, 0x00] {
        return (left, right);
    }
    let l = i32::from(left);
    let r = i32::from(right);
    let out_l = ((l * i32::from(atv[0]) + r * i32::from(atv[3])) >> 7).clamp(-0x8000, 0x7FFF);
    let out_r = ((l * i32::from(atv[1]) + r * i32::from(atv[2])) >> 7).clamp(-0x8000, 0x7FFF);
    (out_l as i16, out_r as i16)
}
