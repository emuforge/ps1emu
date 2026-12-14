//! Bilinear 4:2:0 chroma upsampling extra for PlayStation MDEC FMV playback.
//!
//! Real PlayStation MDEC hardware replicates each sample of the decoded 8x8 `Cr` and `Cb`
//! blocks across a 2x2 luma quad (nearest-neighbor upsampling), leaving visible 2x2 color
//! stair-stepping on saturated edges during full-motion video (FMV).
//!
//! When enabled, this optional extra plugs into `ps1-mdec`'s YCbCr-to-RGB macroblock hook
//! and performs centered 4:2:0 bilinear chroma upsampling (`9/16, 3/16, 3/16, 1/16` quarter-step
//! weights with edge clamping) using the exact PlayStation BT.601 fixed-point coefficients
//! (`1.402`, `-0.3437`, `-0.7143`, `1.772` scaled by `1024`) and zero heap allocations per
//! macroblock. When disabled (`ChromaSmoothing::Off`), the hook is detached so the core runs
//! its stock hardware path with zero overhead.
#![forbid(unsafe_code)]

/// Canonical frontend setting identifier.
pub const SETTING_NAME: &str = "mdec_chroma";

/// Human-readable frontend setting label.
pub const SETTING_LABEL: &str = "FMV chroma smoothing";

/// Choice labels matching [`ChromaSmoothing::from_index`] and [`ChromaSmoothing::to_index`].
pub const CHOICES: &[&str] = &["Off", "On"];

/// PlayStation MDEC 4:2:0 chroma upsampling mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChromaSmoothing {
    /// Hardware-accurate 2x2 nearest chroma replication (default, zero overhead).
    #[default]
    Off,
    /// Bilinear 4:2:0 chroma upsampling for 16x16 MDEC color macroblocks.
    Smooth,
}

impl ChromaSmoothing {
    /// Map a frontend setting choice index (`0 = Off`, `1 = On`) to a [`ChromaSmoothing`] mode.
    #[must_use]
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::Smooth,
            _ => Self::Off,
        }
    }

    /// Map this mode to its frontend setting choice index (`0 = Off`, `1 = On`).
    #[must_use]
    #[inline]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Smooth => 1,
        }
    }

    /// Returns `true` when bilinear chroma upsampling is enabled.
    #[must_use]
    #[inline]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Smooth)
    }

    /// Returns `true` when stock 2x2 nearest chroma replication is active.
    #[must_use]
    #[inline]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }
}

/// Bilinearly upsample an 8x8 MDEC chroma plane (`Cr` or `Cb`) into a 16x16 grid using
/// centered 4:2:0 half-pixel siting (`9/16, 3/16, 3/16, 1/16` weights with edge clamping)
/// and zero heap allocations.
pub fn upsample_chroma_block(src: &[i32; 64], dst: &mut [i32; 256]) {
    for py in 0..16usize {
        let cy0 = py >> 1;
        let cy1 = if (py & 1) == 0 { cy0.saturating_sub(1) } else { (cy0 + 1).min(7) };
        let row0 = cy0 * 8;
        let row1 = cy1 * 8;
        let dst_row = &mut dst[py * 16..py * 16 + 16];

        for (px, out) in dst_row.iter_mut().enumerate() {
            let cx0 = px >> 1;
            let cx1 = if (px & 1) == 0 { cx0.saturating_sub(1) } else { (cx0 + 1).min(7) };
            let sum =
                9 * src[row0 + cx0] + 3 * src[row0 + cx1] + 3 * src[row1 + cx0] + src[row1 + cx1];
            *out = (sum + 8) >> 4;
        }
    }
}

/// Convert one 8x8 MDEC luma sub-block placed at `(xx, yy)` inside a 16x16 color macroblock
/// into RGB pixels inside `rgb_buf`, using centered 4:2:0 bilinear upsampling of `cr_blk` and
/// `cb_blk` with exact PlayStation BT.601 fixed-point coefficients and zero heap allocations.
///
/// The function signature matches `ps1_mdec::YuvToRgbHook`, allowing direct attachment to
/// `Mdec::set_yuv_hook` / `System::set_mdec_yuv_hook` without any dependency between core
/// crates and this extra.
///
/// Because the full 8x8 `cr_blk` and `cb_blk` planes are already decoded before any of the
/// four 8x8 luma quadrants (`(0, 0)`, `(8, 0)`, `(0, 8)`, `(8, 8)`) are converted, chroma
/// interpolation is completely seamless across internal quadrant boundaries.
pub fn yuv_to_rgb_bilinear(
    cr_blk: &[i32; 64],
    cb_blk: &[i32; 64],
    y_blk: &[i32; 64],
    xx: usize,
    yy: usize,
    output_signed: bool,
    rgb_buf: &mut [[u8; 3]; 256],
) {
    let xx = xx.min(8);
    let yy = yy.min(8);
    let xor = if output_signed { 0u8 } else { 0x80u8 };

    for y in 0..8 {
        let py = yy + y;
        let cy0 = py >> 1;
        let cy1 = if (py & 1) == 0 { cy0.saturating_sub(1) } else { (cy0 + 1).min(7) };
        let row0 = cy0 * 8;
        let row1 = cy1 * 8;
        let y_row = &y_blk[y * 8..y * 8 + 8];
        let rgb_row = &mut rgb_buf[py * 16 + xx..py * 16 + xx + 8];

        for x in 0..8 {
            let px = xx + x;
            let cx0 = px >> 1;
            let cx1 = if (px & 1) == 0 { cx0.saturating_sub(1) } else { (cx0 + 1).min(7) };

            let cr16 = 9 * cr_blk[row0 + cx0]
                + 3 * cr_blk[row0 + cx1]
                + 3 * cr_blk[row1 + cx0]
                + cr_blk[row1 + cx1];
            let cb16 = 9 * cb_blk[row0 + cx0]
                + 3 * cb_blk[row0 + cx1]
                + 3 * cb_blk[row1 + cx0]
                + cb_blk[row1 + cx1];

            // PlayStation BT.601 fixed-point coefficients scaled by 1024:
            //   R = Y + 1.402  * Cr (1436 / 1024)
            //   G = Y - 0.3437 * Cb - 0.7143 * Cr (-352 / 1024, -731 / 1024)
            //   B = Y + 1.772  * Cb (1815 / 1024)
            // Combined with the 16x bilinear weight sum (shift 10 + 4 = 14, round +8192).
            let r_add = (1436 * cr16 + 8192) >> 14;
            let g_add = (-352 * cb16 - 731 * cr16 + 8192) >> 14;
            let b_add = (1815 * cb16 + 8192) >> 14;

            let lum = y_row[x];
            rgb_row[x] = [
                (lum + r_add).clamp(-128, 127) as i8 as u8 ^ xor,
                (lum + g_add).clamp(-128, 127) as i8 as u8 ^ xor,
                (lum + b_add).clamp(-128, 127) as i8 as u8 ^ xor,
            ];
        }
    }
}

/// Convert all four 8x8 luma sub-blocks (`Y1=(0, 0)`, `Y2=(8, 0)`, `Y3=(0, 8)`, `Y4=(8, 8)`)
/// and the 8x8 `Cr`/`Cb` planes into a complete 16x16 RGB macroblock using centered 4:2:0
/// bilinear chroma upsampling and zero heap allocations.
pub fn decode_macroblock_bilinear(
    cr_blk: &[i32; 64],
    cb_blk: &[i32; 64],
    y_blks: &[[i32; 64]; 4],
    output_signed: bool,
    rgb_buf: &mut [[u8; 3]; 256],
) {
    yuv_to_rgb_bilinear(cr_blk, cb_blk, &y_blks[0], 0, 0, output_signed, rgb_buf);
    yuv_to_rgb_bilinear(cr_blk, cb_blk, &y_blks[1], 8, 0, output_signed, rgb_buf);
    yuv_to_rgb_bilinear(cr_blk, cb_blk, &y_blks[2], 0, 8, output_signed, rgb_buf);
    yuv_to_rgb_bilinear(cr_blk, cb_blk, &y_blks[3], 8, 8, output_signed, rgb_buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact stock PlayStation MDEC 2x2 nearest conversion for reference comparison.
    fn stock_yuv_to_rgb(
        cr_blk: &[i32; 64],
        cb_blk: &[i32; 64],
        y_blks: &[[i32; 64]; 4],
        output_signed: bool,
    ) -> [[u8; 3]; 256] {
        let mut out = [[0u8; 3]; 256];
        let xor = if output_signed { 0u8 } else { 0x80u8 };
        let offsets = [(0usize, 0usize), (8, 0), (0, 8), (8, 8)];
        for (q, &(xx, yy)) in offsets.iter().enumerate() {
            let y_blk = &y_blks[q];
            for y in 0..8 {
                for x in 0..8 {
                    let c_idx = ((y + yy) >> 1) * 8 + ((x + xx) >> 1);
                    let cr = cr_blk[c_idx];
                    let cb = cb_blk[c_idx];
                    let lum = y_blk[y * 8 + x];
                    let r_add = (1436 * cr + 512) >> 10;
                    let g_add = (-352 * cb - 731 * cr + 512) >> 10;
                    let b_add = (1815 * cb + 512) >> 10;
                    let clamp9 = |v: i32| ((v << 23) >> 23).clamp(-128, 127) as i8 as u8 ^ xor;
                    out[(yy + y) * 16 + (xx + x)] =
                        [clamp9(lum + r_add), clamp9(lum + g_add), clamp9(lum + b_add)];
                }
            }
        }
        out
    }

    #[test]
    fn chroma_smoothing_setting_defaults_to_off_and_roundtrips_indices() {
        assert_eq!(ChromaSmoothing::default(), ChromaSmoothing::Off);
        assert!(ChromaSmoothing::Off.is_off());
        assert!(!ChromaSmoothing::Off.is_enabled());
        assert!(ChromaSmoothing::Smooth.is_enabled());
        assert!(!ChromaSmoothing::Smooth.is_off());

        assert_eq!(CHOICES, &["Off", "On"]);
        assert_eq!(SETTING_NAME, "mdec_chroma");
        assert_eq!(SETTING_LABEL, "FMV chroma smoothing");

        assert_eq!(ChromaSmoothing::from_index(0), ChromaSmoothing::Off);
        assert_eq!(ChromaSmoothing::from_index(1), ChromaSmoothing::Smooth);
        assert_eq!(ChromaSmoothing::from_index(99), ChromaSmoothing::Off);
        assert_eq!(ChromaSmoothing::Off.to_index(), 0);
        assert_eq!(ChromaSmoothing::Smooth.to_index(), 1);
    }

    #[test]
    fn uniform_chroma_blocks_match_stock_mdec_bit_for_bit_in_signed_and_unsigned_modes() {
        let test_pairs: &[(i32, i32, i32)] = &[
            (0, 0, 0),      // mid-gray
            (0, 0, 127),    // white
            (0, 0, -128),   // black
            (90, -30, -20), // warm red
            (-20, 90, -40), // saturated blue
            (-60, -40, 30), // green
            (45, -75, 60),  // yellow-orange
            (-80, 60, -10), // cyan
        ];

        for &(cr_val, cb_val, y_base) in test_pairs {
            let cr_blk = [cr_val; 64];
            let cb_blk = [cb_val; 64];
            let mut y_blks = [[0i32; 64]; 4];
            for (q, blk) in y_blks.iter_mut().enumerate() {
                for (i, sample) in blk.iter_mut().enumerate() {
                    // Vary luma per pixel within safe range around y_base.
                    let delta = ((q * 13 + i * 7) % 31) as i32 - 15;
                    *sample = (y_base + delta).clamp(-128, 127);
                }
            }

            for output_signed in [false, true] {
                let expected = stock_yuv_to_rgb(&cr_blk, &cb_blk, &y_blks, output_signed);
                let mut actual = [[0u8; 3]; 256];
                decode_macroblock_bilinear(&cr_blk, &cb_blk, &y_blks, output_signed, &mut actual);
                assert_eq!(
                    actual, expected,
                    "uniform chroma mismatch for cr={cr_val}, cb={cb_val}, signed={output_signed}"
                );
            }
        }
    }

    #[test]
    fn sharp_red_to_blue_chroma_edge_produces_smooth_monotonic_transition_across_quadrants() {
        // Left half of the 16x16 macroblock (cx 0..4, px 0..8): reddish (Cr = +80, Cb = -40).
        // Right half (cx 4..8, px 8..16): bluish (Cr = -40, Cb = +80).
        let mut cr_blk = [0i32; 64];
        let mut cb_blk = [0i32; 64];
        for cy in 0..8 {
            for cx in 0..8 {
                if cx < 4 {
                    cr_blk[cy * 8 + cx] = 80;
                    cb_blk[cy * 8 + cx] = -40;
                } else {
                    cr_blk[cy * 8 + cx] = -40;
                    cb_blk[cy * 8 + cx] = 80;
                }
            }
        }
        let y_blks = [[0i32; 64]; 4];

        let stock = stock_yuv_to_rgb(&cr_blk, &cb_blk, &y_blks, false);
        let mut smooth = [[0u8; 3]; 256];
        decode_macroblock_bilinear(&cr_blk, &cb_blk, &y_blks, false, &mut smooth);

        // Verify on every row that:
        // - Far left (px 0..=6) and far right (px 9..=15) match the plateau colors exactly.
        // - Across the quadrant boundary (px 6 -> 7 -> 8 -> 9), red strictly decreases
        //   and blue strictly increases, eliminating the hard 2x2 step.
        for py in 0..16 {
            let row_stock = &stock[py * 16..py * 16 + 16];
            let row_smooth = &smooth[py * 16..py * 16 + 16];

            assert_eq!(row_smooth[6], row_stock[6]);
            assert_eq!(row_smooth[9], row_stock[9]);

            // Stock has a sharp cliff between px=7 and px=8 (px=6==px=7, px=8==px=9).
            assert_eq!(row_stock[6], row_stock[7]);
            assert_eq!(row_stock[8], row_stock[9]);

            // Bilinear produces strictly intermediate transition pixels at px=7 and px=8.
            assert!(row_smooth[6][0] > row_smooth[7][0]);
            assert!(row_smooth[7][0] > row_smooth[8][0]);
            assert!(row_smooth[8][0] > row_smooth[9][0]);

            assert!(row_smooth[6][2] < row_smooth[7][2]);
            assert!(row_smooth[7][2] < row_smooth[8][2]);
            assert!(row_smooth[8][2] < row_smooth[9][2]);
        }

        // Signed mode matches unsigned XOR 0x80 on every channel of every pixel.
        let mut smooth_signed = [[0u8; 3]; 256];
        decode_macroblock_bilinear(&cr_blk, &cb_blk, &y_blks, true, &mut smooth_signed);
        for i in 0..256 {
            for c in 0..3 {
                assert_eq!(smooth_signed[i][c], smooth[i][c] ^ 0x80);
            }
        }
    }

    #[test]
    fn high_contrast_chroma_edge_saturates_cleanly_without_wraparound_artifacts() {
        // White (Y=+127, Cr=0, Cb=0) adjacent to deep blue (Y=-99, Cr=-22, Cb=+127):
        // at the boundary pixel with Y=+127 and interpolated Cb>0, Y + b_add can exceed 255
        // and must saturate cleanly to 255 (unsigned) / +127 (signed), never wrapping negative.
        let mut cr_blk = [0i32; 64];
        let mut cb_blk = [0i32; 64];
        for cy in 0..8 {
            for cx in 0..8 {
                if cx >= 4 {
                    cr_blk[cy * 8 + cx] = -22;
                    cb_blk[cy * 8 + cx] = 127;
                }
            }
        }
        // Keep luma at +127 across the entire macroblock so the transition pixels push B > 255.
        let y_blks = [[127i32; 64]; 4];

        let mut unsigned_rgb = [[0u8; 3]; 256];
        decode_macroblock_bilinear(&cr_blk, &cb_blk, &y_blks, false, &mut unsigned_rgb);
        for px in &unsigned_rgb {
            assert_eq!(px[2], 255, "blue channel must saturate to 255 without wrapping");
        }

        let mut signed_rgb = [[0u8; 3]; 256];
        decode_macroblock_bilinear(&cr_blk, &cb_blk, &y_blks, true, &mut signed_rgb);
        for px in &signed_rgb {
            assert_eq!(px[2] as i8, 127, "signed blue channel must saturate to +127");
        }
    }

    #[test]
    fn upsample_chroma_block_preserves_uniform_planes_and_respects_quarter_step_weights() {
        // Uniform positive and negative values roundtrip exactly.
        for val in [-128, -55, -1, 0, 1, 42, 127] {
            let src = [val; 64];
            let mut dst = [0i32; 256];
            upsample_chroma_block(&src, &mut dst);
            assert_eq!(dst, [val; 256]);
        }

        // Single impulse of +16 at chroma cell (cx=3, cy=3) distributes exact 9/3/3/1 weights
        // to the 4x4 neighborhood around luma pixels (6..=7, 6..=7) with 1-pixel skirt.
        let mut src = [0i32; 64];
        src[3 * 8 + 3] = 16;
        let mut dst = [0i32; 256];
        upsample_chroma_block(&src, &mut dst);

        // Interior 2x2 pixels of chroma cell (3, 3) receive weight 9/16 -> 9.
        for &(px, py) in &[(6, 6), (7, 6), (6, 7), (7, 7)] {
            assert_eq!(dst[py * 16 + px], 9, "center ({px},{py})");
        }
        // Horizontal and vertical immediate neighbors receive weight 3/16 -> 3.
        for &(px, py) in &[(5, 6), (5, 7), (8, 6), (8, 7), (6, 5), (7, 5), (6, 8), (7, 8)] {
            assert_eq!(dst[py * 16 + px], 3, "axial neighbor ({px},{py})");
        }
        // Four diagonal corners receive weight 1/16 -> 1.
        for &(px, py) in &[(5, 5), (8, 5), (5, 8), (8, 8)] {
            assert_eq!(dst[py * 16 + px], 1, "diagonal neighbor ({px},{py})");
        }
        // Edge-clamped impulse at (0, 0): corner pixel (0, 0) gets full weight (9+3+3+1)/16 = 16.
        let mut corner_src = [0i32; 64];
        corner_src[0] = 16;
        upsample_chroma_block(&corner_src, &mut dst);
        assert_eq!(dst[0], 16);
        assert_eq!(dst[1], 12);
        assert_eq!(dst[16], 12);
        assert_eq!(dst[17], 9);
    }
}
