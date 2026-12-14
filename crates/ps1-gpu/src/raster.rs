//! Exact 1x PlayStation software rasterizer: triangles, quads, lines, rectangles,
//! 4/8/15-bit textures with CLUT and texture window, modulation, 4x4 Bayer
//! dithering, 4 semi-transparency blend modes, and mask bit handling.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Graphics
//! Processing Unit (GPU).

use crate::{ColorPrecision, Gpu, VRAM_HALFWORD_COUNT, VRAM_HEIGHT, VRAM_WIDTH};

const _: () = assert!(VRAM_WIDTH == 1024 && VRAM_HEIGHT == 512 && VRAM_HALFWORD_COUNT == 524_288);

/// PlayStation 4x4 Bayer dithering offset table (`[y & 3][x & 3]`).
const DITHER_TABLE: [[i32; 4]; 4] =
    [[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]];

/// PlayStation 4x4 Bayer dithering offsets biased by `+4` (`0..=7`), for direct LUT indexing.
const DITHER_TABLE_BIAS4: [[i32; 4]; 4] = [[0, 4, 1, 5], [6, 2, 7, 3], [1, 5, 0, 4], [7, 3, 6, 2]];

/// Row-indexed base offsets (`(d + 4) << 4`) into a 128-entry (`8 x 16`) 4bpp flat-dither LUT.
const DITHER_LUT_ROW: [[usize; 4]; 4] =
    [[0, 64, 16, 80], [96, 32, 112, 48], [16, 80, 0, 64], [112, 48, 96, 32]];

/// Build a 512-entry dither + clamp + 5-bit pack lookup table shifted by `shift` bits.
///
/// Entry `i` equals `(((i as i32 - 4).clamp(0, 255) >> 3) as u16) << shift`.
/// Handles both:
/// - untextured Gouraud dithering (`c in 0..=255`, `d4 in 0..=7` -> index `0..=262`), and
/// - modulated texture dithering (`m = (tex5 * shade8) >> 4 in 0..=494`, `d4 in 0..=7` -> index `0..=501`).
///
/// For any `m >= 256` and `d in -4..=+3`, `(m.min(255) + d) >> 3 == (255 + d) >> 3 == 31`
/// and `(m + d).clamp(0, 255) >> 3 == 31`, so pre-clamping `m` to 255 is mathematically redundant.
const fn make_dither_clamp5(shift: u32) -> [u16; 512] {
    let mut lut = [0u16; 512];
    let mut i = 0usize;
    while i < 512 {
        let v = i as i32 - 4;
        let clamped = if v < 0 {
            0
        } else if v > 255 {
            255
        } else {
            v
        };
        lut[i] = ((clamped >> 3) as u16) << shift;
        i += 1;
    }
    lut
}

static DITHER_CLAMP5_R: [u16; 512] = make_dither_clamp5(0);
static DITHER_CLAMP5_G: [u16; 512] = make_dither_clamp5(5);
static DITHER_CLAMP5_B: [u16; 512] = make_dither_clamp5(10);

/// Build a 64-entry undithered modulation clamp + 5-bit pack lookup table shifted by `shift` bits.
///
/// For `tex5 in 0..=31` and `shade8 in 0..=255`, `(tex5 * shade8) >> 7` is in `0..=61 < 64`.
const fn make_mod_clamp5(shift: u32) -> [u16; 64] {
    let mut lut = [0u16; 64];
    let mut i = 0usize;
    while i < 64 {
        let v = if i > 31 { 31 } else { i };
        lut[i] = (v as u16) << shift;
        i += 1;
    }
    lut
}

static MOD_CLAMP5_R: [u16; 64] = make_mod_clamp5(0);
static MOD_CLAMP5_G: [u16; 64] = make_mod_clamp5(5);
static MOD_CLAMP5_B: [u16; 64] = make_mod_clamp5(10);

/// Pre-unpacked (or pre-modulated) 4bpp CLUT entry with mask bit pre-combined.
#[derive(Clone, Copy, Default)]
struct Clut4Entry {
    r: u16,
    g: u16,
    b: u16,
    mask: u16,
}

/// Returns `true` when fixed-point 20.12 RGB values at both ends of a scanline span are in `0..=255`.
///
/// Because every pixel in the triangle span is a convex combination of vertex colors in `0..=255`,
/// `|span_steps * dc_dx| <= 1_048_575 << 2^31`, so stepping cannot wrap `i32` and every pixel
/// along the span is guaranteed to have `(c >> 12)` in `0..=255`.
#[inline(always)]
const fn span_rgb_in_range(
    r_start: i32,
    g_start: i32,
    b_start: i32,
    span_steps: i32,
    r_dx: i32,
    g_dx: i32,
    b_dx: i32,
) -> bool {
    let r_end = r_start.wrapping_add(span_steps.wrapping_mul(r_dx));
    let g_end = g_start.wrapping_add(span_steps.wrapping_mul(g_dx));
    let b_end = b_start.wrapping_add(span_steps.wrapping_mul(b_dx));
    ((r_start | r_end | g_start | g_end | b_start | b_end) & !0x000F_FFFF) == 0
}

/// Vertex attributes unpacked from a GP0 polygon or line command.
#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex {
    /// Screen X coordinate after sign-extending 11-bit vertex and adding drawing offset.
    pub x: i32,
    /// Screen Y coordinate after sign-extending 11-bit vertex and adding drawing offset.
    pub y: i32,
    /// 8-bit red channel (`0..=255`).
    pub r: i32,
    /// 8-bit green channel (`0..=255`).
    pub g: i32,
    /// 8-bit blue channel (`0..=255`).
    pub b: i32,
    /// 8-bit texture U coordinate (`0..=255`).
    pub u: i32,
    /// 8-bit texture V coordinate (`0..=255`).
    pub v: i32,
}

forge_state::state_struct!(Vertex { x, y, r, g, b, u, v });

/// Texture lookup parameters for a textured polygon or rectangle.
#[derive(Clone, Copy, Debug)]
pub struct TexParams {
    /// Texture page X base in VRAM halfwords (`0, 64, ..., 960`).
    pub page_x: usize,
    /// Texture page Y base in VRAM scanlines (`0` or `256`).
    pub page_y: usize,
    /// Texture color depth (`0` = 4-bit CLUT, `1` = 8-bit CLUT, `2`/`3` = 15-bit direct).
    pub depth: u8,
    /// Semi-transparency blend mode (`0..=3`).
    pub blend_mode: u8,
    /// CLUT X origin in VRAM halfwords (`(clut & 0x3F) * 16`).
    pub clut_x: usize,
    /// CLUT Y origin in VRAM scanlines (`(clut >> 6) & 0x1FF`).
    pub clut_y: usize,
    /// Texture window U mask (`!(mask_x * 8)`).
    pub win_mask_x: u8,
    /// Texture window V mask (`!(mask_y * 8)`).
    pub win_mask_y: u8,
    /// Texture window U offset (`(off_x & mask_x) * 8`).
    pub win_off_x: u8,
    /// Texture window V offset (`(off_y & mask_y) * 8`).
    pub win_off_y: u8,
}

/// Sign-extend an 11-bit GPU vertex coordinate (`-1024..=+1023`).
#[inline(always)]
pub const fn sign_extend_11(val: u32) -> i32 {
    (((val & 0x7FF) as i16) << 5 >> 5) as i32
}

/// Unpack a 24-bit `xxBBGGRR` color word into `(r, g, b)`.
#[inline(always)]
pub const fn unpack_rgb(word: u32) -> (i32, i32, i32) {
    ((word & 0xFF) as i32, ((word >> 8) & 0xFF) as i32, ((word >> 16) & 0xFF) as i32)
}

/// Pack 5-bit RGB channels plus optional bit-15 mask flag into a 16-bit VRAM pixel.
#[inline(always)]
const fn pack_rgb555(r: i32, g: i32, b: i32, mask_bit: u16) -> u16 {
    ((r as u16) & 0x1F) | (((g as u16) & 0x1F) << 5) | (((b as u16) & 0x1F) << 10) | mask_bit
}

/// Blend 5-bit foreground `(fr, fg, fb)` with 16-bit background pixel `bg` using PS1 mode `0..=3`.
#[inline(always)]
fn blend_5bit(bg: u16, fr: i32, fg: i32, fb: i32, mode: u8) -> (i32, i32, i32) {
    let br = i32::from(bg & 0x1F);
    let bg_c = i32::from((bg >> 5) & 0x1F);
    let bb = i32::from((bg >> 10) & 0x1F);
    match mode & 3 {
        0 => ((br + fr) >> 1, (bg_c + fg) >> 1, (bb + fb) >> 1),
        1 => ((br + fr).min(31), (bg_c + fg).min(31), (bb + fb).min(31)),
        2 => ((br - fr).max(0), (bg_c - fg).max(0), (bb - fb).max(0)),
        _ => ((br + (fr >> 2)).min(31), (bg_c + (fg >> 2)).min(31), (bb + (fb >> 2)).min(31)),
    }
}

/// Bit 31 tag marking a 32-bit shadow VRAM word as 24-bit True Color RGB888.
const TC24_TAG_BIT: u32 = 1 << 31;

/// Bit 24 mask flag inside a bit-31 tagged 24-bit shadow VRAM word.
const TC24_MASK_BIT: u32 = 1 << 24;

/// Pack 8-bit `(r, g, b)` and mask bit into a bit-31 tagged 24-bit word.
#[inline(always)]
const fn pack_tc24(r: i32, g: i32, b: i32, mask_bit: bool) -> u32 {
    TC24_TAG_BIT
        | ((r as u32) & 0xFF)
        | (((g as u32) & 0xFF) << 8)
        | (((b as u32) & 0xFF) << 16)
        | if mask_bit { TC24_MASK_BIT } else { 0 }
}

/// Returns `true` when the mask bit of a shadow VRAM word (tagged 24-bit or legacy RGB555) is set.
#[inline(always)]
pub(crate) const fn tc24_mask_set(word: u32) -> bool {
    if (word & TC24_TAG_BIT) != 0 { (word & TC24_MASK_BIT) != 0 } else { (word & 0x8000) != 0 }
}

/// Force the mask bit on a shadow VRAM word (bit 24 if tagged 24-bit, bit 15 if legacy RGB555).
#[inline(always)]
pub(crate) const fn tc24_apply_mask(word: u32, set_mask: bool) -> u32 {
    if !set_mask {
        return word;
    }
    if (word & TC24_TAG_BIT) != 0 { word | TC24_MASK_BIT } else { word | 0x8000 }
}

/// Unpack a shadow VRAM word (bit-31 tagged 24-bit or legacy RGB555) into 8-bit `(r, g, b)`.
#[inline(always)]
const fn unpack_tc24_rgb(word: u32) -> (i32, i32, i32) {
    if (word & TC24_TAG_BIT) != 0 {
        ((word & 0xFF) as i32, ((word >> 8) & 0xFF) as i32, ((word >> 16) & 0xFF) as i32)
    } else {
        let r5 = (word & 0x1F) as i32;
        let g5 = ((word >> 5) & 0x1F) as i32;
        let b5 = ((word >> 10) & 0x1F) as i32;
        ((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2))
    }
}

/// Convert a shadow VRAM word (bit-31 tagged 24-bit or legacy RGB555) into `RGBA8888`.
#[inline(always)]
pub(crate) const fn tc24_to_rgba(word: u32) -> [u8; 4] {
    if (word & TC24_TAG_BIT) != 0 {
        [word as u8, (word >> 8) as u8, (word >> 16) as u8, 255]
    } else {
        let r5 = (word & 0x1F) as u8;
        let g5 = ((word >> 5) & 0x1F) as u8;
        let b5 = ((word >> 10) & 0x1F) as u8;
        [(r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2), 255]
    }
}

/// Convert a shadow VRAM word (bit-31 tagged 24-bit or legacy RGB555) into `RGB888`.
#[inline(always)]
pub(crate) const fn tc24_to_rgb24(word: u32) -> [u8; 3] {
    let rgba = tc24_to_rgba(word);
    [rgba[0], rgba[1], rgba[2]]
}

/// Blend 8-bit foreground `(fr, fg, fb)` with 8-bit background `(br, bg, bb)` using PS1 mode `0..=3`.
#[inline(always)]
const fn blend_8bit(
    br: i32,
    bg_c: i32,
    bb: i32,
    fr: i32,
    fg: i32,
    fb: i32,
    mode: u8,
) -> (i32, i32, i32) {
    match mode & 3 {
        0 => ((br + fr) >> 1, (bg_c + fg) >> 1, (bb + fb) >> 1),
        1 => {
            let r = br + fr;
            let g = bg_c + fg;
            let b = bb + fb;
            (
                if r > 255 { 255 } else { r },
                if g > 255 { 255 } else { g },
                if b > 255 { 255 } else { b },
            )
        }
        2 => {
            let r = br - fr;
            let g = bg_c - fg;
            let b = bb - fb;
            (if r < 0 { 0 } else { r }, if g < 0 { 0 } else { g }, if b < 0 { 0 } else { b })
        }
        _ => {
            let r = br + (fr >> 2);
            let g = bg_c + (fg >> 2);
            let b = bb + (fb >> 2);
            (
                if r > 255 { 255 } else { r },
                if g > 255 { 255 } else { g },
                if b > 255 { 255 } else { b },
            )
        }
    }
}

/// Sample a texel for 24-bit software True Color mode, returning `Some((r8, g8, b8, tex_stp))`
/// or `None` for transparent texels.
#[inline(always)]
fn sample_texel_tc24(
    vram: &[u16; VRAM_HALFWORD_COUNT],
    tc_vram: &[u32; VRAM_HALFWORD_COUNT],
    tex: &TexParams,
    u: i32,
    v: i32,
) -> Option<(i32, i32, i32, bool)> {
    let tu = ((u as u8) & tex.win_mask_x) | tex.win_off_x;
    let tv = ((v as u8) & tex.win_mask_y) | tex.win_off_y;
    let vy = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
    let row = vy << 10;

    let texel15 = match tex.depth {
        0 => {
            let vx = (tex.page_x + usize::from(tu >> 2)) & (VRAM_WIDTH - 1);
            let word = vram[row | vx];
            let idx = usize::from((word >> ((tu & 3) << 2)) & 0xF);
            let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
            vram[((tex.clut_y & (VRAM_HEIGHT - 1)) << 10) | cx]
        }
        1 => {
            let vx = (tex.page_x + usize::from(tu >> 1)) & (VRAM_WIDTH - 1);
            let word = vram[row | vx];
            let idx = usize::from((word >> ((tu & 1) << 3)) & 0xFF);
            let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
            vram[((tex.clut_y & (VRAM_HEIGHT - 1)) << 10) | cx]
        }
        _ => {
            let vx = (tex.page_x + usize::from(tu)) & (VRAM_WIDTH - 1);
            let word = tc_vram[row | vx];
            if (word & TC24_TAG_BIT) != 0 {
                if (word & 0x01FF_FFFF) == 0 {
                    return None;
                }
                let (r, g, b) = unpack_tc24_rgb(word);
                return Some((r, g, b, (word & TC24_MASK_BIT) != 0));
            }
            word as u16
        }
    };
    if texel15 == 0 {
        return None;
    }
    let (r, g, b) = unpack_tc24_rgb(u32::from(texel15));
    Some((r, g, b, (texel15 & 0x8000) != 0))
}

/// 2D edge function `(b - a) x (p - a)` in `i32`.
///
/// Safe whenever vertex and sample deltas satisfy `|dx| < 1024` and `|dy| < 512`
/// (maximum magnitude `1023 * 511 * 2 = 1_045_506`, well within `i32`).
#[inline(always)]
pub const fn edge_i32(ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32) -> i32 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

/// Top-left edge tie-breaker bias in `+Y down` screen coordinates (where positive
/// `edge(a, b, p)` corresponds to clockwise winding):
/// - Top horizontal edges run left-to-right (`ay == by && bx > ax`) -> `0` (included)
/// - Left edges run bottom-to-top (`by < ay`) -> `0` (included)
/// - Bottom and right edges -> `-1` (excluded)
#[inline(always)]
pub const fn edge_bias_i32(ax: i32, ay: i32, bx: i32, by: i32) -> i32 {
    if (ay == by && bx > ax) || by < ay { 0 } else { -1 }
}

/// Precomputed 31-bit ceil reciprocals `ceil(2^31 / a)` for edge X-steps `a in 1..=511`.
///
/// For any non-negative dividend `n <= 1_046_017 < 2^21` and `a in 1..=511`,
/// `((u64::from(n) * u64::from(INV_EDGE_512[a])) >> 31) as i32` equals `n / a` bit-exactly
/// because `n * (INV_EDGE_512[a] * a - 2^31) <= 1_046_017 * 510 < 2^30 < 2^31`.
static INV_EDGE_512: [u32; 512] = {
    let mut lut = [0u32; 512];
    let mut a = 1usize;
    while a < 512 {
        lut[a] = (1u64 << 31).div_ceil(a as u64) as u32;
        a += 1;
    }
    lut
};

/// Compute exact truncating division `num / area` using precomputed `inv_area = ceil(2^63 / area)`.
///
/// Exact for all `area in 1..=1_045_506` (`< 2^20`) and `|num| < 2^42` (covering all 15
/// PlayStation triangle gradient and initial-attribute numerators with >2x headroom).
#[inline(always)]
pub fn div_by_area_exact(num: i64, inv_area: u64) -> i32 {
    let q = ((u128::from(num.unsigned_abs()) * u128::from(inv_area)) >> 63) as i32;
    if num < 0 { q.wrapping_neg() } else { q }
}

/// Narrow inclusive horizontal offset span `[d_start, d_end]` (relative to `min_x`) to the
/// exact integer offsets `dx` satisfying `w + dx * a >= 0` using preloaded `inv_abs_a`.
/// Returns `false` if empty.
#[inline(always)]
fn clip_edge_span_inv(d_start: &mut i32, d_end: &mut i32, w: i32, a: i32, inv_abs_a: u32) -> bool {
    if a > 0 {
        if w + *d_start * a < 0 {
            let num = (a - 1 - w) as u32;
            *d_start = ((u64::from(num) * u64::from(inv_abs_a)) >> 31) as i32;
        }
    } else if a < 0 {
        if w < 0 {
            return false;
        }
        let neg_a = -a;
        if w < *d_end * neg_a {
            *d_end = ((u64::from(w as u32) * u64::from(inv_abs_a)) >> 31) as i32;
        }
    } else if w < 0 {
        return false;
    }
    *d_start <= *d_end
}

/// Compute the exact inclusive horizontal offset span `(d_start, d_end)` relative to `min_x`
/// for a scanline with biased edge values `(w0, w1, w2)` and X-steps `(a12, a20, a01)`.
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn triangle_scanline_span(
    max_dx: i32,
    w0: i32,
    w1: i32,
    w2: i32,
    a12: i32,
    a20: i32,
    a01: i32,
) -> Option<(i32, i32)> {
    let inv12 = INV_EDGE_512[(a12.unsigned_abs() as usize) & 511];
    let inv20 = INV_EDGE_512[(a20.unsigned_abs() as usize) & 511];
    let inv01 = INV_EDGE_512[(a01.unsigned_abs() as usize) & 511];
    let mut d_start = 0;
    let mut d_end = max_dx;
    if clip_edge_span_inv(&mut d_start, &mut d_end, w0, a12, inv12)
        && clip_edge_span_inv(&mut d_start, &mut d_end, w1, a20, inv20)
        && clip_edge_span_inv(&mut d_start, &mut d_end, w2, a01, inv01)
    {
        Some((d_start, d_end))
    } else {
        None
    }
}

/// Precomputed triangle bounding box and biased edge stepper state.
#[derive(Clone, Copy)]
struct TriEdges {
    min_x: i32,
    max_dx: i32,
    min_y: i32,
    max_y: i32,
    w0_row: i32,
    w1_row: i32,
    w2_row: i32,
    a12: i32,
    b12: i32,
    a20: i32,
    b20: i32,
    a01: i32,
    b01: i32,
    inv12: u32,
    inv20: u32,
    inv01: u32,
}

impl TriEdges {
    /// Division-free exact inclusive horizontal offset span for the current scanline.
    #[inline(always)]
    fn span(&self) -> Option<(i32, i32)> {
        let mut d_start = 0;
        let mut d_end = self.max_dx;
        if clip_edge_span_inv(&mut d_start, &mut d_end, self.w0_row, self.a12, self.inv12)
            && clip_edge_span_inv(&mut d_start, &mut d_end, self.w1_row, self.a20, self.inv20)
            && clip_edge_span_inv(&mut d_start, &mut d_end, self.w2_row, self.a01, self.inv01)
        {
            Some((d_start, d_end))
        } else {
            None
        }
    }
}

/// Precomputed 20.12 fixed-point attribute values at `(min_x, min_y)` and per-pixel gradients.
#[derive(Clone, Copy)]
struct TriGrads {
    r_row: i32,
    g_row: i32,
    b_row: i32,
    r_dx: i32,
    r_dy: i32,
    g_dx: i32,
    g_dy: i32,
    b_dx: i32,
    b_dy: i32,
    u_row: i32,
    v_row: i32,
    u_dx: i32,
    u_dy: i32,
    v_dx: i32,
    v_dy: i32,
}

/// Returns `true` if the CLUT region in VRAM could overlap destination `[min_x..=max_x] x [min_y..=max_y]`.
#[inline(always)]
fn clut_overlaps_rect(
    tex: &TexParams,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
) -> bool {
    if tex.clut_y < min_y || tex.clut_y > max_y {
        return false;
    }
    match tex.depth {
        0 => {
            if tex.clut_x + 16 <= VRAM_WIDTH {
                !(tex.clut_x + 15 < min_x || tex.clut_x > max_x)
            } else {
                true
            }
        }
        1 => {
            if tex.clut_x + 256 <= VRAM_WIDTH {
                !(tex.clut_x + 255 < min_x || tex.clut_x > max_x)
            } else {
                let wrap_end = tex.clut_x + 256 - VRAM_WIDTH;
                max_x >= tex.clut_x || min_x < wrap_end
            }
        }
        _ => false,
    }
}

/// Copy a 16-entry 4-bit CLUT from VRAM onto the stack.
#[inline(always)]
fn load_clut16(vram: &[u16; VRAM_HALFWORD_COUNT], tex: &TexParams) -> [u16; 16] {
    let row = (tex.clut_y & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
    let mut buf = [0u16; 16];
    if tex.clut_x + 16 <= VRAM_WIDTH {
        buf.copy_from_slice(&vram[row + tex.clut_x..row + tex.clut_x + 16]);
    } else {
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = vram[row + ((tex.clut_x + i) & (VRAM_WIDTH - 1))];
        }
    }
    buf
}

/// Copy a 256-entry 8-bit CLUT from VRAM onto the stack.
#[inline(always)]
fn load_clut256(vram: &[u16; VRAM_HALFWORD_COUNT], tex: &TexParams) -> [u16; 256] {
    let row = (tex.clut_y & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
    let mut buf = [0u16; 256];
    let start = tex.clut_x & (VRAM_WIDTH - 1);
    if start + 256 <= VRAM_WIDTH {
        buf.copy_from_slice(&vram[row + start..row + start + 256]);
    } else {
        let first = VRAM_WIDTH - start;
        buf[..first].copy_from_slice(&vram[row + start..row + VRAM_WIDTH]);
        buf[first..].copy_from_slice(&vram[row..row + (256 - first)]);
    }
    buf
}

/// Borrow disjoint `(tex_slice, dst_slice)` from VRAM if the two flat halfword ranges do not overlap.
#[inline(always)]
fn split_vram_disjoint_slices(
    vram: &mut [u16; VRAM_HALFWORD_COUNT],
    dst_start: usize,
    dst_len: usize,
    tex_start: usize,
    tex_len: usize,
) -> Option<(&[u16], &mut [u16])> {
    if tex_start + tex_len <= dst_start {
        let (left, right) = vram.split_at_mut(dst_start);
        Some((&left[tex_start..tex_start + tex_len], &mut right[..dst_len]))
    } else if dst_start + dst_len <= tex_start {
        let (left, right) = vram.split_at_mut(tex_start);
        Some((&right[..tex_len], &mut left[dst_start..dst_start + dst_len]))
    } else {
        None
    }
}

/// Fetch a 4bpp texture nibble (`0..16`) at `(u, v)` with optional texture window masking.
///
/// Since `tex.page_y` is `0` or `256` and `tex.page_x <= 960` while `tu >> 2 <= 63` and `tv <= 255`,
/// `page_y + tv < 512` and `page_x + (tu >> 2) < 1024` always hold without wrap masks.
#[inline(always)]
fn sample_nibble_4bpp<const HAS_TEXWIN: bool>(
    vram: &[u16; VRAM_HALFWORD_COUNT],
    tex: &TexParams,
    u: i32,
    v: i32,
) -> usize {
    let tu = if HAS_TEXWIN { ((u as u8) & tex.win_mask_x) | tex.win_off_x } else { u as u8 };
    let tv = if HAS_TEXWIN { ((v as u8) & tex.win_mask_y) | tex.win_off_y } else { v as u8 };
    let word = vram[((tex.page_y + usize::from(tv)) << 10) | (tex.page_x + usize::from(tu >> 2))];
    usize::from((word >> ((tu & 3) << 2)) & 0xF)
}

/// Fetch a 4bpp texture nibble (`0..16`) from a 256-row half-VRAM slice (`tex_half.len() == 262_144`).
#[inline(always)]
fn sample_nibble_4bpp_half<const HAS_TEXWIN: bool>(
    tex_half: &[u16],
    tex: &TexParams,
    u: i32,
    v: i32,
) -> usize {
    let tu = if HAS_TEXWIN { ((u as u8) & tex.win_mask_x) | tex.win_off_x } else { u as u8 };
    let tv = if HAS_TEXWIN { ((v as u8) & tex.win_mask_y) | tex.win_off_y } else { v as u8 };
    let word = tex_half[(usize::from(tv) << 10) | (tex.page_x + usize::from(tu >> 2))];
    usize::from((word >> ((tu & 3) << 2)) & 0xF)
}

/// Sample a texel at `(u, v)` with compile-time depth, texture-window, and 4bpp CLUT cache control.
#[inline(always)]
fn sample_texel_fast<const DEPTH: u8, const HAS_TEXWIN: bool, const CACHE_CLUT: bool>(
    vram: &[u16; VRAM_HALFWORD_COUNT],
    tex: &TexParams,
    clut16: &[u16; 16],
    u: i32,
    v: i32,
) -> u16 {
    let tu = if HAS_TEXWIN { ((u as u8) & tex.win_mask_x) | tex.win_off_x } else { u as u8 };
    let tv = if HAS_TEXWIN { ((v as u8) & tex.win_mask_y) | tex.win_off_y } else { v as u8 };
    let vy = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
    let row = vy << 10;

    match DEPTH {
        // 4-bit CLUT (cached on stack when `CACHE_CLUT` is true)
        0 => {
            let vx = (tex.page_x + usize::from(tu >> 2)) & (VRAM_WIDTH - 1);
            let word = vram[row | vx];
            let idx = usize::from((word >> ((tu & 3) << 2)) & 0xF);
            if CACHE_CLUT {
                clut16[idx]
            } else {
                let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                vram[((tex.clut_y & (VRAM_HEIGHT - 1)) << 10) | cx]
            }
        }
        // 8-bit CLUT
        1 => {
            let vx = (tex.page_x + usize::from(tu >> 1)) & (VRAM_WIDTH - 1);
            let word = vram[row | vx];
            let idx = usize::from((word >> ((tu & 1) << 3)) & 0xFF);
            let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
            vram[((tex.clut_y & (VRAM_HEIGHT - 1)) << 10) | cx]
        }
        // 15-bit direct
        _ => {
            let vx = (tex.page_x + usize::from(tu)) & (VRAM_WIDTH - 1);
            vram[row | vx]
        }
    }
}

/// Modulate a non-zero 15-bit texel by constant `(r, g, b)` without dithering (used by rectangles).
#[inline(always)]
fn modulate_texel_nodither(texel: u16, r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let r5 = ((i32::from(texel & 0x1F) * r) >> 7).min(31);
    let g5 = ((i32::from((texel >> 5) & 0x1F) * g) >> 7).min(31);
    let b5 = ((i32::from((texel >> 10) & 0x1F) * b) >> 7).min(31);
    (r5, g5, b5)
}

/// Fill a single scanline span with semi-transparent flat `(r5, g5, b5)` using const `MODE`.
#[inline(always)]
fn fill_span_flat_semi<const MODE: u8>(
    dst: &mut [u16],
    r5: i32,
    g5: i32,
    b5: i32,
    mask: u16,
    check_mask: bool,
) {
    if !check_mask {
        for slot in dst {
            let (fr, fg, fb) = blend_5bit(*slot, r5, g5, b5, MODE);
            *slot = pack_rgb555(fr, fg, fb, mask);
        }
    } else {
        for slot in dst {
            let bg = *slot;
            if (bg & 0x8000) == 0 {
                let (fr, fg, fb) = blend_5bit(bg, r5, g5, b5, MODE);
                *slot = pack_rgb555(fr, fg, fb, mask);
            }
        }
    }
}

impl Gpu {
    /// Write one rasterized pixel to VRAM at `(x, y)` respecting mask bit, dithering,
    /// and semi-transparency.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn plot_pixel(
        &mut self,
        x: usize,
        y: usize,
        mut r8: i32,
        mut g8: i32,
        mut b8: i32,
        semi_trans: bool,
        blend_mode: u8,
        dither: bool,
        tex_mask_bit: u16,
    ) {
        let idx = ((y & (VRAM_HEIGHT - 1)) << 10) | (x & (VRAM_WIDTH - 1));
        let bg = if self.check_mask_bit || semi_trans { self.vram[idx] } else { 0 };
        if self.check_mask_bit && (bg & 0x8000) != 0 {
            return;
        }

        if dither {
            let d = DITHER_TABLE[y & 3][x & 3];
            r8 = (r8 + d).clamp(0, 255);
            g8 = (g8 + d).clamp(0, 255);
            b8 = (b8 + d).clamp(0, 255);
        }

        let mut r5 = r8 >> 3;
        let mut g5 = g8 >> 3;
        let mut b5 = b8 >> 3;

        if semi_trans {
            (r5, g5, b5) = blend_5bit(bg, r5, g5, b5, blend_mode);
        }

        let mask = tex_mask_bit | if self.set_mask_bit { 0x8000 } else { 0 };
        self.vram[idx] = pack_rgb555(r5, g5, b5, mask);
    }

    /// Write one 24-bit True Color pixel into both `tc_vram` and canonical 15-bit `vram`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn plot_pixel_tc24(
        &mut self,
        x: usize,
        y: usize,
        mut r8: i32,
        mut g8: i32,
        mut b8: i32,
        semi_trans: bool,
        blend_mode: u8,
        tex_mask_bit: bool,
    ) {
        let Some(tc) = self.tc_vram.as_deref_mut() else {
            return;
        };
        let idx = ((y & (VRAM_HEIGHT - 1)) << 10) | (x & (VRAM_WIDTH - 1));
        let bg_word = tc[idx];
        if self.check_mask_bit && tc24_mask_set(bg_word) {
            return;
        }
        r8 = r8.clamp(0, 255);
        g8 = g8.clamp(0, 255);
        b8 = b8.clamp(0, 255);
        if semi_trans {
            let (br, bg_c, bb) = unpack_tc24_rgb(bg_word);
            (r8, g8, b8) = blend_8bit(br, bg_c, bb, r8, g8, b8, blend_mode);
        }
        let out_mask = tex_mask_bit || self.set_mask_bit;
        tc[idx] = pack_tc24(r8, g8, b8, out_mask);
        self.vram[idx] = pack_rgb555(r8 >> 3, g8 >> 3, b8 >> 3, if out_mask { 0x8000 } else { 0 });
    }

    /// Build [`TexParams`] from current texture window state plus polygon/draw-mode tpage & clut.
    #[inline]
    pub(crate) fn make_tex_params(&self, tpage: u16, clut: u16) -> TexParams {
        let mask_x = self.texwin_mask_x << 3;
        let mask_y = self.texwin_mask_y << 3;
        TexParams {
            page_x: usize::from(tpage & 0xF) * 64,
            page_y: usize::from((tpage >> 4) & 1) * 256,
            depth: ((tpage >> 7) & 3) as u8,
            blend_mode: ((tpage >> 5) & 3) as u8,
            clut_x: usize::from(clut & 0x3F) * 16,
            clut_y: usize::from((clut >> 6) & 0x1FF),
            win_mask_x: !mask_x,
            win_mask_y: !mask_y,
            win_off_x: (self.texwin_off_x & self.texwin_mask_x) << 3,
            win_off_y: (self.texwin_off_y & self.texwin_mask_y) << 3,
        }
    }

    /// Rasterize a single triangle `(v0, v1, v2)` with exact PlayStation fill rules,
    /// clipping, shading, texturing, dithering, and semi-transparency.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_triangle(
        &mut self,
        v0: Vertex,
        mut v1: Vertex,
        mut v2: Vertex,
        gouraud: bool,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        tex: &TexParams,
    ) {
        // Hardware vertex span limit: reject triangles wider than 1023 or taller than 511.
        // Checking this before `edge_i32` guarantees all coordinate deltas fit in `(-1024..1024)`
        // and `(-512..512)`, so every edge function value fits comfortably in `i32`.
        let raw_min_x = v0.x.min(v1.x).min(v2.x);
        let raw_max_x = v0.x.max(v1.x).max(v2.x);
        let raw_min_y = v0.y.min(v1.y).min(v2.y);
        let raw_max_y = v0.y.max(v1.y).max(v2.y);
        if (raw_max_x - raw_min_x) >= 1024 || (raw_max_y - raw_min_y) >= 512 {
            return;
        }

        // Compute signed area (2x triangle area). Orient CCW (positive area) for half-space tests.
        let mut area = edge_i32(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if area == 0 {
            return;
        }
        if area < 0 {
            core::mem::swap(&mut v1, &mut v2);
            area = -area;
        }

        // Clip bounding box to drawing area and VRAM bounds.
        let clip_x1 = self.draw_area_x1.max(0);
        let clip_y1 = self.draw_area_y1.max(0);
        let clip_x2 = self.draw_area_x2.min((VRAM_WIDTH - 1) as i32);
        let clip_y2 = self.draw_area_y2.min((VRAM_HEIGHT - 1) as i32);
        if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
            return;
        }

        let min_x = raw_min_x.max(clip_x1);
        let max_x = raw_max_x.min(clip_x2);
        let min_y = raw_min_y.max(clip_y1);
        let max_y = raw_max_y.min(clip_y2);
        if min_x > max_x || min_y > max_y {
            return;
        }

        // Edge step increments for `edge(a, b, p)`.
        let a12 = v1.y - v2.y;
        let b12 = v2.x - v1.x;
        let a20 = v2.y - v0.y;
        let b20 = v0.x - v2.x;
        let a01 = v0.y - v1.y;
        let b01 = v1.x - v0.x;

        let bias0 = edge_bias_i32(v1.x, v1.y, v2.x, v2.y);
        let bias1 = edge_bias_i32(v2.x, v2.y, v0.x, v0.y);
        let bias2 = edge_bias_i32(v0.x, v0.y, v1.x, v1.y);

        // Evaluate unbiased edge functions at (min_x, min_y) for initial attribute interpolation.
        let w0_init = edge_i32(v1.x, v1.y, v2.x, v2.y, min_x, min_y);
        let w1_init = edge_i32(v2.x, v2.y, v0.x, v0.y, min_x, min_y);
        let w2_init = edge_i32(v0.x, v0.y, v1.x, v1.y, min_x, min_y);

        // Bake top-left biases into row edge values so scanline span tests are simply `>= 0`.
        let edges = TriEdges {
            min_x,
            max_dx: max_x - min_x,
            min_y,
            max_y,
            w0_row: w0_init + bias0,
            w1_row: w1_init + bias1,
            w2_row: w2_init + bias2,
            a12,
            b12,
            a20,
            b20,
            a01,
            b01,
            inv12: INV_EDGE_512[a12.unsigned_abs() as usize],
            inv20: INV_EDGE_512[a20.unsigned_abs() as usize],
            inv01: INV_EDGE_512[a01.unsigned_abs() as usize],
        };

        let set_mask = if self.set_mask_bit { 0x8000 } else { 0 };
        let check_mask = self.check_mask_bit;

        // Polygons are dithered only when DTD is set AND (Gouraud or modulated texture)
        // AND dithering has not been disabled by `ColorPrecision::NoDither15Bit`.
        let dither = self.dither
            && self.render_config.color_precision != ColorPrecision::NoDither15Bit
            && (gouraud || (textured && !raw_tex));
        let const_rgb = v0.r == v1.r
            && v0.r == v2.r
            && v0.g == v1.g
            && v0.g == v2.g
            && v0.b == v1.b
            && v0.b == v2.b;

        // Fast path: flat untextured triangle (or constant-color untextured Gouraud with dither off).
        if self.tc_vram.is_none() && !textured && (!gouraud || (const_rgb && !dither)) {
            let r5 = v0.r >> 3;
            let g5 = v0.g >> 3;
            let b5 = v0.b >> 3;
            if !semi_trans {
                let px = pack_rgb555(r5, g5, b5, set_mask);
                self.draw_triangle_flat_opaque(edges, px, check_mask);
            } else {
                let blend_mode = self.semi_trans_mode & 3;
                match blend_mode {
                    0 => self.draw_triangle_flat_semi::<0>(edges, r5, g5, b5, set_mask, check_mask),
                    1 => self.draw_triangle_flat_semi::<1>(edges, r5, g5, b5, set_mask, check_mask),
                    2 => self.draw_triangle_flat_semi::<2>(edges, r5, g5, b5, set_mask, check_mask),
                    _ => self.draw_triangle_flat_semi::<3>(edges, r5, g5, b5, set_mask, check_mask),
                }
            }
            return;
        }

        let blend_mode = if textured { tex.blend_mode } else { self.semi_trans_mode };

        // Precompute fixed-point attribute gradients (20.12 fixed point) using a single
        // exact 63-bit reciprocal of `area` (`1 <= area <= 1_045_506`), replacing up to
        // 15 hardware 64-bit divisions with 1 division + single-cycle widening multiplies.
        let inv_area = (1u64 << 63).div_ceil(area as u64);
        let a12_64 = i64::from(a12);
        let b12_64 = i64::from(b12);
        let a20_64 = i64::from(a20);
        let b20_64 = i64::from(b20);
        let w0_64 = i64::from(w0_init);
        let w1_64 = i64::from(w1_init);
        let w2_64 = i64::from(w2_init);

        let needs_gouraud_rgb = gouraud && !const_rgb && (!textured || !raw_tex);
        let (r_dx, r_dy, g_dx, g_dy, b_dx, b_dy, r_row, g_row, b_row) = if needs_gouraud_rgb {
            let dr02 = i64::from(v0.r - v2.r);
            let dr12 = i64::from(v1.r - v2.r);
            let dg02 = i64::from(v0.g - v2.g);
            let dg12 = i64::from(v1.g - v2.g);
            let db02 = i64::from(v0.b - v2.b);
            let db12 = i64::from(v1.b - v2.b);

            let dr_dx = div_by_area_exact((dr02 * a12_64 + dr12 * a20_64) << 12, inv_area);
            let dr_dy = div_by_area_exact((dr02 * b12_64 + dr12 * b20_64) << 12, inv_area);
            let dg_dx = div_by_area_exact((dg02 * a12_64 + dg12 * a20_64) << 12, inv_area);
            let dg_dy = div_by_area_exact((dg02 * b12_64 + dg12 * b20_64) << 12, inv_area);
            let db_dx = div_by_area_exact((db02 * a12_64 + db12 * a20_64) << 12, inv_area);
            let db_dy = div_by_area_exact((db02 * b12_64 + db12 * b20_64) << 12, inv_area);

            let r0 = div_by_area_exact(
                (i64::from(v0.r) * w0_64 + i64::from(v1.r) * w1_64 + i64::from(v2.r) * w2_64) << 12,
                inv_area,
            )
            .wrapping_add(0x800);
            let g0 = div_by_area_exact(
                (i64::from(v0.g) * w0_64 + i64::from(v1.g) * w1_64 + i64::from(v2.g) * w2_64) << 12,
                inv_area,
            )
            .wrapping_add(0x800);
            let b0 = div_by_area_exact(
                (i64::from(v0.b) * w0_64 + i64::from(v1.b) * w1_64 + i64::from(v2.b) * w2_64) << 12,
                inv_area,
            )
            .wrapping_add(0x800);
            (dr_dx, dr_dy, dg_dx, dg_dy, db_dx, db_dy, r0, g0, b0)
        } else {
            (0, 0, 0, 0, 0, 0, (v0.r << 12) + 0x800, (v0.g << 12) + 0x800, (v0.b << 12) + 0x800)
        };

        let (u_dx, u_dy, v_dx, v_dy, u_row, v_row) = if textured {
            let du02 = i64::from(v0.u - v2.u);
            let du12 = i64::from(v1.u - v2.u);
            let dv02 = i64::from(v0.v - v2.v);
            let dv12 = i64::from(v1.v - v2.v);

            let du_dx = div_by_area_exact((du02 * a12_64 + du12 * a20_64) << 12, inv_area);
            let du_dy = div_by_area_exact((du02 * b12_64 + du12 * b20_64) << 12, inv_area);
            let dv_dx = div_by_area_exact((dv02 * a12_64 + dv12 * a20_64) << 12, inv_area);
            let dv_dy = div_by_area_exact((dv02 * b12_64 + dv12 * b20_64) << 12, inv_area);

            let u0 = div_by_area_exact(
                (i64::from(v0.u) * w0_64 + i64::from(v1.u) * w1_64 + i64::from(v2.u) * w2_64) << 12,
                inv_area,
            )
            .wrapping_add(0x800);
            let v0_val = div_by_area_exact(
                (i64::from(v0.v) * w0_64 + i64::from(v1.v) * w1_64 + i64::from(v2.v) * w2_64) << 12,
                inv_area,
            )
            .wrapping_add(0x800);
            (du_dx, du_dy, dv_dx, dv_dy, u0, v0_val)
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        let grads = TriGrads {
            r_row,
            g_row,
            b_row,
            r_dx,
            r_dy,
            g_dx,
            g_dy,
            b_dx,
            b_dy,
            u_row,
            v_row,
            u_dx,
            u_dy,
            v_dx,
            v_dy,
        };

        if self.tc_vram.is_some() {
            self.draw_triangle_tc24(
                edges,
                grads,
                (v0.r.clamp(0, 255), v0.g.clamp(0, 255), v0.b.clamp(0, 255)),
                needs_gouraud_rgb,
                textured,
                raw_tex,
                semi_trans,
                blend_mode,
                tex,
            );
            return;
        }

        if !textured {
            if !check_mask {
                match (semi_trans, dither) {
                    (false, false) => self
                        .draw_triangle_gouraud::<false, false>(edges, grads, blend_mode, set_mask),
                    (false, true) => self
                        .draw_triangle_gouraud::<false, true>(edges, grads, blend_mode, set_mask),
                    (true, false) => self
                        .draw_triangle_gouraud::<true, false>(edges, grads, blend_mode, set_mask),
                    (true, true) => {
                        self.draw_triangle_gouraud::<true, true>(edges, grads, blend_mode, set_mask)
                    }
                }
            } else {
                self.draw_triangle_gouraud_masked(
                    edges, grads, semi_trans, dither, blend_mode, set_mask,
                );
            }
            return;
        }

        // Textured triangle dispatch. Constant-color Gouraud modulated triangles have
        // `r_dx = .. = 0` and identical dithering to flat modulated triangles, so demoting
        // `eff_gouraud = false` routes them into the pre-modulated 4bpp flat LUT path bit-exactly.
        let eff_gouraud = gouraud && !const_rgb;
        let no_texwin = tex.win_mask_x == 0xFF
            && tex.win_mask_y == 0xFF
            && tex.win_off_x == 0
            && tex.win_off_y == 0;
        let clut_overlaps = tex.depth <= 1
            && clut_overlaps_rect(
                tex,
                min_x as usize,
                max_x as usize,
                min_y as usize,
                max_y as usize,
            );
        let flat_rgb = (v0.r.clamp(0, 255), v0.g.clamp(0, 255), v0.b.clamp(0, 255));

        if !check_mask && !clut_overlaps {
            if no_texwin {
                self.draw_triangle_tex_unmasked::<false>(
                    edges,
                    grads,
                    flat_rgb,
                    eff_gouraud,
                    raw_tex,
                    semi_trans,
                    dither,
                    blend_mode,
                    set_mask,
                    tex,
                );
            } else {
                self.draw_triangle_tex_unmasked::<true>(
                    edges,
                    grads,
                    flat_rgb,
                    eff_gouraud,
                    raw_tex,
                    semi_trans,
                    dither,
                    blend_mode,
                    set_mask,
                    tex,
                );
            }
            return;
        }

        // General span-based textured fallback (mask check or self-overlapping 4bpp CLUT).
        let clut16 = if tex.depth == 0 && !clut_overlaps {
            load_clut16(&self.vram, tex)
        } else {
            [0u16; 16]
        };
        match tex.depth.min(2) {
            0 if !clut_overlaps => self.draw_triangle_tex_general::<0, true>(
                edges, grads, flat_rgb, gouraud, raw_tex, semi_trans, dither, blend_mode, set_mask,
                tex, &clut16,
            ),
            0 => self.draw_triangle_tex_general::<0, false>(
                edges, grads, flat_rgb, gouraud, raw_tex, semi_trans, dither, blend_mode, set_mask,
                tex, &clut16,
            ),
            1 => self.draw_triangle_tex_general::<1, false>(
                edges, grads, flat_rgb, gouraud, raw_tex, semi_trans, dither, blend_mode, set_mask,
                tex, &clut16,
            ),
            _ => self.draw_triangle_tex_general::<2, false>(
                edges, grads, flat_rgb, gouraud, raw_tex, semi_trans, dither, blend_mode, set_mask,
                tex, &clut16,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_unmasked<const HAS_TEXWIN: bool>(
        &mut self,
        edges: TriEdges,
        grads: TriGrads,
        flat_rgb: (i32, i32, i32),
        gouraud: bool,
        raw_tex: bool,
        semi_trans: bool,
        dither: bool,
        blend_mode: u8,
        set_mask: u16,
        tex: &TexParams,
    ) {
        let clut16 = if tex.depth == 0 { load_clut16(&self.vram, tex) } else { [0u16; 16] };
        // If a 4bpp semi-transparent triangle has no CLUT entry with STP (bit 15) set,
        // no pixel can ever blend, so it is bit-identical to an opaque textured draw.
        let eff_semi = semi_trans && !(tex.depth == 0 && clut16.iter().all(|&c| (c & 0x8000) == 0));
        if raw_tex {
            match (tex.depth.min(2), eff_semi) {
                (0, false) => self.draw_triangle_tex_raw::<0, false, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
                (0, true) => self.draw_triangle_tex_raw::<0, true, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
                (1, false) => self.draw_triangle_tex_raw::<1, false, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
                (1, true) => self.draw_triangle_tex_raw::<1, true, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
                (_, false) => self.draw_triangle_tex_raw::<2, false, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
                (_, true) => self.draw_triangle_tex_raw::<2, true, HAS_TEXWIN>(
                    edges, grads, tex, &clut16, blend_mode, set_mask,
                ),
            }
        } else if !eff_semi {
            match (tex.depth.min(2), gouraud, dither) {
                (0, false, false) => self
                    .draw_triangle_tex_mod_opaque_4bpp_flat::<false, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (0, false, true) => self
                    .draw_triangle_tex_mod_opaque_4bpp_flat::<true, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (0, true, false) => self
                    .draw_triangle_tex_mod_opaque_4bpp_gouraud::<false, HAS_TEXWIN>(
                        edges, grads, tex, &clut16, set_mask,
                    ),
                (0, true, true) => self
                    .draw_triangle_tex_mod_opaque_4bpp_gouraud::<true, HAS_TEXWIN>(
                        edges, grads, tex, &clut16, set_mask,
                    ),
                (1, false, false) => self
                    .draw_triangle_tex_mod_opaque::<1, false, false, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (1, false, true) => self
                    .draw_triangle_tex_mod_opaque::<1, false, true, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (1, true, false) => self
                    .draw_triangle_tex_mod_opaque::<1, true, false, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (1, true, true) => self.draw_triangle_tex_mod_opaque::<1, true, true, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, set_mask,
                ),
                (_, false, false) => self
                    .draw_triangle_tex_mod_opaque::<2, false, false, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (_, false, true) => self
                    .draw_triangle_tex_mod_opaque::<2, false, true, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (_, true, false) => self
                    .draw_triangle_tex_mod_opaque::<2, true, false, HAS_TEXWIN>(
                        edges, grads, flat_rgb, tex, &clut16, set_mask,
                    ),
                (_, true, true) => self.draw_triangle_tex_mod_opaque::<2, true, true, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, set_mask,
                ),
            }
        } else {
            match (tex.depth.min(2), gouraud) {
                (0, false) => self.draw_triangle_tex_mod_semi::<0, false, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
                (0, true) => self.draw_triangle_tex_mod_semi::<0, true, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
                (1, false) => self.draw_triangle_tex_mod_semi::<1, false, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
                (1, true) => self.draw_triangle_tex_mod_semi::<1, true, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
                (_, false) => self.draw_triangle_tex_mod_semi::<2, false, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
                (_, true) => self.draw_triangle_tex_mod_semi::<2, true, HAS_TEXWIN>(
                    edges, grads, flat_rgb, tex, &clut16, dither, blend_mode, set_mask,
                ),
            }
        }
    }

    fn draw_triangle_flat_opaque(&mut self, mut e: TriEdges, px: u16, check_mask: bool) {
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let row = (y as usize) * VRAM_WIDTH;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dst = &mut self.vram[row + x_start..=row + x_end];
                if !check_mask {
                    dst.fill(px);
                } else {
                    for slot in dst {
                        if (*slot & 0x8000) == 0 {
                            *slot = px;
                        }
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
        }
    }

    fn draw_triangle_flat_semi<const MODE: u8>(
        &mut self,
        mut e: TriEdges,
        r5: i32,
        g5: i32,
        b5: i32,
        mask: u16,
        check_mask: bool,
    ) {
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let row = (y as usize) * VRAM_WIDTH;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                fill_span_flat_semi::<MODE>(
                    &mut self.vram[row + x_start..=row + x_end],
                    r5,
                    g5,
                    b5,
                    mask,
                    check_mask,
                );
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
        }
    }

    fn draw_triangle_gouraud<const SEMI_TRANS: bool, const DITHER: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        blend_mode: u8,
        set_mask: u16,
    ) {
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut r_cur = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                let mut g_cur = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                let mut b_cur = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                let row = (y as usize) * VRAM_WIDTH;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let dst = &mut self.vram[row + x_start..=row + x_end];
                let rgb_in_range =
                    span_rgb_in_range(r_cur, g_cur, b_cur, d_end - d_start, g.r_dx, g.g_dx, g.b_dx);

                if !SEMI_TRANS {
                    if DITHER {
                        if rgb_in_range {
                            let dither_signed = DITHER_TABLE[(y as usize) & 3];
                            let x_phase = x_start & 3;
                            let d_vec = [
                                dither_signed[x_phase],
                                dither_signed[(x_phase + 1) & 3],
                                dither_signed[(x_phase + 2) & 3],
                                dither_signed[(x_phase + 3) & 3],
                            ];
                            let (chunks, tail) = dst.as_chunks_mut::<4>();
                            if !chunks.is_empty() {
                                let r_step4 = g.r_dx.wrapping_mul(4);
                                let g_step4 = g.g_dx.wrapping_mul(4);
                                let b_step4 = g.b_dx.wrapping_mul(4);
                                let mut rv = [
                                    r_cur,
                                    r_cur.wrapping_add(g.r_dx),
                                    r_cur.wrapping_add(g.r_dx.wrapping_mul(2)),
                                    r_cur.wrapping_add(g.r_dx.wrapping_mul(3)),
                                ];
                                let mut gv = [
                                    g_cur,
                                    g_cur.wrapping_add(g.g_dx),
                                    g_cur.wrapping_add(g.g_dx.wrapping_mul(2)),
                                    g_cur.wrapping_add(g.g_dx.wrapping_mul(3)),
                                ];
                                let mut bv = [
                                    b_cur,
                                    b_cur.wrapping_add(g.b_dx),
                                    b_cur.wrapping_add(g.b_dx.wrapping_mul(2)),
                                    b_cur.wrapping_add(g.b_dx.wrapping_mul(3)),
                                ];
                                for chunk in chunks {
                                    for lane in 0..4 {
                                        let d = d_vec[lane];
                                        let r5 = ((rv[lane] >> 12) + d).clamp(0, 255) >> 3;
                                        let g5 = ((gv[lane] >> 12) + d).clamp(0, 255) >> 3;
                                        let b5 = ((bv[lane] >> 12) + d).clamp(0, 255) >> 3;
                                        chunk[lane] = (r5 as u16)
                                            | ((g5 as u16) << 5)
                                            | ((b5 as u16) << 10)
                                            | set_mask;
                                        rv[lane] = rv[lane].wrapping_add(r_step4);
                                        gv[lane] = gv[lane].wrapping_add(g_step4);
                                        bv[lane] = bv[lane].wrapping_add(b_step4);
                                    }
                                }
                                r_cur = rv[0];
                                g_cur = gv[0];
                                b_cur = bv[0];
                            }
                            for (i, slot) in tail.iter_mut().enumerate() {
                                let d4 = dither_row[(x_phase + i) & 3];
                                *slot = DITHER_CLAMP5_R[((r_cur >> 12) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G[((g_cur >> 12) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_B[((b_cur >> 12) + d4) as usize & 0x1FF]
                                    | set_mask;
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                        } else {
                            for (i, slot) in dst.iter_mut().enumerate() {
                                let d4 = dither_row[(x_start + i) & 3];
                                let r8 = (r_cur >> 12).clamp(0, 255);
                                let g8 = (g_cur >> 12).clamp(0, 255);
                                let b8 = (b_cur >> 12).clamp(0, 255);
                                *slot = DITHER_CLAMP5_R[(r8 + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G[(g8 + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_B[(b8 + d4) as usize & 0x1FF]
                                    | set_mask;
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                        }
                    } else if rgb_in_range {
                        let (chunks, tail) = dst.as_chunks_mut::<4>();
                        if !chunks.is_empty() {
                            let r_step4 = g.r_dx.wrapping_mul(4);
                            let g_step4 = g.g_dx.wrapping_mul(4);
                            let b_step4 = g.b_dx.wrapping_mul(4);
                            let mut rv = [
                                r_cur,
                                r_cur.wrapping_add(g.r_dx),
                                r_cur.wrapping_add(g.r_dx.wrapping_mul(2)),
                                r_cur.wrapping_add(g.r_dx.wrapping_mul(3)),
                            ];
                            let mut gv = [
                                g_cur,
                                g_cur.wrapping_add(g.g_dx),
                                g_cur.wrapping_add(g.g_dx.wrapping_mul(2)),
                                g_cur.wrapping_add(g.g_dx.wrapping_mul(3)),
                            ];
                            let mut bv = [
                                b_cur,
                                b_cur.wrapping_add(g.b_dx),
                                b_cur.wrapping_add(g.b_dx.wrapping_mul(2)),
                                b_cur.wrapping_add(g.b_dx.wrapping_mul(3)),
                            ];
                            for chunk in chunks {
                                for lane in 0..4 {
                                    chunk[lane] = ((rv[lane] >> 15) as u16)
                                        | (((gv[lane] >> 15) as u16) << 5)
                                        | (((bv[lane] >> 15) as u16) << 10)
                                        | set_mask;
                                    rv[lane] = rv[lane].wrapping_add(r_step4);
                                    gv[lane] = gv[lane].wrapping_add(g_step4);
                                    bv[lane] = bv[lane].wrapping_add(b_step4);
                                }
                            }
                            r_cur = rv[0];
                            g_cur = gv[0];
                            b_cur = bv[0];
                        }
                        for slot in tail {
                            *slot = ((r_cur >> 15) as u16)
                                | (((g_cur >> 15) as u16) << 5)
                                | (((b_cur >> 15) as u16) << 10)
                                | set_mask;
                            r_cur = r_cur.wrapping_add(g.r_dx);
                            g_cur = g_cur.wrapping_add(g.g_dx);
                            b_cur = b_cur.wrapping_add(g.b_dx);
                        }
                    } else {
                        for slot in dst {
                            let r5 = (r_cur >> 12).clamp(0, 255) >> 3;
                            let g5 = (g_cur >> 12).clamp(0, 255) >> 3;
                            let b5 = (b_cur >> 12).clamp(0, 255) >> 3;
                            *slot = pack_rgb555(r5, g5, b5, set_mask);
                            r_cur = r_cur.wrapping_add(g.r_dx);
                            g_cur = g_cur.wrapping_add(g.g_dx);
                            b_cur = b_cur.wrapping_add(g.b_dx);
                        }
                    }
                } else if rgb_in_range {
                    for (i, slot) in dst.iter_mut().enumerate() {
                        let (r5, g5, b5) = if DITHER {
                            let d4 = dither_row[(x_start + i) & 3];
                            (
                                i32::from(DITHER_CLAMP5_R[((r_cur >> 12) + d4) as usize & 0x1FF]),
                                i32::from(DITHER_CLAMP5_R[((g_cur >> 12) + d4) as usize & 0x1FF]),
                                i32::from(DITHER_CLAMP5_R[((b_cur >> 12) + d4) as usize & 0x1FF]),
                            )
                        } else {
                            (r_cur >> 15, g_cur >> 15, b_cur >> 15)
                        };
                        let (fr, fg, fb) = blend_5bit(*slot, r5, g5, b5, blend_mode);
                        *slot = pack_rgb555(fr, fg, fb, set_mask);
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                } else {
                    for (i, slot) in dst.iter_mut().enumerate() {
                        let r8 = (r_cur >> 12).clamp(0, 255);
                        let g8 = (g_cur >> 12).clamp(0, 255);
                        let b8 = (b_cur >> 12).clamp(0, 255);
                        let (r5, g5, b5) = if DITHER {
                            let d4 = dither_row[(x_start + i) & 3];
                            (
                                i32::from(DITHER_CLAMP5_R[(r8 + d4) as usize & 0x1FF]),
                                i32::from(DITHER_CLAMP5_R[(g8 + d4) as usize & 0x1FF]),
                                i32::from(DITHER_CLAMP5_R[(b8 + d4) as usize & 0x1FF]),
                            )
                        } else {
                            (r8 >> 3, g8 >> 3, b8 >> 3)
                        };
                        let (fr, fg, fb) = blend_5bit(*slot, r5, g5, b5, blend_mode);
                        *slot = pack_rgb555(fr, fg, fb, set_mask);
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.r_row = g.r_row.wrapping_add(g.r_dy);
            g.g_row = g.g_row.wrapping_add(g.g_dy);
            g.b_row = g.b_row.wrapping_add(g.b_dy);
        }
    }

    fn draw_triangle_gouraud_masked(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        semi_trans: bool,
        dither: bool,
        blend_mode: u8,
        set_mask: u16,
    ) {
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut r_cur = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                let mut g_cur = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                let mut b_cur = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                let row = (y as usize) * VRAM_WIDTH;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let dst = &mut self.vram[row + x_start..=row + x_end];

                for (i, slot) in dst.iter_mut().enumerate() {
                    let bg = *slot;
                    if (bg & 0x8000) == 0 {
                        let r8 = (r_cur >> 12).clamp(0, 255);
                        let g8 = (g_cur >> 12).clamp(0, 255);
                        let b8 = (b_cur >> 12).clamp(0, 255);
                        if !semi_trans && dither {
                            let d4 = dither_row[(x_start + i) & 3];
                            *slot = DITHER_CLAMP5_R[(r8 + d4) as usize & 0x1FF]
                                | DITHER_CLAMP5_G[(g8 + d4) as usize & 0x1FF]
                                | DITHER_CLAMP5_B[(b8 + d4) as usize & 0x1FF]
                                | set_mask;
                        } else {
                            let (mut r5, mut g5, mut b5) = if dither {
                                let d4 = dither_row[(x_start + i) & 3];
                                (
                                    i32::from(DITHER_CLAMP5_R[(r8 + d4) as usize & 0x1FF]),
                                    i32::from(DITHER_CLAMP5_R[(g8 + d4) as usize & 0x1FF]),
                                    i32::from(DITHER_CLAMP5_R[(b8 + d4) as usize & 0x1FF]),
                                )
                            } else {
                                (r8 >> 3, g8 >> 3, b8 >> 3)
                            };
                            if semi_trans {
                                (r5, g5, b5) = blend_5bit(bg, r5, g5, b5, blend_mode);
                            }
                            *slot = pack_rgb555(r5, g5, b5, set_mask);
                        }
                    }
                    r_cur = r_cur.wrapping_add(g.r_dx);
                    g_cur = g_cur.wrapping_add(g.g_dx);
                    b_cur = b_cur.wrapping_add(g.b_dx);
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.r_row = g.r_row.wrapping_add(g.r_dy);
            g.g_row = g.g_row.wrapping_add(g.g_dy);
            g.b_row = g.b_row.wrapping_add(g.b_dy);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_raw<const DEPTH: u8, const SEMI_TRANS: bool, const HAS_TEXWIN: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        tex: &TexParams,
        clut16: &[u16; 16],
        blend_mode: u8,
        set_mask: u16,
    ) {
        let vram = &mut *self.vram;
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;

                for x in x_start..=x_end {
                    let texel = sample_texel_fast::<DEPTH, HAS_TEXWIN, true>(
                        vram,
                        tex,
                        clut16,
                        u_cur >> 12,
                        v_cur >> 12,
                    );
                    if texel != 0 {
                        let dst_idx = row | (x & (VRAM_WIDTH - 1));
                        if SEMI_TRANS && (texel & 0x8000) != 0 {
                            let tr = i32::from(texel & 0x1F);
                            let tg = i32::from((texel >> 5) & 0x1F);
                            let tb = i32::from((texel >> 10) & 0x1F);
                            let (fr, fg, fb) = blend_5bit(vram[dst_idx], tr, tg, tb, blend_mode);
                            vram[dst_idx] = pack_rgb555(fr, fg, fb, 0x8000);
                        } else {
                            vram[dst_idx] = texel | set_mask;
                        }
                    }
                    u_cur = u_cur.wrapping_add(g.u_dx);
                    v_cur = v_cur.wrapping_add(g.v_dx);
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.u_row = g.u_row.wrapping_add(g.u_dy);
            g.v_row = g.v_row.wrapping_add(g.v_dy);
        }
    }

    /// 4bpp flat-shaded opaque modulated triangle using precomputed CLUT modulation/dither LUTs.
    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_mod_opaque_4bpp_flat<const DITHER: bool, const HAS_TEXWIN: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        flat_rgb: (i32, i32, i32),
        tex: &TexParams,
        clut16: &[u16; 16],
        set_mask: u16,
    ) {
        let (sr, sg, sb) = flat_rgb;
        let vram = &mut *self.vram;

        if !DITHER {
            let mut lut = [0u32; 16];
            let mut any_opaque = false;
            for i in 0..16 {
                let texel = clut16[i];
                if texel != 0 {
                    any_opaque = true;
                    let px = MOD_CLAMP5_R[((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F]
                        | MOD_CLAMP5_G
                            [((i32::from((texel >> 5) & 0x1F) * sg) >> 7) as usize & 0x3F]
                        | MOD_CLAMP5_B
                            [((i32::from((texel >> 10) & 0x1F) * sb) >> 7) as usize & 0x3F]
                        | (texel & 0x8000)
                        | set_mask;
                    lut[i] = 0x1_0000 | u32::from(px);
                }
            }
            if !any_opaque {
                return;
            }
            for y in e.min_y..=e.max_y {
                if let Some((d_start, d_end)) = e.span() {
                    let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                    let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                    let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                    let x_start = (e.min_x + d_start) as usize;
                    let x_end = (e.min_x + d_end) as usize;

                    for x in x_start..=x_end {
                        let nib =
                            sample_nibble_4bpp::<HAS_TEXWIN>(vram, tex, u_cur >> 12, v_cur >> 12);
                        let entry = lut[nib];
                        if entry != 0 {
                            vram[row | (x & (VRAM_WIDTH - 1))] = entry as u16;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                    }
                }
                e.w0_row += e.b12;
                e.w1_row += e.b20;
                e.w2_row += e.b01;
                g.u_row = g.u_row.wrapping_add(g.u_dy);
                g.v_row = g.v_row.wrapping_add(g.v_dy);
            }
            return;
        }

        let bbox_pixels = (e.max_y - e.min_y + 1) * (e.max_dx + 1);
        if bbox_pixels >= 96 {
            // Large triangle: precompute all 8 Bayer dither variants x 16 CLUT entries once.
            let mut dither_lut = [0u32; 128];
            let mut any_opaque = false;
            for i in 0..16 {
                let texel = clut16[i];
                if texel == 0 {
                    continue;
                }
                any_opaque = true;
                let mr = ((i32::from(texel & 0x1F) * sr) >> 4) as usize;
                let mg = ((i32::from((texel >> 5) & 0x1F) * sg) >> 4) as usize;
                let mb = ((i32::from((texel >> 10) & 0x1F) * sb) >> 4) as usize;
                let tag_mask = 0x1_0000u32 | u32::from((texel & 0x8000) | set_mask);
                for d4 in 0..8usize {
                    let px = DITHER_CLAMP5_R[(mr + d4) & 0x1FF]
                        | DITHER_CLAMP5_G[(mg + d4) & 0x1FF]
                        | DITHER_CLAMP5_B[(mb + d4) & 0x1FF];
                    dither_lut[(d4 << 4) | i] = tag_mask | u32::from(px);
                }
            }
            if !any_opaque {
                return;
            }
            for y in e.min_y..=e.max_y {
                if let Some((d_start, d_end)) = e.span() {
                    let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                    let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                    let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                    let x_start = (e.min_x + d_start) as usize;
                    let x_end = (e.min_x + d_end) as usize;
                    let dither_base = DITHER_LUT_ROW[(y as usize) & 3];

                    for x in x_start..=x_end {
                        let nib =
                            sample_nibble_4bpp::<HAS_TEXWIN>(vram, tex, u_cur >> 12, v_cur >> 12);
                        let entry = dither_lut[(dither_base[x & 3] | nib) & 0x7F];
                        if entry != 0 {
                            vram[row | (x & (VRAM_WIDTH - 1))] = entry as u16;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                    }
                }
                e.w0_row += e.b12;
                e.w1_row += e.b20;
                e.w2_row += e.b01;
                g.u_row = g.u_row.wrapping_add(g.u_dy);
                g.v_row = g.v_row.wrapping_add(g.v_dy);
            }
        } else {
            // Small triangle: pre-modulate only the 16 CLUT entries once, then dither via LUT.
            let mut mod_lut = [Clut4Entry::default(); 16];
            let mut opaque_mask = 0u16;
            for i in 0..16 {
                let texel = clut16[i];
                if texel != 0 {
                    opaque_mask |= 1u16 << i;
                    mod_lut[i] = Clut4Entry {
                        r: ((i32::from(texel & 0x1F) * sr) >> 4) as u16,
                        g: ((i32::from((texel >> 5) & 0x1F) * sg) >> 4) as u16,
                        b: ((i32::from((texel >> 10) & 0x1F) * sb) >> 4) as u16,
                        mask: (texel & 0x8000) | set_mask,
                    };
                }
            }
            if opaque_mask == 0 {
                return;
            }
            for y in e.min_y..=e.max_y {
                if let Some((d_start, d_end)) = e.span() {
                    let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                    let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                    let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                    let x_start = (e.min_x + d_start) as usize;
                    let x_end = (e.min_x + d_end) as usize;
                    let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];

                    for x in x_start..=x_end {
                        let nib =
                            sample_nibble_4bpp::<HAS_TEXWIN>(vram, tex, u_cur >> 12, v_cur >> 12);
                        if (opaque_mask & (1u16 << nib)) != 0 {
                            let c = mod_lut[nib];
                            let d4 = dither_row[x & 3] as usize;
                            vram[row | (x & (VRAM_WIDTH - 1))] = DITHER_CLAMP5_R
                                [(usize::from(c.r) + d4) & 0x1FF]
                                | DITHER_CLAMP5_G[(usize::from(c.g) + d4) & 0x1FF]
                                | DITHER_CLAMP5_B[(usize::from(c.b) + d4) & 0x1FF]
                                | c.mask;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                    }
                }
                e.w0_row += e.b12;
                e.w1_row += e.b20;
                e.w2_row += e.b01;
                g.u_row = g.u_row.wrapping_add(g.u_dy);
                g.v_row = g.v_row.wrapping_add(g.v_dy);
            }
        }
    }

    /// 4bpp Gouraud-shaded opaque modulated triangle with pre-unpacked CLUT and unclamped span fast path.
    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_mod_opaque_4bpp_gouraud<const DITHER: bool, const HAS_TEXWIN: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        tex: &TexParams,
        clut16: &[u16; 16],
        set_mask: u16,
    ) {
        let mut unpacked = [Clut4Entry::default(); 16];
        let mut opaque_mask = 0u16;
        for i in 0..16 {
            let texel = clut16[i];
            if texel != 0 {
                opaque_mask |= 1u16 << i;
                unpacked[i] = Clut4Entry {
                    r: texel & 0x1F,
                    g: (texel >> 5) & 0x1F,
                    b: (texel >> 10) & 0x1F,
                    mask: (texel & 0x8000) | set_mask,
                };
            }
        }
        if opaque_mask == 0 {
            return;
        }

        let vram = &mut *self.vram;
        let disjoint_halves =
            (tex.page_y == 256 && e.max_y < 256) || (tex.page_y == 0 && e.min_y >= 256);

        if disjoint_halves {
            let (tex_half, dst_half, y_off): (&[u16], &mut [u16], usize) = if tex.page_y == 256 {
                let (top, bot) = vram.split_at_mut(256 * VRAM_WIDTH);
                (bot, top, 0)
            } else {
                let (top, bot) = vram.split_at_mut(256 * VRAM_WIDTH);
                (top, bot, 256)
            };
            let all_opaque = opaque_mask == 0xFFFF;
            for y in e.min_y..=e.max_y {
                if let Some((d_start, d_end)) = e.span() {
                    let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                    let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                    let mut r_cur = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                    let mut g_cur = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                    let mut b_cur = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                    let row = ((y as usize) - y_off) << 10;
                    let x_start = (e.min_x + d_start) as usize;
                    let x_end = (e.min_x + d_end) as usize;
                    let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                    let dst = &mut dst_half[row + x_start..=row + x_end];
                    let rgb_in_range = span_rgb_in_range(
                        r_cur,
                        g_cur,
                        b_cur,
                        d_end - d_start,
                        g.r_dx,
                        g.g_dx,
                        g.b_dx,
                    );

                    if rgb_in_range && all_opaque {
                        if DITHER {
                            let x_phase = x_start & 3;
                            let d0 = dither_row[x_phase];
                            let d1 = dither_row[(x_phase + 1) & 3];
                            let d2 = dither_row[(x_phase + 2) & 3];
                            let d3 = dither_row[(x_phase + 3) & 3];
                            let (chunks, tail) = dst.as_chunks_mut::<4>();
                            for chunk in chunks {
                                let nib0 = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c0 = unpacked[nib0];
                                chunk[0] =
                                    DITHER_CLAMP5_R[(((i32::from(c0.r) * (r_cur >> 12)) >> 4) + d0)
                                        as usize
                                        & 0x1FF]
                                        | DITHER_CLAMP5_G[(((i32::from(c0.g) * (g_cur >> 12)) >> 4)
                                            + d0)
                                            as usize
                                            & 0x1FF]
                                        | DITHER_CLAMP5_B[(((i32::from(c0.b) * (b_cur >> 12)) >> 4)
                                            + d0)
                                            as usize
                                            & 0x1FF]
                                        | c0.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);

                                let nib1 = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c1 = unpacked[nib1];
                                chunk[1] =
                                    DITHER_CLAMP5_R[(((i32::from(c1.r) * (r_cur >> 12)) >> 4) + d1)
                                        as usize
                                        & 0x1FF]
                                        | DITHER_CLAMP5_G[(((i32::from(c1.g) * (g_cur >> 12)) >> 4)
                                            + d1)
                                            as usize
                                            & 0x1FF]
                                        | DITHER_CLAMP5_B[(((i32::from(c1.b) * (b_cur >> 12)) >> 4)
                                            + d1)
                                            as usize
                                            & 0x1FF]
                                        | c1.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);

                                let nib2 = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c2 = unpacked[nib2];
                                chunk[2] =
                                    DITHER_CLAMP5_R[(((i32::from(c2.r) * (r_cur >> 12)) >> 4) + d2)
                                        as usize
                                        & 0x1FF]
                                        | DITHER_CLAMP5_G[(((i32::from(c2.g) * (g_cur >> 12)) >> 4)
                                            + d2)
                                            as usize
                                            & 0x1FF]
                                        | DITHER_CLAMP5_B[(((i32::from(c2.b) * (b_cur >> 12)) >> 4)
                                            + d2)
                                            as usize
                                            & 0x1FF]
                                        | c2.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);

                                let nib3 = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c3 = unpacked[nib3];
                                chunk[3] =
                                    DITHER_CLAMP5_R[(((i32::from(c3.r) * (r_cur >> 12)) >> 4) + d3)
                                        as usize
                                        & 0x1FF]
                                        | DITHER_CLAMP5_G[(((i32::from(c3.g) * (g_cur >> 12)) >> 4)
                                            + d3)
                                            as usize
                                            & 0x1FF]
                                        | DITHER_CLAMP5_B[(((i32::from(c3.b) * (b_cur >> 12)) >> 4)
                                            + d3)
                                            as usize
                                            & 0x1FF]
                                        | c3.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                            for (i, slot) in tail.iter_mut().enumerate() {
                                let nib = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c = unpacked[nib];
                                let d4 = dither_row[(x_phase + i) & 3];
                                *slot = DITHER_CLAMP5_R[(((i32::from(c.r) * (r_cur >> 12)) >> 4)
                                    + d4)
                                    as usize
                                    & 0x1FF]
                                    | DITHER_CLAMP5_G[(((i32::from(c.g) * (g_cur >> 12)) >> 4) + d4)
                                        as usize
                                        & 0x1FF]
                                    | DITHER_CLAMP5_B[(((i32::from(c.b) * (b_cur >> 12)) >> 4) + d4)
                                        as usize
                                        & 0x1FF]
                                    | c.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                        } else {
                            for slot in dst {
                                let nib = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                    tex_half,
                                    tex,
                                    u_cur >> 12,
                                    v_cur >> 12,
                                );
                                let c = unpacked[nib];
                                *slot = MOD_CLAMP5_R
                                    [((i32::from(c.r) * (r_cur >> 12)) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G
                                        [((i32::from(c.g) * (g_cur >> 12)) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_B
                                        [((i32::from(c.b) * (b_cur >> 12)) >> 7) as usize & 0x3F]
                                    | c.mask;
                                u_cur = u_cur.wrapping_add(g.u_dx);
                                v_cur = v_cur.wrapping_add(g.v_dx);
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                        }
                    } else if rgb_in_range {
                        for (i, slot) in dst.iter_mut().enumerate() {
                            let nib = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                tex_half,
                                tex,
                                u_cur >> 12,
                                v_cur >> 12,
                            );
                            if (opaque_mask & (1u16 << nib)) != 0 {
                                let c = unpacked[nib];
                                let sr = r_cur >> 12;
                                let sg = g_cur >> 12;
                                let sb = b_cur >> 12;
                                *slot = if DITHER {
                                    let d4 = dither_row[(x_start + i) & 3];
                                    DITHER_CLAMP5_R
                                        [(((i32::from(c.r) * sr) >> 4) + d4) as usize & 0x1FF]
                                        | DITHER_CLAMP5_G
                                            [(((i32::from(c.g) * sg) >> 4) + d4) as usize & 0x1FF]
                                        | DITHER_CLAMP5_B
                                            [(((i32::from(c.b) * sb) >> 4) + d4) as usize & 0x1FF]
                                        | c.mask
                                } else {
                                    MOD_CLAMP5_R[((i32::from(c.r) * sr) >> 7) as usize & 0x3F]
                                        | MOD_CLAMP5_G[((i32::from(c.g) * sg) >> 7) as usize & 0x3F]
                                        | MOD_CLAMP5_B[((i32::from(c.b) * sb) >> 7) as usize & 0x3F]
                                        | c.mask
                                };
                            }
                            u_cur = u_cur.wrapping_add(g.u_dx);
                            v_cur = v_cur.wrapping_add(g.v_dx);
                            r_cur = r_cur.wrapping_add(g.r_dx);
                            g_cur = g_cur.wrapping_add(g.g_dx);
                            b_cur = b_cur.wrapping_add(g.b_dx);
                        }
                    } else {
                        for (i, slot) in dst.iter_mut().enumerate() {
                            let nib = sample_nibble_4bpp_half::<HAS_TEXWIN>(
                                tex_half,
                                tex,
                                u_cur >> 12,
                                v_cur >> 12,
                            );
                            if (opaque_mask & (1u16 << nib)) != 0 {
                                let c = unpacked[nib];
                                let sr = (r_cur >> 12).clamp(0, 255);
                                let sg = (g_cur >> 12).clamp(0, 255);
                                let sb = (b_cur >> 12).clamp(0, 255);
                                *slot = if DITHER {
                                    let d4 = dither_row[(x_start + i) & 3];
                                    DITHER_CLAMP5_R
                                        [(((i32::from(c.r) * sr) >> 4) + d4) as usize & 0x1FF]
                                        | DITHER_CLAMP5_G
                                            [(((i32::from(c.g) * sg) >> 4) + d4) as usize & 0x1FF]
                                        | DITHER_CLAMP5_B
                                            [(((i32::from(c.b) * sb) >> 4) + d4) as usize & 0x1FF]
                                        | c.mask
                                } else {
                                    MOD_CLAMP5_R[((i32::from(c.r) * sr) >> 7) as usize & 0x3F]
                                        | MOD_CLAMP5_G[((i32::from(c.g) * sg) >> 7) as usize & 0x3F]
                                        | MOD_CLAMP5_B[((i32::from(c.b) * sb) >> 7) as usize & 0x3F]
                                        | c.mask
                                };
                            }
                            u_cur = u_cur.wrapping_add(g.u_dx);
                            v_cur = v_cur.wrapping_add(g.v_dx);
                            r_cur = r_cur.wrapping_add(g.r_dx);
                            g_cur = g_cur.wrapping_add(g.g_dx);
                            b_cur = b_cur.wrapping_add(g.b_dx);
                        }
                    }
                }
                e.w0_row += e.b12;
                e.w1_row += e.b20;
                e.w2_row += e.b01;
                g.u_row = g.u_row.wrapping_add(g.u_dy);
                g.v_row = g.v_row.wrapping_add(g.v_dy);
                g.r_row = g.r_row.wrapping_add(g.r_dy);
                g.g_row = g.g_row.wrapping_add(g.g_dy);
                g.b_row = g.b_row.wrapping_add(g.b_dy);
            }
            return;
        }

        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                let mut r_cur = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                let mut g_cur = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                let mut b_cur = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let rgb_in_range =
                    span_rgb_in_range(r_cur, g_cur, b_cur, d_end - d_start, g.r_dx, g.g_dx, g.b_dx);

                if rgb_in_range {
                    for x in x_start..=x_end {
                        let nib =
                            sample_nibble_4bpp::<HAS_TEXWIN>(vram, tex, u_cur >> 12, v_cur >> 12);
                        if (opaque_mask & (1u16 << nib)) != 0 {
                            let c = unpacked[nib];
                            let sr = r_cur >> 12;
                            let sg = g_cur >> 12;
                            let sb = b_cur >> 12;
                            let px = if DITHER {
                                let d4 = dither_row[x & 3];
                                DITHER_CLAMP5_R
                                    [(((i32::from(c.r) * sr) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G
                                        [(((i32::from(c.g) * sg) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_B
                                        [(((i32::from(c.b) * sb) >> 4) + d4) as usize & 0x1FF]
                                    | c.mask
                            } else {
                                MOD_CLAMP5_R[((i32::from(c.r) * sr) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G[((i32::from(c.g) * sg) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_B[((i32::from(c.b) * sb) >> 7) as usize & 0x3F]
                                    | c.mask
                            };
                            vram[row | (x & (VRAM_WIDTH - 1))] = px;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                } else {
                    for x in x_start..=x_end {
                        let nib =
                            sample_nibble_4bpp::<HAS_TEXWIN>(vram, tex, u_cur >> 12, v_cur >> 12);
                        if (opaque_mask & (1u16 << nib)) != 0 {
                            let c = unpacked[nib];
                            let sr = (r_cur >> 12).clamp(0, 255);
                            let sg = (g_cur >> 12).clamp(0, 255);
                            let sb = (b_cur >> 12).clamp(0, 255);
                            let px = if DITHER {
                                let d4 = dither_row[x & 3];
                                DITHER_CLAMP5_R
                                    [(((i32::from(c.r) * sr) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G
                                        [(((i32::from(c.g) * sg) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_B
                                        [(((i32::from(c.b) * sb) >> 4) + d4) as usize & 0x1FF]
                                    | c.mask
                            } else {
                                MOD_CLAMP5_R[((i32::from(c.r) * sr) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G[((i32::from(c.g) * sg) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_B[((i32::from(c.b) * sb) >> 7) as usize & 0x3F]
                                    | c.mask
                            };
                            vram[row | (x & (VRAM_WIDTH - 1))] = px;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.u_row = g.u_row.wrapping_add(g.u_dy);
            g.v_row = g.v_row.wrapping_add(g.v_dy);
            g.r_row = g.r_row.wrapping_add(g.r_dy);
            g.g_row = g.g_row.wrapping_add(g.g_dy);
            g.b_row = g.b_row.wrapping_add(g.b_dy);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_mod_opaque<
        const DEPTH: u8,
        const GOURAUD: bool,
        const DITHER: bool,
        const HAS_TEXWIN: bool,
    >(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        flat_rgb: (i32, i32, i32),
        tex: &TexParams,
        clut16: &[u16; 16],
        set_mask: u16,
    ) {
        let vram = &mut *self.vram;
        let use_clut256 = DEPTH == 1 && (e.max_y - e.min_y + 1) * (e.max_dx + 1) >= 96;
        let clut256 = if use_clut256 { load_clut256(vram, tex) } else { [0u16; 256] };
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                let mut r_cur =
                    if GOURAUD { g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx)) } else { 0 };
                let mut g_cur =
                    if GOURAUD { g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx)) } else { 0 };
                let mut b_cur =
                    if GOURAUD { g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx)) } else { 0 };
                let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let rgb_in_range = !GOURAUD
                    || span_rgb_in_range(
                        r_cur,
                        g_cur,
                        b_cur,
                        d_end - d_start,
                        g.r_dx,
                        g.g_dx,
                        g.b_dx,
                    );

                if rgb_in_range {
                    for x in x_start..=x_end {
                        let texel = if DEPTH == 1 && use_clut256 {
                            let u8v = u_cur >> 12;
                            let v8v = v_cur >> 12;
                            let tu = if HAS_TEXWIN {
                                ((u8v as u8) & tex.win_mask_x) | tex.win_off_x
                            } else {
                                u8v as u8
                            };
                            let tv = if HAS_TEXWIN {
                                ((v8v as u8) & tex.win_mask_y) | tex.win_off_y
                            } else {
                                v8v as u8
                            };
                            let vx = (tex.page_x + usize::from(tu >> 1)) & (VRAM_WIDTH - 1);
                            let word = vram[((tex.page_y + usize::from(tv)) << 10) | vx];
                            let idx = usize::from((word >> ((tu & 1) << 3)) & 0xFF);
                            clut256[idx]
                        } else {
                            sample_texel_fast::<DEPTH, HAS_TEXWIN, true>(
                                vram,
                                tex,
                                clut16,
                                u_cur >> 12,
                                v_cur >> 12,
                            )
                        };
                        if texel != 0 {
                            let (sr, sg, sb) = if GOURAUD {
                                (r_cur >> 12, g_cur >> 12, b_cur >> 12)
                            } else {
                                flat_rgb
                            };
                            let mask = (texel & 0x8000) | set_mask;
                            let px = if DITHER {
                                let d4 = dither_row[x & 3];
                                DITHER_CLAMP5_R
                                    [(((i32::from(texel & 0x1F) * sr) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G[(((i32::from((texel >> 5) & 0x1F) * sg) >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | DITHER_CLAMP5_B[(((i32::from((texel >> 10) & 0x1F) * sb)
                                        >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | mask
                            } else {
                                MOD_CLAMP5_R[((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G[((i32::from((texel >> 5) & 0x1F) * sg) >> 7)
                                        as usize
                                        & 0x3F]
                                    | MOD_CLAMP5_B[((i32::from((texel >> 10) & 0x1F) * sb) >> 7)
                                        as usize
                                        & 0x3F]
                                    | mask
                            };
                            vram[row | (x & (VRAM_WIDTH - 1))] = px;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                        if GOURAUD {
                            r_cur = r_cur.wrapping_add(g.r_dx);
                            g_cur = g_cur.wrapping_add(g.g_dx);
                            b_cur = b_cur.wrapping_add(g.b_dx);
                        }
                    }
                } else {
                    for x in x_start..=x_end {
                        let texel = sample_texel_fast::<DEPTH, HAS_TEXWIN, true>(
                            vram,
                            tex,
                            clut16,
                            u_cur >> 12,
                            v_cur >> 12,
                        );
                        if texel != 0 {
                            let sr = (r_cur >> 12).clamp(0, 255);
                            let sg = (g_cur >> 12).clamp(0, 255);
                            let sb = (b_cur >> 12).clamp(0, 255);
                            let mask = (texel & 0x8000) | set_mask;
                            let px = if DITHER {
                                let d4 = dither_row[x & 3];
                                DITHER_CLAMP5_R
                                    [(((i32::from(texel & 0x1F) * sr) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G[(((i32::from((texel >> 5) & 0x1F) * sg) >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | DITHER_CLAMP5_B[(((i32::from((texel >> 10) & 0x1F) * sb)
                                        >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | mask
                            } else {
                                MOD_CLAMP5_R[((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G[((i32::from((texel >> 5) & 0x1F) * sg) >> 7)
                                        as usize
                                        & 0x3F]
                                    | MOD_CLAMP5_B[((i32::from((texel >> 10) & 0x1F) * sb) >> 7)
                                        as usize
                                        & 0x3F]
                                    | mask
                            };
                            vram[row | (x & (VRAM_WIDTH - 1))] = px;
                        }
                        u_cur = u_cur.wrapping_add(g.u_dx);
                        v_cur = v_cur.wrapping_add(g.v_dx);
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.u_row = g.u_row.wrapping_add(g.u_dy);
            g.v_row = g.v_row.wrapping_add(g.v_dy);
            if GOURAUD {
                g.r_row = g.r_row.wrapping_add(g.r_dy);
                g.g_row = g.g_row.wrapping_add(g.g_dy);
                g.b_row = g.b_row.wrapping_add(g.b_dy);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_mod_semi<const DEPTH: u8, const GOURAUD: bool, const HAS_TEXWIN: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        flat_rgb: (i32, i32, i32),
        tex: &TexParams,
        clut16: &[u16; 16],
        dither: bool,
        blend_mode: u8,
        set_mask: u16,
    ) {
        let vram = &mut *self.vram;
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                let mut r_cur =
                    if GOURAUD { g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx)) } else { 0 };
                let mut g_cur =
                    if GOURAUD { g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx)) } else { 0 };
                let mut b_cur =
                    if GOURAUD { g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx)) } else { 0 };
                let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let rgb_in_range = !GOURAUD
                    || span_rgb_in_range(
                        r_cur,
                        g_cur,
                        b_cur,
                        d_end - d_start,
                        g.r_dx,
                        g.g_dx,
                        g.b_dx,
                    );

                for x in x_start..=x_end {
                    let texel = sample_texel_fast::<DEPTH, HAS_TEXWIN, true>(
                        vram,
                        tex,
                        clut16,
                        u_cur >> 12,
                        v_cur >> 12,
                    );
                    if texel != 0 {
                        let (sr, sg, sb) = if GOURAUD {
                            if rgb_in_range {
                                (r_cur >> 12, g_cur >> 12, b_cur >> 12)
                            } else {
                                (
                                    (r_cur >> 12).clamp(0, 255),
                                    (g_cur >> 12).clamp(0, 255),
                                    (b_cur >> 12).clamp(0, 255),
                                )
                            }
                        } else {
                            flat_rgb
                        };
                        let tex_stp = texel & 0x8000;
                        let dst_idx = row | (x & (VRAM_WIDTH - 1));
                        if tex_stp != 0 {
                            let (r5, g5, b5) = if dither {
                                let d4 = dither_row[x & 3];
                                (
                                    i32::from(
                                        DITHER_CLAMP5_R[(((i32::from(texel & 0x1F) * sr) >> 4) + d4)
                                            as usize
                                            & 0x1FF],
                                    ),
                                    i32::from(
                                        DITHER_CLAMP5_R[(((i32::from((texel >> 5) & 0x1F) * sg)
                                            >> 4)
                                            + d4)
                                            as usize
                                            & 0x1FF],
                                    ),
                                    i32::from(
                                        DITHER_CLAMP5_R[(((i32::from((texel >> 10) & 0x1F) * sb)
                                            >> 4)
                                            + d4)
                                            as usize
                                            & 0x1FF],
                                    ),
                                )
                            } else {
                                (
                                    i32::from(
                                        MOD_CLAMP5_R
                                            [((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F],
                                    ),
                                    i32::from(
                                        MOD_CLAMP5_R[((i32::from((texel >> 5) & 0x1F) * sg) >> 7)
                                            as usize
                                            & 0x3F],
                                    ),
                                    i32::from(
                                        MOD_CLAMP5_R[((i32::from((texel >> 10) & 0x1F) * sb) >> 7)
                                            as usize
                                            & 0x3F],
                                    ),
                                )
                            };
                            let (fr, fg, fb) = blend_5bit(vram[dst_idx], r5, g5, b5, blend_mode);
                            vram[dst_idx] = pack_rgb555(fr, fg, fb, 0x8000);
                        } else if dither {
                            let d4 = dither_row[x & 3];
                            vram[dst_idx] = DITHER_CLAMP5_R
                                [(((i32::from(texel & 0x1F) * sr) >> 4) + d4) as usize & 0x1FF]
                                | DITHER_CLAMP5_G[(((i32::from((texel >> 5) & 0x1F) * sg) >> 4)
                                    + d4)
                                    as usize
                                    & 0x1FF]
                                | DITHER_CLAMP5_B[(((i32::from((texel >> 10) & 0x1F) * sb) >> 4)
                                    + d4)
                                    as usize
                                    & 0x1FF]
                                | set_mask;
                        } else {
                            vram[dst_idx] = MOD_CLAMP5_R
                                [((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F]
                                | MOD_CLAMP5_G
                                    [((i32::from((texel >> 5) & 0x1F) * sg) >> 7) as usize & 0x3F]
                                | MOD_CLAMP5_B
                                    [((i32::from((texel >> 10) & 0x1F) * sb) >> 7) as usize & 0x3F]
                                | set_mask;
                        }
                    }
                    u_cur = u_cur.wrapping_add(g.u_dx);
                    v_cur = v_cur.wrapping_add(g.v_dx);
                    if GOURAUD {
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.u_row = g.u_row.wrapping_add(g.u_dy);
            g.v_row = g.v_row.wrapping_add(g.v_dy);
            if GOURAUD {
                g.r_row = g.r_row.wrapping_add(g.r_dy);
                g.g_row = g.g_row.wrapping_add(g.g_dy);
                g.b_row = g.b_row.wrapping_add(g.b_dy);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tex_general<const DEPTH: u8, const CACHE_CLUT: bool>(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        flat_rgb: (i32, i32, i32),
        gouraud: bool,
        raw_tex: bool,
        semi_trans: bool,
        dither: bool,
        blend_mode: u8,
        set_mask: u16,
        tex: &TexParams,
        clut16: &[u16; 16],
    ) {
        let check_mask = self.check_mask_bit;
        let vram = &mut *self.vram;
        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let mut u_cur = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_cur = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));
                let mut r_cur = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                let mut g_cur = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                let mut b_cur = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                let row = ((y as usize) & (VRAM_HEIGHT - 1)) << 10;
                let x_start = (e.min_x + d_start) as usize;
                let x_end = (e.min_x + d_end) as usize;
                let dither_row = DITHER_TABLE_BIAS4[(y as usize) & 3];
                let rgb_in_range = !gouraud
                    || raw_tex
                    || span_rgb_in_range(
                        r_cur,
                        g_cur,
                        b_cur,
                        d_end - d_start,
                        g.r_dx,
                        g.g_dx,
                        g.b_dx,
                    );

                for x in x_start..=x_end {
                    let dst_idx = row | (x & (VRAM_WIDTH - 1));
                    let bg_pre = if check_mask {
                        let b = vram[dst_idx];
                        if (b & 0x8000) != 0 {
                            u_cur = u_cur.wrapping_add(g.u_dx);
                            v_cur = v_cur.wrapping_add(g.v_dx);
                            if gouraud && !raw_tex {
                                r_cur = r_cur.wrapping_add(g.r_dx);
                                g_cur = g_cur.wrapping_add(g.g_dx);
                                b_cur = b_cur.wrapping_add(g.b_dx);
                            }
                            continue;
                        }
                        b
                    } else {
                        0
                    };
                    let texel = sample_texel_fast::<DEPTH, true, CACHE_CLUT>(
                        vram,
                        tex,
                        clut16,
                        u_cur >> 12,
                        v_cur >> 12,
                    );
                    if texel != 0 {
                        let tex_stp = texel & 0x8000;
                        let do_blend = semi_trans && tex_stp != 0;
                        if raw_tex {
                            if do_blend {
                                let bg = if check_mask { bg_pre } else { vram[dst_idx] };
                                let tr = i32::from(texel & 0x1F);
                                let tg = i32::from((texel >> 5) & 0x1F);
                                let tb = i32::from((texel >> 10) & 0x1F);
                                let (fr, fg, fb) = blend_5bit(bg, tr, tg, tb, blend_mode);
                                vram[dst_idx] = pack_rgb555(fr, fg, fb, 0x8000);
                            } else {
                                vram[dst_idx] = texel | set_mask;
                            }
                        } else {
                            let (sr, sg, sb) = if gouraud {
                                if rgb_in_range {
                                    (r_cur >> 12, g_cur >> 12, b_cur >> 12)
                                } else {
                                    (
                                        (r_cur >> 12).clamp(0, 255),
                                        (g_cur >> 12).clamp(0, 255),
                                        (b_cur >> 12).clamp(0, 255),
                                    )
                                }
                            } else {
                                flat_rgb
                            };
                            if do_blend {
                                let bg = if check_mask { bg_pre } else { vram[dst_idx] };
                                let (r5, g5, b5) = if dither {
                                    let d4 = dither_row[x & 3];
                                    (
                                        i32::from(
                                            DITHER_CLAMP5_R[(((i32::from(texel & 0x1F) * sr) >> 4)
                                                + d4)
                                                as usize
                                                & 0x1FF],
                                        ),
                                        i32::from(
                                            DITHER_CLAMP5_R[(((i32::from((texel >> 5) & 0x1F)
                                                * sg)
                                                >> 4)
                                                + d4)
                                                as usize
                                                & 0x1FF],
                                        ),
                                        i32::from(
                                            DITHER_CLAMP5_R[(((i32::from((texel >> 10) & 0x1F)
                                                * sb)
                                                >> 4)
                                                + d4)
                                                as usize
                                                & 0x1FF],
                                        ),
                                    )
                                } else {
                                    (
                                        i32::from(
                                            MOD_CLAMP5_R[((i32::from(texel & 0x1F) * sr) >> 7)
                                                as usize
                                                & 0x3F],
                                        ),
                                        i32::from(
                                            MOD_CLAMP5_R[((i32::from((texel >> 5) & 0x1F) * sg)
                                                >> 7)
                                                as usize
                                                & 0x3F],
                                        ),
                                        i32::from(
                                            MOD_CLAMP5_R[((i32::from((texel >> 10) & 0x1F) * sb)
                                                >> 7)
                                                as usize
                                                & 0x3F],
                                        ),
                                    )
                                };
                                let (fr, fg, fb) = blend_5bit(bg, r5, g5, b5, blend_mode);
                                vram[dst_idx] = pack_rgb555(fr, fg, fb, 0x8000);
                            } else if dither {
                                let d4 = dither_row[x & 3];
                                vram[dst_idx] = DITHER_CLAMP5_R
                                    [(((i32::from(texel & 0x1F) * sr) >> 4) + d4) as usize & 0x1FF]
                                    | DITHER_CLAMP5_G[(((i32::from((texel >> 5) & 0x1F) * sg) >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | DITHER_CLAMP5_B[(((i32::from((texel >> 10) & 0x1F) * sb)
                                        >> 4)
                                        + d4)
                                        as usize
                                        & 0x1FF]
                                    | tex_stp
                                    | set_mask;
                            } else {
                                vram[dst_idx] = MOD_CLAMP5_R
                                    [((i32::from(texel & 0x1F) * sr) >> 7) as usize & 0x3F]
                                    | MOD_CLAMP5_G[((i32::from((texel >> 5) & 0x1F) * sg) >> 7)
                                        as usize
                                        & 0x3F]
                                    | MOD_CLAMP5_B[((i32::from((texel >> 10) & 0x1F) * sb) >> 7)
                                        as usize
                                        & 0x3F]
                                    | tex_stp
                                    | set_mask;
                            }
                        }
                    }
                    u_cur = u_cur.wrapping_add(g.u_dx);
                    v_cur = v_cur.wrapping_add(g.v_dx);
                    if gouraud && !raw_tex {
                        r_cur = r_cur.wrapping_add(g.r_dx);
                        g_cur = g_cur.wrapping_add(g.g_dx);
                        b_cur = b_cur.wrapping_add(g.b_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            g.u_row = g.u_row.wrapping_add(g.u_dy);
            g.v_row = g.v_row.wrapping_add(g.v_dy);
            if gouraud && !raw_tex {
                g.r_row = g.r_row.wrapping_add(g.r_dy);
                g.g_row = g.g_row.wrapping_add(g.g_dy);
                g.b_row = g.b_row.wrapping_add(g.b_dy);
            }
        }
    }

    /// 24-bit True Color software triangle rasterizer (invoked only when `tc_vram` is active).
    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_tc24(
        &mut self,
        mut e: TriEdges,
        mut g: TriGrads,
        flat_rgb: (i32, i32, i32),
        gouraud: bool,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        blend_mode: u8,
        tex: &TexParams,
    ) {
        let Some(mut tc) = self.tc_vram.take() else {
            return;
        };
        let set_mask_flag = self.set_mask_bit;
        let check_mask = self.check_mask_bit;

        for y in e.min_y..=e.max_y {
            if let Some((d_start, d_end)) = e.span() {
                let row = (y as usize) * VRAM_WIDTH;
                let mut r_val = g.r_row.wrapping_add(d_start.wrapping_mul(g.r_dx));
                let mut g_val = g.g_row.wrapping_add(d_start.wrapping_mul(g.g_dx));
                let mut b_val = g.b_row.wrapping_add(d_start.wrapping_mul(g.b_dx));
                let mut u_val = g.u_row.wrapping_add(d_start.wrapping_mul(g.u_dx));
                let mut v_val = g.v_row.wrapping_add(d_start.wrapping_mul(g.v_dx));

                for dx in d_start..=d_end {
                    let idx = row + ((e.min_x + dx) as usize);
                    let (sr, sg, sb) = if gouraud {
                        (
                            (r_val >> 12).clamp(0, 255),
                            (g_val >> 12).clamp(0, 255),
                            (b_val >> 12).clamp(0, 255),
                        )
                    } else {
                        flat_rgb
                    };

                    if !textured {
                        let bg = tc[idx];
                        if !check_mask || !tc24_mask_set(bg) {
                            let (mut r8, mut g8, mut b8) = (sr, sg, sb);
                            if semi_trans {
                                let (br, bg_c, bb) = unpack_tc24_rgb(bg);
                                (r8, g8, b8) = blend_8bit(br, bg_c, bb, r8, g8, b8, blend_mode);
                            }
                            tc[idx] = pack_tc24(r8, g8, b8, set_mask_flag);
                            self.vram[idx] = pack_rgb555(
                                r8 >> 3,
                                g8 >> 3,
                                b8 >> 3,
                                if set_mask_flag { 0x8000 } else { 0 },
                            );
                        }
                    } else if let Some((tr8, tg8, tb8, tex_stp)) =
                        sample_texel_tc24(&self.vram, &tc, tex, u_val >> 12, v_val >> 12)
                    {
                        let bg = tc[idx];
                        if !check_mask || !tc24_mask_set(bg) {
                            let (mut r8, mut g8, mut b8) = if raw_tex {
                                (tr8, tg8, tb8)
                            } else {
                                (
                                    ((tr8 * sr) >> 7).min(255),
                                    ((tg8 * sg) >> 7).min(255),
                                    ((tb8 * sb) >> 7).min(255),
                                )
                            };
                            if semi_trans && tex_stp {
                                let (br, bg_c, bb) = unpack_tc24_rgb(bg);
                                (r8, g8, b8) = blend_8bit(br, bg_c, bb, r8, g8, b8, blend_mode);
                            }
                            let out_mask = tex_stp || set_mask_flag;
                            tc[idx] = pack_tc24(r8, g8, b8, out_mask);
                            self.vram[idx] = pack_rgb555(
                                r8 >> 3,
                                g8 >> 3,
                                b8 >> 3,
                                if out_mask { 0x8000 } else { 0 },
                            );
                        }
                    }

                    if gouraud {
                        r_val = r_val.wrapping_add(g.r_dx);
                        g_val = g_val.wrapping_add(g.g_dx);
                        b_val = b_val.wrapping_add(g.b_dx);
                    }
                    if textured {
                        u_val = u_val.wrapping_add(g.u_dx);
                        v_val = v_val.wrapping_add(g.v_dx);
                    }
                }
            }
            e.w0_row += e.b12;
            e.w1_row += e.b20;
            e.w2_row += e.b01;
            if gouraud {
                g.r_row = g.r_row.wrapping_add(g.r_dy);
                g.g_row = g.g_row.wrapping_add(g.g_dy);
                g.b_row = g.b_row.wrapping_add(g.b_dy);
            }
            if textured {
                g.u_row = g.u_row.wrapping_add(g.u_dy);
                g.v_row = g.v_row.wrapping_add(g.v_dy);
            }
        }
        self.tc_vram = Some(tc);
    }

    /// 24-bit True Color software rectangle rasterizer (invoked only when `tc_vram` is active).
    #[allow(clippy::too_many_arguments)]
    fn draw_rect_tc24(
        &mut self,
        x0: i32,
        y0: i32,
        min_x: i32,
        max_x: i32,
        min_y: i32,
        max_y: i32,
        r: i32,
        g: i32,
        b: i32,
        u0: i32,
        v0: i32,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        tex: &TexParams,
    ) {
        let Some(mut tc) = self.tc_vram.take() else {
            return;
        };
        let set_mask_flag = self.set_mask_bit;
        let check_mask = self.check_mask_bit;
        let blend_mode = if textured { tex.blend_mode } else { self.semi_trans_mode };
        let du = if self.tex_rect_x_flip { -1 } else { 1 };
        let dv = if self.tex_rect_y_flip { -1 } else { 1 };
        let u_start = if self.tex_rect_x_flip { u0 + 1 } else { u0 };
        let r_clamped = r.clamp(0, 255);
        let g_clamped = g.clamp(0, 255);
        let b_clamped = b.clamp(0, 255);

        for y in min_y..=max_y {
            let row = (y as usize) * VRAM_WIDTH;
            let tv = v0 + (y - y0) * dv;
            for x in min_x..=max_x {
                let idx = row + (x as usize);
                if !textured {
                    let bg = tc[idx];
                    if !check_mask || !tc24_mask_set(bg) {
                        let (mut r8, mut g8, mut b8) = (r_clamped, g_clamped, b_clamped);
                        if semi_trans {
                            let (br, bg_c, bb) = unpack_tc24_rgb(bg);
                            (r8, g8, b8) = blend_8bit(br, bg_c, bb, r8, g8, b8, blend_mode);
                        }
                        tc[idx] = pack_tc24(r8, g8, b8, set_mask_flag);
                        self.vram[idx] = pack_rgb555(
                            r8 >> 3,
                            g8 >> 3,
                            b8 >> 3,
                            if set_mask_flag { 0x8000 } else { 0 },
                        );
                    }
                } else {
                    let tu = u_start + (x - x0) * du;
                    if let Some((tr8, tg8, tb8, tex_stp)) =
                        sample_texel_tc24(&self.vram, &tc, tex, tu, tv)
                    {
                        let bg = tc[idx];
                        if !check_mask || !tc24_mask_set(bg) {
                            let (mut r8, mut g8, mut b8) = if raw_tex {
                                (tr8, tg8, tb8)
                            } else {
                                (
                                    ((tr8 * r_clamped) >> 7).min(255),
                                    ((tg8 * g_clamped) >> 7).min(255),
                                    ((tb8 * b_clamped) >> 7).min(255),
                                )
                            };
                            if semi_trans && tex_stp {
                                let (br, bg_c, bb) = unpack_tc24_rgb(bg);
                                (r8, g8, b8) = blend_8bit(br, bg_c, bb, r8, g8, b8, blend_mode);
                            }
                            let out_mask = tex_stp || set_mask_flag;
                            tc[idx] = pack_tc24(r8, g8, b8, out_mask);
                            self.vram[idx] = pack_rgb555(
                                r8 >> 3,
                                g8 >> 3,
                                b8 >> 3,
                                if out_mask { 0x8000 } else { 0 },
                            );
                        }
                    }
                }
            }
        }
        self.tc_vram = Some(tc);
    }

    /// Rasterize a single line segment from `v0` to `v1` (inclusive of both endpoints).
    pub(crate) fn draw_line(&mut self, v0: Vertex, v1: Vertex, gouraud: bool, semi_trans: bool) {
        let dx = (v1.x - v0.x).abs();
        let dy = (v1.y - v0.y).abs();
        if dx >= 1024 || dy >= 512 {
            return;
        }

        let clip_x1 = self.draw_area_x1.max(0);
        let clip_y1 = self.draw_area_y1.max(0);
        let clip_x2 = self.draw_area_x2.min((VRAM_WIDTH - 1) as i32);
        let clip_y2 = self.draw_area_y2.min((VRAM_HEIGHT - 1) as i32);
        if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
            return;
        }

        let dither =
            self.dither && self.render_config.color_precision != ColorPrecision::NoDither15Bit;
        let tc_active = self.tc_vram.is_some();
        let blend_mode = self.semi_trans_mode;
        let steps = dx.max(dy);

        if steps == 0 {
            if v0.x >= clip_x1 && v0.x <= clip_x2 && v0.y >= clip_y1 && v0.y <= clip_y2 {
                if tc_active {
                    self.plot_pixel_tc24(
                        v0.x as usize,
                        v0.y as usize,
                        v0.r,
                        v0.g,
                        v0.b,
                        semi_trans,
                        blend_mode,
                        false,
                    );
                } else {
                    self.plot_pixel(
                        v0.x as usize,
                        v0.y as usize,
                        v0.r,
                        v0.g,
                        v0.b,
                        semi_trans,
                        blend_mode,
                        dither,
                        0,
                    );
                }
            }
            return;
        }

        // Fixed-point 12-bit fractional DDA stepping.
        let mut x = (i64::from(v0.x) << 12) + 0x800;
        let mut y = (i64::from(v0.y) << 12) + 0x800;
        let sx = (i64::from(v1.x - v0.x) << 12) / i64::from(steps);
        let sy = (i64::from(v1.y - v0.y) << 12) / i64::from(steps);

        let mut r = (i64::from(v0.r) << 12) + 0x800;
        let mut g = (i64::from(v0.g) << 12) + 0x800;
        let mut b = (i64::from(v0.b) << 12) + 0x800;
        let sr = if gouraud { (i64::from(v1.r - v0.r) << 12) / i64::from(steps) } else { 0 };
        let sg = if gouraud { (i64::from(v1.g - v0.g) << 12) / i64::from(steps) } else { 0 };
        let sb = if gouraud { (i64::from(v1.b - v0.b) << 12) / i64::from(steps) } else { 0 };

        for _ in 0..=steps {
            let px = (x >> 12) as i32;
            let py = (y >> 12) as i32;
            if px >= clip_x1 && px <= clip_x2 && py >= clip_y1 && py <= clip_y2 {
                let r8 = ((r >> 12) as i32).clamp(0, 255);
                let g8 = ((g >> 12) as i32).clamp(0, 255);
                let b8 = ((b >> 12) as i32).clamp(0, 255);
                if tc_active {
                    self.plot_pixel_tc24(
                        px as usize,
                        py as usize,
                        r8,
                        g8,
                        b8,
                        semi_trans,
                        blend_mode,
                        false,
                    );
                } else {
                    self.plot_pixel(
                        px as usize,
                        py as usize,
                        r8,
                        g8,
                        b8,
                        semi_trans,
                        blend_mode,
                        dither,
                        0,
                    );
                }
            }
            x += sx;
            y += sy;
            if gouraud {
                r += sr;
                g += sg;
                b += sb;
            }
        }
    }

    /// Rasterize an axis-aligned rectangle / sprite (GP0 `0x60..=0x7F`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_rect(
        &mut self,
        x0: i32,
        y0: i32,
        w: i32,
        h: i32,
        r: i32,
        g: i32,
        b: i32,
        u0: i32,
        v0: i32,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        tex: &TexParams,
    ) {
        if w <= 0 || h <= 0 {
            return;
        }

        let clip_x1 = self.draw_area_x1.max(0);
        let clip_y1 = self.draw_area_y1.max(0);
        let clip_x2 = self.draw_area_x2.min((VRAM_WIDTH - 1) as i32);
        let clip_y2 = self.draw_area_y2.min((VRAM_HEIGHT - 1) as i32);
        if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
            return;
        }

        let min_x = x0.max(clip_x1);
        let max_x = (x0 + w - 1).min(clip_x2);
        let min_y = y0.max(clip_y1);
        let max_y = (y0 + h - 1).min(clip_y2);
        if min_x > max_x || min_y > max_y {
            return;
        }

        if self.tc_vram.is_some() {
            self.draw_rect_tc24(
                x0, y0, min_x, max_x, min_y, max_y, r, g, b, u0, v0, textured, raw_tex, semi_trans,
                tex,
            );
            return;
        }

        let set_mask = if self.set_mask_bit { 0x8000 } else { 0 };
        let check_mask = self.check_mask_bit;
        let blend_mode = self.semi_trans_mode;

        // Untextured rectangles (opaque or semi-transparent).
        if !textured {
            let r5 = r >> 3;
            let g5 = g >> 3;
            let b5 = b >> 3;
            if !semi_trans {
                let px = pack_rgb555(r5, g5, b5, set_mask);
                for y in min_y..=max_y {
                    let row = (y as usize) * VRAM_WIDTH;
                    let dst = &mut self.vram[row + (min_x as usize)..=row + (max_x as usize)];
                    if !check_mask {
                        dst.fill(px);
                    } else {
                        for slot in dst {
                            if (*slot & 0x8000) == 0 {
                                *slot = px;
                            }
                        }
                    }
                }
            } else {
                for y in min_y..=max_y {
                    let row = (y as usize) * VRAM_WIDTH;
                    let dst = &mut self.vram[row + (min_x as usize)..=row + (max_x as usize)];
                    match blend_mode & 3 {
                        0 => fill_span_flat_semi::<0>(dst, r5, g5, b5, set_mask, check_mask),
                        1 => fill_span_flat_semi::<1>(dst, r5, g5, b5, set_mask, check_mask),
                        2 => fill_span_flat_semi::<2>(dst, r5, g5, b5, set_mask, check_mask),
                        _ => fill_span_flat_semi::<3>(dst, r5, g5, b5, set_mask, check_mask),
                    }
                }
            }
            return;
        }

        // Textured rectangles: V is constant across every scanline `y`.
        let du = if self.tex_rect_x_flip { -1 } else { 1 };
        let dv = if self.tex_rect_y_flip { -1 } else { 1 };
        // Hardware v2 GPU textured-rectangle X-flip starts 1 texel ahead (`u0 + 1 - dx`).
        let u_start = if self.tex_rect_x_flip { u0 + 1 } else { u0 };
        let tu_start = (u_start + (min_x - x0) * du) as u8;
        let du_u8 = du as u8;
        let no_texwin_x = tex.win_mask_x == 0xFF && tex.win_off_x == 0;
        let min_xu = min_x as usize;
        let max_xu = max_x as usize;
        let min_yu = min_y as usize;
        let max_yu = max_y as usize;
        let span_len = max_xu - min_xu + 1;
        let clut_overlaps = clut_overlaps_rect(tex, min_xu, max_xu, min_yu, max_yu);

        if !check_mask && !clut_overlaps {
            match tex.depth {
                // 4-bit CLUT fast path: precompute 16-entry pixel/blend LUT once per rectangle.
                0 if tex.page_x + 64 <= VRAM_WIDTH => {
                    let clut16 = load_clut16(&self.vram, tex);
                    let mut lut = [0u32; 16];
                    let mut any_opaque = false;
                    let mut any_semi = false;
                    for i in 0..16 {
                        let texel = clut16[i];
                        if texel == 0 {
                            continue;
                        }
                        any_opaque = true;
                        let tex_stp = texel & 0x8000;
                        let px = if raw_tex {
                            texel | set_mask
                        } else {
                            let (r5, g5, b5) = modulate_texel_nodither(texel, r, g, b);
                            pack_rgb555(r5, g5, b5, tex_stp | set_mask)
                        };
                        let tag = if semi_trans && tex_stp != 0 {
                            any_semi = true;
                            0x2_0000
                        } else {
                            0x1_0000
                        };
                        lut[i] = tag | u32::from(px);
                    }
                    if !any_opaque {
                        return;
                    }
                    let skip_zero_word = lut[0] == 0;

                    for y in min_y..=max_y {
                        let tv = (((v0 + (y - y0) * dv) as u8) & tex.win_mask_y) | tex.win_off_y;
                        let tex_y = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
                        let dst_start = (y as usize) * VRAM_WIDTH + min_xu;
                        let tex_start = tex_y * VRAM_WIDTH + tex.page_x;

                        if let Some((tex_page, dst_span)) = split_vram_disjoint_slices(
                            &mut self.vram,
                            dst_start,
                            span_len,
                            tex_start,
                            64,
                        ) {
                            let tex_page: &[u16; 64] = tex_page.try_into().unwrap();
                            if !any_semi && no_texwin_x && du == 1 {
                                draw_rect_4bpp_opaque_seq(
                                    tex_page,
                                    dst_span,
                                    &lut,
                                    tu_start,
                                    skip_zero_word,
                                );
                            } else if !any_semi {
                                let mut tu = tu_start;
                                for dst_px in dst_span {
                                    let eff_u = (tu & tex.win_mask_x) | tex.win_off_x;
                                    let word = tex_page[usize::from(eff_u >> 2)];
                                    let entry = lut[usize::from((word >> ((eff_u & 3) * 4)) & 0xF)];
                                    if entry != 0 {
                                        *dst_px = entry as u16;
                                    }
                                    tu = tu.wrapping_add(du_u8);
                                }
                            } else {
                                match blend_mode & 3 {
                                    0 => draw_rect_4bpp_semi_span::<0>(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        du_u8,
                                        no_texwin_x,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                    ),
                                    1 => draw_rect_4bpp_semi_span::<1>(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        du_u8,
                                        no_texwin_x,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                    ),
                                    2 => draw_rect_4bpp_semi_span::<2>(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        du_u8,
                                        no_texwin_x,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                    ),
                                    _ => draw_rect_4bpp_semi_span::<3>(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        du_u8,
                                        no_texwin_x,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                    ),
                                }
                            }
                        } else {
                            self.draw_rect_tex_row_general(
                                y as usize, min_xu, max_xu, tex_y, tu_start, du_u8, r, g, b,
                                raw_tex, semi_trans, blend_mode, set_mask, check_mask, tex,
                            );
                        }
                    }
                    return;
                }
                // 8-bit CLUT fast path (copy CLUT once when rectangle has at least 32 pixels;
                // precompute 256-entry modulated/blend LUT once when >= 128 pixels).
                1 if tex.page_x + 128 <= VRAM_WIDTH && span_len * (max_yu - min_yu + 1) >= 32 => {
                    let area_px = span_len * (max_yu - min_yu + 1);
                    let clut256 = load_clut256(&self.vram, tex);
                    if (!raw_tex || semi_trans) && area_px >= 128 {
                        let mut lut = [0u32; 256];
                        let mut any_opaque = false;
                        let mut any_semi = false;
                        for i in 0..256 {
                            let texel = clut256[i];
                            if texel == 0 {
                                continue;
                            }
                            any_opaque = true;
                            let tex_stp = texel & 0x8000;
                            let px = if raw_tex {
                                texel | set_mask
                            } else {
                                let (r5, g5, b5) = modulate_texel_nodither(texel, r, g, b);
                                pack_rgb555(r5, g5, b5, tex_stp | set_mask)
                            };
                            let tag = if semi_trans && tex_stp != 0 {
                                any_semi = true;
                                0x2_0000
                            } else {
                                0x1_0000
                            };
                            lut[i] = tag | u32::from(px);
                        }
                        if !any_opaque {
                            return;
                        }
                        let skip_zero_word = lut[0] == 0;

                        for y in min_y..=max_y {
                            let tv =
                                (((v0 + (y - y0) * dv) as u8) & tex.win_mask_y) | tex.win_off_y;
                            let tex_y = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
                            let dst_start = (y as usize) * VRAM_WIDTH + min_xu;
                            let tex_start = tex_y * VRAM_WIDTH + tex.page_x;

                            if let Some((tex_page, dst_span)) = split_vram_disjoint_slices(
                                &mut self.vram,
                                dst_start,
                                span_len,
                                tex_start,
                                128,
                            ) {
                                let tex_page: &[u16; 128] = tex_page.try_into().unwrap();
                                if !any_semi && no_texwin_x && du == 1 {
                                    draw_rect_8bpp_lut_opaque_seq(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        skip_zero_word,
                                    );
                                } else if !any_semi {
                                    draw_rect_8bpp_lut_opaque_general(
                                        tex_page,
                                        dst_span,
                                        &lut,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                    );
                                } else if no_texwin_x && du == 1 {
                                    match blend_mode & 3 {
                                        0 => draw_rect_8bpp_lut_semi_seq::<0>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            skip_zero_word,
                                        ),
                                        1 => draw_rect_8bpp_lut_semi_seq::<1>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            skip_zero_word,
                                        ),
                                        2 => draw_rect_8bpp_lut_semi_seq::<2>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            skip_zero_word,
                                        ),
                                        _ => draw_rect_8bpp_lut_semi_seq::<3>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            skip_zero_word,
                                        ),
                                    }
                                } else {
                                    match blend_mode & 3 {
                                        0 => draw_rect_8bpp_lut_semi_general::<0>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            du_u8,
                                            tex.win_mask_x,
                                            tex.win_off_x,
                                        ),
                                        1 => draw_rect_8bpp_lut_semi_general::<1>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            du_u8,
                                            tex.win_mask_x,
                                            tex.win_off_x,
                                        ),
                                        2 => draw_rect_8bpp_lut_semi_general::<2>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            du_u8,
                                            tex.win_mask_x,
                                            tex.win_off_x,
                                        ),
                                        _ => draw_rect_8bpp_lut_semi_general::<3>(
                                            tex_page,
                                            dst_span,
                                            &lut,
                                            tu_start,
                                            du_u8,
                                            tex.win_mask_x,
                                            tex.win_off_x,
                                        ),
                                    }
                                }
                            } else {
                                self.draw_rect_tex_row_general(
                                    y as usize, min_xu, max_xu, tex_y, tu_start, du_u8, r, g, b,
                                    raw_tex, semi_trans, blend_mode, set_mask, check_mask, tex,
                                );
                            }
                        }
                        return;
                    }

                    let skip_zero_word = clut256[0] == 0;
                    for y in min_y..=max_y {
                        let tv = (((v0 + (y - y0) * dv) as u8) & tex.win_mask_y) | tex.win_off_y;
                        let tex_y = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
                        let dst_start = (y as usize) * VRAM_WIDTH + min_xu;
                        let tex_start = tex_y * VRAM_WIDTH + tex.page_x;

                        if let Some((tex_page, dst_span)) = split_vram_disjoint_slices(
                            &mut self.vram,
                            dst_start,
                            span_len,
                            tex_start,
                            128,
                        ) {
                            let tex_page: &[u16; 128] = tex_page.try_into().unwrap();
                            if raw_tex && !semi_trans && no_texwin_x && du == 1 {
                                draw_rect_8bpp_raw_opaque_seq(
                                    tex_page,
                                    dst_span,
                                    &clut256,
                                    tu_start,
                                    set_mask,
                                    skip_zero_word,
                                );
                            } else {
                                match (raw_tex, semi_trans) {
                                    (true, false) => draw_rect_8bpp_span::<true, false>(
                                        tex_page,
                                        dst_span,
                                        &clut256,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (true, true) => draw_rect_8bpp_span::<true, true>(
                                        tex_page,
                                        dst_span,
                                        &clut256,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (false, false) => draw_rect_8bpp_span::<false, false>(
                                        tex_page,
                                        dst_span,
                                        &clut256,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (false, true) => draw_rect_8bpp_span::<false, true>(
                                        tex_page,
                                        dst_span,
                                        &clut256,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                }
                            }
                        } else {
                            self.draw_rect_tex_row_general(
                                y as usize, min_xu, max_xu, tex_y, tu_start, du_u8, r, g, b,
                                raw_tex, semi_trans, blend_mode, set_mask, check_mask, tex,
                            );
                        }
                    }
                    return;
                }
                // 15-bit direct fast path.
                2 | 3 if tex.page_x + 256 <= VRAM_WIDTH => {
                    let can_contiguous = raw_tex
                        && !semi_trans
                        && no_texwin_x
                        && du == 1
                        && usize::from(tu_start) + span_len <= 256;
                    for y in min_y..=max_y {
                        let tv = (((v0 + (y - y0) * dv) as u8) & tex.win_mask_y) | tex.win_off_y;
                        let tex_y = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
                        let dst_start = (y as usize) * VRAM_WIDTH + min_xu;
                        if can_contiguous {
                            let tex_start = tex_y * VRAM_WIDTH + tex.page_x + usize::from(tu_start);
                            if let Some((tex_span, dst_span)) = split_vram_disjoint_slices(
                                &mut self.vram,
                                dst_start,
                                span_len,
                                tex_start,
                                span_len,
                            ) {
                                for (&texel, dst_px) in tex_span.iter().zip(dst_span.iter_mut()) {
                                    if texel != 0 {
                                        *dst_px = texel | set_mask;
                                    }
                                }
                                continue;
                            }
                        } else {
                            let tex_start = tex_y * VRAM_WIDTH + tex.page_x;
                            if let Some((tex_page, dst_span)) = split_vram_disjoint_slices(
                                &mut self.vram,
                                dst_start,
                                span_len,
                                tex_start,
                                256,
                            ) {
                                let tex_page: &[u16; 256] = tex_page.try_into().unwrap();
                                match (raw_tex, semi_trans) {
                                    (true, false) => draw_rect_15bpp_span::<true, false>(
                                        tex_page,
                                        dst_span,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (true, true) => draw_rect_15bpp_span::<true, true>(
                                        tex_page,
                                        dst_span,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (false, false) => draw_rect_15bpp_span::<false, false>(
                                        tex_page,
                                        dst_span,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                    (false, true) => draw_rect_15bpp_span::<false, true>(
                                        tex_page,
                                        dst_span,
                                        tu_start,
                                        du_u8,
                                        tex.win_mask_x,
                                        tex.win_off_x,
                                        r,
                                        g,
                                        b,
                                        blend_mode,
                                        set_mask,
                                    ),
                                }
                                continue;
                            }
                        }
                        self.draw_rect_tex_row_general(
                            y as usize, min_xu, max_xu, tex_y, tu_start, du_u8, r, g, b, raw_tex,
                            semi_trans, blend_mode, set_mask, check_mask, tex,
                        );
                    }
                    return;
                }
                _ => {}
            }
        }

        // General scanline-hoisted textured rectangle path (handles mask check, overlapping CLUT,
        // wrapping texture pages, and small 8bpp rects).
        for y in min_y..=max_y {
            let tv = (((v0 + (y - y0) * dv) as u8) & tex.win_mask_y) | tex.win_off_y;
            let tex_y = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
            self.draw_rect_tex_row_general(
                y as usize, min_xu, max_xu, tex_y, tu_start, du_u8, r, g, b, raw_tex, semi_trans,
                blend_mode, set_mask, check_mask, tex,
            );
        }
    }

    /// Render a single textured rectangle scanline with hoisted `tex_y` and `clut_row`.
    #[allow(clippy::too_many_arguments)]
    fn draw_rect_tex_row_general(
        &mut self,
        y: usize,
        min_x: usize,
        max_x: usize,
        tex_y: usize,
        mut tu: u8,
        du_u8: u8,
        r: i32,
        g: i32,
        b: i32,
        raw_tex: bool,
        semi_trans: bool,
        blend_mode: u8,
        set_mask: u16,
        check_mask: bool,
        tex: &TexParams,
    ) {
        let dst_row = (y & (VRAM_HEIGHT - 1)) << 10;
        let tex_row = (tex_y & (VRAM_HEIGHT - 1)) << 10;
        let clut_row = (tex.clut_y & (VRAM_HEIGHT - 1)) << 10;
        let vram = &mut *self.vram;

        for x in min_x..=max_x {
            let eff_u = (tu & tex.win_mask_x) | tex.win_off_x;
            tu = tu.wrapping_add(du_u8);
            let texel = match tex.depth {
                0 => {
                    let vx = (tex.page_x + usize::from(eff_u >> 2)) & (VRAM_WIDTH - 1);
                    let word = vram[tex_row | vx];
                    let idx = usize::from((word >> ((eff_u & 3) * 4)) & 0xF);
                    let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                    vram[clut_row | cx]
                }
                1 => {
                    let vx = (tex.page_x + usize::from(eff_u >> 1)) & (VRAM_WIDTH - 1);
                    let word = vram[tex_row | vx];
                    let idx = usize::from((word >> ((eff_u & 1) * 8)) & 0xFF);
                    let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                    vram[clut_row | cx]
                }
                _ => {
                    let vx = (tex.page_x + usize::from(eff_u)) & (VRAM_WIDTH - 1);
                    vram[tex_row | vx]
                }
            };
            if texel == 0 {
                continue;
            }
            let dst_idx = dst_row | (x & (VRAM_WIDTH - 1));
            let tex_stp = texel & 0x8000;
            let do_blend = semi_trans && tex_stp != 0;
            let bg = if check_mask || do_blend { vram[dst_idx] } else { 0 };
            if check_mask && (bg & 0x8000) != 0 {
                continue;
            }
            if raw_tex {
                if do_blend {
                    let tr = i32::from(texel & 0x1F);
                    let tg = i32::from((texel >> 5) & 0x1F);
                    let tb = i32::from((texel >> 10) & 0x1F);
                    let (fr, fg, fb) = blend_5bit(bg, tr, tg, tb, blend_mode);
                    vram[dst_idx] = pack_rgb555(fr, fg, fb, 0x8000);
                } else {
                    vram[dst_idx] = texel | set_mask;
                }
            } else {
                let (mut r5, mut g5, mut b5) = modulate_texel_nodither(texel, r, g, b);
                if do_blend {
                    (r5, g5, b5) = blend_5bit(bg, r5, g5, b5, blend_mode);
                }
                vram[dst_idx] = pack_rgb555(r5, g5, b5, tex_stp | set_mask);
            }
        }
    }
}

/// Write one non-zero textured rectangle pixel (no mask-bit check, no dithering).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_rect_texel_unmasked<const RAW_TEX: bool, const SEMI_TRANS: bool>(
    dst_px: &mut u16,
    texel: u16,
    r: i32,
    g: i32,
    b: i32,
    blend_mode: u8,
    set_mask: u16,
) {
    let tex_stp = texel & 0x8000;
    let do_blend = SEMI_TRANS && tex_stp != 0;
    if RAW_TEX {
        if do_blend {
            let tr = i32::from(texel & 0x1F);
            let tg = i32::from((texel >> 5) & 0x1F);
            let tb = i32::from((texel >> 10) & 0x1F);
            let (fr, fg, fb) = blend_5bit(*dst_px, tr, tg, tb, blend_mode);
            *dst_px = pack_rgb555(fr, fg, fb, 0x8000);
        } else {
            *dst_px = texel | set_mask;
        }
    } else {
        let (mut r5, mut g5, mut b5) = modulate_texel_nodither(texel, r, g, b);
        if do_blend {
            (r5, g5, b5) = blend_5bit(*dst_px, r5, g5, b5, blend_mode);
        }
        *dst_px = pack_rgb555(r5, g5, b5, tex_stp | set_mask);
    }
}

/// Specialized 8bpp rectangle scanline loop (no mask-bit check, cached CLUT).
#[allow(clippy::too_many_arguments)]
fn draw_rect_8bpp_span<const RAW_TEX: bool, const SEMI_TRANS: bool>(
    tex_page: &[u16; 128],
    dst: &mut [u16],
    clut256: &[u16; 256],
    mut tu: u8,
    du_u8: u8,
    win_mask_x: u8,
    win_off_x: u8,
    r: i32,
    g: i32,
    b: i32,
    blend_mode: u8,
    set_mask: u16,
) {
    for dst_px in dst {
        let eff_u = (tu & win_mask_x) | win_off_x;
        let word = tex_page[usize::from(eff_u >> 1)];
        let idx = usize::from((word >> ((eff_u & 1) * 8)) & 0xFF);
        let texel = clut256[idx];
        if texel != 0 {
            write_rect_texel_unmasked::<RAW_TEX, SEMI_TRANS>(
                dst_px, texel, r, g, b, blend_mode, set_mask,
            );
        }
        tu = tu.wrapping_add(du_u8);
    }
}

/// Specialized 15bpp rectangle scanline loop (no mask-bit check).
#[allow(clippy::too_many_arguments)]
fn draw_rect_15bpp_span<const RAW_TEX: bool, const SEMI_TRANS: bool>(
    tex_page: &[u16; 256],
    dst: &mut [u16],
    mut tu: u8,
    du_u8: u8,
    win_mask_x: u8,
    win_off_x: u8,
    r: i32,
    g: i32,
    b: i32,
    blend_mode: u8,
    set_mask: u16,
) {
    for dst_px in dst {
        let eff_u = (tu & win_mask_x) | win_off_x;
        let texel = tex_page[usize::from(eff_u)];
        if texel != 0 {
            write_rect_texel_unmasked::<RAW_TEX, SEMI_TRANS>(
                dst_px, texel, r, g, b, blend_mode, set_mask,
            );
        }
        tu = tu.wrapping_add(du_u8);
    }
}

/// Fast sequential 4bpp opaque rectangle scanline unpacker (4 pixels per halfword).
#[inline(always)]
fn draw_rect_4bpp_opaque_seq(
    tex_page: &[u16; 64],
    mut dst: &mut [u16],
    lut: &[u32; 16],
    mut tu: u8,
    skip_zero_word: bool,
) {
    // Align `tu` to a 4-texel (1-halfword) boundary.
    while !dst.is_empty() && (tu & 3) != 0 {
        let word = tex_page[usize::from(tu >> 2)];
        let entry = lut[usize::from((word >> ((tu & 3) * 4)) & 0xF)];
        if entry != 0 {
            dst[0] = entry as u16;
        }
        dst = &mut dst[1..];
        tu = tu.wrapping_add(1);
    }

    // Unpack 4 pixels per VRAM halfword.
    let (chunks, tail) = dst.as_chunks_mut::<4>();
    for chunk in chunks {
        let word = tex_page[usize::from(tu >> 2)];
        if !(skip_zero_word && word == 0) {
            let p0 = lut[usize::from(word & 0xF)];
            if p0 != 0 {
                chunk[0] = p0 as u16;
            }
            let p1 = lut[usize::from((word >> 4) & 0xF)];
            if p1 != 0 {
                chunk[1] = p1 as u16;
            }
            let p2 = lut[usize::from((word >> 8) & 0xF)];
            if p2 != 0 {
                chunk[2] = p2 as u16;
            }
            let p3 = lut[usize::from((word >> 12) & 0xF)];
            if p3 != 0 {
                chunk[3] = p3 as u16;
            }
        }
        tu = tu.wrapping_add(4);
    }

    // Remaining 0..3 tail pixels.
    for slot in tail {
        let word = tex_page[usize::from(tu >> 2)];
        let entry = lut[usize::from((word >> ((tu & 3) * 4)) & 0xF)];
        if entry != 0 {
            *slot = entry as u16;
        }
        tu = tu.wrapping_add(1);
    }
}

/// Write one LUT-encoded rectangle pixel that may be transparent (`0`), opaque (`0x1_0000`),
/// or semi-transparent (`0x2_0000`) using compile-time blend `MODE`.
#[inline(always)]
fn write_rect_lut_semi_px<const MODE: u8>(dst_px: &mut u16, entry: u32) {
    if entry != 0 {
        if (entry & 0x2_0000) != 0 {
            let fr = (entry & 0x1F) as i32;
            let fg = ((entry >> 5) & 0x1F) as i32;
            let fb = ((entry >> 10) & 0x1F) as i32;
            let (br, bg_c, bb) = blend_5bit(*dst_px, fr, fg, fb, MODE);
            *dst_px = pack_rgb555(br, bg_c, bb, 0x8000);
        } else {
            *dst_px = entry as u16;
        }
    }
}

/// 4bpp semi-transparent rectangle scanline loop using a precomputed 16-entry LUT and const `MODE`.
#[allow(clippy::too_many_arguments)]
fn draw_rect_4bpp_semi_span<const MODE: u8>(
    tex_page: &[u16; 64],
    mut dst: &mut [u16],
    lut: &[u32; 16],
    mut tu: u8,
    du_u8: u8,
    no_texwin_x: bool,
    win_mask_x: u8,
    win_off_x: u8,
) {
    if no_texwin_x && du_u8 == 1 {
        let skip_zero_word = lut[0] == 0;
        while !dst.is_empty() && (tu & 3) != 0 {
            let word = tex_page[usize::from(tu >> 2)];
            let entry = lut[usize::from((word >> ((tu & 3) * 4)) & 0xF)];
            write_rect_lut_semi_px::<MODE>(&mut dst[0], entry);
            dst = &mut dst[1..];
            tu = tu.wrapping_add(1);
        }
        let (chunks, tail) = dst.as_chunks_mut::<4>();
        for chunk in chunks {
            let word = tex_page[usize::from(tu >> 2)];
            if !(skip_zero_word && word == 0) {
                write_rect_lut_semi_px::<MODE>(&mut chunk[0], lut[usize::from(word & 0xF)]);
                write_rect_lut_semi_px::<MODE>(&mut chunk[1], lut[usize::from((word >> 4) & 0xF)]);
                write_rect_lut_semi_px::<MODE>(&mut chunk[2], lut[usize::from((word >> 8) & 0xF)]);
                write_rect_lut_semi_px::<MODE>(&mut chunk[3], lut[usize::from((word >> 12) & 0xF)]);
            }
            tu = tu.wrapping_add(4);
        }
        if !tail.is_empty() {
            let word = tex_page[usize::from(tu >> 2)];
            for (i, dst_px) in tail.iter_mut().enumerate() {
                let entry = lut[usize::from((word >> (i * 4)) & 0xF)];
                write_rect_lut_semi_px::<MODE>(dst_px, entry);
            }
        }
        return;
    }
    if no_texwin_x {
        for dst_px in dst {
            let word = tex_page[usize::from(tu >> 2)];
            let entry = lut[usize::from((word >> ((tu & 3) * 4)) & 0xF)];
            write_rect_lut_semi_px::<MODE>(dst_px, entry);
            tu = tu.wrapping_add(du_u8);
        }
    } else {
        for dst_px in dst {
            let eff_u = (tu & win_mask_x) | win_off_x;
            let word = tex_page[usize::from(eff_u >> 2)];
            let entry = lut[usize::from((word >> ((eff_u & 3) * 4)) & 0xF)];
            write_rect_lut_semi_px::<MODE>(dst_px, entry);
            tu = tu.wrapping_add(du_u8);
        }
    }
}

/// Fast sequential 8bpp raw opaque rectangle scanline unpacker (2 pixels per halfword).
#[inline(always)]
fn draw_rect_8bpp_raw_opaque_seq(
    tex_page: &[u16; 128],
    mut dst: &mut [u16],
    clut256: &[u16; 256],
    mut tu: u8,
    set_mask: u16,
    skip_zero_word: bool,
) {
    if !dst.is_empty() && (tu & 1) != 0 {
        let word = tex_page[usize::from(tu >> 1)];
        let texel = clut256[usize::from(word >> 8)];
        if texel != 0 {
            dst[0] = texel | set_mask;
        }
        dst = &mut dst[1..];
        tu = tu.wrapping_add(1);
    }

    let (chunks, tail) = dst.as_chunks_mut::<2>();
    for chunk in chunks {
        let word = tex_page[usize::from(tu >> 1)];
        if !(skip_zero_word && word == 0) {
            let p0 = clut256[usize::from(word & 0xFF)];
            if p0 != 0 {
                chunk[0] = p0 | set_mask;
            }
            let p1 = clut256[usize::from(word >> 8)];
            if p1 != 0 {
                chunk[1] = p1 | set_mask;
            }
        }
        tu = tu.wrapping_add(2);
    }

    if let Some(slot) = tail.first_mut() {
        let word = tex_page[usize::from(tu >> 1)];
        let texel = clut256[usize::from(word & 0xFF)];
        if texel != 0 {
            *slot = texel | set_mask;
        }
    }
}

/// Fast sequential 8bpp opaque rectangle scanline unpacker using a precomputed 256-entry LUT.
#[inline(always)]
fn draw_rect_8bpp_lut_opaque_seq(
    tex_page: &[u16; 128],
    mut dst: &mut [u16],
    lut: &[u32; 256],
    mut tu: u8,
    skip_zero_word: bool,
) {
    if !dst.is_empty() && (tu & 1) != 0 {
        let word = tex_page[usize::from(tu >> 1)];
        let entry = lut[usize::from(word >> 8)];
        if entry != 0 {
            dst[0] = entry as u16;
        }
        dst = &mut dst[1..];
        tu = tu.wrapping_add(1);
    }

    let (chunks, tail) = dst.as_chunks_mut::<2>();
    for chunk in chunks {
        let word = tex_page[usize::from(tu >> 1)];
        if !(skip_zero_word && word == 0) {
            let p0 = lut[usize::from(word & 0xFF)];
            if p0 != 0 {
                chunk[0] = p0 as u16;
            }
            let p1 = lut[usize::from(word >> 8)];
            if p1 != 0 {
                chunk[1] = p1 as u16;
            }
        }
        tu = tu.wrapping_add(2);
    }

    if let Some(slot) = tail.first_mut() {
        let word = tex_page[usize::from(tu >> 1)];
        let entry = lut[usize::from(word & 0xFF)];
        if entry != 0 {
            *slot = entry as u16;
        }
    }
}

/// General 8bpp opaque rectangle scanline loop using a precomputed 256-entry LUT (handles texwin / X-flip).
fn draw_rect_8bpp_lut_opaque_general(
    tex_page: &[u16; 128],
    dst: &mut [u16],
    lut: &[u32; 256],
    mut tu: u8,
    du_u8: u8,
    win_mask_x: u8,
    win_off_x: u8,
) {
    for dst_px in dst {
        let eff_u = (tu & win_mask_x) | win_off_x;
        let word = tex_page[usize::from(eff_u >> 1)];
        let entry = lut[usize::from((word >> ((eff_u & 1) << 3)) & 0xFF)];
        if entry != 0 {
            *dst_px = entry as u16;
        }
        tu = tu.wrapping_add(du_u8);
    }
}

/// Fast sequential 8bpp semi-transparent rectangle scanline unpacker using a precomputed 256-entry LUT.
#[inline(always)]
fn draw_rect_8bpp_lut_semi_seq<const MODE: u8>(
    tex_page: &[u16; 128],
    mut dst: &mut [u16],
    lut: &[u32; 256],
    mut tu: u8,
    skip_zero_word: bool,
) {
    if !dst.is_empty() && (tu & 1) != 0 {
        let word = tex_page[usize::from(tu >> 1)];
        write_rect_lut_semi_px::<MODE>(&mut dst[0], lut[usize::from(word >> 8)]);
        dst = &mut dst[1..];
        tu = tu.wrapping_add(1);
    }

    let (chunks, tail) = dst.as_chunks_mut::<2>();
    for chunk in chunks {
        let word = tex_page[usize::from(tu >> 1)];
        if !(skip_zero_word && word == 0) {
            write_rect_lut_semi_px::<MODE>(&mut chunk[0], lut[usize::from(word & 0xFF)]);
            write_rect_lut_semi_px::<MODE>(&mut chunk[1], lut[usize::from(word >> 8)]);
        }
        tu = tu.wrapping_add(2);
    }

    if let Some(slot) = tail.first_mut() {
        let word = tex_page[usize::from(tu >> 1)];
        write_rect_lut_semi_px::<MODE>(slot, lut[usize::from(word & 0xFF)]);
    }
}

/// General 8bpp semi-transparent rectangle scanline loop using a precomputed 256-entry LUT.
fn draw_rect_8bpp_lut_semi_general<const MODE: u8>(
    tex_page: &[u16; 128],
    dst: &mut [u16],
    lut: &[u32; 256],
    mut tu: u8,
    du_u8: u8,
    win_mask_x: u8,
    win_off_x: u8,
) {
    for dst_px in dst {
        let eff_u = (tu & win_mask_x) | win_off_x;
        let word = tex_page[usize::from(eff_u >> 1)];
        let entry = lut[usize::from((word >> ((eff_u & 1) << 3)) & 0xFF)];
        write_rect_lut_semi_px::<MODE>(dst_px, entry);
        tu = tu.wrapping_add(du_u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic xorshift64 PRNG for reproducible randomized tests.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }

        fn next_bool(&mut self) -> bool {
            (self.next_u64() & 1) != 0
        }

        fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (i64::from(hi) - i64::from(lo) + 1) as u64;
            lo + (self.next_u64() % span) as i32
        }
    }

    /// Reference 2D edge function (`i64`) copied verbatim from the original implementation.
    const fn ref_edge(ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32) -> i64 {
        (bx - ax) as i64 * (py - ay) as i64 - (by - ay) as i64 * (px - ax) as i64
    }

    /// Reference edge bias (`i64`) copied verbatim from the original implementation.
    const fn ref_edge_bias(ax: i32, ay: i32, bx: i32, by: i32) -> i64 {
        if (ay == by && bx > ax) || by < ay { 0 } else { -1 }
    }

    /// Reference texel sampler copied verbatim from the original implementation.
    fn ref_sample_texel(gpu: &Gpu, tex: &TexParams, u: i32, v: i32) -> u16 {
        let tu = ((u as u8) & tex.win_mask_x) | tex.win_off_x;
        let tv = ((v as u8) & tex.win_mask_y) | tex.win_off_y;
        let vy = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
        let row = vy * VRAM_WIDTH;

        match tex.depth {
            0 => {
                let vx = (tex.page_x + usize::from(tu >> 2)) & (VRAM_WIDTH - 1);
                let word = gpu.vram[row + vx];
                let idx = usize::from((word >> ((tu & 3) * 4)) & 0xF);
                let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                gpu.vram[tex.clut_y * VRAM_WIDTH + cx]
            }
            1 => {
                let vx = (tex.page_x + usize::from(tu >> 1)) & (VRAM_WIDTH - 1);
                let word = gpu.vram[row + vx];
                let idx = usize::from((word >> ((tu & 1) * 8)) & 0xFF);
                let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                gpu.vram[tex.clut_y * VRAM_WIDTH + cx]
            }
            _ => {
                let vx = (tex.page_x + usize::from(tu)) & (VRAM_WIDTH - 1);
                gpu.vram[row + vx]
            }
        }
    }

    /// Reference `plot_pixel` copied verbatim from the original implementation.
    #[allow(clippy::too_many_arguments)]
    fn ref_plot_pixel(
        gpu: &mut Gpu,
        x: usize,
        y: usize,
        mut r8: i32,
        mut g8: i32,
        mut b8: i32,
        semi_trans: bool,
        blend_mode: u8,
        dither: bool,
        tex_mask_bit: u16,
    ) {
        let idx = y * VRAM_WIDTH + x;
        let bg = gpu.vram[idx];
        if gpu.check_mask_bit && (bg & 0x8000) != 0 {
            return;
        }
        if dither {
            let d = DITHER_TABLE[y & 3][x & 3];
            r8 = (r8 + d).clamp(0, 255);
            g8 = (g8 + d).clamp(0, 255);
            b8 = (b8 + d).clamp(0, 255);
        }
        let mut r5 = r8 >> 3;
        let mut g5 = g8 >> 3;
        let mut b5 = b8 >> 3;
        if semi_trans {
            (r5, g5, b5) = blend_5bit(bg, r5, g5, b5, blend_mode);
        }
        let mask = tex_mask_bit | if gpu.set_mask_bit { 0x8000 } else { 0 };
        gpu.vram[idx] = pack_rgb555(r5, g5, b5, mask);
    }

    /// Reference `draw_triangle` copied verbatim from the original implementation.
    #[allow(clippy::too_many_arguments)]
    fn ref_draw_triangle(
        gpu: &mut Gpu,
        v0: Vertex,
        mut v1: Vertex,
        mut v2: Vertex,
        gouraud: bool,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        tex: &TexParams,
    ) {
        let mut area = ref_edge(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if area == 0 {
            return;
        }
        if area < 0 {
            core::mem::swap(&mut v1, &mut v2);
            area = -area;
        }

        let raw_min_x = v0.x.min(v1.x).min(v2.x);
        let raw_max_x = v0.x.max(v1.x).max(v2.x);
        let raw_min_y = v0.y.min(v1.y).min(v2.y);
        let raw_max_y = v0.y.max(v1.y).max(v2.y);
        if (raw_max_x - raw_min_x) >= 1024 || (raw_max_y - raw_min_y) >= 512 {
            return;
        }

        let clip_x1 = gpu.draw_area_x1.max(0);
        let clip_y1 = gpu.draw_area_y1.max(0);
        let clip_x2 = gpu.draw_area_x2.min((VRAM_WIDTH - 1) as i32);
        let clip_y2 = gpu.draw_area_y2.min((VRAM_HEIGHT - 1) as i32);
        if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
            return;
        }

        let min_x = raw_min_x.max(clip_x1);
        let max_x = raw_max_x.min(clip_x2);
        let min_y = raw_min_y.max(clip_y1);
        let max_y = raw_max_y.min(clip_y2);
        if min_x > max_x || min_y > max_y {
            return;
        }

        let a12 = (v1.y - v2.y) as i64;
        let b12 = (v2.x - v1.x) as i64;
        let a20 = (v2.y - v0.y) as i64;
        let b20 = (v0.x - v2.x) as i64;
        let a01 = (v0.y - v1.y) as i64;
        let b01 = (v1.x - v0.x) as i64;

        let bias0 = ref_edge_bias(v1.x, v1.y, v2.x, v2.y);
        let bias1 = ref_edge_bias(v2.x, v2.y, v0.x, v0.y);
        let bias2 = ref_edge_bias(v0.x, v0.y, v1.x, v1.y);

        let dither = gpu.dither && (gouraud || (textured && !raw_tex));
        let blend_mode = if textured { tex.blend_mode } else { gpu.semi_trans_mode };

        let needs_rgb = gouraud || !textured || !raw_tex;
        let (r_dx, r_dy, g_dx, g_dy, b_dx, b_dy) = if gouraud {
            let dr_dx =
                (((v0.r as i64 * a12 + v1.r as i64 * a20 + v2.r as i64 * a01) << 12) / area) as i32;
            let dr_dy =
                (((v0.r as i64 * b12 + v1.r as i64 * b20 + v2.r as i64 * b01) << 12) / area) as i32;
            let dg_dx =
                (((v0.g as i64 * a12 + v1.g as i64 * a20 + v2.g as i64 * a01) << 12) / area) as i32;
            let dg_dy =
                (((v0.g as i64 * b12 + v1.g as i64 * b20 + v2.g as i64 * b01) << 12) / area) as i32;
            let db_dx =
                (((v0.b as i64 * a12 + v1.b as i64 * a20 + v2.b as i64 * a01) << 12) / area) as i32;
            let db_dy =
                (((v0.b as i64 * b12 + v1.b as i64 * b20 + v2.b as i64 * b01) << 12) / area) as i32;
            (dr_dx, dr_dy, dg_dx, dg_dy, db_dx, db_dy)
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        let (u_dx, u_dy, v_dx, v_dy) = if textured {
            let du_dx =
                (((v0.u as i64 * a12 + v1.u as i64 * a20 + v2.u as i64 * a01) << 12) / area) as i32;
            let du_dy =
                (((v0.u as i64 * b12 + v1.u as i64 * b20 + v2.u as i64 * b01) << 12) / area) as i32;
            let dv_dx =
                (((v0.v as i64 * a12 + v1.v as i64 * a20 + v2.v as i64 * a01) << 12) / area) as i32;
            let dv_dy =
                (((v0.v as i64 * b12 + v1.v as i64 * b20 + v2.v as i64 * b01) << 12) / area) as i32;
            (du_dx, du_dy, dv_dx, dv_dy)
        } else {
            (0, 0, 0, 0)
        };

        let mut w0_row = ref_edge(v1.x, v1.y, v2.x, v2.y, min_x, min_y);
        let mut w1_row = ref_edge(v2.x, v2.y, v0.x, v0.y, min_x, min_y);
        let mut w2_row = ref_edge(v0.x, v0.y, v1.x, v1.y, min_x, min_y);

        let mut r_row = if gouraud {
            ((((v0.r as i64 * w0_row + v1.r as i64 * w1_row + v2.r as i64 * w2_row) << 12) / area)
                as i32)
                .wrapping_add(0x800)
        } else {
            v0.r << 12
        };
        let mut g_row = if gouraud {
            ((((v0.g as i64 * w0_row + v1.g as i64 * w1_row + v2.g as i64 * w2_row) << 12) / area)
                as i32)
                .wrapping_add(0x800)
        } else {
            v0.g << 12
        };
        let mut b_row = if gouraud {
            ((((v0.b as i64 * w0_row + v1.b as i64 * w1_row + v2.b as i64 * w2_row) << 12) / area)
                as i32)
                .wrapping_add(0x800)
        } else {
            v0.b << 12
        };
        let mut u_row = if textured {
            ((((v0.u as i64 * w0_row + v1.u as i64 * w1_row + v2.u as i64 * w2_row) << 12) / area)
                as i32)
                .wrapping_add(0x800)
        } else {
            0
        };
        let mut v_row = if textured {
            ((((v0.v as i64 * w0_row + v1.v as i64 * w1_row + v2.v as i64 * w2_row) << 12) / area)
                as i32)
                .wrapping_add(0x800)
        } else {
            0
        };

        let flat_pixel = if !textured && !gouraud && !semi_trans && !dither {
            let mask = if gpu.set_mask_bit { 0x8000 } else { 0 };
            Some(pack_rgb555(v0.r >> 3, v0.g >> 3, v0.b >> 3, mask))
        } else {
            None
        };

        for y in min_y..=max_y {
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut r_cur = r_row;
            let mut g_cur = g_row;
            let mut b_cur = b_row;
            let mut u_cur = u_row;
            let mut v_cur = v_row;

            let mut entered = false;
            for x in min_x..=max_x {
                if (w0 + bias0) >= 0 && (w1 + bias1) >= 0 && (w2 + bias2) >= 0 {
                    entered = true;
                    if let Some(px) = flat_pixel {
                        let idx = (y as usize) * VRAM_WIDTH + (x as usize);
                        if !gpu.check_mask_bit || (gpu.vram[idx] & 0x8000) == 0 {
                            gpu.vram[idx] = px;
                        }
                    } else if textured {
                        let texel = ref_sample_texel(gpu, tex, u_cur >> 12, v_cur >> 12);
                        if texel != 0 {
                            let tex_stp = texel & 0x8000;
                            let do_blend = semi_trans && tex_stp != 0;
                            if raw_tex {
                                let tr = i32::from(texel & 0x1F);
                                let tg = i32::from((texel >> 5) & 0x1F);
                                let tb = i32::from((texel >> 10) & 0x1F);
                                let idx = (y as usize) * VRAM_WIDTH + (x as usize);
                                let bg = gpu.vram[idx];
                                if !gpu.check_mask_bit || (bg & 0x8000) == 0 {
                                    let (fr, fg, fb) = if do_blend {
                                        blend_5bit(bg, tr, tg, tb, blend_mode)
                                    } else {
                                        (tr, tg, tb)
                                    };
                                    let mask = tex_stp | if gpu.set_mask_bit { 0x8000 } else { 0 };
                                    gpu.vram[idx] = pack_rgb555(fr, fg, fb, mask);
                                }
                            } else {
                                let sr = (r_cur >> 12).clamp(0, 255);
                                let sg = (g_cur >> 12).clamp(0, 255);
                                let sb = (b_cur >> 12).clamp(0, 255);
                                let mr = ((i32::from(texel & 0x1F) * sr) >> 4).min(255);
                                let mg = ((i32::from((texel >> 5) & 0x1F) * sg) >> 4).min(255);
                                let mb = ((i32::from((texel >> 10) & 0x1F) * sb) >> 4).min(255);
                                ref_plot_pixel(
                                    gpu, x as usize, y as usize, mr, mg, mb, do_blend, blend_mode,
                                    dither, tex_stp,
                                );
                            }
                        }
                    } else {
                        let sr = (r_cur >> 12).clamp(0, 255);
                        let sg = (g_cur >> 12).clamp(0, 255);
                        let sb = (b_cur >> 12).clamp(0, 255);
                        ref_plot_pixel(
                            gpu, x as usize, y as usize, sr, sg, sb, semi_trans, blend_mode,
                            dither, 0,
                        );
                    }
                } else if entered {
                    break;
                }

                w0 += a12;
                w1 += a20;
                w2 += a01;
                if needs_rgb && gouraud {
                    r_cur = r_cur.wrapping_add(r_dx);
                    g_cur = g_cur.wrapping_add(g_dx);
                    b_cur = b_cur.wrapping_add(b_dx);
                }
                if textured {
                    u_cur = u_cur.wrapping_add(u_dx);
                    v_cur = v_cur.wrapping_add(v_dx);
                }
            }

            w0_row += b12;
            w1_row += b20;
            w2_row += b01;
            if gouraud {
                r_row = r_row.wrapping_add(r_dy);
                g_row = g_row.wrapping_add(g_dy);
                b_row = b_row.wrapping_add(b_dy);
            }
            if textured {
                u_row = u_row.wrapping_add(u_dy);
                v_row = v_row.wrapping_add(v_dy);
            }
        }
    }

    /// Reference `draw_rect` copied verbatim from the original implementation.
    #[allow(clippy::too_many_arguments)]
    fn ref_draw_rect(
        gpu: &mut Gpu,
        x0: i32,
        y0: i32,
        w: i32,
        h: i32,
        r: i32,
        g: i32,
        b: i32,
        u0: i32,
        v0: i32,
        textured: bool,
        raw_tex: bool,
        semi_trans: bool,
        tex: &TexParams,
    ) {
        if w <= 0 || h <= 0 {
            return;
        }
        let clip_x1 = gpu.draw_area_x1.max(0);
        let clip_y1 = gpu.draw_area_y1.max(0);
        let clip_x2 = gpu.draw_area_x2.min((VRAM_WIDTH - 1) as i32);
        let clip_y2 = gpu.draw_area_y2.min((VRAM_HEIGHT - 1) as i32);
        if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
            return;
        }
        let min_x = x0.max(clip_x1);
        let max_x = (x0 + w - 1).min(clip_x2);
        let min_y = y0.max(clip_y1);
        let max_y = (y0 + h - 1).min(clip_y2);
        if min_x > max_x || min_y > max_y {
            return;
        }
        let blend_mode = gpu.semi_trans_mode;
        let du = if gpu.tex_rect_x_flip { -1 } else { 1 };
        let dv = if gpu.tex_rect_y_flip { -1 } else { 1 };
        let u_start = if gpu.tex_rect_x_flip { u0 + 1 } else { u0 };

        for y in min_y..=max_y {
            let tv = v0 + (y - y0) * dv;
            for x in min_x..=max_x {
                if textured {
                    let tu = u_start + (x - x0) * du;
                    let texel = ref_sample_texel(gpu, tex, tu, tv);
                    if texel == 0 {
                        continue;
                    }
                    let tex_stp = texel & 0x8000;
                    let do_blend = semi_trans && tex_stp != 0;
                    if raw_tex {
                        let tr = i32::from(texel & 0x1F);
                        let tg = i32::from((texel >> 5) & 0x1F);
                        let tb = i32::from((texel >> 10) & 0x1F);
                        let idx = (y as usize) * VRAM_WIDTH + (x as usize);
                        let bg = gpu.vram[idx];
                        if !gpu.check_mask_bit || (bg & 0x8000) == 0 {
                            let (fr, fg, fb) = if do_blend {
                                blend_5bit(bg, tr, tg, tb, blend_mode)
                            } else {
                                (tr, tg, tb)
                            };
                            let mask = tex_stp | if gpu.set_mask_bit { 0x8000 } else { 0 };
                            gpu.vram[idx] = pack_rgb555(fr, fg, fb, mask);
                        }
                    } else {
                        let mr = ((i32::from(texel & 0x1F) * r) >> 4).min(255);
                        let mg = ((i32::from((texel >> 5) & 0x1F) * g) >> 4).min(255);
                        let mb = ((i32::from((texel >> 10) & 0x1F) * b) >> 4).min(255);
                        ref_plot_pixel(
                            gpu, x as usize, y as usize, mr, mg, mb, do_blend, blend_mode, false,
                            tex_stp,
                        );
                    }
                } else {
                    ref_plot_pixel(
                        gpu, x as usize, y as usize, r, g, b, semi_trans, blend_mode, false, 0,
                    );
                }
            }
        }
    }

    fn seed_random_vram(gpu: &mut Gpu, rng: &mut Rng) {
        for slot in gpu.vram.iter_mut() {
            let v = rng.next_u32();
            // Include ~12.5% transparent (0x0000) texels and ~50% STP/mask bit set.
            *slot = if (v & 7) == 0 { 0 } else { (v >> 16) as u16 };
        }
    }

    #[test]
    fn triangle_scanline_span_matches_i64_edge_scan_exhaustively() {
        let mut rng = Rng::new(0xDEAD_BEEF_CAFE_1234);
        for case in 0..1000 {
            let v0 = Vertex {
                x: rng.range_i32(-100, 1100),
                y: rng.range_i32(-50, 560),
                ..Default::default()
            };
            let mut v1 = Vertex {
                x: v0.x + rng.range_i32(-300, 300),
                y: v0.y + rng.range_i32(-200, 200),
                ..Default::default()
            };
            let mut v2 = Vertex {
                x: v0.x + rng.range_i32(-300, 300),
                y: v0.y + rng.range_i32(-200, 200),
                ..Default::default()
            };
            // Include edge cases: horizontal edges, vertical edges, slivers.
            if case % 10 == 0 {
                v1.y = v0.y;
            } else if case % 10 == 1 {
                v1.x = v0.x;
            } else if case % 10 == 2 {
                v2.x = v0.x + (v1.x - v0.x) / 2;
                v2.y = v0.y + (v1.y - v0.y) / 2 + 1;
            }

            let raw_min_x = v0.x.min(v1.x).min(v2.x);
            let raw_max_x = v0.x.max(v1.x).max(v2.x);
            let raw_min_y = v0.y.min(v1.y).min(v2.y);
            let raw_max_y = v0.y.max(v1.y).max(v2.y);
            if raw_max_x - raw_min_x >= 1024 || raw_max_y - raw_min_y >= 512 {
                continue;
            }

            let area = ref_edge(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
            assert_eq!(area, i64::from(edge_i32(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y)));
            if area == 0 {
                continue;
            }
            if area < 0 {
                core::mem::swap(&mut v1, &mut v2);
            }

            let min_x = raw_min_x.max(0);
            let max_x = raw_max_x.min((VRAM_WIDTH - 1) as i32);
            let min_y = raw_min_y.max(0);
            let max_y = raw_max_y.min((VRAM_HEIGHT - 1) as i32);
            if min_x > max_x || min_y > max_y {
                continue;
            }

            let a12 = v1.y - v2.y;
            let b12 = v2.x - v1.x;
            let a20 = v2.y - v0.y;
            let b20 = v0.x - v2.x;
            let a01 = v0.y - v1.y;
            let b01 = v1.x - v0.x;

            let bias0 = edge_bias_i32(v1.x, v1.y, v2.x, v2.y);
            let bias1 = edge_bias_i32(v2.x, v2.y, v0.x, v0.y);
            let bias2 = edge_bias_i32(v0.x, v0.y, v1.x, v1.y);

            let mut w0_row = edge_i32(v1.x, v1.y, v2.x, v2.y, min_x, min_y) + bias0;
            let mut w1_row = edge_i32(v2.x, v2.y, v0.x, v0.y, min_x, min_y) + bias1;
            let mut w2_row = edge_i32(v0.x, v0.y, v1.x, v1.y, min_x, min_y) + bias2;

            for y in min_y..=max_y {
                let mut ref_first = None;
                let mut ref_last = None;
                for x in min_x..=max_x {
                    let e0 = ref_edge(v1.x, v1.y, v2.x, v2.y, x, y) + i64::from(bias0);
                    let e1 = ref_edge(v2.x, v2.y, v0.x, v0.y, x, y) + i64::from(bias1);
                    let e2 = ref_edge(v0.x, v0.y, v1.x, v1.y, x, y) + i64::from(bias2);
                    if e0 >= 0 && e1 >= 0 && e2 >= 0 {
                        if ref_first.is_none() {
                            ref_first = Some(x - min_x);
                        }
                        ref_last = Some(x - min_x);
                    }
                }
                let expected = ref_first.zip(ref_last);
                let actual =
                    triangle_scanline_span(max_x - min_x, w0_row, w1_row, w2_row, a12, a20, a01);
                assert_eq!(actual, expected, "span mismatch on case {case}, y={y}");

                w0_row += b12;
                w1_row += b20;
                w2_row += b01;
            }
        }
    }

    #[test]
    fn draw_triangle_bit_exact_against_reference() {
        let mut rng = Rng::new(0x1234_5678_9ABC_DEF0);
        let mut gpu_opt = Gpu::new();
        seed_random_vram(&mut gpu_opt, &mut rng);
        let mut gpu_ref = gpu_opt.clone();

        for case in 0..500 {
            let clip_x1 = rng.range_i32(0, 400);
            let clip_y1 = rng.range_i32(0, 200);
            let clip_x2 = (clip_x1 + rng.range_i32(0, 600)).min(1023);
            let clip_y2 = (clip_y1 + rng.range_i32(0, 300)).min(511);

            let dither = rng.next_bool();
            let set_mask = rng.next_bool();
            let check_mask = (case % 5) == 0;
            let semi_mode = (rng.next_u32() & 3) as u8;
            let use_texwin = (case % 4) == 0;
            let tw_mx = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_my = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_ox = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_oy = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };

            for gpu in [&mut gpu_opt, &mut gpu_ref] {
                gpu.draw_area_x1 = clip_x1;
                gpu.draw_area_y1 = clip_y1;
                gpu.draw_area_x2 = clip_x2;
                gpu.draw_area_y2 = clip_y2;
                gpu.dither = dither;
                gpu.set_mask_bit = set_mask;
                gpu.check_mask_bit = check_mask;
                gpu.semi_trans_mode = semi_mode;
                gpu.texwin_mask_x = tw_mx;
                gpu.texwin_mask_y = tw_my;
                gpu.texwin_off_x = tw_ox;
                gpu.texwin_off_y = tw_oy;
            }

            let gouraud = rng.next_bool();
            let textured = (case % 3) != 0;
            let raw_tex = rng.next_bool();
            let semi_trans = rng.next_bool();
            let depth = (rng.next_u32() & 3) as u16;
            let tpage =
                (rng.next_u32() as u16 & 0x1F) | ((rng.next_u32() as u16 & 3) << 5) | (depth << 7);

            let base_x = rng.range_i32(clip_x1 - 40, clip_x2 + 20);
            let base_y = rng.range_i32(clip_y1 - 40, clip_y2 + 20);

            // Force some CLUT overlaps and extreme slivers.
            let clut = if case % 11 == 0 {
                // Deliberately place CLUT inside destination region!
                let cy = (base_y.clamp(0, 511) as u16) & 0x1FF;
                let cx = ((base_x.clamp(0, 1023) as u16) >> 4) & 0x3F;
                (cy << 6) | cx
            } else if case % 11 == 1 {
                // Wrapped 8bpp CLUT near right edge of VRAM.
                let cy = (base_y.clamp(0, 511) as u16) & 0x1FF;
                (cy << 6) | 60
            } else {
                rng.next_u32() as u16
            };

            let mut make_v = |dx_range: i32, dy_range: i32| Vertex {
                x: base_x + rng.range_i32(-dx_range, dx_range),
                y: base_y + rng.range_i32(-dy_range, dy_range),
                r: rng.range_i32(0, 255),
                g: rng.range_i32(0, 255),
                b: rng.range_i32(0, 255),
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };
            let v0 = make_v(80, 60);
            let v1 = make_v(80, 60);
            let mut v2 = make_v(80, 60);

            // Explicitly exercise degenerate, oversized, and area==1 sliver triangles.
            if case == 0 {
                v2.x = v0.x;
                v2.y = v0.y;
            } else if case == 1 {
                v2.x = v0.x + 1024;
            } else if case == 2 {
                v2.y = v0.y + 512;
            } else if case == 3 {
                // Sliver with area == 1 and large gradients.
                let s0 = Vertex { x: clip_x1, y: clip_y1, r: 0, g: 255, b: 128, u: 0, v: 255 };
                let s1 = Vertex {
                    x: (clip_x1 + 100).min(1023),
                    y: (clip_y1 + 50).min(511),
                    r: 255,
                    g: 0,
                    b: 255,
                    u: 255,
                    v: 0,
                };
                let s2 = Vertex {
                    x: (clip_x1 + 98).min(1023),
                    y: (clip_y1 + 49).min(511),
                    r: 128,
                    g: 128,
                    b: 0,
                    u: 128,
                    v: 128,
                };
                let tex = gpu_opt.make_tex_params(tpage, clut);
                gpu_opt.draw_triangle(s0, s1, s2, true, true, false, false, &tex);
                ref_draw_triangle(&mut gpu_ref, s0, s1, s2, true, true, false, false, &tex);
                assert_eq!(gpu_opt.vram, gpu_ref.vram, "sliver mismatch");
                continue;
            }

            let tex = gpu_opt.make_tex_params(tpage, clut);
            gpu_opt.draw_triangle(v0, v1, v2, gouraud, textured, raw_tex, semi_trans, &tex);
            ref_draw_triangle(
                &mut gpu_ref,
                v0,
                v1,
                v2,
                gouraud,
                textured,
                raw_tex,
                semi_trans,
                &tex,
            );

            assert_eq!(
                gpu_opt.vram, gpu_ref.vram,
                "draw_triangle mismatch on case {case} (g={gouraud}, tex={textured}, raw={raw_tex}, semi={semi_trans}, dither={dither}, depth={depth}, check_mask={check_mask}, tw={use_texwin})"
            );
        }
    }

    #[test]
    fn draw_rect_bit_exact_against_reference() {
        let mut rng = Rng::new(0xCAFE_BABE_F00D_9999);
        let mut gpu_opt = Gpu::new();
        seed_random_vram(&mut gpu_opt, &mut rng);
        let mut gpu_ref = gpu_opt.clone();

        for case in 0..500 {
            let clip_x1 = rng.range_i32(0, 400);
            let clip_y1 = rng.range_i32(0, 200);
            let clip_x2 = (clip_x1 + rng.range_i32(0, 600)).min(1023);
            let clip_y2 = (clip_y1 + rng.range_i32(0, 300)).min(511);

            let set_mask = rng.next_bool();
            let check_mask = (case % 6) == 0;
            let semi_mode = (rng.next_u32() & 3) as u8;
            let x_flip = (case % 5) == 1;
            let y_flip = (case % 5) == 2;
            let use_texwin = (case % 4) == 0;
            let tw_mx = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_my = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_ox = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_oy = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };

            for gpu in [&mut gpu_opt, &mut gpu_ref] {
                gpu.draw_area_x1 = clip_x1;
                gpu.draw_area_y1 = clip_y1;
                gpu.draw_area_x2 = clip_x2;
                gpu.draw_area_y2 = clip_y2;
                gpu.set_mask_bit = set_mask;
                gpu.check_mask_bit = check_mask;
                gpu.semi_trans_mode = semi_mode;
                gpu.tex_rect_x_flip = x_flip;
                gpu.tex_rect_y_flip = y_flip;
                gpu.texwin_mask_x = tw_mx;
                gpu.texwin_mask_y = tw_my;
                gpu.texwin_off_x = tw_ox;
                gpu.texwin_off_y = tw_oy;
            }

            let textured = (case % 5) != 0;
            let raw_tex = rng.next_bool();
            let semi_trans = rng.next_bool();
            let depth = (rng.next_u32() & 3) as u16;
            let x0 = rng.range_i32(clip_x1 - 20, clip_x2 + 10);
            let y0 = rng.range_i32(clip_y1 - 20, clip_y2 + 10);
            let w = match case % 7 {
                0 => 0,
                1 => 1,
                2 => rng.range_i32(2, 7),
                3 => 8,
                4 => 16,
                _ => rng.range_i32(1, 200),
            };
            let h = match case % 6 {
                0 => 0,
                1 => 1,
                2 => rng.range_i32(2, 8),
                _ => rng.range_i32(1, 64),
            };
            let r = rng.range_i32(0, 255);
            let g = rng.range_i32(0, 255);
            let b = rng.range_i32(0, 255);
            let u0 = if case % 8 == 0 { rng.range_i32(248, 255) } else { rng.range_i32(0, 255) };
            let v0 = if case % 8 == 1 { rng.range_i32(248, 255) } else { rng.range_i32(0, 255) };

            // Deliberately test self-overlapping textures, self-overlapping CLUTs, and wrapped page_x=15.
            let page_x_idx = if case % 9 == 0 {
                15u16
            } else if case % 9 == 1 {
                ((x0.clamp(0, 1023) as u16) >> 6) & 0xF
            } else {
                (rng.next_u32() as u16) & 0xF
            };
            let page_y_bit = if case % 9 == 1 {
                ((y0.clamp(0, 511) as u16) >> 8) & 1
            } else {
                (rng.next_u32() as u16) & 1
            };
            let tpage = page_x_idx | (page_y_bit << 4) | (u16::from(semi_mode) << 5) | (depth << 7);

            let clut = if case % 11 == 0 {
                let cy = (y0.clamp(0, 511) as u16) & 0x1FF;
                let cx = ((x0.clamp(0, 1023) as u16) >> 4) & 0x3F;
                (cy << 6) | cx
            } else if case % 11 == 1 {
                let cy = (y0.clamp(0, 511) as u16) & 0x1FF;
                (cy << 6) | 62
            } else {
                rng.next_u32() as u16
            };

            let tex = gpu_opt.make_tex_params(tpage, clut);
            gpu_opt.draw_rect(x0, y0, w, h, r, g, b, u0, v0, textured, raw_tex, semi_trans, &tex);
            ref_draw_rect(
                &mut gpu_ref,
                x0,
                y0,
                w,
                h,
                r,
                g,
                b,
                u0,
                v0,
                textured,
                raw_tex,
                semi_trans,
                &tex,
            );

            assert_eq!(
                gpu_opt.vram, gpu_ref.vram,
                "draw_rect mismatch on case {case} (x0={x0}, y0={y0}, w={w}, h={h}, tex={textured}, raw={raw_tex}, semi={semi_trans}, depth={depth}, xflip={x_flip}, yflip={y_flip}, check_mask={check_mask}, tw={use_texwin})"
            );
        }
    }

    #[test]
    fn mod_dither_luts_match_reference_exhaustively() {
        // Exhaustively prove DITHER_CLAMP5_{R,G,B} for ALL (t in 0..32, s in 0..256, d in -4..=3).
        for t in 0i32..32 {
            for s in 0i32..256 {
                let raw_mod = (t * s) >> 4;
                let clamped_mod = raw_mod.min(255);
                for d in -4i32..=3 {
                    let expected = ((clamped_mod + d).clamp(0, 255) >> 3) as u16;
                    let idx = (raw_mod + d + 4) as usize;
                    assert!(idx < 512, "index out of bounds: {idx}");
                    assert_eq!(
                        DITHER_CLAMP5_R[idx], expected,
                        "MOD_DITHER_R mismatch for t={t}, s={s}, d={d}"
                    );
                    assert_eq!(DITHER_CLAMP5_G[idx], expected << 5);
                    assert_eq!(DITHER_CLAMP5_B[idx], expected << 10);
                }

                // Exhaustively prove MOD_CLAMP5_{R,G,B} for undithered modulation.
                let expected_nodither = ((t * s) >> 7).min(31) as u16;
                let idx_nd = ((t * s) >> 7) as usize;
                assert!(idx_nd < 64, "nodither index out of bounds: {idx_nd}");
                assert_eq!(MOD_CLAMP5_R[idx_nd], expected_nodither);
                assert_eq!(MOD_CLAMP5_G[idx_nd], expected_nodither << 5);
                assert_eq!(MOD_CLAMP5_B[idx_nd], expected_nodither << 10);
            }
        }

        // Exhaustively prove untextured Gouraud dithering for ALL (c in 0..256, d in -4..=3).
        for c in 0i32..256 {
            for d in -4i32..=3 {
                let expected = ((c + d).clamp(0, 255) >> 3) as u16;
                let idx = (c + d + 4) as usize;
                assert!(idx < 512);
                assert_eq!(DITHER_CLAMP5_R[idx], expected);
                assert_eq!(DITHER_CLAMP5_G[idx], expected << 5);
                assert_eq!(DITHER_CLAMP5_B[idx], expected << 10);
            }
        }

        // Verify dither offset tables stay consistent with DITHER_TABLE.
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(DITHER_TABLE_BIAS4[y][x], DITHER_TABLE[y][x] + 4);
                assert_eq!(DITHER_LUT_ROW[y][x], ((DITHER_TABLE[y][x] + 4) as usize) << 4);
            }
        }
    }

    #[test]
    fn round2_hot_paths_bit_exact_against_reference() {
        let mut rng = Rng::new(0x2026_0222_55AA_77CC);
        let mut gpu_opt = Gpu::new();
        seed_random_vram(&mut gpu_opt, &mut rng);
        let mut gpu_ref = gpu_opt.clone();

        // 1. Hammer 4bpp flat dithered/undithered triangles across small (<96), threshold (~96),
        //    and large (>=96) bounding boxes, including (0,0,0) black modulation and all-zero CLUT.
        for case in 0..240 {
            let dither = (case % 3) != 0;
            let set_mask = rng.next_bool();
            let use_texwin = (case % 4) == 0;
            let tw_mx = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_my = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_ox = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_oy = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };

            for gpu in [&mut gpu_opt, &mut gpu_ref] {
                gpu.draw_area_x1 = 0;
                gpu.draw_area_y1 = 0;
                gpu.draw_area_x2 = 1023;
                gpu.draw_area_y2 = 511;
                gpu.dither = dither;
                gpu.set_mask_bit = set_mask;
                gpu.check_mask_bit = false;
                gpu.texwin_mask_x = tw_mx;
                gpu.texwin_mask_y = tw_my;
                gpu.texwin_off_x = tw_ox;
                gpu.texwin_off_y = tw_oy;
            }

            let tpage = (rng.next_u32() as u16 & 0x1F) | ((rng.next_u32() as u16 & 3) << 5);
            let clut = rng.next_u32() as u16;
            if case == 0 {
                // Zero out the 16-entry CLUT to test early-exit all-transparent path.
                let cx = usize::from(clut & 0x3F) * 16;
                let cy = usize::from((clut >> 6) & 0x1FF);
                for i in 0..16 {
                    let idx = cy * VRAM_WIDTH + ((cx + i) & (VRAM_WIDTH - 1));
                    gpu_opt.vram[idx] = 0;
                    gpu_ref.vram[idx] = 0;
                }
            }

            let (dx_max, dy_max) = match case % 3 {
                0 => (6, 6),     // tiny (< 96 bbox pixels)
                1 => (12, 10),   // near threshold (~96 bbox pixels)
                _ => (120, 100), // large (>= 96 bbox pixels)
            };
            let bx = rng.range_i32(20, 880);
            let by = rng.range_i32(20, 390);
            let (r, g, b) = if case % 16 == 1 {
                (0, 0, 0) // black modulation on opaque texels must still write 0x0000/mask!
            } else if case % 16 == 2 {
                (255, 255, 255) // peak modulation (tests m >= 256 saturation)
            } else {
                (rng.range_i32(0, 255), rng.range_i32(0, 255), rng.range_i32(0, 255))
            };
            let v0 = Vertex {
                x: bx,
                y: by,
                r,
                g,
                b,
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };
            let v1 = Vertex {
                x: bx + rng.range_i32(1, dx_max),
                y: by + rng.range_i32(0, dy_max),
                r,
                g,
                b,
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };
            let v2 = Vertex {
                x: bx + rng.range_i32(0, dx_max),
                y: by + rng.range_i32(1, dy_max),
                r,
                g,
                b,
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };

            let tex = gpu_opt.make_tex_params(tpage, clut);
            gpu_opt.draw_triangle(v0, v1, v2, false, true, false, false, &tex);
            ref_draw_triangle(&mut gpu_ref, v0, v1, v2, false, true, false, false, &tex);
            assert_eq!(gpu_opt.vram, gpu_ref.vram, "4bpp flat case {case} mismatch");
        }

        // 2. Hammer 4bpp/8bpp/15bpp Gouraud modulated + untextured Gouraud with near-0 and near-255
        //    gradient edges, texwin, check_mask, and sliver triangles.
        for case in 0..300 {
            let dither = rng.next_bool();
            let set_mask = rng.next_bool();
            let check_mask = (case % 5) == 0;
            let semi_trans = (case % 4) == 0;
            let textured = (case % 3) != 0;
            let use_texwin = (case % 3) == 1;
            let tw_mx = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_my = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_ox = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_oy = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let semi_mode = (rng.next_u32() & 3) as u8;

            for gpu in [&mut gpu_opt, &mut gpu_ref] {
                gpu.dither = dither;
                gpu.set_mask_bit = set_mask;
                gpu.check_mask_bit = check_mask;
                gpu.semi_trans_mode = semi_mode;
                gpu.texwin_mask_x = tw_mx;
                gpu.texwin_mask_y = tw_my;
                gpu.texwin_off_x = tw_ox;
                gpu.texwin_off_y = tw_oy;
            }

            let depth = (case % 3) as u16;
            let tpage =
                (rng.next_u32() as u16 & 0x1F) | ((rng.next_u32() as u16 & 3) << 5) | (depth << 7);
            let clut = rng.next_u32() as u16;
            let bx = rng.range_i32(10, 860);
            let by = rng.range_i32(10, 380);

            // Force extreme 0/255 gradients on half the cases to exercise span_rgb_in_range edges.
            let extreme = (case & 1) == 0;
            let pick_c = |rng: &mut Rng| {
                if extreme {
                    match rng.next_u32() % 5 {
                        0 => 0,
                        1 => 1,
                        2 => 254,
                        3 => 255,
                        _ => rng.range_i32(0, 255),
                    }
                } else {
                    rng.range_i32(0, 255)
                }
            };
            let v0 = Vertex {
                x: bx,
                y: by,
                r: pick_c(&mut rng),
                g: pick_c(&mut rng),
                b: pick_c(&mut rng),
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };
            let v1 = Vertex {
                x: bx + rng.range_i32(-120, 120),
                y: by + rng.range_i32(-90, 90),
                r: pick_c(&mut rng),
                g: pick_c(&mut rng),
                b: pick_c(&mut rng),
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };
            let v2 = Vertex {
                x: bx + rng.range_i32(-120, 120),
                y: by + rng.range_i32(-90, 90),
                r: pick_c(&mut rng),
                g: pick_c(&mut rng),
                b: pick_c(&mut rng),
                u: rng.range_i32(0, 255),
                v: rng.range_i32(0, 255),
            };

            let tex = gpu_opt.make_tex_params(tpage, clut);
            gpu_opt.draw_triangle(v0, v1, v2, true, textured, false, semi_trans, &tex);
            ref_draw_triangle(&mut gpu_ref, v0, v1, v2, true, textured, false, semi_trans, &tex);
            assert_eq!(
                gpu_opt.vram, gpu_ref.vram,
                "gouraud case {case} mismatch (tex={textured}, depth={depth}, dither={dither}, semi={semi_trans}, check_mask={check_mask}, tw={use_texwin})"
            );
        }

        // 3. Hammer 8bpp draw_rect (small, threshold 128px, and large 640x432-style sprites),
        //    both raw and modulated, semi_trans with and without STP bits set in the CLUT.
        for case in 0..200 {
            let set_mask = rng.next_bool();
            let check_mask = (case % 10) == 0;
            let semi_mode = (rng.next_u32() & 3) as u8;
            let x_flip = (case % 7) == 1;
            let y_flip = (case % 7) == 2;
            let use_texwin = (case % 5) == 0;
            let tw_mx = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_my = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_ox = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };
            let tw_oy = if use_texwin { (rng.next_u32() & 0x1F) as u8 } else { 0 };

            for gpu in [&mut gpu_opt, &mut gpu_ref] {
                gpu.set_mask_bit = set_mask;
                gpu.check_mask_bit = check_mask;
                gpu.semi_trans_mode = semi_mode;
                gpu.tex_rect_x_flip = x_flip;
                gpu.tex_rect_y_flip = y_flip;
                gpu.texwin_mask_x = tw_mx;
                gpu.texwin_mask_y = tw_my;
                gpu.texwin_off_x = tw_ox;
                gpu.texwin_off_y = tw_oy;
            }

            let raw_tex = (case % 4) == 0;
            let semi_trans = (case % 2) == 0;
            let (w, h) = match case % 6 {
                0 => (4, 6),     // 24px (< 32)
                1 => (8, 8),     // 64px (32..128)
                2 => (16, 8),    // 128px (exact LUT threshold)
                3 => (17, 9),    // odd width + odd height >= 128
                4 => (256, 64),  // large 8bpp tile
                _ => (320, 120), // Chrono Cross style large sprite
            };
            let x0 = rng.range_i32(0, 1023 - w);
            let y0 = rng.range_i32(0, 511 - h);
            let u0 = rng.range_i32(0, 255);
            let v0 = rng.range_i32(0, 255);
            let r = if case % 13 == 0 { 0 } else { rng.range_i32(0, 255) };
            let g = if case % 13 == 0 { 0 } else { rng.range_i32(0, 255) };
            let b = if case % 13 == 0 { 0 } else { rng.range_i32(0, 255) };
            let page_x_idx = (rng.next_u32() as u16) % 14;
            let page_y_bit = (rng.next_u32() as u16) & 1;
            let tpage = page_x_idx | (page_y_bit << 4) | (u16::from(semi_mode) << 5) | (1 << 7);
            let clut = rng.next_u32() as u16;

            // On some cases with semi_trans=true, clear bit 15 across the 256-entry CLUT
            // to exercise the `any_semi == false` fast path!
            if semi_trans && (case % 8) == 0 {
                let cx = usize::from(clut & 0x3F) * 16;
                let cy = usize::from((clut >> 6) & 0x1FF);
                for i in 0..256 {
                    let idx = cy * VRAM_WIDTH + ((cx + i) & (VRAM_WIDTH - 1));
                    gpu_opt.vram[idx] &= 0x7FFF;
                    gpu_ref.vram[idx] &= 0x7FFF;
                }
            }

            let tex = gpu_opt.make_tex_params(tpage, clut);
            gpu_opt.draw_rect(x0, y0, w, h, r, g, b, u0, v0, true, raw_tex, semi_trans, &tex);
            ref_draw_rect(
                &mut gpu_ref,
                x0,
                y0,
                w,
                h,
                r,
                g,
                b,
                u0,
                v0,
                true,
                raw_tex,
                semi_trans,
                &tex,
            );
            assert_eq!(
                gpu_opt.vram, gpu_ref.vram,
                "8bpp draw_rect case {case} mismatch (w={w}, h={h}, raw={raw_tex}, semi={semi_trans}, xflip={x_flip}, yflip={y_flip}, tw={use_texwin})"
            );
        }
    }
}
