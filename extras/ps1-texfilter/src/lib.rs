//! Optional sprite-safe and advanced PlayStation texture filtering extra for `ps1emu`.
//!
//! PlayStation VRAM packs multiple sprites, UI tiles, and 3D textures tightly into
//! 256x256 texture pages with zero-texel (`0x0000`) transparency and a bit-15
//! semi-transparency processing (STP) flag (`0x8000`). Standard unclamped bilinear
//! filtering can pull texels across sprite atlas boundaries or blend opaque edges with
//! neighboring transparent/STP texels, producing dark or colored seams.
//!
//! This crate provides:
//! - [`ExtraTexFilter`]: live-switchable player setting modes (`Off` by default, zero
//!   cost when disabled, falling back directly to the base Nearest/Bilinear setting).
//! - Standard setting constants ([`SETTING_NAME`], [`SETTING_LABEL`], [`CHOICES`]) and
//!   index/code conversion helpers.
//! - Pure-Rust reference implementations of every filter ([`sample_bilinear_clamped`],
//!   [`sample_bilinear_3d_only`], [`sample_three_point`], [`sample_xbr`],
//!   [`sample_jinc2`]) matching the `ps1-gpu-vk` compute shader math for independent
//!   unit testing and portable CPU/WebAssembly use.
#![forbid(unsafe_code)]

/// Setting identifier exposed to `forge-app`.
pub const SETTING_NAME: &str = "tex_filter_extra";

/// Human-readable label shown in the settings menu.
pub const SETTING_LABEL: &str = "Advanced texture filter";

/// Choice labels corresponding to [`ExtraTexFilter`] indices `0..=5`.
pub const CHOICES: &[&str] =
    &["Off", "Bilinear (No Edge Bleed)", "Bilinear (3D Only)", "3-Point", "xBR", "JINC2"];

/// Shader `filter_mode` code for base nearest-neighbor filtering.
pub const CODE_NEAREST: u32 = 0;

/// Shader `filter_mode` code for base bilinear filtering.
pub const CODE_BILINEAR: u32 = 1;

/// Shader `filter_mode` code for [`ExtraTexFilter::BilinearNoEdgeBleed`].
pub const CODE_BILINEAR_NO_EDGE_BLEED: u32 = 2;

/// Shader `filter_mode` code for [`ExtraTexFilter::Bilinear3dOnly`].
pub const CODE_BILINEAR_3D_ONLY: u32 = 3;

/// Shader `filter_mode` code for [`ExtraTexFilter::ThreePoint`].
pub const CODE_THREE_POINT: u32 = 4;

/// Shader `filter_mode` code for [`ExtraTexFilter::Xbr`].
pub const CODE_XBR: u32 = 5;

/// Shader `filter_mode` code for [`ExtraTexFilter::Jinc2`].
pub const CODE_JINC2: u32 = 6;

/// First positive root of the Bessel function `J1(x)`.
const BESSEL_J1_ZERO1: f32 = 3.831_706;

/// Second positive root of the Bessel function `J1(x)`.
const BESSEL_J1_ZERO2: f32 = 7.015_587;

/// Anti-ringing clamp blend factor for JINC2 (`0.0` = none, `1.0` = full inner-2x2 clamp).
const JINC2_AR_STRENGTH: f32 = 0.8;

/// Advanced texture filtering mode selected by the player.
///
/// Defaults to [`ExtraTexFilter::Off`], which delegates untouched to the base
/// Nearest/Bilinear setting with zero extra runtime cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExtraTexFilter {
    /// Disabled: uses the base `tex_filter` (Nearest or Bilinear) unchanged.
    #[default]
    Off,
    /// Bilinear 2x2 filtering clamped to each primitive's `[u_min..=u_max, v_min..=v_max]`
    /// bounds and respecting transparent (`0x0000`) and STP (`0x8000`) boundaries so
    /// adjacent atlas sprites and tiles never bleed into each other.
    BilinearNoEdgeBleed,
    /// Applies bilinear filtering to 3D triangles while keeping 2D rectangles/sprites
    /// (`PRIM_RECT`) strictly nearest-neighbor for crisp UI and bitmap text.
    Bilinear3dOnly,
    /// N64-style 3-point barycentric texel interpolation with PS1 transparency handling.
    ThreePoint,
    /// 2x/4x edge-directed xBR pixel-art texture upscaler clamped inside texture bounds.
    Xbr,
    /// Sharp 4x4 windowed JINC2 (Bessel `J1`) resampling filter with anti-ringing.
    Jinc2,
}

impl ExtraTexFilter {
    /// Convert a menu choice index (`0..CHOICES.len()`) into an [`ExtraTexFilter`].
    ///
    /// Out-of-range indices fall back to [`ExtraTexFilter::Off`].
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::BilinearNoEdgeBleed,
            2 => Self::Bilinear3dOnly,
            3 => Self::ThreePoint,
            4 => Self::Xbr,
            5 => Self::Jinc2,
            _ => Self::Off,
        }
    }

    /// Convert this mode into its menu choice index (`0..CHOICES.len()`).
    #[inline]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::BilinearNoEdgeBleed => 1,
            Self::Bilinear3dOnly => 2,
            Self::ThreePoint => 3,
            Self::Xbr => 4,
            Self::Jinc2 => 5,
        }
    }

    /// Returns `true` when this extra filter is disabled (`Off`).
    #[inline]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Numeric shader `filter_mode` code for this extra mode.
    ///
    /// Returns `0` for [`ExtraTexFilter::Off`] and `2..=6` for the five active modes.
    /// To combine with the base Nearest (`0`) / Bilinear (`1`) setting, use
    /// [`ExtraTexFilter::resolve_filter_code`].
    #[inline]
    pub const fn filter_code(self) -> u32 {
        match self {
            Self::Off => CODE_NEAREST,
            Self::BilinearNoEdgeBleed => CODE_BILINEAR_NO_EDGE_BLEED,
            Self::Bilinear3dOnly => CODE_BILINEAR_3D_ONLY,
            Self::ThreePoint => CODE_THREE_POINT,
            Self::Xbr => CODE_XBR,
            Self::Jinc2 => CODE_JINC2,
        }
    }

    /// Resolve the effective shader `filter_mode` code given the base filter code
    /// (`0` for Nearest, `1` for Bilinear).
    ///
    /// When `self` is [`ExtraTexFilter::Off`], returns `base_code` unchanged.
    #[inline]
    pub const fn resolve_filter_code(self, base_code: u32) -> u32 {
        if self.is_off() { base_code } else { self.filter_code() }
    }

    /// Human-readable label for this mode from [`CHOICES`].
    #[inline]
    pub const fn label(self) -> &'static str {
        CHOICES[self.to_index()]
    }
}

/// Inclusive per-primitive UV clamp bounds inside a 256x256 PS1 texture page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvBounds {
    /// Minimum inclusive U texel coordinate (`0..=255`).
    pub u_min: i32,
    /// Minimum inclusive V texel coordinate (`0..=255`).
    pub v_min: i32,
    /// Maximum inclusive U texel coordinate (`0..=255`).
    pub u_max: i32,
    /// Maximum inclusive V texel coordinate (`0..=255`).
    pub v_max: i32,
}

impl UvBounds {
    /// Construct inclusive UV clamp bounds, normalizing inverted ranges so `min <= max`.
    #[inline]
    pub const fn new(u_min: i32, v_min: i32, u_max: i32, v_max: i32) -> Self {
        let (u0, u1) = if u_min <= u_max { (u_min, u_max) } else { (u_max, u_min) };
        let (v0, v1) = if v_min <= v_max { (v_min, v_max) } else { (v_max, v_min) };
        Self { u_min: u0, v_min: v0, u_max: u1, v_max: v1 }
    }

    /// Full 256x256 PlayStation texture page bounds (`0..=255` on both axes).
    #[inline]
    pub const fn full_page() -> Self {
        Self { u_min: 0, v_min: 0, u_max: 255, v_max: 255 }
    }

    /// Pack `[u_min, v_min, u_max, v_max]` into a single `u32` matching `GpuPrim.aux2`:
    /// `u_min | (v_min << 8) | (u_max << 16) | (v_max << 24)`.
    #[inline]
    pub const fn pack(self) -> u32 {
        let u0 = clamp_u8(self.u_min) as u32;
        let v0 = clamp_u8(self.v_min) as u32;
        let u1 = clamp_u8(self.u_max) as u32;
        let v1 = clamp_u8(self.v_max) as u32;
        u0 | (v0 << 8) | (u1 << 16) | (v1 << 24)
    }

    /// Unpack a `u32` encoded by [`UvBounds::pack`].
    #[inline]
    pub const fn unpack(packed: u32) -> Self {
        Self {
            u_min: (packed & 0xFF) as i32,
            v_min: ((packed >> 8) & 0xFF) as i32,
            u_max: ((packed >> 16) & 0xFF) as i32,
            v_max: ((packed >> 24) & 0xFF) as i32,
        }
    }

    /// Clamp an integer U texel coordinate to `[self.u_min..=self.u_max]`.
    #[inline]
    pub const fn clamp_u(self, u: i32) -> i32 {
        if u < self.u_min {
            self.u_min
        } else if u > self.u_max {
            self.u_max
        } else {
            u
        }
    }

    /// Clamp an integer V texel coordinate to `[self.v_min..=self.v_max]`.
    #[inline]
    pub const fn clamp_v(self, v: i32) -> i32 {
        if v < self.v_min {
            self.v_min
        } else if v > self.v_max {
            self.v_max
        } else {
            v
        }
    }
}

impl Default for UvBounds {
    fn default() -> Self {
        Self::full_page()
    }
}

/// Filtered 15-bit PlayStation texel output (`5`-bit RGB channels plus bit-15 STP flag).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilteredTexel {
    /// Filtered 5-bit color channels `[r5, g5, b5]`, each in `0..=31`.
    pub rgb5: [u8; 3],
    /// PlayStation bit-15 Semi-Transparency Processing (STP) flag from the center texel.
    pub stp: bool,
}

impl FilteredTexel {
    /// Pack this filtered texel back into a 16-bit PlayStation RGB555 halfword.
    #[inline]
    pub const fn to_rgb555(self) -> u16 {
        pack_rgb555(self.rgb5[0], self.rgb5[1], self.rgb5[2], self.stp)
    }
}

/// Pack 5-bit `[r5, g5, b5]` channels and an STP flag into a 16-bit PS1 RGB555 texel.
#[inline]
pub const fn pack_rgb555(r5: u8, g5: u8, b5: u8, stp: bool) -> u16 {
    let r = (r5 & 31) as u16;
    let g = ((g5 & 31) as u16) << 5;
    let b = ((b5 & 31) as u16) << 10;
    let s = if stp { 0x8000 } else { 0 };
    r | g | b | s
}

/// Unpack a 16-bit PS1 RGB555 texel into 5-bit `[r5, g5, b5]` channels (`0..=31`).
#[inline]
pub const fn unpack_rgb555(texel: u16) -> [u8; 3] {
    [(texel & 31) as u8, ((texel >> 5) & 31) as u8, ((texel >> 10) & 31) as u8]
}

#[inline]
const fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

#[inline]
fn unpack_rgb555_f(texel: u16) -> [f32; 3] {
    let c = unpack_rgb555(texel);
    [f32::from(c[0]), f32::from(c[1]), f32::from(c[2])]
}

#[inline]
fn round_rgb5(rgb: [f32; 3]) -> [u8; 3] {
    [
        rgb[0].round().clamp(0.0, 31.0) as u8,
        rgb[1].round().clamp(0.0, 31.0) as u8,
        rgb[2].round().clamp(0.0, 31.0) as u8,
    ]
}

/// Exact nearest-neighbor PS1 texel sample with zero-texel (`0x0000`) transparency cutoff.
pub fn sample_nearest(uf: f32, vf: f32, fetch: impl Fn(i32, i32) -> u16) -> Option<FilteredTexel> {
    let texel = fetch(uf.floor() as i32, vf.floor() as i32);
    if texel == 0 {
        return None;
    }
    Some(FilteredTexel { rgb5: unpack_rgb555(texel), stp: (texel & 0x8000) != 0 })
}

/// Unclamped base bilinear 2x2 PS1 texel sample matching `pc.filter_mode == 1`.
pub fn sample_bilinear(uf: f32, vf: f32, fetch: impl Fn(i32, i32) -> u16) -> Option<FilteredTexel> {
    let center = fetch(uf.floor() as i32, vf.floor() as i32);
    if center == 0 {
        return None;
    }

    let fu = uf - 0.5;
    let fv = vf - 0.5;
    let u0 = fu.floor() as i32;
    let v0 = fv.floor() as i32;
    let wx = fu - (u0 as f32);
    let wy = fv - (v0 as f32);

    let t00 = fetch(u0, v0);
    let t10 = fetch(u0 + 1, v0);
    let t01 = fetch(u0, v0 + 1);
    let t11 = fetch(u0 + 1, v0 + 1);

    let w00 = if t00 != 0 { (1.0 - wx) * (1.0 - wy) } else { 0.0 };
    let w10 = if t10 != 0 { wx * (1.0 - wy) } else { 0.0 };
    let w01 = if t01 != 0 { (1.0 - wx) * wy } else { 0.0 };
    let w11 = if t11 != 0 { wx * wy } else { 0.0 };
    let wsum = w00 + w10 + w01 + w11;

    let rgb = if wsum > 1e-5 {
        let c00 = unpack_rgb555_f(t00);
        let c10 = unpack_rgb555_f(t10);
        let c01 = unpack_rgb555_f(t01);
        let c11 = unpack_rgb555_f(t11);
        [
            (c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11) / wsum,
            (c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11) / wsum,
            (c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11) / wsum,
        ]
    } else {
        unpack_rgb555_f(center)
    };

    Some(FilteredTexel { rgb5: round_rgb5(rgb), stp: (center & 0x8000) != 0 })
}

/// Sprite-safe bilinear 2x2 filter clamped to `bounds` and respecting both transparent
/// (`0x0000`) and STP (`0x8000`) texel boundaries.
///
/// Every fetched coordinate is strictly clamped inside `[bounds.u_min..=bounds.u_max]` and
/// `[bounds.v_min..=bounds.v_max]`, and any neighbor tap that is transparent (`0x0000`) or
/// differs in bit-15 STP from the center texel is excluded from the weighted blend.
pub fn sample_bilinear_clamped(
    uf: f32,
    vf: f32,
    bounds: UvBounds,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    let cu = bounds.clamp_u(uf.floor() as i32);
    let cv = bounds.clamp_v(vf.floor() as i32);
    let center = fetch(cu, cv);
    if center == 0 {
        return None;
    }
    let center_stp = center & 0x8000;

    let fu = (uf - 0.5).clamp(bounds.u_min as f32, bounds.u_max as f32);
    let fv = (vf - 0.5).clamp(bounds.v_min as f32, bounds.v_max as f32);
    let u0 = bounds.clamp_u(fu.floor() as i32);
    let v0 = bounds.clamp_v(fv.floor() as i32);
    let u1 = bounds.clamp_u(u0 + 1);
    let v1 = bounds.clamp_v(v0 + 1);
    let wx = (fu - (u0 as f32)).clamp(0.0, 1.0);
    let wy = (fv - (v0 as f32)).clamp(0.0, 1.0);

    let t00 = fetch(u0, v0);
    let t10 = fetch(u1, v0);
    let t01 = fetch(u0, v1);
    let t11 = fetch(u1, v1);

    let ok00 = t00 != 0 && (t00 & 0x8000) == center_stp;
    let ok10 = t10 != 0 && (t10 & 0x8000) == center_stp;
    let ok01 = t01 != 0 && (t01 & 0x8000) == center_stp;
    let ok11 = t11 != 0 && (t11 & 0x8000) == center_stp;

    let w00 = if ok00 { (1.0 - wx) * (1.0 - wy) } else { 0.0 };
    let w10 = if ok10 { wx * (1.0 - wy) } else { 0.0 };
    let w01 = if ok01 { (1.0 - wx) * wy } else { 0.0 };
    let w11 = if ok11 { wx * wy } else { 0.0 };
    let wsum = w00 + w10 + w01 + w11;

    let rgb = if wsum > 1e-5 {
        let c00 = unpack_rgb555_f(t00);
        let c10 = unpack_rgb555_f(t10);
        let c01 = unpack_rgb555_f(t01);
        let c11 = unpack_rgb555_f(t11);
        [
            (c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11) / wsum,
            (c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11) / wsum,
            (c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11) / wsum,
        ]
    } else {
        unpack_rgb555_f(center)
    };

    Some(FilteredTexel { rgb5: round_rgb5(rgb), stp: center_stp != 0 })
}

/// 3D-only bilinear filter: applies bilinear interpolation to triangles (`is_rect == false`)
/// while keeping 2D rectangles/sprites (`is_rect == true`) strictly nearest-neighbor.
pub fn sample_bilinear_3d_only(
    uf: f32,
    vf: f32,
    is_rect: bool,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    if is_rect { sample_nearest(uf, vf, fetch) } else { sample_bilinear(uf, vf, fetch) }
}

/// N64-style 3-point barycentric texel interpolation clamped to `bounds`, excluding
/// transparent (`0x0000`) taps from the weighted sum.
pub fn sample_three_point(
    uf: f32,
    vf: f32,
    bounds: UvBounds,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    let cu = bounds.clamp_u(uf.floor() as i32);
    let cv = bounds.clamp_v(vf.floor() as i32);
    let center = fetch(cu, cv);
    if center == 0 {
        return None;
    }

    let fu = (uf - 0.5).clamp(bounds.u_min as f32, bounds.u_max as f32);
    let fv = (vf - 0.5).clamp(bounds.v_min as f32, bounds.v_max as f32);
    let u0 = bounds.clamp_u(fu.floor() as i32);
    let v0 = bounds.clamp_v(fv.floor() as i32);
    let u1 = bounds.clamp_u(u0 + 1);
    let v1 = bounds.clamp_v(v0 + 1);
    let wx = (fu - (u0 as f32)).clamp(0.0, 1.0);
    let wy = (fv - (v0 as f32)).clamp(0.0, 1.0);

    let (t0, t1, t2, b0, b1, b2) = if wx + wy <= 1.0 {
        (fetch(u0, v0), fetch(u1, v0), fetch(u0, v1), 1.0 - wx - wy, wx, wy)
    } else {
        (fetch(u1, v1), fetch(u0, v1), fetch(u1, v0), wx + wy - 1.0, 1.0 - wx, 1.0 - wy)
    };

    let w0 = if t0 != 0 { b0 } else { 0.0 };
    let w1 = if t1 != 0 { b1 } else { 0.0 };
    let w2 = if t2 != 0 { b2 } else { 0.0 };
    let wsum = w0 + w1 + w2;

    let rgb = if wsum > 1e-5 {
        let c0 = unpack_rgb555_f(t0);
        let c1 = unpack_rgb555_f(t1);
        let c2 = unpack_rgb555_f(t2);
        [
            (c0[0] * w0 + c1[0] * w1 + c2[0] * w2) / wsum,
            (c0[1] * w0 + c1[1] * w1 + c2[1] * w2) / wsum,
            (c0[2] * w0 + c1[2] * w1 + c2[2] * w2) / wsum,
        ]
    } else {
        unpack_rgb555_f(center)
    };

    Some(FilteredTexel { rgb5: round_rgb5(rgb), stp: (center & 0x8000) != 0 })
}

/// Weighted perceptual YUV distance used by xBR edge detection.
///
/// Transparent (`0x0000`) texels are treated as maximally distinct from opaque texels
/// so silhouette edges are detected cleanly without mistaking transparency for black.
#[inline]
fn xbr_yuv_dist(c1: u16, c2: u16) -> f32 {
    if c1 == c2 {
        return 0.0;
    }
    if c1 == 0 || c2 == 0 {
        return 4096.0;
    }
    let a = unpack_rgb555_f(c1);
    let b = unpack_rgb555_f(c2);
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    let y = (0.299 * dr + 0.587 * dg + 0.114 * db).abs();
    let u = (-0.168_736 * dr - 0.331_264 * dg + 0.5 * db).abs();
    let v = (0.5 * dr - 0.418_688 * dg - 0.081_312 * db).abs();
    48.0 * y + 7.0 * u + 6.0 * v
}

/// Edge-directed 2x/4x xBR pixel-art texture upscaler clamped inside `bounds`.
///
/// Evaluates the single active corner quadrant for `(uf, vf)` using a reflected 12-tap
/// neighborhood, detecting 45-degree, 2:1 shallow, and 1:2 steep pixel-art diagonals.
/// Pass `scale = 2` or `4` for top-left-origin subpixel coordinates (matching `raster_hi.comp`),
/// or `scale = 1` when `(uf, vf)` already carry centered subpixel fractions.
pub fn sample_xbr(
    uf: f32,
    vf: f32,
    scale: u32,
    bounds: UvBounds,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    let uf_c = uf.clamp(bounds.u_min as f32, (bounds.u_max + 1) as f32 - 1e-4);
    let vf_c = vf.clamp(bounds.v_min as f32, (bounds.v_max + 1) as f32 - 1e-4);
    let cu = bounds.clamp_u(uf_c.floor() as i32);
    let cv = bounds.clamp_v(vf_c.floor() as i32);

    let sample = |du: i32, dv: i32| fetch(bounds.clamp_u(cu + du), bounds.clamp_v(cv + dv));
    let e = sample(0, 0);
    if e == 0 {
        return None;
    }

    let half_step = if scale >= 2 { 0.5 / (scale as f32) } else { 0.0 };
    let fx = (uf_c - (cu as f32) + half_step).clamp(0.0, 0.9999);
    let fy = (vf_c - (cv as f32) + half_step).clamp(0.0, 0.9999);

    let (sx, lx) = if fx >= 0.5 { (1, fx - 0.5) } else { (-1, 0.5 - fx) };
    let (sy, ly) = if fy >= 0.5 { (1, fy - 0.5) } else { (-1, 0.5 - fy) };

    let f = sample(sx, 0);
    let h = sample(0, sy);
    let i = sample(sx, sy);
    let b = sample(0, -sy);
    let d = sample(-sx, 0);
    let c = sample(sx, -sy);
    let g = sample(-sx, sy);
    let f4 = sample(2 * sx, 0);
    let i4 = sample(2 * sx, sy);
    let h5 = sample(0, 2 * sy);
    let i5 = sample(sx, 2 * sy);

    let e_weight = xbr_yuv_dist(e, c)
        + xbr_yuv_dist(e, g)
        + xbr_yuv_dist(i, h5)
        + xbr_yuv_dist(i, f4)
        + 4.0 * xbr_yuv_dist(h, f);
    let i_weight = xbr_yuv_dist(h, d)
        + xbr_yuv_dist(h, i5)
        + xbr_yuv_dist(f, i4)
        + xbr_yuv_dist(f, b)
        + 4.0 * xbr_yuv_dist(e, i);

    let e_rgb = unpack_rgb555_f(e);
    let mut out_rgb = e_rgb;

    if e_weight < i_weight && e != h && e != f {
        // Choose the closer opaque neighbor between F and H; never blend transparent 0x0000.
        let blend_px = if f != 0 && h != 0 {
            if xbr_yuv_dist(e, f) <= xbr_yuv_dist(e, h) { f } else { h }
        } else if f != 0 {
            f
        } else {
            h
        };

        if blend_px != 0 {
            let edri_left = xbr_yuv_dist(f, g);
            let edri_up = xbr_yuv_dist(h, c);
            let shallow = 2.0 * edri_left <= edri_up && e != g && d != g;
            let steep = 2.0 * edri_up <= edri_left && e != c && b != c;

            let alpha = if shallow {
                ((lx + 2.0 * ly - 0.5) * 2.0).clamp(0.0, 1.0)
            } else if steep {
                ((2.0 * lx + ly - 0.5) * 2.0).clamp(0.0, 1.0)
            } else {
                ((lx + ly - 0.375) * 4.0).clamp(0.0, 1.0)
            };

            if alpha > 0.0 {
                let n_rgb = unpack_rgb555_f(blend_px);
                let inv = 1.0 - alpha;
                out_rgb = [
                    e_rgb[0] * inv + n_rgb[0] * alpha,
                    e_rgb[1] * inv + n_rgb[1] * alpha,
                    e_rgb[2] * inv + n_rgb[2] * alpha,
                ];
            }
        }
    }

    Some(FilteredTexel { rgb5: round_rgb5(out_rgb), stp: (e & 0x8000) != 0 })
}

/// Normalized Bessel J1 function `2 * J1(z) / z` evaluated via a 12-term Horner polynomial.
///
/// Accurate to `< 2e-6` in 32-bit floating point across `z in [0, 7.02]`.
#[inline]
fn jinc_norm(z: f32) -> f32 {
    let t = -0.25 * z * z;
    // Coefficients c_k = 1 / (k! * (k + 1)!) for k = 12 down to 0.
    let mut s = 3.350_029_3e-19_f32;
    s = s * t + 5.226_046e-17_f32;
    s = s * t + 6.898_38e-15_f32;
    s = s * t + 7.588_218e-13_f32;
    s = s * t + 6.829_396e-11_f32;
    s = s * t + 4.917_165e-9_f32;
    s = s * t + 2.753_612_5e-7_f32;
    s = s * t + 1.156_517_2e-5_f32;
    s = s * t + 3.469_551_7e-4_f32;
    s = s * t + 6.939_103_4e-3_f32;
    s = s * t + 8.333_333_6e-2_f32;
    s = s * t + 0.5_f32;
    s * t + 1.0_f32
}

/// Windowed EWA Lanczos-2 (JINC2) radial kernel weight for radius `r` (`support = 2.0`).
#[inline]
fn jinc2_weight(r: f32) -> f32 {
    if r >= 2.0 {
        return 0.0;
    }
    if r < 1e-5 {
        return 1.0;
    }
    let x = (BESSEL_J1_ZERO2 * 0.5) * r;
    let w = (BESSEL_J1_ZERO1 * 0.5) * r;
    jinc_norm(x) * jinc_norm(w)
}

/// Sharp 4x4 windowed JINC2 (Bessel `J1`) resampling filter clamped to `bounds`, with
/// PS1 zero-texel (`0x0000`) exclusion and inner-2x2 anti-ringing clamping.
pub fn sample_jinc2(
    uf: f32,
    vf: f32,
    bounds: UvBounds,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    let cu = bounds.clamp_u(uf.floor() as i32);
    let cv = bounds.clamp_v(vf.floor() as i32);
    let center = fetch(cu, cv);
    if center == 0 {
        return None;
    }

    let fu = (uf - 0.5).clamp(bounds.u_min as f32, bounds.u_max as f32);
    let fv = (vf - 0.5).clamp(bounds.v_min as f32, bounds.v_max as f32);
    let u0 = bounds.clamp_u(fu.floor() as i32);
    let v0 = bounds.clamp_v(fv.floor() as i32);
    let wx = (fu - (u0 as f32)).clamp(0.0, 1.0);
    let wy = (fv - (v0 as f32)).clamp(0.0, 1.0);

    let mut acc = [0.0_f32; 3];
    let mut wsum = 0.0_f32;
    let mut min_rgb = [31.0_f32; 3];
    let mut max_rgb = [0.0_f32; 3];
    let mut has_inner = false;

    for dy in -1..=2 {
        let tv = bounds.clamp_v(v0 + dy);
        let dv = (dy as f32) - wy;
        for dx in -1..=2 {
            let tu = bounds.clamp_u(u0 + dx);
            let texel = fetch(tu, tv);
            if texel == 0 {
                continue;
            }
            let c = unpack_rgb555_f(texel);
            if (0..=1).contains(&dx) && (0..=1).contains(&dy) {
                for ch in 0..3 {
                    min_rgb[ch] = min_rgb[ch].min(c[ch]);
                    max_rgb[ch] = max_rgb[ch].max(c[ch]);
                }
                has_inner = true;
            }
            let du = (dx as f32) - wx;
            let r = (du * du + dv * dv).sqrt();
            let w = jinc2_weight(r);
            acc[0] += c[0] * w;
            acc[1] += c[1] * w;
            acc[2] += c[2] * w;
            wsum += w;
        }
    }

    let rgb = if wsum > 1e-4 {
        let mut res = [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum];
        if has_inner {
            for ch in 0..3 {
                let clamped = res[ch].clamp(min_rgb[ch], max_rgb[ch]);
                res[ch] = res[ch] * (1.0 - JINC2_AR_STRENGTH) + clamped * JINC2_AR_STRENGTH;
            }
        }
        res
    } else {
        unpack_rgb555_f(center)
    };

    Some(FilteredTexel { rgb5: round_rgb5(rgb), stp: (center & 0x8000) != 0 })
}

/// Dispatch reference filtering according to `mode`, falling back to base Nearest or
/// Bilinear when `mode` is [`ExtraTexFilter::Off`].
#[allow(clippy::too_many_arguments)]
pub fn sample_with_mode(
    mode: ExtraTexFilter,
    base_bilinear: bool,
    is_rect: bool,
    scale: u32,
    uf: f32,
    vf: f32,
    bounds: UvBounds,
    fetch: impl Fn(i32, i32) -> u16,
) -> Option<FilteredTexel> {
    match mode {
        ExtraTexFilter::Off => {
            if base_bilinear {
                sample_bilinear(uf, vf, fetch)
            } else {
                sample_nearest(uf, vf, fetch)
            }
        }
        ExtraTexFilter::BilinearNoEdgeBleed => sample_bilinear_clamped(uf, vf, bounds, fetch),
        ExtraTexFilter::Bilinear3dOnly => sample_bilinear_3d_only(uf, vf, is_rect, fetch),
        ExtraTexFilter::ThreePoint => sample_three_point(uf, vf, bounds, fetch),
        ExtraTexFilter::Xbr => sample_xbr(uf, vf, scale, bounds, fetch),
        ExtraTexFilter::Jinc2 => sample_jinc2(uf, vf, bounds, fetch),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// 8x8 synthetic PS1 texture atlas helper.
    struct Atlas8x8([u16; 64]);

    impl Atlas8x8 {
        fn filled(color: u16) -> Self {
            Self([color; 64])
        }

        fn set(&mut self, u: usize, v: usize, color: u16) {
            self.0[v * 8 + u] = color;
        }

        fn get(&self, u: i32, v: i32) -> u16 {
            let ux = u.rem_euclid(8) as usize;
            let vy = v.rem_euclid(8) as usize;
            self.0[vy * 8 + ux]
        }
    }

    #[test]
    fn off_mode_is_default_and_maps_identically_to_base_nearest_and_bilinear() {
        assert_eq!(ExtraTexFilter::default(), ExtraTexFilter::Off);
        assert!(ExtraTexFilter::Off.is_off());
        assert_eq!(ExtraTexFilter::Off.to_index(), 0);
        assert_eq!(ExtraTexFilter::Off.filter_code(), CODE_NEAREST);
        assert_eq!(ExtraTexFilter::Off.resolve_filter_code(CODE_NEAREST), CODE_NEAREST);
        assert_eq!(ExtraTexFilter::Off.resolve_filter_code(CODE_BILINEAR), CODE_BILINEAR);

        for (idx, &label) in CHOICES.iter().enumerate() {
            let mode = ExtraTexFilter::from_index(idx);
            assert_eq!(mode.to_index(), idx);
            assert_eq!(mode.label(), label);
            if idx == 0 {
                assert!(mode.is_off());
            } else {
                assert!(!mode.is_off());
                assert_eq!(mode.filter_code(), (idx + 1) as u32);
                assert_eq!(mode.resolve_filter_code(CODE_NEAREST), (idx + 1) as u32);
                assert_eq!(mode.resolve_filter_code(CODE_BILINEAR), (idx + 1) as u32);
            }
        }
        assert_eq!(ExtraTexFilter::from_index(99), ExtraTexFilter::Off);

        // Verify Off mode reference output matches base nearest and base bilinear bit-for-bit.
        let mut atlas = Atlas8x8::filled(pack_rgb555(10, 20, 30, false));
        atlas.set(2, 2, pack_rgb555(31, 0, 0, false));
        atlas.set(3, 2, pack_rgb555(0, 31, 0, true));
        let bounds = UvBounds::new(1, 1, 6, 6);
        for &uv in &[(2.0, 2.0), (2.25, 2.25), (2.75, 2.5), (3.1, 2.9)] {
            assert_eq!(
                sample_with_mode(
                    ExtraTexFilter::Off,
                    false,
                    false,
                    4,
                    uv.0,
                    uv.1,
                    bounds,
                    |u, v| atlas.get(u, v),
                ),
                sample_nearest(uv.0, uv.1, |u, v| atlas.get(u, v))
            );
            assert_eq!(
                sample_with_mode(
                    ExtraTexFilter::Off,
                    true,
                    false,
                    4,
                    uv.0,
                    uv.1,
                    bounds,
                    |u, v| atlas.get(u, v),
                ),
                sample_bilinear(uv.0, uv.1, |u, v| atlas.get(u, v))
            );
        }
    }

    #[test]
    fn uv_bounds_pack_and_unpack_roundtrip() {
        let b = UvBounds::new(16, 32, 47, 63);
        let packed = b.pack();
        assert_eq!(packed, 16 | (32 << 8) | (47 << 16) | (63 << 24));
        assert_eq!(UvBounds::unpack(packed), b);
    }

    #[test]
    fn bilinear_no_edge_bleed_never_reads_outside_bounds_or_bleeds_transparency_and_stp() {
        // Build an 8x8 atlas with a bright magenta border around a 4x4 green sprite in [2..=5, 2..=5].
        let magenta = pack_rgb555(31, 0, 31, false);
        let green = pack_rgb555(0, 31, 0, false);
        let stp_black = pack_rgb555(0, 0, 0, true); // 0x8000: visible black with STP=1
        let mut atlas = Atlas8x8::filled(magenta);
        for v in 2..=5 {
            for u in 2..=5 {
                atlas.set(u, v, green);
            }
        }
        // Put transparent 0x0000 at (5, 2) and STP-black 0x8000 at (2, 5) inside the sprite.
        atlas.set(5, 2, 0x0000);
        atlas.set(2, 5, stp_black);

        let bounds = UvBounds::new(2, 2, 5, 5);
        let out_of_bounds_reads = Cell::new(0u32);
        let fetch = |u: i32, v: i32| {
            if u < bounds.u_min || u > bounds.u_max || v < bounds.v_min || v > bounds.v_max {
                out_of_bounds_reads.set(out_of_bounds_reads.get() + 1);
            }
            atlas.get(u, v)
        };

        // 1. Sample along the left edge (u = 2.0) and top edge (v = 2.0): unclamped bilinear
        //    would pull magenta from u=1/v=1, whereas clamped bilinear stays pure green.
        let unclamped = sample_bilinear(2.0, 2.0, |u, v| atlas.get(u, v)).unwrap();
        assert!(unclamped.rgb5[0] > 0, "unclamped bilinear bleeds magenta at atlas edge");

        let clamped = sample_bilinear_clamped(2.0, 2.0, bounds, fetch).unwrap();
        assert_eq!(clamped.rgb5, [0, 31, 0], "clamped bilinear must never bleed adjacent magenta");
        assert!(!clamped.stp);

        // 2. Sample opaque texel (4, 2) right next to transparent (5, 2) at u = 4.95:
        //    must stay pure green with zero black transparency bleed.
        let near_trans = sample_bilinear_clamped(4.95, 2.5, bounds, fetch).unwrap();
        assert_eq!(near_trans.rgb5, [0, 31, 0], "transparent 0x0000 must not darken opaque edge");

        // 3. Sample transparent texel (5, 2) itself: must return None (discarded).
        assert!(sample_bilinear_clamped(5.25, 2.25, bounds, fetch).is_none());

        // 4. Sample opaque texel (3, 5) next to STP-black (2, 5) at u = 3.05:
        //    must respect STP boundary and stay pure green instead of bleeding STP black.
        let near_stp = sample_bilinear_clamped(3.05, 5.5, bounds, fetch).unwrap();
        assert_eq!(near_stp.rgb5, [0, 31, 0], "STP neighbor must not darken opaque edge");
        assert!(!near_stp.stp);

        // 5. Sample the STP-black texel (2, 5) itself: visible black with stp == true.
        let on_stp = sample_bilinear_clamped(2.25, 5.25, bounds, fetch).unwrap();
        assert_eq!(on_stp.rgb5, [0, 0, 0]);
        assert!(on_stp.stp);

        assert_eq!(out_of_bounds_reads.get(), 0, "must never read outside [u_min..=u_max]");
    }

    #[test]
    fn bilinear_3d_only_keeps_rects_crisp_nearest_and_filters_triangles() {
        let mut atlas = Atlas8x8::filled(pack_rgb555(0, 0, 0, true));
        atlas.set(2, 2, pack_rgb555(31, 0, 0, false));
        atlas.set(3, 2, pack_rgb555(0, 0, 31, false));
        atlas.set(2, 3, pack_rgb555(31, 0, 0, false));
        atlas.set(3, 3, pack_rgb555(0, 0, 31, false));

        // Sample right between red (2,2) and blue (3,2) at uf = 2.9, vf = 2.5.
        let rect_px = sample_bilinear_3d_only(2.9, 2.5, true, |u, v| atlas.get(u, v)).unwrap();
        assert_eq!(rect_px.rgb5, [31, 0, 0], "PRIM_RECT must remain crisp nearest-neighbor");

        let tri_px = sample_bilinear_3d_only(2.9, 2.5, false, |u, v| atlas.get(u, v)).unwrap();
        assert!(
            tri_px.rgb5[0] > 0 && tri_px.rgb5[2] > 0,
            "PRIM_TRIANGLE must be bilinearly filtered, got {:?}",
            tri_px.rgb5
        );
    }

    #[test]
    fn three_point_xbr_and_jinc2_preserve_solid_regions_and_reconstruct_diagonal_edges() {
        // 1. Flat solid color invariance across all subpixel positions.
        let solid = pack_rgb555(19, 11, 27, true);
        let solid_atlas = Atlas8x8::filled(solid);
        let bounds = UvBounds::new(0, 0, 7, 7);
        for step_y in 0..4 {
            for step_x in 0..4 {
                let uf = 3.0 + (step_x as f32) * 0.25;
                let vf = 3.0 + (step_y as f32) * 0.25;
                let p3 = sample_three_point(uf, vf, bounds, |u, v| solid_atlas.get(u, v)).unwrap();
                let xbr = sample_xbr(uf, vf, 4, bounds, |u, v| solid_atlas.get(u, v)).unwrap();
                let j2 = sample_jinc2(uf, vf, bounds, |u, v| solid_atlas.get(u, v)).unwrap();
                assert_eq!(p3.rgb5, [19, 11, 27]);
                assert!(p3.stp);
                assert_eq!(xbr.rgb5, [19, 11, 27]);
                assert!(xbr.stp);
                assert_eq!(j2.rgb5, [19, 11, 27]);
                assert!(j2.stp);
            }
        }

        // 2. 45-degree diagonal step edge: dark blue (u + v < 6) vs bright white (u + v >= 6).
        let dark = pack_rgb555(2, 2, 6, false);
        let bright = pack_rgb555(30, 30, 30, false);
        let mut diag = Atlas8x8::filled(dark);
        for v in 0..8 {
            for u in 0..8 {
                if u + v >= 6 {
                    diag.set(u, v, bright);
                }
            }
        }

        // Texel E = (2, 3) is dark (2+3=5), with bright neighbors F=(3,3) and H=(2,4).
        // In 4x xBR, bottom-right subpixel (uf=2.75, vf=3.75) reconstructs the diagonal
        // as bright, while top-left subpixel (uf=2.0, vf=3.0) stays dark.
        let xbr_tl = sample_xbr(2.0, 3.0, 4, bounds, |u, v| diag.get(u, v)).unwrap();
        let xbr_br = sample_xbr(2.75, 3.75, 4, bounds, |u, v| diag.get(u, v)).unwrap();
        assert_eq!(xbr_tl.rgb5, [2, 2, 6], "xBR top-left of diagonal texel stays dark");
        assert_eq!(xbr_br.rgb5, [30, 30, 30], "xBR bottom-right corner follows 45-degree edge");

        // 3-point at the midpoint along the diagonal (uf=2.9, vf=3.9 -> fu=2.4, fv=3.4 -> wx+wy < 1)
        // blends smoothly between dark and bright without exceeding the color range.
        let tp_mid = sample_three_point(2.9, 3.9, bounds, |u, v| diag.get(u, v)).unwrap();
        assert!(tp_mid.rgb5[0] > 2 && tp_mid.rgb5[0] < 30, "3-point interpolates edge smoothly");

        // JINC2 interpolates smoothly across the diagonal while anti-ringing keeps it well-bounded.
        let j2_tl = sample_jinc2(2.25, 3.25, bounds, |u, v| diag.get(u, v)).unwrap();
        let j2_br = sample_jinc2(2.95, 3.95, bounds, |u, v| diag.get(u, v)).unwrap();
        assert!(
            j2_br.rgb5[0] > j2_tl.rgb5[0],
            "JINC2 transitions monotonically across diagonal: tl={:?} br={:?}",
            j2_tl.rgb5,
            j2_br.rgb5
        );

        // 3. Transparency exclusion: opaque sprite next to 0x0000 never darkens in any filter.
        let red = pack_rgb555(31, 0, 0, false);
        let mut trans_atlas = Atlas8x8::filled(0x0000);
        for v in 2..=5 {
            for u in 2..=5 {
                trans_atlas.set(u, v, red);
            }
        }
        let sub_bounds = UvBounds::new(1, 1, 6, 6);
        let p3_edge =
            sample_three_point(2.0, 2.0, sub_bounds, |u, v| trans_atlas.get(u, v)).unwrap();
        let xbr_edge = sample_xbr(2.0, 2.0, 4, sub_bounds, |u, v| trans_atlas.get(u, v)).unwrap();
        let j2_edge = sample_jinc2(2.0, 2.0, sub_bounds, |u, v| trans_atlas.get(u, v)).unwrap();
        assert_eq!(p3_edge.rgb5, [31, 0, 0]);
        assert_eq!(xbr_edge.rgb5, [31, 0, 0]);
        assert_eq!(j2_edge.rgb5, [31, 0, 0]);
    }
}
