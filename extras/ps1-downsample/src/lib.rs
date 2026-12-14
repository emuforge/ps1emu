//! Supersampling / downsampling (SSAA) extra for `ps1emu`.
//!
//! When an attached hardware GPU backend renders internally at 2x or 4x scale,
//! downsampling averages each `scale x scale` block of sub-pixels back down to
//! 1x native PlayStation display resolution. This yields clean supersampled
//! anti-aliasing for 240p/480i output and pairs naturally with CRT or NTSC
//! composite shaders.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero external dependencies, and
//! fully compatible with `wasm32-unknown-unknown`. Disabled (`Off`) by default
//! with zero overhead when off.
#![forbid(unsafe_code)]

/// Stable setting identifier used by front ends and saved preferences.
pub const SETTING_NAME: &str = "downsample";

/// Human-readable setting label displayed in menus.
pub const SETTING_LABEL: &str = "Downsampling (SSAA)";

/// Ordered choice labels matching [`DownsampleMode::from_index`] / [`DownsampleMode::to_index`].
pub const CHOICES: &[&str] = &["Off", "Box (1x SSAA)", "Adaptive"];

/// Maximum 1x width treated as low-res by [`DownsampleMode::Adaptive`].
pub const ADAPTIVE_MAX_LOWRES_WIDTH: usize = 320;

/// Maximum 1x height treated as low-res by [`DownsampleMode::Adaptive`].
pub const ADAPTIVE_MAX_LOWRES_HEIGHT: usize = 288;

/// Presentation downsampling (SSAA) mode for upscaled hardware rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DownsampleMode {
    /// Present at the full internal render scale with zero overhead.
    #[default]
    Off = 0,
    /// Always box-average `scale x scale` sub-pixels down to 1x native display resolution.
    Box = 1,
    /// Downsample progressive low-res (`<= 320x288`) frames to 1x SSAA while preserving full
    /// internal scale for interlaced 480i or high-res (`> 320` wide or `> 288` tall) modes.
    Adaptive = 2,
}

impl DownsampleMode {
    /// Ordered menu choice labels matching [`Self::from_index`] and [`Self::to_index`].
    pub const CHOICES: &'static [&'static str] = CHOICES;

    /// Convert a menu choice index into a [`DownsampleMode`], defaulting out-of-range
    /// values to [`DownsampleMode::Off`].
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::Box,
            2 => Self::Adaptive,
            _ => Self::Off,
        }
    }

    /// Convert this mode into its menu choice index (`0`, `1`, or `2`).
    #[inline]
    pub const fn to_index(self) -> usize {
        self as usize
    }

    /// Returns `true` when downsampling is disabled (`Off`).
    #[inline]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns `true` when this mode downsamples a display of `(width_1x, height_1x)`
    /// rendered at `scale` down to 1x native resolution.
    #[inline]
    pub const fn should_downsample(
        self,
        width_1x: usize,
        height_1x: usize,
        scale: u32,
        interlace_480i: bool,
    ) -> bool {
        if scale <= 1 {
            return false;
        }
        match self {
            Self::Off => false,
            Self::Box => true,
            Self::Adaptive => {
                !interlace_480i
                    && width_1x <= ADAPTIVE_MAX_LOWRES_WIDTH
                    && height_1x <= ADAPTIVE_MAX_LOWRES_HEIGHT
            }
        }
    }

    /// Output display dimensions `(out_w, out_h)` in pixels after applying this mode.
    #[inline]
    pub const fn output_dimensions(
        self,
        width_1x: usize,
        height_1x: usize,
        scale: u32,
        interlace_480i: bool,
    ) -> (usize, usize) {
        let s = if scale == 0 { 1 } else { scale as usize };
        if self.should_downsample(width_1x, height_1x, scale, interlace_480i) {
            (width_1x, height_1x)
        } else {
            (width_1x * s, height_1x * s)
        }
    }
}

/// CPU reference `RGBA8888` box downsampler with reusable output buffer (zero allocation
/// per frame once `dst` has sufficient capacity).
///
/// Averages each `scale x scale` block of `src` (dimensions `width_1x * scale` by
/// `height_1x * scale`) into one `RGBA8888` output pixel in `dst` using round-to-nearest
/// `(sum + area / 2) / area`, matching the Vulkan `display.comp` SSAA pass.
///
/// When `scale <= 1`, copies the `width_1x * height_1x` input image directly into `dst`.
///
/// # Panics
/// Panics if `src.len() < width_1x * scale.max(1) * height_1x * scale.max(1) * 4`.
pub fn downsample_rgba8_box(
    src: &[u8],
    width_1x: usize,
    height_1x: usize,
    scale: u32,
    dst: &mut Vec<u8>,
) -> (usize, usize) {
    let out_len = width_1x * height_1x * 4;
    if scale <= 1 {
        assert!(
            src.len() >= out_len,
            "source RGBA8 buffer too small: expected at least {out_len} bytes, got {}",
            src.len()
        );
        dst.resize(out_len, 0);
        dst.copy_from_slice(&src[..out_len]);
        return (width_1x, height_1x);
    }

    let s = scale as usize;
    let src_w = width_1x * s;
    let src_h = height_1x * s;
    let needed_src = src_w * src_h * 4;
    assert!(
        src.len() >= needed_src,
        "source RGBA8 buffer too small for {src_w}x{src_h}: expected at least {needed_src} bytes, got {}",
        src.len()
    );

    dst.resize(out_len, 0);
    if width_1x == 0 || height_1x == 0 {
        return (width_1x, height_1x);
    }

    let area = (s * s) as u32;
    let half_area = area >> 1;
    let src_stride = src_w * 4;
    let dst_stride = width_1x * 4;

    for y in 0..height_1x {
        let sy_base = y * s;
        let dst_row = &mut dst[y * dst_stride..(y + 1) * dst_stride];
        for x in 0..width_1x {
            let sx_base = x * s * 4;
            let mut sum_r = 0u32;
            let mut sum_g = 0u32;
            let mut sum_b = 0u32;
            let mut sum_a = 0u32;
            for dy in 0..s {
                let row_off = (sy_base + dy) * src_stride + sx_base;
                for dx in 0..s {
                    let p = row_off + dx * 4;
                    sum_r += u32::from(src[p]);
                    sum_g += u32::from(src[p + 1]);
                    sum_b += u32::from(src[p + 2]);
                    sum_a += u32::from(src[p + 3]);
                }
            }
            let d = x * 4;
            dst_row[d] = ((sum_r + half_area) / area) as u8;
            dst_row[d + 1] = ((sum_g + half_area) / area) as u8;
            dst_row[d + 2] = ((sum_b + half_area) / area) as u8;
            dst_row[d + 3] = ((sum_a + half_area) / area) as u8;
        }
    }

    (width_1x, height_1x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_off_and_choice_roundtrip_is_exact() {
        assert_eq!(DownsampleMode::default(), DownsampleMode::Off);
        assert!(DownsampleMode::Off.is_off());
        assert!(!DownsampleMode::Box.is_off());
        assert!(!DownsampleMode::Adaptive.is_off());
        assert_eq!(CHOICES.len(), 3);
        assert_eq!(SETTING_NAME, "downsample");
        assert_eq!(SETTING_LABEL, "Downsampling (SSAA)");

        for (i, expected) in
            [DownsampleMode::Off, DownsampleMode::Box, DownsampleMode::Adaptive].iter().enumerate()
        {
            assert_eq!(DownsampleMode::from_index(i), *expected);
            assert_eq!(expected.to_index(), i);
        }
        assert_eq!(DownsampleMode::from_index(99), DownsampleMode::Off);
    }

    #[test]
    fn off_mode_returns_full_scaled_dimensions_and_never_downsamples() {
        for &(w, h, scale, interlace) in &[
            (320, 240, 1, false),
            (320, 240, 2, false),
            (320, 240, 4, false),
            (640, 480, 2, true),
            (512, 240, 4, false),
        ] {
            assert!(!DownsampleMode::Off.should_downsample(w, h, scale, interlace));
            assert_eq!(
                DownsampleMode::Off.output_dimensions(w, h, scale, interlace),
                (w * scale as usize, h * scale as usize)
            );
        }
    }

    #[test]
    fn box_mode_always_downsamples_when_scale_exceeds_1x() {
        assert!(!DownsampleMode::Box.should_downsample(320, 240, 1, false));
        assert_eq!(DownsampleMode::Box.output_dimensions(320, 240, 1, false), (320, 240));

        for &(w, h, scale, interlace) in &[
            (256, 240, 2, false),
            (320, 240, 4, false),
            (640, 480, 2, true),
            (640, 480, 4, true),
            (512, 256, 2, false),
        ] {
            assert!(DownsampleMode::Box.should_downsample(w, h, scale, interlace));
            assert_eq!(DownsampleMode::Box.output_dimensions(w, h, scale, interlace), (w, h));
        }
    }

    #[test]
    fn adaptive_downsamples_240p_and_preserves_480i_and_high_res_modes() {
        // Low-res progressive 240p / PAL 256p / 288p -> 1x SSAA.
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 240, 2, false), (320, 240));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 240, 4, false), (320, 240));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(256, 256, 2, false), (256, 256));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 288, 4, false), (320, 288));

        // Interlaced 480i -> keep full internal scale for sharp menus/HUDs.
        assert!(!DownsampleMode::Adaptive.should_downsample(640, 480, 2, true));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(640, 480, 2, true), (1280, 960));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 480, 2, true), (640, 960));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 240, 2, true), (640, 480));

        // High-res progressive modes (>320 wide or >288 tall) -> preserve full internal scale.
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(368, 240, 2, false), (736, 480));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(512, 240, 2, false), (1024, 480));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(640, 240, 4, false), (2560, 960));
        assert_eq!(DownsampleMode::Adaptive.output_dimensions(320, 480, 2, false), (640, 960));
    }

    #[test]
    fn box_downsampler_averages_2x2_checkerboard_and_edge_patterns_exactly() {
        // 2x1 output (4x2 input at 2x scale):
        // Left 2x2 block: black/white checkerboard -> exact 128 gray (510 + 2) / 4 = 128.
        // Right 2x2 block: 1 red (255,0,0) + 3 blue (0,0,255) -> (64, 0, 191, 255).
        #[rustfmt::skip]
        let src: Vec<u8> = vec![
            // Row 0 (4 pixels)
            0, 0, 0, 255,       255, 255, 255, 255,   255, 0, 0, 255,     0, 0, 255, 255,
            // Row 1 (4 pixels)
            255, 255, 255, 255, 0, 0, 0, 255,         0, 0, 255, 255,     0, 0, 255, 255,
        ];

        let mut dst = Vec::with_capacity(2 * 4);
        let cap_before = dst.capacity();
        let (w, h) = downsample_rgba8_box(&src, 2, 1, 2, &mut dst);
        assert_eq!((w, h), (2, 1));
        assert_eq!(dst.capacity(), cap_before, "reusable scratch buffer must not reallocate");
        assert_eq!(&dst[0..4], &[128, 128, 128, 255]);
        assert_eq!(&dst[4..8], &[64, 0, 191, 255]);
    }

    #[test]
    fn box_downsampler_averages_4x4_edge_gradient_exactly() {
        // 1x1 output from 4x4 input: 6 white pixels (255) and 10 black pixels (0).
        // (6 * 255 + 8) / 16 = 1538 / 16 = 96.
        let mut src = vec![0u8; 4 * 4 * 4];
        for i in 0..16 {
            let p = i * 4;
            if i < 6 {
                src[p] = 255;
                src[p + 1] = 128;
                src[p + 2] = 64;
            }
            src[p + 3] = 255;
        }
        let mut dst = Vec::new();
        let (w, h) = downsample_rgba8_box(&src, 1, 1, 4, &mut dst);
        assert_eq!((w, h), (1, 1));
        // r: (6*255 + 8)/16 = 96
        // g: (6*128 + 8)/16 = 776/16 = 48
        // b: (6*64 + 8)/16 = 392/16 = 24
        assert_eq!(&dst[..], &[96, 48, 24, 255]);

        // Second call reuses existing allocation with zero new capacity growth.
        let ptr_before = dst.as_ptr();
        let _ = downsample_rgba8_box(&src, 1, 1, 4, &mut dst);
        assert_eq!(dst.as_ptr(), ptr_before);
    }

    #[test]
    fn box_downsampler_scale_1_copies_unchanged() {
        let src = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let mut dst = Vec::new();
        assert_eq!(downsample_rgba8_box(&src, 2, 1, 1, &mut dst), (2, 1));
        assert_eq!(dst, src);
    }
}
