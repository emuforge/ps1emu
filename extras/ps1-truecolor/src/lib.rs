//! PlayStation 24-bit true-color rendering and dithering control extra for `ps1emu`.
//!
//! Provides player-facing settings metadata ([`SETTING_NAME`], [`SETTING_LABEL`],
//! [`CHOICES`]), the [`ColorMode`] and [`DitherMode`] enums, and pure-Rust reference
//! helpers for the bit-31 tagged 24-bit `vram_hi` pixel encoding, 24-bit texture
//! modulation, 24-bit semi-transparency blending, and RGB555 downsampling.
//!
//! Bit layout of a 32-bit `vram_hi` word:
//! - Bit 31 == `0`: legacy PS1 15-bit `RGB555` (`bits 0..=4` = R5, `bits 5..=9` = G5,
//!   `bits 10..=14` = B5, `bit 15` = mask bit).
//! - Bit 31 == `1`: True Color 24-bit `RGB888` (`bits 0..=7` = R8, `bits 8..=15` = G8,
//!   `bits 16..=23` = B8, `bit 24` = mask bit).
#![forbid(unsafe_code)]

/// Setting identifier registered in the emulator settings table.
pub const SETTING_NAME: &str = "true_color";

/// Human-readable label shown in the settings UI.
pub const SETTING_LABEL: &str = "Color depth & dithering";

/// Ordered choice labels matching [`ColorMode::from_index`] and [`ColorMode::to_index`].
pub const CHOICES: &[&str] = &[
    "Native (15-bit + Dither)",
    "Scaled Dithering (15-bit)",
    "15-bit (No Dither)",
    "True Color (24-bit)",
];

/// Tag bit (`bit 31`) indicating a 32-bit `vram_hi` word holds 24-bit `RGB888` data.
pub const TC24_TAG_BIT: u32 = 1 << 31;

/// Mask bit (`bit 24`) inside a bit-31 tagged 24-bit `vram_hi` word.
pub const TC24_MASK_BIT: u32 = 1 << 24;

/// Mask bit (`bit 15`) inside a legacy 15-bit `RGB555` halfword.
pub const RGB555_MASK_BIT: u32 = 1 << 15;

/// PlayStation 4x4 Bayer dithering behavior derived from [`ColorMode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DitherMode {
    /// Exact PlayStation 4x4 Bayer dithering evaluated at 1x VRAM coordinates.
    #[default]
    Native1x,
    /// 4x4 Bayer dithering evaluated at internal upscaled pixel coordinates.
    Scaled,
    /// 4x4 Bayer dithering disabled.
    Disabled,
}

/// Color depth and dithering mode for PlayStation GPU rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorMode {
    /// Exact PS1 15-bit `RGB555` with native 1x 4x4 Bayer dithering (default).
    #[default]
    Native15Bit,
    /// 15-bit `RGB555` with 4x4 Bayer dithering evaluated at internal upscaled pixel coordinates.
    ScaledDither,
    /// 15-bit `RGB555` with 4x4 Bayer dithering disabled.
    NoDither15Bit,
    /// Full 24-bit `RGB888` Gouraud shading, texture modulation, and 24-bit semi-transparency
    /// blending with no 15-bit quantization or dithering.
    TrueColor24Bit,
}

impl ColorMode {
    /// Convert a [`CHOICES`] index (`0..=3`) into a [`ColorMode`].
    ///
    /// Out-of-range indices fall back to [`ColorMode::Native15Bit`].
    #[must_use]
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::ScaledDither,
            2 => Self::NoDither15Bit,
            3 => Self::TrueColor24Bit,
            _ => Self::Native15Bit,
        }
    }

    /// Convert this [`ColorMode`] to its [`CHOICES`] index (`0..=3`).
    #[must_use]
    #[inline]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Native15Bit => 0,
            Self::ScaledDither => 1,
            Self::NoDither15Bit => 2,
            Self::TrueColor24Bit => 3,
        }
    }

    /// Returns `true` when exact native PS1 15-bit + 1x dithering is selected.
    #[must_use]
    #[inline]
    pub const fn is_native(self) -> bool {
        matches!(self, Self::Native15Bit)
    }

    /// Returns `true` when 24-bit True Color rendering is selected.
    #[must_use]
    #[inline]
    pub const fn is_true_color(self) -> bool {
        matches!(self, Self::TrueColor24Bit)
    }

    /// Returns the [`DitherMode`] implied by this color mode.
    #[must_use]
    #[inline]
    pub const fn dither_mode(self) -> DitherMode {
        match self {
            Self::Native15Bit => DitherMode::Native1x,
            Self::ScaledDither => DitherMode::Scaled,
            Self::NoDither15Bit | Self::TrueColor24Bit => DitherMode::Disabled,
        }
    }
}

/// Returns `true` when `word` carries a bit-31 tagged 24-bit `RGB888` pixel.
#[must_use]
#[inline]
pub const fn is_tc24(word: u32) -> bool {
    (word & TC24_TAG_BIT) != 0
}

/// Expand a 5-bit channel (`0..=31`) to full 8-bit range (`0..=255`) by bit replication.
#[must_use]
#[inline]
pub const fn expand_5_to_8(c5: u8) -> u8 {
    let c = c5 & 0x1F;
    (c << 3) | (c >> 2)
}

/// Pack an 8-bit `(r, g, b)` color and PS1 mask bit into a bit-31 tagged 24-bit `vram_hi` word.
#[must_use]
#[inline]
pub const fn pack_tc24(r: u8, g: u8, b: u8, mask_bit: bool) -> u32 {
    TC24_TAG_BIT
        | (r as u32)
        | ((g as u32) << 8)
        | ((b as u32) << 16)
        | if mask_bit { TC24_MASK_BIT } else { 0 }
}

/// Unpack a `vram_hi` word (either bit-31 tagged 24-bit or legacy 15-bit `RGB555`) into
/// `(r8, g8, b8, mask_bit)`.
#[must_use]
#[inline]
pub const fn unpack_tc24(word: u32) -> (u8, u8, u8, bool) {
    if is_tc24(word) {
        (
            (word & 0xFF) as u8,
            ((word >> 8) & 0xFF) as u8,
            ((word >> 16) & 0xFF) as u8,
            (word & TC24_MASK_BIT) != 0,
        )
    } else {
        let r5 = (word & 0x1F) as u8;
        let g5 = ((word >> 5) & 0x1F) as u8;
        let b5 = ((word >> 10) & 0x1F) as u8;
        (expand_5_to_8(r5), expand_5_to_8(g5), expand_5_to_8(b5), (word & RGB555_MASK_BIT) != 0)
    }
}

/// Modulate an 8-bit texel `(tr, tg, tb)` by a PS1 8-bit Gouraud/flat shade `(sr, sg, sb)`
/// using PlayStation's neutral-at-128 (`0x80`) scale factor, clamped to `0..=255`.
#[must_use]
#[inline]
pub const fn modulate_tc24(tr: u8, tg: u8, tb: u8, sr: u8, sg: u8, sb: u8) -> (u8, u8, u8) {
    let r = ((tr as u32) * (sr as u32)) >> 7;
    let g = ((tg as u32) * (sg as u32)) >> 7;
    let b = ((tb as u32) * (sb as u32)) >> 7;
    (
        if r > 255 { 255 } else { r as u8 },
        if g > 255 { 255 } else { g as u8 },
        if b > 255 { 255 } else { b as u8 },
    )
}

/// Blend an 8-bit foreground color `fg` onto an 8-bit background color `bg` using PS1
/// semi-transparency mode `0..=3`:
/// - `0`: `0.5 * B + 0.5 * F`
/// - `1`: `min(B + F, 255)`
/// - `2`: `max(B - F, 0)`
/// - `3`: `min(B + 0.25 * F, 255)`
#[must_use]
#[inline]
pub const fn blend_tc24(bg: (u8, u8, u8), fg: (u8, u8, u8), mode: u8) -> (u8, u8, u8) {
    let (br, bg_c, bb) = (bg.0 as u16, bg.1 as u16, bg.2 as u16);
    let (fr, fg_c, fb) = (fg.0 as u16, fg.1 as u16, fg.2 as u16);
    match mode & 3 {
        0 => (((br + fr) >> 1) as u8, ((bg_c + fg_c) >> 1) as u8, ((bb + fb) >> 1) as u8),
        1 => {
            let r = br + fr;
            let g = bg_c + fg_c;
            let b = bb + fb;
            (
                if r > 255 { 255 } else { r as u8 },
                if g > 255 { 255 } else { g as u8 },
                if b > 255 { 255 } else { b as u8 },
            )
        }
        2 => (bg.0.saturating_sub(fg.0), bg.1.saturating_sub(fg.1), bg.2.saturating_sub(fg.2)),
        _ => {
            let r = br + (fr >> 2);
            let g = bg_c + (fg_c >> 2);
            let b = bb + (fb >> 2);
            (
                if r > 255 { 255 } else { r as u8 },
                if g > 255 { 255 } else { g as u8 },
                if b > 255 { 255 } else { b as u8 },
            )
        }
    }
}

/// Downsample a `vram_hi` word (bit-31 tagged 24-bit or legacy 15-bit) to a canonical
/// 16-bit PS1 `RGB555` halfword with bit 15 carrying the mask bit.
#[must_use]
#[inline]
pub const fn tc24_to_rgb555(word: u32) -> u16 {
    if is_tc24(word) {
        let r5 = ((word >> 3) & 0x1F) as u16;
        let g5 = ((word >> 11) & 0x1F) as u16;
        let b5 = ((word >> 19) & 0x1F) as u16;
        let mask = if (word & TC24_MASK_BIT) != 0 { 0x8000 } else { 0 };
        r5 | (g5 << 5) | (b5 << 10) | mask
    } else {
        (word & 0xFFFF) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_mode_indices_and_helpers_roundtrip() {
        assert_eq!(CHOICES.len(), 4);
        assert_eq!(ColorMode::default(), ColorMode::Native15Bit);

        let all = [
            ColorMode::Native15Bit,
            ColorMode::ScaledDither,
            ColorMode::NoDither15Bit,
            ColorMode::TrueColor24Bit,
        ];
        for (idx, mode) in all.into_iter().enumerate() {
            assert_eq!(ColorMode::from_index(idx), mode);
            assert_eq!(mode.to_index(), idx);
        }
        assert_eq!(ColorMode::from_index(99), ColorMode::Native15Bit);

        assert!(ColorMode::Native15Bit.is_native());
        assert!(!ColorMode::TrueColor24Bit.is_native());
        assert!(ColorMode::TrueColor24Bit.is_true_color());
        assert!(!ColorMode::NoDither15Bit.is_true_color());

        assert_eq!(ColorMode::Native15Bit.dither_mode(), DitherMode::Native1x);
        assert_eq!(ColorMode::ScaledDither.dither_mode(), DitherMode::Scaled);
        assert_eq!(ColorMode::NoDither15Bit.dither_mode(), DitherMode::Disabled);
        assert_eq!(ColorMode::TrueColor24Bit.dither_mode(), DitherMode::Disabled);
    }

    #[test]
    fn pack_and_unpack_tc24_roundtrip_and_handle_legacy_rgb555() {
        for mask in [false, true] {
            let w = pack_tc24(0x12, 0xAB, 0xFE, mask);
            assert!(is_tc24(w));
            assert_eq!(unpack_tc24(w), (0x12, 0xAB, 0xFE, mask));
            let expected_mask = if mask { 0x8000 } else { 0 };
            let expected_rgb555 =
                ((0x12u16 >> 3) | ((0xABu16 >> 3) << 5) | ((0xFEu16 >> 3) << 10)) | expected_mask;
            assert_eq!(tc24_to_rgb555(w), expected_rgb555);
        }

        // Legacy RGB555 word (bit 31 == 0): R=31, G=16, B=0, mask=1 -> 0x821F
        let legacy: u32 = 31 | (16 << 5) | 0x8000;
        assert!(!is_tc24(legacy));
        assert_eq!(unpack_tc24(legacy), (255, 132, 0, true));
        assert_eq!(tc24_to_rgb555(legacy), legacy as u16);
    }

    #[test]
    fn blend_tc24_matches_all_four_ps1_semi_transparency_modes() {
        // Mode 0: 0.5*B + 0.5*F
        assert_eq!(blend_tc24((100, 200, 50), (50, 100, 250), 0), (75, 150, 150));
        // Mode 1: B + F (clamped to 255)
        assert_eq!(blend_tc24((100, 200, 250), (50, 100, 20), 1), (150, 255, 255));
        // Mode 2: B - F (clamped to 0)
        assert_eq!(blend_tc24((100, 50, 255), (40, 80, 1), 2), (60, 0, 254));
        // Mode 3: B + 0.25*F (clamped to 255)
        assert_eq!(blend_tc24((100, 240, 10), (80, 100, 3), 3), (120, 255, 10));
    }

    #[test]
    fn modulate_tc24_is_identity_at_neutral_128_and_clamps_overbright() {
        assert_eq!(modulate_tc24(0, 127, 255, 128, 128, 128), (0, 127, 255));
        assert_eq!(modulate_tc24(200, 200, 200, 255, 64, 0), (255, 100, 0));
    }
}
