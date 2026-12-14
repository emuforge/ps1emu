//! Optional 8 MiB Main RAM expansion extra for `ps1emu`.
//!
//! Retail PlayStation consoles ship with 2 MiB of Main RAM mirrored four times
//! across the 8 MiB physical window `0x0000_0000..0x0080_0000`. Development
//! units (such as the DTL-H2000) and modded consoles populate the full 8 MiB
//! linearly.
//!
//! Defaults to [`RamMode::Stock2MiB`] so stock games observe exact retail
//! 2 MiB mirroring unless the player opts in.

#![forbid(unsafe_code)]

/// Settings key exposed to `forge-app` front ends.
pub const SETTING_NAME: &str = "ram_size";

/// Human-readable settings label shown in the menu.
pub const SETTING_LABEL: &str = "Main RAM";

/// Menu choices matching [`RamMode::to_index`] and [`RamMode::from_index`].
pub const CHOICES: &[&str] = &["2 MiB (Stock)", "8 MiB (Expanded)"];

/// Retail PlayStation Main RAM size in bytes (2 MiB).
pub const STOCK_RAM_BYTES: usize = 2 * 1024 * 1024;

/// Expanded PlayStation Main RAM size in bytes (8 MiB).
pub const EXPANDED_RAM_BYTES: usize = 8 * 1024 * 1024;

/// Address mask for retail 2 MiB Main RAM (`0x001F_FFFF`).
pub const STOCK_RAM_MASK: u32 = 0x001F_FFFF;

/// Address mask for expanded 8 MiB Main RAM (`0x007F_FFFF`).
pub const EXPANDED_RAM_MASK: u32 = 0x007F_FFFF;

/// Configured PlayStation Main RAM mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RamMode {
    /// Retail 2 MiB Main RAM, mirrored four times across `0x0000_0000..0x0080_0000`.
    #[default]
    Stock2MiB,
    /// Expanded 8 MiB linear Main RAM across `0x0000_0000..0x0080_0000`.
    Expanded8MiB,
}

impl RamMode {
    /// Convert a `forge-app` choice index into a [`RamMode`].
    ///
    /// Unknown indices fall back to [`RamMode::Stock2MiB`].
    #[must_use]
    #[inline]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::Expanded8MiB,
            _ => Self::Stock2MiB,
        }
    }

    /// Convert this [`RamMode`] into its `forge-app` choice index in [`CHOICES`].
    #[must_use]
    #[inline]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Stock2MiB => 0,
            Self::Expanded8MiB => 1,
        }
    }

    /// Returns `true` when configured for stock 2 MiB retail Main RAM.
    #[must_use]
    #[inline]
    pub const fn is_stock(self) -> bool {
        matches!(self, Self::Stock2MiB)
    }

    /// Main RAM capacity in bytes (`2 MiB` or `8 MiB`).
    #[must_use]
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Stock2MiB => STOCK_RAM_BYTES,
            Self::Expanded8MiB => EXPANDED_RAM_BYTES,
        }
    }

    /// Physical address wrap mask (`0x001F_FFFF` for 2 MiB, `0x007F_FFFF` for 8 MiB).
    #[must_use]
    #[inline]
    pub const fn mask(self) -> u32 {
        match self {
            Self::Stock2MiB => STOCK_RAM_MASK,
            Self::Expanded8MiB => EXPANDED_RAM_MASK,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ram_mode_is_stock_2mib() {
        assert_eq!(RamMode::default(), RamMode::Stock2MiB);
        assert!(RamMode::default().is_stock());
        assert_eq!(RamMode::default().to_index(), 0);
        assert_eq!(RamMode::default().bytes(), 2 * 1024 * 1024);
        assert_eq!(RamMode::default().mask(), 0x001F_FFFF);
    }

    #[test]
    fn expanded_mode_reports_8mib_and_full_mask() {
        let mode = RamMode::Expanded8MiB;
        assert!(!mode.is_stock());
        assert_eq!(mode.to_index(), 1);
        assert_eq!(mode.bytes(), 8 * 1024 * 1024);
        assert_eq!(mode.mask(), 0x007F_FFFF);
    }

    #[test]
    fn index_roundtrip_and_out_of_bounds_fallback() {
        assert_eq!(CHOICES.len(), 2);
        assert_eq!(SETTING_NAME, "ram_size");
        assert_eq!(SETTING_LABEL, "Main RAM");
        assert_eq!(CHOICES[0], "2 MiB (Stock)");
        assert_eq!(CHOICES[1], "8 MiB (Expanded)");

        assert_eq!(RamMode::from_index(0), RamMode::Stock2MiB);
        assert_eq!(RamMode::from_index(1), RamMode::Expanded8MiB);
        assert_eq!(RamMode::from_index(2), RamMode::Stock2MiB);
        assert_eq!(RamMode::from_index(usize::MAX), RamMode::Stock2MiB);

        for mode in [RamMode::Stock2MiB, RamMode::Expanded8MiB] {
            assert_eq!(RamMode::from_index(mode.to_index()), mode);
            assert_eq!(mode.bytes() - 1, mode.mask() as usize);
        }
    }
}
