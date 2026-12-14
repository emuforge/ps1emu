//! PlayStation 480i deinterlacing and force-progressive extra for `ps1emu`.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`) with zero external dependencies and full
//! `wasm32-unknown-unknown` compatibility. Operates in place on packed 8-bit RGBA (`[R, G, B, A]`)
//! frames at both native 1x and upscaled (`2x`, `4x`, ...) internal resolutions, where each 1x
//! PlayStation scanline spans `scale` output rows.
//!
//! When [`DeinterlaceMode::Off`] is selected or the current frame is not interlaced 480i,
//! [`Deinterlacer::process_rgba8`] returns immediately with zero pixel writes and zero
//! heap allocations.

#![forbid(unsafe_code)]

/// Canonical setting identifier exposed to front ends.
pub const SETTING_NAME: &str = "deinterlace";

/// Human-readable setting label displayed in menus.
pub const SETTING_LABEL: &str = "Deinterlacing";

/// UI choice labels ordered to match [`DeinterlaceMode::from_index`] and [`DeinterlaceMode::to_index`].
pub const CHOICES: &[&str] = &["Off", "Bob", "Weave", "Adaptive", "Force Progressive"];

/// Motion difference threshold at or below which [`DeinterlaceMode::Adaptive`] weaves purely.
///
/// Sized above 1 to 2 PlayStation 15-bit RGB555 quantization/dither steps (`8..=16`) so static
/// dithered imagery stays sharp without false bobbing.
const MOTION_LOW: u16 = 16;

/// Motion difference threshold at or above which [`DeinterlaceMode::Adaptive`] bobs purely.
const MOTION_HIGH: u16 = 32;

/// Deinterlacing and progressive-scan mode for PlayStation 480i output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DeinterlaceMode {
    /// Raw hardware output: zero-cost no-op with no buffer allocations.
    #[default]
    Off,
    /// Vertical linear interpolation of active even or odd field scanlines, eliminating
    /// comb artifacts on 480i motion with zero frame history or heap allocations.
    Bob,
    /// Combines the current active field with the previous frame's opposite field into a
    /// full-resolution progressive frame; sharpest for static 480i menus and screens.
    Weave,
    /// Motion-adaptive deinterlacing: weaves static pixels from frame history and bobs
    /// moving pixels based on per-pixel temporal RGB difference across fields.
    Adaptive,
    /// Suppresses interlacing field alternation at the GPU display/status boundary so 480i
    /// games present full progressive frames cleanly without post-process readback.
    ForceProgressive,
}

impl DeinterlaceMode {
    /// UI choice labels matching [`Self::from_index`] and [`Self::to_index`].
    pub const CHOICES: &[&str] = CHOICES;

    /// Maps a [`CHOICES`] index (`0..=4`) to a [`DeinterlaceMode`].
    ///
    /// Out-of-range indices map to [`Self::Off`].
    #[inline]
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        match index {
            1 => Self::Bob,
            2 => Self::Weave,
            3 => Self::Adaptive,
            4 => Self::ForceProgressive,
            _ => Self::Off,
        }
    }

    /// Maps this [`DeinterlaceMode`] back to its [`CHOICES`] index (`0..=4`).
    #[inline]
    #[must_use]
    pub const fn to_index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Bob => 1,
            Self::Weave => 2,
            Self::Adaptive => 3,
            Self::ForceProgressive => 4,
        }
    }

    /// Returns `true` when deinterlacing is disabled ([`Self::Off`]).
    #[inline]
    #[must_use]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns `true` when GPU-level progressive override is requested ([`Self::ForceProgressive`]).
    #[inline]
    #[must_use]
    pub const fn forces_progressive(self) -> bool {
        matches!(self, Self::ForceProgressive)
    }

    /// Returns `true` when this mode runs RGBA8 post-processing on 480i frames
    /// ([`Self::Bob`], [`Self::Weave`], or [`Self::Adaptive`]).
    #[inline]
    #[must_use]
    pub const fn needs_postprocess(self) -> bool {
        matches!(self, Self::Bob | Self::Weave | Self::Adaptive)
    }
}

/// Stateful 480i RGBA8 deinterlacer with reusable field history buffers.
///
/// Once sized for a given `(width, height, scale)`, [`Self::process_rgba8`] performs zero heap
/// allocations per frame. In [`DeinterlaceMode::Off`], [`DeinterlaceMode::Bob`], and
/// [`DeinterlaceMode::ForceProgressive`], or on non-480i frames, no history buffers are allocated.
#[derive(Debug, Clone, Default)]
pub struct Deinterlacer {
    mode: DeinterlaceMode,
    /// Latest received scanlines for each parity (even and odd fields).
    history: Vec<u8>,
    /// Prior field of each parity (from two frames earlier) for 3-field motion detection
    /// in [`DeinterlaceMode::Adaptive`].
    prev_history: Vec<u8>,
    hist_width: usize,
    hist_height: usize,
    hist_scale: usize,
    has_history: bool,
    has_prev_history: bool,
}

impl Deinterlacer {
    /// Creates a new [`Deinterlacer`] in [`DeinterlaceMode::Off`] with empty history buffers.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_mode(DeinterlaceMode::Off)
    }

    /// Creates a new [`Deinterlacer`] configured with `mode` and empty history buffers.
    #[must_use]
    pub const fn with_mode(mode: DeinterlaceMode) -> Self {
        Self {
            mode,
            history: Vec::new(),
            prev_history: Vec::new(),
            hist_width: 0,
            hist_height: 0,
            hist_scale: 0,
            has_history: false,
            has_prev_history: false,
        }
    }

    /// Returns the currently configured [`DeinterlaceMode`].
    #[inline]
    #[must_use]
    pub const fn mode(&self) -> DeinterlaceMode {
        self.mode
    }

    /// Updates the active [`DeinterlaceMode`], invalidating temporal history when switching modes.
    #[inline]
    pub fn set_mode(&mut self, mode: DeinterlaceMode) {
        if self.mode != mode {
            self.mode = mode;
            self.reset();
        }
    }

    /// Invalidates cached field history without releasing buffer capacity.
    ///
    /// Call on console reset, savestate load, or leaving 480i mode so stale fields are never woven
    /// into a new scene.
    #[inline]
    pub fn reset(&mut self) {
        self.has_history = false;
        self.has_prev_history = false;
    }

    /// Returns `true` if any internal field history buffer currently holds a heap allocation.
    #[inline]
    #[must_use]
    pub fn has_history_allocation(&self) -> bool {
        self.history.capacity() > 0 || self.prev_history.capacity() > 0
    }

    /// Deinterlaces an RGBA8 frame buffer in place according to the active [`DeinterlaceMode`].
    ///
    /// - `width` and `height` are the output frame dimensions in pixels (already multiplied by
    ///   `scale` for upscaled hardware rendering).
    /// - `scale` is the internal resolution multiplier (`1` for software/1x, `2` or `4` for
    ///   upscaled backends; `0` is treated as `1`). Each 1x PlayStation scanline spans `scale`
    ///   consecutive rows of `frame`.
    /// - `interlace_480i` indicates whether the frame is interlaced 480i (`interlace && vres_480`).
    /// - `odd_field` selects active field parity (`false` = even scanlines active, `true` = odd
    ///   scanlines active).
    ///
    /// Returns immediately with zero pixel writes and zero heap allocations when
    /// `mode` is [`DeinterlaceMode::Off`] or [`DeinterlaceMode::ForceProgressive`], or when
    /// `!interlace_480i`.
    pub fn process_rgba8(
        &mut self,
        frame: &mut [u8],
        width: usize,
        height: usize,
        scale: usize,
        interlace_480i: bool,
        odd_field: bool,
    ) {
        if !self.mode.needs_postprocess() {
            return;
        }
        if !interlace_480i {
            self.has_history = false;
            self.has_prev_history = false;
            return;
        }
        if width == 0 || height == 0 {
            return;
        }

        let scale = scale.max(1);
        let num_lines = height / scale;
        if num_lines < 2 {
            return;
        }

        let Some(row_bytes) = width.checked_mul(4) else {
            return;
        };
        let Some(band_bytes) = row_bytes.checked_mul(scale) else {
            return;
        };
        let Some(total_bytes) = band_bytes.checked_mul(num_lines) else {
            return;
        };
        if frame.len() < total_bytes {
            return;
        }

        let active_frame = &mut frame[..total_bytes];
        let active_parity = usize::from(odd_field);

        match self.mode {
            DeinterlaceMode::Off | DeinterlaceMode::ForceProgressive => {}
            DeinterlaceMode::Bob => {
                apply_bob(active_frame, num_lines, band_bytes, active_parity);
            }
            DeinterlaceMode::Weave => {
                self.apply_weave(
                    active_frame,
                    width,
                    height,
                    scale,
                    num_lines,
                    band_bytes,
                    active_parity,
                );
            }
            DeinterlaceMode::Adaptive => {
                self.apply_adaptive(
                    active_frame,
                    width,
                    height,
                    scale,
                    num_lines,
                    band_bytes,
                    active_parity,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_weave(
        &mut self,
        frame: &mut [u8],
        width: usize,
        height: usize,
        scale: usize,
        num_lines: usize,
        band_bytes: usize,
        active_parity: usize,
    ) {
        let dims_match = self.has_history
            && self.hist_width == width
            && self.hist_height == height
            && self.hist_scale == scale
            && self.history.len() == frame.len();

        if !dims_match {
            self.history.resize(frame.len(), 0);
            self.history.copy_from_slice(frame);
            self.hist_width = width;
            self.hist_height = height;
            self.hist_scale = scale;
            self.has_history = true;
            self.has_prev_history = false;
            return;
        }

        for line in 0..num_lines {
            let start = line * band_bytes;
            let end = start + band_bytes;
            if (line & 1) == active_parity {
                self.history[start..end].copy_from_slice(&frame[start..end]);
            } else {
                frame[start..end].copy_from_slice(&self.history[start..end]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_adaptive(
        &mut self,
        frame: &mut [u8],
        width: usize,
        height: usize,
        scale: usize,
        num_lines: usize,
        band_bytes: usize,
        active_parity: usize,
    ) {
        let dims_match = self.has_history
            && self.has_prev_history
            && self.hist_width == width
            && self.hist_height == height
            && self.hist_scale == scale
            && self.history.len() == frame.len()
            && self.prev_history.len() == frame.len();

        if !dims_match {
            self.history.resize(frame.len(), 0);
            self.prev_history.resize(frame.len(), 0);
            self.history.copy_from_slice(frame);
            self.prev_history.copy_from_slice(frame);
            self.hist_width = width;
            self.hist_height = height;
            self.hist_scale = scale;
            self.has_history = true;
            self.has_prev_history = true;
            return;
        }

        // Pass 1: reconstruct every inactive 1x scanline band using 3-field temporal motion
        // detection (active neighbors vs previous same-field neighbors, plus weave candidate vs
        // two-frames-prior same-field pixels).
        let history = &self.history;
        let prev_history = &self.prev_history;
        let first_inactive = active_parity ^ 1;

        for line in (first_inactive..num_lines).step_by(2) {
            let start = line * band_bytes;
            let end = start + band_bytes;
            let hist_cur = &history[start..end];
            let prev_cur = &prev_history[start..end];

            if line == 0 {
                let (cur_band, after) = frame.split_at_mut(end);
                let below_band = &after[..band_bytes];
                let hist_below = &history[end..end + band_bytes];
                adaptive_edge_band(cur_band, below_band, hist_below, hist_cur, prev_cur);
            } else if line + 1 == num_lines {
                let (before, cur_band) = frame.split_at_mut(start);
                let above_start = start - band_bytes;
                let above_band = &before[above_start..start];
                let hist_above = &history[above_start..start];
                adaptive_edge_band(cur_band, above_band, hist_above, hist_cur, prev_cur);
            } else {
                let (before_and_cur, after) = frame.split_at_mut(end);
                let (before, cur_band) = before_and_cur.split_at_mut(start);
                let above_start = start - band_bytes;
                let above_band = &before[above_start..start];
                let below_band = &after[..band_bytes];
                let hist_above = &history[above_start..start];
                let hist_below = &history[end..end + band_bytes];
                adaptive_interior_band(
                    cur_band, above_band, below_band, hist_above, hist_below, hist_cur, prev_cur,
                );
            }
        }

        // Pass 2: shift active-field lines into two-level field history for subsequent frames.
        for line in (active_parity..num_lines).step_by(2) {
            let start = line * band_bytes;
            let end = start + band_bytes;
            self.prev_history[start..end].copy_from_slice(&self.history[start..end]);
            self.history[start..end].copy_from_slice(&frame[start..end]);
        }
    }
}

/// In-place bob deinterlacing: keeps active scanlines untouched and replaces each inactive
/// scanline band with the vertical linear interpolation of its adjacent active scanline bands.
fn apply_bob(frame: &mut [u8], num_lines: usize, band_bytes: usize, active_parity: usize) {
    let first_inactive = active_parity ^ 1;
    for line in (first_inactive..num_lines).step_by(2) {
        let start = line * band_bytes;
        let end = start + band_bytes;
        if line == 0 {
            let (cur_band, after) = frame.split_at_mut(end);
            cur_band.copy_from_slice(&after[..band_bytes]);
        } else if line + 1 == num_lines {
            let (before, cur_band) = frame.split_at_mut(start);
            cur_band.copy_from_slice(&before[start - band_bytes..start]);
        } else {
            let (before_and_cur, after) = frame.split_at_mut(end);
            let (before, cur_band) = before_and_cur.split_at_mut(start);
            let above_band = &before[start - band_bytes..start];
            let below_band = &after[..band_bytes];
            for ((dst, &a), &b) in cur_band.iter_mut().zip(above_band.iter()).zip(below_band.iter())
            {
                *dst = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
            }
        }
    }
}

/// Maximum per-channel absolute RGB difference (`0..=255`) between two RGBA8 pixels.
#[inline(always)]
fn rgb_diff(a: [u8; 4], b: [u8; 4]) -> u16 {
    u16::from(a[0].abs_diff(b[0]))
        .max(u16::from(a[1].abs_diff(b[1])))
        .max(u16::from(a[2].abs_diff(b[2])))
}

/// Rounded 50/50 average of two RGBA8 pixels.
#[inline(always)]
fn avg_rgba(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    [
        ((u16::from(a[0]) + u16::from(b[0]) + 1) >> 1) as u8,
        ((u16::from(a[1]) + u16::from(b[1]) + 1) >> 1) as u8,
        ((u16::from(a[2]) + u16::from(b[2]) + 1) >> 1) as u8,
        ((u16::from(a[3]) + u16::from(b[3]) + 1) >> 1) as u8,
    ]
}

/// Blends between `weave` (static) and `bob` (moving) using `motion` against
/// `[MOTION_LOW, MOTION_HIGH]`.
#[inline(always)]
fn blend_weave_bob(weave: [u8; 4], bob: [u8; 4], motion: u16) -> [u8; 4] {
    if motion <= MOTION_LOW {
        weave
    } else if motion >= MOTION_HIGH {
        bob
    } else {
        let alpha = motion - MOTION_LOW;
        let inv = (MOTION_HIGH - MOTION_LOW) - alpha;
        [
            ((u16::from(weave[0]) * inv + u16::from(bob[0]) * alpha + 8) >> 4) as u8,
            ((u16::from(weave[1]) * inv + u16::from(bob[1]) * alpha + 8) >> 4) as u8,
            ((u16::from(weave[2]) * inv + u16::from(bob[2]) * alpha + 8) >> 4) as u8,
            ((u16::from(weave[3]) * inv + u16::from(bob[3]) * alpha + 8) >> 4) as u8,
        ]
    }
}

/// Motion-adaptive reconstruction for an interior inactive scanline band with both active neighbors.
fn adaptive_interior_band(
    cur_band: &mut [u8],
    above_band: &[u8],
    below_band: &[u8],
    hist_above: &[u8],
    hist_below: &[u8],
    hist_cur: &[u8],
    prev_cur: &[u8],
) {
    let dst_px = cur_band.as_chunks_mut::<4>().0;
    let above_px = above_band.as_chunks::<4>().0;
    let below_px = below_band.as_chunks::<4>().0;
    let ha_px = hist_above.as_chunks::<4>().0;
    let hb_px = hist_below.as_chunks::<4>().0;
    let hc_px = hist_cur.as_chunks::<4>().0;
    let pc_px = prev_cur.as_chunks::<4>().0;

    for i in 0..dst_px.len() {
        let a = above_px[i];
        let b = below_px[i];
        let weave = hc_px[i];
        let motion =
            rgb_diff(a, ha_px[i]).max(rgb_diff(b, hb_px[i])).max(rgb_diff(weave, pc_px[i]));
        dst_px[i] = blend_weave_bob(weave, avg_rgba(a, b), motion);
    }
}

/// Motion-adaptive reconstruction for a top or bottom edge inactive scanline band.
fn adaptive_edge_band(
    cur_band: &mut [u8],
    neighbor_band: &[u8],
    hist_neighbor: &[u8],
    hist_cur: &[u8],
    prev_cur: &[u8],
) {
    let dst_px = cur_band.as_chunks_mut::<4>().0;
    let nb_px = neighbor_band.as_chunks::<4>().0;
    let hnb_px = hist_neighbor.as_chunks::<4>().0;
    let hc_px = hist_cur.as_chunks::<4>().0;
    let pc_px = prev_cur.as_chunks::<4>().0;

    for i in 0..dst_px.len() {
        let nb = nb_px[i];
        let weave = hc_px[i];
        let motion = rgb_diff(nb, hnb_px[i]).max(rgb_diff(weave, pc_px[i]));
        dst_px[i] = blend_weave_bob(weave, nb, motion);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid_lines_frame(width: usize, scale: usize, line_colors: &[[u8; 4]]) -> Vec<u8> {
        let height = line_colors.len() * scale;
        let mut buf = Vec::with_capacity(width * height * 4);
        for &color in line_colors {
            for _ in 0..scale {
                for _ in 0..width {
                    buf.extend_from_slice(&color);
                }
            }
        }
        buf
    }

    fn pixel_at(buf: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        let off = (y * width + x) * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    }

    #[test]
    fn mode_indices_and_helpers_round_trip() {
        assert_eq!(SETTING_NAME, "deinterlace");
        assert_eq!(SETTING_LABEL, "Deinterlacing");
        assert_eq!(CHOICES.len(), 5);

        let all = [
            DeinterlaceMode::Off,
            DeinterlaceMode::Bob,
            DeinterlaceMode::Weave,
            DeinterlaceMode::Adaptive,
            DeinterlaceMode::ForceProgressive,
        ];
        for (idx, &mode) in all.iter().enumerate() {
            assert_eq!(DeinterlaceMode::from_index(idx), mode);
            assert_eq!(mode.to_index(), idx);
        }
        assert_eq!(DeinterlaceMode::from_index(99), DeinterlaceMode::Off);

        assert!(DeinterlaceMode::Off.is_off());
        assert!(!DeinterlaceMode::Off.forces_progressive());
        assert!(!DeinterlaceMode::Off.needs_postprocess());

        assert!(!DeinterlaceMode::Bob.is_off());
        assert!(DeinterlaceMode::Bob.needs_postprocess());
        assert!(DeinterlaceMode::Weave.needs_postprocess());
        assert!(DeinterlaceMode::Adaptive.needs_postprocess());

        assert!(DeinterlaceMode::ForceProgressive.forces_progressive());
        assert!(!DeinterlaceMode::ForceProgressive.needs_postprocess());
        assert!(!DeinterlaceMode::ForceProgressive.is_off());
    }

    #[test]
    fn off_force_progressive_and_non_480i_are_bit_exact_zero_allocation_noops() {
        let original = make_solid_lines_frame(
            4,
            1,
            &[[10, 20, 30, 255], [200, 150, 100, 255], [50, 60, 70, 255], [1, 2, 3, 255]],
        );

        // Off mode on 480i frame.
        let mut deint = Deinterlacer::new();
        let mut buf = original.clone();
        deint.process_rgba8(&mut buf, 4, 4, 1, true, false);
        assert_eq!(buf, original);
        assert!(!deint.has_history_allocation());

        // ForceProgressive mode on 480i frame.
        deint.set_mode(DeinterlaceMode::ForceProgressive);
        deint.process_rgba8(&mut buf, 4, 4, 1, true, true);
        assert_eq!(buf, original);
        assert!(!deint.has_history_allocation());

        // Bob, Weave, Adaptive on non-480i (240p) frame: untouched and zero allocation.
        for mode in [DeinterlaceMode::Bob, DeinterlaceMode::Weave, DeinterlaceMode::Adaptive] {
            let mut d = Deinterlacer::with_mode(mode);
            let mut f = original.clone();
            d.process_rgba8(&mut f, 4, 4, 1, false, false);
            assert_eq!(f, original, "non-480i frame touched in {mode:?}");
            assert!(!d.has_history_allocation(), "non-480i frame allocated in {mode:?}");
        }
    }

    #[test]
    fn bob_interpolates_opposite_field_lines_at_1x_2x_and_4x_scale() {
        let mut deint = Deinterlacer::with_mode(DeinterlaceMode::Bob);
        let lines = [
            [0, 0, 0, 255],       // line 0 (even)
            [250, 250, 250, 255], // line 1 (odd)
            [100, 200, 50, 255],  // line 2 (even)
            [10, 20, 30, 255],    // line 3 (odd)
        ];

        for scale in [1usize, 2, 4] {
            let width = 4 * scale;
            let height = lines.len() * scale;

            // Even field active: lines 0 and 2 stay exact; line 1 = avg(0, 2); line 3 = copy(2).
            let mut even_frame = make_solid_lines_frame(width, scale, &lines);
            deint.process_rgba8(&mut even_frame, width, height, scale, true, false);
            assert!(!deint.has_history_allocation(), "bob never allocates history");

            for sub in 0..scale {
                assert_eq!(pixel_at(&even_frame, width, 0, sub), [0, 0, 0, 255]);
                assert_eq!(pixel_at(&even_frame, width, 0, scale + sub), [50, 100, 25, 255]);
                assert_eq!(pixel_at(&even_frame, width, 0, 2 * scale + sub), [100, 200, 50, 255]);
                assert_eq!(pixel_at(&even_frame, width, 0, 3 * scale + sub), [100, 200, 50, 255]);
            }

            // Odd field active: lines 1 and 3 stay exact; line 0 = copy(1); line 2 = avg(1, 3).
            let mut odd_frame = make_solid_lines_frame(width, scale, &lines);
            deint.process_rgba8(&mut odd_frame, width, height, scale, true, true);

            for sub in 0..scale {
                assert_eq!(pixel_at(&odd_frame, width, 0, sub), [250, 250, 250, 255]);
                assert_eq!(pixel_at(&odd_frame, width, 0, scale + sub), [250, 250, 250, 255]);
                assert_eq!(pixel_at(&odd_frame, width, 0, 2 * scale + sub), [130, 135, 140, 255]);
                assert_eq!(pixel_at(&odd_frame, width, 0, 3 * scale + sub), [10, 20, 30, 255]);
            }
        }
    }

    #[test]
    fn weave_combines_consecutive_even_and_odd_fields_and_reuses_history() {
        for scale in [1usize, 2] {
            let mut deint = Deinterlacer::with_mode(DeinterlaceMode::Weave);
            let width = 4 * scale;
            let height = 4 * scale;

            // Frame 0 (even active): even lines carry real E0 colors; odd lines are stale.
            let mut f0 = make_solid_lines_frame(
                width,
                scale,
                &[
                    [200, 0, 0, 255],   // even line 0 (E0)
                    [1, 1, 1, 255],     // odd line 1 (stale)
                    [220, 10, 20, 255], // even line 2 (E0)
                    [2, 2, 2, 255],     // odd line 3 (stale)
                ],
            );
            deint.process_rgba8(&mut f0, width, height, scale, true, false);
            assert!(deint.has_history_allocation());
            let cap_after_f0 = deint.history.capacity();

            // Frame 1 (odd active): odd lines carry real O1 colors; even lines are stale.
            let mut f1 = make_solid_lines_frame(
                width,
                scale,
                &[
                    [9, 9, 9, 255],    // even line 0 (stale -> replaced with E0)
                    [0, 200, 0, 255],  // odd line 1 (O1)
                    [8, 8, 8, 255],    // even line 2 (stale -> replaced with E0)
                    [0, 220, 30, 255], // odd line 3 (O1)
                ],
            );
            deint.process_rgba8(&mut f1, width, height, scale, true, true);
            assert_eq!(deint.history.capacity(), cap_after_f0, "no reallocation on steady frames");

            for sub in 0..scale {
                assert_eq!(pixel_at(&f1, width, 0, sub), [200, 0, 0, 255]);
                assert_eq!(pixel_at(&f1, width, 0, scale + sub), [0, 200, 0, 255]);
                assert_eq!(pixel_at(&f1, width, 0, 2 * scale + sub), [220, 10, 20, 255]);
                assert_eq!(pixel_at(&f1, width, 0, 3 * scale + sub), [0, 220, 30, 255]);
            }

            // Frame 2 (even active): new E2 even lines weave cleanly with O1 odd lines.
            let mut f2 = make_solid_lines_frame(
                width,
                scale,
                &[
                    [10, 20, 240, 255], // even line 0 (E2)
                    [7, 7, 7, 255],     // odd line 1 (stale -> replaced with O1)
                    [30, 40, 250, 255], // even line 2 (E2)
                    [6, 6, 6, 255],     // odd line 3 (stale -> replaced with O1)
                ],
            );
            deint.process_rgba8(&mut f2, width, height, scale, true, false);

            for sub in 0..scale {
                assert_eq!(pixel_at(&f2, width, 0, sub), [10, 20, 240, 255]);
                assert_eq!(pixel_at(&f2, width, 0, scale + sub), [0, 200, 0, 255]);
                assert_eq!(pixel_at(&f2, width, 0, 2 * scale + sub), [30, 40, 250, 255]);
                assert_eq!(pixel_at(&f2, width, 0, 3 * scale + sub), [0, 220, 30, 255]);
            }
        }
    }

    #[test]
    fn adaptive_weaves_static_stripes_and_bobs_moving_regions() {
        for scale in [1usize, 2] {
            let mut deint = Deinterlacer::with_mode(DeinterlaceMode::Adaptive);
            let width = 4 * scale;
            let height = 4 * scale;

            // Left half (x < 2*scale): static high-contrast alternating 1px stripes (white/black).
            // Right half (x >= 2*scale): moving solid object changing color between fields.
            let build_frame = |right_color: [u8; 4]| -> Vec<u8> {
                let mut buf = vec![0u8; width * height * 4];
                for line in 0..4 {
                    let left_color =
                        if (line & 1) == 0 { [255, 255, 255, 255] } else { [0, 0, 0, 255] };
                    for sub in 0..scale {
                        let y = line * scale + sub;
                        for x in 0..width {
                            let c = if x < 2 * scale { left_color } else { right_color };
                            let off = (y * width + x) * 4;
                            buf[off..off + 4].copy_from_slice(&c);
                        }
                    }
                }
                buf
            };

            // Frame 0 (even active): right half is blue.
            let mut f0 = build_frame([0, 0, 240, 255]);
            deint.process_rgba8(&mut f0, width, height, scale, true, false);

            // Frame 1 (odd active): right half moves to red; left static stripes stay identical.
            let mut f1 = build_frame([240, 0, 0, 255]);
            deint.process_rgba8(&mut f1, width, height, scale, true, true);

            for sub in 0..scale {
                // Static left half: even line 2 stays sharp white (woven from f0, NOT gray bob!).
                assert_eq!(
                    pixel_at(&f1, width, 0, 2 * scale + sub),
                    [255, 255, 255, 255],
                    "static alternating stripes must weave cleanly without bob blur"
                );
                assert_eq!(pixel_at(&f1, width, 0, scale + sub), [0, 0, 0, 255]);

                // Moving right half: even line 2 bobs from red odd neighbors (no blue combing!).
                assert_eq!(
                    pixel_at(&f1, width, 2 * scale, 2 * scale + sub),
                    [240, 0, 0, 255],
                    "moving region must bob from active field to eliminate combing"
                );
            }

            // Frame 2 (even active): right half returns to blue (tests 3-field ghost detection:
            // f0 even was blue, f1 odd was red, f2 even is blue -> odd line 1 must bob blue, not
            // weave stale red from f1!).
            let mut f2 = build_frame([0, 0, 240, 255]);
            deint.process_rgba8(&mut f2, width, height, scale, true, false);

            for sub in 0..scale {
                // Static left half: odd line 1 stays sharp black (woven from f1).
                assert_eq!(pixel_at(&f2, width, 0, scale + sub), [0, 0, 0, 255]);
                // Moving right half: odd line 1 detects f1(red) vs f0(blue) and bobs blue.
                assert_eq!(
                    pixel_at(&f2, width, 2 * scale, scale + sub),
                    [0, 0, 240, 255],
                    "3-field motion detection prevents ghosting of prior moving field"
                );
            }
        }
    }

    #[test]
    fn degenerate_dimensions_and_mode_or_resolution_switches_never_panic() {
        let mut deint = Deinterlacer::with_mode(DeinterlaceMode::Adaptive);
        let mut short = [1u8, 2, 3];
        for mode in [DeinterlaceMode::Bob, DeinterlaceMode::Weave, DeinterlaceMode::Adaptive] {
            deint.set_mode(mode);
            deint.process_rgba8(&mut short, 4, 4, 1, true, false);
            deint.process_rgba8(&mut short, 0, 4, 1, true, false);
            deint.process_rgba8(&mut short, 4, 0, 1, true, false);
            deint.process_rgba8(&mut short, 4, 1, 1, true, false);
            deint.process_rgba8(&mut short, 4, 2, 4, true, false);
            deint.process_rgba8(&mut short, usize::MAX, 4, 1, true, false);
        }
        assert_eq!(short, [1, 2, 3]);

        // Resolution switch mid-stream (4x4 -> 6x4) re-initializes history cleanly.
        deint.set_mode(DeinterlaceMode::Weave);
        let mut f_small = vec![100u8; 4 * 4 * 4];
        deint.process_rgba8(&mut f_small, 4, 4, 1, true, false);
        let mut f_wide = vec![200u8; 6 * 4 * 4];
        deint.process_rgba8(&mut f_wide, 6, 4, 1, true, true);
        assert!(f_wide.iter().all(|&b| b == 200));
    }
}
