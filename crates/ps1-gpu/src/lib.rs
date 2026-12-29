//! PlayStation GPU: 1 MiB VRAM (1024x512x16-bit), GP0/GP1 command processor,
//! GPUSTAT, VRAM blits, display readout, and exact 1x software rasterizer.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Graphics
//! Processing Unit (GPU).
#![forbid(unsafe_code)]

pub mod backend;
mod raster;

pub use backend::{
    ColorPrecision, DisplayDownsample, DisplayInfo, GpuBackend, GpuDrawCmd, PgxpVert,
    PostDeinterlaceMode, PostNtscMode, RenderConfig, TexFilter,
};
pub use raster::{TexParams, Vertex, div_by_area_exact, edge_bias_i32, edge_i32};
use raster::{
    sign_extend_11, tc24_apply_mask, tc24_mask_set, tc24_to_rgb24, tc24_to_rgba, unpack_rgb,
};

/// VRAM width in 16-bit pixels.
pub const VRAM_WIDTH: usize = 1024;

/// VRAM height in scanlines.
pub const VRAM_HEIGHT: usize = 512;

/// Total VRAM size in 16-bit halfwords (`512 * 1024 = 524_288`, 1 MiB).
pub const VRAM_HALFWORD_COUNT: usize = VRAM_WIDTH * VRAM_HEIGHT;

/// Convert a 15-bit `RGB555` halfword into packed little-endian `RGBA8888`.
#[inline(always)]
const fn rgb555_to_rgba(px: u16) -> [u8; 4] {
    let px = px as u32;
    let r5 = px & 0x1F;
    let g5 = (px >> 5) & 0x1F;
    let b5 = (px >> 10) & 0x1F;
    let r = (r5 << 3) | (r5 >> 2);
    let g = (g5 << 3) | (g5 >> 2);
    let b = (b5 << 3) | (b5 >> 2);
    (r | (g << 8) | (b << 16) | 0xFF00_0000).to_le_bytes()
}

/// Convert a slice of 15-bit `RGB555` halfwords into `RGBA8888` pixels using
/// pure `u32` bit replication so LLVM emits contiguous SIMD loads/stores without
/// a 128 KiB lookup table.
#[inline]
fn convert_rgb555_row_to_rgba(src: &[u16], dst: &mut [[u8; 4]]) {
    for (&px_u16, out_px) in src.iter().zip(dst.iter_mut()) {
        *out_px = rgb555_to_rgba(px_u16);
    }
}

/// Convert a 15-bit `RGB555` halfword into `RGB888`.
#[inline(always)]
const fn rgb555_to_rgb24(px: u16) -> [u8; 3] {
    let r5 = (px & 0x1F) as u8;
    let g5 = ((px >> 5) & 0x1F) as u8;
    let b5 = ((px >> 10) & 0x1F) as u8;
    [(r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2)]
}

/// Active GP0 receive state.
#[derive(Clone, Debug)]
enum Gp0Mode {
    /// Collecting fixed-length GP0 command words.
    Command,
    /// Streaming CPU-to-VRAM halfword pairs (`GP0(A0h)`).
    CpuToVram {
        dst_x: usize,
        dst_y: usize,
        width: usize,
        height: usize,
        cur_x: usize,
        cur_y: usize,
    },
    /// Streaming variable-length polyline vertices (`GP0(48h..=5Fh)`).
    Polyline {
        gouraud: bool,
        semi_trans: bool,
        verts_seen: u8,
        expecting_color: bool,
        pending_color: (i32, i32, i32),
        prev: Vertex,
    },
}

/// Active VRAM-to-CPU read state (`GP0(C0h)`).
#[derive(Clone, Copy, Debug, Default)]
struct VramRead {
    active: bool,
    src_x: usize,
    src_y: usize,
    width: usize,
    height: usize,
    cur_x: usize,
    cur_y: usize,
}

/// PlayStation GPU state.
pub struct Gpu {
    pub(crate) vram: Box<[u16; VRAM_HALFWORD_COUNT]>,
    gpuread: u32,
    irq_flag: bool,
    irq_edge: bool,

    // GP0 packet collection buffer (fixed-size, zero allocation).
    cmd_buf: [u32; 16],
    cmd_len: usize,
    cmd_expected: usize,
    mode: Gp0Mode,
    vram_read: VramRead,

    // GP0(E1h) Draw Mode attributes.
    tpage_x: u8,
    tpage_y: u8,
    pub(crate) semi_trans_mode: u8,
    tex_depth: u8,
    pub(crate) dither: bool,
    draw_to_display: bool,
    tpage_y2: bool,
    pub(crate) tex_rect_x_flip: bool,
    pub(crate) tex_rect_y_flip: bool,

    // GP0(E2h) Texture Window.
    pub(crate) texwin_mask_x: u8,
    pub(crate) texwin_mask_y: u8,
    pub(crate) texwin_off_x: u8,
    pub(crate) texwin_off_y: u8,

    // GP0(E3h..E5h) Drawing Area and Offset.
    pub(crate) draw_area_x1: i32,
    pub(crate) draw_area_y1: i32,
    pub(crate) draw_area_x2: i32,
    pub(crate) draw_area_y2: i32,
    draw_offset_x: i32,
    draw_offset_y: i32,

    // GP0(E6h) Mask Bit Setting.
    pub(crate) set_mask_bit: bool,
    pub(crate) check_mask_bit: bool,

    // GP1 Display Control state.
    display_disabled: bool,
    dma_direction: u8,
    allow_tex_disable: bool,
    display_vram_x: u16,
    display_vram_y: u16,
    display_horiz_x1: u16,
    display_horiz_x2: u16,
    display_vert_y1: u16,
    display_vert_y2: u16,
    hres1: u8,
    hres2: bool,
    vres_480: bool,
    pal_mode: bool,
    rgb24_display: bool,
    interlace: bool,
    reverse_flag: bool,

    // Scanline/field status for GPUSTAT bit 31 and bit 13.
    odd_line: bool,
    interlace_field: bool,
    // Non-serialized progressive scanline parity (`!in_vblank && (scanline & 1) != 0`)
    // and host force-progressive override (extra plug point; default false).
    progressive_odd_line: bool,
    force_progressive: bool,

    // Optional hardware rasterization backend (not serialized; zero cost when None).
    backend: Option<Box<dyn GpuBackend>>,
    /// Staging buffer for split `GP0(A0h)` CPU-to-VRAM uploads when a backend is attached.
    upload_buf: Vec<u8>,
    /// Starting halfword offset within the active `CpuToVram` rect corresponding to `upload_buf[0]`.
    upload_start_half: usize,
    /// `true` when the backend has queued commands not yet synced into `self.vram`.
    vram_dirty: bool,
    /// Runtime rendering configuration (shared by software and hardware paths).
    pub(crate) render_config: RenderConfig,
    /// Optional 24-bit shadow VRAM allocated ONLY when software `TrueColor24Bit` is active.
    ///
    /// Bit 31 == `0`: legacy RGB555 (`bits 0..14 = RGB555`, `bit 15 = mask_bit`).
    /// Bit 31 == `1`: True Color RGB888 (`bits 0..7 = R8`, `bits 8..15 = G8`,
    /// `bits 16..23 = B8`, `bit 24 = mask_bit`).
    pub(crate) tc_vram: Option<Box<[u32; VRAM_HALFWORD_COUNT]>>,
    /// Optional per-word PGXP vertex sideband collected alongside `cmd_buf` (not serialized).
    cmd_pgxp: [PgxpVert; 16],
    /// `true` when the active GP0 packet received at least one valid PGXP vertex.
    cmd_has_pgxp: bool,
}

impl Clone for Gpu {
    fn clone(&self) -> Self {
        Self {
            vram: self.vram.clone(),
            gpuread: self.gpuread,
            irq_flag: self.irq_flag,
            irq_edge: self.irq_edge,
            cmd_buf: self.cmd_buf,
            cmd_len: self.cmd_len,
            cmd_expected: self.cmd_expected,
            mode: self.mode.clone(),
            vram_read: self.vram_read,
            tpage_x: self.tpage_x,
            tpage_y: self.tpage_y,
            semi_trans_mode: self.semi_trans_mode,
            tex_depth: self.tex_depth,
            dither: self.dither,
            draw_to_display: self.draw_to_display,
            tpage_y2: self.tpage_y2,
            tex_rect_x_flip: self.tex_rect_x_flip,
            tex_rect_y_flip: self.tex_rect_y_flip,
            texwin_mask_x: self.texwin_mask_x,
            texwin_mask_y: self.texwin_mask_y,
            texwin_off_x: self.texwin_off_x,
            texwin_off_y: self.texwin_off_y,
            draw_area_x1: self.draw_area_x1,
            draw_area_y1: self.draw_area_y1,
            draw_area_x2: self.draw_area_x2,
            draw_area_y2: self.draw_area_y2,
            draw_offset_x: self.draw_offset_x,
            draw_offset_y: self.draw_offset_y,
            set_mask_bit: self.set_mask_bit,
            check_mask_bit: self.check_mask_bit,
            display_disabled: self.display_disabled,
            dma_direction: self.dma_direction,
            allow_tex_disable: self.allow_tex_disable,
            display_vram_x: self.display_vram_x,
            display_vram_y: self.display_vram_y,
            display_horiz_x1: self.display_horiz_x1,
            display_horiz_x2: self.display_horiz_x2,
            display_vert_y1: self.display_vert_y1,
            display_vert_y2: self.display_vert_y2,
            hres1: self.hres1,
            hres2: self.hres2,
            vres_480: self.vres_480,
            pal_mode: self.pal_mode,
            rgb24_display: self.rgb24_display,
            interlace: self.interlace,
            reverse_flag: self.reverse_flag,
            odd_line: self.odd_line,
            interlace_field: self.interlace_field,
            progressive_odd_line: self.progressive_odd_line,
            force_progressive: self.force_progressive,
            backend: None,
            upload_buf: Vec::new(),
            upload_start_half: 0,
            vram_dirty: false,
            render_config: self.render_config,
            tc_vram: self.tc_vram.clone(),
            cmd_pgxp: [PgxpVert::default(); 16],
            cmd_has_pgxp: false,
        }
    }
}

impl forge_state::Stateful for Gp0Mode {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Command => 0u8,
            Self::CpuToVram { .. } => 1,
            Self::Polyline { .. } => 3,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Command,
                1 => {
                    Self::CpuToVram { dst_x: 0, dst_y: 0, width: 0, height: 0, cur_x: 0, cur_y: 0 }
                }
                2 | 3 => Self::Polyline {
                    gouraud: false,
                    semi_trans: false,
                    verts_seen: 0,
                    expecting_color: false,
                    pending_color: (0, 0, 0),
                    prev: Vertex::default(),
                },
                _ => {
                    io.fail("invalid GPU GP0 mode");
                    return;
                }
            };
        }
        match self {
            Self::Command => {}
            Self::CpuToVram { dst_x, dst_y, width, height, cur_x, cur_y } => {
                io.io(dst_x);
                io.io(dst_y);
                io.io(width);
                io.io(height);
                io.io(cur_x);
                io.io(cur_y);
            }
            Self::Polyline {
                gouraud,
                semi_trans,
                verts_seen,
                expecting_color,
                pending_color,
                prev,
            } => {
                io.io(gouraud);
                io.io(semi_trans);
                if tag == 2 {
                    let mut has_prev = *verts_seen > 0;
                    io.io(&mut has_prev);
                    if io.loading() {
                        *verts_seen = if has_prev { 2 } else { 0 };
                    }
                } else {
                    io.io(verts_seen);
                }
                io.io(expecting_color);
                io.io(pending_color);
                io.io(prev);
            }
        }
    }
}

forge_state::state_struct!(VramRead { active, src_x, src_y, width, height, cur_x, cur_y });

impl forge_state::Stateful for Gpu {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        if !io.loading() {
            self.sync_vram();
        }
        io.io(&mut self.vram);
        io.io(&mut self.gpuread);
        io.io(&mut self.irq_flag);
        io.io(&mut self.irq_edge);
        io.io(&mut self.cmd_buf);
        io.io(&mut self.cmd_len);
        io.io(&mut self.cmd_expected);
        io.io(&mut self.mode);
        io.io(&mut self.vram_read);
        io.io(&mut self.tpage_x);
        io.io(&mut self.tpage_y);
        io.io(&mut self.semi_trans_mode);
        io.io(&mut self.tex_depth);
        io.io(&mut self.dither);
        io.io(&mut self.draw_to_display);
        io.io(&mut self.tpage_y2);
        io.io(&mut self.tex_rect_x_flip);
        io.io(&mut self.tex_rect_y_flip);
        io.io(&mut self.texwin_mask_x);
        io.io(&mut self.texwin_mask_y);
        io.io(&mut self.texwin_off_x);
        io.io(&mut self.texwin_off_y);
        io.io(&mut self.draw_area_x1);
        io.io(&mut self.draw_area_y1);
        io.io(&mut self.draw_area_x2);
        io.io(&mut self.draw_area_y2);
        io.io(&mut self.draw_offset_x);
        io.io(&mut self.draw_offset_y);
        io.io(&mut self.set_mask_bit);
        io.io(&mut self.check_mask_bit);
        io.io(&mut self.display_disabled);
        io.io(&mut self.dma_direction);
        io.io(&mut self.allow_tex_disable);
        io.io(&mut self.display_vram_x);
        io.io(&mut self.display_vram_y);
        io.io(&mut self.display_horiz_x1);
        io.io(&mut self.display_horiz_x2);
        io.io(&mut self.display_vert_y1);
        io.io(&mut self.display_vert_y2);
        io.io(&mut self.hres1);
        io.io(&mut self.hres2);
        io.io(&mut self.vres_480);
        io.io(&mut self.pal_mode);
        io.io(&mut self.rgb24_display);
        io.io(&mut self.interlace);
        io.io(&mut self.reverse_flag);
        io.io(&mut self.odd_line);
        io.io(&mut self.interlace_field);
        if io.loading() {
            self.upload_buf.clear();
            self.upload_start_half = self.current_upload_cursor_half();
            self.vram_dirty = false;
            self.cmd_has_pgxp = false;
            if let Some(backend) = self.backend.as_mut() {
                backend.upload_full_vram(&self.vram);
            } else {
                self.sync_tc_vram_from_1x();
            }
        }
    }
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpu {
    /// Allocate and reset GPU state with zeroed 1 MiB VRAM.
    pub fn new() -> Self {
        let mut gpu = Self {
            vram: vec![0u16; VRAM_HALFWORD_COUNT]
                .into_boxed_slice()
                .try_into()
                .expect("exact VRAM size"),
            gpuread: 0,
            irq_flag: false,
            irq_edge: false,
            cmd_buf: [0; 16],
            cmd_len: 0,
            cmd_expected: 0,
            mode: Gp0Mode::Command,
            vram_read: VramRead::default(),
            tpage_x: 0,
            tpage_y: 0,
            semi_trans_mode: 0,
            tex_depth: 0,
            dither: false,
            draw_to_display: false,
            tpage_y2: false,
            tex_rect_x_flip: false,
            tex_rect_y_flip: false,
            texwin_mask_x: 0,
            texwin_mask_y: 0,
            texwin_off_x: 0,
            texwin_off_y: 0,
            draw_area_x1: 0,
            draw_area_y1: 0,
            draw_area_x2: 0,
            draw_area_y2: 0,
            draw_offset_x: 0,
            draw_offset_y: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            display_disabled: true,
            dma_direction: 0,
            allow_tex_disable: false,
            display_vram_x: 0,
            display_vram_y: 0,
            display_horiz_x1: 0x200,
            display_horiz_x2: 0x200 + 256 * 10,
            display_vert_y1: 0x010,
            display_vert_y2: 0x010 + 240,
            hres1: 0,
            hres2: false,
            vres_480: false,
            pal_mode: false,
            rgb24_display: false,
            interlace: false,
            reverse_flag: false,
            odd_line: false,
            interlace_field: true,
            progressive_odd_line: false,
            force_progressive: false,
            backend: None,
            upload_buf: Vec::new(),
            upload_start_half: 0,
            vram_dirty: false,
            render_config: RenderConfig::default(),
            tc_vram: None,
            cmd_pgxp: [PgxpVert::default(); 16],
            cmd_has_pgxp: false,
        };
        gpu.soft_reset();
        gpu
    }

    /// Allocate or release the software 24-bit shadow buffer according to active backend and config.
    fn update_tc_vram_allocation(&mut self) {
        let need_tc = self.backend.is_none()
            && self.render_config.color_precision == ColorPrecision::TrueColor24Bit;
        if need_tc {
            if self.tc_vram.is_none() {
                let mut buf: Box<[u32; VRAM_HALFWORD_COUNT]> = vec![0u32; VRAM_HALFWORD_COUNT]
                    .into_boxed_slice()
                    .try_into()
                    .expect("exact VRAM size");
                for (dst, &src) in buf.iter_mut().zip(self.vram.iter()) {
                    *dst = u32::from(src);
                }
                self.tc_vram = Some(buf);
            }
        } else {
            self.tc_vram = None;
        }
    }

    /// Re-populate the software 24-bit shadow buffer from canonical 1x `self.vram` when allocated.
    fn sync_tc_vram_from_1x(&mut self) {
        if let Some(tc) = self.tc_vram.as_deref_mut() {
            for (dst, &src) in tc.iter_mut().zip(self.vram.iter()) {
                *dst = u32::from(src);
            }
        }
    }

    /// Attach or detach a hardware [`GpuBackend`].
    ///
    /// Detaching synchronizes the outgoing backend's canonical 1x VRAM back to CPU
    /// first, and attaching uploads the current 1 MiB VRAM to the new backend so live
    /// backend switching preserves every pixel.
    pub fn set_backend(&mut self, backend: Option<Box<dyn GpuBackend>>) {
        self.sync_vram();
        self.backend = backend;
        self.upload_buf.clear();
        self.upload_start_half = self.current_upload_cursor_half();
        self.vram_dirty = false;
        if let Some(b) = self.backend.as_mut() {
            self.render_config = b.config();
            b.upload_full_vram(&self.vram);
        }
        self.update_tc_vram_allocation();
    }

    /// Returns `true` when an external hardware backend is attached.
    #[inline]
    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    /// Mutable access to the attached hardware backend, if any.
    #[inline]
    pub fn backend_mut(&mut self) -> Option<&mut (dyn GpuBackend + 'static)> {
        match self.backend.as_mut() {
            Some(b) => Some(&mut **b),
            None => None,
        }
    }

    /// Update runtime rendering configuration on the attached backend and software rasterizer.
    pub fn set_render_config(&mut self, config: RenderConfig) {
        self.render_config = config;
        if let Some(b) = self.backend.as_mut() {
            b.set_config(config);
        }
        self.update_tc_vram_allocation();
    }

    /// Current runtime rendering configuration.
    pub fn render_config(&self) -> RenderConfig {
        self.backend.as_ref().map_or(self.render_config, |b| b.config())
    }

    /// Enable or disable forced progressive presentation (extra plug point; default `false`).
    ///
    /// When `true`, interlaced field alternation is suppressed at the GPU status and display
    /// readout boundary while preserving full 480-line display height, so 480i games render and
    /// present progressive frames cleanly without field bounce. Setting back to `false` restores
    /// stock hardware state immediately.
    #[inline]
    pub fn set_force_progressive(&mut self, force: bool) {
        self.force_progressive = force;
    }

    /// Returns `true` when forced progressive presentation is enabled.
    #[inline]
    #[must_use]
    pub const fn force_progressive(&self) -> bool {
        self.force_progressive
    }

    /// Effective display top-left Y origin in 1x VRAM scanlines, even-aligning 480i field
    /// offsets when forced progressive presentation is active.
    #[inline]
    const fn effective_display_vram_y(&self) -> u16 {
        if self.force_progressive && self.interlace && self.vres_480 {
            self.display_vram_y & !1
        } else {
            self.display_vram_y
        }
    }

    /// Snapshot of GP1 display state for presentation.
    #[inline]
    pub const fn display_info(&self) -> DisplayInfo {
        let (width, height) = self.display_resolution();
        DisplayInfo {
            disabled: self.display_disabled,
            rgb24: self.rgb24_display,
            vram_x: self.display_vram_x,
            vram_y: self.effective_display_vram_y(),
            width,
            height,
            interlace: self.interlace && !self.force_progressive,
            vres_480: self.vres_480,
            interlace_field: if self.force_progressive { true } else { self.interlace_field },
        }
    }

    /// Output display resolution `(width, height)` in pixels, accounting for backend scale.
    #[inline]
    pub fn output_resolution(&self) -> (usize, usize) {
        let info = self.display_info();
        match self.backend.as_ref() {
            Some(b) => b.output_resolution(info),
            None => (info.width, info.height),
        }
    }

    /// Halfword cursor within the active `CpuToVram` transfer (`0` when not uploading).
    #[inline]
    fn current_upload_cursor_half(&self) -> usize {
        match self.mode {
            Gp0Mode::CpuToVram { width, cur_x, cur_y, .. } => cur_y * width + cur_x,
            _ => 0,
        }
    }

    /// Upload a contiguous slice of halfwords starting at `start_half` within a `width`-wide
    /// `GP0(A0h)` rectangle to the attached backend, splitting partial leading/trailing rows.
    #[allow(clippy::too_many_arguments)]
    fn upload_span_to_backend(
        backend: &mut dyn GpuBackend,
        dst_x: usize,
        dst_y: usize,
        width: usize,
        start_half: usize,
        set_mask_bit: bool,
        check_mask_bit: bool,
        bytes: &[u8],
    ) {
        if width == 0 || bytes.len() < 2 {
            return;
        }
        let mut offset_halfs = start_half;
        let mut byte_pos = 0usize;
        let mut rem_halfs = bytes.len() / 2;
        while rem_halfs > 0 {
            let rx = offset_halfs % width;
            let ry = offset_halfs / width;
            let vy = (dst_y + ry) & (VRAM_HEIGHT - 1);
            if rx != 0 {
                let n = (width - rx).min(rem_halfs);
                let vx = (dst_x + rx) & (VRAM_WIDTH - 1);
                backend.upload_rect_bytes(
                    vx as u16,
                    vy as u16,
                    n as u16,
                    1,
                    set_mask_bit,
                    check_mask_bit,
                    &bytes[byte_pos..byte_pos + n * 2],
                );
                byte_pos += n * 2;
                offset_halfs += n;
                rem_halfs -= n;
            } else if rem_halfs >= width {
                let full_rows = rem_halfs / width;
                let n = full_rows * width;
                backend.upload_rect_bytes(
                    dst_x as u16,
                    vy as u16,
                    width as u16,
                    full_rows as u16,
                    set_mask_bit,
                    check_mask_bit,
                    &bytes[byte_pos..byte_pos + n * 2],
                );
                byte_pos += n * 2;
                offset_halfs += n;
                rem_halfs -= n;
            } else {
                let n = rem_halfs;
                backend.upload_rect_bytes(
                    dst_x as u16,
                    vy as u16,
                    n as u16,
                    1,
                    set_mask_bit,
                    check_mask_bit,
                    &bytes[byte_pos..byte_pos + n * 2],
                );
                byte_pos += n * 2;
                offset_halfs += n;
                rem_halfs -= n;
            }
        }
    }

    /// Flush any partially buffered `GP0(A0h)` upload rows to the attached backend.
    fn flush_partial_upload(&mut self) {
        if self.upload_buf.is_empty() {
            return;
        }
        let Some(backend) = self.backend.as_mut() else {
            self.upload_buf.clear();
            return;
        };
        if let Gp0Mode::CpuToVram { dst_x, dst_y, width, .. } = self.mode {
            let count_halfs = self.upload_buf.len() / 2;
            Self::upload_span_to_backend(
                &mut **backend,
                dst_x,
                dst_y,
                width,
                self.upload_start_half,
                self.set_mask_bit,
                self.check_mask_bit,
                &self.upload_buf[..count_halfs * 2],
            );
            self.upload_start_half += count_halfs;
            self.vram_dirty = true;
        }
        self.upload_buf.clear();
    }

    /// Replace canonical 1x VRAM directly (used by shadow-replay [`GpuBackend`] implementations).
    pub fn load_vram_1x(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
        self.vram.copy_from_slice(vram);
    }

    /// Copy canonical 1x VRAM out into `dst` (used by shadow-replay [`GpuBackend`] implementations).
    pub fn copy_vram_1x_to(&self, dst: &mut [u16; VRAM_HALFWORD_COUNT]) {
        dst.copy_from_slice(&self.vram[..]);
    }

    /// Replay one `GP0(A0h)` rectangular upload onto canonical 1x VRAM (no backend attached).
    #[allow(clippy::too_many_arguments)]
    pub fn replay_upload_rect_1x(
        &mut self,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        set_mask_bit: bool,
        check_mask_bit: bool,
        bytes: &[u8],
    ) {
        let mask = if set_mask_bit { 0x8000u16 } else { 0 };
        let wu = usize::from(w);
        let hu = usize::from(h);
        let mut pairs = bytes.as_chunks::<2>().0.iter();
        for dy in 0..hu {
            let y = (usize::from(dst_y) + dy) & (VRAM_HEIGHT - 1);
            let row = y * VRAM_WIDTH;
            for dx in 0..wu {
                let Some(&pair) = pairs.next() else {
                    return;
                };
                let x = (usize::from(dst_x) + dx) & (VRAM_WIDTH - 1);
                let idx = row + x;
                if !check_mask_bit || (self.vram[idx] & 0x8000) == 0 {
                    self.vram[idx] = u16::from_le_bytes(pair) | mask;
                }
            }
        }
    }

    /// Replay one [`GpuDrawCmd`] onto canonical 1x VRAM using the exact 1x software rasterizer.
    pub fn replay_draw_cmd_1x(&mut self, cmd: &GpuDrawCmd) {
        match *cmd {
            GpuDrawCmd::QuickFill { x, y, w, h, color15 } => {
                let fill = color15 & 0x7FFF;
                for dy in 0..usize::from(h) {
                    let row = ((usize::from(y) + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    for dx in 0..usize::from(w) {
                        let col = (usize::from(x) + dx) & (VRAM_WIDTH - 1);
                        self.vram[row + col] = fill;
                    }
                }
            }
            GpuDrawCmd::Triangle {
                v,
                gouraud,
                textured,
                raw_tex,
                semi_trans,
                dither,
                semi_trans_mode,
                set_mask_bit,
                check_mask_bit,
                draw_area,
                tex,
                ..
            } => {
                self.dither = dither;
                self.semi_trans_mode = semi_trans_mode;
                self.set_mask_bit = set_mask_bit;
                self.check_mask_bit = check_mask_bit;
                self.draw_area_x1 = draw_area[0];
                self.draw_area_y1 = draw_area[1];
                self.draw_area_x2 = draw_area[2];
                self.draw_area_y2 = draw_area[3];
                self.draw_triangle(v[0], v[1], v[2], gouraud, textured, raw_tex, semi_trans, &tex);
            }
            GpuDrawCmd::Line {
                v0,
                v1,
                gouraud,
                semi_trans,
                dither,
                semi_trans_mode,
                set_mask_bit,
                check_mask_bit,
                draw_area,
            } => {
                self.dither = dither;
                self.semi_trans_mode = semi_trans_mode;
                self.set_mask_bit = set_mask_bit;
                self.check_mask_bit = check_mask_bit;
                self.draw_area_x1 = draw_area[0];
                self.draw_area_y1 = draw_area[1];
                self.draw_area_x2 = draw_area[2];
                self.draw_area_y2 = draw_area[3];
                self.draw_line(v0, v1, gouraud, semi_trans);
            }
            GpuDrawCmd::Rect {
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
                tex_x_flip,
                tex_y_flip,
                semi_trans_mode,
                set_mask_bit,
                check_mask_bit,
                draw_area,
                tex,
            } => {
                self.tex_rect_x_flip = tex_x_flip;
                self.tex_rect_y_flip = tex_y_flip;
                self.semi_trans_mode = semi_trans_mode;
                self.set_mask_bit = set_mask_bit;
                self.check_mask_bit = check_mask_bit;
                self.draw_area_x1 = draw_area[0];
                self.draw_area_y1 = draw_area[1];
                self.draw_area_x2 = draw_area[2];
                self.draw_area_y2 = draw_area[3];
                self.draw_rect(
                    x0,
                    y0,
                    w,
                    h,
                    i32::from(r),
                    i32::from(g),
                    i32::from(b),
                    u0,
                    v0,
                    textured,
                    raw_tex,
                    semi_trans,
                    &tex,
                );
            }
            GpuDrawCmd::VramCopy {
                src_x,
                src_y,
                dst_x,
                dst_y,
                w,
                h,
                set_mask_bit,
                check_mask_bit,
            } => {
                let mask = if set_mask_bit { 0x8000u16 } else { 0 };
                for dy in 0..usize::from(h) {
                    let sy = ((usize::from(src_y) + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let ty = ((usize::from(dst_y) + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    for dx in 0..usize::from(w) {
                        let sx = (usize::from(src_x) + dx) & (VRAM_WIDTH - 1);
                        let tx = (usize::from(dst_x) + dx) & (VRAM_WIDTH - 1);
                        let pixel = self.vram[sy + sx];
                        let dst_idx = ty + tx;
                        if !check_mask_bit || (self.vram[dst_idx] & 0x8000) == 0 {
                            self.vram[dst_idx] = pixel | mask;
                        }
                    }
                }
            }
        }
    }

    /// Synchronize canonical 1x VRAM from the attached backend into `self.vram`.
    ///
    /// No-op when running on the software rasterizer or when no backend commands have run.
    pub fn sync_vram(&mut self) {
        if self.backend.is_none() {
            return;
        }
        self.flush_partial_upload();
        if self.vram_dirty
            && let Some(backend) = self.backend.as_mut()
        {
            backend.sync_vram_to_cpu(&mut self.vram);
            self.vram_dirty = false;
        }
    }

    /// Hard reset GPU registers and clear VRAM.
    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.gpuread = 0;
        self.odd_line = false;
        self.interlace_field = true;
        self.progressive_odd_line = false;
        self.allow_tex_disable = false;
        self.upload_buf.clear();
        self.upload_start_half = 0;
        self.vram_dirty = false;
        self.soft_reset();
        if let Some(backend) = self.backend.as_mut() {
            backend.upload_full_vram(&self.vram);
        } else if let Some(tc) = self.tc_vram.as_deref_mut() {
            tc.fill(0);
        }
    }

    /// Soft reset (`GP1(00h)`): resets registers and FIFO while preserving VRAM contents.
    pub fn soft_reset(&mut self) {
        self.flush_partial_upload();
        self.upload_start_half = 0;
        self.irq_flag = false;
        self.irq_edge = false;
        self.cmd_len = 0;
        self.cmd_expected = 0;
        self.cmd_has_pgxp = false;
        self.mode = Gp0Mode::Command;
        self.vram_read.active = false;
        self.tpage_x = 0;
        self.tpage_y = 0;
        self.semi_trans_mode = 0;
        self.tex_depth = 0;
        self.dither = false;
        self.draw_to_display = false;
        self.tpage_y2 = false;
        self.tex_rect_x_flip = false;
        self.tex_rect_y_flip = false;
        self.texwin_mask_x = 0;
        self.texwin_mask_y = 0;
        self.texwin_off_x = 0;
        self.texwin_off_y = 0;
        self.draw_area_x1 = 0;
        self.draw_area_y1 = 0;
        self.draw_area_x2 = 0;
        self.draw_area_y2 = 0;
        self.draw_offset_x = 0;
        self.draw_offset_y = 0;
        self.set_mask_bit = false;
        self.check_mask_bit = false;
        self.display_disabled = true;
        self.dma_direction = 0;
        self.display_vram_x = 0;
        self.display_vram_y = 0;
        self.display_horiz_x1 = 0x200;
        self.display_horiz_x2 = 0x200 + 256 * 10;
        self.display_vert_y1 = 0x010;
        self.display_vert_y2 = 0x010 + 240;
        self.hres1 = 0;
        self.hres2 = false;
        self.vres_480 = false;
        self.pal_mode = false;
        self.rgb24_display = false;
        self.interlace = false;
        self.reverse_flag = false;
        self.odd_line = false;
        self.interlace_field = true;
        self.progressive_odd_line = false;
    }

    /// Update GPU odd/even scanline status for `GPUSTAT` bit 31 and interlace field bit 13.
    #[inline]
    pub fn set_scanline_status(&mut self, scanline: u32, in_vblank: bool, vblank_start: bool) {
        if vblank_start {
            if self.interlace {
                self.interlace_field = !self.interlace_field;
            } else {
                self.interlace_field = true;
            }
        }
        self.progressive_odd_line = !in_vblank && (scanline & 1) != 0;
        if self.vres_480 && self.interlace {
            // In 480i interlaced mode, GPUSTAT.31 tracks the active field parity
            // (0 = even, 1 = odd), toggling cleanly at VBlank start.
            self.odd_line = self.interlace_field;
        } else {
            self.odd_line = self.progressive_odd_line;
        }
    }

    /// Active horizontal dotclock divider (`4`, `5`, `7`, `8`, or `10`) for Timer 0.
    #[inline]
    pub const fn dotclock_div(&self) -> u64 {
        if self.hres2 {
            7
        } else {
            match self.hres1 & 3 {
                0 => 10, // 256px
                1 => 8,  // 320px
                2 => 5,  // 512px
                _ => 4,  // 640px
            }
        }
    }

    /// Active display resolution `(width, height)` in pixels.
    #[inline]
    pub const fn display_resolution(&self) -> (usize, usize) {
        let width = if self.hres2 {
            368
        } else {
            match self.hres1 & 3 {
                0 => 256,
                1 => 320,
                2 => 512,
                _ => 640,
            }
        };
        let raw_lines = self.display_vert_y2.saturating_sub(self.display_vert_y1) as usize;
        let height = if self.vres_480 && self.interlace {
            if raw_lines >= 16 {
                let h = raw_lines * 2;
                if h > 512 { 512 } else { h }
            } else {
                480
            }
        } else if raw_lines >= 16 {
            if raw_lines > 288 { 288 } else { raw_lines }
        } else if self.pal_mode {
            256
        } else {
            240
        };
        (width, height)
    }

    /// Write a contiguous byte slice of little-endian 32-bit words to `GP0` (`0x1F80_1810`),
    /// e.g. from DMA2.
    ///
    /// Bit-identical to calling `write_gp0` for each word in order, while eliminating
    /// per-word mode dispatch and state writebacks on `CpuToVram` uploads and linked-list packets.
    pub fn write_gp0_bytes(&mut self, bytes: &[u8]) {
        let words = bytes.as_chunks::<4>().0;
        let mut i = 0usize;
        while i < words.len() {
            match &mut self.mode {
                Gp0Mode::CpuToVram { dst_x, dst_y, width, height, cur_x, cur_y } => {
                    let d_x = *dst_x;
                    let d_y = *dst_y;
                    let w = *width;
                    let h = *height;
                    let mut cx = *cur_x;
                    let mut cy = *cur_y;
                    if self.backend.is_some() {
                        let total_halfs = w * h;
                        let total_bytes = total_halfs * 2;
                        let total_words = total_halfs.div_ceil(2);
                        // Zero-copy fast path: entire GP0(A0h) rectangle arrived in this DMA2 slice.
                        if self.upload_start_half == 0
                            && self.upload_buf.is_empty()
                            && words.len() - i >= total_words
                        {
                            let start = i * 4;
                            if let Some(backend) = self.backend.as_mut() {
                                backend.upload_rect_bytes(
                                    d_x as u16,
                                    d_y as u16,
                                    w as u16,
                                    h as u16,
                                    self.set_mask_bit,
                                    self.check_mask_bit,
                                    &bytes[start..start + total_bytes],
                                );
                                self.vram_dirty = true;
                            }
                            i += total_words;
                            self.mode = Gp0Mode::Command;
                            continue;
                        }
                        let done_halfs = self.upload_start_half + self.upload_buf.len() / 2;
                        let rem_bytes = total_halfs.saturating_sub(done_halfs) * 2;
                        let rem_words = rem_bytes.div_ceil(4);
                        let take_words = rem_words.min(words.len() - i);
                        let copy_bytes = (take_words * 4).min(rem_bytes);
                        let start = i * 4;
                        self.upload_buf.extend_from_slice(&bytes[start..start + copy_bytes]);
                        i += take_words;
                        let new_done_halfs = self.upload_start_half + self.upload_buf.len() / 2;
                        if new_done_halfs >= total_halfs {
                            let buf_bytes = total_halfs.saturating_sub(self.upload_start_half) * 2;
                            if let Some(backend) = self.backend.as_mut() {
                                Self::upload_span_to_backend(
                                    &mut **backend,
                                    d_x,
                                    d_y,
                                    w,
                                    self.upload_start_half,
                                    self.set_mask_bit,
                                    self.check_mask_bit,
                                    &self.upload_buf[..buf_bytes.min(self.upload_buf.len())],
                                );
                                self.vram_dirty = true;
                            }
                            self.upload_buf.clear();
                            self.upload_start_half = 0;
                            self.mode = Gp0Mode::Command;
                        } else {
                            *cur_x = new_done_halfs % w;
                            *cur_y = new_done_halfs / w;
                        }
                        continue;
                    }
                    let mask = if self.set_mask_bit { 0x8000 } else { 0 };
                    let check_mask = self.check_mask_bit;

                    if !check_mask
                        && d_x + w <= VRAM_WIDTH
                        && (w & 1) == 0
                        && (cx & 1) == 0
                        && self.tc_vram.is_none()
                    {
                        // Fast bulk scanline copy: even width/cursor, no X wrap, no mask check.
                        let mut done = false;
                        while i < words.len() {
                            let row_base = ((d_y + cy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH + d_x;
                            let pairs_in_row = (w - cx) >> 1;
                            let n = pairs_in_row.min(words.len() - i);
                            let dst_row = &mut self.vram[row_base + cx..row_base + cx + n * 2];
                            let src_words = &words[i..i + n];
                            if mask == 0 {
                                for (wb, pair) in
                                    src_words.iter().zip(dst_row.as_chunks_mut::<2>().0)
                                {
                                    pair[0] = u16::from_le_bytes([wb[0], wb[1]]);
                                    pair[1] = u16::from_le_bytes([wb[2], wb[3]]);
                                }
                            } else {
                                for (wb, pair) in
                                    src_words.iter().zip(dst_row.as_chunks_mut::<2>().0)
                                {
                                    pair[0] = u16::from_le_bytes([wb[0], wb[1]]) | mask;
                                    pair[1] = u16::from_le_bytes([wb[2], wb[3]]) | mask;
                                }
                            }
                            i += n;
                            cx += n * 2;
                            if cx >= w {
                                cx = 0;
                                cy += 1;
                                if cy >= h {
                                    done = true;
                                    break;
                                }
                            }
                        }
                        if done {
                            self.mode = Gp0Mode::Command;
                        } else {
                            *cur_x = cx;
                            *cur_y = cy;
                        }
                    } else {
                        self.write_gp0(u32::from_le_bytes(words[i]));
                        i += 1;
                    }
                }
                Gp0Mode::Command => {
                    let word = u32::from_le_bytes(words[i]);
                    i += 1;
                    if self.cmd_len == 0 {
                        self.start_gp0_command(word);
                    } else {
                        self.cmd_buf[self.cmd_len] = word;
                        self.cmd_len += 1;
                        if self.cmd_len >= self.cmd_expected {
                            self.cmd_len = 0;
                            self.cmd_expected = 0;
                            self.execute_gp0_packet();
                        }
                    }
                }
                Gp0Mode::Polyline { .. } => {
                    self.write_gp0(u32::from_le_bytes(words[i]));
                    i += 1;
                }
            }
        }
    }

    /// Number of 32-bit GP0 words remaining in an active `GP0(A0h)` CPU-to-VRAM upload,
    /// or `0` if the GPU is not currently in `CpuToVram` mode.
    #[inline]
    pub fn remaining_vram_upload_words(&self) -> usize {
        match self.mode {
            Gp0Mode::CpuToVram { width, height, cur_x, cur_y, .. } => {
                let total_halfs = width * height;
                let done_halfs = if self.backend.is_some() {
                    self.upload_start_half + self.upload_buf.len() / 2
                } else {
                    cur_y * width + cur_x
                };
                total_halfs.saturating_sub(done_halfs).div_ceil(2)
            }
            _ => 0,
        }
    }

    /// Write a 32-bit command or data word to `GP0` (`0x1F80_1810`) accompanied by an
    /// optional PGXP high-precision vertex (before GPU drawing offset is applied).
    ///
    /// Used when an external PGXP extra is active; normal GP0 writes continue through
    /// [`Gpu::write_gp0`] and [`Gpu::write_gp0_bytes`] with zero PGXP overhead.
    pub fn write_gp0_pgxp(&mut self, word: u32, pgxp: Option<PgxpVert>) {
        if !matches!(self.mode, Gp0Mode::Command) {
            self.write_gp0(word);
            return;
        }
        if self.cmd_len == 0 {
            self.cmd_has_pgxp = false;
            self.start_gp0_command(word);
            if self.cmd_len > 0 {
                self.cmd_pgxp[0] = PgxpVert::default();
            }
        } else {
            let slot = self.cmd_len;
            self.cmd_buf[slot] = word;
            if let Some(v) = pgxp
                && v.valid
            {
                if !self.cmd_has_pgxp {
                    self.cmd_pgxp[..slot].fill(PgxpVert::default());
                    self.cmd_has_pgxp = true;
                }
                self.cmd_pgxp[slot] = v;
            } else if self.cmd_has_pgxp {
                self.cmd_pgxp[slot] = PgxpVert::default();
            }
            self.cmd_len += 1;
            if self.cmd_len >= self.cmd_expected {
                self.cmd_len = 0;
                self.cmd_expected = 0;
                self.execute_gp0_packet();
                self.cmd_has_pgxp = false;
            }
        }
    }

    /// Write a 32-bit command or data word to `GP0` (`0x1F80_1810`).
    pub fn write_gp0(&mut self, word: u32) {
        match &mut self.mode {
            Gp0Mode::CpuToVram { dst_x, dst_y, width, height, cur_x, cur_y } => {
                let d_x = *dst_x;
                let d_y = *dst_y;
                let w = *width;
                let h = *height;
                let mut cx = *cur_x;
                let mut cy = *cur_y;
                if self.backend.is_some() {
                    let total_halfs = w * h;
                    let done_halfs = self.upload_start_half + self.upload_buf.len() / 2;
                    let wb = word.to_le_bytes();
                    let rem = total_halfs.saturating_sub(done_halfs) * 2;
                    self.upload_buf.extend_from_slice(&wb[..rem.min(4)]);
                    let new_done_halfs = self.upload_start_half + self.upload_buf.len() / 2;
                    if new_done_halfs >= total_halfs {
                        let buf_bytes = total_halfs.saturating_sub(self.upload_start_half) * 2;
                        if let Some(backend) = self.backend.as_mut() {
                            Self::upload_span_to_backend(
                                &mut **backend,
                                d_x,
                                d_y,
                                w,
                                self.upload_start_half,
                                self.set_mask_bit,
                                self.check_mask_bit,
                                &self.upload_buf[..buf_bytes.min(self.upload_buf.len())],
                            );
                            self.vram_dirty = true;
                        }
                        self.upload_buf.clear();
                        self.upload_start_half = 0;
                        self.mode = Gp0Mode::Command;
                    } else {
                        *cur_x = new_done_halfs % w;
                        *cur_y = new_done_halfs / w;
                    }
                    return;
                }
                let mask = if self.set_mask_bit { 0x8000 } else { 0 };
                let check_mask = self.check_mask_bit;
                // Fast path: two halfwords fit on the same scanline without X wrapping or mask check.
                if !check_mask
                    && cx + 2 <= w
                    && d_x + cx + 2 <= VRAM_WIDTH
                    && self.tc_vram.is_none()
                {
                    let row = ((d_y + cy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH + d_x + cx;
                    self.vram[row] = (word as u16) | mask;
                    self.vram[row + 1] = ((word >> 16) as u16) | mask;
                    cx += 2;
                    if cx >= w {
                        cx = 0;
                        cy += 1;
                        if cy >= h {
                            self.mode = Gp0Mode::Command;
                            return;
                        }
                    }
                    *cur_x = cx;
                    *cur_y = cy;
                    return;
                }
                for half in [word as u16, (word >> 16) as u16] {
                    let vx = (d_x + cx) & (VRAM_WIDTH - 1);
                    let vy = (d_y + cy) & (VRAM_HEIGHT - 1);
                    let idx = vy * VRAM_WIDTH + vx;
                    if !check_mask || (self.vram[idx] & 0x8000) == 0 {
                        let out = half | mask;
                        self.vram[idx] = out;
                        if let Some(tc) = self.tc_vram.as_deref_mut() {
                            tc[idx] = u32::from(out);
                        }
                    }
                    cx += 1;
                    if cx >= w {
                        cx = 0;
                        cy += 1;
                        if cy >= h {
                            self.mode = Gp0Mode::Command;
                            return;
                        }
                    }
                }
                *cur_x = cx;
                *cur_y = cy;
            }
            Gp0Mode::Polyline {
                gouraud,
                semi_trans,
                verts_seen,
                expecting_color,
                pending_color,
                prev,
            } => {
                let g = *gouraud;
                let st = *semi_trans;
                // PS1 polylines must consume at least 2 vertices (1 segment) before honoring
                // the (word & 0xF000_F000) == 0x5000_5000 terminator at the start of a vertex.
                let at_vertex_start = !g || *expecting_color;
                if *verts_seen >= 2 && at_vertex_start && (word & 0xF000_F000) == 0x5000_5000 {
                    self.mode = Gp0Mode::Command;
                    return;
                }
                if g && *expecting_color {
                    *pending_color = unpack_rgb(word);
                    *expecting_color = false;
                } else {
                    let color = *pending_color;
                    let v = Vertex {
                        x: sign_extend_11(word) + self.draw_offset_x,
                        y: sign_extend_11(word >> 16) + self.draw_offset_y,
                        r: color.0,
                        g: color.1,
                        b: color.2,
                        u: 0,
                        v: 0,
                    };
                    let prev_vert = if *verts_seen > 0 { Some(*prev) } else { None };
                    *prev = v;
                    *verts_seen = (*verts_seen).saturating_add(1).min(2);
                    *expecting_color = g;
                    if let Some(p) = prev_vert {
                        if let Some(backend) = self.backend.as_mut() {
                            backend.push_cmd(GpuDrawCmd::Line {
                                v0: p,
                                v1: v,
                                gouraud: g,
                                semi_trans: st,
                                dither: self.dither,
                                semi_trans_mode: self.semi_trans_mode,
                                set_mask_bit: self.set_mask_bit,
                                check_mask_bit: self.check_mask_bit,
                                draw_area: [
                                    self.draw_area_x1,
                                    self.draw_area_y1,
                                    self.draw_area_x2,
                                    self.draw_area_y2,
                                ],
                            });
                            self.vram_dirty = true;
                        } else {
                            self.draw_line(p, v, g, st);
                        }
                    }
                }
            }
            Gp0Mode::Command => {
                if self.cmd_len == 0 {
                    if self.cmd_has_pgxp {
                        self.cmd_has_pgxp = false;
                    }
                    self.start_gp0_command(word);
                } else {
                    if self.cmd_has_pgxp {
                        self.cmd_pgxp[self.cmd_len] = PgxpVert::default();
                    }
                    self.cmd_buf[self.cmd_len] = word;
                    self.cmd_len += 1;
                    if self.cmd_len >= self.cmd_expected {
                        self.cmd_len = 0;
                        self.cmd_expected = 0;
                        self.execute_gp0_packet();
                        self.cmd_has_pgxp = false;
                    }
                }
            }
        }
    }

    fn start_gp0_command(&mut self, word: u32) {
        let cmd = (word >> 24) as u8;
        let group = cmd >> 5;
        match group {
            // Misc commands (0x00..=0x1F)
            0 => match cmd {
                0x02 => {
                    self.cmd_buf[0] = word;
                    self.cmd_len = 1;
                    self.cmd_expected = 3;
                }
                0x1F if !self.irq_flag => {
                    self.irq_flag = true;
                    self.irq_edge = true;
                }
                // 0x00 NOP, 0x01 Clear Cache, mirrors -> immediate.
                _ => {}
            },
            // Polygons (0x20..=0x3F)
            1 => {
                let gouraud = (cmd & 0x10) != 0;
                let quad = (cmd & 0x08) != 0;
                let textured = (cmd & 0x04) != 0;
                let verts = if quad { 4 } else { 3 };
                let words_per_vert = 1 + usize::from(gouraud) + usize::from(textured);
                // First word already carries vertex 0's color.
                let total = 1 + verts * words_per_vert - usize::from(gouraud);
                self.cmd_buf[0] = word;
                self.cmd_len = 1;
                self.cmd_expected = total;
            }
            // Lines & Polylines (0x40..=0x5F)
            2 => {
                let gouraud = (cmd & 0x10) != 0;
                let polyline = (cmd & 0x08) != 0;
                let semi_trans = (cmd & 0x02) != 0;
                if polyline {
                    self.mode = Gp0Mode::Polyline {
                        gouraud,
                        semi_trans,
                        verts_seen: 0,
                        expecting_color: false,
                        pending_color: unpack_rgb(word),
                        prev: Vertex::default(),
                    };
                } else {
                    self.cmd_buf[0] = word;
                    self.cmd_len = 1;
                    self.cmd_expected = if gouraud { 4 } else { 3 };
                }
            }
            // Rectangles (0x60..=0x7F)
            3 => {
                let size_code = (cmd >> 3) & 3;
                let textured = (cmd & 0x04) != 0;
                let total = 2 + usize::from(textured) + usize::from(size_code == 0);
                self.cmd_buf[0] = word;
                self.cmd_len = 1;
                self.cmd_expected = total;
            }
            // VRAM-to-VRAM blit (0x80..=0x9F)
            4 => {
                self.cmd_buf[0] = word;
                self.cmd_len = 1;
                self.cmd_expected = 4;
            }
            // CPU-to-VRAM blit (0xA0..=0xBF) or VRAM-to-CPU blit (0xC0..=0xDF)
            5 | 6 => {
                self.cmd_buf[0] = word;
                self.cmd_len = 1;
                self.cmd_expected = 3;
            }
            // Environment commands (0xE0..=0xFF)
            _ => match cmd {
                0xE1 => {
                    self.tpage_x = (word & 0xF) as u8;
                    self.tpage_y = ((word >> 4) & 1) as u8;
                    self.semi_trans_mode = ((word >> 5) & 3) as u8;
                    self.tex_depth = ((word >> 7) & 3) as u8;
                    self.dither = (word & (1 << 9)) != 0;
                    self.draw_to_display = (word & (1 << 10)) != 0;
                    self.tpage_y2 = self.allow_tex_disable && (word & (1 << 11)) != 0;
                    self.tex_rect_x_flip = (word & (1 << 12)) != 0;
                    self.tex_rect_y_flip = (word & (1 << 13)) != 0;
                }
                0xE2 => {
                    self.texwin_mask_x = (word & 0x1F) as u8;
                    self.texwin_mask_y = ((word >> 5) & 0x1F) as u8;
                    self.texwin_off_x = ((word >> 10) & 0x1F) as u8;
                    self.texwin_off_y = ((word >> 15) & 0x1F) as u8;
                }
                0xE3 => {
                    self.draw_area_x1 = (word & 0x3FF) as i32;
                    self.draw_area_y1 = ((word >> 10) & 0x1FF) as i32;
                }
                0xE4 => {
                    self.draw_area_x2 = (word & 0x3FF) as i32;
                    self.draw_area_y2 = ((word >> 10) & 0x1FF) as i32;
                }
                0xE5 => {
                    self.draw_offset_x = sign_extend_11(word);
                    self.draw_offset_y = sign_extend_11(word >> 11);
                }
                0xE6 => {
                    self.set_mask_bit = (word & 1) != 0;
                    self.check_mask_bit = (word & 2) != 0;
                }
                _ => {}
            },
        }
    }

    fn execute_gp0_packet(&mut self) {
        let w0 = self.cmd_buf[0];
        let cmd = (w0 >> 24) as u8;
        match cmd >> 5 {
            // GP0(02h) Quick Rectangle Fill
            0 if cmd == 0x02 => {
                let (r, g, b) = unpack_rgb(w0);
                let fill = ((r >> 3) as u16) | (((g >> 3) as u16) << 5) | (((b >> 3) as u16) << 10);
                let w1 = self.cmd_buf[1];
                let w2 = self.cmd_buf[2];
                let x0 = (w1 & 0x3F0) as usize;
                let y0 = ((w1 >> 16) & 0x1FF) as usize;
                let w = (((w2 & 0x3FF) + 0xF) & !0xF) as usize;
                let h = ((w2 >> 16) & 0x1FF) as usize;
                if w == 0 || h == 0 {
                    return;
                }
                if let Some(backend) = self.backend.as_mut() {
                    backend.push_cmd(GpuDrawCmd::QuickFill {
                        x: x0 as u16,
                        y: y0 as u16,
                        w: w as u16,
                        h: h as u16,
                        color15: fill,
                    });
                    self.vram_dirty = true;
                    return;
                }
                if x0 + w <= VRAM_WIDTH {
                    for dy in 0..h {
                        let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        self.vram[row + x0..row + x0 + w].fill(fill);
                    }
                    if let Some(tc) = self.tc_vram.as_deref_mut() {
                        let fill32 = u32::from(fill);
                        for dy in 0..h {
                            let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                            tc[row + x0..row + x0 + w].fill(fill32);
                        }
                    }
                } else {
                    let first = VRAM_WIDTH - x0;
                    let second = w - first;
                    for dy in 0..h {
                        let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        self.vram[row + x0..row + VRAM_WIDTH].fill(fill);
                        self.vram[row..row + second].fill(fill);
                    }
                    if let Some(tc) = self.tc_vram.as_deref_mut() {
                        let fill32 = u32::from(fill);
                        for dy in 0..h {
                            let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                            tc[row + x0..row + VRAM_WIDTH].fill(fill32);
                            tc[row..row + second].fill(fill32);
                        }
                    }
                }
            }
            // Polygons (0x20..=0x3F)
            1 => {
                let gouraud = (cmd & 0x10) != 0;
                let quad = (cmd & 0x08) != 0;
                let textured = (cmd & 0x04) != 0;
                let semi_trans = (cmd & 0x02) != 0;
                let raw_tex = (cmd & 0x01) != 0;
                let count = if quad { 4 } else { 3 };

                let mut verts = [Vertex::default(); 4];
                let mut pgxp_verts = [PgxpVert::default(); 4];
                let has_pgxp = self.cmd_has_pgxp;
                let mut clut = 0u16;
                let mut tpage = 0u16;
                let mut idx = 0usize;
                let base_rgb = unpack_rgb(w0);

                for (i, vert) in verts.iter_mut().enumerate().take(count) {
                    let (r, g, b) = if i == 0 {
                        idx = 1;
                        base_rgb
                    } else if gouraud {
                        let c = unpack_rgb(self.cmd_buf[idx]);
                        idx += 1;
                        c
                    } else {
                        base_rgb
                    };

                    let xy_slot = idx;
                    let xy = self.cmd_buf[idx];
                    idx += 1;
                    let x = sign_extend_11(xy) + self.draw_offset_x;
                    let y = sign_extend_11(xy >> 16) + self.draw_offset_y;

                    if has_pgxp {
                        let mut pv = self.cmd_pgxp[xy_slot];
                        if pv.valid {
                            pv.x += self.draw_offset_x as f32;
                            pv.y += self.draw_offset_y as f32;
                            pgxp_verts[i] = pv;
                        }
                    }

                    let (u, v) = if textured {
                        let uv_word = self.cmd_buf[idx];
                        idx += 1;
                        if i == 0 {
                            clut = (uv_word >> 16) as u16;
                        } else if i == 1 {
                            tpage = (uv_word >> 16) as u16;
                            // Textured polygons update GPUSTAT bits 0..8 and 15 from TPage attr.
                            self.tpage_x = (tpage & 0xF) as u8;
                            self.tpage_y = ((tpage >> 4) & 1) as u8;
                            self.semi_trans_mode = ((tpage >> 5) & 3) as u8;
                            self.tex_depth = ((tpage >> 7) & 3) as u8;
                            self.tpage_y2 = self.allow_tex_disable && (tpage & (1 << 11)) != 0;
                        }
                        ((uv_word & 0xFF) as i32, ((uv_word >> 8) & 0xFF) as i32)
                    } else {
                        (0, 0)
                    };

                    *vert = Vertex { x, y, r, g, b, u, v };
                }

                let tex = self.make_tex_params(tpage, clut);
                if let Some(backend) = self.backend.as_mut() {
                    let draw_area = [
                        self.draw_area_x1,
                        self.draw_area_y1,
                        self.draw_area_x2,
                        self.draw_area_y2,
                    ];
                    let tri0_pgxp = if has_pgxp
                        && (pgxp_verts[0].valid || pgxp_verts[1].valid || pgxp_verts[2].valid)
                    {
                        Some([pgxp_verts[0], pgxp_verts[1], pgxp_verts[2]])
                    } else {
                        None
                    };
                    backend.push_cmd(GpuDrawCmd::Triangle {
                        v: [verts[0], verts[1], verts[2]],
                        gouraud,
                        textured,
                        raw_tex,
                        semi_trans,
                        dither: self.dither,
                        semi_trans_mode: self.semi_trans_mode,
                        set_mask_bit: self.set_mask_bit,
                        check_mask_bit: self.check_mask_bit,
                        draw_area,
                        tex,
                        pgxp: tri0_pgxp,
                    });
                    if quad {
                        let tri1_pgxp = if has_pgxp
                            && (pgxp_verts[1].valid || pgxp_verts[2].valid || pgxp_verts[3].valid)
                        {
                            Some([pgxp_verts[1], pgxp_verts[2], pgxp_verts[3]])
                        } else {
                            None
                        };
                        backend.push_cmd(GpuDrawCmd::Triangle {
                            v: [verts[1], verts[2], verts[3]],
                            gouraud,
                            textured,
                            raw_tex,
                            semi_trans,
                            dither: self.dither,
                            semi_trans_mode: self.semi_trans_mode,
                            set_mask_bit: self.set_mask_bit,
                            check_mask_bit: self.check_mask_bit,
                            draw_area,
                            tex,
                            pgxp: tri1_pgxp,
                        });
                    }
                    self.vram_dirty = true;
                } else {
                    self.draw_triangle(
                        verts[0], verts[1], verts[2], gouraud, textured, raw_tex, semi_trans, &tex,
                    );
                    if quad {
                        self.draw_triangle(
                            verts[1], verts[2], verts[3], gouraud, textured, raw_tex, semi_trans,
                            &tex,
                        );
                    }
                }
            }
            // Single Line (0x40..=0x57)
            2 => {
                let gouraud = (cmd & 0x10) != 0;
                let semi_trans = (cmd & 0x02) != 0;
                let c0 = unpack_rgb(w0);
                let xy0 = self.cmd_buf[1];
                let (c1, xy1) = if gouraud {
                    (unpack_rgb(self.cmd_buf[2]), self.cmd_buf[3])
                } else {
                    (c0, self.cmd_buf[2])
                };
                let v0 = Vertex {
                    x: sign_extend_11(xy0) + self.draw_offset_x,
                    y: sign_extend_11(xy0 >> 16) + self.draw_offset_y,
                    r: c0.0,
                    g: c0.1,
                    b: c0.2,
                    u: 0,
                    v: 0,
                };
                let v1 = Vertex {
                    x: sign_extend_11(xy1) + self.draw_offset_x,
                    y: sign_extend_11(xy1 >> 16) + self.draw_offset_y,
                    r: c1.0,
                    g: c1.1,
                    b: c1.2,
                    u: 0,
                    v: 0,
                };
                if let Some(backend) = self.backend.as_mut() {
                    backend.push_cmd(GpuDrawCmd::Line {
                        v0,
                        v1,
                        gouraud,
                        semi_trans,
                        dither: self.dither,
                        semi_trans_mode: self.semi_trans_mode,
                        set_mask_bit: self.set_mask_bit,
                        check_mask_bit: self.check_mask_bit,
                        draw_area: [
                            self.draw_area_x1,
                            self.draw_area_y1,
                            self.draw_area_x2,
                            self.draw_area_y2,
                        ],
                    });
                    self.vram_dirty = true;
                } else {
                    self.draw_line(v0, v1, gouraud, semi_trans);
                }
            }
            // Rectangles / Sprites (0x60..=0x7F)
            3 => {
                let size_code = (cmd >> 3) & 3;
                let textured = (cmd & 0x04) != 0;
                let semi_trans = (cmd & 0x02) != 0;
                let raw_tex = (cmd & 0x01) != 0;
                let (r, g, b) = unpack_rgb(w0);
                let xy = self.cmd_buf[1];
                let x0 = sign_extend_11(xy) + self.draw_offset_x;
                let y0 = sign_extend_11(xy >> 16) + self.draw_offset_y;

                let mut idx = 2usize;
                let (u0, v0, clut) = if textured {
                    let uv = self.cmd_buf[idx];
                    idx += 1;
                    ((uv & 0xFF) as i32, ((uv >> 8) & 0xFF) as i32, (uv >> 16) as u16)
                } else {
                    (0, 0, 0)
                };

                let (w, h) = match size_code {
                    0 => {
                        let wh = self.cmd_buf[idx];
                        ((wh & 0x3FF) as i32, ((wh >> 16) & 0x1FF) as i32)
                    }
                    1 => (1, 1),
                    2 => (8, 8),
                    _ => (16, 16),
                };

                let tpage = u16::from(self.tpage_x & 0xF)
                    | (u16::from(self.tpage_y & 1) << 4)
                    | (u16::from(self.semi_trans_mode & 3) << 5)
                    | (u16::from(self.tex_depth & 3) << 7);
                let tex = self.make_tex_params(tpage, clut);
                if let Some(backend) = self.backend.as_mut() {
                    backend.push_cmd(GpuDrawCmd::Rect {
                        x0,
                        y0,
                        w,
                        h,
                        r: r as u8,
                        g: g as u8,
                        b: b as u8,
                        u0,
                        v0,
                        textured,
                        raw_tex,
                        semi_trans,
                        tex_x_flip: self.tex_rect_x_flip,
                        tex_y_flip: self.tex_rect_y_flip,
                        semi_trans_mode: self.semi_trans_mode,
                        set_mask_bit: self.set_mask_bit,
                        check_mask_bit: self.check_mask_bit,
                        draw_area: [
                            self.draw_area_x1,
                            self.draw_area_y1,
                            self.draw_area_x2,
                            self.draw_area_y2,
                        ],
                        tex,
                    });
                    self.vram_dirty = true;
                } else {
                    self.draw_rect(
                        x0, y0, w, h, r, g, b, u0, v0, textured, raw_tex, semi_trans, &tex,
                    );
                }
            }
            // VRAM-to-VRAM blit (0x80..=0x9F)
            4 => {
                let src_xy = self.cmd_buf[1];
                let dst_xy = self.cmd_buf[2];
                let wh = self.cmd_buf[3];
                let src_x = (src_xy & 0x3FF) as usize;
                let src_y = ((src_xy >> 16) & 0x1FF) as usize;
                let dst_x = (dst_xy & 0x3FF) as usize;
                let dst_y = ((dst_xy >> 16) & 0x1FF) as usize;
                let w = (((wh & 0x3FF).wrapping_sub(1)) & 0x3FF) as usize + 1;
                let h = ((((wh >> 16) & 0x1FF).wrapping_sub(1)) & 0x1FF) as usize + 1;
                if let Some(backend) = self.backend.as_mut() {
                    backend.push_cmd(GpuDrawCmd::VramCopy {
                        src_x: src_x as u16,
                        src_y: src_y as u16,
                        dst_x: dst_x as u16,
                        dst_y: dst_y as u16,
                        w: w as u16,
                        h: h as u16,
                        set_mask_bit: self.set_mask_bit,
                        check_mask_bit: self.check_mask_bit,
                    });
                    self.vram_dirty = true;
                    return;
                }
                let mask = if self.set_mask_bit { 0x8000 } else { 0 };
                let force_mask = self.set_mask_bit;
                let check_mask = self.check_mask_bit;
                let no_x_wrap = src_x + w <= VRAM_WIDTH && dst_x + w <= VRAM_WIDTH;
                if let Some(tc) = self.tc_vram.as_deref_mut() {
                    for dy in 0..h {
                        let sy = ((src_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        let ty = ((dst_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        for dx in 0..w {
                            let sx = (src_x + dx) & (VRAM_WIDTH - 1);
                            let tx = (dst_x + dx) & (VRAM_WIDTH - 1);
                            let src_idx = sy + sx;
                            let dst_idx = ty + tx;
                            let px15 = self.vram[src_idx];
                            if !check_mask || (self.vram[dst_idx] & 0x8000) == 0 {
                                self.vram[dst_idx] = px15 | mask;
                            }
                            let px_tc = tc[src_idx];
                            if !check_mask || !tc24_mask_set(tc[dst_idx]) {
                                tc[dst_idx] = tc24_apply_mask(px_tc, force_mask);
                            }
                        }
                    }
                    return;
                }
                for dy in 0..h {
                    let sy = ((src_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let ty = ((dst_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let src_start = sy + src_x;
                    let dst_start = ty + dst_x;
                    if no_x_wrap && (sy != ty || src_x + w <= dst_x || dst_x + w <= src_x) {
                        if !check_mask && mask == 0 {
                            self.vram.copy_within(src_start..src_start + w, dst_start);
                            continue;
                        }
                        let (src_slice, dst_slice) = if src_start < dst_start {
                            let (left, right) = self.vram.split_at_mut(dst_start);
                            (&left[src_start..src_start + w], &mut right[..w])
                        } else {
                            let (left, right) = self.vram.split_at_mut(src_start);
                            (&right[..w], &mut left[dst_start..dst_start + w])
                        };
                        if !check_mask {
                            for (&px, dst_px) in src_slice.iter().zip(dst_slice.iter_mut()) {
                                *dst_px = px | mask;
                            }
                        } else {
                            for (&px, dst_px) in src_slice.iter().zip(dst_slice.iter_mut()) {
                                if (*dst_px & 0x8000) == 0 {
                                    *dst_px = px | mask;
                                }
                            }
                        }
                        continue;
                    }
                    for dx in 0..w {
                        let sx = (src_x + dx) & (VRAM_WIDTH - 1);
                        let tx = (dst_x + dx) & (VRAM_WIDTH - 1);
                        let pixel = self.vram[sy + sx];
                        let dst_idx = ty + tx;
                        if !check_mask || (self.vram[dst_idx] & 0x8000) == 0 {
                            self.vram[dst_idx] = pixel | mask;
                        }
                    }
                }
            }
            // CPU-to-VRAM blit (0xA0..=0xBF)
            5 => {
                let dst_xy = self.cmd_buf[1];
                let wh = self.cmd_buf[2];
                let dst_x = (dst_xy & 0x3FF) as usize;
                let dst_y = ((dst_xy >> 16) & 0x1FF) as usize;
                let width = (((wh & 0x3FF).wrapping_sub(1)) & 0x3FF) as usize + 1;
                let height = ((((wh >> 16) & 0x1FF).wrapping_sub(1)) & 0x1FF) as usize + 1;
                if self.backend.is_some() {
                    self.upload_buf.clear();
                    self.upload_start_half = 0;
                }
                self.mode = Gp0Mode::CpuToVram { dst_x, dst_y, width, height, cur_x: 0, cur_y: 0 };
            }
            // VRAM-to-CPU blit (0xC0..=0xDF)
            6 => {
                self.sync_vram();
                let src_xy = self.cmd_buf[1];
                let wh = self.cmd_buf[2];
                let src_x = (src_xy & 0x3FF) as usize;
                let src_y = ((src_xy >> 16) & 0x1FF) as usize;
                let width = (((wh & 0x3FF).wrapping_sub(1)) & 0x3FF) as usize + 1;
                let height = ((((wh >> 16) & 0x1FF).wrapping_sub(1)) & 0x1FF) as usize + 1;
                self.vram_read =
                    VramRead { active: true, src_x, src_y, width, height, cur_x: 0, cur_y: 0 };
            }
            _ => {}
        }
    }

    /// Write a 32-bit display control command to `GP1` (`0x1F80_1814`).
    pub fn write_gp1(&mut self, word: u32) {
        let cmd = ((word >> 24) & 0x3F) as u8;
        let param = word & 0x00FF_FFFF;
        match cmd {
            0x00 => self.soft_reset(),
            0x01 => {
                self.flush_partial_upload();
                self.upload_start_half = 0;
                self.cmd_len = 0;
                self.cmd_expected = 0;
                self.cmd_has_pgxp = false;
                self.mode = Gp0Mode::Command;
                self.vram_read.active = false;
            }
            0x02 => self.irq_flag = false,
            0x03 => self.display_disabled = (param & 1) != 0,
            0x04 => self.dma_direction = (param & 3) as u8,
            0x05 => {
                self.display_vram_x = (param & 0x3FE) as u16;
                self.display_vram_y = ((param >> 10) & 0x1FF) as u16;
            }
            0x06 => {
                self.display_horiz_x1 = (param & 0xFFF) as u16;
                self.display_horiz_x2 = ((param >> 12) & 0xFFF) as u16;
            }
            0x07 => {
                self.display_vert_y1 = (param & 0x3FF) as u16;
                self.display_vert_y2 = ((param >> 10) & 0x3FF) as u16;
            }
            0x08 => {
                let was_interlace = self.interlace;
                self.hres1 = (param & 3) as u8;
                self.vres_480 = (param & (1 << 2)) != 0;
                self.pal_mode = (param & (1 << 3)) != 0;
                self.rgb24_display = (param & (1 << 4)) != 0;
                self.interlace = (param & (1 << 5)) != 0;
                self.hres2 = (param & (1 << 6)) != 0;
                self.reverse_flag = (param & (1 << 7)) != 0;
                if !self.interlace {
                    self.interlace_field = true;
                } else if !was_interlace {
                    // Enabling interlace starts on the even field so the next VBlank
                    // transitions cleanly to the odd field regardless of global frame parity.
                    self.interlace_field = false;
                }
            }
            0x09 => self.allow_tex_disable = (param & 1) != 0,
            // GP1(10h..=1Fh): Read GPU internal register (v2 GPU).
            0x10..=0x1F => match param & 0xF {
                0x2 => {
                    self.gpuread = u32::from(self.texwin_mask_x)
                        | (u32::from(self.texwin_mask_y) << 5)
                        | (u32::from(self.texwin_off_x) << 10)
                        | (u32::from(self.texwin_off_y) << 15);
                }
                0x3 => {
                    self.gpuread = (self.draw_area_x1 as u32 & 0x3FF)
                        | ((self.draw_area_y1 as u32 & 0x3FF) << 10);
                }
                0x4 => {
                    self.gpuread = (self.draw_area_x2 as u32 & 0x3FF)
                        | ((self.draw_area_y2 as u32 & 0x3FF) << 10);
                }
                0x5 => {
                    self.gpuread = (self.draw_offset_x as u32 & 0x7FF)
                        | ((self.draw_offset_y as u32 & 0x7FF) << 11);
                }
                0x7 => self.gpuread = 2, // v2 GPU
                0x8 => self.gpuread = 0,
                _ => {}
            },
            _ => {}
        }
    }

    /// Read from `GPUREAD` (`0x1F80_1810`).
    pub fn read_gpuread(&mut self) -> u32 {
        if self.vram_read.active {
            if self.vram_dirty {
                self.sync_vram();
            }
            let mut halves = [0u16; 2];
            for slot in &mut halves {
                let vx = (self.vram_read.src_x + self.vram_read.cur_x) & (VRAM_WIDTH - 1);
                let vy = (self.vram_read.src_y + self.vram_read.cur_y) & (VRAM_HEIGHT - 1);
                *slot = self.vram[vy * VRAM_WIDTH + vx];
                self.vram_read.cur_x += 1;
                if self.vram_read.cur_x >= self.vram_read.width {
                    self.vram_read.cur_x = 0;
                    self.vram_read.cur_y += 1;
                    if self.vram_read.cur_y >= self.vram_read.height {
                        self.vram_read.active = false;
                        break;
                    }
                }
            }
            self.gpuread = u32::from(halves[0]) | (u32::from(halves[1]) << 16);
        }
        self.gpuread
    }

    /// Read `GPUSTAT` (`0x1F80_1814`).
    #[inline]
    pub fn read_gpustat(&self) -> u32 {
        let ready_cmd = matches!(self.mode, Gp0Mode::Command) && self.cmd_len == 0;
        let ready_vram_to_cpu = self.vram_read.active;
        let ready_dma_block = true;
        let dreq = match self.dma_direction & 3 {
            0 => false,
            1 => true,
            2 => ready_dma_block,
            _ => ready_vram_to_cpu,
        };

        let (interlace, interlace_field, odd_line) = if self.force_progressive {
            (false, true, self.progressive_odd_line)
        } else {
            (self.interlace, self.interlace_field, self.odd_line)
        };

        let mut s = 0u32;
        s |= u32::from(self.tpage_x & 0xF);
        s |= u32::from(self.tpage_y & 1) << 4;
        s |= u32::from(self.semi_trans_mode & 3) << 5;
        s |= u32::from(self.tex_depth & 3) << 7;
        s |= u32::from(self.dither) << 9;
        s |= u32::from(self.draw_to_display) << 10;
        s |= u32::from(self.set_mask_bit) << 11;
        s |= u32::from(self.check_mask_bit) << 12;
        s |= u32::from(interlace_field) << 13;
        s |= u32::from(self.reverse_flag) << 14;
        s |= u32::from(self.tpage_y2) << 15;
        s |= u32::from(self.hres2) << 16;
        s |= u32::from(self.hres1 & 3) << 17;
        s |= u32::from(self.vres_480) << 19;
        s |= u32::from(self.pal_mode) << 20;
        s |= u32::from(self.rgb24_display) << 21;
        s |= u32::from(interlace) << 22;
        s |= u32::from(self.display_disabled) << 23;
        s |= u32::from(self.irq_flag) << 24;
        s |= u32::from(dreq) << 25;
        s |= u32::from(ready_cmd) << 26;
        s |= u32::from(ready_vram_to_cpu) << 27;
        s |= u32::from(ready_dma_block) << 28;
        s |= u32::from(self.dma_direction & 3) << 29;
        s |= u32::from(odd_line) << 31;
        s
    }

    /// Render the active display region into an `RGB888` byte buffer (`width * height * 3`),
    /// returning `(width, height)`.
    pub fn read_display_rgb24(&self, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = self.display_resolution();
        out.resize(width * height * 3, 0);
        if self.display_disabled {
            out.fill(0);
            return (width, height);
        }

        let base_x = usize::from(self.display_vram_x);
        let base_y = usize::from(self.effective_display_vram_y());

        if self.rgb24_display {
            if (width & 1) == 0 && base_x * 2 + width * 3 <= VRAM_WIDTH * 2 {
                let halfs_per_row = (width / 2) * 3;
                let row_bytes = width * 3;
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let src = &self.vram[row + base_x..row + base_x + halfs_per_row];
                    let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
                    for (&[h0, h1, h2], chunk) in
                        src.as_chunks::<3>().0.iter().zip(dst.as_chunks_mut::<6>().0.iter_mut())
                    {
                        *chunk = [
                            h0 as u8,
                            (h0 >> 8) as u8,
                            h1 as u8,
                            (h1 >> 8) as u8,
                            h2 as u8,
                            (h2 >> 8) as u8,
                        ];
                    }
                }
            } else {
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let dst_row = y * width * 3;
                    for x in 0..width {
                        let byte_off = base_x * 2 + x * 3;
                        let r = self.vram_byte(row, byte_off);
                        let g = self.vram_byte(row, byte_off + 1);
                        let b = self.vram_byte(row, byte_off + 2);
                        let d = dst_row + x * 3;
                        out[d] = r;
                        out[d + 1] = g;
                        out[d + 2] = b;
                    }
                }
            }
        } else if let Some(tc) = self.tc_vram.as_deref() {
            let dst_pixels = out.as_chunks_mut::<3>().0;
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst = &mut dst_pixels[y * width..(y + 1) * width];
                for (x, out_px) in dst.iter_mut().enumerate() {
                    *out_px = tc24_to_rgb24(tc[row + ((base_x + x) & (VRAM_WIDTH - 1))]);
                }
            }
        } else {
            let dst_pixels = out.as_chunks_mut::<3>().0;
            if base_x + width <= VRAM_WIDTH {
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let src = &self.vram[row + base_x..row + base_x + width];
                    let dst = &mut dst_pixels[y * width..(y + 1) * width];
                    for (&px, out_px) in src.iter().zip(dst.iter_mut()) {
                        *out_px = rgb555_to_rgb24(px);
                    }
                }
            } else {
                let first = VRAM_WIDTH - base_x;
                let second = width - first;
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let dst = &mut dst_pixels[y * width..(y + 1) * width];
                    for (&px, out_px) in
                        self.vram[row + base_x..row + VRAM_WIDTH].iter().zip(&mut dst[..first])
                    {
                        *out_px = rgb555_to_rgb24(px);
                    }
                    for (&px, out_px) in self.vram[row..row + second].iter().zip(&mut dst[first..])
                    {
                        *out_px = rgb555_to_rgb24(px);
                    }
                }
            }
        }

        (width, height)
    }

    /// Render the active display region into an `RGBA8888` byte buffer (`width * height * 4`),
    /// returning `(width, height)`.
    ///
    /// Uses the attached hardware backend when present (at its configured render scale) and
    /// falls back to the 1x software display readout otherwise.
    pub fn present_rgba(&mut self, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = self.output_resolution();
        out.resize(width * height * 4, 0);
        self.present_rgba_into(out)
    }

    /// Render the active display region directly into a caller-provided `RGBA8888` slice
    /// of length at least `out_w * out_h * 4`, returning `(out_w, out_h)`.
    ///
    /// Uses the attached hardware backend when present (at its configured render scale) and
    /// falls back to the 1x software display readout otherwise.
    pub fn present_rgba_into(&mut self, out: &mut [u8]) -> (usize, usize) {
        let info = self.display_info();
        if self.backend.is_some() {
            self.flush_partial_upload();
            if let Some(backend) = self.backend.as_mut() {
                return backend.read_display_rgba_into(info, out);
            }
        }
        self.read_display_rgba_into(out)
    }

    /// Render the active display region into an `RGB888` byte buffer (`out_w * out_h * 3`),
    /// returning `(out_w, out_h)`.
    ///
    /// Uses the attached hardware backend when present (at its configured render scale) and
    /// falls back to the 1x software display readout otherwise.
    pub fn present_rgb24(&mut self, out: &mut Vec<u8>) -> (usize, usize) {
        if self.backend.is_none() {
            return self.read_display_rgb24(out);
        }
        let mut rgba = Vec::new();
        let (w, h) = self.present_rgba(&mut rgba);
        out.resize(w * h * 3, 0);
        for (src, dst) in rgba.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<3>().0.iter_mut())
        {
            *dst = [src[0], src[1], src[2]];
        }
        (w, h)
    }

    /// Render the active display region into an `RGBA8888` byte buffer (`width * height * 4`),
    /// returning `(width, height)`.
    pub fn read_display_rgba(&self, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = self.display_resolution();
        out.resize(width * height * 4, 0);
        self.read_display_rgba_into(out)
    }

    /// Render the active display region directly into a caller-provided `RGBA8888` slice
    /// of length at least `width * height * 4`, returning `(width, height)`.
    pub fn read_display_rgba_into(&self, out: &mut [u8]) -> (usize, usize) {
        let (width, height) = self.display_resolution();
        let needed = width * height * 4;
        let out = &mut out[..needed];
        if self.display_disabled {
            for px in out.as_chunks_mut::<4>().0 {
                *px = [0, 0, 0, 255];
            }
            return (width, height);
        }

        let base_x = usize::from(self.display_vram_x);
        let base_y = usize::from(self.effective_display_vram_y());

        if self.rgb24_display {
            if (width & 1) == 0 && base_x * 2 + width * 3 <= VRAM_WIDTH * 2 {
                let halfs_per_row = (width / 2) * 3;
                let row_bytes = width * 4;
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let src = &self.vram[row + base_x..row + base_x + halfs_per_row];
                    let dst = &mut out[y * row_bytes..(y + 1) * row_bytes];
                    for (&[h0, h1, h2], chunk) in
                        src.as_chunks::<3>().0.iter().zip(dst.as_chunks_mut::<8>().0.iter_mut())
                    {
                        *chunk = [
                            h0 as u8,
                            (h0 >> 8) as u8,
                            h1 as u8,
                            255,
                            (h1 >> 8) as u8,
                            h2 as u8,
                            (h2 >> 8) as u8,
                            255,
                        ];
                    }
                }
            } else {
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let dst_row = y * width * 4;
                    for x in 0..width {
                        let byte_off = base_x * 2 + x * 3;
                        let r = self.vram_byte(row, byte_off);
                        let g = self.vram_byte(row, byte_off + 1);
                        let b = self.vram_byte(row, byte_off + 2);
                        let d = dst_row + x * 4;
                        out[d] = r;
                        out[d + 1] = g;
                        out[d + 2] = b;
                        out[d + 3] = 255;
                    }
                }
            }
        } else if let Some(tc) = self.tc_vram.as_deref() {
            let dst_pixels = out.as_chunks_mut::<4>().0;
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst = &mut dst_pixels[y * width..(y + 1) * width];
                for (x, out_px) in dst.iter_mut().enumerate() {
                    *out_px = tc24_to_rgba(tc[row + ((base_x + x) & (VRAM_WIDTH - 1))]);
                }
            }
        } else {
            let dst_pixels = out.as_chunks_mut::<4>().0;
            if base_x + width <= VRAM_WIDTH {
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let src = &self.vram[row + base_x..row + base_x + width];
                    let dst = &mut dst_pixels[y * width..(y + 1) * width];
                    convert_rgb555_row_to_rgba(src, dst);
                }
            } else {
                let first = VRAM_WIDTH - base_x;
                let second = width - first;
                for y in 0..height {
                    let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let dst = &mut dst_pixels[y * width..(y + 1) * width];
                    convert_rgb555_row_to_rgba(
                        &self.vram[row + base_x..row + VRAM_WIDTH],
                        &mut dst[..first],
                    );
                    convert_rgb555_row_to_rgba(&self.vram[row..row + second], &mut dst[first..]);
                }
            }
        }

        (width, height)
    }

    #[inline(always)]
    fn vram_byte(&self, row_start: usize, byte_x: usize) -> u8 {
        let half = self.vram[row_start + ((byte_x >> 1) & (VRAM_WIDTH - 1))];
        if (byte_x & 1) == 0 { half as u8 } else { (half >> 8) as u8 }
    }

    /// Immutable view of 1 MiB VRAM as 16-bit halfwords.
    #[inline]
    pub fn vram(&self) -> &[u16] {
        self.vram.as_slice()
    }

    /// Returns and clears any pending GPU IRQ1 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_edge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_fill_and_vram_to_cpu_roundtrip_exact_pixels() {
        let mut gpu = Gpu::new();
        // GP0(02h) quick fill: RGB(255, 0, 0) -> 0x001F at (16, 8) size 16x4
        gpu.write_gp0(0x0200_00FF);
        gpu.write_gp0((8 << 16) | 16);
        gpu.write_gp0((4 << 16) | 16);

        assert_eq!(gpu.vram[8 * VRAM_WIDTH + 16], 0x001F);
        assert_eq!(gpu.vram[11 * VRAM_WIDTH + 31], 0x001F);
        assert_eq!(gpu.vram[12 * VRAM_WIDTH + 16], 0);

        // GP0(C0h) VRAM-to-CPU read of 2x1 at (16, 8)
        gpu.write_gp0(0xC000_0000);
        gpu.write_gp0((8 << 16) | 16);
        gpu.write_gp0((1 << 16) | 2);
        assert_ne!(gpu.read_gpustat() & (1 << 27), 0);
        assert_eq!(gpu.read_gpuread(), 0x001F_001F);
        assert_eq!(gpu.read_gpustat() & (1 << 27), 0);
    }

    #[test]
    fn flat_triangle_respects_drawing_area_clipping_and_mask_bit() {
        let mut gpu = Gpu::new();
        // Drawing area: (10, 10) .. (20, 20), offset (0, 0)
        gpu.write_gp0(0xE300_0000 | (10 << 10) | 10);
        gpu.write_gp0(0xE400_0000 | (20 << 10) | 20);
        gpu.write_gp0(0xE500_0000);
        // Set mask bit = 1 while drawing
        gpu.write_gp0(0xE600_0001);

        // Flat red triangle covering (0,0), (40,0), (0,40)
        gpu.write_gp0(0x2000_00FF);
        gpu.write_gp0(0);
        gpu.write_gp0(40);
        gpu.write_gp0(40 << 16);

        assert_eq!(gpu.vram[10 * VRAM_WIDTH + 10], 0x801F); // inside clip + mask bit set
        assert_eq!(gpu.vram[9 * VRAM_WIDTH + 10], 0); // clipped out

        // Now enable check_mask_bit (E6 bit 1) and draw blue over same region: masked pixels stay red.
        gpu.write_gp0(0xE600_0002);
        gpu.write_gp0(0x60FF_0000);
        gpu.write_gp0((10 << 16) | 10);
        gpu.write_gp0((5 << 16) | 5);
        assert_eq!(gpu.vram[10 * VRAM_WIDTH + 10], 0x801F);
    }

    #[test]
    fn gp1_version_register_returns_v2_gpu() {
        let mut gpu = Gpu::new();
        gpu.write_gp1(0x1000_0007);
        assert_eq!(gpu.read_gpuread(), 2);
    }

    #[test]
    fn gp1_07_vertical_display_range_clips_height_for_216_line_modes() {
        let mut gpu = Gpu::new();
        // 512px horizontal (hres1=2), 216 visible vertical lines (y1=0x1C, y2=0x1C+216=0xF4).
        gpu.write_gp1(0x0800_0002);
        gpu.write_gp1(0x0700_0000 | (0x0F4 << 10) | 0x01C);
        assert_eq!(gpu.display_resolution(), (512, 216));

        // 480i interlaced doubles the GP1(07h) scanline span.
        gpu.write_gp1(0x0800_0027); // 640x480i
        gpu.write_gp1(0x0700_0000 | (0x100 << 10) | 0x010);
        assert_eq!(gpu.display_resolution(), (640, 480));
    }

    #[test]
    fn interlace_enable_starts_even_and_toggles_at_vblank_start() {
        let mut gpu = Gpu::new();
        gpu.write_gp1(0x0800_0027); // 640x480i
        gpu.set_scanline_status(100, false, false);
        assert_eq!(gpu.read_gpustat() >> 31, 0, "first interlaced field starts even");

        gpu.set_scanline_status(240, true, true);
        assert_eq!(gpu.read_gpustat() >> 31, 1, "vblank start flips 480i field to odd");

        gpu.set_scanline_status(0, false, false);
        assert_eq!(gpu.read_gpustat() >> 31, 1, "active display keeps odd field");

        gpu.set_scanline_status(240, true, true);
        assert_eq!(gpu.read_gpustat() >> 31, 0, "following vblank start flips back to even");
    }

    #[test]
    fn force_progressive_overrides_interlace_field_and_restores_stock_behavior() {
        let mut gpu = Gpu::new();
        assert!(!gpu.force_progressive());

        // Enable 640x480i display starting at odd VRAM Y=1 with distinct scanlines 0 and 1.
        gpu.write_gp1(0x0300_0000); // display enabled
        gpu.write_gp1(0x0800_0027); // 640x480i
        gpu.write_gp1(0x0500_0000 | (1 << 10)); // display_vram_x = 0, display_vram_y = 1
        gpu.vram[0] = 0x001F; // row 0: pure red
        gpu.vram[VRAM_WIDTH] = 0x03E0; // row 1: pure green

        // Stock 480i state after VBlank flips to odd field.
        gpu.set_scanline_status(240, true, true);
        let stock_info = gpu.display_info();
        assert!(stock_info.is_interlaced_480i());
        assert!(stock_info.interlace_field);
        assert_eq!(stock_info.height, 480);
        assert_eq!(stock_info.vram_y, 1);
        let stock_stat = gpu.read_gpustat();
        assert_ne!(stock_stat & (1 << 22), 0);
        assert_ne!(stock_stat & (1 << 13), 0);
        assert_eq!(stock_stat >> 31, 1);

        let mut rgba = Vec::new();
        gpu.read_display_rgba(&mut rgba);
        assert_eq!(&rgba[0..4], &[0, 255, 0, 255], "stock reads odd row 1 (green)");

        // Enable Force Progressive: suppresses interlace flags, aligns odd vram_y to 0, keeps 480p.
        gpu.set_force_progressive(true);
        assert!(gpu.force_progressive());
        let prog_info = gpu.display_info();
        assert!(!prog_info.interlace);
        assert!(!prog_info.is_interlaced_480i());
        assert!(prog_info.vres_480);
        assert!(prog_info.interlace_field);
        assert_eq!(prog_info.height, 480);
        assert_eq!(prog_info.vram_y, 0);

        let prog_stat = gpu.read_gpustat();
        assert_eq!(prog_stat & (1 << 22), 0, "GPUSTAT.22 reports non-interlaced");
        assert_ne!(prog_stat & (1 << 13), 0, "GPUSTAT.13 stays steady 1");
        assert_eq!(prog_stat >> 31, 0, "GPUSTAT.31 is 0 during vblank in progressive mode");

        // Active scanlines track scanline parity instead of locking to field parity.
        gpu.set_scanline_status(11, false, false);
        assert_eq!(gpu.read_gpustat() >> 31, 1);
        gpu.set_scanline_status(12, false, false);
        assert_eq!(gpu.read_gpustat() >> 31, 0);

        // VBlank flips internal hardware field back to even, while progressive stays steady.
        gpu.set_scanline_status(240, true, true);
        assert_ne!(gpu.read_gpustat() & (1 << 13), 0);
        assert_eq!(gpu.read_gpustat() >> 31, 0);

        gpu.read_display_rgba(&mut rgba);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255], "force progressive aligns to even row 0 (red)");

        // Turning Force Progressive off immediately restores stock interlaced state (now even).
        gpu.set_force_progressive(false);
        let restored = gpu.display_info();
        assert!(restored.is_interlaced_480i());
        assert!(!restored.interlace_field, "internal hardware field toggled cleanly to even");
        assert_eq!(restored.vram_y, 1);
        let restored_stat = gpu.read_gpustat();
        assert_ne!(restored_stat & (1 << 22), 0);
        assert_eq!(restored_stat & (1 << 13), 0);
        assert_eq!(restored_stat >> 31, 0);

        // Next VBlank flips stock field back to odd.
        gpu.set_scanline_status(240, true, true);
        assert_eq!(gpu.read_gpustat() >> 31, 1);
        assert!(gpu.display_info().interlace_field);
    }

    fn ref_read_display_rgb24(gpu: &Gpu, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = gpu.display_resolution();
        out.resize(width * height * 3, 0);
        if gpu.display_disabled {
            out.fill(0);
            return (width, height);
        }
        let base_x = usize::from(gpu.display_vram_x);
        let base_y = usize::from(gpu.display_vram_y);
        if gpu.rgb24_display {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 3;
                for x in 0..width {
                    let byte_off = base_x * 2 + x * 3;
                    out[dst_row + x * 3] = gpu.vram_byte(row, byte_off);
                    out[dst_row + x * 3 + 1] = gpu.vram_byte(row, byte_off + 1);
                    out[dst_row + x * 3 + 2] = gpu.vram_byte(row, byte_off + 2);
                }
            }
        } else {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 3;
                for x in 0..width {
                    let px = gpu.vram[row + ((base_x + x) & (VRAM_WIDTH - 1))];
                    let r = ((px & 0x1F) << 3) as u8;
                    let g = (((px >> 5) & 0x1F) << 3) as u8;
                    let b = (((px >> 10) & 0x1F) << 3) as u8;
                    out[dst_row + x * 3] = r | (r >> 5);
                    out[dst_row + x * 3 + 1] = g | (g >> 5);
                    out[dst_row + x * 3 + 2] = b | (b >> 5);
                }
            }
        }
        (width, height)
    }

    fn ref_read_display_rgba(gpu: &Gpu, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = gpu.display_resolution();
        out.resize(width * height * 4, 0);
        if gpu.display_disabled {
            for px in out.as_chunks_mut::<4>().0 {
                *px = [0, 0, 0, 255];
            }
            return (width, height);
        }
        let base_x = usize::from(gpu.display_vram_x);
        let base_y = usize::from(gpu.display_vram_y);
        if gpu.rgb24_display {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let byte_off = base_x * 2 + x * 3;
                    out[dst_row + x * 4] = gpu.vram_byte(row, byte_off);
                    out[dst_row + x * 4 + 1] = gpu.vram_byte(row, byte_off + 1);
                    out[dst_row + x * 4 + 2] = gpu.vram_byte(row, byte_off + 2);
                    out[dst_row + x * 4 + 3] = 255;
                }
            }
        } else {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let px = gpu.vram[row + ((base_x + x) & (VRAM_WIDTH - 1))];
                    let r = ((px & 0x1F) << 3) as u8;
                    let g = (((px >> 5) & 0x1F) << 3) as u8;
                    let b = (((px >> 10) & 0x1F) << 3) as u8;
                    out[dst_row + x * 4] = r | (r >> 5);
                    out[dst_row + x * 4 + 1] = g | (g >> 5);
                    out[dst_row + x * 4 + 2] = b | (b >> 5);
                    out[dst_row + x * 4 + 3] = 255;
                }
            }
        }
        (width, height)
    }

    #[test]
    fn rgb555_lut_matches_bit_expansion_for_all_values() {
        for px in 0u32..=0xFFFF {
            let r = ((px & 0x1F) << 3) as u8;
            let g = (((px >> 5) & 0x1F) << 3) as u8;
            let b = (((px >> 10) & 0x1F) << 3) as u8;
            let expected = [r | (r >> 5), g | (g >> 5), b | (b >> 5), 255];
            assert_eq!(rgb555_to_rgba(px as u16), expected);
            assert_eq!(rgb555_to_rgb24(px as u16), [expected[0], expected[1], expected[2]]);
        }
    }

    #[test]
    fn display_readout_rgb24_and_rgba_bit_exact_including_wrap_and_24bit() {
        let mut gpu = Gpu::new();
        // Fill VRAM with deterministic pattern covering all bit combinations.
        let mut state = 0xA5A5_1234_5678_9ABCu64;
        for slot in gpu.vram.iter_mut() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *slot = (state >> 16) as u16;
        }

        let configs = [
            // (display_disabled, rgb24, mode_word, base_x, base_y)
            (true, false, 0x0800_0001u32, 0u32, 0u32),
            (false, false, 0x0800_0000, 0, 0), // 256x240 15-bit non-wrap
            (false, false, 0x0800_0001, 320, 240), // 320x240 15-bit non-wrap
            (false, false, 0x0800_0040, 800, 400), // 368x240 15-bit X+Y wrap
            (false, false, 0x0800_0002, 960, 500), // 512x240 15-bit X+Y wrap
            (false, false, 0x0800_0027, 1022, 490), // 640x480i 15-bit X+Y wrap
            (false, true, 0x0800_0011, 0, 0),  // 320x240 24-bit non-wrap
            (false, true, 0x0800_0013, 0, 100), // 640x240 24-bit non-wrap (640*3=1920 <= 2048)
            (false, true, 0x0800_0011, 700, 450), // 320x240 24-bit X+Y wrap
            (false, true, 0x0800_0013, 500, 480), // 640x240 24-bit X+Y wrap
        ];

        let mut opt_buf = Vec::new();
        let mut ref_buf = Vec::new();
        for &(disabled, rgb24, mode, bx, by) in &configs {
            gpu.write_gp1(0x0300_0000 | u32::from(disabled));
            gpu.write_gp1(mode | if rgb24 { 1 << 4 } else { 0 });
            gpu.write_gp1(0x0500_0000 | (by << 10) | bx);

            let res_opt = gpu.read_display_rgb24(&mut opt_buf);
            let res_ref = ref_read_display_rgb24(&gpu, &mut ref_buf);
            assert_eq!(res_opt, res_ref);
            assert_eq!(opt_buf, ref_buf, "rgb24 mismatch for mode={mode:#x}, bx={bx}, by={by}");

            let res_opt = gpu.read_display_rgba(&mut opt_buf);
            let res_ref = ref_read_display_rgba(&gpu, &mut ref_buf);
            assert_eq!(res_opt, res_ref);
            assert_eq!(opt_buf, ref_buf, "rgba mismatch for mode={mode:#x}, bx={bx}, by={by}");
        }
    }

    #[test]
    fn gp0_quick_fill_vram_blit_and_cpu_upload_bit_exact() {
        let mut gpu = Gpu::new();
        let mut ref_vram = vec![0u16; VRAM_HALFWORD_COUNT];

        // Seed VRAM identically.
        for i in 0..VRAM_HALFWORD_COUNT {
            let val =
                ((i.wrapping_mul(2654435761) >> 16) as u16) ^ if (i & 3) == 0 { 0x8000 } else { 0 };
            gpu.vram[i] = val;
            ref_vram[i] = val;
        }

        // 1. Wrapping GP0(02h) quick fill: x0=976, y0=508, w=96, h=8.
        let fill_color = 0x0012_3456u32;
        let fill16 =
            ((0x56 >> 3) as u16) | (((0x34 >> 3) as u16) << 5) | (((0x12 >> 3) as u16) << 10);
        gpu.write_gp0(0x0200_0000 | fill_color);
        gpu.write_gp0((508 << 16) | 976);
        gpu.write_gp0((8 << 16) | 96);
        for dy in 0..8 {
            let row = ((508 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
            for dx in 0..96 {
                ref_vram[row + ((976 + dx) & (VRAM_WIDTH - 1))] = fill16;
            }
        }
        assert_eq!(gpu.vram.as_slice(), ref_vram.as_slice(), "wrapping quick fill mismatch");

        // 2. VRAM-to-VRAM blits: non-overlapping, same-row overlapping (dst > src), wrapping, mask bits.
        let blits = [
            (10usize, 20usize, 100usize, 200usize, 64usize, 16usize, false, false),
            (10, 20, 100, 20, 40, 8, true, false),
            (10, 20, 100, 20, 40, 8, true, true),
            (10, 30, 14, 30, 32, 4, false, false), // same-row overlap: dst_x > src_x!
            (990, 505, 1000, 508, 60, 10, false, true), // X + Y wrap
        ];
        for &(sx, sy, dx, dy, w, h, set_m, chk_m) in &blits {
            let e6 = u32::from(set_m) | (u32::from(chk_m) << 1);
            gpu.write_gp0(0xE600_0000 | e6);
            gpu.write_gp0(0x8000_0000);
            gpu.write_gp0(((sy as u32) << 16) | (sx as u32));
            gpu.write_gp0(((dy as u32) << 16) | (dx as u32));
            gpu.write_gp0(((h as u32) << 16) | (w as u32));

            let mask = if set_m { 0x8000 } else { 0 };
            for ry in 0..h {
                let srow = ((sy + ry) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let trow = ((dy + ry) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                for rx in 0..w {
                    let px = ref_vram[srow + ((sx + rx) & (VRAM_WIDTH - 1))];
                    let dst_idx = trow + ((dx + rx) & (VRAM_WIDTH - 1));
                    if !chk_m || (ref_vram[dst_idx] & 0x8000) == 0 {
                        ref_vram[dst_idx] = px | mask;
                    }
                }
            }
            assert_eq!(
                gpu.vram.as_slice(),
                ref_vram.as_slice(),
                "VRAM blit mismatch ({sx},{sy})->({dx},{dy}) {w}x{h} set={set_m} chk={chk_m}"
            );
        }

        // 3. CPU-to-VRAM uploads: even width, odd width, X wrap, mask bits.
        let uploads = [
            (32usize, 40usize, 10usize, 3usize, false, false),
            (1020, 510, 7, 4, true, false),
            (100, 100, 5, 3, true, true),
        ];
        for &(dx, dy, w, h, set_m, chk_m) in &uploads {
            let e6 = u32::from(set_m) | (u32::from(chk_m) << 1);
            gpu.write_gp0(0xE600_0000 | e6);
            gpu.write_gp0(0xA000_0000);
            gpu.write_gp0(((dy as u32) << 16) | (dx as u32));
            gpu.write_gp0(((h as u32) << 16) | (w as u32));

            let mask = if set_m { 0x8000 } else { 0 };
            let total_halfs = w * h;
            let total_words = total_halfs.div_ceil(2);
            let mut cx = 0usize;
            let mut cy = 0usize;
            for i in 0..total_words {
                let word = 0x1357_2468u32.wrapping_add((i as u32).wrapping_mul(0x0101_0305));
                gpu.write_gp0(word);
                for half in [word as u16, (word >> 16) as u16] {
                    if cy >= h {
                        break;
                    }
                    let vx = (dx + cx) & (VRAM_WIDTH - 1);
                    let vy = (dy + cy) & (VRAM_HEIGHT - 1);
                    let idx = vy * VRAM_WIDTH + vx;
                    if !chk_m || (ref_vram[idx] & 0x8000) == 0 {
                        ref_vram[idx] = half | mask;
                    }
                    cx += 1;
                    if cx >= w {
                        cx = 0;
                        cy += 1;
                    }
                }
            }
            assert_eq!(
                gpu.vram.as_slice(),
                ref_vram.as_slice(),
                "CPU-to-VRAM mismatch ({dx},{dy}) {w}x{h} set={set_m} chk={chk_m}"
            );
            assert_ne!(gpu.read_gpustat() & (1 << 26), 0, "GPU should return to Command mode");
        }
    }

    /// Minimal software-backed `GpuBackend` test double verifying the backend seam,
    /// `GP0(A0h)` buffering, `GP0(C0h)` readback sync, live attach/detach, and savestates.
    struct ShadowBackend {
        vram: Box<[u16; VRAM_HALFWORD_COUNT]>,
        cmds: usize,
        uploads: usize,
        syncs: usize,
        config: RenderConfig,
    }

    impl ShadowBackend {
        fn new() -> Self {
            Self {
                vram: vec![0u16; VRAM_HALFWORD_COUNT]
                    .into_boxed_slice()
                    .try_into()
                    .expect("exact VRAM size"),
                cmds: 0,
                uploads: 0,
                syncs: 0,
                config: RenderConfig::default(),
            }
        }
    }

    impl GpuBackend for ShadowBackend {
        fn push_cmd(&mut self, cmd: GpuDrawCmd) {
            self.cmds += 1;
            if let GpuDrawCmd::QuickFill { x, y, w, h, color15 } = cmd {
                for dy in 0..usize::from(h) {
                    let row = ((usize::from(y) + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    for dx in 0..usize::from(w) {
                        self.vram[row + ((usize::from(x) + dx) & (VRAM_WIDTH - 1))] = color15;
                    }
                }
            }
        }

        fn upload_rect_bytes(
            &mut self,
            dst_x: u16,
            dst_y: u16,
            w: u16,
            h: u16,
            set_mask_bit: bool,
            check_mask_bit: bool,
            bytes: &[u8],
        ) {
            self.uploads += 1;
            let mask = if set_mask_bit { 0x8000 } else { 0 };
            let halfs = bytes.as_chunks::<2>().0;
            for dy in 0..usize::from(h) {
                let row = ((usize::from(dst_y) + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                for dx in 0..usize::from(w) {
                    let idx = row + ((usize::from(dst_x) + dx) & (VRAM_WIDTH - 1));
                    if !check_mask_bit || (self.vram[idx] & 0x8000) == 0 {
                        let px = u16::from_le_bytes(halfs[dy * usize::from(w) + dx]);
                        self.vram[idx] = px | mask;
                    }
                }
            }
        }

        fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
            self.vram.copy_from_slice(vram);
        }

        fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]) {
            self.syncs += 1;
            vram.copy_from_slice(self.vram.as_slice());
        }

        fn set_config(&mut self, config: RenderConfig) {
            self.config = config;
        }

        fn config(&self) -> RenderConfig {
            self.config
        }

        fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize) {
            let s = self.config.scale.max(1) as usize;
            let w = info.width * s;
            let h = info.height * s;
            for px in out[..w * h * 4].as_chunks_mut::<4>().0 {
                *px = [1, 2, 3, 255];
            }
            (w, h)
        }

        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
    }

    #[test]
    fn gpu_backend_seam_forwards_commands_syncs_readbacks_and_roundtrips_savestate() {
        let mut gpu = Gpu::new();
        gpu.set_backend(Some(Box::new(ShadowBackend::new())));

        // GP0(02h) quick fill -> forwarded to backend.
        gpu.write_gp0(0x0200_00FF);
        gpu.write_gp0((8 << 16) | 16);
        gpu.write_gp0((4 << 16) | 16);

        // GP0(A0h) CPU-to-VRAM upload of 2x1 at (16, 8) with mask bit set.
        gpu.write_gp0(0xE600_0001);
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0((8 << 16) | 16);
        gpu.write_gp0((1 << 16) | 2);
        gpu.write_gp0(0x03E0_001F);

        // GP0(C0h) VRAM-to-CPU read must sync backend VRAM automatically.
        gpu.write_gp0(0xC000_0000);
        gpu.write_gp0((8 << 16) | 16);
        gpu.write_gp0((1 << 16) | 2);
        assert_eq!(gpu.read_gpuread(), 0x83E0_801F);

        // Savestate saved with backend attached loads cleanly into a software Gpu.
        let mut save_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut gpu, &mut save_io);
        let bytes = save_io.into_bytes();

        let mut sw = Gpu::new();
        let mut load_io = forge_state::StateIo::load(bytes);
        forge_state::Stateful::state(&mut sw, &mut load_io);
        assert!(load_io.failed().is_none());
        assert_eq!(sw.vram[8 * VRAM_WIDTH + 16], 0x801F);
        assert_eq!(sw.vram[8 * VRAM_WIDTH + 17], 0x83E0);
        assert_eq!(sw.vram[9 * VRAM_WIDTH + 16], 0x001F);

        // Detaching backend preserves synced VRAM.
        gpu.set_backend(None);
        assert_eq!(gpu.vram.as_slice(), sw.vram.as_slice());
    }

    #[test]
    fn gpu_output_resolution_respects_display_downsample_modes() {
        let mut gpu = Gpu::new();
        gpu.set_backend(Some(Box::new(ShadowBackend::new())));

        // 320x240 progressive.
        gpu.write_gp1(0x0800_0001);
        gpu.set_render_config(RenderConfig {
            scale: 4,
            downsample: DisplayDownsample::Off,
            ..RenderConfig::default()
        });
        assert_eq!(gpu.output_resolution(), (1280, 960));

        gpu.set_render_config(RenderConfig {
            scale: 4,
            downsample: DisplayDownsample::Box,
            ..RenderConfig::default()
        });
        assert_eq!(gpu.output_resolution(), (320, 240));

        gpu.set_render_config(RenderConfig {
            scale: 4,
            downsample: DisplayDownsample::Adaptive,
            ..RenderConfig::default()
        });
        assert_eq!(gpu.output_resolution(), (320, 240));

        // Switch to 640x480 interlaced: Adaptive preserves full 2x/4x scale while Box keeps 1x.
        gpu.write_gp1(0x0800_0027);
        assert_eq!(gpu.output_resolution(), (2560, 1920));

        gpu.set_render_config(RenderConfig {
            scale: 4,
            downsample: DisplayDownsample::Box,
            ..RenderConfig::default()
        });
        assert_eq!(gpu.output_resolution(), (640, 480));
    }

    fn setup_display_and_area(gpu: &mut Gpu) {
        gpu.write_gp1(0x0300_0000); // display enable
        gpu.write_gp1(0x0800_0001); // 320x240 15-bit
        gpu.write_gp1(0x0500_0000); // display origin (0, 0)
        gpu.write_gp0(0xE300_0000); // draw area top-left (0, 0)
        gpu.write_gp0(0xE400_0000 | (239 << 10) | 319); // draw area bottom-right (319, 239)
        gpu.write_gp0(0xE500_0000); // draw offset (0, 0)
        gpu.write_gp0(0xE100_0200); // DTD = 1 (dithering enabled)
    }

    #[test]
    fn no_dither_15bit_removes_bayer_pattern_on_gouraud_triangles() {
        let mut native = Gpu::new();
        let mut no_dither = Gpu::new();
        setup_display_and_area(&mut native);
        setup_display_and_area(&mut no_dither);

        assert!(native.tc_vram.is_none());
        no_dither.set_render_config(RenderConfig {
            color_precision: ColorPrecision::NoDither15Bit,
            ..RenderConfig::default()
        });
        assert!(no_dither.tc_vram.is_none());

        // Constant Gouraud quad with RGB = (127, 127, 127) and DTD=1:
        // Bayer offsets (-4..+3) push 127 across the 128 boundary (5-bit 15 vs 16).
        let quad = [
            0x387F_7F7Fu32,
            (10 << 16) | 10,
            0x007F_7F7F,
            (10 << 16) | 42,
            0x007F_7F7F,
            (42 << 16) | 10,
            0x007F_7F7F,
            (42 << 16) | 42,
        ];
        for &w in &quad {
            native.write_gp0(w);
            no_dither.write_gp0(w);
        }

        let mut native_vals = std::collections::BTreeSet::new();
        let mut nodither_vals = std::collections::BTreeSet::new();
        for y in 12..28 {
            for x in 12..28 {
                native_vals.insert(native.vram[y * VRAM_WIDTH + x]);
                nodither_vals.insert(no_dither.vram[y * VRAM_WIDTH + x]);
            }
        }
        assert!(native_vals.len() >= 2, "native 15-bit should dither across 5-bit boundary");
        assert_eq!(nodither_vals.len(), 1, "NoDither15Bit should produce a uniform 15-bit fill");
        assert_eq!(*nodither_vals.iter().next().unwrap(), (15u16) | (15u16 << 5) | (15u16 << 10));
    }

    #[test]
    fn truecolor_24bit_renders_smooth_gouraud_24bit_blend_and_clean_15bit_readback() {
        let mut gpu = Gpu::new();
        setup_display_and_area(&mut gpu);
        assert!(gpu.tc_vram.is_none(), "shadow buffer must not allocate when Off");

        gpu.set_render_config(RenderConfig {
            color_precision: ColorPrecision::TrueColor24Bit,
            ..RenderConfig::default()
        });
        assert!(gpu.tc_vram.is_some());

        // 1. Horizontal Gouraud quad ramping R from 0 to 255 over 256 pixels.
        let grad_quad = [
            0x3800_0000u32, // v0: (0,0,0)
            (10 << 16) | 10,
            0x0000_00FF, // v1: (255,0,0)
            (10 << 16) | 266,
            0x0000_0000, // v2: (0,0,0)
            (40 << 16) | 10,
            0x0000_00FF, // v3: (255,0,0)
            (40 << 16) | 266,
        ];
        for &w in &grad_quad {
            gpu.write_gp0(w);
        }

        let mut rgba = Vec::new();
        let (w, h) = gpu.present_rgba(&mut rgba);
        assert_eq!((w, h), (320, 240));
        let mut distinct_r = std::collections::BTreeSet::new();
        for x in 10..266 {
            let off = (20 * w + x) * 4;
            distinct_r.insert(rgba[off]);
            assert_eq!(rgba[off + 3], 255);
        }
        assert!(
            distinct_r.len() > 200,
            "expected smooth 8-bit Gouraud gradient (>200 levels), got {}",
            distinct_r.len()
        );

        // 2. 24-bit semi-transparency blend (mode 0: 0.5*B + 0.5*F) with non-5-bit-aligned RGB.
        // Draw opaque background (100, 140, 200) at (20, 80) 16x16.
        gpu.write_gp0(0x60C8_8C64);
        gpu.write_gp0((80 << 16) | 20);
        gpu.write_gp0((16 << 16) | 16);
        // Draw semi-transparent foreground (50, 20, 40) over it (E1 mode 0).
        gpu.write_gp0(0xE100_0000);
        gpu.write_gp0(0x6228_1432);
        gpu.write_gp0((80 << 16) | 20);
        gpu.write_gp0((16 << 16) | 16);

        gpu.present_rgba(&mut rgba);
        let blend_off = (84 * w + 24) * 4;
        assert_eq!(
            &rgba[blend_off..blend_off + 4],
            &[75, 80, 120, 255],
            "expected exact 24-bit semi-transparent average"
        );

        // 3. Canonical 15-bit VRAM readback via GP0(C0h) matches downsampled RGB555.
        let expected_15 = ((75u16 >> 3) | ((80u16 >> 3) << 5) | ((120u16 >> 3) << 10)) as u32;
        gpu.write_gp0(0xC000_0000);
        gpu.write_gp0((84 << 16) | 24);
        gpu.write_gp0((1 << 16) | 2);
        assert_eq!(gpu.read_gpuread(), expected_15 | (expected_15 << 16));

        // 4. Switching back to Native15Bit releases the shadow buffer.
        gpu.set_render_config(RenderConfig::default());
        assert!(gpu.tc_vram.is_none());
    }

    struct MockVramBackend {
        vram: Box<[u16; VRAM_HALFWORD_COUNT]>,
        quick_fills: usize,
    }

    impl MockVramBackend {
        fn new() -> Self {
            Self {
                vram: vec![0u16; VRAM_HALFWORD_COUNT]
                    .into_boxed_slice()
                    .try_into()
                    .expect("exact VRAM size"),
                quick_fills: 0,
            }
        }
    }

    impl GpuBackend for MockVramBackend {
        fn push_cmd(&mut self, cmd: GpuDrawCmd) {
            if let GpuDrawCmd::QuickFill { x, y, w, h, color15 } = cmd {
                self.quick_fills += 1;
                for dy in 0..usize::from(h) {
                    let vy = (usize::from(y) + dy) & (VRAM_HEIGHT - 1);
                    for dx in 0..usize::from(w) {
                        let vx = (usize::from(x) + dx) & (VRAM_WIDTH - 1);
                        self.vram[vy * VRAM_WIDTH + vx] = color15;
                    }
                }
            }
        }

        fn upload_rect_bytes(
            &mut self,
            dst_x: u16,
            dst_y: u16,
            w: u16,
            h: u16,
            set_mask_bit: bool,
            check_mask_bit: bool,
            bytes: &[u8],
        ) {
            let mask = if set_mask_bit { 0x8000 } else { 0 };
            for dy in 0..usize::from(h) {
                let vy = (usize::from(dst_y) + dy) & (VRAM_HEIGHT - 1);
                for dx in 0..usize::from(w) {
                    let vx = (usize::from(dst_x) + dx) & (VRAM_WIDTH - 1);
                    let off = (dy * usize::from(w) + dx) * 2;
                    let half = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    let idx = vy * VRAM_WIDTH + vx;
                    if !check_mask_bit || (self.vram[idx] & 0x8000) == 0 {
                        self.vram[idx] = half | mask;
                    }
                }
            }
        }

        fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
            self.vram.copy_from_slice(vram);
        }

        fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]) {
            vram.copy_from_slice(&self.vram[..]);
        }

        fn read_display_rgba_into(
            &mut self,
            _info: DisplayInfo,
            _out: &mut [u8],
        ) -> (usize, usize) {
            (0, 0)
        }

        fn set_config(&mut self, _config: RenderConfig) {}

        fn config(&self) -> RenderConfig {
            RenderConfig::default()
        }

        fn as_any_mut(&mut self) -> &mut (dyn core::any::Any + 'static) {
            self
        }
    }

    #[test]
    fn backend_mid_upload_savestate_and_sync_keep_gp0_in_sync() {
        // Upload a 10x4 rectangle (40 halfwords = 20 32-bit words) starting at (32, 16),
        // split across a savestate save/load AND a mid-upload sync_vram(), followed immediately
        // by a GP0(02h) QuickFill that must NOT be swallowed as pixel data.
        let mut pixels = [0u16; 40];
        for (i, slot) in pixels.iter_mut().enumerate() {
            *slot = 0x0400 | (i as u16 + 1);
        }
        let mut words = [0u32; 20];
        for i in 0..20 {
            words[i] = u32::from(pixels[i * 2]) | (u32::from(pixels[i * 2 + 1]) << 16);
        }

        let mut gpu = Gpu::new();
        gpu.set_backend(Some(Box::new(MockVramBackend::new())));
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0((16 << 16) | 32);
        gpu.write_gp0((4 << 16) | 10);

        // Send 7 words (14 halfwords = 1 full row + 4 halfwords into row 1), then save state.
        for &w in &words[..7] {
            gpu.write_gp0(w);
        }
        let mut save_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut gpu, &mut save_io);
        let saved = save_io.into_bytes();

        // Load state onto a fresh GPU with a backend attached and send 5 more words, sync_vram,
        // then stream the final 8 words + QuickFill via write_gp0_bytes.
        let mut restored = Gpu::new();
        restored.set_backend(Some(Box::new(MockVramBackend::new())));
        let mut load_io = forge_state::StateIo::load(saved);
        forge_state::Stateful::state(&mut restored, &mut load_io);
        assert!(load_io.failed().is_none());

        for &w in &words[7..12] {
            restored.write_gp0(w);
        }
        restored.sync_vram();

        let mut tail_bytes = Vec::new();
        for &w in &words[12..] {
            tail_bytes.extend_from_slice(&w.to_le_bytes());
        }
        // Immediately follow with GP0(02h) QuickFill at (64, 64) 16x4 with pure red (0x001F).
        for &w in &[0x0200_00FFu32, (64 << 16) | 64, (4 << 16) | 16] {
            tail_bytes.extend_from_slice(&w.to_le_bytes());
        }
        restored.write_gp0_bytes(&tail_bytes);
        restored.sync_vram();

        assert!(matches!(restored.mode, Gp0Mode::Command));
        for dy in 0..4usize {
            for dx in 0..10usize {
                let got = restored.vram[(16 + dy) * VRAM_WIDTH + (32 + dx)];
                let exp = pixels[dy * 10 + dx];
                assert_eq!(got, exp, "upload mismatch at ({dx},{dy})");
            }
        }
        assert_eq!(
            restored.vram[64 * VRAM_WIDTH + 64],
            0x001F,
            "QuickFill after split CpuToVram upload must execute cleanly"
        );
        let mock =
            restored.backend_mut().unwrap().as_any_mut().downcast_mut::<MockVramBackend>().unwrap();
        assert_eq!(mock.quick_fills, 1);
    }

    #[test]
    fn polyline_requires_two_vertices_before_honoring_terminator() {
        let mut gpu = Gpu::new();
        setup_display_and_area(&mut gpu);

        // Flat polyline (0x48) whose first two vertices have bits 12..15 / 28..31 == 0x5
        // (so `(word & 0xF000_F000) == 0x5000_5000`, which must NOT terminate before 2 vertices).
        // Low 11 bits sign-extended: 0x500A -> +10, 0x5014 -> +20.
        gpu.write_gp0(0x4800_00FF); // Red flat polyline
        gpu.write_gp0(0x500A_500A); // v0 = (10, 10)
        gpu.write_gp0(0x5014_5014); // v1 = (20, 20)
        gpu.write_gp0(0x5555_5555); // Terminator after 2 vertices
        // Immediately follow with QuickFill at (80, 80) 16x2 green (0x03E0).
        gpu.write_gp0(0x0200_FF00);
        gpu.write_gp0((80 << 16) | 80);
        gpu.write_gp0((2 << 16) | 16);

        assert!(matches!(gpu.mode, Gp0Mode::Command));
        assert_eq!(gpu.vram[10 * VRAM_WIDTH + 10], 0x001F, "polyline start pixel");
        assert_eq!(gpu.vram[15 * VRAM_WIDTH + 15], 0x001F, "polyline mid pixel");
        assert_eq!(gpu.vram[20 * VRAM_WIDTH + 20], 0x001F, "polyline end pixel");
        assert_eq!(
            gpu.vram[80 * VRAM_WIDTH + 80],
            0x03E0,
            "GP0 command after polyline terminator must stay in sync"
        );
    }
}
