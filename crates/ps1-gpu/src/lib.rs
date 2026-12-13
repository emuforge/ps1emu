//! PlayStation GPU: 1 MiB VRAM (1024x512x16-bit), GP0/GP1 command processor,
//! GPUSTAT, VRAM blits, display readout, and exact 1x software rasterizer.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Graphics
//! Processing Unit (GPU).
#![forbid(unsafe_code)]

mod raster;

use raster::{Vertex, sign_extend_11, unpack_rgb};

/// VRAM width in 16-bit pixels.
pub const VRAM_WIDTH: usize = 1024;

/// VRAM height in scanlines.
pub const VRAM_HEIGHT: usize = 512;

/// Total VRAM size in 16-bit halfwords (`512 * 1024 = 524_288`, 1 MiB).
pub const VRAM_HALFWORD_COUNT: usize = VRAM_WIDTH * VRAM_HEIGHT;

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
        has_prev: bool,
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
#[derive(Clone)]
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
}

impl forge_state::Stateful for Gp0Mode {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Command => 0u8,
            Self::CpuToVram { .. } => 1,
            Self::Polyline { .. } => 2,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Command,
                1 => {
                    Self::CpuToVram { dst_x: 0, dst_y: 0, width: 0, height: 0, cur_x: 0, cur_y: 0 }
                }
                2 => Self::Polyline {
                    gouraud: false,
                    semi_trans: false,
                    has_prev: false,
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
                has_prev,
                expecting_color,
                pending_color,
                prev,
            } => {
                io.io(gouraud);
                io.io(semi_trans);
                io.io(has_prev);
                io.io(expecting_color);
                io.io(pending_color);
                io.io(prev);
            }
        }
    }
}

forge_state::state_struct!(VramRead { active, src_x, src_y, width, height, cur_x, cur_y });
forge_state::state_struct!(Gpu {
    vram,
    gpuread,
    irq_flag,
    irq_edge,
    cmd_buf,
    cmd_len,
    cmd_expected,
    mode,
    vram_read,
    tpage_x,
    tpage_y,
    semi_trans_mode,
    tex_depth,
    dither,
    draw_to_display,
    tpage_y2,
    tex_rect_x_flip,
    tex_rect_y_flip,
    texwin_mask_x,
    texwin_mask_y,
    texwin_off_x,
    texwin_off_y,
    draw_area_x1,
    draw_area_y1,
    draw_area_x2,
    draw_area_y2,
    draw_offset_x,
    draw_offset_y,
    set_mask_bit,
    check_mask_bit,
    display_disabled,
    dma_direction,
    allow_tex_disable,
    display_vram_x,
    display_vram_y,
    display_horiz_x1,
    display_horiz_x2,
    display_vert_y1,
    display_vert_y2,
    hres1,
    hres2,
    vres_480,
    pal_mode,
    rgb24_display,
    interlace,
    reverse_flag,
    odd_line,
    interlace_field,
});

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
        };
        gpu.soft_reset();
        gpu
    }

    /// Hard reset GPU registers and clear VRAM.
    pub fn reset(&mut self) {
        self.vram.fill(0);
        self.gpuread = 0;
        self.odd_line = false;
        self.interlace_field = true;
        self.allow_tex_disable = false;
        self.soft_reset();
    }

    /// Soft reset (`GP1(00h)`): resets registers and FIFO while preserving VRAM contents.
    pub fn soft_reset(&mut self) {
        self.irq_flag = false;
        self.irq_edge = false;
        self.cmd_len = 0;
        self.cmd_expected = 0;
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
        if self.vres_480 && self.interlace {
            // In 480i interlaced mode, GPUSTAT.31 tracks the active field parity
            // (0 = even, 1 = odd), toggling cleanly at VBlank start.
            self.odd_line = self.interlace_field;
        } else if in_vblank {
            self.odd_line = false;
        } else {
            self.odd_line = (scanline & 1) != 0;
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

    /// Write a 32-bit command or data word to `GP0` (`0x1F80_1810`).
    pub fn write_gp0(&mut self, word: u32) {
        match self.mode {
            Gp0Mode::CpuToVram { dst_x, dst_y, width, height, mut cur_x, mut cur_y } => {
                for half in [word as u16, (word >> 16) as u16] {
                    let vx = (dst_x + cur_x) & (VRAM_WIDTH - 1);
                    let vy = (dst_y + cur_y) & (VRAM_HEIGHT - 1);
                    let idx = vy * VRAM_WIDTH + vx;
                    if !self.check_mask_bit || (self.vram[idx] & 0x8000) == 0 {
                        let mask = if self.set_mask_bit { 0x8000 } else { 0 };
                        self.vram[idx] = half | mask;
                    }
                    cur_x += 1;
                    if cur_x >= width {
                        cur_x = 0;
                        cur_y += 1;
                        if cur_y >= height {
                            self.mode = Gp0Mode::Command;
                            return;
                        }
                    }
                }
                self.mode = Gp0Mode::CpuToVram { dst_x, dst_y, width, height, cur_x, cur_y };
            }
            Gp0Mode::Polyline {
                gouraud,
                semi_trans,
                mut has_prev,
                mut expecting_color,
                mut pending_color,
                mut prev,
            } => {
                // Polyline terminates on (word & 0xF000_F000) == 0x5000_5000 at start of vertex.
                let at_vertex_start = !gouraud || expecting_color;
                if at_vertex_start && (word & 0xF000_F000) == 0x5000_5000 {
                    self.mode = Gp0Mode::Command;
                    return;
                }
                if gouraud && expecting_color {
                    pending_color = unpack_rgb(word);
                    expecting_color = false;
                } else {
                    let v = Vertex {
                        x: sign_extend_11(word) + self.draw_offset_x,
                        y: sign_extend_11(word >> 16) + self.draw_offset_y,
                        r: pending_color.0,
                        g: pending_color.1,
                        b: pending_color.2,
                        u: 0,
                        v: 0,
                    };
                    if has_prev {
                        self.draw_line(prev, v, gouraud, semi_trans);
                    }
                    prev = v;
                    has_prev = true;
                    expecting_color = gouraud;
                }
                self.mode = Gp0Mode::Polyline {
                    gouraud,
                    semi_trans,
                    has_prev,
                    expecting_color,
                    pending_color,
                    prev,
                };
            }
            Gp0Mode::Command => {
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
                        has_prev: false,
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
                for dy in 0..h {
                    let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    for dx in 0..w {
                        let vx = (x0 + dx) & (VRAM_WIDTH - 1);
                        self.vram[row + vx] = fill;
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

                    let xy = self.cmd_buf[idx];
                    idx += 1;
                    let x = sign_extend_11(xy) + self.draw_offset_x;
                    let y = sign_extend_11(xy >> 16) + self.draw_offset_y;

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
                self.draw_triangle(
                    verts[0], verts[1], verts[2], gouraud, textured, raw_tex, semi_trans, &tex,
                );
                if quad {
                    self.draw_triangle(
                        verts[1], verts[2], verts[3], gouraud, textured, raw_tex, semi_trans, &tex,
                    );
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
                self.draw_line(v0, v1, gouraud, semi_trans);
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
                self.draw_rect(x0, y0, w, h, r, g, b, u0, v0, textured, raw_tex, semi_trans, &tex);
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
                let mask = if self.set_mask_bit { 0x8000 } else { 0 };
                for dy in 0..h {
                    let sy = ((src_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    let ty = ((dst_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                    for dx in 0..w {
                        let sx = (src_x + dx) & (VRAM_WIDTH - 1);
                        let tx = (dst_x + dx) & (VRAM_WIDTH - 1);
                        let pixel = self.vram[sy + sx];
                        let dst_idx = ty + tx;
                        if !self.check_mask_bit || (self.vram[dst_idx] & 0x8000) == 0 {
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
                self.mode = Gp0Mode::CpuToVram { dst_x, dst_y, width, height, cur_x: 0, cur_y: 0 };
            }
            // VRAM-to-CPU blit (0xC0..=0xDF)
            6 => {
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
                self.cmd_len = 0;
                self.cmd_expected = 0;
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

        let mut s = 0u32;
        s |= u32::from(self.tpage_x & 0xF);
        s |= u32::from(self.tpage_y & 1) << 4;
        s |= u32::from(self.semi_trans_mode & 3) << 5;
        s |= u32::from(self.tex_depth & 3) << 7;
        s |= u32::from(self.dither) << 9;
        s |= u32::from(self.draw_to_display) << 10;
        s |= u32::from(self.set_mask_bit) << 11;
        s |= u32::from(self.check_mask_bit) << 12;
        s |= u32::from(self.interlace_field) << 13;
        s |= u32::from(self.reverse_flag) << 14;
        s |= u32::from(self.tpage_y2) << 15;
        s |= u32::from(self.hres2) << 16;
        s |= u32::from(self.hres1 & 3) << 17;
        s |= u32::from(self.vres_480) << 19;
        s |= u32::from(self.pal_mode) << 20;
        s |= u32::from(self.rgb24_display) << 21;
        s |= u32::from(self.interlace) << 22;
        s |= u32::from(self.display_disabled) << 23;
        s |= u32::from(self.irq_flag) << 24;
        s |= u32::from(dreq) << 25;
        s |= u32::from(ready_cmd) << 26;
        s |= u32::from(ready_vram_to_cpu) << 27;
        s |= u32::from(ready_dma_block) << 28;
        s |= u32::from(self.dma_direction & 3) << 29;
        s |= u32::from(self.odd_line) << 31;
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
        let base_y = usize::from(self.display_vram_y);

        if self.rgb24_display {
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
        } else {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 3;
                for x in 0..width {
                    let px = self.vram[row + ((base_x + x) & (VRAM_WIDTH - 1))];
                    let r = ((px & 0x1F) << 3) as u8;
                    let g = (((px >> 5) & 0x1F) << 3) as u8;
                    let b = (((px >> 10) & 0x1F) << 3) as u8;
                    let d = dst_row + x * 3;
                    out[d] = r | (r >> 5);
                    out[d + 1] = g | (g >> 5);
                    out[d + 2] = b | (b >> 5);
                }
            }
        }

        (width, height)
    }

    /// Render the active display region into an `RGBA8888` byte buffer (`width * height * 4`),
    /// returning `(width, height)`.
    pub fn read_display_rgba(&self, out: &mut Vec<u8>) -> (usize, usize) {
        let (width, height) = self.display_resolution();
        out.resize(width * height * 4, 0);
        if self.display_disabled {
            for px in out.as_chunks_mut::<4>().0 {
                *px = [0, 0, 0, 255];
            }
            return (width, height);
        }

        let base_x = usize::from(self.display_vram_x);
        let base_y = usize::from(self.display_vram_y);

        if self.rgb24_display {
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
        } else {
            for y in 0..height {
                let row = ((base_y + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let px = self.vram[row + ((base_x + x) & (VRAM_WIDTH - 1))];
                    let r = ((px & 0x1F) << 3) as u8;
                    let g = (((px >> 5) & 0x1F) << 3) as u8;
                    let b = (((px >> 10) & 0x1F) << 3) as u8;
                    let d = dst_row + x * 4;
                    out[d] = r | (r >> 5);
                    out[d + 1] = g | (g >> 5);
                    out[d + 2] = b | (b >> 5);
                    out[d + 3] = 255;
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
}
