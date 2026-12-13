//! Exact 1x PlayStation software rasterizer: triangles, quads, lines, rectangles,
//! 4/8/15-bit textures with CLUT and texture window, modulation, 4x4 Bayer
//! dithering, 4 semi-transparency blend modes, and mask bit handling.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Graphics
//! Processing Unit (GPU).

use crate::{Gpu, VRAM_HEIGHT, VRAM_WIDTH};

/// PlayStation 4x4 Bayer dithering offset table (`[y & 3][x & 3]`).
const DITHER: [[i32; 4]; 4] = [[-4, 0, -3, 1], [2, -2, 3, -1], [-3, 1, -4, 0], [3, -1, 2, -2]];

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

/// 2D edge function `(b - a) x (p - a)`.
#[inline(always)]
const fn edge(ax: i32, ay: i32, bx: i32, by: i32, px: i32, py: i32) -> i64 {
    (bx - ax) as i64 * (py - ay) as i64 - (by - ay) as i64 * (px - ax) as i64
}

/// Top-left edge tie-breaker bias in `+Y down` screen coordinates (where positive
/// `edge(a, b, p)` corresponds to clockwise winding):
/// - Top horizontal edges run left-to-right (`ay == by && bx > ax`) -> `0` (included)
/// - Left edges run bottom-to-top (`by < ay`) -> `0` (included)
/// - Bottom and right edges -> `-1` (excluded)
#[inline(always)]
const fn edge_bias(ax: i32, ay: i32, bx: i32, by: i32) -> i64 {
    if (ay == by && bx > ax) || by < ay { 0 } else { -1 }
}

impl Gpu {
    /// Sample a texel at `(u, v)` using `tex` (applying texture window and CLUT lookup).
    #[inline(always)]
    fn sample_texel(&self, tex: &TexParams, u: i32, v: i32) -> u16 {
        let tu = ((u as u8) & tex.win_mask_x) | tex.win_off_x;
        let tv = ((v as u8) & tex.win_mask_y) | tex.win_off_y;
        let vy = (tex.page_y + usize::from(tv)) & (VRAM_HEIGHT - 1);
        let row = vy * VRAM_WIDTH;

        match tex.depth {
            // 4-bit CLUT
            0 => {
                let vx = (tex.page_x + usize::from(tu >> 2)) & (VRAM_WIDTH - 1);
                let word = self.vram[row + vx];
                let idx = usize::from((word >> ((tu & 3) * 4)) & 0xF);
                let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                self.vram[tex.clut_y * VRAM_WIDTH + cx]
            }
            // 8-bit CLUT
            1 => {
                let vx = (tex.page_x + usize::from(tu >> 1)) & (VRAM_WIDTH - 1);
                let word = self.vram[row + vx];
                let idx = usize::from((word >> ((tu & 1) * 8)) & 0xFF);
                let cx = (tex.clut_x + idx) & (VRAM_WIDTH - 1);
                self.vram[tex.clut_y * VRAM_WIDTH + cx]
            }
            // 15-bit direct
            _ => {
                let vx = (tex.page_x + usize::from(tu)) & (VRAM_WIDTH - 1);
                self.vram[row + vx]
            }
        }
    }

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
        let idx = y * VRAM_WIDTH + x;
        let bg = self.vram[idx];
        if self.check_mask_bit && (bg & 0x8000) != 0 {
            return;
        }

        if dither {
            let d = DITHER[y & 3][x & 3];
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
        // Compute signed area (2x triangle area). Orient CCW (positive area) for half-space tests.
        let mut area = edge(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if area == 0 {
            return;
        }
        if area < 0 {
            core::mem::swap(&mut v1, &mut v2);
            area = -area;
        }

        // Hardware vertex span limit: reject triangles wider than 1023 or taller than 511.
        let raw_min_x = v0.x.min(v1.x).min(v2.x);
        let raw_max_x = v0.x.max(v1.x).max(v2.x);
        let raw_min_y = v0.y.min(v1.y).min(v2.y);
        let raw_max_y = v0.y.max(v1.y).max(v2.y);
        if (raw_max_x - raw_min_x) >= 1024 || (raw_max_y - raw_min_y) >= 512 {
            return;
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
        let a12 = (v1.y - v2.y) as i64;
        let b12 = (v2.x - v1.x) as i64;
        let a20 = (v2.y - v0.y) as i64;
        let b20 = (v0.x - v2.x) as i64;
        let a01 = (v0.y - v1.y) as i64;
        let b01 = (v1.x - v0.x) as i64;

        let bias0 = edge_bias(v1.x, v1.y, v2.x, v2.y);
        let bias1 = edge_bias(v2.x, v2.y, v0.x, v0.y);
        let bias2 = edge_bias(v0.x, v0.y, v1.x, v1.y);

        // Polygons are dithered only when DTD is set AND (Gouraud or modulated texture).
        let dither = self.dither && (gouraud || (textured && !raw_tex));
        let blend_mode = if textured { tex.blend_mode } else { self.semi_trans_mode };

        // Precompute fixed-point attribute gradients (20.12 fixed point) once per triangle
        // so the inner pixel loop has zero divisions!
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

        // Evaluate edge functions at (min_x, min_y).
        let mut w0_row = edge(v1.x, v1.y, v2.x, v2.y, min_x, min_y);
        let mut w1_row = edge(v2.x, v2.y, v0.x, v0.y, min_x, min_y);
        let mut w2_row = edge(v0.x, v0.y, v1.x, v1.y, min_x, min_y);

        // Evaluate starting interpolated attributes at (min_x, min_y) in 20.12 fixed point
        // with +0.5 (0x800) rounding bias matching hardware interpolation centers.
        let mut r_row = if gouraud {
            (((v0.r as i64 * w0_row + v1.r as i64 * w1_row + v2.r as i64 * w2_row) << 12) / area)
                as i32
                + 0x800
        } else {
            v0.r << 12
        };
        let mut g_row = if gouraud {
            (((v0.g as i64 * w0_row + v1.g as i64 * w1_row + v2.g as i64 * w2_row) << 12) / area)
                as i32
                + 0x800
        } else {
            v0.g << 12
        };
        let mut b_row = if gouraud {
            (((v0.b as i64 * w0_row + v1.b as i64 * w1_row + v2.b as i64 * w2_row) << 12) / area)
                as i32
                + 0x800
        } else {
            v0.b << 12
        };
        let mut u_row = if textured {
            (((v0.u as i64 * w0_row + v1.u as i64 * w1_row + v2.u as i64 * w2_row) << 12) / area)
                as i32
                + 0x800
        } else {
            0
        };
        let mut v_row = if textured {
            (((v0.v as i64 * w0_row + v1.v as i64 * w1_row + v2.v as i64 * w2_row) << 12) / area)
                as i32
                + 0x800
        } else {
            0
        };

        // Precompute flat untextured packed pixel for the fastest common path.
        let flat_pixel = if !textured && !gouraud && !semi_trans && !dither {
            let mask = if self.set_mask_bit { 0x8000 } else { 0 };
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
                        if !self.check_mask_bit || (self.vram[idx] & 0x8000) == 0 {
                            self.vram[idx] = px;
                        }
                    } else if textured {
                        let texel = self.sample_texel(tex, u_cur >> 12, v_cur >> 12);
                        if texel != 0 {
                            let tex_stp = texel & 0x8000;
                            let do_blend = semi_trans && tex_stp != 0;
                            if raw_tex {
                                // Raw texture: bypass modulation & dithering.
                                let tr = i32::from(texel & 0x1F);
                                let tg = i32::from((texel >> 5) & 0x1F);
                                let tb = i32::from((texel >> 10) & 0x1F);
                                let idx = (y as usize) * VRAM_WIDTH + (x as usize);
                                let bg = self.vram[idx];
                                if !self.check_mask_bit || (bg & 0x8000) == 0 {
                                    let (fr, fg, fb) = if do_blend {
                                        blend_5bit(bg, tr, tg, tb, blend_mode)
                                    } else {
                                        (tr, tg, tb)
                                    };
                                    let mask = tex_stp | if self.set_mask_bit { 0x8000 } else { 0 };
                                    self.vram[idx] = pack_rgb555(fr, fg, fb, mask);
                                }
                            } else {
                                let sr = (r_cur >> 12).clamp(0, 255);
                                let sg = (g_cur >> 12).clamp(0, 255);
                                let sb = (b_cur >> 12).clamp(0, 255);
                                let mr = ((i32::from(texel & 0x1F) * sr) >> 4).min(255);
                                let mg = ((i32::from((texel >> 5) & 0x1F) * sg) >> 4).min(255);
                                let mb = ((i32::from((texel >> 10) & 0x1F) * sb) >> 4).min(255);
                                self.plot_pixel(
                                    x as usize, y as usize, mr, mg, mb, do_blend, blend_mode,
                                    dither, tex_stp,
                                );
                            }
                        }
                    } else {
                        let sr = (r_cur >> 12).clamp(0, 255);
                        let sg = (g_cur >> 12).clamp(0, 255);
                        let sb = (b_cur >> 12).clamp(0, 255);
                        self.plot_pixel(
                            x as usize, y as usize, sr, sg, sb, semi_trans, blend_mode, dither, 0,
                        );
                    }
                } else if entered {
                    // Triangles are convex: once we exit the span on this scanline, we are done.
                    break;
                }

                w0 += a12;
                w1 += a20;
                w2 += a01;
                if needs_rgb && gouraud {
                    r_cur += r_dx;
                    g_cur += g_dx;
                    b_cur += b_dx;
                }
                if textured {
                    u_cur += u_dx;
                    v_cur += v_dx;
                }
            }

            w0_row += b12;
            w1_row += b20;
            w2_row += b01;
            if gouraud {
                r_row += r_dy;
                g_row += g_dy;
                b_row += b_dy;
            }
            if textured {
                u_row += u_dy;
                v_row += v_dy;
            }
        }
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

        let dither = self.dither;
        let blend_mode = self.semi_trans_mode;
        let steps = dx.max(dy);

        if steps == 0 {
            if v0.x >= clip_x1 && v0.x <= clip_x2 && v0.y >= clip_y1 && v0.y <= clip_y2 {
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
                self.plot_pixel(
                    px as usize,
                    py as usize,
                    ((r >> 12) as i32).clamp(0, 255),
                    ((g >> 12) as i32).clamp(0, 255),
                    ((b >> 12) as i32).clamp(0, 255),
                    semi_trans,
                    blend_mode,
                    dither,
                    0,
                );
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

        let blend_mode = self.semi_trans_mode;
        let du = if self.tex_rect_x_flip { -1 } else { 1 };
        let dv = if self.tex_rect_y_flip { -1 } else { 1 };
        // Hardware v2 GPU textured-rectangle X-flip starts 1 texel ahead (`u0 + 1 - dx`).
        let u_start = if self.tex_rect_x_flip { u0 + 1 } else { u0 };

        // Fast path for flat opaque untextured rectangle.
        if !textured && !semi_trans {
            let mask = if self.set_mask_bit { 0x8000 } else { 0 };
            let px = pack_rgb555(r >> 3, g >> 3, b >> 3, mask);
            for y in min_y..=max_y {
                let row = (y as usize) * VRAM_WIDTH;
                if !self.check_mask_bit {
                    self.vram[row + (min_x as usize)..=row + (max_x as usize)].fill(px);
                } else {
                    for x in min_x..=max_x {
                        let slot = &mut self.vram[row + (x as usize)];
                        if (*slot & 0x8000) == 0 {
                            *slot = px;
                        }
                    }
                }
            }
            return;
        }

        for y in min_y..=max_y {
            let tv = v0 + (y - y0) * dv;
            for x in min_x..=max_x {
                if textured {
                    let tu = u_start + (x - x0) * du;
                    let texel = self.sample_texel(tex, tu, tv);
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
                        let bg = self.vram[idx];
                        if !self.check_mask_bit || (bg & 0x8000) == 0 {
                            let (fr, fg, fb) = if do_blend {
                                blend_5bit(bg, tr, tg, tb, blend_mode)
                            } else {
                                (tr, tg, tb)
                            };
                            let mask = tex_stp | if self.set_mask_bit { 0x8000 } else { 0 };
                            self.vram[idx] = pack_rgb555(fr, fg, fb, mask);
                        }
                    } else {
                        let mr = ((i32::from(texel & 0x1F) * r) >> 4).min(255);
                        let mg = ((i32::from((texel >> 5) & 0x1F) * g) >> 4).min(255);
                        let mb = ((i32::from((texel >> 10) & 0x1F) * b) >> 4).min(255);
                        // Rectangles are never dithered on real hardware.
                        self.plot_pixel(
                            x as usize, y as usize, mr, mg, mb, do_blend, blend_mode, false,
                            tex_stp,
                        );
                    }
                } else {
                    self.plot_pixel(
                        x as usize, y as usize, r, g, b, semi_trans, blend_mode, false, 0,
                    );
                }
            }
        }
    }
}
