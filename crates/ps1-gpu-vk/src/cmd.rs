//! Packing of [`ps1_gpu::GpuDrawCmd`] into `std430`-compatible [`GpuPrim`] records
//! and 64x32 tile hazard masks (16x16 1x-pixel tiles across 1024x512 VRAM).

use ps1_gpu::{
    GpuDrawCmd, TexParams, VRAM_HEIGHT, VRAM_WIDTH, Vertex, div_by_area_exact, edge_bias_i32,
    edge_i32,
};

pub(crate) const PRIM_QUICK_FILL: u32 = 0;
pub(crate) const PRIM_TRIANGLE: u32 = 1;
pub(crate) const PRIM_LINE: u32 = 2;
pub(crate) const PRIM_RECT: u32 = 3;

pub(crate) const FLAG_GOURAUD: u32 = 1 << 0;
pub(crate) const FLAG_TEXTURED: u32 = 1 << 1;
pub(crate) const FLAG_RAW_TEX: u32 = 1 << 2;
pub(crate) const FLAG_SEMI_TRANS: u32 = 1 << 3;
pub(crate) const FLAG_DITHER: u32 = 1 << 4;
pub(crate) const FLAG_SET_MASK: u32 = 1 << 5;
pub(crate) const FLAG_CHECK_MASK: u32 = 1 << 6;
pub(crate) const FLAG_TEX_X_FLIP: u32 = 1 << 7;
pub(crate) const FLAG_TEX_Y_FLIP: u32 = 1 << 8;
pub(crate) const FLAG_HAS_TEXWIN: u32 = 1 << 13;
pub(crate) const FLAG_CONST_RGB: u32 = 1 << 14;
pub(crate) const FLAG_LINE_Y_MAJOR: u32 = 1 << 15;

/// Size in bytes of one packed [`GpuPrim`] (40 x 32-bit words = 160 bytes).
pub(crate) const GPU_PRIM_WORDS: usize = 40;
pub(crate) const GPU_PRIM_BYTES: usize = GPU_PRIM_WORDS * 4;

/// 64x32 bitmask of 16x16-pixel tiles across 1024x512 VRAM (256 bytes).
#[derive(Clone, Copy, Default)]
pub(crate) struct TileMask {
    rows: [u64; 32],
}

impl TileMask {
    /// Mark all 16x16 tiles overlapping inclusive 1x pixel rectangle `[x0..=x1] x [y0..=y1]`.
    #[inline]
    pub(crate) fn set_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let tx0 = (x0.clamp(0, (VRAM_WIDTH - 1) as i32) >> 4) as u32;
        let tx1 = (x1.clamp(0, (VRAM_WIDTH - 1) as i32) >> 4) as u32;
        let ty0 = (y0.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 4) as usize;
        let ty1 = (y1.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 4) as usize;
        let width = tx1 - tx0 + 1;
        let row_bits = if width >= 64 { u64::MAX } else { ((1u64 << width) - 1) << tx0 };
        for row in &mut self.rows[ty0..=ty1] {
            *row |= row_bits;
        }
    }

    /// Mark all tiles overlapping a wrapping 1x VRAM rectangle `(x, y, w, h)`.
    pub(crate) fn set_wrapping_rect(&mut self, x: usize, y: usize, w: usize, h: usize) {
        if w == 0 || h == 0 {
            return;
        }
        let x0 = x & (VRAM_WIDTH - 1);
        let y0 = y & (VRAM_HEIGHT - 1);
        let x_spans: [(usize, usize); 2] = if x0 + w <= VRAM_WIDTH {
            [(x0, x0 + w - 1), (1, 0)]
        } else {
            [(x0, VRAM_WIDTH - 1), (0, (x0 + w - 1) & (VRAM_WIDTH - 1))]
        };
        let y_spans: [(usize, usize); 2] = if y0 + h <= VRAM_HEIGHT {
            [(y0, y0 + h - 1), (1, 0)]
        } else {
            [(y0, VRAM_HEIGHT - 1), (0, (y0 + h - 1) & (VRAM_HEIGHT - 1))]
        };
        for (ys, ye) in y_spans {
            if ys > ye {
                continue;
            }
            for (xs, xe) in x_spans {
                if xs > xe {
                    continue;
                }
                self.set_rect(xs as i32, ys as i32, xe as i32, ye as i32);
            }
        }
    }

    /// Mark the texture page and CLUT tiles read by `tex`.
    pub(crate) fn set_tex_source(&mut self, tex: &TexParams) {
        let page_w = match tex.depth {
            0 => 64,  // 256 4bpp texels = 64 halfwords
            1 => 128, // 256 8bpp texels = 128 halfwords
            _ => 256, // 256 15bpp texels = 256 halfwords
        };
        self.set_wrapping_rect(tex.page_x, tex.page_y, page_w, 256);
        match tex.depth {
            0 => self.set_wrapping_rect(tex.clut_x, tex.clut_y, 16, 1),
            1 => self.set_wrapping_rect(tex.clut_x, tex.clut_y, 256, 1),
            _ => {}
        }
    }

    /// Returns `true` if any tile is set in both `self` and `other`.
    #[inline]
    pub(crate) fn intersects(&self, other: &Self) -> bool {
        for (a, b) in self.rows.iter().zip(other.rows.iter()) {
            if (a & b) != 0 {
                return true;
            }
        }
        false
    }

    /// Union `other` into `self`.
    #[inline]
    pub(crate) fn union_with(&mut self, other: &Self) {
        for (a, b) in self.rows.iter_mut().zip(other.rows.iter()) {
            *a |= *b;
        }
    }

    /// Clear all bits.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.rows.fill(0);
    }
}

/// CPU-side representation of `struct GpuPrim` in `shaders/common.glsl` (160 bytes).
#[derive(Clone, Copy)]
pub(crate) struct GpuPrim {
    pub words: [u32; GPU_PRIM_WORDS],
}

impl Default for GpuPrim {
    fn default() -> Self {
        Self { words: [0; GPU_PRIM_WORDS] }
    }
}

impl GpuPrim {
    #[inline]
    pub(crate) fn min_x(&self) -> i32 {
        self.words[0] as i32
    }
    #[inline]
    pub(crate) fn min_y(&self) -> i32 {
        self.words[1] as i32
    }
    #[inline]
    pub(crate) fn max_x(&self) -> i32 {
        self.words[2] as i32
    }
    #[inline]
    pub(crate) fn max_y(&self) -> i32 {
        self.words[3] as i32
    }

    #[inline]
    pub(crate) fn write_bytes(&self, dst: &mut Vec<u8>) {
        for w in self.words {
            dst.extend_from_slice(&w.to_ne_bytes());
        }
    }
}

/// Result of packing a [`GpuDrawCmd`] into zero or more [`GpuPrim`] records (wrapping
/// `QuickFill` splits into up to 4 non-wrapping sub-rects).
pub(crate) struct PackedCmd {
    pub prims: [GpuPrim; 4],
    pub count: usize,
    pub dst_tiles: TileMask,
    pub src_tiles: TileMask,
}

fn pack_tex_fields(tex: &TexParams) -> (u32, u32, u32, bool) {
    let tpage_xy = ((tex.page_x as u32) & 0xFFFF) | (((tex.page_y as u32) & 0xFFFF) << 16);
    let clut_xy = ((tex.clut_x as u32) & 0xFFFF) | (((tex.clut_y as u32) & 0xFFFF) << 16);
    let texwin = u32::from(tex.win_mask_x)
        | (u32::from(tex.win_mask_y) << 8)
        | (u32::from(tex.win_off_x) << 16)
        | (u32::from(tex.win_off_y) << 24);
    let has_texwin = tex.win_mask_x != 0xFF
        || tex.win_mask_y != 0xFF
        || tex.win_off_x != 0
        || tex.win_off_y != 0;
    (tpage_xy, clut_xy, texwin, has_texwin)
}

/// Pack a [`GpuDrawCmd`] (`QuickFill`, `Triangle`, `Line`, or `Rect`) into exact GPU records.
///
/// Returns `None` if the primitive is completely clipped or degenerate (zero pixels).
pub(crate) fn pack_draw_cmd(cmd: &GpuDrawCmd) -> Option<PackedCmd> {
    match *cmd {
        GpuDrawCmd::QuickFill { x, y, w, h, color15 } => {
            if w == 0 || h == 0 {
                return None;
            }
            let x0 = usize::from(x) & (VRAM_WIDTH - 1);
            let y0 = usize::from(y) & (VRAM_HEIGHT - 1);
            let wu = usize::from(w);
            let hu = usize::from(h);
            let x_spans: [(usize, usize); 2] = if x0 + wu <= VRAM_WIDTH {
                [(x0, x0 + wu - 1), (1, 0)]
            } else {
                [(x0, VRAM_WIDTH - 1), (0, (x0 + wu - 1) & (VRAM_WIDTH - 1))]
            };
            let y_spans: [(usize, usize); 2] = if y0 + hu <= VRAM_HEIGHT {
                [(y0, y0 + hu - 1), (1, 0)]
            } else {
                [(y0, VRAM_HEIGHT - 1), (0, (y0 + hu - 1) & (VRAM_HEIGHT - 1))]
            };

            let mut out = PackedCmd {
                prims: [GpuPrim::default(); 4],
                count: 0,
                dst_tiles: TileMask::default(),
                src_tiles: TileMask::default(),
            };
            for (ys, ye) in y_spans {
                if ys > ye {
                    continue;
                }
                for (xs, xe) in x_spans {
                    if xs > xe {
                        continue;
                    }
                    let mut p = GpuPrim::default();
                    p.words[0] = xs as u32;
                    p.words[1] = ys as u32;
                    p.words[2] = xe as u32;
                    p.words[3] = ye as u32;
                    p.words[4] = PRIM_QUICK_FILL;
                    p.words[17] = u32::from(color15 & 0x7FFF); // p0
                    out.prims[out.count] = p;
                    out.count += 1;
                    out.dst_tiles.set_rect(xs as i32, ys as i32, xe as i32, ye as i32);
                }
            }
            (out.count > 0).then_some(out)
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
        } => {
            let v0 = v[0];
            let mut v1 = v[1];
            let mut v2 = v[2];
            let raw_min_x = v0.x.min(v1.x).min(v2.x);
            let raw_max_x = v0.x.max(v1.x).max(v2.x);
            let raw_min_y = v0.y.min(v1.y).min(v2.y);
            let raw_max_y = v0.y.max(v1.y).max(v2.y);
            if (raw_max_x - raw_min_x) >= 1024 || (raw_max_y - raw_min_y) >= 512 {
                return None;
            }
            let mut area = edge_i32(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
            if area == 0 {
                return None;
            }
            if area < 0 {
                core::mem::swap(&mut v1, &mut v2);
                area = -area;
            }

            let clip_x1 = draw_area[0].max(0);
            let clip_y1 = draw_area[1].max(0);
            let clip_x2 = draw_area[2].min((VRAM_WIDTH - 1) as i32);
            let clip_y2 = draw_area[3].min((VRAM_HEIGHT - 1) as i32);
            if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
                return None;
            }
            let min_x = raw_min_x.max(clip_x1);
            let max_x = raw_max_x.min(clip_x2);
            let min_y = raw_min_y.max(clip_y1);
            let max_y = raw_max_y.min(clip_y2);
            if min_x > max_x || min_y > max_y {
                return None;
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

            let w0_init = edge_i32(v1.x, v1.y, v2.x, v2.y, min_x, min_y);
            let w1_init = edge_i32(v2.x, v2.y, v0.x, v0.y, min_x, min_y);
            let w2_init = edge_i32(v0.x, v0.y, v1.x, v1.y, min_x, min_y);

            let eff_dither = dither && (gouraud || (textured && !raw_tex));
            let const_rgb = v0.r == v1.r
                && v0.r == v2.r
                && v0.g == v1.g
                && v0.g == v2.g
                && v0.b == v1.b
                && v0.b == v2.b;
            let blend_mode = if textured { tex.blend_mode } else { semi_trans_mode };

            let inv_area = (1u64 << 63).div_ceil(area as u64);
            let a12_64 = i64::from(a12);
            let b12_64 = i64::from(b12);
            let a20_64 = i64::from(a20);
            let b20_64 = i64::from(b20);
            let w0_64 = i64::from(w0_init);
            let w1_64 = i64::from(w1_init);
            let w2_64 = i64::from(w2_init);

            let needs_gouraud = gouraud && !const_rgb && (!textured || !raw_tex);
            let (r_row, r_dx, r_dy, g_row, g_dx, g_dy, b_row, b_dx, b_dy) = if needs_gouraud {
                let dr02 = i64::from(v0.r - v2.r);
                let dr12 = i64::from(v1.r - v2.r);
                let dg02 = i64::from(v0.g - v2.g);
                let dg12 = i64::from(v1.g - v2.g);
                let db02 = i64::from(v0.b - v2.b);
                let db12 = i64::from(v1.b - v2.b);
                (
                    div_by_area_exact(
                        (i64::from(v0.r) * w0_64
                            + i64::from(v1.r) * w1_64
                            + i64::from(v2.r) * w2_64)
                            << 12,
                        inv_area,
                    )
                    .wrapping_add(0x800),
                    div_by_area_exact((dr02 * a12_64 + dr12 * a20_64) << 12, inv_area),
                    div_by_area_exact((dr02 * b12_64 + dr12 * b20_64) << 12, inv_area),
                    div_by_area_exact(
                        (i64::from(v0.g) * w0_64
                            + i64::from(v1.g) * w1_64
                            + i64::from(v2.g) * w2_64)
                            << 12,
                        inv_area,
                    )
                    .wrapping_add(0x800),
                    div_by_area_exact((dg02 * a12_64 + dg12 * a20_64) << 12, inv_area),
                    div_by_area_exact((dg02 * b12_64 + dg12 * b20_64) << 12, inv_area),
                    div_by_area_exact(
                        (i64::from(v0.b) * w0_64
                            + i64::from(v1.b) * w1_64
                            + i64::from(v2.b) * w2_64)
                            << 12,
                        inv_area,
                    )
                    .wrapping_add(0x800),
                    div_by_area_exact((db02 * a12_64 + db12 * a20_64) << 12, inv_area),
                    div_by_area_exact((db02 * b12_64 + db12 * b20_64) << 12, inv_area),
                )
            } else {
                ((v0.r << 12) + 0x800, 0, 0, (v0.g << 12) + 0x800, 0, 0, (v0.b << 12) + 0x800, 0, 0)
            };

            let (u_row, u_dx, u_dy, v_row, v_dx, v_dy) = if textured {
                let du02 = i64::from(v0.u - v2.u);
                let du12 = i64::from(v1.u - v2.u);
                let dv02 = i64::from(v0.v - v2.v);
                let dv12 = i64::from(v1.v - v2.v);
                (
                    div_by_area_exact(
                        (i64::from(v0.u) * w0_64
                            + i64::from(v1.u) * w1_64
                            + i64::from(v2.u) * w2_64)
                            << 12,
                        inv_area,
                    )
                    .wrapping_add(0x800),
                    div_by_area_exact((du02 * a12_64 + du12 * a20_64) << 12, inv_area),
                    div_by_area_exact((du02 * b12_64 + du12 * b20_64) << 12, inv_area),
                    div_by_area_exact(
                        (i64::from(v0.v) * w0_64
                            + i64::from(v1.v) * w1_64
                            + i64::from(v2.v) * w2_64)
                            << 12,
                        inv_area,
                    )
                    .wrapping_add(0x800),
                    div_by_area_exact((dv02 * a12_64 + dv12 * a20_64) << 12, inv_area),
                    div_by_area_exact((dv02 * b12_64 + dv12 * b20_64) << 12, inv_area),
                )
            } else {
                (0, 0, 0, 0, 0, 0)
            };

            let (tpage_xy, clut_xy, texwin, has_texwin) = pack_tex_fields(&tex);
            let mut flags = (u32::from(blend_mode & 3) << 9) | (u32::from(tex.depth & 3) << 11);
            if gouraud {
                flags |= FLAG_GOURAUD;
            }
            if textured {
                flags |= FLAG_TEXTURED;
            }
            if raw_tex {
                flags |= FLAG_RAW_TEX;
            }
            if semi_trans {
                flags |= FLAG_SEMI_TRANS;
            }
            if eff_dither {
                flags |= FLAG_DITHER;
            }
            if set_mask_bit {
                flags |= FLAG_SET_MASK;
            }
            if check_mask_bit {
                flags |= FLAG_CHECK_MASK;
            }
            if has_texwin {
                flags |= FLAG_HAS_TEXWIN;
            }
            if const_rgb {
                flags |= FLAG_CONST_RGB;
            }

            let const_rgb_pack = (v0.r & 0xFF) | ((v0.g & 0xFF) << 8) | ((v0.b & 0xFF) << 16);
            let mut p = GpuPrim::default();
            p.words[0] = min_x as u32;
            p.words[1] = min_y as u32;
            p.words[2] = max_x as u32;
            p.words[3] = max_y as u32;
            p.words[4] = PRIM_TRIANGLE;
            p.words[5] = flags;
            p.words[6] = tpage_xy;
            p.words[7] = clut_xy;
            p.words[8] = (w0_init + bias0) as u32;
            p.words[9] = a12 as u32;
            p.words[10] = b12 as u32;
            p.words[11] = (w1_init + bias1) as u32;
            p.words[12] = a20 as u32;
            p.words[13] = b20 as u32;
            p.words[14] = (w2_init + bias2) as u32;
            p.words[15] = a01 as u32;
            p.words[16] = b01 as u32;
            p.words[17] = bias0 as u32;
            p.words[18] = bias1 as u32;
            p.words[19] = bias2 as u32;
            p.words[20] = r_row as u32;
            p.words[21] = r_dx as u32;
            p.words[22] = r_dy as u32;
            p.words[23] = g_row as u32;
            p.words[24] = g_dx as u32;
            p.words[25] = g_dy as u32;
            p.words[26] = b_row as u32;
            p.words[27] = b_dx as u32;
            p.words[28] = b_dy as u32;
            p.words[29] = u_row as u32;
            p.words[30] = u_dx as u32;
            p.words[31] = u_dy as u32;
            p.words[32] = v_row as u32;
            p.words[33] = v_dx as u32;
            p.words[34] = v_dy as u32;
            p.words[35] = texwin;
            p.words[36] = const_rgb_pack as u32;

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(PackedCmd {
                prims: [p, GpuPrim::default(), GpuPrim::default(), GpuPrim::default()],
                count: 1,
                dst_tiles,
                src_tiles,
            })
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
            let dx = (v1.x - v0.x).abs();
            let dy = (v1.y - v0.y).abs();
            if dx >= 1024 || dy >= 512 {
                return None;
            }
            let clip_x1 = draw_area[0].max(0);
            let clip_y1 = draw_area[1].max(0);
            let clip_x2 = draw_area[2].min((VRAM_WIDTH - 1) as i32);
            let clip_y2 = draw_area[3].min((VRAM_HEIGHT - 1) as i32);
            if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
                return None;
            }
            let min_x = v0.x.min(v1.x).max(clip_x1);
            let max_x = v0.x.max(v1.x).min(clip_x2);
            let min_y = v0.y.min(v1.y).max(clip_y1);
            let max_y = v0.y.max(v1.y).min(clip_y2);
            if min_x > max_x || min_y > max_y {
                return None;
            }

            let steps = dx.max(dy);
            let y_major = dy > dx;
            let step_dir = if steps == 0 {
                1
            } else if y_major {
                if v1.y >= v0.y { 1 } else { -1 }
            } else if v1.x >= v0.x {
                1
            } else {
                -1
            };

            let x0_fp = (v0.x << 12) + 0x800;
            let y0_fp = (v0.y << 12) + 0x800;
            let sx = if steps > 0 {
                ((i64::from(v1.x - v0.x) << 12) / i64::from(steps)) as i32
            } else {
                0
            };
            let sy = if steps > 0 {
                ((i64::from(v1.y - v0.y) << 12) / i64::from(steps)) as i32
            } else {
                0
            };
            let sr = if gouraud && steps > 0 {
                ((i64::from(v1.r - v0.r) << 12) / i64::from(steps)) as i32
            } else {
                0
            };
            let sg = if gouraud && steps > 0 {
                ((i64::from(v1.g - v0.g) << 12) / i64::from(steps)) as i32
            } else {
                0
            };
            let sb = if gouraud && steps > 0 {
                ((i64::from(v1.b - v0.b) << 12) / i64::from(steps)) as i32
            } else {
                0
            };

            let mut flags = u32::from(semi_trans_mode & 3) << 9;
            if gouraud {
                flags |= FLAG_GOURAUD;
            }
            if semi_trans {
                flags |= FLAG_SEMI_TRANS;
            }
            if dither {
                flags |= FLAG_DITHER;
            }
            if set_mask_bit {
                flags |= FLAG_SET_MASK;
            }
            if check_mask_bit {
                flags |= FLAG_CHECK_MASK;
            }
            if y_major {
                flags |= FLAG_LINE_Y_MAJOR;
            }

            let mut p = GpuPrim::default();
            p.words[0] = min_x as u32;
            p.words[1] = min_y as u32;
            p.words[2] = max_x as u32;
            p.words[3] = max_y as u32;
            p.words[4] = PRIM_LINE;
            p.words[5] = flags;
            p.words[9] = x0_fp as u32; // e0_a
            p.words[10] = y0_fp as u32; // e0_b
            p.words[12] = sx as u32; // e1_a
            p.words[13] = sy as u32; // e1_b
            p.words[20] = ((v0.r << 12) + 0x800) as u32;
            p.words[21] = sr as u32;
            p.words[23] = ((v0.g << 12) + 0x800) as u32;
            p.words[24] = sg as u32;
            p.words[26] = ((v0.b << 12) + 0x800) as u32;
            p.words[27] = sb as u32;
            p.words[36] = v0.x as u32;
            p.words[37] = v0.y as u32;
            p.words[38] = steps as u32;
            p.words[39] = step_dir as u32;

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            Some(PackedCmd {
                prims: [p, GpuPrim::default(), GpuPrim::default(), GpuPrim::default()],
                count: 1,
                dst_tiles,
                src_tiles: TileMask::default(),
            })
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
            if w <= 0 || h <= 0 {
                return None;
            }
            let clip_x1 = draw_area[0].max(0);
            let clip_y1 = draw_area[1].max(0);
            let clip_x2 = draw_area[2].min((VRAM_WIDTH - 1) as i32);
            let clip_y2 = draw_area[3].min((VRAM_HEIGHT - 1) as i32);
            if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
                return None;
            }
            let min_x = x0.max(clip_x1);
            let max_x = (x0 + w - 1).min(clip_x2);
            let min_y = y0.max(clip_y1);
            let max_y = (y0 + h - 1).min(clip_y2);
            if min_x > max_x || min_y > max_y {
                return None;
            }

            let (tpage_xy, clut_xy, texwin, has_texwin) = pack_tex_fields(&tex);
            let blend_mode = if textured { tex.blend_mode } else { semi_trans_mode };
            let mut flags = (u32::from(blend_mode & 3) << 9) | (u32::from(tex.depth & 3) << 11);
            if textured {
                flags |= FLAG_TEXTURED;
            }
            if raw_tex {
                flags |= FLAG_RAW_TEX;
            }
            if semi_trans {
                flags |= FLAG_SEMI_TRANS;
            }
            if set_mask_bit {
                flags |= FLAG_SET_MASK;
            }
            if check_mask_bit {
                flags |= FLAG_CHECK_MASK;
            }
            if tex_x_flip {
                flags |= FLAG_TEX_X_FLIP;
            }
            if tex_y_flip {
                flags |= FLAG_TEX_Y_FLIP;
            }
            if has_texwin {
                flags |= FLAG_HAS_TEXWIN;
            }

            let u_start = if tex_x_flip { u0 + 1 } else { u0 };
            let du = if tex_x_flip { -1i32 } else { 1i32 };
            let dv = if tex_y_flip { -1i32 } else { 1i32 };

            let mut p = GpuPrim::default();
            p.words[0] = min_x as u32;
            p.words[1] = min_y as u32;
            p.words[2] = max_x as u32;
            p.words[3] = max_y as u32;
            p.words[4] = PRIM_RECT;
            p.words[5] = flags;
            p.words[6] = tpage_xy;
            p.words[7] = clut_xy;
            p.words[20] = u32::from(r);
            p.words[23] = u32::from(g);
            p.words[26] = u32::from(b);
            p.words[29] = u_start as u32;
            p.words[30] = du as u32;
            p.words[32] = v0 as u32;
            p.words[34] = dv as u32;
            p.words[35] = texwin;
            p.words[36] = x0 as u32;
            p.words[37] = y0 as u32;

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(PackedCmd {
                prims: [p, GpuPrim::default(), GpuPrim::default(), GpuPrim::default()],
                count: 1,
                dst_tiles,
                src_tiles,
            })
        }
        GpuDrawCmd::VramCopy { .. } => None,
    }
}

/// Returns `true` when two wrapping 1x VRAM rectangles share any pixel (so `VramCopy`
/// must run in strict serial scanline order).
pub(crate) fn vram_rects_overlap(
    src_x: usize,
    src_y: usize,
    dst_x: usize,
    dst_y: usize,
    w: usize,
    h: usize,
) -> bool {
    let mut a = TileMask::default();
    let mut b = TileMask::default();
    a.set_wrapping_rect(src_x, src_y, w, h);
    b.set_wrapping_rect(dst_x, dst_y, w, h);
    if !a.intersects(&b) {
        return false;
    }
    // Check exact 1D X and Y overlap modulo VRAM_WIDTH / VRAM_HEIGHT.
    let x_ov = spans_overlap_mod(src_x, dst_x, w, VRAM_WIDTH);
    let y_ov = spans_overlap_mod(src_y, dst_y, h, VRAM_HEIGHT);
    x_ov && y_ov
}

fn spans_overlap_mod(a: usize, b: usize, len: usize, modulus: usize) -> bool {
    if len >= modulus {
        return true;
    }
    let a = a & (modulus - 1);
    let b = b & (modulus - 1);
    let d1 = (b + modulus - a) & (modulus - 1);
    let d2 = (a + modulus - b) & (modulus - 1);
    d1 < len || d2 < len
}

/// Silence unused import warning when `Vertex` is used via `GpuDrawCmd`.
const _: fn(Vertex) = |_| {};
