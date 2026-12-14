//! Direct zero-copy packing of [`ps1_gpu::GpuDrawCmd`] into `std430` `GpuPrim` slots
//! inside persistently mapped Vulkan memory, plus compact `u128` 64x64 tile hazard masks.

use ps1_gpu::{
    GpuDrawCmd, TexParams, VRAM_HEIGHT, VRAM_WIDTH, div_by_area_exact, edge_bias_i32, edge_i32,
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
pub(crate) const FLAG_PGXP: u32 = 1 << 16;
pub(crate) const FLAG_PGXP_PERSP: u32 = 1 << 17;
pub(crate) const FLAG_PGXP_DEPTH: u32 = 1 << 18;

/// Size in bytes of one packed `GpuPrim` (40 x 32-bit words = 160 bytes).
pub(crate) const GPU_PRIM_WORDS: usize = 40;
pub(crate) const GPU_PRIM_BYTES: usize = GPU_PRIM_WORDS * 4;
/// Size in bytes of one packed `uvec2` bounding box (`min_x|min_y<<16`, `max_x|max_y<<16`).
pub(crate) const GPU_BBOX_BYTES: usize = 8;
/// Size in bytes of one packed `GpuPgxpPrim` (16 x 32-bit words = 64 bytes).
pub(crate) const GPU_PGXP_BYTES: usize = 64;
/// Size in bytes of one hardware graphics vertex (`HwVertex`: 10 x 32-bit words = 40 bytes).
pub(crate) const HW_VERTEX_BYTES: usize = 40;
/// Size in bytes of one hardware per-primitive metadata record (`HwPrimMeta`: 6 x 32-bit words = 24 bytes).
pub(crate) const HW_META_BYTES: usize = 24;

/// 16x32 bitmask of 64x16-pixel tiles across 1024x512 VRAM (64 bytes = `[u64; 8]`).
///
/// Horizontal 64-pixel columns align with PlayStation's 64x256 texture pages, while
/// vertical 16-pixel rows cleanly separate standard 240-line framebuffers (`y = 0..239`,
/// rows `0..=14`, and `y = 256..495`, rows `16..=30`) from CLUT rows stored directly
/// underneath (`y = 240..255`, row `15`, and `y = 496..511`, row `31`), avoiding false
/// RAW/WAR/self hazards on every textured triangle touching the bottom of the screen.
#[derive(Clone, Copy, Default)]
pub(crate) struct TileMask([u64; 8]);

impl TileMask {
    /// Mark all 64x16 tiles overlapping inclusive 1x pixel rectangle `[x0..=x1] x [y0..=y1]`.
    #[inline(always)]
    pub(crate) fn set_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let tx0 = (x0.clamp(0, (VRAM_WIDTH - 1) as i32) >> 6) as u32;
        let tx1 = (x1.clamp(0, (VRAM_WIDTH - 1) as i32) >> 6) as u32;
        let ty0 = (y0.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 4) as usize;
        let ty1 = (y1.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 4) as usize;
        let row_bits = (((1u32 << (tx1 - tx0 + 1)) - 1) << tx0) as u64;
        for r in ty0..=ty1 {
            self.0[r >> 2] |= row_bits << ((r & 3) * 16);
        }
    }

    /// Mark all 64x64 tiles overlapping a wrapping 1x VRAM rectangle `(x, y, w, h)`.
    #[inline]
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
    #[inline]
    pub(crate) fn set_tex_source(&mut self, tex: &TexParams) {
        let page_w = match tex.depth {
            0 => 64,
            1 => 128,
            _ => 256,
        };
        self.set_wrapping_rect(tex.page_x, tex.page_y, page_w, 256);
        match tex.depth {
            0 => self.set_wrapping_rect(tex.clut_x, tex.clut_y, 16, 1),
            1 => self.set_wrapping_rect(tex.clut_x, tex.clut_y, 256, 1),
            _ => {}
        }
    }

    /// Returns `true` if any tile is set in both `self` and `other`.
    #[inline(always)]
    pub(crate) fn intersects(self, other: Self) -> bool {
        let mut acc = 0u64;
        for i in 0..8 {
            acc |= self.0[i] & other.0[i];
        }
        acc != 0
    }

    /// Union `other` into `self`.
    #[inline(always)]
    pub(crate) fn union_with(&mut self, other: Self) {
        for i in 0..8 {
            self.0[i] |= other.0[i];
        }
    }

    /// Clear all bits.
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.0 = [0; 8];
    }
}

/// Metadata produced by directly packing a [`GpuDrawCmd`] into mapped Vulkan memory.
pub(crate) struct PackedMeta {
    pub count: usize,
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
    pub dst_tiles: TileMask,
    pub src_tiles: TileMask,
}

#[inline(always)]
fn write_prim_words(
    dst_prims: &mut [u8],
    dst_bboxes: &mut [u8],
    slot_idx: usize,
    words: &[u32; GPU_PRIM_WORDS],
) {
    let base = slot_idx * GPU_PRIM_BYTES;
    let out = &mut dst_prims[base..base + GPU_PRIM_BYTES];
    for (chunk, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_ne_bytes();
    }
    let bbase = slot_idx * GPU_BBOX_BYTES;
    let b0 = (words[0] & 0xFFFF) | ((words[1] & 0xFFFF) << 16);
    let b1 = (words[2] & 0xFFFF) | ((words[3] & 0xFFFF) << 16);
    dst_bboxes[bbase..bbase + 4].copy_from_slice(&b0.to_ne_bytes());
    dst_bboxes[bbase + 4..bbase + 8].copy_from_slice(&b1.to_ne_bytes());
}

#[inline(always)]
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

#[inline(always)]
fn pgxp_edge_is_top_left(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    (ay == by && bx > ax) || by < ay
}

#[inline(always)]
fn write_pgxp_prim(dst_pgxp: &mut [u8], words: &[u32; 16]) {
    let out = &mut dst_pgxp[..GPU_PGXP_BYTES];
    for (chunk, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_ne_bytes();
    }
}

/// Pack a [`GpuDrawCmd`] (`QuickFill`, `Triangle`, `Line`, or `Rect`) directly into mapped
/// Vulkan memory starting at `dst_prims[0..]` and `dst_bboxes[0..]` (caller guarantees room
/// for up to 4 records).
///
/// When `dst_pgxp` is `Some` and the command is a `Triangle` carrying valid PGXP vertices,
/// writes the 64-byte `GpuPgxpPrim` payload and sets `FLAG_PGXP` (plus perspective/depth
/// bits according to `pgxp_perspective` / `pgxp_depth_buffer`).
///
/// Returns `None` if the primitive is completely clipped or degenerate (zero pixels).
pub(crate) fn pack_draw_cmd_into(
    cmd: &GpuDrawCmd,
    dst_prims: &mut [u8],
    dst_bboxes: &mut [u8],
    dst_pgxp: Option<&mut [u8]>,
    pgxp_perspective: bool,
    pgxp_depth_buffer: bool,
) -> Option<PackedMeta> {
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

            let mut count = 0usize;
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            let mut dst_tiles = TileMask::default();
            for (ys, ye) in y_spans {
                if ys > ye {
                    continue;
                }
                for (xs, xe) in x_spans {
                    if xs > xe {
                        continue;
                    }
                    let mut words = [0u32; GPU_PRIM_WORDS];
                    words[0] = xs as u32;
                    words[1] = ys as u32;
                    words[2] = xe as u32;
                    words[3] = ye as u32;
                    words[4] = PRIM_QUICK_FILL;
                    words[17] = u32::from(color15 & 0x7FFF);
                    write_prim_words(dst_prims, dst_bboxes, count, &words);
                    count += 1;
                    min_x = min_x.min(xs as i32);
                    min_y = min_y.min(ys as i32);
                    max_x = max_x.max(xe as i32);
                    max_y = max_y.max(ye as i32);
                    dst_tiles.set_rect(xs as i32, ys as i32, xe as i32, ye as i32);
                }
            }
            (count > 0).then_some(PackedMeta {
                count,
                min_x,
                min_y,
                max_x,
                max_y,
                dst_tiles,
                src_tiles: TileMask::default(),
            })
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
            pgxp,
        } => {
            let v0 = v[0];
            let mut v1 = v[1];
            let mut v2 = v[2];

            // Validate optional PGXP vertices:
            // - When all 3 vertices carry finite `(x, y)` and finite positive `z`, use full PGXP
            //   (including perspective-correct interpolation and optional depth testing).
            // - When 1 or 2 vertices are PGXP-valid and the remaining vertices are CPU-computed
            //   (e.g. LOD-morphed or subdivided terrain vertices), preserve the valid PGXP `(x, y)`
            //   coordinates and fall back to exact integer `(v[i].x as f32, v[i].y as f32)` on the
            //   non-PGXP vertices so shared edges match adjacent triangles without sub-pixel cracks.
            //   Perspective correction and depth testing are disabled on partially-valid triangles
            //   because the non-PGXP vertex has no authoritative Z.
            let valid_pgxp = if let (Some(mut pv), Some(_)) = (pgxp, dst_pgxp.as_ref()) {
                let mut any_valid = false;
                let mut all_valid_z = true;
                let mut ok = true;
                for (i, p) in pv.iter_mut().enumerate() {
                    if p.valid {
                        if !p.x.is_finite() || !p.y.is_finite() {
                            ok = false;
                            break;
                        }
                        any_valid = true;
                        if !p.z.is_finite() || p.z <= 0.0 {
                            all_valid_z = false;
                        }
                    } else {
                        all_valid_z = false;
                        p.x = v[i].x as f32;
                        p.y = v[i].y as f32;
                        p.z = 1.0;
                    }
                }
                if ok && any_valid {
                    if !all_valid_z {
                        for p in &mut pv {
                            p.z = 1.0;
                        }
                    }
                    Some((pv, all_valid_z))
                } else {
                    None
                }
            } else {
                None
            };

            let (raw_min_x, raw_max_x, raw_min_y, raw_max_y, pgxp_wound) =
                if let Some((mut pv, all_valid_z)) = valid_pgxp {
                    // Match PS1 GP0 hardware span rejection on integer (post-GTE-clamp) vertices
                    // so valid unclamped `preserve_projection` triangles near the camera are kept.
                    let int_min_x = v0.x.min(v1.x).min(v2.x);
                    let int_max_x = v0.x.max(v1.x).max(v2.x);
                    let int_min_y = v0.y.min(v1.y).min(v2.y);
                    let int_max_y = v0.y.max(v1.y).max(v2.y);
                    if (int_max_x - int_min_x) >= 1024 || (int_max_y - int_min_y) >= 512 {
                        return None;
                    }
                    let f_min_x = pv[0].x.min(pv[1].x).min(pv[2].x);
                    let f_max_x = pv[0].x.max(pv[1].x).max(pv[2].x);
                    let f_min_y = pv[0].y.min(pv[1].y).min(pv[2].y);
                    let f_max_y = pv[0].y.max(pv[1].y).max(pv[2].y);
                    let f_area = (pv[1].x - pv[0].x) * (pv[2].y - pv[0].y)
                        - (pv[1].y - pv[0].y) * (pv[2].x - pv[0].x);
                    if f_area.abs() < 1e-6 {
                        return None;
                    }
                    if f_area < 0.0 {
                        core::mem::swap(&mut v1, &mut v2);
                        pv.swap(1, 2);
                    }
                    (
                        f_min_x.floor().clamp(-16384.0, 16384.0) as i32,
                        f_max_x.ceil().clamp(-16384.0, 16384.0) as i32,
                        f_min_y.floor().clamp(-16384.0, 16384.0) as i32,
                        f_max_y.ceil().clamp(-16384.0, 16384.0) as i32,
                        Some((pv, all_valid_z)),
                    )
                } else {
                    let raw_min_x = v0.x.min(v1.x).min(v2.x);
                    let raw_max_x = v0.x.max(v1.x).max(v2.x);
                    let raw_min_y = v0.y.min(v1.y).min(v2.y);
                    let raw_max_y = v0.y.max(v1.y).max(v2.y);
                    if (raw_max_x - raw_min_x) >= 1024 || (raw_max_y - raw_min_y) >= 512 {
                        return None;
                    }
                    let area = edge_i32(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
                    if area == 0 {
                        return None;
                    }
                    if area < 0 {
                        core::mem::swap(&mut v1, &mut v2);
                    }
                    (raw_min_x, raw_max_x, raw_min_y, raw_max_y, None)
                };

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

            // Prepare integer fallback edge/gradient state (used by 1x rasterizer or when PGXP is off).
            let (iv1, iv2, area) = {
                let a = edge_i32(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
                if a < 0 { (v2, v1, -a) } else { (v1, v2, a) }
            };

            let (a12, b12, a20, b20, a01, b01, bias0, bias1, bias2, w0_init, w1_init, w2_init) =
                if area > 0 {
                    (
                        iv1.y - iv2.y,
                        iv2.x - iv1.x,
                        iv2.y - v0.y,
                        v0.x - iv2.x,
                        v0.y - iv1.y,
                        iv1.x - v0.x,
                        edge_bias_i32(iv1.x, iv1.y, iv2.x, iv2.y),
                        edge_bias_i32(iv2.x, iv2.y, v0.x, v0.y),
                        edge_bias_i32(v0.x, v0.y, iv1.x, iv1.y),
                        edge_i32(iv1.x, iv1.y, iv2.x, iv2.y, min_x, min_y),
                        edge_i32(iv2.x, iv2.y, v0.x, v0.y, min_x, min_y),
                        edge_i32(v0.x, v0.y, iv1.x, iv1.y, min_x, min_y),
                    )
                } else {
                    // Degenerate in integer space (only possible for sub-pixel PGXP triangles):
                    // ensure integer fallback rejects cleanly.
                    (0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1)
                };

            let eff_dither = dither && (gouraud || (textured && !raw_tex));
            let const_rgb = v0.r == v1.r
                && v0.r == v2.r
                && v0.g == v1.g
                && v0.g == v2.g
                && v0.b == v1.b
                && v0.b == v2.b;
            let blend_mode = if textured { tex.blend_mode } else { semi_trans_mode };
            let needs_gouraud = gouraud && !const_rgb && (!textured || !raw_tex);

            let (
                r_row,
                r_dx,
                r_dy,
                g_row,
                g_dx,
                g_dy,
                b_row,
                b_dx,
                b_dy,
                u_row,
                u_dx,
                u_dy,
                v_row,
                v_dx,
                v_dy,
            ) = if area > 0 && (needs_gouraud || textured) {
                let inv_area = (1u64 << 63).div_ceil(area as u64);
                let a12_64 = i64::from(a12);
                let b12_64 = i64::from(b12);
                let a20_64 = i64::from(a20);
                let b20_64 = i64::from(b20);
                let w0_64 = i64::from(w0_init);
                let w1_64 = i64::from(w1_init);
                let w2_64 = i64::from(w2_init);

                let (rr, rdx, rdy, gr, gdx, gdy, br, bdx, bdy) = if needs_gouraud {
                    let dr02 = i64::from(v0.r - iv2.r);
                    let dr12 = i64::from(iv1.r - iv2.r);
                    let dg02 = i64::from(v0.g - iv2.g);
                    let dg12 = i64::from(iv1.g - iv2.g);
                    let db02 = i64::from(v0.b - iv2.b);
                    let db12 = i64::from(iv1.b - iv2.b);
                    (
                        div_by_area_exact(
                            (i64::from(v0.r) * w0_64
                                + i64::from(iv1.r) * w1_64
                                + i64::from(iv2.r) * w2_64)
                                << 12,
                            inv_area,
                        )
                        .wrapping_add(0x800),
                        div_by_area_exact((dr02 * a12_64 + dr12 * a20_64) << 12, inv_area),
                        div_by_area_exact((dr02 * b12_64 + dr12 * b20_64) << 12, inv_area),
                        div_by_area_exact(
                            (i64::from(v0.g) * w0_64
                                + i64::from(iv1.g) * w1_64
                                + i64::from(iv2.g) * w2_64)
                                << 12,
                            inv_area,
                        )
                        .wrapping_add(0x800),
                        div_by_area_exact((dg02 * a12_64 + dg12 * a20_64) << 12, inv_area),
                        div_by_area_exact((dg02 * b12_64 + dg12 * b20_64) << 12, inv_area),
                        div_by_area_exact(
                            (i64::from(v0.b) * w0_64
                                + i64::from(iv1.b) * w1_64
                                + i64::from(iv2.b) * w2_64)
                                << 12,
                            inv_area,
                        )
                        .wrapping_add(0x800),
                        div_by_area_exact((db02 * a12_64 + db12 * a20_64) << 12, inv_area),
                        div_by_area_exact((db02 * b12_64 + db12 * b20_64) << 12, inv_area),
                    )
                } else {
                    (
                        (v0.r << 12) + 0x800,
                        0,
                        0,
                        (v0.g << 12) + 0x800,
                        0,
                        0,
                        (v0.b << 12) + 0x800,
                        0,
                        0,
                    )
                };

                let (ur, udx, udy, vr, vdx, vdy) = if textured {
                    let du02 = i64::from(v0.u - iv2.u);
                    let du12 = i64::from(iv1.u - iv2.u);
                    let dv02 = i64::from(v0.v - iv2.v);
                    let dv12 = i64::from(iv1.v - iv2.v);
                    (
                        div_by_area_exact(
                            (i64::from(v0.u) * w0_64
                                + i64::from(iv1.u) * w1_64
                                + i64::from(iv2.u) * w2_64)
                                << 12,
                            inv_area,
                        )
                        .wrapping_add(0x800),
                        div_by_area_exact((du02 * a12_64 + du12 * a20_64) << 12, inv_area),
                        div_by_area_exact((du02 * b12_64 + du12 * b20_64) << 12, inv_area),
                        div_by_area_exact(
                            (i64::from(v0.v) * w0_64
                                + i64::from(iv1.v) * w1_64
                                + i64::from(iv2.v) * w2_64)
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
                (rr, rdx, rdy, gr, gdx, gdy, br, bdx, bdy, ur, udx, udy, vr, vdx, vdy)
            } else {
                (
                    (v0.r << 12) + 0x800,
                    0,
                    0,
                    (v0.g << 12) + 0x800,
                    0,
                    0,
                    (v0.b << 12) + 0x800,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            };

            let (tpage_xy, clut_xy, texwin, has_texwin) =
                if textured { pack_tex_fields(&tex) } else { (0, 0, 0, false) };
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
            if let (Some((pv, all_valid_z)), Some(pgxp_out)) = (pgxp_wound, dst_pgxp) {
                flags |= FLAG_PGXP;
                if all_valid_z && pgxp_perspective {
                    flags |= FLAG_PGXP_PERSP;
                }
                if all_valid_z && pgxp_depth_buffer {
                    flags |= FLAG_PGXP_DEPTH;
                }
                let tl_mask = u32::from(pgxp_edge_is_top_left(pv[1].x, pv[1].y, pv[2].x, pv[2].y))
                    | (u32::from(pgxp_edge_is_top_left(pv[2].x, pv[2].y, pv[0].x, pv[0].y)) << 1)
                    | (u32::from(pgxp_edge_is_top_left(pv[0].x, pv[0].y, pv[1].x, pv[1].y)) << 2);
                let attr0 = ((v0.u as u32) & 0xFF)
                    | (((v0.v as u32) & 0xFF) << 8)
                    | (((v1.u as u32) & 0xFF) << 16)
                    | (((v1.v as u32) & 0xFF) << 24);
                let attr1 = ((v2.u as u32) & 0xFF)
                    | (((v2.v as u32) & 0xFF) << 8)
                    | (((v0.r as u32) & 0xFF) << 16)
                    | (((v0.g as u32) & 0xFF) << 24);
                let attr2 = ((v0.b as u32) & 0xFF)
                    | (((v1.r as u32) & 0xFF) << 8)
                    | (((v1.g as u32) & 0xFF) << 16)
                    | (((v1.b as u32) & 0xFF) << 24);
                let attr3 = ((v2.r as u32) & 0xFF)
                    | (((v2.g as u32) & 0xFF) << 8)
                    | (((v2.b as u32) & 0xFF) << 16)
                    | (tl_mask << 24);
                let pgxp_words = [
                    pv[0].x.to_bits(),
                    pv[0].y.to_bits(),
                    (1.0f32 / pv[0].z).to_bits(),
                    pv[0].z.to_bits(),
                    pv[1].x.to_bits(),
                    pv[1].y.to_bits(),
                    (1.0f32 / pv[1].z).to_bits(),
                    pv[1].z.to_bits(),
                    pv[2].x.to_bits(),
                    pv[2].y.to_bits(),
                    (1.0f32 / pv[2].z).to_bits(),
                    pv[2].z.to_bits(),
                    attr0,
                    attr1,
                    attr2,
                    attr3,
                ];
                write_pgxp_prim(pgxp_out, &pgxp_words);
            }

            let const_rgb_pack = (v0.r & 0xFF) | ((v0.g & 0xFF) << 8) | ((v0.b & 0xFF) << 16);
            let uv_bounds = if textured {
                let u_min = v0.u.min(v1.u).min(v2.u).clamp(0, 255);
                let v_min = v0.v.min(v1.v).min(v2.v).clamp(0, 255);
                let raw_u_max = v0.u.max(v1.u).max(v2.u).clamp(0, 255);
                let raw_v_max = v0.v.max(v1.v).max(v2.v).clamp(0, 255);
                // When texture step exceeds 0.5 texel/pixel (1:1 and minified quads/triangles),
                // PS1's top-left fill rule never samples `u_max`/`v_max` (exclusive upper bound),
                // so clamping filtered lookups to `max - 1` prevents atlas/page-split edge bleed
                // (e.g. MGS Konami logo 160px page split and 2D tiled backgrounds) while preserving
                // full inclusive bounds on magnified (>2x) textures and small gradients.
                let u_max = if raw_u_max > u_min && u_dx.abs().max(u_dy.abs()) > 2048 {
                    raw_u_max - 1
                } else {
                    raw_u_max
                };
                let v_max = if raw_v_max > v_min && v_dx.abs().max(v_dy.abs()) > 2048 {
                    raw_v_max - 1
                } else {
                    raw_v_max
                };
                (u_min as u32)
                    | ((v_min as u32) << 8)
                    | ((u_max as u32) << 16)
                    | ((v_max as u32) << 24)
            } else {
                0
            };
            let words = [
                min_x as u32,
                min_y as u32,
                max_x as u32,
                max_y as u32,
                PRIM_TRIANGLE,
                flags,
                tpage_xy,
                clut_xy,
                (w0_init + bias0) as u32,
                a12 as u32,
                b12 as u32,
                (w1_init + bias1) as u32,
                a20 as u32,
                b20 as u32,
                (w2_init + bias2) as u32,
                a01 as u32,
                b01 as u32,
                bias0 as u32,
                bias1 as u32,
                bias2 as u32,
                r_row as u32,
                r_dx as u32,
                r_dy as u32,
                g_row as u32,
                g_dx as u32,
                g_dy as u32,
                b_row as u32,
                b_dx as u32,
                b_dy as u32,
                u_row as u32,
                u_dx as u32,
                u_dy as u32,
                v_row as u32,
                v_dx as u32,
                v_dy as u32,
                texwin,
                const_rgb_pack as u32,
                0,
                uv_bounds,
                0,
            ];
            write_prim_words(dst_prims, dst_bboxes, 0, &words);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(PackedMeta { count: 1, min_x, min_y, max_x, max_y, dst_tiles, src_tiles })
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

            let mut words = [0u32; GPU_PRIM_WORDS];
            words[0] = min_x as u32;
            words[1] = min_y as u32;
            words[2] = max_x as u32;
            words[3] = max_y as u32;
            words[4] = PRIM_LINE;
            words[5] = flags;
            words[9] = x0_fp as u32;
            words[10] = y0_fp as u32;
            words[12] = sx as u32;
            words[13] = sy as u32;
            words[20] = ((v0.r << 12) + 0x800) as u32;
            words[21] = sr as u32;
            words[23] = ((v0.g << 12) + 0x800) as u32;
            words[24] = sg as u32;
            words[26] = ((v0.b << 12) + 0x800) as u32;
            words[27] = sb as u32;
            words[36] = v0.x as u32;
            words[37] = v0.y as u32;
            words[38] = steps as u32;
            words[39] = step_dir as u32;
            write_prim_words(dst_prims, dst_bboxes, 0, &words);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            Some(PackedMeta {
                count: 1,
                min_x,
                min_y,
                max_x,
                max_y,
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

            let (tpage_xy, clut_xy, texwin, has_texwin) =
                if textured { pack_tex_fields(&tex) } else { (0, 0, 0, false) };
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
            let uv_bounds = if textured {
                let (raw_u_min, raw_u_max) = if tex_x_flip {
                    (u_start - (w - 1), u_start)
                } else {
                    (u_start, u_start + (w - 1))
                };
                let (raw_v_min, raw_v_max) =
                    if tex_y_flip { (v0 - (h - 1), v0) } else { (v0, v0 + (h - 1)) };
                let (u_min, u_max) = if raw_u_min >= 0 && raw_u_max <= 255 {
                    (raw_u_min as u32, raw_u_max as u32)
                } else {
                    (0, 255)
                };
                let (v_min, v_max) = if raw_v_min >= 0 && raw_v_max <= 255 {
                    (raw_v_min as u32, raw_v_max as u32)
                } else {
                    (0, 255)
                };
                u_min | (v_min << 8) | (u_max << 16) | (v_max << 24)
            } else {
                0
            };

            let mut words = [0u32; GPU_PRIM_WORDS];
            words[0] = min_x as u32;
            words[1] = min_y as u32;
            words[2] = max_x as u32;
            words[3] = max_y as u32;
            words[4] = PRIM_RECT;
            words[5] = flags;
            words[6] = tpage_xy;
            words[7] = clut_xy;
            words[20] = u32::from(r);
            words[23] = u32::from(g);
            words[26] = u32::from(b);
            words[29] = u_start as u32;
            words[30] = du as u32;
            words[32] = v0 as u32;
            words[34] = dv as u32;
            words[35] = texwin;
            words[36] = x0 as u32;
            words[37] = y0 as u32;
            words[38] = uv_bounds;
            write_prim_words(dst_prims, dst_bboxes, 0, &words);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(PackedMeta { count: 1, min_x, min_y, max_x, max_y, dst_tiles, src_tiles })
        }
        GpuDrawCmd::VramCopy { .. } => None,
    }
}

/// Metadata produced by directly packing a [`GpuDrawCmd`] into hardware vertex + meta buffers.
pub(crate) struct HwPackedMeta {
    pub vertex_count: u32,
    pub meta_count: u32,
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
    /// Scissor rectangle in 1x VRAM pixels `[x0, y0, x1_incl, y1_incl]`.
    pub scissor_1x: [i32; 4],
    pub blend_mode: u8,
    pub semi_trans: bool,
    pub textured: bool,
    pub is_quick_fill: bool,
    pub is_pgxp_depth: bool,
    pub set_mask: bool,
    pub check_mask: bool,
    pub is_15bpp_tex: bool,
    /// Exact inclusive 1x VRAM source rect `[x0, y0, x1, y1]` for non-wrapping 15bpp textured draws
    /// without a texture window, or `None` when conservative full-tile/dirty overlap must be assumed.
    pub src_rect_1x: Option<[i32; 4]>,
    pub dst_tiles: TileMask,
    pub src_tiles: TileMask,
}

#[inline]
fn compute_15bpp_src_rect(
    textured: bool,
    tex: &TexParams,
    has_texwin: bool,
    u_min: i32,
    v_min: i32,
    u_max: i32,
    v_max: i32,
) -> Option<[i32; 4]> {
    if !textured || tex.depth < 2 || has_texwin {
        return None;
    }
    let px = tex.page_x as i32;
    let py = tex.page_y as i32;
    let x0 = px + u_min;
    let y0 = py + v_min;
    let x1 = px + u_max;
    let y1 = py + v_max;
    if x0 >= 0
        && y0 >= 0
        && x1 < (VRAM_WIDTH as i32)
        && y1 < (VRAM_HEIGHT as i32)
        && x0 <= x1
        && y0 <= y1
    {
        Some([x0, y0, x1, y1])
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn write_hw_vertex(
    dst: &mut [u8],
    vert_idx: usize,
    x: f32,
    y: f32,
    z: f32,
    persp: f32,
    r: f32,
    g: f32,
    b: f32,
    u: f32,
    v: f32,
    meta_idx: u32,
) {
    let base = vert_idx * HW_VERTEX_BYTES;
    let words = [
        x.to_bits(),
        y.to_bits(),
        z.to_bits(),
        persp.to_bits(),
        r.to_bits(),
        g.to_bits(),
        b.to_bits(),
        u.to_bits(),
        v.to_bits(),
        meta_idx,
    ];
    let out = &mut dst[base..base + HW_VERTEX_BYTES];
    for (chunk, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_ne_bytes();
    }
}

#[inline(always)]
fn write_hw_meta(dst: &mut [u8], meta_slot: usize, words: &[u32; 6]) {
    let base = meta_slot * HW_META_BYTES;
    let out = &mut dst[base..base + HW_META_BYTES];
    for (chunk, &w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
        *chunk = w.to_ne_bytes();
    }
}

/// Pack a [`GpuDrawCmd`] directly into mapped hardware vertex (`dst_verts`, room for up to 24
/// vertices) and per-primitive metadata (`dst_metas`, room for 1 record) buffers.
///
/// Avoids all software edge-equation and 64-bit gradient divisions on the CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_hw_draw_cmd_into(
    cmd: &GpuDrawCmd,
    dst_verts: &mut [u8],
    dst_metas: &mut [u8],
    meta_idx: u32,
    scale: u32,
    pgxp_perspective: bool,
    pgxp_depth_buffer: bool,
) -> Option<HwPackedMeta> {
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

            let r5 = color15 & 31;
            let g5 = (color15 >> 5) & 31;
            let b5 = (color15 >> 10) & 31;
            let rf = f32::from(((r5 << 3) | (r5 >> 2)) as u8);
            let gf = f32::from(((g5 << 3) | (g5 >> 2)) as u8);
            let bf = f32::from(((b5 << 3) | (b5 >> 2)) as u8);

            write_hw_meta(dst_metas, 0, &[PRIM_QUICK_FILL << 24, 0, 0, 0, 0, 0]);

            let mut vcount = 0usize;
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            let mut dst_tiles = TileMask::default();
            for (ys, ye) in y_spans {
                if ys > ye {
                    continue;
                }
                for (xs, xe) in x_spans {
                    if xs > xe {
                        continue;
                    }
                    let fx0 = xs as f32;
                    let fy0 = ys as f32;
                    let fx1 = (xe + 1) as f32;
                    let fy1 = (ye + 1) as f32;
                    write_hw_vertex(
                        dst_verts, vcount, fx0, fy0, 0.0, 0.0, rf, gf, bf, 0.0, 0.0, meta_idx,
                    );
                    write_hw_vertex(
                        dst_verts,
                        vcount + 1,
                        fx1,
                        fy0,
                        0.0,
                        0.0,
                        rf,
                        gf,
                        bf,
                        0.0,
                        0.0,
                        meta_idx,
                    );
                    write_hw_vertex(
                        dst_verts,
                        vcount + 2,
                        fx0,
                        fy1,
                        0.0,
                        0.0,
                        rf,
                        gf,
                        bf,
                        0.0,
                        0.0,
                        meta_idx,
                    );
                    write_hw_vertex(
                        dst_verts,
                        vcount + 3,
                        fx1,
                        fy0,
                        0.0,
                        0.0,
                        rf,
                        gf,
                        bf,
                        0.0,
                        0.0,
                        meta_idx,
                    );
                    write_hw_vertex(
                        dst_verts,
                        vcount + 4,
                        fx1,
                        fy1,
                        0.0,
                        0.0,
                        rf,
                        gf,
                        bf,
                        0.0,
                        0.0,
                        meta_idx,
                    );
                    write_hw_vertex(
                        dst_verts,
                        vcount + 5,
                        fx0,
                        fy1,
                        0.0,
                        0.0,
                        rf,
                        gf,
                        bf,
                        0.0,
                        0.0,
                        meta_idx,
                    );
                    vcount += 6;
                    min_x = min_x.min(xs as i32);
                    min_y = min_y.min(ys as i32);
                    max_x = max_x.max(xe as i32);
                    max_y = max_y.max(ye as i32);
                    dst_tiles.set_rect(xs as i32, ys as i32, xe as i32, ye as i32);
                }
            }
            (vcount > 0).then_some(HwPackedMeta {
                vertex_count: vcount as u32,
                meta_count: 1,
                min_x,
                min_y,
                max_x,
                max_y,
                scissor_1x: [0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32],
                blend_mode: 0,
                semi_trans: false,
                textured: false,
                is_quick_fill: true,
                is_pgxp_depth: false,
                set_mask: false,
                check_mask: false,
                is_15bpp_tex: false,
                src_rect_1x: None,
                dst_tiles,
                src_tiles: TileMask::default(),
            })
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
            pgxp,
        } => {
            let clip_x1 = draw_area[0].max(0);
            let clip_y1 = draw_area[1].max(0);
            let clip_x2 = draw_area[2].min((VRAM_WIDTH - 1) as i32);
            let clip_y2 = draw_area[3].min((VRAM_HEIGHT - 1) as i32);
            if clip_x1 > clip_x2 || clip_y1 > clip_y2 {
                return None;
            }

            let int_min_x = v[0].x.min(v[1].x).min(v[2].x);
            let int_max_x = v[0].x.max(v[1].x).max(v[2].x);
            let int_min_y = v[0].y.min(v[1].y).min(v[2].y);
            let int_max_y = v[0].y.max(v[1].y).max(v[2].y);
            if (int_max_x - int_min_x) >= 1024 || (int_max_y - int_min_y) >= 512 {
                return None;
            }

            let (px, py, pz, all_valid_z, has_pgxp) = if let Some(mut pv) = pgxp {
                let mut any_valid = false;
                let mut all_z = true;
                let mut ok = true;
                for (i, p) in pv.iter_mut().enumerate() {
                    if p.valid {
                        if !p.x.is_finite() || !p.y.is_finite() {
                            ok = false;
                            break;
                        }
                        any_valid = true;
                        if !p.z.is_finite() || p.z <= 0.0 {
                            all_z = false;
                        }
                    } else {
                        all_z = false;
                        p.x = v[i].x as f32;
                        p.y = v[i].y as f32;
                        p.z = 1.0;
                    }
                }
                if ok && any_valid {
                    if !all_z {
                        for p in &mut pv {
                            p.z = 1.0;
                        }
                    }
                    (
                        [pv[0].x, pv[1].x, pv[2].x],
                        [pv[0].y, pv[1].y, pv[2].y],
                        [pv[0].z, pv[1].z, pv[2].z],
                        all_z,
                        true,
                    )
                } else {
                    (
                        [v[0].x as f32, v[1].x as f32, v[2].x as f32],
                        [v[0].y as f32, v[1].y as f32, v[2].y as f32],
                        [1.0; 3],
                        false,
                        false,
                    )
                }
            } else {
                (
                    [v[0].x as f32, v[1].x as f32, v[2].x as f32],
                    [v[0].y as f32, v[1].y as f32, v[2].y as f32],
                    [1.0; 3],
                    false,
                    false,
                )
            };

            let f_area = (px[1] - px[0]) * (py[2] - py[0]) - (py[1] - py[0]) * (px[2] - px[0]);
            if has_pgxp {
                if f_area.abs() < 1e-6 {
                    return None;
                }
            } else if edge_i32(v[0].x, v[0].y, v[1].x, v[1].y, v[2].x, v[2].y) == 0 {
                return None;
            }

            let raw_min_x = if has_pgxp {
                px[0].min(px[1]).min(px[2]).floor().clamp(-16384.0, 16384.0) as i32
            } else {
                int_min_x
            };
            let raw_max_x = if has_pgxp {
                px[0].max(px[1]).max(px[2]).ceil().clamp(-16384.0, 16384.0) as i32
            } else {
                int_max_x
            };
            let raw_min_y = if has_pgxp {
                py[0].min(py[1]).min(py[2]).floor().clamp(-16384.0, 16384.0) as i32
            } else {
                int_min_y
            };
            let raw_max_y = if has_pgxp {
                py[0].max(py[1]).max(py[2]).ceil().clamp(-16384.0, 16384.0) as i32
            } else {
                int_max_y
            };
            let min_x = raw_min_x.max(clip_x1);
            let max_x = raw_max_x.min(clip_x2);
            let min_y = raw_min_y.max(clip_y1);
            let max_y = raw_max_y.min(clip_y2);
            if min_x > max_x || min_y > max_y {
                return None;
            }

            let eff_dither = dither && (gouraud || (textured && !raw_tex));
            let blend_mode = if textured { tex.blend_mode } else { semi_trans_mode } & 3;
            let (tpage_xy, clut_xy, texwin, has_texwin) =
                if textured { pack_tex_fields(&tex) } else { (0, 0, 0, false) };

            let mut flags = (PRIM_TRIANGLE << 24)
                | (u32::from(blend_mode) << 9)
                | (u32::from(tex.depth & 3) << 11);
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

            let (uv_bounds, u_const_off, v_const_off, src_rect_1x) = if textured {
                let u_min = v[0].u.min(v[1].u).min(v[2].u).clamp(0, 255);
                let v_min = v[0].v.min(v[1].v).min(v[2].v).clamp(0, 255);
                let raw_u_max = v[0].u.max(v[1].u).max(v[2].u).clamp(0, 255);
                let raw_v_max = v[0].v.max(v[1].v).max(v[2].v).clamp(0, 255);
                let half_area = 0.5 * f_area.abs();
                let u0f = v[0].u as f32;
                let u1f = v[1].u as f32;
                let u2f = v[2].u as f32;
                let v0f = v[0].v as f32;
                let v1f = v[1].v as f32;
                let v2f = v[2].v as f32;
                let du_step = ((u0f - u2f) * (py[1] - py[2]) + (u1f - u2f) * (py[2] - py[0]))
                    .abs()
                    .max(((u0f - u2f) * (px[2] - px[1]) + (u1f - u2f) * (px[0] - px[2])).abs());
                let dv_step = ((v0f - v2f) * (py[1] - py[2]) + (v1f - v2f) * (py[2] - py[0]))
                    .abs()
                    .max(((v0f - v2f) * (px[2] - px[1]) + (v1f - v2f) * (px[0] - px[2])).abs());
                let u_max = if raw_u_max > u_min && du_step > half_area {
                    raw_u_max - 1
                } else {
                    raw_u_max
                };
                let v_max = if raw_v_max > v_min && dv_step > half_area {
                    raw_v_max - 1
                } else {
                    raw_v_max
                };
                let bounds = (u_min as u32)
                    | ((v_min as u32) << 8)
                    | ((u_max as u32) << 16)
                    | ((v_max as u32) << 24);
                let u_off = if scale > 1 && u_min == raw_u_max { 0.5f32 } else { 0.0f32 };
                let v_off = if scale > 1 && v_min == raw_v_max { 0.5f32 } else { 0.0f32 };
                let src_rect = compute_15bpp_src_rect(
                    true, &tex, has_texwin, u_min, v_min, raw_u_max, raw_v_max,
                );
                (bounds, u_off, v_off, src_rect)
            } else {
                (0, 0.0, 0.0, None)
            };

            write_hw_meta(dst_metas, 0, &[flags, tpage_xy, clut_xy, texwin, uv_bounds, 0]);

            let persp_f = if all_valid_z && pgxp_perspective { 1.0f32 } else { 0.0f32 };
            let use_gouraud = gouraud && (!textured || !raw_tex);
            for i in 0..3 {
                let cv = if use_gouraud { v[i] } else { v[0] };
                let uf = if textured { (v[i].u as f32) + u_const_off } else { 0.0 };
                let vf = if textured { (v[i].v as f32) + v_const_off } else { 0.0 };
                write_hw_vertex(
                    dst_verts,
                    i,
                    px[i],
                    py[i],
                    pz[i],
                    persp_f,
                    cv.r as f32,
                    cv.g as f32,
                    cv.b as f32,
                    uf,
                    vf,
                    meta_idx,
                );
            }

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(HwPackedMeta {
                vertex_count: 3,
                meta_count: 1,
                min_x,
                min_y,
                max_x,
                max_y,
                scissor_1x: [clip_x1, clip_y1, clip_x2, clip_y2],
                blend_mode,
                semi_trans,
                textured,
                is_quick_fill: false,
                is_pgxp_depth: all_valid_z && pgxp_depth_buffer,
                set_mask: set_mask_bit,
                check_mask: check_mask_bit,
                is_15bpp_tex: textured && tex.depth >= 2,
                src_rect_1x,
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

            let blend_mode = semi_trans_mode & 3;
            let mut flags = (PRIM_LINE << 24) | (u32::from(blend_mode) << 9);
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
            write_hw_meta(dst_metas, 0, &[flags, 0, 0, 0, 0, 0]);

            let c0 = [v0.r as f32, v0.g as f32, v0.b as f32];
            let c1 = if gouraud { [v1.r as f32, v1.g as f32, v1.b as f32] } else { c0 };
            let (p0, p1, p2, p3) = if dx == 0 && dy == 0 {
                let x = v0.x as f32;
                let y = v0.y as f32;
                ((x, y), (x + 1.0, y), (x, y + 1.0), (x + 1.0, y + 1.0))
            } else {
                let ax = v0.x as f32 + 0.5;
                let ay = v0.y as f32 + 0.5;
                let bx = v1.x as f32 + 0.5;
                let by = v1.y as f32 + 0.5;
                let vx = bx - ax;
                let vy = by - ay;
                let inv_len = 1.0 / (vx * vx + vy * vy).sqrt();
                let ux = vx * inv_len * 0.5;
                let uy = vy * inv_len * 0.5;
                let nx = -uy;
                let ny = ux;
                let sx = ax - ux;
                let sy = ay - uy;
                let ex = bx + ux;
                let ey = by + uy;
                ((sx - nx, sy - ny), (ex - nx, ey - ny), (sx + nx, sy + ny), (ex + nx, ey + ny))
            };
            write_hw_vertex(
                dst_verts, 0, p0.0, p0.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx,
            );
            write_hw_vertex(
                dst_verts, 1, p1.0, p1.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx,
            );
            write_hw_vertex(
                dst_verts, 2, p2.0, p2.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx,
            );
            write_hw_vertex(
                dst_verts, 3, p1.0, p1.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx,
            );
            write_hw_vertex(
                dst_verts, 4, p3.0, p3.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx,
            );
            write_hw_vertex(
                dst_verts, 5, p2.0, p2.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx,
            );

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            Some(HwPackedMeta {
                vertex_count: 6,
                meta_count: 1,
                min_x,
                min_y,
                max_x,
                max_y,
                scissor_1x: [clip_x1, clip_y1, clip_x2, clip_y2],
                blend_mode,
                semi_trans,
                textured: false,
                is_quick_fill: false,
                is_pgxp_depth: false,
                set_mask: set_mask_bit,
                check_mask: check_mask_bit,
                is_15bpp_tex: false,
                src_rect_1x: None,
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

            let (tpage_xy, clut_xy, texwin, has_texwin) =
                if textured { pack_tex_fields(&tex) } else { (0, 0, 0, false) };
            let blend_mode = if textured { tex.blend_mode } else { semi_trans_mode } & 3;
            let mut flags =
                (PRIM_RECT << 24) | (u32::from(blend_mode) << 9) | (u32::from(tex.depth & 3) << 11);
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
            if has_texwin {
                flags |= FLAG_HAS_TEXWIN;
            }

            let u_start = if tex_x_flip { u0 + 1 } else { u0 };
            let (uv_bounds, src_rect_1x) = if textured {
                let (raw_u_min, raw_u_max) = if tex_x_flip {
                    (u_start - (w - 1), u_start)
                } else {
                    (u_start, u_start + (w - 1))
                };
                let (raw_v_min, raw_v_max) =
                    if tex_y_flip { (v0 - (h - 1), v0) } else { (v0, v0 + (h - 1)) };
                let (u_min, u_max) = if raw_u_min >= 0 && raw_u_max <= 255 {
                    (raw_u_min as u32, raw_u_max as u32)
                } else {
                    (0, 255)
                };
                let (v_min, v_max) = if raw_v_min >= 0 && raw_v_max <= 255 {
                    (raw_v_min as u32, raw_v_max as u32)
                } else {
                    (0, 255)
                };
                let (rtt_u_min, rtt_u_max) =
                    if tex_x_flip { (u0 - w, u0 + 1) } else { (u_min as i32, u_max as i32) };
                let (rtt_v_min, rtt_v_max) =
                    if tex_y_flip { (v0 - h, v0 + 1) } else { (v_min as i32, v_max as i32) };
                let src_rect =
                    if rtt_u_min >= 0 && rtt_u_max <= 255 && rtt_v_min >= 0 && rtt_v_max <= 255 {
                        compute_15bpp_src_rect(
                            true, &tex, has_texwin, rtt_u_min, rtt_v_min, rtt_u_max, rtt_v_max,
                        )
                    } else {
                        None
                    };
                (u_min | (v_min << 8) | (u_max << 16) | (v_max << 24), src_rect)
            } else {
                (0, None)
            };
            write_hw_meta(dst_metas, 0, &[flags, tpage_xy, clut_xy, texwin, uv_bounds, 0]);

            let fx0 = min_x as f32;
            let fy0 = min_y as f32;
            let fx1 = (max_x + 1) as f32;
            let fy1 = (max_y + 1) as f32;
            let du = if tex_x_flip { -1.0f32 } else { 1.0f32 };
            let dv = if tex_y_flip { -1.0f32 } else { 1.0f32 };
            let u_off = if scale > 1 && tex_x_flip { 1.0f32 } else { 0.0f32 };
            let v_off = if scale > 1 && tex_y_flip { 1.0f32 } else { 0.0f32 };
            let u_at = |x: f32| -> f32 {
                if textured { (u_start as f32) + u_off + (x - (x0 as f32)) * du } else { 0.0 }
            };
            let v_at = |y: f32| -> f32 {
                if textured { (v0 as f32) + v_off + (y - (y0 as f32)) * dv } else { 0.0 }
            };
            let rf = f32::from(r);
            let gf = f32::from(g);
            let bf = f32::from(b);
            let ua0 = u_at(fx0);
            let ua1 = u_at(fx1);
            let va0 = v_at(fy0);
            let va1 = v_at(fy1);
            write_hw_vertex(dst_verts, 0, fx0, fy0, 1.0, 0.0, rf, gf, bf, ua0, va0, meta_idx);
            write_hw_vertex(dst_verts, 1, fx1, fy0, 1.0, 0.0, rf, gf, bf, ua1, va0, meta_idx);
            write_hw_vertex(dst_verts, 2, fx0, fy1, 1.0, 0.0, rf, gf, bf, ua0, va1, meta_idx);
            write_hw_vertex(dst_verts, 3, fx1, fy0, 1.0, 0.0, rf, gf, bf, ua1, va0, meta_idx);
            write_hw_vertex(dst_verts, 4, fx1, fy1, 1.0, 0.0, rf, gf, bf, ua1, va1, meta_idx);
            write_hw_vertex(dst_verts, 5, fx0, fy1, 1.0, 0.0, rf, gf, bf, ua0, va1, meta_idx);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(HwPackedMeta {
                vertex_count: 6,
                meta_count: 1,
                min_x,
                min_y,
                max_x,
                max_y,
                scissor_1x: [clip_x1, clip_y1, clip_x2, clip_y2],
                blend_mode,
                semi_trans,
                textured,
                is_quick_fill: false,
                is_pgxp_depth: false,
                set_mask: set_mask_bit,
                check_mask: check_mask_bit,
                is_15bpp_tex: textured && tex.depth >= 2,
                src_rect_1x,
                dst_tiles,
                src_tiles,
            })
        }
        GpuDrawCmd::VramCopy { .. } => None,
    }
}

/// Returns `true` when two wrapping 1x VRAM rectangles share any pixel (so `VramCopy`
/// must run in strict serial scanline order).
#[inline]
pub(crate) fn vram_rects_overlap(
    src_x: usize,
    src_y: usize,
    dst_x: usize,
    dst_y: usize,
    w: usize,
    h: usize,
) -> bool {
    spans_overlap_mod(src_x, dst_x, w, VRAM_WIDTH)
        && spans_overlap_mod(src_y, dst_y, h, VRAM_HEIGHT)
}

#[inline]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_mask_separates_240p_framebuffers_from_clut_rows_below() {
        // Framebuffer 0 (0..511, 0..239) vs CLUT row at y=240..255.
        let mut fb0 = TileMask::default();
        fb0.set_rect(0, 0, 511, 239);
        let mut clut0 = TileMask::default();
        clut0.set_rect(0, 240, 511, 255);
        assert!(!fb0.intersects(clut0));

        // Framebuffer 1 at y=240..479 vs CLUT row at y=480..511.
        let mut fb1 = TileMask::default();
        fb1.set_rect(0, 240, 511, 479);
        let mut clut1 = TileMask::default();
        clut1.set_rect(0, 480, 511, 511);
        assert!(!fb1.intersects(clut1));

        // Framebuffer 1 at y=256..495 vs CLUT row at y=496..511.
        let mut fb2 = TileMask::default();
        fb2.set_rect(0, 256, 511, 495);
        let mut clut2 = TileMask::default();
        clut2.set_rect(0, 496, 511, 511);
        assert!(!fb2.intersects(clut2));
    }

    #[test]
    fn packed_uv_bounds_in_aux2_match_textured_triangle_and_rect() {
        use ps1_gpu::Vertex;

        let tex = TexParams {
            page_x: 512,
            page_y: 0,
            clut_x: 512,
            clut_y: 256,
            depth: 2,
            blend_mode: 0,
            win_mask_x: 0xFF,
            win_mask_y: 0xFF,
            win_off_x: 0,
            win_off_y: 0,
        };
        let mut prim_buf = [0u8; GPU_PRIM_BYTES];
        let mut bbox_buf = [0u8; GPU_BBOX_BYTES];

        // 1:1 textured triangle with U in [16..47] over 32px, V in [32..63] over 32px:
        // top-left fill never reaches u_max/v_max on PS1, so inclusive filter bounds clamp to 46/62.
        let tri = GpuDrawCmd::Triangle {
            v: [
                Vertex { x: 10, y: 10, r: 128, g: 128, b: 128, u: 16, v: 32 },
                Vertex { x: 42, y: 10, r: 128, g: 128, b: 128, u: 47, v: 32 },
                Vertex { x: 10, y: 42, r: 128, g: 128, b: 128, u: 16, v: 63 },
            ],
            gouraud: false,
            textured: true,
            raw_tex: true,
            semi_trans: false,
            dither: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
            pgxp: None,
        };
        assert!(
            pack_draw_cmd_into(&tri, &mut prim_buf, &mut bbox_buf, None, false, false).is_some()
        );
        let aux2 = u32::from_ne_bytes(prim_buf[38 * 4..39 * 4].try_into().unwrap());
        assert_eq!(aux2, 16 | (32 << 8) | (46 << 16) | (62 << 24));

        // Magnified (>2x) textured triangle with U in [16..=23] over 64px keeps inclusive u_max/v_max.
        let mag_tri = GpuDrawCmd::Triangle {
            v: [
                Vertex { x: 10, y: 10, r: 128, g: 128, b: 128, u: 16, v: 32 },
                Vertex { x: 74, y: 10, r: 128, g: 128, b: 128, u: 23, v: 32 },
                Vertex { x: 10, y: 74, r: 128, g: 128, b: 128, u: 16, v: 39 },
            ],
            gouraud: false,
            textured: true,
            raw_tex: true,
            semi_trans: false,
            dither: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
            pgxp: None,
        };
        assert!(
            pack_draw_cmd_into(&mag_tri, &mut prim_buf, &mut bbox_buf, None, false, false)
                .is_some()
        );
        let aux2_mag = u32::from_ne_bytes(prim_buf[38 * 4..39 * 4].try_into().unwrap());
        assert_eq!(aux2_mag, 16 | (32 << 8) | (23 << 16) | (39 << 24));

        // Textured rect (unflipped) at u0=20, v0=40, w=16, h=8 -> [20..=35, 40..=47].
        let rect = GpuDrawCmd::Rect {
            x0: 0,
            y0: 0,
            w: 16,
            h: 8,
            r: 128,
            g: 128,
            b: 128,
            u0: 20,
            v0: 40,
            textured: true,
            raw_tex: true,
            semi_trans: false,
            tex_x_flip: false,
            tex_y_flip: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
        };
        assert!(
            pack_draw_cmd_into(&rect, &mut prim_buf, &mut bbox_buf, None, false, false).is_some()
        );
        let aux2_rect = u32::from_ne_bytes(prim_buf[38 * 4..39 * 4].try_into().unwrap());
        assert_eq!(aux2_rect, 20 | (40 << 8) | (35 << 16) | (47 << 24));

        // Wrapping rect (u0=250, w=16) falls back to full 0..=255 on U while clamping V.
        let wrap_rect = GpuDrawCmd::Rect {
            x0: 0,
            y0: 0,
            w: 16,
            h: 8,
            r: 128,
            g: 128,
            b: 128,
            u0: 250,
            v0: 40,
            textured: true,
            raw_tex: true,
            semi_trans: false,
            tex_x_flip: false,
            tex_y_flip: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
        };
        assert!(
            pack_draw_cmd_into(&wrap_rect, &mut prim_buf, &mut bbox_buf, None, false, false)
                .is_some()
        );
        let aux2_wrap = u32::from_ne_bytes(prim_buf[38 * 4..39 * 4].try_into().unwrap());
        assert_eq!(aux2_wrap, (40 << 8) | (255 << 16) | (47 << 24));
    }

    #[test]
    fn pgxp_unclamped_preserve_projection_triangle_keeps_valid_integer_span() {
        use ps1_gpu::{PgxpVert, Vertex};

        let tex = TexParams {
            page_x: 0,
            page_y: 0,
            clut_x: 0,
            clut_y: 0,
            depth: 2,
            blend_mode: 0,
            win_mask_x: 0xFF,
            win_mask_y: 0xFF,
            win_off_x: 0,
            win_off_y: 0,
        };
        let mut prim_buf = [0u8; GPU_PRIM_BYTES];
        let mut bbox_buf = [0u8; GPU_BBOX_BYTES];
        let mut pgxp_buf = [0u8; GPU_PGXP_BYTES];

        // Integer vertices span dx = 400 (< 1024) and dy = 200 (< 512), while unclamped
        // preserve_projection float vertices span dx = 1200 (>= 1024). Must NOT be dropped.
        let near_cam_tri = GpuDrawCmd::Triangle {
            v: [
                Vertex { x: -100, y: 20, r: 255, g: 255, b: 255, u: 0, v: 0 },
                Vertex { x: 300, y: 20, r: 255, g: 255, b: 255, u: 0, v: 0 },
                Vertex { x: 100, y: 220, r: 255, g: 255, b: 255, u: 0, v: 0 },
            ],
            gouraud: false,
            textured: false,
            raw_tex: false,
            semi_trans: false,
            dither: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
            pgxp: Some([
                PgxpVert { x: -900.0, y: 20.0, z: 10.0, valid: true },
                PgxpVert { x: 300.0, y: 20.0, z: 100.0, valid: true },
                PgxpVert { x: 100.0, y: 220.0, z: 100.0, valid: true },
            ]),
        };
        assert!(
            pack_draw_cmd_into(
                &near_cam_tri,
                &mut prim_buf,
                &mut bbox_buf,
                Some(&mut pgxp_buf),
                true,
                false,
            )
            .is_some(),
            "valid preserve_projection PGXP triangle with integer span < 1024 must not be dropped"
        );

        // Hardware integer span >= 1024 must still be rejected.
        let invalid_int_tri = GpuDrawCmd::Triangle {
            v: [
                Vertex { x: -600, y: 20, r: 255, g: 255, b: 255, u: 0, v: 0 },
                Vertex { x: 500, y: 20, r: 255, g: 255, b: 255, u: 0, v: 0 },
                Vertex { x: 100, y: 220, r: 255, g: 255, b: 255, u: 0, v: 0 },
            ],
            gouraud: false,
            textured: false,
            raw_tex: false,
            semi_trans: false,
            dither: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
            pgxp: Some([
                PgxpVert { x: -600.0, y: 20.0, z: 10.0, valid: true },
                PgxpVert { x: 500.0, y: 20.0, z: 100.0, valid: true },
                PgxpVert { x: 100.0, y: 220.0, z: 100.0, valid: true },
            ]),
        };
        assert!(
            pack_draw_cmd_into(
                &invalid_int_tri,
                &mut prim_buf,
                &mut bbox_buf,
                Some(&mut pgxp_buf),
                true,
                false,
            )
            .is_none(),
            "triangle exceeding PS1 GP0 integer span >= 1024 must be rejected"
        );
    }

    #[test]
    fn partial_pgxp_triangle_preserves_valid_vertices_and_disables_perspective_and_depth() {
        use ps1_gpu::{PgxpVert, Vertex};

        let tex = TexParams {
            page_x: 0,
            page_y: 0,
            clut_x: 0,
            clut_y: 0,
            depth: 2,
            blend_mode: 0,
            win_mask_x: 0xFF,
            win_mask_y: 0xFF,
            win_off_x: 0,
            win_off_y: 0,
        };
        let mut prim_buf = [0u8; GPU_PRIM_BYTES];
        let mut bbox_buf = [0u8; GPU_BBOX_BYTES];
        let mut pgxp_buf = [0u8; GPU_PGXP_BYTES];

        // v0 and v2 carry valid sub-pixel PGXP coords; v1 is CPU-computed (valid = false).
        let partial_tri = GpuDrawCmd::Triangle {
            v: [
                Vertex { x: 10, y: 10, r: 255, g: 255, b: 255, u: 0, v: 0 },
                Vertex { x: 40, y: 10, r: 255, g: 255, b: 255, u: 16, v: 0 },
                Vertex { x: 10, y: 40, r: 255, g: 255, b: 255, u: 0, v: 16 },
            ],
            gouraud: false,
            textured: true,
            raw_tex: false,
            semi_trans: false,
            dither: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex,
            pgxp: Some([
                PgxpVert { x: 10.75, y: 10.25, z: 200.0, valid: true },
                PgxpVert::default(),
                PgxpVert { x: 10.5, y: 40.875, z: 250.0, valid: true },
            ]),
        };

        assert!(
            pack_draw_cmd_into(
                &partial_tri,
                &mut prim_buf,
                &mut bbox_buf,
                Some(&mut pgxp_buf),
                true,
                true,
            )
            .is_some()
        );
        let flags = u32::from_ne_bytes(prim_buf[5 * 4..6 * 4].try_into().unwrap());
        assert_ne!(flags & FLAG_PGXP, 0, "partial PGXP triangle must keep FLAG_PGXP");
        assert_eq!(
            flags & FLAG_PGXP_PERSP,
            0,
            "partial PGXP triangle without valid Z on all vertices must disable perspective"
        );
        assert_eq!(
            flags & FLAG_PGXP_DEPTH,
            0,
            "partial PGXP triangle without valid Z on all vertices must disable depth testing"
        );
        let v0x = f32::from_bits(u32::from_ne_bytes(pgxp_buf[0..4].try_into().unwrap()));
        let v0y = f32::from_bits(u32::from_ne_bytes(pgxp_buf[4..8].try_into().unwrap()));
        let v1x = f32::from_bits(u32::from_ne_bytes(pgxp_buf[16..20].try_into().unwrap()));
        let v1y = f32::from_bits(u32::from_ne_bytes(pgxp_buf[20..24].try_into().unwrap()));
        let v2x = f32::from_bits(u32::from_ne_bytes(pgxp_buf[32..36].try_into().unwrap()));
        let v2y = f32::from_bits(u32::from_ne_bytes(pgxp_buf[36..40].try_into().unwrap()));
        assert_eq!((v0x, v0y), (10.75, 10.25));
        assert_eq!((v1x, v1y), (40.0, 10.0));
        assert_eq!((v2x, v2y), (10.5, 40.875));
    }
}
