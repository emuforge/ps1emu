//! Pure-Rust hardware vertex and primitive metadata packing for `PS1G` GPU command packets.
//!
//! Matches the exact `HwVertex` (40 bytes) and `HwPrimMeta` (24 bytes) layouts consumed by
//! hardware upscaled PlayStation shaders (WebGPU WGSL, WebGL2 GLSL ES 3.00, and Vulkan).

use ps1_gpu::{GpuDrawCmd, TexParams, VRAM_HEIGHT, VRAM_WIDTH, edge_i32};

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
pub(crate) const FLAG_HAS_TEXWIN: u32 = 1 << 13;

/// Size in bytes of one hardware graphics vertex (`HwVertex`: 10 x 32-bit words = 40 bytes).
pub const HW_VERTEX_BYTES: usize = 40;
/// Size in bytes of one hardware per-primitive metadata record (`HwPrimMeta`: 6 x 32-bit words = 24 bytes).
pub const HW_META_BYTES: usize = 24;

/// 16x32 bitmask of 64x16-pixel tiles across 1024x512 VRAM.
#[derive(Clone, Copy, Default)]
pub(crate) struct TileMask([u64; 8]);

impl TileMask {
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

    #[inline(always)]
    pub(crate) fn intersects(self, other: Self) -> bool {
        let mut acc = 0u64;
        for i in 0..8 {
            acc |= self.0[i] & other.0[i];
        }
        acc != 0
    }

    #[inline(always)]
    pub(crate) fn union_with(&mut self, other: Self) {
        for i in 0..8 {
            self.0[i] |= other.0[i];
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.0 = [0; 8];
    }
}

/// Packed metadata returned by [`pack_hw_draw_cmd`].
pub(crate) struct HwPackedMeta {
    pub vertex_count: u32,
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
    pub scissor_1x: [i32; 4],
    pub blend_mode: u8,
    pub semi_trans: bool,
    pub textured: bool,
    pub is_quick_fill: bool,
    pub is_pgxp_depth: bool,
    pub set_mask: bool,
    pub check_mask: bool,
    pub is_15bpp_tex: bool,
    pub src_rect_1x: Option<[i32; 4]>,
    pub dst_tiles: TileMask,
    pub src_tiles: TileMask,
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
fn push_hw_vertex(
    verts: &mut Vec<u8>,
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
    for w in [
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
    ] {
        verts.extend_from_slice(&w.to_le_bytes());
    }
}

#[inline(always)]
fn push_hw_meta(metas: &mut Vec<u8>, words: &[u32; 6]) {
    for w in words {
        metas.extend_from_slice(&w.to_le_bytes());
    }
}

/// Pack one [`GpuDrawCmd`] into `verts` and `metas`, returning its pipeline/RTT metadata or
/// `None` if clipped or degenerate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_hw_draw_cmd(
    cmd: &GpuDrawCmd,
    verts: &mut Vec<u8>,
    metas: &mut Vec<u8>,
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

            let mut vcount = 0u32;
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
                    for (px, py) in
                        [(fx0, fy0), (fx1, fy0), (fx0, fy1), (fx1, fy0), (fx1, fy1), (fx0, fy1)]
                    {
                        push_hw_vertex(verts, px, py, 0.0, 0.0, rf, gf, bf, 0.0, 0.0, meta_idx);
                    }
                    vcount += 6;
                    min_x = min_x.min(xs as i32);
                    min_y = min_y.min(ys as i32);
                    max_x = max_x.max(xe as i32);
                    max_y = max_y.max(ye as i32);
                    dst_tiles.set_rect(xs as i32, ys as i32, xe as i32, ye as i32);
                }
            }
            if vcount == 0 {
                return None;
            }
            push_hw_meta(metas, &[PRIM_QUICK_FILL << 24, 0, 0, 0, 0, 0]);
            Some(HwPackedMeta {
                vertex_count: vcount,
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

            push_hw_meta(metas, &[flags, tpage_xy, clut_xy, texwin, uv_bounds, 0]);

            let persp_f = if all_valid_z && pgxp_perspective { 1.0f32 } else { 0.0f32 };
            let use_gouraud = gouraud && (!textured || !raw_tex);
            for i in 0..3 {
                let cv = if use_gouraud { v[i] } else { v[0] };
                let uf = if textured { (v[i].u as f32) + u_const_off } else { 0.0 };
                let vf = if textured { (v[i].v as f32) + v_const_off } else { 0.0 };
                push_hw_vertex(
                    verts,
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
            push_hw_meta(metas, &[flags, 0, 0, 0, 0, 0]);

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
            push_hw_vertex(verts, p0.0, p0.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx);
            push_hw_vertex(verts, p1.0, p1.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx);
            push_hw_vertex(verts, p2.0, p2.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx);
            push_hw_vertex(verts, p1.0, p1.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx);
            push_hw_vertex(verts, p3.0, p3.1, 1.0, 0.0, c1[0], c1[1], c1[2], 0.0, 0.0, meta_idx);
            push_hw_vertex(verts, p2.0, p2.1, 1.0, 0.0, c0[0], c0[1], c0[2], 0.0, 0.0, meta_idx);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            Some(HwPackedMeta {
                vertex_count: 6,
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
            push_hw_meta(metas, &[flags, tpage_xy, clut_xy, texwin, uv_bounds, 0]);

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
            push_hw_vertex(verts, fx0, fy0, 1.0, 0.0, rf, gf, bf, ua0, va0, meta_idx);
            push_hw_vertex(verts, fx1, fy0, 1.0, 0.0, rf, gf, bf, ua1, va0, meta_idx);
            push_hw_vertex(verts, fx0, fy1, 1.0, 0.0, rf, gf, bf, ua0, va1, meta_idx);
            push_hw_vertex(verts, fx1, fy0, 1.0, 0.0, rf, gf, bf, ua1, va0, meta_idx);
            push_hw_vertex(verts, fx1, fy1, 1.0, 0.0, rf, gf, bf, ua1, va1, meta_idx);
            push_hw_vertex(verts, fx0, fy1, 1.0, 0.0, rf, gf, bf, ua0, va1, meta_idx);

            let mut dst_tiles = TileMask::default();
            dst_tiles.set_rect(min_x, min_y, max_x, max_y);
            let mut src_tiles = TileMask::default();
            if textured {
                src_tiles.set_tex_source(&tex);
            }
            Some(HwPackedMeta {
                vertex_count: 6,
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

/// Returns `true` when two wrapping 1x VRAM rectangles overlap.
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
