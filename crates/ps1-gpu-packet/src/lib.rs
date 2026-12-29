//! Portable zero-import `PS1G` GPU command-packet backend implementing [`ps1_gpu::GpuBackend`].
//!
//! Collects per-frame PlayStation GP0 draw calls, `GP0(A0h)` VRAM uploads, and `GP0(80h)` VRAM
//! copies into a compact 4-byte-aligned binary packet for host WebGPU / WebGL2 execution, while
//! keeping a lazy 1x CPU shadow replay queue for synchronous `GP0(C0h)` VRAM-to-CPU reads and
//! savestates without ever stalling on asynchronous browser GPU readbacks.

#![forbid(unsafe_code)]

mod pack;

use core::any::Any;
use std::collections::VecDeque;

use ps1_gpu::{
    DisplayInfo, Gpu, GpuBackend, GpuDrawCmd, RenderConfig, TexParams, VRAM_HALFWORD_COUNT,
    VRAM_HEIGHT, VRAM_WIDTH,
};

pub use pack::{HW_META_BYTES, HW_VERTEX_BYTES};
use pack::{TileMask, pack_hw_draw_cmd, vram_rects_overlap};

/// FourCC format tag advertised to `forge-app` / `forge-wasm` hosts (`"PS1G"`).
pub const PS1G_FORMAT: [u8; 4] = *b"PS1G";
/// Binary wire version of the `PS1G` packet layout.
pub const PS1G_VERSION: u32 = 1;
/// Size in bytes of the fixed `PS1G` packet header (`16 x u32`).
pub const PS1G_HEADER_BYTES: usize = 64;
/// Size in bytes of one serialized `OpRecord` (`8 x u32`).
pub const PS1G_OP_BYTES: usize = 32;
/// Size in bytes of one serialized `DrawRun` (`6 x u32`).
pub const PS1G_RUN_BYTES: usize = 24;

/// Packet flag: upload full 1 MiB 1x VRAM before executing this frame's operations.
pub const PS1G_FLAG_FULL_VRAM_SYNC: u32 = 1 << 0;
/// Packet flag: display output is blanked (`GP1(03h)`).
pub const PS1G_FLAG_DISPLAY_DISABLED: u32 = 1 << 1;
/// Packet flag: 24-bit RGB display scanout (`GP1(08h)` bit 4).
pub const PS1G_FLAG_DISPLAY_RGB24: u32 = 1 << 2;
/// Packet flag: downsample `scale x scale` display output to 1x SSAA.
pub const PS1G_FLAG_DOWNSAMPLE_SSAA: u32 = 1 << 3;
/// Packet flag: post-process FXAA enabled.
pub const PS1G_FLAG_FXAA: u32 = 1 << 4;
/// Packet flag: PGXP hardware depth buffer active.
pub const PS1G_FLAG_PGXP_DEPTH: u32 = 1 << 5;
/// Packet flag: 480i interlaced display mode active.
pub const PS1G_FLAG_INTERLACED_480I: u32 = 1 << 6;
/// Packet flag: current 480i field parity is odd.
pub const PS1G_FLAG_INTERLACE_ODD: u32 = 1 << 7;

const OP_DRAW_BATCH: u32 = 0;
const OP_CPU_UPLOAD: u32 = 1;
const OP_VRAM_COPY: u32 = 2;

/// Compact overwritten shadow draws via exact backward dead-draw culling once the queue reaches
/// this many ops.
const SHADOW_COMPACT_THRESHOLD: usize = 4_096;
/// If the queue still exceeds this size after compaction (for example, in a game that overwrites
/// its framebuffer via textured skyboxes rather than `QuickFill` or opaque rects), drain a small
/// bounded batch from the front so no single frame ever stalls on CPU software rasterization.
const SHADOW_DRAIN_THRESHOLD: usize = 3_072;
/// Maximum ops replayed per incremental front drain (~0.2-0.4 ms in WASM instead of 40-55 ms).
const SHADOW_DRAIN_BATCH: usize = 512;
/// Maximum queued `GP0(A0h)` upload payload retained before compacting / draining.
const MAX_SHADOW_UPLOAD_BYTES: usize = 4 << 20;
/// Maximum active kill rectangles tracked during backward dead-draw compaction.
const MAX_KILL_RECTS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
struct PipelineKey {
    blend: u8,
    depth: u8,
    stencil: u8,
}

#[derive(Clone, Copy)]
struct DrawRun {
    first_vertex: u32,
    vertex_count: u32,
    scissor_1x: [i32; 4],
    key: PipelineKey,
    stp_filter: u32,
    check_mask: bool,
    invalidates_stencil: bool,
}

#[derive(Clone, Copy)]
enum OpRecord {
    DrawBatch { run_start: u32, run_count: u32, rtt_copy_rect: Option<[i32; 4]>, uses_rtt: bool },
    CpuUpload { dst_x: u16, dst_y: u16, w: u16, h: u16, flags: u32, half_offset: u32 },
    VramCopy { src_x: u16, src_y: u16, dst_x: u16, dst_y: u16, w: u16, h: u16, flags: u32 },
}

enum ShadowOp {
    Draw(GpuDrawCmd),
    Upload {
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        set_mask_bit: bool,
        check_mask_bit: bool,
        data: Box<[u8]>,
    },
}

#[inline]
fn rect_contained_in_any(r: [i32; 4], killed: &[[i32; 4]]) -> bool {
    killed.iter().any(|k| r[0] >= k[0] && r[1] >= k[1] && r[2] <= k[2] && r[3] <= k[3])
}

#[inline]
fn add_killed_rect(killed: &mut Vec<[i32; 4]>, r: [i32; 4]) {
    if rect_contained_in_any(r, killed) {
        return;
    }
    killed.retain(|k| !(k[0] >= r[0] && k[1] >= r[1] && k[2] <= r[2] && k[3] <= r[3]));
    if killed.len() < MAX_KILL_RECTS {
        killed.push(r);
    }
}

#[inline]
fn invalidate_killed_overlapping(killed: &mut Vec<[i32; 4]>, read_rect: [i32; 4]) {
    killed.retain(|k| !rects_intersect_1x(*k, read_rect));
}

#[inline]
fn invalidate_wrapping_read(killed: &mut Vec<[i32; 4]>, x: usize, y: usize, w: usize, h: usize) {
    if killed.is_empty() || w == 0 || h == 0 {
        return;
    }
    let sx = x & (VRAM_WIDTH - 1);
    let sy = y & (VRAM_HEIGHT - 1);
    let w = w.min(VRAM_WIDTH);
    let h = h.min(VRAM_HEIGHT);
    let x_spans: [(i32, i32); 2] = if sx + w <= VRAM_WIDTH {
        [(sx as i32, (sx + w - 1) as i32), (1, 0)]
    } else {
        [(sx as i32, (VRAM_WIDTH - 1) as i32), (0, (sx + w - VRAM_WIDTH - 1) as i32)]
    };
    let y_spans: [(i32, i32); 2] = if sy + h <= VRAM_HEIGHT {
        [(sy as i32, (sy + h - 1) as i32), (1, 0)]
    } else {
        [(sy as i32, (VRAM_HEIGHT - 1) as i32), (0, (sy + h - VRAM_HEIGHT - 1) as i32)]
    };
    for &(y0, y1) in &y_spans {
        if y0 > y1 {
            continue;
        }
        for &(x0, x1) in &x_spans {
            if x0 > x1 {
                continue;
            }
            invalidate_killed_overlapping(killed, [x0, y0, x1, y1]);
        }
    }
}

#[inline]
fn invalidate_tex_reads(killed: &mut Vec<[i32; 4]>, tex: &TexParams) {
    if killed.is_empty() {
        return;
    }
    // Texpage width in 16-bit VRAM halfwords: 64 for 4bpp, 128 for 8bpp, 256 for 15bpp.
    let page_w = match tex.depth {
        0 => 64,
        1 => 128,
        _ => 256,
    };
    invalidate_wrapping_read(killed, tex.page_x, tex.page_y, page_w, 256);
    if tex.depth == 0 {
        invalidate_wrapping_read(killed, tex.clut_x, tex.clut_y, 16, 1);
    } else if tex.depth == 1 {
        invalidate_wrapping_read(killed, tex.clut_x, tex.clut_y, 256, 1);
    }
}

#[inline]
fn clip_rect_to_draw_area(rect: [i32; 4], draw_area: [i32; 4]) -> Option<[i32; 4]> {
    let x0 = rect[0].max(draw_area[0]).max(0);
    let y0 = rect[1].max(draw_area[1]).max(0);
    let x1 = rect[2].min(draw_area[2]).min((VRAM_WIDTH - 1) as i32);
    let y1 = rect[3].min(draw_area[3]).min((VRAM_HEIGHT - 1) as i32);
    if x0 <= x1 && y0 <= y1 { Some([x0, y0, x1, y1]) } else { None }
}

#[inline]
fn union_rect_1x(acc: &mut Option<[i32; 4]>, x0: i32, y0: i32, x1: i32, y1: i32) {
    match acc {
        Some(r) => {
            r[0] = r[0].min(x0);
            r[1] = r[1].min(y0);
            r[2] = r[2].max(x1);
            r[3] = r[3].max(y1);
        }
        None => *acc = Some([x0, y0, x1, y1]),
    }
}

#[inline]
fn rects_intersect_1x(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

/// Zero-import PlayStation GPU backend that records per-frame `PS1G` binary packets for browser
/// WebGPU / WebGL2 execution and lazily replays 1x CPU shadow state on `GP0(C0h)` / savestates.
pub struct PacketGpuBackend {
    config: RenderConfig,
    /// Full 1 MiB 1x shadow GPU used lazily only when `sync_vram_to_cpu` is called.
    shadow_gpu: Box<Gpu>,
    shadow_ops: VecDeque<ShadowOp>,
    shadow_upload_bytes: usize,
    /// True when the host GPU must receive a fresh full 1 MiB `vram_1x` upload before this frame's ops.
    full_vram_sync: bool,
    /// Per-8x8-block hires mask (`128 x 64 = 8192` bits = `256 x u32`).
    hires_mask: [u32; 256],
    hires_mask_dirty: bool,
    hires_tiles: TileMask,
    rtt_dirty_rect: Option<[i32; 4]>,
    /// Per-frame GPU command buffers (cleared after [`Self::write_packet`]).
    ops: Vec<OpRecord>,
    runs: Vec<DrawRun>,
    verts: Vec<u8>,
    metas: Vec<u8>,
    vert_count: u32,
    meta_count: u32,
    upload_bytes: Vec<u8>,
    upload_halfwords: u32,
}

impl Default for PacketGpuBackend {
    fn default() -> Self {
        Self::new(RenderConfig::default())
    }
}

impl PacketGpuBackend {
    /// Creates a new `PS1G` packet backend with the given initial [`RenderConfig`].
    #[must_use]
    pub fn new(config: RenderConfig) -> Self {
        Self {
            config,
            shadow_gpu: Box::new(Gpu::new()),
            shadow_ops: VecDeque::new(),
            shadow_upload_bytes: 0,
            full_vram_sync: true,
            hires_mask: [0u32; 256],
            hires_mask_dirty: true,
            hires_tiles: TileMask::default(),
            rtt_dirty_rect: None,
            ops: Vec::new(),
            runs: Vec::new(),
            verts: Vec::new(),
            metas: Vec::new(),
            vert_count: 0,
            meta_count: 0,
            upload_bytes: Vec::new(),
            upload_halfwords: 0,
        }
    }

    fn replay_one_shadow_op(&mut self, op: ShadowOp) {
        match op {
            ShadowOp::Draw(cmd) => self.shadow_gpu.replay_draw_cmd_1x(&cmd),
            ShadowOp::Upload { dst_x, dst_y, w, h, set_mask_bit, check_mask_bit, data } => {
                self.shadow_upload_bytes = self.shadow_upload_bytes.saturating_sub(data.len());
                self.shadow_gpu.replay_upload_rect_1x(
                    dst_x,
                    dst_y,
                    w,
                    h,
                    set_mask_bit,
                    check_mask_bit,
                    &data,
                );
            }
        }
    }

    /// Removes shadow ops whose entire destination rectangle is unconditionally overwritten by a
    /// later `QuickFill`, opaque untextured `Rect`, or unmasked `CpuUpload` before any texture
    /// sample or `VramCopy` reads from that rectangle.
    ///
    /// This is 100% bit-exact for final 1x VRAM state and eliminates periodic CPU rasterization
    /// stalls in double-buffered PS1 games.
    fn compact_shadow_ops(&mut self) {
        let len = self.shadow_ops.len();
        if len < 2 {
            return;
        }
        let mut keep = vec![true; len];
        let mut killed: Vec<[i32; 4]> = Vec::with_capacity(MAX_KILL_RECTS);
        let mut dropped_any = false;

        for i in (0..len).rev() {
            match &self.shadow_ops[i] {
                ShadowOp::Draw(GpuDrawCmd::QuickFill { x, y, w, h, .. }) => {
                    if *w == 0 || *h == 0 {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    }
                    let x0 = i32::from(*x);
                    let y0 = i32::from(*y);
                    let x1 = x0 + i32::from(*w) - 1;
                    let y1 = y0 + i32::from(*h) - 1;
                    if x1 < VRAM_WIDTH as i32 && y1 < VRAM_HEIGHT as i32 {
                        let rect = [x0, y0, x1, y1];
                        if rect_contained_in_any(rect, &killed) {
                            keep[i] = false;
                            dropped_any = true;
                        } else {
                            add_killed_rect(&mut killed, rect);
                        }
                    }
                }
                ShadowOp::Draw(GpuDrawCmd::Triangle { v, textured, draw_area, tex, .. }) => {
                    let min_x = v[0].x.min(v[1].x).min(v[2].x);
                    let min_y = v[0].y.min(v[1].y).min(v[2].y);
                    let max_x = v[0].x.max(v[1].x).max(v[2].x);
                    let max_y = v[0].y.max(v[1].y).max(v[2].y);
                    let Some(clipped) =
                        clip_rect_to_draw_area([min_x, min_y, max_x, max_y], *draw_area)
                    else {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    };
                    if rect_contained_in_any(clipped, &killed) {
                        keep[i] = false;
                        dropped_any = true;
                    } else if *textured {
                        invalidate_tex_reads(&mut killed, tex);
                    }
                }
                ShadowOp::Draw(GpuDrawCmd::Line { v0, v1, draw_area, .. }) => {
                    let min_x = v0.x.min(v1.x);
                    let min_y = v0.y.min(v1.y);
                    let max_x = v0.x.max(v1.x);
                    let max_y = v0.y.max(v1.y);
                    let Some(clipped) =
                        clip_rect_to_draw_area([min_x, min_y, max_x, max_y], *draw_area)
                    else {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    };
                    if rect_contained_in_any(clipped, &killed) {
                        keep[i] = false;
                        dropped_any = true;
                    }
                }
                ShadowOp::Draw(GpuDrawCmd::Rect {
                    x0,
                    y0,
                    w,
                    h,
                    textured,
                    semi_trans,
                    check_mask_bit,
                    draw_area,
                    tex,
                    ..
                }) => {
                    if *w <= 0 || *h <= 0 {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    }
                    let Some(clipped) =
                        clip_rect_to_draw_area([*x0, *y0, *x0 + *w - 1, *y0 + *h - 1], *draw_area)
                    else {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    };
                    if rect_contained_in_any(clipped, &killed) {
                        keep[i] = false;
                        dropped_any = true;
                    } else {
                        if *textured {
                            invalidate_tex_reads(&mut killed, tex);
                        } else if !*semi_trans && !*check_mask_bit {
                            add_killed_rect(&mut killed, clipped);
                        }
                    }
                }
                ShadowOp::Draw(GpuDrawCmd::VramCopy {
                    src_x, src_y, dst_x, dst_y, w, h, ..
                }) => {
                    if *w == 0 || *h == 0 {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    }
                    let dx0 = i32::from(*dst_x);
                    let dy0 = i32::from(*dst_y);
                    let dx1 = dx0 + i32::from(*w) - 1;
                    let dy1 = dy0 + i32::from(*h) - 1;
                    if dx1 < VRAM_WIDTH as i32
                        && dy1 < VRAM_HEIGHT as i32
                        && rect_contained_in_any([dx0, dy0, dx1, dy1], &killed)
                    {
                        keep[i] = false;
                        dropped_any = true;
                    } else {
                        invalidate_wrapping_read(
                            &mut killed,
                            usize::from(*src_x),
                            usize::from(*src_y),
                            usize::from(*w),
                            usize::from(*h),
                        );
                    }
                }
                ShadowOp::Upload { dst_x, dst_y, w, h, check_mask_bit, .. } => {
                    if *w == 0 || *h == 0 {
                        keep[i] = false;
                        dropped_any = true;
                        continue;
                    }
                    let dx0 = i32::from(*dst_x);
                    let dy0 = i32::from(*dst_y);
                    let dx1 = dx0 + i32::from(*w) - 1;
                    let dy1 = dy0 + i32::from(*h) - 1;
                    if dx1 < VRAM_WIDTH as i32 && dy1 < VRAM_HEIGHT as i32 {
                        let rect = [dx0, dy0, dx1, dy1];
                        if rect_contained_in_any(rect, &killed) {
                            keep[i] = false;
                            dropped_any = true;
                        } else if !*check_mask_bit {
                            add_killed_rect(&mut killed, rect);
                        }
                    }
                }
            }
        }

        if !dropped_any {
            return;
        }
        let mut idx = 0usize;
        let mut reclaimed_bytes = 0usize;
        self.shadow_ops.retain(|op| {
            let k = keep[idx];
            idx += 1;
            if !k && let ShadowOp::Upload { data, .. } = op {
                reclaimed_bytes += data.len();
            }
            k
        });
        self.shadow_upload_bytes = self.shadow_upload_bytes.saturating_sub(reclaimed_bytes);
    }

    fn maintain_shadow_queue(&mut self) {
        if self.shadow_ops.len() < SHADOW_COMPACT_THRESHOLD
            && self.shadow_upload_bytes < MAX_SHADOW_UPLOAD_BYTES
        {
            return;
        }
        self.compact_shadow_ops();
        if self.shadow_ops.len() >= SHADOW_DRAIN_THRESHOLD
            || self.shadow_upload_bytes >= MAX_SHADOW_UPLOAD_BYTES
        {
            let mut drained = 0usize;
            while drained < SHADOW_DRAIN_BATCH
                && (self.shadow_ops.len() >= SHADOW_DRAIN_THRESHOLD
                    || self.shadow_upload_bytes >= MAX_SHADOW_UPLOAD_BYTES)
            {
                let Some(op) = self.shadow_ops.pop_front() else {
                    break;
                };
                self.replay_one_shadow_op(op);
                drained += 1;
            }
        }
    }

    fn flush_shadow_ops(&mut self) {
        if self.shadow_ops.is_empty() {
            return;
        }
        self.compact_shadow_ops();
        while let Some(op) = self.shadow_ops.pop_front() {
            self.replay_one_shadow_op(op);
        }
        self.shadow_upload_bytes = 0;
    }

    fn clear_frame_buffers(&mut self) {
        self.ops.clear();
        self.runs.clear();
        self.verts.clear();
        self.metas.clear();
        self.vert_count = 0;
        self.meta_count = 0;
        self.upload_bytes.clear();
        self.upload_halfwords = 0;
    }

    fn hires_mask_set_rect(&mut self, min_x: i32, min_y: i32, max_x: i32, max_y: i32) {
        let bx0 = (min_x.clamp(0, (VRAM_WIDTH - 1) as i32) >> 3) as u32;
        let bx1 = (max_x.clamp(0, (VRAM_WIDTH - 1) as i32) >> 3) as u32;
        let by0 = (min_y.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 3) as u32;
        let by1 = (max_y.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 3) as u32;
        for by in by0..=by1 {
            let row = by << 7;
            for bx in bx0..=bx1 {
                let bit = row | bx;
                let word = (bit >> 5) as usize;
                let mask = 1u32 << (bit & 31);
                if (self.hires_mask[word] & mask) == 0 {
                    self.hires_mask[word] |= mask;
                    self.hires_mask_dirty = true;
                }
            }
        }
    }

    fn hires_mask_clear_wrapping_rect(&mut self, x: usize, y: usize, w: usize, h: usize) {
        if w == 0 || h == 0 {
            return;
        }
        for dy in (0..h).step_by(8) {
            let vy = (y + dy) & (VRAM_HEIGHT - 1);
            let row = ((vy >> 3) as u32) << 7;
            for dx in (0..w).step_by(8) {
                let vx = (x + dx) & (VRAM_WIDTH - 1);
                let bit = row | ((vx >> 3) as u32);
                let word = (bit >> 5) as usize;
                let mask = 1u32 << (bit & 31);
                if (self.hires_mask[word] & mask) != 0 {
                    self.hires_mask[word] &= !mask;
                    self.hires_mask_dirty = true;
                }
            }
        }
        // Also clear final edge blocks if width/height is not a multiple of 8.
        let vy_last = (y + h - 1) & (VRAM_HEIGHT - 1);
        let vx_last = (x + w - 1) & (VRAM_WIDTH - 1);
        for &(vx, vy) in
            &[(vx_last, y & (VRAM_HEIGHT - 1)), (x & (VRAM_WIDTH - 1), vy_last), (vx_last, vy_last)]
        {
            let bit = (((vy >> 3) as u32) << 7) | ((vx >> 3) as u32);
            let word = (bit >> 5) as usize;
            let mask = 1u32 << (bit & 31);
            if (self.hires_mask[word] & mask) != 0 {
                self.hires_mask[word] &= !mask;
                self.hires_mask_dirty = true;
            }
        }
    }

    /// Forces the next emitted `PS1G` packet to include a full 1 MiB 1x VRAM snapshot (for
    /// example when the browser recreates its GPU context).
    pub fn request_full_sync(&mut self) {
        self.full_vram_sync = true;
        self.hires_mask_dirty = true;
    }

    /// Serializes all pending GPU operations and the current [`DisplayInfo`] into a self-contained
    /// `PS1G` binary packet, then clears the per-frame command queue.
    pub fn write_packet(&mut self, info: DisplayInfo, out: &mut Vec<u8>) {
        let scale = self.config.scale.clamp(1, 8);
        let mut flags = 0u32;
        let include_full_vram = self.full_vram_sync;
        if include_full_vram {
            // Ensure shadow VRAM reflects everything prior to this frame's ops if needed.
            self.flush_shadow_ops();
            flags |= PS1G_FLAG_FULL_VRAM_SYNC;
            self.full_vram_sync = false;
        }
        if info.disabled {
            flags |= PS1G_FLAG_DISPLAY_DISABLED;
        }
        if info.rgb24 {
            flags |= PS1G_FLAG_DISPLAY_RGB24;
        }
        if self.config.downsample.active_for(info, scale) {
            flags |= PS1G_FLAG_DOWNSAMPLE_SSAA;
        }
        if self.config.fxaa {
            flags |= PS1G_FLAG_FXAA;
        }
        if self.config.pgxp_depth_buffer {
            flags |= PS1G_FLAG_PGXP_DEPTH;
        }
        if info.is_interlaced_480i() {
            flags |= PS1G_FLAG_INTERLACED_480I;
        }
        if info.interlace_field {
            flags |= PS1G_FLAG_INTERLACE_ODD;
        }

        let include_hires_mask = self.hires_mask_dirty || include_full_vram;
        self.hires_mask_dirty = false;

        let upload_padded_len = (self.upload_bytes.len() + 3) & !3;
        let total_bytes = PS1G_HEADER_BYTES
            + if include_full_vram { VRAM_HALFWORD_COUNT * 2 } else { 0 }
            + if include_hires_mask { 1024 } else { 0 }
            + self.ops.len() * PS1G_OP_BYTES
            + self.runs.len() * PS1G_RUN_BYTES
            + self.verts.len()
            + self.metas.len()
            + upload_padded_len;
        out.clear();
        out.reserve(total_bytes);

        let disp_xy = u32::from(info.vram_x) | (u32::from(info.vram_y) << 16);
        let disp_wh = (info.width as u32 & 0xFFFF) | (((info.height as u32) & 0xFFFF) << 16);

        out.extend_from_slice(&PS1G_FORMAT);
        for word in [
            PS1G_VERSION,
            flags,
            scale,
            self.config.filter.code(),
            self.config.anisotropy.clamp(1, 16),
            self.config.color_precision as u32,
            disp_xy,
            disp_wh,
            self.ops.len() as u32,
            self.runs.len() as u32,
            self.vert_count,
            self.meta_count,
            self.upload_halfwords,
            u32::from(include_hires_mask),
            0u32,
        ] {
            out.extend_from_slice(&word.to_le_bytes());
        }

        if include_full_vram {
            for &px in self.shadow_gpu.vram() {
                out.extend_from_slice(&px.to_le_bytes());
            }
        }

        if include_hires_mask {
            for &word in &self.hires_mask {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }

        for op in &self.ops {
            let words: [u32; 8] = match *op {
                OpRecord::DrawBatch { run_start, run_count, rtt_copy_rect, uses_rtt } => {
                    let mut bflags = 0u32;
                    let (rx0, ry0, rx1, ry1) = if let Some(r) = rtt_copy_rect {
                        bflags |= 1;
                        (r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32)
                    } else {
                        (0, 0, 0, 0)
                    };
                    if uses_rtt {
                        bflags |= 2;
                    }
                    [OP_DRAW_BATCH, run_start, run_count, bflags, rx0, ry0, rx1, ry1]
                }
                OpRecord::CpuUpload { dst_x, dst_y, w, h, flags, half_offset } => [
                    OP_CPU_UPLOAD,
                    u32::from(dst_x),
                    u32::from(dst_y),
                    u32::from(w),
                    u32::from(h),
                    flags,
                    half_offset,
                    0,
                ],
                OpRecord::VramCopy { src_x, src_y, dst_x, dst_y, w, h, flags } => [
                    OP_VRAM_COPY,
                    u32::from(src_x),
                    u32::from(src_y),
                    u32::from(dst_x),
                    u32::from(dst_y),
                    u32::from(w),
                    u32::from(h),
                    flags,
                ],
            };
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }

        for run in &self.runs {
            let sc0 =
                (run.scissor_1x[0] as u32 & 0xFFFF) | (((run.scissor_1x[1] as u32) & 0xFFFF) << 16);
            let sc1 =
                (run.scissor_1x[2] as u32 & 0xFFFF) | (((run.scissor_1x[3] as u32) & 0xFFFF) << 16);
            let state_bits = u32::from(run.key.blend & 7)
                | (u32::from(run.key.depth & 3) << 4)
                | (u32::from(run.key.stencil & 3) << 8)
                | (u32::from(run.check_mask) << 12)
                | (u32::from(run.invalidates_stencil) << 13);
            for w in [run.first_vertex, run.vertex_count, sc0, sc1, state_bits, run.stp_filter] {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }

        out.extend_from_slice(&self.verts);
        out.extend_from_slice(&self.metas);
        out.extend_from_slice(&self.upload_bytes);
        while out.len() & 3 != 0 {
            out.push(0);
        }

        self.clear_frame_buffers();
    }
}

impl GpuBackend for PacketGpuBackend {
    fn push_cmd(&mut self, cmd: GpuDrawCmd) {
        self.shadow_ops.push_back(ShadowOp::Draw(cmd));
        self.maintain_shadow_queue();

        if let GpuDrawCmd::VramCopy {
            src_x,
            src_y,
            dst_x,
            dst_y,
            w,
            h,
            set_mask_bit,
            check_mask_bit,
        } = cmd
        {
            if w == 0 || h == 0 {
                return;
            }
            let serial = vram_rects_overlap(
                usize::from(src_x),
                usize::from(src_y),
                usize::from(dst_x),
                usize::from(dst_y),
                usize::from(w),
                usize::from(h),
            );
            let flags = u32::from(set_mask_bit)
                | (u32::from(check_mask_bit) << 1)
                | (u32::from(serial) << 2);
            self.ops.push(OpRecord::VramCopy { src_x, src_y, dst_x, dst_y, w, h, flags });
            let mut src_tiles = TileMask::default();
            src_tiles.set_wrapping_rect(
                usize::from(src_x),
                usize::from(src_y),
                usize::from(w),
                usize::from(h),
            );
            if self.hires_tiles.intersects(src_tiles) {
                self.hires_tiles.set_wrapping_rect(
                    usize::from(dst_x),
                    usize::from(dst_y),
                    usize::from(w),
                    usize::from(h),
                );
                self.rtt_dirty_rect =
                    Some([0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32]);
            }
            return;
        }

        let scale = self.config.scale.clamp(1, 8);
        let pgxp_persp = self.config.pgxp_perspective;
        let pgxp_depth = self.config.pgxp_depth_buffer;
        let first_vert = self.vert_count;
        let meta_idx = self.meta_count;

        let Some(meta) = pack_hw_draw_cmd(
            &cmd,
            &mut self.verts,
            &mut self.metas,
            meta_idx,
            scale,
            pgxp_persp,
            pgxp_depth,
        ) else {
            return;
        };

        let uses_rtt = meta.is_15bpp_tex && self.hires_tiles.intersects(meta.src_tiles);
        let rtt_copy_rect = if uses_rtt {
            let needs_copy = match (self.rtt_dirty_rect, meta.src_rect_1x) {
                (Some(d), Some(s)) => rects_intersect_1x(d, s),
                (Some(_), None) => true,
                (None, _) => false,
            };
            if needs_copy { self.rtt_dirty_rect.take() } else { None }
        } else {
            None
        };

        self.vert_count += meta.vertex_count;
        self.meta_count += 1;
        self.hires_mask_set_rect(meta.min_x, meta.min_y, meta.max_x, meta.max_y);
        self.hires_tiles.union_with(meta.dst_tiles);
        union_rect_1x(&mut self.rtt_dirty_rect, meta.min_x, meta.min_y, meta.max_x, meta.max_y);

        let depth_opaque = if meta.is_quick_fill && pgxp_depth {
            3u8
        } else if pgxp_depth && meta.is_pgxp_depth {
            1u8
        } else {
            0u8
        };
        let depth_trans = if pgxp_depth && meta.is_pgxp_depth { 2u8 } else { 0u8 };

        let mut runs_buf: [DrawRun; 2] = [DrawRun {
            first_vertex: first_vert,
            vertex_count: meta.vertex_count,
            scissor_1x: meta.scissor_1x,
            key: PipelineKey { blend: 0, depth: 0, stencil: 0 },
            stp_filter: 0,
            check_mask: meta.check_mask,
            invalidates_stencil: false,
        }; 2];

        let run_cnt: usize = if meta.textured && meta.semi_trans {
            let st1 = if meta.check_mask { if meta.set_mask { 2 } else { 1 } } else { 0 };
            let st2 = if meta.check_mask { 2 } else { 0 };
            runs_buf[0] = DrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: PipelineKey { blend: 0, depth: depth_opaque, stencil: st1 },
                stp_filter: 1,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            runs_buf[1] = DrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: PipelineKey { blend: meta.blend_mode + 1, depth: depth_trans, stencil: st2 },
                stp_filter: 2,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            2
        } else if meta.textured && meta.check_mask && !meta.set_mask {
            runs_buf[0] = DrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: PipelineKey { blend: 0, depth: depth_opaque, stencil: 1 },
                stp_filter: 1,
                check_mask: true,
                invalidates_stencil: false,
            };
            runs_buf[1] = DrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: PipelineKey { blend: 0, depth: depth_opaque, stencil: 2 },
                stp_filter: 2,
                check_mask: true,
                invalidates_stencil: false,
            };
            2
        } else {
            let blend = if meta.semi_trans { meta.blend_mode + 1 } else { 0 };
            let depth = if meta.semi_trans { depth_trans } else { depth_opaque };
            let stencil = if meta.check_mask { if meta.set_mask { 2 } else { 1 } } else { 0 };
            runs_buf[0] = DrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: PipelineKey { blend, depth, stencil },
                stp_filter: 0,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            1
        };

        if rtt_copy_rect.is_some() {
            let run_start = self.runs.len() as u32;
            self.runs.extend_from_slice(&runs_buf[..run_cnt]);
            self.ops.push(OpRecord::DrawBatch {
                run_start,
                run_count: run_cnt as u32,
                rtt_copy_rect,
                uses_rtt: true,
            });
            return;
        }

        // Coalesce consecutive single-pass runs sharing identical pipeline state and scissor.
        if run_cnt == 1
            && let Some(OpRecord::DrawBatch {
                run_start, run_count, uses_rtt: batch_uses_rtt, ..
            }) = self.ops.last_mut()
            && *run_count > 0
        {
            *batch_uses_rtt |= uses_rtt;
            let last_idx = (*run_start + *run_count - 1) as usize;
            let last = &mut self.runs[last_idx];
            let r = runs_buf[0];
            if last.key == r.key
                && last.scissor_1x == r.scissor_1x
                && last.stp_filter == 0
                && r.stp_filter == 0
                && last.check_mask == r.check_mask
                && last.first_vertex + last.vertex_count == r.first_vertex
            {
                last.vertex_count += r.vertex_count;
                last.invalidates_stencil |= r.invalidates_stencil;
                return;
            }
            self.runs.push(r);
            *run_count += 1;
            return;
        }

        if let Some(OpRecord::DrawBatch { run_count, uses_rtt: batch_uses_rtt, .. }) =
            self.ops.last_mut()
        {
            *batch_uses_rtt |= uses_rtt;
            self.runs.extend_from_slice(&runs_buf[..run_cnt]);
            *run_count += run_cnt as u32;
            return;
        }

        let run_start = self.runs.len() as u32;
        self.runs.extend_from_slice(&runs_buf[..run_cnt]);
        self.ops.push(OpRecord::DrawBatch {
            run_start,
            run_count: run_cnt as u32,
            rtt_copy_rect: None,
            uses_rtt,
        });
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
        if w == 0 || h == 0 || bytes.is_empty() {
            return;
        }
        // Keep shadow state accurate with zero overhead when no draws are pending.
        if self.shadow_ops.is_empty() {
            self.shadow_gpu.replay_upload_rect_1x(
                dst_x,
                dst_y,
                w,
                h,
                set_mask_bit,
                check_mask_bit,
                bytes,
            );
        } else {
            self.shadow_upload_bytes += bytes.len();
            self.shadow_ops.push_back(ShadowOp::Upload {
                dst_x,
                dst_y,
                w,
                h,
                set_mask_bit,
                check_mask_bit,
                data: bytes.to_vec().into_boxed_slice(),
            });
            self.maintain_shadow_queue();
        }

        let half_count = (bytes.len() / 2) as u32;
        let half_offset = self.upload_halfwords;
        self.upload_bytes.extend_from_slice(&bytes[..half_count as usize * 2]);
        self.upload_halfwords += half_count;

        let flags = u32::from(set_mask_bit) | (u32::from(check_mask_bit) << 1);
        self.ops.push(OpRecord::CpuUpload { dst_x, dst_y, w, h, flags, half_offset });
        self.hires_mask_clear_wrapping_rect(
            usize::from(dst_x),
            usize::from(dst_y),
            usize::from(w),
            usize::from(h),
        );
    }

    fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
        self.shadow_gpu.load_vram_1x(vram);
        self.shadow_ops.clear();
        self.shadow_upload_bytes = 0;
        self.clear_frame_buffers();
        self.hires_mask.fill(0);
        self.hires_mask_dirty = true;
        self.hires_tiles.clear();
        self.rtt_dirty_rect = None;
        self.full_vram_sync = true;
    }

    fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]) {
        self.flush_shadow_ops();
        self.shadow_gpu.copy_vram_1x_to(vram);
    }

    fn set_config(&mut self, config: RenderConfig) {
        self.config = config;
    }

    fn config(&self) -> RenderConfig {
        self.config
    }

    fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize) {
        // Fallback CPU readout if a non-packet caller ever asks for pixels while attached.
        self.flush_shadow_ops();
        let w = info.width;
        let h = info.height;
        if info.disabled {
            let bytes = w * h * 4;
            for px in out[..bytes].as_chunks_mut::<4>().0 {
                *px = [0, 0, 0, 0xFF];
            }
            return (w, h);
        }
        let vram = self.shadow_gpu.vram();
        let mut dst = 0usize;
        for y in 0..h {
            let vy = (usize::from(info.vram_y) + y) & (VRAM_HEIGHT - 1);
            let row = vy * VRAM_WIDTH;
            for x in 0..w {
                let vx = (usize::from(info.vram_x) + x) & (VRAM_WIDTH - 1);
                let px = vram[row + vx];
                let r5 = (px & 31) as u8;
                let g5 = ((px >> 5) & 31) as u8;
                let b5 = ((px >> 10) & 31) as u8;
                out[dst] = (r5 << 3) | (r5 >> 2);
                out[dst + 1] = (g5 << 3) | (g5 >> 2);
                out[dst + 2] = (b5 << 3) | (b5 >> 2);
                out[dst + 3] = 0xFF;
                dst += 4;
            }
        }
        (w, h)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use ps1_gpu::{ColorPrecision, TexFilter, TexParams, Vertex};

    use super::*;

    fn disp_320x240() -> DisplayInfo {
        DisplayInfo {
            disabled: false,
            rgb24: false,
            vram_x: 0,
            vram_y: 0,
            width: 320,
            height: 240,
            interlace: false,
            vres_480: false,
            interlace_field: false,
        }
    }

    fn sample_tex(page_x: usize, depth: u8) -> TexParams {
        TexParams {
            page_x,
            page_y: 0,
            clut_x: 0,
            clut_y: 0,
            depth,
            blend_mode: 0,
            win_mask_x: 0xFF,
            win_mask_y: 0xFF,
            win_off_x: 0,
            win_off_y: 0,
        }
    }

    #[test]
    fn packet_backend_emits_ps1g_header_and_replays_exact_1x_shadow_vram() {
        let cfg = RenderConfig {
            scale: 4,
            filter: TexFilter::Bilinear,
            color_precision: ColorPrecision::TrueColor24Bit,
            ..RenderConfig::default()
        };
        let mut backend = PacketGpuBackend::new(cfg);

        // QuickFill + untextured triangle + 2-pass semi-transparent textured rect.
        backend.push_cmd(GpuDrawCmd::QuickFill { x: 0, y: 0, w: 64, h: 64, color15: 0x001F });
        backend.push_cmd(GpuDrawCmd::Triangle {
            v: [
                Vertex { x: 4, y: 4, r: 0, g: 248, b: 0, u: 0, v: 0 },
                Vertex { x: 24, y: 4, r: 0, g: 248, b: 0, u: 0, v: 0 },
                Vertex { x: 4, y: 24, r: 0, g: 248, b: 0, u: 0, v: 0 },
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
            tex: sample_tex(0, 0),
            pgxp: None,
        });
        backend.upload_rect_bytes(
            512,
            0,
            2,
            2,
            false,
            false,
            &[0x1F, 0x00, 0xE0, 0x03, 0x00, 0x7C, 0xFF, 0x7F],
        );
        backend.push_cmd(GpuDrawCmd::Rect {
            x0: 10,
            y0: 10,
            w: 4,
            h: 4,
            r: 128,
            g: 128,
            b: 128,
            u0: 0,
            v0: 0,
            textured: true,
            raw_tex: true,
            semi_trans: true,
            tex_x_flip: false,
            tex_y_flip: false,
            semi_trans_mode: 0,
            set_mask_bit: false,
            check_mask_bit: false,
            draw_area: [0, 0, 319, 239],
            tex: sample_tex(512, 2),
        });

        let mut pkt = Vec::new();
        backend.write_packet(disp_320x240(), &mut pkt);
        assert_eq!(&pkt[0..4], b"PS1G");
        let version = u32::from_le_bytes(pkt[4..8].try_into().unwrap());
        let flags = u32::from_le_bytes(pkt[8..12].try_into().unwrap());
        let scale = u32::from_le_bytes(pkt[12..16].try_into().unwrap());
        let op_count = u32::from_le_bytes(pkt[36..40].try_into().unwrap());
        let run_count = u32::from_le_bytes(pkt[40..44].try_into().unwrap());
        let vert_count = u32::from_le_bytes(pkt[44..48].try_into().unwrap());
        let meta_count = u32::from_le_bytes(pkt[48..52].try_into().unwrap());
        assert_eq!(version, PS1G_VERSION);
        assert_ne!(flags & PS1G_FLAG_FULL_VRAM_SYNC, 0);
        assert_eq!(scale, 4);
        assert_eq!(op_count, 3); // DrawBatch + CpuUpload + DrawBatch
        assert_eq!(run_count, 4); // QuickFill + Triangle + 2-pass textured semi-trans Rect
        assert_eq!(vert_count, 6 + 3 + 6);
        assert_eq!(meta_count, 3);

        // Synchronous shadow VRAM readback matches exact 1x pixels.
        let mut vram = Box::new([0u16; VRAM_HALFWORD_COUNT]);
        backend.sync_vram_to_cpu(&mut vram);
        assert_eq!(vram[0], 0x001F, "QuickFill wrote red at (0,0)");
        assert_eq!(vram[6 * VRAM_WIDTH + 6], 0x03E0, "Triangle wrote green at (6,6)");
        assert_eq!(vram[512], 0x001F, "GP0(A0h) uploaded texel at (512,0)");

        // Second frame clears FULL_VRAM_SYNC flag and starts empty.
        backend.write_packet(disp_320x240(), &mut pkt);
        let flags2 = u32::from_le_bytes(pkt[8..12].try_into().unwrap());
        assert_eq!(flags2 & PS1G_FLAG_FULL_VRAM_SYNC, 0);
        assert_eq!(u32::from_le_bytes(pkt[36..40].try_into().unwrap()), 0);
    }

    #[test]
    fn shadow_compaction_and_incremental_drain_match_exact_1x_vram() {
        let mut backend = PacketGpuBackend::new(RenderConfig::default());
        let mut ref_gpu = Gpu::new();

        // Upload a 4x4 15bpp texture at (512, 0).
        let tex_bytes: Vec<u8> =
            (0u16..16).flat_map(|i| (0x0421 * (i + 1)).to_le_bytes()).collect();
        backend.upload_rect_bytes(512, 0, 4, 4, false, false, &tex_bytes);
        ref_gpu.replay_upload_rect_1x(512, 0, 4, 4, false, false, &tex_bytes);

        // Simulate 16 double-buffered frames (> SHADOW_COMPACT_THRESHOLD ops), including an
        // offscreen VramCopy out of framebuffer A before framebuffer A is cleared again.
        let mut pkt = Vec::new();
        for frame in 0..16u16 {
            let fb_y = if frame & 1 == 0 { 0u16 } else { 240u16 };
            let da = [0, i32::from(fb_y), 319, i32::from(fb_y) + 239];
            let qf =
                GpuDrawCmd::QuickFill { x: 0, y: fb_y, w: 320, h: 240, color15: 0x001F ^ frame };
            backend.push_cmd(qf);
            ref_gpu.replay_draw_cmd_1x(&qf);

            for t in 0..300i32 {
                let x = (t * 7) % 280;
                let y = i32::from(fb_y) + ((t * 5) % 200);
                let tri = GpuDrawCmd::Triangle {
                    v: [
                        Vertex {
                            x,
                            y,
                            r: i32::from((frame * 13) & 0xFF),
                            g: 180,
                            b: 64,
                            u: 0,
                            v: 0,
                        },
                        Vertex { x: x + 12, y, r: 100, g: (t * 3) & 0xFF, b: 200, u: 3, v: 0 },
                        Vertex { x, y: y + 12, r: 40, g: 220, b: 120, u: 0, v: 3 },
                    ],
                    gouraud: true,
                    textured: t % 5 == 0,
                    raw_tex: false,
                    semi_trans: t % 7 == 0,
                    dither: false,
                    semi_trans_mode: (t & 3) as u8,
                    set_mask_bit: false,
                    check_mask_bit: false,
                    draw_area: da,
                    tex: sample_tex(512, 2),
                    pgxp: None,
                };
                backend.push_cmd(tri);
                ref_gpu.replay_draw_cmd_1x(&tri);
            }

            if frame == 5 {
                // Copy a patch from framebuffer B to offscreen (640, 0) before B is overwritten.
                let cp = GpuDrawCmd::VramCopy {
                    src_x: 10,
                    src_y: 250,
                    dst_x: 640,
                    dst_y: 0,
                    w: 16,
                    h: 16,
                    set_mask_bit: false,
                    check_mask_bit: false,
                };
                backend.push_cmd(cp);
                ref_gpu.replay_draw_cmd_1x(&cp);
            }
            backend.write_packet(disp_320x240(), &mut pkt);
        }

        // Compaction kept the queue small well below the old 65k cap.
        assert!(
            backend.shadow_ops.len() < SHADOW_COMPACT_THRESHOLD,
            "shadow queue should stay compacted (got {})",
            backend.shadow_ops.len()
        );

        let mut got_vram = Box::new([0u16; VRAM_HALFWORD_COUNT]);
        backend.sync_vram_to_cpu(&mut got_vram);
        assert_eq!(&got_vram[..], ref_gpu.vram(), "compacted shadow VRAM must be bit-identical");
    }
}
