//! Vulkan 1.1 compute-shader PlayStation GPU backend implementing [`ps1_gpu::GpuBackend`].
//!
//! Features:
//! - **1x bit-exact mode:** exact integer half-space edge equations, 20.12 fixed-point
//!   RGB/UV gradients, 4bpp/8bpp/15bpp CLUT + texture window, 4x4 Bayer dithering, bit-15
//!   mask bit, and all 4 semi-transparency blend modes over canonical 1024x512 VRAM.
//! - **2x / 4x upscaling:** crack-free scaled geometry into a high-res VRAM buffer with
//!   Nearest, Bilinear, and Anisotropic texture filtering, high-res render-to-texture
//!   sampling, and automatic downsampling on `GP0(C0h)` CPU readbacks and savestates.
//! - **FXAA:** optional compute-shader anti-aliasing pass on the presented display image.
//! - **Zero-copy presentation:** optional Unix external-memory buffer sharing matching
//!   `forge-app`'s `Screen::share` / `Screen::shared` protocol.
#![deny(unsafe_code)]

mod cmd;
mod shaders;
#[cfg(unix)]
pub mod share;
mod vulkan;

use core::any::Any;

use ash::vk;
use ps1_gpu::{
    DisplayInfo, GpuBackend, GpuDrawCmd, RenderConfig, TexFilter, VRAM_HALFWORD_COUNT, VRAM_HEIGHT,
    VRAM_WIDTH,
};

use crate::cmd::{GPU_PRIM_BYTES, TileMask, pack_draw_cmd, vram_rects_overlap};
#[cfg(unix)]
use crate::share::SharedRing;
#[cfg(unix)]
pub use crate::share::{SharedBufferExport, SharedFrame, SharedPresent};
use crate::vulkan::{Buffer, CmdRecorder, ComputePipeline, VkContext};
pub use crate::vulkan::{DeviceInfo, DeviceKind, enumerate_devices};

/// Initial capacity of the per-frame primitive staging buffer (16,384 primitives = 2.5 MiB).
const INITIAL_PRIM_CAP: usize = 16_384;
/// Initial capacity of the per-frame `GP0(A0h)` upload halfword buffer (524,288 halfwords = 1 MiB).
const INITIAL_UPLOAD_HALFS: usize = VRAM_HALFWORD_COUNT;
/// Size of `vram_1x` storage buffer (`1024 * 512` `u32` words = 2 MiB).
const VRAM_1X_BYTES: u64 = (VRAM_HALFWORD_COUNT * 4) as u64;
/// Size of `hires_mask` storage buffer (`128 * 64` bits = 256 `u32`s = 1 KiB).
const HIRES_MASK_BYTES: u64 = 256 * 4;

enum QueuedOp {
    DrawBatch {
        offset: u32,
        count: u32,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
    },
    CpuUpload {
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        flags: u32,
        half_offset: u32,
    },
    VramCopy {
        src_x: u16,
        src_y: u16,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        flags: u32,
        serial: bool,
    },
}

/// Active PlayStation Vulkan 1.1 compute GPU backend.
pub struct VulkanGpu {
    vk: VkContext,
    config: RenderConfig,

    // Compute pipelines.
    pipe_raster_1x: ComputePipeline,
    pipe_raster_hi: ComputePipeline,
    pipe_vram_ops: ComputePipeline,
    pipe_downsample: ComputePipeline,
    pipe_display: ComputePipeline,
    pipe_fxaa: ComputePipeline,

    // Device-local VRAM buffers.
    vram_1x: Buffer,
    vram_hi: Buffer,
    vram_hi_scale: u32,
    hires_mask: Buffer,

    // Host-visible staging buffers.
    vram_staging: Buffer,
    prim_buf: Buffer,
    prim_cap: usize,
    upload_buf: Buffer,
    upload_cap_halfs: usize,
    display_out: Buffer,
    fxaa_tmp: Buffer,
    display_cap_bytes: u64,

    // Persistent descriptor sets.
    ds_raster_1x: vk::DescriptorSet,
    ds_raster_hi: vk::DescriptorSet,
    ds_vram_ops: vk::DescriptorSet,
    ds_downsample: vk::DescriptorSet,
    ds_display: vk::DescriptorSet,
    ds_display_to_fxaa: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,

    // CPU-side queued frame operations (flushed in a single Vulkan submit on present/sync).
    prim_bytes: Vec<u8>,
    prim_count: u32,
    upload_halfs: Vec<u16>,
    ops: Vec<QueuedOp>,
    cur_batch_written: TileMask,
    cur_batch_read: TileMask,
    hires_dirty: bool,

    #[cfg(unix)]
    shared: SharedRing,
}

impl VulkanGpu {
    /// Open a Vulkan 1.1 compute backend on `device_index` (`None` picks the highest-priority
    /// discrete/integrated GPU available).
    ///
    /// # Errors
    /// Returns an error if Vulkan cannot be loaded or no compatible compute device exists.
    pub fn new(device_index: Option<usize>) -> Result<Self, String> {
        let vk = VkContext::open(device_index)?;
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let storage_ro = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;

        let pipe_raster_1x = vk.create_compute_pipeline(shaders::RASTER_1X, 2, 16)?;
        let pipe_raster_hi = vk.create_compute_pipeline(shaders::RASTER_HI, 4, 28)?;
        let pipe_vram_ops = vk.create_compute_pipeline(shaders::VRAM_OPS, 4, 40)?;
        let pipe_downsample = vk.create_compute_pipeline(shaders::DOWNSAMPLE, 3, 4)?;
        let pipe_display = vk.create_compute_pipeline(shaders::DISPLAY, 3, 28)?;
        let pipe_fxaa = vk.create_compute_pipeline(shaders::FXAA, 2, 16)?;

        let vram_1x = vk.create_buffer(VRAM_1X_BYTES, storage_rw, false)?;
        // Dummy tiny `vram_hi` while scale == 1; resized lazily when scale switches to 2x or 4x.
        let vram_hi = vk.create_buffer(256, storage_rw, false)?;
        let hires_mask = vk.create_buffer(HIRES_MASK_BYTES, storage_rw, false)?;

        let vram_staging = vk.create_buffer(
            VRAM_1X_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let prim_buf =
            vk.create_buffer((INITIAL_PRIM_CAP * GPU_PRIM_BYTES) as u64, storage_ro, true)?;
        let upload_buf = vk.create_buffer((INITIAL_UPLOAD_HALFS * 2) as u64, storage_ro, true)?;

        // Initial display output capacity: 640 x 512 RGBA8 (1.25 MiB); grows automatically for 2x/4x.
        let init_disp_bytes = (640 * 512 * 4) as u64;
        let display_out = vk.create_buffer(init_disp_bytes, storage_rw, true)?;
        let fxaa_tmp = vk.create_buffer(init_disp_bytes, storage_rw, false)?;

        let ds_raster_1x =
            vk.alloc_and_update_descriptor_set(&pipe_raster_1x, &[&vram_1x, &prim_buf])?;
        let ds_raster_hi = vk.alloc_and_update_descriptor_set(
            &pipe_raster_hi,
            &[&vram_1x, &vram_hi, &prim_buf, &hires_mask],
        )?;
        let ds_vram_ops = vk.alloc_and_update_descriptor_set(
            &pipe_vram_ops,
            &[&vram_1x, &vram_hi, &upload_buf, &hires_mask],
        )?;
        let ds_downsample = vk.alloc_and_update_descriptor_set(
            &pipe_downsample,
            &[&vram_1x, &vram_hi, &hires_mask],
        )?;
        let ds_display =
            vk.alloc_and_update_descriptor_set(&pipe_display, &[&vram_1x, &vram_hi, &display_out])?;
        let ds_display_to_fxaa =
            vk.alloc_and_update_descriptor_set(&pipe_display, &[&vram_1x, &vram_hi, &fxaa_tmp])?;
        let ds_fxaa = vk.alloc_and_update_descriptor_set(&pipe_fxaa, &[&fxaa_tmp, &display_out])?;

        Ok(Self {
            vk,
            config: RenderConfig::default(),
            pipe_raster_1x,
            pipe_raster_hi,
            pipe_vram_ops,
            pipe_downsample,
            pipe_display,
            pipe_fxaa,
            vram_1x,
            vram_hi,
            vram_hi_scale: 1,
            hires_mask,
            vram_staging,
            prim_buf,
            prim_cap: INITIAL_PRIM_CAP,
            upload_buf,
            upload_cap_halfs: INITIAL_UPLOAD_HALFS,
            display_out,
            fxaa_tmp,
            display_cap_bytes: init_disp_bytes,
            ds_raster_1x,
            ds_raster_hi,
            ds_vram_ops,
            ds_downsample,
            ds_display,
            ds_display_to_fxaa,
            ds_fxaa,
            prim_bytes: Vec::with_capacity(4096 * GPU_PRIM_BYTES),
            prim_count: 0,
            upload_halfs: Vec::new(),
            ops: Vec::with_capacity(64),
            cur_batch_written: TileMask::default(),
            cur_batch_read: TileMask::default(),
            hires_dirty: false,
            #[cfg(unix)]
            shared: SharedRing::new(),
        })
    }

    /// Physical device information for the active Vulkan GPU.
    #[inline]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.vk.info
    }

    /// Returns `true` if this Vulkan device supports zero-copy Unix external-memory sharing.
    #[cfg(unix)]
    #[inline]
    pub fn supports_sharing(&self) -> bool {
        self.vk.supports_external_fd()
    }

    /// Release all shared external-memory buffers (call after the front end finishes using them).
    #[cfg(unix)]
    pub fn disable_sharing(&mut self) {
        self.shared.destroy_all(&self.vk);
    }

    fn ensure_vram_hi_scale(&mut self, scale: u32) {
        let scale = match scale {
            4 => 4,
            2 => 2,
            _ => 1,
        };
        if scale == self.vram_hi_scale {
            return;
        }
        // Flush any queued ops at the old scale first, and downsample hires -> 1x if needed.
        self.flush_queued_ops();
        if self.vram_hi_scale > 1 && self.hires_dirty {
            self.run_downsample();
        }

        self.vk.wait_idle();
        let new_bytes = if scale > 1 {
            (VRAM_WIDTH * scale as usize * VRAM_HEIGHT * scale as usize * 4) as u64
        } else {
            256
        };
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let Ok(new_buf) = self.vk.create_buffer(new_bytes, storage_rw, false) {
            let old = core::mem::replace(&mut self.vram_hi, new_buf);
            self.vk.destroy_buffer(old);
            self.vram_hi_scale = scale;
            self.rebind_vram_hi_sets();
            if scale > 1 {
                self.replicate_1x_to_hi();
            }
            self.hires_dirty = false;
        }
    }

    fn rebind_vram_hi_sets(&self) {
        self.vk.update_descriptor_set(
            self.ds_raster_hi,
            &[&self.vram_1x, &self.vram_hi, &self.prim_buf, &self.hires_mask],
        );
        self.vk.update_descriptor_set(
            self.ds_vram_ops,
            &[&self.vram_1x, &self.vram_hi, &self.upload_buf, &self.hires_mask],
        );
        self.vk.update_descriptor_set(
            self.ds_downsample,
            &[&self.vram_1x, &self.vram_hi, &self.hires_mask],
        );
        self.vk.update_descriptor_set(
            self.ds_display,
            &[&self.vram_1x, &self.vram_hi, &self.display_out],
        );
        self.vk.update_descriptor_set(
            self.ds_display_to_fxaa,
            &[&self.vram_1x, &self.vram_hi, &self.fxaa_tmp],
        );
        #[cfg(unix)]
        self.shared.rebind_sources(&self.vk, &self.vram_1x, &self.vram_hi, &self.fxaa_tmp);
    }

    fn ensure_display_capacity(&mut self, needed_bytes: u64) {
        if self.display_cap_bytes >= needed_bytes {
            return;
        }
        self.vk.wait_idle();
        let alloc = needed_bytes.next_multiple_of(4096);
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let (Ok(new_out), Ok(new_fxaa)) = (
            self.vk.create_buffer(alloc, storage_rw, true),
            self.vk.create_buffer(alloc, storage_rw, false),
        ) {
            let old_out = core::mem::replace(&mut self.display_out, new_out);
            let old_fxaa = core::mem::replace(&mut self.fxaa_tmp, new_fxaa);
            self.vk.destroy_buffer(old_out);
            self.vk.destroy_buffer(old_fxaa);
            self.display_cap_bytes = alloc;
            self.vk.update_descriptor_set(
                self.ds_display,
                &[&self.vram_1x, &self.vram_hi, &self.display_out],
            );
            self.vk.update_descriptor_set(
                self.ds_display_to_fxaa,
                &[&self.vram_1x, &self.vram_hi, &self.fxaa_tmp],
            );
            self.vk.update_descriptor_set(self.ds_fxaa, &[&self.fxaa_tmp, &self.display_out]);
            #[cfg(unix)]
            self.shared.rebind_sources(&self.vk, &self.vram_1x, &self.vram_hi, &self.fxaa_tmp);
        }
    }

    fn replicate_1x_to_hi(&self) {
        let scale = self.vram_hi_scale;
        let push = [3u32, 0, 0, 0, 0, 0, 0, 0, scale, 0];
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.dispatch(
                &self.pipe_vram_ops,
                self.ds_vram_ops,
                &push,
                (VRAM_WIDTH as u32).div_ceil(16),
                (VRAM_HEIGHT as u32).div_ceil(16),
                1,
            );
        });
    }

    fn run_downsample(&mut self) {
        if self.vram_hi_scale <= 1 || !self.hires_dirty {
            return;
        }
        let push = [self.vram_hi_scale];
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.dispatch(
                &self.pipe_downsample,
                self.ds_downsample,
                &push,
                (VRAM_WIDTH as u32).div_ceil(16),
                (VRAM_HEIGHT as u32).div_ceil(16),
                1,
            );
        });
        self.hires_dirty = false;
    }

    fn break_draw_batch(&mut self) {
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    /// Record all queued CPU operations into `rec` (caller has already staged `prim_bytes` and
    /// `upload_halfs` into `prim_buf` and `upload_buf`).
    fn record_queued_ops(&self, rec: &CmdRecorder<'_>) {
        let scale = self.vram_hi_scale;
        let filter_mode = match self.config.filter {
            TexFilter::Nearest => 0u32,
            TexFilter::Bilinear => 1u32,
        };
        let anisotropy = self.config.anisotropy.clamp(1, 16);

        for (i, op) in self.ops.iter().enumerate() {
            if i > 0 {
                rec.compute_barrier();
            }
            match *op {
                QueuedOp::DrawBatch { offset, count, min_x, min_y, max_x, max_y } => {
                    if scale == 1 {
                        let tx0 = min_x >> 4;
                        let ty0 = min_y >> 4;
                        let tx1 = max_x >> 4;
                        let ty1 = max_y >> 4;
                        let gx = (tx1 - tx0 + 1).max(1) as u32;
                        let gy = (ty1 - ty0 + 1).max(1) as u32;
                        let push = [offset, count, tx0 as u32, ty0 as u32];
                        rec.dispatch(&self.pipe_raster_1x, self.ds_raster_1x, &push, gx, gy, 1);
                    } else {
                        let s = scale as i32;
                        let tx0 = (min_x * s) >> 4;
                        let ty0 = (min_y * s) >> 4;
                        let tx1 = ((max_x + 1) * s - 1) >> 4;
                        let ty1 = ((max_y + 1) * s - 1) >> 4;
                        let gx = (tx1 - tx0 + 1).max(1) as u32;
                        let gy = (ty1 - ty0 + 1).max(1) as u32;
                        let push =
                            [offset, count, tx0 as u32, ty0 as u32, scale, filter_mode, anisotropy];
                        rec.dispatch(&self.pipe_raster_hi, self.ds_raster_hi, &push, gx, gy, 1);
                    }
                }
                QueuedOp::CpuUpload { dst_x, dst_y, w, h, flags, half_offset } => {
                    let push = [
                        0u32,
                        0,
                        0,
                        u32::from(dst_x),
                        u32::from(dst_y),
                        u32::from(w),
                        u32::from(h),
                        flags,
                        scale,
                        half_offset,
                    ];
                    rec.dispatch(
                        &self.pipe_vram_ops,
                        self.ds_vram_ops,
                        &push,
                        u32::from(w).div_ceil(16),
                        u32::from(h).div_ceil(16),
                        1,
                    );
                }
                QueuedOp::VramCopy { src_x, src_y, dst_x, dst_y, w, h, flags, serial } => {
                    let op_code = if serial { 2u32 } else { 1u32 };
                    let push = [
                        op_code,
                        u32::from(src_x),
                        u32::from(src_y),
                        u32::from(dst_x),
                        u32::from(dst_y),
                        u32::from(w),
                        u32::from(h),
                        flags,
                        scale,
                        0,
                    ];
                    let (gx, gy) = if serial {
                        (1, 1)
                    } else {
                        (u32::from(w).div_ceil(16), u32::from(h).div_ceil(16))
                    };
                    rec.dispatch(&self.pipe_vram_ops, self.ds_vram_ops, &push, gx, gy, 1);
                }
            }
        }
    }

    fn stage_queued_buffers(&mut self) {
        if !self.prim_bytes.is_empty() {
            let dst = self.prim_buf.mapped_mut();
            dst[..self.prim_bytes.len()].copy_from_slice(&self.prim_bytes);
        }
        if !self.upload_halfs.is_empty() {
            let dst = self.upload_buf.mapped_mut();
            for (i, &h) in self.upload_halfs.iter().enumerate() {
                let b = h.to_le_bytes();
                dst[i * 2] = b[0];
                dst[i * 2 + 1] = b[1];
            }
        }
    }

    fn clear_queued_ops(&mut self) {
        self.prim_bytes.clear();
        self.prim_count = 0;
        self.upload_halfs.clear();
        self.ops.clear();
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    fn flush_queued_ops(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.stage_queued_buffers();
        let _ = self.vk.submit_sync(None, None, |rec| {
            self.record_queued_ops(rec);
        });
        if self.vram_hi_scale > 1
            && self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }))
        {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
    }

    fn record_display_pass(
        &self,
        rec: &CmdRecorder<'_>,
        info: DisplayInfo,
        display_set: vk::DescriptorSet,
        fxaa_set: vk::DescriptorSet,
        use_fxaa: bool,
    ) {
        let scale = self.vram_hi_scale;
        let out_w = (info.width as u32) * scale;
        let out_h = (info.height as u32) * scale;
        let flags = u32::from(info.disabled) | (u32::from(info.rgb24) << 1);
        let disp_push = [
            u32::from(info.vram_x),
            u32::from(info.vram_y),
            info.width as u32,
            info.height as u32,
            scale,
            flags,
            out_w,
        ];
        let gx = out_w.div_ceil(16);
        let gy = out_h.div_ceil(16);

        if use_fxaa {
            rec.dispatch(&self.pipe_display, self.ds_display_to_fxaa, &disp_push, gx, gy, 1);
            rec.compute_barrier();
            let fxaa_push = [out_w, out_h, out_w, out_w];
            rec.dispatch(&self.pipe_fxaa, fxaa_set, &fxaa_push, gx, gy, 1);
        } else {
            rec.dispatch(&self.pipe_display, display_set, &disp_push, gx, gy, 1);
        }
    }

    /// Render the active display region directly into a zero-copy shared Unix GPU buffer
    /// (for `forge-app`'s `Screen::share` / `Screen::shared` path).
    ///
    /// # Errors
    /// Returns an error if external-memory sharing is unavailable or buffer export fails.
    #[cfg(unix)]
    pub fn present_shared(&mut self, info: DisplayInfo) -> Result<SharedPresent, String> {
        let scale = self.vram_hi_scale;
        let out_w = (info.width as u32) * scale;
        let out_h = (info.height as u32) * scale;
        let needed_bytes = u64::from(out_w) * u64::from(out_h) * 4;
        self.ensure_display_capacity(needed_bytes);
        let new_buffers = self.shared.ensure_capacity(
            &self.vk,
            needed_bytes,
            &self.pipe_display,
            &self.pipe_fxaa,
            &self.vram_1x,
            &self.vram_hi,
            &self.fxaa_tmp,
        )?;

        self.stage_queued_buffers();
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }));
        let use_fxaa = self.config.fxaa && !info.disabled;
        let (
            slot_id,
            slot_handle,
            slot_size,
            display_set,
            fxaa_set,
            wait_sem,
            signal_sem,
            needs_acquire,
        ) = self.shared.next_slot();

        self.vk.submit_sync(wait_sem, Some(signal_sem), |rec| {
            if has_ops {
                self.record_queued_ops(rec);
                rec.compute_barrier();
            }
            if needs_acquire {
                rec.acquire_from_external(slot_handle, slot_size);
            }
            self.record_display_pass(rec, info, display_set, fxaa_set, use_fxaa);
            rec.release_to_external(slot_handle, slot_size);
        })?;

        if scale > 1 && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();

        Ok(SharedPresent {
            new_buffers,
            frame: SharedFrame { id: slot_id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
        })
    }
}

impl GpuBackend for VulkanGpu {
    fn push_cmd(&mut self, cmd: GpuDrawCmd) {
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
            self.break_draw_batch();
            let serial = vram_rects_overlap(
                usize::from(src_x),
                usize::from(src_y),
                usize::from(dst_x),
                usize::from(dst_y),
                usize::from(w),
                usize::from(h),
            );
            let flags = u32::from(set_mask_bit) | (u32::from(check_mask_bit) << 1);
            self.ops.push(QueuedOp::VramCopy { src_x, src_y, dst_x, dst_y, w, h, flags, serial });
            return;
        }

        let Some(packed) = pack_draw_cmd(&cmd) else {
            return;
        };

        if (self.prim_count as usize) + packed.count > self.prim_cap {
            self.flush_queued_ops();
        }

        // Flush batch on read-after-write or write-after-read hazard within VRAM.
        let raw_hazard = self.cur_batch_written.intersects(&packed.src_tiles);
        let war_hazard = self.cur_batch_read.intersects(&packed.dst_tiles);
        let self_hazard = packed.dst_tiles.intersects(&packed.src_tiles);
        if raw_hazard || war_hazard || self_hazard {
            self.break_draw_batch();
        }

        let start_offset = self.prim_count;
        let mut p_min_x = i32::MAX;
        let mut p_min_y = i32::MAX;
        let mut p_max_x = i32::MIN;
        let mut p_max_y = i32::MIN;
        for prim in &packed.prims[..packed.count] {
            prim.write_bytes(&mut self.prim_bytes);
            p_min_x = p_min_x.min(prim.min_x());
            p_min_y = p_min_y.min(prim.min_y());
            p_max_x = p_max_x.max(prim.max_x());
            p_max_y = p_max_y.max(prim.max_y());
            self.prim_count += 1;
        }

        let merged = if !raw_hazard && !war_hazard && !self_hazard {
            if let Some(QueuedOp::DrawBatch { count, min_x, min_y, max_x, max_y, .. }) =
                self.ops.last_mut()
            {
                *count += packed.count as u32;
                *min_x = (*min_x).min(p_min_x);
                *min_y = (*min_y).min(p_min_y);
                *max_x = (*max_x).max(p_max_x);
                *max_y = (*max_y).max(p_max_y);
                true
            } else {
                false
            }
        } else {
            false
        };

        if !merged {
            self.ops.push(QueuedOp::DrawBatch {
                offset: start_offset,
                count: packed.count as u32,
                min_x: p_min_x,
                min_y: p_min_y,
                max_x: p_max_x,
                max_y: p_max_y,
            });
        }

        if self_hazard {
            // Isolate self-overlapping draw so subsequent draws see its writes cleanly.
            self.break_draw_batch();
        } else {
            self.cur_batch_written.union_with(&packed.dst_tiles);
            self.cur_batch_read.union_with(&packed.src_tiles);
        }
    }

    fn upload_rect(
        &mut self,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        set_mask_bit: bool,
        check_mask_bit: bool,
        pixels: &[u16],
    ) {
        if w == 0 || h == 0 || pixels.is_empty() {
            return;
        }
        if self.upload_halfs.len() + pixels.len() > self.upload_cap_halfs {
            self.flush_queued_ops();
        }
        // If a single upload exceeds capacity (cannot exceed 524,288 halfwords = full VRAM),
        // we already fit in INITIAL_UPLOAD_HALFS.
        self.break_draw_batch();
        let half_offset = self.upload_halfs.len() as u32;
        self.upload_halfs.extend_from_slice(pixels);
        let flags = u32::from(set_mask_bit) | (u32::from(check_mask_bit) << 1);
        self.ops.push(QueuedOp::CpuUpload { dst_x, dst_y, w, h, flags, half_offset });
    }

    fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
        self.clear_queued_ops();
        let staging = self.vram_staging.mapped_mut();
        for (i, &px) in vram.iter().enumerate() {
            let w = u32::from(px).to_ne_bytes();
            staging[i * 4..i * 4 + 4].copy_from_slice(&w);
        }
        let scale = self.vram_hi_scale;
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.copy_buffer(&self.vram_staging, 0, &self.vram_1x, 0, VRAM_1X_BYTES);
            if scale > 1 {
                rec.compute_barrier();
                let push = [3u32, 0, 0, 0, 0, 0, 0, 0, scale, 0];
                rec.dispatch(
                    &self.pipe_vram_ops,
                    self.ds_vram_ops,
                    &push,
                    (VRAM_WIDTH as u32).div_ceil(16),
                    (VRAM_HEIGHT as u32).div_ceil(16),
                    1,
                );
            }
        });
        self.hires_dirty = false;
    }

    fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]) {
        self.flush_queued_ops();
        if self.vram_hi_scale > 1 && self.hires_dirty {
            self.run_downsample();
        }
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.copy_buffer(&self.vram_1x, 0, &self.vram_staging, 0, VRAM_1X_BYTES);
        });
        let staging = self.vram_staging.mapped();
        for (i, slot) in vram.iter_mut().enumerate() {
            let b = &staging[i * 4..i * 4 + 4];
            *slot = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]) as u16;
        }
    }

    fn set_config(&mut self, config: RenderConfig) {
        let clamped_scale = match config.scale {
            4 => 4,
            2 => 2,
            _ => 1,
        };
        let clamped_aniso = match config.anisotropy {
            16 => 16,
            8 => 8,
            4 => 4,
            2 => 2,
            _ => 1,
        };
        self.config = RenderConfig {
            scale: clamped_scale,
            filter: config.filter,
            anisotropy: clamped_aniso,
            fxaa: config.fxaa,
        };
        self.ensure_vram_hi_scale(clamped_scale);
    }

    fn config(&self) -> RenderConfig {
        self.config
    }

    fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize) {
        let scale = self.vram_hi_scale;
        let out_w = info.width * (scale as usize);
        let out_h = info.height * (scale as usize);
        let needed = out_w * out_h * 4;
        self.ensure_display_capacity(needed as u64);

        self.stage_queued_buffers();
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }));
        let use_fxaa = self.config.fxaa && !info.disabled;

        let _ = self.vk.submit_sync(None, None, |rec| {
            if has_ops {
                self.record_queued_ops(rec);
                rec.compute_barrier();
            }
            self.record_display_pass(rec, info, self.ds_display, self.ds_fxaa, use_fxaa);
        });

        if scale > 1 && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();

        let src = self.display_out.mapped();
        out[..needed].copy_from_slice(&src[..needed]);
        (out_w, out_h)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        self.vk.wait_idle();
        #[cfg(unix)]
        self.shared.destroy_all(&self.vk);

        for buf in [
            core::mem::replace(&mut self.vram_1x, Buffer::null()),
            core::mem::replace(&mut self.vram_hi, Buffer::null()),
            core::mem::replace(&mut self.hires_mask, Buffer::null()),
            core::mem::replace(&mut self.vram_staging, Buffer::null()),
            core::mem::replace(&mut self.prim_buf, Buffer::null()),
            core::mem::replace(&mut self.upload_buf, Buffer::null()),
            core::mem::replace(&mut self.display_out, Buffer::null()),
            core::mem::replace(&mut self.fxaa_tmp, Buffer::null()),
        ] {
            if buf.handle != vk::Buffer::null() {
                self.vk.destroy_buffer(buf);
            }
        }
        for pipe in [
            core::mem::replace(&mut self.pipe_raster_1x, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_raster_hi, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_vram_ops, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_downsample, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_display, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_fxaa, ComputePipeline::null()),
        ] {
            if pipe.pipeline != vk::Pipeline::null() {
                self.vk.destroy_pipeline(pipe);
            }
        }
    }
}
