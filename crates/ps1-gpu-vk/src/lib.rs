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
//! - **Zero-copy async presentation:** 2-frames-in-flight command/staging ring writing
//!   primitives and `GP0(A0h)` uploads directly into persistently mapped GPU buffers, with
//!   non-blocking Unix external-memory sharing matching `forge-app`'s `Screen::share` protocol.
#![deny(unsafe_code)]

mod cmd;
mod shaders;
#[cfg(unix)]
pub mod share;
mod vulkan;

use core::any::Any;

use ash::vk;
use ps1_gpu::{
    ColorPrecision, DisplayInfo, GpuBackend, GpuDrawCmd, RenderConfig, VRAM_HALFWORD_COUNT,
    VRAM_HEIGHT, VRAM_WIDTH,
};

use crate::cmd::{
    GPU_BBOX_BYTES, GPU_PGXP_BYTES, GPU_PRIM_BYTES, TileMask, pack_draw_cmd_into,
    vram_rects_overlap,
};
#[cfg(unix)]
use crate::share::SharedRing;
#[cfg(unix)]
pub use crate::share::{SharedBufferExport, SharedFrame, SharedPresent};
use crate::vulkan::{Buffer, BufferMem, CmdRecorder, ComputePipeline, VkContext};
pub use crate::vulkan::{DeviceInfo, DeviceKind, enumerate_devices};

/// Number of overlapping frames in flight for non-blocking GPU submission.
const FRAMES_IN_FLIGHT: usize = 2;
/// Capacity of each per-frame primitive staging buffer (16,384 primitives = 2.5 MiB).
const INITIAL_PRIM_CAP: usize = 16_384;
/// Capacity of each per-frame `GP0(A0h)` upload buffer (524,288 halfwords = 1 MiB).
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

/// IEEE-754 bit pattern of `f32::MAX` used to clear `depth_hi` via `vkCmdFillBuffer`.
const DEPTH_CLEAR_BITS: u32 = 0x7F7F_FFFF;

/// Per-frame GPU command/staging slot allowing frame `N+1` CPU recording while frame `N` executes.
struct FrameSlot {
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    prim_buf: Buffer,
    bbox_buf: Buffer,
    pgxp_buf: Buffer,
    pgxp_allocated: bool,
    upload_buf: Buffer,
    ds_raster_1x: vk::DescriptorSet,
    ds_raster_hi: vk::DescriptorSet,
    ds_vram_ops: vk::DescriptorSet,
    in_flight: bool,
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
    vram_hi_active: bool,
    depth_hi: Buffer,
    depth_hi_scale: u32,
    hires_mask: Buffer,

    // Host-visible staging/readback buffers.
    vram_staging: Buffer,
    display_out: Buffer,
    fxaa_tmp: Buffer,
    display_cap_bytes: u64,

    // Double-buffered frame slots (direct mapped zero-copy staging + async submission).
    frames: [FrameSlot; FRAMES_IN_FLIGHT],
    cur_frame: usize,
    prim_cap: usize,
    upload_cap_halfs: usize,

    // Persistent display/downsample descriptor sets.
    ds_downsample: vk::DescriptorSet,
    ds_display: vk::DescriptorSet,
    ds_display_to_fxaa: vk::DescriptorSet,
    ds_fxaa: vk::DescriptorSet,

    // Active frame's queued GPU operations (payload bytes live directly in `frames[cur_frame]`).
    prim_count: u32,
    upload_halfs_used: usize,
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

        let pipe_raster_1x = vk.create_compute_pipeline(shaders::RASTER_1X, 3, 20)?;
        let pipe_raster_hi = vk.create_compute_pipeline(shaders::RASTER_HI, 7, 36)?;
        let pipe_vram_ops = vk.create_compute_pipeline(shaders::VRAM_OPS, 4, 40)?;
        let pipe_downsample = vk.create_compute_pipeline(shaders::DOWNSAMPLE, 3, 4)?;
        let pipe_display = vk.create_compute_pipeline(shaders::DISPLAY, 3, 28)?;
        let pipe_fxaa = vk.create_compute_pipeline(shaders::FXAA, 2, 16)?;

        let vram_1x = vk.create_buffer(VRAM_1X_BYTES, storage_rw, BufferMem::DeviceLocal)?;
        let vram_hi = vk.create_buffer(256, storage_rw, BufferMem::DeviceLocal)?;
        let depth_hi = vk.create_buffer(64, storage_rw, BufferMem::DeviceLocal)?;
        let hires_mask = vk.create_buffer(HIRES_MASK_BYTES, storage_rw, BufferMem::DeviceLocal)?;

        let vram_staging = vk.create_buffer(
            VRAM_1X_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::HostReadback,
        )?;

        let init_disp_bytes = (640 * 512 * 4) as u64;
        let display_out = vk.create_buffer(init_disp_bytes, storage_rw, BufferMem::HostReadback)?;
        let fxaa_tmp = vk.create_buffer(init_disp_bytes, storage_rw, BufferMem::DeviceLocal)?;

        let make_slot = || -> Result<FrameSlot, String> {
            let cmd_buf = vk.alloc_command_buffer()?;
            let fence = vk.create_fence(true)?;
            let prim_buf = vk.create_buffer(
                (INITIAL_PRIM_CAP * GPU_PRIM_BYTES) as u64,
                storage_ro,
                BufferMem::HostUpload,
            )?;
            let bbox_buf = vk.create_buffer(
                (INITIAL_PRIM_CAP * GPU_BBOX_BYTES) as u64,
                storage_ro,
                BufferMem::HostUpload,
            )?;
            let pgxp_buf =
                vk.create_buffer(GPU_PGXP_BYTES as u64, storage_ro, BufferMem::HostUpload)?;
            let upload_buf = vk.create_buffer(
                (INITIAL_UPLOAD_HALFS * 2) as u64,
                storage_ro,
                BufferMem::HostUpload,
            )?;
            let ds_raster_1x = vk.alloc_and_update_descriptor_set(
                &pipe_raster_1x,
                &[&vram_1x, &prim_buf, &bbox_buf],
            )?;
            let ds_raster_hi = vk.alloc_and_update_descriptor_set(
                &pipe_raster_hi,
                &[&vram_1x, &vram_hi, &prim_buf, &hires_mask, &bbox_buf, &pgxp_buf, &depth_hi],
            )?;
            let ds_vram_ops = vk.alloc_and_update_descriptor_set(
                &pipe_vram_ops,
                &[&vram_1x, &vram_hi, &upload_buf, &hires_mask],
            )?;
            Ok(FrameSlot {
                cmd_buf,
                fence,
                prim_buf,
                bbox_buf,
                pgxp_buf,
                pgxp_allocated: false,
                upload_buf,
                ds_raster_1x,
                ds_raster_hi,
                ds_vram_ops,
                in_flight: false,
            })
        };
        let frames = [make_slot()?, make_slot()?];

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
            vram_hi_active: false,
            depth_hi,
            depth_hi_scale: 0,
            hires_mask,
            vram_staging,
            display_out,
            fxaa_tmp,
            display_cap_bytes: init_disp_bytes,
            frames,
            cur_frame: 0,
            prim_cap: INITIAL_PRIM_CAP,
            upload_cap_halfs: INITIAL_UPLOAD_HALFS,
            ds_downsample,
            ds_display,
            ds_display_to_fxaa,
            ds_fxaa,
            prim_count: 0,
            upload_halfs_used: 0,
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
        self.wait_all_in_flight();
        self.shared.destroy_all(&self.vk);
    }

    /// Ensure the active frame slot's staging buffers and command buffer are idle before writing.
    #[inline]
    fn ensure_cur_slot_ready(&mut self) {
        let slot = &mut self.frames[self.cur_frame];
        if slot.in_flight {
            let _ = self.vk.wait_fence(slot.fence);
            slot.in_flight = false;
        }
    }

    /// Wait for every in-flight frame slot to finish (before resizing buffers or reading VRAM).
    fn wait_all_in_flight(&mut self) {
        for slot in &mut self.frames {
            if slot.in_flight {
                let _ = self.vk.wait_fence(slot.fence);
                slot.in_flight = false;
            }
        }
    }

    fn ensure_vram_hi(&mut self, scale: u32, need_hi: bool) {
        let scale = match scale {
            4 => 4,
            2 => 2,
            _ => 1,
        };
        if scale == self.vram_hi_scale && need_hi == self.vram_hi_active {
            return;
        }
        self.flush_queued_ops_sync();
        self.wait_all_in_flight();
        if self.vram_hi_active && self.hires_dirty {
            self.run_downsample();
        }

        self.vk.wait_idle();
        let new_bytes = if need_hi {
            (VRAM_WIDTH * scale as usize * VRAM_HEIGHT * scale as usize * 4) as u64
        } else {
            256
        };
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let Ok(new_buf) = self.vk.create_buffer(new_bytes, storage_rw, BufferMem::DeviceLocal) {
            let old = core::mem::replace(&mut self.vram_hi, new_buf);
            self.vk.destroy_buffer(old);
            self.vram_hi_scale = scale;
            self.vram_hi_active = need_hi;
            self.rebind_vram_hi_sets();
            if need_hi {
                self.replicate_1x_to_hi();
            }
            self.hires_dirty = false;
        }
    }

    fn ensure_depth_hi_buffer(&mut self) {
        let target_scale = if self.config.pgxp_depth_buffer && self.vram_hi_scale > 1 {
            self.vram_hi_scale
        } else {
            0
        };
        if target_scale == self.depth_hi_scale {
            return;
        }
        self.flush_queued_ops_sync();
        self.wait_all_in_flight();
        self.vk.wait_idle();
        let new_bytes = if target_scale > 1 {
            (VRAM_WIDTH * target_scale as usize * VRAM_HEIGHT * target_scale as usize * 4) as u64
        } else {
            64
        };
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let Ok(new_buf) = self.vk.create_buffer(new_bytes, storage_rw, BufferMem::DeviceLocal) {
            let old = core::mem::replace(&mut self.depth_hi, new_buf);
            self.vk.destroy_buffer(old);
            self.depth_hi_scale = target_scale;
            self.rebind_vram_hi_sets();
            if target_scale > 1 {
                let sz = self.depth_hi.size;
                let _ = self.vk.submit_sync(None, None, |rec| {
                    rec.fill_buffer(&self.depth_hi, 0, sz, DEPTH_CLEAR_BITS);
                });
            }
        }
    }

    fn ensure_cur_pgxp_buf(&mut self) {
        if self.frames[self.cur_frame].pgxp_allocated {
            return;
        }
        self.ensure_cur_slot_ready();
        let storage_ro = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let bytes = (self.prim_cap * GPU_PGXP_BYTES) as u64;
        if let Ok(new_buf) = self.vk.create_buffer(bytes, storage_ro, BufferMem::HostUpload) {
            let slot = &mut self.frames[self.cur_frame];
            let old = core::mem::replace(&mut slot.pgxp_buf, new_buf);
            self.vk.destroy_buffer(old);
            slot.pgxp_allocated = true;
            self.vk.update_descriptor_set(
                slot.ds_raster_hi,
                &[
                    &self.vram_1x,
                    &self.vram_hi,
                    &slot.prim_buf,
                    &self.hires_mask,
                    &slot.bbox_buf,
                    &slot.pgxp_buf,
                    &self.depth_hi,
                ],
            );
        }
    }

    fn rebind_vram_hi_sets(&self) {
        for slot in &self.frames {
            self.vk.update_descriptor_set(
                slot.ds_raster_hi,
                &[
                    &self.vram_1x,
                    &self.vram_hi,
                    &slot.prim_buf,
                    &self.hires_mask,
                    &slot.bbox_buf,
                    &slot.pgxp_buf,
                    &self.depth_hi,
                ],
            );
            self.vk.update_descriptor_set(
                slot.ds_vram_ops,
                &[&self.vram_1x, &self.vram_hi, &slot.upload_buf, &self.hires_mask],
            );
        }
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
        self.wait_all_in_flight();
        self.vk.wait_idle();
        let alloc = needed_bytes.next_multiple_of(4096);
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let (Ok(new_out), Ok(new_fxaa)) = (
            self.vk.create_buffer(alloc, storage_rw, BufferMem::HostReadback),
            self.vk.create_buffer(alloc, storage_rw, BufferMem::DeviceLocal),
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
        let ds_ops = self.frames[self.cur_frame].ds_vram_ops;
        let push = [3u32, 0, 0, 0, 0, 0, 0, 4u32, scale, 0];
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.dispatch(
                &self.pipe_vram_ops,
                ds_ops,
                &push,
                (VRAM_WIDTH as u32).div_ceil(16),
                (VRAM_HEIGHT as u32).div_ceil(16),
                1,
            );
        });
    }

    fn run_downsample(&mut self) {
        if !self.vram_hi_active || !self.hires_dirty {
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

    #[inline]
    fn break_draw_batch(&mut self) {
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    fn record_queued_ops(&self, rec: &CmdRecorder<'_>, slot: &FrameSlot) {
        let scale = self.vram_hi_scale;
        let use_hi = self.vram_hi_active;
        let hi_flag = u32::from(use_hi) << 2;
        let filter_mode = self.config.filter.code();
        let anisotropy = self.config.anisotropy.clamp(1, 16);
        let color_mode = self.config.color_precision as u32;
        let no_dither = u32::from(self.config.color_precision == ColorPrecision::NoDither15Bit);

        for (i, op) in self.ops.iter().enumerate() {
            if i > 0 {
                rec.compute_barrier();
            }
            match *op {
                QueuedOp::DrawBatch { offset, count, min_x, min_y, max_x, max_y } => {
                    if !use_hi {
                        let tx0 = min_x >> 4;
                        let ty0 = min_y >> 4;
                        let tx1 = max_x >> 4;
                        let ty1 = max_y >> 4;
                        let gx = (tx1 - tx0 + 1).max(1) as u32;
                        let gy = (ty1 - ty0 + 1).max(1) as u32;
                        let push = [offset, count, tx0 as u32, ty0 as u32, no_dither];
                        rec.dispatch(&self.pipe_raster_1x, slot.ds_raster_1x, &push, gx, gy, 1);
                    } else {
                        let s = scale as i32;
                        let tx0 = (min_x * s) >> 4;
                        let ty0 = (min_y * s) >> 4;
                        let tx1 = ((max_x + 1) * s - 1) >> 4;
                        let ty1 = ((max_y + 1) * s - 1) >> 4;
                        let gx = (tx1 - tx0 + 1).max(1) as u32;
                        let gy = (ty1 - ty0 + 1).max(1) as u32;
                        let pgxp_flags = u32::from(
                            self.config.pgxp_depth_buffer && self.depth_hi_scale == scale,
                        );
                        let push = [
                            offset,
                            count,
                            tx0 as u32,
                            ty0 as u32,
                            scale,
                            filter_mode,
                            anisotropy,
                            color_mode,
                            pgxp_flags,
                        ];
                        rec.dispatch(&self.pipe_raster_hi, slot.ds_raster_hi, &push, gx, gy, 1);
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
                        flags | hi_flag,
                        scale,
                        half_offset,
                    ];
                    rec.dispatch(
                        &self.pipe_vram_ops,
                        slot.ds_vram_ops,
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
                        flags | hi_flag,
                        scale,
                        0,
                    ];
                    let (gx, gy) = if serial {
                        (1, 1)
                    } else {
                        (u32::from(w).div_ceil(16), u32::from(h).div_ceil(16))
                    };
                    rec.dispatch(&self.pipe_vram_ops, slot.ds_vram_ops, &push, gx, gy, 1);
                }
            }
        }
    }

    #[inline]
    fn clear_queued_ops(&mut self) {
        self.prim_count = 0;
        self.upload_halfs_used = 0;
        self.ops.clear();
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    /// Submit queued ops on the active frame slot asynchronously (when mid-frame staging fills up),
    /// then advance to the next frame slot.
    fn flush_queued_ops_async(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.ensure_cur_slot_ready();
        let slot_idx = self.cur_frame;
        let slot = &self.frames[slot_idx];
        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, false, |rec| {
            self.record_queued_ops(rec, slot);
        });
        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }))
        {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
        self.cur_frame = (self.cur_frame + 1) % FRAMES_IN_FLIGHT;
    }

    fn flush_queued_ops_sync(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.ensure_cur_slot_ready();
        let slot_idx = self.cur_frame;
        let slot = &self.frames[slot_idx];
        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, true, |rec| {
            self.record_queued_ops(rec, slot);
        });
        self.frames[slot_idx].in_flight = false;
        if self.vram_hi_active && self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }))
        {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
    }

    #[inline]
    fn display_dimensions(&self, info: DisplayInfo) -> (u32, u32, bool) {
        let scale = self.vram_hi_scale;
        let downsample = self.config.downsample.active_for(info, scale);
        if downsample {
            (info.width as u32, info.height as u32, true)
        } else {
            ((info.width as u32) * scale, (info.height as u32) * scale, false)
        }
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
        let (out_w, out_h, downsample) = self.display_dimensions(info);
        let flags = u32::from(info.disabled)
            | (u32::from(info.rgb24) << 1)
            | (u32::from(downsample) << 2)
            | (u32::from(self.vram_hi_active) << 3);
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
    /// asynchronously (no CPU fence wait; OpenGL synchronizes via `ready_sem` on the GPU).
    ///
    /// # Errors
    /// Returns an error if external-memory sharing is unavailable or buffer export fails.
    #[cfg(unix)]
    pub fn present_shared(&mut self, info: DisplayInfo) -> Result<SharedPresent, String> {
        let (out_w, out_h, _downsample) = self.display_dimensions(info);
        let needed_bytes = u64::from(out_w) * u64::from(out_h) * 4;
        self.ensure_display_capacity(needed_bytes);
        if self.shared.needs_realloc(needed_bytes) {
            self.wait_all_in_flight();
        }
        let new_buffers = self.shared.ensure_capacity(
            &self.vk,
            needed_bytes,
            &self.pipe_display,
            &self.pipe_fxaa,
            &self.vram_1x,
            &self.vram_hi,
            &self.fxaa_tmp,
        )?;

        self.ensure_cur_slot_ready();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }));
        let use_fxaa = self.config.fxaa && !info.disabled;
        let (
            ring_id,
            ring_handle,
            ring_size,
            display_set,
            fxaa_set,
            wait_sem,
            signal_sem,
            needs_acquire,
        ) = self.shared.next_slot();

        let slot = &self.frames[slot_idx];
        // Non-blocking submit (`wait_sync = false`): GPU executes while CPU starts the next frame.
        self.vk.submit_on(slot.cmd_buf, slot.fence, wait_sem, Some(signal_sem), false, |rec| {
            if prev_in_flight {
                rec.compute_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot);
                rec.compute_barrier();
            }
            if needs_acquire {
                rec.acquire_from_external(ring_handle, ring_size);
            }
            self.record_display_pass(rec, info, display_set, fxaa_set, use_fxaa);
            if self.depth_hi_scale > 1 && had_draws {
                rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
            }
            rec.release_to_external(ring_handle, ring_size);
        })?;

        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
        self.cur_frame = (self.cur_frame + 1) % FRAMES_IN_FLIGHT;

        Ok(SharedPresent {
            new_buffers,
            frame: SharedFrame { id: ring_id, size: (out_w, out_h), offset: 0, stride: out_w * 4 },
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

        // Reserve room for up to 4 sub-primitives (wrapping QuickFill) directly in mapped memory.
        if (self.prim_count as usize) + 4 > self.prim_cap {
            self.flush_queued_ops_async();
        }
        self.ensure_cur_slot_ready();
        let has_pgxp_cmd = matches!(cmd, GpuDrawCmd::Triangle { pgxp: Some(_), .. });
        if has_pgxp_cmd {
            self.ensure_cur_pgxp_buf();
        }
        let start_offset = self.prim_count;
        let prim_off = (start_offset as usize) * GPU_PRIM_BYTES;
        let bbox_off = (start_offset as usize) * GPU_BBOX_BYTES;
        let pgxp_off = (start_offset as usize) * GPU_PGXP_BYTES;
        let pgxp_perspective = self.config.pgxp_perspective;
        let pgxp_depth_buffer = self.config.pgxp_depth_buffer && self.depth_hi_scale > 1;
        let slot = &mut self.frames[self.cur_frame];
        let prim_mapped = slot.prim_buf.mapped_mut();
        let bbox_mapped = slot.bbox_buf.mapped_mut();
        let pgxp_slice = if has_pgxp_cmd && slot.pgxp_allocated {
            Some(&mut slot.pgxp_buf.mapped_mut()[pgxp_off..])
        } else {
            None
        };
        let Some(meta) = pack_draw_cmd_into(
            &cmd,
            &mut prim_mapped[prim_off..],
            &mut bbox_mapped[bbox_off..],
            pgxp_slice,
            pgxp_perspective,
            pgxp_depth_buffer,
        ) else {
            return;
        };

        let raw_hazard = self.cur_batch_written.intersects(meta.src_tiles);
        let war_hazard = self.cur_batch_read.intersects(meta.dst_tiles);
        let self_hazard = meta.dst_tiles.intersects(meta.src_tiles);
        if raw_hazard || war_hazard || self_hazard {
            self.break_draw_batch();
        }

        self.prim_count += meta.count as u32;

        let merged = if !raw_hazard && !war_hazard && !self_hazard {
            if let Some(QueuedOp::DrawBatch { count, min_x, min_y, max_x, max_y, .. }) =
                self.ops.last_mut()
            {
                *count += meta.count as u32;
                *min_x = (*min_x).min(meta.min_x);
                *min_y = (*min_y).min(meta.min_y);
                *max_x = (*max_x).max(meta.max_x);
                *max_y = (*max_y).max(meta.max_y);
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
                count: meta.count as u32,
                min_x: meta.min_x,
                min_y: meta.min_y,
                max_x: meta.max_x,
                max_y: meta.max_y,
            });
        }

        if self_hazard {
            self.break_draw_batch();
        } else {
            self.cur_batch_written.union_with(meta.dst_tiles);
            self.cur_batch_read.union_with(meta.src_tiles);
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
        let halfs = bytes.len() / 2;
        if w == 0 || h == 0 || halfs == 0 {
            return;
        }
        if self.upload_halfs_used + halfs > self.upload_cap_halfs {
            self.flush_queued_ops_async();
        }
        self.ensure_cur_slot_ready();
        self.break_draw_batch();

        let half_offset = self.upload_halfs_used as u32;
        let byte_off = self.upload_halfs_used * 2;
        let copy_len = halfs * 2;
        let dst = self.frames[self.cur_frame].upload_buf.mapped_mut();
        dst[byte_off..byte_off + copy_len].copy_from_slice(&bytes[..copy_len]);
        self.upload_halfs_used += halfs;

        let flags = u32::from(set_mask_bit) | (u32::from(check_mask_bit) << 1);
        self.ops.push(QueuedOp::CpuUpload { dst_x, dst_y, w, h, flags, half_offset });
    }

    fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]) {
        self.clear_queued_ops();
        self.wait_all_in_flight();
        let staging = self.vram_staging.mapped_mut();
        for (chunk, &px) in staging.as_chunks_mut::<4>().0.iter_mut().zip(vram.iter()) {
            *chunk = u32::from(px).to_ne_bytes();
        }
        let scale = self.vram_hi_scale;
        let use_hi = self.vram_hi_active;
        let ds_ops = self.frames[self.cur_frame].ds_vram_ops;
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.copy_buffer(&self.vram_staging, 0, &self.vram_1x, 0, VRAM_1X_BYTES);
            if use_hi {
                rec.compute_barrier();
                let push = [3u32, 0, 0, 0, 0, 0, 0, 4u32, scale, 0];
                rec.dispatch(
                    &self.pipe_vram_ops,
                    ds_ops,
                    &push,
                    (VRAM_WIDTH as u32).div_ceil(16),
                    (VRAM_HEIGHT as u32).div_ceil(16),
                    1,
                );
            }
            if self.depth_hi_scale > 1 {
                rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
            }
        });
        self.hires_dirty = false;
    }

    fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]) {
        self.flush_queued_ops_sync();
        self.wait_all_in_flight();
        if self.vram_hi_active && self.hires_dirty {
            self.run_downsample();
        }
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.copy_buffer(&self.vram_1x, 0, &self.vram_staging, 0, VRAM_1X_BYTES);
        });
        let staging = self.vram_staging.mapped();
        for (slot, chunk) in vram.iter_mut().zip(staging.as_chunks::<4>().0.iter()) {
            *slot = u32::from_ne_bytes(*chunk) as u16;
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
        if config.color_precision != self.config.color_precision {
            self.flush_queued_ops_sync();
        }
        self.config = RenderConfig {
            scale: clamped_scale,
            filter: config.filter,
            anisotropy: clamped_aniso,
            fxaa: config.fxaa,
            downsample: config.downsample,
            color_precision: config.color_precision,
            pgxp_perspective: config.pgxp_perspective,
            pgxp_depth_buffer: config.pgxp_depth_buffer,
        };
        let need_hi = clamped_scale > 1 || config.color_precision == ColorPrecision::TrueColor24Bit;
        self.ensure_vram_hi(clamped_scale, need_hi);
        self.ensure_depth_hi_buffer();
    }

    fn config(&self) -> RenderConfig {
        self.config
    }

    fn output_resolution(&self, info: DisplayInfo) -> (usize, usize) {
        let (w, h, _) = self.display_dimensions(info);
        (w as usize, h as usize)
    }

    fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize) {
        let (out_w, out_h, _downsample) = self.display_dimensions(info);
        let out_w = out_w as usize;
        let out_h = out_h as usize;
        let needed = out_w * out_h * 4;
        self.ensure_display_capacity(needed as u64);

        self.ensure_cur_slot_ready();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops.iter().any(|op| matches!(op, QueuedOp::DrawBatch { .. }));
        let use_fxaa = self.config.fxaa && !info.disabled;
        let slot = &self.frames[slot_idx];

        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, true, |rec| {
            if prev_in_flight {
                rec.compute_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot);
                rec.compute_barrier();
            }
            self.record_display_pass(rec, info, self.ds_display, self.ds_fxaa, use_fxaa);
            if self.depth_hi_scale > 1 && had_draws {
                rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
            }
        });

        self.frames[slot_idx].in_flight = false;
        if self.vram_hi_active && had_draws {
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

        for slot in &mut self.frames {
            self.vk.destroy_fence(slot.fence);
            let pb = core::mem::replace(&mut slot.prim_buf, Buffer::null());
            let bb = core::mem::replace(&mut slot.bbox_buf, Buffer::null());
            let gb = core::mem::replace(&mut slot.pgxp_buf, Buffer::null());
            let ub = core::mem::replace(&mut slot.upload_buf, Buffer::null());
            if pb.handle != vk::Buffer::null() {
                self.vk.destroy_buffer(pb);
            }
            if bb.handle != vk::Buffer::null() {
                self.vk.destroy_buffer(bb);
            }
            if gb.handle != vk::Buffer::null() {
                self.vk.destroy_buffer(gb);
            }
            if ub.handle != vk::Buffer::null() {
                self.vk.destroy_buffer(ub);
            }
        }
        for buf in [
            core::mem::replace(&mut self.vram_1x, Buffer::null()),
            core::mem::replace(&mut self.vram_hi, Buffer::null()),
            core::mem::replace(&mut self.depth_hi, Buffer::null()),
            core::mem::replace(&mut self.hires_mask, Buffer::null()),
            core::mem::replace(&mut self.vram_staging, Buffer::null()),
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
