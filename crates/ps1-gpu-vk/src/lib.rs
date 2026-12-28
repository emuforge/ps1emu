//! Vulkan 1.1 hardware graphics + bit-exact compute PlayStation GPU backend implementing
//! [`ps1_gpu::GpuBackend`].
//!
//! Features:
//! - **1x bit-exact mode:** compute shader with exact integer half-space edge equations,
//!   20.12 fixed-point RGB/UV gradients, 4bpp/8bpp/15bpp CLUT + texture window, 4x4 Bayer
//!   dithering, bit-15 mask bit, and all 4 semi-transparency blend modes over canonical
//!   1024x512 VRAM.
//! - **Hardware upscaled graphics rasterizer (`2x` / `4x` and `TrueColor24Bit`):** Vulkan
//!   graphics pipeline rendering directly into an `R8G8B8A8_UNORM` high-res VRAM color
//!   attachment with hardware triangle setup, dynamic `draw_area` scissor, hardware blending
//!   for all 4 PS1 semi-transparency modes, reversed-Z hardware depth buffer for PGXP,
//!   hardware stencil for `check_mask_bit`, hardware `dFdx`/`dFdy` anisotropy, all 7 texture
//!   filters, and high-res 15bpp render-to-texture sampling (with automatic fallback to
//!   `raster_hi.comp` on compute-only Vulkan devices).
//! - **FXAA & SSAA:** optional compute-shader anti-aliasing and box/adaptive downsampling.
//! - **Zero-copy async presentation:** 2-frames-in-flight command/staging ring writing
//!   vertices/primitives and `GP0(A0h)` uploads directly into persistently mapped GPU buffers,
//!   with non-blocking Unix external-memory sharing matching `forge-app`'s `Screen::share`.
#![deny(unsafe_code)]

mod cmd;
mod shaders;
#[cfg(unix)]
pub mod share;
mod vulkan;

use core::any::Any;
use core::cell::Cell;

use ash::vk;
use ps1_gpu::{
    ColorPrecision, DisplayInfo, GpuBackend, GpuDrawCmd, PostDeinterlaceMode, PostNtscMode,
    RenderConfig, VRAM_HALFWORD_COUNT, VRAM_HEIGHT, VRAM_WIDTH,
};

use crate::cmd::{
    GPU_BBOX_BYTES, GPU_PGXP_BYTES, GPU_PRIM_BYTES, HW_META_BYTES, HW_VERTEX_BYTES, TileMask,
    pack_draw_cmd_into, pack_hw_draw_cmd_into, vram_rects_overlap,
};
#[cfg(unix)]
pub use crate::share::{DmabufFrame, SharedBufferExport, SharedFrame, SharedPresent};
#[cfg(unix)]
use crate::share::{DmabufTarget, SharedRing};
use crate::vulkan::{
    Buffer, BufferMem, CmdRecorder, ComputePipeline, DescResource, GraphicsPipelineSet,
    HwPipelineKey, Image2D, MaskInitPipeline, VkContext,
};
pub use crate::vulkan::{DeviceInfo, DeviceKind, enumerate_devices};

/// Number of overlapping frames in flight for non-blocking GPU submission.
const FRAMES_IN_FLIGHT: usize = 2;
/// Capacity of each per-frame primitive / hardware-meta staging buffer (16,384 primitives).
const INITIAL_PRIM_CAP: usize = 16_384;
/// Capacity of each per-frame hardware vertex staging buffer (65,536 vertices = 2.5 MiB).
const INITIAL_HW_VERT_CAP: usize = 65_536;
/// Capacity of each per-frame `GP0(A0h)` upload buffer (524,288 halfwords = 1 MiB).
const INITIAL_UPLOAD_HALFS: usize = VRAM_HALFWORD_COUNT;
/// Size of `vram_1x` storage buffer (`1024 * 512` `u32` words = 2 MiB).
const VRAM_1X_BYTES: u64 = (VRAM_HALFWORD_COUNT * 4) as u64;
/// Size of `hires_mask` storage buffer (`128 * 64` bits = 256 `u32`s = 1 KiB).
const HIRES_MASK_BYTES: u64 = 256 * 4;

/// IEEE-754 bit pattern of `f32::MAX` used to clear `depth_hi` on compute-only fallback.
const DEPTH_CLEAR_BITS: u32 = 0x7F7F_FFFF;

#[inline]
fn rects_intersect_1x(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

#[inline]
fn union_rect_1x(slot: &mut Option<[i32; 4]>, x0: i32, y0: i32, x1: i32, y1: i32) {
    let x0 = x0.clamp(0, (VRAM_WIDTH - 1) as i32);
    let y0 = y0.clamp(0, (VRAM_HEIGHT - 1) as i32);
    let x1 = x1.clamp(0, (VRAM_WIDTH - 1) as i32);
    let y1 = y1.clamp(0, (VRAM_HEIGHT - 1) as i32);
    if x0 > x1 || y0 > y1 {
        return;
    }
    *slot = Some(match *slot {
        Some([ax0, ay0, ax1, ay1]) => [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)],
        None => [x0, y0, x1, y1],
    });
}

#[inline]
fn union_wrapping_rect_1x(slot: &mut Option<[i32; 4]>, x: usize, y: usize, w: usize, h: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let x0 = x & (VRAM_WIDTH - 1);
    let y0 = y & (VRAM_HEIGHT - 1);
    let (rx0, rx1) = if x0 + w <= VRAM_WIDTH {
        (x0 as i32, (x0 + w - 1) as i32)
    } else {
        (0, (VRAM_WIDTH - 1) as i32)
    };
    let (ry0, ry1) = if y0 + h <= VRAM_HEIGHT {
        (y0 as i32, (y0 + h - 1) as i32)
    } else {
        (0, (VRAM_HEIGHT - 1) as i32)
    };
    union_rect_1x(slot, rx0, ry0, rx1, ry1);
}

#[derive(Clone, Copy)]
struct HwDrawRun {
    first_vertex: u32,
    vertex_count: u32,
    scissor_1x: [i32; 4],
    key: HwPipelineKey,
    stp_filter: u32,
    check_mask: bool,
    invalidates_stencil: bool,
}

enum QueuedOp {
    DrawBatch {
        offset: u32,
        count: u32,
        min_x: i32,
        min_y: i32,
        max_x: i32,
        max_y: i32,
    },
    HwDrawBatch {
        run_start: usize,
        run_count: usize,
        /// Optional inclusive 1x VRAM sub-rect `[x0, y0, x1, y1]` to copy from `vram_hi` into
        /// `vram_hi_rtt` before executing this batch.
        rtt_copy_rect: Option<[i32; 4]>,
        /// True when any draw in this batch samples `vram_hi_rtt` (needs `hires_mask` synced).
        uses_rtt: bool,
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

/// Per-frame GPU command/staging slot allowing frame `N+1` CPU recording while frame `N` executes.
struct FrameSlot {
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    prim_buf: Buffer,
    bbox_buf: Buffer,
    pgxp_buf: Buffer,
    pgxp_allocated: bool,
    hw_vert_buf: Buffer,
    hw_meta_buf: Buffer,
    upload_buf: Buffer,
    ds_raster_1x: vk::DescriptorSet,
    ds_raster_hi: vk::DescriptorSet,
    ds_raster_hw: vk::DescriptorSet,
    ds_vram_ops: vk::DescriptorSet,
    in_flight: bool,
}

/// Precomputed post-processing pipeline plan for a single presented frame.
#[derive(Clone, Copy)]
struct PostPassPlan {
    out_w: u32,
    out_h: u32,
    downsample: bool,
    eff_scale: u32,
    do_deint: bool,
    deint_seed_only: bool,
    do_fxaa: bool,
    do_ntsc: bool,
    ntsc_phase: u32,
}

/// Active PlayStation Vulkan 1.1 GPU backend.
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
    pipe_ntsc: ComputePipeline,
    pipe_deinterlace: ComputePipeline,

    // Hardware graphics pipelines (present whenever the Vulkan device exposes a graphics queue).
    hw_pipes: Option<GraphicsPipelineSet>,
    mask_init_pipe: Option<MaskInitPipeline>,
    ds_mask_init: vk::DescriptorSet,

    // Device-local VRAM buffers & high-res images.
    vram_1x: Buffer,
    vram_hi: Image2D,
    vram_hi_layout: Cell<vk::ImageLayout>,
    vram_hi_scale: u32,
    vram_hi_active: bool,
    vram_hi_rtt: Image2D,
    vram_hi_rtt_layout: Cell<vk::ImageLayout>,
    vram_hi_rtt_scale: u32,
    ds_img: Option<Image2D>,
    ds_img_layout: Cell<vk::ImageLayout>,
    fb_hw: vk::Framebuffer,
    fb_mask_init: vk::Framebuffer,
    depth_hi: Buffer,
    depth_hi_scale: u32,
    hires_mask: Buffer,

    // CPU-side mirror of 8x8 hires_mask bits + 64x16 tile summary for zero-atomic HW rendering.
    hires_mask_cpu: [u32; 256],
    hires_tiles_cpu: TileMask,
    hires_mask_dirty: Cell<bool>,
    /// Inclusive 1x VRAM bounding box `[x0, y0, x1, y1]` of pixels modified in `vram_hi` since
    /// the last `vram_hi -> vram_hi_rtt` snapshot copy (`None` when `vram_hi_rtt` is up to date).
    rtt_dirty_rect: Option<[i32; 4]>,

    // Host-visible staging/readback and GPU post-processing ping-pong / history buffers.
    vram_staging: Buffer,
    display_out: Buffer,
    post_tmp_a: Buffer,
    post_tmp_b: Buffer,
    deint_hist: Buffer,
    deint_prev: Buffer,
    display_cap_bytes: u64,
    post_tmp_b_cap_bytes: u64,
    deint_hist_cap_bytes: u64,
    deint_prev_cap_bytes: u64,
    deint_dims: (u32, u32, u32),
    deint_has_history: bool,
    deint_has_prev: bool,
    ntsc_frame_phase: u32,

    // Double-buffered frame slots (direct mapped zero-copy staging + async submission).
    frames: [FrameSlot; FRAMES_IN_FLIGHT],
    cur_frame: usize,
    prim_cap: usize,
    hw_vert_cap: usize,
    upload_cap_halfs: usize,

    // Persistent display/downsample/post-process descriptor sets.
    ds_downsample: vk::DescriptorSet,
    ds_display: vk::DescriptorSet,
    ds_display_to_a: vk::DescriptorSet,
    ds_display_to_b: vk::DescriptorSet,
    ds_post2_a_to_out: vk::DescriptorSet,
    ds_post2_b_to_a: vk::DescriptorSet,
    ds_deint_a_to_out: vk::DescriptorSet,
    ds_deint_a_to_b: vk::DescriptorSet,
    ds_deint_b_to_a: vk::DescriptorSet,

    // Active frame's queued GPU operations (payload bytes live directly in `frames[cur_frame]`).
    prim_count: u32,
    hw_vert_count: u32,
    hw_meta_count: u32,
    hw_runs: Vec<HwDrawRun>,
    upload_halfs_used: usize,
    ops: Vec<QueuedOp>,
    cur_batch_written: TileMask,
    cur_batch_read: TileMask,
    hires_dirty: bool,

    #[cfg(unix)]
    shared: SharedRing,
    #[cfg(unix)]
    dmabuf: DmabufTarget,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pictures: Option<forge_gpu_picture::Ring>,
}

impl VulkanGpu {
    /// Open a Vulkan 1.1 GPU backend on `device_index` (`None` picks the highest-priority
    /// discrete/integrated GPU available).
    ///
    /// # Errors
    /// Returns an error if Vulkan cannot be loaded or no compatible device exists.
    pub fn new(device_index: Option<usize>) -> Result<Self, String> {
        let vk = VkContext::open(device_index)?;
        #[cfg(any(target_os = "android", target_os = "macos"))]
        let pictures = vk.picture_ring();
        let has_gfx = vk.has_graphics();
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let storage_ro = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let vert_usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;

        let pipe_raster_1x = vk.create_compute_pipeline(shaders::RASTER_1X, 3, 20)?;
        let pipe_raster_hi = vk.create_compute_pipeline_mixed(
            shaders::RASTER_HI,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            36,
        )?;
        let pipe_vram_ops = vk.create_compute_pipeline_mixed(
            shaders::VRAM_OPS,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            40,
        )?;
        let pipe_downsample = vk.create_compute_pipeline_mixed(
            shaders::DOWNSAMPLE,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            4,
        )?;
        let pipe_display = vk.create_compute_pipeline_mixed(
            shaders::DISPLAY,
            &[
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_IMAGE,
                vk::DescriptorType::STORAGE_BUFFER,
            ],
            28,
        )?;
        let pipe_fxaa = vk.create_compute_pipeline(shaders::FXAA, 2, 16)?;
        let pipe_ntsc = vk.create_compute_pipeline(shaders::NTSC, 2, 20)?;
        let pipe_deinterlace = vk.create_compute_pipeline(shaders::DEINTERLACE, 4, 24)?;

        let (hw_pipes, mask_init_pipe) = if let Some(ds_fmt) = vk.depth_stencil_format() {
            let hp = vk.create_hw_graphics_pipelines(
                shaders::RASTER_HW_VERT,
                shaders::RASTER_HW_FRAG,
                ds_fmt,
            )?;
            let mp = vk.create_mask_init_pipeline(
                shaders::MASK_INIT_VERT,
                shaders::MASK_INIT_FRAG,
                ds_fmt,
            )?;
            (Some(hp), Some(mp))
        } else {
            (None, None)
        };

        let vram_1x = vk.create_buffer(VRAM_1X_BYTES, storage_rw, BufferMem::DeviceLocal)?;
        let vram_hi_usage = if has_gfx {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
        } else {
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
        };
        let vram_hi = vk.create_image_2d(
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vram_hi_usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        let vram_hi_rtt = vk.create_image_2d(
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (ds_img, fb_hw, fb_mask_init) = if let (Some(ds_fmt), Some(hp), Some(mp)) =
            (vk.depth_stencil_format(), hw_pipes.as_ref(), mask_init_pipe.as_ref())
        {
            let ds = vk.create_image_2d(
                1,
                1,
                ds_fmt,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            )?;
            let fb1 = vk.create_framebuffer(hp.render_pass, &[vram_hi.view, ds.view], 1, 1)?;
            let fb2 = vk.create_framebuffer(mp.render_pass, &[ds.view], 1, 1)?;
            (Some(ds), fb1, fb2)
        } else {
            (None, vk::Framebuffer::null(), vk::Framebuffer::null())
        };

        let depth_hi = vk.create_buffer(64, storage_rw, BufferMem::DeviceLocal)?;
        let hires_mask = vk.create_buffer(HIRES_MASK_BYTES, storage_rw, BufferMem::DeviceLocal)?;

        let vram_staging = vk.create_buffer(
            VRAM_1X_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            BufferMem::HostReadback,
        )?;

        let init_disp_bytes = (640 * 512 * 4) as u64;
        let display_out = vk.create_buffer(init_disp_bytes, storage_rw, BufferMem::HostReadback)?;
        let post_tmp_a = vk.create_buffer(init_disp_bytes, storage_rw, BufferMem::DeviceLocal)?;
        let post_tmp_b = vk.create_buffer(64, storage_rw, BufferMem::DeviceLocal)?;
        let deint_hist = vk.create_buffer(64, storage_rw, BufferMem::DeviceLocal)?;
        let deint_prev = vk.create_buffer(64, storage_rw, BufferMem::DeviceLocal)?;

        let ds_mask_init = if let Some(mp) = mask_init_pipe.as_ref() {
            vk.alloc_and_update_descriptor_set_mixed(
                mp.desc_layout,
                &[DescResource::StorageImage(&vram_hi)],
            )?
        } else {
            vk::DescriptorSet::null()
        };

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
            let hw_vert_bytes =
                if has_gfx { (INITIAL_HW_VERT_CAP * HW_VERTEX_BYTES) as u64 } else { 64 };
            let hw_meta_bytes =
                if has_gfx { (INITIAL_PRIM_CAP * HW_META_BYTES) as u64 } else { 64 };
            let hw_vert_buf = vk.create_buffer(hw_vert_bytes, vert_usage, BufferMem::HostUpload)?;
            let hw_meta_buf = vk.create_buffer(hw_meta_bytes, storage_ro, BufferMem::HostUpload)?;
            let upload_buf = vk.create_buffer(
                (INITIAL_UPLOAD_HALFS * 2) as u64,
                storage_ro,
                BufferMem::HostUpload,
            )?;
            let ds_raster_1x = vk.alloc_and_update_descriptor_set(
                &pipe_raster_1x,
                &[&vram_1x, &prim_buf, &bbox_buf],
            )?;
            let ds_raster_hi = vk.alloc_and_update_descriptor_set_mixed(
                pipe_raster_hi.desc_layout,
                &[
                    DescResource::Buffer(&vram_1x),
                    DescResource::StorageImage(&vram_hi),
                    DescResource::Buffer(&prim_buf),
                    DescResource::Buffer(&hires_mask),
                    DescResource::Buffer(&bbox_buf),
                    DescResource::Buffer(&pgxp_buf),
                    DescResource::Buffer(&depth_hi),
                ],
            )?;
            let ds_raster_hw = if let Some(hp) = hw_pipes.as_ref() {
                vk.alloc_and_update_descriptor_set_mixed(
                    hp.desc_layout,
                    &[
                        DescResource::Buffer(&vram_1x),
                        DescResource::Buffer(&hw_meta_buf),
                        DescResource::Buffer(&hires_mask),
                        DescResource::StorageImage(&vram_hi_rtt),
                    ],
                )?
            } else {
                vk::DescriptorSet::null()
            };
            let ds_vram_ops = vk.alloc_and_update_descriptor_set_mixed(
                pipe_vram_ops.desc_layout,
                &[
                    DescResource::Buffer(&vram_1x),
                    DescResource::StorageImage(&vram_hi),
                    DescResource::Buffer(&upload_buf),
                    DescResource::Buffer(&hires_mask),
                ],
            )?;
            Ok(FrameSlot {
                cmd_buf,
                fence,
                prim_buf,
                bbox_buf,
                pgxp_buf,
                pgxp_allocated: false,
                hw_vert_buf,
                hw_meta_buf,
                upload_buf,
                ds_raster_1x,
                ds_raster_hi,
                ds_raster_hw,
                ds_vram_ops,
                in_flight: false,
            })
        };
        let frames = [make_slot()?, make_slot()?];

        let ds_downsample = vk.alloc_and_update_descriptor_set_mixed(
            pipe_downsample.desc_layout,
            &[
                DescResource::Buffer(&vram_1x),
                DescResource::StorageImage(&vram_hi),
                DescResource::Buffer(&hires_mask),
            ],
        )?;
        let ds_display = vk.alloc_and_update_descriptor_set_mixed(
            pipe_display.desc_layout,
            &[
                DescResource::Buffer(&vram_1x),
                DescResource::StorageImage(&vram_hi),
                DescResource::Buffer(&display_out),
            ],
        )?;
        let ds_display_to_a = vk.alloc_and_update_descriptor_set_mixed(
            pipe_display.desc_layout,
            &[
                DescResource::Buffer(&vram_1x),
                DescResource::StorageImage(&vram_hi),
                DescResource::Buffer(&post_tmp_a),
            ],
        )?;
        let ds_display_to_b = vk.alloc_and_update_descriptor_set_mixed(
            pipe_display.desc_layout,
            &[
                DescResource::Buffer(&vram_1x),
                DescResource::StorageImage(&vram_hi),
                DescResource::Buffer(&post_tmp_b),
            ],
        )?;
        let ds_post2_a_to_out =
            vk.alloc_and_update_descriptor_set(&pipe_fxaa, &[&post_tmp_a, &display_out])?;
        let ds_post2_b_to_a =
            vk.alloc_and_update_descriptor_set(&pipe_fxaa, &[&post_tmp_b, &post_tmp_a])?;
        let ds_deint_a_to_out = vk.alloc_and_update_descriptor_set(
            &pipe_deinterlace,
            &[&post_tmp_a, &display_out, &deint_hist, &deint_prev],
        )?;
        let ds_deint_a_to_b = vk.alloc_and_update_descriptor_set(
            &pipe_deinterlace,
            &[&post_tmp_a, &post_tmp_b, &deint_hist, &deint_prev],
        )?;
        let ds_deint_b_to_a = vk.alloc_and_update_descriptor_set(
            &pipe_deinterlace,
            &[&post_tmp_b, &post_tmp_a, &deint_hist, &deint_prev],
        )?;

        // Initialize 1x1 dummy images into GENERAL / DEPTH_STENCIL_ATTACHMENT_OPTIMAL once.
        let _ = vk.submit_sync(None, None, |rec| {
            rec.transition_image(
                &vram_hi,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );
            rec.transition_image(
                &vram_hi_rtt,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ,
            );
            if let Some(ds) = ds_img.as_ref() {
                rec.transition_image(
                    ds,
                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                rec.clear_depth_stencil_image(ds, 0.0, 0);
                rec.transition_image(
                    ds,
                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                );
            }
        });

        Ok(Self {
            vk,
            config: RenderConfig::default(),
            pipe_raster_1x,
            pipe_raster_hi,
            pipe_vram_ops,
            pipe_downsample,
            pipe_display,
            pipe_fxaa,
            pipe_ntsc,
            pipe_deinterlace,
            hw_pipes,
            mask_init_pipe,
            ds_mask_init,
            vram_1x,
            vram_hi,
            vram_hi_layout: Cell::new(vk::ImageLayout::GENERAL),
            vram_hi_scale: 1,
            vram_hi_active: false,
            vram_hi_rtt,
            vram_hi_rtt_layout: Cell::new(vk::ImageLayout::GENERAL),
            vram_hi_rtt_scale: 0,
            ds_img,
            ds_img_layout: Cell::new(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            fb_hw,
            fb_mask_init,
            depth_hi,
            depth_hi_scale: 0,
            hires_mask,
            hires_mask_cpu: [0; 256],
            hires_tiles_cpu: TileMask::default(),
            hires_mask_dirty: Cell::new(false),
            rtt_dirty_rect: None,
            vram_staging,
            display_out,
            post_tmp_a,
            post_tmp_b,
            deint_hist,
            deint_prev,
            display_cap_bytes: init_disp_bytes,
            post_tmp_b_cap_bytes: 0,
            deint_hist_cap_bytes: 0,
            deint_prev_cap_bytes: 0,
            deint_dims: (0, 0, 0),
            deint_has_history: false,
            deint_has_prev: false,
            ntsc_frame_phase: 0,
            frames,
            cur_frame: 0,
            prim_cap: INITIAL_PRIM_CAP,
            hw_vert_cap: INITIAL_HW_VERT_CAP,
            upload_cap_halfs: INITIAL_UPLOAD_HALFS,
            ds_downsample,
            ds_display,
            ds_display_to_a,
            ds_display_to_b,
            ds_post2_a_to_out,
            ds_post2_b_to_a,
            ds_deint_a_to_out,
            ds_deint_a_to_b,
            ds_deint_b_to_a,
            prim_count: 0,
            hw_vert_count: 0,
            hw_meta_count: 0,
            hw_runs: Vec::with_capacity(256),
            upload_halfs_used: 0,
            ops: Vec::with_capacity(64),
            cur_batch_written: TileMask::default(),
            cur_batch_read: TileMask::default(),
            hires_dirty: false,
            #[cfg(unix)]
            shared: SharedRing::new(),
            #[cfg(unix)]
            dmabuf: DmabufTarget::new(),
            #[cfg(any(target_os = "android", target_os = "macos"))]
            pictures,
        })
    }

    /// Physical device information for the active Vulkan GPU.
    #[inline]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.vk.info
    }

    /// Maximum supported internal integer render scale (`1..=9`) for this Vulkan device.
    #[inline]
    pub fn max_scale(&self) -> u32 {
        self.vk.info.max_scale
    }

    /// Returns `true` when upscaled / TrueColor rendering uses the hardware graphics pipeline.
    #[inline]
    fn use_hw_raster(&self) -> bool {
        self.vram_hi_active && self.hw_pipes.is_some()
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

    /// Returns `true` if this Vulkan device can export linear Linux DMA-BUF frames.
    #[cfg(unix)]
    #[inline]
    pub fn supports_dmabuf(&self) -> bool {
        self.vk.supports_dmabuf()
    }

    /// Release the exported DMA-BUF target.
    #[cfg(unix)]
    pub fn disable_dmabuf(&mut self) {
        self.wait_all_in_flight();
        self.dmabuf.destroy_all(&self.vk);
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

    fn hires_mask_set_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let bx0 = (x0.clamp(0, (VRAM_WIDTH - 1) as i32) >> 3) as usize;
        let bx1 = (x1.clamp(0, (VRAM_WIDTH - 1) as i32) >> 3) as usize;
        let by0 = (y0.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 3) as usize;
        let by1 = (y1.clamp(0, (VRAM_HEIGHT - 1) as i32) >> 3) as usize;
        for by in by0..=by1 {
            let row = by << 7;
            for bx in bx0..=bx1 {
                let bit = row | bx;
                self.hires_mask_cpu[bit >> 5] |= 1u32 << (bit & 31);
            }
        }
        self.hires_mask_dirty.set(true);
    }

    fn hires_mask_clear_wrapping(&mut self, x: usize, y: usize, w: usize, h: usize) {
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
                let bx0 = xs >> 3;
                let bx1 = xe >> 3;
                let by0 = ys >> 3;
                let by1 = ye >> 3;
                for by in by0..=by1 {
                    let row = by << 7;
                    for bx in bx0..=bx1 {
                        let bit = row | bx;
                        self.hires_mask_cpu[bit >> 5] &= !(1u32 << (bit & 31));
                    }
                }
            }
        }
        self.hires_mask_dirty.set(true);
    }

    fn hires_mask_copy_wrapping(
        &mut self,
        sx: usize,
        sy: usize,
        dx: usize,
        dy: usize,
        w: usize,
        h: usize,
    ) {
        for ry in (0..h).step_by(8) {
            let sby = ((sy + ry) & (VRAM_HEIGHT - 1)) >> 3;
            let dby = ((dy + ry) & (VRAM_HEIGHT - 1)) >> 3;
            for rx in (0..w).step_by(8) {
                let sbx = ((sx + rx) & (VRAM_WIDTH - 1)) >> 3;
                let dbx = ((dx + rx) & (VRAM_WIDTH - 1)) >> 3;
                let sbit = (sby << 7) | sbx;
                if (self.hires_mask_cpu[sbit >> 5] & (1u32 << (sbit & 31))) != 0 {
                    let dbit = (dby << 7) | dbx;
                    self.hires_mask_cpu[dbit >> 5] |= 1u32 << (dbit & 31);
                }
            }
        }
        self.hires_mask_dirty.set(true);
    }

    fn ensure_vram_hi_layout(&self, rec: &CmdRecorder<'_>, target: vk::ImageLayout) {
        let cur = self.vram_hi_layout.get();
        if cur == target {
            return;
        }
        let (src_stage, src_access) = match cur {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ)
            }
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
                (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE)
            }
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
            _ => (vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty()),
        };
        let (dst_stage, dst_access) = match target {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => {
                (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ)
            }
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => {
                (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE)
            }
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ),
            _ => (vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::empty()),
        };
        rec.transition_image(
            &self.vram_hi,
            vk::ImageAspectFlags::COLOR,
            cur,
            target,
            src_stage,
            dst_stage,
            src_access,
            dst_access,
        );
        self.vram_hi_layout.set(target);
    }

    fn upload_hires_mask_if_dirty(&self, rec: &CmdRecorder<'_>) {
        if !self.hires_mask_dirty.get() {
            return;
        }
        let mut bytes = [0u8; 256 * 4];
        for (chunk, &w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.hires_mask_cpu.iter()) {
            *chunk = w.to_ne_bytes();
        }
        rec.update_buffer(&self.hires_mask, 0, &bytes);
        rec.full_barrier();
        self.hires_mask_dirty.set(false);
    }

    fn clear_hw_depth_buffer(&self, rec: &CmdRecorder<'_>) {
        if let Some(ds) = self.ds_img.as_ref() {
            let cur = self.ds_img_layout.get();
            rec.transition_image(
                ds,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                cur,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            rec.clear_depth_stencil_image(ds, 0.0, 0);
            rec.transition_image(
                ds,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );
            self.ds_img_layout.set(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        }
    }

    fn ensure_vram_hi(&mut self, scale: u32, need_hi: bool) {
        let scale = scale.clamp(1, self.max_scale());
        if scale == self.vram_hi_scale && need_hi == self.vram_hi_active {
            return;
        }
        self.flush_queued_ops_sync();
        self.wait_all_in_flight();
        if self.vram_hi_active && self.hires_dirty {
            self.run_downsample();
        }

        self.vk.wait_idle();
        let (w, h) = if need_hi {
            ((VRAM_WIDTH as u32) * scale, (VRAM_HEIGHT as u32) * scale)
        } else {
            (1, 1)
        };
        let usage = if self.vk.has_graphics() {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
        } else {
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
        };
        if let Ok(new_img) = self.vk.create_image_2d(
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            usage,
            vk::ImageAspectFlags::COLOR,
        ) {
            if self.fb_hw != vk::Framebuffer::null() {
                self.vk.destroy_framebuffer(self.fb_hw);
                self.fb_hw = vk::Framebuffer::null();
            }
            if self.fb_mask_init != vk::Framebuffer::null() {
                self.vk.destroy_framebuffer(self.fb_mask_init);
                self.fb_mask_init = vk::Framebuffer::null();
            }
            if let Some(old_ds) = self.ds_img.take() {
                self.vk.destroy_image_2d(old_ds);
            }
            let old_img = core::mem::replace(&mut self.vram_hi, new_img);
            self.vk.destroy_image_2d(old_img);
            self.vram_hi_layout.set(vk::ImageLayout::UNDEFINED);
            self.vram_hi_scale = scale;
            self.vram_hi_active = need_hi;

            if let (Some(ds_fmt), Some(hp), Some(mp)) = (
                self.vk.depth_stencil_format(),
                self.hw_pipes.as_ref(),
                self.mask_init_pipe.as_ref(),
            ) && let Ok(ds) = self.vk.create_image_2d(
                w,
                h,
                ds_fmt,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            ) {
                if let (Ok(fb1), Ok(fb2)) = (
                    self.vk.create_framebuffer(hp.render_pass, &[self.vram_hi.view, ds.view], w, h),
                    self.vk.create_framebuffer(mp.render_pass, &[ds.view], w, h),
                ) {
                    self.fb_hw = fb1;
                    self.fb_mask_init = fb2;
                    self.ds_img = Some(ds);
                    self.ds_img_layout.set(vk::ImageLayout::UNDEFINED);
                } else {
                    self.vk.destroy_image_2d(ds);
                }
            }

            // Reset RTT snapshot image back to 1x1 if scale changed (will reallocate lazily if needed).
            if self.vram_hi_rtt_scale != 0
                && let Ok(tiny) = self.vk.create_image_2d(
                    1,
                    1,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
                    vk::ImageAspectFlags::COLOR,
                )
            {
                let old_rtt = core::mem::replace(&mut self.vram_hi_rtt, tiny);
                self.vk.destroy_image_2d(old_rtt);
                self.vram_hi_rtt_scale = 0;
                self.vram_hi_rtt_layout.set(vk::ImageLayout::UNDEFINED);
            }

            self.rebind_vram_hi_sets();
            self.hires_mask_cpu = [0; 256];
            self.hires_tiles_cpu.clear();
            self.hires_mask_dirty.set(false);
            self.rtt_dirty_rect = Some([0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32]);

            let _ = self.vk.submit_sync(None, None, |rec| {
                self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
                if self.vram_hi_rtt_layout.get() == vk::ImageLayout::UNDEFINED {
                    rec.transition_image(
                        &self.vram_hi_rtt,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::SHADER_READ,
                    );
                    self.vram_hi_rtt_layout.set(vk::ImageLayout::GENERAL);
                }
                self.clear_hw_depth_buffer(rec);
            });

            if need_hi {
                self.replicate_1x_to_hi();
            }
            self.hires_dirty = false;
        }
    }

    fn ensure_vram_hi_rtt(&mut self) {
        if !self.vram_hi_active || self.vram_hi_rtt_scale == self.vram_hi_scale {
            return;
        }
        self.flush_queued_ops_sync();
        self.wait_all_in_flight();
        self.vk.wait_idle();
        let w = (VRAM_WIDTH as u32) * self.vram_hi_scale;
        let h = (VRAM_HEIGHT as u32) * self.vram_hi_scale;
        if let Ok(new_rtt) = self.vk.create_image_2d(
            w,
            h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        ) {
            let old = core::mem::replace(&mut self.vram_hi_rtt, new_rtt);
            self.vk.destroy_image_2d(old);
            self.vram_hi_rtt_scale = self.vram_hi_scale;
            self.vram_hi_rtt_layout.set(vk::ImageLayout::UNDEFINED);
            self.rtt_dirty_rect = Some([0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32]);
            self.rebind_vram_hi_sets();
        }
    }

    fn ensure_depth_hi_buffer(&mut self) {
        // Compute-only fallback depth buffer (unused when hardware depth attachment is active).
        if self.hw_pipes.is_some() {
            return;
        }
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
            self.vk.update_descriptor_set_mixed(
                slot.ds_raster_hi,
                &[
                    DescResource::Buffer(&self.vram_1x),
                    DescResource::StorageImage(&self.vram_hi),
                    DescResource::Buffer(&slot.prim_buf),
                    DescResource::Buffer(&self.hires_mask),
                    DescResource::Buffer(&slot.bbox_buf),
                    DescResource::Buffer(&slot.pgxp_buf),
                    DescResource::Buffer(&self.depth_hi),
                ],
            );
        }
    }

    fn rebind_vram_hi_sets(&self) {
        for slot in &self.frames {
            self.vk.update_descriptor_set_mixed(
                slot.ds_raster_hi,
                &[
                    DescResource::Buffer(&self.vram_1x),
                    DescResource::StorageImage(&self.vram_hi),
                    DescResource::Buffer(&slot.prim_buf),
                    DescResource::Buffer(&self.hires_mask),
                    DescResource::Buffer(&slot.bbox_buf),
                    DescResource::Buffer(&slot.pgxp_buf),
                    DescResource::Buffer(&self.depth_hi),
                ],
            );
            if slot.ds_raster_hw != vk::DescriptorSet::null() {
                self.vk.update_descriptor_set_mixed(
                    slot.ds_raster_hw,
                    &[
                        DescResource::Buffer(&self.vram_1x),
                        DescResource::Buffer(&slot.hw_meta_buf),
                        DescResource::Buffer(&self.hires_mask),
                        DescResource::StorageImage(&self.vram_hi_rtt),
                    ],
                );
            }
            self.vk.update_descriptor_set_mixed(
                slot.ds_vram_ops,
                &[
                    DescResource::Buffer(&self.vram_1x),
                    DescResource::StorageImage(&self.vram_hi),
                    DescResource::Buffer(&slot.upload_buf),
                    DescResource::Buffer(&self.hires_mask),
                ],
            );
        }
        if self.ds_mask_init != vk::DescriptorSet::null() {
            self.vk.update_descriptor_set_mixed(
                self.ds_mask_init,
                &[DescResource::StorageImage(&self.vram_hi)],
            );
        }
        self.vk.update_descriptor_set_mixed(
            self.ds_downsample,
            &[
                DescResource::Buffer(&self.vram_1x),
                DescResource::StorageImage(&self.vram_hi),
                DescResource::Buffer(&self.hires_mask),
            ],
        );
        self.rebind_post_sets();
    }
    fn rebind_post_sets(&self) {
        self.vk.update_descriptor_set_mixed(
            self.ds_display,
            &[
                DescResource::Buffer(&self.vram_1x),
                DescResource::StorageImage(&self.vram_hi),
                DescResource::Buffer(&self.display_out),
            ],
        );
        self.vk.update_descriptor_set_mixed(
            self.ds_display_to_a,
            &[
                DescResource::Buffer(&self.vram_1x),
                DescResource::StorageImage(&self.vram_hi),
                DescResource::Buffer(&self.post_tmp_a),
            ],
        );
        self.vk.update_descriptor_set_mixed(
            self.ds_display_to_b,
            &[
                DescResource::Buffer(&self.vram_1x),
                DescResource::StorageImage(&self.vram_hi),
                DescResource::Buffer(&self.post_tmp_b),
            ],
        );
        self.vk
            .update_descriptor_set(self.ds_post2_a_to_out, &[&self.post_tmp_a, &self.display_out]);
        self.vk.update_descriptor_set(self.ds_post2_b_to_a, &[&self.post_tmp_b, &self.post_tmp_a]);
        self.vk.update_descriptor_set(
            self.ds_deint_a_to_out,
            &[&self.post_tmp_a, &self.display_out, &self.deint_hist, &self.deint_prev],
        );
        self.vk.update_descriptor_set(
            self.ds_deint_a_to_b,
            &[&self.post_tmp_a, &self.post_tmp_b, &self.deint_hist, &self.deint_prev],
        );
        self.vk.update_descriptor_set(
            self.ds_deint_b_to_a,
            &[&self.post_tmp_b, &self.post_tmp_a, &self.deint_hist, &self.deint_prev],
        );
        #[cfg(unix)]
        self.shared.rebind_sources(
            &self.vk,
            &self.vram_1x,
            &self.vram_hi,
            &self.post_tmp_a,
            &self.deint_hist,
            &self.deint_prev,
        );
        #[cfg(unix)]
        self.dmabuf.rebind_sources(
            &self.vk,
            &self.vram_1x,
            &self.vram_hi,
            &self.post_tmp_a,
            &self.deint_hist,
            &self.deint_prev,
        );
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
        if let (Ok(new_out), Ok(new_a)) = (
            self.vk.create_buffer(alloc, storage_rw, BufferMem::HostReadback),
            self.vk.create_buffer(alloc, storage_rw, BufferMem::DeviceLocal),
        ) {
            let old_out = core::mem::replace(&mut self.display_out, new_out);
            let old_a = core::mem::replace(&mut self.post_tmp_a, new_a);
            self.vk.destroy_buffer(old_out);
            self.vk.destroy_buffer(old_a);
            self.display_cap_bytes = alloc;
            self.rebind_post_sets();
        }
    }

    fn ensure_post_tmp_b(&mut self, needed_bytes: u64) {
        if self.post_tmp_b_cap_bytes >= needed_bytes {
            return;
        }
        self.wait_all_in_flight();
        self.vk.wait_idle();
        let alloc = needed_bytes.next_multiple_of(4096);
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if let Ok(new_b) = self.vk.create_buffer(alloc, storage_rw, BufferMem::DeviceLocal) {
            let old_b = core::mem::replace(&mut self.post_tmp_b, new_b);
            self.vk.destroy_buffer(old_b);
            self.post_tmp_b_cap_bytes = alloc;
            self.rebind_post_sets();
        }
    }

    fn ensure_deint_buffers(&mut self, needed_bytes: u64, need_prev: bool) {
        let need_grow_hist = self.deint_hist_cap_bytes < needed_bytes;
        let need_grow_prev = need_prev && self.deint_prev_cap_bytes < needed_bytes;
        if !need_grow_hist && !need_grow_prev {
            return;
        }
        self.wait_all_in_flight();
        self.vk.wait_idle();
        let alloc = needed_bytes.next_multiple_of(4096);
        let storage_rw = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let mut changed = false;
        if need_grow_hist
            && let Ok(new_hist) = self.vk.create_buffer(alloc, storage_rw, BufferMem::DeviceLocal)
        {
            let old = core::mem::replace(&mut self.deint_hist, new_hist);
            self.vk.destroy_buffer(old);
            self.deint_hist_cap_bytes = alloc;
            self.deint_has_history = false;
            self.deint_has_prev = false;
            changed = true;
        }
        if need_grow_prev
            && let Ok(new_prev) = self.vk.create_buffer(alloc, storage_rw, BufferMem::DeviceLocal)
        {
            let old = core::mem::replace(&mut self.deint_prev, new_prev);
            self.vk.destroy_buffer(old);
            self.deint_prev_cap_bytes = alloc;
            self.deint_has_prev = false;
            changed = true;
        }
        if changed {
            self.rebind_post_sets();
        }
    }

    fn replicate_1x_to_hi(&self) {
        let scale = self.vram_hi_scale;
        let ds_ops = self.frames[self.cur_frame].ds_vram_ops;
        let push = [3u32, 0, 0, 0, 0, 0, 0, 4u32, scale, 0];
        let _ = self.vk.submit_sync(None, None, |rec| {
            self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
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
            if self.hw_pipes.is_some() {
                self.upload_hires_mask_if_dirty(rec);
            }
            self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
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
        self.deint_has_history = false;
        self.deint_has_prev = false;
        self.ntsc_frame_phase = 0;
    }

    #[inline]
    fn break_draw_batch(&mut self) {
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    /// Pre-compile any lazy hardware graphics pipeline keys referenced by `self.hw_runs`.
    fn prepare_hw_pipelines(&mut self) -> Vec<vk::Pipeline> {
        let Some(hp) = self.hw_pipes.as_mut() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(self.hw_runs.len());
        for run in &self.hw_runs {
            let p = self.vk.get_or_create_hw_pipeline(hp, run.key).unwrap_or(vk::Pipeline::null());
            out.push(p);
        }
        out
    }

    fn record_queued_ops(
        &self,
        rec: &CmdRecorder<'_>,
        slot: &FrameSlot,
        hw_run_pipes: &[vk::Pipeline],
    ) {
        let scale = self.vram_hi_scale;
        let use_hi = self.vram_hi_active;
        let hi_flag = u32::from(use_hi) << 2;
        let filter_mode = self.config.filter.code();
        let anisotropy = self.config.anisotropy.clamp(1, 16);
        let color_mode = self.config.color_precision as u32;
        let no_dither = u32::from(self.config.color_precision == ColorPrecision::NoDither15Bit);
        let hi_w = (VRAM_WIDTH as u32) * scale;
        let hi_h = (VRAM_HEIGHT as u32) * scale;

        let mut rp_open = false;
        let mut stencil_synced = false;
        let mut bound_pipe = vk::Pipeline::null();
        let mut cur_stp_filter = u32::MAX;
        let mut cur_scissor = [-1i32; 4];

        for (i, op) in self.ops.iter().enumerate() {
            match *op {
                QueuedOp::HwDrawBatch { run_start, run_count, rtt_copy_rect, uses_rtt } => {
                    let Some(hp) = self.hw_pipes.as_ref() else {
                        continue;
                    };
                    if let Some([rx0, ry0, rx1, ry1]) = rtt_copy_rect {
                        if rp_open {
                            rec.end_render_pass();
                            rp_open = false;
                            bound_pipe = vk::Pipeline::null();
                            cur_stp_filter = u32::MAX;
                            cur_scissor = [-1; 4];
                        }
                        self.upload_hires_mask_if_dirty(rec);
                        self.ensure_vram_hi_layout(rec, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                        let rtt_old = self.vram_hi_rtt_layout.get();
                        rec.transition_image(
                            &self.vram_hi_rtt,
                            vk::ImageAspectFlags::COLOR,
                            rtt_old,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::TOP_OF_PIPE,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                        rec.copy_image_2d_rect(
                            &self.vram_hi,
                            &self.vram_hi_rtt,
                            (rx0 as u32) * scale,
                            (ry0 as u32) * scale,
                            ((rx1 - rx0 + 1) as u32) * scale,
                            ((ry1 - ry0 + 1) as u32) * scale,
                        );
                        rec.transition_image(
                            &self.vram_hi_rtt,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        );
                        self.vram_hi_rtt_layout.set(vk::ImageLayout::GENERAL);
                    } else if uses_rtt && self.hires_mask_dirty.get() {
                        if rp_open {
                            rec.end_render_pass();
                            rp_open = false;
                            bound_pipe = vk::Pipeline::null();
                            cur_stp_filter = u32::MAX;
                            cur_scissor = [-1; 4];
                        }
                        self.upload_hires_mask_if_dirty(rec);
                    }

                    for idx in run_start..run_start + run_count {
                        let run = self.hw_runs[idx];
                        let pipe = hw_run_pipes[idx];
                        if pipe == vk::Pipeline::null() {
                            continue;
                        }
                        if run.check_mask && !stencil_synced {
                            if rp_open {
                                rec.end_render_pass();
                                rp_open = false;
                                bound_pipe = vk::Pipeline::null();
                                cur_stp_filter = u32::MAX;
                                cur_scissor = [-1; 4];
                            }
                            if let Some(mp) = self.mask_init_pipe.as_ref() {
                                self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
                                let clear = [vk::ClearValue {
                                    depth_stencil: vk::ClearDepthStencilValue {
                                        depth: 0.0,
                                        stencil: 0,
                                    },
                                }];
                                rec.begin_render_pass(
                                    mp.render_pass,
                                    self.fb_mask_init,
                                    hi_w,
                                    hi_h,
                                    &clear,
                                );
                                rec.bind_graphics(mp.pipeline, mp.layout, self.ds_mask_init, &[]);
                                rec.set_viewport_scissor(hi_w, hi_h, 0, 0, hi_w, hi_h);
                                rec.draw(3, 0);
                                rec.end_render_pass();
                                stencil_synced = true;
                            }
                        }

                        if !rp_open {
                            self.ensure_vram_hi_layout(
                                rec,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            );
                            rec.begin_render_pass(hp.render_pass, self.fb_hw, hi_w, hi_h, &[]);
                            rec.bind_vertex_buffer(&slot.hw_vert_buf);
                            rec.set_viewport_scissor(hi_w, hi_h, 0, 0, hi_w, hi_h);
                            cur_scissor = [0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32];
                            bound_pipe = vk::Pipeline::null();
                            cur_stp_filter = u32::MAX;
                            rp_open = true;
                        }

                        if pipe != bound_pipe {
                            let push = [scale, filter_mode, anisotropy, color_mode, run.stp_filter];
                            rec.bind_graphics(pipe, hp.layout, slot.ds_raster_hw, &push);
                            bound_pipe = pipe;
                            cur_stp_filter = run.stp_filter;
                        } else if run.stp_filter != cur_stp_filter {
                            let push = [scale, filter_mode, anisotropy, color_mode, run.stp_filter];
                            rec.push_fragment_constants(hp.layout, &push);
                            cur_stp_filter = run.stp_filter;
                        }

                        if run.scissor_1x != cur_scissor {
                            let s = scale as i32;
                            let sc_x = run.scissor_1x[0] * s;
                            let sc_y = run.scissor_1x[1] * s;
                            let sc_w =
                                ((run.scissor_1x[2] - run.scissor_1x[0] + 1) * s).max(1) as u32;
                            let sc_h =
                                ((run.scissor_1x[3] - run.scissor_1x[1] + 1) * s).max(1) as u32;
                            rec.set_scissor(sc_x, sc_y, sc_w, sc_h);
                            cur_scissor = run.scissor_1x;
                        }

                        rec.draw(run.vertex_count, run.first_vertex);
                        if run.invalidates_stencil {
                            stencil_synced = false;
                        }
                    }
                }
                QueuedOp::DrawBatch { offset, count, min_x, min_y, max_x, max_y } => {
                    if rp_open {
                        rec.end_render_pass();
                        rp_open = false;
                    }
                    if i > 0 {
                        rec.full_barrier();
                    }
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
                        self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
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
                    stencil_synced = false;
                }
                QueuedOp::CpuUpload { dst_x, dst_y, w, h, flags, half_offset } => {
                    if rp_open {
                        rec.end_render_pass();
                        rp_open = false;
                        bound_pipe = vk::Pipeline::null();
                        cur_stp_filter = u32::MAX;
                        cur_scissor = [-1; 4];
                    }
                    if use_hi {
                        self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
                    }
                    if i > 0 {
                        rec.full_barrier();
                    }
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
                    rec.full_barrier();
                    stencil_synced = false;
                }
                QueuedOp::VramCopy { src_x, src_y, dst_x, dst_y, w, h, flags, serial } => {
                    if rp_open {
                        rec.end_render_pass();
                        rp_open = false;
                        bound_pipe = vk::Pipeline::null();
                        cur_stp_filter = u32::MAX;
                        cur_scissor = [-1; 4];
                    }
                    if use_hi {
                        self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
                    }
                    if i > 0 {
                        rec.full_barrier();
                    }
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
                    rec.full_barrier();
                    stencil_synced = false;
                }
            }
        }
        if rp_open {
            rec.end_render_pass();
        }
    }

    #[inline]
    fn clear_queued_ops(&mut self) {
        self.prim_count = 0;
        self.hw_vert_count = 0;
        self.hw_meta_count = 0;
        self.hw_runs.clear();
        self.upload_halfs_used = 0;
        self.ops.clear();
        self.cur_batch_written.clear();
        self.cur_batch_read.clear();
    }

    #[inline]
    fn ops_have_draws(&self) -> bool {
        self.ops
            .iter()
            .any(|op| matches!(op, QueuedOp::DrawBatch { .. } | QueuedOp::HwDrawBatch { .. }))
    }

    /// Submit queued ops on the active frame slot asynchronously (when mid-frame staging fills up),
    /// then advance to the next frame slot.
    fn flush_queued_ops_async(&mut self) {
        if self.ops.is_empty() {
            return;
        }
        self.ensure_cur_slot_ready();
        let hw_pipes = self.prepare_hw_pipelines();
        let had_draws = self.ops_have_draws();
        let slot_idx = self.cur_frame;
        let slot = &self.frames[slot_idx];
        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, false, |rec| {
            self.record_queued_ops(rec, slot, &hw_pipes);
        });
        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && had_draws {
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
        let hw_pipes = self.prepare_hw_pipelines();
        let had_draws = self.ops_have_draws();
        let slot_idx = self.cur_frame;
        let slot = &self.frames[slot_idx];
        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, true, |rec| {
            self.record_queued_ops(rec, slot, &hw_pipes);
        });
        self.frames[slot_idx].in_flight = false;
        if self.vram_hi_active && had_draws {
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

    fn prepare_post_pass(&mut self, info: DisplayInfo) -> PostPassPlan {
        let (out_w, out_h, downsample) = self.display_dimensions(info);
        let needed_bytes = u64::from(out_w) * u64::from(out_h) * 4;
        self.ensure_display_capacity(needed_bytes);
        let eff_scale = if downsample { 1 } else { self.vram_hi_scale.max(1) };

        let do_deint = if self.config.deinterlace == PostDeinterlaceMode::Off || info.disabled {
            if !info.is_interlaced_480i() {
                self.deint_has_history = false;
                self.deint_has_prev = false;
            }
            false
        } else if !info.is_interlaced_480i() {
            self.deint_has_history = false;
            self.deint_has_prev = false;
            false
        } else {
            (out_h / eff_scale) >= 2
        };

        let do_fxaa = self.config.fxaa && !info.disabled;
        let do_ntsc = self.config.ntsc != PostNtscMode::Off && !info.disabled;
        let n_stages = usize::from(do_deint) + usize::from(do_fxaa) + usize::from(do_ntsc);
        if n_stages >= 2 {
            self.ensure_post_tmp_b(needed_bytes);
        }

        let mut deint_seed_only = false;
        if do_deint {
            match self.config.deinterlace {
                PostDeinterlaceMode::Off | PostDeinterlaceMode::Bob => {}
                PostDeinterlaceMode::Weave => {
                    self.ensure_deint_buffers(needed_bytes, false);
                    let dims_match =
                        self.deint_has_history && self.deint_dims == (out_w, out_h, eff_scale);
                    deint_seed_only = !dims_match;
                }
                PostDeinterlaceMode::Adaptive => {
                    self.ensure_deint_buffers(needed_bytes, true);
                    let dims_match = self.deint_has_history
                        && self.deint_has_prev
                        && self.deint_dims == (out_w, out_h, eff_scale);
                    deint_seed_only = !dims_match;
                }
            }
        }

        PostPassPlan {
            out_w,
            out_h,
            downsample,
            eff_scale,
            do_deint,
            deint_seed_only,
            do_fxaa,
            do_ntsc,
            ntsc_phase: self.ntsc_frame_phase,
        }
    }

    fn finish_post_pass(&mut self, plan: PostPassPlan) {
        if plan.do_deint && plan.deint_seed_only {
            self.deint_dims = (plan.out_w, plan.out_h, plan.eff_scale);
            self.deint_has_history = true;
            self.deint_has_prev = self.config.deinterlace == PostDeinterlaceMode::Adaptive;
        }
        if plan.do_ntsc && self.config.ntsc == PostNtscMode::Composite {
            self.ntsc_frame_phase = self.ntsc_frame_phase.wrapping_add(1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_display_pass(
        &self,
        rec: &CmdRecorder<'_>,
        info: DisplayInfo,
        plan: PostPassPlan,
        dst_handle: vk::Buffer,
        display_set: vk::DescriptorSet,
        post2_set: vk::DescriptorSet,
        deint_set: vk::DescriptorSet,
    ) {
        if self.vram_hi_active {
            self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
        }
        let scale = self.vram_hi_scale;
        let flags = u32::from(info.disabled)
            | (u32::from(info.rgb24) << 1)
            | (u32::from(plan.downsample) << 2)
            | (u32::from(self.vram_hi_active) << 3);
        let disp_push = [
            u32::from(info.vram_x),
            u32::from(info.vram_y),
            info.width as u32,
            info.height as u32,
            scale,
            flags,
            plan.out_w,
        ];
        let gx16 = plan.out_w.div_ceil(16);
        let gy16 = plan.out_h.div_ceil(16);
        let n_stages = u32::from(plan.do_deint) + u32::from(plan.do_fxaa) + u32::from(plan.do_ntsc);

        if n_stages == 0 {
            rec.dispatch(&self.pipe_display, display_set, &disp_push, gx16, gy16, 1);
            return;
        }

        // Route display output into ping-pong buffer so the final active stage always reads `post_tmp_a`.
        let disp_target = if n_stages == 2 { self.ds_display_to_b } else { self.ds_display_to_a };
        rec.dispatch(&self.pipe_display, disp_target, &disp_push, gx16, gy16, 1);
        rec.compute_barrier();

        if plan.do_deint {
            let (in_handle, out_handle, ds_deint) = match n_stages {
                1 => (self.post_tmp_a.handle, dst_handle, deint_set),
                2 => (self.post_tmp_b.handle, self.post_tmp_a.handle, self.ds_deint_b_to_a),
                _ => (self.post_tmp_a.handle, self.post_tmp_b.handle, self.ds_deint_a_to_b),
            };
            if plan.deint_seed_only {
                let frame_bytes = u64::from(plan.out_w) * u64::from(plan.out_h) * 4;
                rec.full_barrier();
                rec.copy_buffer_handles(in_handle, self.deint_hist.handle, frame_bytes);
                if self.config.deinterlace == PostDeinterlaceMode::Adaptive {
                    rec.copy_buffer_handles(in_handle, self.deint_prev.handle, frame_bytes);
                }
                rec.copy_buffer_handles(in_handle, out_handle, frame_bytes);
                rec.full_barrier();
            } else {
                let parity = u32::from(info.interlace_field);
                let num_lines = plan.out_h / plan.eff_scale;
                match self.config.deinterlace {
                    PostDeinterlaceMode::Off => {}
                    PostDeinterlaceMode::Bob => {
                        let push = [plan.out_w, plan.out_h, plan.eff_scale, parity, 0, num_lines];
                        rec.dispatch(&self.pipe_deinterlace, ds_deint, &push, gx16, gy16, 1);
                    }
                    PostDeinterlaceMode::Weave => {
                        let push = [plan.out_w, plan.out_h, plan.eff_scale, parity, 1, num_lines];
                        rec.dispatch(&self.pipe_deinterlace, ds_deint, &push, gx16, gy16, 1);
                    }
                    PostDeinterlaceMode::Adaptive => {
                        let push1 = [plan.out_w, plan.out_h, plan.eff_scale, parity, 2, num_lines];
                        rec.dispatch(&self.pipe_deinterlace, ds_deint, &push1, gx16, gy16, 1);
                        rec.compute_barrier();
                        let push2 = [plan.out_w, plan.out_h, plan.eff_scale, parity, 3, num_lines];
                        rec.dispatch(&self.pipe_deinterlace, ds_deint, &push2, gx16, gy16, 1);
                    }
                }
                if n_stages > 1 {
                    rec.compute_barrier();
                }
            }
        }

        if plan.do_fxaa {
            let ds_fxaa = if plan.do_ntsc { self.ds_post2_b_to_a } else { post2_set };
            let fxaa_push = [plan.out_w, plan.out_h, plan.out_w, plan.out_w];
            rec.dispatch(&self.pipe_fxaa, ds_fxaa, &fxaa_push, gx16, gy16, 1);
            if plan.do_ntsc {
                rec.compute_barrier();
            }
        }

        if plan.do_ntsc {
            let ntsc_push =
                [plan.out_w, plan.out_h, plan.out_w, self.config.ntsc as u32, plan.ntsc_phase];
            rec.dispatch(
                &self.pipe_ntsc,
                post2_set,
                &ntsc_push,
                plan.out_w.div_ceil(128),
                plan.out_h,
                1,
            );
        }
    }

    /// Render the active display region directly into a zero-copy shared Unix GPU buffer
    /// asynchronously (no CPU fence wait; OpenGL synchronizes via `ready_sem` on the GPU).
    ///
    /// # Errors
    /// Returns an error if external-memory sharing is unavailable or buffer export fails.
    #[cfg(unix)]
    pub fn present_shared(&mut self, info: DisplayInfo) -> Result<SharedPresent, String> {
        let plan = self.prepare_post_pass(info);
        let needed_bytes = u64::from(plan.out_w) * u64::from(plan.out_h) * 4;
        if self.shared.needs_realloc(needed_bytes) {
            self.wait_all_in_flight();
        }
        let new_buffers = self.shared.ensure_capacity(
            &self.vk,
            needed_bytes,
            &self.pipe_display,
            &self.pipe_fxaa,
            &self.pipe_deinterlace,
            &self.vram_1x,
            &self.vram_hi,
            &self.post_tmp_a,
            &self.deint_hist,
            &self.deint_prev,
        )?;

        self.ensure_cur_slot_ready();
        let hw_pipes = self.prepare_hw_pipelines();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops_have_draws();
        let (
            ring_id,
            ring_handle,
            ring_size,
            display_set,
            post2_set,
            deint_set,
            wait_sem,
            signal_sem,
            needs_acquire,
        ) = self.shared.next_slot();

        let slot = &self.frames[slot_idx];
        // Non-blocking submit (`wait_sync = false`): GPU executes while CPU starts the next frame.
        self.vk.submit_on(slot.cmd_buf, slot.fence, wait_sem, Some(signal_sem), false, |rec| {
            if prev_in_flight {
                rec.full_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot, &hw_pipes);
                rec.full_barrier();
            }
            if needs_acquire {
                rec.acquire_from_external(ring_handle, ring_size);
            }
            self.record_display_pass(
                rec,
                info,
                plan,
                ring_handle,
                display_set,
                post2_set,
                deint_set,
            );
            if had_draws {
                if self.config.pgxp_depth_buffer && self.use_hw_raster() {
                    self.clear_hw_depth_buffer(rec);
                } else if self.depth_hi_scale > 1 {
                    rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
                }
            }
            rec.release_to_external(ring_handle, ring_size);
        })?;

        self.finish_post_pass(plan);
        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
        self.cur_frame = (self.cur_frame + 1) % FRAMES_IN_FLIGHT;

        Ok(SharedPresent {
            new_buffers,
            frame: SharedFrame {
                id: ring_id,
                size: (plan.out_w, plan.out_h),
                offset: 0,
                stride: plan.out_w * 4,
            },
        })
    }

    /// Whether the system can show this GPU's pictures from where they are (Android and macOS).
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub fn shows_pictures(&self) -> bool {
        self.pictures.is_some()
    }

    /// Renders the display into a picture that the system shows from where it is. `part` says what
    /// is shown of a picture of a size: its corner and its size. It is `None` while all are shown or
    /// wait to be, and nothing is drawn then.
    ///
    /// # Errors
    /// The GPU shares no pictures, or failed.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pub fn present_picture(
        &mut self,
        info: DisplayInfo,
        part: impl FnOnce((u32, u32)) -> ((u32, u32), (u32, u32)),
    ) -> Result<Option<forge_gpu_picture::Frame>, String> {
        let (out_w, out_h, _) = self.display_dimensions(info);
        let ((left, top), size) = part((out_w, out_h));
        let mut ring = self.pictures.take().ok_or("the GPU shares no pictures")?;
        let frame = match ring.begin(size) {
            Ok(Some(target)) => {
                let offset = (u64::from(top) * u64::from(out_w) + u64::from(left)) * 4;
                self.present_into(info, &ring, &target, offset)
                    .and_then(|()| ring.finish(target))
                    .map(Some)
            }
            Ok(None) => Ok(None),
            Err(e) => Err(e),
        };
        self.pictures = Some(ring);
        frame
    }

    #[cfg(any(target_os = "android", target_os = "macos"))]
    fn present_into(
        &mut self,
        info: DisplayInfo,
        ring: &forge_gpu_picture::Ring,
        target: &forge_gpu_picture::Target,
        offset: u64,
    ) -> Result<(), String> {
        let plan = self.prepare_post_pass(info);
        self.ensure_cur_slot_ready();
        let hw_pipes = self.prepare_hw_pipelines();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops_have_draws();
        let out = self.display_out.handle;
        let slot = &self.frames[slot_idx];
        self.vk.submit_on(slot.cmd_buf, slot.fence, target.wait, target.signal, false, |rec| {
            if prev_in_flight {
                rec.full_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot, &hw_pipes);
                rec.full_barrier();
            }
            let sets = (self.ds_display, self.ds_post2_a_to_out, self.ds_deint_a_to_out);
            self.record_display_pass(rec, info, plan, out, sets.0, sets.1, sets.2);
            rec.full_barrier();
            rec.copy_to_picture(ring, target, out, offset, plan.out_w);
            if had_draws {
                if self.config.pgxp_depth_buffer && self.use_hw_raster() {
                    self.clear_hw_depth_buffer(rec);
                } else if self.depth_hi_scale > 1 {
                    rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
                }
            }
        })?;

        self.finish_post_pass(plan);
        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
        self.cur_frame = (self.cur_frame + 1) % FRAMES_IN_FLIGHT;
        // The compositor waits for Android's fence. An `IOSurface` has none.
        #[cfg(target_os = "macos")]
        {
            self.vk.wait_fence(self.frames[slot_idx].fence)?;
            self.frames[slot_idx].in_flight = false;
        }
        Ok(())
    }

    /// Render the active display region directly into a linear 256-byte-stride Linux DMA-BUF
    /// for zero-copy headless streaming hosts (VA-API / NVENC), waiting for GPU completion.
    ///
    /// # Errors
    /// Returns an error if DMA-BUF export is unavailable or buffer allocation/submission fails.
    #[cfg(unix)]
    pub fn present_dmabuf(
        &mut self,
        info: DisplayInfo,
        mut wait_slot: impl FnMut(u64),
    ) -> Result<Option<DmabufFrame>, String> {
        let plan = self.prepare_post_pass(info);
        let row_bytes = u64::from(plan.out_w) * 4;
        let stride = plan.out_w.next_multiple_of(64) * 4;
        let dmabuf_bytes = u64::from(stride) * u64::from(plan.out_h);
        if self.dmabuf.needs_realloc(dmabuf_bytes) {
            self.wait_all_in_flight();
            wait_slot(0);
            self.dmabuf.ensure_capacity(
                &self.vk,
                dmabuf_bytes,
                &self.pipe_display,
                &self.pipe_fxaa,
                &self.pipe_deinterlace,
                &self.vram_1x,
                &self.vram_hi,
                &self.post_tmp_a,
                &self.deint_hist,
                &self.deint_prev,
            )?;
        }

        let prev = self.dmabuf.take_started();
        let write_id = self.dmabuf.next_slot_id();
        wait_slot(write_id);
        let (ring_idx, id, dmabuf_handle, dmabuf_size, display_set, post2_set, deint_set) =
            self.dmabuf.next_slot();

        self.ensure_cur_slot_ready();
        let hw_pipes = self.prepare_hw_pipelines();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops_have_draws();
        let direct = u64::from(stride) == row_bytes;

        let slot = &self.frames[slot_idx];
        self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, false, |rec| {
            if prev_in_flight {
                rec.full_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot, &hw_pipes);
                rec.full_barrier();
            }
            if direct {
                self.record_display_pass(
                    rec,
                    info,
                    plan,
                    dmabuf_handle,
                    display_set,
                    post2_set,
                    deint_set,
                );
            } else {
                self.record_display_pass(
                    rec,
                    info,
                    plan,
                    self.display_out.handle,
                    self.ds_display,
                    self.ds_post2_a_to_out,
                    self.ds_deint_a_to_out,
                );
                rec.full_barrier();
                rec.copy_buffer_strided(
                    self.display_out.handle,
                    dmabuf_handle,
                    row_bytes,
                    u64::from(stride),
                    plan.out_h,
                );
            }
            if had_draws {
                if self.config.pgxp_depth_buffer && self.use_hw_raster() {
                    self.clear_hw_depth_buffer(rec);
                } else if self.depth_hi_scale > 1 {
                    rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
                }
            }
            rec.release_to_external(dmabuf_handle, dmabuf_size);
        })?;

        self.finish_post_pass(plan);
        self.frames[slot_idx].in_flight = true;
        if self.vram_hi_active && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();
        self.cur_frame = (self.cur_frame + 1) % FRAMES_IN_FLIGHT;

        self.dmabuf.set_started(share::StartedDmabuf {
            ring_idx,
            frame_idx: slot_idx,
            id,
            size: (plan.out_w, plan.out_h),
            stride,
        });

        let Some(prev) = prev else {
            return Ok(None);
        };
        if self.frames[prev.frame_idx].in_flight {
            let _ = self.vk.wait_fence(self.frames[prev.frame_idx].fence);
            self.frames[prev.frame_idx].in_flight = false;
        }
        let fd = self.dmabuf.fd_at(prev.ring_idx);
        Ok(Some(DmabufFrame { id: prev.id, fd, size: prev.size, offset: 0, stride: prev.stride }))
    }

    fn push_hw_cmd(&mut self, cmd: GpuDrawCmd) {
        if (self.hw_vert_count as usize) + 24 > self.hw_vert_cap
            || (self.hw_meta_count as usize) + 1 > self.prim_cap
        {
            self.flush_queued_ops_async();
        }
        self.ensure_cur_slot_ready();

        let first_vert = self.hw_vert_count;
        let meta_idx = self.hw_meta_count;
        let vert_off = (first_vert as usize) * HW_VERTEX_BYTES;
        let meta_off = (meta_idx as usize) * HW_META_BYTES;
        let scale = self.vram_hi_scale;
        let pgxp_persp = self.config.pgxp_perspective;
        let pgxp_depth = self.config.pgxp_depth_buffer;

        let slot = &mut self.frames[self.cur_frame];
        let verts_mapped = slot.hw_vert_buf.mapped_mut();
        let metas_mapped = slot.hw_meta_buf.mapped_mut();
        let Some(meta) = pack_hw_draw_cmd_into(
            &cmd,
            &mut verts_mapped[vert_off..],
            &mut metas_mapped[meta_off..],
            meta_idx,
            scale,
            pgxp_persp,
            pgxp_depth,
        ) else {
            return;
        };

        let uses_rtt = meta.is_15bpp_tex && self.hires_tiles_cpu.intersects(meta.src_tiles);
        if uses_rtt {
            self.ensure_vram_hi_rtt();
        }

        // Re-check after potential RTT resize flush: if `ensure_vram_hi_rtt` flushed, re-pack at 0.
        let (first_vert, meta_idx) = if self.hw_vert_count != first_vert {
            self.ensure_cur_slot_ready();
            let fv = self.hw_vert_count;
            let mi = self.hw_meta_count;
            let slot2 = &mut self.frames[self.cur_frame];
            let _ = pack_hw_draw_cmd_into(
                &cmd,
                &mut slot2.hw_vert_buf.mapped_mut()[(fv as usize) * HW_VERTEX_BYTES..],
                &mut slot2.hw_meta_buf.mapped_mut()[(mi as usize) * HW_META_BYTES..],
                mi,
                scale,
                pgxp_persp,
                pgxp_depth,
            );
            (fv, mi)
        } else {
            (first_vert, meta_idx)
        };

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

        self.hw_vert_count = first_vert + meta.vertex_count;
        self.hw_meta_count = meta_idx + meta.meta_count;
        self.hires_mask_set_rect(meta.min_x, meta.min_y, meta.max_x, meta.max_y);
        self.hires_tiles_cpu.union_with(meta.dst_tiles);
        union_rect_1x(&mut self.rtt_dirty_rect, meta.min_x, meta.min_y, meta.max_x, meta.max_y);

        let depth_opaque = if meta.is_quick_fill && pgxp_depth {
            3u8
        } else if pgxp_depth && meta.is_pgxp_depth {
            1u8
        } else {
            0u8
        };
        let depth_trans = if pgxp_depth && meta.is_pgxp_depth { 2u8 } else { 0u8 };

        let mut runs_buf: [HwDrawRun; 2] = [HwDrawRun {
            first_vertex: first_vert,
            vertex_count: meta.vertex_count,
            scissor_1x: meta.scissor_1x,
            key: HwPipelineKey { blend: 0, depth: 0, stencil: 0 },
            stp_filter: 0,
            check_mask: meta.check_mask,
            invalidates_stencil: false,
        }; 2];
        let run_cnt: usize = if meta.textured && meta.semi_trans {
            // Textured semi-transparent: pass 1 draws opaque STP==0 texels, pass 2 blends STP==1.
            let st1 = if meta.check_mask { if meta.set_mask { 2 } else { 1 } } else { 0 };
            let st2 = if meta.check_mask { 2 } else { 0 };
            runs_buf[0] = HwDrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: HwPipelineKey { blend: 0, depth: depth_opaque, stencil: st1 },
                stp_filter: 1,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            runs_buf[1] = HwDrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: HwPipelineKey { blend: meta.blend_mode + 1, depth: depth_trans, stencil: st2 },
                stp_filter: 2,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            2
        } else if meta.textured && meta.check_mask && !meta.set_mask {
            // Textured opaque with check_mask and !set_mask: split STP==0 (KEEP) vs STP==1 (INC)
            // so hardware stencil stays exact across consecutive check_mask draws.
            runs_buf[0] = HwDrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: HwPipelineKey { blend: 0, depth: depth_opaque, stencil: 1 },
                stp_filter: 1,
                check_mask: true,
                invalidates_stencil: false,
            };
            runs_buf[1] = HwDrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: HwPipelineKey { blend: 0, depth: depth_opaque, stencil: 2 },
                stp_filter: 2,
                check_mask: true,
                invalidates_stencil: false,
            };
            2
        } else {
            let blend = if meta.semi_trans { meta.blend_mode + 1 } else { 0 };
            let depth = if meta.semi_trans { depth_trans } else { depth_opaque };
            let stencil = if meta.check_mask { if meta.set_mask { 2 } else { 1 } } else { 0 };
            runs_buf[0] = HwDrawRun {
                first_vertex: first_vert,
                vertex_count: meta.vertex_count,
                scissor_1x: meta.scissor_1x,
                key: HwPipelineKey { blend, depth, stencil },
                stp_filter: 0,
                check_mask: meta.check_mask,
                invalidates_stencil: !meta.check_mask,
            };
            1
        };

        if rtt_copy_rect.is_some() {
            let run_start = self.hw_runs.len();
            self.hw_runs.extend_from_slice(&runs_buf[..run_cnt]);
            self.ops.push(QueuedOp::HwDrawBatch {
                run_start,
                run_count: run_cnt,
                rtt_copy_rect,
                uses_rtt: true,
            });
            return;
        }

        // Coalesce consecutive single-pass runs sharing identical pipeline state + scissor into
        // one big `vkCmdDraw`!
        if run_cnt == 1
            && let Some(QueuedOp::HwDrawBatch {
                run_start,
                run_count,
                uses_rtt: batch_uses_rtt,
                ..
            }) = self.ops.last_mut()
            && *run_count > 0
        {
            *batch_uses_rtt |= uses_rtt;
            let last_idx = *run_start + *run_count - 1;
            let last = &mut self.hw_runs[last_idx];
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
            self.hw_runs.push(r);
            *run_count += 1;
            return;
        }

        if let Some(QueuedOp::HwDrawBatch { run_count, uses_rtt: batch_uses_rtt, .. }) =
            self.ops.last_mut()
        {
            *batch_uses_rtt |= uses_rtt;
            self.hw_runs.extend_from_slice(&runs_buf[..run_cnt]);
            *run_count += run_cnt;
        } else {
            let run_start = self.hw_runs.len();
            self.hw_runs.extend_from_slice(&runs_buf[..run_cnt]);
            self.ops.push(QueuedOp::HwDrawBatch {
                run_start,
                run_count: run_cnt,
                rtt_copy_rect: None,
                uses_rtt,
            });
        }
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
            if self.use_hw_raster() {
                self.hires_mask_copy_wrapping(
                    usize::from(src_x),
                    usize::from(src_y),
                    usize::from(dst_x),
                    usize::from(dst_y),
                    usize::from(w),
                    usize::from(h),
                );
                union_wrapping_rect_1x(
                    &mut self.rtt_dirty_rect,
                    usize::from(dst_x),
                    usize::from(dst_y),
                    usize::from(w),
                    usize::from(h),
                );
                let mut src_t = TileMask::default();
                src_t.set_wrapping_rect(
                    usize::from(src_x),
                    usize::from(src_y),
                    usize::from(w),
                    usize::from(h),
                );
                if self.hires_tiles_cpu.intersects(src_t) {
                    self.hires_tiles_cpu.set_wrapping_rect(
                        usize::from(dst_x),
                        usize::from(dst_y),
                        usize::from(w),
                        usize::from(h),
                    );
                }
            }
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

        if self.use_hw_raster() {
            self.push_hw_cmd(cmd);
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
        if self.use_hw_raster() {
            self.hires_mask_clear_wrapping(
                usize::from(dst_x),
                usize::from(dst_y),
                usize::from(w),
                usize::from(h),
            );
            union_wrapping_rect_1x(
                &mut self.rtt_dirty_rect,
                usize::from(dst_x),
                usize::from(dst_y),
                usize::from(w),
                usize::from(h),
            );
        }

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
        self.hires_mask_cpu = [0; 256];
        self.hires_tiles_cpu.clear();
        self.hires_mask_dirty.set(false);
        self.rtt_dirty_rect = Some([0, 0, (VRAM_WIDTH - 1) as i32, (VRAM_HEIGHT - 1) as i32]);
        let _ = self.vk.submit_sync(None, None, |rec| {
            rec.copy_buffer(&self.vram_staging, 0, &self.vram_1x, 0, VRAM_1X_BYTES);
            if use_hi {
                rec.full_barrier();
                self.ensure_vram_hi_layout(rec, vk::ImageLayout::GENERAL);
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
            if self.use_hw_raster() {
                self.clear_hw_depth_buffer(rec);
            } else if self.depth_hi_scale > 1 {
                rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
            }
        });
        self.hires_dirty = false;
        self.deint_has_history = false;
        self.deint_has_prev = false;
        self.ntsc_frame_phase = 0;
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
        let clamped_scale = config.scale.clamp(1, self.max_scale());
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
        let depth_toggled_on = config.pgxp_depth_buffer && !self.config.pgxp_depth_buffer;
        if config.deinterlace != self.config.deinterlace {
            self.deint_has_history = false;
            self.deint_has_prev = false;
        }
        if config.ntsc == PostNtscMode::Off && self.config.ntsc != PostNtscMode::Off {
            self.ntsc_frame_phase = 0;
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
            ntsc: config.ntsc,
            deinterlace: config.deinterlace,
        };
        let need_hi = clamped_scale > 1 || config.color_precision == ColorPrecision::TrueColor24Bit;
        self.ensure_vram_hi(clamped_scale, need_hi);
        self.config.scale = self.vram_hi_scale;
        self.ensure_depth_hi_buffer();
        if depth_toggled_on && self.use_hw_raster() {
            self.flush_queued_ops_sync();
            self.wait_all_in_flight();
            let _ = self.vk.submit_sync(None, None, |rec| {
                self.clear_hw_depth_buffer(rec);
            });
        }
    }

    fn config(&self) -> RenderConfig {
        self.config
    }

    fn output_resolution(&self, info: DisplayInfo) -> (usize, usize) {
        let (w, h, _) = self.display_dimensions(info);
        (w as usize, h as usize)
    }

    fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize) {
        let plan = self.prepare_post_pass(info);
        let out_w = plan.out_w as usize;
        let out_h = plan.out_h as usize;
        let needed = out_w * out_h * 4;

        self.ensure_cur_slot_ready();
        let hw_pipes = self.prepare_hw_pipelines();
        let slot_idx = self.cur_frame;
        let prev_in_flight = self.frames[(slot_idx + 1) % FRAMES_IN_FLIGHT].in_flight;
        let has_ops = !self.ops.is_empty();
        let had_draws = self.ops_have_draws();
        let slot = &self.frames[slot_idx];

        let _ = self.vk.submit_on(slot.cmd_buf, slot.fence, None, None, true, |rec| {
            if prev_in_flight {
                rec.full_barrier();
            }
            if has_ops {
                self.record_queued_ops(rec, slot, &hw_pipes);
                rec.full_barrier();
            }
            self.record_display_pass(
                rec,
                info,
                plan,
                self.display_out.handle,
                self.ds_display,
                self.ds_post2_a_to_out,
                self.ds_deint_a_to_out,
            );
            if had_draws {
                if self.config.pgxp_depth_buffer && self.use_hw_raster() {
                    self.clear_hw_depth_buffer(rec);
                } else if self.depth_hi_scale > 1 {
                    rec.fill_buffer(&self.depth_hi, 0, self.depth_hi.size, DEPTH_CLEAR_BITS);
                }
            }
        });

        self.finish_post_pass(plan);
        self.frames[slot_idx].in_flight = false;
        if self.vram_hi_active && had_draws {
            self.hires_dirty = true;
        }
        self.clear_queued_ops();

        let src = self.display_out.mapped();
        out[..needed].copy_from_slice(&src[..needed]);
        (out_w, out_h)
    }

    fn reset_postprocess_history(&mut self) {
        self.deint_has_history = false;
        self.deint_has_prev = false;
        self.ntsc_frame_phase = 0;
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
        #[cfg(unix)]
        self.dmabuf.destroy_all(&self.vk);
        #[cfg(any(target_os = "android", target_os = "macos"))]
        if let Some(ring) = &mut self.pictures {
            ring.destroy();
        }

        if self.fb_hw != vk::Framebuffer::null() {
            self.vk.destroy_framebuffer(self.fb_hw);
        }
        if self.fb_mask_init != vk::Framebuffer::null() {
            self.vk.destroy_framebuffer(self.fb_mask_init);
        }
        if let Some(ds) = self.ds_img.take() {
            self.vk.destroy_image_2d(ds);
        }
        let hi_img = core::mem::replace(&mut self.vram_hi, Image2D::null());
        if hi_img.handle != vk::Image::null() {
            self.vk.destroy_image_2d(hi_img);
        }
        let rtt_img = core::mem::replace(&mut self.vram_hi_rtt, Image2D::null());
        if rtt_img.handle != vk::Image::null() {
            self.vk.destroy_image_2d(rtt_img);
        }
        if let Some(hp) = self.hw_pipes.take() {
            self.vk.destroy_hw_graphics_pipelines(hp);
        }
        if let Some(mp) = self.mask_init_pipe.take() {
            self.vk.destroy_mask_init_pipeline(mp);
        }

        for slot in &mut self.frames {
            self.vk.destroy_fence(slot.fence);
            for b in [
                core::mem::replace(&mut slot.prim_buf, Buffer::null()),
                core::mem::replace(&mut slot.bbox_buf, Buffer::null()),
                core::mem::replace(&mut slot.pgxp_buf, Buffer::null()),
                core::mem::replace(&mut slot.hw_vert_buf, Buffer::null()),
                core::mem::replace(&mut slot.hw_meta_buf, Buffer::null()),
                core::mem::replace(&mut slot.upload_buf, Buffer::null()),
            ] {
                if b.handle != vk::Buffer::null() {
                    self.vk.destroy_buffer(b);
                }
            }
        }
        for buf in [
            core::mem::replace(&mut self.vram_1x, Buffer::null()),
            core::mem::replace(&mut self.depth_hi, Buffer::null()),
            core::mem::replace(&mut self.hires_mask, Buffer::null()),
            core::mem::replace(&mut self.vram_staging, Buffer::null()),
            core::mem::replace(&mut self.display_out, Buffer::null()),
            core::mem::replace(&mut self.post_tmp_a, Buffer::null()),
            core::mem::replace(&mut self.post_tmp_b, Buffer::null()),
            core::mem::replace(&mut self.deint_hist, Buffer::null()),
            core::mem::replace(&mut self.deint_prev, Buffer::null()),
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
            core::mem::replace(&mut self.pipe_ntsc, ComputePipeline::null()),
            core::mem::replace(&mut self.pipe_deinterlace, ComputePipeline::null()),
        ] {
            if pipe.pipeline != vk::Pipeline::null() {
                self.vk.destroy_pipeline(pipe);
            }
        }
    }
}
