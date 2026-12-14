//! Pluggable hardware GPU backend boundary for [`crate::Gpu`].
//!
//! Keeps `crates/ps1-gpu` pure safe Rust (`#![forbid(unsafe_code)]`) with zero
//! dependency on Vulkan or host graphics crates, while allowing native backends
//! (such as `ps1-gpu-vk`) to execute GP0 drawing, blits, upscaling, filtering,
//! and zero-copy presentation directly on the host GPU.

use core::any::Any;

use crate::VRAM_HALFWORD_COUNT;
use crate::raster::{TexParams, Vertex};

/// Texture filtering mode for upscaled hardware rendering (`scale > 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TexFilter {
    /// Exact nearest-neighbor texel lookup.
    #[default]
    Nearest,
    /// Bilinear 2x2 texel interpolation within the active texture page/window.
    Bilinear,
    /// Sprite-safe bilinear 2x2 filtering clamped to each primitive's UV bounds,
    /// respecting transparent (`0x0000`) and STP (`0x8000`) texel boundaries.
    BilinearNoEdgeBleed,
    /// Bilinear filtering on 3D triangles while keeping 2D rectangles/sprites
    /// (`PRIM_RECT`) strictly nearest-neighbor.
    Bilinear3dOnly,
    /// N64-style 3-point barycentric texel interpolation with PS1 transparency handling.
    ThreePoint,
    /// Edge-directed 2x/4x xBR pixel-art texture upscaler clamped inside texture bounds.
    Xbr,
    /// Sharp 4x4 windowed JINC2 (Bessel `J1`) resampling filter with anti-ringing.
    Jinc2,
}

/// High-precision floating-point screen-space vertex provided by an external PGXP extra.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PgxpVert {
    /// Sub-pixel screen-space X coordinate (drawing offset already applied).
    pub x: f32,
    /// Sub-pixel screen-space Y coordinate (drawing offset already applied).
    pub y: f32,
    /// Positive view-space Z depth for perspective-correct interpolation and depth testing.
    pub z: f32,
    /// `true` when this vertex carries valid high-precision coordinates.
    pub valid: bool,
}

impl TexFilter {
    /// Numeric shader `filter_mode` code (`0` = Nearest, `1` = Bilinear,
    /// `2` = BilinearNoEdgeBleed, `3` = Bilinear3dOnly, `4` = ThreePoint,
    /// `5` = Xbr, `6` = Jinc2).
    #[inline]
    pub const fn code(self) -> u32 {
        match self {
            Self::Nearest => 0,
            Self::Bilinear => 1,
            Self::BilinearNoEdgeBleed => 2,
            Self::Bilinear3dOnly => 3,
            Self::ThreePoint => 4,
            Self::Xbr => 5,
            Self::Jinc2 => 6,
        }
    }

    /// Construct a [`TexFilter`] from its numeric shader `filter_mode` code,
    /// falling back to [`TexFilter::Nearest`] for unknown codes.
    #[inline]
    pub const fn from_code(code: u32) -> Self {
        match code {
            1 => Self::Bilinear,
            2 => Self::BilinearNoEdgeBleed,
            3 => Self::Bilinear3dOnly,
            4 => Self::ThreePoint,
            5 => Self::Xbr,
            6 => Self::Jinc2,
            _ => Self::Nearest,
        }
    }
}

/// Presentation downsampling (SSAA) mode for upscaled hardware rendering (`scale > 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayDownsample {
    /// Present at the full internal render scale (`width * scale`, `height * scale`).
    #[default]
    Off,
    /// Always box-average `scale x scale` sub-pixels down to 1x native display resolution.
    Box,
    /// Downsample progressive low-res (`<= 320x288`) frames to 1x SSAA while preserving full
    /// internal scale for interlaced 480i or high-res (`> 320` wide or `> 288` tall) modes.
    Adaptive,
}

impl DisplayDownsample {
    /// Returns `true` when this mode downsamples the active display region to 1x.
    #[inline]
    pub const fn active_for(self, info: DisplayInfo, scale: u32) -> bool {
        if scale <= 1 {
            return false;
        }
        match self {
            Self::Off => false,
            Self::Box => true,
            Self::Adaptive => {
                let interlace_480i = info.interlace && info.vres_480;
                !interlace_480i && info.width <= 320 && info.height <= 288
            }
        }
    }
}

/// Color precision and dithering behavior for rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorPrecision {
    /// Exact PlayStation 15-bit `RGB555` with native 1x 4x4 Bayer dithering.
    #[default]
    Native15Bit = 0,
    /// 15-bit `RGB555` with 4x4 Bayer dithering evaluated at internal upscaled coordinates.
    ScaledDither = 1,
    /// 15-bit `RGB555` with 4x4 Bayer dithering disabled.
    NoDither15Bit = 2,
    /// Full 24-bit `RGB888` Gouraud shading, texture modulation, and 24-bit semi-transparency
    /// blending without 15-bit quantization or dithering.
    TrueColor24Bit = 3,
}

/// Optional GPU-side NTSC / analog video signal post-processing mode.
///
/// Mirrors `forge-extra-ntsc` modes so hardware GPU backends can run NTSC filtering
/// directly on the GPU without breaking zero-copy presentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PostNtscMode {
    /// Disabled (default): zero overhead.
    #[default]
    Off = 0,
    /// Horizontal 25/50/25 tent dither-blending color bleed.
    ColorBleed = 1,
    /// Composite NTSC signal: narrow YIQ chroma low-pass with subcarrier phase crosstalk.
    Composite = 2,
    /// S-Video: full-bandwidth Y with clean YIQ chroma low-pass.
    SVideo = 3,
    /// RGB CRT: gentle `[1, 6, 1] / 8` horizontal beam softening.
    Rgb = 4,
    /// Rec.601 luma monochrome grayscale.
    Monochrome = 5,
}

/// Optional GPU-side 480i deinterlacing mode.
///
/// Mirrors `ps1-deinterlace` post-process modes (`Bob`, `Weave`, `Adaptive`) so hardware GPU
/// backends can deinterlace 480i frames directly on the GPU without host readback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PostDeinterlaceMode {
    /// Disabled (default): zero overhead and zero history buffers allocated.
    #[default]
    Off = 0,
    /// Vertical linear interpolation of active field scanlines.
    Bob = 1,
    /// Combines the current active field with the prior frame's opposite field.
    Weave = 2,
    /// 3-field motion-adaptive deinterlacing (weaves static pixels, bobs moving pixels).
    Adaptive = 3,
}

/// Runtime rendering configuration for an attached [`GpuBackend`] or software rasterizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderConfig {
    /// Internal resolution multiplier (`1..=9`, clamped to the active GPU's maximum supported scale).
    pub scale: u32,
    /// Texture filtering mode applied when `scale > 1`.
    pub filter: TexFilter,
    /// Anisotropic filtering sample count (`1` = off, `2`, `4`, `8`, or `16`) when `scale > 1`.
    pub anisotropy: u32,
    /// Fast Approximate Anti-Aliasing post-process on the presented display output.
    pub fxaa: bool,
    /// Presentation downsampling (SSAA) mode applied when `scale > 1`.
    pub downsample: DisplayDownsample,
    /// Color precision and dithering control (default: exact native 15-bit + 1x dither).
    pub color_precision: ColorPrecision,
    /// Perspective-correct texture UV and Gouraud color interpolation for PGXP triangles.
    pub pgxp_perspective: bool,
    /// Optional PGXP Z-buffer depth testing to resolve Z-fighting on overlapping 3D triangles.
    pub pgxp_depth_buffer: bool,
    /// Optional GPU-side NTSC / analog signal post-processing mode.
    pub ntsc: PostNtscMode,
    /// Optional GPU-side 480i deinterlacing mode (`Bob`, `Weave`, or `Adaptive`).
    pub deinterlace: PostDeinterlaceMode,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            scale: 1,
            filter: TexFilter::Nearest,
            anisotropy: 1,
            fxaa: false,
            downsample: DisplayDownsample::Off,
            color_precision: ColorPrecision::Native15Bit,
            pgxp_perspective: false,
            pgxp_depth_buffer: false,
            ntsc: PostNtscMode::Off,
            deinterlace: PostDeinterlaceMode::Off,
        }
    }
}

/// Snapshot of GP1 display state needed to render the active screen region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayInfo {
    /// `true` when `GP1(03h)` has blanked display output.
    pub disabled: bool,
    /// `true` when `GP1(08h)` selects 24-bit RGB display output instead of 15-bit RGB555.
    pub rgb24: bool,
    /// Display top-left X origin in 1x VRAM halfwords (`GP1(05h)`).
    pub vram_x: u16,
    /// Display top-left Y origin in 1x VRAM scanlines (`GP1(05h)`).
    pub vram_y: u16,
    /// Active 1x display width in pixels.
    pub width: usize,
    /// Active 1x display height in pixels.
    pub height: usize,
    /// `true` when interlaced display mode is enabled (`GP1(08h)` bit 5).
    pub interlace: bool,
    /// `true` when 480-line vertical resolution is selected (`GP1(08h)` bit 2).
    pub vres_480: bool,
    /// Active interlace field parity (`false` = even, `true` = odd).
    pub interlace_field: bool,
}

impl DisplayInfo {
    /// Returns `true` when 480i interlaced display mode is active (`interlace && vres_480`).
    #[inline]
    #[must_use]
    pub const fn is_interlaced_480i(self) -> bool {
        self.interlace && self.vres_480
    }
}

/// Hardware-accurate GP0 draw or VRAM-copy command forwarded to a [`GpuBackend`].
#[derive(Clone, Copy, Debug)]
pub enum GpuDrawCmd {
    /// `GP0(02h)` Quick Rectangle Fill (16-pixel aligned, mask bit ignored).
    QuickFill {
        /// Top-left X origin in 1x VRAM (`0..=1008`, multiple of 16).
        x: u16,
        /// Top-left Y origin in 1x VRAM (`0..=511`).
        y: u16,
        /// Fill width in pixels (multiple of 16, `16..=1024`).
        w: u16,
        /// Fill height in scanlines (`1..=511`).
        h: u16,
        /// Packed 15-bit RGB555 fill halfword (bit 15 always 0).
        color15: u16,
    },
    /// Single triangle (or one half of a quad) with full PS1 rasterizer state.
    Triangle {
        /// Three screen-space vertices (drawing offset already applied).
        v: [Vertex; 3],
        /// Gouraud color interpolation enabled.
        gouraud: bool,
        /// Texture mapping enabled.
        textured: bool,
        /// Raw texture (skip color modulation) enabled.
        raw_tex: bool,
        /// Semi-transparency enabled.
        semi_trans: bool,
        /// `GP0(E1h)` dither enable bit.
        dither: bool,
        /// `GP0(E1h)` semi-transparency mode (`0..=3`, used for untextured polygons).
        semi_trans_mode: u8,
        /// `GP0(E6h)` force bit 15 on written pixels.
        set_mask_bit: bool,
        /// `GP0(E6h)` skip writes where destination bit 15 is already 1.
        check_mask_bit: bool,
        /// Drawing area clip rectangle `[x1, y1, x2, y2]` inclusive.
        draw_area: [i32; 4],
        /// Texture page, CLUT, depth, blend mode, and texture window parameters.
        tex: TexParams,
        /// Optional PGXP high-precision vertices (drawing offset already applied).
        pgxp: Option<[PgxpVert; 3]>,
    },
    /// Line segment (single line or polyline segment).
    Line {
        /// Start vertex (drawing offset already applied).
        v0: Vertex,
        /// End vertex (drawing offset already applied).
        v1: Vertex,
        /// Gouraud color interpolation enabled.
        gouraud: bool,
        /// Semi-transparency enabled.
        semi_trans: bool,
        /// `GP0(E1h)` dither enable bit.
        dither: bool,
        /// `GP0(E1h)` semi-transparency mode (`0..=3`).
        semi_trans_mode: u8,
        /// `GP0(E6h)` force bit 15 on written pixels.
        set_mask_bit: bool,
        /// `GP0(E6h)` skip writes where destination bit 15 is already 1.
        check_mask_bit: bool,
        /// Drawing area clip rectangle `[x1, y1, x2, y2]` inclusive.
        draw_area: [i32; 4],
    },
    /// Axis-aligned rectangle / sprite (`GP0(60h..=7Fh)`).
    Rect {
        /// Top-left X coordinate (drawing offset already applied).
        x0: i32,
        /// Top-left Y coordinate (drawing offset already applied).
        y0: i32,
        /// Width in pixels.
        w: i32,
        /// Height in pixels.
        h: i32,
        /// 8-bit red channel.
        r: u8,
        /// 8-bit green channel.
        g: u8,
        /// 8-bit blue channel.
        b: u8,
        /// Starting U texel coordinate.
        u0: i32,
        /// Starting V texel coordinate.
        v0: i32,
        /// Texture mapping enabled.
        textured: bool,
        /// Raw texture (skip color modulation) enabled.
        raw_tex: bool,
        /// Semi-transparency enabled.
        semi_trans: bool,
        /// `GP0(E1h)` textured-rectangle X flip.
        tex_x_flip: bool,
        /// `GP0(E1h)` textured-rectangle Y flip.
        tex_y_flip: bool,
        /// `GP0(E1h)` semi-transparency mode (`0..=3`).
        semi_trans_mode: u8,
        /// `GP0(E6h)` force bit 15 on written pixels.
        set_mask_bit: bool,
        /// `GP0(E6h)` skip writes where destination bit 15 is already 1.
        check_mask_bit: bool,
        /// Drawing area clip rectangle `[x1, y1, x2, y2]` inclusive.
        draw_area: [i32; 4],
        /// Texture page, CLUT, depth, blend mode, and texture window parameters.
        tex: TexParams,
    },
    /// `GP0(80h..=9Fh)` VRAM-to-VRAM copy with wrapping and mask bits.
    VramCopy {
        /// Source X origin (`0..=1023`).
        src_x: u16,
        /// Source Y origin (`0..=511`).
        src_y: u16,
        /// Destination X origin (`0..=1023`).
        dst_x: u16,
        /// Destination Y origin (`0..=511`).
        dst_y: u16,
        /// Copy width (`1..=1024`).
        w: u16,
        /// Copy height (`1..=512`).
        h: u16,
        /// `GP0(E6h)` force bit 15 on written pixels.
        set_mask_bit: bool,
        /// `GP0(E6h)` skip writes where destination bit 15 is already 1.
        check_mask_bit: bool,
    },
}

/// External hardware GPU backend attached to [`crate::Gpu`].
///
/// When attached, [`crate::Gpu`] forwards drawing commands, VRAM copies, and
/// `GP0(A0h)` uploads to this backend instead of running the 1x CPU software
/// rasterizer, and calls [`GpuBackend::sync_vram_to_cpu`] only when canonical
/// 1x VRAM is needed (`GP0(C0h)` VRAM-to-CPU reads, savestates, or detachment).
pub trait GpuBackend: Send {
    /// Queue a GP0 draw or VRAM-copy command.
    fn push_cmd(&mut self, cmd: GpuDrawCmd);

    /// Upload a `GP0(A0h)` rectangular region of little-endian 16-bit halfwords
    /// (`bytes.len() == w * h * 2`, row-major, wrapping at 1024x512).
    #[allow(clippy::too_many_arguments)]
    fn upload_rect_bytes(
        &mut self,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        set_mask_bit: bool,
        check_mask_bit: bool,
        bytes: &[u8],
    );

    /// Replace the backend's entire 1 MiB 1x VRAM image (on attach, `reset`, or `load_state`).
    fn upload_full_vram(&mut self, vram: &[u16; VRAM_HALFWORD_COUNT]);

    /// Flush all pending GPU work and synchronize canonical 1x VRAM back into `vram`.
    fn sync_vram_to_cpu(&mut self, vram: &mut [u16; VRAM_HALFWORD_COUNT]);

    /// Update runtime rendering configuration (scale, filter, anisotropy, FXAA, downsampling).
    fn set_config(&mut self, config: RenderConfig);

    /// Current runtime rendering configuration.
    fn config(&self) -> RenderConfig;

    /// Output display dimensions `(width, height)` in pixels, accounting for internal scale
    /// and active display downsampling.
    fn output_resolution(&self, info: DisplayInfo) -> (usize, usize) {
        let cfg = self.config();
        let scale = cfg.scale.max(1);
        if cfg.downsample.active_for(info, scale) {
            (info.width, info.height)
        } else {
            let s = scale as usize;
            (info.width * s, info.height * s)
        }
    }

    /// Render the active display region into a caller-provided `RGBA8888` slice of length
    /// at least `out_w * out_h * 4`, returning `(out_w, out_h)`.
    fn read_display_rgba_into(&mut self, info: DisplayInfo, out: &mut [u8]) -> (usize, usize);

    /// Reset temporal post-processing state (such as 480i deinterlacing field history and NTSC
    /// subcarrier phase) on console reset or savestate load.
    fn reset_postprocess_history(&mut self) {}

    /// Downcast hook for host apps (for example, zero-copy Vulkan external-memory presentation).
    fn as_any_mut(&mut self) -> &mut dyn Any;
}
