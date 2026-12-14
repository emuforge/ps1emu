# Graphics Processing Unit (`ps1-gpu`)

The PlayStation GPU (v2 `CXD8561Q` behavior) manages 1 MiB of VRAM (`1024 x 512` 16-bit halfwords), processes GP0 rendering/transfer packets and GP1 display-control commands, and outputs 15-bit or 24-bit video frames. `crates/ps1-gpu` implements an exact 1x pure-Rust software rasterizer with zero per-frame allocations.

## Sources

Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Graphics Processing Unit (GPU).

Verified against `JaCzekanski/ps1-tests/gpu/*` (`build-158`):
- **100.000% exact pixel match (0 differing pixels across 1024x512 VRAM):** `clipping`, `quad`, `rectangles`, `texture-flip`, `texture-overflow`, `uv-interpolation`.
- **100.000% exact pixel match in active test region (0 / 76,800 differing pixels):** `transparency`.
- **TTY assertion tests:** `mask-bit` (5/5 pass), `gp0-e1` (10/10 pass), `version-detect` (reports v2 GPU).
- **Close matches with documented hardware quirks remaining:** `lines` (99.976%), `clut-cache` (99.824%), `triangle` (99.625%), `vram-to-vram-overlap` (99.364%).

## What is emulated

- **GP0 commands (`lib.rs`):**
  - Misc: `0x00` NOP, `0x01` Clear Cache, `0x02` Quick Rectangle Fill (16-pixel aligned X, 1024x512 wrap, ignores mask bits), `0x1F` IRQ1 request.
  - Polygons (`0x20..=0x3F`): triangles and quads (split into `(0, 1, 2)` and `(1, 2, 3)`), flat and Gouraud shading, 4-bit/8-bit CLUT and 15-bit direct textures, raw and modulated (`(tex * shade) >> 4`) texture modes, opaque and semi-transparent.
  - Lines and polylines (`0x40..=0x5F`): single lines and `(word & 0xF000_F000) == 0x5000_5000` terminated polylines, flat and Gouraud, inclusive endpoints, always dithered when `DTD = 1`.
  - Rectangles (`0x60..=0x7F`): variable, 1x1, 8x8, and 16x16 sizes, textured/untextured, raw/modulated, v2 GPU X/Y-flip (`E1h` bits 12..13, including the `+1` X-flip texel offset).
  - VRAM blits: VRAM-to-VRAM (`0x80..=0x9F`), CPU-to-VRAM (`0xA0..=0xBF`), and VRAM-to-CPU (`0xC0..=0xDF`) with `((size - 1) & mask) + 1` dimensions, 1024x512 wrap, and mask bit enforcement.
  - Environment commands: `0xE1` Draw Mode (with `GP1(09h)` gating bit 11/15), `0xE2` Texture Window, `0xE3`/`0xE4` Drawing Area clip, `0xE5` Drawing Offset (11-bit signed), `0xE6` Mask Bit (`set_mask_bit` / `check_mask_bit`).
- **GP1 commands (`lib.rs`):** `0x00` Soft Reset, `0x01` Reset Command Buffer, `0x02` Ack IRQ1, `0x03` Display Enable, `0x04` DMA Direction, `0x05` Display Area Start, `0x06`/`0x07` Horizontal/Vertical Display Range, `0x08` Display Mode, `0x09` Allow Texture Disable / 2 MB VRAM flag, and `0x10..=0x1F` Read Internal Register (returning v2 GPU version `2` on index `7`).
- **Rasterizer (`raster.rs`):**
  - 11-bit signed vertex coordinates with drawing offset and hardware `>= 1024` / `>= 512` span rejection.
  - Half-space triangle fill with exact `+Y down` top-left fill rule and precomputed 20.12 fixed-point attribute gradients (zero per-pixel divisions).
  - 4x4 Bayer dithering (`[-4..+3]`), 4 semi-transparency blend modes (`B/2+F/2`, `B+F`, `B-F`, `B+F/4`), texel `0x0000` transparency, and bit-15 semi-transparency / mask-bit rules.
- **Display readout:** 15-bit (`RGB555`) and 24-bit (`RGB888`) framebuffer extraction with horizontal dotclock divider reporting to Timer 0 and scanline/field `GPUSTAT` bit 31 / bit 13 updates.

## Pluggable Vulkan 1.1 GPU backend (`ps1-gpu-vk`)

`crates/ps1-gpu` exposes a zero-cost `GpuBackend` seam that forwards GP0/GP1 commands and synchronizes VRAM readbacks and savestates cleanly. On native targets (omitted on WebAssembly), `crates/ps1-gpu-vk` implements `GpuBackend` via `ash`, providing:

- **1x bit-exact compute mode (`raster_1x.comp`):** reproduces the exact 1024x512 software rasterizer rules (dithering, mask bits, 4 semi-transparency modes, and VRAM readbacks).
- **Hardware upscaled graphics rasterizer (`raster_hw.vert` + `raster_hw.frag`):** renders 2x-9x upscaled (including odd multipliers `3x` 720p, `5x` 1080p, `6x` 1440p, `9x` 4K, automatically clamped to the GPU's `maxImageDimension2D` / framebuffer limits) and 24-bit True Color frames directly into an `R8G8B8A8_UNORM` high-res VRAM color attachment with hardware triangle setup, dynamic `draw_area` scissor, fixed-function blending for all 4 PS1 semi-transparency modes (plus 2-pass STP splitting for textured semi-transparency), reversed-Z hardware depth buffer for PGXP, hardware stencil for `check_mask_bit`, hardware `dFdx`/`dFdy` 2x-16x anisotropy, all 7 texture filters (Nearest, Bilinear, Bilinear No Edge Bleed, Bilinear 3D Only, 3-Point, xBR, JINC2), high-res 15bpp render-to-texture sampling, and automatic fallback to `raster_hi.comp` on compute-only devices.
- **Full GPU post-processing chain (`display.comp` -> `deinterlace.comp` -> `fxaa.comp` -> `ntsc.comp`):** runs SSAA box/adaptive downsampling, 480i Bob/Weave/3-field Adaptive deinterlacing (with lazily allocated device-local field history buffers), FXAA, and fixed-point NTSC/Composite/S-Video/RGB/Color Bleed filtering directly on the GPU in a ping-pong compute chain, keeping zero-copy `Screen::share` presentation active across all video settings.
- **Low-overhead submission and presentation:** coalesced hardware draw runs, 64x16 tile hazard tracking (so 240p CLUT rows do not split draw batches), 2-frame async submission, ReBAR host-upload buffers, optional FXAA / SSAA downsampling, and Unix zero-copy `Screen::share` buffer sharing with the standalone app (including zero-copy overscan cropping).

## Known gaps and guesses

- **CLUT cache staleness (`clut-cache` 99.824%):** CLUT entries are currently read directly from VRAM rather than cached across primitives until invalidated by `GP0(01h)` or a CLUT address change.
- **VRAM-to-VRAM overlapping burst copy (`vram-to-vram-overlap` 99.364%):** Copies pixel-by-pixel rather than emulating the hardware 16-pixel burst cache overlap behavior.
- **Gouraud/line subpixel rounding (`triangle` 99.625%, `lines` 99.976%):** Minor 1-LSB color differences on a small fraction of pixels due to 20.12 fixed-point gradient stepping vs. hardware's exact 21-bit divider/stepper.
- **GP0 command timing:** Drawing commands execute synchronously on packet completion rather than occupying GPU cycles over time.
