//! Compiled Vulkan 1.1 SPIR-V compute shaders embedded at compile time.
//!
//! Regenerate with `shaders/build.sh` whenever any `.comp` or `.glsl` file changes;
//! `tests/shaders.rs` verifies the checksums in `shaders/spv/SUMS`.

macro_rules! shader {
    ($name:ident, $file:literal) => {
        pub(crate) const $name: &[u8] = include_bytes!(concat!("../shaders/spv/", $file, ".spv"));
    };
}

shader!(RASTER_1X, "raster_1x");
shader!(RASTER_HI, "raster_hi");
shader!(VRAM_OPS, "vram_ops");
shader!(DOWNSAMPLE, "downsample");
shader!(DISPLAY, "display");
shader!(FXAA, "fxaa");
