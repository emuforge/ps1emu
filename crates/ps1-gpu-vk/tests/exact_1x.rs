//! Differential verification of `VulkanGpu` against `ps1-gpu`'s exact 1x software
//! rasterizer, plus 2x/4x upscaling, texture filtering, anisotropic filtering, FXAA,
//! and `GP0(C0h)` readback downsampling tests.

use ps1_gpu::{
    ColorPrecision, DisplayDownsample, Gpu, PgxpVert, RenderConfig, TexFilter, VRAM_WIDTH,
};
use ps1_gpu_vk::VulkanGpu;

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi - lo + 1) as u32;
        lo + (self.next_u32() % span) as i32
    }
}

fn open_pair() -> Option<(Gpu, Gpu)> {
    let vk_backend = match VulkanGpu::new(None) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping Vulkan GPU test (no Vulkan compute device): {e}");
            return None;
        }
    };
    let sw = Gpu::new();
    let mut vk = Gpu::new();
    vk.set_backend(Some(Box::new(vk_backend)));
    Some((sw, vk))
}

fn feed_both(sw: &mut Gpu, vk: &mut Gpu, words: &[u32]) {
    for &w in words {
        sw.write_gp0(w);
        vk.write_gp0(w);
    }
}

fn feed_gp1_both(sw: &mut Gpu, vk: &mut Gpu, word: u32) {
    sw.write_gp1(word);
    vk.write_gp1(word);
}

fn assert_vram_exact(sw: &Gpu, vk: &mut Gpu, label: &str) {
    vk.sync_vram();
    let a = sw.vram();
    let b = vk.vram();
    if a != b {
        for (i, (&pa, &pb)) in a.iter().zip(b.iter()).enumerate() {
            if pa != pb {
                let x = i % VRAM_WIDTH;
                let y = i / VRAM_WIDTH;
                panic!("{label}: VRAM mismatch at ({x}, {y}): sw={pa:#06x} vk={pb:#06x}");
            }
        }
    }
}

fn upload_test_textures(sw: &mut Gpu, vk: &mut Gpu, rng: &mut Rng) {
    // Upload deterministic texture + CLUT data into the right half of VRAM (x=512..1024, y=0..256).
    let w = 256u32;
    let h = 128u32;
    let header = [0xE600_0000, 0xA000_0000, 512, (h << 16) | w];
    feed_both(sw, vk, &header);
    let words = (w * h) / 2;
    let mut data = Vec::with_capacity(words as usize);
    for _ in 0..words {
        let mut p0 = (rng.next_u32() & 0xFFFF) as u16;
        let mut p1 = (rng.next_u32() & 0xFFFF) as u16;
        // Inject occasional transparent (0x0000) texels and STP (0x8000) texels.
        if (rng.next_u32() & 7) == 0 {
            p0 = 0;
        }
        if (rng.next_u32() & 3) == 0 {
            p1 |= 0x8000;
        }
        data.push(u32::from(p0) | (u32::from(p1) << 16));
    }
    feed_both(sw, vk, &data);

    // Upload CLUT rows at y=256..260, x=512..768.
    feed_both(sw, vk, &[0xA000_0000, (256 << 16) | 512, (4 << 16) | 256]);
    let mut clut = Vec::with_capacity(512);
    for i in 0..512u32 {
        let p0 = if i % 16 == 0 { 0 } else { (rng.next_u32() & 0xFFFF) as u16 };
        let p1 = (rng.next_u32() & 0xFFFF) as u16;
        clut.push(u32::from(p0) | (u32::from(p1) << 16));
    }
    feed_both(sw, vk, &clut);
}

#[test]
fn vulkan_1x_matches_software_on_quick_fill_blits_and_uploads() {
    let Some((mut sw, mut vk)) = open_pair() else { return };
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    upload_test_textures(&mut sw, &mut vk, &mut rng);
    assert_vram_exact(&sw, &mut vk, "initial texture upload");

    // Wrapping QuickFill (GP0 02h).
    feed_both(&mut sw, &mut vk, &[0x0212_3456, (508 << 16) | 976, (8 << 16) | 96]);
    assert_vram_exact(&sw, &mut vk, "wrapping quick fill");

    // Non-overlapping & overlapping VRAM-to-VRAM blits (including dst_x > src_x same-row overlap).
    let blits = [
        (512u32, 0u32, 32u32, 32u32, 64u32, 32u32, false, false),
        (32, 32, 100, 32, 48, 16, true, false),
        (32, 32, 100, 32, 48, 16, true, true),
        (32, 40, 36, 40, 32, 8, false, false), // same-row overlap
        (990, 505, 1000, 508, 60, 10, false, true), // X + Y wrap
    ];
    for (i, &(sx, sy, dx, dy, w, h, set_m, chk_m)) in blits.iter().enumerate() {
        let e6 = 0xE600_0000 | u32::from(set_m) | (u32::from(chk_m) << 1);
        feed_both(
            &mut sw,
            &mut vk,
            &[e6, 0x8000_0000, (sy << 16) | sx, (dy << 16) | dx, (h << 16) | w],
        );
        assert_vram_exact(&sw, &mut vk, &format!("vram blit #{i}"));
    }

    // GP0(C0h) VRAM-to-CPU readback parity.
    feed_both(&mut sw, &mut vk, &[0xC000_0000, (32 << 16) | 32, (4 << 16) | 8]);
    for word_i in 0..16 {
        assert_eq!(sw.read_gpuread(), vk.read_gpuread(), "GP0(C0h) word #{word_i} mismatch");
    }
}

#[test]
fn vulkan_1x_matches_software_bit_exact_on_randomized_primitives_and_display() {
    let Some((mut sw, mut vk)) = open_pair() else { return };
    let mut rng = Rng(0xCAFE_BABE_DEAD_BEEF);
    upload_test_textures(&mut sw, &mut vk, &mut rng);

    // Clear drawing canvas (0..512, 0..256) with non-zero background so blending & mask bit are exercised.
    feed_both(&mut sw, &mut vk, &[0x0240_6080, 0, (256 << 16) | 512]);
    // Set drawing area to (8, 8) .. (480, 248), offset (0, 0).
    feed_both(
        &mut sw,
        &mut vk,
        &[0xE300_0000 | (8 << 10) | 8, 0xE400_0000 | (248 << 10) | 480, 0xE500_0000],
    );

    // Issue 200 diverse randomized commands: flat/gouraud/textured triangles & quads (4bpp, 8bpp,
    // 15bpp, raw, modulated, dithered, semi-transparent, texwin), lines, polylines, and rects.
    for iter in 0..200u32 {
        let dither = (rng.next_u32() & 1) != 0;
        let semi_mode = rng.next_u32() & 3;
        let depth = rng.next_u32() % 3; // 0=4bpp, 1=8bpp, 2=15bpp
        let xflip = (rng.next_u32() & 1) != 0;
        let yflip = (rng.next_u32() & 1) != 0;
        let e1 = 0xE100_0000
            | 8 // tpage_x = 8 -> 512
            | (semi_mode << 5)
            | (depth << 7)
            | (u32::from(dither) << 9)
            | (u32::from(xflip) << 12)
            | (u32::from(yflip) << 13);
        let use_texwin = (rng.next_u32() & 3) == 0;
        let e2 = if use_texwin {
            0xE200_0000 | (0x03) | (0x03 << 5) | (0x01 << 10) | (0x01 << 15)
        } else {
            0xE200_0000
        };
        let set_m = (rng.next_u32() & 3) == 0;
        let chk_m = (rng.next_u32() & 3) == 0;
        let e6 = 0xE600_0000 | u32::from(set_m) | (u32::from(chk_m) << 1);
        feed_both(&mut sw, &mut vk, &[e1, e2, e6]);

        match iter % 4 {
            // Triangles & quads
            0 | 1 => {
                let gouraud = (rng.next_u32() & 1) != 0;
                let quad = (rng.next_u32() & 1) != 0;
                let textured = (rng.next_u32() & 1) != 0;
                let semi = (rng.next_u32() & 1) != 0;
                let raw = (rng.next_u32() & 1) != 0;
                let cmd = 0x20u32
                    | (u32::from(gouraud) << 4)
                    | (u32::from(quad) << 3)
                    | (u32::from(textured) << 2)
                    | (u32::from(semi) << 1)
                    | u32::from(raw);
                let count = if quad { 4 } else { 3 };
                let clut = ((256 + (rng.next_u32() & 3)) << 6) | (512 / 16);
                let tpage = 8 | (semi_mode << 5) | (depth << 7);

                let mut pkt = Vec::new();
                for i in 0..count {
                    let rgb = rng.next_u32() & 0x00FF_FFFF;
                    if i == 0 {
                        pkt.push((cmd << 24) | rgb);
                    } else if gouraud {
                        pkt.push(rgb);
                    }
                    let x = rng.range(-10, 490) as u32 & 0x7FF;
                    let y = rng.range(-10, 260) as u32 & 0x7FF;
                    pkt.push((y << 16) | x);
                    if textured {
                        let u = rng.next_u32() & 0x7F;
                        let v = rng.next_u32() & 0x7F;
                        let hi = if i == 0 {
                            clut
                        } else if i == 1 {
                            tpage
                        } else {
                            0
                        };
                        pkt.push((hi << 16) | (v << 8) | u);
                    }
                }
                feed_both(&mut sw, &mut vk, &pkt);
            }
            // Lines & polylines
            2 => {
                let gouraud = (rng.next_u32() & 1) != 0;
                let poly = (rng.next_u32() & 1) != 0;
                let semi = (rng.next_u32() & 1) != 0;
                let cmd = 0x40u32
                    | (u32::from(gouraud) << 4)
                    | (u32::from(poly) << 3)
                    | (u32::from(semi) << 1);
                let verts = if poly { 4 } else { 2 };
                let mut pkt = Vec::new();
                for i in 0..verts {
                    let rgb = rng.next_u32() & 0x00FF_FFFF;
                    if i == 0 {
                        pkt.push((cmd << 24) | rgb);
                    } else if gouraud {
                        pkt.push(rgb);
                    }
                    let x = rng.range(0, 490) as u32 & 0x7FF;
                    let y = rng.range(0, 255) as u32 & 0x7FF;
                    pkt.push((y << 16) | x);
                }
                if poly {
                    pkt.push(0x5555_5555);
                }
                feed_both(&mut sw, &mut vk, &pkt);
            }
            // Rectangles / sprites
            _ => {
                let size_code = rng.next_u32() & 3;
                let textured = (rng.next_u32() & 1) != 0;
                let semi = (rng.next_u32() & 1) != 0;
                let raw = (rng.next_u32() & 1) != 0;
                let cmd = 0x60u32
                    | (size_code << 3)
                    | (u32::from(textured) << 2)
                    | (u32::from(semi) << 1)
                    | u32::from(raw);
                let rgb = rng.next_u32() & 0x00FF_FFFF;
                let x = rng.range(-8, 480) as u32 & 0x7FF;
                let y = rng.range(-8, 245) as u32 & 0x7FF;
                let mut pkt = vec![(cmd << 24) | rgb, (y << 16) | x];
                if textured {
                    let clut = ((256 + (rng.next_u32() & 3)) << 6) | (512 / 16);
                    let u = rng.next_u32() & 0x7F;
                    let v = rng.next_u32() & 0x7F;
                    pkt.push((clut << 16) | (v << 8) | u);
                }
                if size_code == 0 {
                    let w = (rng.next_u32() % 64) + 1;
                    let h = (rng.next_u32() % 48) + 1;
                    pkt.push((h << 16) | w);
                }
                feed_both(&mut sw, &mut vk, &pkt);
            }
        }
    }

    assert_vram_exact(&sw, &mut vk, "200 randomized primitives");

    // Verify 15-bit and 24-bit display readout bit-exactness (including X/Y wrapping).
    let display_modes = [
        (0x0300_0000u32, 0x0800_0001u32, 0u32, 0u32), // 320x240 15-bit
        (0x0300_0000, 0x0800_0002, 960, 480),         // 512x240 15-bit X+Y wrap
        (0x0300_0000, 0x0800_0011, 0, 0),             // 320x240 24-bit
        (0x0300_0001, 0x0800_0001, 0, 0),             // display disabled (black)
    ];
    let mut sw_rgba = Vec::new();
    let mut vk_rgba = Vec::new();
    for (idx, &(gp1_03, gp1_08, bx, by)) in display_modes.iter().enumerate() {
        feed_gp1_both(&mut sw, &mut vk, gp1_03);
        feed_gp1_both(&mut sw, &mut vk, gp1_08);
        feed_gp1_both(&mut sw, &mut vk, 0x0500_0000 | (by << 10) | bx);
        let sw_res = sw.read_display_rgba(&mut sw_rgba);
        let vk_res = vk.present_rgba(&mut vk_rgba);
        assert_eq!(sw_res, vk_res, "display resolution mismatch mode #{idx}");
        assert_eq!(sw_rgba, vk_rgba, "display RGBA mismatch mode #{idx}");
    }
}

#[test]
fn vulkan_2x_and_4x_upscaling_filtering_fxaa_and_readback_work() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Enable display (320x240 15-bit at 0,0) and draw area (0..319, 0..239).
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);

    for (scale, filter, aniso, fxaa) in [
        (2u32, TexFilter::Nearest, 1u32, false),
        (2, TexFilter::Bilinear, 4, true),
        (4, TexFilter::Bilinear, 16, true),
        (1, TexFilter::Nearest, 1, false),
    ] {
        vk.set_render_config(RenderConfig {
            scale,
            filter,
            anisotropy: aniso,
            fxaa,
            ..RenderConfig::default()
        });
        assert_eq!(vk.output_resolution(), (320 * scale as usize, 240 * scale as usize));

        // Clear background to dark blue and draw a bright Gouraud triangle.
        vk.write_gp0(0x0240_1010);
        vk.write_gp0(0);
        vk.write_gp0((240 << 16) | 320);

        vk.write_gp0(0x3000_00FF);
        vk.write_gp0((20 << 16) | 160);
        vk.write_gp0(0x0000_FF00);
        vk.write_gp0((220 << 16) | 40);
        vk.write_gp0(0x00FF_0000);
        vk.write_gp0((220 << 16) | 280);

        let mut rgba = Vec::new();
        let (w, h) = vk.present_rgba(&mut rgba);
        assert_eq!((w, h), (320 * scale as usize, 240 * scale as usize));
        assert_eq!(rgba.len(), w * h * 4);
        // Verify interior of triangle is non-black and alpha is opaque.
        let center = ((h / 2) * w + (w / 2)) * 4;
        assert_eq!(rgba[center + 3], 255);
        assert!(
            rgba[center] > 30 || rgba[center + 1] > 30 || rgba[center + 2] > 30,
            "expected lit triangle interior at scale={scale}"
        );

        // Verify GP0(C0h) readback downsamples back into canonical 1x VRAM cleanly.
        vk.sync_vram();
        let px_center = vk.vram()[120 * VRAM_WIDTH + 160];
        assert_ne!(px_center, 0, "expected downsampled 1x VRAM pixel at triangle center");
    }
}

#[test]
fn vulkan_1x_handles_render_to_texture_and_clut_hazards_bit_exact() {
    let Some((mut sw, mut vk)) = open_pair() else { return };

    // Draw area covers full VRAM so render-to-texture & CLUT updates can target any page.
    feed_both(&mut sw, &mut vk, &[0xE300_0000, 0xE400_0000 | (511 << 10) | 1023, 0xE500_0000]);

    // Step 1: Draw a bright Gouraud quad into texture page (x=512..576, y=0..64) as a render-to-texture source.
    feed_both(
        &mut sw,
        &mut vk,
        &[
            0x3800_00FF,
            512,
            0x0000_FF00,
            576,
            0x00FF_0000,
            (64 << 16) | 512,
            0x00FF_FFFF,
            (64 << 16) | 576,
        ],
    );

    // Step 2: Immediately sample that freshly rendered 15bpp texture onto (16..80, 16..80) in the same frame!
    let tpage_15bpp = 8u32 | (2u32 << 7); // page_x=512, page_y=0, depth=15bpp
    feed_both(
        &mut sw,
        &mut vk,
        &[
            0x2C80_8080,
            (16 << 16) | 16,
            0, // u=0, v=0
            (16 << 16) | 80,
            (tpage_15bpp << 16) | 63, // u=63, v=0
            (80 << 16) | 16,
            63 << 8, // u=0, v=63
            (80 << 16) | 80,
            (63 << 8) | 63, // u=63, v=63
        ],
    );

    // Step 3: Draw over the texture page again and re-sample to verify write-after-read hazard flushing.
    feed_both(&mut sw, &mut vk, &[0x02FF_00FF, 512, (64 << 16) | 64]);
    feed_both(
        &mut sw,
        &mut vk,
        &[
            0x2C80_8080,
            (16 << 16) | 100,
            0,
            (16 << 16) | 164,
            (tpage_15bpp << 16) | 63,
            (80 << 16) | 100,
            63 << 8,
            (80 << 16) | 164,
            (63 << 8) | 63,
        ],
    );

    assert_vram_exact(&sw, &mut vk, "render-to-texture RAW/WAR hazards");
}

#[test]
fn vulkan_ssaa_box_and_adaptive_downsampling_match_exact_rgb8_box_average() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // 320x240 progressive 15-bit display at (0, 0).
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);

    for scale in [2u32, 4u32] {
        // Render diagonal triangle edges at Sx with Off first to obtain the ground-truth Sx frame.
        vk.set_render_config(RenderConfig {
            scale,
            downsample: DisplayDownsample::Off,
            ..RenderConfig::default()
        });
        vk.write_gp0(0x0200_0000); // black background
        vk.write_gp0(0);
        vk.write_gp0((240 << 16) | 320);
        vk.write_gp0(0x20FF_FFFF); // bright white flat triangle with slanted edges
        vk.write_gp0((15 << 16) | 160);
        vk.write_gp0((225 << 16) | 30);
        vk.write_gp0((225 << 16) | 290);

        let mut hi_rgba = Vec::new();
        let (hw, hh) = vk.present_rgba(&mut hi_rgba);
        assert_eq!((hw, hh), (320 * scale as usize, 240 * scale as usize));

        // Switch to Box downsampling without redrawing: display.comp must produce exact 1x SSAA.
        vk.set_render_config(RenderConfig {
            scale,
            downsample: DisplayDownsample::Box,
            ..RenderConfig::default()
        });
        assert_eq!(vk.output_resolution(), (320, 240));
        let mut ssaa_rgba = Vec::new();
        let (sw_w, sw_h) = vk.present_rgba(&mut ssaa_rgba);
        assert_eq!((sw_w, sw_h), (320, 240));

        // Independently box-average the Sx RGBA8 frame on CPU and verify bit-exact equality.
        let s = scale as usize;
        let area = (s * s) as u32;
        let half = area >> 1;
        let mut edge_blended_pixels = 0usize;
        for y in 0..240 {
            for x in 0..320 {
                let (mut sr, mut sg, mut sb) = (0u32, 0u32, 0u32);
                for dy in 0..s {
                    for dx in 0..s {
                        let p = ((y * s + dy) * hw + (x * s + dx)) * 4;
                        sr += u32::from(hi_rgba[p]);
                        sg += u32::from(hi_rgba[p + 1]);
                        sb += u32::from(hi_rgba[p + 2]);
                    }
                }
                let exp = [
                    ((sr + half) / area) as u8,
                    ((sg + half) / area) as u8,
                    ((sb + half) / area) as u8,
                    255u8,
                ];
                let dp = (y * 320 + x) * 4;
                assert_eq!(
                    &ssaa_rgba[dp..dp + 4],
                    &exp,
                    "SSAA pixel mismatch at ({x}, {y}) scale={scale}"
                );
                if exp[0] > 0 && exp[0] < 255 {
                    edge_blended_pixels += 1;
                }
            }
        }
        assert!(
            edge_blended_pixels > 50,
            "expected antialiased intermediate edge shades at scale={scale}, got {edge_blended_pixels}"
        );

        // Adaptive downsamples 320x240 progressive to 1x, and matches Box bit-for-bit.
        vk.set_render_config(RenderConfig {
            scale,
            downsample: DisplayDownsample::Adaptive,
            ..RenderConfig::default()
        });
        assert_eq!(vk.output_resolution(), (320, 240));
        let mut adaptive_240p = Vec::new();
        assert_eq!(vk.present_rgba(&mut adaptive_240p), (320, 240));
        assert_eq!(adaptive_240p, ssaa_rgba);

        // Adaptive + FXAA runs cleanly at 1x dimensions.
        vk.set_render_config(RenderConfig {
            scale,
            fxaa: true,
            downsample: DisplayDownsample::Adaptive,
            ..RenderConfig::default()
        });
        let mut adaptive_fxaa = Vec::new();
        assert_eq!(vk.present_rgba(&mut adaptive_fxaa), (320, 240));
    }

    // Switch to 640x480 interlaced (GP1 08h: hres=640 (3), vres=480 (bit 2), interlace (bit 5)).
    vk.write_gp1(0x0800_0027);
    vk.set_render_config(RenderConfig {
        scale: 2,
        downsample: DisplayDownsample::Adaptive,
        ..RenderConfig::default()
    });
    assert_eq!(vk.output_resolution(), (1280, 960));
    let mut hi_480i = Vec::new();
    assert_eq!(vk.present_rgba(&mut hi_480i), (1280, 960));

    // Box mode still downsamples 640x480i to 1x (640x480).
    vk.set_render_config(RenderConfig {
        scale: 2,
        downsample: DisplayDownsample::Box,
        ..RenderConfig::default()
    });
    assert_eq!(vk.output_resolution(), (640, 480));
    let mut box_480i = Vec::new();
    assert_eq!(vk.present_rgba(&mut box_480i), (640, 480));

    // 24-bit RGB display (MDEC FMVs) with 2x scale + Box downsampling must match 1x RGB24 bit-exact.
    vk.write_gp1(0x0800_0011); // 320x240 24-bit RGB
    vk.set_render_config(RenderConfig::default());
    let mut rgb24_1x = Vec::new();
    assert_eq!(vk.present_rgba(&mut rgb24_1x), (320, 240));
    vk.set_render_config(RenderConfig {
        scale: 2,
        downsample: DisplayDownsample::Box,
        ..RenderConfig::default()
    });
    let mut rgb24_box = Vec::new();
    assert_eq!(vk.present_rgba(&mut rgb24_box), (320, 240));
    assert_eq!(rgb24_box, rgb24_1x, "24-bit RGB display with Box downsampling must match 1x");
}

#[test]
fn vulkan_advanced_texfilters_prevent_atlas_bleed_and_preserve_2d_rects() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Upload a 32x32 15bpp texture atlas at VRAM (512, 0):
    // - Background: bright magenta (R=31, G=0, B=31)
    // - [8..16, 8..16]: pure green sprite (R=0, G=31, B=0)
    // - [16..24, 8..16]: left half red (R=31), right half blue (B=31) for seam filtering check
    let magenta: u16 = 31 | (31 << 10);
    let green: u16 = 31 << 5;
    let red: u16 = 31;
    let blue: u16 = 31 << 10;

    let mut atlas = [magenta; 32 * 32];
    for v in 8..16 {
        for u in 8..16 {
            atlas[v * 32 + u] = green;
        }
        for u in 16..20 {
            atlas[v * 32 + u] = red;
        }
        for u in 20..24 {
            atlas[v * 32 + u] = blue;
        }
    }
    vk.write_gp0(0xE600_0000);
    vk.write_gp0(0xA000_0000);
    vk.write_gp0(512);
    vk.write_gp0((32 << 16) | 32);
    for pair in atlas.as_chunks::<2>().0 {
        vk.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    // Configure 320x240 display at (0, 0) and draw area (0..319, 0..239).
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);

    // 15bpp texture page at (512, 0).
    let tpage_15bpp = 8u32 | (2u32 << 7);
    vk.write_gp0(0xE100_0000 | tpage_15bpp);
    vk.write_gp0(0xE200_0000);

    let draw_scene = |gpu: &mut Gpu, filter: TexFilter| -> Vec<u8> {
        gpu.set_render_config(RenderConfig { scale: 4, filter, ..RenderConfig::default() });
        // Clear screen to black.
        gpu.write_gp0(0x0200_0000);
        gpu.write_gp0(0);
        gpu.write_gp0((240 << 16) | 320);

        // Rect 1: 8x8 pure green sprite (u=8..15, v=8..15) drawn raw at (16, 16) -> 4x pixels (64..96, 64..96).
        gpu.write_gp0(0x6500_0000); // Textured raw variable-size rect
        gpu.write_gp0((16 << 16) | 16);
        gpu.write_gp0((8 << 8) | 8);
        gpu.write_gp0((8 << 16) | 8);

        // Rect 2: 8x8 red/blue split sprite (u=16..23, v=8..15) drawn raw at (40, 16) -> 4x (160..192, 64..96).
        gpu.write_gp0(0x6500_0000);
        gpu.write_gp0((16 << 16) | 40);
        gpu.write_gp0((8 << 8) | 16);
        gpu.write_gp0((8 << 16) | 8);

        // Triangle: raw textured triangle over red/blue split (u=16..23, v=8..15) at (80..112, 16..48).
        gpu.write_gp0(0x2500_0000); // Textured raw triangle
        gpu.write_gp0((16 << 16) | 80);
        gpu.write_gp0((8 << 8) | 16);
        gpu.write_gp0((16 << 16) | 112);
        gpu.write_gp0((tpage_15bpp << 16) | (8 << 8) | 23);
        gpu.write_gp0((48 << 16) | 80);
        gpu.write_gp0((15 << 8) | 16);

        let mut rgba = Vec::new();
        let (w, h) = gpu.present_rgba(&mut rgba);
        assert_eq!((w, h), (320 * 4, 240 * 4));
        rgba
    };

    let w = 320 * 4;
    let px = |buf: &[u8], x: usize, y: usize| -> [u8; 3] {
        let idx = (y * w + x) * 4;
        [buf[idx], buf[idx + 1], buf[idx + 2]]
    };

    // Base Bilinear bleeds magenta into top-left edge (64, 64) of the green atlas sprite.
    let img_bi = draw_scene(&mut vk, TexFilter::Bilinear);
    assert!(px(&img_bi, 64, 64)[0] > 0, "unclamped bilinear should bleed magenta at atlas border");

    // BilinearNoEdgeBleed stays 100% pure green across the entire 32x32 upscaled sprite.
    let img_no_bleed = draw_scene(&mut vk, TexFilter::BilinearNoEdgeBleed);
    for y in 64..96 {
        for x in 64..96 {
            assert_eq!(
                px(&img_no_bleed, x, y),
                [0, 255, 0],
                "BilinearNoEdgeBleed leaked adjacent atlas color at ({x}, {y})"
            );
        }
    }

    // Bilinear3dOnly keeps the 2D rect crisp nearest (only pure red or pure blue, zero purple)
    // while filtering the 3D triangle across the red/blue transition.
    let img_3d = draw_scene(&mut vk, TexFilter::Bilinear3dOnly);
    for x in 160..192 {
        let c = px(&img_3d, x, 80);
        assert!(
            c == [255, 0, 0] || c == [0, 0, 255],
            "Bilinear3dOnly must keep PRIM_RECT nearest, got {c:?} at x={x}"
        );
    }
    let tri_has_blend = (320..448).any(|x| {
        let c = px(&img_3d, x, 68);
        c[0] > 16 && c[2] > 16
    });
    assert!(tri_has_blend, "Bilinear3dOnly must bilinearly filter 3D triangles");

    // ThreePoint, Xbr, and Jinc2 all preserve the solid green sprite with zero atlas bleed.
    for filter in [TexFilter::ThreePoint, TexFilter::Xbr, TexFilter::Jinc2] {
        let img = draw_scene(&mut vk, filter);
        for y in 64..96 {
            for x in 64..96 {
                assert_eq!(
                    px(&img, x, y),
                    [0, 255, 0],
                    "{filter:?} leaked adjacent atlas color at ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn vulkan_color_precision_modes_dither_truecolor_and_readback_work() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Enable 320x240 15-bit display at (0,0), full draw area, DTD = 1.
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);
    vk.write_gp0(0xE100_0200);

    // 1. NoDither15Bit removes 4x4 Bayer dither pattern at both 1x and 2x.
    let dither_quad = [
        0x387F_7F7Fu32,
        (10 << 16) | 10,
        0x007F_7F7F,
        (10 << 16) | 42,
        0x007F_7F7F,
        (42 << 16) | 10,
        0x007F_7F7F,
        (42 << 16) | 42,
    ];
    let mut rgba = Vec::new();
    for scale in [1u32, 2u32] {
        vk.set_render_config(RenderConfig {
            scale,
            color_precision: ColorPrecision::NoDither15Bit,
            ..RenderConfig::default()
        });
        for &w in &dither_quad {
            vk.write_gp0(w);
        }
        let (w, _h) = vk.present_rgba(&mut rgba);
        let s = scale as usize;
        let mut distinct = std::collections::BTreeSet::new();
        for y in (12 * s)..(28 * s) {
            for x in (12 * s)..(28 * s) {
                distinct.insert(rgba[(y * w + x) * 4]);
            }
        }
        assert_eq!(distinct.len(), 1, "NoDither15Bit must remove Bayer dither at scale={scale}");
    }

    // 2. Native15Bit vs ScaledDither at 2x: Native15Bit dithers in 2x2 blocks, ScaledDither per-subpixel.
    vk.set_render_config(RenderConfig {
        scale: 2,
        color_precision: ColorPrecision::Native15Bit,
        ..RenderConfig::default()
    });
    for &w in &dither_quad {
        vk.write_gp0(w);
    }
    let (w2, _h2) = vk.present_rgba(&mut rgba);
    let mut block_matches_native = 0usize;
    let mut block_total = 0usize;
    for y in (12..28).map(|v| v * 2) {
        for x in (12..28).map(|v| v * 2) {
            let p00 = rgba[(y * w2 + x) * 4];
            let p10 = rgba[(y * w2 + x + 1) * 4];
            let p01 = rgba[((y + 1) * w2 + x) * 4];
            let p11 = rgba[((y + 1) * w2 + x + 1) * 4];
            if p00 == p10 && p00 == p01 && p00 == p11 {
                block_matches_native += 1;
            }
            block_total += 1;
        }
    }
    assert_eq!(
        block_matches_native, block_total,
        "Native15Bit at 2x must keep uniform 2x2 dither blocks"
    );

    vk.set_render_config(RenderConfig {
        scale: 2,
        color_precision: ColorPrecision::ScaledDither,
        ..RenderConfig::default()
    });
    for &w in &dither_quad {
        vk.write_gp0(w);
    }
    vk.present_rgba(&mut rgba);
    let mut block_diffs_scaled = 0usize;
    for y in (12..28).map(|v| v * 2) {
        for x in (12..28).map(|v| v * 2) {
            let p00 = rgba[(y * w2 + x) * 4];
            let p10 = rgba[(y * w2 + x + 1) * 4];
            let p01 = rgba[((y + 1) * w2 + x) * 4];
            let p11 = rgba[((y + 1) * w2 + x + 1) * 4];
            if !(p00 == p10 && p00 == p01 && p00 == p11) {
                block_diffs_scaled += 1;
            }
        }
    }
    assert!(block_diffs_scaled > 0, "ScaledDither at 2x must dither at upscaled coordinates");

    // 3. TrueColor24Bit at scale=1 and scale=2: smooth 8-bit gradient, 24-bit blend, 15-bit readback.
    let grad_quad = [
        0x3800_0000u32,
        (10 << 16) | 10,
        0x0000_00FF,
        (10 << 16) | 266,
        0x0000_0000,
        (40 << 16) | 10,
        0x0000_00FF,
        (40 << 16) | 266,
    ];
    for scale in [1u32, 2u32] {
        vk.set_render_config(RenderConfig {
            scale,
            color_precision: ColorPrecision::TrueColor24Bit,
            ..RenderConfig::default()
        });
        for &w in &grad_quad {
            vk.write_gp0(w);
        }
        // 24-bit semi-transparency blend: bg (100, 140, 200) + mode 0 fg (50, 20, 40) -> (75, 80, 120).
        vk.write_gp0(0xE100_0000);
        vk.write_gp0(0x60C8_8C64);
        vk.write_gp0((80 << 16) | 20);
        vk.write_gp0((16 << 16) | 16);
        vk.write_gp0(0x6228_1432);
        vk.write_gp0((80 << 16) | 20);
        vk.write_gp0((16 << 16) | 16);

        let (w, h) = vk.present_rgba(&mut rgba);
        let s = scale as usize;
        assert_eq!((w, h), (320 * s, 240 * s));

        let mut distinct_r = std::collections::BTreeSet::new();
        for x in (10 * s)..(266 * s) {
            distinct_r.insert(rgba[((20 * s) * w + x) * 4]);
        }
        assert!(
            distinct_r.len() > 200,
            "Vulkan TrueColor24Bit scale={scale} expected >200 gradient levels, got {}",
            distinct_r.len()
        );

        let blend_off = ((84 * s) * w + (24 * s)) * 4;
        assert_eq!(
            &rgba[blend_off..blend_off + 4],
            &[75, 80, 120, 255],
            "Vulkan TrueColor24Bit scale={scale} expected exact 24-bit semi-trans average"
        );

        // Downsample / GP0(C0h) readback produces canonical 15-bit RGB555.
        let expected_15 = ((75u16 >> 3) | ((80u16 >> 3) << 5) | ((120u16 >> 3) << 10)) as u32;
        vk.write_gp0(0xC000_0000);
        vk.write_gp0((84 << 16) | 24);
        vk.write_gp0((1 << 16) | 2);
        assert_eq!(
            vk.read_gpuread(),
            expected_15 | (expected_15 << 16),
            "Vulkan TrueColor24Bit scale={scale} readback mismatch"
        );
    }

    // Return to Native15Bit 1x cleanly.
    vk.set_render_config(RenderConfig::default());
    assert_eq!(vk.output_resolution(), (320, 240));
}

#[test]
fn vulkan_2x_pgxp_subpixel_perspective_and_depth_buffer_work() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Display: 320x240 15-bit at (0, 0), draw area 0..319 x 0..239.
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);

    // 1. Sub-pixel float geometry at 2x scale: shift a white triangle's left edge to x = 20.5
    //    (so x_hi = 40 is background and x_hi = 41 is lit).
    vk.set_render_config(RenderConfig {
        scale: 2,
        pgxp_perspective: true,
        pgxp_depth_buffer: true,
        ..RenderConfig::default()
    });
    // QuickFill clear to black (also clears depth_hi).
    vk.write_gp0(0x0200_0000);
    vk.write_gp0(0);
    vk.write_gp0((240 << 16) | 320);

    let p0 = PgxpVert { x: 20.5, y: 20.5, z: 50.0, valid: true };
    let p1 = PgxpVert { x: 40.5, y: 20.5, z: 50.0, valid: true };
    let p2 = PgxpVert { x: 20.5, y: 40.5, z: 50.0, valid: true };
    vk.write_gp0_pgxp(0x20FF_FFFF, None);
    vk.write_gp0_pgxp((20 << 16) | 20, Some(p0));
    vk.write_gp0_pgxp((20 << 16) | 40, Some(p1));
    vk.write_gp0_pgxp((40 << 16) | 20, Some(p2));

    let mut rgba = Vec::new();
    let (w, h) = vk.present_rgba(&mut rgba);
    assert_eq!((w, h), (640, 480));
    let px_at = |buf: &[u8], hx: usize, hy: usize| -> (u8, u8, u8) {
        let i = (hy * w + hx) * 4;
        (buf[i], buf[i + 1], buf[i + 2])
    };
    assert_eq!(px_at(&rgba, 40, 42), (0, 0, 0), "x_hi=40 lies left of sub-pixel edge 20.5");
    assert_eq!(px_at(&rgba, 41, 42), (255, 255, 255), "x_hi=41 lies on/right of edge 20.5");

    // 2. Perspective-correct vs affine Gouraud interpolation:
    //    Left edge (x=20) is bright red at z=10.0; right edge (x=120) is bright blue at z=100.0.
    //    At screen midpoint (x=70 -> x_hi=140), affine gives ~50% red / 50% blue, whereas
    //    1/z perspective-correct gives weight_near = (0.5/10)/(0.5/10 + 0.5/100) = 10/11 (~91% red).
    let draw_persp_tri = |gpu: &mut Gpu, persp: bool| -> (u8, u8, u8) {
        gpu.set_render_config(RenderConfig {
            scale: 2,
            pgxp_perspective: persp,
            pgxp_depth_buffer: false,
            ..RenderConfig::default()
        });
        gpu.write_gp0(0x0200_0000);
        gpu.write_gp0(0);
        gpu.write_gp0((240 << 16) | 320);

        let q0 = PgxpVert { x: 20.0, y: 20.0, z: 10.0, valid: true };
        let q1 = PgxpVert { x: 120.0, y: 20.0, z: 100.0, valid: true };
        let q2 = PgxpVert { x: 20.0, y: 60.0, z: 10.0, valid: true };
        let q3 = PgxpVert { x: 120.0, y: 60.0, z: 100.0, valid: true };
        gpu.write_gp0_pgxp(0x3800_00FF, None); // v0: red
        gpu.write_gp0_pgxp((20 << 16) | 20, Some(q0));
        gpu.write_gp0_pgxp(0x00FF_0000, None); // v1: blue
        gpu.write_gp0_pgxp((20 << 16) | 120, Some(q1));
        gpu.write_gp0_pgxp(0x0000_00FF, None); // v2: red
        gpu.write_gp0_pgxp((60 << 16) | 20, Some(q2));
        gpu.write_gp0_pgxp(0x00FF_0000, None); // v3: blue
        gpu.write_gp0_pgxp((60 << 16) | 120, Some(q3));

        let mut buf = Vec::new();
        let (bw, _) = gpu.present_rgba(&mut buf);
        let i = (80 * bw + 140) * 4;
        (buf[i], buf[i + 1], buf[i + 2])
    };
    let affine_mid = draw_persp_tri(&mut vk, false);
    let persp_mid = draw_persp_tri(&mut vk, true);
    assert!(
        persp_mid.0 > affine_mid.0 + 60 && persp_mid.2 + 60 < affine_mid.2,
        "perspective-correct midpoint {persp_mid:?} must strongly favor nearer red vertex vs affine {affine_mid:?}"
    );

    // 3. PGXP depth buffer: near green triangle (z=20) drawn FIRST must beat far red triangle
    //    (z=100) drawn SECOND; then QuickFill clears depth_hi so a far red triangle draws cleanly.
    vk.set_render_config(RenderConfig {
        scale: 2,
        pgxp_perspective: true,
        pgxp_depth_buffer: true,
        ..RenderConfig::default()
    });
    vk.write_gp0(0x0200_0000);
    vk.write_gp0(0);
    vk.write_gp0((240 << 16) | 320);

    // Near green triangle at z = 20.0
    vk.write_gp0_pgxp(0x2000_FF00, None);
    vk.write_gp0_pgxp((20 << 16) | 20, Some(PgxpVert { x: 20.0, y: 20.0, z: 20.0, valid: true }));
    vk.write_gp0_pgxp((20 << 16) | 80, Some(PgxpVert { x: 80.0, y: 20.0, z: 20.0, valid: true }));
    vk.write_gp0_pgxp((80 << 16) | 20, Some(PgxpVert { x: 20.0, y: 80.0, z: 20.0, valid: true }));

    // Far red triangle at z = 100.0 drawn AFTER near green triangle
    vk.write_gp0_pgxp(0x2000_00FF, None);
    vk.write_gp0_pgxp((20 << 16) | 20, Some(PgxpVert { x: 20.0, y: 20.0, z: 100.0, valid: true }));
    vk.write_gp0_pgxp((20 << 16) | 80, Some(PgxpVert { x: 80.0, y: 20.0, z: 100.0, valid: true }));
    vk.write_gp0_pgxp((80 << 16) | 20, Some(PgxpVert { x: 20.0, y: 80.0, z: 100.0, valid: true }));

    let _ = vk.present_rgba(&mut rgba);
    assert_eq!(
        px_at(&rgba, 60, 60),
        (0, 255, 0),
        "near green triangle (z=20) must win depth test against later far red triangle (z=100)"
    );

    // QuickFill clear + draw far red triangle -> depth buffer was cleared so red wins.
    vk.write_gp0(0x0200_0000);
    vk.write_gp0(0);
    vk.write_gp0((240 << 16) | 320);
    vk.write_gp0_pgxp(0x2000_00FF, None);
    vk.write_gp0_pgxp((20 << 16) | 20, Some(PgxpVert { x: 20.0, y: 20.0, z: 100.0, valid: true }));
    vk.write_gp0_pgxp((20 << 16) | 80, Some(PgxpVert { x: 80.0, y: 20.0, z: 100.0, valid: true }));
    vk.write_gp0_pgxp((80 << 16) | 20, Some(PgxpVert { x: 20.0, y: 80.0, z: 100.0, valid: true }));

    let _ = vk.present_rgba(&mut rgba);
    assert_eq!(
        px_at(&rgba, 60, 60),
        (255, 0, 0),
        "QuickFill must clear depth buffer so subsequent far red triangle renders"
    );
}

#[test]
fn vulkan_4x_uv_sampling_prevents_right_edge_seams_and_bilinear_black_fringes() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Upload a 32x32 15bpp texture at VRAM (512, 0):
    // - [0..15, 0..15]: bright orange (R=31, G=15, B=0)
    // - u=15, v=15, and everything outside: transparent 0x0000 (mirrors PS1 2D banner quads
    //   where u_max is unused/transparent on 1x hardware, such as Crash Bandicoot HUD text).
    let orange: u16 = 31 | (15 << 5);
    let mut tex = [0u16; 32 * 32];
    for v in 0..15 {
        for u in 0..15 {
            tex[v * 32 + u] = orange;
        }
    }
    vk.write_gp0(0xE600_0000);
    vk.write_gp0(0xA000_0000);
    vk.write_gp0(512);
    vk.write_gp0((32 << 16) | 32);
    for pair in tex.as_chunks::<2>().0 {
        vk.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    // 320x240 display at (0, 0), draw area 0..319 x 0..239.
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);
    let tpage_15bpp = 8u32 | (2u32 << 7);
    vk.write_gp0(0xE100_0000 | tpage_15bpp);
    vk.write_gp0(0xE200_0000);

    let check_quad = |gpu: &mut Gpu, filter: TexFilter, use_pgxp: bool| {
        gpu.set_render_config(RenderConfig {
            scale: 4,
            filter,
            pgxp_perspective: use_pgxp,
            ..RenderConfig::default()
        });
        // Clear to bright blue so any transparent seam or opaque-black fringe stands out.
        gpu.write_gp0(0x02FF_0000);
        gpu.write_gp0(0);
        gpu.write_gp0((240 << 16) | 320);

        // Draw a 16x16 textured raw quad at (16..32, 16..32) with UV [0..15, 0..15].
        // On 1x PS1, x=16..31 maps to u=0..14 (u=15 is never sampled); at 4x, all 64x64
        // subpixels must stay solid orange with zero transparent seam and zero black fringe.
        let p0 = use_pgxp.then_some(PgxpVert { x: 16.0, y: 16.0, z: 288.0, valid: true });
        let p1 = use_pgxp.then_some(PgxpVert { x: 32.0, y: 16.0, z: 288.0, valid: true });
        let p2 = use_pgxp.then_some(PgxpVert { x: 16.0, y: 32.0, z: 288.0, valid: true });
        let p3 = use_pgxp.then_some(PgxpVert { x: 32.0, y: 32.0, z: 288.0, valid: true });
        gpu.write_gp0_pgxp(0x2D00_0000, None);
        gpu.write_gp0_pgxp((16 << 16) | 16, p0);
        gpu.write_gp0_pgxp(0, None);
        gpu.write_gp0_pgxp((16 << 16) | 32, p1);
        gpu.write_gp0_pgxp((tpage_15bpp << 16) | 15, None);
        gpu.write_gp0_pgxp((32 << 16) | 16, p2);
        gpu.write_gp0_pgxp(15 << 8, None);
        gpu.write_gp0_pgxp((32 << 16) | 32, p3);
        gpu.write_gp0_pgxp((15 << 8) | 15, None);

        let mut rgba = Vec::new();
        let (w, _) = gpu.present_rgba(&mut rgba);
        for y in 64..128 {
            for x in 64..128 {
                let i = (y * w + x) * 4;
                let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
                assert!(
                    r > 200 && g > 90 && b < 16,
                    "expected solid orange across 4x quad (filter={filter:?}, pgxp={use_pgxp}) at ({x}, {y}), got ({r}, {g}, {b})"
                );
            }
        }
    };

    for filter in
        [TexFilter::Nearest, TexFilter::Bilinear, TexFilter::BilinearNoEdgeBleed, TexFilter::Jinc2]
    {
        check_quad(&mut vk, filter, false);
        check_quad(&mut vk, filter, true);
    }

    // Also verify opaque adjacent-tile bleed prevention at an exclusive u_max/v_max split
    // (mirrors 320px logos split into two 160px quads where u_max holds an opaque white border).
    let white: u16 = 0x7FFF;
    let mut split_tex = [white; 32 * 32];
    for v in 0..16 {
        for u in 0..16 {
            split_tex[v * 32 + u] = orange;
        }
    }
    vk.write_gp0(0xA000_0000);
    vk.write_gp0(512);
    vk.write_gp0((32 << 16) | 32);
    for pair in split_tex.as_chunks::<2>().0 {
        vk.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    for filter in
        [TexFilter::BilinearNoEdgeBleed, TexFilter::ThreePoint, TexFilter::Xbr, TexFilter::Jinc2]
    {
        for use_pgxp in [false, true] {
            vk.set_render_config(RenderConfig {
                scale: 4,
                filter,
                pgxp_perspective: use_pgxp,
                ..RenderConfig::default()
            });
            vk.write_gp0(0x0200_0000);
            vk.write_gp0(0);
            vk.write_gp0((240 << 16) | 320);

            let p0 = use_pgxp.then_some(PgxpVert { x: 16.0, y: 16.0, z: 288.0, valid: true });
            let p1 = use_pgxp.then_some(PgxpVert { x: 32.0, y: 16.0, z: 288.0, valid: true });
            let p2 = use_pgxp.then_some(PgxpVert { x: 16.0, y: 32.0, z: 288.0, valid: true });
            let p3 = use_pgxp.then_some(PgxpVert { x: 32.0, y: 32.0, z: 288.0, valid: true });
            vk.write_gp0_pgxp(0x2D00_0000, None);
            vk.write_gp0_pgxp((16 << 16) | 16, p0);
            vk.write_gp0_pgxp(0, None);
            vk.write_gp0_pgxp((16 << 16) | 32, p1);
            vk.write_gp0_pgxp((tpage_15bpp << 16) | 16, None);
            vk.write_gp0_pgxp((32 << 16) | 16, p2);
            vk.write_gp0_pgxp(16 << 8, None);
            vk.write_gp0_pgxp((32 << 16) | 32, p3);
            vk.write_gp0_pgxp((16 << 8) | 16, None);

            let mut rgba = Vec::new();
            let (w, _) = vk.present_rgba(&mut rgba);
            for y in 64..128 {
                for x in 64..128 {
                    let i = (y * w + x) * 4;
                    let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
                    assert!(
                        r > 200 && g > 90 && b < 8,
                        "opaque u_max/v_max border bled white into 4x quad (filter={filter:?}, pgxp={use_pgxp}) at ({x}, {y}): ({r}, {g}, {b})"
                    );
                }
            }
        }
    }
}

#[test]
fn vulkan_4x_partial_pgxp_shared_edge_is_crack_free() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);
    vk.set_render_config(RenderConfig {
        scale: 4,
        pgxp_perspective: true,
        ..RenderConfig::default()
    });

    // Clear background to bright green (RGB8 = 0, 255, 0) so any crack along the shared
    // diagonal edge immediately stands out.
    vk.write_gp0(0x0200_FF00);
    vk.write_gp0(0);
    vk.write_gp0((240 << 16) | 320);

    // Two adjacent solid-red triangles sharing diagonal edge A(20, 20) -> B(60, 60):
    // - Tri 1 (A, B, C) has full sub-pixel PGXP vertices.
    // - Tri 2 (A, B, D) shares A and B (PGXP-valid) while D(20, 60) is CPU-computed (no PGXP).
    let pa = Some(PgxpVert { x: 20.85, y: 20.75, z: 200.0, valid: true });
    let pb = Some(PgxpVert { x: 60.90, y: 60.80, z: 240.0, valid: true });
    let pc = Some(PgxpVert { x: 60.80, y: 20.70, z: 220.0, valid: true });

    // Tri 1: full PGXP
    vk.write_gp0_pgxp(0x2000_00FF, None);
    vk.write_gp0_pgxp((20 << 16) | 20, pa);
    vk.write_gp0_pgxp((20 << 16) | 60, pc);
    vk.write_gp0_pgxp((60 << 16) | 60, pb);

    // Tri 2: partial PGXP (A and B valid, D integer-only)
    vk.write_gp0_pgxp(0x2000_00FF, None);
    vk.write_gp0_pgxp((20 << 16) | 20, pa);
    vk.write_gp0_pgxp((60 << 16) | 60, pb);
    vk.write_gp0_pgxp((60 << 16) | 20, None);

    let mut rgba = Vec::new();
    let (w, _) = vk.present_rgba(&mut rgba);
    // Interior box [24..56] x [24..56] in 1x coords -> [96..224] x [96..224] at 4x crosses the
    // entire shared diagonal edge A -> B and must be 100% solid red with zero green cracks.
    for y in 96..224 {
        for x in 96..224 {
            let i = (y * w + x) * 4;
            let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
            assert!(
                r > 200 && g < 16 && b < 16,
                "crack along shared full/partial PGXP edge at 4x pixel ({x}, {y}): rgb=({r},{g},{b})"
            );
        }
    }
}

#[test]
fn vulkan_4x_diagonal_nearest_and_bilinear_triangles_clamp_uv_to_prevent_transparent_edge_cracks() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // Upload a 64x64 15bpp texture at VRAM (512, 0) where [16..32, 16..32] is solid orange
    // surrounded on all four sides by transparent 0x0000 texels (typical PS1 atlas layout).
    let orange: u16 = 31 | (15 << 5);
    let mut tex = [0u16; 64 * 64];
    for v in 16..32 {
        for u in 16..32 {
            tex[v * 64 + u] = orange;
        }
    }
    vk.write_gp0(0xE600_0000);
    vk.write_gp0(0xA000_0000);
    vk.write_gp0(512);
    vk.write_gp0((64 << 16) | 64);
    for pair in tex.as_chunks::<2>().0 {
        vk.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);
    let tpage_15bpp = 8u32 | (2u32 << 7);
    vk.write_gp0(0xE100_0000 | tpage_15bpp);
    vk.write_gp0(0xE200_0000);

    // Tilted quad split into two triangles along a steep diagonal where subpixel-center UV
    // sampling `(dx_hi + 0.5) / s` extrapolates past u_min=16 / v_min=16 without clamping.
    for filter in [TexFilter::Nearest, TexFilter::Bilinear, TexFilter::Bilinear3dOnly] {
        vk.set_render_config(RenderConfig { scale: 4, filter, ..RenderConfig::default() });
        // Clear to bright green so any transparent 0x0000 texel bleed shows as green holes.
        vk.write_gp0(0x0200_FF00);
        vk.write_gp0(0);
        vk.write_gp0((240 << 16) | 320);

        // Two adjacent tilted triangles sharing diagonal edge (40, 20) -> (60, 100):
        //   v0 = (40, 20), uv=(16, 16)
        //   v1 = (80, 30), uv=(31, 16)
        //   v2 = (60, 100), uv=(16, 31)
        //   v3 = (20, 90), uv=(31, 31)
        // Tri A: (v0, v1, v2)
        vk.write_gp0(0x2500_0000);
        vk.write_gp0((20 << 16) | 40);
        vk.write_gp0((16 << 8) | 16);
        vk.write_gp0((30 << 16) | 80);
        vk.write_gp0((tpage_15bpp << 16) | (16 << 8) | 31);
        vk.write_gp0((100 << 16) | 60);
        vk.write_gp0((31 << 8) | 16);

        // Tri B: (v0, v2, v3)
        vk.write_gp0(0x2500_0000);
        vk.write_gp0((20 << 16) | 40);
        vk.write_gp0((16 << 8) | 16);
        vk.write_gp0((100 << 16) | 60);
        vk.write_gp0((tpage_15bpp << 16) | (31 << 8) | 16);
        vk.write_gp0((90 << 16) | 20);
        vk.write_gp0((31 << 8) | 31);

        let mut rgba = Vec::new();
        let (w, _) = vk.present_rgba(&mut rgba);
        // Check a band strictly inside the union of both triangles crossing the entire shared
        // diagonal edge (x_1x in 46..54, y_1x in 45..75 -> 4x x in 184..216, y in 180..300).
        for y in 180..300 {
            for x in 184..216 {
                let i = (y * w + x) * 4;
                let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
                assert!(
                    r > 200 && g > 90 && g < 160 && b < 16,
                    "transparent UV overshoot crack on tilted 4x edge (filter={filter:?}) at ({x}, {y}): rgb=({r},{g},{b})"
                );
            }
        }
    }
}

#[test]
fn vulkan_4x_hw_semi_trans_mask_bit_and_hires_rtt_work() {
    let Some((_sw, mut vk)) = open_pair() else { return };

    // 320x240 display at (0, 0), full VRAM draw area for RTT page at (512, 0).
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001);
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (511 << 10) | 1023);
    vk.write_gp0(0xE500_0000);
    vk.set_render_config(RenderConfig {
        scale: 4,
        color_precision: ColorPrecision::TrueColor24Bit,
        ..RenderConfig::default()
    });

    // 1. Textured semi-transparency STP split:
    //    Left half (u=0..8) has STP=0 pure red; right half (u=8..16) has STP=1 pure red.
    //    Drawn semi-transparent (mode 0: 0.5*B + 0.5*F) over pure blue (0, 0, 200):
    //    - STP=0 half must stay opaque red (~255, 0, 0).
    //    - STP=1 half must blend to purple (~128, 0, 100).
    let red_opaque: u16 = 31;
    let red_stp: u16 = 31 | 0x8000;
    let mut tex = [0u16; 16 * 16];
    for v in 0..16 {
        for u in 0..8 {
            tex[v * 16 + u] = red_opaque;
        }
        for u in 8..16 {
            tex[v * 16 + u] = red_stp;
        }
    }
    vk.write_gp0(0xE600_0000);
    vk.write_gp0(0xA000_0000);
    vk.write_gp0(512);
    vk.write_gp0((16 << 16) | 16);
    for pair in tex.as_chunks::<2>().0 {
        vk.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }

    // Clear framebuffer to blue (0, 0, 200) via untextured rect.
    vk.write_gp0(0x60C8_0000);
    vk.write_gp0(0);
    vk.write_gp0((240 << 16) | 320);

    // Draw textured semi-transparent raw 16x16 sprite at (16, 16), mode 0 (tpage bits 5..6 = 0).
    let tpage_15bpp = 8u32 | (2u32 << 7);
    vk.write_gp0(0xE100_0000 | tpage_15bpp);
    vk.write_gp0(0xE200_0000);
    vk.write_gp0(0x6700_0000); // Textured raw semi-transparent variable-size rect
    vk.write_gp0((16 << 16) | 16);
    vk.write_gp0(0); // u=0, v=0
    vk.write_gp0((16 << 16) | 16);

    // 2. Mask bit (set_mask_bit + check_mask_bit):
    //    Draw a bright green rect at (60..92, 16..48) with set_mask_bit=1, then draw a full
    //    white rect over (50..102, 10..54) with check_mask_bit=1.
    //    Masked interior (60..92, 16..48) must stay green; unmasked border (52, 12) must turn white.
    vk.write_gp0(0xE600_0001); // set_mask=1, check_mask=0
    vk.write_gp0(0x6000_FF00);
    vk.write_gp0((16 << 16) | 60);
    vk.write_gp0((32 << 16) | 32);
    vk.write_gp0(0xE600_0002); // set_mask=0, check_mask=1
    vk.write_gp0(0x60FF_FFFF);
    vk.write_gp0((10 << 16) | 50);
    vk.write_gp0((44 << 16) | 52);
    vk.write_gp0(0xE600_0000);

    // 3. High-res 15bpp render-to-texture at 4x:
    //    Draw a bright cyan rect into VRAM (576..608, 0..32) (tpage x=576, y=0 -> page 9),
    //    then sample it as a 15bpp texture onto (120..152, 16..48).
    vk.write_gp0(0x60FF_FF00); // BGR = cyan (R=0, G=255, B=255)
    vk.write_gp0(576);
    vk.write_gp0((32 << 16) | 32);
    let tpage_rtt = 9u32 | (2u32 << 7);
    vk.write_gp0(0xE100_0000 | tpage_rtt);
    vk.write_gp0(0x6500_0000); // Textured raw rect
    vk.write_gp0((16 << 16) | 120);
    vk.write_gp0(0);
    vk.write_gp0((32 << 16) | 32);

    let mut rgba = Vec::new();
    let (w, _h) = vk.present_rgba(&mut rgba);
    let px = |x1x: usize, y1x: usize| -> (u8, u8, u8) {
        let i = ((y1x * 4 + 2) * w + (x1x * 4 + 2)) * 4;
        (rgba[i], rgba[i + 1], rgba[i + 2])
    };

    // Check STP=0 opaque red vs STP=1 blended purple.
    let p_opaque = px(20, 24);
    assert!(
        p_opaque.0 > 240 && p_opaque.1 < 8 && p_opaque.2 < 8,
        "STP=0 must draw opaque red, got {p_opaque:?}"
    );
    let p_blend = px(28, 24);
    assert!(
        (p_blend.0 as i32 - 128).abs() <= 4 && p_blend.1 < 8 && (p_blend.2 as i32 - 100).abs() <= 4,
        "STP=1 must blend 0.5*blue + 0.5*red, got {p_blend:?}"
    );

    // Check mask bit protection.
    assert_eq!(px(76, 32), (0, 255, 0), "check_mask_bit must preserve masked green interior");
    assert_eq!(px(52, 12), (255, 255, 255), "check_mask_bit must allow writing unmasked pixels");

    // Check 4x high-res 15bpp RTT sampling.
    assert_eq!(
        px(136, 32),
        (0, 255, 255),
        "4x hires 15bpp render-to-texture must sample rendered cyan"
    );
}

#[test]
fn odd_integer_scales_3x_5x_9x_have_no_cracks_and_exact_ssaa_downsample() {
    let Ok(vk_backend) = VulkanGpu::new(None) else {
        eprintln!("skipping odd_integer_scales test: no Vulkan device");
        return;
    };
    let max_scale = vk_backend.max_scale();
    let mut vk = Gpu::new();
    vk.set_backend(Some(Box::new(vk_backend)));
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001); // 320x240
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);

    // Test odd scales 3x (720p), 5x (1080p), and 9x (4K, when device max_scale >= 9).
    let scales: Vec<u32> = [3u32, 5, 6, 9].into_iter().filter(|&s| s <= max_scale).collect();
    assert!(scales.contains(&3) && scales.contains(&5), "desktop GPU should support at least 5x");

    for scale in scales {
        vk.set_render_config(RenderConfig {
            scale,
            filter: TexFilter::Bilinear,
            anisotropy: 4,
            ..RenderConfig::default()
        });

        // Clear framebuffer to dark blue (0, 0, 64) so any crack along the shared diagonal shows up.
        vk.write_gp0(0x6040_0000);
        vk.write_gp0(0);
        vk.write_gp0((240 << 16) | 320);

        // Draw a bright yellow quad as two adjacent triangles sharing the diagonal (20,20)-(220,180).
        // Triangle 1: (20,20), (220,20), (220,180)
        vk.write_gp0(0x2000_FFFF);
        vk.write_gp0((20 << 16) | 20);
        vk.write_gp0((20 << 16) | 220);
        vk.write_gp0((180 << 16) | 220);
        // Triangle 2: (20,20), (220,180), (20,180)
        vk.write_gp0(0x2000_FFFF);
        vk.write_gp0((20 << 16) | 20);
        vk.write_gp0((180 << 16) | 220);
        vk.write_gp0((180 << 16) | 20);

        let mut rgba = Vec::new();
        let (w, h) = vk.present_rgba(&mut rgba);
        assert_eq!((w, h), (320 * scale as usize, 240 * scale as usize));

        // Every single pixel strictly inside the quad [21..219] x [21..179] must be yellow
        // (no background blue crack pixels anywhere along the shared diagonal!).
        let s = scale as usize;
        let mut crack_pixels = 0usize;
        for y in (21 * s)..(179 * s) {
            for x in (21 * s)..(219 * s) {
                let i = (y * w + x) * 4;
                if rgba[i] < 240 || rgba[i + 1] < 240 || rgba[i + 2] > 16 {
                    crack_pixels += 1;
                }
            }
        }
        assert_eq!(crack_pixels, 0, "found {crack_pixels} seam/crack pixels at {scale}x scale");

        // Verify SSAA box downsampling at odd scales produces clean 1x output (320x240).
        vk.set_render_config(RenderConfig {
            scale,
            downsample: DisplayDownsample::Box,
            ..RenderConfig::default()
        });
        let (dw, dh) = vk.present_rgba(&mut rgba);
        assert_eq!((dw, dh), (320, 240));
        let ci = (100 * dw + 120) * 4;
        assert!(
            rgba[ci] > 240 && rgba[ci + 1] > 240 && rgba[ci + 2] < 16,
            "SSAA box downsample at {scale}x must stay bright yellow, got {:?}",
            &rgba[ci..ci + 4]
        );
    }
}

#[test]
fn vulkan_6x_rtt_dirty_rect_handles_non_overlapping_and_overlapping_strips() {
    let Some((_sw, mut vk)) = open_pair() else { return };
    vk.write_gp1(0x0300_0000);
    vk.write_gp1(0x0800_0001); // 320x240
    vk.write_gp1(0x0500_0000);
    vk.write_gp0(0xE300_0000);
    vk.write_gp0(0xE400_0000 | (239 << 10) | 319);
    vk.write_gp0(0xE500_0000);
    vk.set_render_config(RenderConfig { scale: 4, ..RenderConfig::default() });

    // Fill top half (y=0..40) with distinct horizontal color bands:
    // y=0..10 black, y=10..20 red, y=20..30 green, y=30..40 blue.
    let bands = [(0u32, 0x0000_0000u32), (10, 0x0000_00FF), (20, 0x0000_FF00), (30, 0x00FF_0000)];
    for (y, bgr) in bands {
        vk.write_gp0(0x6000_0000 | bgr);
        vk.write_gp0(y << 16);
        vk.write_gp0((10 << 16) | 160);
    }

    // Select 15bpp texture page at (0, 0) (`depth=2` -> bits 8:7 = 2, page_x=0, page_y=0).
    vk.write_gp0(0xE100_0100);

    // 1. Non-overlapping top-to-bottom 15bpp RTT strips (Metal Gear Solid water-ripple pattern):
    //    dst y=0..2 reads src y=10..12 (red), dst y=2..4 reads src y=20..22 (green),
    //    dst y=4..6 reads src y=30..32 (blue). None of these sources overlap earlier dst writes,
    //    so all three coalesce after a single sub-rect RTT copy.
    let strips = [(0u32, 10u32), (2, 20), (4, 30)];
    for (dy, sy) in strips {
        vk.write_gp0(0x6500_0000); // Raw textured variable rect
        vk.write_gp0(dy << 16);
        vk.write_gp0(sy << 8);
        vk.write_gp0((2 << 16) | 160);
    }

    // 2. Overlapping downward feedback strip: reads src y=0..2 (which was just rewritten red by
    //    strip #1 above!) and copies it to dst y=60..62. Dirty-rect tracking must trigger a fresh
    //    sub-rect RTT copy so dst y=60..62 receives red, not the stale pre-strip black!
    vk.write_gp0(0x6500_0000);
    vk.write_gp0(60 << 16);
    vk.write_gp0(0);
    vk.write_gp0((2 << 16) | 160);

    let mut rgba = Vec::new();
    let (w, h) = vk.present_rgba(&mut rgba);
    assert_eq!((w, h), (320 * 4, 240 * 4));
    let px = |x1: usize, y1: usize| -> (u8, u8, u8) {
        let i = ((y1 * 4 + 2) * w + (x1 * 4 + 2)) * 4;
        (rgba[i], rgba[i + 1], rgba[i + 2])
    };
    assert!(
        px(40, 1).0 > 240 && px(40, 1).1 < 16 && px(40, 1).2 < 16,
        "strip 0 red: {:?}",
        px(40, 1)
    );
    assert!(
        px(40, 3).0 < 16 && px(40, 3).1 > 240 && px(40, 3).2 < 16,
        "strip 1 green: {:?}",
        px(40, 3)
    );
    assert!(
        px(40, 5).0 < 16 && px(40, 5).1 < 16 && px(40, 5).2 > 240,
        "strip 2 blue: {:?}",
        px(40, 5)
    );
    assert!(
        px(40, 61).0 > 240 && px(40, 61).1 < 16 && px(40, 61).2 < 16,
        "feedback strip at y=61 must see updated red from y=0..2, got {:?}",
        px(40, 61)
    );
}

#[cfg(unix)]
#[test]
fn vulkan_dmabuf_export_direct_and_strided() {
    let Ok(mut vk) = VulkanGpu::new(None) else {
        return;
    };
    if !vk.supports_dmabuf() {
        return;
    }
    let direct_info = ps1_gpu::DisplayInfo {
        vram_x: 0,
        vram_y: 0,
        width: 320,
        height: 240,
        rgb24: false,
        disabled: false,
        interlace: false,
        vres_480: false,
        interlace_field: false,
    };
    let mut waited = Vec::new();
    // First call primes slot 0 asynchronously (1-frame-late ring).
    assert!(
        vk.present_dmabuf(direct_info, |id| waited.push(id))
            .expect("prime direct 320x240 DMA-BUF")
            .is_none()
    );
    let direct = vk
        .present_dmabuf(direct_info, |id| waited.push(id))
        .expect("direct 320x240 DMA-BUF export")
        .expect("completed direct frame");
    assert!(direct.id != 0);
    assert!(direct.fd >= 0);
    assert_eq!(direct.size, (320, 240));
    assert_eq!(direct.stride, 320 * 4);
    assert_eq!(direct.stride % 256, 0);

    // 368 is not a multiple of 64, exercising the GPU strided-row copy path and ring reallocation.
    let strided_info = ps1_gpu::DisplayInfo {
        vram_x: 0,
        vram_y: 0,
        width: 368,
        height: 240,
        rgb24: false,
        disabled: false,
        interlace: false,
        vres_480: false,
        interlace_field: false,
    };
    let _ = vk
        .present_dmabuf(strided_info, |id| waited.push(id))
        .expect("prime strided 368x240 DMA-BUF");
    let strided = vk
        .present_dmabuf(strided_info, |id| waited.push(id))
        .expect("strided 368x240 DMA-BUF export")
        .expect("completed strided frame");
    assert!(strided.id != 0 && strided.id != direct.id);
    assert!(strided.fd >= 0);
    assert_eq!(strided.size, (368, 240));
    assert_eq!(strided.stride, 384 * 4);
    assert_eq!(strided.stride % 256, 0);
    assert!(waited.contains(&0), "realloc must drain all slots via wait_slot(0)");

    vk.disable_dmabuf();
}
