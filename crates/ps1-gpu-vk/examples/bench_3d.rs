//! Synthetic heavy 3D PS1 GPU workload benchmark (2,000 textured Gouraud/semi-transparent
//! triangles + 64 sprites + 4 texture uploads per frame at 512x240) comparing exact 1x CPU
//! software rendering against Vulkan 1x, 2x, and 4x.

use std::time::Instant;

use ps1_gpu::{Gpu, RenderConfig, TexFilter};
use ps1_gpu_vk::VulkanGpu;

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

fn build_frame_packets(seed: u64, tris: usize) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut words = Vec::with_capacity(tris * 10 + 1024);

    // Clear 512x240 framebuffer.
    words.extend_from_slice(&[0x0220_3040, 0, (240 << 16) | 512]);
    // Draw area 0..511, 0..239.
    words.extend_from_slice(&[0xE300_0000, 0xE400_0000 | (239 << 10) | 511, 0xE500_0000]);
    // Dither on, 4bpp tpage at x=512.
    words.push(0xE100_0208);

    // 4 small 32x32 texture uploads (like dynamic sprite/CLUT updates).
    for k in 0..4u32 {
        words.extend_from_slice(&[0xA000_0000, ((k * 32) << 16) | 512, (32 << 16) | 32]);
        for _ in 0..(32 * 32 / 2) {
            words.push(rng.next_u32());
        }
    }

    // 2,000 realistic 3D PS1 triangles (mix of 4bpp/8bpp textured Gouraud, flat, semi-transparent).
    for i in 0..tris {
        let semi = (i & 7) == 0;
        let textured = (i & 3) != 0;
        let gouraud = (i & 1) == 0;
        let depth = (i & 1) as u32; // 4bpp / 8bpp
        let cmd = 0x20u32
            | (u32::from(gouraud) << 4)
            | (u32::from(textured) << 2)
            | (u32::from(semi) << 1);
        let cx = (rng.next_u32() % 440) as i32 + 36;
        let cy = (rng.next_u32() % 180) as i32 + 30;
        let clut = (256u32 << 6) | (512 / 16);
        let tpage = 8 | (depth << 7);

        for v in 0..3 {
            let rgb = rng.next_u32() & 0x00FF_FFFF;
            if v == 0 {
                words.push((cmd << 24) | rgb);
            } else if gouraud {
                words.push(rgb);
            }
            let x = (cx + ((rng.next_u32() % 65) as i32 - 32)) as u32 & 0x7FF;
            let y = (cy + ((rng.next_u32() % 49) as i32 - 24)) as u32 & 0x7FF;
            words.push((y << 16) | x);
            if textured {
                let u = rng.next_u32() & 0x3F;
                let v_c = rng.next_u32() & 0x3F;
                let hi = if v == 0 {
                    clut
                } else if v == 1 {
                    tpage
                } else {
                    0
                };
                words.push((hi << 16) | (v_c << 8) | u);
            }
        }
    }

    // 64 HUD sprites (16x16 textured rects).
    for _ in 0..64 {
        let x = rng.next_u32() % 496;
        let y = rng.next_u32() % 224;
        let clut = (256u32 << 6) | (512 / 16);
        words.extend_from_slice(&[0x7C80_8080, (y << 16) | x, (clut << 16) | 0x0404]);
    }

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn seed_gpu(gpu: &mut Gpu) {
    gpu.write_gp1(0x0300_0000);
    gpu.write_gp1(0x0800_0002); // 512x240 15-bit
    gpu.write_gp1(0x0500_0000);
    // Upload 256x256 texture + CLUT at x=512..768.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    gpu.write_gp0(0xA000_0000);
    gpu.write_gp0(512);
    gpu.write_gp0((256 << 16) | 256);
    for _ in 0..(256 * 256 / 2) {
        gpu.write_gp0(rng.next_u32() | 0x0001_0001);
    }
    gpu.write_gp0(0xA000_0000);
    gpu.write_gp0((256 << 16) | 512);
    gpu.write_gp0((1 << 16) | 256);
    for _ in 0..128 {
        gpu.write_gp0(rng.next_u32() | 0x0001_0001);
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let frames: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let packet = build_frame_packets(0xDEAD_BEEF_1234_5678, 2000);

    let run = |name: &str, cfg: Option<RenderConfig>| {
        let mut gpu = Gpu::new();
        if let Some(c) = cfg {
            let mut vk = VulkanGpu::new(None).expect("open Vulkan GPU");
            if name.starts_with("Vulkan 1x") {
                println!("Vulkan device: {} ({:?})", vk.device_info().name, vk.device_info().kind);
            }
            gpu.set_backend(Some(Box::new({
                ps1_gpu::GpuBackend::set_config(&mut vk, c);
                vk
            })));
        }
        seed_gpu(&mut gpu);
        let mut out = Vec::new();
        // Warmup 5 frames.
        for _ in 0..5 {
            gpu.write_gp0_bytes(&packet);
            let _ = gpu.present_rgba(&mut out);
        }
        let t0 = Instant::now();
        for _ in 0..frames {
            gpu.write_gp0_bytes(&packet);
            let _ = gpu.present_rgba(&mut out);
        }
        let secs = t0.elapsed().as_secs_f64();
        let fps = frames as f64 / secs;
        let ms = (secs * 1000.0) / frames as f64;
        println!(
            "{name:32} {frames}f in {secs:.3}s -> {fps:8.1} fps ({ms:.3} ms/frame, out={}B)",
            out.len()
        );
    };

    match mode.as_str() {
        "cpu" => run("CPU 1x exact", None),
        "vk1x" => run("Vulkan 1x exact (host copy)", Some(RenderConfig::default())),
        "vk2x" => run(
            "Vulkan 2x Bilinear+8xAF+FXAA",
            Some(RenderConfig {
                scale: 2,
                filter: TexFilter::Bilinear,
                anisotropy: 8,
                fxaa: true,
                ..RenderConfig::default()
            }),
        ),
        "vk4x" => run(
            "Vulkan 4x Bilinear+16xAF+FXAA",
            Some(RenderConfig {
                scale: 4,
                filter: TexFilter::Bilinear,
                anisotropy: 16,
                fxaa: true,
                ..RenderConfig::default()
            }),
        ),
        _ => {
            run("CPU 1x exact", None);
            run("Vulkan 1x exact (host copy)", Some(RenderConfig::default()));
            run(
                "Vulkan 2x Bilinear+8xAF+FXAA",
                Some(RenderConfig {
                    scale: 2,
                    filter: TexFilter::Bilinear,
                    anisotropy: 8,
                    fxaa: true,
                    ..RenderConfig::default()
                }),
            );
            run(
                "Vulkan 4x Nearest (host copy)",
                Some(RenderConfig { scale: 4, ..RenderConfig::default() }),
            );
            run(
                "Vulkan 4x Bilinear+16xAF+FXAA",
                Some(RenderConfig {
                    scale: 4,
                    filter: TexFilter::Bilinear,
                    anisotropy: 16,
                    fxaa: true,
                    ..RenderConfig::default()
                }),
            );
            run(
                "Vulkan 4x JINC2+16xAF+FXAA",
                Some(RenderConfig {
                    scale: 4,
                    filter: TexFilter::Jinc2,
                    anisotropy: 16,
                    fxaa: true,
                    ..RenderConfig::default()
                }),
            );
        }
    }
}
