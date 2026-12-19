//! Developer CLI for ps1emu: external test suite runners, PS-X EXE sideloader,
//! benchmarks, and diagnostics.
#![forbid(unsafe_code)]

#[cfg(feature = "firmware")]
mod compare;

use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;

use ps1_cdrom::{Cdrom, Disc, SECTOR};
use ps1_gpu::{GpuBackend, RenderConfig, TexFilter};
use ps1_gpu_vk::VulkanGpu;
use ps1emu_core::{MAIN_RAM_BYTES, Region, System};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "info" => {
            let sys = System::new(Region::Ntsc, Default::default());
            println!(
                "ps1emu-dev: region={:?} ram={} KiB vram={} KiB spu_ram={} KiB reset_pc=0x{:08X}",
                sys.bus.region,
                MAIN_RAM_BYTES / 1024,
                (sys.bus.gpu.vram().len() * 2) / 1024,
                sys.bus.spu.ram().len() / 1024,
                sys.cpu.pc,
            );
            match ps1_gpu_vk::enumerate_devices() {
                Ok(devs) if !devs.is_empty() => {
                    for d in devs {
                        println!("  vulkan[{}]: {:?} - {}", d.index, d.kind, d.name);
                    }
                }
                Ok(_) => println!("  vulkan: none"),
                Err(e) => println!("  vulkan: unavailable ({e})"),
            }
            ExitCode::SUCCESS
        }
        "run-exe" => run_exe(&args[1..]),
        "disc-info" => disc_info(&args[1..]),
        "boot-disc" => boot_disc(&args[1..]),
        "sweep-compare" => sweep_compare(&args[1..]),
        #[cfg(feature = "firmware")]
        "compare-bios" => compare_bios(&args[1..]),
        other => {
            eprintln!("ps1emu-dev: unknown command '{other}'");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!("ps1emu-dev: PlayStation developer CLI");
    println!("Commands:");
    println!("  info                                    Show core hardware configuration");
    println!("  run-exe <file.exe> [options]            Sideload a PS-X EXE and stream TTY output");
    println!("    --frames N                            Number of frames to run (default 120)");
    println!("    --insert <frame:disc>                 Change the disc (repeatable; the lid is");
    println!("                                          open for 120 frames)");
    println!("    --dump-every <frames:prefix>          Write the display each so many frames");
    println!("    --dump-vram <out.ppm>                 Write 1024x512 RGB PPM of VRAM at end");
    println!("    --dump-screen <out.ppm>               Write active display RGB PPM at end");
    println!(
        "  disc-info <file.chd|.cue|.zip|.disk1>   Inspect tracks, ISO-9660 volume, and SYSTEM.CNF"
    );
    println!(
        "  boot-disc [disc] [options]              Boot a disc from reset (built-in BIOS by default)"
    );
    println!("    --frames N                            Number of frames to run (default 300)");
    println!("    --cpu interp|jit|auto                 CPU backend (default interp)");
    println!("    --gpu cpu|vulkan|auto                 GPU backend (default cpu)");
    println!(
        "    --scale 1..9                          Render scale when using Vulkan (default 1)"
    );
    println!(
        "    --filter nearest|bilinear             Texture filter at scale > 1 (default nearest)"
    );
    println!("    --anisotropy 1|2|4|8|16               Anisotropic filtering level (default 1)");
    println!("    --fxaa                                Enable FXAA post-process on Vulkan output");
    println!("    --state <file.state>                  Load a savestate before stepping");
    println!(
        "    --press <start:dur:btn1+btn2>         Schedule button hold (repeatable; e.g. 60:10:cross)"
    );
    println!("    --dump-vram <out.ppm>                 Write 1024x512 RGB PPM of VRAM at end");
    println!("    --dump-screen <out.ppm>               Write active display RGB PPM at end");
    println!("    --dump-wav <out.wav>                  Write 44.1 kHz stereo PCM audio WAV");
    println!(
        "    --trace-bios                          Print BIOS call summary, exceptions, and PC dump"
    );
    println!(
        "    --trace-hw                            Print periodic CD-ROM, timer, and SPU state"
    );
    println!(
        "    --trace-frames                        Print per-frame hash, resolution, LBA, and PC"
    );
    println!(
        "    --dump-addr <0xADDR>                  Dump 24 words around address (with --trace-bios)"
    );
    #[cfg(feature = "firmware")]
    println!(
        "    --firmware <bios.bin>                 Local dev only: run developer's own 512 KiB BIOS dump"
    );
    println!(
        "  sweep-compare <dir> [options]           Multi-threaded telemetry sweep with scripted inputs"
    );
    println!("    --threads N                           Worker thread count (default 12)");
    println!("    --frames N                            Game frames per disc (default 3600)");
    println!("    --region <usa|eur|jpn|all>            Filter discs by filename territory tag");
    println!(
        "    --filter <a,b,...>                    Case-insensitive substring filter on filenames"
    );
    #[cfg(feature = "firmware")]
    println!(
        "    --firmware <bios.bin>                 Local dev only: compare USA discs against own dump"
    );
    #[cfg(feature = "firmware")]
    println!(
        "    --firmware-pal <bios.bin>             Local dev only: compare EUR discs against own dump"
    );
    #[cfg(feature = "firmware")]
    println!(
        "    --firmware-jpn <bios.bin>             Local dev only: compare JPN discs against own dump"
    );
    #[cfg(feature = "firmware")]
    println!(
        "  compare-bios <disc> --firmware <bios>   Watch BIOS calls via forge-firmware (local dev only)"
    );
}

fn run_exe(args: &[String]) -> ExitCode {
    let mut exe_path: Option<&str> = None;
    let mut frames: u32 = 120;
    let mut dump_vram: Option<&str> = None;
    let mut dump_screen: Option<&str> = None;
    let mut cpu_mode = "interp";
    let mut gpu_mode = "cpu";
    let mut render_cfg = RenderConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--frames requires a value");
                    return ExitCode::FAILURE;
                }
                match args[i].parse::<u32>() {
                    Ok(n) => frames = n,
                    Err(_) => {
                        eprintln!("invalid --frames value '{}'", args[i]);
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--cpu" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--cpu requires interp|jit|auto");
                    return ExitCode::FAILURE;
                }
                cpu_mode = args[i].as_str();
            }
            "--gpu" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--gpu requires cpu|vulkan|auto");
                    return ExitCode::FAILURE;
                }
                gpu_mode = args[i].as_str();
            }
            "--scale" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--scale requires an integer 1..=9");
                    return ExitCode::FAILURE;
                }
                match args[i].parse::<u32>() {
                    Ok(s @ 1..=9) => render_cfg.scale = s,
                    _ => {
                        eprintln!("invalid --scale '{}' (expected 1..=9)", args[i]);
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--filter" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--filter requires nearest|bilinear");
                    return ExitCode::FAILURE;
                }
                render_cfg.filter = match args[i].as_str() {
                    "nearest" => TexFilter::Nearest,
                    "bilinear" => TexFilter::Bilinear,
                    other => {
                        eprintln!("invalid --filter '{other}' (expected nearest or bilinear)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--anisotropy" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--anisotropy requires 1|2|4|8|16");
                    return ExitCode::FAILURE;
                }
                render_cfg.anisotropy = match args[i].as_str() {
                    "1" => 1,
                    "2" => 2,
                    "4" => 4,
                    "8" => 8,
                    "16" => 16,
                    other => {
                        eprintln!("invalid --anisotropy '{other}' (expected 1, 2, 4, 8, or 16)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--fxaa" => render_cfg.fxaa = true,
            "--dump-vram" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dump-vram requires a path");
                    return ExitCode::FAILURE;
                }
                dump_vram = Some(&args[i]);
            }
            "--dump-screen" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dump-screen requires a path");
                    return ExitCode::FAILURE;
                }
                dump_screen = Some(&args[i]);
            }
            path if !path.starts_with('-') => exe_path = Some(path),
            other => {
                eprintln!("unknown flag '{other}'");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(path) = exe_path else {
        eprintln!("run-exe requires a path to a .exe file");
        return ExitCode::FAILURE;
    };

    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("failed to read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut sys = System::new(Region::Ntsc, Default::default());

    if cpu_mode != "interp" {
        match ps1_r3000_jit::R3000Jit::new() {
            Ok(jit) => {
                println!("cpu: R3000A native JIT (x86_64)");
                sys.set_cpu_runner(Some(Box::new(jit)));
            }
            Err(e) => {
                if cpu_mode == "jit" {
                    eprintln!("failed to initialize R3000A JIT: {e}");
                    return ExitCode::FAILURE;
                }
                eprintln!("cpu: JIT unavailable ({e}), falling back to interpreter");
            }
        }
    }

    if gpu_mode != "cpu" {
        let allow_cpu_vk = gpu_mode == "vulkan";
        let picked = ps1_gpu_vk::enumerate_devices().ok().and_then(|devs| {
            devs.into_iter()
                .filter(|d| allow_cpu_vk || !d.is_cpu())
                .max_by_key(|d| d.auto_priority())
                .map(|d| d.index)
        });
        match picked.map(|idx| VulkanGpu::new(Some(idx))) {
            Some(Ok(mut vk)) => {
                eprintln!(
                    "gpu: Vulkan ({}) scale={}x filter={:?} aniso={}x fxaa={}",
                    vk.device_info().name,
                    render_cfg.scale,
                    render_cfg.filter,
                    render_cfg.anisotropy,
                    render_cfg.fxaa,
                );
                vk.set_config(render_cfg);
                sys.set_gpu_backend(Some(Box::new(vk)));
            }
            Some(Err(e)) => {
                if gpu_mode == "vulkan" {
                    eprintln!("failed to initialize Vulkan GPU: {e}");
                    return ExitCode::FAILURE;
                }
                eprintln!("gpu: Vulkan unavailable ({e}), falling back to CPU software");
            }
            None => {
                if gpu_mode == "vulkan" {
                    eprintln!("no Vulkan compute device found");
                    return ExitCode::FAILURE;
                }
                eprintln!("gpu: no hardware Vulkan GPU found, falling back to CPU software");
            }
        }
    }
    let hdr = match sys.load_psx_exe(&data) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("failed to load PS-X EXE: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "loaded {path}: pc=0x{:08X} gp=0x{:08X} dst=0x{:08X} size={} bytes",
        hdr.initial_pc, hdr.initial_gp, hdr.load_addr, hdr.file_size
    );

    let mut stdout = std::io::stdout().lock();
    for _ in 0..frames {
        sys.step_frame();
        let tty = sys.take_tty();
        if !tty.is_empty() {
            let _ = stdout.write_all(&tty);
            let _ = stdout.flush();
        }
    }

    if let Some(summary) = sys.cpu_runner_summary() {
        println!("jit: {summary}");
    }

    if let Some(out_path) = dump_vram {
        sys.bus.gpu.sync_vram();
        let vram = sys.bus.gpu.vram();
        let mut rgb = Vec::with_capacity(vram.len() * 3);
        for &px in vram {
            let r = ((px & 0x1F) << 3) as u8;
            let g = (((px >> 5) & 0x1F) << 3) as u8;
            let b = (((px >> 10) & 0x1F) << 3) as u8;
            rgb.push(r | (r >> 5));
            rgb.push(g | (g >> 5));
            rgb.push(b | (b >> 5));
        }
        if let Err(e) = write_ppm(out_path, 1024, 512, &rgb) {
            eprintln!("failed to write VRAM PPM '{out_path}': {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(out_path) = dump_screen {
        let mut rgb = Vec::new();
        let (w, h) = sys.present_rgb24(&mut rgb);
        if let Err(e) = write_ppm(out_path, w, h, &rgb) {
            eprintln!("failed to write screen PPM '{out_path}': {e}");
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}

fn write_ppm(path: &str, width: usize, height: usize, rgb: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    write!(file, "P6\n{width} {height}\n255\n")?;
    file.write_all(rgb)
}

fn open_disc_any(path: &Path) -> Result<Disc, String> {
    match Disc::open(path) {
        Ok(d) => Ok(d),
        Err(first_err) => {
            // Handle renamed CHD files such as `.disk1` / `.disk2` by checking magic bytes.
            let mut f = std::fs::File::open(path).map_err(|_| first_err.clone())?;
            let mut magic = [0u8; 8];
            if f.read_exact(&mut magic).is_ok() && Disc::is_chd_bytes(&magic) {
                f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
                Disc::from_chd(Box::new(BufReader::new(f)))
            } else {
                Err(first_err)
            }
        }
    }
}

fn sector_user_data(raw: &[u8; SECTOR]) -> &[u8] {
    let start = if raw[15] == 1 { 16 } else { 24 };
    &raw[start..start + 2048]
}

fn disc_info(args: &[String]) -> ExitCode {
    let Some(path_str) = args.first() else {
        eprintln!("disc-info requires a disc path");
        return ExitCode::FAILURE;
    };
    let disc = match open_disc_any(Path::new(path_str)) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("failed to open disc '{path_str}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut cd = Cdrom::new();
    cd.insert_disc(disc);
    println!("disc: {path_str}");
    println!(
        "sectors: {}  tracks: {}  subchannel: {}",
        cd.disc_sectors(),
        cd.disc_tracks().len(),
        cd.disc_has_subchannel()
    );
    for tr in cd.disc_tracks() {
        println!(
            "  track {:02}: {:?} pause={} start={} end={}",
            tr.number, tr.kind, tr.pause, tr.start, tr.end
        );
    }

    // Read ISO-9660 Primary Volume Descriptor at LBA 16.
    let mut raw = [0u8; SECTOR];
    if cd.read_raw_sector(16, &mut raw) {
        let pvd = sector_user_data(&raw);
        if pvd[0] == 1 && &pvd[1..6] == b"CD001" {
            let vol_id = String::from_utf8_lossy(&pvd[40..72]).trim().to_string();
            let root_lba = u32::from_le_bytes(pvd[156 + 2..156 + 6].try_into().unwrap());
            let root_len = u32::from_le_bytes(pvd[156 + 10..156 + 14].try_into().unwrap());
            println!("iso9660 volume: '{vol_id}' (root_lba={root_lba}, root_len={root_len})");

            // Scan root directory for SYSTEM.CNF.
            let dir_sectors = root_len.div_ceil(2048);
            'outer: for s in 0..dir_sectors {
                if !cd.read_raw_sector(root_lba + s, &mut raw) {
                    break;
                }
                let dir = sector_user_data(&raw);
                let mut pos = 0usize;
                while pos < 2048 {
                    let rec_len = dir[pos] as usize;
                    if rec_len == 0 || pos + rec_len > 2048 {
                        break;
                    }
                    let name_len = dir[pos + 32] as usize;
                    if pos + 33 + name_len <= pos + rec_len {
                        let name = String::from_utf8_lossy(&dir[pos + 33..pos + 33 + name_len]);
                        let clean = name.split(';').next().unwrap_or(&name);
                        if clean.eq_ignore_ascii_case("SYSTEM.CNF") {
                            let file_lba =
                                u32::from_le_bytes(dir[pos + 2..pos + 6].try_into().unwrap());
                            let file_len =
                                u32::from_le_bytes(dir[pos + 10..pos + 14].try_into().unwrap())
                                    as usize;
                            if cd.read_raw_sector(file_lba, &mut raw) {
                                let data = sector_user_data(&raw);
                                let text = String::from_utf8_lossy(&data[..file_len.min(2048)]);
                                println!("SYSTEM.CNF (lba={file_lba}, {file_len} bytes):");
                                for line in text.lines() {
                                    println!("  {}", line.trim_end());
                                }
                            }
                            break 'outer;
                        }
                    }
                    pos += rec_len;
                }
            }
        }
    }
    ExitCode::SUCCESS
}

fn unpack_any_state(bytes: &[u8]) -> Result<&[u8], String> {
    if let Some(rest) = bytes.strip_prefix(b"EMUFORG\x01") {
        // Skip the FILE section header written by forge_state::pack without checking game id.
        let head = rest.get(0..16).ok_or("packed savestate header truncated")?;
        if &head[0..4] != b"FILE" {
            return Err("packed savestate missing FILE section".into());
        }
        let len = u64::from_le_bytes(head[8..16].try_into().expect("8 bytes")) as usize;
        let off = 16usize.checked_add(len).ok_or("packed savestate length overflow")?;
        rest.get(off..).ok_or_else(|| "packed savestate body truncated".into())
    } else {
        Ok(bytes)
    }
}

fn parse_press_spec(spec: &str) -> Result<(u32, u32, u16), String> {
    // Format: "<start_frame>:<duration_frames>:<btn1+btn2>"
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() != 3 {
        return Err(format!("invalid --press '{spec}', expected start:dur:buttons"));
    }
    let start: u32 = parts[0].parse().map_err(|_| format!("invalid start frame '{}'", parts[0]))?;
    let dur: u32 = parts[1].parse().map_err(|_| format!("invalid duration '{}'", parts[1]))?;
    let mut mask = 0u16;
    for name in parts[2].split('+') {
        mask |= match name.to_ascii_lowercase().as_str() {
            "start" => ps1emu_core::buttons::START,
            "select" => ps1emu_core::buttons::SELECT,
            "cross" | "x" | "a" => ps1emu_core::buttons::CROSS,
            "circle" | "o" | "b" => ps1emu_core::buttons::CIRCLE,
            "square" => ps1emu_core::buttons::SQUARE,
            "triangle" => ps1emu_core::buttons::TRIANGLE,
            "up" => ps1emu_core::buttons::UP,
            "down" => ps1emu_core::buttons::DOWN,
            "left" => ps1emu_core::buttons::LEFT,
            "right" => ps1emu_core::buttons::RIGHT,
            "l1" => ps1emu_core::buttons::L1,
            "r1" => ps1emu_core::buttons::R1,
            "l2" => ps1emu_core::buttons::L2,
            "r2" => ps1emu_core::buttons::R2,
            other => return Err(format!("unknown button '{other}'")),
        };
    }
    Ok((start, dur, mask))
}

fn write_wav(path: &str, samples: &[i16]) -> std::io::Result<()> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut file = std::fs::File::create(path)?;
    file.write_all(b"RIFF")?;
    file.write_all(&(36 + data_bytes).to_le_bytes())?;
    file.write_all(b"WAVE")?;
    file.write_all(b"fmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?; // PCM
    file.write_all(&2u16.to_le_bytes())?; // stereo
    file.write_all(&44_100u32.to_le_bytes())?;
    file.write_all(&(44_100u32 * 4).to_le_bytes())?;
    file.write_all(&4u16.to_le_bytes())?;
    file.write_all(&16u16.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;
    let mut raw = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    file.write_all(&raw)
}

fn boot_disc(args: &[String]) -> ExitCode {
    let mut disc_path: Option<&str> = None;
    let mut state_path: Option<&str> = None;
    let mut frames: u32 = 300;
    let mut dump_vram: Option<&str> = None;
    let mut dump_screen: Option<&str> = None;
    let mut dump_wav: Option<&str> = None;
    let mut cpu_mode = "interp";
    let mut gpu_mode = "cpu";
    let mut render_cfg = RenderConfig::default();
    let mut trace_bios = false;
    let mut trace_hw = false;
    let mut trace_frames = false;
    let mut dump_addrs: Vec<u32> = Vec::new();
    let mut presses: Vec<(u32, u32, u16)> = Vec::new();
    let mut inserts: Vec<(u32, &str)> = Vec::new();
    let mut dump_every: Option<(u32, &str)> = None;
    #[cfg(feature = "firmware")]
    let mut firmware_path: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--frames requires a value");
                    return ExitCode::FAILURE;
                }
                match args[i].parse::<u32>() {
                    Ok(n) => frames = n,
                    Err(_) => {
                        eprintln!("invalid --frames value '{}'", args[i]);
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--cpu" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--cpu requires interp|jit|auto");
                    return ExitCode::FAILURE;
                }
                cpu_mode = args[i].as_str();
            }
            "--gpu" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--gpu requires cpu|vulkan|auto");
                    return ExitCode::FAILURE;
                }
                gpu_mode = args[i].as_str();
            }
            "--scale" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--scale requires an integer 1..=9");
                    return ExitCode::FAILURE;
                }
                match args[i].parse::<u32>() {
                    Ok(s @ 1..=9) => render_cfg.scale = s,
                    _ => {
                        eprintln!("invalid --scale '{}' (expected 1..=9)", args[i]);
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--filter" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--filter requires nearest|bilinear");
                    return ExitCode::FAILURE;
                }
                render_cfg.filter = match args[i].as_str() {
                    "nearest" => TexFilter::Nearest,
                    "bilinear" => TexFilter::Bilinear,
                    other => {
                        eprintln!("invalid --filter '{other}' (expected nearest or bilinear)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--anisotropy" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--anisotropy requires 1|2|4|8|16");
                    return ExitCode::FAILURE;
                }
                render_cfg.anisotropy = match args[i].as_str() {
                    "1" => 1,
                    "2" => 2,
                    "4" => 4,
                    "8" => 8,
                    "16" => 16,
                    other => {
                        eprintln!("invalid --anisotropy '{other}' (expected 1, 2, 4, 8, or 16)");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--fxaa" => render_cfg.fxaa = true,
            "--state" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--state requires a path");
                    return ExitCode::FAILURE;
                }
                state_path = Some(&args[i]);
            }
            option @ ("--insert" | "--dump-every") => {
                i += 1;
                let given = args.get(i).and_then(|given| given.split_once(':'));
                let Some((frames, path)) =
                    given.and_then(|(frames, path)| Some((frames.parse::<u32>().ok()?, path)))
                else {
                    eprintln!("{option} requires frames:path");
                    return ExitCode::FAILURE;
                };
                if option == "--insert" {
                    inserts.push((frames, path));
                } else {
                    dump_every = Some((frames.max(1), path));
                }
            }
            "--press" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--press requires start:dur:buttons");
                    return ExitCode::FAILURE;
                }
                match parse_press_spec(&args[i]) {
                    Ok(spec) => presses.push(spec),
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--dump-vram" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dump-vram requires a path");
                    return ExitCode::FAILURE;
                }
                dump_vram = Some(&args[i]);
            }
            "--dump-screen" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dump-screen requires a path");
                    return ExitCode::FAILURE;
                }
                dump_screen = Some(&args[i]);
            }
            "--dump-wav" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--dump-wav requires a path");
                    return ExitCode::FAILURE;
                }
                dump_wav = Some(&args[i]);
            }
            "--trace-bios" => trace_bios = true,
            "--trace-hw" => trace_hw = true,
            "--trace-frames" => trace_frames = true,
            "--dump-addr" => {
                i += 1;
                if let Some(s) = args.get(i)
                    && let Ok(a) = u32::from_str_radix(s.trim_start_matches("0x"), 16)
                {
                    dump_addrs.push(a);
                }
            }
            #[cfg(feature = "firmware")]
            "--firmware" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--firmware requires a path");
                    return ExitCode::FAILURE;
                }
                firmware_path = Some(&args[i]);
            }
            path if !path.starts_with('-') => disc_path = Some(path),
            other => {
                eprintln!("unknown flag '{other}'");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let mut sys = System::new(Region::Ntsc, Default::default());

    if cpu_mode != "interp" {
        match ps1_r3000_jit::R3000Jit::new() {
            Ok(jit) => {
                println!("cpu: R3000A native JIT (x86_64)");
                sys.set_cpu_runner(Some(Box::new(jit)));
            }
            Err(e) => {
                if cpu_mode == "jit" {
                    eprintln!("failed to initialize R3000A JIT: {e}");
                    return ExitCode::FAILURE;
                }
                eprintln!("cpu: JIT unavailable ({e}), falling back to interpreter");
            }
        }
    }

    if gpu_mode != "cpu" {
        let allow_cpu_vk = gpu_mode == "vulkan";
        let picked = ps1_gpu_vk::enumerate_devices().ok().and_then(|devs| {
            devs.into_iter()
                .filter(|d| allow_cpu_vk || !d.is_cpu())
                .max_by_key(|d| d.auto_priority())
                .map(|d| d.index)
        });
        match picked.map(|idx| VulkanGpu::new(Some(idx))) {
            Some(Ok(mut vk)) => {
                eprintln!(
                    "gpu: Vulkan ({}) scale={}x filter={:?} aniso={}x fxaa={}",
                    vk.device_info().name,
                    render_cfg.scale,
                    render_cfg.filter,
                    render_cfg.anisotropy,
                    render_cfg.fxaa,
                );
                vk.set_config(render_cfg);
                sys.set_gpu_backend(Some(Box::new(vk)));
            }
            Some(Err(e)) => {
                if gpu_mode == "vulkan" {
                    eprintln!("failed to initialize Vulkan GPU: {e}");
                    return ExitCode::FAILURE;
                }
                eprintln!("gpu: Vulkan unavailable ({e}), falling back to CPU software");
            }
            None => {
                if gpu_mode == "vulkan" {
                    eprintln!("no Vulkan compute device found");
                    return ExitCode::FAILURE;
                }
                eprintln!("gpu: no hardware Vulkan GPU found, falling back to CPU software");
            }
        }
    }

    if let Some(path_str) = disc_path {
        let disc = match open_disc_any(Path::new(path_str)) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("failed to open disc '{path_str}': {e}");
                return ExitCode::FAILURE;
            }
        };
        sys.insert_disc(disc);
    }

    #[cfg(feature = "firmware")]
    if let Some(fw_path) = firmware_path {
        let bytes = match std::fs::read(fw_path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("failed to read firmware '{fw_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        if bytes.len() != ps1_bios::BIOS_ROM_BYTES {
            eprintln!(
                "firmware size mismatch: got {} bytes, expected {} bytes",
                bytes.len(),
                ps1_bios::BIOS_ROM_BYTES
            );
            return ExitCode::FAILURE;
        }
        let _ = forge_firmware::identify(&bytes, &[]);
        sys.bus.bios.rom_mut().copy_from_slice(&bytes);
        sys.bus.bios.disable_traps();
        eprintln!("boot-disc: loaded local developer firmware dump ({} KiB)", bytes.len() / 1024);
    }

    if let Some(st_path) = state_path {
        let raw = match std::fs::read(st_path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("failed to read state '{st_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let payload = match unpack_any_state(&raw) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("failed to unpack state '{st_path}': {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = sys.load_state(payload) {
            eprintln!("failed to load state '{st_path}': {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("boot-disc: loaded savestate '{st_path}' (frame_count={})", sys.bus.frame_count);
    }

    let mut wav_samples: Vec<i16> = Vec::new();
    let mut trace_rgb: Vec<u8> = Vec::new();
    let mut present_rgba: Vec<u8> = Vec::new();
    let mut prev_hash = 0u64;
    let has_vk = sys.bus.gpu.has_backend();
    let mut stdout = std::io::stdout().lock();
    let start = std::time::Instant::now();
    for frame in 0..frames {
        for &(at, path) in &inserts {
            if at == frame {
                match ps1_cdrom::Disc::open(std::path::Path::new(path)) {
                    Ok(disc) => sys.bus.cdrom.change_disc(disc),
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else if at + 120 == frame {
                sys.bus.cdrom.close_lid();
            }
        }
        let mut pressed = 0u16;
        for &(s, d, mask) in &presses {
            if frame >= s && frame < s + d {
                pressed |= mask;
            }
        }
        sys.set_controller_state(0, !pressed, [0x80; 4]);
        let ft0 = std::time::Instant::now();
        sys.step_frame();
        if has_vk && !trace_frames {
            let _ = sys.present_rgba(&mut present_rgba);
        }
        if let Some((every, prefix)) = dump_every
            && frame % every == 0
        {
            let mut rgb = Vec::new();
            let (w, h) = sys.present_rgb24(&mut rgb);
            let at = format!("{prefix}{frame:06}.ppm");
            if let Err(e) = write_ppm(&at, w, h, &rgb) {
                eprintln!("failed to write '{at}': {e}");
            }
        }
        let f_ms = ft0.elapsed().as_secs_f64() * 1000.0;
        if dump_wav.is_some() {
            wav_samples.extend_from_slice(sys.audio());
        }
        if trace_frames {
            let (fw, fh) = sys.present_rgb24(&mut trace_rgb);
            let h = fnv1a_64(&trace_rgb);
            let chg = if h != prev_hash { "*" } else { " " };
            prev_hash = h;
            let audio = sys.audio();
            let pk = audio.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            eprintln!(
                "f={:4} {:5.2}ms {chg} hash={:016X} res={}x{} lba={:6} pk={:5} istat=0x{:04X} pc=0x{:08X}",
                frame + 1,
                f_ms,
                h,
                fw,
                fh,
                sys.bus.cdrom.current_lba(),
                pk,
                sys.bus.i_stat,
                sys.cpu.pc,
            );
        }
        let tty = sys.take_tty();
        if !tty.is_empty() {
            let _ = stdout.write_all(&tty);
            let _ = stdout.flush();
        }
        if trace_hw && (frame == 0 || (frame + 1) % 60 == 0) {
            let audio = sys.audio();
            let peak = audio.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            let clipped = audio.iter().filter(|&&s| s == i16::MAX || s == i16::MIN).count();
            eprintln!(
                "=== frame {} (sys_frame={}) pc=0x{:08X} istat=0x{:04X} imask=0x{:04X} audio_peak={} clipped={}/{} ===",
                frame + 1,
                sys.bus.frame_count,
                sys.cpu.pc,
                sys.bus.i_stat,
                sys.bus.i_mask,
                peak,
                clipped,
                audio.len(),
            );
            eprint!("{}", sys.bus.cdrom.debug_summary());
            eprint!("{}", sys.bus.timers.debug_summary());
            eprint!("{}", sys.bus.spu.debug_summary());
        }
    }
    let elapsed = start.elapsed();

    if let Some(wav_path) = dump_wav
        && let Err(e) = write_wav(wav_path, &wav_samples)
    {
        eprintln!("failed to write WAV '{wav_path}': {e}");
        return ExitCode::FAILURE;
    }

    let mut screen_rgb = Vec::new();
    let (w, h) = sys.present_rgb24(&mut screen_rgb);
    let non_black = screen_rgb.as_chunks::<3>().0.iter().filter(|p| **p != [0, 0, 0]).count();
    sys.bus.gpu.sync_vram();
    let vram_non_zero = sys.bus.gpu.vram().iter().filter(|&&px| px != 0).count();
    let fps = f64::from(frames) / elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "ran {frames} frames in {:.2}s ({fps:.1} fps): pc=0x{:08X} sp=0x{:08X} sr=0x{:08X} istat=0x{:04X} imask=0x{:04X} display={w}x{h} non_black={non_black} vram_nz={vram_non_zero} audio_last_frame={}",
        elapsed.as_secs_f64(),
        sys.cpu.pc,
        sys.cpu.regs[29],
        sys.cpu.cop0.sr,
        sys.bus.i_stat,
        sys.bus.i_mask,
        sys.bus.audio_samples.len() / 2,
    );
    if trace_bios {
        eprint!("{}", sys.bus.bios.format_call_summary());
        let r = &sys.cpu.regs;
        eprintln!(
            "regs: v0={:08X} v1={:08X} a0={:08X} a1={:08X} a2={:08X} a3={:08X} s0={:08X} s1={:08X} s2={:08X} s3={:08X} s4={:08X} s5={:08X} s6={:08X} s7={:08X} gp={:08X} sp={:08X} fp={:08X} ra={:08X}",
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            r[16],
            r[17],
            r[18],
            r[19],
            r[20],
            r[21],
            r[22],
            r[23],
            r[28],
            r[29],
            r[30],
            r[31]
        );
        let dump_words = |label: &str, center: u32| {
            let base = center.saturating_sub(32) & !3;
            if (0x8000_0000..0x8020_0000).contains(&base) || base < 0x0020_0000 {
                eprint!("{label}@0x{base:08X}:");
                for off in (0..96u32).step_by(4) {
                    let a = ((base.wrapping_add(off)) & 0x1F_FFFF) as usize;
                    let w = u32::from_le_bytes(sys.bus.ram[a..a + 4].try_into().unwrap());
                    eprint!(" {:08X}", w);
                }
                eprintln!();
            }
        };
        dump_words("code", sys.cpu.pc);
        dump_words("ra_code", sys.cpu.regs[31]);
        for &addr in &dump_addrs {
            dump_words(&format!("mem_{addr:08X}"), addr);
        }
        // Report any game-patched A0/B0/C0 table entries.
        for (tbl_idx, (tname, tbase)) in [
            ("A0", ps1_bios::rom::RAM_A0_TABLE),
            ("B0", ps1_bios::rom::RAM_B0_TABLE),
            ("C0", ps1_bios::rom::RAM_C0_TABLE),
        ]
        .iter()
        .enumerate()
        {
            for fn_idx in 0..256u32 {
                let a = ((tbase + fn_idx * 4) & 0x1F_FFFF) as usize;
                let w = u32::from_le_bytes(sys.bus.ram[a..a + 4].try_into().unwrap());
                let def = ps1_bios::rom::stub_addr(tbl_idx as u32, fn_idx);
                if w != def {
                    eprintln!("patched {tname}[0x{fn_idx:02X}] = 0x{w:08X} (default 0x{def:08X})");
                }
            }
        }
    }

    if let Some(summary) = sys.cpu_runner_summary() {
        println!("jit: {summary}");
    }

    if let Some(out_path) = dump_vram {
        sys.bus.gpu.sync_vram();
        let vram = sys.bus.gpu.vram();
        let mut rgb = Vec::with_capacity(vram.len() * 3);
        for &px in vram {
            let r = ((px & 0x1F) << 3) as u8;
            let g = (((px >> 5) & 0x1F) << 3) as u8;
            let b = (((px >> 10) & 0x1F) << 3) as u8;
            rgb.push(r | (r >> 5));
            rgb.push(g | (g >> 5));
            rgb.push(b | (b >> 5));
        }
        if let Err(e) = write_ppm(out_path, 1024, 512, &rgb) {
            eprintln!("failed to write VRAM PPM '{out_path}': {e}");
            return ExitCode::FAILURE;
        }
    }

    if let Some(out_path) = dump_screen
        && let Err(e) = write_ppm(out_path, w, h, &screen_rgb)
    {
        eprintln!("failed to write screen PPM '{out_path}': {e}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

#[derive(Clone, Debug)]
struct Telemetry {
    nb_frames: u32,
    unique_frames: u32,
    tail_unique: u32,
    tail_lba_moves: u32,
    tail_audio_pct: u32,
    stuck_irq_samples: u32,
    final_nb: usize,
    final_res: (usize, usize),
    audio_active_frames: u32,
    audio_peak: u16,
    audio_clipped: u64,
    spu_nz: usize,
    lba_moves: u32,
    final_lba: u32,
    irqs_per_frame: f64,
    faults: u64,
    final_pc: u32,
    tty_timeouts: u32,
    tty_sample: String,
    unimpl_bios: Vec<u16>,
    fps: f64,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn format_bios_code(code: u16) -> String {
    let tbl = match code >> 8 {
        0 => "A0",
        1 => "B0",
        _ => "C0",
    };
    format!("{tbl}:{:02X}", code & 0xFF)
}

fn scripted_buttons(game_frame: u32) -> u16 {
    if game_frame < 240 {
        return 0;
    }
    let phase = (game_frame - 240) % 180;
    let mut pressed = 0u16;
    // Phase 1 (4s..30s): push through FMVs, title screens, memory card prompts, and New Game menus.
    // Includes both Cross (USA/PAL) and Circle (NTSC-J) confirms.
    if game_frame < 1800 {
        if phase < 12 {
            pressed |= ps1emu_core::buttons::START;
        } else if (36..48).contains(&phase) {
            pressed |= ps1emu_core::buttons::CROSS;
        } else if (72..84).contains(&phase) {
            pressed |= ps1emu_core::buttons::CIRCLE;
        } else if (108..120).contains(&phase) {
            pressed |= ps1emu_core::buttons::START;
        } else if (144..156).contains(&phase) {
            pressed |= ps1emu_core::buttons::CROSS;
        }
        return pressed;
    }

    // Phase 2 (30s+): sustained in-game movement and interaction to trigger level loads,
    // doors, menus, combat, and streaming transitions.
    let cycle = ((game_frame - 1800) / 180) % 4;
    let dir = match cycle {
        0 => ps1emu_core::buttons::UP,
        1 => ps1emu_core::buttons::RIGHT,
        2 => ps1emu_core::buttons::LEFT,
        _ => ps1emu_core::buttons::DOWN,
    };
    if (10..70).contains(&phase) || (100..150).contains(&phase) {
        pressed |= dir;
    }
    if (75..88).contains(&phase) {
        pressed |= ps1emu_core::buttons::CROSS;
    } else if (155..168).contains(&phase) {
        pressed |= ps1emu_core::buttons::CIRCLE;
    } else if (170..178).contains(&phase) {
        pressed |= if cycle.is_multiple_of(2) {
            ps1emu_core::buttons::START
        } else {
            ps1emu_core::buttons::SQUARE
        };
    }
    pressed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiscTerritory {
    Usa,
    Eur,
    Jpn,
}

fn infer_territory(path: &Path, region: Region) -> DiscTerritory {
    if region == Region::Pal {
        return DiscTerritory::Eur;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.contains("(Europe") || name.contains("(PAL") {
        DiscTerritory::Eur
    } else if name.contains("(Japan") {
        DiscTerritory::Jpn
    } else {
        DiscTerritory::Usa
    }
}

fn run_game_telemetry(
    path: &Path,
    game_frames: u32,
    firmware: Option<&[u8]>,
) -> Result<Telemetry, String> {
    let mut disc = open_disc_any(path)?;
    let region = ps1emu_core::detect_disc_region(&mut disc).unwrap_or(Region::Ntsc);
    let territory = infer_territory(path, region);
    let mut sys = System::new(region, Default::default());
    sys.bus.cdrom.set_region(match territory {
        DiscTerritory::Usa => ps1_cdrom::CdRegion::NtscU,
        DiscTerritory::Jpn => ps1_cdrom::CdRegion::NtscJ,
        DiscTerritory::Eur => ps1_cdrom::CdRegion::Pal,
    });
    sys.insert_disc(disc);

    let boot_offset = if let Some(fw) = firmware {
        sys.bus.bios.rom_mut().copy_from_slice(fw);
        sys.bus.bios.disable_traps();
        600u32
    } else {
        0u32
    };

    let total_frames = boot_offset + game_frames;
    let tail_start = game_frames.saturating_sub(1200.min(game_frames / 2));
    let mut rgb = Vec::new();
    let mut seen_hashes = std::collections::HashSet::<u64>::new();
    let mut tail_hashes = std::collections::HashSet::<u64>::new();
    let mut nb_frames = 0u32;
    let mut audio_active_frames = 0u32;
    let mut tail_audio_frames = 0u32;
    let mut audio_peak = 0u16;
    let mut audio_clipped = 0u64;
    let mut lba_moves = 0u32;
    let mut tail_lba_moves = 0u32;
    let mut stuck_irq_samples = 0u32;
    let mut last_lba = sys.bus.cdrom.current_lba();
    let mut tty_buf = Vec::<u8>::new();

    let start = std::time::Instant::now();
    for frame in 0..total_frames {
        let gframe = frame.saturating_sub(boot_offset);
        let pressed = if frame >= boot_offset { scripted_buttons(gframe) } else { 0 };
        sys.set_controller_state(0, !pressed, [0x80; 4]);
        sys.step_frame();

        if frame < boot_offset {
            let _ = sys.take_tty();
            continue;
        }

        let tty = sys.take_tty();
        if !tty.is_empty() && tty_buf.len() < 4096 {
            tty_buf.extend_from_slice(&tty);
        }

        let audio = sys.audio();
        let pk = audio.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        audio_peak = audio_peak.max(pk);
        if pk > 32 {
            audio_active_frames += 1;
            if gframe >= tail_start {
                tail_audio_frames += 1;
            }
        }
        audio_clipped += audio.iter().filter(|&&s| s == i16::MAX || s == i16::MIN).count() as u64;

        if gframe % 60 == 59 || gframe + 1 == game_frames {
            let cur_lba = sys.bus.cdrom.current_lba();
            if cur_lba != last_lba {
                lba_moves += 1;
                if gframe >= tail_start {
                    tail_lba_moves += 1;
                }
                last_lba = cur_lba;
            }
            if gframe >= tail_start && interrupt_is_stuck(&mut sys) {
                stuck_irq_samples += 1;
            }
            let _ = sys.read_display_rgb24(&mut rgb);
            let nb = rgb.as_chunks::<3>().0.iter().filter(|p| **p != [0, 0, 0]).count();
            if nb > 200 {
                nb_frames += 1;
                let h = fnv1a_64(&rgb);
                seen_hashes.insert(h);
                if gframe >= tail_start {
                    tail_hashes.insert(h);
                }
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64().max(1e-9);
    let final_res = sys.read_display_rgb24(&mut rgb);
    let final_nb = rgb.as_chunks::<3>().0.iter().filter(|p| **p != [0, 0, 0]).count();
    let spu_nz = sys.bus.spu.ram().iter().filter(|&&b| b != 0).count();
    let exc = sys.bus.bios.exc_counts();
    let tail_len = game_frames.saturating_sub(tail_start).max(1);
    let tail_audio_pct = (tail_audio_frames * 100) / tail_len;
    let tty_str = String::from_utf8_lossy(&tty_buf);
    let mut tty_timeouts = 0u32;
    let mut tty_sample = String::new();
    for line in tty_str.lines() {
        let lower = line.to_ascii_lowercase();
        let is_hw_error = lower.contains("vsync: timeout")
            || lower.contains("intr timeout")
            || lower.contains("cd timeout")
            || lower.contains("sector error")
            || lower.contains("cdread: error")
            || lower.contains("disk error")
            || lower.contains("read error")
            || lower.contains("fatal")
            || lower.contains("panic");
        if is_hw_error {
            tty_timeouts += 1;
            if tty_sample.is_empty() {
                tty_sample = line.trim().chars().take(60).collect();
            }
        }
    }

    Ok(Telemetry {
        nb_frames,
        unique_frames: seen_hashes.len() as u32,
        tail_unique: tail_hashes.len() as u32,
        tail_lba_moves,
        tail_audio_pct,
        stuck_irq_samples,
        final_nb,
        final_res,
        audio_active_frames,
        audio_peak,
        audio_clipped,
        spu_nz,
        lba_moves,
        final_lba: sys.bus.cdrom.current_lba(),
        irqs_per_frame: exc[2] as f64 / f64::from(game_frames.max(1)),
        faults: exc[3],
        final_pc: sys.cpu.pc,
        tty_timeouts,
        tty_sample,
        unimpl_bios: sys.bus.bios.unimpl_calls().to_vec(),
        fps: f64::from(total_frames) / elapsed,
    })
}

/// Whether an interrupt is waiting while the program keeps interrupts off, and still keeps
/// them off a frame's worth of cycles later.
///
/// One look at the end of a frame is not enough. A handler that does its work on every
/// interrupt and returns can be caught there each time, when its work comes round in step
/// with the frame: a game that reads the disc one sector at a time from its data-ready
/// callback is in that callback at the same point of every frame. So the program is run on,
/// one instruction at a time, until it turns interrupts back on or the frame's worth is used
/// up. The cycles run here are part of the run; the next frame just starts from them.
fn interrupt_is_stuck(sys: &mut System) -> bool {
    if (sys.bus.i_stat & sys.bus.i_mask) == 0 {
        return false;
    }
    let budget = u64::from(sys.bus.lines_per_frame())
        * ps1emu_core::bus::BusState::cycles_per_line_for(sys.bus.region);
    let deadline = sys.cpu.cycles.saturating_add(budget);
    while (sys.cpu.cop0.sr & 1) == 0 {
        if sys.cpu.cycles >= deadline {
            return true;
        }
        sys.step_instruction();
    }
    false
}

fn hang_reason(t: &Telemetry, frames: u32) -> Option<&'static str> {
    let stalled_pc = t.final_pc == 0 || t.final_pc == ps1_bios::rom::IDLE_LOOP_PC;
    let audio_pct = (t.audio_active_frames * 100) / frames.max(1);
    if stalled_pc {
        Some("STALLED_PC")
    } else if t.faults > 0 {
        Some("CPU_FAULT")
    } else if t.stuck_irq_samples >= 10 || (t.stuck_irq_samples >= 3 && t.tail_unique <= 2) {
        Some("STUCK_IRQ")
    } else if t.nb_frames < 5 || t.unique_frames < 4 {
        Some("NO_VIDEO")
    } else if t.final_nb == 0 && t.tail_unique <= 1 && t.tail_lba_moves == 0 {
        Some("BLACK_TAIL")
    } else if t.tail_unique <= 1 && t.tail_lba_moves == 0 {
        Some("FROZEN_TAIL")
    } else if audio_pct < 8 {
        Some("LOW_AUDIO")
    } else {
        None
    }
}

fn is_healthy(t: &Telemetry, frames: u32) -> bool {
    hang_reason(t, frames).is_none()
}

fn sweep_compare(args: &[String]) -> ExitCode {
    let mut dir: Option<&str> = None;
    let mut threads: usize = 12;
    let mut frames: u32 = 3600;
    let mut region_filter: Option<&str> = None;
    let mut name_filters: Vec<String> = Vec::new();
    #[cfg(feature = "firmware")]
    let mut fw_usa_path: Option<&str> = None;
    #[cfg(feature = "firmware")]
    let mut fw_pal_path: Option<&str> = None;
    #[cfg(feature = "firmware")]
    let mut fw_jpn_path: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(12).max(1);
            }
            "--frames" => {
                i += 1;
                frames = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(3600).max(60);
            }
            "--region" => {
                i += 1;
                region_filter = args.get(i).map(String::as_str);
            }
            "--filter" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    for part in s.split(',') {
                        let trimmed = part.trim();
                        if !trimmed.is_empty() {
                            name_filters.push(trimmed.to_ascii_lowercase());
                        }
                    }
                }
            }
            #[cfg(feature = "firmware")]
            "--firmware" => {
                i += 1;
                fw_usa_path = args.get(i).map(String::as_str);
            }
            #[cfg(feature = "firmware")]
            "--firmware-pal" => {
                i += 1;
                fw_pal_path = args.get(i).map(String::as_str);
            }
            #[cfg(feature = "firmware")]
            "--firmware-jpn" => {
                i += 1;
                fw_jpn_path = args.get(i).map(String::as_str);
            }
            p if !p.starts_with('-') => dir = Some(p),
            other => {
                eprintln!("sweep-compare: unknown flag '{other}'");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(dir_str) = dir else {
        eprintln!(
            "usage: ps1emu-dev sweep-compare <dir> [--threads 12] [--frames 3600] [--region usa|eur|jpn|all] [--filter a,b] [--firmware <usa.bin>] [--firmware-pal <eur.bin>] [--firmware-jpn <jpn.bin>]"
        );
        return ExitCode::FAILURE;
    };

    let mut discs: Vec<std::path::PathBuf> = match std::fs::read_dir(dir_str) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                if !p.is_file() {
                    return false;
                }
                let ok_ext = p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("chd")
                        || ext.eq_ignore_ascii_case("zip")
                        || ext.eq_ignore_ascii_case("cue")
                        || ext.eq_ignore_ascii_case("disk1")
                        || ext.eq_ignore_ascii_case("disk2")
                });
                if !ok_ext {
                    return false;
                }
                let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !name_filters.is_empty() {
                    let lower = fname.to_ascii_lowercase();
                    if !name_filters.iter().any(|f| lower.contains(f)) {
                        return false;
                    }
                }
                match region_filter {
                    Some("usa") => fname.contains("(USA"),
                    Some("eur") | Some("pal") => fname.contains("(Europe"),
                    Some("jpn") | Some("japan") => fname.contains("(Japan"),
                    _ => true,
                }
            })
            .collect(),
        Err(e) => {
            eprintln!("failed to read directory '{dir_str}': {e}");
            return ExitCode::FAILURE;
        }
    };
    discs.sort();
    if discs.is_empty() {
        eprintln!("no disc images found in '{dir_str}'");
        return ExitCode::FAILURE;
    }

    #[cfg(feature = "firmware")]
    let load_fw = |opt: Option<&str>| -> Result<Option<Vec<u8>>, String> {
        let Some(fp) = opt else { return Ok(None) };
        let bytes =
            std::fs::read(fp).map_err(|e| format!("failed to read firmware '{fp}': {e}"))?;
        if bytes.len() != ps1_bios::BIOS_ROM_BYTES {
            return Err(format!("firmware '{fp}' size mismatch: got {} bytes", bytes.len()));
        }
        let _ = forge_firmware::identify(&bytes, &[]);
        Ok(Some(bytes))
    };
    #[cfg(feature = "firmware")]
    let (fw_usa, fw_pal, fw_jpn) =
        match (load_fw(fw_usa_path), load_fw(fw_pal_path), load_fw(fw_jpn_path)) {
            (Ok(u), Ok(p), Ok(j)) => (u, p, j),
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
    #[cfg(not(feature = "firmware"))]
    let fw_usa: Option<Vec<u8>> = None;
    #[cfg(not(feature = "firmware"))]
    let fw_pal: Option<Vec<u8>> = None;
    #[cfg(not(feature = "firmware"))]
    let fw_jpn: Option<Vec<u8>> = None;

    let total = discs.len();
    let workers = threads.min(total);
    eprintln!(
        "sweep-compare: {total} discs, {frames} frames/game ({:.0}s), {workers} threads, compare_ref=(usa={}, pal={}, jpn={})",
        f64::from(frames) / 60.0,
        fw_usa.is_some(),
        fw_pal.is_some(),
        fw_jpn.is_some(),
    );

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let done_cnt = std::sync::atomic::AtomicUsize::new(0);
    type SweepRow = (String, Result<Telemetry, String>, Option<Result<Telemetry, String>>);
    let results: std::sync::Mutex<Vec<SweepRow>> = std::sync::Mutex::new(Vec::with_capacity(total));
    let t0 = std::time::Instant::now();

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let path = &discs[idx];
                let name = path
                    .file_stem()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                let fw_for_disc: Option<&[u8]> = if name.contains("(Europe") {
                    fw_pal.as_deref()
                } else if name.contains("(Japan") {
                    fw_jpn.as_deref()
                } else {
                    fw_usa.as_deref()
                };
                let ours = run_game_telemetry(path, frames, None);
                let ref_res = fw_for_disc.map(|fw| run_game_telemetry(path, frames, Some(fw)));
                let done = done_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let tag = match (&ours, &ref_res) {
                    (Ok(o), Some(Ok(r))) => {
                        let oh = is_healthy(o, frames);
                        let rh = is_healthy(r, frames);
                        if oh {
                            "OK"
                        } else if rh && !oh {
                            "BIOS_GAP"
                        } else if !rh && !oh {
                            "HW_BUG"
                        } else {
                            "WARN"
                        }
                    }
                    (Ok(o), None) => {
                        if is_healthy(o, frames) { "OK" } else { "WARN" }
                    }
                    _ => "ERR",
                };
                if let Ok(o) = &ours {
                    let aud = (o.audio_active_frames * 100) / frames.max(1);
                    let why = hang_reason(o, frames).unwrap_or("ok");
                    let ref_info = match &ref_res {
                        Some(Ok(r)) => format!(
                            " | ref: {} tu={} ta={}% si={} aud={}%",
                            hang_reason(r, frames).unwrap_or("ok"),
                            r.tail_unique,
                            r.tail_audio_pct,
                            r.stuck_irq_samples,
                            (r.audio_active_frames * 100) / frames.max(1),
                        ),
                        _ => String::new(),
                    };
                    eprintln!(
                        "[{done:3}/{total}] {tag:8} {why:11} {name:<44} nb={:2} uq={:2} tu={:2} ta={:3}% si={:2} aud={:3}% flt={:3} to={:2} pc=0x{:08X} ({:.0}fps){ref_info}",
                        o.nb_frames,
                        o.unique_frames,
                        o.tail_unique,
                        o.tail_audio_pct,
                        o.stuck_irq_samples,
                        aud,
                        o.faults.min(999),
                        o.tty_timeouts,
                        o.final_pc,
                        o.fps,
                    );
                } else if let Err(e) = &ours {
                    eprintln!("[{done:3}/{total}] ERR      {name}: {e}");
                }
                results.lock().unwrap().push((name, ours, ref_res));
            });
        }
    });

    let mut rows = results.into_inner().unwrap();
    rows.sort_by(|a, b| a.0.cmp(&b.0));

    let mut ok_n = 0usize;
    let mut bios_gaps = Vec::<String>::new();
    let mut hw_bugs = Vec::<String>::new();
    let mut warns = Vec::<String>::new();
    let mut unimpl_freq = std::collections::BTreeMap::<u16, usize>::new();

    for (name, ours, ref_res) in &rows {
        let Ok(o) = ours else {
            warns.push(format!("{name}: open/run error"));
            continue;
        };
        for &c in &o.unimpl_bios {
            *unimpl_freq.entry(c).or_default() += 1;
        }
        let oh = is_healthy(o, frames);
        let aud = (o.audio_active_frames * 100) / frames.max(1);
        let why = hang_reason(o, frames).unwrap_or("ok");
        let unimpl_str: Vec<String> = o.unimpl_bios.iter().map(|&c| format_bios_code(c)).collect();
        let detail = format!(
            "{name} [{why}]: nb={} uq={} tu={} tlba={} ta={}% si={} aud={aud}% pk={} clp={} spu={}K lba={}(@{}) irq={:.1}/f faults={} to={} ({}) pc=0x{:08X} res={}x{} unimpl=[{}]",
            o.nb_frames,
            o.unique_frames,
            o.tail_unique,
            o.tail_lba_moves,
            o.tail_audio_pct,
            o.stuck_irq_samples,
            o.audio_peak,
            o.audio_clipped,
            o.spu_nz / 1024,
            o.lba_moves,
            o.final_lba,
            o.irqs_per_frame,
            o.faults,
            o.tty_timeouts,
            o.tty_sample,
            o.final_pc,
            o.final_res.0,
            o.final_res.1,
            unimpl_str.join(","),
        );
        match ref_res {
            Some(Ok(r)) => {
                let rh = is_healthy(r, frames);
                let r_aud = (r.audio_active_frames * 100) / frames.max(1);
                let r_why = hang_reason(r, frames).unwrap_or("ok");
                if oh {
                    ok_n += 1;
                } else if rh {
                    bios_gaps.push(format!(
                        "{detail} || REF[{r_why}](nb={} uq={} tu={} tlba={} ta={}% si={} aud={r_aud}% lba={} pc=0x{:08X})",
                        r.nb_frames,
                        r.unique_frames,
                        r.tail_unique,
                        r.tail_lba_moves,
                        r.tail_audio_pct,
                        r.stuck_irq_samples,
                        r.lba_moves,
                        r.final_pc
                    ));
                } else {
                    hw_bugs.push(format!(
                        "{detail} || REF[{r_why}](nb={} uq={} tu={} tlba={} ta={}% si={} aud={r_aud}% lba={} pc=0x{:08X})",
                        r.nb_frames,
                        r.unique_frames,
                        r.tail_unique,
                        r.tail_lba_moves,
                        r.tail_audio_pct,
                        r.stuck_irq_samples,
                        r.lba_moves,
                        r.final_pc,
                    ));
                }
            }
            _ => {
                if oh {
                    ok_n += 1;
                } else {
                    warns.push(detail);
                }
            }
        }
    }

    println!("\n=== SWEEP SUMMARY ({total} discs in {:.1}s) ===", t0.elapsed().as_secs_f64());
    println!(
        "OK: {ok_n}  |  BIOS_GAP (ref ok, ours fail): {}  |  HW_BUG (both fail): {}  |  WARN: {}",
        bios_gaps.len(),
        hw_bugs.len(),
        warns.len()
    );
    if !bios_gaps.is_empty() {
        println!("\n--- BIOS_GAP ({}) ---", bios_gaps.len());
        for line in &bios_gaps {
            println!("  {line}");
        }
    }
    if !hw_bugs.is_empty() {
        println!("\n--- HW_BUG ({}) ---", hw_bugs.len());
        for line in &hw_bugs {
            println!("  {line}");
        }
    }
    if !warns.is_empty() {
        println!("\n--- WARN ({}) ---", warns.len());
        for line in &warns {
            println!("  {line}");
        }
    }
    if !unimpl_freq.is_empty() {
        let mut ranked: Vec<(u16, usize)> = unimpl_freq.into_iter().collect();
        ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
        println!("\n--- TOP UNIMPLEMENTED BIOS CALLS ---");
        for (code, cnt) in ranked.iter().take(20) {
            println!("  {} : {cnt} games", format_bios_code(*code));
        }
    }

    ExitCode::SUCCESS
}

#[cfg(feature = "firmware")]
fn compare_bios(args: &[String]) -> ExitCode {
    let mut disc_path: Option<&str> = None;
    let mut fw_path: Option<&str> = None;
    let mut boot_frames: usize = 600;
    let mut frames: usize = 300;
    let mut detail: usize = 5;
    let mut only: Option<u32> = None;
    let mut presses: Vec<(u32, u32, u16)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--firmware" => {
                i += 1;
                fw_path = args.get(i).map(String::as_str);
            }
            "--press" => {
                i += 1;
                match args.get(i).map(|s| parse_press_spec(s)) {
                    Some(Ok(spec)) => presses.push(spec),
                    Some(Err(e)) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                    None => {
                        eprintln!("--press requires start:dur:buttons");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--boot-frames" => {
                i += 1;
                boot_frames = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(600);
            }
            "--frames" => {
                i += 1;
                frames = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(300);
            }
            "--detail" => {
                i += 1;
                detail = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(5);
            }
            "--only" => {
                i += 1;
                only = args
                    .get(i)
                    .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok());
            }
            p if !p.starts_with('-') => disc_path = Some(p),
            other => {
                eprintln!("compare-bios: unknown flag '{other}'");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(disc_str), Some(fw_str)) = (disc_path, fw_path) else {
        eprintln!(
            "usage: ps1emu-dev compare-bios <disc> --firmware <bios.bin> [--boot-frames 600] [--frames 300] [--only 0xA043] [--press start:dur:buttons]"
        );
        return ExitCode::FAILURE;
    };
    let disc = match open_disc_any(Path::new(disc_str)) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("failed to open disc '{disc_str}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let fw = match std::fs::read(fw_str) {
        Ok(b) if b.len() == ps1_bios::BIOS_ROM_BYTES => b,
        Ok(b) => {
            eprintln!("firmware size mismatch: got {} bytes", b.len());
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("failed to read firmware '{fw_str}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let _ = forge_firmware::identify(&fw, &[]);
    if let Err(e) = compare::run(disc, &fw, boot_frames, frames, detail, only, &presses) {
        eprintln!("compare-bios failed: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
