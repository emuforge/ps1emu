//! Developer CLI for ps1emu: external test suite runners, PS-X EXE sideloader,
//! benchmarks, and diagnostics.
#![forbid(unsafe_code)]

use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;

use ps1_cdrom::{Cdrom, Disc, SECTOR};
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
            ExitCode::SUCCESS
        }
        "run-exe" => run_exe(&args[1..]),
        "disc-info" => disc_info(&args[1..]),
        "boot-disc" => boot_disc(&args[1..]),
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
    println!("    --dump-vram <out.ppm>                 Write 1024x512 RGB PPM of VRAM at end");
    println!("    --dump-screen <out.ppm>               Write active display RGB PPM at end");
    println!(
        "  disc-info <file.chd|.cue|.zip|.disk1>   Inspect tracks, ISO-9660 volume, and SYSTEM.CNF"
    );
    println!(
        "  boot-disc [disc] [options]              Boot a disc from reset (built-in BIOS by default)"
    );
    println!("    --frames N                            Number of frames to run (default 300)");
    println!("    --dump-vram <out.ppm>                 Write 1024x512 RGB PPM of VRAM at end");
    println!("    --dump-screen <out.ppm>               Write active display RGB PPM at end");
    #[cfg(feature = "firmware")]
    println!(
        "    --firmware <bios.bin>                 Local dev only: run developer's own 512 KiB BIOS dump"
    );
}

fn run_exe(args: &[String]) -> ExitCode {
    let mut exe_path: Option<&str> = None;
    let mut frames: u32 = 120;
    let mut dump_vram: Option<&str> = None;
    let mut dump_screen: Option<&str> = None;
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

    if let Some(out_path) = dump_vram {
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
        let (w, h) = sys.bus.gpu.read_display_rgb24(&mut rgb);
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
    println!("sectors: {}  tracks: {}", cd.disc_sectors(), cd.disc_tracks().len());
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
    let mut trace_bios = false;
    let mut trace_hw = false;
    let mut presses: Vec<(u32, u32, u16)> = Vec::new();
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
            "--state" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("--state requires a path");
                    return ExitCode::FAILURE;
                }
                state_path = Some(&args[i]);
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
    let mut stdout = std::io::stdout().lock();
    let start = std::time::Instant::now();
    for frame in 0..frames {
        let mut pressed = 0u16;
        for &(s, d, mask) in &presses {
            if frame >= s && frame < s + d {
                pressed |= mask;
            }
        }
        sys.set_controller_state(0, !pressed, [0x80; 4]);
        sys.step_frame();
        if dump_wav.is_some() {
            wav_samples.extend_from_slice(sys.audio());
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
    let (w, h) = sys.bus.gpu.read_display_rgb24(&mut screen_rgb);
    let non_black = screen_rgb.as_chunks::<3>().0.iter().filter(|p| **p != [0, 0, 0]).count();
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
    }

    if let Some(out_path) = dump_vram {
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
