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

fn boot_disc(args: &[String]) -> ExitCode {
    let mut disc_path: Option<&str> = None;
    let mut frames: u32 = 300;
    let mut dump_vram: Option<&str> = None;
    let mut dump_screen: Option<&str> = None;
    let mut trace_bios = false;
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
            "--trace-bios" => trace_bios = true,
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

    let mut stdout = std::io::stdout().lock();
    let start = std::time::Instant::now();
    for _ in 0..frames {
        sys.step_frame();
        let tty = sys.take_tty();
        if !tty.is_empty() {
            let _ = stdout.write_all(&tty);
            let _ = stdout.flush();
        }
    }
    let elapsed = start.elapsed();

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
