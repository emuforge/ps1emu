//! Developer CLI for ps1emu: external test suite runners, PS-X EXE sideloader,
//! benchmarks, and diagnostics.
#![forbid(unsafe_code)]

use std::io::Write;
use std::process::ExitCode;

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
