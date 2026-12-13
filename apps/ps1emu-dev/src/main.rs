//! Developer CLI for ps1emu: external test suite runners, PS-X EXE sideloader,
//! benchmarks, and diagnostics.
#![forbid(unsafe_code)]

use std::process::ExitCode;

use ps1emu_core::{MAIN_RAM_BYTES, Region, System};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("ps1emu-dev: PlayStation developer CLI");
        println!("Commands:");
        println!("  info    Show core hardware configuration");
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "info" => {
            let sys = System::new(Region::Ntsc, Default::default());
            println!(
                "ps1emu-dev: region={:?} ram={} KiB vram={} KiB spu_ram={} KiB reset_pc=0x{:08X}",
                sys.region,
                MAIN_RAM_BYTES / 1024,
                (sys.gpu.vram().len() * 2) / 1024,
                sys.spu.ram().len() / 1024,
                sys.cpu.pc,
            );
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("ps1emu-dev: unknown command '{other}'");
            ExitCode::FAILURE
        }
    }
}
