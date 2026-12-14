//! Boundary comparison against a developer's own PlayStation BIOS dump using
//! `forge-firmware` (`guides/firmware.md`).
//!
//! Compiled only when `--features firmware` is passed to `ps1emu-dev`. Never enabled in default,
//! app, lab, or published builds.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use forge_firmware::{Call, Memory, Options, Register, Watched};
use ps1_bios::Bios;
use ps1_cdrom::{CdRegion, Disc};
use ps1emu_core::{BusState, PowerOn, Region, System};

/// A `System` paired with a shared cloneable disc handle implementing [`Watched`].
pub struct WatchedSystem {
    sys: System,
    frame_cycles: u64,
}

impl WatchedSystem {
    pub fn new(disc: Disc, firmware_rom: &[u8], region: Region) -> Self {
        let mut sys = System::new(region, PowerOn::default());
        sys.bus.cdrom.set_region(match region {
            Region::Ntsc => CdRegion::NtscU,
            Region::Pal => CdRegion::Pal,
        });
        sys.bus.cdrom.insert_shared_disc(Arc::new(Mutex::new(disc)));
        sys.bus.bios.rom_mut().copy_from_slice(firmware_rom);
        sys.bus.bios.disable_traps();
        let frame_cycles =
            u64::from(sys.bus.lines_per_frame()) * BusState::cycles_per_line_for(region);
        Self { sys, frame_cycles }
    }
}

impl Clone for WatchedSystem {
    fn clone(&self) -> Self {
        Self { sys: self.sys.clone_shared(), frame_cycles: self.frame_cycles }
    }
}

#[inline]
fn phys_addr(vaddr: u32) -> u32 {
    if vaddr < 0xC000_0000 { vaddr & 0x1FFF_FFFF } else { vaddr }
}

impl Watched for WatchedSystem {
    fn begin_frame(&mut self, input: u32) -> u64 {
        self.sys.bus.audio_samples.clear();
        self.sys.set_controller_state(0, !(input as u16), [0x80; 4]);
        self.sys.cpu.cycles.saturating_add(self.frame_cycles)
    }

    fn end_frame(&mut self) {
        self.sys.bus.current_cycle = self.sys.cpu.cycles;
        self.sys.bus.service_events(self.sys.cpu.cycles);
    }

    fn step(&mut self) -> bool {
        self.sys.step_instruction()
    }

    fn cycles(&self) -> u64 {
        self.sys.cpu.cycles
    }

    fn frame_cycles(&self) -> u64 {
        self.frame_cycles
    }

    fn pc(&self) -> u32 {
        self.sys.cpu.pc
    }

    fn sp(&self) -> u32 {
        self.sys.cpu.regs[29] & 0x001F_FFFF
    }

    fn in_firmware(&self, address: u32) -> bool {
        let p = phys_addr(address);
        (0x1FC0_0000..0x1FC8_0000).contains(&p) || p < 0x0001_0000
    }

    fn entered(&self, from: u32) -> Option<Call> {
        if self.in_firmware(from) {
            return None;
        }
        let p = phys_addr(self.sys.cpu.pc);
        if matches!(p, 0x0000_00A0 | 0x0000_00B0 | 0x0000_00C0) {
            let func = self.sys.cpu.regs[9] & 0xFF;
            let entry = ((p & 0xFF) << 8) | func;
            Some(Call { entry, from, back: self.sp() })
        } else {
            None
        }
    }

    fn registers(&self) -> Vec<Register> {
        let r = &self.sys.cpu.regs;
        vec![
            Register { name: "v0", value: u64::from(r[2]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "v1", value: u64::from(r[3]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s0", value: u64::from(r[16]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s1", value: u64::from(r[17]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s2", value: u64::from(r[18]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s3", value: u64::from(r[19]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s4", value: u64::from(r[20]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s5", value: u64::from(r[21]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s6", value: u64::from(r[22]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "s7", value: u64::from(r[23]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "gp", value: u64::from(r[28]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "sp", value: u64::from(r[29]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "fp", value: u64::from(r[30]), bytes: 4, compared: 0xFFFF_FFFF },
            Register { name: "ra", value: u64::from(r[31]), bytes: 4, compared: 0xFFFF_FFFF },
            Register {
                name: "sr",
                value: u64::from(self.sys.cpu.cop0.sr),
                bytes: 4,
                compared: 0x4000_0401,
            },
        ]
    }

    fn take_registers(&mut self, from: &Self) {
        let s = &from.sys.cpu.regs;
        let d = &mut self.sys.cpu.regs;
        d[2] = s[2];
        d[3] = s[3];
        d[16..24].copy_from_slice(&s[16..24]);
        d[28..32].copy_from_slice(&s[28..32]);
        self.sys.cpu.cop0.sr = from.sys.cpu.cop0.sr;
    }

    fn memories(&self) -> Vec<Memory<'_>> {
        // Compare user/game RAM (0x0001_0000..0x0020_0000), leaving BIOS-private kernel RAM
        // (0x0000_0000..0x0000_FFFF) out of direct byte diffs.
        vec![Memory {
            name: "ram",
            base: 0x0001_0000,
            bytes: Cow::Borrowed(&self.sys.bus.ram[0x0001_0000..]),
            stack: true,
            followed: true,
        }]
    }

    fn take_memory(&mut self, name: &str, from: &Self) {
        if name == "ram" {
            self.sys.bus.ram[0x0001_0000..].copy_from_slice(&from.sys.bus.ram[0x0001_0000..]);
        }
    }

    fn note_reads(&mut self) {
        self.sys.bus.watched_bios_reads.clear();
        self.sys.bus.watch_bios_reads = true;
    }

    fn take_reads(&mut self) -> Vec<u32> {
        self.sys.bus.watch_bios_reads = false;
        std::mem::take(&mut self.sys.bus.watched_bios_reads)
    }

    fn firmware_byte(&self, address: u32) -> u8 {
        self.sys.bus.bios.rom()[(address & 0x0007_FFFF) as usize]
    }

    fn use_ours(&mut self) {
        let p = phys_addr(self.sys.cpu.pc);
        let table = match p {
            0x0000_00A0 => 0u32,
            0x0000_00B0 => 1u32,
            0x0000_00C0 => 2u32,
            _ => return,
        };
        let func = self.sys.cpu.regs[9] & 0xFF;
        self.sys.bus.bios = Bios::new();
        self.sys.cpu.icache.reset();
        self.sys.cpu.set_pc(ps1_bios::rom::stub_addr(table, func));
    }
}

/// Run `forge_firmware::compare` on `disc` using `firmware_rom` for `frames` frames
/// after fast-forwarding `boot_frames` frames of console boot animation.
pub fn run(
    mut disc: Disc,
    firmware_rom: &[u8],
    boot_frames: usize,
    frames: usize,
    detail: usize,
    only: Option<u32>,
    presses: &[(u32, u32, u16)],
) -> Result<(), String> {
    // Buttons held on a frame counted from power-on, as `boot-disc --press` counts them.
    let held = |frame: usize| -> u16 {
        presses
            .iter()
            .filter(|&&(start, len, _)| frame >= start as usize && frame < (start + len) as usize)
            .fold(0, |all, &(_, _, mask)| all | mask)
    };
    let region = ps1emu_core::detect_disc_region(&mut disc).unwrap_or(Region::Ntsc);
    let mut machine = WatchedSystem::new(disc, firmware_rom, region);
    for frame in 0..boot_frames {
        machine.sys.set_controller_state(0, !held(frame), [0x80; 4]);
        machine.sys.step_frame();
    }
    let opts = Options {
        frames,
        detail,
        only,
        budget: 60,
        follow: 15,
        followed: 2,
        digits: 4,
        ..Options::default()
    };
    let report = forge_firmware::compare(
        &mut machine,
        &|frame| u32::from(held(boot_frames + frame - 1)),
        &opts,
    );
    print!("{}", report.text());
    Ok(())
}
