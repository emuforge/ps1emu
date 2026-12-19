//! Built-in MPL-2.0 PlayStation BIOS replacement (`512 KiB` emitted MIPS R3000A ROM
//! image plus Rust service handlers).
//!
//! No proprietary BIOS file is shipped or required. See `docs/hw/bios.md` for
//! the provenance and observation log of every implemented service.
#![forbid(unsafe_code)]

pub mod kernel;
pub mod rom;

use kernel::KernelState;

/// PlayStation BIOS ROM window size in bytes (512 KiB at `0x1FC0_0000`).
pub const BIOS_ROM_BYTES: usize = 512 * 1024;

/// Host console interface exposed to `ps1-bios` service handlers.
///
/// Implemented by `ps1emu-core::BusState` so `ps1-bios` stays decoupled from
/// hardware crate internals.
pub trait BiosHost {
    /// Immutable view of all 32 MIPS general-purpose registers.
    fn regs(&self) -> &[u32; 32];
    /// Mutable view of all 32 MIPS general-purpose registers.
    fn regs_mut(&mut self) -> &mut [u32; 32];
    /// Current `(HI, LO)` multiply/divide registers.
    fn hi_lo(&self) -> (u32, u32);
    /// Set `(HI, LO)` multiply/divide registers.
    fn set_hi_lo(&mut self, hi: u32, lo: u32);
    /// Current program counter.
    fn pc(&self) -> u32;
    /// Redirect execution to `pc` (clearing branch delay pipeline).
    fn set_pc(&mut self, pc: u32);
    /// Current COP0 Status Register (`SR`).
    fn sr(&self) -> u32;
    /// Update COP0 Status Register (`SR`).
    fn set_sr(&mut self, sr: u32);
    /// Current COP0 Cause Register.
    fn cause(&self) -> u32;
    /// Current COP0 Exception Program Counter (`EPC`).
    fn epc(&self) -> u32;
    /// Update COP0 Exception Program Counter (`EPC`).
    fn set_epc(&mut self, epc: u32);
    /// Flush and enable the CPU instruction cache.
    fn flush_icache(&mut self);

    /// Immutable view of Main RAM (2 MiB stock or 8 MiB expanded).
    fn ram(&self) -> &[u8];
    /// Mutable view of Main RAM (2 MiB stock or 8 MiB expanded).
    fn ram_mut(&mut self) -> &mut [u8];
    /// Notify any native CPU JIT that bytes `[start..start + len]` in Main RAM were overwritten.
    #[inline]
    fn mark_ram_dirty(&mut self, _start: usize, _len: usize) {}
    /// Immutable view of 1 KiB Scratchpad SRAM (`0x1F80_0000..0x1F80_03FF`).
    fn scratchpad(&self) -> &[u8];
    /// Mutable view of 1 KiB Scratchpad SRAM (`0x1F80_0000..0x1F80_03FF`).
    fn scratchpad_mut(&mut self) -> &mut [u8];

    /// Read a byte from virtual address `addr`, routing Scratchpad (`0x1F80_0000..0x1F80_03FF`)
    /// instead of aliasing it onto Main RAM `0x0000_0000..0x0000_03FF`.
    #[inline]
    fn mem_read8(&self, addr: u32) -> u8 {
        let phys = addr & 0x1FFF_FFFF;
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            self.scratchpad()[(phys & 0x3FF) as usize]
        } else {
            let ram = self.ram();
            let mask = (ram.len() - 1) as u32;
            ram[(phys & mask) as usize]
        }
    }

    /// Write a byte to virtual address `addr`, routing Scratchpad (`0x1F80_0000..0x1F80_03FF`)
    /// instead of clobbering kernel vectors/tables in Main RAM `0x0000_0000..0x0000_03FF`.
    #[inline]
    fn mem_write8(&mut self, addr: u32, val: u8) {
        let phys = addr & 0x1FFF_FFFF;
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            self.scratchpad_mut()[(phys & 0x3FF) as usize] = val;
        } else {
            let ram = self.ram_mut();
            let mask = (ram.len() - 1) as u32;
            let idx = (phys & mask) as usize;
            ram[idx] = val;
            self.mark_ram_dirty(idx, 1);
        }
    }

    /// Read a little-endian 32-bit word from virtual address `addr` (Scratchpad-aware).
    #[inline]
    fn mem_read32(&self, addr: u32) -> u32 {
        let phys = addr & 0x1FFF_FFFF;
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let idx = (phys & 0x3FC) as usize;
            u32::from_le_bytes(self.scratchpad()[idx..idx + 4].try_into().unwrap())
        } else {
            let ram = self.ram();
            let mask = ((ram.len() - 1) as u32) & !3;
            let idx = (phys & mask) as usize;
            u32::from_le_bytes(ram[idx..idx + 4].try_into().unwrap())
        }
    }

    /// Write a little-endian 32-bit word to virtual address `addr` (Scratchpad-aware).
    #[inline]
    fn mem_write32(&mut self, addr: u32, val: u32) {
        let phys = addr & 0x1FFF_FFFF;
        if (0x1F80_0000..0x1F80_0400).contains(&phys) {
            let idx = (phys & 0x3FC) as usize;
            self.scratchpad_mut()[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        } else {
            let ram = self.ram_mut();
            let mask = ((ram.len() - 1) as u32) & !3;
            let idx = (phys & mask) as usize;
            ram[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            self.mark_ram_dirty(idx, 4);
        }
    }

    /// Read `I_STAT` (`0x1F80_1070`).
    fn i_stat(&self) -> u16;
    /// Overwrite `I_STAT` (`0x1F80_1070`).
    fn set_i_stat(&mut self, val: u16);
    /// Read `I_MASK` (`0x1F80_1074`).
    fn i_mask(&self) -> u16;
    /// Overwrite `I_MASK` (`0x1F80_1074`).
    fn set_i_mask(&mut self, val: u16);

    /// Read a 32-bit hardware MMIO register at physical address `phys_addr`.
    fn io_read32(&mut self, phys_addr: u32) -> u32;
    /// Write a 32-bit hardware MMIO register at physical address `phys_addr`.
    fn io_write32(&mut self, phys_addr: u32, val: u32);
    /// Read a 16-bit hardware MMIO register at physical address `phys_addr`.
    fn io_read16(&mut self, phys_addr: u32) -> u16;
    /// Write a 16-bit hardware MMIO register at physical address `phys_addr`.
    fn io_write16(&mut self, phys_addr: u32, val: u16);

    /// Returns `true` if a CD-ROM disc is inserted and the lid is closed.
    fn cdrom_has_disc(&self) -> bool;
    /// Read a raw 2352-byte CD-ROM sector at 0-based LBA (`0` = MSF `00:02:00`).
    fn cdrom_read_raw_sector(&mut self, lba: u32, buf: &mut [u8; 2352]) -> bool;
    /// Bring the CD drive to rest as after a console's kernel has read a file itself:
    /// nothing queued, no response still to come and no drive interrupt waiting.
    fn cdrom_settle(&mut self);

    /// Poll controller `port` (`0` or `1`), returning `(id_lo, buttons_active_low, axes)` if attached.
    fn pad_poll(&self, port: usize) -> Option<(u8, u16, [u8; 4])>;

    /// Returns `true` if a memory card is present in `port` (`0` or `1`).
    fn memcard_present(&self, port: usize) -> bool;
    /// Returns `true` if the memory card in `port` still has its fresh-insert flag (FLAG bit 3) set.
    fn memcard_is_fresh(&self, _port: usize) -> bool {
        false
    }
    /// Clear the memory card's fresh-insert flag (FLAG bit 3) on `port`.
    fn memcard_clear_fresh(&mut self, _port: usize) {}
    /// Read a 128-byte frame (`0..1024`) from memory card `port`.
    fn memcard_read_frame(&self, port: usize, frame: usize, dst: &mut [u8; 128]) -> bool;
    /// Write a 128-byte frame (`0..1024`) to memory card `port`.
    fn memcard_write_frame(&mut self, port: usize, frame: usize, src: &[u8; 128]) -> bool;

    /// Append a byte to the developer TTY output stream.
    fn tty_write(&mut self, byte: u8);
}

/// Built-in PlayStation BIOS ROM image and kernel state.
#[derive(Clone)]
pub struct Bios {
    rom: Box<[u8; BIOS_ROM_BYTES]>,
    traps_enabled: bool,
    kernel: KernelState,
}

forge_state::state_struct!(Bios { kernel } skip { rom, traps_enabled });

impl Default for Bios {
    fn default() -> Self {
        Self::new()
    }
}

impl Bios {
    /// Generate the built-in 512 KiB BIOS ROM image and reset kernel state.
    pub fn new() -> Self {
        let mut rom: Box<[u8; BIOS_ROM_BYTES]> =
            vec![0u8; BIOS_ROM_BYTES].into_boxed_slice().try_into().expect("exact BIOS ROM size");
        rom::build_rom(&mut rom);
        Self { rom, traps_enabled: true, kernel: KernelState::new() }
    }

    /// Reset kernel runtime state while preserving the loaded ROM image.
    pub fn reset(&mut self) {
        self.kernel.reset();
    }

    /// Disable native `ps1-bios` ROM traps (used only by local developer firmware testing).
    pub fn disable_traps(&mut self) {
        self.traps_enabled = false;
    }

    /// Returns `true` when the built-in `ps1-bios` ROM traps are active.
    #[inline]
    pub fn traps_enabled(&self) -> bool {
        self.traps_enabled
    }

    /// Exception counters `[syscall, hook_entry_int, irq, fault]` recorded by `ps1-bios`.
    #[inline]
    pub fn exc_counts(&self) -> [u64; 4] {
        self.kernel.exc_counts
    }

    /// Deduplicated unimplemented BIOS calls `(table << 8) | func` (`0=A0, 1=B0, 2=C0`).
    #[inline]
    pub fn unimpl_calls(&self) -> &[u16] {
        &self.kernel.unimpl_calls
    }

    /// Format a summary of `A0`/`B0`/`C0` and exception call counts for diagnostics.
    pub fn format_call_summary(&self) -> String {
        let mut out = format!(
            "exc: syscall={} hook={} irq={} fault={}\n",
            self.kernel.exc_counts[0],
            self.kernel.exc_counts[1],
            self.kernel.exc_counts[2],
            self.kernel.exc_counts[3],
        );
        for (name, tbl) in [
            ("A0", &self.kernel.a0_counts),
            ("B0", &self.kernel.b0_counts),
            ("C0", &self.kernel.c0_counts),
        ] {
            let mut items = Vec::new();
            for (idx, &cnt) in tbl.iter().enumerate() {
                if cnt > 0 {
                    items.push(format!("{idx:02X}:{cnt}"));
                }
            }
            if !items.is_empty() {
                out.push_str(&format!("{name}: {}\n", items.join(" ")));
            }
        }
        for line in &self.kernel.diag_log {
            out.push_str(&format!("  {line}\n"));
        }
        out
    }

    /// Immutable view of the 512 KiB BIOS ROM bytes.
    #[inline]
    pub fn rom(&self) -> &[u8; BIOS_ROM_BYTES] {
        &self.rom
    }

    /// Mutable view of the 512 KiB BIOS ROM bytes.
    #[inline]
    pub fn rom_mut(&mut self) -> &mut [u8; BIOS_ROM_BYTES] {
        &mut self.rom
    }

    /// Install the real RAM kernel vectors (`0x80`, `0xA0`, `0xB0`, `0xC0`) and control
    /// block tables (`0x100..0x127`, `A0`/`B0`/`C0` tables, `TCB`, `EvCB`) into Main RAM.
    ///
    /// Called automatically on cold boot (`TRAP_BOOT`) and by `load_psx_exe` so sideloaded
    /// executables enjoy full `ps1-bios` IRQ/Event/HookEntryInt support.
    pub fn install_ram_kernel(&mut self, ram: &mut [u8], num_tcb: u32, num_evcb: u32) {
        self.kernel.install_ram_kernel(ram, num_tcb, num_evcb);
    }

    /// Handle a `BREAK code` executed inside BIOS ROM (`0xBFC0_0000..0xBFC8_0000`).
    ///
    /// Returns `true` when handled as a built-in `ps1-bios` trap.
    pub fn handle_trap<H: BiosHost>(&mut self, host: &mut H, code: u32) -> bool {
        if !self.traps_enabled || (code & 0xF_0000) != rom::TRAP_MAGIC_MASK {
            return false;
        }
        self.kernel.handle_trap(host, code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockHost {
        regs: [u32; 32],
        hi: u32,
        lo: u32,
        pc: u32,
        sr: u32,
        cause: u32,
        epc: u32,
        ram: Vec<u8>,
        scratchpad: Vec<u8>,
        i_stat: u16,
        i_mask: u16,
        cdrom_settled: u32,
        mc_present: [bool; 2],
        mc_fresh: [bool; 2],
        mc_data: [Vec<u8>; 2],
        tty: Vec<u8>,
        disc: Vec<(u32, [u8; 2048])>,
        gp1: Vec<u32>,
    }

    impl MockHost {
        fn new() -> Self {
            Self {
                regs: [0; 32],
                hi: 0,
                lo: 0,
                pc: 0xBFC0_0000,
                sr: 0x4000_0401,
                cause: 0,
                epc: 0,
                ram: vec![0u8; 2 * 1024 * 1024],
                scratchpad: vec![0u8; 1024],
                i_stat: 0,
                i_mask: 0,
                cdrom_settled: 0,
                mc_present: [false, false],
                mc_fresh: [true, true],
                mc_data: [vec![0u8; 128 * 1024], vec![0u8; 128 * 1024]],
                tty: Vec::new(),
                disc: Vec::new(),
                gp1: Vec::new(),
            }
        }
    }

    impl BiosHost for MockHost {
        fn regs(&self) -> &[u32; 32] {
            &self.regs
        }
        fn regs_mut(&mut self) -> &mut [u32; 32] {
            &mut self.regs
        }
        fn hi_lo(&self) -> (u32, u32) {
            (self.hi, self.lo)
        }
        fn set_hi_lo(&mut self, hi: u32, lo: u32) {
            self.hi = hi;
            self.lo = lo;
        }
        fn pc(&self) -> u32 {
            self.pc
        }
        fn set_pc(&mut self, pc: u32) {
            self.pc = pc;
        }
        fn sr(&self) -> u32 {
            self.sr
        }
        fn set_sr(&mut self, sr: u32) {
            self.sr = sr;
        }
        fn cause(&self) -> u32 {
            self.cause
        }
        fn epc(&self) -> u32 {
            self.epc
        }
        fn set_epc(&mut self, epc: u32) {
            self.epc = epc;
        }
        fn flush_icache(&mut self) {}
        fn ram(&self) -> &[u8] {
            &self.ram
        }
        fn ram_mut(&mut self) -> &mut [u8] {
            &mut self.ram
        }
        fn scratchpad(&self) -> &[u8] {
            &self.scratchpad
        }
        fn scratchpad_mut(&mut self) -> &mut [u8] {
            &mut self.scratchpad
        }
        fn i_stat(&self) -> u16 {
            self.i_stat
        }
        fn set_i_stat(&mut self, val: u16) {
            self.i_stat = val;
        }
        fn i_mask(&self) -> u16 {
            self.i_mask
        }
        fn set_i_mask(&mut self, val: u16) {
            self.i_mask = val;
        }
        fn io_read32(&mut self, _phys_addr: u32) -> u32 {
            0
        }
        fn io_write32(&mut self, phys_addr: u32, val: u32) {
            if phys_addr == 0x1F80_1814 {
                self.gp1.push(val);
            }
        }
        fn io_read16(&mut self, _phys_addr: u32) -> u16 {
            0
        }
        fn io_write16(&mut self, _phys_addr: u32, _val: u16) {}
        fn cdrom_has_disc(&self) -> bool {
            !self.disc.is_empty()
        }
        fn cdrom_read_raw_sector(&mut self, lba: u32, buf: &mut [u8; 2352]) -> bool {
            let Some((_, data)) = self.disc.iter().find(|(at, _)| *at == lba) else {
                return false;
            };
            buf[15] = 2;
            buf[24..24 + 2048].copy_from_slice(data);
            true
        }
        fn cdrom_settle(&mut self) {
            self.cdrom_settled += 1;
        }
        fn pad_poll(&self, port: usize) -> Option<(u8, u16, [u8; 4])> {
            if port == 0 { Some((0x41, 0xBFFF, [0x80; 4])) } else { None }
        }
        fn memcard_present(&self, port: usize) -> bool {
            self.mc_present.get(port).copied().unwrap_or(false)
        }
        fn memcard_is_fresh(&self, port: usize) -> bool {
            self.mc_fresh.get(port).copied().unwrap_or(false)
        }
        fn memcard_clear_fresh(&mut self, port: usize) {
            if let Some(f) = self.mc_fresh.get_mut(port) {
                *f = false;
            }
        }
        fn memcard_read_frame(&self, port: usize, frame: usize, dst: &mut [u8; 128]) -> bool {
            let off = frame * 128;
            if self.memcard_present(port) && off + 128 <= self.mc_data[port].len() {
                dst.copy_from_slice(&self.mc_data[port][off..off + 128]);
                true
            } else {
                false
            }
        }
        fn memcard_write_frame(&mut self, port: usize, frame: usize, src: &[u8; 128]) -> bool {
            let off = frame * 128;
            if self.memcard_present(port) && off + 128 <= self.mc_data[port].len() {
                self.mc_data[port][off..off + 128].copy_from_slice(src);
                self.mc_fresh[port] = false;
                true
            } else {
                false
            }
        }
        fn tty_write(&mut self, byte: u8) {
            self.tty.push(byte);
        }
    }

    #[test]
    fn rom_emits_reset_trap_and_ram_kernel_tables() {
        let mut bios = Bios::new();
        let first_word = u32::from_le_bytes(bios.rom()[0..4].try_into().unwrap());
        assert_eq!(first_word, rom::break_trap(rom::TRAP_BOOT));

        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let pcb_ptr = u32::from_le_bytes(host.ram[0x108..0x10C].try_into().unwrap());
        assert_eq!(pcb_ptr, rom::RAM_PCB_SLOT);
        let a0_entry0 = u32::from_le_bytes(host.ram[0x200..0x204].try_into().unwrap());
        assert_eq!(a0_entry0, rom::stub_addr(0, 0));
    }

    /// A path whose bytes are not text is looked up and not found; the kernel goes on.
    #[test]
    fn disc_path_with_bytes_that_are_not_text_is_not_found() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let path = b"ABCD\xFF\xFEEF\0";
        host.ram[0x2000..0x2000 + path.len()].copy_from_slice(path);
        host.regs[4] = 0x8000_2000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xA4));
        assert_eq!(host.regs[2], 0xFFFF_FFFF);
    }

    /// A file name that the caller keeps in the scratchpad is read from there: a search of
    /// the memory card for such a name recognizes `bu00:` and delivers `HwCARD` (`EvSpIOE`).
    #[test]
    fn file_name_in_the_scratchpad_is_read_from_the_scratchpad() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Open and enable a NoCallback HwCARD IOE event (0xF000_0011, 0x0004).
        host.regs[4] = 0xF000_0011;
        host.regs[5] = 0x0004;
        host.regs[6] = 0x2000;
        host.regs[7] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x08));
        let hw_ev = host.regs[2];
        host.regs[4] = hw_ev;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0C));

        let name = b"bu00:*\0";
        host.scratchpad[0x248..0x248 + name.len()].copy_from_slice(name);
        host.regs[4] = 0x1F80_0248;
        host.regs[5] = 0x1F80_0268;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x42));
        assert_eq!(host.regs[2], 0);
        host.regs[4] = hw_ev;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
        assert_eq!(host.regs[2], 1);
    }

    /// A name without a leading backslash is looked up in the directory `chdir` set; a
    /// name with one is looked up from the root.
    #[test]
    fn chdir_sets_the_directory_for_relative_disc_paths() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // A disc with a directory SUB that holds GAME.EXE;1 at sector 30.
        let record = |name: &[u8], lba: u32, len: u32, is_dir: bool| {
            let mut dir = [0u8; 2048];
            dir[0] = 33 + name.len() as u8;
            dir[2..6].copy_from_slice(&lba.to_le_bytes());
            dir[10..14].copy_from_slice(&len.to_le_bytes());
            dir[25] = if is_dir { 2 } else { 0 };
            dir[32] = name.len() as u8;
            dir[33..33 + name.len()].copy_from_slice(name);
            dir
        };
        let mut pvd = [0u8; 2048];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[156 + 2..156 + 6].copy_from_slice(&18u32.to_le_bytes());
        pvd[156 + 10..156 + 14].copy_from_slice(&2048u32.to_le_bytes());
        host.disc = vec![
            (16, pvd),
            (18, record(b"SUB", 19, 2048, true)),
            (19, record(b"GAME.EXE;1", 30, 4096, false)),
        ];
        let get_lbn = |bios: &mut Bios, host: &mut MockHost, path: &[u8]| {
            host.ram[0x2000..0x2000 + path.len()].copy_from_slice(path);
            host.ram[0x2000 + path.len()] = 0;
            host.regs[4] = 0x8000_2000;
            assert!(bios.handle_trap(host, rom::TRAP_A0_BASE + 0xA4));
            host.regs[2]
        };

        assert_eq!(get_lbn(&mut bios, &mut host, b"cdrom:GAME.EXE;1"), 0xFFFF_FFFF);
        assert_eq!(get_lbn(&mut bios, &mut host, b"cdrom:\\SUB\\GAME.EXE;1"), 30);

        let dir = b"cdrom:\\SUB\0";
        host.ram[0x2100..0x2100 + dir.len()].copy_from_slice(dir);
        host.regs[4] = 0x8000_2100;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x40));

        assert_eq!(get_lbn(&mut bios, &mut host, b"cdrom:GAME.EXE;1"), 30);
        assert_eq!(get_lbn(&mut bios, &mut host, b"cdrom:\\GAME.EXE;1"), 0xFFFF_FFFF);
        assert_eq!(get_lbn(&mut bios, &mut host, b"cdrom:\\SUB\\GAME.EXE;1"), 30);
    }

    #[test]
    fn open_enable_deliver_and_test_event_roundtrip() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // OpenEvent(0xF000_0001, 0x0002, 0x2000, 0)
        host.regs[4] = 0xF000_0001;
        host.regs[5] = 0x0002;
        host.regs[6] = 0x2000;
        host.regs[7] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x08));
        let handle = host.regs[2];
        assert_eq!(handle, 0xF100_0000);

        // EnableEvent
        host.regs[4] = handle;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0C));

        // DeliverEvent
        host.regs[4] = 0xF000_0001;
        host.regs[5] = 0x0002;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x07));

        // First TestEvent returns 1 and resets status to Enabled; second returns 0.
        host.regs[4] = handle;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
        assert_eq!(host.regs[2], 1);
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
        assert_eq!(host.regs[2], 0);
    }

    #[test]
    fn open_and_change_thread_preserve_rfe_interrupt_enable() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // OpenThread(pc=0x8002_0000, sp=0x801F_0000, gp=0x8003_0000)
        host.regs[4] = 0x8002_0000;
        host.regs[5] = 0x801F_0000;
        host.regs[6] = 0x8003_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0E));
        let handle = host.regs[2];
        assert_eq!(handle, 0xFF00_0001);

        // ChangeThread(handle): shifts caller SR IEc->IEp and loads child SR with IEp=1 for rfe.
        host.sr = 0x4000_0401;
        host.regs[31] = 0x8001_2340;
        host.regs[4] = handle;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x10));
        assert_eq!(host.pc, rom::RFE_EXIT_PC);
        assert_eq!(host.regs[26], 0x8002_0000); // $k0 = child entry PC
        assert_eq!(host.sr & 0x0404, 0x0404); // IM2 + IEp set so rfe enables IEc
    }

    #[test]
    fn pad_dr_returns_active_low_byte_swapped_halfwords() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // PAD_init2(0x2000_0001, dest = 0x8000_9000, 0, 0)
        host.regs[4] = 0x2000_0001;
        host.regs[5] = 0x8000_9000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x15));

        // PAD_dr(): port 0 has active-low 0xBFFF (Cross pressed -> bit 14 = 0) -> swapped 0xFFBF;
        // port 1 disconnected -> 0xFFFF.
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x16));
        assert_eq!(host.regs[2], 0xFFFF_FFBF);
        let stored = u32::from_le_bytes(host.ram[0x9000..0x9004].try_into().unwrap());
        assert_eq!(stored, 0xFFFF_FFBF);
    }

    #[test]
    fn set_mem_a0_9f_does_not_clobber_ram_and_get_conf_is_a0_9d() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Sentinel bytes at address 0x0000..0x0010 must remain untouched by A(9Fh) SetMem(2).
        host.ram[0..16].fill(0xAA);
        host.regs[4] = 2;
        host.regs[5] = 0x8000_0004;
        host.regs[6] = 0x8000_0008;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x9F));
        assert_eq!(&host.ram[0..16], &[0xAA; 16]);

        // A(9Dh) GetConf writes (num_evcb, num_tcb, stack_top) to the provided pointers.
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001_0004;
        host.regs[6] = 0x8001_0008;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x9D));
        assert_eq!(u32::from_le_bytes(host.ram[0x10000..0x10004].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(host.ram[0x10004..0x10008].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(host.ram[0x10008..0x1000C].try_into().unwrap()), 0x801F_FF00);
    }

    #[test]
    fn change_clear_rcnt_auto_clear_skips_hook_entry_int() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Install a HookEntryInt jump buffer at 0x8001_1000 pointing to 0x8002_0000.
        host.ram[0x11000..0x11004].copy_from_slice(&0x8002_0000u32.to_le_bytes());
        host.ram[0x11004..0x11008].copy_from_slice(&0x8001_2000u32.to_le_bytes());
        host.regs[4] = 0x8001_1000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x19));

        // Timer 1 (t=1) defaults to auto-clear=true: IRQ5 should ack I_STAT and skip HookEntryInt.
        host.i_stat = 1 << 5;
        host.i_mask = 1 << 5;
        host.cause = 0;
        host.pc = rom::EXC_HANDLER_PC;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.i_stat, 0);
        assert_eq!(host.regs[8], 0); // $t0 == 0 -> exit via TRAP_EXC_RFE
        assert_ne!(host.pc, 0x8002_0000);

        // Disable auto-clear for VBlank (t=3) via C(0Ah): IRQ0 must stay set and enter HookEntryInt.
        host.regs[4] = 3;
        host.regs[5] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_C0_BASE + 0x0A));
        assert_eq!(host.regs[2], 1); // previous flag was 1
        host.i_stat = 1 << 0;
        host.i_mask = 1 << 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.i_stat, 1 << 0);
        assert_eq!(host.pc, 0x8002_0000);
    }

    #[test]
    fn start_pad_and_start_card_return_with_interrupts_enabled() {
        // StartPAD (`B(13h)`) and StartCARD (`B(4Bh)`) called inside a critical section
        // (`SR = 0x4000_0000`) return with `IEc` and `IM2` set; InitPAD and InitCARD do not.
        for (func, enables) in [(0x12u32, false), (0x13, true), (0x4A, false), (0x4B, true)] {
            let mut bios = Bios::new();
            let mut host = MockHost::new();
            bios.install_ram_kernel(&mut host.ram, 4, 16);
            host.set_sr(0x4000_0000);
            host.regs[4] = 0;
            host.regs[5] = 0;
            host.regs[6] = 0;
            host.regs[7] = 0;
            assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + func));
            let want = if enables { 0x4000_0401 } else { 0x4000_0000 };
            assert_eq!(host.sr(), want, "B({func:02X}h)");
        }
    }

    #[test]
    fn pads_are_read_when_they_are_started_before_their_buffers_are_given() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x13)); // StartPad
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 4;
        host.regs[6] = 0x8001_0022;
        host.regs[7] = 4;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x12)); // InitPad
        assert_eq!(host.ram[0x1_0000..0x1_0004], [0; 4], "cleared");
        (host.i_stat, host.i_mask, host.cause) = (1, 1, 0);
        host.pc = rom::EXC_HANDLER_PC;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.ram[0x1_0000..0x1_0004], [0x00, 0x41, 0xFF, 0xBF]);
        assert_eq!(host.ram[0x1_0022], 0xFF, "nothing is in port 2");
    }

    #[test]
    fn deliver_event_runs_a_handler_before_it_returns() {
        // `B(07h) DeliverEvent` on an event opened with a handler (mode `0x1000`) goes on to
        // the ROM loop that calls the handler, and comes back to the caller after it.
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        host.regs[4] = 0xF000_0003;
        host.regs[5] = 0x0020;
        host.regs[6] = 0x1000;
        host.regs[7] = 0x8001_5710;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x08));
        host.regs[4] = host.regs[2];
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0C));

        host.set_pc(0x8001_0000);
        host.regs[4] = 0xF000_0003;
        host.regs[5] = 0x0020;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x07));
        assert_eq!(host.pc(), rom::DELIVER_EVENT_PC);
        assert!(bios.handle_trap(&mut host, rom::TRAP_DELIVER_NEXT));
        assert_eq!(host.regs[8], 0x8001_5710);
        assert!(bios.handle_trap(&mut host, rom::TRAP_DELIVER_NEXT));
        assert_eq!(host.regs[8], 0);

        // No event open for it: the call returns at once.
        host.set_pc(0x8001_0000);
        host.regs[5] = 0x0040;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x07));
        assert_eq!(host.pc(), 0x8001_0000);
    }

    #[test]
    fn malloc_uses_freed_blocks_again_and_leaves_a_mark_when_it_fails() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let word = |host: &MockHost, at: usize| {
            u32::from_le_bytes(host.ram[at..at + 4].try_into().unwrap())
        };
        let mut call = |host: &mut MockHost, func: u32, a0: u32, a1: u32| {
            host.regs[4] = a0;
            host.regs[5] = a1;
            assert!(bios.handle_trap(host, rom::TRAP_A0_BASE + func));
            host.regs[2]
        };
        // InitHeap(0x8010_0000, 0x1000)
        call(&mut host, 0x39, 0x8010_0000, 0x1000);

        // Too large: fails, leaves the mark and moves on by one word.
        assert_eq!(call(&mut host, 0x33, 0x2000, 0), 0);
        assert_eq!(word(&host, 0x10_0000), 0xFFFF_FFFE);

        // The block starts after its 4-byte header, and the mark follows it.
        let a = call(&mut host, 0x33, 0x800, 0);
        assert_eq!(a, 0x8010_0008);
        assert_eq!(word(&host, 0x10_0004), 0x800);
        assert_eq!(word(&host, 0x10_0808), 0xFFFF_FFFE);

        // free sets bit 0 of the header; the same size gets the same block back.
        call(&mut host, 0x34, a, 0);
        assert_eq!(word(&host, 0x10_0004), 0x801);
        assert_eq!(call(&mut host, 0x33, 0x800, 0), a);
        assert_eq!(word(&host, 0x10_0004), 0x800);

        // A smaller request splits the freed block, and the rest stays free.
        call(&mut host, 0x34, a, 0);
        assert_eq!(call(&mut host, 0x33, 0x28, 0), a);
        assert_eq!(word(&host, 0x10_0004), 0x28);
        assert_eq!(word(&host, 0x10_0030), (0x800 - 0x28 - 4) | 1);
        assert_eq!(call(&mut host, 0x33, 0x100, 0), a + 0x28 + 4);

        // Two neighbours that were freed are joined for a request neither could hold.
        call(&mut host, 0x34, a, 0);
        call(&mut host, 0x34, a + 0x28 + 4, 0);
        assert_eq!(call(&mut host, 0x33, 0x120, 0), a);
    }

    /// A game that tests the halfword at address 0 through a pointer it has not set yet
    /// must find it non-zero, as on a console, or it takes memory at 0 for a free buffer.
    /// A game that dereferences the word at address 0 as a pointer must also land on a
    /// zero byte in Main RAM rather than unmapped open bus (`0xFF`).
    #[test]
    fn ram_at_address_zero_is_not_empty_after_boot() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.ram[0..0x80].fill(0xAA);
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        assert_ne!(u16::from_le_bytes(host.ram[0..2].try_into().unwrap()), 0);
        let word0 = u32::from_le_bytes(host.ram[0..4].try_into().unwrap());
        assert_ne!(word0, 0);
        let phys = word0 & 0x1FFF_FFFF;
        assert!(phys < host.ram.len() as u32, "word at 0 must point into Main RAM");
        assert_eq!(host.ram[phys as usize], 0, "dereferencing word at 0 must read zero");
        assert_eq!(u32::from_le_bytes(host.ram[4..8].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(host.ram[8..12].try_into().unwrap()), 0);
    }

    #[test]
    fn strstr_does_not_find_an_empty_string() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        host.ram[0x1_0000..0x1_0008].copy_from_slice(b"\\GTO;1\0\0");
        host.ram[0x1_0010] = 0;

        // strstr("\\GTO;1", ""): a game asks this of each empty entry of a table of names.
        host.regs[2] = 1;
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001_0010;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x24));
        assert_eq!(host.regs[2], 0);

        // A string that is there is still found.
        host.ram[0x1_0010..0x1_0013].copy_from_slice(b"TO\0");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001_0010;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x24));
        assert_eq!(host.regs[2], 0x8001_0002);
    }

    #[test]
    fn pad_buffers_shorter_than_four_bytes_are_still_written() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // InitPAD(buf1, 2, buf2, 2), then StartPAD.
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 2;
        host.regs[6] = 0x8001_0020;
        host.regs[7] = 2;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x12));
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x13));

        // A pad in port 1 with nothing held but one button, and no pad in port 2.
        assert_eq!(host.ram[0x1_0000..0x1_0004], [0x00, 0x41, 0xFF, 0xBF]);
        assert_eq!(host.ram[0x1_0020], 0xFF);
    }

    #[test]
    fn change_clear_pad_after_start_pad_returns_one() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x22;
        host.regs[6] = 0x8001_0040;
        host.regs[7] = 0x22;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x12));

        // Before StartPAD the flag is off.
        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x5B));
        assert_eq!(host.regs[2], 0);

        // StartPAD turns it on, and ChangeClearPAD(0) answers what it was.
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x13));
        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x5B));
        assert_eq!(host.regs[2], 1);
        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x5B));
        assert_eq!(host.regs[2], 0);
    }

    #[test]
    fn code_reached_from_change_clear_pads_address_returns_and_traps_nothing() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let entry = u32::from_le_bytes(host.ram[0x600 + 0x5B * 4..][..4].try_into().unwrap());
        assert_eq!(entry, rom::stub_addr(1, 0x5B));
        let word = |at: u32| {
            let off = (at - rom::ROM_BASE) as usize;
            u32::from_le_bytes(bios.rom()[off..off + 4].try_into().unwrap())
        };
        // The call itself.
        assert_eq!(word(entry), rom::break_trap(rom::TRAP_B0_BASE + 0x5B));
        // A game's pad library calls entry + 884h and keeps entry + 894h for later. A call to
        // any word after the stub runs `jr $ra` within two instructions, and no `break`.
        for at in (entry + 12..entry + rom::B0_5B_SPAN).step_by(4) {
            let (w0, w1) = (word(at), word(at + 4));
            assert!(
                (w0 == rom::jr(31) && w1 == rom::nop()) || (w0 == rom::nop() && w1 == rom::jr(31)),
                "at +{:X}h",
                at - entry
            );
        }
        assert_eq!(word(entry + 0x884), rom::jr(31));
        assert_eq!(word(entry + 0x894), rom::jr(31));
    }

    #[test]
    fn bzero_and_memset_write_nothing_for_a_negative_length_or_a_null_pointer() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        host.ram[0x200..0x210].fill(0x5A);
        host.ram[0xF_8DD8..0xF_8DE8].fill(0x5A);
        let before = host.ram.clone();

        // bzero(0x800F_8DD8, 0x800F_8E00): an end address where the length belongs.
        host.regs[2] = 1;
        host.regs[4] = 0x800F_8DD8;
        host.regs[5] = 0x800F_8E00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x28));
        assert_eq!(host.regs[2], 0);
        assert!(host.ram == before);

        // memset(NULL, 0, 0x85E00)
        host.regs[4] = 0;
        host.regs[5] = 0;
        host.regs[6] = 0x8_5E00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x2B));
        assert_eq!(host.regs[2], 0);
        assert!(host.ram == before);

        // A plain call still clears.
        host.regs[4] = 0x800F_8DD8;
        host.regs[5] = 8;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x28));
        assert_eq!(
            host.ram[0xF_8DD8..0xF_8DE8],
            [0, 0, 0, 0, 0, 0, 0, 0, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A]
        );
    }

    #[test]
    fn card_info_returns_zero_while_the_call_before_it_is_pending() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // _card_info(0) starts; a second call before the next VBlank does not.
        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 0);
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAC));
        assert_eq!(host.regs[2], 0);

        // The VBlank that delivers its events ends it.
        host.i_stat = 1 << 0;
        host.i_mask = 1 << 0;
        host.cause = 0;
        host.pc = rom::EXC_HANDLER_PC;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
    }

    #[test]
    fn firstfile_on_memcard_does_not_leave_card_info_busy() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Open and enable a NoCallback HwCARD IOE event (0xF000_0011, 0x0004).
        host.regs[4] = 0xF000_0011;
        host.regs[5] = 0x0004;
        host.regs[6] = 0x2000;
        host.regs[7] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x08));
        let hw_ev = host.regs[2];
        host.regs[4] = hw_ev;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0C));

        // Call B(42h) firstfile("bu00:BASLUS-00421*", direntry) on an empty card.
        let pat_addr = 0x8002_0000u32;
        let dir_addr = 0x8002_0100u32;
        let pat = b"bu00:BASLUS-00421*\0";
        host.ram[(pat_addr & 0x1F_FFFF) as usize..][..pat.len()].copy_from_slice(pat);
        host.regs[4] = pat_addr;
        host.regs[5] = dir_addr;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x42));
        assert_eq!(host.regs[2], 0);

        // Synchronous firstfile delivered HwCARD immediately without leaving a pending async op,
        // so TestEvent sees it now and an immediate _card_info(0) before the next VBlank returns 1.
        host.regs[4] = hw_ev;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
        assert_eq!(host.regs[2], 1);

        host.regs[4] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
    }

    #[test]
    fn outdated_pad_init_returns_with_interrupts_enabled() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Entered inside a critical section: IEc and Im2 are clear.
        host.set_sr(0x4000_0000);
        host.regs[4] = 0x2000_0001;
        host.regs[5] = 0x8009_9A38;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x15));
        assert_eq!(host.sr(), 0x4000_0401);
    }

    /// A disc without `SYSTEM.CNF` whose `PSX.EXE` header begins `SCE EXE` is started, as a
    /// console starts it, and a file with neither name in its header is not.
    #[test]
    fn boot_starts_an_executable_whose_header_begins_sce_exe() {
        let boot = |id: &[u8; 8]| {
            let mut bios = Bios::new();
            let mut host = MockHost::new();
            let mut pvd = [0u8; 2048];
            pvd[0] = 1;
            pvd[1..6].copy_from_slice(b"CD001");
            pvd[156 + 2..156 + 6].copy_from_slice(&18u32.to_le_bytes());
            pvd[156 + 10..156 + 14].copy_from_slice(&2048u32.to_le_bytes());
            let name = b"PSX.EXE;1";
            let mut dir = [0u8; 2048];
            dir[0] = 33 + name.len() as u8;
            dir[2..6].copy_from_slice(&30u32.to_le_bytes());
            dir[10..14].copy_from_slice(&4096u32.to_le_bytes());
            dir[32] = name.len() as u8;
            dir[33..33 + name.len()].copy_from_slice(name);
            let mut header = [0u8; 2048];
            header[..8].copy_from_slice(id);
            header[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
            header[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
            header[0x1C..0x20].copy_from_slice(&2048u32.to_le_bytes());
            let mut body = [0u8; 2048];
            body[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
            host.disc = vec![(16, pvd), (18, dir), (30, header), (31, body)];
            assert!(bios.handle_trap(&mut host, rom::TRAP_BOOT));
            let word = u32::from_le_bytes(host.ram[0x1_0000..0x1_0004].try_into().unwrap());
            (host.pc, word)
        };

        assert_eq!(boot(b"PS-X EXE"), (0x8001_0000, 0x1234_5678));
        assert_eq!(boot(b"SCE EXE\0"), (0x8001_0000, 0x1234_5678));
        assert_eq!(boot(b"NOT EXE\0"), (rom::IDLE_LOOP_PC, 0));
    }

    #[test]
    fn boot_leaves_the_display_on() {
        // A console's own program resets the GPU and then turns the display on (GP1(03h) with
        // 0) before a game starts. Games that never send GP1(03h) themselves count on it.
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        assert!(bios.handle_trap(&mut host, rom::TRAP_BOOT));
        let reset = host.gp1.iter().rposition(|&w| w >> 24 == 0x00).expect("a GPU reset");
        assert_eq!(host.gp1[reset + 1..], [0x0300_0000]);
    }

    #[test]
    fn an_interrupt_chain_that_loops_does_not_stop_the_host() {
        // A game that overwrites low RAM can leave a chain entry that names itself and has no
        // handler. A console then never leaves its exception handler. Neither does ours, but
        // each call of ours comes back, so the frames go on.
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let heads = u32::from_le_bytes(host.ram[0x100..0x104].try_into().unwrap());
        let heads = (heads & 0x1F_FFFF) as usize;
        host.ram[heads..heads + 4].copy_from_slice(&0x8001_1000u32.to_le_bytes());
        host.ram[0x1_1000..0x1_1004].copy_from_slice(&0x8001_1000u32.to_le_bytes());

        host.i_stat = 1;
        host.i_mask = 1;
        host.pc = rom::EXC_HANDLER_PC;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        for _ in 0..3 {
            assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
            assert_eq!(host.regs[8], rom::RETURN_PC);
        }
    }

    #[test]
    fn realloc_keeps_the_address_of_a_block_that_shrinks() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let mut call = |host: &mut MockHost, func: u32, a0: u32, a1: u32| {
            host.regs[4] = a0;
            host.regs[5] = a1;
            assert!(bios.handle_trap(host, rom::TRAP_A0_BASE + func));
            host.regs[2]
        };
        // InitHeap(0x8010_0000, 0x4000)
        call(&mut host, 0x39, 0x8010_0000, 0x4000);

        // A block that shrinks stays where it is, and the next block follows its new end.
        let a = call(&mut host, 0x33, 0x2000, 0);
        host.ram[0x10_0004..0x10_0104].fill(0xA5);
        assert_eq!(call(&mut host, 0x38, a, 0x100), a);
        assert!(host.ram[0x10_0004..0x10_0104].iter().all(|&b| b == 0xA5));
        let b = call(&mut host, 0x33, 0x1000, 0);
        assert_eq!(b, a + 0x100 + 4);

        // A size of 0 frees the block: the same request gets it again.
        call(&mut host, 0x38, b, 0);
        assert_eq!(call(&mut host, 0x33, 0x1000, 0), b);

        // A block that cannot grow where it is moves, and takes its bytes with it.
        let c = call(&mut host, 0x38, a, 0x200);
        assert_ne!(c, a);
        assert_ne!(c, 0);
        let at = (c & 0x1F_FFFF) as usize;
        assert!(host.ram[at..at + 0x100].iter().all(|&b| b == 0xA5));

        // One that fits nowhere returns 0 and leaves the old block in use.
        assert_eq!(call(&mut host, 0x38, c, 0x8000), 0);
        assert_ne!(call(&mut host, 0x33, 0x200, 0), c);

        // Without an old block it is malloc.
        assert_ne!(call(&mut host, 0x38, 0, 0x10), 0);
    }

    #[test]
    fn krom2_raw_add_returns_even_charset_addresses_and_neg_one_out_of_range() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.regs[4] = 0x8140;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x51));
        assert_eq!(host.regs[2], 0xBFC6_6000);

        host.regs[4] = 0x8141;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x51));
        assert_eq!(host.regs[2], 0xBFC6_6000 + 30);

        // Non-space glyphs must have non-zero bitmap rows; space (0x8140) stays blank.
        let space_off = (0xBFC6_6000u32 - rom::ROM_BASE) as usize;
        assert!(bios.rom()[space_off..space_off + 30].iter().all(|&b| b == 0));
        let comma_off = space_off + 30;
        assert!(bios.rom()[comma_off..comma_off + 30].iter().any(|&b| b != 0));

        host.regs[4] = 0x0041; // ASCII out of Shift-JIS range
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x51));
        assert_eq!(host.regs[2], 0xFFFF_FFFF);
    }

    #[test]
    fn c0_exception_handler_table_entry_points_patchers_into_kernel_scratch() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // GetC0Table() -> RAM_C0_TABLE; C0[0x06] points to RAM_C0_06_STUB.
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x56));
        let c0_table = host.regs[2];
        let c0_06 = u32::from_le_bytes(
            host.ram[((c0_table + 0x18) & 0x1F_FFFF) as usize..][..4].try_into().unwrap(),
        );
        assert_eq!(c0_06, rom::RAM_C0_06_STUB);

        // SDK card/pad patchers decode (low16(*(c0_06 + 0x70)) << 16) + low16(*(c0_06 + 0x74)).
        let w70 = u32::from_le_bytes(
            host.ram[((c0_06 + 0x70) & 0x1F_FFFF) as usize..][..4].try_into().unwrap(),
        );
        let w74 = u32::from_le_bytes(
            host.ram[((c0_06 + 0x74) & 0x1F_FFFF) as usize..][..4].try_into().unwrap(),
        );
        let target = ((w70 & 0xFFFF) << 16).wrapping_add(w74 & 0xFFFF);
        assert_eq!(target, rom::RAM_PATCH_SCRATCH);
        assert!((0x8000_0000..0x8001_0000).contains(&target));
    }

    /// An open of a file that a formatted card does not hold returns -1 and starts nothing, as
    /// on a console: no card event follows it, and `_card_info` straight after it is taken.
    #[test]
    fn open_of_a_missing_card_file_leaves_the_card_free() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        host.mc_fresh[0] = false;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let name = b"bu00:\0";
        host.ram[0x1_0000..0x1_0000 + name.len()].copy_from_slice(name);
        host.regs[4] = 0x8001_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x41));
        assert_eq!(host.regs[2], 1);

        let open_enable = |bios: &mut Bios, host: &mut MockHost, spec: u32| -> u32 {
            host.regs[4] = 0xF400_0001;
            host.regs[5] = spec;
            host.regs[6] = 0x2000;
            host.regs[7] = 0;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x08));
            let h = host.regs[2];
            host.regs[4] = h;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x0C));
            h
        };
        let sw_ioe = open_enable(&mut bios, &mut host, 0x0004);
        let sw_error = open_enable(&mut bios, &mut host, 0x8000);

        let name = b"bu00:NOSUCHFILE\0";
        host.ram[0x1_0000..0x1_0000 + name.len()].copy_from_slice(name);
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        assert_eq!(host.regs[2], 0xFFFF_FFFF);

        host.regs[4] = 0x00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
        host.i_stat = 1 << 0;
        host.i_mask = 1 << 0;
        host.cause = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        for (h, want) in [(sw_error, 0), (sw_ioe, 1)] {
            host.regs[4] = h;
            assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
            assert_eq!(host.regs[2], want);
        }
    }

    /// `_bu_init` (`A(70h)`) leaves a card that was new no longer new, as a console's does by
    /// writing the card's frame 63: `_card_info` after it reports `EvSpIOE`, not `EvSpNEW`.
    #[test]
    fn bu_init_leaves_a_new_card_not_new() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        host.mc_fresh[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let open_enable = |bios: &mut Bios, host: &mut MockHost, spec: u32| -> u32 {
            host.regs[4] = 0xF400_0001;
            host.regs[5] = spec;
            host.regs[6] = 0x2000;
            host.regs[7] = 0;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x08));
            let h = host.regs[2];
            host.regs[4] = h;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x0C));
            h
        };
        let sw_ioe = open_enable(&mut bios, &mut host, 0x0004);
        let sw_new = open_enable(&mut bios, &mut host, 0x2000);

        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x70));
        assert!(!host.mc_fresh[0]);

        host.regs[4] = 0x00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
        host.i_stat = 1 << 0;
        host.i_mask = 1 << 0;
        host.cause = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        for (h, want) in [(sw_new, 0), (sw_ioe, 1)] {
            host.regs[4] = h;
            assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0B));
            assert_eq!(host.regs[2], want);
        }
    }

    #[test]
    fn card_info_transitions_from_new_to_ioe_and_separates_sw_hw_events() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        host.mc_fresh[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let open_enable = |bios: &mut Bios, host: &mut MockHost, class: u32, spec: u32| -> u32 {
            host.regs[4] = class;
            host.regs[5] = spec;
            host.regs[6] = 0x2000;
            host.regs[7] = 0;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x08));
            let h = host.regs[2];
            host.regs[4] = h;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x0C));
            h
        };
        let test_ev = |bios: &mut Bios, host: &mut MockHost, h: u32| -> u32 {
            host.regs[4] = h;
            assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x0B));
            host.regs[2]
        };
        let tick_vblank = |bios: &mut Bios, host: &mut MockHost| {
            host.i_stat = 1 << 0;
            host.i_mask = 1 << 0;
            host.cause = 0;
            assert!(bios.handle_trap(host, rom::TRAP_EXC_ENTER));
            assert!(bios.handle_trap(host, rom::TRAP_EXC_NEXT));
        };

        let sw_ioe = open_enable(&mut bios, &mut host, 0xF400_0001, 0x0004);
        let sw_new = open_enable(&mut bios, &mut host, 0xF400_0001, 0x2000);
        let sw_to = open_enable(&mut bios, &mut host, 0xF400_0001, 0x0100);
        let hw_ioe = open_enable(&mut bios, &mut host, 0xF000_0011, 0x0004);
        let hw_new = open_enable(&mut bios, &mut host, 0xF000_0011, 0x2000);

        // 1. Fresh card: _card_info(0x00) delivers both SwCARD and HwCARD NEW on next VBlank.
        host.regs[4] = 0x00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        assert_eq!(host.regs[2], 1);
        assert_eq!(test_ev(&mut bios, &mut host, sw_new), 0); // async until VBlank
        tick_vblank(&mut bios, &mut host);
        assert_eq!(test_ev(&mut bios, &mut host, sw_new), 1);
        assert_eq!(test_ev(&mut bios, &mut host, hw_new), 1);

        // 2. _card_write(0x00, 63, buf) clears fresh flag and delivers HwCARD IOE only.
        host.regs[4] = 0x00;
        host.regs[5] = 63;
        host.regs[6] = 0x8001_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x4E));
        assert_eq!(host.regs[2], 1);
        tick_vblank(&mut bios, &mut host);
        assert_eq!(test_ev(&mut bios, &mut host, hw_ioe), 1);
        assert_eq!(test_ev(&mut bios, &mut host, sw_ioe), 0);

        // 3. Subsequent _card_info(0x00) delivers SwCARD IOE (not NEW again).
        host.regs[4] = 0x00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        tick_vblank(&mut bios, &mut host);
        assert_eq!(test_ev(&mut bios, &mut host, sw_ioe), 1);
        assert_eq!(test_ev(&mut bios, &mut host, sw_new), 0);

        // 4. Multitap subslot (0x01) delivers TIMEOUT instead of aliasing slot 0x00.
        host.regs[4] = 0x01;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0xAB));
        tick_vblank(&mut bios, &mut host);
        assert_eq!(test_ev(&mut bios, &mut host, sw_to), 1);
    }

    #[test]
    fn relocated_control_block_tables_and_sys03_switch_threads() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Relocate PCB to 0x8000_E000 and TCB array (8 slots = 0x600 bytes) to 0x800D_0000.
        let new_pcb = 0x8000_E000u32;
        let new_tcb = 0x800D_0000u32;
        let write32 = |ram: &mut [u8], addr: u32, val: u32| {
            let idx = (addr & 0x1F_FFFC) as usize;
            ram[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        };
        write32(&mut host.ram, 0x8000_0108, new_pcb);
        write32(&mut host.ram, 0x8000_0110, new_tcb);
        write32(&mut host.ram, 0x8000_0114, 8 * 0xC0);
        write32(&mut host.ram, new_tcb, 0x4000); // Thread 0 active
        write32(&mut host.ram, new_pcb, new_tcb);

        // Allocate 5 child threads (would overflow default TCB=4 without reading 0x8000_0110/114).
        for i in 1..=5u32 {
            host.regs[4] = 0x8004_0000 + i * 0x100;
            host.regs[5] = 0x801E_0000 - i * 0x400;
            host.regs[6] = 0x8008_0000;
            assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x0E));
            assert_eq!(host.regs[2], 0xFF00_0000 | i);
        }

        // Direct SYSCALL(03h) switches from Thread 0 to Thread 5's relocated TCB.
        let tcb5 = new_tcb + 5 * 0xC0;
        host.cause = 8 << 2; // SYSCALL
        host.epc = 0x8001_2340;
        host.sr = 0x4000_0404;
        host.regs[4] = 3;
        host.regs[5] = tcb5;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert_eq!(host.pc, rom::RFE_EXIT_PC);
        assert_eq!(host.regs[26], 0x8004_0500); // Thread 5 entry PC in $k0
        let active_tcb =
            u32::from_le_bytes(host.ram[(new_pcb & 0x1F_FFFF) as usize..][..4].try_into().unwrap());
        assert_eq!(active_tcb, tcb5);
    }

    #[test]
    fn dcb_table_exposes_bu_and_dispatches_patched_firstfile() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let read32 = |ram: &[u8], addr: u32| -> u32 {
            let idx = (addr & 0x1F_FFFC) as usize;
            u32::from_le_bytes(ram[idx..idx + 4].try_into().unwrap())
        };
        let dcb_base = read32(&host.ram, 0x8000_0150);
        let dcb_size = read32(&host.ram, 0x8000_0154);
        assert_eq!(dcb_base, rom::RAM_DCB_ARRAY);
        assert_eq!(dcb_size, 10 * 0x50);

        let mut bu_dcb = None;
        for idx in 0..10u32 {
            let dcb = dcb_base + idx * 0x50;
            let name_ptr = read32(&host.ram, dcb);
            if name_ptr != 0 {
                let off = (name_ptr & 0x1F_FFFF) as usize;
                if &host.ram[off..off + 3] == b"bu\0" {
                    bu_dcb = Some(dcb);
                    break;
                }
            }
        }
        let bu_dcb = bu_dcb.expect("built-in 'bu' DCB must exist");
        assert_eq!(read32(&host.ram, bu_dcb + 0x34), rom::DCB_FIRSTFILE_PC);

        let hook_pc = 0x8008_0050u32;
        let off = ((bu_dcb + 0x34) & 0x1F_FFFC) as usize;
        host.ram[off..off + 4].copy_from_slice(&hook_pc.to_le_bytes());

        host.ram[0x1_0000..0x1_0007].copy_from_slice(b"bu00:*\0");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001_0100;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x42));
        assert_eq!(host.pc, hook_pc);
        assert_eq!(host.regs[4], rom::RAM_SCRATCH_FCB);
        assert_eq!(host.regs[5], 0x8001_0000);
        assert_eq!(host.regs[6], 0x8001_0100);
    }

    #[test]
    fn memcard_format_create_fragmented_write_read_erase_and_wildcards() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        host.mc_present[0] = true;
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let write_cstr = |ram: &mut [u8], addr: u32, s: &str| {
            let off = (addr & 0x1F_FFFF) as usize;
            ram[off..off + s.len()].copy_from_slice(s.as_bytes());
            ram[off + s.len()] = 0;
        };

        // 1. Format bu00: via B(41h).
        write_cstr(&mut host.ram, 0x8001_0000, "bu00:");
        host.regs[4] = 0x8001_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x41));
        assert_eq!(host.regs[2], 1);
        assert_eq!(&host.mc_data[0][0..2], b"MC");

        // 2. Create 1-block SAVE1 (slot 1) and 1-block SAVE2 (slot 2), then erase SAVE1.
        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE1");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x0200 | (1 << 16); // O_CREAT | 1 block
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        let fd1 = host.regs[2];
        assert!((2..16).contains(&fd1));
        host.regs[4] = fd1;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x36));

        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE2");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x0200 | (1 << 16);
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        let fd2 = host.regs[2];
        host.regs[4] = fd2;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x36));

        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE1");
        host.regs[4] = 0x8001_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x45)); // erase
        assert_eq!(host.regs[2], 1);

        // 3. Create 2-block SAVE3 -> must fragment across slots 1 and 3!
        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE3");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x0200 | (2 << 16);
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        let fd3 = host.regs[2];
        assert!((2..16).contains(&fd3));

        // Seek across the 8 KiB boundary (offset 8100, spanning block 1 -> block 3) and write 256 bytes.
        host.regs[4] = fd3;
        host.regs[5] = 8100;
        host.regs[6] = 0; // SEEK_SET
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x33));
        assert_eq!(host.regs[2], 8100);

        for i in 0..256usize {
            host.ram[0x2_0000 + i] = (i as u8).wrapping_mul(3).wrapping_add(7);
        }
        host.regs[4] = fd3;
        host.regs[5] = 0x8002_0000;
        host.regs[6] = 256;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x35)); // write
        assert_eq!(host.regs[2], 256);

        host.regs[4] = fd3;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x36)); // close

        // Re-open SAVE3 and verify fragmented read across the 8 KiB boundary matches byte-for-byte.
        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE3");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 1; // O_RDONLY
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        let fd_rd = host.regs[2];
        host.regs[4] = fd_rd;
        host.regs[5] = 8100;
        host.regs[6] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x33));
        host.regs[4] = fd_rd;
        host.regs[5] = 0x8002_1000;
        host.regs[6] = 256;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x34)); // read
        assert_eq!(host.regs[2], 256);
        assert_eq!(&host.ram[0x2_1000..0x2_1100], &host.ram[0x2_0000..0x2_0100]);

        // 4. Wildcard firstfile/nextfile ("bu00:SAVE?") finds SAVE3 (slot 1 -> head=0) and SAVE2 (slot 2 -> head=1).
        write_cstr(&mut host.ram, 0x8001_0000, "bu00:SAVE?");
        host.regs[4] = 0x8001_0000;
        host.regs[5] = 0x8001_0200;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x42));
        assert_eq!(host.regs[2], 0x8001_0200);
        assert_eq!(&host.ram[0x1_0200..0x1_0206], b"SAVE3\0");
        host.regs[4] = 0x8001_0200;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x43));
        assert_eq!(host.regs[2], 0x8001_0200);
        assert_eq!(&host.ram[0x1_0200..0x1_0206], b"SAVE2\0");
        host.regs[4] = 0x8001_0200;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x43));
        assert_eq!(host.regs[2], 0);
    }

    #[test]
    fn libc_memory_ops_route_scratchpad_without_clobbering_a0_table() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        let a0_22_before = host.mem_read32(rom::RAM_A0_TABLE + 0x22 * 4);
        assert_eq!(a0_22_before, rom::stub_addr(0, 0x22));

        // memset(0x1F80_0288, 0xAB, 16) -> must touch Scratchpad 0x288, NOT Main RAM A0[0x22]!
        host.regs[4] = 0x1F80_0288;
        host.regs[5] = 0xAB;
        host.regs[6] = 16;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x2B));
        assert_eq!(host.mem_read32(rom::RAM_A0_TABLE + 0x22 * 4), a0_22_before);
        assert!(host.scratchpad[0x288..0x298].iter().all(|&b| b == 0xAB));

        // memcpy(0x8002_0000, 0x1F80_0288, 16) -> copies from Scratchpad into Main RAM.
        host.regs[4] = 0x8002_0000;
        host.regs[5] = 0x1F80_0288;
        host.regs[6] = 16;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x2A));
        assert!(host.ram[0x2_0000..0x2_0010].iter().all(|&b| b == 0xAB));

        // bzero(0x9F80_0288, 16) (KSEG0 scratchpad mirror) -> clears Scratchpad without touching RAM.
        host.regs[4] = 0x9F80_0288;
        host.regs[5] = 16;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x28));
        assert!(host.scratchpad[0x288..0x298].iter().all(|&b| b == 0));
        assert_eq!(host.mem_read32(rom::RAM_A0_TABLE + 0x22 * 4), a0_22_before);
    }

    #[test]
    fn syscall_dispatches_priority0_sysintrp_and_falls_back_to_builtin() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // Install a Priority-0 SysIntRP node at 0x8001_0000 with func1=0x8002_0000, func2=0.
        let node = 0x8001_0000u32;
        host.mem_write32(node, 0);
        host.mem_write32(node + 4, 0);
        host.mem_write32(node + 8, 0x8002_0000);
        host.regs[4] = 0; // priority 0
        host.regs[5] = node;
        assert!(bios.handle_trap(&mut host, rom::TRAP_C0_BASE + 0x02)); // SysEnqIntRP

        // 1. Trigger SYSCALL(1) (EnterCriticalSection): must save TCB and dispatch func1 first.
        host.cause = 8 << 2; // ExcCode = 8 (SYSCALL)
        host.epc = 0x8003_0000;
        host.sr = 0x4000_0404;
        host.regs[4] = 1; // EnterCriticalSection
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert_eq!(host.regs[29], rom::KERNEL_EXC_STACK);

        // TRAP_EXC_NEXT returns func1 in $t0 ($8).
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.regs[8], 0x8002_0000);

        // Simulate func1 declining ($v0 = 0): built-in SYSCALL(1) must run on saved TCB.
        host.regs[2] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.regs[8], 0);
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_RFE));
        assert_eq!(host.regs[2], 1, "EnterCriticalSection returns 1 when IRQs were enabled");
        assert_eq!(host.sr & 0x0404, 0, "EnterCriticalSection clears IM2+IEp");
        assert_eq!(host.regs[26], 0x8003_0004, "EPC advanced past SYSCALL instruction");

        // 2. Trigger custom SYSCALL(0x10) where func1 handles it and returns $v0 = 1.
        host.cause = 8 << 2;
        host.epc = 0x8004_0000;
        host.sr = 0x4000_0404;
        host.regs[4] = 0x10;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_ENTER));
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.regs[8], 0x8002_0000);

        // Simulate custom handler advancing TCB->EPC and setting TCB->$v0 = 0x1234, returning $v0 = 1.
        let tcb = host.mem_read32(rom::RAM_PCB_SLOT);
        host.mem_write32(tcb + 0x88, 0x8004_0004);
        host.mem_write32(tcb + 0x08 + 2 * 4, 0x1234);
        host.regs[2] = 1;
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_NEXT));
        assert_eq!(host.regs[8], 0);
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXC_RFE));
        assert_eq!(host.regs[2], 0x1234);
        assert_eq!(host.regs[26], 0x8004_0004);
    }

    #[test]
    fn load_test_copies_the_header_and_loads_nothing() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // A disc with one file, GAME.EXE;1, of one sector of header and one of code.
        let mut pvd = [0u8; 2048];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[156 + 2..156 + 6].copy_from_slice(&18u32.to_le_bytes());
        pvd[156 + 10..156 + 14].copy_from_slice(&2048u32.to_le_bytes());
        let mut dir = [0u8; 2048];
        let name = b"GAME.EXE;1";
        dir[0] = 33 + name.len() as u8;
        dir[2..6].copy_from_slice(&20u32.to_le_bytes());
        dir[10..14].copy_from_slice(&4096u32.to_le_bytes());
        dir[32] = name.len() as u8;
        dir[33..33 + name.len()].copy_from_slice(name);
        let mut head = [0u8; 2048];
        head[..8].copy_from_slice(b"PS-X EXE");
        head[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        head[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        head[0x1C..0x20].copy_from_slice(&2048u32.to_le_bytes());
        head[0x30..0x34].copy_from_slice(&0x801F_FF00u32.to_le_bytes());
        host.disc = vec![(16, pvd), (18, dir), (20, head), (21, [0xEE; 2048])];

        let path = b"cdrom:\\GAME.EXE;1\0";
        host.ram[0x2000..0x2000 + path.len()].copy_from_slice(path);
        host.ram[0x1_0000..0x1_0800].fill(0x5A);
        host.regs[4] = 0x8000_2000;
        host.regs[5] = 0x8000_3000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x41));
        assert_eq!(host.regs[2], 1);
        assert_eq!(host.ram[0x3000..0x303C], head[0x10..0x4C]);
        // The code stays on the disc.
        assert!(host.ram[0x1_0000..0x1_0800].iter().all(|&b| b == 0x5A));

        // A file that is not there.
        let missing = b"cdrom:\\NONE.EXE;1\0";
        host.ram[0x2000..0x2000 + missing.len()].copy_from_slice(missing);
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x41));
        assert_eq!(host.regs[2], 0);
    }

    #[test]
    fn exec_saves_the_callers_registers_where_a_console_does() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // A header at 0x8001_6C48: entry point, gp, and a stack of its own.
        let hdr = 0x1_6C48usize;
        host.ram[hdr..hdr + 4].copy_from_slice(&0x8002_0000u32.to_le_bytes());
        host.ram[hdr + 4..hdr + 8].copy_from_slice(&0x8003_0000u32.to_le_bytes());
        host.ram[hdr + 0x20..hdr + 0x24].copy_from_slice(&0x801F_FF00u32.to_le_bytes());
        host.regs[4] = 0x8001_6C48;
        host.regs[5] = 1;
        host.regs[6] = 0;
        host.regs[16] = 0xA000_B870;
        host.regs[28] = 0x8001_4D3C;
        host.regs[29] = 0x8001_7FC0;
        host.regs[30] = 0x8001_7FB0;
        host.regs[31] = 0x8001_09D0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x43));

        let word = |ram: &[u8], at: usize| u32::from_le_bytes(ram[at..at + 4].try_into().unwrap());
        assert_eq!(word(&host.ram, hdr + 0x28), 0x8001_7FC0); // sp
        assert_eq!(word(&host.ram, hdr + 0x2C), 0x8001_7FB0); // fp
        assert_eq!(word(&host.ram, hdr + 0x30), 0x8001_4D3C); // gp
        assert_eq!(word(&host.ram, hdr + 0x34), 0x8001_09D0); // ra
        assert_eq!(word(&host.ram, hdr + 0x38), 0xA000_B870); // s0
        // The program starts with the header's address in s0.
        assert_eq!(host.pc, 0x8002_0000);
        assert_eq!(host.regs[16], 0x8001_6C48);
        assert_eq!(host.regs[28], 0x8003_0000);
        assert_eq!(host.regs[29], 0x801F_FF00);

        // Its return gives the caller everything back.
        assert!(bios.handle_trap(&mut host, rom::TRAP_EXEC_RET));
        assert_eq!(host.regs[16], 0xA000_B870);
        assert_eq!(host.regs[28], 0x8001_4D3C);
        assert_eq!(host.regs[29], 0x8001_7FC0);
        assert_eq!(host.regs[30], 0x8001_7FB0);
        assert_eq!(host.regs[31], 0x8001_09D0);
        assert_eq!(host.regs[2], 1);
    }

    #[test]
    fn exec_keeps_the_callers_stack_when_the_stack_base_is_zero() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // A header whose stack base a game cleared, and whose stack offset is what came off
        // the disc.
        let hdr = 0x1F_FF80usize;
        host.ram[hdr..hdr + 4].copy_from_slice(&0x800B_C190u32.to_le_bytes());
        host.ram[hdr + 0x20..hdr + 0x24].copy_from_slice(&0u32.to_le_bytes());
        host.ram[hdr + 0x24..hdr + 0x28].copy_from_slice(&0xC90C_DF20u32.to_le_bytes());
        host.regs[4] = 0x801F_FF80;
        host.regs[29] = 0x801F_FF58;
        host.regs[30] = 0x8020_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x43));
        assert_eq!(host.pc, 0x800B_C190);
        assert_eq!(host.regs[29], 0x801F_FF58);
        assert_eq!(host.regs[30], 0x8020_0000);
    }

    #[test]
    fn load_exec_leaves_the_drive_at_rest() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        // The caller left a drive interrupt waiting, with VBlank and timer 2 beside it.
        host.i_stat = 0x0045;
        let path = b"cdrom:\\NEXT.EXE;1\0";
        host.ram[0x2000..0x2000 + path.len()].copy_from_slice(path);
        host.regs[4] = 0x8000_2000;
        host.regs[5] = 0x801F_FFF0;
        host.regs[6] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_A0_BASE + 0x51));

        assert_eq!(host.cdrom_settled, 1, "the drive is brought to rest once");
        assert_eq!(host.i_stat, 0x0041, "only the drive's interrupt is taken back");
    }

    /// Writes a device block as a game hands it to `AddDevice`: a name and four routines.
    fn write_game_device(host: &mut MockHost) -> u32 {
        let dcb = 0x10_0000usize;
        host.ram[0x10_0100..0x10_0104].copy_from_slice(b"sio\0");
        for (off, word) in [
            (0x00, 0x8010_0100u32),
            (0x04, 0x0000_0003),
            (0x08, 1),
            (0x10, 0x8010_1000),
            (0x14, 0x8010_2000),
            (0x18, 0x8010_3000),
            (0x1C, 0x8010_4000),
        ] {
            host.ram[dcb + off..dcb + off + 4].copy_from_slice(&word.to_le_bytes());
        }
        0x8010_0000
    }

    fn word(host: &MockHost, addr: u32) -> u32 {
        let a = (addr & 0x1F_FFFF) as usize;
        u32::from_le_bytes(host.ram[a..a + 4].try_into().unwrap())
    }

    /// Adds the game's device and opens `sio:` on it, the routines answering 0.
    fn open_game_device(bios: &mut Bios, host: &mut MockHost) -> u32 {
        host.regs[4] = write_game_device(host);
        host.regs[29] = 0x801F_FF00;
        assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x47));
        host.regs[2] = 0;
        assert!(bios.handle_trap(host, rom::TRAP_DEVICE_RET));
        host.regs[29] = 0x801F_FF00;

        host.ram[0x10_0200..0x10_0205].copy_from_slice(b"sio:\0");
        host.regs[4] = 0x8010_0200;
        host.regs[5] = 0x8001;
        assert!(bios.handle_trap(host, rom::TRAP_B0_BASE + 0x32));
        let fcb = host.regs[4];
        host.regs[2] = 0;
        assert!(bios.handle_trap(host, rom::TRAP_DEVICE_RET));
        host.regs[29] = 0x801F_FF00;
        fcb
    }

    #[test]
    fn add_device_runs_the_devices_start_routine_and_answers_one() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        host.regs[4] = write_game_device(&mut host);
        host.regs[29] = 0x801F_FF00;
        host.regs[31] = 0x8002_0000;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x47));
        assert_eq!(host.pc, 0x8010_1000, "the device's start routine runs");
        assert_eq!(host.regs[31], rom::DEVICE_RET_PC, "and comes back to the kernel");

        // The routine answers something of its own; the call answers 1 and goes back.
        host.regs[2] = 0x109;
        assert!(bios.handle_trap(&mut host, rom::TRAP_DEVICE_RET));
        assert_eq!(host.regs[2], 1);
        assert_eq!(word(&host, host.regs[29] + 24), 0x8002_0000, "the caller's return address");
    }

    #[test]
    fn open_on_a_games_own_device_runs_its_open_routine() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);

        host.regs[4] = write_game_device(&mut host);
        host.regs[29] = 0x801F_FF00;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x47));
        assert!(bios.handle_trap(&mut host, rom::TRAP_DEVICE_RET));
        host.regs[29] = 0x801F_FF00;

        host.ram[0x10_0200..0x10_0205].copy_from_slice(b"sio:\0");
        host.regs[4] = 0x8010_0200;
        host.regs[5] = 0x8001;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x32));
        assert_eq!(host.pc, 0x8010_2000, "the device's open routine runs");
        let fcb = host.regs[4];
        assert_eq!(word(&host, fcb), 0x8001, "the file block holds the mode");
        assert_eq!(host.regs[5], 0x8010_0204, "the name after the colon");
        assert_eq!(host.regs[6], 0x8001);

        host.regs[2] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_DEVICE_RET));
        assert_eq!(host.regs[2], 2, "the first free file");
    }

    #[test]
    fn read_on_a_games_own_device_runs_its_transfer_routine() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let fcb = open_game_device(&mut bios, &mut host);

        host.regs[4] = 2;
        host.regs[5] = 0x8010_0300;
        host.regs[6] = 8;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x34));
        assert_eq!(host.pc, 0x8010_3000, "the device's transfer routine runs");
        assert_eq!((host.regs[4], host.regs[5]), (fcb, 1), "with the file block, to read");
        assert_eq!(word(&host, fcb + 8), 0x8010_0300);
        assert_eq!(word(&host, fcb + 12), 8);

        // What the routine answers is what the call answers.
        host.regs[2] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_DEVICE_RET));
        assert_eq!(host.regs[2], 0);
    }

    #[test]
    fn close_on_a_games_own_device_runs_its_close_routine_and_frees_the_file() {
        let mut bios = Bios::new();
        let mut host = MockHost::new();
        bios.install_ram_kernel(&mut host.ram, 4, 16);
        let fcb = open_game_device(&mut bios, &mut host);

        host.regs[4] = 2;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x36));
        assert_eq!(host.pc, 0x8010_4000, "the device's close routine runs");
        assert_eq!(host.regs[4], fcb);
        host.regs[2] = 0;
        assert!(bios.handle_trap(&mut host, rom::TRAP_DEVICE_RET));
        assert_eq!(host.regs[2], 2);

        // The file is free again: a read on it fails without running the device.
        host.pc = 0;
        host.regs[4] = 2;
        assert!(bios.handle_trap(&mut host, rom::TRAP_B0_BASE + 0x34));
        assert_eq!(host.regs[2], 0xFFFF_FFFF);
        assert_eq!(host.pc, 0);
    }
}
