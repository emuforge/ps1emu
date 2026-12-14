//! Minimal PS-X EXE sideloader and kernel service traps for running hardware test
//! programs (`JaCzekanski/ps1-tests`, homebrew EXEs) before the full `ps1-bios`
//! boot sequence is complete.
//!
//! Emits real MIPS R3000A dispatch stubs into RAM (`0x0000_0080`, `0xA0`, `0xB0`,
//! `0xC0`) and BIOS ROM (`0xBFC0_0000`), trapping complex services via `BREAK`
//! instructions inside the BIOS ROM window.

use ps1_r3000::Cpu;

use crate::System;

/// Magic prefix of a PlayStation executable (`PS-X EXE`).
const PSX_EXE_MAGIC: &[u8; 8] = b"PS-X EXE";

/// Header size of a PlayStation executable (2 KiB).
const PSX_EXE_HEADER_SIZE: usize = 2048;

/// BIOS ROM trap code for `A(xx)` calls.
pub const TRAP_A0: u32 = 0x000A0;
/// BIOS ROM trap code for `B(xx)` calls.
pub const TRAP_B0: u32 = 0x000B0;
/// BIOS ROM trap code for `C(xx)` calls.
pub const TRAP_C0: u32 = 0x000C0;
/// BIOS ROM trap code for general exception/IRQ/SYSCALL handler.
pub const TRAP_EXCEPTION: u32 = 0x00080;

/// Parsed PS-X EXE header fields.
#[derive(Clone, Copy, Debug)]
pub struct PsxExeHeader {
    /// Initial program counter (`0x10`).
    pub initial_pc: u32,
    /// Initial `$gp` register (`0x14`).
    pub initial_gp: u32,
    /// Load destination address in RAM (`0x18`).
    pub load_addr: u32,
    /// Executable payload size in bytes (`0x1C`).
    pub file_size: u32,
    /// BSS section address (`0x28`).
    pub bss_addr: u32,
    /// BSS section size (`0x2C`).
    pub bss_size: u32,
    /// Initial stack base (`0x30`).
    pub sp_base: u32,
    /// Initial stack offset (`0x34`).
    pub sp_offset: u32,
}

impl PsxExeHeader {
    /// Parse a 2048-byte `PS-X EXE` header.
    pub fn parse(data: &[u8]) -> Result<Self, String> {
        if data.len() < PSX_EXE_HEADER_SIZE {
            return Err(format!("PS-X EXE too short ({} bytes)", data.len()));
        }
        if &data[0..8] != PSX_EXE_MAGIC {
            return Err("invalid PS-X EXE magic (expected \"PS-X EXE\")".to_string());
        }
        let u32_at =
            |off: usize| -> u32 { u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) };
        Ok(Self {
            initial_pc: u32_at(0x10),
            initial_gp: u32_at(0x14),
            load_addr: u32_at(0x18),
            file_size: u32_at(0x1C),
            bss_addr: u32_at(0x28),
            bss_size: u32_at(0x2C),
            sp_base: u32_at(0x30),
            sp_offset: u32_at(0x34),
        })
    }
}

/// Minimal kernel event state used by sideloaded test executables.
#[derive(Clone, Debug)]
pub struct KernelStub {
    /// Dynamic heap bump pointer (initialized by `A(39h) InitHeap`).
    pub heap_base: u32,
    /// Dynamic heap size in bytes.
    pub heap_size: u32,
    /// Pseudo-random generator state (`A(2Fh) rand` / `A(30h) srand`).
    pub rng_state: u32,
    /// Simple event table for `OpenEvent`/`EnableEvent`/`TestEvent`/`WaitEvent`.
    pub events: Vec<EventEntry>,
    /// Optional `HookEntryInt` descriptor pointer (`B(19h)`).
    pub hook_entry_int: u32,
    /// Registered `SysEnqIntRP` chains (`priority 0..4 -> head pointer`).
    pub int_rp: [u32; 4],
    /// Captured TTY output bytes (from `putchar` / `puts` / `printf`).
    pub tty: Vec<u8>,
}

/// One kernel Event Control Block (EvCB) entry.
#[derive(Clone, Copy, Debug, Default)]
pub struct EventEntry {
    /// Event class (e.g. `0xF200_0000` for VBlank / RCnt).
    pub class: u32,
    /// Event spec.
    pub spec: u32,
    /// Event mode (`0x1000` callback, `0x2000` no callback).
    pub mode: u32,
    /// Optional MIPS callback address.
    pub func: u32,
    /// `true` when enabled.
    pub enabled: bool,
    /// `true` when triggered and not yet consumed.
    pub delivered: bool,
}

forge_state::state_struct!(EventEntry { class, spec, mode, func, enabled, delivered });
forge_state::state_struct!(KernelStub {
    heap_base,
    heap_size,
    rng_state,
    events,
    hook_entry_int,
    int_rp,
} skip { tty });

impl Default for KernelStub {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelStub {
    /// Create a freshly reset kernel stub.
    pub fn new() -> Self {
        Self {
            heap_base: 0,
            heap_size: 0,
            rng_state: 1,
            events: Vec::new(),
            hook_entry_int: 0,
            int_rp: [0; 4],
            tty: Vec::new(),
        }
    }

    /// Clear kernel stub state.
    pub fn reset(&mut self) {
        self.heap_base = 0;
        self.heap_size = 0;
        self.rng_state = 1;
        self.events.clear();
        self.hook_entry_int = 0;
        self.int_rp = [0; 4];
        self.tty.clear();
    }
}

/// Write a 32-bit little-endian instruction into a slice at byte offset `off`.
fn emit_word(buf: &mut [u8], off: usize, word: u32) {
    buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
}

/// Emit MIPS `LUI $k0, hi; ORI $k0, $k0, lo; JR $k0; NOP` jumping to `target`.
fn emit_jump_k0(buf: &mut [u8], off: usize, target: u32) {
    let hi = target >> 16;
    let lo = target & 0xFFFF;
    emit_word(buf, off, 0x3C1A_0000 | hi); // lui $k0, hi
    emit_word(buf, off + 4, 0x375A_0000 | lo); // ori $k0, $k0, lo
    emit_word(buf, off + 8, 0x0340_0008); // jr $k0
    emit_word(buf, off + 12, 0x0000_0000); // nop
}

/// Emit a BIOS ROM trap stub: `BREAK code; JR $ra; NOP`.
fn emit_bios_trap_ret(rom: &mut [u8], off: usize, code: u32) {
    emit_word(rom, off, ((code & 0xF_FFFF) << 6) | 0x0D); // break code
    emit_word(rom, off + 4, 0x03E0_0008); // jr $ra
    emit_word(rom, off + 8, 0x0000_0000); // nop
}

/// Install the minimal MIPS dispatch stubs into RAM (`0x80`, `0xA0`, `0xB0`, `0xC0`)
/// and BIOS ROM (`0xBFC0_1000..`) for sideloaded PS-X EXEs.
pub fn install_sideload_stubs(ram: &mut [u8], bios_rom: &mut [u8]) {
    // BIOS ROM trap entry points:
    // 0xBFC0_1000: General exception / IRQ / SYSCALL trap (sets PC directly in Rust)
    emit_word(bios_rom, 0x1000, (TRAP_EXCEPTION << 6) | 0x0D);
    // 0xBFC0_1010: A(xx) trap + jr $ra
    emit_bios_trap_ret(bios_rom, 0x1010, TRAP_A0);
    // 0xBFC0_1020: B(xx) trap + jr $ra
    emit_bios_trap_ret(bios_rom, 0x1020, TRAP_B0);
    // 0xBFC0_1030: C(xx) trap + jr $ra
    emit_bios_trap_ret(bios_rom, 0x1030, TRAP_C0);

    // RAM vectors:
    // 0x8000_0080 -> 0xBFC0_1000 (exception handler)
    emit_jump_k0(ram, 0x0080, 0xBFC0_1000);
    // 0x0000_00A0 -> 0xBFC0_1010 (A-table)
    emit_jump_k0(ram, 0x00A0, 0xBFC0_1010);
    // 0x0000_00B0 -> 0xBFC0_1020 (B-table)
    emit_jump_k0(ram, 0x00B0, 0xBFC0_1020);
    // 0x0000_00C0 -> 0xBFC0_1030 (C-table)
    emit_jump_k0(ram, 0x00C0, 0xBFC0_1030);
}

impl System {
    /// Sideload a `PS-X EXE` executable directly into Main RAM and prepare CPU state
    /// to execute it immediately without requiring a disc or full BIOS boot.
    pub fn load_psx_exe(&mut self, data: &[u8]) -> Result<PsxExeHeader, String> {
        let hdr = PsxExeHeader::parse(data)?;
        self.reset();

        let payload = &data[PSX_EXE_HEADER_SIZE..];
        let copy_len = (hdr.file_size as usize).min(payload.len());
        let ram_len = self.bus.ram.len();
        let ram_mask = self.bus.ram_mask();
        let dst = (hdr.load_addr & ram_mask) as usize;
        if dst + copy_len > ram_len {
            return Err(format!(
                "PS-X EXE payload (0x{:X} + 0x{:X}) exceeds {} MiB RAM",
                hdr.load_addr,
                copy_len,
                ram_len / (1024 * 1024)
            ));
        }

        self.bus.bios.install_ram_kernel(&mut self.bus.ram[..], 4, 16);
        self.bus.ram[dst..dst + copy_len].copy_from_slice(&payload[..copy_len]);
        if hdr.bss_size > 0 {
            let bss_start = (hdr.bss_addr & ram_mask) as usize;
            let bss_end = bss_start.saturating_add(hdr.bss_size as usize).min(ram_len);
            if bss_start < bss_end {
                self.bus.ram[bss_start..bss_end].fill(0);
            }
        }

        // Set up initial CPU registers as the PS1 BIOS LoadExec does before entering an EXE.
        self.cpu.set_pc(hdr.initial_pc);
        self.cpu.regs[28] = hdr.initial_gp; // $gp
        let sp =
            if hdr.sp_base != 0 { hdr.sp_base.wrapping_add(hdr.sp_offset) } else { 0x801F_FFF0 };
        self.cpu.regs[29] = sp; // $sp
        self.cpu.regs[30] = sp; // $fp
        // Enable COP2 (GTE), IM2 + IEc, BEV = 0 (RAM exception vector at 0x8000_0080).
        self.cpu.cop0.sr = 0x4000_0401;
        // Enable instruction cache.
        self.cpu.icache.control = 0x0001_E988;

        Ok(hdr)
    }
}

/// Handle a BIOS ROM trap invoked by `BREAK code` during sideloaded EXE execution.
pub fn handle_sideload_trap(
    cpu: &mut Cpu,
    ram: &mut [u8],
    kernel: &mut KernelStub,
    i_stat: &mut u16,
    code: u32,
) -> bool {
    match code {
        TRAP_EXCEPTION => {
            handle_exception_trap(cpu, ram, kernel, i_stat);
            true
        }
        TRAP_A0 => {
            let func = cpu.regs[9] & 0xFF; // $t1
            handle_a0(cpu, ram, kernel, func);
            // Advance past BREAK to the `jr $ra; nop` in the stub.
            true
        }
        TRAP_B0 => {
            let func = cpu.regs[9] & 0xFF; // $t1
            handle_b0(cpu, ram, kernel, func);
            true
        }
        TRAP_C0 => {
            let func = cpu.regs[9] & 0xFF; // $t1
            handle_c0(cpu, kernel, func);
            true
        }
        _ => false,
    }
}

fn handle_exception_trap(cpu: &mut Cpu, ram: &mut [u8], kernel: &mut KernelStub, i_stat: &mut u16) {
    let exc_code = (cpu.cop0.cause >> 2) & 0x1F;
    match exc_code {
        // SYSCALL
        0x08 => {
            let sys_fn = cpu.regs[4]; // $a0
            match sys_fn {
                // 1: EnterCriticalSection() -> returns 1 if interrupts were previously enabled
                1 => {
                    let prev_en = (cpu.cop0.sr & 0x0404) == 0x0404; // IEp + IM2
                    cpu.cop0.sr &= !0x0404;
                    cpu.regs[2] = u32::from(prev_en);
                }
                // 2: ExitCriticalSection()
                2 => {
                    cpu.cop0.sr |= 0x0404;
                }
                _ => {}
            }
            let ret = cpu.cop0.epc.wrapping_add(4);
            cpu.cop0.rfe();
            cpu.set_pc(ret);
        }
        // Hardware Interrupt
        0x00 => {
            let pending = *i_stat;
            // Deliver VBlank events if IRQ0 is set.
            if (pending & 1) != 0 {
                for ev in &mut kernel.events {
                    if ev.enabled && ev.class == 0xF200_0000 {
                        ev.delivered = true;
                    }
                }
            }
            // Acknowledge pending hardware IRQs if no custom handler cleared them.
            let _ = ram;
            *i_stat = 0;
            let mut ret = cpu.cop0.epc;
            // Skip GTE command if interrupt arrived on one (PS1 hardware quirk).
            if (ret & 3) == 0 {
                let ram_mask = (ram.len() - 1) as u32;
                let phys = ret & ram_mask;
                if (phys as usize) + 4 <= ram.len() {
                    let word = u32::from_le_bytes(
                        ram[phys as usize..phys as usize + 4].try_into().unwrap(),
                    );
                    if (word & 0xFE00_0000) == 0x4A00_0000 {
                        ret = ret.wrapping_add(4);
                    }
                }
            }
            cpu.cop0.rfe();
            cpu.set_pc(ret);
        }
        _ => {
            // Unhandled exception: skip faulting instruction to avoid infinite loop.
            let ret = cpu.cop0.epc.wrapping_add(4);
            cpu.cop0.rfe();
            cpu.set_pc(ret);
        }
    }
}

fn read_cstr(ram: &[u8], mut addr: u32) -> Vec<u8> {
    let mask = (ram.len() - 1) as u32;
    let mut out = Vec::new();
    for _ in 0..4096 {
        let p = (addr & mask) as usize;
        let b = ram[p];
        if b == 0 {
            break;
        }
        out.push(b);
        addr = addr.wrapping_add(1);
    }
    out
}

fn read_ram_u32(ram: &[u8], addr: u32) -> u32 {
    let mask = ((ram.len() - 1) as u32) & !3;
    let p = (addr & mask) as usize;
    u32::from_le_bytes(ram[p..p + 4].try_into().unwrap())
}

fn format_printf(cpu: &Cpu, ram: &[u8]) -> Vec<u8> {
    let fmt = read_cstr(ram, cpu.regs[4]); // $a0
    let mut out = Vec::with_capacity(fmt.len() + 32);
    let mut arg_idx = 1usize; // arg 0 is fmt ($a0); args 1..3 are $a1..$a3; >=4 on stack

    let next_arg = |idx: &mut usize| -> u32 {
        let val = match *idx {
            1 => cpu.regs[5],
            2 => cpu.regs[6],
            3 => cpu.regs[7],
            n => read_ram_u32(ram, cpu.regs[29].wrapping_add((n as u32) * 4)),
        };
        *idx += 1;
        val
    };

    let mut i = 0usize;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() {
            break;
        }
        if fmt[i] == b'%' {
            out.push(b'%');
            i += 1;
            continue;
        }

        // Parse optional flags, width, precision, length modifier.
        let mut zero_pad = false;
        let mut left_align = false;
        while i < fmt.len() {
            match fmt[i] {
                b'0' => zero_pad = true,
                b'-' => left_align = true,
                b'+' | b' ' | b'#' => {}
                _ => break,
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < fmt.len() && fmt[i].is_ascii_digit() {
            width = width * 10 + usize::from(fmt[i] - b'0');
            i += 1;
        }
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                i += 1;
            }
        }
        while i < fmt.len() && matches!(fmt[i], b'l' | b'h') {
            i += 1;
        }
        if i >= fmt.len() {
            break;
        }

        let spec = fmt[i];
        i += 1;
        let formatted = match spec {
            b'd' | b'i' => format!("{}", next_arg(&mut arg_idx) as i32),
            b'u' => format!("{}", next_arg(&mut arg_idx)),
            b'x' => format!("{:x}", next_arg(&mut arg_idx)),
            b'X' => format!("{:X}", next_arg(&mut arg_idx)),
            b'p' => format!("0x{:08x}", next_arg(&mut arg_idx)),
            b'c' => {
                let ch = (next_arg(&mut arg_idx) as u8) as char;
                ch.to_string()
            }
            b's' => {
                let ptr = next_arg(&mut arg_idx);
                if ptr == 0 {
                    "(null)".to_string()
                } else {
                    String::from_utf8_lossy(&read_cstr(ram, ptr)).into_owned()
                }
            }
            other => format!("%{}", other as char),
        };

        let pad_byte = if zero_pad && !left_align { b'0' } else { b' ' };
        if formatted.len() < width && !left_align {
            out.extend(std::iter::repeat_n(pad_byte, width - formatted.len()));
        }
        out.extend_from_slice(formatted.as_bytes());
        if formatted.len() < width && left_align {
            out.extend(std::iter::repeat_n(b' ', width - formatted.len()));
        }
    }
    out
}

fn handle_a0(cpu: &mut Cpu, ram: &mut [u8], kernel: &mut KernelStub, func: u32) {
    let ram_mask = (ram.len() - 1) as u32;
    match func {
        // 0x17: strcmp(a0, a1)
        0x17 => {
            let s1 = read_cstr(ram, cpu.regs[4]);
            let s2 = read_cstr(ram, cpu.regs[5]);
            cpu.regs[2] = match s1.cmp(&s2) {
                std::cmp::Ordering::Less => (-1i32) as u32,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
        }
        // 0x19: strcpy(dst, src)
        0x19 => {
            let dst = cpu.regs[4];
            let s = read_cstr(ram, cpu.regs[5]);
            for (i, &b) in s.iter().enumerate() {
                ram[(dst.wrapping_add(i as u32) & ram_mask) as usize] = b;
            }
            ram[(dst.wrapping_add(s.len() as u32) & ram_mask) as usize] = 0;
            cpu.regs[2] = dst;
        }
        // 0x1B: strlen(s)
        0x1B => {
            cpu.regs[2] = read_cstr(ram, cpu.regs[4]).len() as u32;
        }
        // 0x2A: memcpy(dst, src, len)
        0x2A => {
            let dst = cpu.regs[4];
            let src = cpu.regs[5];
            let len = cpu.regs[6] as usize;
            for i in 0..len {
                let b = ram[(src.wrapping_add(i as u32) & ram_mask) as usize];
                ram[(dst.wrapping_add(i as u32) & ram_mask) as usize] = b;
            }
            cpu.regs[2] = dst;
        }
        // 0x2B: memset(dst, fill, len)
        0x2B => {
            let dst = cpu.regs[4];
            let fill = cpu.regs[5] as u8;
            let len = cpu.regs[6] as usize;
            for i in 0..len {
                ram[(dst.wrapping_add(i as u32) & ram_mask) as usize] = fill;
            }
            cpu.regs[2] = dst;
        }
        // 0x2F: rand()
        0x2F => {
            kernel.rng_state = kernel.rng_state.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039);
            cpu.regs[2] = (kernel.rng_state >> 16) & 0x7FFF;
        }
        // 0x30: srand(seed)
        0x30 => {
            kernel.rng_state = cpu.regs[4];
        }
        // 0x39: InitHeap(addr, size)
        0x39 => {
            kernel.heap_base = cpu.regs[4];
            kernel.heap_size = cpu.regs[5];
        }
        // 0x33: malloc(size)
        0x33 => {
            let size = (cpu.regs[4] + 7) & !7;
            if kernel.heap_base != 0 && size <= kernel.heap_size {
                let ptr = kernel.heap_base;
                kernel.heap_base = kernel.heap_base.wrapping_add(size);
                kernel.heap_size -= size;
                cpu.regs[2] = ptr;
            } else {
                cpu.regs[2] = 0;
            }
        }
        // 0x34: free(ptr)
        0x34 => {}
        // 0x3C: std_out_putchar(ch)
        0x3C => {
            kernel.tty.push(cpu.regs[4] as u8);
        }
        // 0x3E: std_out_puts(str)
        0x3E => {
            let s = read_cstr(ram, cpu.regs[4]);
            kernel.tty.extend_from_slice(&s);
            kernel.tty.push(b'\n');
        }
        // 0x3F: printf(fmt, ...)
        0x3F => {
            let msg = format_printf(cpu, ram);
            kernel.tty.extend_from_slice(&msg);
            cpu.regs[2] = msg.len() as u32;
        }
        // 0x44: FlushCache()
        0x44 => {
            let ctrl = cpu.icache.control;
            cpu.icache.reset();
            cpu.icache.control = ctrl;
        }
        _ => {
            cpu.regs[2] = 0;
        }
    }
}

fn handle_b0(cpu: &mut Cpu, ram: &mut [u8], kernel: &mut KernelStub, func: u32) {
    match func {
        // 0x07: DeliverEvent(class, spec)
        0x07 => {
            let class = cpu.regs[4];
            let spec = cpu.regs[5];
            for ev in &mut kernel.events {
                if ev.enabled && ev.class == class && ev.spec == spec {
                    ev.delivered = true;
                }
            }
        }
        // 0x08: OpenEvent(class, spec, mode, func) -> handle
        0x08 => {
            let id = kernel.events.len() as u32;
            kernel.events.push(EventEntry {
                class: cpu.regs[4],
                spec: cpu.regs[5],
                mode: cpu.regs[6],
                func: cpu.regs[7],
                enabled: false,
                delivered: false,
            });
            cpu.regs[2] = 0xF100_0000 | id;
        }
        // 0x09: CloseEvent(handle)
        0x09 => {
            let idx = (cpu.regs[4] & 0xFFFF) as usize;
            if let Some(ev) = kernel.events.get_mut(idx) {
                ev.enabled = false;
                ev.delivered = false;
            }
            cpu.regs[2] = 1;
        }
        // 0x0A: WaitEvent(handle)
        0x0A => {
            let idx = (cpu.regs[4] & 0xFFFF) as usize;
            if let Some(ev) = kernel.events.get_mut(idx) {
                ev.delivered = false;
            }
            cpu.regs[2] = 1;
        }
        // 0x0B: TestEvent(handle)
        0x0B => {
            let idx = (cpu.regs[4] & 0xFFFF) as usize;
            if let Some(ev) = kernel.events.get_mut(idx) {
                let was = ev.delivered;
                ev.delivered = false;
                cpu.regs[2] = u32::from(was);
            } else {
                cpu.regs[2] = 0;
            }
        }
        // 0x0C: EnableEvent(handle)
        0x0C => {
            let idx = (cpu.regs[4] & 0xFFFF) as usize;
            if let Some(ev) = kernel.events.get_mut(idx) {
                ev.enabled = true;
            }
            cpu.regs[2] = 1;
        }
        // 0x0D: DisableEvent(handle)
        0x0D => {
            let idx = (cpu.regs[4] & 0xFFFF) as usize;
            if let Some(ev) = kernel.events.get_mut(idx) {
                ev.enabled = false;
            }
            cpu.regs[2] = 1;
        }
        // 0x17: ReturnFromException()
        0x17 => {
            let ret = cpu.cop0.epc;
            cpu.cop0.rfe();
            cpu.set_pc(ret);
        }
        // 0x18: SetDefaultExitFromException()
        0x18 => {
            kernel.hook_entry_int = 0;
        }
        // 0x19: HookEntryInt(addr)
        0x19 => {
            kernel.hook_entry_int = cpu.regs[4];
        }
        // 0x3D: std_out_putchar(ch)
        0x3D => {
            kernel.tty.push(cpu.regs[4] as u8);
        }
        // 0x3F: std_out_puts(str)
        0x3F => {
            let s = read_cstr(ram, cpu.regs[4]);
            kernel.tty.extend_from_slice(&s);
            kernel.tty.push(b'\n');
        }
        _ => {
            cpu.regs[2] = 0;
        }
    }
}

fn handle_c0(cpu: &mut Cpu, kernel: &mut KernelStub, func: u32) {
    match func {
        // 0x02: SysEnqIntRP(priority, struc)
        0x02 => {
            let prio = (cpu.regs[4] as usize).min(3);
            kernel.int_rp[prio] = cpu.regs[5];
            cpu.regs[2] = 0;
        }
        // 0x03: SysDeqIntRP(priority, struc)
        0x03 => {
            let prio = (cpu.regs[4] as usize).min(3);
            if kernel.int_rp[prio] == cpu.regs[5] {
                kernel.int_rp[prio] = 0;
            }
            cpu.regs[2] = 0;
        }
        // 0x0A: ChangeClearRCnt(t, flag)
        0x0A => {
            cpu.regs[2] = 0;
        }
        _ => {
            cpu.regs[2] = 0;
        }
    }
}
