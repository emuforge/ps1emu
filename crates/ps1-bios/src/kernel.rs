//! PlayStation kernel runtime services (`A0`, `B0`, `C0`, `SYSCALL`),
//! ISO-9660 `SYSTEM.CNF` / `PS-X EXE` boot loader, `SysIntRP` / `EvCB` / `TCB`
//! management, controller polling, and memory card services.

use std::collections::VecDeque;

use crate::BiosHost;
use crate::rom::{
    A0_DISPATCH_PC, B0_DISPATCH_PC, C0_DISPATCH_PC, DCB_FIRSTFILE_PC, DELIVER_EVENT_PC,
    DEVICE_RET_PC, EXC_HANDLER_PC, EXEC_RET_PC, IDLE_LOOP_PC, KERNEL_EXC_STACK, RAM_A0_TABLE,
    RAM_B0_TABLE, RAM_C0_06_STUB, RAM_C0_TABLE, RAM_DCB_ARRAY, RAM_DCB_STRINGS, RAM_EVCB_ARRAY,
    RAM_FCB_ARRAY, RAM_PATCH_SCRATCH, RAM_PCB_SLOT, RAM_SCRATCH_FCB, RAM_SYSINTRP_HEADS,
    RAM_TCB_ARRAY, RETURN_PC, RFE_EXIT_PC, ROM_FONT_BASE, ROM_VERSION_STR, TRAP_A0_BASE,
    TRAP_B0_BASE, TRAP_BOOT, TRAP_C0_BASE, TRAP_DCB_FIRSTFILE, TRAP_DELIVER_NEXT, TRAP_DEVICE_RET,
    TRAP_EXC_ENTER, TRAP_EXC_NEXT, TRAP_EXC_RFE, TRAP_EXEC_RET, TRAP_WAIT_EVENT, WAIT_EVENT_PC, jr,
    lui, nop, ori, stub_addr,
};

/// The word `malloc` keeps after the last block of the heap.
const HEAP_END_MARK: u32 = 0xFFFF_FFFE;
/// Size of a single Thread Control Block (`TCB`) in Main RAM.
const TCB_SIZE: u32 = 0xC0;
/// Size of a single Event Control Block (`EvCB`) in Main RAM.
const EVCB_SIZE: u32 = 0x1C;
/// Size of a single Device Control Block (`DCB`) in Main RAM.
const DCB_SIZE: u32 = 0x50;
/// Number of Device Control Block slots in the kernel DCB table.
const DCB_COUNT: u32 = 10;
/// The device table's first entries are the kernel's own (`tty`, `cdrom`, `bu`).
const BUILTIN_DEVICES: u32 = 3;
/// Size of a file block (`FCB`).
const FCB_SIZE: u32 = 0x2C;
/// Which call a device routine's return finishes (see `call_device`).
const DEVICE_ADD: u32 = 1;
const DEVICE_OPEN: u32 = 2;
const DEVICE_TRANSFER: u32 = 3;
const DEVICE_CLOSE: u32 = 4;

/// Event status: slot free.
const EV_FREE: u32 = 0x0000;
/// Event status: opened but disabled.
const EV_DISABLED: u32 = 0x1000;
/// Event status: enabled and waiting for delivery.
const EV_ENABLED: u32 = 0x2000;
/// Event status: delivered and pending `TestEvent`/`WaitEvent`.
const EV_DELIVERED: u32 = 0x4000;

/// Event mode: invoke callback function on delivery.
const EV_MODE_CALLBACK: u32 = 0x1000;

/// Standard PlayStation event classes.
const EV_CLASS_VBLANK: u32 = 0xF000_0001;
const EV_CLASS_CDROM: u32 = 0xF000_0003;
const EV_CLASS_DMA: u32 = 0xF000_0004;
const EV_CLASS_RCNT0: u32 = 0xF200_0000;
const EV_CLASS_RCNT3: u32 = 0xF200_0003;
const EV_CLASS_SW_CARD: u32 = 0xF400_0001;
const EV_CLASS_HW_CARD: u32 = 0xF000_0011;

/// Standard event specs.
const EV_SPEC_IRQ: u32 = 0x0002;
const EV_SPEC_IOE: u32 = 0x0004;
const EV_SPEC_TIMEOUT: u32 = 0x0100;
const EV_SPEC_NEW: u32 = 0x2000;
const EV_SPEC_ERROR: u32 = 0x8000;

/// Active step inside the native MIPS General Exception callback loop.
#[derive(Clone, Debug, Default)]
enum ExcPhase {
    #[default]
    Done,
    /// Walking `SysIntRP[prio]` linked list, about to invoke `func1` of `node`.
    SysIntCheck { prio: usize, node: u32 },
    /// Just returned from `func1`; if `$v0 != 0` invoke `func2`, then advance to `next`.
    SysIntAfterCheck { prio: usize, node: u32 },
    /// Walking `SysIntRP[0]` linked list during a `SYSCALL` exception, about to invoke `func1`.
    SyscallIntCheck { node: u32 },
    /// Just returned from `SysIntRP[0]` `func1` during `SYSCALL`; if `$v0 != 0` invoke `func2` and finish.
    SyscallIntAfterCheck { node: u32 },
    /// Running built-in hardware IRQ + event delivery, then draining queued `EvCB` callbacks.
    BuiltInIrqs,
    /// Invoking queued `EvCB` callback addresses one by one.
    EventCallbacks,
}

/// An open file descriptor backed by either `cdrom:` or `bu00:`/`bu10:`.
#[derive(Clone, Debug, Default)]
enum OpenFile {
    #[default]
    Closed,
    Tty,
    Cdrom {
        lba: u32,
        size: u32,
        pos: u32,
    },
    MemCard {
        port: usize,
        blocks: Vec<u8>,
        size: u32,
        pos: u32,
        async_io: bool,
    },
    /// A file on a device the game added itself: its routines do the work.
    Device {
        dcb: u32,
    },
}

/// Directory entry discovered by ISO-9660 or memory card enumeration.
#[derive(Clone, Debug, Default)]
struct DirEntry {
    name: String,
    lba: u32,
    size: u32,
    is_dir: bool,
}

impl forge_state::Stateful for ExcPhase {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Done => 0u8,
            Self::SysIntCheck { .. } => 1,
            Self::SysIntAfterCheck { .. } => 2,
            Self::BuiltInIrqs => 3,
            Self::EventCallbacks => 4,
            Self::SyscallIntCheck { .. } => 5,
            Self::SyscallIntAfterCheck { .. } => 6,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Done,
                1 => Self::SysIntCheck { prio: 0, node: 0 },
                2 => Self::SysIntAfterCheck { prio: 0, node: 0 },
                3 => Self::BuiltInIrqs,
                4 => Self::EventCallbacks,
                5 => Self::SyscallIntCheck { node: 0 },
                6 => Self::SyscallIntAfterCheck { node: 0 },
                _ => {
                    io.fail("invalid BIOS exception phase");
                    return;
                }
            };
        }
        match self {
            Self::SysIntCheck { prio, node } | Self::SysIntAfterCheck { prio, node } => {
                io.io(prio);
                io.io(node);
            }
            Self::SyscallIntCheck { node } | Self::SyscallIntAfterCheck { node } => {
                io.io(node);
            }
            _ => {}
        }
    }
}

impl forge_state::Stateful for OpenFile {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Closed => 0u8,
            Self::Tty => 1,
            Self::Cdrom { .. } => 2,
            Self::MemCard { .. } => 3,
            Self::Device { .. } => 4,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Closed,
                1 => Self::Tty,
                2 => Self::Cdrom { lba: 0, size: 0, pos: 0 },
                3 => {
                    Self::MemCard { port: 0, blocks: Vec::new(), size: 0, pos: 0, async_io: false }
                }
                4 => Self::Device { dcb: 0 },
                _ => {
                    io.fail("invalid BIOS open file descriptor");
                    return;
                }
            };
        }
        match self {
            Self::Closed | Self::Tty => {}
            Self::Device { dcb } => io.io(dcb),
            Self::Cdrom { lba, size, pos } => {
                io.io(lba);
                io.io(size);
                io.io(pos);
            }
            Self::MemCard { port, blocks, size, pos, async_io } => {
                io.io(port);
                io.io(blocks);
                io.io(size);
                io.io(pos);
                io.io(async_io);
            }
        }
    }
}

forge_state::state_struct!(DirEntry { name, lba, size, is_dir });

#[derive(Clone, Copy, Debug, Default)]
struct PendingCardEvent {
    class: u32,
    spec: u32,
}

forge_state::state_struct!(PendingCardEvent { class, spec });

/// Complete PlayStation kernel state owned by [`crate::Bios`].
#[derive(Clone, Debug)]
pub struct KernelState {
    num_tcb: u32,
    num_evcb: u32,
    stack_top: u32,
    hook_entry_int: u32,

    // Exception dispatch state machine
    exc_phase: ExcPhase,
    exc_skip_hook: bool,
    pending_callbacks: VecDeque<u32>,
    /// Handlers a `DeliverEvent` call still has to run before it returns.
    deliver_callbacks: VecDeque<u32>,
    waiting_event: u32,
    exec_stack: Vec<u32>,

    // Auto-clear IRQ flags
    rcnt_auto_clear: [bool; 4],
    pad_auto_clear: bool,
    vblank_counter: u32,

    // PAD driver state
    pad_started: bool,
    pad_buf: [u32; 2],
    pad_size: [u32; 2],
    outdated_pad_dest: u32,

    // Memory card state
    card_started: bool,
    card_last_chan: u32,
    pending_card_events: VecDeque<PendingCardEvent>,

    // Kernel heap (`C(08h) SysInitMemory` / `B(00h) alloc_kernel_memory`)
    kheap_base: u32,
    kheap_end: u32,
    kheap_cursor: u32,

    // C stdlib heap & PRNG
    heap_base: u32,
    heap_end: u32,
    heap_cursor: u32,
    rand_seed: u32,
    strtok_cursor: u32,
    last_error: u32,

    // File descriptors (0 = stdin, 1 = stdout, 2..15 = files)
    files: Vec<OpenFile>,
    dir_entries: Vec<DirEntry>,
    dir_cursor: usize,
    cwd: String,

    // Optional per-service call counters for `--trace-bios` diagnostics
    /// Total call count for each `A0` function index.
    pub a0_counts: [u64; 256],
    /// Total call count for each `B0` function index.
    pub b0_counts: [u64; 256],
    /// Total call count for each `C0` function index.
    pub c0_counts: [u64; 256],
    /// Total count of `SYSCALL`, `HookEntryInt`, and `SysIntRP` invocations.
    pub exc_counts: [u64; 4],
    /// Recent diagnostic log lines (capped to 40 entries).
    pub diag_log: Vec<String>,
    /// Deduplicated unimplemented BIOS calls `(table << 8) | func` (`0=A0, 1=B0, 2=C0`).
    pub unimpl_calls: Vec<u16>,
}

forge_state::state_struct!(KernelState {
    num_tcb,
    num_evcb,
    stack_top,
    hook_entry_int,
    exc_phase,
    exc_skip_hook,
    pending_callbacks,
    waiting_event,
    exec_stack,
    rcnt_auto_clear,
    pad_auto_clear,
    vblank_counter,
    pad_started,
    pad_buf,
    pad_size,
    outdated_pad_dest,
    card_started,
    card_last_chan,
    pending_card_events,
    kheap_base,
    kheap_end,
    kheap_cursor,
    heap_base,
    heap_end,
    heap_cursor,
    rand_seed,
    strtok_cursor,
    last_error,
    files,
    dir_entries,
    dir_cursor,
    cwd,
    deliver_callbacks,
} skip { a0_counts, b0_counts, c0_counts, exc_counts, diag_log, unimpl_calls });

impl Default for KernelState {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelState {
    /// Create a freshly reset kernel state.
    pub fn new() -> Self {
        let mut files = vec![OpenFile::Closed; 16];
        files[0] = OpenFile::Tty;
        files[1] = OpenFile::Tty;
        Self {
            num_tcb: 4,
            num_evcb: 16,
            stack_top: 0x801F_FF00,
            hook_entry_int: 0,
            exc_phase: ExcPhase::Done,
            exc_skip_hook: false,
            pending_callbacks: VecDeque::new(),
            deliver_callbacks: VecDeque::new(),
            waiting_event: 0,
            exec_stack: Vec::new(),
            rcnt_auto_clear: [true, true, true, true],
            pad_auto_clear: false,
            vblank_counter: 0,
            pad_started: false,
            pad_buf: [0; 2],
            pad_size: [0; 2],
            outdated_pad_dest: 0,
            card_started: false,
            card_last_chan: 0,
            pending_card_events: VecDeque::new(),
            kheap_base: 0,
            kheap_end: 0,
            kheap_cursor: 0,
            heap_base: 0,
            heap_end: 0,
            heap_cursor: 0,
            rand_seed: 1,
            strtok_cursor: 0,
            last_error: 0,
            files,
            dir_entries: Vec::new(),
            dir_cursor: 0,
            cwd: String::new(),
            a0_counts: [0; 256],
            b0_counts: [0; 256],
            c0_counts: [0; 256],
            exc_counts: [0; 4],
            diag_log: Vec::new(),
            unimpl_calls: Vec::new(),
        }
    }

    /// Reset all kernel tables and state to power-on defaults.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Install RAM vectors (`0x80`, `0xA0`, `0xB0`, `0xC0`), `A0`/`B0`/`C0` tables,
    /// and Control Block Table (`0x100..0x127`) into Main RAM.
    pub fn install_ram_kernel(&mut self, ram: &mut [u8], num_tcb: u32, num_evcb: u32) {
        self.num_tcb = num_tcb.clamp(1, 16);
        self.num_evcb = num_evcb.clamp(1, 64);

        // Zero kernel workspace `0x0000_0000..0x0000_FFFF`.
        let clear_len = 0x10000.min(ram.len());
        ram[..clear_len].fill(0);

        // Install 4-word far jumps at 0x80, 0xA0, 0xB0, 0xC0.
        let emit_jump = |ram: &mut [u8], addr: u32, reg: u32, target: u32| {
            let words =
                [lui(reg, (target >> 16) as u16), ori(reg, reg, target as u16), jr(reg), nop()];
            for (i, w) in words.iter().enumerate() {
                write_ram32(ram, addr + (i as u32) * 4, *w);
            }
        };
        // Address 0 is not empty after a console has booted, and games that read through an
        // unset NULL pointer depend on both its low halfword being non-zero (finding 21) and
        // its word dereferencing to a zero byte in RAM rather than open bus (finding 26).
        // `0x8000_0010` is our own choice: low halfword 0x0010 is non-zero, it points to the
        // zeroed gap `0x8000_0010..0x8000_007F`, and `0x8000_0004..0x8000_000F` remain zero.
        write_ram32(ram, 0x8000_0000, 0x8000_0010);
        emit_jump(ram, 0x8000_0080, 26, EXC_HANDLER_PC); // $k0 -> ROM exception handler
        emit_jump(ram, 0x8000_00A0, 8, A0_DISPATCH_PC); // $t0 -> A0 RAM-table dispatcher
        emit_jump(ram, 0x8000_00B0, 8, B0_DISPATCH_PC); // $t0 -> B0 RAM-table dispatcher
        emit_jump(ram, 0x8000_00C0, 8, C0_DISPATCH_PC); // $t0 -> C0 RAM-table dispatcher

        // Populate A0 / B0 / C0 function pointer tables in Main RAM.
        for fn_idx in 0u32..256 {
            write_ram32(ram, RAM_A0_TABLE + fn_idx * 4, stub_addr(0, fn_idx));
            write_ram32(ram, RAM_B0_TABLE + fn_idx * 4, stub_addr(1, fn_idx));
            write_ram32(ram, RAM_C0_TABLE + fn_idx * 4, stub_addr(2, fn_idx));
        }

        // Place `C(06h) ExceptionHandler` trampoline in kernel RAM so PsyQ `libcard`/`libpad`
        // patchers that read `GetC0Table()[0x06]` (+0x70/+0x74 lui/ori address pair) patch
        // safely inside kernel workspace (`RAM_PATCH_SCRATCH = 0x8000_7000`) instead of
        // decoding ROM stub opcodes into user game RAM (`0x8008_0028`).
        emit_jump(ram, RAM_C0_06_STUB, 26, EXC_HANDLER_PC);
        write_ram32(ram, RAM_C0_06_STUB + 0x70, lui(0, (RAM_PATCH_SCRATCH >> 16) as u16));
        write_ram32(ram, RAM_C0_06_STUB + 0x74, ori(0, 0, RAM_PATCH_SCRATCH as u16));
        write_ram32(ram, RAM_C0_TABLE + 0x06 * 4, RAM_C0_06_STUB);

        // Control Block Table at 0x8000_0100..0x8000_0128.
        write_ram32(ram, 0x8000_0100, RAM_SYSINTRP_HEADS);
        write_ram32(ram, 0x8000_0104, 32); // 4 priorities x 8 bytes
        write_ram32(ram, 0x8000_0108, RAM_PCB_SLOT);
        write_ram32(ram, 0x8000_010C, 4);
        write_ram32(ram, 0x8000_0110, RAM_TCB_ARRAY);
        write_ram32(ram, 0x8000_0114, self.num_tcb * TCB_SIZE);
        write_ram32(ram, 0x8000_0120, RAM_EVCB_ARRAY);
        write_ram32(ram, 0x8000_0124, self.num_evcb * EVCB_SIZE);
        write_ram32(ram, 0x8000_0150, RAM_DCB_ARRAY);
        write_ram32(ram, 0x8000_0154, DCB_COUNT * DCB_SIZE);

        // Populate standard built-in Device Control Blocks (`tty`, `cdrom`, `bu`) at RAM_DCB_ARRAY
        // so PsyQ `libmcrd` and other SDK wrappers scanning `0x8000_0150` find and hook them.
        let mut str_cursor = RAM_DCB_STRINGS;
        let mut write_cstr_ram = |ram: &mut [u8], s: &[u8]| -> u32 {
            let start = str_cursor;
            for &b in s {
                write_ram8(ram, str_cursor, b);
                str_cursor += 1;
            }
            write_ram8(ram, str_cursor, 0);
            str_cursor = (str_cursor + 4) & !3;
            start
        };
        let devices: [(&[u8], u32, u32, &[u8]); 3] = [
            (b"tty", 0x0003, 1, b"CONSOLE"),
            (b"cdrom", 0x0014, 0x0800, b"CD-ROM"),
            (b"bu", 0x0014, 0x0080, b"MEMORY CARD"),
        ];
        for (idx, (name, flags, blk, desc)) in devices.iter().enumerate() {
            let dcb = RAM_DCB_ARRAY + (idx as u32) * DCB_SIZE;
            let name_ptr = write_cstr_ram(ram, name);
            let desc_ptr = write_cstr_ram(ram, desc);
            write_ram32(ram, dcb, name_ptr);
            write_ram32(ram, dcb + 0x04, *flags);
            write_ram32(ram, dcb + 0x08, *blk);
            write_ram32(ram, dcb + 0x0C, desc_ptr);
            write_ram32(ram, dcb + 0x34, DCB_FIRSTFILE_PC);
        }

        // Initialize TCB[0] as active (0x4000) and remaining TCBs as free (0x1000).
        for idx in 0..self.num_tcb {
            let tcb = RAM_TCB_ARRAY + idx * TCB_SIZE;
            write_ram32(ram, tcb, if idx == 0 { 0x4000 } else { 0x1000 });
            write_ram32(ram, tcb + 4, 0x2000);
        }
        write_ram32(ram, RAM_PCB_SLOT, RAM_TCB_ARRAY);
    }

    /// Dispatch a `ps1-bios` ROM trap code.
    pub fn handle_trap<H: BiosHost>(&mut self, host: &mut H, code: u32) -> bool {
        match code {
            TRAP_BOOT => {
                self.cold_boot(host);
                true
            }
            TRAP_EXC_ENTER => {
                self.on_exception_enter(host);
                true
            }
            TRAP_EXC_NEXT => {
                self.on_exception_next(host);
                true
            }
            TRAP_EXC_RFE => {
                self.restore_current_tcb(host);
                true
            }
            TRAP_DELIVER_NEXT => {
                host.regs_mut()[8] = self.deliver_callbacks.pop_front().unwrap_or(0);
                true
            }
            TRAP_DEVICE_RET => {
                self.on_device_return(host);
                true
            }
            TRAP_WAIT_EVENT => {
                self.on_wait_event_poll(host);
                true
            }
            TRAP_EXEC_RET => {
                if let Some(hdr) = self.exec_stack.pop() {
                    let sp = read_ram32(host.ram(), hdr + 0x28);
                    let fp = read_ram32(host.ram(), hdr + 0x2C);
                    let gp = read_ram32(host.ram(), hdr + 0x30);
                    let ra = read_ram32(host.ram(), hdr + 0x34);
                    let s0 = read_ram32(host.ram(), hdr + 0x38);
                    let regs = host.regs_mut();
                    regs[31] = ra;
                    regs[29] = sp;
                    regs[30] = fp;
                    regs[28] = gp;
                    regs[16] = s0;
                    regs[2] = 1;
                }
                true
            }
            TRAP_DCB_FIRSTFILE => {
                // Called as `dcb->firstfile(fcb, pattern, direntry)`.
                let pattern_ptr = host.regs()[5];
                let direntry_ptr = host.regs()[6];
                self.exec_firstfile(host, pattern_ptr, direntry_ptr);
                true
            }
            c if (TRAP_A0_BASE..TRAP_A0_BASE + 256).contains(&c) => {
                self.handle_a0(host, (c - TRAP_A0_BASE) as u8);
                true
            }
            c if (TRAP_B0_BASE..TRAP_B0_BASE + 256).contains(&c) => {
                self.handle_b0(host, (c - TRAP_B0_BASE) as u8);
                true
            }
            c if (TRAP_C0_BASE..TRAP_C0_BASE + 256).contains(&c) => {
                self.handle_c0(host, (c - TRAP_C0_BASE) as u8);
                true
            }
            _ => false,
        }
    }

    /// Cold-boot hardware initialization, `SYSTEM.CNF` parsing, and `PS-X EXE` loading.
    fn cold_boot<H: BiosHost>(&mut self, host: &mut H) {
        self.reset();

        // Standard power-on hardware initialization matching post-BIOS console state.
        let dram_ctrl = if host.ram().len() > 2 * 1024 * 1024 { 0x0000_0888 } else { 0x0000_0B88 };
        host.io_write32(0x1F80_1060, dram_ctrl); // DRAM_CTRL (2 MiB stock / 8 MiB expanded)
        host.io_write32(0x1F80_10F0, 0x0765_4321); // DPCR reset
        host.io_write32(0x1F80_10F4, 0x0000_0000); // DICR clear
        host.set_i_stat(0);
        host.set_i_mask(0);
        host.io_write32(0x1F80_1814, 0x0000_0000); // GP1(00h): GPU reset
        // GP1(03h): display on, as a console's own program leaves it. Some games never send it.
        host.io_write32(0x1F80_1814, 0x0300_0000);
        host.io_write16(0x1F80_1DAA, 0xC000); // SPU enable, unmute
        // Set Timer 1 clock source to HBlank (0x0100) so PsyQ VSync() measures scanlines accurately.
        host.io_write32(0x1F80_1114, 0x0100);
        // Enable CD-ROM host interrupts (HINTMSK = 0x1F) and clear stale flags as post-boot state.
        host.io_write32(0x1F80_1800, 0x01); // Bank 1
        host.io_write32(0x1F80_1802, 0x1F); // HINTMSK = 0x1F
        host.io_write32(0x1F80_1803, 0x5F); // HCLRCTL: clear all INTs + param FIFO
        host.io_write32(0x1F80_1800, 0x00); // Bank 0
        host.io_write32(0x1F80_1803, 0x00); // HCHPCTL = 0

        if !host.cdrom_has_disc() {
            self.install_ram_kernel(host.ram_mut(), 4, 16);
            host.flush_icache();
            host.set_sr(0x4000_0401);
            host.set_pc(IDLE_LOOP_PC);
            return;
        }

        // Parse SYSTEM.CNF (or fall back to PSX.EXE).
        let mut boot_path = String::from("PSX.EXE");
        let mut num_tcb = 4u32;
        let mut num_evcb = 16u32;
        let mut stack_top = 0x801F_FF00u32;

        if let Some(cnf_bytes) = read_iso_file(host, "SYSTEM.CNF") {
            let text = String::from_utf8_lossy(&cnf_bytes);
            for line in text.lines() {
                let line = line.trim();
                if let Some((k, v)) = line.split_once('=') {
                    let key = k.trim().to_ascii_uppercase();
                    let val = v.trim();
                    match key.as_str() {
                        "BOOT" => boot_path = strip_cdrom_prefix(val).to_string(),
                        "TCB" => {
                            if let Ok(n) = u32::from_str_radix(val.trim_start_matches("0x"), 16) {
                                num_tcb = n;
                            }
                        }
                        "EVENT" => {
                            if let Ok(n) = u32::from_str_radix(val.trim_start_matches("0x"), 16) {
                                num_evcb = n;
                            }
                        }
                        "STACK" => {
                            if let Ok(n) = u32::from_str_radix(val.trim_start_matches("0x"), 16) {
                                stack_top = n;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        self.stack_top = stack_top;
        self.install_ram_kernel(host.ram_mut(), num_tcb, num_evcb);

        let Some(exe) = read_iso_file(host, &boot_path) else {
            host.flush_icache();
            host.set_pc(IDLE_LOOP_PC);
            return;
        };

        // A console starts a boot file whose header begins `SCE EXE` as it does one that
        // begins `PS-X EXE`; the fields after the name are laid out the same.
        let mut exe = exe;
        if exe.len() >= 8 && &exe[..8] == b"SCE EXE\0" {
            exe[..8].copy_from_slice(b"PS-X EXE");
        }
        if let Some((pc, gp, sp)) = load_psx_exe_into_ram(host.ram_mut(), &exe, Some(stack_top)) {
            let regs = host.regs_mut();
            regs.fill(0);
            regs[4] = 1; // argc = 1
            regs[5] = 0; // argv = NULL
            regs[28] = gp;
            regs[29] = sp;
            regs[30] = sp;
            // Enable COP2 (GTE), clear BEV (vector to 0x8000_0080), enable IM2 + IEc.
            host.set_sr(0x4000_0401);
            host.flush_icache();
            host.set_pc(pc);
        } else {
            host.flush_icache();
            host.set_pc(IDLE_LOOP_PC);
        }
    }

    // -------------------------------------------------------------------------
    // General Exception, SYSCALL, SysIntRP, HookEntryInt, and EvCB dispatch
    // -------------------------------------------------------------------------

    fn on_exception_enter<H: BiosHost>(&mut self, host: &mut H) {
        let cause = host.cause();
        let exc_code = (cause >> 2) & 0x1F;

        // SYSCALL (ExcCode == 8): Priority-0 SysIntRP handlers run first when installed
        // (games such as Dragon Warrior VII enqueue custom SYSCALL dispatchers at priority 0);
        // otherwise use the zero-overhead atomic fast path without touching TCB or stack.
        if exc_code == 8 {
            self.exc_counts[0] += 1;
            let (sysint_base, _) = Self::sysintrp_table(host.ram());
            let prio0_head = read_ram32(host.ram(), sysint_base);
            if prio0_head != 0 {
                self.save_current_tcb(host);
                self.exc_skip_hook = true;
                host.regs_mut()[29] = KERNEL_EXC_STACK;
                host.regs_mut()[28] = 0;
                self.exc_phase = ExcPhase::SyscallIntCheck { node: prio0_head };
                return;
            }
            let fn_num = host.regs()[4];
            let mut sr = host.sr();
            match fn_num {
                // 0: NoFunction
                0 => {}
                // 1: EnterCriticalSection() -> 1 if interrupts were enabled, else 0.
                1 => {
                    let was_enabled = (sr & 0x0404) == 0x0404;
                    sr &= !0x0404;
                    host.set_sr(sr);
                    host.regs_mut()[2] = u32::from(was_enabled);
                }
                // 2: ExitCriticalSection()
                2 => {
                    sr |= 0x0404;
                    host.set_sr(sr);
                }
                // 3: ChangeThreadSubFunction(tcb_ptr)
                3 => {
                    let tcb_ptr = host.regs()[5];
                    if self.diag_log.len() < 40 {
                        self.diag_log.push(format!(
                            "SYS(03h) tcb_ptr=0x{tcb_ptr:08X} epc=0x{:08X}",
                            host.epc()
                        ));
                    }
                    let next_epc = host.epc().wrapping_add(4);
                    host.set_epc(next_epc);
                    host.regs_mut()[2] = 1;
                    self.save_current_tcb(host);
                    let pcb = Self::pcb_slot_addr(host.ram());
                    write_ram32(host.ram_mut(), pcb, tcb_ptr);
                    self.restore_current_tcb(host);
                    host.set_pc(RFE_EXIT_PC);
                    return;
                }
                _ => {}
            }
            let ret_pc = host.epc().wrapping_add(4);
            host.regs_mut()[26] = ret_pc; // $k0 = EPC + 4
            host.set_pc(RFE_EXIT_PC);
            return;
        }

        // Save full thread context into the active TCB (*RAM_PCB_SLOT).
        self.save_current_tcb(host);

        // Non-IRQ CPU exception: log and skip if unhandled.
        if exc_code != 0 {
            self.exc_counts[3] += 1;
            if self.diag_log.len() < 40 {
                let epc = host.epc();
                let insn = read_ram32(host.ram(), epc);
                let rs = ((insn >> 21) & 31) as usize;
                let rt = ((insn >> 16) & 31) as usize;
                let regs = host.regs();
                self.diag_log.push(format!(
                    "FAULT exc={exc_code} epc=0x{epc:08X} insn=0x{insn:08X} rs({rs})=0x{:08X} rt({rt})=0x{:08X} sp=0x{:08X} ra=0x{:08X} sr=0x{:08X}",
                    regs[rs],
                    regs[rt],
                    regs[29],
                    regs[31],
                    host.sr(),
                ));
            }
            let pcb = Self::pcb_slot_addr(host.ram());
            let tcb = read_ram32(host.ram(), pcb);
            if tcb != 0 {
                let next_epc = host.epc().wrapping_add(4);
                write_ram32(host.ram_mut(), tcb + 0x88, next_epc);
            }
            self.restore_current_tcb(host);
            host.set_pc(RFE_EXIT_PC);
            return;
        }

        // Hardware IRQ: switch to kernel exception stack and run
        // SysIntRP -> BuiltInIrqs -> EvCB callbacks -> (HookEntryInt or ReturnFromException).
        // Keep any queued EvCB callbacks (e.g. from _card_info / _card_load / DeliverEvent).
        self.exc_counts[2] += 1;
        self.exc_skip_hook = false;
        host.regs_mut()[29] = KERNEL_EXC_STACK;
        host.regs_mut()[28] = 0;
        self.exc_phase = self.find_first_sysintrp(host.ram(), 0);
    }

    fn enter_hook_entry_int<H: BiosHost>(&mut self, host: &mut H) {
        self.exc_counts[1] += 1;
        let jb = self.hook_entry_int;
        let ra = read_ram32(host.ram(), jb);
        let sp = read_ram32(host.ram(), jb + 4);
        let fp = read_ram32(host.ram(), jb + 8);
        let mut s_regs = [0u32; 8];
        for (i, slot) in s_regs.iter_mut().enumerate() {
            *slot = read_ram32(host.ram(), jb + 12 + (i as u32) * 4);
        }
        let gp = read_ram32(host.ram(), jb + 44);
        let regs = host.regs_mut();
        regs[2] = 1; // Non-zero return value from setjmp() enters the IRQ handler branch
        regs[31] = ra;
        regs[29] = sp;
        regs[30] = fp;
        regs[16..24].copy_from_slice(&s_regs);
        regs[28] = gp;
        host.set_pc(ra);
    }

    fn on_exception_next<H: BiosHost>(&mut self, host: &mut H) {
        // Entries passed in this call without a handler to run. A chain that a game has
        // overwritten can loop: past this many, go back to the guest through a routine that
        // only returns, and walk on at the next call. The guest stays in its exception
        // handler, as on a console, and the host is not held.
        const CHAIN_STEPS: u32 = 64;
        let mut steps = 0u32;
        loop {
            match self.exc_phase.clone() {
                ExcPhase::SysIntCheck { prio, node } => {
                    let func1 = read_ram32(host.ram(), node + 8);
                    self.exc_phase = ExcPhase::SysIntAfterCheck { prio, node };
                    if func1 != 0 {
                        host.regs_mut()[8] = func1; // $t0 = func1
                        return;
                    }
                    // If func1 == 0, treat as not matched and advance.
                    let next = read_ram32(host.ram(), node);
                    self.exc_phase = self.advance_sysintrp(host.ram(), prio, next);
                    steps += 1;
                    if steps > CHAIN_STEPS {
                        host.regs_mut()[8] = RETURN_PC;
                        return;
                    }
                }
                ExcPhase::SysIntAfterCheck { prio, node } => {
                    let matched = host.regs()[2] != 0; // $v0 from func1
                    let func2 = read_ram32(host.ram(), node + 4);
                    let next = read_ram32(host.ram(), node);
                    self.exc_phase = self.advance_sysintrp(host.ram(), prio, next);
                    if matched && func2 != 0 {
                        host.regs_mut()[8] = func2; // $t0 = func2
                        return;
                    }
                }
                ExcPhase::SyscallIntCheck { node } => {
                    let func1 = read_ram32(host.ram(), node + 8);
                    self.exc_phase = ExcPhase::SyscallIntAfterCheck { node };
                    if func1 != 0 {
                        host.regs_mut()[8] = func1; // $t0 = func1
                        return;
                    }
                    let next = read_ram32(host.ram(), node);
                    if next != 0 {
                        self.exc_phase = ExcPhase::SyscallIntCheck { node: next };
                        steps += 1;
                        if steps > CHAIN_STEPS {
                            host.regs_mut()[8] = RETURN_PC;
                            return;
                        }
                    } else {
                        self.handle_builtin_syscall_on_tcb(host);
                        self.exc_phase = ExcPhase::Done;
                        host.regs_mut()[8] = 0;
                        return;
                    }
                }
                ExcPhase::SyscallIntAfterCheck { node } => {
                    let matched = host.regs()[2] != 0; // $v0 from func1
                    let func2 = read_ram32(host.ram(), node + 4);
                    let next = read_ram32(host.ram(), node);
                    if matched {
                        self.exc_phase = ExcPhase::Done;
                        host.regs_mut()[8] = func2; // $t0 = func2 (or 0 -> RFE)
                        return;
                    }
                    if next != 0 {
                        self.exc_phase = ExcPhase::SyscallIntCheck { node: next };
                    } else {
                        self.handle_builtin_syscall_on_tcb(host);
                        self.exc_phase = ExcPhase::Done;
                        host.regs_mut()[8] = 0;
                        return;
                    }
                }
                ExcPhase::BuiltInIrqs => {
                    self.exc_skip_hook = self.handle_builtin_irqs(host);
                    self.exc_phase = ExcPhase::EventCallbacks;
                }
                ExcPhase::EventCallbacks => {
                    if let Some(cb) = self.pending_callbacks.pop_front() {
                        if cb != 0 {
                            host.regs_mut()[8] = cb;
                            return;
                        }
                    } else {
                        self.exc_phase = ExcPhase::Done;
                        if self.hook_entry_int != 0 && !self.exc_skip_hook {
                            self.enter_hook_entry_int(host);
                            return;
                        }
                        host.regs_mut()[8] = 0; // $t0 = 0 -> exit loop to TRAP_EXC_RFE
                        return;
                    }
                }
                ExcPhase::Done => {
                    host.regs_mut()[8] = 0;
                    return;
                }
            }
        }
    }

    /// Live Control Block Table helpers reading `0x8000_0100..0x8000_0127`.
    /// Games such as Metal Gear Solid and Dragon Warrior VII relocate SysIntRP, PCB, TCB,
    /// and EvCB arrays at runtime by writing new base addresses and sizes here.
    #[inline]
    fn sysintrp_table(ram: &[u8]) -> (u32, u32) {
        let base = read_ram32(ram, 0x8000_0100);
        let size = read_ram32(ram, 0x8000_0104);
        let base = if base != 0 { base } else { RAM_SYSINTRP_HEADS };
        let stride = if size >= 32 { 8 } else { 4 };
        (base, stride)
    }

    #[inline]
    fn pcb_slot_addr(ram: &[u8]) -> u32 {
        let addr = read_ram32(ram, 0x8000_0108);
        if addr != 0 { addr } else { RAM_PCB_SLOT }
    }

    #[inline]
    fn tcb_table(&self, ram: &[u8]) -> (u32, u32) {
        let base = read_ram32(ram, 0x8000_0110);
        let size = read_ram32(ram, 0x8000_0114);
        let base = if base != 0 { base } else { RAM_TCB_ARRAY };
        let count = if size >= TCB_SIZE { (size / TCB_SIZE).clamp(1, 128) } else { self.num_tcb };
        (base, count)
    }

    #[inline]
    fn evcb_table(&self, ram: &[u8]) -> (u32, u32) {
        let base = read_ram32(ram, 0x8000_0120);
        let size = read_ram32(ram, 0x8000_0124);
        let base = if base != 0 { base } else { RAM_EVCB_ARRAY };
        let count =
            if size >= EVCB_SIZE { (size / EVCB_SIZE).clamp(1, 256) } else { self.num_evcb };
        (base, count)
    }

    fn find_first_sysintrp(&self, ram: &[u8], start_prio: usize) -> ExcPhase {
        let (base, stride) = Self::sysintrp_table(ram);
        for prio in start_prio..4 {
            let head = read_ram32(ram, base.wrapping_add((prio as u32) * stride));
            if head != 0 {
                return ExcPhase::SysIntCheck { prio, node: head };
            }
        }
        ExcPhase::BuiltInIrqs
    }

    fn advance_sysintrp(&self, ram: &[u8], prio: usize, next_node: u32) -> ExcPhase {
        if next_node != 0 {
            ExcPhase::SysIntCheck { prio, node: next_node }
        } else {
            self.find_first_sysintrp(ram, prio + 1)
        }
    }

    /// Execute the built-in `SYSCALL(0..=3)` service against the saved active TCB
    /// when all Priority-0 `SysIntRP` handlers declined the `SYSCALL`.
    fn handle_builtin_syscall_on_tcb<H: BiosHost>(&mut self, host: &mut H) {
        let pcb = Self::pcb_slot_addr(host.ram());
        let tcb = read_ram32(host.ram(), pcb);
        if tcb == 0 {
            return;
        }
        let fn_num = read_ram32(host.ram(), tcb + 0x08 + 4 * 4); // $a0
        let epc = read_ram32(host.ram(), tcb + 0x88);
        let mut sr = read_ram32(host.ram(), tcb + 0x94);
        let ram = host.ram_mut();
        write_ram32(ram, tcb + 0x88, epc.wrapping_add(4));
        match fn_num {
            0 => {}
            1 => {
                let was_enabled = (sr & 0x0404) == 0x0404;
                sr &= !0x0404;
                write_ram32(ram, tcb + 0x94, sr);
                write_ram32(ram, tcb + 0x08 + 2 * 4, u32::from(was_enabled));
            }
            2 => {
                sr |= 0x0404;
                write_ram32(ram, tcb + 0x94, sr);
            }
            3 => {
                let tcb_ptr = read_ram32(ram, tcb + 0x08 + 5 * 4); // $a1
                write_ram32(ram, tcb + 0x08 + 2 * 4, 1); // $v0 = 1
                write_ram32(ram, pcb, tcb_ptr);
            }
            _ => {}
        }
    }

    fn handle_builtin_irqs<H: BiosHost>(&mut self, host: &mut H) -> bool {
        let active = host.i_stat() & host.i_mask();
        if active == 0 {
            return false;
        }
        let has_hook = self.hook_entry_int != 0;

        if has_hook {
            // Per PS1 kernel spec (ChangeClearRCnt / ChangeClearPAD):
            // When auto-clear is enabled for an active VBlank or Root Counter IRQ, the BIOS
            // handler delivers the event, acknowledges that I_STAT bit, and returns early
            // from exception (skipping HookEntryInt). If any other IRQ remains pending,
            // hardware immediately re-enters the exception handler after RFE.
            if (active & (1 << 0)) != 0 && (self.pad_auto_clear || self.rcnt_auto_clear[3]) {
                self.vblank_counter = self.vblank_counter.wrapping_add(1);
                if self.pad_started {
                    self.poll_pads_into_ram(host);
                }
                self.flush_pending_card_events(host);
                self.deliver_event(host, EV_CLASS_VBLANK, EV_SPEC_IRQ);
                self.deliver_event(host, EV_CLASS_RCNT3, EV_SPEC_IRQ);
                host.set_i_stat(host.i_stat() & !(1 << 0));
                return true;
            }
            for t in 0..3u16 {
                let bit = 1u16 << (4 + t);
                if (active & bit) != 0 && self.rcnt_auto_clear[usize::from(t)] {
                    self.deliver_event(host, EV_CLASS_RCNT0 + u32::from(t), EV_SPEC_IRQ);
                    host.set_i_stat(host.i_stat() & !bit);
                    return true;
                }
            }

            // No auto-clear IRQ claimed early exit: deliver events without acknowledging
            // I_STAT bits so HookEntryInt (PsyQ ResetCallback / custom ISR) handles them.
            if (active & (1 << 0)) != 0 {
                self.vblank_counter = self.vblank_counter.wrapping_add(1);
                if self.pad_started {
                    self.poll_pads_into_ram(host);
                }
                self.flush_pending_card_events(host);
                self.deliver_event(host, EV_CLASS_VBLANK, EV_SPEC_IRQ);
                self.deliver_event(host, EV_CLASS_RCNT3, EV_SPEC_IRQ);
            }
            for t in 0..3u16 {
                let bit = 1u16 << (4 + t);
                if (active & bit) != 0 {
                    self.deliver_event(host, EV_CLASS_RCNT0 + u32::from(t), EV_SPEC_IRQ);
                }
            }
            return false;
        }

        // No HookEntryInt installed: BIOS handles and acknowledges all active IRQs.
        if (active & (1 << 0)) != 0 {
            self.vblank_counter = self.vblank_counter.wrapping_add(1);
            if self.pad_started {
                self.poll_pads_into_ram(host);
            }
            self.flush_pending_card_events(host);
            self.deliver_event(host, EV_CLASS_VBLANK, EV_SPEC_IRQ);
            self.deliver_event(host, EV_CLASS_RCNT3, EV_SPEC_IRQ);
            host.set_i_stat(host.i_stat() & !(1 << 0));
        }
        for t in 0..3u16 {
            let bit = 1u16 << (4 + t);
            if (active & bit) != 0 {
                self.deliver_event(host, EV_CLASS_RCNT0 + u32::from(t), EV_SPEC_IRQ);
                host.set_i_stat(host.i_stat() & !bit);
            }
        }
        if (active & (1 << 2)) != 0 {
            self.deliver_event(host, EV_CLASS_CDROM, EV_SPEC_IRQ);
            host.set_i_stat(host.i_stat() & !(1 << 2));
        }
        if (active & (1 << 3)) != 0 {
            self.deliver_event(host, EV_CLASS_DMA, EV_SPEC_IRQ);
            host.set_i_stat(host.i_stat() & !(1 << 3));
        }
        if (active & (1 << 7)) != 0 {
            self.deliver_event(host, EV_CLASS_HW_CARD, EV_SPEC_IOE);
            host.set_i_stat(host.i_stat() & !(1 << 7));
        }
        let still_active = host.i_stat() & host.i_mask();
        if still_active != 0 {
            host.set_i_stat(host.i_stat() & !still_active);
        }
        false
    }

    fn save_current_tcb<H: BiosHost>(&self, host: &mut H) {
        let pcb = Self::pcb_slot_addr(host.ram());
        let tcb = read_ram32(host.ram(), pcb);
        if tcb == 0 {
            return;
        }
        let regs = *host.regs();
        let (hi, lo) = host.hi_lo();
        let mut epc = host.epc();
        let sr = host.sr();
        let cause = host.cause();
        let exc_code = (cause >> 2) & 0x1F;
        let in_delay_slot = (cause & 0x8000_0000) != 0;
        // PS1 hardware GTE-at-IRQ quirk: when a hardware interrupt arrives on a COP2
        // command outside a branch delay slot, the CPU executes the GTE command before
        // vectoring while leaving EPC pointing to it. Match the real BIOS exception
        // handler by advancing the saved EPC past the already-executed GTE command.
        if exc_code == 0
            && !in_delay_slot
            && (sr & (1 << 30)) != 0
            && (epc & 3) == 0
            && epc < 0xC000_0000
        {
            let phys = epc & 0x1FFF_FFFF;
            if (phys as usize) < host.ram().len() {
                let opcode = read_ram32(host.ram(), epc);
                if (opcode & 0xFE00_0000) == 0x4A00_0000 {
                    epc = epc.wrapping_add(4);
                }
            }
        }
        let ram = host.ram_mut();
        for (i, &val) in regs.iter().enumerate() {
            write_ram32(ram, tcb + 0x08 + (i as u32) * 4, val);
        }
        write_ram32(ram, tcb + 0x88, epc);
        write_ram32(ram, tcb + 0x8C, hi);
        write_ram32(ram, tcb + 0x90, lo);
        write_ram32(ram, tcb + 0x94, sr);
        write_ram32(ram, tcb + 0x98, cause);
    }

    fn restore_current_tcb<H: BiosHost>(&self, host: &mut H) {
        let pcb = Self::pcb_slot_addr(host.ram());
        let tcb = read_ram32(host.ram(), pcb);
        if tcb == 0 {
            return;
        }
        let mut regs = [0u32; 32];
        for (i, slot) in regs.iter_mut().enumerate() {
            *slot = read_ram32(host.ram(), tcb + 0x08 + (i as u32) * 4);
        }
        let epc = read_ram32(host.ram(), tcb + 0x88);
        let hi = read_ram32(host.ram(), tcb + 0x8C);
        let lo = read_ram32(host.ram(), tcb + 0x90);
        let sr = read_ram32(host.ram(), tcb + 0x94);
        host.regs_mut().copy_from_slice(&regs);
        host.regs_mut()[0] = 0;
        host.regs_mut()[26] = epc; // $k0 = EPC for `jr $k0; rfe`
        host.set_hi_lo(hi, lo);
        host.set_sr(sr);
    }

    fn poll_pads_into_ram<H: BiosHost>(&self, host: &mut H) {
        for port in 0..2 {
            let dst = self.pad_buf[port];
            let siz = self.pad_size[port];
            // A console writes the pad's four bytes whatever length below four was given.
            if dst == 0 || siz == 0 {
                continue;
            }
            if let Some((id_lo, buttons, axes)) = host.pad_poll(port) {
                let ram = host.ram_mut();
                write_ram8(ram, dst, 0x00); // status = 0 (connected/ok)
                write_ram8(ram, dst + 1, id_lo);
                write_ram8(ram, dst + 2, (buttons & 0xFF) as u8);
                write_ram8(ram, dst + 3, (buttons >> 8) as u8);
                if siz >= 8 && id_lo == 0x73 {
                    for (i, &ax) in axes.iter().enumerate() {
                        write_ram8(ram, dst + 4 + i as u32, ax);
                    }
                }
            } else {
                write_ram8(host.ram_mut(), dst, 0xFF); // disconnected
            }
        }
        if self.outdated_pad_dest != 0 {
            let packed = Self::pack_outdated_pad_buttons(host);
            write_ram32(host.ram_mut(), self.outdated_pad_dest, packed);
        }
    }

    /// Pack controller 1 and 2 buttons in `B(16h) PAD_dr()` format: active-low, byte-swapped
    /// per port (`0xFFFF` when disconnected or not digital ID `0x41` / `0x23`).
    fn pack_outdated_pad_buttons<H: BiosHost>(host: &H) -> u32 {
        let port_word = |port: usize| -> u16 {
            match host.pad_poll(port) {
                Some((0x41 | 0x23, buttons, _)) => buttons.swap_bytes(),
                _ => 0xFFFF,
            }
        };
        u32::from(port_word(0)) | (u32::from(port_word(1)) << 16)
    }

    // -------------------------------------------------------------------------
    // Events (`EvCB` in Main RAM via Control Block Table `0x8000_0120`)
    // -------------------------------------------------------------------------

    fn open_event<H: BiosHost>(
        &self,
        host: &mut H,
        class: u32,
        spec: u32,
        mode: u32,
        func: u32,
    ) -> u32 {
        let (ev_base, ev_count) = self.evcb_table(host.ram());
        let ram = host.ram_mut();
        for idx in 0..ev_count {
            let base = ev_base.wrapping_add(idx * EVCB_SIZE);
            let status = read_ram32(ram, base + 4);
            if status == EV_FREE {
                write_ram32(ram, base, class);
                write_ram32(ram, base + 4, EV_DISABLED);
                write_ram32(ram, base + 8, spec);
                write_ram32(ram, base + 12, mode);
                write_ram32(ram, base + 16, func);
                return 0xF100_0000 | idx;
            }
        }
        0xFFFF_FFFF
    }

    fn deliver_event<H: BiosHost>(&mut self, host: &mut H, class: u32, spec: u32) {
        let (ev_base, ev_count) = self.evcb_table(host.ram());
        let ram = host.ram_mut();
        for idx in 0..ev_count {
            let base = ev_base.wrapping_add(idx * EVCB_SIZE);
            let status = read_ram32(ram, base + 4);
            if status != EV_ENABLED {
                continue;
            }
            if read_ram32(ram, base) == class && read_ram32(ram, base + 8) == spec {
                let mode = read_ram32(ram, base + 12);
                let func = read_ram32(ram, base + 16);
                if mode == EV_MODE_CALLBACK && func != 0 {
                    self.pending_callbacks.push_back(func);
                } else {
                    write_ram32(ram, base + 4, EV_DELIVERED);
                }
            }
        }
    }

    fn undeliver_event<H: BiosHost>(&self, host: &mut H, class: u32, spec: u32) {
        let (ev_base, ev_count) = self.evcb_table(host.ram());
        let ram = host.ram_mut();
        for idx in 0..ev_count {
            let base = ev_base.wrapping_add(idx * EVCB_SIZE);
            if read_ram32(ram, base + 4) == EV_DELIVERED
                && read_ram32(ram, base) == class
                && read_ram32(ram, base + 8) == spec
            {
                write_ram32(ram, base + 4, EV_ENABLED);
            }
        }
    }

    fn test_event<H: BiosHost>(&self, host: &mut H, handle: u32) -> u32 {
        let (ev_base, ev_count) = self.evcb_table(host.ram());
        let idx = handle & 0xFFFF;
        if idx >= ev_count {
            return 0;
        }
        let base = ev_base.wrapping_add(idx * EVCB_SIZE);
        let ram = host.ram_mut();
        if read_ram32(ram, base + 4) == EV_DELIVERED {
            write_ram32(ram, base + 4, EV_ENABLED);
            1
        } else {
            0
        }
    }

    fn flush_pending_card_events<H: BiosHost>(&mut self, host: &mut H) {
        while let Some(ev) = self.pending_card_events.pop_front() {
            self.deliver_event(host, ev.class, ev.spec);
        }
    }

    fn queue_card_event(&mut self, class: u32, spec: u32) {
        self.pending_card_events.push_back(PendingCardEvent { class, spec });
    }

    #[inline]
    fn card_port(chan: u32) -> Option<usize> {
        let port = (chan >> 4) & 0x0F;
        let subslot = chan & 0x0F;
        if port < 2 && subslot == 0 { Some(port as usize) } else { None }
    }

    fn on_wait_event_poll<H: BiosHost>(&mut self, host: &mut H) {
        if (host.i_mask() & 1) == 0 && !self.pending_card_events.is_empty() {
            self.flush_pending_card_events(host);
        }
        let (ev_base, ev_count) = self.evcb_table(host.ram());
        let idx = self.waiting_event & 0xFFFF;
        if idx >= ev_count {
            host.regs_mut()[2] = 0;
            host.regs_mut()[8] = 1;
            return;
        }
        let base = ev_base.wrapping_add(idx * EVCB_SIZE);
        let status = read_ram32(host.ram(), base + 4);
        if status == EV_DELIVERED {
            write_ram32(host.ram_mut(), base + 4, EV_ENABLED);
            host.regs_mut()[2] = 1;
            host.regs_mut()[8] = 1; // exit WaitEvent loop
        } else if status != EV_ENABLED {
            host.regs_mut()[2] = 0;
            host.regs_mut()[8] = 1;
        } else {
            // Keep waiting while IRQs run.
            host.regs_mut()[8] = 0;
        }
    }

    // -------------------------------------------------------------------------
    // A0 Service Table
    // -------------------------------------------------------------------------

    fn handle_a0<H: BiosHost>(&mut self, host: &mut H, func: u8) {
        self.a0_counts[usize::from(func)] += 1;
        let a0 = host.regs()[4];
        let a1 = host.regs()[5];
        let a2 = host.regs()[6];
        let a3 = host.regs()[7];

        match func {
            0x00 => self.svc_open(host, a0, a1),
            0x01 => self.svc_lseek(host, a0, a1 as i32, a2),
            0x02 => self.svc_read(host, a0, a1, a2),
            0x03 => self.svc_write(host, a0, a1, a2),
            0x04 => self.svc_close(host, a0),
            0x05 => host.regs_mut()[2] = 0, // ioctl
            0x06 => host.set_pc(IDLE_LOOP_PC),
            0x07 => host.regs_mut()[2] = u32::from(a0 <= 1),
            0x08 => host.regs_mut()[2] = 0xFFFF_FFFF,
            0x09 => {
                if a1 <= 1 {
                    host.tty_write(a0 as u8);
                }
                host.regs_mut()[2] = a0 & 0xFF;
            }
            0x0A => {
                let c = a0 as u8;
                let v = match c {
                    b'0'..=b'9' => u32::from(c - b'0'),
                    b'a'..=b'z' => u32::from(c - b'a' + 10),
                    b'A'..=b'Z' => u32::from(c - b'A' + 10),
                    _ => 0x0099_9999,
                };
                host.regs_mut()[2] = v;
            }
            0x0C => {
                let s = read_cstr_host(host, a0);
                let (val, consumed) = parse_int_base(&s, a2, false);
                if a1 != 0 {
                    host.mem_write32(a1, a0.wrapping_add(consumed as u32));
                }
                host.regs_mut()[2] = val as u32;
            }
            0x0D => {
                let s = read_cstr_host(host, a0);
                let (val, consumed) = parse_int_base(&s, a2, true);
                if a1 != 0 {
                    host.mem_write32(a1, a0.wrapping_add(consumed as u32));
                }
                host.regs_mut()[2] = val as u32;
            }
            0x0E | 0x0F => host.regs_mut()[2] = (a0 as i32).wrapping_abs() as u32,
            0x10 | 0x11 => {
                let s = read_cstr_host(host, a0);
                let (val, _) = parse_int_base(&s, 10, true);
                host.regs_mut()[2] = val as u32;
            }
            // setjmp(buf)
            0x13 => {
                let regs = *host.regs();
                host.mem_write32(a0, regs[31]); // ra
                host.mem_write32(a0.wrapping_add(4), regs[29]); // sp
                host.mem_write32(a0.wrapping_add(8), regs[30]); // fp
                for i in 0..8u32 {
                    host.mem_write32(a0.wrapping_add(12 + i * 4), regs[16 + i as usize]);
                }
                host.mem_write32(a0.wrapping_add(44), regs[28]); // gp
                host.regs_mut()[2] = 0;
            }
            // longjmp(buf, val)
            0x14 => {
                let ra = host.mem_read32(a0);
                let sp = host.mem_read32(a0.wrapping_add(4));
                let fp = host.mem_read32(a0.wrapping_add(8));
                let mut s_regs = [0u32; 8];
                for (i, slot) in s_regs.iter_mut().enumerate() {
                    *slot = host.mem_read32(a0.wrapping_add(12 + (i as u32) * 4));
                }
                let gp = host.mem_read32(a0.wrapping_add(44));
                let regs = host.regs_mut();
                regs[31] = ra;
                regs[29] = sp;
                regs[30] = fp;
                regs[16..24].copy_from_slice(&s_regs);
                regs[28] = gp;
                regs[2] = if a1 == 0 { 1 } else { a1 };
                host.set_pc(ra);
            }
            // strcat
            0x15 => {
                let dst_len = cstr_len_host(host, a0);
                let src = read_cstr_bytes_host(host, a1);
                for (i, &b) in src.iter().enumerate() {
                    host.mem_write8(a0.wrapping_add((dst_len + i) as u32), b);
                }
                host.mem_write8(a0.wrapping_add((dst_len + src.len()) as u32), 0);
                host.regs_mut()[2] = a0;
            }
            // strncat
            0x16 => {
                let dst_len = cstr_len_host(host, a0);
                let src = read_cstr_bytes_host(host, a1);
                let n = src.len().min(a2 as usize);
                for (i, &b) in src[..n].iter().enumerate() {
                    host.mem_write8(a0.wrapping_add((dst_len + i) as u32), b);
                }
                host.mem_write8(a0.wrapping_add((dst_len + n) as u32), 0);
                host.regs_mut()[2] = a0;
            }
            // strcmp
            0x17 => {
                let s1 = read_cstr_bytes_host(host, a0);
                let s2 = read_cstr_bytes_host(host, a1);
                host.regs_mut()[2] = cmp_bytes(&s1, &s2);
            }
            // strncmp
            0x18 => {
                let max = a2 as usize;
                let s1 = read_cstr_bytes_max_host(host, a0, max);
                let s2 = read_cstr_bytes_max_host(host, a1, max);
                host.regs_mut()[2] = cmp_bytes(&s1, &s2);
            }
            // strcpy
            0x19 => {
                let src = read_cstr_bytes_host(host, a1);
                for (i, &b) in src.iter().enumerate() {
                    host.mem_write8(a0.wrapping_add(i as u32), b);
                }
                host.mem_write8(a0.wrapping_add(src.len() as u32), 0);
                host.regs_mut()[2] = a0;
            }
            // strncpy
            0x1A => {
                let max = a2 as usize;
                let src = read_cstr_bytes_max_host(host, a1, max);
                for i in 0..max {
                    let b = src.get(i).copied().unwrap_or(0);
                    host.mem_write8(a0.wrapping_add(i as u32), b);
                }
                host.regs_mut()[2] = a0;
            }
            // strlen
            0x1B => host.regs_mut()[2] = cstr_len_host(host, a0) as u32,
            // index / strchr
            0x1C | 0x1E => {
                let target = a1 as u8;
                let s = read_cstr_bytes_host(host, a0);
                let found =
                    if target == 0 { Some(s.len()) } else { s.iter().position(|&b| b == target) };
                host.regs_mut()[2] = found.map_or(0, |i| a0.wrapping_add(i as u32));
            }
            // rindex / strrchr
            0x1D | 0x1F => {
                let target = a1 as u8;
                let s = read_cstr_bytes_host(host, a0);
                let found =
                    if target == 0 { Some(s.len()) } else { s.iter().rposition(|&b| b == target) };
                host.regs_mut()[2] = found.map_or(0, |i| a0.wrapping_add(i as u32));
            }
            // strpbrk
            0x20 => {
                let s = read_cstr_bytes_host(host, a0);
                let accept = read_cstr_bytes_host(host, a1);
                let found = s.iter().position(|b| accept.contains(b));
                host.regs_mut()[2] = found.map_or(0, |i| a0.wrapping_add(i as u32));
            }
            // strspn
            0x21 => {
                let s = read_cstr_bytes_host(host, a0);
                let accept = read_cstr_bytes_host(host, a1);
                let count = s.iter().take_while(|b| accept.contains(b)).count();
                host.regs_mut()[2] = count as u32;
            }
            // strcspn
            0x22 => {
                let s = read_cstr_bytes_host(host, a0);
                let reject = read_cstr_bytes_host(host, a1);
                let count = s.iter().take_while(|b| !reject.contains(b)).count();
                host.regs_mut()[2] = count as u32;
            }
            // strtok
            0x23 => {
                let start = if a0 != 0 { a0 } else { self.strtok_cursor };
                if start == 0 {
                    host.regs_mut()[2] = 0;
                    return;
                }
                let delim = read_cstr_bytes_host(host, a1);
                let mut p = start;
                while {
                    let b = host.mem_read8(p);
                    b != 0 && delim.contains(&b)
                } {
                    p = p.wrapping_add(1);
                }
                if host.mem_read8(p) == 0 {
                    self.strtok_cursor = 0;
                    host.regs_mut()[2] = 0;
                    return;
                }
                let tok_start = p;
                while {
                    let b = host.mem_read8(p);
                    b != 0 && !delim.contains(&b)
                } {
                    p = p.wrapping_add(1);
                }
                if host.mem_read8(p) != 0 {
                    host.mem_write8(p, 0);
                    self.strtok_cursor = p.wrapping_add(1);
                } else {
                    self.strtok_cursor = 0;
                }
                host.regs_mut()[2] = tok_start;
            }
            // strstr
            0x24 => {
                let hay = read_cstr_bytes_host(host, a0);
                let needle = read_cstr_bytes_host(host, a1);
                // An empty string is not found, as a console answers.
                let found = if needle.is_empty() {
                    None
                } else {
                    hay.windows(needle.len()).position(|w| w == needle.as_slice())
                };
                host.regs_mut()[2] = found.map_or(0, |i| a0.wrapping_add(i as u32));
            }
            // toupper / tolower
            0x25 => host.regs_mut()[2] = u32::from((a0 as u8).to_ascii_uppercase()),
            0x26 => host.regs_mut()[2] = u32::from((a0 as u8).to_ascii_lowercase()),
            // bcopy(src, dst, len)
            0x27 => {
                let n = a2 as usize;
                let ram_len = host.ram().len();
                if let (Some(src), Some(dst)) =
                    (main_ram_range(a0, n, ram_len), main_ram_range(a1, n, ram_len))
                {
                    host.ram_mut().copy_within(src..src + n, dst);
                    host.mark_ram_dirty(dst, n);
                } else {
                    let mut tmp = vec![0u8; n];
                    for (i, slot) in tmp.iter_mut().enumerate() {
                        *slot = host.mem_read8(a0.wrapping_add(i as u32));
                    }
                    for (i, &b) in tmp.iter().enumerate() {
                        host.mem_write8(a1.wrapping_add(i as u32), b);
                    }
                }
            }
            // bzero(dst, len)
            0x28 => {
                let n = a1 as usize;
                let ram_len = host.ram().len();
                if a0 == 0 || a1 as i32 <= 0 {
                    // A null pointer or a length that is not positive: nothing is written.
                    host.regs_mut()[2] = 0;
                } else if let Some(dst) = main_ram_range(a0, n, ram_len) {
                    host.ram_mut()[dst..dst + n].fill(0);
                    host.mark_ram_dirty(dst, n);
                } else {
                    for i in 0..a1 {
                        host.mem_write8(a0.wrapping_add(i), 0);
                    }
                }
            }
            // bcmp(a, b, len)
            0x29 => {
                let n = a2 as usize;
                let ram_len = host.ram().len();
                let mut diff = 0u32;
                if let (Some(sa), Some(sb)) =
                    (main_ram_range(a0, n, ram_len), main_ram_range(a1, n, ram_len))
                {
                    let ram = host.ram();
                    for (&x, &y) in ram[sa..sa + n].iter().zip(&ram[sb..sb + n]) {
                        if x != y {
                            diff = (i32::from(x) - i32::from(y)) as u32;
                            break;
                        }
                    }
                } else {
                    for i in 0..a2 {
                        let x = host.mem_read8(a0.wrapping_add(i));
                        let y = host.mem_read8(a1.wrapping_add(i));
                        if x != y {
                            diff = (i32::from(x) - i32::from(y)) as u32;
                            break;
                        }
                    }
                }
                host.regs_mut()[2] = diff;
            }
            // memcpy(dst, src, len) / memmove(dst, src, len)
            0x2A | 0x2C => {
                let n = a2 as usize;
                let ram_len = host.ram().len();
                if let (Some(dst), Some(src)) =
                    (main_ram_range(a0, n, ram_len), main_ram_range(a1, n, ram_len))
                {
                    host.ram_mut().copy_within(src..src + n, dst);
                    host.mark_ram_dirty(dst, n);
                } else {
                    let mut tmp = vec![0u8; n];
                    for (i, slot) in tmp.iter_mut().enumerate() {
                        *slot = host.mem_read8(a1.wrapping_add(i as u32));
                    }
                    for (i, &b) in tmp.iter().enumerate() {
                        host.mem_write8(a0.wrapping_add(i as u32), b);
                    }
                }
                host.regs_mut()[2] = a0;
            }
            // memset(dst, fill, len)
            0x2B => {
                let fill = a1 as u8;
                let n = a2 as usize;
                let ram_len = host.ram().len();
                if a0 == 0 || a2 as i32 <= 0 {
                    // A null pointer or a length that is not positive: nothing is written.
                } else if let Some(dst) = main_ram_range(a0, n, ram_len) {
                    host.ram_mut()[dst..dst + n].fill(fill);
                    host.mark_ram_dirty(dst, n);
                } else {
                    for i in 0..a2 {
                        host.mem_write8(a0.wrapping_add(i), fill);
                    }
                }
                host.regs_mut()[2] = a0;
            }
            // memcmp(a, b, len)
            0x2D => {
                let n = a2 as usize;
                let ram_len = host.ram().len();
                let mut diff = 0u32;
                if let (Some(sa), Some(sb)) =
                    (main_ram_range(a0, n, ram_len), main_ram_range(a1, n, ram_len))
                {
                    let ram = host.ram();
                    for (&x, &y) in ram[sa..sa + n].iter().zip(&ram[sb..sb + n]) {
                        if x != y {
                            diff = (i32::from(x) - i32::from(y)) as u32;
                            break;
                        }
                    }
                } else {
                    for i in 0..a2 {
                        let x = host.mem_read8(a0.wrapping_add(i));
                        let y = host.mem_read8(a1.wrapping_add(i));
                        if x != y {
                            diff = (i32::from(x) - i32::from(y)) as u32;
                            break;
                        }
                    }
                }
                host.regs_mut()[2] = diff;
            }
            // memchr(src, ch, len)
            0x2E => {
                let target = a1 as u8;
                let n = a2 as usize;
                let ram_len = host.ram().len();
                let mut found = 0u32;
                if let Some(src) = main_ram_range(a0, n, ram_len) {
                    if let Some(pos) = host.ram()[src..src + n].iter().position(|&b| b == target) {
                        found = a0.wrapping_add(pos as u32);
                    }
                } else {
                    for i in 0..a2 {
                        if host.mem_read8(a0.wrapping_add(i)) == target {
                            found = a0.wrapping_add(i);
                            break;
                        }
                    }
                }
                host.regs_mut()[2] = found;
            }
            // rand() / srand(seed)
            0x2F => {
                self.rand_seed = self.rand_seed.wrapping_mul(0x41C6_4E6D).wrapping_add(0x3039);
                host.regs_mut()[2] = (self.rand_seed >> 16) & 0x7FFF;
            }
            0x30 => self.rand_seed = a0,
            // malloc / free / calloc / realloc / InitHeap
            0x33 => host.regs_mut()[2] = self.heap_alloc(host.ram_mut(), a0),
            0x34 => self.heap_free(host.ram_mut(), a0),
            0x37 => {
                let total = a0.saturating_mul(a1);
                let ptr = self.heap_alloc(host.ram_mut(), total);
                if ptr != 0 {
                    let ram = host.ram_mut();
                    for i in 0..total {
                        write_ram8(ram, ptr.wrapping_add(i), 0);
                    }
                }
                host.regs_mut()[2] = ptr;
            }
            // realloc(old, size): the old block is given up first, so a block that shrinks
            // or can grow where it is keeps its address.
            0x38 => {
                let ptr = if a0 == 0 {
                    self.heap_alloc(host.ram_mut(), a1)
                } else if a1 == 0 {
                    self.heap_free(host.ram_mut(), a0);
                    0
                } else {
                    let old_header = read_ram32(host.ram(), a0.wrapping_sub(4));
                    let keep = a1.min(old_header & !3);
                    let saved: Vec<u8> =
                        (0..keep).map(|i| read_ram8(host.ram(), a0.wrapping_add(i))).collect();
                    self.heap_free(host.ram_mut(), a0);
                    let ptr = self.heap_alloc(host.ram_mut(), a1);
                    let ram = host.ram_mut();
                    if ptr == 0 {
                        // Nothing fits: the old block stays as it was.
                        write_ram32(ram, a0.wrapping_sub(4), old_header);
                    } else if ptr != a0 {
                        for (i, &b) in saved.iter().enumerate() {
                            write_ram8(ram, ptr.wrapping_add(i as u32), b);
                        }
                    }
                    ptr
                };
                host.regs_mut()[2] = ptr;
            }
            0x39 => {
                self.heap_base = (a0 + 3) & !3;
                self.heap_cursor = self.heap_base;
                self.heap_end = a0.wrapping_add(a1);
            }
            // putchar / puts / printf / sprintf
            0x3C => host.tty_write(a0 as u8),
            0x3E => {
                for b in read_cstr_bytes_host(host, a0) {
                    host.tty_write(b);
                }
                host.tty_write(b'\n');
            }
            0x3F => {
                let formatted = format_printf(host, a0, 1);
                if formatted.contains("VSync") && self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "A0_printf({formatted:?}) vb={} istat=0x{:04X} imask=0x{:04X} sr=0x{:08X} hook=0x{:08X} rcnt_ac={:?} pad_ac={} t1_cnt=0x{:04X} t1_mode=0x{:04X}",
                        self.vblank_counter,
                        host.i_stat(),
                        host.i_mask(),
                        host.sr(),
                        self.hook_entry_int,
                        self.rcnt_auto_clear,
                        self.pad_auto_clear,
                        host.io_read32(0x1F80_1110) & 0xFFFF,
                        host.io_read32(0x1F80_1114) & 0xFFFF,
                    ));
                }
                for &b in formatted.as_bytes() {
                    host.tty_write(b);
                }
                host.regs_mut()[2] = formatted.len() as u32;
            }
            // sprintf(dst, fmt, ...) -> A(2Bh) is memset; sprintf is A(3Bh)? Wait: A(12h) is atob, sprintf is A(3Bh) in some docs; safe to leave 0x3F as printf.
            // LoadTest(filename, headerbuf): reads the header alone, and loads nothing.
            0x41 => {
                let name = read_cstr_host(host, a0);
                let clean = &self.cdrom_path(&name);
                let mut ok = 0;
                if let Some(head) = read_iso_file_head(host, clean)
                    && &head[..8] == b"PS-X EXE"
                {
                    let ram = host.ram_mut();
                    for i in 0..0x3Cu32 {
                        write_ram8(ram, a1.wrapping_add(i), head[0x10 + i as usize]);
                    }
                    ok = 1;
                }
                host.regs_mut()[2] = ok;
            }
            // Load(filename, headerbuf)
            0x42 => {
                let name = read_cstr_host(host, a0);
                let clean = &self.cdrom_path(&name);
                if let Some(exe) = read_iso_file(host, clean) {
                    if exe.len() >= 0x800 && &exe[..8] == b"PS-X EXE" {
                        let ram = host.ram_mut();
                        // Copy 0x3C bytes of header starting at offset 0x10 into headerbuf.
                        for i in 0..0x3Cu32 {
                            write_ram8(ram, a1.wrapping_add(i), exe[0x10 + i as usize]);
                        }
                        let ok = load_psx_exe_into_ram(ram, &exe, None).is_some();
                        host.flush_icache();
                        host.regs_mut()[2] = u32::from(ok);
                    } else {
                        host.regs_mut()[2] = 0;
                    }
                } else {
                    host.regs_mut()[2] = 0;
                }
            }
            // Exec(headerbuf, param1, param2)
            0x43 => {
                let pc = read_ram32(host.ram(), a0);
                let gp = read_ram32(host.ram(), a0 + 4);
                let bss_addr = read_ram32(host.ram(), a0 + 0x18);
                let bss_size = read_ram32(host.ram(), a0 + 0x1C);
                let sp_base = read_ram32(host.ram(), a0 + 0x20);
                let sp_off = read_ram32(host.ram(), a0 + 0x24);
                let sp = sp_base.wrapping_add(sp_off);
                // Save the caller's registers in headerbuf[0x28..0x3C] (PS-X EXE 0x38..0x4B),
                // in the order a console leaves them: programs read them back themselves.
                let caller = *host.regs();
                let ram = host.ram_mut();
                write_ram32(ram, a0 + 0x28, caller[29]); // sp
                write_ram32(ram, a0 + 0x2C, caller[30]); // fp
                write_ram32(ram, a0 + 0x30, caller[28]); // gp
                write_ram32(ram, a0 + 0x34, caller[31]); // ra
                write_ram32(ram, a0 + 0x38, caller[16]); // s0
                // Zero-fill the memfill (BSS) region specified in headerbuf per PS1 BIOS Exec spec.
                if bss_addr != 0 && bss_size > 0 && bss_size <= 0x20_0000 {
                    for i in 0..bss_size {
                        write_ram8(ram, bss_addr.wrapping_add(i), 0);
                    }
                }
                self.exec_stack.push(a0);

                let regs = host.regs_mut();
                regs[4] = a1;
                regs[5] = a2;
                regs[16] = a0;
                regs[28] = gp;
                regs[31] = EXEC_RET_PC;
                // The caller's stack stays when the base is 0, whatever the offset holds.
                if sp_base != 0 {
                    regs[29] = sp;
                    regs[30] = sp;
                }
                host.flush_icache();
                host.set_pc(pc);
            }
            // FlushCache()
            0x44 => host.flush_icache(),
            // GPU_dw(Xdst, Ydst, Xsiz, Ysiz, src) / gpu_send_dma
            0x46 | 0x47 => {
                let src = read_ram32(host.ram(), host.regs()[29].wrapping_add(16));
                host.io_write32(0x1F80_1810, 0xA000_0000);
                host.io_write32(0x1F80_1810, (a0 & 0xFFFF) | ((a1 & 0xFFFF) << 16));
                host.io_write32(0x1F80_1810, (a2 & 0xFFFF) | ((a3 & 0xFFFF) << 16));
                let words = a2.saturating_mul(a3).div_ceil(2);
                for i in 0..words {
                    let w = read_ram32(host.ram(), src.wrapping_add(i * 4));
                    host.io_write32(0x1F80_1810, w);
                }
                host.regs_mut()[2] = 0;
            }
            // SendGP1Command(gp1cmd)
            0x48 => host.io_write32(0x1F80_1814, a0),
            // GPU_cw(gp0cmd)
            0x49 => host.io_write32(0x1F80_1810, a0),
            // GPU_cwp(src, num)
            0x4A => {
                for i in 0..a1 {
                    let w = read_ram32(host.ram(), a0.wrapping_add(i * 4));
                    host.io_write32(0x1F80_1810, w);
                }
            }
            // send_gpu_linked_list(src)
            0x4B => {
                host.io_write32(0x1F80_1814, 0x0400_0002); // DMA CPU -> GP0
                let dpcr = host.io_read32(0x1F80_10F0);
                host.io_write32(0x1F80_10F0, dpcr | 0x0000_0800);
                host.io_write32(0x1F80_10A0, a0 & 0x00FF_FFFF);
                host.io_write32(0x1F80_10A4, 0);
                host.io_write32(0x1F80_10A8, 0x0100_0401);
            }
            // gpu_abort_dma()
            0x4C => {
                host.io_write32(0x1F80_10A8, 0x0000_0401);
                host.io_write32(0x1F80_1814, 0x0400_0000);
            }
            // GetGPUStatus()
            0x4D => host.regs_mut()[2] = host.io_read32(0x1F80_1814),
            // gpu_sync()
            0x4E => host.regs_mut()[2] = 0,
            // LoadExec(filename, stackbase, stackoffset)
            0x51 => {
                let name = read_cstr_host(host, a0);
                let clean = &self.cdrom_path(&name);
                let stack = a1.wrapping_add(a2);
                // A console reads the file through the drive for about a second, so whatever
                // the caller left the drive doing is over before the new program starts.
                host.cdrom_settle();
                host.set_i_stat(host.i_stat() & !0x0004);
                if let Some(exe) = read_iso_file(host, clean)
                    && let Some((pc, gp, sp)) = load_psx_exe_into_ram(
                        host.ram_mut(),
                        &exe,
                        if stack != 0 { Some(stack) } else { None },
                    )
                {
                    let regs = host.regs_mut();
                    regs[4] = 1;
                    regs[5] = 0;
                    regs[28] = gp;
                    regs[29] = sp;
                    regs[30] = sp;
                    host.flush_icache();
                    host.set_pc(pc);
                    return;
                }
                host.regs_mut()[2] = 0;
            }
            // _bu_init / _96_init / _96_remove / CdInit
            0x54 | 0x71 | 0x95 => host.regs_mut()[2] = 1,
            0x55 | 0x70 => {
                self.card_started = true;
                // A console's `_bu_init` reads the directory of the card in each slot, and
                // first writes frame 63 of a card that reports itself as new, which clears
                // that report: `_card_info` after it finds a card that is not new.
                for port in 0..2 {
                    if host.memcard_present(port) {
                        host.memcard_clear_fresh(port);
                    }
                }
                host.regs_mut()[2] = 1;
            }
            0x56 | 0x72 => host.regs_mut()[2] = 1,
            // AddCDROMDevice / AddMemCardDevice / AddDummyTtyDevice
            0x96 | 0x97 | 0x99 => host.regs_mut()[2] = 1,
            // SetConf(num_evcb, num_tcb, stacktop)
            0x9C => {
                self.stack_top = a2;
                self.install_ram_kernel(host.ram_mut(), a1, a0);
                host.mark_ram_dirty(0, 0x1_0000);
            }
            // GetConf(evcb_out, tcb_out, sp_out)
            0x9D => {
                let ram = host.ram_mut();
                if a0 != 0 {
                    write_ram32(ram, a0, self.num_evcb);
                }
                if a1 != 0 {
                    write_ram32(ram, a1, self.num_tcb);
                }
                if a2 != 0 {
                    write_ram32(ram, a2, self.stack_top);
                }
            }
            // SetCdromIrqAutoAbort(type, flag)
            0x9E => host.regs_mut()[2] = 0,
            // SetMem(megabytes)
            0x9F => {
                let val = if a0 == 2 { 0x0000_0B88 } else { 0x0000_0888 };
                host.io_write32(0x1F80_1060, val);
            }
            // _boot()
            0xA0 => self.cold_boot(host),
            // EnqueueCdIntr / DequeueCdIntr
            0xA2 | 0xA3 => host.regs_mut()[2] = 1,
            // CdGetLbn(filename)
            0xA4 => {
                let name = read_cstr_host(host, a0);
                let clean = &self.cdrom_path(&name);
                host.regs_mut()[2] = find_iso_entry(host, clean).map_or(0xFFFF_FFFF, |e| e.lba);
            }
            // CdReadSector(count, sector, buffer)
            0xA5 => {
                let mut raw = [0u8; 2352];
                let mut read_count = 0u32;
                for i in 0..a0 {
                    if !host.cdrom_read_raw_sector(a1 + i, &mut raw) {
                        break;
                    }
                    let start = if raw[15] == 1 { 16 } else { 24 };
                    let dst = a2.wrapping_add(i * 2048);
                    let ram = host.ram_mut();
                    let ram_mask = (ram.len() - 1) as u32;
                    for (j, &b) in raw[start..start + 2048].iter().enumerate() {
                        write_ram8(ram, dst.wrapping_add(j as u32), b);
                    }
                    host.mark_ram_dirty((dst & ram_mask) as usize, 2048);
                    read_count += 1;
                }
                host.regs_mut()[2] = read_count;
            }
            // CdGetStatus()
            0xA6 => host.regs_mut()[2] = 0,
            // _card_info(chan) / _card_load(chan) (deliver both HwCARD and SwCARD async on VBlank,
            // matching retail BIOS where libmcrd waits on HwCARD callbacks for _card_info/_card_load)
            0xAB | 0xAC if !self.pending_card_events.is_empty() => {
                // The card call before this one has not finished: nothing is started.
                host.regs_mut()[2] = 0;
            }
            0xAB | 0xAC => {
                self.card_last_chan = a0;
                let spec = match Self::card_port(a0) {
                    Some(port) if host.memcard_present(port) => {
                        if func == 0xAB {
                            if host.memcard_is_fresh(port) { EV_SPEC_NEW } else { EV_SPEC_IOE }
                        } else {
                            host.memcard_clear_fresh(port);
                            EV_SPEC_IOE
                        }
                    }
                    _ => EV_SPEC_TIMEOUT,
                };
                self.queue_card_event(EV_CLASS_HW_CARD, spec);
                self.queue_card_event(EV_CLASS_SW_CARD, spec);
                host.regs_mut()[2] = 1;
            }
            // _card_auto(flag)
            0xAD => host.regs_mut()[2] = 1,
            // GetSystemInfo(index)
            0xB4 => {
                host.regs_mut()[2] = match a0 {
                    0 => 0x1995_1204, // Retail US BIOS date format (BCD YYYYMMDD)
                    1 => 0x0000_0000,
                    2 => ROM_VERSION_STR,
                    5 => 0x0000_0002, // 2 MiB RAM
                    _ => 0,
                };
            }
            _ => {
                let code = u16::from(func);
                if !self.unimpl_calls.contains(&code) && self.unimpl_calls.len() < 32 {
                    self.unimpl_calls.push(code);
                }
                host.regs_mut()[2] = 0;
            }
        }
    }

    // -------------------------------------------------------------------------
    // B0 Service Table
    // -------------------------------------------------------------------------

    fn handle_b0<H: BiosHost>(&mut self, host: &mut H, func: u8) {
        self.b0_counts[usize::from(func)] += 1;
        let a0 = host.regs()[4];
        let a1 = host.regs()[5];
        let a2 = host.regs()[6];
        let a3 = host.regs()[7];

        match func {
            // alloc_kernel_memory / free_kernel_memory
            0x00 => host.regs_mut()[2] = self.kheap_alloc(a0),
            0x01 => {}
            // SetRCnt(spec, target, mode)
            0x02 => {
                let idx = a0 & 3;
                if idx < 3 {
                    let base = 0x1F80_1100 + idx * 0x10;
                    let mut hw_mode = 0u32;
                    if (a2 & 0x0001) != 0 {
                        hw_mode |= 1 << 0; // sync enable
                    }
                    if (a2 & 0x0010) != 0 {
                        hw_mode |= (1 << 3) | (1 << 4); // reset on target + target IRQ
                    }
                    if (a2 & 0x0020) != 0 {
                        hw_mode |= 1 << 5; // overflow IRQ
                    }
                    if (a2 & 0x0040) != 0 {
                        hw_mode |= 1 << 6; // repeat IRQ
                    }
                    if (a2 & 0x0100) != 0 {
                        hw_mode |= 1 << 8; // clock source
                    }
                    if (a2 & 0x0200) != 0 {
                        hw_mode |= 1 << 9; // clock source /8
                    }
                    host.io_write32(base + 8, a1 & 0xFFFF);
                    host.io_write32(base + 4, hw_mode);
                }
                host.regs_mut()[2] = 1;
            }
            // GetRCnt(spec)
            0x03 => {
                let idx = a0 & 3;
                let val = if idx < 3 {
                    host.io_read32(0x1F80_1100 + idx * 0x10) & 0xFFFF
                } else {
                    self.vblank_counter & 0xFFFF
                };
                host.regs_mut()[2] = val;
            }
            // StartRCnt(spec)
            0x04 => {
                let idx = a0 & 3;
                let irq_bit = if idx < 3 { 1u16 << (4 + idx) } else { 1u16 << 0 };
                host.set_i_mask(host.i_mask() | irq_bit);
                host.regs_mut()[2] = 1;
            }
            // StopRCnt(spec)
            0x05 => {
                let idx = a0 & 3;
                let irq_bit = if idx < 3 { 1u16 << (4 + idx) } else { 1u16 << 0 };
                host.set_i_mask(host.i_mask() & !irq_bit);
                host.regs_mut()[2] = 1;
            }
            // ResetRCnt(spec)
            0x06 => {
                let idx = a0 & 3;
                if idx < 3 {
                    host.io_write32(0x1F80_1100 + idx * 0x10, 0);
                } else {
                    self.vblank_counter = 0;
                }
                host.regs_mut()[2] = 1;
            }
            // DeliverEvent(class, spec)
            0x07 => {
                if self.diag_log.len() < 12 {
                    self.diag_log.push(format!("DeliverEvent(cls=0x{a0:08X}, spec=0x{a1:04X})"));
                }
                // A handler runs before the call returns, in the caller's context. The ones
                // the kernel delivers itself on an interrupt stay in `pending_callbacks`.
                let queued = self.pending_callbacks.len();
                self.deliver_event(host, a0, a1);
                let handlers = self.pending_callbacks.split_off(queued);
                if !handlers.is_empty() {
                    self.deliver_callbacks.extend(handlers);
                    host.set_pc(DELIVER_EVENT_PC);
                }
            }
            // OpenEvent(class, spec, mode, func)
            0x08 => {
                let h = self.open_event(host, a0, a1, a2, a3);
                if self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "OpenEvent(cls=0x{a0:08X}, spec=0x{a1:04X}, mode=0x{a2:04X}, fn=0x{a3:08X}) -> 0x{h:08X}"
                    ));
                }
                host.regs_mut()[2] = h;
            }
            // CloseEvent(event)
            0x09 => {
                let (ev_base, ev_count) = self.evcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx < ev_count {
                    write_ram32(host.ram_mut(), ev_base.wrapping_add(idx * EVCB_SIZE) + 4, EV_FREE);
                }
                host.regs_mut()[2] = 1;
            }
            // WaitEvent(event)
            0x0A => {
                let (ev_base, ev_count) = self.evcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx >= ev_count {
                    host.regs_mut()[2] = 0;
                    return;
                }
                let base = ev_base.wrapping_add(idx * EVCB_SIZE);
                let status = read_ram32(host.ram(), base + 4);
                if status == EV_DELIVERED {
                    write_ram32(host.ram_mut(), base + 4, EV_ENABLED);
                    host.regs_mut()[2] = 1;
                } else if status == EV_ENABLED {
                    self.waiting_event = a0;
                    // Spin in WAIT_EVENT_PC with interrupts enabled until delivered.
                    let sr = host.sr() | 0x0401;
                    host.set_sr(sr);
                    host.set_pc(WAIT_EVENT_PC);
                } else {
                    host.regs_mut()[2] = 0;
                }
            }
            // TestEvent(event)
            0x0B => {
                let r = self.test_event(host, a0);
                host.regs_mut()[2] = r;
            }
            // EnableEvent(event)
            0x0C => {
                let (ev_base, ev_count) = self.evcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx < ev_count {
                    let base = ev_base.wrapping_add(idx * EVCB_SIZE);
                    if read_ram32(host.ram(), base + 4) != EV_FREE {
                        write_ram32(host.ram_mut(), base + 4, EV_ENABLED);
                    }
                }
                host.regs_mut()[2] = 1;
            }
            // DisableEvent(event)
            0x0D => {
                let (ev_base, ev_count) = self.evcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx < ev_count {
                    let base = ev_base.wrapping_add(idx * EVCB_SIZE);
                    if read_ram32(host.ram(), base + 4) != EV_FREE {
                        write_ram32(host.ram_mut(), base + 4, EV_DISABLED);
                    }
                }
                host.regs_mut()[2] = 1;
            }
            // OpenThread(reg_PC, reg_SP_FP, reg_GP)
            0x0E => {
                let (tcb_base, tcb_count) = self.tcb_table(host.ram());
                let ram = host.ram_mut();
                for idx in 0..tcb_count {
                    let tcb = tcb_base.wrapping_add(idx * TCB_SIZE);
                    let status = read_ram32(ram, tcb);
                    if status == 0 || status == 0x1000 {
                        for off in (0..TCB_SIZE).step_by(4) {
                            write_ram32(ram, tcb + off, 0);
                        }
                        write_ram32(ram, tcb, 0x4000); // in-use
                        write_ram32(ram, tcb + 4, 0x2000); // normal mode
                        write_ram32(ram, tcb + 0x08 + 28 * 4, a2); // GP
                        write_ram32(ram, tcb + 0x08 + 29 * 4, a1); // SP
                        write_ram32(ram, tcb + 0x08 + 30 * 4, a1); // FP
                        write_ram32(ram, tcb + 0x88, a0); // EPC = entry PC
                        // Store exception-mode SR (IEp=1 in bit 2) so `rfe` shifts IEp -> IEc=1.
                        write_ram32(ram, tcb + 0x94, 0x4000_0404); // SR
                        let h = 0xFF00_0000 | idx;
                        if self.diag_log.len() < 40 {
                            self.diag_log.push(format!(
                                "OpenThread(pc=0x{a0:08X}, sp=0x{a1:08X}, gp=0x{a2:08X}) -> 0x{h:08X}"
                            ));
                        }
                        host.regs_mut()[2] = h;
                        return;
                    }
                }
                if self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "OpenThread(pc=0x{a0:08X}, sp=0x{a1:08X}, gp=0x{a2:08X}) -> FULL"
                    ));
                }
                host.regs_mut()[2] = 0xFFFF_FFFF;
            }
            // CloseThread(handle)
            0x0F => {
                let (tcb_base, tcb_count) = self.tcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx < tcb_count {
                    write_ram32(host.ram_mut(), tcb_base.wrapping_add(idx * TCB_SIZE), 0x1000);
                }
                host.regs_mut()[2] = 1;
            }
            // ChangeThread(handle)
            0x10 => {
                let (tcb_base, tcb_count) = self.tcb_table(host.ram());
                let idx = a0 & 0xFFFF;
                if idx < tcb_count {
                    let ra = host.regs()[31];
                    let sr = host.sr();
                    // Shift SR[3:0] -> SR[5:2] so `rfe` restores the caller's IEc/KUc when resumed.
                    let saved_sr = (sr & !0x3F) | ((sr & 0x0F) << 2);
                    host.set_sr(saved_sr);
                    host.set_epc(ra);
                    host.regs_mut()[2] = 1; // Return value when this thread is resumed
                    self.save_current_tcb(host);
                    let new_tcb = tcb_base.wrapping_add(idx * TCB_SIZE);
                    let pcb = Self::pcb_slot_addr(host.ram());
                    write_ram32(host.ram_mut(), pcb, new_tcb);
                    self.restore_current_tcb(host);
                    host.set_pc(RFE_EXIT_PC);
                    return;
                }
                host.regs_mut()[2] = 0;
            }
            // InitPad(buf1, siz1, buf2, siz2)
            0x12 => {
                self.pad_buf = [a0, a2];
                self.pad_size = [a1, a3];
                // Polling that StartPad started goes on: a game may call that first.
                if a0 != 0 && a1 > 0 {
                    for i in 0..a1 {
                        write_ram8(host.ram_mut(), a0.wrapping_add(i), 0x00);
                    }
                }
                if a2 != 0 && a3 > 0 {
                    for i in 0..a3 {
                        write_ram8(host.ram_mut(), a2.wrapping_add(i), 0x00);
                    }
                }
                host.regs_mut()[2] = 1;
            }
            // StartPad()
            0x13 => {
                self.pad_started = true;
                // StartPAD turns the pad's auto-clear on: a ChangeClearPAD(0) after it answers 1.
                self.pad_auto_clear = true;
                host.set_i_mask(host.i_mask() | 1); // ensure VBlank IRQ0 enabled
                self.poll_pads_into_ram(host);
                // Returns with interrupts on, as ExitCriticalSection leaves them.
                host.set_sr(host.sr() | 0x0401);
                host.regs_mut()[2] = 1;
            }
            // StopPad()
            0x14 => {
                self.pad_started = false;
                host.regs_mut()[2] = 0;
            }
            // OutdatedPadInitAndStart(type, button_dest, unused, unused)
            0x15 => {
                self.outdated_pad_dest = a1;
                self.pad_started = true;
                host.set_i_mask(host.i_mask() | 1);
                self.poll_pads_into_ram(host);
                // Returns with interrupts enabled, whatever SR it was entered with.
                host.set_sr(host.sr() | 0x0401);
                host.regs_mut()[2] = 2;
            }
            // OutdatedPadGetButtons() / PAD_dr()
            0x16 => {
                let packed = Self::pack_outdated_pad_buttons(host);
                if self.outdated_pad_dest != 0 {
                    write_ram32(host.ram_mut(), self.outdated_pad_dest, packed);
                }
                host.regs_mut()[2] = packed;
            }
            // ReturnFromException()
            0x17 => {
                self.exc_phase = ExcPhase::Done;
                self.restore_current_tcb(host);
                host.set_pc(RFE_EXIT_PC);
            }
            // SetDefaultExitFromException()
            0x18 => {
                self.hook_entry_int = 0;
                host.regs_mut()[2] = 0;
            }
            // HookEntryInt(addr)
            0x19 => {
                self.hook_entry_int = a0;
                host.regs_mut()[2] = 0;
            }
            // UnDeliverEvent(class, spec)
            0x20 => self.undeliver_event(host, a0, a1),
            // File I/O mirrors
            0x32 => self.svc_open(host, a0, a1),
            0x33 => self.svc_lseek(host, a0, a1 as i32, a2),
            0x34 => self.svc_read(host, a0, a1, a2),
            0x35 => self.svc_write(host, a0, a1, a2),
            0x36 => self.svc_close(host, a0),
            0x37 => host.regs_mut()[2] = 0,
            0x38 => host.set_pc(IDLE_LOOP_PC),
            0x39 => host.regs_mut()[2] = u32::from(a0 <= 1),
            0x3A => host.regs_mut()[2] = 0xFFFF_FFFF,
            0x3B => {
                if a1 <= 1 {
                    host.tty_write(a0 as u8);
                }
                host.regs_mut()[2] = a0 & 0xFF;
            }
            0x3D => host.tty_write(a0 as u8),
            0x3F => {
                let s = read_cstr_host(host, a0);
                if self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "B0_puts({s:?}) vb={} istat=0x{:04X} imask=0x{:04X} sr=0x{:08X}",
                        self.vblank_counter,
                        host.i_stat(),
                        host.i_mask(),
                        host.sr()
                    ));
                }
                for b in s.bytes() {
                    host.tty_write(b);
                }
                host.tty_write(b'\n');
            }
            // cd(name)
            0x40 => {
                self.cwd = self.cdrom_path(&read_cstr_host(host, a0));
                host.regs_mut()[2] = 1;
            }
            // format(devicename)
            0x41 => self.svc_format(host, a0),
            // firstfile(filename, direntry)
            0x42 => {
                let pattern = read_cstr_host(host, a0);
                let lower = pattern.to_ascii_lowercase();
                let dev_name = if lower.starts_with("bu") {
                    "bu"
                } else if lower.starts_with("tty") {
                    "tty"
                } else {
                    "cdrom"
                };
                if let Some(patched_fn) = self.find_patched_dcb_firstfile(host.ram(), dev_name) {
                    // Invoke game/SDK hook as `dcb->firstfile(fcb, pattern, direntry)`.
                    let ram = host.ram_mut();
                    for off in (0..0x40u32).step_by(4) {
                        write_ram32(ram, RAM_SCRATCH_FCB + off, 0);
                    }
                    let regs = host.regs_mut();
                    regs[4] = RAM_SCRATCH_FCB;
                    regs[5] = a0;
                    regs[6] = a1;
                    host.set_pc(patched_fn);
                } else {
                    self.exec_firstfile(host, a0, a1);
                }
            }
            // nextfile(direntry)
            0x43 => {
                if let Some(entry) = self.dir_entries.get(self.dir_cursor) {
                    write_direntry(host, a0, entry);
                    self.dir_cursor += 1;
                    host.regs_mut()[2] = a0;
                } else {
                    host.regs_mut()[2] = 0;
                }
            }
            // rename(oldname, newname)
            0x44 => self.svc_rename(host, a0, a1),
            // erase(filename)
            0x45 => self.svc_erase(host, a0),
            // undelete(filename)
            0x46 => self.svc_undelete(host, a0),
            // AddDrv / DelDrv / PrintInstalledDevices
            // AddDevice(dcb)
            0x47 => self.svc_add_device(host, a0),
            // DelDevice(name)
            0x48 => self.svc_del_device(host, a0),
            0x49 => host.regs_mut()[2] = 1,
            // InitCard / StartCard / StopCard
            0x4A => {
                self.card_started = false;
                if a0 != 0 {
                    self.pad_started = true;
                }
                host.regs_mut()[2] = 1;
            }
            0x4B => {
                self.card_started = true;
                host.set_i_mask(host.i_mask() | 1);
                // Returns with interrupts on, as ExitCriticalSection leaves them.
                host.set_sr(host.sr() | 0x0401);
                host.regs_mut()[2] = 1;
            }
            0x4C => {
                self.card_started = false;
                host.regs_mut()[2] = 1;
            }
            // _card_write(chan, sector, src) (HwCARD event only, async on VBlank)
            0x4E => {
                let frame = a1 as usize;
                self.card_last_chan = a0;
                let mut buf = [0u8; 128];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = host.mem_read8(a2.wrapping_add(i as u32));
                }
                let ok = Self::card_port(a0)
                    .is_some_and(|port| host.memcard_write_frame(port, frame, &buf));
                let spec = if ok { EV_SPEC_IOE } else { EV_SPEC_TIMEOUT };
                self.queue_card_event(EV_CLASS_HW_CARD, spec);
                host.regs_mut()[2] = 1;
            }
            // _card_read(chan, sector, dst) (HwCARD event only, async on VBlank)
            0x4F => {
                let frame = a1 as usize;
                self.card_last_chan = a0;
                let mut buf = [0u8; 128];
                let ok = Self::card_port(a0)
                    .is_some_and(|port| host.memcard_read_frame(port, frame, &mut buf));
                if ok {
                    for (i, &b) in buf.iter().enumerate() {
                        host.mem_write8(a2.wrapping_add(i as u32), b);
                    }
                }
                let spec = if ok { EV_SPEC_IOE } else { EV_SPEC_TIMEOUT };
                self.queue_card_event(EV_CLASS_HW_CARD, spec);
                host.regs_mut()[2] = 1;
            }
            // _new_card()
            0x50 => host.regs_mut()[2] = 0,
            // Krom2RawAdd(shiftjis_code)
            0x51 => {
                host.regs_mut()[2] = krom2_raw_add(a0 & 0xFFFF);
            }
            // Krom2Offset(shiftjis_code)
            0x53 => {
                let raw = krom2_raw_add(a0 & 0xFFFF);
                host.regs_mut()[2] =
                    if raw == 0xFFFF_FFFF { 0xFFFF_FFFF } else { raw.wrapping_sub(ROM_FONT_BASE) };
            }
            // GetLastError / GetLastFileError
            0x54 | 0x55 => host.regs_mut()[2] = self.last_error,
            // GetC0Table() / GetB0Table()
            0x56 => host.regs_mut()[2] = RAM_C0_TABLE,
            0x57 => host.regs_mut()[2] = RAM_B0_TABLE,
            // _card_chan()
            0x58 => host.regs_mut()[2] = self.card_last_chan,
            // ChangeClearPAD(int)
            0x5B => {
                if self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "ChangeClearPAD({a0}) istat=0x{:04X} imask=0x{:04X}",
                        host.i_stat(),
                        host.i_mask()
                    ));
                }
                let prev = self.pad_auto_clear;
                self.pad_auto_clear = a0 != 0;
                host.regs_mut()[2] = u32::from(prev);
            }
            // _card_status(slot) / _card_wait(slot)
            0x5C | 0x5D => host.regs_mut()[2] = 1,
            _ => {
                let code = 0x0100 | u16::from(func);
                if !self.unimpl_calls.contains(&code) && self.unimpl_calls.len() < 32 {
                    self.unimpl_calls.push(code);
                }
                host.regs_mut()[2] = 0;
            }
        }
    }

    // -------------------------------------------------------------------------
    // C0 Service Table
    // -------------------------------------------------------------------------

    fn handle_c0<H: BiosHost>(&mut self, host: &mut H, func: u8) {
        self.c0_counts[usize::from(func)] += 1;
        let a0 = host.regs()[4];
        let a1 = host.regs()[5];

        match func {
            // EnqueueTimerAndVblankIrqs / EnqueueSyscallHandler / InitDefInt / InstallExceptionHandlers
            0x00 | 0x01 | 0x07 | 0x0C | 0x12 | 0x13 | 0x1C => {
                host.regs_mut()[2] = 1;
            }
            // SysEnqIntRP(priority, struc)
            0x02 => {
                let prio = a0 & 3;
                let (base, stride) = Self::sysintrp_table(host.ram());
                let head_addr = base.wrapping_add(prio * stride);
                let prev_head = read_ram32(host.ram(), head_addr);
                if prev_head != a1 {
                    write_ram32(host.ram_mut(), a1, prev_head);
                    write_ram32(host.ram_mut(), head_addr, a1);
                }
                host.regs_mut()[2] = 1;
            }
            // SysDeqIntRP(priority, struc)
            0x03 => {
                let prio = a0 & 3;
                let (base, stride) = Self::sysintrp_table(host.ram());
                let mut prev_ptr_addr = base.wrapping_add(prio * stride);
                for _ in 0..64 {
                    let cur = read_ram32(host.ram(), prev_ptr_addr);
                    if cur == 0 {
                        break;
                    }
                    let next = read_ram32(host.ram(), cur);
                    if cur == a1 {
                        write_ram32(host.ram_mut(), prev_ptr_addr, next);
                        break;
                    }
                    prev_ptr_addr = cur;
                }
                host.regs_mut()[2] = 1;
            }
            // SysInitMemory(addr, size)
            0x08 => {
                self.kheap_base = (a0 + 3) & !3;
                self.kheap_cursor = self.kheap_base;
                self.kheap_end = a0.wrapping_add(a1);
                host.regs_mut()[2] = 1;
            }
            // ChangeClearRCnt(t, flag): flag!=0 -> BIOS auto-clears IRQ,
            // flag==0 -> BIOS leaves IRQ in I_STAT for HookEntryInt / custom VSync handler.
            0x0A => {
                let t = (a0 & 3) as usize;
                if self.diag_log.len() < 40 {
                    self.diag_log.push(format!(
                        "ChangeClearRCnt(t={t}, flag={a1}) istat=0x{:04X} imask=0x{:04X}",
                        host.i_stat(),
                        host.i_mask()
                    ));
                }
                let prev = self.rcnt_auto_clear[t];
                self.rcnt_auto_clear[t] = a1 != 0;
                host.regs_mut()[2] = u32::from(prev);
            }
            // Retail BIOS returns 0 for DTL-H2000 dev_sio_* calls C(0Eh..=11h).
            0x0E..=0x11 => host.regs_mut()[2] = 0,
            _ => {
                let code = 0x0200 | u16::from(func);
                if !self.unimpl_calls.contains(&code) && self.unimpl_calls.len() < 32 {
                    self.unimpl_calls.push(code);
                }
                host.regs_mut()[2] = 0;
            }
        }
    }

    // -------------------------------------------------------------------------
    // File I/O (`cdrom:`, `bu00:`, `bu10:`, `tty:`) and Heap Allocator
    // -------------------------------------------------------------------------

    fn find_patched_dcb_firstfile(&self, ram: &[u8], dev_name: &str) -> Option<u32> {
        let base = read_ram32(ram, 0x8000_0150);
        let size = read_ram32(ram, 0x8000_0154);
        if base == 0 || size < DCB_SIZE {
            return None;
        }
        let count = (size / DCB_SIZE).min(32);
        for idx in 0..count {
            let dcb = base.wrapping_add(idx * DCB_SIZE);
            let name_ptr = read_ram32(ram, dcb);
            if name_ptr == 0 {
                continue;
            }
            if read_cstr(ram, name_ptr).eq_ignore_ascii_case(dev_name) {
                let fn_ptr = read_ram32(ram, dcb + 0x34);
                if fn_ptr != 0 && fn_ptr != DCB_FIRSTFILE_PC {
                    return Some(fn_ptr);
                }
                return None;
            }
        }
        None
    }

    fn exec_firstfile<H: BiosHost>(&mut self, host: &mut H, pattern_ptr: u32, direntry_ptr: u32) {
        let pattern = read_cstr_host(host, pattern_ptr);
        let lower = pattern.to_ascii_lowercase();
        if lower.starts_with("bu00:") || lower.starts_with("bu10:") {
            let port = usize::from(lower.starts_with("bu10:"));
            let spec = if host.memcard_present(port) { EV_SPEC_IOE } else { EV_SPEC_TIMEOUT };
            // `firstfile` is synchronous: deliver HwCARD immediately so the card is idle
            // (not marked busy in `pending_card_events`) if `_card_info` is called right after.
            self.deliver_event(host, EV_CLASS_HW_CARD, spec);
        }
        self.dir_entries = enumerate_files(host, &pattern);
        self.dir_cursor = 0;
        if let Some(entry) = self.dir_entries.first() {
            write_direntry(host, direntry_ptr, entry);
            self.dir_cursor = 1;
            host.regs_mut()[2] = direntry_ptr;
        } else {
            host.regs_mut()[2] = 0;
        }
    }

    fn kheap_alloc(&mut self, size: u32) -> u32 {
        let aligned = (size.max(4) + 3) & !3;
        if self.kheap_base == 0 {
            self.kheap_base = 0x8000_8000;
            self.kheap_cursor = self.kheap_base;
            self.kheap_end = 0x8000_E000;
        }
        let next = self.kheap_cursor.saturating_add(aligned);
        if next > self.kheap_end {
            return 0;
        }
        let ptr = self.kheap_cursor;
        self.kheap_cursor = next;
        ptr
    }

    /// `A(33h) malloc`. The heap is a chain of blocks in RAM from `heap_base` up to
    /// `heap_cursor`, each a 4-byte header (its size, bit 0 set when free) and its bytes,
    /// with `HEAP_END_MARK` at `heap_cursor`. A freed block that is large enough is used
    /// again and split; otherwise the chain grows at `heap_cursor`.
    fn heap_alloc(&mut self, ram: &mut [u8], size: u32) -> u32 {
        if self.heap_base == 0 {
            self.heap_base = 0x8010_0000;
            self.heap_cursor = self.heap_base;
            self.heap_end = 0x801E_0000;
        }
        let Some(want) = size.checked_add(3).map(|n| n & !3) else {
            return 0;
        };
        let mut p = self.heap_base;
        while p < self.heap_cursor {
            let header = read_ram32(ram, p);
            if header == HEAP_END_MARK {
                // Left behind by a call that failed.
                p += 4;
                continue;
            }
            let mut len = header & !3;
            if header & 1 != 0 {
                // Take in the free blocks that follow.
                loop {
                    let next = p.saturating_add(4).saturating_add(len);
                    if next >= self.heap_cursor {
                        break;
                    }
                    let h = read_ram32(ram, next);
                    if h == HEAP_END_MARK || h & 1 == 0 {
                        break;
                    }
                    len = len.saturating_add(4 + (h & !3));
                }
                if len >= want {
                    write_ram32(ram, p, want);
                    if len > want {
                        write_ram32(ram, p + 4 + want, (len - want - 4) | 1);
                    }
                    return p + 4;
                }
                write_ram32(ram, p, len | 1);
            }
            p = p.saturating_add(4).saturating_add(len);
        }
        let at = self.heap_cursor;
        let end = u64::from(at) + 4 + u64::from(want) + 4;
        if end > u64::from(self.heap_end) {
            // A call that fails leaves the mark and moves on by one word.
            if u64::from(at) + 4 <= u64::from(self.heap_end) {
                write_ram32(ram, at, HEAP_END_MARK);
                self.heap_cursor = at + 4;
            }
            return 0;
        }
        write_ram32(ram, at, want);
        self.heap_cursor = at + 4 + want;
        write_ram32(ram, self.heap_cursor, HEAP_END_MARK);
        at + 4
    }

    /// `A(34h) free`: sets bit 0 of the block's header. `malloc` joins free blocks later.
    fn heap_free(&mut self, ram: &mut [u8], ptr: u32) {
        let header = ptr.wrapping_sub(4);
        if self.heap_base != 0 && header >= self.heap_base && header < self.heap_cursor {
            let h = read_ram32(ram, header);
            if h != HEAP_END_MARK {
                write_ram32(ram, header, h | 1);
            }
        }
    }

    /// A disc path without its device name. A name that starts with a backslash is taken
    /// from the root; any other is taken from the directory `B(40h) chdir` set.
    fn cdrom_path(&self, path: &str) -> String {
        let trimmed = path.trim();
        let after_dev = match trimmed.split_at_checked(6) {
            Some((dev, rest)) if dev.eq_ignore_ascii_case("cdrom:") => rest,
            _ => trimmed,
        };
        let name = after_dev.trim_start_matches(['\\', '/']);
        if name.len() != after_dev.len() || self.cwd.is_empty() {
            name.to_string()
        } else {
            format!("{}\\{name}", self.cwd)
        }
    }

    fn svc_open<H: BiosHost>(&mut self, host: &mut H, path_ptr: u32, mode: u32) {
        self.last_error = 0;
        let path = read_cstr_host(host, path_ptr);
        let lower = path.to_ascii_lowercase();
        if let Some((dcb, name_len)) = find_game_device(host.ram(), &lower) {
            self.open_on_game_device(host, dcb, path_ptr.wrapping_add(name_len), mode);
            return;
        }
        let mut is_async_card = false;
        let mut card_file_missing = false;
        let entry = if lower.starts_with("tty") {
            Some(OpenFile::Tty)
        } else if let Some((port, fname)) = parse_memcard_path(&path) {
            is_async_card = (mode & 0x8000) != 0;
            if !host.memcard_present(port) || !memcard_is_formatted(host, port) {
                None
            } else if (mode & 0x0200) != 0 {
                // O_CREAT: allocate `(mode >> 16) & 0xFFFF` blocks (default 1, max 15).
                let req_blocks = (((mode >> 16) & 0xFFFF) as usize).max(1);
                if fname.is_empty()
                    || req_blocks > 15
                    || find_memcard_file(host, port, fname).is_some()
                {
                    self.last_error = 17; // EEXIST / EINVAL
                    None
                } else if let Some(blocks) = create_memcard_file(host, port, fname, req_blocks) {
                    Some(OpenFile::MemCard {
                        port,
                        blocks,
                        size: (req_blocks as u32) * 8192,
                        pos: 0,
                        async_io: is_async_card,
                    })
                } else {
                    self.last_error = 28; // ENOSPC
                    None
                }
            } else {
                let found = find_memcard_file(host, port, fname);
                card_file_missing = found.is_none();
                found.map(|(blk, size)| {
                    let blocks = collect_memcard_blocks(host, port, blk);
                    OpenFile::MemCard { port, blocks, size, pos: 0, async_io: is_async_card }
                })
            }
        } else {
            let clean = &self.cdrom_path(&path);
            find_iso_entry(host, clean).map(|e| OpenFile::Cdrom {
                lba: e.lba,
                size: e.size,
                pos: 0,
            })
        };

        let Some(open_file) = entry else {
            if self.last_error == 0 {
                self.last_error = 2; // ENOENT
            }
            // A console answers an open of a file that a formatted card does not hold from
            // the directory it already has: the call returns at once and no card event
            // follows, so the card is free for the call after it.
            if is_async_card && !card_file_missing {
                self.queue_card_event(EV_CLASS_SW_CARD, EV_SPEC_ERROR);
            }
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        };

        for (fd, slot) in self.files.iter_mut().enumerate().skip(2) {
            if matches!(slot, OpenFile::Closed) {
                *slot = open_file;
                self.last_error = 0;
                if is_async_card {
                    self.queue_card_event(EV_CLASS_SW_CARD, EV_SPEC_IOE);
                }
                host.regs_mut()[2] = fd as u32;
                return;
            }
        }
        host.regs_mut()[2] = 0xFFFF_FFFF;
    }

    fn svc_lseek<H: BiosHost>(&mut self, host: &mut H, fd: u32, offset: i32, seek_type: u32) {
        let Some(slot) = self.files.get_mut(fd as usize) else {
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        };
        let new_pos = match slot {
            OpenFile::Cdrom { size, pos, .. } | OpenFile::MemCard { size, pos, .. } => {
                let base = match seek_type {
                    0 => 0i64,
                    1 => i64::from(*pos),
                    2 => i64::from(*size),
                    _ => {
                        host.regs_mut()[2] = 0xFFFF_FFFF;
                        return;
                    }
                };
                let target = (base + i64::from(offset)).clamp(0, i64::from(*size)) as u32;
                *pos = target;
                target
            }
            _ => 0xFFFF_FFFF,
        };
        host.regs_mut()[2] = new_pos;
    }

    fn svc_read<H: BiosHost>(&mut self, host: &mut H, fd: u32, dst: u32, len: u32) {
        let Some(file) = self.files.get(fd as usize).cloned() else {
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        };
        match file {
            OpenFile::Device { dcb } => self.transfer_on_game_device(host, dcb, fd, 1, dst, len),
            OpenFile::Cdrom { lba, size, mut pos } => {
                let to_read = len.min(size.saturating_sub(pos));
                let mut raw = [0u8; 2352];
                let mut done = 0u32;
                while done < to_read {
                    let sec_idx = pos / 2048;
                    let sec_off = (pos % 2048) as usize;
                    let chunk = (2048 - sec_off).min((to_read - done) as usize);
                    if !host.cdrom_read_raw_sector(lba + sec_idx, &mut raw) {
                        break;
                    }
                    let start = if raw[15] == 1 { 16 } else { 24 };
                    for i in 0..chunk {
                        host.mem_write8(
                            dst.wrapping_add(done + i as u32),
                            raw[start + sec_off + i],
                        );
                    }
                    pos += chunk as u32;
                    done += chunk as u32;
                }
                if let Some(OpenFile::Cdrom { pos: p, .. }) = self.files.get_mut(fd as usize) {
                    *p = pos;
                }
                host.regs_mut()[2] = done;
            }
            OpenFile::MemCard { port, blocks, size, mut pos, async_io } => {
                let max_bytes = size.min((blocks.len() as u32) * 8192);
                let to_read = len.min(max_bytes.saturating_sub(pos));
                let mut frame_buf = [0u8; 128];
                let mut done = 0u32;
                while done < to_read {
                    let blk_idx = (pos / 8192) as usize;
                    let Some(&slot) = blocks.get(blk_idx) else {
                        break;
                    };
                    let blk_off = (pos % 8192) as usize;
                    let frame = usize::from(slot) * 64 + blk_off / 128;
                    let off = blk_off % 128;
                    let chunk = (128 - off).min((to_read - done) as usize);
                    if !host.memcard_read_frame(port, frame, &mut frame_buf) {
                        break;
                    }
                    for i in 0..chunk {
                        host.mem_write8(dst.wrapping_add(done + i as u32), frame_buf[off + i]);
                    }
                    pos += chunk as u32;
                    done += chunk as u32;
                }
                if let Some(OpenFile::MemCard { pos: p, .. }) = self.files.get_mut(fd as usize) {
                    *p = pos;
                }
                if async_io {
                    self.queue_card_event(EV_CLASS_SW_CARD, EV_SPEC_IOE);
                }
                host.regs_mut()[2] = done;
            }
            _ => host.regs_mut()[2] = 0xFFFF_FFFF,
        }
    }

    fn svc_write<H: BiosHost>(&mut self, host: &mut H, fd: u32, src: u32, len: u32) {
        let Some(file) = self.files.get(fd as usize).cloned() else {
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        };
        match file {
            OpenFile::Device { dcb } => self.transfer_on_game_device(host, dcb, fd, 2, src, len),
            OpenFile::Tty => {
                for i in 0..len {
                    let b = host.mem_read8(src.wrapping_add(i));
                    host.tty_write(b);
                }
                host.regs_mut()[2] = len;
            }
            OpenFile::MemCard { port, blocks, size, mut pos, async_io } => {
                let max_bytes = size.min((blocks.len() as u32) * 8192);
                let to_write = len.min(max_bytes.saturating_sub(pos));
                let mut frame_buf = [0u8; 128];
                let mut done = 0u32;
                while done < to_write {
                    let blk_idx = (pos / 8192) as usize;
                    let Some(&slot) = blocks.get(blk_idx) else {
                        break;
                    };
                    let blk_off = (pos % 8192) as usize;
                    let frame = usize::from(slot) * 64 + blk_off / 128;
                    let off = blk_off % 128;
                    let chunk = (128 - off).min((to_write - done) as usize);
                    if (off != 0 || chunk < 128)
                        && !host.memcard_read_frame(port, frame, &mut frame_buf)
                    {
                        break;
                    }
                    for i in 0..chunk {
                        frame_buf[off + i] = host.mem_read8(src.wrapping_add(done + i as u32));
                    }
                    if !host.memcard_write_frame(port, frame, &frame_buf) {
                        break;
                    }
                    pos += chunk as u32;
                    done += chunk as u32;
                }
                if let Some(OpenFile::MemCard { pos: p, .. }) = self.files.get_mut(fd as usize) {
                    *p = pos;
                }
                if async_io {
                    self.queue_card_event(EV_CLASS_SW_CARD, EV_SPEC_IOE);
                }
                host.regs_mut()[2] = done;
            }
            _ => host.regs_mut()[2] = 0xFFFF_FFFF,
        }
    }

    fn svc_format<H: BiosHost>(&mut self, host: &mut H, dev_ptr: u32) {
        let dev = read_cstr_host(host, dev_ptr);
        let lower = dev.to_ascii_lowercase();
        let port = if lower.starts_with("bu00") {
            0
        } else if lower.starts_with("bu10") {
            1
        } else {
            host.regs_mut()[2] = 0;
            return;
        };
        if !host.memcard_present(port) {
            host.regs_mut()[2] = 0;
            return;
        }
        host.regs_mut()[2] = u32::from(format_memcard(host, port));
    }

    fn svc_erase<H: BiosHost>(&mut self, host: &mut H, path_ptr: u32) {
        let path = read_cstr_host(host, path_ptr);
        let Some((port, fname)) = parse_memcard_path(&path) else {
            host.regs_mut()[2] = 0;
            return;
        };
        host.regs_mut()[2] = u32::from(erase_memcard_file(host, port, fname));
    }

    fn svc_rename<H: BiosHost>(&mut self, host: &mut H, old_ptr: u32, new_ptr: u32) {
        let old_path = read_cstr_host(host, old_ptr);
        let new_path = read_cstr_host(host, new_ptr);
        let Some((port, old_name)) = parse_memcard_path(&old_path) else {
            host.regs_mut()[2] = 0;
            return;
        };
        let new_name = parse_memcard_path(&new_path).map_or(new_path.as_str(), |(_, n)| n);
        host.regs_mut()[2] = u32::from(rename_memcard_file(host, port, old_name, new_name));
    }

    fn svc_undelete<H: BiosHost>(&mut self, host: &mut H, path_ptr: u32) {
        let path = read_cstr_host(host, path_ptr);
        let Some((port, fname)) = parse_memcard_path(&path) else {
            host.regs_mut()[2] = 0;
            return;
        };
        host.regs_mut()[2] = u32::from(undelete_memcard_file(host, port, fname));
    }

    /// `B(47h) AddDevice(dcb)`: the game's device block goes into the device table and its
    /// start routine runs. The call answers 1 whatever that routine answers.
    fn svc_add_device<H: BiosHost>(&mut self, host: &mut H, src: u32) {
        let ram = host.ram_mut();
        let free = (BUILTIN_DEVICES..DCB_COUNT)
            .map(|idx| RAM_DCB_ARRAY + idx * DCB_SIZE)
            .find(|&dcb| read_ram32(ram, dcb) == 0);
        let Some(dcb) = free else {
            host.regs_mut()[2] = 0;
            return;
        };
        for off in (0..DCB_SIZE).step_by(4) {
            let word = read_ram32(ram, src.wrapping_add(off));
            write_ram32(ram, dcb + off, word);
        }
        let start = read_ram32(ram, dcb + 0x10);
        if start == 0 {
            host.regs_mut()[2] = 1;
            return;
        }
        call_device(host, start, DEVICE_ADD, 0, [0, 0, 0]);
    }

    /// `B(48h) DelDevice(name)`: a device the game added leaves the table. The built-in ones
    /// stay.
    fn svc_del_device<H: BiosHost>(&mut self, host: &mut H, name_ptr: u32) {
        let name = read_cstr_host(host, name_ptr).to_ascii_lowercase();
        if let Some((dcb, _)) = find_game_device(host.ram(), &format!("{name}:")) {
            write_ram32(host.ram_mut(), dcb, 0);
        }
        host.regs_mut()[2] = 1;
    }

    /// `open` on a device the game added: a file block is filled in and the device's open
    /// routine runs as `open(fcb, name after the colon, mode)`.
    fn open_on_game_device<H: BiosHost>(&mut self, host: &mut H, dcb: u32, name: u32, mode: u32) {
        let free =
            self.files.iter().enumerate().skip(2).find(|(_, f)| matches!(f, OpenFile::Closed));
        let Some((fd, _)) = free else {
            self.last_error = 24; // EMFILE
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        };
        self.files[fd] = OpenFile::Device { dcb };
        let fd = fd as u32;
        let fcb = RAM_FCB_ARRAY + fd * FCB_SIZE;
        let ram = host.ram_mut();
        for off in (0..FCB_SIZE).step_by(4) {
            write_ram32(ram, fcb + off, 0);
        }
        write_ram32(ram, fcb, mode);
        write_ram32(ram, fcb + 0x1C, dcb);
        let open = read_ram32(ram, dcb + 0x14);
        if open == 0 {
            host.regs_mut()[2] = fd;
            return;
        }
        call_device(host, open, DEVICE_OPEN, fd, [fcb, name, mode]);
    }

    /// `read` and `write` on a device the game added: the buffer and the length go into the
    /// file block and the device's transfer routine runs as `inout(fcb, 1 or 2)`. What it
    /// answers is what the call answers.
    fn transfer_on_game_device<H: BiosHost>(
        &mut self,
        host: &mut H,
        dcb: u32,
        fd: u32,
        cmd: u32,
        buf: u32,
        len: u32,
    ) {
        let fcb = RAM_FCB_ARRAY + fd * FCB_SIZE;
        let ram = host.ram_mut();
        write_ram32(ram, fcb + 0x08, buf);
        write_ram32(ram, fcb + 0x0C, len);
        let inout = read_ram32(ram, dcb + 0x18);
        if inout == 0 {
            host.regs_mut()[2] = 0xFFFF_FFFF;
            return;
        }
        call_device(host, inout, DEVICE_TRANSFER, fd, [fcb, cmd, len]);
    }

    /// A routine of a game's own device has returned: finish the call that ran it. The frame
    /// `call_device` made says which call that was.
    fn on_device_return<H: BiosHost>(&mut self, host: &mut H) {
        let sp = host.regs()[29];
        let kind = host.mem_read32(sp.wrapping_add(16));
        let fd = host.mem_read32(sp.wrapping_add(20));
        let answer = host.regs()[2];
        let result = match kind {
            DEVICE_ADD => 1,
            DEVICE_OPEN if answer == 0 => fd,
            DEVICE_OPEN => {
                if let Some(slot) = self.files.get_mut(fd as usize) {
                    *slot = OpenFile::Closed;
                }
                0xFFFF_FFFF
            }
            DEVICE_CLOSE => {
                if let Some(slot) = self.files.get_mut(fd as usize) {
                    *slot = OpenFile::Closed;
                }
                fd
            }
            _ => answer,
        };
        host.regs_mut()[2] = result;
    }

    fn svc_close<H: BiosHost>(&mut self, host: &mut H, fd: u32) {
        if let Some(OpenFile::Device { dcb }) = self.files.get(fd as usize).cloned() {
            let close = read_ram32(host.ram(), dcb + 0x1C);
            if close != 0 {
                let fcb = RAM_FCB_ARRAY + fd * FCB_SIZE;
                call_device(host, close, DEVICE_CLOSE, fd, [fcb, 0, 0]);
                return;
            }
        }
        if let Some(slot) = self.files.get_mut(fd as usize)
            && fd >= 2
        {
            *slot = OpenFile::Closed;
            host.regs_mut()[2] = fd;
            return;
        }
        host.regs_mut()[2] = 0xFFFF_FFFF;
    }
}

// =============================================================================
// RAM, ISO-9660, PS-X EXE, Memory Card, and C-string helpers
// =============================================================================

/// Finds the device a game added whose name begins `path` (`name:` or `name` and digits,
/// then `:`). Answers its device block and how many bytes of the path the name and the colon
/// take. The kernel's own devices are never answered.
fn find_game_device(ram: &[u8], lower_path: &str) -> Option<(u32, u32)> {
    let colon = lower_path.find(':')?;
    let name = lower_path[..colon].trim_end_matches(|c: char| c.is_ascii_digit());
    (BUILTIN_DEVICES..DCB_COUNT).map(|idx| RAM_DCB_ARRAY + idx * DCB_SIZE).find_map(|dcb| {
        let name_ptr = read_ram32(ram, dcb);
        (name_ptr != 0 && read_cstr(ram, name_ptr).eq_ignore_ascii_case(name))
            .then_some((dcb, colon as u32 + 1))
    })
}

/// Runs a routine of a game's own device and comes back through `DEVICE_RET_PC`. The frame it
/// makes on the caller's stack keeps the return address, which call this is and its file, so
/// nothing of it lives outside the console's own memory.
fn call_device<H: BiosHost>(host: &mut H, routine: u32, kind: u32, fd: u32, args: [u32; 3]) {
    let regs = host.regs_mut();
    let sp = regs[29].wrapping_sub(32);
    let ra = regs[31];
    regs[29] = sp;
    regs[4] = args[0];
    regs[5] = args[1];
    regs[6] = args[2];
    regs[31] = DEVICE_RET_PC;
    host.mem_write32(sp.wrapping_add(16), kind);
    host.mem_write32(sp.wrapping_add(20), fd);
    host.mem_write32(sp.wrapping_add(24), ra);
    host.set_pc(routine);
}

#[inline]
fn ram_idx(addr: u32, mask: u32) -> usize {
    (addr & mask) as usize
}

#[inline]
fn read_ram8(ram: &[u8], addr: u32) -> u8 {
    ram[ram_idx(addr, (ram.len() - 1) as u32)]
}

#[inline]
fn main_ram_range(addr: u32, len: usize, ram_len: usize) -> Option<usize> {
    if len == 0 {
        return Some(0);
    }
    let phys = addr & 0x1FFF_FFFF;
    if (phys & 0x1FE0_0000) == 0x1F80_0000 {
        return None;
    }
    let off = (phys & ((ram_len - 1) as u32)) as usize;
    if off.checked_add(len).is_some_and(|end| end <= ram_len) { Some(off) } else { None }
}

#[inline]
fn write_ram8(ram: &mut [u8], addr: u32, val: u8) {
    let idx = ram_idx(addr, (ram.len() - 1) as u32);
    ram[idx] = val;
}

#[inline]
fn read_ram32(ram: &[u8], addr: u32) -> u32 {
    let idx = ram_idx(addr, ((ram.len() - 1) as u32) & !3);
    u32::from_le_bytes(ram[idx..idx + 4].try_into().unwrap())
}

#[inline]
fn write_ram32(ram: &mut [u8], addr: u32, val: u32) {
    let idx = ram_idx(addr, ((ram.len() - 1) as u32) & !3);
    ram[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
}

fn cstr_len_host<H: BiosHost>(host: &H, addr: u32) -> usize {
    let mut n = 0usize;
    while n < 4096 && host.mem_read8(addr.wrapping_add(n as u32)) != 0 {
        n += 1;
    }
    n
}

fn read_cstr_bytes_host<H: BiosHost>(host: &H, addr: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..4096u32 {
        let b = host.mem_read8(addr.wrapping_add(i));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

fn read_cstr_bytes_max_host<H: BiosHost>(host: &H, addr: u32, max: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for i in 0..max.min(4096) {
        let b = host.mem_read8(addr.wrapping_add(i as u32));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

fn read_cstr_host<H: BiosHost>(host: &H, addr: u32) -> String {
    String::from_utf8_lossy(&read_cstr_bytes_host(host, addr)).into_owned()
}

fn read_cstr(ram: &[u8], addr: u32) -> String {
    let mut out = Vec::new();
    for i in 0..4096u32 {
        let b = read_ram8(ram, addr.wrapping_add(i));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn cmp_bytes(a: &[u8], b: &[u8]) -> u32 {
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y {
            return (i32::from(x) - i32::from(y)) as u32;
        }
    }
    if a.len() == b.len() {
        0
    } else if a.len() < b.len() {
        (0 - i32::from(b[a.len()])) as u32
    } else {
        i32::from(a[b.len()]) as u32
    }
}

fn parse_int_base(s: &str, base: u32, signed: bool) -> (i64, usize) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() && bytes[i] == b'-' {
        neg = true;
        i += 1;
    } else if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
    }
    let radix = if base == 0 {
        if i + 1 < bytes.len() && bytes[i] == b'0' && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
        {
            i += 2;
            16
        } else if i < bytes.len() && bytes[i] == b'0' {
            8
        } else {
            10
        }
    } else {
        if base == 16
            && i + 1 < bytes.len()
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
        {
            i += 2;
        }
        base.clamp(2, 36)
    };
    let mut acc = 0i64;
    while i < bytes.len() {
        let d = match bytes[i] {
            b'0'..=b'9' => u32::from(bytes[i] - b'0'),
            b'a'..=b'z' => u32::from(bytes[i] - b'a' + 10),
            b'A'..=b'Z' => u32::from(bytes[i] - b'A' + 10),
            _ => break,
        };
        if d >= radix {
            break;
        }
        acc = acc.wrapping_mul(i64::from(radix)).wrapping_add(i64::from(d));
        i += 1;
    }
    if signed && neg {
        acc = acc.wrapping_neg();
    }
    (acc, i)
}

fn format_printf<H: BiosHost>(host: &H, fmt_ptr: u32, first_arg_idx: usize) -> String {
    let fmt = read_cstr_host(host, fmt_ptr);
    let mut out = String::new();
    let mut arg_idx = first_arg_idx;
    let get_arg = |idx: usize| -> u32 {
        if idx < 4 {
            host.regs()[4 + idx]
        } else {
            let sp = host.regs()[29];
            host.mem_read32(sp.wrapping_add((idx as u32) * 4))
        }
    };

    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        // Skip flags, width, precision, and length modifiers.
        while i < bytes.len()
            && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0'..=b'9' | b'.' | b'l' | b'h')
        {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        match bytes[i] {
            b'%' => out.push('%'),
            b'd' | b'i' => {
                let v = get_arg(arg_idx) as i32;
                arg_idx += 1;
                out.push_str(&format!("{v}"));
            }
            b'u' => {
                let v = get_arg(arg_idx);
                arg_idx += 1;
                out.push_str(&format!("{v}"));
            }
            b'x' | b'p' => {
                let v = get_arg(arg_idx);
                arg_idx += 1;
                out.push_str(&format!("{v:x}"));
            }
            b'X' => {
                let v = get_arg(arg_idx);
                arg_idx += 1;
                out.push_str(&format!("{v:X}"));
            }
            b'c' => {
                let v = (get_arg(arg_idx) & 0xFF) as u8 as char;
                arg_idx += 1;
                out.push(v);
            }
            b's' => {
                let p = get_arg(arg_idx);
                arg_idx += 1;
                if p == 0 {
                    out.push_str("(null)");
                } else {
                    out.push_str(&read_cstr_host(host, p));
                }
            }
            other => {
                out.push('%');
                out.push(other as char);
            }
        }
        i += 1;
    }
    out
}

fn strip_cdrom_prefix(path: &str) -> &str {
    let trimmed = path.trim();
    let lower = trimmed.to_ascii_lowercase();
    let after_dev = if lower.starts_with("cdrom:") { &trimmed[6..] } else { trimmed };
    after_dev.trim_start_matches(['\\', '/'])
}

fn read_iso_dir<H: BiosHost>(host: &mut H, dir_lba: u32, dir_len: u32) -> Vec<DirEntry> {
    let mut entries = Vec::new();
    let sectors = dir_len.div_ceil(2048).min(64);
    let mut raw = [0u8; 2352];
    for s in 0..sectors {
        if !host.cdrom_read_raw_sector(dir_lba + s, &mut raw) {
            break;
        }
        let start = if raw[15] == 1 { 16 } else { 24 };
        let sec = &raw[start..start + 2048];
        let mut pos = 0usize;
        while pos < 2048 {
            let rec_len = sec[pos] as usize;
            if rec_len == 0 || pos + rec_len > 2048 {
                break;
            }
            let name_len = sec[pos + 32] as usize;
            if pos + 33 + name_len <= pos + rec_len && name_len > 0 {
                let name_bytes = &sec[pos + 33..pos + 33 + name_len];
                // Skip '.' (0x00) and '..' (0x01) records.
                if name_bytes != [0x00] && name_bytes != [0x01] {
                    let raw_name = String::from_utf8_lossy(name_bytes).into_owned();
                    let lba = u32::from_le_bytes(sec[pos + 2..pos + 6].try_into().unwrap());
                    let size = u32::from_le_bytes(sec[pos + 10..pos + 14].try_into().unwrap());
                    let is_dir = (sec[pos + 25] & 0x02) != 0;
                    entries.push(DirEntry { name: raw_name, lba, size, is_dir });
                }
            }
            pos += rec_len;
        }
    }
    entries
}

fn find_iso_entry<H: BiosHost>(host: &mut H, path: &str) -> Option<DirEntry> {
    let mut raw = [0u8; 2352];
    if !host.cdrom_read_raw_sector(16, &mut raw) {
        return None;
    }
    let start = if raw[15] == 1 { 16 } else { 24 };
    let pvd = &raw[start..start + 2048];
    if pvd[0] != 1 || &pvd[1..6] != b"CD001" {
        return None;
    }
    let mut cur_lba = u32::from_le_bytes(pvd[156 + 2..156 + 6].try_into().unwrap());
    let mut cur_len = u32::from_le_bytes(pvd[156 + 10..156 + 14].try_into().unwrap());

    let parts: Vec<&str> = path.split(['\\', '/']).filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }

    for (idx, part) in parts.iter().enumerate() {
        let wanted = part.split(';').next().unwrap_or(part);
        let entries = read_iso_dir(host, cur_lba, cur_len);
        let found = entries.into_iter().find(|e| {
            let candidate = e.name.split(';').next().unwrap_or(&e.name);
            candidate.eq_ignore_ascii_case(wanted)
        })?;
        if idx + 1 == parts.len() {
            return Some(found);
        }
        if !found.is_dir {
            return None;
        }
        cur_lba = found.lba;
        cur_len = found.size;
    }
    None
}

fn read_iso_file<H: BiosHost>(host: &mut H, path: &str) -> Option<Vec<u8>> {
    let entry = find_iso_entry(host, path)?;
    let mut out = Vec::with_capacity(entry.size as usize);
    let sectors = entry.size.div_ceil(2048);
    let mut raw = [0u8; 2352];
    for s in 0..sectors {
        if !host.cdrom_read_raw_sector(entry.lba + s, &mut raw) {
            return None;
        }
        let start = if raw[15] == 1 { 16 } else { 24 };
        let remain = (entry.size as usize).saturating_sub(out.len());
        let take = remain.min(2048);
        out.extend_from_slice(&raw[start..start + take]);
    }
    Some(out)
}

/// The first sector of a file, for a caller that wants its header only.
fn read_iso_file_head<H: BiosHost>(host: &mut H, path: &str) -> Option<[u8; 2048]> {
    let entry = find_iso_entry(host, path)?;
    if entry.is_dir || entry.size < 2048 {
        return None;
    }
    let mut raw = [0u8; 2352];
    if !host.cdrom_read_raw_sector(entry.lba, &mut raw) {
        return None;
    }
    let start = if raw[15] == 1 { 16 } else { 24 };
    let mut out = [0u8; 2048];
    out.copy_from_slice(&raw[start..start + 2048]);
    Some(out)
}

fn parse_memcard_path(path: &str) -> Option<(usize, &str)> {
    let bytes = path.as_bytes();
    if bytes.len() >= 5
        && bytes[0].eq_ignore_ascii_case(&b'b')
        && bytes[1].eq_ignore_ascii_case(&b'u')
        && (bytes[2] == b'0' || bytes[2] == b'1')
        && bytes[3] == b'0'
        && bytes[4] == b':'
    {
        let port = usize::from(bytes[2] == b'1');
        let name = path[5..].trim_start_matches(['\\', '/']);
        return Some((port, name));
    }
    None
}

fn memcard_frame_xor(frame: &[u8; 128]) -> u8 {
    frame[..127].iter().fold(0u8, |acc, &b| acc ^ b)
}

fn memcard_is_formatted<H: BiosHost>(host: &H, port: usize) -> bool {
    let mut frame = [0u8; 128];
    host.memcard_read_frame(port, 0, &mut frame)
        && frame[0] == b'M'
        && frame[1] == b'C'
        && memcard_frame_xor(&frame) == frame[127]
}

fn format_memcard<H: BiosHost>(host: &mut H, port: usize) -> bool {
    let mut header = [0u8; 128];
    header[0] = b'M';
    header[1] = b'C';
    header[127] = memcard_frame_xor(&header);
    if !host.memcard_write_frame(port, 0, &header) {
        return false;
    }

    let mut free_dir = [0u8; 128];
    free_dir[0] = 0xA0;
    free_dir[8] = 0xFF;
    free_dir[9] = 0xFF;
    free_dir[127] = memcard_frame_xor(&free_dir);
    for slot in 1..=15 {
        if !host.memcard_write_frame(port, slot, &free_dir) {
            return false;
        }
    }

    let mut broken = [0u8; 128];
    broken[0..4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    broken[8] = 0xFF;
    broken[9] = 0xFF;
    broken[127] = memcard_frame_xor(&broken);
    for slot in 16..=35 {
        if !host.memcard_write_frame(port, slot, &broken) {
            return false;
        }
    }

    let zero = [0u8; 128];
    for slot in 36..=62 {
        if !host.memcard_write_frame(port, slot, &zero) {
            return false;
        }
    }
    host.memcard_write_frame(port, 63, &header)
}

fn collect_memcard_blocks<H: BiosHost>(host: &H, port: usize, first_slot: usize) -> Vec<u8> {
    let mut blocks = Vec::new();
    let mut frame = [0u8; 128];
    let mut cur = first_slot;
    while (1..=15).contains(&cur) && blocks.len() < 15 && !blocks.contains(&(cur as u8)) {
        blocks.push(cur as u8);
        if !host.memcard_read_frame(port, cur, &mut frame) {
            break;
        }
        let next = u16::from_le_bytes([frame[8], frame[9]]);
        if next == 0xFFFF {
            break;
        }
        cur = usize::from(next) + 1;
    }
    blocks
}

fn create_memcard_file<H: BiosHost>(
    host: &mut H,
    port: usize,
    name: &str,
    req_blocks: usize,
) -> Option<Vec<u8>> {
    let mut free_slots = Vec::with_capacity(req_blocks);
    let mut frame = [0u8; 128];
    for slot in 1..=15usize {
        if !host.memcard_read_frame(port, slot, &mut frame) {
            return None;
        }
        let state = u32::from_le_bytes(frame[0..4].try_into().unwrap());
        if (state & 0xF0) == 0xA0 || state == 0 {
            free_slots.push(slot as u8);
            if free_slots.len() == req_blocks {
                break;
            }
        }
    }
    if free_slots.len() < req_blocks {
        return None;
    }

    let total_size = (req_blocks as u32) * 8192;
    for (idx, &slot) in free_slots.iter().enumerate() {
        let mut dir = [0u8; 128];
        let state: u32 = if idx == 0 {
            0x51
        } else if idx + 1 == free_slots.len() {
            0x53
        } else {
            0x52
        };
        dir[0..4].copy_from_slice(&state.to_le_bytes());
        if idx == 0 {
            dir[4..8].copy_from_slice(&total_size.to_le_bytes());
            for (i, &b) in name.as_bytes().iter().take(20).enumerate() {
                dir[10 + i] = b;
            }
        }
        let next: u16 =
            free_slots.get(idx + 1).map_or(0xFFFF, |&next_slot| u16::from(next_slot - 1));
        dir[8..10].copy_from_slice(&next.to_le_bytes());
        dir[127] = memcard_frame_xor(&dir);
        if !host.memcard_write_frame(port, usize::from(slot), &dir) {
            return None;
        }
    }
    Some(free_slots)
}

fn erase_memcard_file<H: BiosHost>(host: &mut H, port: usize, name: &str) -> bool {
    let Some((first_slot, _)) = find_memcard_file(host, port, name) else {
        return false;
    };
    let blocks = collect_memcard_blocks(host, port, first_slot);
    let mut frame = [0u8; 128];
    for slot in blocks {
        if !host.memcard_read_frame(port, usize::from(slot), &mut frame) {
            return false;
        }
        frame[0] = (frame[0] & 0x0F) | 0xA0;
        frame[127] = memcard_frame_xor(&frame);
        if !host.memcard_write_frame(port, usize::from(slot), &frame) {
            return false;
        }
    }
    true
}

fn rename_memcard_file<H: BiosHost>(
    host: &mut H,
    port: usize,
    old_name: &str,
    new_name: &str,
) -> bool {
    if new_name.is_empty() || find_memcard_file(host, port, new_name).is_some() {
        return false;
    }
    let Some((slot, _)) = find_memcard_file(host, port, old_name) else {
        return false;
    };
    let mut frame = [0u8; 128];
    if !host.memcard_read_frame(port, slot, &mut frame) {
        return false;
    }
    frame[10..31].fill(0);
    for (i, &b) in new_name.as_bytes().iter().take(20).enumerate() {
        frame[10 + i] = b;
    }
    frame[127] = memcard_frame_xor(&frame);
    host.memcard_write_frame(port, slot, &frame)
}

fn undelete_memcard_file<H: BiosHost>(host: &mut H, port: usize, name: &str) -> bool {
    if !memcard_is_formatted(host, port) {
        return false;
    }
    let mut frame = [0u8; 128];
    for slot in 1..=15usize {
        if !host.memcard_read_frame(port, slot, &mut frame) {
            return false;
        }
        let state = u32::from_le_bytes(frame[0..4].try_into().unwrap());
        if state == 0xA1 && memcard_frame_xor(&frame) == frame[127] {
            let end = frame[10..31].iter().position(|&b| b == 0).unwrap_or(21);
            let fname = String::from_utf8_lossy(&frame[10..10 + end]);
            if fname.eq_ignore_ascii_case(name) {
                let blocks = collect_memcard_blocks(host, port, slot);
                for bslot in blocks {
                    if !host.memcard_read_frame(port, usize::from(bslot), &mut frame) {
                        return false;
                    }
                    frame[0] = (frame[0] & 0x0F) | 0x50;
                    frame[127] = memcard_frame_xor(&frame);
                    if !host.memcard_write_frame(port, usize::from(bslot), &frame) {
                        return false;
                    }
                }
                return true;
            }
        }
    }
    false
}

fn ps1_wildcard_match(pattern: &str, name: &str) -> bool {
    if pattern.is_empty() || pattern == "*" {
        return true;
    }
    let pat = pattern.as_bytes();
    let txt = name.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    while pi < pat.len() {
        if pat[pi] == b'*' {
            return true;
        }
        if ti >= txt.len() {
            return false;
        }
        if pat[pi] != b'?' && !pat[pi].eq_ignore_ascii_case(&txt[ti]) {
            return false;
        }
        pi += 1;
        ti += 1;
    }
    ti == txt.len()
}

fn find_memcard_file<H: BiosHost>(host: &H, port: usize, name: &str) -> Option<(usize, u32)> {
    if !memcard_is_formatted(host, port) {
        return None;
    }
    let mut frame = [0u8; 128];
    for slot in 1..=15usize {
        if !host.memcard_read_frame(port, slot, &mut frame) {
            return None;
        }
        let state = u32::from_le_bytes(frame[0..4].try_into().unwrap());
        if state == 0x51 && memcard_frame_xor(&frame) == frame[127] {
            let end = frame[10..31].iter().position(|&b| b == 0).unwrap_or(21);
            let fname = String::from_utf8_lossy(&frame[10..10 + end]);
            if fname.eq_ignore_ascii_case(name) {
                let size = u32::from_le_bytes(frame[4..8].try_into().unwrap());
                return Some((slot, size));
            }
        }
    }
    None
}

fn enumerate_files<H: BiosHost>(host: &mut H, pattern: &str) -> Vec<DirEntry> {
    if let Some((port, wild)) = parse_memcard_path(pattern) {
        if !memcard_is_formatted(host, port) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut frame = [0u8; 128];
        for slot in 1..=15usize {
            if !host.memcard_read_frame(port, slot, &mut frame) {
                break;
            }
            let state = u32::from_le_bytes(frame[0..4].try_into().unwrap());
            if state == 0x51 && memcard_frame_xor(&frame) == frame[127] {
                let end = frame[10..31].iter().position(|&b| b == 0).unwrap_or(21);
                let name = String::from_utf8_lossy(&frame[10..10 + end]).into_owned();
                if ps1_wildcard_match(wild, &name) {
                    let size = u32::from_le_bytes(frame[4..8].try_into().unwrap());
                    out.push(DirEntry { name, lba: (slot - 1) as u32, size, is_dir: false });
                }
            }
        }
        return out;
    }

    let clean = strip_cdrom_prefix(pattern);
    if let Some(entry) = find_iso_entry(host, clean) {
        return vec![entry];
    }
    Vec::new()
}

fn write_direntry<H: BiosHost>(host: &mut H, addr: u32, entry: &DirEntry) {
    // PS1 DIRENTRY: 0x00..0x14 name (20 bytes), 0x14 attr, 0x18 size, 0x1C next, 0x20 head.
    for i in 0..40u32 {
        host.mem_write8(addr.wrapping_add(i), 0);
    }
    let clean = entry.name.split(';').next().unwrap_or(&entry.name);
    for (i, &b) in clean.as_bytes().iter().take(20).enumerate() {
        host.mem_write8(addr.wrapping_add(i as u32), b);
    }
    host.mem_write32(addr.wrapping_add(0x14), if entry.is_dir { 0x10 } else { 0x00 });
    host.mem_write32(addr.wrapping_add(0x18), entry.size);
    host.mem_write32(addr.wrapping_add(0x20), entry.lba);
}

/// Map a 16-bit Shift-JIS code to its 16x15 (30-byte) glyph address in BIOS ROM
/// (`0xBFC6_6000` for Charset 2 `0x8140..=0x84BE`, `0xBFC6_9D68` for Charset 3
/// `0x889F..=0x9872`, or `0xFFFF_FFFF` for out-of-range codes).
fn krom2_raw_add(sjis: u32) -> u32 {
    let hi = (sjis >> 8) & 0xFF;
    let lo = sjis & 0xFF;
    if !(0x40..=0xFC).contains(&lo) || lo == 0x7F {
        return 0xFFFF_FFFF;
    }
    let lo_idx = if lo < 0x7F { lo - 0x40 } else { lo - 0x41 };
    if (0x8140..=0x84BE).contains(&sjis) {
        let idx = (hi - 0x81) * 0xBC + lo_idx;
        let off = (idx * 30).min(0x3D40);
        ROM_FONT_BASE + off
    } else if (0x889F..=0x9872).contains(&sjis) {
        let raw_idx = (hi - 0x88) * 0xBC + lo_idx;
        let idx = raw_idx.saturating_sub(0x9F - 0x41);
        let off = (idx * 30).min(0x1_5B50);
        0xBFC6_9D68 + off
    } else {
        0xFFFF_FFFF
    }
}

/// Load a `PS-X EXE` buffer into Main RAM, returning `(initial_pc, initial_gp, initial_sp)`.
fn load_psx_exe_into_ram(
    ram: &mut [u8],
    exe: &[u8],
    override_stack: Option<u32>,
) -> Option<(u32, u32, u32)> {
    if exe.len() < 0x800 || &exe[..8] != b"PS-X EXE" {
        return None;
    }
    let initial_pc = u32::from_le_bytes(exe[0x10..0x14].try_into().unwrap());
    let initial_gp = u32::from_le_bytes(exe[0x14..0x18].try_into().unwrap());
    let load_addr = u32::from_le_bytes(exe[0x18..0x1C].try_into().unwrap());
    let file_size = u32::from_le_bytes(exe[0x1C..0x20].try_into().unwrap()) as usize;
    let bss_addr = u32::from_le_bytes(exe[0x28..0x2C].try_into().unwrap());
    let bss_size = u32::from_le_bytes(exe[0x2C..0x30].try_into().unwrap()) as usize;
    let sp_base = u32::from_le_bytes(exe[0x30..0x34].try_into().unwrap());
    let sp_off = u32::from_le_bytes(exe[0x34..0x38].try_into().unwrap());

    let payload = &exe[0x800..];
    let copy_len = file_size.min(payload.len());
    for (i, &b) in payload[..copy_len].iter().enumerate() {
        write_ram8(ram, load_addr.wrapping_add(i as u32), b);
    }
    if bss_addr != 0 && bss_size > 0 {
        for i in 0..bss_size {
            write_ram8(ram, bss_addr.wrapping_add(i as u32), 0);
        }
    }

    let sp = override_stack.unwrap_or_else(|| {
        let s = sp_base.wrapping_add(sp_off);
        if s == 0 { 0x801F_FF00 } else { s }
    });
    Some((initial_pc, initial_gp, sp))
}
