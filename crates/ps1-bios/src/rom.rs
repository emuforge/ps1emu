//! Pure-Rust MIPS R3000A ROM image builder for `ps1-bios` (`512 KiB`).
//!
//! Generates the reset entry (`0xBFC0_0000`), `A0`/`B0`/`C0` RAM-table
//! dispatchers, 768 default service stubs, the General Exception / IRQ callback
//! dispatcher, `rfe` epilogue, version metadata, and an original bitmap font.

use crate::BIOS_ROM_BYTES;

/// BIOS ROM base virtual address in KSEG1 (`0xBFC0_0000`).
pub const ROM_BASE: u32 = 0xBFC0_0000;

/// ROM address of `A0` RAM-table dispatcher (`0xBFC0_0200`).
pub const A0_DISPATCH_PC: u32 = ROM_BASE + 0x0200;
/// ROM address of `B0` RAM-table dispatcher (`0xBFC0_0240`).
pub const B0_DISPATCH_PC: u32 = ROM_BASE + 0x0240;
/// ROM address of `C0` RAM-table dispatcher (`0xBFC0_0280`).
pub const C0_DISPATCH_PC: u32 = ROM_BASE + 0x0280;

/// ROM address of the General Exception Handler (`0xBFC0_0400`).
pub const EXC_HANDLER_PC: u32 = ROM_BASE + 0x0400;
/// ROM address of the atomic `jr $k0; rfe` epilogue (`0xBFC0_0500`).
pub const RFE_EXIT_PC: u32 = ROM_BASE + 0x0500;
/// ROM address of the `WaitEvent` spin-yield loop (`0xBFC0_0520`).
pub const WAIT_EVENT_PC: u32 = ROM_BASE + 0x0520;
/// ROM address of an idle halt loop when no disc is inserted (`0xBFC0_0540`).
pub const IDLE_LOOP_PC: u32 = ROM_BASE + 0x0540;
/// ROM address of the `A(43h) Exec` return trampoline (`0xBFC0_0560`).
pub const EXEC_RET_PC: u32 = ROM_BASE + 0x0560;
/// ROM address of the default `DCB->firstfile` trampoline (`0xBFC0_0580`).
pub const DCB_FIRSTFILE_PC: u32 = ROM_BASE + 0x0580;
/// ROM address of the `B(07h) DeliverEvent` loop that calls event handlers before it returns.
pub const DELIVER_EVENT_PC: u32 = ROM_BASE + 0x05A0;

/// ROM address of a routine that only returns (`jr $ra; nop`, `0xBFC0_05E0`).
pub const RETURN_PC: u32 = ROM_BASE + 0x05E0;
/// ROM address a routine of a game's own device returns to (`break; lw $ra; jr $ra`).
pub const DEVICE_RET_PC: u32 = ROM_BASE + 0x0600;

/// ROM base address for the 3 x 256 default `A0`/`B0`/`C0` service stubs (`0xBFC1_0000`).
pub const STUBS_BASE_PC: u32 = ROM_BASE + 0x10000;
/// Stride in bytes of each service stub (`break; jr $ra; nop` = 12 bytes).
pub const STUB_STRIDE: u32 = 12;

/// ROM address of the original 1-bpp bitmap font (`0xBFC6_6000`, Charset 2 base per PS1 ROM layout).
pub const ROM_FONT_BASE: u32 = ROM_BASE + 0x66000;
/// ROM address of the `ps1-bios` ASCII version string (`0xBFC7_FF32`).
pub const ROM_VERSION_STR: u32 = ROM_BASE + 0x7FF32;

/// Main RAM address of the `A0` function pointer table (`256 x 4` bytes).
pub const RAM_A0_TABLE: u32 = 0x8000_0200;
/// Main RAM address of the `B0` function pointer table (`256 x 4` bytes).
pub const RAM_B0_TABLE: u32 = 0x8000_0600;
/// Main RAM address of the `C0` function pointer table (`256 x 4` bytes).
pub const RAM_C0_TABLE: u32 = 0x8000_0A00;

/// Main RAM address of the 4-priority `SysIntRP` (`ExCB`) list-head array (`4 x 4` bytes).
pub const RAM_SYSINTRP_HEADS: u32 = 0x8000_0E00;
/// Main RAM address of the single-word `PCB` holding the active `TCB` pointer.
pub const RAM_PCB_SLOT: u32 = 0x8000_0E20;
/// Main RAM base address of the `TCB` array (`0xC0` bytes per thread).
pub const RAM_TCB_ARRAY: u32 = 0x8000_1000;
/// Main RAM base address of the `EvCB` array (`0x1C` bytes per event).
pub const RAM_EVCB_ARRAY: u32 = 0x8000_2000;
/// Main RAM base address of the `DCB` device control block array (`0x50` bytes per device).
pub const RAM_DCB_ARRAY: u32 = 0x8000_3000;
/// Main RAM string table for built-in DCB device names and descriptions.
pub const RAM_DCB_STRINGS: u32 = 0x8000_3380;
/// Main RAM scratch `FCB` passed to patched `dcb->firstfile` hooks.
pub const RAM_SCRATCH_FCB: u32 = 0x8000_3400;
/// Main RAM base address of the file blocks (`FCB`, `0x2C` bytes per file) that a game's own
/// device is handed.
pub const RAM_FCB_ARRAY: u32 = 0x8000_3440;
/// Main RAM stub address for `C(06h) ExceptionHandler` (provides safe kernel-RAM
/// target metadata at `+0x70/+0x74` for SDK patchers inspecting `GetC0Table()[0x06]`).
pub const RAM_C0_06_STUB: u32 = 0x8000_6000;
/// Main RAM scratch target (`0x8000_7000`) referenced by `RAM_C0_06_STUB + 0x70/+0x74`
/// so SDK patchers write into kernel workspace instead of user game RAM.
pub const RAM_PATCH_SCRATCH: u32 = 0x8000_7000;
/// Main RAM kernel exception stack top (`0x8000_FFF0`).
pub const KERNEL_EXC_STACK: u32 = 0x8000_FFF0;

/// Trap code prefix (high bits of 20-bit MIPS `BREAK` code).
pub const TRAP_MAGIC_MASK: u32 = 0xE_0000;
/// Cold boot initialization and disc `SYSTEM.CNF` / `PS-X EXE` loader trap.
pub const TRAP_BOOT: u32 = 0xE_0001;
/// General exception entry (`SYSCALL`, `HookEntryInt`, or TCB save + IRQ setup).
pub const TRAP_EXC_ENTER: u32 = 0xE_0002;
/// Fetch next `SysIntRP` or `EvCB` callback address into `$t0` (0 when done).
pub const TRAP_EXC_NEXT: u32 = 0xE_0003;
/// Restore active `TCB` registers and place `EPC` in `$k0` prior to `jr $k0; rfe`.
pub const TRAP_EXC_RFE: u32 = 0xE_0004;
/// Poll active `WaitEvent` handle; returns when delivered or loops with IRQs enabled.
pub const TRAP_WAIT_EVENT: u32 = 0xE_0005;
/// Return trampoline for `A(43h) Exec`: restores saved caller registers from `headerbuf`.
pub const TRAP_EXEC_RET: u32 = 0xE_0006;
/// Default `DCB->firstfile(fcb, pattern, direntry)` trap invoked by patched DCB wrappers.
pub const TRAP_DCB_FIRSTFILE: u32 = 0xE_0007;
/// `BREAK` code that loads the next handler of a `DeliverEvent` call into `$t0` (0 when done).
pub const TRAP_DELIVER_NEXT: u32 = 0xE_0008;
/// Trap code: a routine of a game's own device has returned.
pub const TRAP_DEVICE_RET: u32 = 0xE_0009;

/// Base trap code for `A0` services (`0xE_1000 + fn_idx`).
pub const TRAP_A0_BASE: u32 = 0xE_1000;
/// Base trap code for `B0` services (`0xE_1100 + fn_idx`).
pub const TRAP_B0_BASE: u32 = 0xE_1100;
/// Base trap code for `C0` services (`0xE_1200 + fn_idx`).
pub const TRAP_C0_BASE: u32 = 0xE_1200;

/// ROM address of the `B(5Bh) ChangeClearPAD` stub (`0xBFC2_0000`), which stands apart from
/// the others: a game's pad library takes this address from the `B0` table and calls code at
/// fixed distances after it.
pub const B0_5B_PC: u32 = ROM_BASE + 0x20000;
/// Bytes after [`B0_5B_PC`] where every word returns to the caller and changes nothing.
pub const B0_5B_SPAN: u32 = 0x900;

/// Compute the ROM address of the default stub for table (`0=A0, 1=B0, 2=C0`) and index.
#[inline]
pub const fn stub_addr(table: u32, fn_idx: u32) -> u32 {
    if table == 1 && fn_idx == 0x5B {
        return B0_5B_PC;
    }
    STUBS_BASE_PC + (table * 256 + fn_idx) * STUB_STRIDE
}

/// MIPS `NOP` (`sll $0, $0, 0`).
#[inline]
pub const fn nop() -> u32 {
    0
}

/// MIPS `BREAK code` (`code` in `0..0x10_0000`).
#[inline]
pub const fn break_trap(code: u32) -> u32 {
    ((code & 0xF_FFFF) << 6) | 0x0D
}

/// MIPS `LUI rt, imm`.
#[inline]
pub const fn lui(rt: u32, imm: u16) -> u32 {
    (0x0F << 26) | ((rt & 31) << 16) | (imm as u32)
}

/// MIPS `ORI rt, rs, imm`.
#[inline]
pub const fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    (0x0D << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}

/// MIPS `ANDI rt, rs, imm`.
#[inline]
pub const fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    (0x0C << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}

/// MIPS `SLL rd, rt, sa`.
#[inline]
pub const fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6)
}

/// MIPS `ADDU rd, rs, rt`.
#[inline]
pub const fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | 0x21
}

/// MIPS `LW rt, imm(rs)`.
#[inline]
pub const fn lw(rt: u32, rs: u32, imm: i16) -> u32 {
    (0x23 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((imm as u16) as u32)
}

/// MIPS `ADDIU rt, rs, imm`.
#[inline]
pub const fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    (0x09 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}

/// MIPS `SW rt, imm(rs)`.
#[inline]
pub const fn sw(rt: u32, rs: u32, imm: i16) -> u32 {
    (0x2B << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}

/// MIPS `JR rs`.
#[inline]
pub const fn jr(rs: u32) -> u32 {
    ((rs & 31) << 21) | 0x08
}

/// MIPS `JALR rd, rs`.
#[inline]
pub const fn jalr(rd: u32, rs: u32) -> u32 {
    ((rs & 31) << 21) | ((rd & 31) << 11) | 0x09
}

/// MIPS `BEQ rs, rt, offset` (branch offset in 32-bit instructions from `pc + 4`).
#[inline]
pub const fn beq(rs: u32, rt: u32, offset: i16) -> u32 {
    (0x04 << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | ((offset as u16) as u32)
}

/// MIPS `RFE` (Return From Exception, `COP0` function `0x10`).
#[inline]
pub const fn rfe() -> u32 {
    0x4200_0010
}

fn emit_words(rom: &mut [u8; BIOS_ROM_BYTES], offset: u32, words: &[u32]) {
    let mut off = offset as usize;
    for &w in words {
        rom[off..off + 4].copy_from_slice(&w.to_le_bytes());
        off += 4;
    }
}

/// Populate a 512 KiB `ps1-bios` ROM image in place.
pub fn build_rom(rom: &mut [u8; BIOS_ROM_BYTES]) {
    rom.fill(0);

    // 0xBFC0_0000: Reset vector -> trigger TRAP_BOOT, then fall into idle loop if no disc.
    emit_words(rom, 0x0000, &[break_trap(TRAP_BOOT), nop(), beq(0, 0, -2), nop()]);

    // 0xBFC0_0180: BEV=1 General Exception Vector (forwards to EXC_HANDLER_PC).
    emit_words(
        rom,
        0x0180,
        &[
            lui(26, (EXC_HANDLER_PC >> 16) as u16),
            ori(26, 26, EXC_HANDLER_PC as u16),
            jr(26),
            nop(),
        ],
    );

    // 0xBFC0_0200 / 0x0240 / 0x0280: A0 / B0 / C0 RAM-table dispatchers.
    // $t1 ($9) = function index; $t0 ($8) and $t2 ($10) are caller-saved scratch.
    for (rom_off, table_addr) in
        [(0x0200u32, RAM_A0_TABLE), (0x0240u32, RAM_B0_TABLE), (0x0280u32, RAM_C0_TABLE)]
    {
        emit_words(
            rom,
            rom_off,
            &[
                andi(10, 9, 0x00FF),               // $t2 = $t1 & 0xFF
                sll(10, 10, 2),                    // $t2 <<= 2
                lui(8, (table_addr >> 16) as u16), // $t0 = 0x8000_0000
                addu(8, 8, 10),                    // $t0 += $t2
                lw(8, 8, table_addr as i16),       // $t0 = *(table_addr + fn*4)
                nop(),                             // R3000 load delay slot
                jr(8),                             // jump to service (or game hook!)
                nop(),
            ],
        );
    }

    // 0xBFC0_0400: General Exception Handler + native MIPS callback loop.
    emit_words(
        rom,
        0x0400,
        &[
            break_trap(TRAP_EXC_ENTER), // 0x0400: save TCB (or handle SYSCALL/HookEntryInt)
            nop(),                      // 0x0404
            break_trap(TRAP_EXC_NEXT),  // 0x0408: load next callback into $t0 (0 if done)
            beq(8, 0, 5),               // 0x040C: if $t0 == 0 -> branch to 0x0424
            nop(),                      // 0x0410
            jalr(31, 8),                // 0x0414: invoke SysIntRP / EvCB callback in MIPS
            nop(),                      // 0x0418
            beq(0, 0, -6),              // 0x041C: loop back to 0x0408 with $v0 preserved
            nop(),                      // 0x0420
            break_trap(TRAP_EXC_RFE),   // 0x0424: restore TCB regs and put EPC in $k0
            jr(26),                     // 0x0428: return to EPC
            rfe(),                      // 0x042C: restore SR mode bits in branch delay slot
        ],
    );

    // 0xBFC0_0500: Atomic return-from-exception epilogue (`SYSCALL` / `ReturnFromException`).
    emit_words(rom, 0x0500, &[jr(26), rfe()]);

    // 0xBFC0_0520: WaitEvent spin-yield loop (runs with IRQs enabled so VBlank/CD/DMA can fire).
    emit_words(
        rom,
        0x0520,
        &[
            break_trap(TRAP_WAIT_EVENT), // 0x0520: sets $t0=1 when ready (or $t0=0 to keep waiting)
            beq(8, 0, -2),               // 0x0524: if $t0 == 0 -> loop back to 0x0520
            nop(),                       // 0x0528
            jr(31),                      // 0x052C: return to WaitEvent caller ($ra)
            nop(),                       // 0x0530
        ],
    );

    // 0xBFC0_0540: Clean idle spin loop (no disc inserted).
    emit_words(rom, 0x0540, &[beq(0, 0, -1), nop()]);

    // 0xBFC0_0560: Return trampoline for `A(43h) Exec` when a child executable returns via `jr $ra`.
    emit_words(rom, 0x0560, &[break_trap(TRAP_EXEC_RET), jr(31), nop()]);

    // 0xBFC0_0580: Default `DCB->firstfile` handler stub (`break; jr $ra; nop`).
    emit_words(rom, 0x0580, &[break_trap(TRAP_DCB_FIRSTFILE), jr(31), nop()]);

    // 0xBFC0_05A0: `B(07h) DeliverEvent` handler loop. Handlers run before the call returns.
    emit_words(
        rom,
        0x05A0,
        &[
            addiu(29, 29, -24),            // 0x05A0: room for $ra
            sw(31, 29, 20),                // 0x05A4
            break_trap(TRAP_DELIVER_NEXT), // 0x05A8: next handler into $t0 (0 if done)
            beq(8, 0, 5),                  // 0x05AC: if $t0 == 0 -> 0x05C4
            nop(),                         // 0x05B0
            jalr(31, 8),                   // 0x05B4: call the handler
            nop(),                         // 0x05B8
            beq(0, 0, -6),                 // 0x05BC: back to 0x05A8
            nop(),                         // 0x05C0
            lw(31, 29, 20),                // 0x05C4
            nop(),                         // 0x05C8: load delay
            jr(31),                        // 0x05CC: back to the caller
            addiu(29, 29, 24),             // 0x05D0
        ],
    );

    // 0xBFC0_05E0: a routine that only returns.
    emit_words(rom, 0x05E0, &[jr(31), nop()]);

    // 0xBFC0_0600: where a routine of a game's own device returns. The kernel finishes the
    // call, then the caller's return address comes off the frame the kernel made.
    emit_words(
        rom,
        0x0600,
        &[break_trap(TRAP_DEVICE_RET), lw(31, 29, 24), nop(), jr(31), addiu(29, 29, 32)],
    );

    // 0xBFC1_0000: 3 x 256 default service stubs (`break; jr $ra; nop`).
    for (table, base) in [(0u32, TRAP_A0_BASE), (1u32, TRAP_B0_BASE), (2u32, TRAP_C0_BASE)] {
        for fn_idx in 0u32..256 {
            let off = stub_addr(table, fn_idx) - ROM_BASE;
            emit_words(rom, off, &[break_trap(base + fn_idx), jr(31), nop()]);
        }
    }
    // The place `B(5Bh)` had among them, which a `B0` table in an older savestate still names.
    let old_5b = STUBS_BASE_PC + (256 + 0x5B) * STUB_STRIDE - ROM_BASE;
    emit_words(rom, old_5b, &[break_trap(TRAP_B0_BASE + 0x5B), jr(31), nop()]);

    // 0xBFC2_000C: after the `B(5Bh)` stub, `jr $ra; nop` over and over. A game's pad library
    // calls `B0[5Bh] + 884h` and keeps `+ 894h`, and others call other distances. On a console
    // these are routines of its kernel. Here a call to any of them returns and changes nothing.
    let mut off = B0_5B_PC - ROM_BASE + 12;
    while off < B0_5B_PC - ROM_BASE + B0_5B_SPAN + 8 {
        emit_words(rom, off, &[jr(31), nop()]);
        off += 8;
    }

    // 0xBFC7_FF32: ASCII version string (ps1emu's own identifier).
    let version = b"ps1emu built-in BIOS 0.1 (NTSC-U)\0";
    let v_off = (ROM_VERSION_STR - ROM_BASE) as usize;
    rom[v_off..v_off + version.len()].copy_from_slice(version);

    // 0xBFC6_6000..0xBFC7_FF00: Original 15x15 (30 bytes/glyph) Shift-JIS bitmap font for Krom2RawAdd.
    write_original_font(rom);
}

/// Write an original 1-bpp 15x15 (30 bytes/glyph, 2 bytes/row big-endian) bitmap font into
/// the Shift-JIS BIOS font region (`0xBFC6_6000..0xBFC7_FF00`).
///
/// Every non-space glyph has non-zero pixels so games that proportional-trim `Krom2RawAdd`
/// bitmaps by shifting until a non-zero column appears (such as Castlevania: SOTN) never
/// spin forever on blank glyphs.
fn write_original_font(rom: &mut [u8; BIOS_ROM_BYTES]) {
    // Original compact 5x7 glyphs for digits, uppercase, and lowercase ASCII, scaled cleanly
    // into 15x15 (30 bytes/glyph, rows 1..15).
    const DIGITS: [[u8; 7]; 10] = [
        [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 0
        [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 1
        [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // 2
        [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E], // 3
        [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 4
        [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 5
        [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E], // 6
        [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
        [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 8
        [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E], // 9
    ];
    const UPPER: [[u8; 7]; 26] = [
        [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // A
        [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // B
        [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // C
        [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // D
        [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // E
        [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // F
        [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E], // G
        [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // H
        [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // I
        [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C], // J
        [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // K
        [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // L
        [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // M
        [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // N
        [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // O
        [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // P
        [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // Q
        [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // R
        [0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E], // S
        [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // T
        [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // U
        [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // V
        [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // W
        [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // X
        [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // Y
        [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // Z
    ];

    let write_glyph_5x7 = |rom: &mut [u8; BIOS_ROM_BYTES], off: usize, rows: &[u8; 7]| {
        if off + 30 > (ROM_VERSION_STR - ROM_BASE) as usize {
            return;
        }
        rom[off..off + 30].fill(0);
        for (y, &bits5) in rows.iter().enumerate() {
            // Double each bit horizontally into bits 13..4 of a 16-bit big-endian row.
            let mut row16 = 0u16;
            for bit in 0..5 {
                if ((bits5 >> (4 - bit)) & 1) != 0 {
                    row16 |= 0b11u16 << (12 - bit * 2);
                }
            }
            let bytes = row16.to_be_bytes();
            let r0 = off + (1 + y * 2) * 2;
            rom[r0] = bytes[0];
            rom[r0 + 1] = bytes[1];
            rom[r0 + 2] = bytes[0];
            rom[r0 + 3] = bytes[1];
        }
    };

    let base = (ROM_FONT_BASE - ROM_BASE) as usize;
    let limit = ((ROM_VERSION_STR - ROM_BASE) as usize).saturating_sub(30);

    // Fill all 30-byte slots in the Shift-JIS font area with a clean non-empty 15x15 frame
    // placeholder so no non-space glyph is ever all-zero.
    let mut off = base;
    while off <= limit {
        for y in 0..15usize {
            let row16: u16 = match y {
                2 | 12 => 0x3FF8,
                3..=11 => 0x2008,
                _ => 0x0000,
            };
            let bytes = row16.to_be_bytes();
            rom[off + y * 2] = bytes[0];
            rom[off + y * 2 + 1] = bytes[1];
        }
        off += 30;
    }

    // Fullwidth space (Shift-JIS 0x8140, glyph index 0) stays blank.
    rom[base..base + 30].fill(0);

    // Shift-JIS Charset 2 index helper matching `krom2_raw_add`:
    // idx = (hi - 0x81) * 188 + (lo - 0x40 - (lo > 0x7F)).
    let sjis_off = |sjis: u16| -> usize {
        let hi = (sjis >> 8) as usize;
        let lo = (sjis & 0xFF) as usize;
        let col = lo - 0x40 - usize::from(lo > 0x7F);
        base + ((hi - 0x81) * 188 + col) * 30
    };

    // Fullwidth digits '0'..'9' (0x824F..=0x8258).
    for (i, rows) in DIGITS.iter().enumerate() {
        write_glyph_5x7(rom, sjis_off(0x824F + i as u16), rows);
    }
    // Fullwidth uppercase 'A'..'Z' (0x8260..=0x8279).
    for (i, rows) in UPPER.iter().enumerate() {
        write_glyph_5x7(rom, sjis_off(0x8260 + i as u16), rows);
    }
    // Fullwidth lowercase 'a'..'z' (0x8281..=0x829A) reuse readable uppercase shapes.
    for (i, rows) in UPPER.iter().enumerate() {
        write_glyph_5x7(rom, sjis_off(0x8281 + i as u16), rows);
    }
}
