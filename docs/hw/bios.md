# The BIOS (`ps1-bios`)

`ps1-bios` is ps1emu's own MPL-2.0 PlayStation BIOS replacement (`512 KiB` emitted MIPS R3000A ROM plus Rust service handlers) so players never have to supply a proprietary BIOS dump. Provenance and rules are documented in [Attribution](../../ATTRIBUTION.md#what-the-bios-rests-on).

## Architecture

- **Emitted MIPS R3000A ROM (`crates/ps1-bios/src/rom.rs`, `0xBFC0_0000..0xBFC7_FFFF`):**
  - `0xBFC0_0000`: reset vector invoking the cold-boot loader (`TRAP_BOOT`).
  - `0xBFC0_0200` / `0x0240` / `0x0280`: `A0`, `B0`, `C0` dispatchers that read function pointers from the real Main RAM tables (`0x8000_0200`, `0x8000_0600`, `0x8000_0A00`) so games that inspect or hook table entries via `GetB0Table()` / `GetC0Table()` work natively.
  - `0xBFC1_0000`: 3 x 256 default service stubs (`break; jr $ra; nop`), routed to Rust handlers only when executed inside BIOS ROM with built-in traps enabled.
  - `0xBFC0_0400`: General Exception Handler implementing an atomic `SYSCALL` fast path (`EnterCriticalSection`, `ExitCriticalSection`, `ChangeThreadSubFunction`) and a native MIPS callback loop that walks `SysIntRP[0..4]`, dispatches built-in hardware IRQ / `EvCB` callbacks, chains into `HookEntryInt` if installed, and exits through `jr $k0; rfe` (`0xBFC0_0500`).
  - `0xBFC0_0520`: `WaitEvent` spin-yield loop running with interrupts enabled.
  - `0xBFC0_0560`: `A(43h) Exec` return trampoline restoring caller registers saved in `headerbuf[0x28..0x3C]`.
  - `0xBFC6_4000`: original 1-bpp 8x15 bitmap font patterns for `Krom2RawAdd`.
- **Real RAM Kernel Tables (`crates/ps1-bios/src/kernel.rs`):**
  - Vectors at `0x8000_0080`, `0x8000_00A0`, `0x8000_00B0`, `0x8000_00C0`.
  - Control Block Table at `0x8000_0100..0x8000_0127` (`ExCB`/`SysIntRP`, `PCB`, `TCB` array, `EvCB` array).
- **Implemented Services:**
  - **Cold boot:** hardware init (`DRAM_CTRL`, `DPCR`, `DICR`, `GPU`, `SPU`, `Timer 1` HBlank clock, `CDROM HINTMSK = 0x1F`), ISO-9660 `SYSTEM.CNF` (`BOOT`, `TCB`, `EVENT`, `STACK`) and `PSX.EXE` fallback, `PS-X EXE` loader + BSS zeroing + I-cache flush.
  - **Events & Threads:** `OpenEvent`, `CloseEvent`, `EnableEvent`, `DisableEvent`, `DeliverEvent`, `UnDeliverEvent`, `TestEvent`, `WaitEvent`, `OpenThread`, `CloseThread`, `ChangeThread`, `ReturnFromException`, `SetDefaultExitFromException`, `HookEntryInt`, `SysEnqIntRP`, `SysDeqIntRP`, `ChangeClearRCnt`, `ChangeClearPAD`, `GetB0Table`, `GetC0Table`.
  - **Root Counters, Pads, Memory Cards & Files:** `SetRCnt`/`GetRCnt`/`StartRCnt`/`StopRCnt`/`ResetRCnt`, `InitPad`/`StartPad`/`StopPad`/`OutdatedPadInitAndStart`/`OutdatedPadGetButtons`, `InitCard`/`StartCard`/`StopCard`/`_bu_init`/`_card_info`/`_card_load`/`_card_read`/`_card_write`/`_card_status`/`_card_wait`, ISO-9660 `cdrom:` and `bu00:`/`bu10:` file I/O (`open`, `lseek`, `read`, `write`, `close`, `firstfile`, `nextfile`, `CdGetLbn`, `CdReadSector`, `Load`, `Exec`, `LoadExec`), GPU helpers (`GPU_cw`, `GPU_cwp`, `GPU_dw`, `send_gpu_linked_list`, `GetGPUStatus`), `FlushCache`, `SetMem`, `SetConf`, `GetConf`, `GetSystemInfo`, and standard C string/memory/heap/`setjmp`/`printf` routines.

## Observed findings

Each behavior below was identified directly from running real NTSC commercial games and `ps1-tests` against `ps1-bios` (without reading or disassembling any retail BIOS):

1. **`HookEntryInt` (`B(19h)`) return register (`$v0 = 1`):** PsyQ's `ResetCallback()` sets up its IRQ jump buffer with `A(13h) setjmp` and branches on a non-zero return value when the IRQ arrives. Jumping to `jmp_buf` without setting `$v0 = 1` caused Crash Bandicoot, Castlevania: Symphony of the Night, and Breath of Fire III to re-run `ResetCallback()` instead of acknowledging IRQs.
2. **Exception dispatch order (`SysIntRP` -> built-in root counters -> `HookEntryInt`):** Skipping built-in root counter delivery when `HookEntryInt` is installed prevented Crash Bandicoot's Timer 2 (`IRQ6`, `0xF200_0002`) callback from firing and left `I_STAT.6` unacknowledged (`intr timeout(40:4d)`). Running `SysIntRP` and auto-cleared timers before entering `HookEntryInt` (while honoring `ChangeClearPAD(0)` and `ChangeClearRCnt(3, 0)` so VBlank, CD-ROM, and DMA remain set for `HookEntryInt`) resolved it cleanly.
3. **Post-boot `CDROM HINTMSK = 0x1F` and `Timer 1 = HBlank` (`0x0100`):** Games calling PsyQ `CdInit()` expect `CDROM HINTMSK` to be enabled (`0x1F`) after boot; leaving it `0x00` caused an initial `CdlNop` timeout before recovery. Setting `Timer 1` mode to `0x0100` matches post-boot HBlank counting.
4. **`OpenThread` (`B(0Eh)`) / `ChangeThread` (`B(10h)`) `SR` mode-bit shift for `rfe`:** Because `ReturnFromException` and `ChangeThread` exit through `jr $k0; rfe` (which shifts `SR[5:2] -> SR[3:0]`), TCBs must store exception-mode `SR` (`IEp = 1` in bit 2, `0x4000_0404`). Storing `0x4000_0401` caused `rfe` to clear `IEc` to `0` and stall Breath of Fire IV right after its first thread switch; shifting `SR[3:0] << 2` before saving TCBs fixed Breath of Fire IV to boot cleanly to full-screen graphics.
5. **Main RAM read wait-states (`ps1-r3000`):** Because the R3000A has no data cache for Main RAM, 1-cycle RAM loads made PsyQ's `VSync()` polling loop expire in less than one frame (`VSync: timeout`). Modeling Main RAM load latency (+4 cycles on Main RAM reads, 0 on Scratchpad) eliminated `VSync: timeout` across Crash Bandicoot, Castlevania: Symphony of the Night, and Breath of Fire IV.

## Verification

- `cargo test -p ps1-bios`: unit tests covering ROM reset trap emission, RAM kernel table installation, `OpenEvent`/`EnableEvent`/`DeliverEvent`/`TestEvent` roundtrip, and `OpenThread`/`ChangeThread` `SR` preservation through `rfe`.
- `ps1-tests/spu/memory-transfer/memory-transfer.exe`: **9 / 9 passed** with zero `VSync: timeout` (using real `ps1-bios` `HookEntryInt` + `ReturnFromException`).
- `ps1emu-dev boot-disc` (default built-in `ps1-bios`, no external BIOS dump): verified booting and rendering across **11 of 12** sampled NTSC commercial games (including Crash Bandicoot 3D title screen, Castlevania: Symphony of the Night `"PRESS START BUTTON"` title screen, Breath of Fire IV full-screen intro, Star Ocean: The Second Story `.disk1`, Driver, Chrono Cross, Crash Bandicoot 2, Crash Bandicoot: Warped, Castlevania Chronicles, Einhander, and Final Fantasy IX).

## Known gaps and guesses

- **BIOS shell / CD player / memory card manager UI:** No disc inserted currently halts in an idle loop (`IDLE_LOOP_PC`) rather than drawing a graphical BIOS menu; an original shell UI will be added when the standalone frontend is wired.
- **Full Kanji `Krom2RawAdd` table:** Currently ships a minimal original ASCII digit/glyph table; Japanese Shift-JIS Kanji glyphs are out of scope for initial NTSC-U bring-up.
- **Multi-EXE / advanced `SysIntRP` edge cases:** Breath of Fire III runs its sub-EXE via `Exec` and requires further investigation (to be diagnosed with `forge-firmware` boundary comparison next).
- **Direct `bu00:`/`bu10:` file creation (`write`):** Memory card raw sector `_card_read` / `_card_write` and `bu00:`/`bu10:` reads work; `open(..., O_CREAT)` + `write()` on `bu00:`/`bu10:` will be completed as memory card saving is tested in-game.
