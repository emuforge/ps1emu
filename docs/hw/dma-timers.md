# DMA, Interrupts and Timers (`ps1emu-core`)

`crates/ps1emu-core` connects all hardware crates through the monomorphized `ps1_r3000::Bus` implementation (`BusState`), providing the 2 MiB Main RAM and 1 KiB Scratchpad fastpaths, the interrupt controller (`I_STAT`/`I_MASK`), the 7-channel DMA controller, the 3 root counter timers, scanline/VBlank scheduling, and the `PS-X EXE` sideloader.

## Sources

Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Memory Map, I/O Map, Memory Control, Interrupts, DMA Channels, and Timers. DMA Channel 6 (OTC) is verified against `JaCzekanski/ps1-tests/dma/otc-test/otc-test.exe` (15/15 passing).

## What is emulated

- **Memory map and inline fastpaths (`bus.rs`):**
  - 2 MiB Main RAM (`0x0000_0000..0x007F_FFFF`, 8 MiB mirrored) and 1 KiB Scratchpad (`0x1F80_0000..0x1F80_03FF`) resolve inline on `Bus::fetch32`/`read*`/`write*` before falling through to `#[cold]` MMIO dispatch.
  - 512 KiB BIOS ROM window (`0x1FC0_0000..0x1FC7_FFFF`).
  - Memory Control 1 (`0x1F80_1000..0x1F80_1020`) and Memory Control 2 (`DRAM_CTRL` `0x1F80_1060`).
- **Interrupt controller (`I_STAT`/`I_MASK`):**
  - `0x1F80_1070` (`I_STAT`, write 0 to acknowledge) and `0x1F80_1074` (`I_MASK`, bits 0..=10).
  - `Bus::irq_pending()` returns `(i_stat & i_mask) != 0` directly without peripheral catch-up.
- **7-channel DMA controller (`dma.rs`):**
  - Channels 0 (`MDECin`), 1 (`MDECout`), 2 (`GPU` linked-list OT and slice VRAM blits), 3 (`CDROM`), 4 (`SPU`), 5 (`PIO`), and 6 (`OTC` reverse linked-list clear with hardwired `D6_CHCR` bit 1 and writable bits 24/28/30).
  - `DPCR` (`0x1F80_10F0`, reset `0x0765_4321`) master enable gating per channel.
  - `DICR` (`0x1F80_10F4`) channel masks, write-1-to-clear flags, bus error flag (bit 15), computed master flag (bit 31), and 0-to-1 edge-triggered IRQ3 delivery.
- **3 Root Counter Timers (`timers.rs`):**
  - Timer 0 (Sysclk or GPU dotclock, HBlank sync modes 0..3), Timer 1 (Sysclk or HBlank, VBlank sync modes 0..3), and Timer 2 (Sysclk or Sysclk/8, stop/free-run sync modes).
  - Lazy cycle-delta calculation synced on MMIO access via `Bus::set_cycle` and scheduled into `next_event_cycle` for target/overflow IRQs (`IRQ4`, `IRQ5`, `IRQ6`), with `ZRET`, sticky-read `EQUF`/`OVFF` flags, one-shot/repeat, and pulse/toggle `INTF` modes.
- **Single-horizon scheduler (`bus.rs`):**
  - `next_event_cycle` tracks the earliest of the next scanline transition (HBlank/VBlank, `2153` CPU cycles/line NTSC, `263` lines/frame), timer IRQ horizon, and CD-ROM event horizon.
- **PS-X EXE sideloader (`exe.rs`):**
  - Parses standard 2 KiB `PS-X EXE` headers, loads code/data into Main RAM, clears BSS, emits minimal MIPS dispatch stubs (`0x80`, `0xA0`, `0xB0`, `0xC0`) trapping into Rust services (`printf`/`putchar`, `EnterCriticalSection`/`ExitCriticalSection`, `InitHeap`/`malloc`, `FlushCache`, basic events), and streams TTY output via `ps1emu-dev run-exe`.

## Known gaps and guesses

- **DMA bus timing and chopping:** DMA transfers currently complete instantaneously on trigger rather than stealing CPU cycles word-by-word or interleaving with chopping windows (`dma/chopping` and `dma/dpcr` priority interleaving are deferred until games require cycle-accurate bus contention).
- **Byte and halfword writes to `DICR`:** A narrow write changes the part of `DICR` it covers and leaves the channel flags (bits 24..=30) alone unless it covers them. A game turns one channel's interrupt off with a byte write to `0x1F80_10F6` while another channel's flag is waiting for its handler; merging the byte into the value read back wrote that flag as 1 and cleared it, so the handler never saw the transfer end and the game waited for ever. What a console puts in the bytes a narrow write does not cover was not measured; that the flags survive is taken from the game going on.
- **Timer reset 2-cycle hold:** Hardware holds `COUNT` for 2 cycles after `MODE`/`COUNT` write or target reset; currently counting resumes on the next cycle.
- **SIO0/SIO1:** Currently stubbed with basic status bits (`TX ready`); full controller and memory card serial protocol comes in the SIO0 milestone.
