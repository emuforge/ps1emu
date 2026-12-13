# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps1emu belongs in its compatibility database on emuforge.org, and never here.

## The console

| Subsystem | Crate | State |
|---|---|---|
| MIPS R3000A CPU, COP0, I-cache | `crates/ps1-r3000` | Implemented; passes all 55,000 `SingleStepTests/r3000` cases and unit tests |
| Geometry Transformation Engine (COP2) | `crates/ps1-gte` | Implemented; passes 1150/1150 `ps1-tests/gte/test-all` tests |
| Bus, RAM, IRQ, Timers, DMA, SIO0 | `crates/ps1emu-core` | Implemented; passes 15/15 `ps1-tests/dma/otc-test`, Digital/DualShock + 128 KiB Memory Card SIO0, DMA4/SPU mid-frame IRQ9 catch-up, and PS-X EXE sideloading |
| GPU (exact 1x software rasterizer) | `crates/ps1-gpu` | Implemented; 100% pixel-exact on 7 `ps1-tests/gpu` suites, 10/10 `gp0-e1`, 5/5 `mask-bit`; supports `GP1(07h)` vertical display range and 480i VBlank field toggling |
| SPU (24 voices, ADPCM, reverb) | `crates/ps1-spu` | Implemented; passes 9/9 `ps1-tests/spu/memory-transfer` tests, `ps1-tables` Gaussian interpolation, noise, pitch modulation, reverb, CD/XA mixing, and mid-frame IRQ9 |
| MDEC (macroblock decoder) | `crates/ps1-mdec` | Implemented; 99.99% exact on `ps1-tests/mdec/{4bit,8bit}`, 100% within 1 LSB on `frame-15bit-dma` |
| CD-ROM (CXD1815Q) | `crates/ps1-cdrom` | Implemented on `forge-disc` and `ps1-tables`; Mode 2 Form 1/2 data, XA-ADPCM, CD-DA with AutoPause/Report, `INT1` sector pairing, and `.chd`/`.cue`/`.zip`/`.disk1` loading |
| Hardware data tables | `crates/ps1-tables` | Implemented; `GAUSS`, `REVERB_FIR`, and `XA_ZIGZAG` data tables per the 2026-12-13 owner decision |
| Built-in BIOS (`ps1-bios`) | `crates/ps1-bios` | Implemented; original 512 KiB ROM + RAM kernel (`A0`/`B0`/`C0`, Priority-0 `SysIntRP`, `SYSCALL`, `HookEntryInt`, relocated CBT, `DCB` hooks, Threads, Events, ISO-9660 `cdrom:`, full `bu00:`/`bu10:` memory card filesystem, 15x15 `Krom2RawAdd` font, PAD/CARD drivers) |
| Savestates (`forge-state`) | `crates/ps1emu-core` | Implemented; full bit-exact hardware and BIOS kernel state serialization without overwriting memory cards |

## The apps

| App | Crate | State |
|---|---|---|
| Standalone desktop app | `apps/ps1emu` | Implemented on `forge-app`: window/fullscreen, menu overlay, DualShock/Digital controls with `ps1emu-controller.svg`, 10 savestate slots, two 128 KiB memory card slots, default-built extras (autofire, overscan, NTSC blend) |
| Libretro & C API core | `apps/ps1emu-libretro` | Implemented on `forge-libretro` and `forge-c` |
| Compatibility lab | `apps/ps1emu-lab` | Implemented on `forge-sweep` |
| WebAssembly build | `apps/ps1emu-wasm` | Implemented on `forge-wasm`: standalone `wasm32-unknown-unknown` core with zero host imports |
| Developer CLI | `apps/ps1emu-dev` | Implemented: `info`, `disc-info`, `run-exe`, `boot-disc` (traces, dumps, savestate replay), `sweep-compare`, and opt-in `--features firmware` boundary tools |

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 6 | Rewind and fast forward (shared in forge) |
| 7 | Hardware render scale (2x/4x), antialiasing, anisotropic filtering, and optional PGXP / true-color extras (planned after the exact 1x software release) |
| 8 | Multi-disc `.m3u` live disc swap and `.sbi` subchannel Q support (shared work in `forge-disc`) |
| 9 | Automated speed-standard benchmark wiring |
| 10 | Complete crate attribution audit before first tagged release |

## Known gaps and guesses

- **Three tables in the hardware are psx-spx's printed tables, not measured:** the sound unit's
  interpolation table, the reverb's resampling filter and the XA resampler (`crates/ps1-tables`). psx-spx
  says the XA ones are only nearly exact. See [the sound unit](hw/spu.md) and [the CD-ROM drive](hw/cdrom.md).
- **CPU timing ([CPU](hw/cpu.md)):** Simplified cache-miss/uncached wait-states (no full DRAM wait-state or write-queue stall model yet); COP0 debug breakpoint trapping (`DCIC`) not yet wired; COP2 store delay is immediate.
- **PAL subchannel protection (LibCrypt):** Discs that validate modified Subchannel Q sectors via `.sbi` sidecar files need shared `.sbi` subchannel support in `forge-disc`.
- **480i deinterlacing:** Currently displays raw interlaced fields; configurable bob/weave deinterlacing is planned.
- **Peripherals:** Digital Pad and DualShock Analog Controller (including rumble hookup) are implemented; PlayStation Mouse, light gun, and Multitap are planned.
