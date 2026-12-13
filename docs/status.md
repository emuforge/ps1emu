# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps1emu belongs in its compatibility database on emuforge.org, and never here.

## The console

| Subsystem | Crate | State |
|---|---|---|
| MIPS R3000A CPU, COP0, I-cache | `crates/ps1-r3000` | Implemented; passes all 55,000 `SingleStepTests/r3000` cases and unit tests |
| Geometry Transformation Engine (COP2) | `crates/ps1-gte` | Implemented; passes 1150/1150 `ps1-tests/gte/test-all` tests |
| Bus, RAM, IRQ, Timers, DMA, SIO0 | `crates/ps1emu-core` | Implemented; passes 15/15 `ps1-tests/dma/otc-test`, Digital/DualShock + Memory Card SIO0 tests, and PS-X EXE sideloading |
| GPU (exact 1x software rasterizer) | `crates/ps1-gpu` | Implemented; 100% pixel-exact on 7 `ps1-tests/gpu` suites, 10/10 `gp0-e1`, 5/5 `mask-bit` |
| SPU (24 voices, ADPCM, reverb) | `crates/ps1-spu` | Implemented; passes 9/9 `ps1-tests/spu/memory-transfer` tests and DMA4/IRQ9 unit tests |
| MDEC (macroblock decoder) | `crates/ps1-mdec` | Implemented; 99.99% exact on `ps1-tests/mdec/{4bit,8bit}`, 100% within 1 LSB on `frame-15bit-dma` |
| CD-ROM (CXD1815Q) | `crates/ps1-cdrom` | Implemented on `forge-disc`; passes unit tests and reads real `.chd`/`.disk1` ISO-9660 `SYSTEM.CNF` |
| Built-in BIOS (`ps1-bios`) | `crates/ps1-bios` | Implemented; emitted 512 KiB ROM + RAM kernel tables (`A0`/`B0`/`C0`/`SYSCALL`/`SysIntRP`/`HookEntryInt`/Threads/Events/ISO-9660), boots 11/12 sampled NTSC commercial games without any proprietary BIOS |
| Savestates (`forge-state`) | `crates/ps1emu-core` | Not started |

## The app

Only `apps/ps1emu-dev` (basic CLI scaffold) exists so far. Standalone (`apps/ps1emu`), libretro (`apps/ps1emu-libretro`), WebAssembly (`apps/ps1emu-wasm`), and lab (`apps/ps1emu-lab`) will be wired once the hardware core runs test programs and games.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 1 to 9 | Front-end core interface, one binary / four modes, built-in BIOS, button mapping, settings, savestates, remaining hardware subsystems, lab, speed standard |
| 10 | Complete crate attribution table as external dependencies are added |

## Known gaps and guesses

- **CPU timing (`docs/hw/cpu.md`):** Simplified cache-miss/uncached wait-states (no full DRAM wait-state or write-queue stall model yet); COP0 debug breakpoint trapping (`DCIC`) not yet wired; COP2 store delay is immediate.
