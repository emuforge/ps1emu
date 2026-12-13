# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps1emu belongs in its compatibility database on emuforge.org, and never here.

## The console

| Subsystem | Crate | State |
|---|---|---|
| MIPS R3000A CPU, COP0, I-cache | `crates/ps1-r3000` | Implemented; passes all 55,000 `SingleStepTests/r3000` cases and unit tests |
| Geometry Transformation Engine (COP2) | `crates/ps1-gte` | Implemented (all 23 commands, 64 registers, UNR division); unit-tested, `ps1-tests/gte` verification next |
| Bus, RAM, IRQ, Timers, DMA, SIO0 | `crates/ps1emu-core` | Scaffolded; bus and memory map next |
| GPU (exact 1x software rasterizer) | `crates/ps1-gpu` | Scaffolded |
| SPU (24 voices, ADPCM, reverb) | `crates/ps1-spu` | Scaffolded |
| MDEC (macroblock decoder) | `crates/ps1-mdec` | Scaffolded |
| CD-ROM (CXD1815Q) | `crates/ps1-cdrom` | Scaffolded |
| Built-in BIOS (`ps1-bios`) | `crates/ps1-bios` | Scaffolded |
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
