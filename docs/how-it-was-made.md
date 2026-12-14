# How it was made

ps1emu is written from scratch in Rust, from public documentation and tests, by AI agents working with an owner.
This page records what the owner decided, what agents built in order, how each subsystem was verified, and what that
verification can and cannot show. [The credits](../ATTRIBUTION.md) and
[from scratch](https://github.com/emuforge/harness/blob/main/guides/from-scratch.md) have the rules it follows.

## What the person decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| **2026-12-12:** Written from scratch, with no base emulator, under MPL-2.0 | Implemented every hardware crate, built-in BIOS, and front-end app under `#![forbid(unsafe_code)]` and MPL-2.0 |
| **2026-12-12:** A BIOS of our own (`ps1-bios`); no other project's BIOS replacement is used | Built `crates/ps1-bios` (512 KiB emitted MIPS R3000A ROM, RAM kernel tables, `A0`/`B0`/`C0` services, ISO-9660 boot, `bu00:`/`bu10:` memory card filesystem, original 15x15 bitmap font) |
| **2026-12-12:** psx-spx `stable` for facts only, with its caveat, and never its kernel chapter code | Documented each subsystem in `docs/hw/` and implemented hardware behavior verified against public tests |
| **2026-12-12:** An exact 1x software renderer first; upscaling and PGXP come later | Built `crates/ps1-gpu` as a pixel-exact 1x software rasterizer with 1 MiB VRAM, 15/24-bit readout, and 480i field toggling |
| **2026-12-12:** `SingleStepTests/r3000` and `ps1-tests` pinned in CI | Wired automated test runners and unit tests across every crate |
| **2026-12-12:** The owner makes the first commit; agents commit milestones through approval | Landed incremental milestone commits across hardware bring-up, BIOS fixes, apps, and docs |
| **2026-12-13:** Allowed three psx-spx hardware data tables (`GAUSS`, `REVERB_FIR`, `XA_ZIGZAG`) in a dedicated crate `crates/ps1-tables`, credited to psx-spx | Isolated the three tables in `crates/ps1-tables` and wired them into `ps1-spu` and `ps1-cdrom` |
| **2026-12-13:** Allowed `ps1-bios` to rest on public docs (never kernel chapter code), observed boundary behavior, and agent guesses confirmed by tests or games | Built opt-in `forge-firmware` boundary tooling in `apps/ps1emu-dev` (`--features firmware`), investigated BIOS gaps, and added regression unit tests for each finding |
| **2026-12-13:** Approved native-only Vulkan GPU backend (`ps1-gpu-vk`) and cycle-exact native x86_64 R3000A JIT (`ps1-r3000-jit`) as optional crates keeping the core and WebAssembly pure Rust | Added `GpuBackend` and `CpuRunner` seams, built `crates/ps1-gpu-vk` and `crates/ps1-r3000-jit`, wired live native settings and `ps1emu-dev` flags, and verified 100% byte-for-byte parity on real games |

## How it was built, in order

1. **CPU and GTE (`crates/ps1-r3000`, `crates/ps1-gte`):** MIPS R3000A interpreter, COP0 exceptions, 4 KiB instruction
   cache, 1 KiB scratchpad, load/branch delay slots, Main RAM load wait-states, and all 23 GTE (COP2) commands with
   44-bit MAC saturation and UNR division.
2. **Bus, DMA, Timers, Interrupts, and SIO0 (`crates/ps1emu-core`):** 2 MiB Main RAM, memory control, `I_STAT`/`I_MASK`
   interrupt controller, 3 root counter timers, all 7 DMA channels, single-horizon `next_event` scheduler, PS-X EXE
   sideloader, and SIO0 Digital/DualShock controllers plus two 128 KiB memory card slots.
3. **GPU (`crates/ps1-gpu`):** 1 MiB VRAM, GP0/GP1 command FIFO, `GPUSTAT`, exact 1x software rasterizer (semi-transparency,
   dithering, mask bit, clipping, textured polygons/sprites), `GP1(07h)` vertical display range, and 480i VBlank field
   toggling.
4. **SPU (`crates/ps1-spu`):** 512 KiB SPU RAM, 24 ADPCM voices, 4-point Gaussian interpolation (`ps1-tables`), ADSR
   envelopes, pitch modulation, noise, reverb (`ps1-tables`), CD/XA mixing, and mid-frame IRQ9 catch-up.
5. **MDEC (`crates/ps1-mdec`):** RLE decode, dequantization, 2D IDCT, and YCbCr to RGB15/RGB24 macroblock output over
   DMA0/DMA1.
6. **CD-ROM (`crates/ps1-cdrom`):** CXD1815Q command state machine on `forge-disc` (`.chd`, `.cue`/`.bin`, `.zip`,
   `.disk1`/`.disk2`), Mode 2 Form 1/2 sectors, XA-ADPCM resampling (`ps1-tables`), CD-DA playback with AutoPause/Report,
   and queued `INT1` 8-sector FIFO pairing.
7. **Built-in BIOS (`crates/ps1-bios`):** Emitted 512 KiB MIPS R3000A ROM (`0xBFC0_0000`), Main RAM `A0`/`B0`/`C0`
   function pointer tables, General Exception Handler (`SYSCALL`, Priority-0 `SysIntRP`, `HookEntryInt`, `rfe` exit),
   dynamic Control Block Table and `DCB` table support, ISO-9660 `SYSTEM.CNF` boot, full `bu00:`/`bu10:` memory card
   filesystem, Scratchpad-aware libc routines, and an original 15x15 `Krom2RawAdd` bitmap font.
8. **Savestates and front ends (`apps/ps1emu`, `apps/ps1emu-libretro`, `apps/ps1emu-lab`, `apps/ps1emu-wasm`, `apps/ps1emu-dev`):**
   Versioned `forge-state` savestates (`PS10` v1) that keep memory card saves separate, standalone desktop app on
   `forge-app` with default-built extras, libretro and `forge-c` shared library, `forge-sweep` compatibility lab,
   `forge-wasm` WebAssembly core, and headless diagnostics in `ps1emu-dev`.
9. **Portable optimization and native fast paths (`crates/ps1-gpu-vk`, `crates/ps1-r3000-jit`):**
   Bit-exact pure-Rust optimizations across CPU, GPU, SPU, GTE, MDEC, and CD-ROM verified across a 145-disc sweep,
   followed by optional native-only crates for Vulkan 1.1 compute rendering (1x bit-exact, 2x/4x upscaling, AF, FXAA,
   zero-copy `Screen::share`) and cycle-exact x86_64 Unix R3000A dynamic recompilation on `forge-jit-memory`.

## Verification examples

- **CPU instruction tests (`SingleStepTests/r3000`):** all **55,000** single-instruction test cases pass via
  `cargo test -p ps1-r3000 --test single_step --release`.
- **Hardware test suites (`ps1-tests`):**
  - `gte/test-all`: **1,150 / 1,150** passed.
  - `gpu`: **100% pixel-exact** across 7 GPU test suites, plus **10 / 10** `gp0-e1` and **5 / 5** `mask-bit`.
  - `dma/otc-test`: **15 / 15** passed.
  - `spu/memory-transfer`: **9 / 9** passed (running with `ps1-bios` `HookEntryInt` and `ReturnFromException`).
  - `mdec/4bit` and `mdec/8bit`: **99.99% exact**; `mdec/frame-15bit-dma`: **100% within 1 LSB**.
- **Native JIT and Vulkan 1x parity:** All 4 integration parity tests in `crates/ps1-r3000-jit/tests/parity.rs` pass,
  and real-game runs on *Crash Bandicoot*, *Tekken 3*, *Spyro the Dragon*, and *Chrono Cross* produce 100%
  byte-for-byte identical screen PPM and 44.1 kHz WAV output between `JIT + Vulkan 1x` and `Interpreter + CPU GPU`.
- **BIOS boundary findings (`forge-firmware` and `ps1-bios` unit tests):** Comparing observable behavior at the BIOS
  boundary caught concrete kernel requirements that are now documented in [the BIOS](hw/bios.md) and locked in by
  `cargo test -p ps1-bios` unit tests, including `HookEntryInt` returning `$v0 = 1`, `OpenThread`/`ChangeThread` `SR`
  bit shifting for `rfe`, Priority-0 `SysIntRP` dispatch on `SYSCALL`, relocated Control Block Tables, `DCB` hooks for
  `libmcrd`, `EvSpTIMOUT`/`EvSpERROR` event specs, and Scratchpad routing in BIOS libc routines.

## What this can and cannot show

- **Not measured on real PlayStation hardware:** none of the timing models or hardware lookup tables were captured on a
  physical PlayStation console by us. In particular, `crates/ps1-tables` uses the three tables printed in psx-spx (and
  psx-spx notes that its XA resampling table is only nearly exact).
- **External test caveats:** `SingleStepTests/r3000` expected outputs were generated with ares' CPU interpreter rather
  than a real R3000A chip, and some `ps1-tests` references (such as `gte/test-all`) are generated rather than console
  captures. Where a test reference and real hardware behavior differ, hardware evidence decides.
- **Not a clean-room claim:** AI agents wrote the code with a person, so training exposure cannot be ruled out, and
  psx-spx itself carries the caveat recorded in [Attribution](../ATTRIBUTION.md#a-caveat-about-psx-spx).
- **Tests do not prove full-game playability:** passing unit tests, hardware test EXEs, or automated sweeps does not mean
  a game plays cleanly to its ending. Game compatibility and human playthrough results belong strictly in the
  compatibility database on emuforge.org.
