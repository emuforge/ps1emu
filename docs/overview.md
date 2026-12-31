# PlayStation games, with a BIOS of our own

ps1emu plays PlayStation (PS1) games from disc images (CUE with BIN, CHD, ZIP, or `.disk1`/`.disk2`) and PS-X
executables (`.exe`), as a standalone program, inside the [emuforge frontend](https://emuforge.org/frontend/)
and [emuserver](https://emuforge.org/server/) via its libretro and `forge-c` core, and in a web browser via
[wasmemu](https://emuforge.org/web/) with WebGPU/WebGL2 `PS1G` hardware rendering.
[Status](status.md) says what works today and what is still planned.

**There is no console BIOS to supply.** Emulators of this console usually ask the player for one. ps1emu has its own,
written for it ([the BIOS](hw/bios.md)), so that your own game is the only file it needs. The original BIOS is used
only locally by developers, from a dump of their own console, to observe how games meet the BIOS boundary, and no build
that is published can load it.

## Where it comes from

ps1emu is our own implementation, written from scratch in Rust from public documentation and tests. **It has no base:
it is not a port of any other emulator,** and no other emulator's code is in it. Our code is MPL-2.0. It is not called a
clean room: AI agents write it with a person, and what they learned in their training cannot be ruled out.
[The credits](../ATTRIBUTION.md) have the whole list, with licenses.

It rests on the work of people who found out how this console works and wrote it down for everybody. Thank you:

- **Martin "nocash" Korth,** and the maintainers and contributors of **psx-spx**, for the PlayStation specifications that most of the
  hardware pages rest on. psx-spx says of itself that it is not a clean-room document, and that part of it came from the console maker's
  confidential documents. We take only facts from it, and never the lines of kernel code in its kernel chapter. Three hardware lookup
  tables (SPU Gaussian interpolation, SPU reverb resampling, and CD-ROM XA resampling) are isolated in `crates/ps1-tables` by an explicit
  owner decision (2026-12-13), because no published formula or console measurement gives them exactly.
- **Jakub Czekanski,** for ps1-tests (MIT), the tests for the console's hardware, and the **authors of SingleStepTests/r3000** (MIT), for the
  one-instruction tests of the processor.
- **Ecma International,** for the public standards of discs and their file system.

If somebody is missing or something is wrong, please say so: that comes first.

## What we added

- **Built-in PlayStation BIOS (`ps1-bios`):** our own 512 KiB emitted MIPS R3000A ROM, RAM kernel tables, `A0`/`B0`/`C0`
  services, threads, events, ISO-9660 `cdrom:` boot, full `bu00:`/`bu10:` memory card filesystem, and an original 15x15
  bitmap font so discs boot with no proprietary BIOS file ([the BIOS](hw/bios.md)).
- **Pure-Rust modular hardware core:** separate `#![forbid(unsafe_code)]` crates for the R3000A CPU, GTE, exact 1x
  software GPU, 24-voice SPU with reverb, MDEC, and CXD1815Q CD-ROM controller, unified by a single-horizon event
  scheduler and versioned `forge-state` savestates ([architecture](architecture.md)). Bit-exact portable optimizations
  across every subsystem run active 3D PlayStation gameplay at 545 to 777 fps headless single-threaded on desktop
  x86_64 (over 2.5x original throughput on heavy 3D titles, cutting total emulation CPU time by 71.1% across a
  145-disc boot sweep with zero behavioral drift; [performance](performance.md)).
- **Native fast paths (`ps1-r3000-jit`, `ps1-gpu-vk`) and browser GPU acceleration (`ps1-gpu-packet`):** optional
  native-only crates plug into the pure-Rust core without touching WebAssembly: a cycle-exact x86_64 Unix R3000A
  dynamic recompiler on `forge-jit-memory` (100% byte-for-byte identical screen and audio output to the interpreter)
  and a Vulkan 1.1 hardware graphics/compute GPU backend (with MoltenVK support on macOS and iOS) providing 1x
  bit-exact rendering, 2x-9x upscaling (including 3x 720p, 5x 1080p, 6x 1440p, 9x 4K), nearest/bilinear/sprite-safe/3-point/xBR/JINC2
  and anisotropic texture filtering, 24-bit True Color, PGXP geometry precision, Box/Adaptive 1x SSAA downsampling, FXAA,
  Unix zero-copy `Screen::share` presentation, 3-slot async Linux DMA-BUF streaming for `emuserver`, and zero-copy/staged
  pictures on Android and macOS ([performance](performance.md)). On WebAssembly, `ps1-gpu-packet` emits compact `PS1G`
  GPU command packets rendered by `ps1emu-gpu.mjs` on WebGPU or WebGL2 (1x-8x scaling, PGXP, True Color, texture
  filtering, anisotropy, SSAA) with automatic 1x CPU software fallback.
- **Standalone, emuforge ecosystem, libretro/C API, and WebAssembly:** standalone app with `forge-app`'s shared
  16-language mini-frontend pause menu, Android ADPF performance hints, DualShock/Digital controls, live-switchable
  native CPU/GPU backends and upscaling, two 128 KiB per-game memory cards, ten savestate slots ([using ps1emu](using.md),
  [savestates](savestates.md)), and ten default-built optional extras (PGXP, 24-bit True Color, advanced texture
  filtering, SSAA downsampling, 480i deinterlacing, FMV chroma smoothing, 8 MiB Main RAM expansion, overscan, NTSC blend,
  and autofire, all off by default), alongside a dual-exported libretro/`forge-c` v0.7 shared library for the
  [emuforge frontend](https://emuforge.org/frontend/) and [emuserver](https://emuforge.org/server/) and a zero-import
  WebAssembly core served by [wasmemu](https://emuforge.org/web/) ([features](features.md), [status](status.md)).
- **Documented build and verification:** how owner decisions, agent work, hardware test suites, and BIOS boundary
  observations built the emulator from scratch ([how it was made](how-it-was-made.md)).

