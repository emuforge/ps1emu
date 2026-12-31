# ps1emu

ps1emu is a PlayStation (PS1) emulator core written from scratch in Rust with its own built-in
BIOS, part of [emuforge](https://emuforge.org). No other emulator's code is in it, and no
console BIOS file is required to play games.

Play ps1emu as a standalone app (with `forge-app`'s 16-language mini-frontend pause menu), inside
the multi-system [emuforge frontend](https://emuforge.org/frontend/) (which downloads
SHA-256-verified `forge-c` cores on demand and shares memory cards and savestates with standalone
builds), through [emuserver](https://emuforge.org/server/) (self-hosted library with browser play,
on-demand disc streaming, Linux DMA-BUF zero-copy server streaming, cross-device save/savestate
sync, and app pairing), or in a browser with [wasmemu](https://emuforge.org/web/)
(`<emuforge-player>` and `wasmemu-pack` serving `stable` and `nightly` cores at
`wasmemu.emuforge.org` with WebGPU/WebGL2 `PS1G` hardware rendering, `emuforge-worker.mjs`, and
the `wasmemu-ui.wasm` overlay).

These pages are built from the `docs/` folder of
[the repository](https://github.com/emuforge/ps1emu) at `main`. Per-game test results live in the
[compatibility database](https://emuforge.org/emulators/ps1emu/compatibility/), never in these
pages.

## Using and building

- **[Using ps1emu](using.md)**: running games, controls, pause menu, settings, extras, data
  directory, platform notes, and emuforge ecosystem / libretro / `forge-c` / WebAssembly usage.
- **[Status](status.md)**: implemented console hardware, apps and front ends, commandments
  remaining, and known gaps and guesses.
- **[Features](features.md)**: emuforge base features, PlayStation hardware coverage, and
  default-built optional extras.
- **[Development](development.md)**: building, `tools/check.sh`, `ps1emu-dev` diagnostics,
  `ps1emu-lab`, test programs, and local BIOS boundary comparison.
- **[Releasing](releasing.md)**: CI workflows, published artifacts for each platform, build
  attestation, and local release builds.
- **[Releases](releases.md)**: versioned release notes and milestone summaries.

## Design

- **[Architecture](architecture.md)**: crates, clocks and timing, synchronization, zero-copy GPU
  presentation, and front-end integration.
- **[Performance](performance.md)**: portable optimizations, cycle-exact x86-64 Unix JIT,
  Vulkan 1.1 compute GPU backend, and measured benchmarks.
- **[Savestates](savestates.md)**: `forge-state` file wrapper, `PS10` v3 layout, memory card
  handling on load, and versioning rules.
- **[How it was made](how-it-was-made.md)**: owner decisions, agent work, build order, hardware
  test verification, and caveats.

## Hardware and formats

- **[The hardware](hw/README.md)**: system map linking [MIPS R3000A CPU](hw/cpu.md),
  [Geometry Transformation Engine (GTE)](hw/gte.md),
  [DMA, Interrupts and Timers](hw/dma-timers.md),
  [Graphics Processing Unit (GPU)](hw/gpu.md),
  [Sound Processing Unit (SPU)](hw/spu.md),
  [CD-ROM Drive (CXD1815Q)](hw/cdrom.md),
  [Controllers and Memory Cards (SIO0)](hw/sio.md),
  [Macroblock Decoder (MDEC)](hw/mdec.md), and
  [The BIOS](hw/bios.md).

ps1emu is licensed under MPL-2.0. Full credits and caveats are in
[Attribution](../ATTRIBUTION.md). No game or proprietary console ROM data is included.
