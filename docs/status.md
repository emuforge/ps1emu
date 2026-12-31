# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps1emu belongs in its compatibility database on emuforge.org, and never here.

## The console

| Subsystem | Crate | State |
|---|---|---|
| MIPS R3000A CPU, COP0, I-cache (+ native x86_64 JIT) | `crates/ps1-r3000`, `crates/ps1-r3000-jit` | Implemented; interpreter passes all 55,000 `SingleStepTests/r3000` cases and unit tests; cycle-exact native x86_64 Unix dynamic recompiler (`ps1-r3000-jit` on `forge-jit-memory`) verified bit-exact against the interpreter on unit parity tests and real games |
| Geometry Transformation Engine (COP2) | `crates/ps1-gte` | Implemented; passes 1150/1150 `ps1-tests/gte/test-all` tests |
| Bus, RAM, IRQ, Timers, DMA, SIO0 | `crates/ps1emu-core` | Implemented; passes 15/15 `ps1-tests/dma/otc-test`, Digital/DualShock + 128 KiB Memory Card SIO0, DMA4/SPU mid-frame IRQ9 catch-up, and PS-X EXE sideloading |
| GPU (exact 1x software + Vulkan 1.1 + WebGPU/WebGL2) | `crates/ps1-gpu`, `crates/ps1-gpu-vk`, `crates/ps1-gpu-packet`, `apps/ps1emu-wasm/ps1emu-gpu.mjs` | Implemented; exact 1x software rasterizer (100% pixel-exact on 7 `ps1-tests/gpu` suites, 10/10 `gp0-e1`, 5/5 `mask-bit`), pluggable Vulkan 1.1 backend (`ps1-gpu-vk`, including MoltenVK support on macOS/iOS) with 1x bit-exact compute mode, hardware graphics rasterization for 2x-9x upscaling (including 3x 720p, 5x 1080p, 6x 1440p, 9x 4K) and 24-bit True Color (with compute fallback on compute-only devices), nearest/bilinear/sprite-safe/3-point/xBR/JINC2 and 2x-16x anisotropic filtering, PGXP sub-pixel geometry with perspective correction and reversed-Z depth buffer, Box/Adaptive 1x SSAA downsampling, GPU 480i deinterlacing, FXAA, GPU NTSC/Composite filtering, Unix zero-copy `Screen::share` presentation, 3-slot async Linux DMA-BUF ring, and zero-copy/staged pictures on Android and macOS; plus `PS1G` GPU command-packet WebGPU/WebGL2 browser renderer (`ps1-gpu-packet` and `ps1emu-gpu.mjs`) |
| SPU (24 voices, ADPCM, reverb) | `crates/ps1-spu` | Implemented; passes 9/9 `ps1-tests/spu/memory-transfer` tests, `ps1-tables` Gaussian interpolation, noise, pitch modulation, reverb, CD/XA mixing, and mid-frame IRQ9 |
| MDEC (macroblock decoder) | `crates/ps1-mdec` | Implemented; 99.99% exact on `ps1-tests/mdec/{4bit,8bit}`, 100% within 1 LSB on `frame-15bit-dma` |
| CD-ROM (CXD1815Q) | `crates/ps1-cdrom` | Implemented on `forge-disc` and `ps1-tables`; Mode 2 Form 1/2 data, XA-ADPCM, CD-DA with AutoPause/Report, `INT1` sector pairing, Subchannel Q CRC latching (`.sbi` sidecars and embedded CHD `RW`/`RW_RAW`), and `.chd`/`.cue`/`.zip`/`.disk1` loading |
| Hardware data tables | `crates/ps1-tables` | Implemented; `GAUSS`, `REVERB_FIR`, and `XA_ZIGZAG` data tables per the 2026-12-13 owner decision |
| Built-in BIOS (`ps1-bios`) | `crates/ps1-bios` | Implemented; original 512 KiB ROM + RAM kernel (`A0`/`B0`/`C0`, Priority-0 `SysIntRP`, `SYSCALL`, `HookEntryInt`, relocated CBT, `DCB` hooks, Threads, Events, ISO-9660 `cdrom:`, full `bu00:`/`bu10:` memory card filesystem, 15x15 `Krom2RawAdd` font, PAD/CARD drivers) |
| Savestates (`forge-state`) | `crates/ps1emu-core` | Implemented; full bit-exact `PS10` v3 hardware and BIOS kernel state serialization with backward-compatible v1/v2 loading and automatic `.before-state-*` memory card backups on load ([Savestates](savestates.md)) |

## The app

| App | Crate | State |
|---|---|---|
| Standalone app | `apps/ps1emu` | Implemented on `forge-app`: shared 16-language mini-frontend pause menu, window/fullscreen, Android ADPF performance hints, zero-copy/staged pictures on Android and macOS, live CPU execution mode (Automatic/JIT/Interpreter on x86_64 Unix) and Vulkan/CPU GPU backend & render scale (1x-9x, texture filtering, anisotropic filtering, FXAA, GPU NTSC/deinterlace) on native builds, DualShock/Digital controls with `ps1emu-controller.svg`, 10 savestate slots, two 128 KiB memory card slots, default-built extras (`autofire`, `overscan`, `ntsc`, `ps1-pgxp`, `ps1-truecolor`, `ps1-mdec-chroma`, `ps1-deinterlace`, `ps1-ram8m`, `ps1-texfilter`, `ps1-downsample`) |
| Libretro & C API core | `apps/ps1emu-libretro` | Implemented on `forge-libretro` and `forge-c` v0.7, consumed by the emuforge frontend and emuserver |
| Compatibility lab | `apps/ps1emu-lab` | Implemented on `forge-sweep` |
| WebAssembly build | `apps/ps1emu-wasm` | Implemented on `forge-wasm` and `ps1-gpu-packet`: zero-import `wasm32-unknown-unknown` core with `PS1G` WebGPU/WebGL2 hardware rendering (`ps1emu-gpu.mjs`), exact 1x CPU software fallback, and `emuforge-worker.mjs` runtime published to `wasmemu` |
| Developer CLI | `apps/ps1emu-dev` | Implemented: `info`, `disc-info`, `run-exe`, `boot-disc` (traces, dumps, savestate replay, `--gpu`, `--cpu`), `sweep-compare`, and opt-in `--features firmware` boundary tools |

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 6 | Rewind (shared in `forge-app`; fast forward is implemented) |
| 8 | Changing the disc in the app's own menu and through libretro's disc control (front ends have it) |
| 9 | Automated speed-standard benchmark wiring |

## Known gaps and guesses

- **Three tables in the hardware are psx-spx's printed tables, not measured:** the sound unit's
  interpolation table, the reverb's resampling filter and the XA resampler (`crates/ps1-tables`). psx-spx
  says the XA ones are only nearly exact. See [the sound unit](hw/spu.md) and [the CD-ROM drive](hw/cdrom.md).
- **CPU timing ([CPU](hw/cpu.md)):** Simplified cache-miss/uncached wait-states (no full DRAM wait-state or write-queue stall model yet); COP0 debug breakpoint trapping (`DCIC`) not yet wired; COP2 store delay is immediate.
- **480i deinterlacing:** Implemented via the default-built `extras/ps1-deinterlace` extra (Off, Bob, Weave, Motion-Adaptive, and Force Progressive).
- **Peripherals:** Digital Pad and DualShock Analog Controller (including rumble hookup) are implemented; PlayStation Mouse, light gun, and Multitap are planned.
