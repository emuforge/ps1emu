# Architecture

How ps1emu is put together, how its clocks and event horizon work, and how each hardware crate communicates with the rest of the PlayStation.

## The crates

Every hardware subsystem lives in its own pure-Rust `#![forbid(unsafe_code)]` crate with zero cross-dependencies between sibling hardware crates. Native host accelerators (`crates/ps1-gpu-vk` for Vulkan and `crates/ps1-r3000-jit` for the x86_64 JIT) are separate optional crates compiled only on native targets, keeping `ps1emu-core` and `apps/ps1emu-wasm` pure Rust with zero `unsafe`. `ps1emu-core` owns all subsystem instances and connects them through the monomorphized `ps1_r3000::Bus` trait, avoiding dynamic dispatch on hot memory and COP2 paths.

| Crate / App | Owns |
|---|---|
| `crates/ps1-r3000` | MIPS R3000A CPU interpreter, COP0 (system control and exceptions), 4 KiB instruction cache, 1 KiB scratchpad, load/branch delay slots, and the `Bus` trait |
| `crates/ps1-r3000-jit` | Cycle-exact native x86_64 Unix dynamic recompiler on `forge-jit-memory` (compiled only on native targets): plugs into `ps1emu-core::System` via `CpuRunner`, with exact load/branch delay slots, 4 KiB L1 I-cache refill timing, multiply/divide stalls, GTE latencies, and 2-level self-modifying code tracking |
| `crates/ps1-gte` | Geometry Transformation Engine (COP2): 32 data registers, 32 control registers, all 23 commands, 44-bit MAC saturation, IR clamping, FLAG bits, and UNR division |
| `crates/ps1-gpu` | PlayStation GPU: 1 MiB VRAM, GP0/GP1 command path, GPUSTAT, exact 1x software rasterizer, 15-bit and 24-bit display readout, scanline timing, and the zero-cost pluggable `GpuBackend` trait |
| `crates/ps1-gpu-vk` | Native Vulkan 1.1 hardware graphics + compute-shader GPU backend (`ash`, compiled only on non-WASM targets): 1x bit-exact mode, 2x-9x upscaling (3x 720p, 5x 1080p, 6x 1440p, 9x 4K), nearest/bilinear/sprite-safe/3-point/xBR/JINC2 and anisotropic texture filtering, 24-bit True Color and scaled/disabled dithering, PGXP sub-pixel float geometry with perspective correction and optional reversed-Z hardware depth buffer, Box/Adaptive 1x SSAA downsampling, GPU 480i deinterlacing (`Bob`/`Weave`/`Adaptive`), FXAA, GPU NTSC/Composite/S-Video/RGB/Color Bleed filtering, Unix zero-copy `Screen::share` buffer sharing, 3-slot async Linux DMA-BUF ring, and zero-copy/staged pictures on Android and macOS (`forge-gpu-picture`) |
| `crates/ps1-gpu-packet` | `#![forbid(unsafe_code)]` `PS1G` GPU command-packet encoder (`GpuBackend`) feeding the WebAssembly WebGPU/WebGL2 renderer (`apps/ps1emu-wasm/ps1emu-gpu.mjs`) with coalesced VRAM/draw uploads |
| `crates/ps1-spu` | Sound Processing Unit: 512 KiB SPU RAM, 24 ADPCM voices, 4-point Gaussian interpolation, ADSR envelopes, pitch modulation, noise, reverb, and CD/XA mixing |
| `crates/ps1-cdrom` | CXD1815Q CD-ROM controller state machine, Mode 2 Form 1/2 sectors, XA-ADPCM, CD-DA audio, and position/subchannel reporting |
| `crates/ps1-mdec` | Macroblock Decoder: RLE decode, dequantization, 2D IDCT, and YCbCr to RGB15/RGB24 conversion |
| `crates/ps1-tables` | Isolated hardware lookup tables (`GAUSS`, `REVERB_FIR`, and `XA_ZIGZAG`) shared by `ps1-spu` and `ps1-cdrom` per the 2026-12-13 owner decision |
| `crates/ps1-bios` | Built-in MPL-2.0 BIOS replacement (512 KiB emitted MIPS R3000A ROM image, RAM kernel tables, Rust service trap handlers, and original 15x15 bitmap font) |
| `crates/ps1emu-core` | Top-level `System`: 2 MiB Main RAM, memory control, interrupt controller (`I_STAT`/`I_MASK`), 3 root counter timers, 7 DMA channels, SIO0 (controllers and memory cards), single-horizon event scheduler, and `forge-state` savestates |
| `apps/ps1emu` | Standalone app on `forge-app` (shared 16-language mini-frontend pause menu, window/fullscreen, Android ADPF performance hints, DualShock/Digital mappings and controller SVG, 10 savestate slots, two 128 KiB per-game memory cards, and default-built extras) |
| `apps/ps1emu-libretro` | Shared library wrapping `ps1emu-core` for libretro (`forge-libretro`) and the emuforge C API (`forge-c` v0.7) |
| `apps/ps1emu-lab` | Automated compatibility sweep runner on `forge-sweep` |
| `apps/ps1emu-wasm` | Standalone `wasm32-unknown-unknown` WebAssembly core on `forge-wasm` with zero host imports and `PS1G` WebGPU/WebGL2 hardware rendering (`ps1emu-gpu.mjs`) plus 1x CPU software fallback |
| `apps/ps1emu-dev` | Developer CLI: `info`, `disc-info`, `run-exe`, `boot-disc` (traces, frame/VRAM/WAV dumps, savestate replay), multi-threaded `sweep-compare`, and opt-in `--features firmware` BIOS boundary comparison via `forge-firmware` |
| `extras/ps1-*` | Default-built, off-by-default, zero-cost-when-off pure-Rust optional extras (`ps1-pgxp`, `ps1-truecolor`, `ps1-mdec-chroma`, `ps1-deinterlace`, `ps1-ram8m`, `ps1-texfilter`, `ps1-downsample`) plugged into `apps/ps1emu` behind Cargo features with zero core dependency on `extras/` |

## Time and the event horizon

- **Master CPU clock:** `33_868_800 Hz` (`44_100 * 768`), owned by `ps1-r3000::Cpu`.
- **GPU clock:** `53_693_175 Hz` (NTSC, 263 scanlines/frame, 3413 GPU cycles/scanline, approx. 2152.9 CPU cycles/scanline) or `53_203_425 Hz` (PAL, 314 scanlines/frame, 3406 GPU cycles/scanline).
- **SPU sample clock:** `44_100 Hz`, exactly one stereo sample every `768` CPU cycles.

To avoid per-instruction catch-up overhead across subsystems:

1. `System` maintains a single `next_event: u64` cycle horizon equal to the earliest scheduled event across GPU scanline/HBlank/VBlank transitions, Timer 0/1/2 target or overflow matches, CD-ROM command/sector responses, DMA transfers, SIO0 byte completions, and SPU batch boundaries.
2. `ps1-r3000::Cpu` runs tight instruction batches until `cycles >= bus.next_event()` or an unmasked interrupt fires. No peripheral is stepped on every CPU instruction.
3. Hot reads and writes to Main RAM (`0x0000_0000..0x001F_FFFF`, mirrored across KUSEG/KSEG0/KSEG1) and Scratchpad (`0x1F80_0000..0x1F80_03FF`) resolve directly in inline slice fastpaths without entering peripheral I/O dispatch.

## How parts talk

- **CPU <-> GTE (COP2):** `ps1_r3000::Bus` exposes inline COP2 register read/write and command hooks, which `ps1emu-core` forwards directly to `ps1_gte::Gte`.
- **CPU <-> Peripherals:** Memory-mapped I/O in `0x1F80_1000..0x1F80_1FFF` routes by address to Memory Control, SIO0, Interrupt Controller (`I_STAT`/`I_MASK`), DMA (channels 0 to 6 + `DPCR`/`DICR`), Timers 0 to 2, CD-ROM, GPU (`GP0`/`GP1`/`GPUREAD`/`GPUSTAT`), MDEC, and SPU.
- **Interrupts:** Each peripheral exposes edge-triggered IRQ requests to `ps1emu-core`, which latches bits 0..10 into `I_STAT`. `Bus::irq_pending()` is a single bitwise check `(i_stat & i_mask) != 0` feeding COP0 `Cause.IP2` (bit 10).
- **DMA:** `ps1emu-core` coordinates all 7 DMA channels (0: MDECin, 1: MDECout, 2: GPU, 3: CDROM, 4: SPU, 5: PIO, 6: OTC) directly between Main RAM and each subsystem's FIFO/word interface.

## What runs late

- **SPU audio generation** catches up lazily in batches (at scanline/frame boundaries or whenever the CPU reads/writes an SPU register or triggers SPU DMA), producing bit-identical 44.1 kHz samples without per-instruction stepping.
- **Root counter timers** compute elapsed ticks from the CPU cycle delta on register read/write and schedule their next target/overflow horizon into `next_event`.

## Pictures, sound and savestates

All core buffers (2 MiB Main RAM by default or 8 MiB with `ps1-ram8m`, 1 MiB VRAM, 512 KiB SPU RAM, frame output, audio output) are fixed-size allocations created once at reset so steady-state emulation performs zero heap allocations. Versioned savestates use `forge-state` under section tag `PS10` (version 3, backward-compatible with v1 and v2), serializing the full `System` (CPU, COP0, GTE, Main RAM, Scratchpad, GPU/VRAM, SPU/SPU RAM, MDEC, CD-ROM, DMA, timers, SIO0 controller state, and BIOS kernel state) while keeping persistent 128 KiB memory card data outside savestates. Front-end adapters (`forge-app`, `forge-libretro`, `forge-c`, `forge-wasm`, and `forge-sweep`) sit on top of `ps1emu-core` in `apps/`.
