# Performance

ps1emu does as little work as possible per frame while keeping **the exact same output to the last bit**. The entire console core (`crates/ps1-r3000`, `ps1-gte`, `ps1-gpu`, `ps1-spu`, `ps1-mdec`, `ps1-cdrom`, `ps1-bios`, `ps1emu-core`) is pure safe Rust (`#![forbid(unsafe_code)]`), deterministic, and portable across desktop, mobile, and WebAssembly (`wasm32-unknown-unknown` + `simd128`), with no game-specific detection or speed flags. On native hosts, two optional accelerator crates plug cleanly into the core: a cycle-exact x86_64 Unix R3000A dynamic recompiler (`crates/ps1-r3000-jit`) and a Vulkan 1.1 compute GPU backend (`crates/ps1-gpu-vk`). Both preserve bit-exact 1x output and are completely omitted from WebAssembly builds.

All derived caches (pre-decoded instruction lines, reverb work-area offset tables, and MDEC shifted scale tables) live outside `forge-state` serialization and rebuild automatically on `reset` and `load_state`, so savestate formats remain byte-for-byte compatible.

## What was optimized and why output is unchanged

### R3000A CPU and Bus (`ps1-r3000`, `ps1emu-core`)

| Change | Why output is bit-exact |
|---|---|
| **64-byte-aligned pre-decoded `ICache` (`DecodedInstr(u64)`)** | Mirrors the 4 KiB hardware instruction cache directly: entries are populated only on I-cache refills and isolated-cache data writes (`SR.IsC`), so RAM and DMA writes cannot desynchronize it. Non-trapping `$0`-destination ALU ops fold to `NOP` while preserving traps (`ADD`, `SUB`, `ADDI`) and `MFHI`/`MFLO` stalls. Rebuilt from cached raw words on `load_state`. |
| **Self-validating 4,096-line L2 decoded line cache + `flush_l1()`** | On an L1 I-cache miss or uncached KSEG1 fetch (`fetch_uncached_decoded`), fetches the exact same bus words in the exact same order and validates `l2.tag == base_addr` and per-word raw word equality before reusing pre-decoded instructions. BIOS `FlushCache` clears only L1 (`flush_l1()`), keeping the self-validating L2 warm across flushes. Any self-modifying code or DMA overwrite misses raw-word validation and re-decodes immediately with zero write-side tracking cost. |
| **Registerized `Cpu::run_until` with multi-line burst, KSEG1 fast path, and immediate MMIO IRQ refresh** | Keeps `pc`, `next_pc`, `cycles`, `limit`, packed `load_delay`, and `flags` (including `FLAG_NO_CU2`) in scalar locals without extra live registers (using a `0xFFFF_FFFF` sentinel for partial lines and KSEG1). Handles full L1 lines, partial L1 lines, and uncached KSEG1 fetches inside the same hot loop, and resolves `bus.irq_pending()` immediately inside `data_*_slow` and `try_bios_trap_slow` so MMIO accesses no longer force the following instruction through `fetch_slow` / `exec_one_cold`. Preserves exact `Cause.IP2`, GTE-at-IRQ quirk, and `LWL`/`LWR` load-delay merging. |
| **Bit-exact idle-loop and linear-counter wait fast-forwarding (`try_skip_idle_loop`)** | Short backward `BEQ`/`BNE` branches (`-128..=-4` bytes) carry an L1 candidate bit in unused bit 31 of `DecodedInstr` (cleared on non-idle compute loops so compute loops never re-enter). Supports two mathematically proven wait-loop classes up to `limit - 1`: (1) pure polling loops (0 stores, optional forward internal branches, plus KSEG1 self-spins) whose dry-run returns every register and load-delay slot to its exact starting state; and (2) single-word linear-counter wait loops (such as Sony PsyQ `VSync()`), proven via affine taint tracking over the executed trace to advance one RAM/scratchpad word by `+1` or `-1` per iteration while keeping every final register invariant and every branch outcome identical for `max_safe_skips` iterations. Stops before any timeout boundary, IRQ, or scanline event, and distinguishes 1-trip IRQ counter updates from compute loops via a 2nd-iteration stabilization check. |
| **Direct `Bus` RAM/Scratchpad/DMA slice paths + `events_dirty` BIOS view** | Exposes `ram_read*`/`ram_write*`/`scratchpad_read*`/`scratchpad_write*`/`fetch_line4` directly on `trait Bus` so `exec_decoded` avoids redundant address classification. Bulk slice transfers accelerate DMA2 (`CpuToVram`), DMA3 (CD-ROM), DMA4 (SPU), DMA6 (OTC), and BIOS `memcpy`/`memmove`/`memset`/`memcmp`/`memchr`/`bcopy`/`bzero`/`bcmp`. `BusHostView::events_dirty` skips redundant `recompute_next_event()` on BIOS traps that touch no scheduled devices, and `deliver_event` avoids heap allocations. |

### GPU Rasterizer and Display Readout (`ps1-gpu`, `apps/ps1emu`)

| Change | Why output is bit-exact |
|---|---|
| **`i32` triangle edge math, single-reciprocal setup, and table-driven span clipping** | Vertex span culling (`|dx| >= 1024 || |dy| >= 512`) bounds all edge values within `|e| <= 1_045_506` (`i32`). One-time triangle setup computes a single 63-bit reciprocal `inv_area = (1u64 << 63).div_ceil(area)` (`div_by_area_exact`) replacing up to 15 `i64` divisions per triangle, and `TriEdges::span()` uses a static 512-entry `INV_EDGE_512` reciprocal table for zero divisions per scanline while matching exact integer ceil/floor bounds. |
| **Const-generic inner loops, demotions, SIMD Gouraud chunking, and 4bpp/8bpp fast paths** | Demotes constant-color Gouraud triangles to flat (`const_rgb`) and 4bpp semi-transparent triangles with no CLUT bit-15 entries to opaque. Unrolls 4-pixel chunks on disjoint half-VRAM slices (`tex_half`/`dst_half`) for all-opaque 4bpp Gouraud triangles, chunks opaque Gouraud triangles into 4-lane `[i32; 4]` SIMD-friendly loops, caches 8bpp 256-entry CLUTs on the stack for large triangles, and unpacks 4 pixels per halfword in `draw_rect_4bpp_semi_span`. |
| **Zero-copy `Game::present` and packed `u32` `rgb555_to_rgba` readout** | Replaces the 128 KiB static `RGB555_TO_RGBA` lookup table with packed `u32` shift/or bit expansion (`(c << 3) | (c >> 2)`, exhaustively verified across all 65,536 `u16` inputs), shrinking `.rodata` and Wasm binary size while avoiding gather misses. `Gpu::read_display_rgba_into` writes directly into `screen.pixels(w, h)` when post-processing is off, eliminating a per-frame RGBA copy. |

### SPU Audio Mixer (`ps1-spu`)

| Change | Why output is bit-exact |
|---|---|
| **Branchless Gaussian interpolation and contiguous sample window** | Merges `prev_tail` (3 samples) and `decoded` (28 samples) into `[i16; 31]` with pre-packed `GAUSS_QUAD: [[i16; 4]; 256]`, eliminating per-tap branches and bounds checks while keeping identical `forge-state` bytes. |
| **Exact chunk reachability, filter-1 ADPCM fast path, and bulk DMA** | Uses exact per-voice block reachability, repeat-address loop-flag verification, and chunk-level IRQ9 reachability so the 128-sample voice-outer chunk loop stays active even when IRQ9 is armed or unused voices carry `repeat_addr == 0`. Adds a dedicated filter-1 ADPCM decode path, removes redundant clamps, and exposes bulk `write_dma_bytes`/`read_dma_bytes`/`push_cd_audio_slice` helpers. |

### GTE, MDEC, CD-ROM, and Build Profile (`ps1-gte`, `ps1-mdec`, `ps1-cdrom`, `Cargo.toml`)

| Change | Why output is bit-exact |
|---|---|
| **Monomorphized GTE hot paths, branchless clamps, and direct FIFO writes** | Specializes `RTPT`, `RTPS`, `MVMVA`, `NCDT`, `NCCT`, `NCDS`, and `NCCS` on `(SF, LM)` with rare combinations moved to `#[cold] #[inline(never)]` helpers so hot paths stay compact. Uses branchless clamps (`clamp`) to avoid mispredictions on negative 3D lighting dot products, writes `sz`/`sxy`/`rgb` directly without 3x FIFO shifts, eliminates dead vertex 0/1 writes, combines `tx` safety checks into `tx3_all_safe`, accumulates `flag` in a local `u32`, and borrows matrices in `MVMVA`. |
| **Symmetric butterfly MDEC IDCT and uniform DC fast path** | Caches `scale_symmetric` and `scale_row0_uniform` when the 64-word `scale_table` is uploaded, enabling a 2-multiply uniform DC-only IDCT and a 4-lane even/odd symmetric butterfly IDCT (50% fewer MACs) that produces bit-identical sums. |
| **Unity-ATV, mono, and 32-lane XA-ADPCM resampling + bulk CD DMA** | Fast-paths unity ATV `[0x80, 0, 0x80, 0]` mixing, skips duplicate right-channel filtering on mono XA sectors, uses a 32-lane zero-padded zigzag FIR kernel, and adds bulk `read_dma_slice`. |
| **Release profile `lto = "thin"` + `codegen-units = 1`** | Enables full intra-crate IPO across the hot CPU/GPU/SPU modules while keeping fast build times. |

### Native fast paths (`ps1-r3000-jit`, `ps1-gpu-vk`, native builds only)

| Change | Why output is bit-exact |
|---|---|
| **Cycle-exact native x86_64 R3000A JIT (`ps1-r3000-jit`)** | Compiles `KUSEG`/`KSEG0` Main RAM basic blocks via `forge-jit-memory` while preserving exact MIPS load-delay slots (including `LWL`/`LWR` merging and delay-slot cancellations), branch delay slots, 4 KiB L1 instruction cache refill penalties, `MULT`/`DIV` stalls, COP0 exceptions, and GTE latencies. Unmapped, isolated-cache, and exception edge cases step cleanly through `ps1-r3000::Cpu`. |
| **2-level SMC tracking + fine-grained `BusState` dirty ranges** | Maintains a 4 KiB L1 bitmap of 64-byte code lines inline in `JitContext` (tested on every RAM store) backed by an exact 64 KiB 4-byte instruction word bitmap checked in `ColdStub::SmcHit`. Data writes sharing a 4 KiB page or 64-byte line with compiled code (common in engines such as *Crash Bandicoot*) resume immediately with zero invalidations or JIT exits, while true instruction overwrites invalidate the exact affected block. `BusState` records up to 16 exact `(start, len)` DMA/BIOS dirty ranges before falling back to 4 KiB pages. |
| **Inline x86_64 L1 I-cache refill, in-JIT load-delay helper, and coalesced cycles** | `ColdStub::ICacheMiss` refills exact 4-word L1 cache lines directly in x86_64 and marks a per-line `decoded_dirty` bit so `ps1-r3000::ICache::sync_line_if_dirty` only decodes lines actually executed by the interpreter on fallback. Adds an in-JIT `jit_step_load_delay` helper for consecutive branch-delay loads, coalesces `pending_cycles` across straight-line ALU/branch ops, emits direct relative self-loop back-edges, fast-forwards mathematically proven pure-polling self-loops up to `limit - 1`, and defers `CodeMemory::reset()` safely outside native execution. |
| **Vulkan 1.1 graphics + compute GPU backend (`ps1-gpu-vk`)** | Implements the exact 1x PlayStation GPU pipeline in SPIR-V compute shaders (matching `ps1-gpu`'s 1024x512 VRAM, half-space fill rule, dithering, mask bits, and 4 semi-transparency modes) and uses a native Vulkan hardware graphics pipeline (`raster_hw.vert` + `raster_hw.frag`) for 2x-9x upscaled (including odd multipliers 3x 720p, 5x 1080p, 6x 1440p, 9x 4K) and 24-bit True Color frames into an `R8G8B8A8_UNORM` color attachment + depth/stencil attachment (with automatic fallback to `raster_hi.comp` on compute-only devices). Uses coalesced draw runs, 64x16 `TileMask` hazard tracking, exact-rect dirty tracking + sub-rect `vkCmdCopyImage` for 15bpp render-to-texture effects (avoiding redundant full-VRAM RTT copies across scanline-strip effects such as *Metal Gear Solid*'s water/ripple shader), 2-frame async submission, ReBAR host-upload buffers, hardware `dFdx`/`dFdy` anisotropy, GPU compute passes for 480i Bob/Weave/3-field Adaptive deinterlacing (`deinterlace.comp`), FXAA (`fxaa.comp`), SSAA, and fixed-point NTSC/Composite/S-Video/RGB/Color Bleed filtering (`ntsc.comp`), and Unix zero-copy `Screen::share` presentation across all video settings (including zero-copy overscan cropping). |
| **PGXP `Memory` and `Memory + CPU` tracking inside `ps1-r3000-jit`, DMA2, and `ps1-pgxp`** | Maintains a 32-bit `gpr_valid_mask` (`JitContext::pgxp_mask`, refreshed via direct `pgxp_mask_ptr` without a second vtable dispatch) plus a 1-bit-per-word Main RAM shadow-validity bitmap (`PgxpState::ram_valid_bitmap`, 64 KiB for 2 MiB RAM / 256 KiB for 8 MiB RAM) tested inline with `bt [pgxp_ram_bitmap_ptr], word_idx`. Moves all PGXP FFI calls to out-of-line `ColdStub::Pgxp` stubs, tracks provably clean GPRs intra-block (`PgxpBlockTrack`) to elide redundant guards and fold clean-source ALU ops, filters `MTC2`/`LWC2`/`SWC2` to tracked GTE `SXY`/`SZ` registers and fuses `MFC2`/`SWC2` FFI calls, filters `jit_step_load_delay` per-register against `pgxp_mask` to avoid interpreter exits, routes DMA2 `CpuToVram` uploads and shadow-free OT packets through bulk `write_gp0_bytes`, and guards `PgxpState` RAM shadow reads/writes/invalidations and clean-source GPR ops with the bitmaps while keeping 100% bit-exact interpreter parity. |

On Android and macOS the window, or a front end, shows the Vulkan backend's picture from the GPU's
memory (`forge-gpu-picture`), so it does not go through the CPU. On Android, `forge-app` reports the
work of each frame to the system's performance hints, which choose the cores and their speed, and no
thread is bound to a core. What these gain was not measured.

## Measured results

Measured on **2026-12-13** on an **AMD Ryzen 9 5950X** (16 cores / 32 threads, Linux x86_64) using release builds of `ps1emu-dev` (`cargo build --release -p ps1emu-dev`). Round 1 compared `16ea653` to `f2d1344`; Round 2 compared `41500d2` (post-Round-1 `main`) to `4867e7e` / `1c5d661`.

### Active 3D in-game gameplay (savestate, headless single-threaded)

Sustained 3D gameplay spends far less time in VSync wait loops than boot-from-reset runs, so this is the most representative measure of real in-game CPU load (measured from an in-game N. Sanity Beach 512x240 savestate in *Crash Bandicoot (USA)*, 1,200 frames):

| Workload (`Crash Bandicoot`, 512x240, 1,200f) | Round-1 (`41500d2`) | Round-2 (`1c5d661`) | Speedup vs Round-1 | `cycles:u` delta | `instructions:u` delta |
|---|---:|---:|---:|---:|---:|
| Stationary (N. Sanity Beach) | 597.3 fps | **717.6 fps** | **1.20x** | -16.5% | -28.6% |
| Active movement (Up + Jump/Spin) | 613.8 fps | **777.4 fps** | **1.27x** | -20.7% | -30.8% |

On sustained 3D gameplay, ~49% of pure-interpreter core time is `Cpu::run_until` (interpreter dispatch) and ~31% is software textured triangle rasterization (`draw_triangle_tex_unmasked` + `draw_triangle`). Real-time desktop play at 60 fps also includes OpenGL presentation, audio output, and frame pacing on top of core emulation.

### Native fast paths: x86_64 R3000A JIT + Vulkan 1.1 GPU (`ps1emu-dev` + `perf stat`)

Measured on **2026-12-13** on the same **AMD Ryzen 9 5950X** (Linux x86_64, release build of `ps1emu-dev` at commit `2f6be3b`), comparing all four combinations on the active 3D *Crash Bandicoot (USA)* N. Sanity Beach `slot0.state` savestate (1,200 frames, `--press 60:1140:up --press 200:30:cross`):

| Mode (`Crash Bandicoot`, N. Sanity Beach, 1,200f) | CPU task-clock | `cycles:u` | `instructions:u` | Headless FPS | Parity vs Interp+CPU |
|---|---:|---:|---:|---:|---|
| Interpreter + CPU GPU | 1,646 ms | 7,990M | 25,830M | 738.6 fps | baseline |
| Interpreter + Vulkan 1x | 1,318 ms (-19.9%) | 6,060M (-24.2%) | 20,256M (-21.6%) | 691.8 fps | 100% byte-for-byte PPM & WAV |
| JIT + CPU GPU | 1,156 ms (-29.8%) | 5,564M (-30.4%) | 15,290M (-40.8%) | **1,050.8 fps** | 100% byte-for-byte PPM & WAV |
| **JIT + Vulkan 1x** | **939 ms (-43.0%)** | **4,108M (-48.6%)** | **9,756M (-62.2%)** | **922.6 fps** | **100% byte-for-byte PPM & WAV** |

Note: headless `ps1emu-dev --gpu vulkan` waits on a per-frame Vulkan fence (0.662 CPU utilization), so its wall-clock FPS is lower than JIT+CPU GPU even though host CPU time drops from 1,156 ms to 939 ms (~4.7% of one Ryzen 5950X core at 60 fps). In the windowed `ps1emu` app with Unix zero-copy `Screen::share`, GPU compute and presentation overlap cleanly.

Additional 1,800-frame real-game verification runs (all 100% byte-for-byte identical on final screen PPM, full WAV audio, and final CPU/hardware state, with `smc=0`):

| Disc (1,800 frames, `boot-disc`) | Interp + CPU GPU | JIT + Vulkan 1x | Speedup | Parity (`cmp -s` PPM & WAV) |
|---|---:|---:|---:|---|
| *Tekken 3 (USA).zip* | 942.4 fps | **1,130.6 fps** | **1.20x** | 100% byte-for-byte identical |
| *Spyro the Dragon (USA).chd* | 936.4 fps | **1,021.7 fps** | **1.09x** | 100% byte-for-byte identical |
| *Chrono Cross (USA) (disc 1).chd* | 767.4 fps | **1,178.3 fps** | **1.54x** | 100% byte-for-byte identical |

### Single-threaded boot-from-reset (`ps1emu-dev boot-disc` + `perf stat`)

Note: `boot-disc` runs 40 to 60 seconds starting from console reset, which includes boot logos, loading screens, menus, and VSync-idle frames. Idle-loop fast-forwarding produces large speedups on wait-heavy boot/menu stretches (over 1,000 fps headless), which do not reflect sustained full-load 3D gameplay; heavy streaming/3D runs like *Tekken 3*, *Metal Gear Solid*, *Tobal 2*, and *Chrono Cross* (545 to 772 fps) and the in-game savestate table above are closer to sustained gameplay load.

Reproduce command (replace `<disc>` and `--frames`):

```sh
perf stat -e cycles:u,instructions:u ./target/release/ps1emu-dev boot-disc <disc> \
  --frames 3600 \
  --press 600:15:start --press 900:15:cross --press 1200:15:cross \
  --press 1500:15:cross --press 1800:15:start --press 2100:15:cross
```

| Workload | Frames | Original (`16ea653`) | Round-1 (`41500d2`) | Round-2 (`4867e7e`) | Round-2 vs Round-1 | `cycles:u` vs Round-1 | `instructions:u` vs Round-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Tekken 3* (368x480i 3D fighter, `.zip`) | 3600 | 237.8 fps | 521.7 fps | **545.4 fps** | **1.05x** | -4.4% | -5.7% |
| *Metal Gear Solid* (`.chd`) | 2400 | - | 574.1 fps | **587.0 fps** | **1.02x** | -2.4% | -6.7% |
| *Tobal 2* (512x484i 3D fighter, `.zip`) | 3600 | 245.2 fps | 593.4 fps | **723.3 fps** | **1.22x** | -14.7% | -20.7% |
| *Chrono Cross* (640x432, `.chd`) | 2400 | 304.6 fps | 648.3 fps | **772.2 fps** | **1.19x** | -16.8% | -24.6% |
| *Spyro the Dragon* (3D platformer, `.chd`) | 3600 | 287.4 fps | 638.0 fps | **866.7 fps** | **1.36x** | -26.3% | -35.1% |
| *Crash Bandicoot: Warped* (3D, `.chd`) | 2400 | 323.2 fps | 696.3 fps | **1,124.4 fps** | **1.61x** | -38.2% | -45.2% |
| *Bloody Roar II* (boot/attract, `.zip`) | 2400 | 255.9 fps | 776.9 fps | **1,573.9 fps** | **2.03x** | -38.2% | -51.7% |
| *Castlevania: Symphony of the Night* (boot/intro, `.chd`) | 2400 | 337.0 fps | 763.1 fps | **1,669.5 fps** | **2.19x** | -54.3% | -58.2% |
| *Gran Turismo 2* (boot/intro, `.chd`) | 2400 | - | 843.3 fps | **2,382.1 fps** | **2.82x** | -64.8% | -71.8% |

Note: `.zip` and `.chd` streaming titles include disc decompression (`miniz_oxide` accounts for 16% to 19% of total CPU time on *Tekken 3* and *Metal Gear Solid*).

### Multi-threaded 145-disc library sweep (16 threads, 2400 frames per disc)

Reproduce command:

```sh
./target/release/ps1emu-dev sweep-compare /path/to/discs --threads 16 --frames 2400
```

| Metric (145 discs, 348,000 frames) | Original (`16ea653`) | Round-1 (`41500d2`) | Round-2 (`4867e7e`) | Round-2 vs Round-1 (vs Original) |
|---|---:|---:|---:|---:|
| Total wall time (incl. disc I/O & decompression) | 88.6 s | 49.2 s | **31.9 s** | **1.54x** (**2.77x**) |
| Total emulation CPU time (`sum(2400 / fps)`) | 1,192.8 s | 617.7 s | **344.2 s** | **1.79x / -44.3%** (**3.47x / -71.1%**) |
| Mean FPS across 145 discs (16 threads) | 299.0 fps | 587.6 fps | **1,362.2 fps** | **2.32x** (**4.56x**) |
| Median FPS across 145 discs (16 threads) | 303.0 fps | 599.0 fps | **1,134.0 fps** | **1.89x** (**3.74x**) |
| P10 / P90 FPS | 239 / 352 fps | 442 / 696 fps | **529 / 2,623 fps** | **1.20x / 3.77x** |
| Min / Max FPS | 192 / 413 fps | 311 / 870 fps | **467 / 3,563 fps** | **1.50x / 4.10x** |
| Telemetry parity across all 145 discs | 145 / 145 | 145 / 145 | **145 / 145 exact** | **0 mismatches (0 regressions, min +14%)** |

As with single-threaded `boot-disc`, the high P90/max sweep numbers reflect boot/loading/menu VSync wait skipping; the P10/min figures (467 to 529 fps at 16 threads) reflect heavy streaming and active 3D workloads.

### WebAssembly (`apps/ps1emu-wasm`)

Verified with `forge/release/build-wasm.sh` (`wasm32-unknown-unknown`, `-C target-feature=+simd128`, `opt-level=3`, fat LTO, `codegen-units=1`, `panic=abort`, strip, and Node instantiation smoke test):

- Output: `ps1emu.wasm` (`1195.8 KiB` raw, `433 KiB` zipped, down 20.7 KiB from Round-1 after removing the 128 KiB `RGB555_TO_RGBA` LUT), **0 host imports**, 15 settings, 16 buttons.

## How equivalence was proved

1. **Per-frame video hashes and WAV audio parity:** On 9 diverse discs (*Bloody Roar II*, *Tobal 2*, *Castlevania: Symphony of the Night*, *Spyro the Dragon*, *Crash Bandicoot: Warped*, *Tekken 3*, *Chrono Cross*, *Gran Turismo 2*, and *Metal Gear Solid*; 25,200 frames total), `boot-disc --trace-frames --dump-wav` produced zero diff on every frame's display hash/PC/IRQ trace and byte-for-byte identical PCM WAV audio after every single commit.
2. **145-disc library parity:** All 145 discs in the 16-thread `sweep-compare` run matched baseline `41500d2` (and original `16ea653`) on every reported metric (`nb`, `uq`, `tu`, `ta`, `si`, `aud`, `flt`, `to`, `pc`, and health status).
3. **Native JIT and Vulkan 1x parity:**
   - All 4 integration parity tests in `crates/ps1-r3000-jit/tests/parity.rs` verify full register, COP0, I-cache, RAM, GTE, timer IRQ, SMC/DMA invalidation, and savestate roundtrip equality against `ps1-r3000::Cpu`.
   - On 4 real PlayStation games (*Crash Bandicoot*, *Tekken 3*, *Spyro the Dragon*, and *Chrono Cross*), `ps1emu-dev --cpu jit --gpu vulkan --scale 1` matched `--cpu interp --gpu cpu` byte-for-byte (`cmp -s`) on both final screen PPM and full 44.1 kHz WAV audio as well as final `pc`, `sp`, `sr`, `istat`, `imask`, `non_black`, `vram_nz`, and `audio_last_frame`.
4. **Hardware and randomized reference unit tests:**
   - All 55,000 `SingleStepTests/r3000` hardware instruction tests plus unit tests for `run_until` vs `step`, idle-loop and linear-counter fast-forwarding (including mid-wait IRQ counter updates and exact timeout triggers), L2 self-modifying-code validation, intra-line misalignment/control exits, GTE-at-IRQ quirk, and `ICache` savestate reload.
   - Exhaustive and randomized verbatim-reference equivalence tests in `ps1-gpu` (span math, 1,000+ randomized triangles/rects, all 65,536 RGB555 values, all `32 x 256 x 8` modulation/dither inputs), `ps1-spu` (voices, ADPCM, noise, chained PMON, reverb, capture, IRQ9, randomized fuzzing), `ps1-gte` (all 22 commands, all 256 `MVMVA` variants, all 65,536 `UNR` divide inputs, all 20 `FLAG` bits), `ps1-mdec` (all 4 output depths, symmetric/DC IDCT, tables, mid-stream savestates), and `ps1-cdrom` (sector pool cycling, XA-ADPCM modes, and legacy `forge-state` wire-format parity).

## What was tried and left out

| Idea | Result |
|---|---|
| Unconditional branchless `regs[0] = 0` writeback in `Cpu::exec_decoded` | Regressed all three CPU microbenchmarks by 6% to 10% due to store-buffer pressure on `$0`; left out in favor of folding `$0`-destination ALU ops to `NOP` at decode time. |
| Removing `#[cold]` from `ICache::refill_decoded` | Regressed `instructions:u` by +0.6% to +0.9% across 4/5 titles because LLVM stopped prioritizing the L1 hit path in `Cpu::run_until`; kept `#[cold]`. |
| Adding extra live state (`line_valid` or `max_words`) to `Cpu::run_until` inner loop | Exhausted x86_64 GPRs, adding +955M branches or +1.5B to +2.3B instructions from stack spills; replaced with a zero-extra-register `0xFFFF_FFFF` sentinel in `line_base_pc`. |
| Deferring `next_scanline_cycle` or skipping `Timers::catch_up` in `on_hblank` | Caused 1-instruction PC drifts on `chrono_cross`, `bloody_roar2`, and `mgs` because `BusState::on_bios_trap` observes `self.current_cycle` updated at scanline events; kept exact scanline event cadence and skipped wait cycles inside each scanline instead. |
| Unguarded `try_skip_idle_loop` across all 7 branch opcodes | Added +1.3B to +2.6B instructions on compute loops; replaced with L1 candidate bit clearing on `BEQ`/`BNE` plus `last_non_idle_br_pc` for single-line loops. |
| `lto = "fat"` + `codegen-units = 1` in `[profile.release]` | Flat total cycles (-0.3%) vs `lto = "thin"` + `codegen-units = 4` while increasing retired instructions (+1.5%) and link time (18.6s); `lto = "thin"` + `codegen-units = 1` beat both (-1.5% cycles, 10.8s build). |
