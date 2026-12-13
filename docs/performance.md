# Performance

ps1emu does as little work as possible per frame while keeping **the exact same output to the last bit**. Every optimization is pure safe Rust (`#![forbid(unsafe_code)]`), deterministic, portable across desktop, mobile, and WebAssembly (`wasm32-unknown-unknown` + `simd128`), and uses the single standard build with no game-specific detection or speed flags.

All derived caches (pre-decoded instruction lines, reverb work-area offset tables, and MDEC shifted scale tables) live outside `forge-state` serialization and rebuild automatically on `reset` and `load_state`, so savestate formats remain byte-for-byte compatible.

## What was optimized and why output is unchanged

### R3000A CPU and Bus (`ps1-r3000`, `ps1emu-core`)

| Change | Why output is bit-exact |
|---|---|
| **64-byte-aligned pre-decoded `ICache` (`DecodedInstr(u64)`)** | Mirrors the 4 KiB hardware instruction cache directly: entries are populated only on I-cache refills and isolated-cache data writes (`SR.IsC`), so RAM and DMA writes cannot desynchronize it. Non-trapping `$0`-destination ALU ops fold to `NOP` while preserving traps (`ADD`, `SUB`, `ADDI`) and `MFHI`/`MFLO` stalls. Rebuilt from cached raw words on `load_state`. |
| **Self-validating 4,096-line L2 decoded line cache** | On an L1 I-cache miss, `refill_decoded` fetches the exact same bus words in the exact same order and validates `l2.tag == base_addr` and per-word raw word equality before copying pre-decoded instructions. Any self-modifying code or DMA overwrite misses raw-word validation and re-decodes immediately with zero write-side tracking cost. |
| **Registerized `Cpu::run_until` with intra-line fast burst and lazy IRQ/event refresh** | Keeps `pc`, `next_pc`, `cycles`, `limit`, packed `load_delay`, and `flags` in scalar locals. Stays inside a full valid 4-word L1 cache line (`((pc ^ line_base_pc) & !0xC) == 0`) while kernel-mode, cacheable, non-isolated, and non-IRQ-dirty. Refreshes `limit` and sets `FLAG_IRQ_DIRTY` on every MMIO access (`phys >= 0x1F80_1000`), `MTC0`, `RFE`, `0xFFFE_0130`, exception, or BIOS trap. Preserves exact `Cause.IP2`, GTE-at-IRQ quirk, and `LWL`/`LWR` load-delay merging. |
| **Split `BusState` RAM/Scratchpad fast paths + HBlank timer catch-up** | Only Main RAM (`phys < 0x0080_0000`) and Scratchpad (`0x1F80_0000..0x1F80_0400`) inline into the CPU loop; BIOS ROM (`watch_bios_reads`), SIO0, CD-ROM, SPU, and IO ports move into `#[cold] #[inline(never)]` helpers. `Timers::on_hblank` avoids a redundant second `catch_up` on every scanline. |

### GPU Rasterizer and Display Readout (`ps1-gpu`)

| Change | Why output is bit-exact |
|---|---|
| **`i32` triangle edge math and exact scanline span clipping** | Vertex span culling (`|dx| >= 1024 || |dy| >= 512`) runs before edge evaluation, bounding all edge values within `|e| <= 1_045_506` (`i32`). Top-left tie-breaker biases bake into row edge values after one-time `i64` gradient setup; integer ceil/floor division computes the exact inclusive `[d_start..=d_end]` span per scanline and steps attributes with identical wrapping `i32` arithmetic. |
| **Const-generic inner loops, clamp/dither LUTs, and CLUT/rect LUTs** | Dispatches triangles and rectangles once per primitive across `DEPTH`, `GOURAUD`, `DITHER`, `SEMI_TRANS`, `HAS_TEXWIN`, and `MODE`. Static `DITHER_CLAMP5_{R,G,B}` and `MOD_CLAMP5_{R,G,B}` tables replace per-pixel `.min(255)`/`.clamp(0, 255)`/shift/pack (exhaustively verified across all `32 x 256 x 8` inputs). Monotone span-endpoint checks skip redundant Gouraud clamps when both endpoints lie in `0..=255`. Non-overlapping 4bpp flat triangles precompute 16-entry or 8x16 Bayer pixel LUTs; 4bpp/8bpp rectangles hoist `tv`, split disjoint VRAM slices, cache CLUT/modulated LUTs, and unpack 4 or 2 pixels per halfword. Opaque unmasked draws skip background VRAM reads. |
| **LUT-based `read_display_rgba` / `read_display_rgb24` and GP0 fills/blits** | Uses a 32,768-entry `RGB555_TO_RGBA` lookup table (exhaustively checked for all 65,536 `u16` values) with contiguous non-wrapping and 2-slice wrapping scanline paths, chunked 24-bit readout, slice `.fill()` for `GP0(02h)`, and `copy_within` for non-overlapping `GP0(80h)` VRAM blits. |

### SPU Audio Mixer (`ps1-spu`)

| Change | Why output is bit-exact |
|---|---|
| **Branchless Gaussian interpolation and contiguous sample window** | Merges `prev_tail` (3 samples) and `decoded` (28 samples) into `[i16; 31]` with pre-packed `GAUSS_QUAD: [[i16; 4]; 256]`, eliminating per-tap branches and bounds checks while keeping identical `forge-state` bytes. |
| **Cached reverb offsets, silent-voice culling, and RAM-safe 128-sample chunking** | Caches pre-reduced `rem_euclid` offsets in `ReverbCache`, deduplicates repeated `same`/`diff` reads, and skips dead reverb RAM work only when writes are off, reverb output volumes are zero, and IRQ9 is unarmed. Hoists batch invariants in `catch_up`, skips silent static voices, accelerates zero-block and filter-0 ADPCM decode, and runs a 128-sample voice-outer chunk loop only when IRQ9 is unarmed and all active voice address spans stay clear of capture (`0x0000..0x0FFF`) and active reverb RAM. |

### GTE, MDEC, CD-ROM, and Apps (`ps1-gte`, `ps1-mdec`, `ps1-cdrom`, `apps/*`)

| Change | Why output is bit-exact |
|---|---|
| **Sparse `i32` MDEC IDCT, hoisted 2x2 chroma, and batched FIFO output** | Tracks a 64-bit non-zero AC mask (`rle_nz_mask`) and cached shifted `scale_table` rows to skip zero columns/rows while preserving the uploaded `scale_table` math exactly; hoists BT.601 chroma deltas once per 2x2 luma quad and packs words directly into `out_fifo`. |
| **Tightened GTE MAC/clamp/UNR helpers** | Removes mathematically impossible 44-bit overflow checks on zero-translation ops, adds a single-compare safe-`tx` path with a `#[cold]` checked fallback, factors `NCLIP` to 3 multiplies, narrows `unr_divide` intermediates to `u32` (exhaustively verified across all 65,536 `sz3` values), and monomorphizes `sf`/`lm` helpers. |
| **Zero-allocation CD-ROM responses/sectors and app frame buffers** | Replaces per-command/sector `Vec<u8>` allocations with inline `Copy` `QueuedResponse` and a fixed 16-slot `Box<[[u8; 2352]; 16]>` sector pool with manual `forge-state` wire-format compatibility, optimizes XA-ADPCM 29-tap zigzag resampling, and removes redundant overscan/RGB copies in `apps/ps1emu` and `apps/ps1emu-lab`. |

## Measured results

Measured on **2026-12-13** on an **AMD Ryzen 9 5950X** (16 cores / 32 threads, Linux x86_64), comparing baseline commit `16ea653` against optimized commit `f2d1344` using release builds of `ps1emu-dev` (`cargo build --release -p ps1emu-dev`).

### Single-threaded headless (`ps1emu-dev boot-disc` + `perf stat`)

Reproduce command (replace `<disc>` and `--frames`):

```sh
perf stat -e cycles:u,instructions:u ./target/release/ps1emu-dev boot-disc <disc> \
  --frames 3600 \
  --press 600:15:start --press 900:15:cross --press 1200:15:cross \
  --press 1500:15:cross --press 1800:15:start --press 2100:15:cross
```

| Workload | Frames | Baseline FPS | Optimized FPS | Speedup | `cycles:u` delta | `instructions:u` delta |
|---|---:|---:|---:|---:|---:|---:|
| *Bloody Roar II* (3D fighter, `.zip`) | 2400 | 255.9 | **723.5** | **2.83x** | -58.1% | -60.7% |
| *Tobal 2* (512x484i 3D fighter, `.zip`) | 3600 | 245.2 | **574.8** | **2.34x** | -51.8% | -55.1% |
| *Castlevania: Symphony of the Night* (`.chd`) | 2400 | 337.0 | **711.3** | **2.11x** | -52.7% | -52.6% |
| *Spyro the Dragon* (3D platformer, `.chd`) | 3600 | 287.4 | **604.1** | **2.10x** | -52.1% | -53.1% |
| *Crash Bandicoot: Warped* (3D, `.chd`) | 2400 | 323.2 | **671.4** | **2.08x** | -51.5% | -49.4% |
| *Tekken 3* (368x480i 3D fighter, `.zip`) | 3600 | 237.8 | **485.4** | **2.04x** | -45.8% | -50.0% |
| *Chrono Cross* (640x432, `.chd`) | 2400 | 304.6 | **611.3** | **2.01x** | -49.7% | -51.6% |

Note: `.zip` titles include one-time deflate decompression inside the `cycles:u`/`instructions:u` totals; pure emulation gains are slightly higher than the process-wide `cycles:u` percentage.

### Multi-threaded 145-disc library sweep (16 threads, 2400 frames per disc)

Reproduce command:

```sh
./target/release/ps1emu-dev sweep-compare /path/to/discs --threads 16 --frames 2400
```

| Metric (145 discs, 348,000 frames) | Baseline (`16ea653`) | Optimized (`f2d1344`) | Change |
|---|---:|---:|---:|
| Total wall time (incl. disc I/O & decompression) | 88.6 s | **47.5 s** | **1.87x faster (-46.4%)** |
| Total emulation CPU time (`sum(2400 / fps)`) | 1,192.8 s | **589.9 s** | **2.02x faster (-50.5% CPU)** |
| Mean FPS across 145 discs (16 threads) | 299.0 fps | **614.6 fps** | **2.06x** |
| Median FPS across 145 discs (16 threads) | 303.0 fps | **631.0 fps** | **2.08x** |
| P10 / P90 FPS | 239 / 352 fps | **454 / 734 fps** | **1.90x / 2.09x** |
| Min / Max FPS | 192 / 413 fps | **326 / 897 fps** | **1.70x / 2.17x** |
| Telemetry parity across all 145 discs | 145 / 145 | **145 / 145 exact** | **0 mismatches** |

### WebAssembly (`apps/ps1emu-wasm`)

Verified with `forge/release/build-wasm.sh` (`wasm32-unknown-unknown`, `-C target-feature=+simd128`, `opt-level=3`, fat LTO, `codegen-units=1`, `panic=abort`, strip, and Node instantiation smoke test):

- Output: `ps1emu.wasm` (`1216.5 KiB` raw, `439 KiB` zipped), **0 host imports**, 15 settings, 16 buttons.

## How equivalence was proved

1. **Per-frame video hashes and WAV audio parity:** On 8 diverse discs (*Crash Bandicoot: Warped*, *Castlevania: Symphony of the Night*, *Chrono Cross*, *Gran Turismo 2*, *Metal Gear Solid*, *Tekken 3*, *Tobal 2*, and *Spyro the Dragon*; 22,800 frames total), `boot-disc --trace-frames --dump-wav` produced zero diff on every frame's display hash/PC/IRQ trace and byte-for-byte identical PCM WAV audio after every single commit.
2. **145-disc library parity:** All 145 discs in the 16-thread `sweep-compare` run matched baseline `16ea653` on every reported metric (`nb`, `uq`, `tu`, `ta`, `si`, `aud`, `flt`, `to`, `pc`, and health status).
3. **Hardware and randomized reference unit tests:**
   - All 55,000 `SingleStepTests/r3000` hardware instruction tests plus unit tests for `run_until` vs `step`, L2 self-modifying-code validation, intra-line misalignment/control exits, GTE-at-IRQ quirk, and `ICache` savestate reload.
   - Exhaustive and randomized verbatim-reference equivalence tests in `ps1-gpu` (span math, 1,000+ randomized triangles/rects, all 65,536 RGB555 values, all `32 x 256 x 8` modulation/dither inputs), `ps1-spu` (voices, ADPCM, noise, chained PMON, reverb, capture, IRQ9, randomized fuzzing), `ps1-gte` (all 22 commands, all 256 `MVMVA` variants, all 65,536 `UNR` divide inputs, all 20 `FLAG` bits), `ps1-mdec` (all 4 output depths, tables, mid-stream savestates), and `ps1-cdrom` (sector pool cycling, XA-ADPCM modes, and legacy `forge-state` wire-format parity).

## What was tried and left out

| Idea | Result |
|---|---|
| Unconditional branchless `regs[0] = 0` writeback in `Cpu::exec_decoded` | Regressed all three CPU microbenchmarks by 6% to 10% due to store-buffer pressure on `$0`; left out in favor of folding `$0`-destination ALU ops to `NOP` at decode time. |
