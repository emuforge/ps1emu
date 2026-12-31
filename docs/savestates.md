# Savestates

ps1emu supports bit-exact full-machine savestates between frames across the portable interpreter,
native `ps1-r3000-jit`, exact 1x software GPU, Vulkan 1.1 hardware graphics/compute GPU backend,
and WebAssembly (`PS1G` WebGPU/WebGL2 or software), exposed through `System::save_state` and
`System::load_state` (`crates/ps1emu-core/src/lib.rs`). The standalone app provides ten slots per
game (`F2` save, `F4` load, `F6`/`F7` select slot) with thumbnail pictures and `--state N|FILE`
boot support.

## File format and sections

When written to disk by `forge-app`, raw core savestate bytes are wrapped by `forge_state::pack`:

- **Magic:** 8-byte header `EMUFORG\x01`.
- **Envelope section:** `FILE` (version 1) containing the emulator name (`"ps1emu"`), game ID
  (SHA-1 hash of canonical disc TOC + initial 20 user-data sectors, or the PS-X `.exe` bytes), and
  a payload checksum.
- **Core stream:** little-endian `forge-state` payload containing a single ordered root section:

| Order | Tag | Current version | Owning crate | Contents |
|---|---|---|---|---|
| 1 | `PS10` | 3 | `ps1emu-core` | Complete PlayStation machine state in fixed field order (detailed below) |

Ordered payloads serialized inside `PS10`:

| Order | Component | Owning crate | Version added | Contents |
|---|---|---|---|---|
| 1 | `cpu` | `ps1-r3000` | v1 | GPRs, HI/LO, PC, branch/load delay slots, COP0 registers, I-cache tags/lines, and cycle counter |
| 2 | `ram[..2 MiB]` | `ps1emu-core` | v1 | Base 2 MiB Main RAM bytes (always written inline so v1/v2 layouts stay intact) |
| 3 | `scratchpad` | `ps1emu-core` | v1 | 1 KiB D-cache scratchpad (`0x1F80_0000..0x1F80_03FF`) |
| 4 | `bios` | `ps1-bios` | v1 | Built-in BIOS ROM/RAM kernel hook state |
| 5 | `gte` | `ps1-gte` | v1 | All 32 GTE data registers (`V0..V2`, `SXY`/`SZ` FIFOs, `MAC`, `IR`, `RGB`) and 32 control registers |
| 6 | `gpu` | `ps1-gpu` | v1 | 1 MiB 1x VRAM (`524,288` halfwords), GP0/GP1 registers, draw area/offset, texture window, display state, and command FIFO |
| 7 | `spu` | `ps1-spu` | v1 | 512 KiB SPU RAM, 24 ADPCM voice states, ADSR envelopes, noise/reverb registers, and capture buffers |
| 8 | `cdrom` | `ps1-cdrom` | v1 | CXD1815Q registers, parameter/response/data FIFOs, seek/read state, XA-ADPCM filter state, and sector ring |
| 9 | `mdec` | `ps1-mdec` | v1 | MDEC quantization tables, IDCT scale table, input/output FIFOs, and decode state |
| 10 | `dma` | `ps1emu-core` | v1 | All 7 DMA channels (`DMA0`..`DMA6`), `DPCR`, `DICR`, and IRQ flags |
| 11 | `sio0` | `ps1emu-core` | v1 | SIO0 serial registers, Digital/DualShock controller states, and both 128 KiB memory card slots (`bu00:`, `bu10:`) |
| 12 | `timers` | `ps1emu-core` | v1 | Root counters 0, 1, and 2 (counters, modes, targets, and IRQ latches) |
| 13 | `kernel` | `ps1-bios` | v1 | Built-in BIOS kernel tables (TCBs, EvCBs, FCBs, DCBs, heaps, PAD/CARD drivers) |
| 14 | Bus registers & timing | `ps1emu-core` | v1 | `I_STAT`, `I_MASK`, `mem_ctrl`, `ram_size`, `region`, `current_cycle`, `scanline`, scheduler timestamps, `frame_count`, and `power_on` |
| 15 | `cdrom.state_subq` | `ps1-cdrom` | v2 | Latched Subchannel Q CRC / anti-piracy protection state (reset cleanly when loading v1 states) |
| 16 | `bus.state_expanded_ram` | `ps1emu-core` | v3 | Boolean `is_8m` flag plus upper 6 MiB (`ram[2 MiB..8 MiB]`) when 8 MiB Main RAM mode is active (v1/v2 states restore 2 MiB stock RAM) |

Not stored in a savestate: the CD-ROM disc image, host Vulkan device objects/pipelines/upscaled
`vram_hi` cache, `ps1-r3000-jit` compiled x86-64 code and dirty-page trackers, `ps1-pgxp` shadow
tables (reset on load so stale floats never carry across states), extra filter ring buffers
(deinterlacer/autofire state reset on load), and the in-flight audio output buffer.

## Save and load protocol

### Saving

1. When a hardware GPU backend (`ps1-gpu-vk`) is active, `Gpu::state` synchronizes the exact 1x
   VRAM copy back to CPU memory before serializing so 1x software and Vulkan states are 100%
   interchangeable.
2. `System::save_state` writes the `PS10` v3 section into `forge_state::StateIo`.

### Loading

1. `forge_state::check` validates section framing and verifies the root tag is `PS10` before
   deserializing.
2. `System::load_state` reads the `PS10` payload (handling v1, v2, and v3 versions), checks
   `io.failed()`, clears the pending audio sample buffer, resets PGXP shadow memory, marks all
   JIT pages dirty (`invalidate_all`), and uploads restored 1x VRAM to Vulkan if a hardware GPU
   backend is attached.
3. In `apps/ps1emu`, loading a state also resets runtime-only extra states (`autofire` counters
   and `deinterlacer` previous-field history). Before a state carrying different memory card data
   is loaded, `forge-app` copies the previous memory card save file beside itself
   (`*.before-state-*.sav`).

## Versioning and compatibility rules

- `PS10` carries a `u16` section version (currently `3`). Appending fields requires incrementing
  the version and gating reads on `version >= N` while keeping legacy versions readable.
- Unit tests in `crates/ps1emu-core/src/lib.rs` verify bit-exact savestate round-trips, v1-to-v2
  Subchannel Q compatibility, and v2-to-v3 2 MiB / 8 MiB Main RAM compatibility.

## Limitations

- **PGXP transient frame on load:** Because `ps1-pgxp` shadow RAM is intentionally not serialized,
  the first frame after loading a savestate with PGXP active may fall back to integer coordinates
  for vertices projected before the state was saved; full PGXP tracking resumes on the next frame.
- **No cross-region switching mid-state:** A savestate captures the console's `region` (`Ntsc` or
  `Pal`) and active `ram_size` (2 MiB or 8 MiB) and restores them on load.
