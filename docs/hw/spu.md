# Sound Processing Unit (SPU)

The PlayStation SPU mixes 24 hardware ADPCM voices, a programmable noise generator, CD-DA / XA-ADPCM stereo input, and a 22.05 kHz hardware stereo reverb processor backed by 512 KiB of dedicated Sound RAM.

## Hardware interface

- **Register window:** `0x1F80_1C00..=0x1F80_1FFF` (16-bit halfword registers; 32-bit accesses split into consecutive halfwords).
  - `0x1F80_1C00..=0x1F80_1D7F`: 24 voices x 16 bytes (`VOLL`, `VOLR`, `PITCH`, `START`, `ADSR1`, `ADSR2`, `ADSR_CURR`, `REPEAT`).
  - `0x1F80_1D80..=0x1F80_1DBC`: main volume (`MVOLL`/`MVOLR`), reverb output volume (`VLOLL`/`VROL`), key-on (`KON`), key-off (`KOFF`), pitch modulation (`PMON`), noise enable (`NON`), reverb enable (`EON`), voice end flags (`ENDX`), reverb base (`MBASE`), IRQ address (`IRQA`), transfer address (`TR_ADDR`), transfer FIFO (`TR_DATA`), `SPUCNT` (`0x1F80_1DAA`), `SPUDTC` (`0x1F80_1DAC`), `SPUSTAT` (`0x1F80_1DAE`), CD/external input volumes, and current main volume.
  - `0x1F80_1DC0..=0x1F80_1DFF`: 32 reverb configuration registers (`dAPF1`, `dAPF2`, `vIIR`, `vCOMB1..4`, `vWALL`, `vAPF1..2`, `mLSAME`..`vRCOMB`, `vLIN`/`vRIN`).
- **Sound RAM:** 512 KiB (`0x00000..=0x7FFFF`), addressed in 8-byte units by `START`, `REPEAT`, `IRQA`, `TR_ADDR`, and `MBASE`.
- **DMA4 (`DmaChannel::Spu`):** Transfers 32-bit words between Main RAM and SPU RAM in both SyncMode 0 (burst) and SyncMode 1 (slice). Slice transfers pace at ~16 CPU cycles per 32-bit word (~4 cycles/byte) via the bus event scheduler so CPU polling loops observe non-zero duration.
- **IRQ9:** Asserted when `SPUCNT` bit 6 is enabled and any voice decode, reverb access, capture write, or manual/DMA transfer touches the 8-byte aligned `IRQA` address.

## How `ps1-spu` emulates it

Implemented in `crates/ps1-spu/src/lib.rs` and wired to `DMA4` and `IRQ9` in `crates/ps1emu-core/src/bus.rs`:

- **Lazy 44.1 kHz catch-up:** Rather than stepping every CPU instruction, `Spu::catch_up` advances the SPU in exact 768 CPU-cycle increments (`33_868_800 / 44_100 = 768`) whenever SPU registers are accessed, `DMA4` runs, or a video frame finishes.
- **24 ADPCM voices:** Decodes 16-byte PlayStation BRR/ADPCM blocks (5 published filter coefficient pairs, 28 samples per block, flags for loop-end, loop-repeat, and loop-start), with a 12-bit fractional pitch counter (`PITCH <= 0x4000`), pitch modulation (`PMON`) from voice `n - 1`, and a 4-point Gaussian interpolation table generated mathematically at compile time.
- **Envelopes and volume sweeps:** Per-voice Attack/Decay/Sustain/Release envelopes (linear and exponential modes) plus left/right voice and main volume sweep modes (`bit 15 = 1`).
- **Noise generator:** 16-bit LFSR clocked from `SPUCNT` noise shift/step fields, selectable per voice via `NON`.
- **Hardware reverb:** 22.05 kHz (every second 44.1 kHz tick) stereo input FIR, same-side and diff-side reflections, comb filters, and dual all-pass filters operating directly inside the circular SPU RAM work area from `MBASE * 8` to `0x7FFFF`, gated by `SPUCNT` bit 7 (`Reverb Master Enable`).
- **Capture buffers and CD-Audio:** Writes CD-L, CD-R, Voice 1, and Voice 3 samples into SPU RAM `0x0000..=0x0FFF` (256 halfwords each) every 44.1 kHz sample, and drains stereo CD-Audio frames pushed by `ps1-cdrom` through `push_cd_audio`.

## Sources of facts

- `psx-spx` (`stable` commit `6d7d1bc1`), Sound Processing Unit (SPU): register map, ADPCM header/filter rules, Gaussian interpolation behavior, ADSR/sweep step tables, noise LFSR, reverb equations, capture buffer layout, and SPU RAM transfer modes.
- `JaCzekanski/ps1-tests` (`build-158`, MIT): `spu/memory-transfer/memory-transfer.exe` and `spu/test/test.exe`.

## Verification

- `cargo test -p ps1-spu` and `cargo test -p ps1emu-core`: unit tests covering manual FIFO write + DMA read roundtrip, `DMA4` RAM <-> SPU RAM slice timing and data integrity, `IRQ9` address match, and exact 44.1 kHz sample count per second.
- `ps1-tests/spu/memory-transfer/memory-transfer.exe`: **9 / 9 passed** (`testDtcRegister`, `testManualWriteToSpuRam`, `testDMAReadFromSpuRam`, `testDMAWriteToSpuRam`, `testDMAWriteTiming`, `testDMAReadTiming`, `testDMAWriteToRamSyncMode0`, `testDMAReadToRamSyncMode0`, `testControlBitsAreCopiedToStatusRegister`).

## Known gaps and guesses

- **Gaussian interpolation table:** Generated mathematically from a normalized 4-tap Gaussian kernel matching the PlayStation response rather than copying hardware ROM table constants verbatim; exact 1-LSB agreement with real-hardware captures will be checked once `spu/playback` and black-box audio comparisons run.
- **`SPUDTC` exotic transfer modes:** Mode 2 (normal write) is implemented; the rarely used non-2 DTC skip/fill modes (`0..=7`) are not yet differentiated.
- **Reverb downsampling FIR:** Uses the symmetric 39-tap half-band coefficients approximated as a lightweight low-pass downsampler/upsampler; full 39-tap coefficient tuning can be refined against real hardware captures if any game's reverb sounds noticeably bright.
- **ADPCM `KON`/`KOFF` delay:** Applied on the next 44.1 kHz tick; the exact 2-tick hardware pipeline latency between `SPUCNT` write and `SPUSTAT` mirror bits is immediate for now (passes `testControlBitsAreCopiedToStatusRegister`).
