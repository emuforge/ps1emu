# Sound Processing Unit (SPU)

`ps1-spu` is the console's sound unit: 24 hardware ADPCM voices playing from 512 KiB of dedicated Sound RAM, each with ADSR envelopes and volume sweeps, plus a programmable noise generator, pitch modulation, 22.05 kHz hardware stereo reverb, capture buffers, CD-DA / XA-ADPCM mixing, DMA4 transfers, and IRQ9. It produces stereo 16-bit PCM at 44.1 kHz, one sample every 768 cycles of the 33.8688 MHz processor clock.

Facts here are from psx-spx (`stable`, at the commit in [the hardware](README.md), with
[the caveat](../../ATTRIBUTION.md#a-caveat-about-psx-spx)), its chapter "Sound Processing Unit (SPU)",
and `JaCzekanski/ps1-tests` (`build-158`, MIT).

## What the processor sees

- **Register window (`0x1F80_1C00..=0x1F80_1FFF`):** 16-bit halfword registers (32-bit accesses split into consecutive halfwords; 8-bit accesses follow hardware alignment rules):
  - `0x1F80_1C00..=0x1F80_1D7F`: 24 voices x 16 bytes (`VOLL`, `VOLR`, `PITCH`, `START`, `ADSR1`, `ADSR2`, `ADSR_CURR`, `REPEAT`).
  - `0x1F80_1D80..=0x1F80_1DBC`: main volume (`MVOLL`/`MVOLR`), reverb output volume (`VLOLL`/`VROL`), key-on (`KON`), key-off (`KOFF`), pitch modulation (`PMON`), noise enable (`NON`), reverb enable (`EON`), voice end flags (`ENDX`), reverb base (`MBASE`), IRQ address (`IRQA`), transfer address (`TR_ADDR`), transfer FIFO (`TR_DATA`), `SPUCNT` (`0x1F80_1DAA`), `SPUDTC` (`0x1F80_1DAC`), `SPUSTAT` (`0x1F80_1DAE`), CD/external input volumes, and current main volume.
  - `0x1F80_1DC0..=0x1F80_1DFF`: 32 reverb configuration registers (`dAPF1`, `dAPF2`, `vIIR`, `vCOMB1..4`, `vWALL`, `vAPF1..2`, `mLSAME`..`vRCOMB`, `vLIN`/`vRIN`).
- **Sound RAM:** 512 KiB (`0x00000..=0x7FFFF`), addressed in 8-byte units by `START`, `REPEAT`, `IRQA`, `TR_ADDR`, and `MBASE`, filled and read via `TR_DATA` or `DMA4`.
- **DMA4 (`DmaChannel::Spu`):** Transfers 32-bit words between Main RAM and SPU RAM in SyncMode 0 (burst) and SyncMode 1 (slice), paced on the bus event scheduler (~16 CPU cycles per 32-bit word) so CPU polling loops observe realistic transfer durations.
- **IRQ9:** Asserted when `SPUCNT` bit 6 is enabled and any voice ADPCM read, capture write, reverb access, or manual/DMA transfer touches the 8-byte aligned `IRQA` address, including mid-frame catch-up for audio engines that use silent voices as ping-pong timers.

## How `ps1-spu` emulates it

Implemented in `crates/ps1-spu/src/lib.rs` and wired to `DMA4`, `IRQ9`, and `ps1-cdrom` in `crates/ps1emu-core/src/bus.rs`:

- **Lazy 44.1 kHz catch-up with mid-frame IRQ9 scheduling:** `Spu::catch_up` advances the SPU in exact 768 CPU-cycle increments (`33_868_800 / 44_100 = 768`) whenever SPU registers are accessed, `DMA4` runs, a mid-frame IRQ9 check is due, or a video frame finishes.
- **24 ADPCM voices:** Decodes 16-byte PlayStation BRR/ADPCM blocks (5 filter coefficient pairs, 28 samples per block, flags for loop-start, loop-end, and loop-repeat), with a 12-bit fractional pitch counter (`PITCH <= 0x4000`) and pitch modulation (`PMON`) from voice `n - 1`.
- **4-point Gaussian interpolation:** Mixes each voice's four latest samples using the 512-entry hardware weight table `GAUSS` from `crates/ps1-tables` (allowed as data by the 2026-12-13 owner decision and credited in `ATTRIBUTION.md`).
- **Envelopes and volume sweeps:** Per-voice Attack/Decay/Sustain/Release envelopes (linear and exponential modes, including slow exponential rise above `0x6000` and exponential fall scaling) plus left/right voice and main volume sweeps (`bit 15 = 1`).
- **Noise generator:** 16-bit LFSR clocked from `SPUCNT` noise shift/step fields, selectable per voice via `NON` (while voices still advance through RAM for IRQ9 compatibility).
- **Hardware reverb:** 22.05 kHz (every second 44.1 kHz tick) same-side and diff-side reflections, four comb filters, and two all-pass filters operating directly inside the circular SPU RAM work area from `MBASE * 8` to `0x7FFFF`, gated by `SPUCNT` bit 7 (`Reverb Master Enable`). The 39-tap half-band resampling table `REVERB_FIR` is provided in `crates/ps1-tables` for full 44.1 kHz <-> 22.05 kHz FIR filtering.
- **Capture buffers and CD-Audio:** Writes CD-L, CD-R, Voice 1, and Voice 3 samples into SPU RAM `0x0000..=0x0FFF` (256 halfwords each) every 44.1 kHz sample, and drains stereo CD-Audio frames pushed by `ps1-cdrom` (with a FIFO sized for full 18.9 kHz mono XA sectors).

## Verification

- `cargo test -p ps1-spu` and `cargo test -p ps1emu-core`: unit tests covering manual FIFO write + DMA read roundtrip, `DMA4` RAM <-> SPU RAM timing and data integrity, `IRQ9` address match (including mid-frame ping-pong voice timers), full 18.9 kHz XA FIFO capacity, and exact 44.1 kHz sample count per second.
- `ps1-tests/spu/memory-transfer/memory-transfer.exe`: **9 / 9 passed** (`testDtcRegister`, `testManualWriteToSpuRam`, `testDMAReadFromSpuRam`, `testDMAWriteToSpuRam`, `testDMAWriteTiming`, `testDMAReadTiming`, `testDMAWriteToRamSyncMode0`, `testDMAReadToRamSyncMode0`, `testControlBitsAreCopiedToStatusRegister`).

## Known gaps and guesses

- **Hardware tables (`crates/ps1-tables`):** `GAUSS` (wired into voice interpolation) and `REVERB_FIR` (ready in `crates/ps1-tables`, not yet wired into the 22.05 kHz reverb loop) are psx-spx's printed tables, allowed as data by the owner. Nobody has measured them on a console for ps1emu.
- **`SPUDTC` exotic transfer modes and memory size:** Normal write mode (DTC = 2) and standard 512 KiB Sound RAM are implemented; non-2 DTC skip/fill modes, alternative RAM size settings, and unstable DMA4 reads are not modeled.
- **Write-to-status pipeline latency:** `SPUCNT` mode bits are mirrored into `SPUSTAT` immediately rather than after the 2-tick hardware pipeline delay (still passes `testControlBitsAreCopiedToStatusRegister`).
- **Open psx-spx edge cases:** Sweep phase-bit behavior in untested modes, exact intra-block IRQ9 firing order within a single 768-cycle step, and whether individual reverb accesses trigger IRQ9.
