# CD-ROM Drive (CXD1815Q)

The PlayStation CD-ROM subsystem pairs a host interface decoder/sector buffer (`CXD1815Q` / `CXD1199`) with an HC05 sub-CPU microcontroller. Games send 8-bit commands and parameters through four bank-switched registers at `0x1F80_1800..=0x1F80_1803`, receive `INT1..INT5` responses on `IRQ2`, and stream sector payloads via `RDDATA` or `DMA3`.

## Hardware interface

- **Bank-switched host ports (`0x1F80_1800..=0x1F80_1803`):**
  - `0x1F80_1800`: `ADDRESS` (write bits 0..1 select bank 0..3) / `HSTS` (read: bank, `ADPBUSY`, `PRMEMPT`, `PRMWRDY`, `RSLRRDY`, `DRQSTS`, `BUSYSTS`).
  - `0x1F80_1801`: `RESULT` (read all banks) / `COMMAND` (bank 0 write), `WRDATA` (bank 1 write), `CI` (bank 2 write), `ATV2` (bank 3 write).
  - `0x1F80_1802`: `RDDATA` (8-bit, 16-bit, or 32-bit `DMA3` sector reads) / `PARAMETER` (bank 0 write), `HINTMSK` (bank 1 write), `ATV0` (bank 2 write), `ATV3` (bank 3 write).
  - `0x1F80_1803`: `HINTMSK` (banks 0, 2 read) or `HINTSTS` (banks 1, 3 read) / `HCHPCTL` (`BFRD`, `BFWR`, `SMEN`, bank 0 write), `HCLRCTL` (`CLRINT`, `CLRPRM`, `SMADPCLR`, `CHPRST`, bank 1 write), `ATV1` (bank 2 write), `ADPCTL` (`ADPMUTE`, `CHNGATV`, bank 3 write).
- **Interrupt types (`HINTSTS[2:0]`):** `INT1` (sector/report ready), `INT2` (second-stage command complete), `INT3` (command acknowledge), `INT4` (end of disc / AutoPause track end), `INT5` (error / lid opened). Only one HC05 interrupt is presented at a time; queued responses promote after `HCLRCTL` acknowledges the active interrupt.
- **Sector sizes:** `0x800` (2048 bytes user data, offset 24 in Mode 2 Form 1 or offset 16 in Mode 1) when `Setmode` bit 5 is 0, or `0x924` (2340 bytes starting after the 12-byte sync header) when `Setmode` bit 5 is 1. Over-reading repeats the hardware padding byte (`[0x7F8]` or `[0x920]`).

## How `ps1-cdrom` emulates it

Implemented in `crates/ps1-cdrom/src/lib.rs` and `crates/ps1-cdrom/src/xa.rs`, backed by `forge-disc` (`.chd`, `.cue`/`.bin`, `.zip`, plus in-memory discs for tests) and wired to `DMA3`, `IRQ2`, and SPU CD-Audio input in `crates/ps1emu-core/src/bus.rs`:

- **Single-horizon scheduling:** Command ACK latency, second-stage completions (`GetID`, `SeekL`, `SeekP`, `Pause`, `Stop`, `Init`, `MotorOn`, `ReadTOC`, `SetSession`), response queue promotion after `HCLRCTL`, and 1x/2x sector delivery (`451,584` / `225,792` CPU cycles per sector) are all scheduled into `BusState::next_event_cycle`.
- **Commands implemented:** `Nop (01h)`, `Setloc (02h)`, `Play (03h)`, `Forward (04h)`, `Backward (05h)`, `ReadN (06h)`, `MotorOn (07h)`, `Stop (08h)`, `Pause (09h)`, `Init (0Ah)`, `Mute (0Bh)`, `Demute (0Ch)`, `Setfilter (0Dh)`, `Setmode (0Eh)`, `Getparam (0Fh)`, `GetlocL (10h)`, `GetlocP (11h)`, `SetSession (12h)`, `GetTN (13h)`, `GetTD (14h)`, `SeekL (15h)`, `SeekP (16h)`, `Test (19h: 04h, 05h, 20h..25h)`, `GetID (1Ah)`, `ReadS (1Bh)`, `Reset (1Ch)`, `ReadTOC (1Eh)`.
- **XA-ADPCM and CD-DA audio:** Mode 2 Form 2 real-time audio sectors (`submode & 0x44 == 0x44`) matching `Setfilter` are decoded (4-bit and 8-bit, mono and stereo, 37.8 kHz and 18.9 kHz) without firing `INT1`, resampled 6:7 to 44.1 kHz through the 29-tap zig-zag polyphase FIR, mixed by `ATV0..ATV3`, and pushed into `Spu::push_cd_audio`. CD-DA tracks stream 588 stereo PCM frames per sector with optional `Report` (`INT1`) and `AutoPause` (`INT4`).
- **Sound Map (`WRDATA`):** Accumulates `0x900`-byte manual XA-ADPCM uploads configured by `CI` and routes decoded audio into the same SPU CD-Audio queue.

## Sources of facts

- `psx-spx` (`stable` commit `6d7d1bc1`), CDROM Drive and CDROM Format: host register banks, command summary, response timings, `stat` bit rules, Subchannel Q BCD addressing, XA-ADPCM sector layout, predictor tables, and zig-zag resampling coefficients.
- ECMA-119 (ISO 9660) and ECMA-130 (CD-ROM Mode 1 / Mode 2 sector layouts and 2-second lead-in).

## Verification

- `cargo test -p ps1-cdrom`: unit tests verifying `GetID`, `Setloc` + `ReadN` + `BFRD` + `DMA3` sector delivery, XA-ADPCM 4-bit stereo decoding + 6:7 resampling to exact 2,352 frames at 44.1 kHz without `INT1`, and BCD MSF <-> LBA lead-in conversion.
- `ps1emu-dev disc-info`: verified reading TOC, ISO-9660 primary volume descriptor, and `SYSTEM.CNF` on real NTSC commercial `.chd` discs (single-track data, multi-track data+audio with pregap, and renamed `.disk1` CHD images).

## Known gaps and guesses

- **Seek timing model:** Seek latency currently uses a fixed representative delay (~40,000 cycles) rather than the spiral-distance coarse/fine seek curve of a physical optical sled; this will be refined if any game depends on long physical seek durations.
- **8-slot SRAM overrun quirk:** Overrun behavior when a game ignores `INT1` for many sectors is simplified to locking the latest delivered sector rather than emulating the 8-slot wrap-overwrite bug.
- **Subchannel Q / LibCrypt (`.sbi`):** Synthetic Subchannel Q from the disc TOC covers NTSC-U and standard PAL titles; `.sbi` subchannel overrides for LibCrypt-protected PAL titles will be added in `forge-disc` when PAL coverage begins.
- **Multi-session `GetQ (1Dh)` and HC05 RAM poke (`19h,60h`):** Not yet implemented; unsupported commands return `INT5(stat | 1, 0x40)` without clearing the parameter FIFO as on hardware.
