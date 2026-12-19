# CD-ROM Drive (CXD1815Q)

`ps1-cdrom` is the console's disc drive: its host interface decoder and sector buffer (`CXD1815Q` / `CXD1199`), the HC05 sub-CPU command state machine, Mode 1 / Mode 2 sector delivery, XA-ADPCM and CD-DA audio, and timing. The disc itself comes from forge's `forge-disc`, which opens a CUE/BIN sheet, a CHD, a ZIP, or renamed `.disk1`/`.disk2` CHD images and provides raw 2352-byte sectors. The core never opens a file.

Facts here are from psx-spx (`stable`, at the commit in [the hardware](README.md), with
[the caveat](../../ATTRIBUTION.md#a-caveat-about-psx-spx)), its chapters "CDROM Drive" and "CDROM Format",
and from ECMA-119 (ISO 9660) and ECMA-130 for the sector formats. The controller has a processor and a
program of its own. That program is never read or disassembled: what the controller does is modelled
from the documents and verified against hardware tests and real disc behavior.

## What the processor sees

- **Bank-switched host ports (`0x1F80_1800..=0x1F80_1803`):**
  - `0x1F80_1800`: `ADDRESS` (write bits 0..1 select bank 0..3) / `HSTS` (read: bank, `ADPBUSY`, `PRMEMPT`, `PRMWRDY`, `RSLRRDY`, `DRQSTS`, `BUSYSTS`).
  - `0x1F80_1801`: `RESULT` (read all banks) / `COMMAND` (bank 0 write), `WRDATA` (bank 1 write), `CI` (bank 2 write), `ATV2` (bank 3 write).
  - `0x1F80_1802`: `RDDATA` (8-bit, 16-bit, or 32-bit `DMA3` sector reads) / `PARAMETER` (bank 0 write), `HINTMSK` (bank 1 write), `ATV0` (bank 2 write), `ATV3` (bank 3 write).
  - `0x1F80_1803`: `HINTMSK` (banks 0, 2 read) or `HINTSTS` (banks 1, 3 read) / `HCHPCTL` (`BFRD`, `BFWR`, `SMEN`, bank 0 write), `HCLRCTL` (`CLRINT`, `CLRPRM`, `SMADPCLR`, `CHPRST`, bank 1 write), `ATV1` (bank 2 write), `ADPCTL` (`ADPMUTE`, `CHNGATV`, bank 3 write).
- **Queues:** Parameter and result FIFOs are 16 bytes each. Unread result bytes stay available in `RESULT` (`RSLRRDY = 1`) even if a game writes `HCLRCTL` to acknowledge `HINTSTS` before draining `RESULT` (as early PsyQ `CD_intr` handlers do).
- **Interrupts (`HINTSTS[2:0]` -> `IRQ2`):** `INT1` (data or CD-DA report ready), `INT2` (second-stage command complete), `INT3` (command acknowledged), `INT4` (end of disc or AutoPause track boundary), and `INT5` (error or lid opened). Only one interrupt is presented at a time; queued `INT1` responses are paired with their raw sector payloads up to the 8-sector hardware buffer depth and promote once `HCLRCTL` acknowledges the active interrupt.

## How `ps1-cdrom` emulates it

Implemented in `crates/ps1-cdrom/src/lib.rs` and `crates/ps1-cdrom/src/xa.rs`, wired to `DMA3`, `IRQ2`, and SPU CD-Audio input in `crates/ps1emu-core/src/bus.rs`:

- **Commands implemented:** `Nop (01h)`, `Setloc (02h)`, `Play (03h)`, `Forward (04h)`, `Backward (05h)`, `ReadN (06h)`, `MotorOn (07h)`, `Stop (08h)`, `Pause (09h)`, `Init (0Ah)`, `Mute (0Bh)`, `Demute (0Ch)`, `Setfilter (0Dh)`, `Setmode (0Eh)`, `Getparam (0Fh)`, `GetlocL (10h)`, `GetlocP (11h)`, `SetSession (12h)`, `GetTN (13h)`, `GetTD (14h)`, `SeekL (15h)`, `SeekP (16h)`, `Test (19h: 04h, 05h, 20h..25h)`, `GetID (1Ah)`, `ReadS (1Bh)`, `Reset (1Ch)`, `ReadTOC (1Eh)`. Unknown commands and wrong parameter counts raise `INT5` with hardware error codes.
- **Sectors (ECMA-130):** Raw sectors are 2352 bytes (12-byte sync, 4-byte BCD MSF + mode header, plus Mode 2 Form 1 2048-byte user data or Mode 2 Form 2 2324-byte XA/STR payload). `Setmode` bit 5 selects `0x800` (2048-byte user data) or `0x924` (2340 bytes after sync), with hardware padding byte repetition on over-reads and `BFRD=1` reload when a new paired `INT1` sector arrives.
- **Sound from the disc:**
  - **CD-DA:** 588 stereo 16-bit PCM frames per sector at 44.1 kHz, mixed through `ATV0..ATV3` into `Spu::push_cd_audio`, with `Report` (`INT1`) alternating absolute/relative MSF and peak levels and `AutoPause` (`INT4`) tracking the active track across `Setloc` + `SeekP` + parameterless `Play`.
  - **XA-ADPCM:** Mode 2 Form 2 audio sectors (`submode & 0x44 == 0x44`) matching `Setfilter` are decoded (4-bit and 8-bit, mono and stereo, 37.8 kHz and 18.9 kHz) without firing `INT1`, resampled 6:7 to 44.1 kHz using the 7-phase 29-tap zig-zag FIR table (`XA_ZIGZAG` in `crates/ps1-tables`, credited in `ATTRIBUTION.md`), mixed by `ATV0..ATV3`, and pushed to the SPU.
  - **Sound Map (`WRDATA`):** Accumulates `0x900`-byte manual XA-ADPCM uploads configured by `CI` and routes decoded audio into the same SPU CD-Audio queue.
- **Single-horizon timing:** Sectors arrive at 75 Hz (1x, `451,584` CPU cycles) or 150 Hz (2x, `225,792` CPU cycles). Command ACKs, second-stage completions, response promotions, and sector ticks are scheduled on `BusState::next_event_cycle`.
- **A command that moves the drive during a seek:** `ReadN`, `ReadS`, `Play`, `Pause`, `Stop` or another seek sent while a seek is underway takes the seek over: the seek gives no second answer (`INT2`) of its own, and the drive is where the seek was going, so a read sent straight after `SeekL` starts at the seek's target. Formula 1 Championship Edition (USA) depends on this and on a short seek still taking milliseconds: it sends `SeekL`, then `Setmode` and `ReadN` without waiting for the seek to end, and takes the next interrupt for `Setmode`'s. With the earlier fixed 40,000 cycles the seek's `INT2` came between the two, `ReadN` replaced `Setmode` before it ran, and the game read at the wrong speed and showed nothing. That a drive behaves so is taken from how the game is written and that it runs on a console; it was not measured on one.
- **Identity (`GetID`) and `Test(04h/05h)`:** Reports region (`SCEx`) from the console/disc region; `Test(19h,05h)` reports zero SCEx counters outside the lead-in wobble groove so unmodded anti-modchip checks pass cleanly.
- **Subchannel Q and `.sbi` / CHD subchannels:** Reads 12-byte Subchannel Q frames from `forge-disc` (matching `.sbi` sidecars next to `.chd`/`.cue`/`.zip`, `.sbi` bundled inside `.zip`, or embedded CHD `SUBTYPE:RW_RAW` / `SUBTYPE:RW` 96-byte P-W subcode trailers, falling back to synthesized Mode-1 position SubQ). On each sector pass (`SeekL`, `SeekP`, `ReadN`, `ReadS`, `Play`), `ps1-cdrom` validates the ECMA-130 CRC-16 (`x^16 + x^12 + x^5 + 1`, initial `0x0000`, inverted parity) and latches `GetlocP (11h)` / `Report` position data only when the CRC is valid and `ADR == 1`. Sectors with invalid Subchannel Q CRC (such as PAL LibCrypt sectors) leave the previously latched Subchannel Q unchanged, matching hardware behavior without any game-specific database.

## Verification

- `cargo test -p ps1-cdrom`: unit tests covering seek time by distance, `Setmode` and `ReadN` sent while a short seek is underway, a read sent during a seek starting at the seek's target, `GetID`, `Setloc` + `ReadN` + `BFRD` + `DMA3` sector delivery, paired 8-sector `INT1` queueing and `BFRD=1` reload, `HCLRCTL` result preservation, `Play` after `SeekP` with `AutoPause`, `Test(04h/05h)` SCEx counters, `GetlocP` Subchannel Q CRC validation and latching across `.sbi` bad-CRC sectors, XA-ADPCM 4-bit stereo 6:7 resampling to exact 2,352 frames at 44.1 kHz without `INT1`, and BCD MSF <-> LBA lead-in conversion.
- `ps1emu-dev disc-info` and multi-region `sweep-compare` sweeps across NTSC-U, NTSC-J, and PAL disc images.

## Known gaps and guesses

- **The XA resampler (`crates/ps1-tables::XA_ZIGZAG`) is only nearly exact:** psx-spx says its printed tables give small rounding differences in some cases, and the exact hardware coefficients have not been measured on a console for ps1emu.
- **Seek timing model:** A seek (`SeekL`, `SeekP`) takes the time of one sector at the drive's speed plus 60 cycles for each sector of distance, up to 330,000 sectors, so a seek to the next sector takes about 7 ms at double speed and one across a whole disc about 0.6 s. This is a straight line, not a measured coarse/fine sled model, and a read that begins with a `Setloc` still starts after one sector's time whatever the distance.
- **Changing the disc:** the lid opens, what the drive was doing ends with `INT5(0x11, 0x08)`, and the lid closes 120 frames later with the new disc under it. `stat` bit 4 stays set until the first `GetStat` after that. How long a real drive needs to spin the new disc up is not modelled.
- **Fast-loading drive speed setting:** Authentic 1x/2x timing is implemented; the optional `Fast` speed setting is planned.
- **Multi-session `GetQ (1Dh)` and HC05 RAM poke (`19h,60h`):** Not yet implemented; unsupported commands return `INT5(stat | 1, 0x40)` without clearing the parameter FIFO as on hardware.
