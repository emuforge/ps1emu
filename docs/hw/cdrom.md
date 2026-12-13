# The CD-ROM drive

`ps1-cdrom` is the console's disc drive: its controller, the commands that the processor sends it, the
sectors and the sound that it reads, and when each of them arrives. The disc itself comes from forge's
`forge-disc`, which opens a cue sheet with its files, a CHD, or either of them in a ZIP, and gives raw
sectors. The core never opens a file.

There is no code yet. This page is the design; when the crate lands it says what is there, and what is
missing or a guess.

Facts here are from psx-spx (`stable`, at the commit in [the hardware](README.md), with
[the caveat](../../ATTRIBUTION.md#a-caveat-about-psx-spx)), its chapters "CDROM Drive" and "CDROM Format",
and from ECMA-130 for the sector formats. The controller has a processor and a program of its own. That
program is never read or disassembled: what the controller does is modelled from the documents and checked
with the tests below.

## What the processor sees

- **Four bytes of registers** at `0x1F80_1800`. The first is the status and the index. The index (0 to 3)
  decides what the other three are: the command, the parameter queue, the response queue, the data queue,
  the interrupt enable and flag registers, the request register, and the CD sound volumes.
- **The status byte** says whether the parameter and response queues are empty or full, whether data is
  waiting, whether XA sound is being played and whether a command is still being sent.
- **Queues:** parameters and responses are 16 bytes each. A sector's data is read a byte (or more) at a
  time from the data queue, or by DMA channel 3.
- **Interrupts** come as numbers 1 to 5, in the flag register: data is ready (1), a command is complete
  (2), a command is acknowledged (3), the end of the data or the track (4), and an error (5). They raise
  the CD-ROM line of the interrupt controller. A new one is held back until the processor has acknowledged
  the one before it (psx-spx, "Response/Data Queueing"); the crate keeps those that wait in a small queue,
  with the depth that section gives.

## Commands

Each command sends its first response (with the drive's status byte) after a short delay, and some send a
second one when their work is done. ps1emu has every command that psx-spx's command summary lists, with
these groups:

- **Status and position:** get the status, the parameters, the track count and a track's start, the last
  read sector's header and subheader (`GetlocL`), and the position from the subchannel Q (`GetlocP`).
- **Seeking and reading:** set the target, seek as data or as sound, read with and without retry, pause,
  stop, start the motor, initialise, reset.
- **Settings:** the mode byte (speed, XA sound, sector size, the XA filter, position reports, pausing at
  a track's end, CD sound), the XA filter's file and channel, and mute.
- **Sound:** play a track, fast forward and rewind.
- **Identity:** `GetID`, which says whether there is a disc, whether it is a data disc, and its region.
  The region comes from the licence text in the disc's system area. ps1emu reads that text from the disc
  and says which region it names; it never recognises a particular disc.
- **Test commands:** those that psx-spx documents. What `Test` with the version subfunction returns is one
  of the versions that psx-spx lists, chosen in the code with a comment that names it.

What an unknown command or a wrong number of parameters does is psx-spx's "Mainloop/Responses"
(error interrupt with its error code).

## Sectors

From ECMA-130:

- A raw sector has 2352 bytes: 12 of sync, a 4-byte header (minute, second, frame in BCD, and the mode),
  then the rest by mode.
- **Mode 2 Form 1:** an 8-byte subheader (4 bytes twice), 2048 bytes of data, the EDC and the ECC.
- **Mode 2 Form 2:** the subheader, 2324 bytes of data and the EDC. XA sound and video streams use it.
- The subheader's submode byte says whether the sector is Form 2, whether it is audio, video or data,
  and whether it ends a record or a file. Its file and channel numbers are what the XA filter compares.

The mode byte picks what a read gives the processor: the 2048 data bytes, or the 2340 bytes after the sync.
Images that `forge-disc` reads already hold decoded sectors, so the crate does not correct errors. It
checks no EDC or ECC while running; the tests make sectors with a correct EDC (ECMA-130's polynomial) to
check that the crate's offsets are right.

## Sound from the disc

- **CD-DA:** a sound track's sector is 588 stereo samples of 16 bits at 44.1 kHz. They go to the sound
  unit's CD input, through the drive's own volume matrix (left to left, left to right, right to right,
  right to left), which the processor sets in the index 2 and 3 registers and applies with a write.
- **XA ADPCM:** a Form 2 sector with the audio flag holds 18 groups of 128 bytes. The coding byte says
  mono or stereo, 4 or 8 bits, and 37.8 or 18.9 kHz. Each group has its headers (shift and filter for each
  block) and the samples. ps1emu decodes them with XA's four filters (psx-spx, "CDROM Format", its XA-ADPCM
  sections; the sound unit's decoder has a fifth, and the two share one function), then resamples them to
  44.1 kHz. With the filter bit set, only sectors with the chosen file and channel are played.
- **The resampler is a table in the hardware.** psx-spx gives it as seven tables and states no origin,
  and says that its own description is only nearly exact. The owner allowed those tables as data: they are
  `XA_ZIGZAG` in `crates/ps1-tables`, credited in `ATTRIBUTION.md`.
- **Position reports:** while a sound track plays with reports on, the drive sends interrupt 1 with the
  track, index and time, at the interval and in the alternation that psx-spx gives.

## Timing

All of it runs on the core's one clock, as events: the core asks the drive when its next event is, and
nothing is polled.

- **Sectors** arrive at 75 a second, or 150 at double speed, so one every 451,584 or 225,792 cycles of
  the 33.8688 MHz processor clock.
- **First and second responses** come after the delays that psx-spx's "Response Timings" gives. It says
  they were measured on a console; each one in the code names that section.
- **Seeks:** psx-spx says that seek times are not known. ps1emu's are a guess, a time that grows with the
  distance, marked as a guess in the code, and set by ps1-tests and by running other emulators as closed
  boxes. When the drive reads faster than the processor takes the data, what happens is "Incoming Data /
  Buffer Overrun Timings".
- **The disc speed setting** (`Authentic`, the default, or `Fast`) is forge's base: `Fast` only shortens
  seeks and the start of reads, and changes no result that a program can count on beyond time.

## Discs, swaps and protection

What is shared with other consoles is forge's, and is designed on the ticket, not here: the subchannel Q
from a CHD or a `.sbi` file, `.m3u` playlists, and opening the lid to change the disc. The crate asks
`forge-disc` for the Q data of a sector when there is any, and makes it from the position when there is
not. With the lid open, the status says so and reads fail with the error that psx-spx gives, until a disc
is in again.

## Tests

- ps1-tests' `cdrom` programs (`getloc`, `disc-swap` and the others). Their logs are data, not proof,
  until the QA audit shows which were captured on a console.
- Unit tests for each XA filter, for 4 and 8 bits, mono and stereo, and both rates.
- Sector tests from ECMA-130: Form 1 and Form 2 layouts, subheader fields, and what each sector size gives.
- The command protocol: each command's responses, its interrupts, and the order in which interrupts wait.

## What is missing

- **The XA resampler is only nearly exact.** psx-spx says its tables give small rounding errors in some
  cases, and the exact rule is not known. ps1emu uses them as they are.
- **Seek times** are a guess (above).
- Images without subchannel data give a Q that is made from the position, so protection that rests on
  changed Q data needs a `.sbi` file or a CHD that has it.
