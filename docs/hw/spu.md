# The sound unit

`ps1-spu` is the console's sound unit: 24 voices that play compressed samples from 512 KiB of their own
memory, each with an envelope, plus noise, pitch modulation, a reverb, and the sound that comes in from
the CD-ROM drive. It makes one stereo sample of 16 bits at 44.1 kHz, every 768 cycles of the 33.8688 MHz
processor clock.

There is no code yet. This page is the design; when the crate lands it says what is there, and what is
missing or a guess.

Facts here are from psx-spx (`stable`, at the commit in [the hardware](README.md), with
[the caveat](../../ATTRIBUTION.md#a-caveat-about-psx-spx)), its chapter "Sound Processing Unit (SPU)".
Where it gives a rule as pseudocode, ps1emu takes the rule and writes its own code for it, with a comment
naming the section.

## What the processor sees

- **Registers** from `0x1F80_1C00` to `0x1F80_1FFF`, 16 bits wide: eight for each voice (volumes, pitch,
  start address, the two envelope words, the envelope's level, the loop address), the main and reverb
  volumes, the voice flags (key on, key off, pitch modulation, noise, reverb, end reached), the control and
  status registers, the transfer and interrupt addresses, the CD and external input volumes, the reverb
  settings, and each voice's current volumes. The few that psx-spx calls unused are kept as plain memory.
- **Widths:** reads of 8, 16 and 32 bits work. A 32-bit write is two 16-bit writes. An 8-bit write to an
  even address writes 16 bits; to an odd address it does nothing (psx-spx, "SPU Bus-Width").
- **Delay:** the unit takes in a written value at its next 44.1 kHz step. Where a program can see that
  (the mode bits of the status register follow the control register late), ps1emu shows it.
- **Sound memory** is not on the processor's bus. It is filled and read through the transfer address and
  the data FIFO by hand, or by DMA channel 4. Addresses in registers count units of 8 bytes. The memory
  size register is kept and read back, but only its usual setting (one 512 KiB bank) is emulated; others
  are marked missing.
- **The interrupt** (line 9 of the interrupt controller) fires when the unit touches the interrupt
  address: a voice reading a sample block there, a write to a capture buffer, a reverb access, or a
  transfer. It has to be enabled in the control register, and is acknowledged by clearing that bit.

## Voices

- **Samples** are blocks of 16 bytes: a byte with the shift and the filter, a byte of flags, and 28
  samples of 4 bits. A sample is the nibble shifted by the shift, plus the two samples before it times the
  filter's pair of weights. There are five filters (the same four as XA, and one more), with weights in
  sixty-fourths. The CD-ROM drive's XA decoder shares the same function
  ([the CD-ROM drive](cdrom.md#sound-from-the-disc)).
- **Flags** in each block: the loop start (remember this block's address), the loop end (go to the
  remembered address after this block, and set the voice's end-reached bit) and, with the end flag, the
  repeat bit (without it, the voice goes to release with its level at zero).
- **Key on** copies the start address, sets the envelope to attack from zero and clears end-reached.
  **Key off** starts the release. Voices keep reading memory even when silent, so they can still fire the
  interrupt (psx-spx, "Voice Interrupt").
- **Pitch:** a counter steps by the voice's pitch each 44.1 kHz step (`0x1000` is one sample per step).
  Its top bits pick the sample in the block, and 8 bits below them the interpolation point. The step is
  clamped to `0x4000` (four samples per step).
- **Pitch modulation:** with its bit set, a voice's step is scaled by the output of the voice before it.
  The sign problem that psx-spx describes for pitches over `0x7FFF` is part of the rule. Voice 0 cannot be
  modulated.
- **Noise:** with its bit set, a voice plays the noise generator instead of its samples (but still reads
  memory). The generator is one shift register for all voices, with its rate from the shift and step in the
  control register (psx-spx, "SPU Noise Generator").
- **Interpolation:** each voice mixes its four latest samples with four weights from one table of 512,
  read at mirrored places by the interpolation point (psx-spx, "4-Point Gaussian Interpolation"). **The
  table is a table in the hardware.** No published formula or measurement gives it exactly, so the owner
  allowed psx-spx's printed table as data: it is `GAUSS` in `crates/ps1-tables`, credited in
  `ATTRIBUTION.md`.

## Envelopes and volumes

- **ADSR:** attack, decay, sustain and release, each with a shift (how slow), a step, a mode (linear or
  exponential) and, for sustain, a direction. Decay runs until the sustain level; sustain runs until key
  off. psx-spx gives the stepping rule ("Envelope Operation depending on Shift/Step/Mode/Direction"),
  including that an exponential rise is a slower linear rise above `0x6000`, that an exponential fall
  scales the step by the level, and that a shift and step of all ones never steps. This is a rule, not a
  table, and ps1emu writes it from that section.
- **Volumes:** each voice's left and right volume, and the main volume, are either a fixed value or a
  sweep that moves by the same stepping rule. The voice's output is the interpolated sample times its
  envelope level, then times each side's volume. Negative volumes invert the phase. What psx-spx marks as
  untested (a sweep's phase bit in some modes) is a guess, marked in the code.
- **The level register** can be written; psx-spx says the envelope overwrites it at its next step, and
  ps1emu does that.

## Mixing, CD input and capture

- Each step: every voice goes to the left and right sums, and those with their reverb bit set also go to
  the reverb's input. The CD input (CD-DA or XA from the drive, after the drive's own volume matrix) and
  the external input come in with their own volumes and their own enable and reverb bits in the control
  register. The sums are multiplied by the main volume and clamped to 16 bits. psx-spx does not say where
  in the chain the clamps sit; that order is a guess, marked in the code and checked against ps1-tests.
- With the unit disabled or muted in the control register, voices are silent; CD sound still goes through.
- **Capture:** the first 4 KiB of sound memory hold four rings of 512 samples: the CD's left and right
  input, and voices 1 and 3 after their envelope. The unit writes them each step, and a status bit says
  which half is being written.

## Reverb

- A stereo reverb that runs at 22.05 kHz, on left and right in turns, in a work area from its start
  register to the end of sound memory. Its registers give addresses (in 8-byte units, relative to a moving
  buffer address) and volumes for two reflection stages, four combs and two all-pass filters, then the
  output volume (psx-spx, "SPU Reverb Formula"). Each write to memory is clamped to 16 bits, and each
  product is divided by `0x8000`. psx-spx's notes on what happens when reverb is off (reads still run,
  writes stop) and on the negated result with a reflection volume of `-0x8000` are part of the rule.
- **Going from 44.1 kHz to 22.05 kHz and back** uses a filter with 39 weights. psx-spx gives them as a
  table and states no origin. **This is a table in the hardware.** The owner allowed psx-spx's table as
  data: it is `REVERB_FIR` in `crates/ps1-tables`, credited in `ATTRIBUTION.md`.
- Games set the reverb's registers themselves; ps1emu has no presets.

## Timing

- The unit runs once every 768 cycles, as an event on the core's one clock; the core asks it when its
  next step is.
- psx-spx's "SPU Internal State Machine from SPU RAM Timing" says what memory the unit touches in which
  order within those 768 cycles (from a logic analyser). ps1emu uses that order to decide which interrupt
  comes first within one step, and does not model the cycles in between.
- **DMA channel 4** moves 16-bit words in and out. Writes go in order; reads use the stable mode. The
  unstable reads that psx-spx describes for a wrongly set bus register are missing.
- Output goes to forge's audio at 44.1 kHz, in blocks, through a ring of fixed size. Nothing allocates
  while running.

## Tests

- ps1-tests' `spu` programs. Their logs are data, not proof, until the QA audit shows which were captured
  on a console.
- Unit tests for each of the five filters with each shift, for the loop flags (start, end, end with and
  without repeat), and for the end-reached bit.
- Unit tests for each envelope phase and mode, the all-ones rate, the exponential rise's slow-down, and
  the sweep volumes.
- Unit tests for the noise generator, pitch modulation (with a pitch over `0x7FFF`), the capture rings,
  the interrupt sources, the 8-bit write rule, and the reverb with writes on and off.

## What is missing

- **The interpolation table** and **the reverb's resampling filter** are psx-spx's tables, allowed as data
  by the owner. Nobody has checked them against a console for ps1emu; tests that compare sound output are
  where an error in them would show.
- Sound memory sizes other than 512 KiB, and the unstable DMA reads.
- What psx-spx leaves open: which reverb accesses fire the interrupt, a sweep's phase bit in some modes,
  and interrupts on addresses within a block.
