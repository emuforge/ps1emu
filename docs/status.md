# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on ps1emu belongs in its compatibility database on emuforge.org, and never here.

## The console

Nothing runs yet. Replace this with a table of each hardware subsystem (CPU, video, sound,
cartridges/discs, input, built-in BIOS/firmware, savestates) and its current state.

## The app

Replace this with what the standalone app (`apps/ps1emu`), libretro (`apps/ps1emu-libretro`),
WebAssembly (`apps/ps1emu-wasm`), lab (`apps/ps1emu-lab`), and developer CLI (`apps/ps1emu-dev`) provide.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 1 to 9 | everything: nothing runs yet |
| 10 | the base and its license in `ATTRIBUTION.md` |

## Known gaps and guesses

List hardware behaviors that are simplified, unmeasured, or guessed, and point to where each is
documented in `docs/hw/`.

- **Three tables in the hardware are psx-spx's printed tables, not measured:** the sound unit's
  interpolation table, the reverb's resampling filter and the XA resampler (`crates/ps1-tables`). psx-spx
  says the XA ones are only nearly exact. See [the sound unit](hw/spu.md) and [the CD-ROM drive](hw/cdrom.md).
