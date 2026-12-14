# Roadmap

Where ps1emu is going. `docs/status.md` says where it is. It is our own implementation, written from public
documentation and tests, under MPL-2.0, with no base. Each step ends with a commit that builds, passes its tests
and has its `docs/hw/` page. External test programs run in CI are pinned by a release asset's SHA-256, or built with a pinned toolchain. The commits are not squashed, so that the history shows how it was made.

0. **Decisions and scaffold.** *Decided* by the owner on 2026-12-12: from scratch under MPL-2.0; our own BIOS;
   an exact 1x software renderer first; the extras in [`docs/features.md`](docs/features.md); the tests below.
   The owner runs `./harness new ps1emu ps1 "PlayStation" MPL-2.0` and makes the first commit personally: the scaffold, this
   file, `ATTRIBUTION.md`, `docs/features.md` and `docs/overview.md`. Agents push only later, after the owner gives them
   access to the organisation, and only through a commit card. The first commit also has stub pages for `docs/hw/bios.md` and `docs/how-it-was-made.md`, listed in `SUMMARY.md` (and `docs/README.md`), and the psx-spx commit line in `docs/hw/README.md`, so that `forge-docs check` finds no dead link. Then: every crate, empty, with the types that sit
   between the parts (the bus, who owns the clock, what a call costs in time, how far one part may run ahead of
   another, and the interrupt lines), so that parts can be written at the same time.
1. **The processor and the GTE**, each with its tests before anything is joined. `ps1-r3000`: every instruction
   of the MIPS I set, the branch and load delay slots, the system coprocessor and its exceptions, the instruction
   cache and the scratchpad. `ps1-gte`: the GTE's commands (the count is taken from psx-spx's command summary), with the exact saturation and flag bits. The processor is checked against
   SingleStepTests/r3000 (MIT, pinned, run in CI), which covers the CPU's instructions only: no coprocessors, no address
   exceptions, no I/O. The GTE rests on psx-spx and `ps1-tests/gte`. Both are checked against ps1-tests (MIT). The r3000
   expected results were generated with ares' interpreter, so a difference is settled by the hardware tests and the
   documents, and what is not known is written as not known.
2. **The console around them**, behind the interface for cores: RAM, the memory control registers, the
   interrupt controller, the root counters and the seven DMA channels, with ps1-tests for each. A program can be
   sideloaded in `ps1emu-dev` before any BIOS exists, so that the first pictures come early.
3. **The picture, the sound, the movie decoder and the disc**, in the order in which programs use them. The GPU as
   an **exact 1x software renderer** (compared with the reference pictures that ship with ps1-tests, once each is checked to come from a console), the sound
   unit, MDEC, and the CD-ROM controller on forge-disc. Then the controller port and memory cards.
4. **Our own BIOS (`ps1-bios`)**, from what games are seen to do, never from the original's code. Each call goes in with a finding (the game or test that needs it, and what differed), not a whole routine at once. It installs
   real processor stubs and real tables in the first 64 KiB of RAM, so that games that hook the kernel work, with
   Rust handlers for the larger services. *Stage 1:* start-up, the exception and interrupt paths, the event, thread
   and critical section calls, and starting a program from a disc. *Stage 2:* the memory card and controller drivers,
   file access on the disc, loading one program from another, our own font, and a shell when there is no disc.
   *Stage 3:* compare with the original at the boundary, from the owners' own dumps and discs, on their machines
   only, through `forge-firmware` in `ps1emu-dev` (a developer switch, off by default), one finding per commit, each
   writing in `docs/hw/bios.md` what was seen. The loop and what it may log are [the harness's](https://github.com/emuforge/harness/blob/main/guides/firmware.md).
5. **Shared work in forge**, in the same piece of work as the first need: the discs' subchannel Q data and `.sbi`
   files, `.m3u` playlists, and changing the disc while a game runs (the application interface, the menu, the C API and
   libretro's disc control).
6. **One binary**, with the modes from forge: standalone, `--core` and the C API, then libretro, then WebAssembly,
   in forge's standard wrapping. The rest of the base, with button mapping and savestates that are plain data
   and have a version. The lab, `ps1emu-dev` and the logo and controller art.
7. **The lab and the first results.** An unattended run of the owners' libraries, with failures sorted by cause
   (BIOS, CD-ROM, GPU, SPU, timing, disc protection) and fixed by cause. Then playtests by people: 2D, 3D with transparency,
   video and streamed audio, redbook audio, a change of disc, saves, the analog controller and its motors, 50 Hz and
   the regions' fonts. Games are identified by the serial in `SYSTEM.CNF`, with a SHA-1 of the boot program
   where there is none. What games do is the compatibility database's.
8. **Speed** on modest hardware, measured with our own older builds and on tests that stay the same: no work
   that nothing can see, one next-event time to compare with, lazy catch-up of the sound unit, and no allocation while it runs. A
   recompiler only if a profile shows the need, and it must give exactly the interpreter's results.
   `docs/performance.md` has the numbers.
9. **The default-built extras**: overscan, the NTSC filter and autofire from forge, plus
   `extras/ps1-pgxp`, `extras/ps1-truecolor`, `extras/ps1-mdec-chroma`, `extras/ps1-deinterlace`,
   `extras/ps1-ram8m`, `extras/ps1-texfilter`, and `extras/ps1-downsample`. Each is off by default
   and has no measurable cost while off, and tests show that the core's output is identical with
   each built in and off. CPU overclocking (`forge-extra-speed`) is deferred to a later pass.
10. **Movies as tests, later.** Our own input logs come first. Movies recorded on the console maker's BIOS will not
    stay in sync on ours, so the ones that do may be those of programs that do not use it much (a guess). Each one's license is checked.
11. **After the first release:** render scale 2x and 4x, antialiasing and anisotropic filtering, then the
    deferred extras (widescreen, HD textures), then more platforms.

**The first release is a 0.x.** It is complete, and 1.0, when it keeps all of
[the commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md). `docs/status.md` lists
those it does not keep yet, and at first they include render scale above 1x, antialiasing and anisotropic filtering.

