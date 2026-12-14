# Attribution

**ps1emu is our own implementation, written from public documentation and tests,** and not a port of an
emulator. It has no base. Our code is MPL-2.0 (`COPYING`). No part of it is ported from another project, and
porting one would need a new decision by an owner, with its own entry below. It is not called a clean room:
AI agents write it with a person, and what they learned in their training cannot be ruled out.
[How it was made](docs/how-it-was-made.md) says how, and
[the harness](https://github.com/emuforge/harness/blob/main/guides/from-scratch.md) has the general rules.

It rests on the research of many people. They have no part in ps1emu: please report its problems here, and not
to them. If somebody is missing or something is wrong, please say so: that comes first.

## The people whose research it rests on

- **Martin "nocash" Korth,** for the PlayStation specifications ("psx-spx"), and everybody who has kept them up
  since (the [psx-spx](https://github.com/psx-spx/psx-spx.github.io) maintainers and the contributors that
  its [credits page](https://psx-spx.consoledev.net/aboutcredits/) names). Most of the console's hardware will
  rest on it. [The caveat](#a-caveat-about-psx-spx) below is part of this entry.
- **The authors of the test programs and test data below,** who published them under licenses that let
  anybody use them: **Jakub Czekanski** (ps1-tests) and the **SingleStepTests**
  authors (r3000).
- **The standards bodies** whose public standards for discs and file systems are used below.

## A caveat about psx-spx

psx-spx is allowed here as a **documentation source, for facts only.** Its own home page (the human-maintained
`stable` version) says that the document "isn't a clean room reverse engineering project", that "a good chunk of the
original document has been either directly copy/pasted from the confidential code and documentation from Sony, or
summarized and rephrased", and that no license was acquired to republish it. So:

- **Nothing derived from it is called clean.** ps1emu does not claim that its sources are free of Sony's material.
- **Only facts are taken.** No text, table or diagram is copied. A table that is in the hardware is made from a
  published formula or measurement, or checked against a test.
- **Three exceptions, each an owner decision (2026-12-13).** No published formula or measurement gives the sound
  unit's interpolation table, the reverb's resampling filter or the XA sound resampler's tables exactly, and no console
  was available to measure them. The owner allowed the tables that psx-spx prints, as data in a crate of their own,
  `crates/ps1-tables`, credited to psx-spx. psx-spx does not say how they were read out, and says that its XA tables
  are only nearly exact.
- **Its kernel chapter ("Kernel (BIOS)") has a few lines of kernel code. Those lines are never used,** in any form.
  What ps1emu's own BIOS does comes from [what games are seen to do and the original's behaviour at its
  boundary](docs/hw/bios.md), not from that chapter's code.
- **Only the `stable` version is used,** at one commit that is named in `docs/hw/README.md`. Its `master` branch
  ("dev" on the site) was largely written by an AI and not all reviewed by a person, and is not used.
- A page that says in passing what some emulator does is not used.

## Not used

- The source of any other emulator of this console, in any language or form, whatever its license is. Other
  emulators are run only as unmodified closed boxes, to compare their output with ours, and the hardware tests and
  documentation decide when the two differ. Porting a part from a source whose license fits would need a new decision
  by an owner.
- **Any other project's BIOS replacement,** including open-source ones, because the one that was considered says
  that it was written from a disassembly of a retail BIOS, which [the harness](https://github.com/emuforge/harness/blob/main/guides/firmware.md)
  rules out whatever the license is. ps1emu's `ps1-bios` is our own.
- Leaked or confidential documents, and the console maker's development kits, libraries and manuals.
- Disassemblies, decompilations or listings of the console's BIOS, of its CD-ROM controller's firmware, of the
  security chips and of games, and their bytes. Where a public document rests on one of these, that part is not used.
- Tests with a license that does not allow their use here, in the repository or in a published build.

## What is ported

Nothing. ps1emu has no base and no ported part.

## Documents and tests

Facts only are taken from documents. A test that is committed has a license that allows it.

| What | By | License | Used for |
|---|---|---|---|
| [psx-spx](https://psx-spx.consoledev.net/), `stable` version, at `6d7d1bc106a7e0b616b0330fe58401ab1ba57f0f` | Martin Korth and its maintainers | none granted: [see the caveat](#a-caveat-about-psx-spx) | the memory map, the processor's coprocessors, the GTE, GPU, SPU, MDEC, CD-ROM, DMA, timers, interrupts and the controller and memory card protocols. Facts only |
| ECMA-119 (ISO 9660) and ECMA-130 (CD-ROM sector formats) | Ecma International | public standards | the disc's file system, sector headers, Mode 2 Form 1 and Form 2 |
| [SingleStepTests/r3000](https://github.com/SingleStepTests/r3000), at `51e227447d0b93882a8f13c87c6cee72819efdd3` | its authors | MIT | one-instruction tests for the processor's instructions only: no coprocessors (so no GTE), no address exceptions and no I/O, with all memory treated as flat RAM. **Its expected results were generated with ares' CPU interpreter** ([its README](https://github.com/SingleStepTests/r3000#readme)), so they are test data and never proof: where they differ from hardware tests or the documents, those decide. Run in CI from a checkout at the pinned commit |
| [JaCzekanski/ps1-tests](https://github.com/JaCzekanski/ps1-tests), at `f727802fead11f1daa7549285548392ef87749cb` (pinned; `build-158/tests.zip` SHA-256 `5de0e82854c1a511697a7ade381c2d778ec4b2fff4a7d7ac79e8098c35eb859b`) | Jakub Czekanski | MIT. A part that it links, PSn00bSDK, is MPL-2.0 | tests for the GPU, GTE, CPU, SPU, CD-ROM, MDEC, timers and DMA, with the reference pictures and logs that ship with them. Before a reference counts as hardware evidence, it is checked per test that it was captured on a console (some are generated, for example `gte/test-all` by gte-fuzz). The repository holds sources only; local runs and CI use the pinned `build-158/tests.zip` release asset verified by SHA-256 |
| AmiDog's PlayStation tests | AmiDog | **not in the repository, and not used now:** no copy with a stated license has been found | would be used only if a copy with a stated license turns up. Then it is run from a folder outside the repository, never committed, and this table says so |
| TAS movies | their authors | to be checked for each | **later.** They were recorded on the console maker's BIOS and will not stay in sync on ours. Our own input logs come first |
| The console's own BIOS, from a dump that an owner made of their own console | | | **local comparison only,** through [forge-firmware](https://github.com/emuforge/forge/tree/main/crates/forge-firmware), watched only at its boundary, and never disassembled; none of its bytes are in the repository. No dump, name, hash or location is in this repository or any published page. The tool is a developer switch that is off by default, and results never come from it |
| Owners' own game discs | | | local checks and sweeps only, on the owners' machines. No game is in the repository or any build |

## What the BIOS rests on

`ps1-bios` is our own and rests on: public documents (above, never the kernel chapter's code), what games and tests are
seen to do at the place where they meet it, and guesses from an agent's training where a game or test confirms them
(allowed by the owner on 2026-12-13, per [the harness's firmware guide](https://github.com/emuforge/harness/blob/main/guides/firmware.md#what-it-rests-on)). The original BIOS is
watched only at its boundary, from owners' own dumps, and never disassembled. None of its bytes are in the repository,
and no value of it is allowed yet (each would be listed here when allowed). Each call goes in with a finding: the game or test that needs it, and what differed.

## Crates that it is built with

`cargo deny check` checks that the license of each is allowed (`deny.toml`).

| Crate | By | License | Used for |
|---|---|---|---|
| [forge](https://github.com/emuforge/forge) (`forge-app`, `forge-c`, `forge-disc`, `forge-state`, `forge-sweep`, `forge-firmware`, `forge-jit-memory`, `forge-libretro`, `forge-wasm`, and the `forge-extra-*` crates) | emuforge | MPL-2.0. `forge-libretro` has libretro's types and numbers from `libretro.h` (MIT, the RetroArch team) | the app, C v0.2 core API, discs, how state is saved, the lab, the firmware watch, executable JIT memory, the libretro core, WebAssembly, and shared extras |
| [ash](https://github.com/ash-rs/ash) | the ash contributors | MIT or Apache-2.0 | Vulkan 1.1 loader and bindings for the optional native GPU backend (`crates/ps1-gpu-vk`, omitted on WebAssembly) |

All seven PlayStation-specific optional extra crates (`extras/ps1-pgxp`, `extras/ps1-texfilter`,
`extras/ps1-truecolor`, `extras/ps1-downsample`, `extras/ps1-deinterlace`, `extras/ps1-mdec-chroma`,
and `extras/ps1-ram8m`) are our own pure-Rust MPL-2.0 implementations with no external third-party
dependencies.

This software is based in part on the work of the Independent JPEG Group (through the `jpeg-encoder` crate, which writes
screenshots).

