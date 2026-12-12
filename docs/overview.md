# PlayStation games, with a BIOS of our own

ps1emu is being written to play PlayStation (PS1) games from their disc images (CUE with BIN, CHD or ZIP), as
a standalone program, a libretro core and in a web browser. **Nothing runs yet.** [Status](status.md) says what
works.

**There is no console BIOS to supply.** Emulators of this console usually ask the player for one. ps1emu has its own,
written for it ([the BIOS](hw/bios.md)), so that your own game is the only file it needs. The original BIOS is used
only by the developers, from a dump of their own console, to compare how a game meets it, and no build that is
published can load it.

## Where it comes from

ps1emu is our own implementation, written from scratch in Rust from public documentation and tests. **It has no base:
it is not a port of any other emulator,** and no other emulator's code is in it. Our code is MPL-2.0. It is not called a
clean room: AI agents write it with a person, and what they learned in their training cannot be ruled out.
[The credits](../ATTRIBUTION.md) have the whole list, with licenses.

It rests on the work of people who found out how this console works and wrote it down for everybody. Thank you:

- **Martin "nocash" Korth,** and the maintainers and contributors of **psx-spx**, for the PlayStation specifications that most of the
  hardware pages will rest on. psx-spx says of itself that it is not a clean-room document, and that part of it came from the console maker's
  confidential documents. We take only facts from it, and never the lines of kernel code in its kernel chapter.
- **Jakub Czekanski,** for ps1-tests (MIT), the tests for the console's hardware, and the **authors of SingleStepTests/r3000** (MIT), for the
  one-instruction tests of the processor.
- **Ecma International,** for the public standards of discs and their file system.

If somebody is missing or something is wrong, please say so: that comes first.

## What we added

Nothing yet: there is no code. [Features](features.md) and [the roadmap](../ROADMAP.md) have the plan. Each thing that
is true is added here, with a link to its page.

