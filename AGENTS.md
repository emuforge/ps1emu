# ps1emu: rules for agents and humans

ps1emu is a PlayStation emulator core in Rust, part of
[emuforge](https://emuforge.org). Start from the
[harness](https://github.com/emuforge/harness): it has
[the ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md)
that every core keeps, the
[spec](https://github.com/emuforge/harness/blob/main/guides/spec.md) every
emulator meets, the
[rules](https://github.com/emuforge/harness/blob/main/guides/rules.md), how an
emulator is
[ported](https://github.com/emuforge/harness/blob/main/guides/porting.md), and
how it is tested with
[movies](https://github.com/emuforge/harness/blob/main/guides/movies.md), and how
[cores and front ends](https://github.com/emuforge/harness/blob/main/guides/frontends.md)
work together. They all hold here. MUST, SHOULD and MAY are used as in RFC 2119.

- Keep `docs/` (including `docs/overview.md`, `docs/using.md`, `docs/status.md`, `docs/features.md`,
  `docs/development.md`, `docs/releasing.md`, `docs/releases.md`, `docs/architecture.md`,
  `docs/performance.md`, `docs/savestates.md`, `docs/how-it-was-made.md`, and `docs/hw/*.md`) and
  `ROADMAP.md` in sync with code changes in the same piece of work (no HTML, no em dashes, no
  per-game compatibility counts, verified with `forge-docs check .`). Always update
  `docs/releases.md` on `main` before cutting a version tag
  ([documentation](https://github.com/emuforge/harness/blob/main/guides/documentation.md)).
- `ATTRIBUTION.md` names what this derives from. Nothing is ported before its
  license was checked and it is there. The base is source code and a test, and
  its project is not contacted.

## Code

- Every crate has `#![forbid(unsafe_code)]`. A crate that cannot is named here,
  with the reason, and each `unsafe` block says why it is sound:
  - `crates/ps1-gpu-vk/src/vulkan.rs`: calls Vulkan 1.1 C FFI via `ash` (device/buffer/pipeline/queue management and Unix external-memory FD export). The rest of `ps1-gpu-vk` denies `unsafe_code`.
  - `crates/ps1-r3000-jit/src/jit.rs`: enters executable x86_64 code allocated by `forge-jit-memory` and bridges synchronous SysV AMD64 C-ABI helpers back into `Cpu`/`BusState`. The x86_64 encoder (`x64.rs`) forbids `unsafe_code` and `lib.rs` denies `unsafe_code`.
  - `apps/ps1emu/src/lib.rs`: `#[unsafe(no_mangle)] fn android_main` entry point on Android (`feature = "activity"`).
- `crates/ps1emu-core` is a core that others build on, through emuforge's own
  interface. It has no code for libretro or any other front end. Its settings are
  data. A game can be unloaded and another loaded, and several cores can run at
  once.
- It is published as one binary for each platform: standalone, `--core`, a library
  with the C API, and a libretro core. How it is started decides which. The modes
  the app's [basics](https://github.com/emuforge/harness/blob/main/guides/frontends.md#the-basics),
  the menu, the wrapping and the button mapping are forge's, and ps1emu has none of its own.
  The core only gives its controllers and
  their default mapping, as data. The menu overlay is on in standalone mode only.
- The core has the
  [base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base)
  and stays pure. If it is a stepped core, that has rewind and fast forward, from
  forge. Anything else (HD textures, shaders, frame rate changes, cheats) is an
  [extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
  welcome as an optional crate that plugs in, here in `extras/<name>` or elsewhere.
  Nothing in `crates/` depends on it. One that an owner adds is a workspace member that
  the app has through a Cargo feature that is on by default, and is in every build that is
  published; any other has its own workspace and lock file.
- There is one
  [standard build](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-standard-build),
  and its speed is measured automatically. No Cargo feature or environment
  variable may change what the core does or how fast it is; the app's features for
  extras only leave an extra out. **Switches that development
  or sweeps need are kept.** They are off by default, documented with the tests, and
  in no build that is published or measured.
- The core is deterministic. It reads no clock, random source, file or
  environment variable.
- Savestates use forge's `forge-state`. Each section has a version, and older ones are
  still read. A test records each layout.
- Emulate the hardware. Never recognise a game to treat it specially.
- **What the console itself runs is ours.** No BIOS, boot ROM or firmware is needed, shipped or
  used in a test; our replacement is part of the core. The original can be watched, never read:
  from a dump of a developer's own console, in the developer program behind the `firmware`
  feature, with forge's `forge-firmware`
  ([how](https://github.com/emuforge/harness/blob/main/guides/firmware.md)). It is never disassembled,
  none of its bytes are in the repository, and every change to the replacement says what was seen.
- No guessed behavior: a comment says what it rests on (the base, a hardware
  test, a document).
- `//!` on every module and `///` on every public item. Comments say what is
  true now, not how it came to be.

## Tests

- Named as a sentence that must be true. A fix has a test that fails without it.
  No test is weakened to make a check pass.
- A ported part is done when it agrees with the base: traces, hashes of the
  picture, and movies. Test programs are in git only with a license that
  allows it, which goes beside them.
- A test that needs a person's own game passes, with a printed note, when it is
  not there.

- The port is
  [compared with its base](https://github.com/emuforge/harness/blob/main/guides/playbooks/compare-with-base.md),
  and the app is
  [tested as a player sees it](https://github.com/emuforge/harness/blob/main/guides/playbooks/test-app.md).

## BIOS Sweeping and Diagnostics (`ps1emu-dev`)

`apps/ps1emu-dev` is the primary tool for diagnosing individual discs and running large-library BIOS sweeps. Build it in release mode (`cargo build --release -p ps1emu-dev`).

### Single-disc debugging (`boot-disc`)

Use `boot-disc` to reproduce hangs, black screens, audio issues, or playtest savestate bugs offline:

```sh
./target/release/ps1emu-dev boot-disc path/to/game.chd \
  --frames 2400 \
  --state path/to/slot0.state \
  --press 400:10:start \
  --press 700:10:cross \
  --trace-bios \
  --trace-hw \
  --trace-frames \
  --dump-addr 0x80000100 \
  --dump-screen /tmp/screen.ppm \
  --dump-vram /tmp/vram.ppm \
  --dump-wav /tmp/audio.wav
```

- `--frames N`: frames to execute (default `300`).
- `--state <file.state>`: load a `forge-state` savestate before stepping.
- `--press <start:dur:btn1+btn2>`: repeatable active-low button holds (`up`, `down`, `left`, `right`, `cross`/`x`, `circle`/`o`, `square`/`sq`, `triangle`/`tri`, `start`, `select`, `l1`, `r1`, `l2`, `r2`).
- `--trace-bios`: prints the `A0`/`B0`/`C0` call histogram, exception counts, final registers, disassembly around `PC`/`RA`, and kernel table patches. Pair with repeatable `--dump-addr 0xADDR` to dump 24 words around specific RAM addresses.
- `--trace-hw`: prints periodic CD-ROM, timer, `I_STAT`/`I_MASK`, and SPU/audio telemetry.
- `--trace-frames`: prints per-frame video hash, resolution, CD-ROM LBA, audio peak, `I_STAT`, and `PC` to pinpoint exact hang or blackout frames.
- `--dump-screen`, `--dump-vram`, `--dump-wav`: capture final display RGB PPM, full 1024x512 VRAM PPM, and 44.1 kHz stereo PCM audio WAV.

### Multi-threaded library sweeping (`sweep-compare`)

Run `sweep-compare` over a directory of disc images (`.chd`, `.cue`, `.zip`, `.disk1`, `.disk2`) with scripted inputs:

```sh
./target/release/ps1emu-dev sweep-compare /path/to/discs \
  --threads 12 \
  --frames 4500 \
  --region usa \
  --filter "keyword1,keyword2"
```

`--region` accepts `usa`, `eur` (or `pal`), `jpn` (or `japan`), or `all`. `--filter` accepts a comma-separated list of case-insensitive filename substrings. Each disc is classified by video diversity, tail activity, audio activity, CD-ROM progress, IRQ lockups, CPU faults, and TTY timeouts:

- `OK`: built-in `ps1-bios` run looks healthy (`hang_reason` is none).
- `BIOS_GAP`: when comparing against a local reference dump, the reference run is healthy while built-in `ps1-bios` fails. Fix these in `crates/ps1-bios`.
- `HW_BUG`: when comparing against a local reference dump, both runs fail. Investigate shared hardware crates (`ps1-cdrom`, `ps1-gpu`, `ps1-spu`, `ps1-mdec`, `ps1-r3000`, `ps1-gte`, or `ps1emu-core`) rather than patching around hardware bugs in `ps1-bios`.
- `WARN`: built-in run without a reference dump (or unexpected mismatch) flagged a hang, fault, stuck IRQ, low audio, or blackout reason (`STALLED_PC`, `CPU_FAULT`, `STUCK_IRQ`, `NO_VIDEO`, `BLACK_TAIL`, `FROZEN_TAIL`, `LOW_AUDIO`).

### Local BIOS boundary comparison (`--features firmware`)

`apps/ps1emu-dev` provides an opt-in `firmware` Cargo feature (disabled by default, never enabled in `ps1emu`, `ps1emu-libretro`, `ps1emu-lab`, `ps1emu-wasm`, CI, or any published release) backed by `forge-firmware`:

```sh
cargo build --release -p ps1emu-dev --features firmware

./target/release/ps1emu-dev compare-bios path/to/game.chd --firmware /path/to/own_dump.bin --frames 600
./target/release/ps1emu-dev boot-disc path/to/game.chd --firmware /path/to/own_dump.bin --frames 2400
./target/release/ps1emu-dev sweep-compare /path/to/discs \
  --threads 12 --frames 4500 --region all \
  --firmware /path/to/own_usa_dump.bin \
  --firmware-pal /path/to/own_eur_dump.bin \
  --firmware-jpn /path/to/own_jpn_dump.bin
```

Strict rules for every developer and agent using `--features firmware`:

- **Own console dump only:** only use a 512 KiB dump made from your own PlayStation console.
- **Watch the boundary only:** never disassemble, decompile, inspect, or copy code, strings, tables, or bytes from any console dump.
- **Keep dumps out of git and logs:** never commit or post BIOS bytes, filenames, filesystem paths, or hashes anywhere in the repository, issues, PRs, or docs.
- **Document and test every fix:** record every observed BIOS finding in `docs/hw/bios.md` (naming what hardware/kernel boundary behavior differed, without game compatibility tallies) and add a regression unit test in `crates/ps1-bios` that fails without the fix.

## Working

- What knows no console and the next emulator needs is made in forge or the
  harness, in the same piece of work, and not here.
- Commit each milestone as it is built (scaffold and license, CPU/bus, each
  hardware subsystem with its `docs/hw/` page, BIOS or firmware replacement,
  app/lab/packages, playtest fixes, and each optimization pass) once its tests
  pass. Never squash or bundle the build into a single commit.
- `tools/check.sh` (format, clippy, tests, bins, licenses, markdown) MUST pass
  before every push. Say which checks ran, and which did not.
- Documentation and comments describe what is there, without diaries.
- No AI attribution lines in commits. No comparison with another project.
