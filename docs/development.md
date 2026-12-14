# Development

You need the Rust toolchain that `rust-toolchain.toml` names.

```sh
cargo build --release --workspace
cargo test --workspace
tools/check.sh          # everything CI runs; before every push
tools/check.sh clippy   # only one of its parts: format, clippy, tests, licenses or markdown
```

`tools/check.sh` also needs two tools:

```sh
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing (`ps1emu`, `ps1emu-libretro`, and `ps1emu-wasm`)

Build and run the standalone desktop app with a disc image (`.chd`, `.cue`, `.zip`, `.disk1`/`.disk2`) or PS-X `.exe`:

```sh
cargo build --release -p ps1emu
./target/release/ps1emu path/to/game.chd
./target/release/ps1emu path/to/game.chd --state path/to/slot0.state
```

No PlayStation BIOS file is required: `ps1emu` boots discs with its built-in `ps1-bios` implementation.

- **Controls:** Gamepad maps standard D-pad, Left/Right analog sticks, Cross (south), Circle (east), Square (west), Triangle (north), L1/R1/L2/R2, L3/R3, Select, and Start. Every button and axis can be remapped from the menu overlay (`Esc`).
- **Settings:** Region (`Auto`, `NTSC (60 Hz)`, `PAL (50 Hz)`), Port 1/2 device (`DualShock (Analog)`, `Digital Pad`, `None`), analog mode override, and default-built optional extras (`Turbo Cross`, `Turbo Circle`, `Overscan`, `NTSC / Composite blend`, all off by default). Native builds also expose live-switchable `CPU` (`Automatic`, `JIT`, `Interpreter` on x86_64 Unix), `GPU` (`Automatic`, `Vulkan`, `CPU (Software)`), `Render scale` (`1x`, `2x`, `4x`), `Texture filtering` (`Nearest`, `Bilinear`), `Anisotropic filtering` (`Off`, `2x`, `4x`, `8x`, `16x`), and `FXAA`; these native-only settings are omitted on WebAssembly.
- **Saves and savestates:** Two 128 KiB memory card slots (`bu00:` and `bu10:`) persist per game under the app data directory, alongside 10 savestate slots (`slot0.state` through `slot9.state`). Loading a savestate never overwrites memory card saves.
- **Libretro / C API core:** Build the shared library (`libps1emu_libretro.so`, `.dylib`, or `.dll`) with:

```sh
cargo build --release -p ps1emu-libretro
```

- **WebAssembly core (`ps1emu-wasm`):** Build the standalone zero-import `wasm32-unknown-unknown` module (`target/wasm32-unknown-unknown/release/ps1emu_wasm.wasm`, loaded in browsers via `forge-wasm`'s `js/emuforge-wasm.mjs`) with:

```sh
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown -p ps1emu-wasm
```

## Headless diagnostics and sweeping (`ps1emu-dev`)

`ps1emu-dev` runs hardware tests, single-disc debugging traces, savestate replays, and multi-threaded library sweeps without opening a window.

```sh
cargo build --release -p ps1emu-dev
./target/release/ps1emu-dev info
./target/release/ps1emu-dev disc-info path/to/game.chd
./target/release/ps1emu-dev run-exe path/to/test.exe --frames 120 [--dump-vram vram.ppm] [--dump-screen screen.ppm]
```

### Booting and debugging a disc (`boot-disc`)

```sh
./target/release/ps1emu-dev boot-disc path/to/game.chd \
  --frames 2400 \
  --press 400:10:start \
  --press 700:10:cross \
  --trace-bios \
  --trace-hw \
  --trace-frames \
  --dump-screen /tmp/screen.ppm \
  --dump-vram /tmp/vram.ppm \
  --dump-wav /tmp/audio.wav
```

Useful debugging and backend flags (on `boot-disc` and `run-exe`):

- `--cpu interp|jit|auto` selects the CPU runner (default `interp`; `jit` and `auto` enable the cycle-exact native x86_64 Unix JIT and print a `jit:` diagnostic summary).
- `--gpu cpu|vulkan|auto` selects the GPU backend (default `cpu`), paired with `--scale 1|2|4`, `--filter nearest|bilinear`, `--anisotropy 1|2|4|8|16`, and `--fxaa` when using Vulkan.
- `--state <file.state>` loads a standalone `forge-state` savestate (such as a playtest `slot0.state`) before stepping `--frames` frames with `--press` inputs, making playtest bugs directly reproducible offline.
- `--press <start:dur:btn1+btn2>` schedules active-low button holds (repeatable; buttons: `up`, `down`, `left`, `right`, `cross`/`x`, `circle`/`o`, `square`/`sq`, `triangle`/`tri`, `start`, `select`, `l1`, `r1`, `l2`, `r2`).
- `--trace-bios` prints the A0/B0/C0 call histogram, exception counts, final registers, instruction disassembly around `PC` and `RA`, and any kernel table patches. Combine with `--dump-addr 0xADDR` (repeatable) to inspect specific RAM locations.
- `--trace-hw` prints periodic CD-ROM, root timer, and SPU summaries (including `I_STAT`, `I_MASK`, audio peak, clipping, and SPU voice/reverb state).
- `--trace-frames` prints per-frame hashes, display resolution, CD-ROM LBA, audio peak, `I_STAT`, and `PC` to pinpoint freezes, blackouts, or frame pacing issues.

### Multi-threaded telemetry sweeps (`sweep-compare`)

`sweep-compare` runs a directory of disc images across worker threads with scripted title-screen inputs (Start/Cross/D-pad pulses) and classifies each run by video diversity, tail activity, audio activity, CD-ROM progress, IRQ lockups, CPU faults, and TTY hardware timeouts:

```sh
./target/release/ps1emu-dev sweep-compare /path/to/discs \
  --threads 12 \
  --frames 4500 \
  --region usa \
  --filter "keyword1,keyword2"
```

### Optional local BIOS boundary comparison (`--features firmware`)

For local BIOS boundary verification, `apps/ps1emu-dev` provides an opt-in `firmware` Cargo feature (disabled by default, never included in `ps1emu`, `ps1emu-libretro`, `ps1emu-lab`, `ps1emu-wasm`, CI, or releases). When built locally with `--features firmware`, a developer who owns a console dump may run it as an opaque black-box reference to compare observable hardware/memory/screen behavior against `ps1-bios`:

```sh
cargo build --release -p ps1emu-dev --features firmware

# Compare a single disc against a local dump at the BIOS boundary (forge-firmware)
./target/release/ps1emu-dev compare-bios path/to/game.chd --firmware /path/to/own_dump.bin --frames 600

# The same for a call a game only reaches after input: skip the boot, then hold buttons
# on frames counted from power-on, as `boot-disc --press` counts them
./target/release/ps1emu-dev compare-bios path/to/game.chd --firmware /path/to/own_dump.bin \
  --boot-frames 680 --frames 1200 --only 0xA051 --press 700:12:start --press 760:12:cross

# Run a single disc with a local dump for side-by-side frame/audio comparison
./target/release/ps1emu-dev boot-disc path/to/game.chd --firmware /path/to/own_dump.bin --frames 2400

# Side-by-side multi-threaded sweep classifying OK, BIOS_GAP (reference ok, built-in fails),
# HW_BUG (both fail), and WARN
./target/release/ps1emu-dev sweep-compare /path/to/discs \
  --threads 12 --frames 4500 --region usa --firmware /path/to/own_usa_dump.bin
```

`sweep-compare` also accepts `--firmware-pal` and `--firmware-jpn` for PAL and NTSC-J sweeps. Never disassemble, inspect, or copy code or bytes from any console dump, and never commit dump paths, filenames, or hashes.

### External hardware test suites

- External CPU tests (`SingleStepTests/r3000`, MIT, pinned commit `51e227447d0b93882a8f13c87c6cee72819efdd3`) run automatically via `cargo test -p ps1-r3000 --test single_step --release` when `PS1_R3000_TESTS` points to the `v1/` directory (passing with a note when absent).
- External hardware test EXEs (`JaCzekanski/ps1-tests`, MIT, release `build-158/tests.zip`, SHA-256 `5de0e82854c1a511697a7ade381c2d778ec4b2fff4a7d7ac79e8098c35eb859b`) run directly with `ps1emu-dev run-exe`.
- Reproducible performance measurements, `perf stat` commands, and equivalence verification live in [Performance](performance.md).

## The lab (`ps1emu-lab`)

`ps1emu-lab` connects `ps1emu-core` to `forge-sweep` for automated compatibility sweeps and publishing:

```sh
cargo build --release -p ps1emu-lab
./target/release/ps1emu-lab identify path/to/game.chd
./target/release/ps1emu-lab sweep /path/to/discs
./target/release/ps1emu-lab summary
```

Supported inputs are `.chd`, `.cue`, `.disk1`/`.disk2`, and `.exe`. Titles are identified in `apps/ps1emu-lab/games.tsv` by the `forge-app` hash of the disc boot metadata (`SYSTEM.CNF` + boot executable header) or raw PS-X EXE.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
