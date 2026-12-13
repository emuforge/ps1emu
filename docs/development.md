# Development

You need the Rust toolchain that `rust-toolchain.toml` names.

```
cargo build --release
cargo test --workspace
tools/check.sh          # everything CI runs; before every push
tools/check.sh clippy   # only one of its parts: format, clippy, tests, licenses or markdown
```

`tools/check.sh` also needs two tools:

```
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing

Document how to run `target/release/ps1emu` with a game file, its default controls, any console
settings in the menu, and how to build `ps1emu-libretro` and `ps1emu-wasm` once those crates exist.

## Without a window (`ps1emu-dev`)

```
cargo run --release -p ps1emu-dev -- info
cargo run --release -p ps1emu-dev -- run-exe path/to/test.exe --frames 60 [--dump-vram vram.ppm] [--dump-screen screen.ppm]
```

External CPU tests (`SingleStepTests/r3000`, MIT, pinned commit `51e227447d0b93882a8f13c87c6cee72819efdd3`) run automatically via `cargo test -p ps1-r3000 --test single_step --release` when `PS1_R3000_TESTS` points to the `v1/` directory (passing with a note when absent).

External hardware test EXEs (`JaCzekanski/ps1-tests`, MIT, release `build-158/tests.zip`, SHA-256 `5de0e82854c1a511697a7ade381c2d778ec4b2fff4a7d7ac79e8098c35eb859b`) run directly with `ps1emu-dev run-exe`.

## The lab (`ps1emu-lab`)

Document how to run `ps1emu-lab` (`sweep`, `summary`, `steady`, `identify`) and what identifies a
title in `apps/ps1emu-lab/games.tsv` once the lab exists.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
