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

Document only the subcommands, flags, and Cargo features that `ps1emu-dev` actually implements
(`run`, `core`, `verify`, `reload`, `shot`, and comparing two builds with `forge`'s
`tools/builds.py`). If this console has a BIOS, boot ROM, or firmware replacement and `ps1emu-dev`
implements the opt-in `firmware` Cargo feature (`--features firmware` with `compare`), document
that here per [the harness's firmware rules](https://github.com/emuforge/harness/blob/main/guides/firmware.md).

## The lab (`ps1emu-lab`)

Document how to run `ps1emu-lab` (`sweep`, `summary`, `steady`, `identify`) and what identifies a
title in `apps/ps1emu-lab/games.tsv` once the lab exists.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
