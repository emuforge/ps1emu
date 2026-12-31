<p align="center">
  <img src="assets/logo/ps1emu-text.svg" alt="ps1emu" width="420">
</p>

A Sony PlayStation (PS1) emulator in Rust, written from scratch as part of
[emuforge](https://emuforge.org).

`docs/status.md` says what works today.

## Ways to play

- **Standalone app (`ps1emu`):** desktop and mobile builds with `forge-app`'s shared mini-frontend
  in-game pause menu (16 languages matching OS locale automatically, DPI-aware landscape and
  portrait layouts, savestate slot cards with thumbnails, and mouse, keyboard, gamepad, and touch
  navigation).
- **[emuforge frontend](https://emuforge.org/frontend/):** multi-system app for Linux, macOS,
  Windows, Android, and iOS that downloads SHA-256-verified `forge-c` cores on demand and shares
  memory cards and savestates with standalone builds.
- **[emuserver](https://emuforge.org/server/):** self-hosted personal game library server with
  browser play, on-demand disc streaming, Linux DMA-BUF zero-copy server streaming, cross-device
  save and savestate sync, and pairing with the `emuforge` app.
- **[wasmemu](https://emuforge.org/web/):** embeddable WebAssembly player (`<emuforge-player>`,
  `wasmemu-pack`) serving ps1emu's `stable` and `nightly` cores at `wasmemu.emuforge.org` with
  WebGPU/WebGL2 `PS1G` hardware rendering, `forge`'s shared `emuforge-worker.mjs` runtime, and the
  `wasmemu-ui.wasm` overlay.

- **Documentation:** <https://emuforge.org/emulators/ps1emu/docs/>
- **What games do on it:** <https://emuforge.org/emulators/ps1emu/compatibility/>
- **To help,** with an agent or without, start from the
  [harness](https://github.com/emuforge/harness).

ps1emu builds on public hardware research and test suites, which `ATTRIBUTION.md`
credits. You need your own games. None are here, and please do not ask for any.

MPL-2.0 (`COPYING`).
