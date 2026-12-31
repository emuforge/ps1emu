# Using ps1emu

How to run PlayStation games, configure controls, pause menu, and settings, manage savestates and
memory cards, and use ps1emu standalone or across the emuforge ecosystem (emuforge frontend,
emuserver, wasmemu, libretro, and `forge-c`).

## Standalone app and the emuforge ecosystem

- **Standalone app (`ps1emu`):** runs discs and PS-X executables directly with `forge-app`'s
  shared mini-frontend in-game pause menu, localized into 16 languages matching the OS locale
  automatically, with DPI-aware landscape and portrait layouts, savestate slot cards with
  thumbnails, and full mouse, keyboard, gamepad, and touch navigation.
- **[emuforge frontend](https://emuforge.org/frontend/):** multi-system app for Linux, macOS,
  Windows, Android, and iOS that downloads SHA-256-verified `forge-c` cores on demand and shares
  memory cards and savestates with standalone builds.
- **[emuserver](https://emuforge.org/server/):** self-hosted personal game library server with
  browser play, on-demand disc streaming, Linux DMA-BUF zero-copy server streaming (3-slot async
  ring), cross-device save and savestate sync, and pairing with the `emuforge` app.
- **[wasmemu](https://emuforge.org/web/):** embeddable WebAssembly player (`<emuforge-player>`,
  `wasmemu-pack`) serving ps1emu's `stable` and `nightly` cores at `wasmemu.emuforge.org` with
  WebGPU/WebGL2 `PS1G` hardware rendering, `forge`'s shared `emuforge-worker.mjs` runtime, and the
  `wasmemu-ui.wasm` overlay.

## Starting a game

ps1emu plays PlayStation (PS1) disc images in `.chd`, `.cue` (with `.bin`), `.zip`, and
`.disk1`/`.disk2` formats, as well as standalone PS-X executables (`.exe`). Your game files are
only read.

**No console BIOS file is required:** ps1emu boots discs directly with its built-in PlayStation
BIOS ([the BIOS](hw/bios.md)).

- **Graphical picker:** start `ps1emu` with no arguments (from your desktop menu, Finder/Dock on
  macOS, or the app icon on Android/iOS) to open the system file picker.
- **Command line:**

```sh
ps1emu path/to/game.chd [options]
```

On Linux, make a downloaded AppImage executable first:

```sh
chmod +x ps1emu-*.AppImage
./ps1emu-*.AppImage path/to/game.chd
```

Common command-line options (shared across `forge-app` emulators):

| Option | Effect |
|---|---|
| `--data-dir DIR` | Override the data folder (memory cards, states, screenshots, settings) |
| `--fullscreen` | Start in fullscreen and save the setting |
| `--volume N` | Set output volume (`0` to `100`) for this run |
| `--cpu NAME` | Select CPU execution mode for this run (`automatic`, `jit`, `interpreter`) |
| `--state N\|FILE` | Start directly from savestate slot `0`..`9` or a `.state` file |
| `--log LEVEL` | Log verbosity: `off`, `error`, `warn`, `info` (default), `debug`, `trace` |
| `--frames N` | Exit after `N` frames (for automated runs) |
| `--screenshot-at N` | Save a screenshot at frame `N` |
| `--screenshot-dir DIR` | Directory for screenshots (default: `screenshots/` in the data folder) |
| `--control[=PATH]` | Open a local Unix control socket alongside the window |
| `--core` | Run headless-menu mode driven by JSON over stdin/stdout for a front end |
| `--install-desktop` | Install the Linux desktop entry and icon in `~/.local/share` |
| `--install-libretro DIR` | Copy the companion libretro core library and `.info` file into `DIR` |
| `--version`, `--help` | Print build version/commit or command-line help |

## Controls

Two PlayStation controller ports are supported (Port 1 defaults to DualShock Analog; Port 2
defaults to None and can be switched to DualShock Analog or Digital Pad from the Controls menu).
USB and Bluetooth gamepads connect automatically via `gilrs`. Every button and analog stick axis
can be customized from the menu's **Controls** page and is saved to `controls.txt`.

### Emulator hotkeys

| Key / Input | Action |
|---|---|
| `F1`, `Escape`, or gamepad Guide button | Open or close the menu (pauses the game) |
| `F2` / `F4` | Save / load state in the current slot |
| `F6` / `F7` | Previous / next savestate slot (`0` to `9`) |
| `F9` | Console hardware Reset button |
| `Tab` (hold) | Fast forward |
| `F11`, `Alt+Enter`, or double-click | Toggle fullscreen |
| `F12` | Save a JPEG screenshot |

### Default PlayStation controller mapping

| Gamepad (by position) | PlayStation controller |
|---|---|
| D-pad | D-pad (Up, Down, Left, Right) |
| Left stick / Right stick | Left / Right analog sticks |
| South / East / West / North | Cross / Circle / Square / Triangle |
| `L1` / `R1` / `L2` / `R2` | L1 / R1 / L2 / R2 |
| `L3` / `R3` | L3 / R3 (stick clicks) |
| Select / Start | Select / Start |

On a touch screen, the emuforge app shows the Digital Pad, and goes over to the DualShock when the
game turns its sticks on. **Controls → Touch** has either of them by hand. The DualShock's **ANALOG**
button turns the sticks on in a game that leaves that to the player; on a gamepad or keyboard, map
`analog` to a button.

Keyboard bindings can be viewed and remapped per port on the **Controls** menu page. DualShock
rumble motors (`strong_low` and `weak_high`) map to connected gamepads when Rumble is enabled.

## Settings

The menu provides shared `forge-app` settings (Fullscreen, Aspect, Integer scale, VSync, Show FPS,
Volume, Rumble) plus the PlayStation settings below (defined in `apps/ps1emu/src/lib.rs`). All
optional extras default to Off (or stock hardware behavior) with zero overhead while disabled.

| Setting | Values (default first) | Applies | Notes |
|---|---|---|---|
| CPU | `Automatic`, `JIT`, `Interpreter` | Immediately | Native x86-64 Unix only; `Automatic` uses the cycle-exact `ps1-r3000-jit` (including with `PGXP = Memory` and `PGXP = Memory + CPU`) |
| GPU | `Automatic`, `GPU (Vulkan)`, `CPU (Software)` | Immediately | Native builds only; `Automatic` prefers Vulkan 1.1 and falls back to exact 1x CPU software |
| Render scale | `1x`, `2x`, `3x (720p)`, `4x`, `5x (1080p)`, `6x (1440p)`, `8x`, `9x (4K)` | Immediately | Native Vulkan (`1x`-`9x`) and WebAssembly WebGPU/WebGL2 (`1x`-`8x`); automatically clamped to the active GPU's 2D image/framebuffer limit; `1x` matches the software GPU bit-for-bit |
| Texture filtering | `Nearest`, `Bilinear` | Immediately | Vulkan and WebAssembly WebGPU/WebGL2 GPU at `2x`+ |
| Advanced texture filter | `Off`, `Bilinear (No Edge Bleed)`, `Bilinear (3D Only)`, `3-Point`, `xBR`, `JINC2` | Immediately | Vulkan and WebAssembly WebGPU/WebGL2 extra (`ps1-texfilter`); overrides base Texture filtering when not `Off` |
| Anisotropic filtering | `Off`, `2x`, `4x`, `8x`, `16x` | Immediately | Vulkan and WebAssembly WebGPU/WebGL2 GPU at `2x`+ |
| Anti-aliasing (FXAA) | `Off`, `On` | Immediately | Native Vulkan post-process pass |
| Downsampling (SSAA) | `Off`, `Box (1x SSAA)`, `Adaptive` | Immediately | Vulkan and WebAssembly WebGPU/WebGL2 extra (`ps1-downsample`); box-averages upscaled output back to 1x (or 240p/480i adaptively) |
| Color depth & dithering | `Native (15-bit + Dither)`, `Scaled Dithering (15-bit)`, `15-bit (No Dither)`, `True Color (24-bit)` | Immediately | Extra (`ps1-truecolor`); works on both Vulkan and CPU software GPU |
| PGXP | `Off`, `Memory`, `Memory + CPU` | Immediately | Extra (`ps1-pgxp`); sub-pixel GTE vertex precision (`Memory` and `Memory + CPU` both run on the native JIT and interpreter) |
| PGXP perspective correction | `Off`, `On` | Immediately | Perspective-correct `1/z` UV and Gouraud interpolation when PGXP is active |
| PGXP culling correction | `Off`, `On` | Immediately | Re-evaluates GTE `NCLIP` with float coordinates when PGXP is active |
| PGXP depth buffer (experimental) | `Off`, `On` | Immediately | Per-pixel Z-buffer test on Vulkan (`scale > 1`); off by default because games using painter's-algorithm skyboxes or layered 2D banners can clip behind closer fake Z |
| Region | `Auto`, `NTSC (60 Hz)`, `PAL (50 Hz)` | On reset | `Auto` detects region from the disc license sector or filename |
| Main RAM | `2 MiB (Stock)`, `8 MiB (Expanded)` | On reset | Extra (`ps1-ram8m`); devkit/homebrew 8 MiB linear Main RAM mode |
| Port 1 | `DualShock (Analog)`, `Digital Pad`, `None` | Immediately | On Controls page |
| Port 2 | `None`, `DualShock (Analog)`, `Digital Pad` | Immediately | On Controls page |
| Analog mode | `Auto (Game)`, `Force Analog`, `Force Digital` | Immediately | On Controls page; overrides DualShock red-LED mode unless locked by software |
| Turbo Cross / Turbo Circle | `Off`, `15 Hz`, `10 Hz`, `6 Hz`, `4 Hz` | Immediately | On Controls page (`forge-extra-autofire`) |
| Overscan | `Off`, `Vertical`, `Horizontal`, `Both` | Immediately | Border cropping (`forge-extra-overscan`) |
| NTSC / Composite blend | `Off`, `Color Bleed (Dither Blend)`, `Composite`, `S-Video`, `RGB` | Immediately | Runs on the GPU (`ntsc.comp`) with Vulkan so zero-copy stays active; falls back to CPU (`forge-extra-ntsc`) in software mode |
| FMV chroma smoothing | `Off`, `On` | Immediately | Extra (`ps1-mdec-chroma`); bilinear 4:2:0 chroma upsampling for MDEC FMVs |
| Deinterlacing | `Off`, `Bob`, `Weave`, `Adaptive`, `Force Progressive` | Immediately | Runs `Bob`, `Weave`, and 3-field `Adaptive` on the GPU (`deinterlace.comp`) with Vulkan so zero-copy stays active; falls back to CPU (`ps1-deinterlace`) in software mode |

## Data directory, memory cards, and savestates

Default location: `$XDG_DATA_HOME/ps1emu` (or `~/.local/share/ps1emu`) on Linux,
`~/Library/Application Support/ps1emu` on macOS, standard app data storage on Windows, and
app-private storage on Android and iOS. Use `--data-dir DIR` to override.

| Path | Contents |
|---|---|
| `settings.txt`, `controls.txt` | Saved menu settings and controller bindings (`name = value`) |
| `cards/` | Per-game 128 KiB PlayStation memory card images (`bu00:` slot 1 and `bu10:` slot 2) |
| `states/<game id>/` | Ten savestate slots (`slot0.state`..`slot9.state` and `slotN.bmp` thumbnails) |
| `screenshots/` | Screenshots captured with `F12` |

See [Savestates](savestates.md) for the `PS10` section layout, backward-compatibility rules, and
memory card backup behavior on state load.

## Platform notes

- **Linux (x86-64 and arm64, glibc and musl):** Published as `.AppImage` and `.tar.gz` standalone
  packages, plus libretro/`forge-c` zips and lab tarballs. When the Vulkan GPU backend and OpenGL
  share the same GPU with external-memory/semaphore extensions, frames present with zero CPU copy.
  `ps1-r3000-jit` is enabled automatically on x86-64 Unix hosts.
- **macOS (Apple silicon `arm64`, macOS 12+):** Unpack `ps1emu.app` from
  `ps1emu-arm64-macos.zip`. `libMoltenVK.dylib` is bundled inside `Contents/Frameworks`, so Vulkan
  works out of the box with no separate Vulkan SDK (falling back to exact 1x CPU software if
  needed). Pre-releases are ad-hoc signed; allow once in Privacy & Security or run
  `xattr -dr com.apple.quarantine /Applications/ps1emu.app`.
- **iOS (`arm64`):** Published as an unsigned/ad-hoc `.ipa` (bundling `MoltenVK.framework`) for
  sideloading, plus `ps1emu_core.framework` (`forge-c`) for multi-system front ends.
- **Windows (`x86_64`):** Portable `.zip` with `ps1emu.exe` (static MSVC CRT) and companion
  `ps1emu_libretro.dll`. Uses Vulkan 1.1 when a Vulkan driver is available or falls back to the
  exact 1x CPU software GPU.
- **Android (`arm64`):** Install the signed `.apk`. Games are selected via Android's document
  picker.
- **WebAssembly (`wasm32`):** Runs in any modern browser with zero host imports via
  `ps1emu-wasm32.zip` (`ps1emu.wasm`, `ps1emu.json`, `emuforge-wasm.mjs`, `emuforge-wasm.d.ts`,
  `emuforge-gpu.mjs`, `emuforge-gpu.d.ts`, `emuforge-worker.mjs`, and `ps1emu-gpu.mjs`). Uses
  the portable interpreter and emits `PS1G` hardware GPU command packets (`ps1-gpu-packet`) for
  WebGPU / WebGL2 acceleration (1x..8x internal resolution scaling, PGXP perspective & depth
  buffer, 24-bit True Color, texture filtering, hardware anisotropy, and SSAA downsampling) while
  falling back cleanly to the exact 1x CPU software GPU when no GPU host is active. Served on
  `stable` and `nightly` channels at `wasmemu.emuforge.org` for [wasmemu](https://emuforge.org/web/)
  alongside the `wasmemu-ui.wasm` overlay.

## In a libretro or `forge-c` front end

`apps/ps1emu-libretro` builds a single dynamic library exporting both libretro (`retro_*`) and
emuforge C v0.7 (`emuforge_*`) interfaces, with embedded PlayStation controller SVG/layout assets
and deterministic disc/EXE identification. The [emuforge frontend](https://emuforge.org/frontend/)
and [emuserver](https://emuforge.org/server/) load this core directly and share memory cards and
savestates with standalone builds.

To install the companion libretro library and `.info` file from a desktop package into RetroArch:

```sh
ps1emu --install-libretro ~/.config/retroarch/cores
```

Standalone libretro archives are also published on the
[releases page](https://github.com/emuforge/ps1emu/releases) for Linux (x86-64 and arm64, glibc
and musl), macOS (arm64), Windows (x86-64), and Android (arm64), alongside the iOS
`ps1emu_core.framework` (`forge-c`) archive.

In libretro mode:

- The front end owns the window, audio output, gamepads, savestates, and menu; ps1emu's settings
  appear as core options (`ps1emu_*`).
- DualShock rumble maps to the front end's rumble interface.
- Per-game 128 KiB memory card files live in the front end's save directory.
