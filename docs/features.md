# Features

ps1emu has the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base)
that every emuforge core has, and emulates the PlayStation's hardware. **State** is
*done*, *planned*, *to be surveyed*, *later*, or *not for this console* with the reason.
*Done* means that it is there and was tried. It does not mean that every case was tested.

## The base

| Feature | State |
|---|---|
| One binary with standard wrapping: standalone, `--core`, C API, libretro, and WebAssembly | done |
| A game from its file on the command line, and the base's options (`--fullscreen`, `--state`, `--data-dir`, `--log`, `--version`, `--help` and the unattended ones) | done |
| The shared `forge-app` mini-frontend pause menu (16 languages matching OS locale, DPI-aware landscape/portrait layouts, savestate slot cards with thumbnails, controls, settings, reset, and quit) | done |
| Window and fullscreen, aspect ratio, integer scaling, VSync, frame rate on screen, screenshots | done |
| Sound and volume | done |
| Gamepads on every port, plugged in at any time, and the keyboard | done |
| Standard button mapping, with every control able to be mapped again | done |
| The console's own saves: memory cards of 128 KiB, one per game by default, or shared, or none, in two slots | done (per-game two-slot 128 KiB cards); shared/none options planned |
| Ten savestate slots for each game, with pictures, and starting from a state. Loading a savestate never loses memory card data | done |
| Settings kept between runs, and changed while a game runs | done |
| Rewind and fast forward, from forge's shared implementation, which is not there yet (a stepped core) | planned |
| Render scale (a console that draws in 3D): 1x exact software, 1x-9x on the Vulkan 1.1 hardware graphics/compute backend, and 1x-8x on WebAssembly via `ps1-gpu-packet` (`PS1G`) + `ps1emu-gpu.mjs` (WebGPU / WebGL2) | done |
| Antialiasing (FXAA) and anisotropic filtering (2x to 16x) on the Vulkan backend | done |
| Texture filtering of the upscaled picture: nearest, bilinear | done |
| A widescreen setting of the console's own | not for this console: it has none. See [Extras](#extras) |
| Rumble, with a setting to turn it off | planned: the analog controller's motors. It stops while the menu is open |
| The drive's own speed: authentic, or fast loading | done (authentic speed); fast-loading option planned |
| A choice of ways to run the CPU (`--cpu`): interpreter everywhere, plus cycle-exact native x86_64 Unix JIT (`Automatic` / `JIT` / `Interpreter` in native settings, live-switchable; omitted on WebAssembly and unsupported hosts) | done |
| Asking the host for its performance profile | done on Android (ADPF performance hints via `forge-app`); other hosts to be surveyed |
| Streaming from a server | done: `ps1-gpu-vk` hands a streaming host (`emuserver-session`) each frame through a 3-slot async Linux DMA-BUF ring (`forge-c` `dmabuf_push`/`dmabuf_wait`, with `show_dmabuf` fallback), overscan crop included, encoding without reading pixels back, alongside on-demand disc streaming |

## The console's hardware

| Hardware | State |
|---|---|
| The processor (MIPS R3000A, its system coprocessor, instruction cache and scratchpad) and the GTE | done |
| The GPU, drawn exactly, at 1x, in software: its commands, 1 MiB of video memory, the four semi-transparency modes, dithering, the mask bit, 15 and 24-bit display, interlaced video | done |
| The sound unit: 24 voices, ADPCM, the hardware's own 4-point Gaussian interpolation, envelopes, pitch modulation, noise, reverb, and the CD and XA mix | done |
| The movie decoder (MDEC) | done |
| The CD-ROM controller on forge's discs, data in Mode 2 Form 1 and 2, XA audio, CD-DA, and the position reports | done |
| DMA (all seven channels), the three root counters, the interrupt controller | done |
| Controller port: digital pad, analog controller with rumble, mouse, light gun (best effort), and the multitap | done (digital pad and DualShock analog); mouse, light gun, and multitap planned (the order in [the roadmap](../ROADMAP.md)) |
| Memory cards, of 128 KiB | done |
| Disc formats: CUE with BIN (`MODE2/2352`), CHD and ZIP, through forge-disc; PBP planned later | done (CUE/BIN, CHD, ZIP, renamed `.disk1`/`.disk2`); PBP planned later |
| Multi-disc games: a playlist (`.m3u`) opens as one game and the disc can be changed while it runs | done in front ends, in the browser and by the `insert_disc` call. The app's own menu and libretro's disc control do not have it yet |
| The discs' subchannel Q data, and the `.sbi` files that carry it for some discs | done (shared in `forge-disc`: `.sbi` sidecars for `.chd`/`.cue`/`.zip`, bundled `.sbi` inside `.zip`, and embedded CHD `SUBTYPE:RW` / `RW_RAW` subchannels) |
| Each region: NTSC-U, NTSC-J and PAL, found from the disc (60 Hz and 50 Hz) | done |
| Our own BIOS (`ps1-bios`), with our own font: no console BIOS file is ever needed | done ([how](hw/bios.md)) |
| Deinterlacing of the 480i modes: bob, weave, motion-adaptive, and force progressive | done (`extras/ps1-deinterlace`) |
| The expansion port, serial link and Pocketstation | not for the first release; to be surveyed |
| Arcade boards built on the PlayStation | not for this console: they are other machines |
| How a game is identified (for the lab): the serial in `SYSTEM.CNF` (in the form `SLUS-00594`; the final format is fixed with the database), and the SHA-1 of the boot program where there is none | done (lab hash of disc boot metadata / EXE); serial alignment fixed when the compatibility database is made |

## Extras

Everything else is an
[extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
an optional crate that plugs in. The owner has decided these. **Each default-built extra is
in the standard build behind a Cargo feature of the app that is on by default, is off in the settings
by default, and must have no measurable cost while it is off** (the speed standard measures it).

| Extra | Crate | Standalone | libretro | WebAssembly | State |
|---|---|---|---|---|---|
| PGXP: geometry precision, perspective-correct textures/color, culling correction, vertex cache, and optional depth buffer | `extras/ps1-pgxp` | yes | yes | yes (WebGPU/WebGL2 `PS1G` + GTE/RAM tracking) | default-built, off by default. Zero-cost hooks on GTE, CPU/bus, DMA2, JIT, `ps1-gpu-vk`, and `ps1-gpu-packet`. Depth buffer is experimental (off by default; breaks games such as Crash Bandicoot that place skyboxes at closer fake Z than level geometry). *Done* |
| True color: 24-bit shading/blending and scaled/disabled dithering | `extras/ps1-truecolor` | yes | yes | yes | default-built, off by default. Works on both `ps1-gpu-vk` and CPU software (`ps1-gpu`). *Done* |
| FMV chroma smoothing (MDEC bilinear 4:2:0 chroma upsampling) | `extras/ps1-mdec-chroma` | yes | yes | yes | default-built, off by default. Zero-cost `YuvToRgbHook` on `ps1-mdec`. *Done* |
| 480i deinterlacing (Bob, Weave, Motion-Adaptive) and Force Progressive | `extras/ps1-deinterlace` | yes | yes | yes | default-built, off by default. Preserves zero-copy Vulkan fast path for 240p and Force Progressive. *Done* |
| 8 MiB Main RAM expansion | `extras/ps1-ram8m` | yes | yes | yes | default-built, off by default (`at_reset`). Supported across bus, DMA, BIOS, JIT, and `PS10` v3 savestates. *Done* |
| Sprite-safe and advanced texture filtering (Bilinear No Edge Bleed, Bilinear 3D Only, 3-Point, xBR, JINC2) | `extras/ps1-texfilter` | yes | yes | yes (WebGPU/WebGL2 `PS1G`) | default-built, off by default. Zero-extra-byte UV clamp bounds on `ps1-gpu-vk` and `ps1emu-gpu.mjs`. *Done* |
| Supersampling / downsampling (Box 1x SSAA and Adaptive) | `extras/ps1-downsample` | yes | yes | yes (WebGPU/WebGL2 `PS1G`) | default-built, off by default. Compute-shader RGB8 box SSAA on `ps1-gpu-vk` (including 24-bit True Color) and shader pass on `ps1emu-gpu.mjs`. *Done* |
| Overscan cropping | `forge-extra-overscan`, from forge | yes | yes | yes | default-built, off by default. *Done* (standalone and libretro) |
| NTSC composite filter | `forge-extra-ntsc`, from forge | yes | skipped: RetroArch has shaders | yes | default-built, off by default. *Done* (standalone) |
| Autofire | `forge-extra-autofire`, from forge | yes | skipped: RetroArch has it | yes | default-built, off by default. *Done* (standalone) |
| CPU and GTE speed multiplier | `forge-extra-speed`, from forge | yes | yes | yes | **deferred.** CPU timing interactions need careful tuning first |
| Widescreen for 3D | not made | | | | **deferred.** The console has no such mode, and a stretched projection breaks 2D and pre-rendered scenes |
| HD texture replacement | not made | | | | **deferred.** It would plug into a texture hook, and is never in the core |

## Not in ps1emu

| What | Why |
|---|---|
| Cheats (GameShark, Action Replay) and patches applied as a game loads (PPF, xdelta) | Not in any core: front ends do these, through the control socket and the memory API |
| Interpolation of the sound unit that the hardware does not have (cubic, sinc, Catmull-Rom) | The sound unit's own Gaussian interpolation is the only one, as the base wants hardware as it is |
| A file picker for a console BIOS in the app | No console BIOS is ever needed. A developer switch in `ps1emu-dev` (off by default, never in the app, the lab, CI or any published build) can load an owner's own dump, to compare with ours |
