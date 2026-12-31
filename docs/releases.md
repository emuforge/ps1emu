# Releases

Versioned release notes for ps1emu. Live per-game test results are maintained separately in the
[compatibility database](https://emuforge.org/emulators/ps1emu/compatibility/).

## 0.1.4

WebGPU and WebGL2 hardware-accelerated WebAssembly GPU rendering, Android and macOS zero-copy
presentation improvements, and shared `forge` runtime upgrades.

- **WebGPU and WebGL2 browser rendering (`ps1-gpu`, `ps1emu-wasm`):** added the `"PS1G"` GPU
  command-packet backend and browser presenter (`ps1emu-gpu.mjs`) supporting WebGPU with automatic
  WebGL2 fallback, eliminated periodic shadow-queue stalls, and coalesced WebGPU texture uploads.
- **Android and macOS presentation and pacing:** added zero-copy/staged GPU picture sharing on
  Android and macOS, shared picture ring integration from `forge`, and Android ADPF
  `APerformanceHint` frame-pacing hints.
- **Shared mini-frontend pause menu:** standalone builds on desktop and mobile now use `forge-app`'s
  in-game pause overlay with 16-language localization (matching OS locale automatically), DPI-aware
  landscape and portrait layouts, savestate slot cards with thumbnails, and mouse, keyboard,
  gamepad, and touch navigation.
- **Cross-platform savestates and `wasmemu`:** picks up `forge-state` / `forge-app` `EMUFORG`
  auto-unpack for cross-platform savestates, lazy-dirty memory card persistence (`load_own_save` /
  `load_card`), `forge`'s shared `emuforge-worker.mjs` runtime, `wasmemu-ui.wasm` overlay, and
  automatic publishing to `wasmemu.emuforge.org`'s `stable` channel.
- **Checks and docs:** added the `bins` smoke test to `tools/check.sh` and upgraded documentation
  across the full emuforge ecosystem (`emuforge` frontend, `emuserver`, and `wasmemu`).

## 0.1.3

Pipelined zero-copy streaming for emuserver and updated shared core interface from `forge`.

- **Streaming from a server:** `ps1-gpu-vk` now exports frames across a 3-slot 1-frame-late DMA-BUF ring so Vulkan upscaling overlaps CPU emulation and hardware video encoding on emuserver. Falls back cleanly to synchronous DMA-BUF on ABI 0.4 hosts.
- **For front ends:** core interface 0.5 (`Screen::accepts_dmabuf_ring`, `dmabuf_push`, and `dmabuf_wait`) and the `forge-app` descriptor cache fix so native and WebAssembly builds never shadow each other's settings.

## 0.1.2

The same emulation as 0.1.1. A game streamed from an emuforge server is encoded where the GPU drew it.

- **Streaming from a server:** where emuserver streams the game, each frame goes to the GPU's video encoder
  where it was drawn, with its overscan crop, as a Linux dmabuf, and is not read back. The app's own window is as before.
- **For front ends:** core interface 0.4 (`Screen::accepts_dmabuf` and `show_dmabuf`).

## 0.1.1

Discs that change while a game runs, and controllers that the game chooses.

- **The disc of a game with several can be changed while it runs:** from a front end's menu, in the
  browser, and by the `insert_disc` call. A playlist (`.m3u`) opens as one game.
- **Discs from a server:** in a browser, a disc is read as it is needed and not downloaded first.
- **The built-in BIOS** goes on reading the controllers when a game starts them (`StartPad`) before it
  gives their buffers (`InitPad`).
- **A front end is told which controller the game reads,** the Digital Pad or the DualShock, and can show
  that one on a touch screen. The DualShock has its ANALOG button.
- **Smaller downloads:** the Linux programs, libraries and AppImages have no debug information. CI keeps
  it apart, for reading crash reports.
- **Every button has a default key,** also one that a gamepad does not have.
- **For front ends:** core interface 0.3. A page is told the exact shape of the picture, so a game in a
  browser looks as it does in the app.
- **The app** looks at gamepads less often while there is none, which uses less of the processor.

## 0.1.0 - Alpha baseline

First standardized 0.1.0 alpha baseline release of ps1emu. ps1emu is a from-scratch PlayStation
(PS1) emulator in Rust with its own built-in BIOS, exact 1x software GPU, optional Vulkan 1.1
compute upscaler, cycle-exact x86-64 Unix JIT, and default-built optional enhancement extras.
No console BIOS file is required: your own game disc or executable is the only file needed.

### Supported consoles and formats

- **Console:** Sony PlayStation (PS1), NTSC (60 Hz) and PAL (50 Hz), auto-detected from disc
  license sectors or filename, with stock 2 MiB Main RAM (or optional 8 MiB expanded RAM mode).
- **Game formats:** `.chd`, `.cue` (with `.bin`), `.zip`, and `.disk1`/`.disk2` disc images, plus
  standalone PS-X executables (`.exe`).
- **Controllers and saves:** Digital Pad and DualShock Analog Controller (with rumble) across two
  ports, plus two 128 KiB per-game PlayStation memory card slots (`bu00:` and `bu10:`).

### Published platforms and packaging

Built and attested by CI (see [Releasing](releasing.md) for exact filenames and verification):

- **Linux (`x86_64` and `aarch64`, glibc 2.28+ and Alpine musl):** standalone `.AppImage` and
  `.tar.gz`, `ps1emu-lab` tarball, and libretro/`forge-c` core zip.
- **macOS (`arm64`, Apple silicon, macOS 12+):** `ps1emu.app` zip with bundled
  `libMoltenVK.dylib` and arm64 libretro/`forge-c` core zip.
- **iOS (`arm64`):** unsigned/ad-hoc `.ipa` with bundled `MoltenVK.framework` for sideloading
  and `ps1emu_core.framework` (`forge-c`) zip.
- **Windows (`x86_64`):** portable `.zip` with static MSVC CRT and standalone libretro/`forge-c`
  core zip.
- **Android (`arm64`):** signed `.apk` and libretro/`forge-c` core zip.
- **WebAssembly (`wasm32`):** zero-import browser bundle (`ps1emu.wasm`, `ps1emu.json`,
  `emuforge-wasm.mjs`, `emuforge-wasm.d.ts`).

### Implemented hardware and features

- **MIPS R3000A CPU, COP0, GTE, and native JIT (`crates/ps1-r3000`, `ps1-gte`,
  `ps1-r3000-jit`):** cycle-accurate interpreter passing all 55,000 `SingleStepTests/r3000` cases,
  full GTE (COP2) passing 1,150/1,150 `ps1-tests/gte/test-all` tests, and a cycle-exact native
  x86-64 Unix dynamic recompiler verified bit-exact against the interpreter.
- **Built-in PlayStation BIOS (`crates/ps1-bios`):** original 512 KiB emitted R3000A ROM and RAM
  kernel (`A0`/`B0`/`C0` services, Priority-0 `SysIntRP`, `SYSCALL`, `HookEntryInt`, threads,
  events, ISO-9660 `cdrom:` boot, `bu00:`/`bu10:` memory card filesystem, 15x15 `Krom2RawAdd`
  font, and PAD/CARD drivers).
- **GPU (`crates/ps1-gpu`, `crates/ps1-gpu-vk`):** 100% pixel-exact 1x software rasterizer across
  the `ps1-tests/gpu` suites, plus an optional Vulkan 1.1 compute backend with 1x bit-exact mode,
  `2x`/`4x` upscaling, nearest/bilinear/anisotropic filtering, FXAA, and Unix zero-copy
  `Screen::share` presentation.
- **SPU, MDEC, and CD-ROM (`crates/ps1-spu`, `ps1-mdec`, `ps1-cdrom`, `ps1-tables`):** 24-voice
  ADPCM SPU with Gaussian interpolation, noise, pitch modulation, reverb, CD/XA mixing, and
  mid-frame IRQ9 catch-up; MDEC macroblock decoder for FMVs; and CXD1815Q CD-ROM controller with
  Mode 2 Form 1/2, XA-ADPCM, CD-DA AutoPause/Report, and Subchannel Q CRC latching (`.sbi`
  sidecars and CHD subchannels).
- **Savestates (`forge-state`):** versioned `PS10` v3 savestates with backward-compatible v1/v2
  loading and automatic memory card backups on load (see [Savestates](savestates.md)).
- **App, front ends, and default-built extras:** `forge-app` standalone menu with ten savestate
  slots, fast forward, console Reset (`F9`), dual-exported libretro + `forge-c` v0.2 core with
  PlayStation controller assets, and default-built extras (all off by default with zero cost while
  off):
  - `extras/ps1-pgxp`: PGXP geometry precision (`Memory` and `Memory + CPU`), perspective-correct
    `1/z` UV/Gouraud interpolation, `NCLIP` culling correction, and experimental depth buffer.
  - `extras/ps1-texfilter`: sprite-safe `Bilinear (No Edge Bleed)`, `Bilinear (3D Only)`,
    `3-Point`, `xBR`, and `JINC2` texture filtering with exclusive 1:1 UV clamping.
  - `extras/ps1-truecolor`: 24-bit True Color shading/blending and scaled/disabled 15-bit dithering.
  - `extras/ps1-downsample`: Box 1x SSAA and Adaptive downsampling on Vulkan.
  - `extras/ps1-deinterlace`: Bob, Weave, Motion-Adaptive, and Force Progressive 480i modes.
  - `extras/ps1-mdec-chroma`: bilinear 4:2:0 FMV chroma upsampling.
  - `extras/ps1-ram8m`: 8 MiB Main RAM expansion (on reset).
  - `forge-extra-overscan`, `forge-extra-ntsc`, and `forge-extra-autofire`.

### Known limitations

- Multi-disc `.m3u` live disc swap and standalone rewind are shared `forge` features not yet wired.
- `ps1-r3000-jit` targets x86-64 Unix hosts only; other platforms use the portable interpreter.
- CPU cache-miss/uncached wait-states are simplified, COP0 debug breakpoints (`DCIC`) are not yet
  wired, and COP2 store delay is immediate.
- Peripherals beyond Digital Pad and DualShock Analog (PlayStation Mouse, light guns, Multitap)
  and Link Cable / PocketStation are not yet implemented.
- Three hardware lookup tables in `crates/ps1-tables` (SPU Gaussian, SPU reverb FIR, and CD-ROM XA
  resampling) come from psx-spx's printed tables rather than console measurements (documented in
  [Attribution](../ATTRIBUTION.md)).
- `PGXP depth buffer (experimental)` is off by default and incompatible with games that rely on
  painter's-algorithm Z ordering for skyboxes or layered 2D overlays.

### Links

- [Using ps1emu](using.md) | [Status](status.md) | [Features](features.md) |
  [Architecture](architecture.md) | [Performance](performance.md) | [Savestates](savestates.md) |
  [Releasing](releasing.md) | [Attribution](../ATTRIBUTION.md)
- [Compatibility database](https://emuforge.org/emulators/ps1emu/compatibility/)
