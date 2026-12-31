# Releasing

What the repository's workflows build, what artifacts are published, and how to build release
packages locally.

## Pre-releases and stable releases

A push to `main` runs checks and release builds via `.github/workflows/ci.yml`, which delegates to
`emuforge/forge`'s shared `emulator.yml` and `emulator-release.yml` workflows. When every job
passes on `main`, it publishes a GitHub pre-release named by the commit's short hash (prefix
`ps1emu-<commit>`). Pushing a version tag (such as `0.1.0` or `v0.1.0`) publishes a stable release
with clean filenames (prefix `ps1emu`) so `/releases/latest/download/...` stays constant.

Release notes come from the annotated tag message on version tags (populated from
[Releases](releases.md) by `./harness release`), or the commit message on `main` pre-releases,
followed by the CI report. Published files (shown with `<prefix>` = `ps1emu-<commit>` on `main` or
`ps1emu` on a stable tag):

| File | What |
|---|---|
| `<prefix>-x86_64-linux-glibc.AppImage`, `.tar.gz` | standalone Linux x86-64 app (glibc 2.28+) |
| `<prefix>-x86_64-linux-lab.tar.gz` | compatibility lab (`ps1emu-lab`) for Linux x86-64 (glibc 2.28+) |
| `<prefix>-x86_64-linux-libretro.zip` | libretro + `forge-c` core (`ps1emu_libretro.so` and `.info`) for Linux x86-64 glibc |
| `<prefix>-aarch64-linux-glibc.AppImage`, `.tar.gz` | standalone Linux arm64 app (glibc 2.28+) |
| `<prefix>-aarch64-linux-lab.tar.gz` | compatibility lab (`ps1emu-lab`) for Linux arm64 (glibc 2.28+) |
| `<prefix>-aarch64-linux-libretro.zip` | libretro + `forge-c` core (`ps1emu_libretro.so` and `.info`) for Linux arm64 glibc |
| `<prefix>-x86_64-linux-musl.AppImage`, `.tar.gz` | standalone Linux x86-64 app (musl / Alpine) |
| `<prefix>-x86_64-linux-musl-lab.tar.gz` | compatibility lab (`ps1emu-lab`) for Linux x86-64 (musl) |
| `<prefix>-x86_64-linux-musl-libretro.zip` | libretro + `forge-c` core (`ps1emu_libretro.so` and `.info`) for Linux x86-64 musl |
| `<prefix>-aarch64-linux-musl.AppImage`, `.tar.gz` | standalone Linux arm64 app (musl / Alpine) |
| `<prefix>-aarch64-linux-musl-lab.tar.gz` | compatibility lab (`ps1emu-lab`) for Linux arm64 (musl) |
| `<prefix>-aarch64-linux-musl-libretro.zip` | libretro + `forge-c` core (`ps1emu_libretro.so` and `.info`) for Linux arm64 musl |
| `<prefix>-arm64-macos.zip` | macOS Apple silicon app (`arm64`, macOS 12+) with bundled `libMoltenVK.dylib`: unpack `ps1emu.app` |
| `<prefix>-arm64-macos-libretro.zip` | macOS Apple silicon libretro + `forge-c` core (`ps1emu_libretro.dylib` and `.info`) |
| `<prefix>-arm64-ios.ipa` | unsigned/ad-hoc iOS arm64 app with bundled `MoltenVK.framework` for sideloading |
| `<prefix>-arm64-ios-core.zip` | `forge-c` core framework (`ps1emu_core.framework`) for iOS arm64 |
| `<prefix>-x86_64-windows.zip` | portable Windows x86-64 app (`ps1emu.exe` with static MSVC CRT and companion libretro DLL) |
| `<prefix>-x86_64-windows-libretro.zip` | standalone Windows x86-64 libretro + `forge-c` core (`ps1emu_libretro.dll`, `.info`, and install script) |
| `<prefix>-arm64-android.apk` | signed Android app for arm64 devices |
| `<prefix>-arm64-android-libretro.zip` | Android arm64 libretro + `forge-c` core (`ps1emu_libretro_android.so` and `.info`) |
| `<prefix>-wasm32.zip` | zero-import WebAssembly core (`ps1emu.wasm`, `ps1emu.json`, `emuforge-wasm.mjs`, `emuforge-wasm.d.ts`, `emuforge-gpu.mjs`, `emuforge-gpu.d.ts`, `emuforge-worker.mjs`, `ps1emu-gpu.mjs`) |
| `SHA256SUMS` | SHA-256 checksums of all release artifacts above |
| `ci-report.json` | CI job summary and timings (added after publish; not in `SHA256SUMS` and not attested) |

Each artifact carries a GitHub build provenance attestation:

```sh
gh attestation verify <file> --repo emuforge/ps1emu --signer-repo emuforge/forge
```

`ps1emu --version` prints the version or commit the binary was built from.

## Linux builds

Both `glibc` and `musl` builds are produced for `x86_64` and `aarch64`:

- **glibc:** built inside `forge`'s `manylinux_2_28` container targeting glibc 2.28+ (Debian 10,
  Ubuntu 18.10, Fedora 29, RHEL 8, SteamOS 3). `package-linux.sh` rejects binaries linking newer
  glibc symbols.
- **musl:** built inside `forge`'s Alpine 3.21 container with dynamic musl linking
  (`-C target-feature=-crt-static`) so `dlopen`, Vulkan loaders, and `ps1emu_libretro.so` work on
  Alpine and Void musl.

To build and verify locally from a checkout (requires Docker or Podman and a sibling `forge`
checkout):

```sh
../forge/release/build-linux.sh .
../forge/release/check-linux.sh ps1emu target/release-linux/dist "$(git rev-parse --short=7 HEAD)-local"

LIBC=musl ../forge/release/build-linux.sh .
LIBC=musl ../forge/release/check-linux.sh ps1emu target/release-linux-musl/dist "$(git rev-parse --short=7 HEAD)-local"
```

## macOS, iOS, Windows, Android, and WebAssembly builds

- **macOS (`arm64` with MoltenVK):** built on `macos-15` with `ARCHS=arm64 MOLTENVK=brew
  ../forge/release/build-macos.sh .`. Bundles Homebrew's `libMoltenVK.dylib` in
  `Contents/Frameworks` (with its Apache-2.0 license in `Contents/Resources/licenses/`). Pre-releases
  are ad-hoc signed.
- **iOS (`arm64` with MoltenVK):** built on `macos-15` via `../forge/release/build-ios.sh .` with
  Khronos `MoltenVK.framework` bundled into the unsigned/ad-hoc `.ipa`, plus
  `ps1emu_core.framework`.
- **Windows (`x86_64`):** built on `windows-latest` via `../forge/release/build-windows.sh .` with
  static MSVC CRT linking (`+crt-static`) and verified in-box system DLL imports.
- **Android (`arm64`):** built on `ubuntu-latest` via `../forge/release/build-android.sh .`,
  signed with emuforge's keystore on `main` and version tags.
- **WebAssembly (`wasm32`):** built via `../forge/release/build-wasm.sh .` with `opt-level=3`, fat
  LTO, `wasm-opt`, and a zero-host-import smoke test.

## Workflows

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main`, version tags (`[0-9].*`, `v[0-9].*`) | calls `emuforge/forge`'s `emulator.yml` (format, clippy, workspace tests, bins, `forge-docs check`, `cargo-deny`) and `emulator-release.yml` (Linux x86-64/arm64 glibc + musl, macOS arm64 with MoltenVK, iOS arm64 with MoltenVK, Windows x86-64, Android arm64, WebAssembly, and GitHub release publishing) |
| `report.yml` | completion of `ci.yml` | calls `emuforge/forge`'s `build-report.yml` to attach `ci-report.json`, post a Discord notification, and dispatch refreshes of `hub`, `wasmemu` (`stable` and `nightly` cores at `wasmemu.emuforge.org`), and `emuforge.org` |

Published `forge-c` core zips are indexed for on-demand, SHA-256-verified download by the
[emuforge frontend](https://emuforge.org/frontend/) and [emuserver](https://emuforge.org/server/),
and the WebAssembly bundle is deployed to [wasmemu](https://emuforge.org/web/) (`wasmemu.emuforge.org`)
alongside `forge`'s shared `emuforge-worker.mjs` runtime and `wasmemu-ui.wasm` overlay.

CI has no game files, external test archives, or Vulkan GPU attached; tests requiring external
test data or a Vulkan device print a skip notice and pass.
