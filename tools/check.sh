#!/usr/bin/env bash
# Runs every check that CI runs, and stops at the first that fails. Run it
# before every push. Needs cargo-deny and forge-docs (docs/development.md).
#
# With names, it runs only those parts: tools/check.sh format clippy. CI runs each
# part by its name, so every part is here, and in no workflow.
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo "check: $*" >&2; "$@"; }
format() { step cargo fmt --all --check; }
clippy() { step cargo clippy --workspace --all-targets --locked -- -D warnings; }
tests() {
  step cargo test --workspace --locked
}
bins() {
  step cargo build --workspace --locked
  local bin_dir="${CARGO_TARGET_DIR:-target}/debug"
  local shlib_ext="so"
  case "$(uname -s)" in
    Darwin) shlib_ext="dylib" ;;
    MINGW*|MSYS*|CYGWIN*) shlib_ext="dll" ;;
  esac
  local app name exe lib tmp_cores
  for app in apps/*; do
    [[ -d "$app" ]] || continue
    name=$(basename "$app")
    case "$name" in
      *-libretro|*-core|*-wasm) continue ;;
    esac
    exe="$bin_dir/$name"
    [[ -x "$exe" ]] || exe="$bin_dir/$name.exe"
    [[ -x "$exe" ]] || { echo "check: missing built binary for $name in $bin_dir" >&2; return 1; }
    case "$name" in
      *-lab)
        step "$exe" help >/dev/null
        step "$exe" --help >/dev/null
        ;;
      *-dev)
        step "$exe" --help >/dev/null
        ;;
      *)
        step "$exe" --version >/dev/null
        step "$exe" --help >/dev/null
        lib=""
        if [[ -f "$bin_dir/lib${name}_libretro.${shlib_ext}" ]]; then
          lib="$bin_dir/lib${name}_libretro.${shlib_ext}"
        elif [[ -f "$bin_dir/${name}_libretro.${shlib_ext}" ]]; then
          lib="$bin_dir/${name}_libretro.${shlib_ext}"
        fi
        if [[ -n "$lib" ]]; then
          tmp_cores=$(mktemp -d)
          step "$exe" --install-libretro "$tmp_cores" >/dev/null
          grep -q "corename = " "$tmp_cores/${name}_libretro.info"
          cmp -s "$lib" "$tmp_cores/${name}_libretro.${shlib_ext}"
          rm -rf "$tmp_cores"
        fi
        ;;
    esac
  done
}
licenses() { step cargo deny check; }
markdown() { step forge-docs check .; }

parts=(format clippy tests bins licenses markdown)
if (($# == 0)); then set -- "${parts[@]}"; fi
for part in "$@"; do
  [[ " ${parts[*]} " == *" $part "* ]] || { echo "check: '$part' is not one of: ${parts[*]}" >&2; exit 2; }
done
for part in "$@"; do "$part"; done
echo "check: all passed ($*)" >&2
