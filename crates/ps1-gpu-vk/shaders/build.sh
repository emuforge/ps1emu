#!/usr/bin/env bash
# Compiles GLSL 450 compute shaders to Vulkan 1.1 SPIR-V, validates each with
# spirv-val, and records checksums in spv/SUMS.
# Building ps1-gpu-vk needs none of this: compiled spv/*.spv are committed in git.
# Usage: build.sh [OUTPUT_DIR]
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
out=${1:-spv}
mkdir -p "$out"

compile() {
  local name=$1
  glslc --target-env=vulkan1.1 -O -o "$out/$name.spv" "$name.comp"
  spirv-val --target-env vulkan1.1 "$out/$name.spv"
}

compile raster_1x
compile raster_hi
compile vram_ops
compile downsample
compile display
compile fxaa

if (($# == 0)); then
  { glslc --version | tr '\n' ';'; echo; cksum -- *.comp *.glsl build.sh spv/*.spv; } >spv/SUMS
fi
