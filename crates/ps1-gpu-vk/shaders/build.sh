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
  local ext=${2:-comp}
  local out_name=${3:-$name}
  glslc --target-env=vulkan1.1 -O -o "$out/$out_name.spv" "$name.$ext"
  spirv-val --target-env vulkan1.1 "$out/$out_name.spv"
}

compile raster_1x
compile raster_hi
compile raster_hw vert raster_hw_vert
compile raster_hw frag raster_hw_frag
compile mask_init vert mask_init_vert
compile mask_init frag mask_init_frag
compile vram_ops
compile downsample
compile display
compile fxaa
compile ntsc
compile deinterlace

if (($# == 0)); then
  { glslc --version | tr '\n' ';'; echo; cksum -- *.comp *.vert *.frag *.glsl build.sh spv/*.spv; } >spv/SUMS
fi
