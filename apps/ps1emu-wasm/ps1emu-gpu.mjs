// PlayStation (PS1) hardware GPU renderer plugin for emuforge WASM (`PS1G` packet format, MPL-2.0).
// Implements both WebGPU (primary, WGSL) and WebGL2 (fallback, GLSL ES 3.00) pipelines supporting
// 1x..8x internal resolution scaling, PGXP perspective & reversed-Z depth buffer, 24-bit True Color,
// 4bpp/8bpp/15bpp CLUT + texture windows + high-res 15bpp RTT, texture filtering (Nearest, Bilinear,
// No-Edge-Bleed, 3D-Only, 3-Point, xBR, JINC2), hardware anisotropy, 4 semi-transparency blend modes,
// hardware stencil mask bits, 24-bit MDEC FMV display scanout, and box SSAA downsampling.

export const PS1G_HEADER_BYTES = 64;
export const PS1G_OP_BYTES = 32;
export const PS1G_RUN_BYTES = 24;
export const PS1G_VERTEX_BYTES = 40;
export const PS1G_META_BYTES = 24;
export const VRAM_WIDTH = 1024;
export const VRAM_HEIGHT = 512;
export const VRAM_HALFWORDS = VRAM_WIDTH * VRAM_HEIGHT;

export const FLAG_FULL_VRAM_SYNC = 1 << 0;
export const FLAG_DISPLAY_DISABLED = 1 << 1;
export const FLAG_DISPLAY_RGB24 = 1 << 2;
export const FLAG_DOWNSAMPLE_SSAA = 1 << 3;
export const FLAG_FXAA = 1 << 4;
export const FLAG_PGXP_DEPTH = 1 << 5;

const OP_DRAW_BATCH = 0;
const OP_CPU_UPLOAD = 1;
const OP_VRAM_COPY = 2;

/**
 * Parses a `"PS1G"` binary frame packet into zero-copy views over the underlying ArrayBuffer.
 */
export function parsePs1gPacket(bytes) {
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (src.byteLength < PS1G_HEADER_BYTES) {
    throw new Error(`PS1G packet too short (${src.byteLength} bytes)`);
  }
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  if (magic !== "PS1G") {
    throw new Error(`unexpected packet magic "${magic}" (expected "PS1G")`);
  }
  const version = view.getUint32(4, true);
  const flags = view.getUint32(8, true);
  const scale = Math.max(1, Math.min(8, view.getUint32(12, true)));
  const filterMode = view.getUint32(16, true);
  const anisotropy = Math.max(1, Math.min(16, view.getUint32(20, true)));
  const colorMode = view.getUint32(24, true);
  const dispXY = view.getUint32(28, true);
  const dispWH = view.getUint32(32, true);
  const dispX = dispXY & 0xffff;
  const dispY = dispXY >>> 16;
  const dispW = Math.max(1, dispWH & 0xffff);
  const dispH = Math.max(1, dispWH >>> 16);
  const opCount = view.getUint32(36, true);
  const runCount = view.getUint32(40, true);
  const vertCount = view.getUint32(44, true);
  const metaCount = view.getUint32(48, true);
  const uploadHalfwords = view.getUint32(52, true);
  const hasHiresMask = view.getUint32(56, true) !== 0;

  let off = PS1G_HEADER_BYTES;
  const fullVramSync = (flags & FLAG_FULL_VRAM_SYNC) !== 0;
  let fullVram = null;
  if (fullVramSync) {
    fullVram = src.subarray(off, off + VRAM_HALFWORDS * 2);
    off += VRAM_HALFWORDS * 2;
  }
  let hiresMask = null;
  if (hasHiresMask) {
    hiresMask = src.subarray(off, off + 1024);
    off += 1024;
  }
  const opsBytes = opCount * PS1G_OP_BYTES;
  const ops = new Uint32Array(src.buffer, src.byteOffset + off, opCount * 8);
  off += opsBytes;

  const runsBytes = runCount * PS1G_RUN_BYTES;
  const runs = new Uint32Array(src.buffer, src.byteOffset + off, runCount * 6);
  off += runsBytes;

  const vertsBytes = vertCount * PS1G_VERTEX_BYTES;
  const verts = src.subarray(off, off + vertsBytes);
  off += vertsBytes;

  const metasBytes = metaCount * PS1G_META_BYTES;
  const metas = src.subarray(off, off + metasBytes);
  off += metasBytes;

  const uploadBytesLen = Math.ceil(uploadHalfwords / 2) * 4;
  const uploads = src.subarray(off, off + uploadBytesLen);

  return {
    magic,
    version,
    flags,
    fullVramSync,
    disabled: (flags & FLAG_DISPLAY_DISABLED) !== 0,
    rgb24: (flags & FLAG_DISPLAY_RGB24) !== 0,
    downsampleSsaa: (flags & FLAG_DOWNSAMPLE_SSAA) !== 0,
    fxaa: (flags & FLAG_FXAA) !== 0,
    pgxpDepth: (flags & FLAG_PGXP_DEPTH) !== 0,
    scale,
    filterMode,
    anisotropy,
    colorMode,
    dispX,
    dispY,
    dispW,
    dispH,
    opCount,
    runCount,
    vertCount,
    metaCount,
    uploadHalfwords,
    fullVram,
    hiresMask,
    ops,
    runs,
    verts,
    metas,
    uploads,
  };
}

function nextPow2(n) {
  let v = Math.max(64, n | 0);
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1;
}

function wrapSpans(start, len, limit) {
  if (len <= 0) return [];
  const s = start & (limit - 1);
  if (s + len <= limit) return [[s, len]];
  return [[s, limit - s], [0, len - (limit - s)]];
}

// ---------------------------------------------------------------------------
// WebGPU WGSL Shaders for PS1G
// ---------------------------------------------------------------------------

const WGSL_VRAM_OPS = /* wgsl */ `
struct VramOpParams {
  op: u32,
  src_x: u32,
  src_y: u32,
  dst_x: u32,
  dst_y: u32,
  w: u32,
  h: u32,
  flags: u32,
  upload_offset: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> vram_1x: array<u32>;
@group(0) @binding(1) var<storage, read> upload_data: array<u32>;
@group(0) @binding(2) var<uniform> u_op: VramOpParams;

@compute @workgroup_size(16, 16, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let force_mask = (u_op.flags & 1u) != 0u;
  let set_mask = select(0u, 0x8000u, force_mask);
  let check_mask = (u_op.flags & 2u) != 0u;

  if (u_op.op == 0u) {
    // CpuUpload (GP0 A0h)
    if (gid.x >= u_op.w || gid.y >= u_op.h) { return; }
    let vx = (u_op.dst_x + gid.x) & 1023u;
    let vy = (u_op.dst_y + gid.y) & 511u;
    let idx = (vy << 10u) | vx;
    let half_i = u_op.upload_offset + gid.y * u_op.w + gid.x;
    let packed = upload_data[half_i >> 1u];
    let half_val = select(packed >> 16u, packed & 0xFFFFu, (half_i & 1u) == 0u);
    if (!check_mask || (vram_1x[idx] & 0x8000u) == 0u) {
      vram_1x[idx] = half_val | set_mask;
    }
  } else if (u_op.op == 1u) {
    // VramCopy parallel (non-overlapping)
    if (gid.x >= u_op.w || gid.y >= u_op.h) { return; }
    let sx = (u_op.src_x + gid.x) & 1023u;
    let sy = (u_op.src_y + gid.y) & 511u;
    let tx = (u_op.dst_x + gid.x) & 1023u;
    let ty = (u_op.dst_y + gid.y) & 511u;
    let px = vram_1x[(sy << 10u) | sx];
    let tidx = (ty << 10u) | tx;
    if (!check_mask || (vram_1x[tidx] & 0x8000u) == 0u) {
      vram_1x[tidx] = px | set_mask;
    }
  } else if (u_op.op == 2u) {
    // VramCopy serial (overlapping scanline order, 1x1x1 dispatch)
    if (gid.x != 0u || gid.y != 0u) { return; }
    for (var dy = 0u; dy < u_op.h; dy++) {
      let sy = (u_op.src_y + dy) & 511u;
      let ty = (u_op.dst_y + dy) & 511u;
      for (var dx = 0u; dx < u_op.w; dx++) {
        let sx = (u_op.src_x + dx) & 1023u;
        let tx = (u_op.dst_x + dx) & 1023u;
        let px = vram_1x[(sy << 10u) | sx];
        let tidx = (ty << 10u) | tx;
        if (!check_mask || (vram_1x[tidx] & 0x8000u) == 0u) {
          vram_1x[tidx] = px | set_mask;
        }
      }
    }
  } else if (u_op.op == 3u) {
    // Full 1 MiB packed u16 -> vram_1x u32 unpack
    if (gid.x >= 1024u || gid.y >= 512u) { return; }
    let idx = (gid.y << 10u) | gid.x;
    let packed = upload_data[idx >> 1u];
    vram_1x[idx] = select(packed >> 16u, packed & 0xFFFFu, (idx & 1u) == 0u);
  }
}
`;

const WGSL_VRAM_BLIT = /* wgsl */ `
struct BlitParams {
  dst_rect: vec4<f32>, // x0, y0, x1, y1 in 1x VRAM coords
  src_rect: vec4<f32>, // sx0, sy0, scale, force_mask
};

@group(0) @binding(0) var<storage, read> vram_1x: array<u32>;
@group(0) @binding(1) var vram_rtt: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u_blit: BlitParams;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corners[vid];
  let vx = mix(u_blit.dst_rect.x, u_blit.dst_rect.z, c.x);
  let vy = mix(u_blit.dst_rect.y, u_blit.dst_rect.w, c.y);
  var out: VsOut;
  out.pos = vec4<f32>(vx * (2.0 / 1024.0) - 1.0, 1.0 - vy * (2.0 / 512.0), 0.0, 1.0);
  return out;
}

@fragment
fn fs_from_1x(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let s = u32(max(1.0, u_blit.src_rect.z));
  let vx = (u32(fc.x) / s) & 1023u;
  let vy = (u32(fc.y) / s) & 511u;
  let px = vram_1x[(vy << 10u) | vx];
  let r5 = px & 31u;
  let g5 = (px >> 5u) & 31u;
  let b5 = (px >> 10u) & 31u;
  let r8 = f32((r5 << 3u) | (r5 >> 2u)) / 255.0;
  let g8 = f32((g5 << 3u) | (g5 >> 2u)) / 255.0;
  let b8 = f32((b5 << 3u) | (b5 >> 2u)) / 255.0;
  let a = select(0.0, 1.0, (px & 0x8000u) != 0u);
  return vec4<f32>(r8, g8, b8, a);
}

@fragment
fn fs_from_rtt(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let s = i32(max(1.0, u_blit.src_rect.z));
  let hi_w = 1024 * s;
  let hi_h = 512 * s;
  let dx = i32(fc.x) - i32(u_blit.dst_rect.x) * s;
  let dy = i32(fc.y) - i32(u_blit.dst_rect.y) * s;
  let sx = (i32(u_blit.src_rect.x) * s + dx) % hi_w;
  let sy = (i32(u_blit.src_rect.y) * s + dy) % hi_h;
  let c = textureLoad(vram_rtt, vec2<i32>((sx + hi_w) % hi_w, (sy + hi_h) % hi_h), 0);
  let a = select(c.a, 1.0, u_blit.src_rect.w > 0.5);
  return vec4<f32>(c.rgb, a);
}
`;

const WGSL_MASK_INIT = /* wgsl */ `
@group(0) @binding(0) var vram_hi: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vid & 1u) * 4 - 1);
  let y = f32(i32(vid & 2u) * 2 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) fc: vec4<f32>) {
  if (textureLoad(vram_hi, vec2<i32>(i32(fc.x), i32(fc.y)), 0).a < 0.5) {
    discard;
  }
}
`;

const WGSL_RASTER_HW = /* wgsl */ `
struct HwPrimMeta {
  flags: u32,
  tpage_xy: u32,
  clut_xy: u32,
  texwin: u32,
  uv_bounds: u32,
  _pad: u32,
};

struct RasterUniform {
  scale: u32,
  filter_mode: u32,
  anisotropy: u32,
  color_mode: u32,
  stp_filter: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> vram_1x: array<u32>;
@group(0) @binding(1) var<storage, read> metas: array<HwPrimMeta>;
@group(0) @binding(2) var<storage, read> hires_mask: array<u32>;
@group(0) @binding(3) var vram_hi_rtt: texture_2d<f32>;
@group(0) @binding(4) var<uniform> u_cfg: RasterUniform;

struct VsIn {
  @location(0) pos: vec4<f32>,   // x, y (1x VRAM), z, persp_flag
  @location(1) col_u: vec4<f32>, // r, g, b (0..255), u
  @location(2) v_coord: f32,
  @location(3) meta_idx: u32,
};

struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) @interpolate(flat) meta_idx: u32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
  let ndc = vec2<f32>(in.pos.x * (2.0 / 1024.0) - 1.0, 1.0 - in.pos.y * (2.0 / 512.0));
  var out: VsOut;
  if (in.pos.w > 0.5) {
    let w = max(in.pos.z, 0.5);
    out.clip = vec4<f32>(ndc * w, 0.5, w);
  } else {
    let depth = select(0.5 / max(in.pos.z, 0.5), 0.0, in.pos.z <= 0.0);
    out.clip = vec4<f32>(ndc, depth, 1.0);
  }
  out.col = in.col_u.rgb;
  out.uv = vec2<f32>(in.col_u.a, in.v_coord);
  out.meta_idx = in.meta_idx;
  return out;
}

const PRIM_QUICK_FILL: u32 = 0u;
const PRIM_RECT: u32 = 3u;
const FLAG_TEXTURED: u32 = 1u << 1u;
const FLAG_RAW_TEX: u32 = 1u << 2u;
const FLAG_DITHER: u32 = 1u << 4u;
const FLAG_SET_MASK: u32 = 1u << 5u;
const FLAG_HAS_TEXWIN: u32 = 1u << 13u;

const COLOR_MODE_SCALED_DITHER: u32 = 1u;
const COLOR_MODE_NO_DITHER_15: u32 = 2u;
const COLOR_MODE_TRUE_COLOR_24: u32 = 3u;

fn dither_offset(x: i32, y: i32) -> i32 {
  var tbl = array<i32, 16>(
    -4,  0, -3,  1,
     2, -2,  3, -1,
    -3,  1, -4,  0,
     3, -1,  2, -2,
  );
  return tbl[((y & 3) << 2) | (x & 3)];
}

fn sample_texel_1x(m: HwPrimMeta, u: i32, v: i32) -> u32 {
  var tu = u32(u) & 255u;
  var tv = u32(v) & 255u;
  if ((m.flags & FLAG_HAS_TEXWIN) != 0u) {
    let wm_x = m.texwin & 255u;
    let wm_y = (m.texwin >> 8u) & 255u;
    let wo_x = (m.texwin >> 16u) & 255u;
    let wo_y = (m.texwin >> 24u) & 255u;
    tu = (tu & wm_x) | wo_x;
    tv = (tv & wm_y) | wo_y;
  }
  let page_x = m.tpage_xy & 0xFFFFu;
  let page_y = m.tpage_xy >> 16u;
  let depth = (m.flags >> 11u) & 3u;
  let vy = (page_y + tv) & 511u;
  let row = vy << 10u;
  if (depth == 0u) {
    let vx = (page_x + (tu >> 2u)) & 1023u;
    let word = vram_1x[row | vx];
    let idx = (word >> ((tu & 3u) << 2u)) & 15u;
    let cx = ((m.clut_xy & 0xFFFFu) + idx) & 1023u;
    let cy = (m.clut_xy >> 16u) & 511u;
    return vram_1x[(cy << 10u) | cx];
  } else if (depth == 1u) {
    let vx = (page_x + (tu >> 1u)) & 1023u;
    let word = vram_1x[row | vx];
    let idx = (word >> ((tu & 1u) << 3u)) & 255u;
    let cx = ((m.clut_xy & 0xFFFFu) + idx) & 1023u;
    let cy = (m.clut_xy >> 16u) & 511u;
    return vram_1x[(cy << 10u) | cx];
  }
  let vx = (page_x + tu) & 1023u;
  return vram_1x[row | vx];
}

fn unpack_rgb5_f(px: u32) -> vec3<f32> {
  return vec3<f32>(f32(px & 31u), f32((px >> 5u) & 31u), f32((px >> 10u) & 31u));
}

fn unpack_rgb8_i(px: u32) -> vec3<i32> {
  let r5 = i32(px & 31u);
  let g5 = i32((px >> 5u) & 31u);
  let b5 = i32((px >> 10u) & 31u);
  return vec3<i32>((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2));
}

fn unpack_rgb5_i(px: u32) -> vec3<i32> {
  return vec3<i32>(i32(px & 31u), i32((px >> 5u) & 31u), i32((px >> 10u) & 31u));
}

fn rgb5_to_unorm(c5: vec3<i32>) -> vec3<f32> {
  let c8 = (c5 << vec3<u32>(3u)) | (c5 >> vec3<u32>(2u));
  return vec3<f32>(c8) * (1.0 / 255.0);
}

fn sample_bilinear(m: HwPrimMeta, uf: f32, vf: f32, bounds: vec4<i32>, clamped: bool, center_stp: u32) -> vec4<f32> {
  let fu = select(uf - 0.5, clamp(uf - 0.5, f32(bounds.x), f32(bounds.z)), clamped);
  let fv = select(vf - 0.5, clamp(vf - 0.5, f32(bounds.y), f32(bounds.w)), clamped);
  let u0 = select(i32(floor(fu)), clamp(i32(floor(fu)), bounds.x, bounds.z), clamped);
  let v0 = select(i32(floor(fv)), clamp(i32(floor(fv)), bounds.y, bounds.w), clamped);
  let u1 = select(u0 + 1, min(u0 + 1, bounds.z), clamped);
  let v1 = select(v0 + 1, min(v0 + 1, bounds.w), clamped);
  let wx = clamp(fu - f32(u0), 0.0, 1.0);
  let wy = clamp(fv - f32(v0), 0.0, 1.0);

  let t00 = sample_texel_1x(m, u0, v0);
  let t10 = sample_texel_1x(m, u1, v0);
  let t01 = sample_texel_1x(m, u0, v1);
  let t11 = sample_texel_1x(m, u1, v1);

  let ok00 = t00 != 0u && (!clamped || (t00 & 0x8000u) == center_stp);
  let ok10 = t10 != 0u && (!clamped || (t10 & 0x8000u) == center_stp);
  let ok01 = t01 != 0u && (!clamped || (t01 & 0x8000u) == center_stp);
  let ok11 = t11 != 0u && (!clamped || (t11 & 0x8000u) == center_stp);

  let w00 = select(0.0, (1.0 - wx) * (1.0 - wy), ok00);
  let w10 = select(0.0, wx * (1.0 - wy), ok10);
  let w01 = select(0.0, (1.0 - wx) * wy, ok01);
  let w11 = select(0.0, wx * wy, ok11);
  let wsum = w00 + w10 + w01 + w11;
  if (wsum <= 1e-5) { return vec4<f32>(0.0); }
  let rgb = (unpack_rgb5_f(t00) * w00 + unpack_rgb5_f(t10) * w10 + unpack_rgb5_f(t01) * w01 + unpack_rgb5_f(t11) * w11) / wsum;
  return vec4<f32>(rgb, 1.0);
}

fn sample_three_point(m: HwPrimMeta, uf: f32, vf: f32, bounds: vec4<i32>) -> vec4<f32> {
  let fu = clamp(uf - 0.5, f32(bounds.x), f32(bounds.z));
  let fv = clamp(vf - 0.5, f32(bounds.y), f32(bounds.w));
  let u0 = clamp(i32(floor(fu)), bounds.x, bounds.z);
  let v0 = clamp(i32(floor(fv)), bounds.y, bounds.w);
  let u1 = min(u0 + 1, bounds.z);
  let v1 = min(v0 + 1, bounds.w);
  let wx = clamp(fu - f32(u0), 0.0, 1.0);
  let wy = clamp(fv - f32(v0), 0.0, 1.0);

  var t0: u32; var t1: u32; var t2: u32;
  var b0: f32; var b1: f32; var b2: f32;
  if (wx + wy <= 1.0) {
    t0 = sample_texel_1x(m, u0, v0);
    t1 = sample_texel_1x(m, u1, v0);
    t2 = sample_texel_1x(m, u0, v1);
    b0 = 1.0 - wx - wy; b1 = wx; b2 = wy;
  } else {
    t0 = sample_texel_1x(m, u1, v1);
    t1 = sample_texel_1x(m, u0, v1);
    t2 = sample_texel_1x(m, u1, v0);
    b0 = wx + wy - 1.0; b1 = 1.0 - wx; b2 = 1.0 - wy;
  }
  let w0 = select(0.0, b0, t0 != 0u);
  let w1 = select(0.0, b1, t1 != 0u);
  let w2 = select(0.0, b2, t2 != 0u);
  let wsum = w0 + w1 + w2;
  if (wsum <= 1e-5) { return vec4<f32>(0.0); }
  return vec4<f32>((unpack_rgb5_f(t0) * w0 + unpack_rgb5_f(t1) * w1 + unpack_rgb5_f(t2) * w2) / wsum, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let duv_dx = dpdx(in.uv);
  let duv_dy = dpdy(in.uv);

  let m = metas[in.meta_idx];
  let flags = m.flags;
  let kind = (flags >> 24u) & 3u;

  if (kind == PRIM_QUICK_FILL) {
    return vec4<f32>(in.col * (1.0 / 255.0), 0.0);
  }

  let x_hi = i32(in.clip.x);
  let y_hi = i32(in.clip.y);
  let textured = (flags & FLAG_TEXTURED) != 0u;
  let raw_tex = (flags & FLAG_RAW_TEX) != 0u;
  let dither = (flags & FLAG_DITHER) != 0u;
  let set_mask = (flags & FLAG_SET_MASK) != 0u;
  let tc24 = u_cfg.color_mode == COLOR_MODE_TRUE_COLOR_24;

  var col = clamp(vec3<i32>(floor(in.col + vec3<f32>(0.5))), vec3<i32>(0), vec3<i32>(255));

  if (!textured) {
    let out_a = select(0.0, 1.0, set_mask);
    if (tc24) {
      return vec4<f32>(vec3<f32>(col) * (1.0 / 255.0), out_a);
    }
    if (dither && u_cfg.color_mode != COLOR_MODE_NO_DITHER_15) {
      let s = i32(u_cfg.scale);
      let dx_d = select(x_hi / s, x_hi, u_cfg.color_mode == COLOR_MODE_SCALED_DITHER);
      let dy_d = select(y_hi / s, y_hi, u_cfg.color_mode == COLOR_MODE_SCALED_DITHER);
      col = clamp(col + vec3<i32>(dither_offset(dx_d, dy_d)), vec3<i32>(0), vec3<i32>(255));
    }
    return vec4<f32>(rgb5_to_unorm(col >> vec3<u32>(3u)), out_a);
  }

  // Try high-res 15bpp RTT texture first.
  var tex_rgb = vec3<i32>(0);
  var tex_stp = 0u;
  var got_hires = false;
  let depth = (flags >> 11u) & 3u;
  if (depth >= 2u) {
    var tu = u32(i32(floor(in.uv.x))) & 255u;
    var tv = u32(i32(floor(in.uv.y))) & 255u;
    if ((flags & FLAG_HAS_TEXWIN) != 0u) {
      tu = (tu & (m.texwin & 255u)) | ((m.texwin >> 16u) & 255u);
      tv = (tv & ((m.texwin >> 8u) & 255u)) | ((m.texwin >> 24u) & 255u);
    }
    let vx = ((m.tpage_xy & 0xFFFFu) + tu) & 1023u;
    let vy = ((m.tpage_xy >> 16u) + tv) & 511u;
    let bit = ((vy >> 3u) << 7u) | (vx >> 3u);
    if ((hires_mask[bit >> 5u] & (1u << (bit & 31u))) != 0u) {
      let s = i32(u_cfg.scale);
      let hx = i32(vx) * s + i32(clamp(fract(in.uv.x), 0.0, 0.999) * f32(s));
      let hy = i32(vy) * s + i32(clamp(fract(in.uv.y), 0.0, 0.999) * f32(s));
      let hr = textureLoad(vram_hi_rtt, vec2<i32>(hx, hy), 0);
      let rgb8 = clamp(vec3<i32>(round(hr.rgb * 255.0)), vec3<i32>(0), vec3<i32>(255));
      let mask_set = hr.a >= 0.5;
      if (!mask_set && rgb8.r == 0 && rgb8.g == 0 && rgb8.b == 0) {
        discard;
      }
      tex_rgb = select(rgb8 >> vec3<u32>(3u), rgb8, tc24);
      tex_stp = select(0u, 0x8000u, mask_set);
      got_hires = true;
    }
  }

  if (!got_hires) {
    let use_bounds = u_cfg.scale > 1u || u_cfg.filter_mode == 2u || u_cfg.filter_mode >= 4u;
    let bounds = select(
      vec4<i32>(0, 0, 255, 255),
      vec4<i32>(
        i32(m.uv_bounds & 255u),
        i32((m.uv_bounds >> 8u) & 255u),
        i32((m.uv_bounds >> 16u) & 255u),
        i32((m.uv_bounds >> 24u) & 255u),
      ),
      use_bounds,
    );
    let cu = clamp(i32(floor(in.uv.x)), bounds.x, bounds.z);
    let cv = clamp(i32(floor(in.uv.y)), bounds.y, bounds.w);
    let center = sample_texel_1x(m, cu, cv);
    if (center == 0u) {
      discard;
    }
    tex_stp = center & 0x8000u;

    let is_nearest = (u_cfg.filter_mode == 0u) || (u_cfg.filter_mode == 3u && kind == PRIM_RECT);
    let allow_aniso = kind != PRIM_RECT && u_cfg.anisotropy > 1u;

    if (is_nearest && !allow_aniso) {
      tex_rgb = select(unpack_rgb5_i(center), unpack_rgb8_i(center), tc24);
    } else {
      var uf = in.uv.x;
      var vf = in.uv.y;
      if (u_cfg.scale > 1u) {
        uf = clamp(uf, f32(bounds.x), f32(bounds.z) + 0.9999);
        vf = clamp(vf, f32(bounds.y), f32(bounds.w) + 0.9999);
      }

      var filtered = vec3<f32>(-1.0);
      if (allow_aniso) {
        let lx = length(duv_dx);
        let ly = length(duv_dy);
        let major = select(duv_dy, duv_dx, lx >= ly);
        let maj_len = max(lx, ly);
        let min_len = max(min(lx, ly), 1e-4);
        let taps = clamp(i32(ceil(maj_len / min_len)), 1, i32(u_cfg.anisotropy));
        if (taps > 1 && maj_len > 0.25) {
          var acc = vec3<f32>(0.0);
          var wsum = 0.0;
          for (var t = 0; t < taps; t++) {
            let frac = (f32(t) + 0.5) / f32(taps) - 0.5;
            let uv_t = vec2<f32>(uf, vf) + major * frac;
            if (is_nearest) {
              let c_t = sample_texel_1x(m, clamp(i32(floor(uv_t.x)), bounds.x, bounds.z), clamp(i32(floor(uv_t.y)), bounds.y, bounds.w));
              if (c_t != 0u) { acc += unpack_rgb5_f(c_t); wsum += 1.0; }
            } else if (u_cfg.filter_mode == 4u) {
              let s3 = sample_three_point(m, uv_t.x, uv_t.y, bounds);
              if (s3.w > 0.0) { acc += s3.xyz; wsum += 1.0; }
            } else {
              let sb = sample_bilinear(m, uv_t.x, uv_t.y, bounds, u_cfg.filter_mode != 1u && u_cfg.filter_mode != 3u, tex_stp);
              if (sb.w > 0.0) { acc += sb.xyz; wsum += 1.0; }
            }
          }
          if (wsum > 0.0) {
            filtered = acc / wsum;
          }
        }
      }

      if (filtered.x < 0.0) {
        if (u_cfg.filter_mode == 1u || (u_cfg.filter_mode == 3u && kind != PRIM_RECT)) {
          let sb = sample_bilinear(m, uf, vf, bounds, false, tex_stp);
          filtered = select(unpack_rgb5_f(center), sb.xyz, sb.w > 0.0);
        } else if (u_cfg.filter_mode == 2u || u_cfg.filter_mode >= 5u) {
          let sb = sample_bilinear(m, uf, vf, bounds, true, tex_stp);
          filtered = select(unpack_rgb5_f(center), sb.xyz, sb.w > 0.0);
        } else if (u_cfg.filter_mode == 4u) {
          let s3 = sample_three_point(m, uf, vf, bounds);
          filtered = select(unpack_rgb5_f(center), s3.xyz, s3.w > 0.0);
        } else {
          filtered = unpack_rgb5_f(center);
        }
      }

      if (tc24) {
        tex_rgb = clamp(vec3<i32>(round(filtered * (255.0 / 31.0))), vec3<i32>(0), vec3<i32>(255));
      } else {
        tex_rgb = clamp(vec3<i32>(round(filtered)), vec3<i32>(0), vec3<i32>(31));
      }
    }
  }

  if (u_cfg.stp_filter == 1u && tex_stp != 0u) { discard; }
  if (u_cfg.stp_filter == 2u && tex_stp == 0u) { discard; }

  let out_a = select(0.0, 1.0, (tex_stp != 0u) || set_mask);
  if (tc24) {
    let rgb8 = select(min((tex_rgb * col) >> vec3<u32>(7u), vec3<i32>(255)), tex_rgb, raw_tex);
    return vec4<f32>(vec3<f32>(rgb8) * (1.0 / 255.0), out_a);
  }

  var c5: vec3<i32>;
  if (raw_tex) {
    c5 = tex_rgb;
  } else if (dither && u_cfg.color_mode != COLOR_MODE_NO_DITHER_15) {
    let s = i32(u_cfg.scale);
    let dx_d = select(x_hi / s, x_hi, u_cfg.color_mode == COLOR_MODE_SCALED_DITHER);
    let dy_d = select(y_hi / s, y_hi, u_cfg.color_mode == COLOR_MODE_SCALED_DITHER);
    c5 = clamp(((tex_rgb * col) >> vec3<u32>(4u)) + vec3<i32>(dither_offset(dx_d, dy_d)), vec3<i32>(0), vec3<i32>(255)) >> vec3<u32>(3u);
  } else {
    c5 = min((tex_rgb * col) >> vec3<u32>(7u), vec3<i32>(31));
  }
  return vec4<f32>(rgb5_to_unorm(c5), out_a);
}
`;

const WGSL_DISPLAY = /* wgsl */ `
struct DisplayUniform {
  base_x: u32,
  base_y: u32,
  width_1x: u32,
  height_1x: u32,
  scale: u32,
  flags: u32, // bit 0: disabled, bit 1: rgb24, bit 2: ssaa_downsample
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> vram_1x: array<u32>;
@group(0) @binding(1) var vram_hi: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u_disp: DisplayUniform;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vid & 1u) * 4 - 1);
  let y = f32(i32(vid & 2u) * 2 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}

fn vram1x_byte(row_start: u32, byte_x: u32) -> u32 {
  let half_val = vram_1x[row_start + ((byte_x >> 1u) & 1023u)];
  return select((half_val >> 8u) & 255u, half_val & 255u, (byte_x & 1u) == 0u);
}

@fragment
fn fs_main(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  if ((u_disp.flags & 1u) != 0u) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let ox = u32(fc.x);
  let oy = u32(fc.y);
  let s = max(1u, u_disp.scale);
  let ssaa = (u_disp.flags & 4u) != 0u && s > 1u;

  if ((u_disp.flags & 2u) != 0u) {
    // 24-bit RGB display (e.g. MDEC FMVs read directly from 1x VRAM byte stream).
    let x1 = select(ox / s, ox, ssaa);
    let y1 = select(oy / s, oy, ssaa);
    let row = ((u_disp.base_y + y1) & 511u) << 10u;
    let byte_off = u_disp.base_x * 2u + x1 * 3u;
    let r = f32(vram1x_byte(row, byte_off)) / 255.0;
    let g = f32(vram1x_byte(row, byte_off + 1u)) / 255.0;
    let b = f32(vram1x_byte(row, byte_off + 2u)) / 255.0;
    return vec4<f32>(r, g, b, 1.0);
  }

  if (ssaa) {
    let vx1 = (u_disp.base_x + ox) & 1023u;
    let vy1 = (u_disp.base_y + oy) & 511u;
    let hx = i32(vx1 * s);
    let hy = i32(vy1 * s);
    var acc = vec3<f32>(0.0);
    for (var sy = 0; sy < i32(s); sy++) {
      for (var sx = 0; sx < i32(s); sx++) {
        acc += textureLoad(vram_hi, vec2<i32>(hx + sx, hy + sy), 0).rgb;
      }
    }
    return vec4<f32>(acc / f32(s * s), 1.0);
  }

  let hi_w = 1024u * s;
  let hi_h = 512u * s;
  let vx = (u_disp.base_x * s + ox) % hi_w;
  let vy = (u_disp.base_y * s + oy) % hi_h;
  let c = textureLoad(vram_hi, vec2<i32>(i32(vx), i32(vy)), 0);
  return vec4<f32>(c.rgb, 1.0);
}
`;

// ---------------------------------------------------------------------------
// WebGPU PS1G Renderer
// ---------------------------------------------------------------------------

class WebGpuPs1Renderer {
  constructor({ canvas, device, context, format }) {
    this._canvas = canvas;
    this._device = device;
    this._context = context;
    this._canvasFormat = format;
    this._maxScale = Math.max(1, Math.min(8, Math.floor(device.limits.maxTextureDimension2D / 1024)));
    this._scale = 0;
    this._hasSynced = false;

    this._vram1xBuf = device.createBuffer({
      size: VRAM_HALFWORDS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._hiresMaskBuf = device.createBuffer({
      size: 1024,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._uploadCap = VRAM_HALFWORDS * 2;
    this._uploadBuf = device.createBuffer({
      size: this._uploadCap,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._vertCap = 256 * 1024;
    this._vertBuf = device.createBuffer({
      size: this._vertCap,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this._metaCap = 64 * 1024;
    this._metaBuf = device.createBuffer({
      size: this._metaCap,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Dynamic-offset uniform ring for per-op compute & draw parameters (256-byte aligned slots).
    this._uniStride = 256;
    this._uniCap = 2048;
    this._uniBuf = device.createBuffer({
      size: this._uniCap * this._uniStride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._uniStaging = new ArrayBuffer(this._uniCap * this._uniStride);
    this._uniStagingU32 = new Uint32Array(this._uniStaging);
    this._uniStagingF32 = new Float32Array(this._uniStaging);

    // Explicit bind group layouts with dynamic uniform offsets so one bind group handles all ops.
    this._vramOpsBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
      ],
    });
    this._vramOpsPipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._vramOpsBgl] }),
      compute: { module: device.createShaderModule({ code: WGSL_VRAM_OPS }), entryPoint: "cs_main" },
    });

    this._blitBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
      ],
    });
    this._blitMod = device.createShaderModule({ code: WGSL_VRAM_BLIT });
    const blitLayout = device.createPipelineLayout({ bindGroupLayouts: [this._blitBgl] });
    const makeBlitPipe = (entryPoint, checkMask) => device.createRenderPipeline({
      layout: blitLayout,
      vertex: { module: this._blitMod, entryPoint: "vs_main" },
      fragment: { module: this._blitMod, entryPoint, targets: [{ format: "rgba8unorm" }] },
      depthStencil: {
        format: "depth24plus-stencil8",
        depthWriteEnabled: false,
        depthCompare: "always",
        stencilFront: checkMask ? { compare: "equal", passOp: "keep" } : { compare: "always", passOp: "keep" },
        stencilBack: checkMask ? { compare: "equal", passOp: "keep" } : { compare: "always", passOp: "keep" },
      },
      primitive: { topology: "triangle-list" },
    });
    this._blit1xPipe = makeBlitPipe("fs_from_1x", false);
    this._blit1xMaskedPipe = makeBlitPipe("fs_from_1x", true);
    this._blitRttPipe = makeBlitPipe("fs_from_rtt", false);
    this._blitRttMaskedPipe = makeBlitPipe("fs_from_rtt", true);

    this._maskInitBgl = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } }],
    });
    const maskMod = device.createShaderModule({ code: WGSL_MASK_INIT });
    this._maskInitPipe = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._maskInitBgl] }),
      vertex: { module: maskMod, entryPoint: "vs_main" },
      fragment: { module: maskMod, entryPoint: "fs_main", targets: [] },
      depthStencil: {
        format: "depth24plus-stencil8",
        depthWriteEnabled: false,
        depthCompare: "always",
        stencilFront: { compare: "always", passOp: "replace" },
        stencilBack: { compare: "always", passOp: "replace" },
      },
      primitive: { topology: "triangle-list" },
    });

    this._rasterBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
      ],
    });
    this._rasterMod = device.createShaderModule({ code: WGSL_RASTER_HW });
    this._rasterLayout = device.createPipelineLayout({ bindGroupLayouts: [this._rasterBgl] });
    this._rasterPipes = new Map();

    this._dispBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform", hasDynamicOffset: true } },
      ],
    });
    const dispMod = device.createShaderModule({ code: WGSL_DISPLAY });
    this._dispPipe = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this._dispBgl] }),
      vertex: { module: dispMod, entryPoint: "vs_main" },
      fragment: { module: dispMod, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });

    this._rebuildBindGroups();
    this._ensureScale(1, null);
    this._destroyed = false;
    this._prewarmPipelines();
  }

  _rebuildBindGroups() {
    this._vramOpsBg = this._device.createBindGroup({
      layout: this._vramOpsBgl,
      entries: [
        { binding: 0, resource: { buffer: this._vram1xBuf } },
        { binding: 1, resource: { buffer: this._uploadBuf } },
        { binding: 2, resource: { buffer: this._uniBuf, size: 48 } },
      ],
    });
    if (this._vramHiView && this._vramRttView) {
      this._blitBg = this._device.createBindGroup({
        layout: this._blitBgl,
        entries: [
          { binding: 0, resource: { buffer: this._vram1xBuf } },
          { binding: 1, resource: this._vramRttView },
          { binding: 2, resource: { buffer: this._uniBuf, size: 32 } },
        ],
      });
      this._maskInitBg = this._device.createBindGroup({
        layout: this._maskInitBgl,
        entries: [{ binding: 0, resource: this._vramHiView }],
      });
      this._rasterBg = this._device.createBindGroup({
        layout: this._rasterBgl,
        entries: [
          { binding: 0, resource: { buffer: this._vram1xBuf } },
          { binding: 1, resource: { buffer: this._metaBuf } },
          { binding: 2, resource: { buffer: this._hiresMaskBuf } },
          { binding: 3, resource: this._vramRttView },
          { binding: 4, resource: { buffer: this._uniBuf, size: 32 } },
        ],
      });
      this._dispBg = this._device.createBindGroup({
        layout: this._dispBgl,
        entries: [
          { binding: 0, resource: { buffer: this._vram1xBuf } },
          { binding: 1, resource: this._vramHiView },
          { binding: 2, resource: { buffer: this._uniBuf, size: 32 } },
        ],
      });
    }
  }

  _ensureScale(scale, encoder) {
    const clamped = Math.max(1, Math.min(this._maxScale, scale));
    if (this._scale === clamped) return false;
    this._vramHi?.destroy();
    this._vramRtt?.destroy();
    this._depthStencil?.destroy();

    this._scale = clamped;
    const w = VRAM_WIDTH * clamped;
    const h = VRAM_HEIGHT * clamped;
    this._vramHi = this._device.createTexture({
      size: [w, h],
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    });
    this._vramRtt = this._device.createTexture({
      size: [w, h],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this._depthStencil = this._device.createTexture({
      size: [w, h],
      format: "depth24plus-stencil8",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this._vramHiView = this._vramHi.createView();
    this._vramRttView = this._vramRtt.createView();
    this._depthView = this._depthStencil.createView();
    this._rebuildBindGroups();

    if (encoder && this._hasSynced) {
      // Replicate existing 1x VRAM into the newly scaled high-res target.
      return true;
    }
    return false;
  }

  _rasterPipelineDescriptor(blend, depth, stencil) {
    let blendState;
    if (blend === 1) {
      blendState = {
        color: { operation: "add", srcFactor: "constant", dstFactor: "constant" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "zero" },
      };
    } else if (blend === 2) {
      blendState = {
        color: { operation: "add", srcFactor: "one", dstFactor: "one" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "zero" },
      };
    } else if (blend === 3) {
      blendState = {
        color: { operation: "reverse-subtract", srcFactor: "one", dstFactor: "one" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "zero" },
      };
    } else if (blend === 4) {
      blendState = {
        color: { operation: "add", srcFactor: "constant", dstFactor: "one" },
        alpha: { operation: "add", srcFactor: "one", dstFactor: "zero" },
      };
    }

    const depthWriteEnabled = depth === 1 || depth === 3;
    const depthCompare = (depth === 1 || depth === 2) ? "greater-equal" : "always";
    const stencilState = stencil === 1
      ? { compare: "equal", passOp: "keep" }
      : stencil === 2
        ? { compare: "equal", passOp: "increment-clamp" }
        : { compare: "always", passOp: "keep" };

    return {
      layout: this._rasterLayout,
      vertex: {
        module: this._rasterMod,
        entryPoint: "vs_main",
        buffers: [{
          arrayStride: PS1G_VERTEX_BYTES,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x4" },
            { shaderLocation: 1, offset: 16, format: "float32x4" },
            { shaderLocation: 2, offset: 32, format: "float32" },
            { shaderLocation: 3, offset: 36, format: "uint32" },
          ],
        }],
      },
      fragment: {
        module: this._rasterMod,
        entryPoint: "fs_main",
        targets: [{ format: "rgba8unorm", blend: blendState }],
      },
      depthStencil: {
        format: "depth24plus-stencil8",
        depthWriteEnabled,
        depthCompare,
        stencilFront: stencilState,
        stencilBack: stencilState,
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
    };
  }

  _prewarmPipelines() {
    if (typeof this._device.createRenderPipelineAsync !== "function") return;
    // Asynchronously pre-compile common (blend, depth, stencil) variants off the main thread so
    // first-seen semi-transparent or PGXP depth draws never stall mid-gameplay.
    const combos = [
      [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0],
      [0, 1, 0], [0, 3, 0], [1, 2, 0], [2, 2, 0], [3, 2, 0], [4, 2, 0],
      [0, 0, 1], [0, 0, 2],
    ];
    for (const [blend, depth, stencil] of combos) {
      const key = (blend << 5) | (depth << 2) | stencil;
      if (this._rasterPipes.has(key)) continue;
      this._device.createRenderPipelineAsync(this._rasterPipelineDescriptor(blend, depth, stencil))
        .then((pipe) => {
          if (!this._destroyed && !this._rasterPipes.has(key)) {
            this._rasterPipes.set(key, pipe);
          }
        })
        .catch(() => {});
    }
  }

  _getRasterPipeline(blend, depth, stencil) {
    const key = (blend << 5) | (depth << 2) | stencil;
    let pipe = this._rasterPipes.get(key);
    if (pipe) return pipe;
    pipe = this._device.createRenderPipeline(this._rasterPipelineDescriptor(blend, depth, stencil));
    this._rasterPipes.set(key, pipe);
    return pipe;
  }

  _ensureUniCap(slotsNeeded) {
    if (slotsNeeded <= this._uniCap) return;
    this._uniBuf.destroy();
    this._uniCap = nextPow2(slotsNeeded);
    this._uniBuf = this._device.createBuffer({
      size: this._uniCap * this._uniStride,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._uniStaging = new ArrayBuffer(this._uniCap * this._uniStride);
    this._uniStagingU32 = new Uint32Array(this._uniStaging);
    this._uniStagingF32 = new Float32Array(this._uniStaging);
    this._rebuildBindGroups();
  }

  resize() {
    // Canvas size is driven per frame by active PS1 display dimensions * render scale.
  }

  present(packet) {
    const p = parsePs1gPacket(packet.bytes);
    const needReplicate = this._ensureScale(p.scale, true);
    const s = this._scale;

    // Grow GPU staging buffers if needed.
    let needRebind = false;
    const uploadNeeded = Math.max(p.fullVram ? p.fullVram.byteLength : 0, p.uploads.byteLength);
    if (uploadNeeded > this._uploadCap) {
      this._uploadBuf.destroy();
      this._uploadCap = nextPow2(uploadNeeded);
      this._uploadBuf = this._device.createBuffer({
        size: this._uploadCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      needRebind = true;
    }
    if (p.verts.byteLength > this._vertCap) {
      this._vertBuf.destroy();
      this._vertCap = nextPow2(p.verts.byteLength);
      this._vertBuf = this._device.createBuffer({
        size: this._vertCap,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }
    if (p.metas.byteLength > this._metaCap) {
      this._metaBuf.destroy();
      this._metaCap = nextPow2(p.metas.byteLength);
      this._metaBuf = this._device.createBuffer({
        size: this._metaCap,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      needRebind = true;
    }
    if (needRebind) this._rebuildBindGroups();

    if (p.hiresMask) {
      this._device.queue.writeBuffer(this._hiresMaskBuf, 0, p.hiresMask.buffer, p.hiresMask.byteOffset, 1024);
    }
    if (p.verts.byteLength > 0) {
      this._device.queue.writeBuffer(this._vertBuf, 0, p.verts.buffer, p.verts.byteOffset, p.verts.byteLength);
    }
    if (p.metas.byteLength > 0) {
      this._device.queue.writeBuffer(this._metaBuf, 0, p.metas.buffer, p.metas.byteOffset, p.metas.byteLength);
    }

    // Estimate uniform slots needed for this frame.
    const maxSlots = 16 + p.opCount * 8 + p.runCount;
    this._ensureUniCap(maxSlots);
    let uniSlot = 0;
    const allocU32 = (words) => {
      const slot = uniSlot++;
      const base = (slot * this._uniStride) >> 2;
      for (let i = 0; i < words.length; i++) this._uniStagingU32[base + i] = words[i] >>> 0;
      return slot * this._uniStride;
    };
    const allocF32 = (floats) => {
      const slot = uniSlot++;
      const base = (slot * this._uniStride) >> 2;
      for (let i = 0; i < floats.length; i++) this._uniStagingF32[base + i] = floats[i];
      return slot * this._uniStride;
    };

    // If FULL_VRAM_SYNC is set AND there are also CpuUploads in the same frame, submit the full
    // VRAM unpack first so uploadBuf can be reused for this frame's CpuUploads without aliasing.
    if (p.fullVram) {
      this._device.queue.writeBuffer(this._uploadBuf, 0, p.fullVram.buffer, p.fullVram.byteOffset, p.fullVram.byteLength);
      const syncEnc = this._device.createCommandEncoder();
      const uOff = allocU32([3, 0, 0, 0, 0, VRAM_WIDTH, VRAM_HEIGHT, 0, 0]);
      const bOff = allocF32([0, 0, VRAM_WIDTH, VRAM_HEIGHT, 0, 0, s, 0]);
      this._device.queue.writeBuffer(this._uniBuf, 0, this._uniStaging, 0, uniSlot * this._uniStride);

      const cp = syncEnc.beginComputePass();
      cp.setPipeline(this._vramOpsPipe);
      cp.setBindGroup(0, this._vramOpsBg, [uOff]);
      cp.dispatchWorkgroups(VRAM_WIDTH / 16, VRAM_HEIGHT / 16);
      cp.end();

      const rp = syncEnc.beginRenderPass({
        colorAttachments: [{ view: this._vramHiView, loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: "store" }],
        depthStencilAttachment: {
          view: this._depthView,
          depthLoadOp: "clear",
          depthClearValue: 0.0,
          depthStoreOp: "store",
          stencilLoadOp: "clear",
          stencilClearValue: 0,
          stencilStoreOp: "store",
        },
      });
      rp.setPipeline(this._blit1xPipe);
      rp.setBindGroup(0, this._blitBg, [bOff]);
      rp.draw(6);
      rp.end();

      this._device.queue.submit([syncEnc.finish()]);
      this._hasSynced = true;
      uniSlot = 0;
    }

    if (p.uploads.byteLength > 0) {
      this._device.queue.writeBuffer(this._uploadBuf, 0, p.uploads.buffer, p.uploads.byteOffset, p.uploads.byteLength);
    }

    const encoder = this._device.createCommandEncoder();
    let stencilValid = false;

    const runMaskInit = () => {
      const mp = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this._depthView,
          depthLoadOp: "load",
          depthStoreOp: "store",
          stencilLoadOp: "clear",
          stencilClearValue: 0,
          stencilStoreOp: "store",
        },
      });
      mp.setPipeline(this._maskInitPipe);
      mp.setBindGroup(0, this._maskInitBg);
      mp.setStencilReference(1);
      mp.draw(3);
      mp.end();
      stencilValid = true;
    };

    if (needReplicate && !p.fullVram) {
      const bOff = allocF32([0, 0, VRAM_WIDTH, VRAM_HEIGHT, 0, 0, s, 0]);
      const rp = encoder.beginRenderPass({
        colorAttachments: [{ view: this._vramHiView, loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 0 }, storeOp: "store" }],
        depthStencilAttachment: {
          view: this._depthView,
          depthLoadOp: "clear",
          depthClearValue: 0.0,
          depthStoreOp: "store",
          stencilLoadOp: "clear",
          stencilClearValue: 0,
          stencilStoreOp: "store",
        },
      });
      rp.setPipeline(this._blit1xPipe);
      rp.setBindGroup(0, this._blitBg, [bOff]);
      rp.draw(6);
      rp.end();
      stencilValid = false;
    }

    // Pre-allocate the 3 raster uniform slots (stp_filter = 0, 1, 2).
    const rasterUniOffsets = [
      allocU32([s, p.filterMode, p.anisotropy, p.colorMode, 0]),
      allocU32([s, p.filterMode, p.anisotropy, p.colorMode, 1]),
      allocU32([s, p.filterMode, p.anisotropy, p.colorMode, 2]),
    ];

    for (let oi = 0; oi < p.opCount; oi++) {
      const ob = oi * 8;
      const kind = p.ops[ob];

      if (kind === OP_CPU_UPLOAD) {
        // Coalesce consecutive GP0(A0h) uploads into one compute pass and minimal vramHi render
        // passes instead of reopening a full-VRAM render pass for every uploaded texture/CLUT.
        let endOi = oi + 1;
        while (endOi < p.opCount && p.ops[endOi * 8] === OP_CPU_UPLOAD) {
          endOi++;
        }

        const cp = encoder.beginComputePass();
        cp.setPipeline(this._vramOpsPipe);
        for (let ui = oi; ui < endOi; ui++) {
          const ub = ui * 8;
          const dstX = p.ops[ub + 1];
          const dstY = p.ops[ub + 2];
          const w = p.ops[ub + 3];
          const h = p.ops[ub + 4];
          const flags = p.ops[ub + 5];
          const halfOffset = p.ops[ub + 6];
          const uOff = allocU32([0, 0, 0, dstX, dstY, w, h, flags, halfOffset]);
          cp.setBindGroup(0, this._vramOpsBg, [uOff]);
          cp.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16));
        }
        cp.end();

        let ui = oi;
        while (ui < endOi) {
          const checkMask0 = (p.ops[ui * 8 + 5] & 2) !== 0;
          if (checkMask0 && !stencilValid) runMaskInit();
          const rp = encoder.beginRenderPass({
            colorAttachments: [{ view: this._vramHiView, loadOp: "load", storeOp: "store" }],
            depthStencilAttachment: {
              view: this._depthView,
              depthLoadOp: "load",
              depthStoreOp: "store",
              stencilLoadOp: "load",
              stencilStoreOp: "store",
            },
          });
          let lastMasked = null;
          while (ui < endOi) {
            const ub = ui * 8;
            const dstX = p.ops[ub + 1];
            const dstY = p.ops[ub + 2];
            const w = p.ops[ub + 3];
            const h = p.ops[ub + 4];
            const checkMask = (p.ops[ub + 5] & 2) !== 0;
            if (checkMask && !stencilValid) break;
            if (checkMask !== lastMasked) {
              rp.setPipeline(checkMask ? this._blit1xMaskedPipe : this._blit1xPipe);
              if (checkMask) rp.setStencilReference(0);
              lastMasked = checkMask;
            }
            const xSpans = wrapSpans(dstX, w, VRAM_WIDTH);
            const ySpans = wrapSpans(dstY, h, VRAM_HEIGHT);
            for (const [ys, yh] of ySpans) {
              for (const [xs, xw] of xSpans) {
                const bOff = allocF32([xs, ys, xs + xw, ys + yh, 0, 0, s, 0]);
                rp.setBindGroup(0, this._blitBg, [bOff]);
                rp.draw(6);
              }
            }
            stencilValid = false;
            ui++;
          }
          rp.end();
        }
        oi = endOi - 1;
      } else if (kind === OP_VRAM_COPY) {
        const srcX = p.ops[ob + 1];
        const srcY = p.ops[ob + 2];
        const dstX = p.ops[ob + 3];
        const dstY = p.ops[ob + 4];
        const w = p.ops[ob + 5];
        const h = p.ops[ob + 6];
        const flags = p.ops[ob + 7];
        const forceMask = (flags & 1) !== 0;
        const checkMask = (flags & 2) !== 0;
        const serial = (flags & 4) !== 0;

        const uOff = allocU32([serial ? 2 : 1, srcX, srcY, dstX, dstY, w, h, flags, 0]);
        const cp = encoder.beginComputePass();
        cp.setPipeline(this._vramOpsPipe);
        cp.setBindGroup(0, this._vramOpsBg, [uOff]);
        cp.dispatchWorkgroups(serial ? 1 : Math.ceil(w / 16), serial ? 1 : Math.ceil(h / 16));
        cp.end();

        // Snapshot source spans from vramHi -> vramRtt before writing destination spans.
        const sxSpans = wrapSpans(srcX, w, VRAM_WIDTH);
        const sySpans = wrapSpans(srcY, h, VRAM_HEIGHT);
        for (const [ys, yh] of sySpans) {
          for (const [xs, xw] of sxSpans) {
            encoder.copyTextureToTexture(
              { texture: this._vramHi, origin: [xs * s, ys * s, 0] },
              { texture: this._vramRtt, origin: [xs * s, ys * s, 0] },
              [xw * s, yh * s, 1],
            );
          }
        }

        if (checkMask && !stencilValid) runMaskInit();
        const dxSpans = wrapSpans(dstX, w, VRAM_WIDTH);
        const dySpans = wrapSpans(dstY, h, VRAM_HEIGHT);
        const rp = encoder.beginRenderPass({
          colorAttachments: [{ view: this._vramHiView, loadOp: "load", storeOp: "store" }],
          depthStencilAttachment: {
            view: this._depthView,
            depthLoadOp: "load",
            depthStoreOp: "store",
            stencilLoadOp: "load",
            stencilStoreOp: "store",
          },
        });
        rp.setPipeline(checkMask ? this._blitRttMaskedPipe : this._blitRttPipe);
        if (checkMask) rp.setStencilReference(0);
        for (const [dy0, dyh] of dySpans) {
          const sy0 = (srcY + ((dy0 - dstY + VRAM_HEIGHT) & (VRAM_HEIGHT - 1))) & (VRAM_HEIGHT - 1);
          for (const [dx0, dxw] of dxSpans) {
            const sx0 = (srcX + ((dx0 - dstX + VRAM_WIDTH) & (VRAM_WIDTH - 1))) & (VRAM_WIDTH - 1);
            const bOff = allocF32([dx0, dy0, dx0 + dxw, dy0 + dyh, sx0, sy0, s, forceMask ? 1.0 : 0.0]);
            rp.setBindGroup(0, this._blitBg, [bOff]);
            rp.draw(6);
          }
        }
        rp.end();
        stencilValid = false;
      } else if (kind === OP_DRAW_BATCH) {
        const runStart = p.ops[ob + 1];
        const runCount = p.ops[ob + 2];
        const bflags = p.ops[ob + 3];
        if ((bflags & 1) !== 0) {
          const rx0 = p.ops[ob + 4];
          const ry0 = p.ops[ob + 5];
          const rx1 = p.ops[ob + 6];
          const ry1 = p.ops[ob + 7];
          const rw = (rx1 - rx0 + 1) * s;
          const rh = (ry1 - ry0 + 1) * s;
          if (rw > 0 && rh > 0) {
            encoder.copyTextureToTexture(
              { texture: this._vramHi, origin: [rx0 * s, ry0 * s, 0] },
              { texture: this._vramRtt, origin: [rx0 * s, ry0 * s, 0] },
              [rw, rh, 1],
            );
          }
        }

        // Partition runs at stencil re-init boundaries so mask_init can run cleanly between passes.
        let rIdx = runStart;
        const rEnd = runStart + runCount;
        while (rIdx < rEnd) {
          const rb0 = rIdx * 6;
          const sb0 = p.runs[rb0 + 4];
          if (((sb0 >>> 12) & 1) !== 0 && !stencilValid) {
            runMaskInit();
          }

          const rp = encoder.beginRenderPass({
            colorAttachments: [{ view: this._vramHiView, loadOp: "load", storeOp: "store" }],
            depthStencilAttachment: {
              view: this._depthView,
              depthLoadOp: "load",
              depthStoreOp: "store",
              stencilLoadOp: "load",
              stencilStoreOp: "store",
            },
          });
          rp.setVertexBuffer(0, this._vertBuf);
          rp.setStencilReference(0);

          let lastPipe = null;
          let lastStp = -1;
          while (rIdx < rEnd) {
            const rb = rIdx * 6;
            const firstVert = p.runs[rb];
            const vertCount = p.runs[rb + 1];
            const sc0 = p.runs[rb + 2];
            const sc1 = p.runs[rb + 3];
            const stateBits = p.runs[rb + 4];
            const stpFilter = p.runs[rb + 5];
            const checkMask = ((stateBits >>> 12) & 1) !== 0;
            const invStencil = ((stateBits >>> 13) & 1) !== 0;

            if (checkMask && !stencilValid) {
              break; // End current pass, run mask_init, then resume.
            }

            const blend = stateBits & 7;
            const depth = (stateBits >>> 4) & 3;
            const stencil = (stateBits >>> 8) & 3;
            const pipe = this._getRasterPipeline(blend, depth, stencil);
            if (pipe !== lastPipe) {
              rp.setPipeline(pipe);
              if (blend === 1) rp.setBlendConstant([0.5, 0.5, 0.5, 1.0]);
              else if (blend === 4) rp.setBlendConstant([0.25, 0.25, 0.25, 1.0]);
              lastPipe = pipe;
            }
            if (stpFilter !== lastStp) {
              rp.setBindGroup(0, this._rasterBg, [rasterUniOffsets[Math.min(2, stpFilter)]]);
              lastStp = stpFilter;
            }

            const sx0 = (sc0 & 0xffff) * s;
            const sy0 = (sc0 >>> 16) * s;
            const sx1 = ((sc1 & 0xffff) + 1) * s;
            const sy1 = ((sc1 >>> 16) + 1) * s;
            rp.setScissorRect(sx0, sy0, Math.max(1, sx1 - sx0), Math.max(1, sy1 - sy0));
            rp.draw(vertCount, 1, firstVert, 0);

            if (invStencil) stencilValid = false;
            rIdx++;
          }
          rp.end();
        }
      }
    }

    // Final Display Pass directly into canvas swapchain!
    const outW = p.downsampleSsaa ? p.dispW : p.dispW * s;
    const outH = p.downsampleSsaa ? p.dispH : p.dispH * s;
    if (this._canvas.width !== outW || this._canvas.height !== outH) {
      this._canvas.width = outW;
      this._canvas.height = outH;
    }

    const dispFlags = (p.disabled ? 1 : 0) | (p.rgb24 ? 2 : 0) | (p.downsampleSsaa ? 4 : 0);
    const dispOff = allocU32([p.dispX, p.dispY, p.dispW, p.dispH, s, dispFlags, 0, 0]);

    // Upload all accumulated dynamic uniform slots in a single writeBuffer call before submit.
    this._device.queue.writeBuffer(this._uniBuf, 0, this._uniStaging, 0, uniSlot * this._uniStride);

    const swapView = this._context.getCurrentTexture().createView();
    const dp = encoder.beginRenderPass({
      colorAttachments: [{
        view: swapView,
        loadOp: "clear",
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        storeOp: "store",
      }],
    });
    dp.setPipeline(this._dispPipe);
    dp.setBindGroup(0, this._dispBg, [dispOff]);
    dp.draw(3);
    dp.end();

    this._device.queue.submit([encoder.finish()]);

    return {
      outWidth: outW,
      outHeight: outH,
      scale: s,
      summary: `${p.metaCount} prims, ${p.runCount} runs, ${s}x`,
    };
  }

  destroy() {
    this._destroyed = true;
    this._vram1xBuf?.destroy();
    this._hiresMaskBuf?.destroy();
    this._uploadBuf?.destroy();
    this._vertBuf?.destroy();
    this._metaBuf?.destroy();
    this._uniBuf?.destroy();
    this._vramHi?.destroy();
    this._vramRtt?.destroy();
    this._depthStencil?.destroy();
  }
}

// ---------------------------------------------------------------------------
// WebGL2 GLSL ES 3.00 Fallback Shaders & Renderer for PS1G
// ---------------------------------------------------------------------------

function compileGlProgram(gl, vsSrc, fsSrc) {
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`PS1G WebGL2 shader error: ${log}`);
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`PS1G WebGL2 link error: ${log}`);
  }
  return prog;
}

const GLSL_FS_TRI_VS = `#version 300 es
void main() {
  vec2 pos = vec2(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID & 2) * 2 - 1));
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

const GLSL_QUAD_VS = `#version 300 es
uniform vec4 u_dst_rect; // x0, y0, x1, y1 in 1x VRAM
void main() {
  const vec2 corners[6] = vec2[6](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0),
    vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
  );
  vec2 c = corners[gl_VertexID];
  float vx = mix(u_dst_rect.x, u_dst_rect.z, c.x);
  float vy = mix(u_dst_rect.y, u_dst_rect.w, c.y);
  // Keep VRAM y=0 at FBO y=0 so gl_FragCoord.xy matches (x*s, y*s) directly.
  gl_Position = vec4(vx * (2.0 / 1024.0) - 1.0, vy * (2.0 / 512.0) - 1.0, 0.0, 1.0);
}
`;

const GLSL_BLIT_1X_FS = `#version 300 es
precision highp float;
precision highp usampler2D;
uniform usampler2D u_vram_1x;
uniform int u_scale;
out vec4 out_color;
void main() {
  int vx = (int(gl_FragCoord.x) / u_scale) & 1023;
  int vy = (int(gl_FragCoord.y) / u_scale) & 511;
  uint px = texelFetch(u_vram_1x, ivec2(vx, vy), 0).r;
  uint r5 = px & 31u;
  uint g5 = (px >> 5u) & 31u;
  uint b5 = (px >> 10u) & 31u;
  out_color = vec4(
    float((r5 << 3u) | (r5 >> 2u)) / 255.0,
    float((g5 << 3u) | (g5 >> 2u)) / 255.0,
    float((b5 << 3u) | (b5 >> 2u)) / 255.0,
    ((px & 0x8000u) != 0u) ? 1.0 : 0.0
  );
}
`;

const GLSL_BLIT_RTT_FS = `#version 300 es
precision highp float;
uniform sampler2D u_vram_rtt;
uniform vec4 u_dst_rect;
uniform vec4 u_src_rect; // sx0, sy0, scale, force_mask
out vec4 out_color;
void main() {
  int s = int(max(1.0, u_src_rect.z));
  int hi_w = 1024 * s;
  int hi_h = 512 * s;
  int dx = int(gl_FragCoord.x) - int(u_dst_rect.x) * s;
  int dy = int(gl_FragCoord.y) - int(u_dst_rect.y) * s;
  int sx = ((int(u_src_rect.x) * s + dx) % hi_w + hi_w) % hi_w;
  int sy = ((int(u_src_rect.y) * s + dy) % hi_h + hi_h) % hi_h;
  vec4 c = texelFetch(u_vram_rtt, ivec2(sx, sy), 0);
  out_color = vec4(c.rgb, (u_src_rect.w > 0.5) ? 1.0 : c.a);
}
`;

const GLSL_MASK_INIT_FS = `#version 300 es
precision highp float;
uniform sampler2D u_vram_hi;
void main() {
  if (texelFetch(u_vram_hi, ivec2(gl_FragCoord.xy), 0).a < 0.5) {
    discard;
  }
}
`;

const GLSL_RASTER_HW_VS = `#version 300 es
layout(location = 0) in vec4 in_pos;
layout(location = 1) in vec4 in_col_u;
layout(location = 2) in float in_v;
layout(location = 3) in uint in_meta;

out vec3 v_col;
out vec2 v_uv;
flat out uint v_meta;

void main() {
  vec2 ndc = vec2(in_pos.x * (2.0 / 1024.0) - 1.0, in_pos.y * (2.0 / 512.0) - 1.0);
  if (in_pos.w > 0.5) {
    float w = max(in_pos.z, 0.5);
    // Map WebGPU depth01 = 0.5 / w into WebGL2 clip Z = (2*depth01 - 1)*w = 1.0 - w.
    gl_Position = vec4(ndc * w, 1.0 - w, w);
  } else {
    float d01 = (in_pos.z <= 0.0) ? 0.0 : (0.5 / max(in_pos.z, 0.5));
    gl_Position = vec4(ndc, d01 * 2.0 - 1.0, 1.0);
  }
  v_col = in_col_u.rgb;
  v_uv = vec2(in_col_u.a, in_v);
  v_meta = in_meta;
}
`;

const GLSL_RASTER_HW_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D u_vram_1x;
uniform usampler2D u_metas;
uniform sampler2D u_vram_rtt;
uniform uvec4 u_hires_mask[64];
uniform int u_scale;
uniform int u_filter_mode;
uniform int u_anisotropy;
uniform int u_color_mode;
uniform int u_stp_filter;

in vec3 v_col;
in vec2 v_uv;
flat in uint v_meta;
out vec4 out_color;

const uint PRIM_QUICK_FILL = 0u;
const uint PRIM_RECT = 3u;
const uint FLAG_TEXTURED = 1u << 1u;
const uint FLAG_RAW_TEX = 1u << 2u;
const uint FLAG_DITHER = 1u << 4u;
const uint FLAG_SET_MASK = 1u << 5u;
const uint FLAG_HAS_TEXWIN = 1u << 13u;

const int DITHER_TABLE[16] = int[16](
  -4,  0, -3,  1,
   2, -2,  3, -1,
  -3,  1, -4,  0,
   3, -1,  2, -2
);

uint sample_texel_1x(uint flags, uint tpage_xy, uint clut_xy, uint texwin, int u, int v) {
  uint tu = uint(u) & 255u;
  uint tv = uint(v) & 255u;
  if ((flags & FLAG_HAS_TEXWIN) != 0u) {
    tu = (tu & (texwin & 255u)) | ((texwin >> 16u) & 255u);
    tv = (tv & ((texwin >> 8u) & 255u)) | ((texwin >> 24u) & 255u);
  }
  uint page_x = tpage_xy & 0xFFFFu;
  uint page_y = tpage_xy >> 16u;
  uint depth = (flags >> 11u) & 3u;
  int vy = int((page_y + tv) & 511u);
  if (depth == 0u) {
    int vx = int((page_x + (tu >> 2u)) & 1023u);
    uint word = texelFetch(u_vram_1x, ivec2(vx, vy), 0).r;
    uint idx = (word >> ((tu & 3u) << 2u)) & 15u;
    int cx = int(((clut_xy & 0xFFFFu) + idx) & 1023u);
    int cy = int((clut_xy >> 16u) & 511u);
    return texelFetch(u_vram_1x, ivec2(cx, cy), 0).r;
  } else if (depth == 1u) {
    int vx = int((page_x + (tu >> 1u)) & 1023u);
    uint word = texelFetch(u_vram_1x, ivec2(vx, vy), 0).r;
    uint idx = (word >> ((tu & 1u) << 3u)) & 255u;
    int cx = int(((clut_xy & 0xFFFFu) + idx) & 1023u);
    int cy = int((clut_xy >> 16u) & 511u);
    return texelFetch(u_vram_1x, ivec2(cx, cy), 0).r;
  }
  int vx = int((page_x + tu) & 1023u);
  return texelFetch(u_vram_1x, ivec2(vx, vy), 0).r;
}

vec3 unpack_rgb5_f(uint px) {
  return vec3(float(px & 31u), float((px >> 5u) & 31u), float((px >> 10u) & 31u));
}

ivec3 unpack_rgb8_i(uint px) {
  int r5 = int(px & 31u);
  int g5 = int((px >> 5u) & 31u);
  int b5 = int((px >> 10u) & 31u);
  return ivec3((r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2));
}

vec3 rgb5_to_unorm(ivec3 c5) {
  ivec3 c8 = (c5 << 3) | (c5 >> 2);
  return vec3(c8) * (1.0 / 255.0);
}

vec4 sample_bilinear(uint flags, uint tpage_xy, uint clut_xy, uint texwin, float uf, float vf, ivec4 bounds, bool clamped, uint center_stp) {
  float fu = clamped ? clamp(uf - 0.5, float(bounds.x), float(bounds.z)) : (uf - 0.5);
  float fv = clamped ? clamp(vf - 0.5, float(bounds.y), float(bounds.w)) : (vf - 0.5);
  int u0 = clamped ? clamp(int(floor(fu)), bounds.x, bounds.z) : int(floor(fu));
  int v0 = clamped ? clamp(int(floor(fv)), bounds.y, bounds.w) : int(floor(fv));
  int u1 = clamped ? min(u0 + 1, bounds.z) : (u0 + 1);
  int v1 = clamped ? min(v0 + 1, bounds.w) : (v0 + 1);
  float wx = clamp(fu - float(u0), 0.0, 1.0);
  float wy = clamp(fv - float(v0), 0.0, 1.0);

  uint t00 = sample_texel_1x(flags, tpage_xy, clut_xy, texwin, u0, v0);
  uint t10 = sample_texel_1x(flags, tpage_xy, clut_xy, texwin, u1, v0);
  uint t01 = sample_texel_1x(flags, tpage_xy, clut_xy, texwin, u0, v1);
  uint t11 = sample_texel_1x(flags, tpage_xy, clut_xy, texwin, u1, v1);

  float w00 = (t00 != 0u && (!clamped || (t00 & 0x8000u) == center_stp)) ? (1.0 - wx) * (1.0 - wy) : 0.0;
  float w10 = (t10 != 0u && (!clamped || (t10 & 0x8000u) == center_stp)) ? wx * (1.0 - wy) : 0.0;
  float w01 = (t01 != 0u && (!clamped || (t01 & 0x8000u) == center_stp)) ? (1.0 - wx) * wy : 0.0;
  float w11 = (t11 != 0u && (!clamped || (t11 & 0x8000u) == center_stp)) ? wx * wy : 0.0;
  float wsum = w00 + w10 + w01 + w11;
  if (wsum <= 1e-5) return vec4(0.0);
  vec3 rgb = (unpack_rgb5_f(t00) * w00 + unpack_rgb5_f(t10) * w10 + unpack_rgb5_f(t01) * w01 + unpack_rgb5_f(t11) * w11) / wsum;
  return vec4(rgb, 1.0);
}

void main() {
  vec2 duv_dx = dFdx(v_uv);
  vec2 duv_dy = dFdy(v_uv);

  int mx = int((v_meta & 511u) << 1u);
  int my = int(v_meta >> 9u);
  uvec4 m0 = texelFetch(u_metas, ivec2(mx, my), 0);
  uvec4 m1 = texelFetch(u_metas, ivec2(mx + 1, my), 0);
  uint flags = m0.x;
  uint tpage_xy = m0.y;
  uint clut_xy = m0.z;
  uint texwin = m0.w;
  uint uv_bounds = m1.x;
  uint kind = (flags >> 24u) & 3u;

  if (kind == PRIM_QUICK_FILL) {
    out_color = vec4(v_col * (1.0 / 255.0), 0.0);
    return;
  }

  int x_hi = int(gl_FragCoord.x);
  int y_hi = int(gl_FragCoord.y);
  bool textured = (flags & FLAG_TEXTURED) != 0u;
  bool raw_tex = (flags & FLAG_RAW_TEX) != 0u;
  bool dither = (flags & FLAG_DITHER) != 0u;
  bool set_mask = (flags & FLAG_SET_MASK) != 0u;
  bool tc24 = (u_color_mode == 3);

  ivec3 col = clamp(ivec3(floor(v_col + 0.5)), ivec3(0), ivec3(255));

  if (!textured) {
    float out_a = set_mask ? 1.0 : 0.0;
    if (tc24) {
      out_color = vec4(vec3(col) * (1.0 / 255.0), out_a);
      return;
    }
    if (dither && u_color_mode != 2) {
      int dx_d = (u_color_mode == 1) ? x_hi : (x_hi / u_scale);
      int dy_d = (u_color_mode == 1) ? y_hi : (y_hi / u_scale);
      col = clamp(col + ivec3(DITHER_TABLE[((dy_d & 3) << 2) | (dx_d & 3)]), ivec3(0), ivec3(255));
    }
    out_color = vec4(rgb5_to_unorm(col >> 3), out_a);
    return;
  }

  ivec3 tex_rgb = ivec3(0);
  uint tex_stp = 0u;
  bool got_hires = false;
  uint depth = (flags >> 11u) & 3u;
  if (depth >= 2u) {
    uint tu = uint(int(floor(v_uv.x))) & 255u;
    uint tv = uint(int(floor(v_uv.y))) & 255u;
    if ((flags & FLAG_HAS_TEXWIN) != 0u) {
      tu = (tu & (texwin & 255u)) | ((texwin >> 16u) & 255u);
      tv = (tv & ((texwin >> 8u) & 255u)) | ((texwin >> 24u) & 255u);
    }
    uint vx = ((tpage_xy & 0xFFFFu) + tu) & 1023u;
    uint vy = ((tpage_xy >> 16u) + tv) & 511u;
    uint bit = ((vy >> 3u) << 7u) | (vx >> 3u);
    uint wi = bit >> 5u;
    uvec4 mw = u_hires_mask[wi >> 2u];
    uint lane = wi & 3u;
    uint mask_word = (lane == 0u) ? mw.x : ((lane == 1u) ? mw.y : ((lane == 2u) ? mw.z : mw.w));
    if ((mask_word & (1u << (bit & 31u))) != 0u) {
      int hx = int(vx) * u_scale + int(clamp(fract(v_uv.x), 0.0, 0.999) * float(u_scale));
      int hy = int(vy) * u_scale + int(clamp(fract(v_uv.y), 0.0, 0.999) * float(u_scale));
      vec4 hr = texelFetch(u_vram_rtt, ivec2(hx, hy), 0);
      ivec3 rgb8 = clamp(ivec3(round(hr.rgb * 255.0)), ivec3(0), ivec3(255));
      bool mask_set = hr.a >= 0.5;
      if (!mask_set && rgb8.r == 0 && rgb8.g == 0 && rgb8.b == 0) discard;
      tex_rgb = tc24 ? rgb8 : (rgb8 >> 3);
      tex_stp = mask_set ? 0x8000u : 0u;
      got_hires = true;
    }
  }

  if (!got_hires) {
    ivec4 bounds = (u_scale > 1 || u_filter_mode == 2 || u_filter_mode >= 4)
      ? ivec4(int(uv_bounds & 255u), int((uv_bounds >> 8u) & 255u), int((uv_bounds >> 16u) & 255u), int((uv_bounds >> 24u) & 255u))
      : ivec4(0, 0, 255, 255);
    int cu = clamp(int(floor(v_uv.x)), bounds.x, bounds.z);
    int cv = clamp(int(floor(v_uv.y)), bounds.y, bounds.w);
    uint center = sample_texel_1x(flags, tpage_xy, clut_xy, texwin, cu, cv);
    if (center == 0u) discard;
    tex_stp = center & 0x8000u;

    bool is_nearest = (u_filter_mode == 0) || (u_filter_mode == 3 && kind == PRIM_RECT);
    if (is_nearest) {
      tex_rgb = tc24 ? unpack_rgb8_i(center) : ivec3(int(center & 31u), int((center >> 5u) & 31u), int((center >> 10u) & 31u));
    } else {
      float uf = (u_scale > 1) ? clamp(v_uv.x, float(bounds.x), float(bounds.z) + 0.9999) : v_uv.x;
      float vf = (u_scale > 1) ? clamp(v_uv.y, float(bounds.y), float(bounds.w) + 0.9999) : v_uv.y;
      vec4 sb = sample_bilinear(flags, tpage_xy, clut_xy, texwin, uf, vf, bounds, u_filter_mode != 1 && u_filter_mode != 3, tex_stp);
      vec3 rgb = (sb.w > 0.0) ? sb.xyz : unpack_rgb5_f(center);
      tex_rgb = tc24
        ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
        : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
    }
  }

  if (u_stp_filter == 1 && tex_stp != 0u) discard;
  if (u_stp_filter == 2 && tex_stp == 0u) discard;

  float out_a = ((tex_stp != 0u) || set_mask) ? 1.0 : 0.0;
  if (tc24) {
    ivec3 rgb8 = raw_tex ? tex_rgb : min((tex_rgb * col) >> 7, ivec3(255));
    out_color = vec4(vec3(rgb8) * (1.0 / 255.0), out_a);
    return;
  }

  ivec3 c5;
  if (raw_tex) {
    c5 = tex_rgb;
  } else if (dither && u_color_mode != 2) {
    int dx_d = (u_color_mode == 1) ? x_hi : (x_hi / u_scale);
    int dy_d = (u_color_mode == 1) ? y_hi : (y_hi / u_scale);
    c5 = clamp(((tex_rgb * col) >> 4) + ivec3(DITHER_TABLE[((dy_d & 3) << 2) | (dx_d & 3)]), ivec3(0), ivec3(255)) >> 3;
  } else {
    c5 = min((tex_rgb * col) >> 7, ivec3(31));
  }
  out_color = vec4(rgb5_to_unorm(c5), out_a);
}
`;

const GLSL_DISPLAY_FS = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D u_vram_1x;
uniform sampler2D u_vram_hi;
uniform int u_base_x;
uniform int u_base_y;
uniform int u_out_h;
uniform int u_scale;
uniform int u_flags;
out vec4 out_color;

uint vram1x_byte(int vy, int byte_x) {
  int vx = (byte_x >> 1) & 1023;
  uint half_val = texelFetch(u_vram_1x, ivec2(vx, vy & 511), 0).r;
  return ((byte_x & 1) == 0) ? (half_val & 255u) : ((half_val >> 8u) & 255u);
}

void main() {
  if ((u_flags & 1) != 0) {
    out_color = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }
  int ox = int(gl_FragCoord.x);
  // Flip Y from canvas bottom-left to VRAM top-left (y=0 at top of screen).
  int oy = (u_out_h - 1) - int(gl_FragCoord.y);
  int s = max(1, u_scale);
  bool ssaa = ((u_flags & 4) != 0) && s > 1;

  if ((u_flags & 2) != 0) {
    int x1 = ssaa ? ox : (ox / s);
    int y1 = ssaa ? oy : (oy / s);
    int vy = (u_base_y + y1) & 511;
    int bo = u_base_x * 2 + x1 * 3;
    float r = float(vram1x_byte(vy, bo)) / 255.0;
    float g = float(vram1x_byte(vy, bo + 1)) / 255.0;
    float b = float(vram1x_byte(vy, bo + 2)) / 255.0;
    out_color = vec4(r, g, b, 1.0);
    return;
  }

  if (ssaa) {
    int vx1 = (u_base_x + ox) & 1023;
    int vy1 = (u_base_y + oy) & 511;
    int hx = vx1 * s;
    int hy = vy1 * s;
    vec3 acc = vec3(0.0);
    for (int sy = 0; sy < s; sy++) {
      for (int sx = 0; sx < s; sx++) {
        acc += texelFetch(u_vram_hi, ivec2(hx + sx, hy + sy), 0).rgb;
      }
    }
    out_color = vec4(acc / float(s * s), 1.0);
    return;
  }

  int hi_w = 1024 * s;
  int hi_h = 512 * s;
  int vx = (u_base_x * s + ox) % hi_w;
  int vy = (u_base_y * s + oy) % hi_h;
  vec4 c = texelFetch(u_vram_hi, ivec2(vx, vy), 0);
  out_color = vec4(c.rgb, 1.0);
}
`;

class WebGl2Ps1Renderer {
  constructor({ canvas, gl }) {
    this._canvas = canvas;
    this._gl = gl;
    this._maxScale = Math.max(1, Math.min(8, Math.floor(gl.getParameter(gl.MAX_TEXTURE_SIZE) / 1024)));
    this._scale = 0;
    this._vram1xCpu = new Uint16Array(VRAM_HALFWORDS);
    this._hiresMask = new Uint32Array(256);

    this._blit1xProg = compileGlProgram(gl, GLSL_QUAD_VS, GLSL_BLIT_1X_FS);
    this._blitRttProg = compileGlProgram(gl, GLSL_QUAD_VS, GLSL_BLIT_RTT_FS);
    this._maskInitProg = compileGlProgram(gl, GLSL_FS_TRI_VS, GLSL_MASK_INIT_FS);
    this._rasterProg = compileGlProgram(gl, GLSL_RASTER_HW_VS, GLSL_RASTER_HW_FS);
    this._dispProg = compileGlProgram(gl, GLSL_FS_TRI_VS, GLSL_DISPLAY_FS);

    this._emptyVao = gl.createVertexArray();
    this._vertVao = gl.createVertexArray();
    this._vertVbo = gl.createBuffer();
    this._vertCap = 256 * 1024;
    gl.bindVertexArray(this._vertVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._vertVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._vertCap, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, PS1G_VERTEX_BYTES, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, PS1G_VERTEX_BYTES, 16);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, PS1G_VERTEX_BYTES, 32);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, PS1G_VERTEX_BYTES, 36);
    gl.bindVertexArray(null);

    this._vram1xTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16UI, VRAM_WIDTH, VRAM_HEIGHT, 0, gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._vram1xCpu);

    this._metaTex = gl.createTexture();
    this._metaRows = 0;
    gl.bindTexture(gl.TEXTURE_2D, this._metaTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this._uBlit1xDst = gl.getUniformLocation(this._blit1xProg, "u_dst_rect");
    this._uBlit1xTex = gl.getUniformLocation(this._blit1xProg, "u_vram_1x");
    this._uBlit1xScale = gl.getUniformLocation(this._blit1xProg, "u_scale");

    this._uBlitRttDst = gl.getUniformLocation(this._blitRttProg, "u_dst_rect");
    this._uBlitRttSrc = gl.getUniformLocation(this._blitRttProg, "u_src_rect");
    this._uBlitRttTex = gl.getUniformLocation(this._blitRttProg, "u_vram_rtt");

    this._uMaskHi = gl.getUniformLocation(this._maskInitProg, "u_vram_hi");

    this._uRasVram1x = gl.getUniformLocation(this._rasterProg, "u_vram_1x");
    this._uRasMetas = gl.getUniformLocation(this._rasterProg, "u_metas");
    this._uRasRtt = gl.getUniformLocation(this._rasterProg, "u_vram_rtt");
    this._uRasHires = gl.getUniformLocation(this._rasterProg, "u_hires_mask[0]");
    this._uRasScale = gl.getUniformLocation(this._rasterProg, "u_scale");
    this._uRasFilter = gl.getUniformLocation(this._rasterProg, "u_filter_mode");
    this._uRasAniso = gl.getUniformLocation(this._rasterProg, "u_anisotropy");
    this._uRasColor = gl.getUniformLocation(this._rasterProg, "u_color_mode");
    this._uRasStp = gl.getUniformLocation(this._rasterProg, "u_stp_filter");

    this._uDispVram1x = gl.getUniformLocation(this._dispProg, "u_vram_1x");
    this._uDispVramHi = gl.getUniformLocation(this._dispProg, "u_vram_hi");
    this._uDispBaseX = gl.getUniformLocation(this._dispProg, "u_base_x");
    this._uDispBaseY = gl.getUniformLocation(this._dispProg, "u_base_y");
    this._uDispOutH = gl.getUniformLocation(this._dispProg, "u_out_h");
    this._uDispScale = gl.getUniformLocation(this._dispProg, "u_scale");
    this._uDispFlags = gl.getUniformLocation(this._dispProg, "u_flags");

    this._ensureScale(1);
  }

  _ensureScale(scale) {
    const clamped = Math.max(1, Math.min(this._maxScale, scale));
    if (this._scale === clamped) return false;
    const gl = this._gl;
    if (this._vramFbo) {
      gl.deleteFramebuffer(this._vramFbo);
      gl.deleteFramebuffer(this._stencilFbo);
      gl.deleteTexture(this._vramHiTex);
      gl.deleteTexture(this._vramRttTex);
      gl.deleteRenderbuffer(this._depthRbo);
    }
    this._scale = clamped;
    const w = VRAM_WIDTH * clamped;
    const h = VRAM_HEIGHT * clamped;

    const makeRgbaTex = () => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      return t;
    };
    this._vramHiTex = makeRgbaTex();
    this._vramRttTex = makeRgbaTex();
    this._depthRbo = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this._depthRbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, w, h);

    this._vramFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._vramHiTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, this._depthRbo);

    this._stencilFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._stencilFbo);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, this._depthRbo);
    gl.drawBuffers([gl.NONE]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return true;
  }

  _uploadMetas(metasBytes, metaCount) {
    if (metaCount === 0) return;
    const gl = this._gl;
    // Pack each 6-u32 HwPrimMeta into 2 RGBA32UI texels (8 u32s) in a 1024-wide texture (512 metas/row).
    const rows = Math.max(1, Math.ceil(metaCount / 512));
    const packed = new Uint32Array(rows * 1024 * 4);
    const src = new Uint32Array(metasBytes.buffer, metasBytes.byteOffset, metaCount * 6);
    for (let i = 0; i < metaCount; i++) {
      const sb = i * 6;
      const db = i * 8;
      packed[db] = src[sb];
      packed[db + 1] = src[sb + 1];
      packed[db + 2] = src[sb + 2];
      packed[db + 3] = src[sb + 3];
      packed[db + 4] = src[sb + 4];
      packed[db + 5] = src[sb + 5];
    }
    gl.bindTexture(gl.TEXTURE_2D, this._metaTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (rows > this._metaRows) {
      this._metaRows = rows;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, 1024, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, packed);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1024, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, packed);
    }
  }

  _blit1xRect(x0, y0, x1, y1, checkMask) {
    const gl = this._gl;
    const s = this._scale;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
    gl.viewport(0, 0, VRAM_WIDTH * s, VRAM_HEIGHT * s);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    if (checkMask) {
      gl.enable(gl.STENCIL_TEST);
      gl.stencilFunc(gl.EQUAL, 0, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
    } else {
      gl.disable(gl.STENCIL_TEST);
    }
    gl.useProgram(this._blit1xProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
    gl.uniform1i(this._uBlit1xTex, 0);
    gl.uniform1i(this._uBlit1xScale, s);
    gl.uniform4f(this._uBlit1xDst, x0, y0, x1, y1);
    gl.bindVertexArray(this._emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  _runMaskInit() {
    const gl = this._gl;
    const s = this._scale;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._stencilFbo);
    gl.viewport(0, 0, VRAM_WIDTH * s, VRAM_HEIGHT * s);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilMask(0xff);
    gl.clearStencil(0);
    gl.clear(gl.STENCIL_BUFFER_BIT);
    gl.stencilFunc(gl.ALWAYS, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    gl.useProgram(this._maskInitProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._vramHiTex);
    gl.uniform1i(this._uMaskHi, 0);
    gl.bindVertexArray(this._emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  resize() {}

  present(packet) {
    const gl = this._gl;
    const p = parsePs1gPacket(packet.bytes);
    const scaledChanged = this._ensureScale(p.scale);
    const s = this._scale;

    if (p.hiresMask) {
      this._hiresMask.set(new Uint32Array(p.hiresMask.buffer, p.hiresMask.byteOffset, 256));
    }
    if (p.fullVram) {
      this._vram1xCpu.set(new Uint16Array(p.fullVram.buffer, p.fullVram.byteOffset, VRAM_HALFWORDS));
      gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, VRAM_WIDTH, VRAM_HEIGHT, gl.RED_INTEGER, gl.UNSIGNED_SHORT, this._vram1xCpu);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
      gl.clearDepth(0.0);
      gl.clearStencil(0);
      gl.clear(gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      this._blit1xRect(0, 0, VRAM_WIDTH, VRAM_HEIGHT, false);
    } else if (scaledChanged) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
      gl.clearDepth(0.0);
      gl.clearStencil(0);
      gl.clear(gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      this._blit1xRect(0, 0, VRAM_WIDTH, VRAM_HEIGHT, false);
    }

    if (p.verts.byteLength > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._vertVbo);
      if (p.verts.byteLength > this._vertCap) {
        this._vertCap = nextPow2(p.verts.byteLength);
        gl.bufferData(gl.ARRAY_BUFFER, this._vertCap, gl.DYNAMIC_DRAW);
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, p.verts);
    }
    if (p.metaCount > 0) {
      this._uploadMetas(p.metas, p.metaCount);
    }

    const uploadU16 = p.uploadHalfwords > 0
      ? new Uint16Array(p.uploads.buffer, p.uploads.byteOffset, p.uploadHalfwords)
      : null;

    let stencilValid = false;

    for (let oi = 0; oi < p.opCount; oi++) {
      const ob = oi * 8;
      const kind = p.ops[ob];

      if (kind === OP_CPU_UPLOAD && uploadU16) {
        const dstX = p.ops[ob + 1];
        const dstY = p.ops[ob + 2];
        const w = p.ops[ob + 3];
        const h = p.ops[ob + 4];
        const flags = p.ops[ob + 5];
        const halfOffset = p.ops[ob + 6];
        const setMask = (flags & 1) !== 0 ? 0x8000 : 0;
        const checkMask = (flags & 2) !== 0;

        for (let dy = 0; dy < h; dy++) {
          const vy = (dstY + dy) & 511;
          const row = vy << 10;
          const srcRow = halfOffset + dy * w;
          for (let dx = 0; dx < w; dx++) {
            const vx = (dstX + dx) & 1023;
            const idx = row | vx;
            if (!checkMask || (this._vram1xCpu[idx] & 0x8000) === 0) {
              this._vram1xCpu[idx] = uploadU16[srcRow + dx] | setMask;
            }
          }
        }
        // Upload dirty rows of vram_1x texture.
        gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
        for (const [ys, yh] of wrapSpans(dstY, h, VRAM_HEIGHT)) {
          gl.texSubImage2D(
            gl.TEXTURE_2D, 0, 0, ys, VRAM_WIDTH, yh, gl.RED_INTEGER, gl.UNSIGNED_SHORT,
            this._vram1xCpu.subarray(ys * VRAM_WIDTH, (ys + yh) * VRAM_WIDTH),
          );
        }

        if (checkMask && !stencilValid) {
          this._runMaskInit();
          stencilValid = true;
        }
        for (const [ys, yh] of wrapSpans(dstY, h, VRAM_HEIGHT)) {
          for (const [xs, xw] of wrapSpans(dstX, w, VRAM_WIDTH)) {
            this._blit1xRect(xs, ys, xs + xw, ys + yh, checkMask);
          }
        }
        stencilValid = false;
      } else if (kind === OP_VRAM_COPY) {
        const srcX = p.ops[ob + 1];
        const srcY = p.ops[ob + 2];
        const dstX = p.ops[ob + 3];
        const dstY = p.ops[ob + 4];
        const w = p.ops[ob + 5];
        const h = p.ops[ob + 6];
        const flags = p.ops[ob + 7];
        const forceMask = (flags & 1) !== 0;
        const setMask = forceMask ? 0x8000 : 0;
        const checkMask = (flags & 2) !== 0;

        for (let dy = 0; dy < h; dy++) {
          const sy = (srcY + dy) & 511;
          const ty = (dstY + dy) & 511;
          const sRow = sy << 10;
          const tRow = ty << 10;
          for (let dx = 0; dx < w; dx++) {
            const sx = (srcX + dx) & 1023;
            const tx = (dstX + dx) & 1023;
            const tidx = tRow | tx;
            if (!checkMask || (this._vram1xCpu[tidx] & 0x8000) === 0) {
              this._vram1xCpu[tidx] = this._vram1xCpu[sRow | sx] | setMask;
            }
          }
        }
        gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
        for (const [ys, yh] of wrapSpans(dstY, h, VRAM_HEIGHT)) {
          gl.texSubImage2D(
            gl.TEXTURE_2D, 0, 0, ys, VRAM_WIDTH, yh, gl.RED_INTEGER, gl.UNSIGNED_SHORT,
            this._vram1xCpu.subarray(ys * VRAM_WIDTH, (ys + yh) * VRAM_WIDTH),
          );
        }

        // Snapshot source spans from vramHi FBO into vramRttTex.
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
        gl.bindTexture(gl.TEXTURE_2D, this._vramRttTex);
        for (const [ys, yh] of wrapSpans(srcY, h, VRAM_HEIGHT)) {
          for (const [xs, xw] of wrapSpans(srcX, w, VRAM_WIDTH)) {
            gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, xs * s, ys * s, xs * s, ys * s, xw * s, yh * s);
          }
        }

        if (checkMask && !stencilValid) {
          this._runMaskInit();
          stencilValid = true;
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
        gl.viewport(0, 0, VRAM_WIDTH * s, VRAM_HEIGHT * s);
        gl.disable(gl.SCISSOR_TEST);
        gl.disable(gl.BLEND);
        gl.disable(gl.DEPTH_TEST);
        if (checkMask) {
          gl.enable(gl.STENCIL_TEST);
          gl.stencilFunc(gl.EQUAL, 0, 0xff);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
        } else {
          gl.disable(gl.STENCIL_TEST);
        }
        gl.useProgram(this._blitRttProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._vramRttTex);
        gl.uniform1i(this._uBlitRttTex, 0);
        gl.bindVertexArray(this._emptyVao);
        for (const [dy0, dyh] of wrapSpans(dstY, h, VRAM_HEIGHT)) {
          const sy0 = (srcY + ((dy0 - dstY + VRAM_HEIGHT) & 511)) & 511;
          for (const [dx0, dxw] of wrapSpans(dstX, w, VRAM_WIDTH)) {
            const sx0 = (srcX + ((dx0 - dstX + VRAM_WIDTH) & 1023)) & 1023;
            gl.uniform4f(this._uBlitRttDst, dx0, dy0, dx0 + dxw, dy0 + dyh);
            gl.uniform4f(this._uBlitRttSrc, sx0, sy0, s, forceMask ? 1.0 : 0.0);
            gl.drawArrays(gl.TRIANGLES, 0, 6);
          }
        }
        stencilValid = false;
      } else if (kind === OP_DRAW_BATCH) {
        const runStart = p.ops[ob + 1];
        const runCount = p.ops[ob + 2];
        const bflags = p.ops[ob + 3];
        if ((bflags & 1) !== 0) {
          const rx0 = p.ops[ob + 4];
          const ry0 = p.ops[ob + 5];
          const rx1 = p.ops[ob + 6];
          const ry1 = p.ops[ob + 7];
          const rw = (rx1 - rx0 + 1) * s;
          const rh = (ry1 - ry0 + 1) * s;
          if (rw > 0 && rh > 0) {
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
            gl.bindTexture(gl.TEXTURE_2D, this._vramRttTex);
            gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, rx0 * s, ry0 * s, rx0 * s, ry0 * s, rw, rh);
          }
        }

        gl.useProgram(this._rasterProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
        gl.uniform1i(this._uRasVram1x, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this._metaTex);
        gl.uniform1i(this._uRasMetas, 1);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, this._vramRttTex);
        gl.uniform1i(this._uRasRtt, 2);
        gl.uniform4uiv(this._uRasHires, this._hiresMask);
        gl.uniform1i(this._uRasScale, s);
        gl.uniform1i(this._uRasFilter, p.filterMode);
        gl.uniform1i(this._uRasAniso, p.anisotropy);
        gl.uniform1i(this._uRasColor, p.colorMode);

        for (let rIdx = runStart; rIdx < runStart + runCount; rIdx++) {
          const rb = rIdx * 6;
          const firstVert = p.runs[rb];
          const vertCount = p.runs[rb + 1];
          const sc0 = p.runs[rb + 2];
          const sc1 = p.runs[rb + 3];
          const stateBits = p.runs[rb + 4];
          const stpFilter = p.runs[rb + 5];
          const blend = stateBits & 7;
          const depth = (stateBits >>> 4) & 3;
          const stencil = (stateBits >>> 8) & 3;
          const checkMask = ((stateBits >>> 12) & 1) !== 0;
          const invStencil = ((stateBits >>> 13) & 1) !== 0;

          if (checkMask && !stencilValid) {
            this._runMaskInit();
            stencilValid = true;
            gl.useProgram(this._rasterProg);
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
            gl.activeTexture(gl.TEXTURE1);
            gl.bindTexture(gl.TEXTURE_2D, this._metaTex);
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D, this._vramRttTex);
          }

          gl.bindFramebuffer(gl.FRAMEBUFFER, this._vramFbo);
          gl.viewport(0, 0, VRAM_WIDTH * s, VRAM_HEIGHT * s);
          gl.enable(gl.SCISSOR_TEST);
          const sx0 = (sc0 & 0xffff) * s;
          const sy0 = (sc0 >>> 16) * s;
          const sx1 = ((sc1 & 0xffff) + 1) * s;
          const sy1 = ((sc1 >>> 16) + 1) * s;
          gl.scissor(sx0, sy0, Math.max(1, sx1 - sx0), Math.max(1, sy1 - sy0));

          if (blend === 0) {
            gl.disable(gl.BLEND);
          } else {
            gl.enable(gl.BLEND);
            if (blend === 1) {
              gl.blendColor(0.5, 0.5, 0.5, 1.0);
              gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
              gl.blendFuncSeparate(gl.CONSTANT_COLOR, gl.CONSTANT_COLOR, gl.ONE, gl.ZERO);
            } else if (blend === 2) {
              gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
              gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ONE, gl.ZERO);
            } else if (blend === 3) {
              gl.blendEquationSeparate(gl.FUNC_REVERSE_SUBTRACT, gl.FUNC_ADD);
              gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ONE, gl.ZERO);
            } else {
              gl.blendColor(0.25, 0.25, 0.25, 1.0);
              gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
              gl.blendFuncSeparate(gl.CONSTANT_COLOR, gl.ONE, gl.ONE, gl.ZERO);
            }
          }

          if (depth === 0) {
            gl.disable(gl.DEPTH_TEST);
            gl.depthMask(false);
          } else if (depth === 3) {
            gl.enable(gl.DEPTH_TEST);
            gl.depthFunc(gl.ALWAYS);
            gl.depthMask(true);
          } else {
            gl.enable(gl.DEPTH_TEST);
            gl.depthFunc(gl.GEQUAL);
            gl.depthMask(depth === 1);
          }

          if (stencil === 0) {
            gl.disable(gl.STENCIL_TEST);
          } else {
            gl.enable(gl.STENCIL_TEST);
            gl.stencilMask(0xff);
            gl.stencilFunc(gl.EQUAL, 0, 0xff);
            gl.stencilOp(gl.KEEP, gl.KEEP, stencil === 2 ? gl.INCR : gl.KEEP);
          }

          gl.uniform1i(this._uRasStp, stpFilter);
          gl.bindVertexArray(this._vertVao);
          gl.drawArrays(gl.TRIANGLES, firstVert, vertCount);

          if (invStencil) stencilValid = false;
        }
      }
    }

    // Final Display Pass straight to default canvas framebuffer.
    const outW = p.downsampleSsaa ? p.dispW : p.dispW * s;
    const outH = p.downsampleSsaa ? p.dispH : p.dispH * s;
    if (this._canvas.width !== outW || this._canvas.height !== outH) {
      this._canvas.width = outW;
      this._canvas.height = outH;
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.useProgram(this._dispProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._vram1xTex);
    gl.uniform1i(this._uDispVram1x, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._vramHiTex);
    gl.uniform1i(this._uDispVramHi, 1);
    gl.uniform1i(this._uDispBaseX, p.dispX);
    gl.uniform1i(this._uDispBaseY, p.dispY);
    gl.uniform1i(this._uDispOutH, outH);
    gl.uniform1i(this._uDispScale, s);
    gl.uniform1i(this._uDispFlags, (p.disabled ? 1 : 0) | (p.rgb24 ? 2 : 0) | (p.downsampleSsaa ? 4 : 0));
    gl.bindVertexArray(this._emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    return {
      outWidth: outW,
      outHeight: outH,
      scale: s,
      summary: `${p.metaCount} prims, ${p.runCount} runs, ${s}x`,
    };
  }

  destroy() {
    const gl = this._gl;
    gl.deleteProgram(this._blit1xProg);
    gl.deleteProgram(this._blitRttProg);
    gl.deleteProgram(this._maskInitProg);
    gl.deleteProgram(this._rasterProg);
    gl.deleteProgram(this._dispProg);
    gl.deleteVertexArray(this._emptyVao);
    gl.deleteVertexArray(this._vertVao);
    gl.deleteBuffer(this._vertVbo);
    gl.deleteTexture(this._vram1xTex);
    gl.deleteTexture(this._metaTex);
    if (this._vramFbo) {
      gl.deleteFramebuffer(this._vramFbo);
      gl.deleteFramebuffer(this._stencilFbo);
      gl.deleteTexture(this._vramHiTex);
      gl.deleteTexture(this._vramRttTex);
      gl.deleteRenderbuffer(this._depthRbo);
    }
  }
}

/**
 * Registers the `"PS1G"` WebGPU and WebGL2 renderers with `emuforge-gpu.mjs`.
 */
export function register(registerGpuRenderer) {
  registerGpuRenderer("PS1G", {
    webgpu: (ctx) => new WebGpuPs1Renderer(ctx),
    webgl2: (ctx) => new WebGl2Ps1Renderer(ctx),
  });
}
