#version 450

// Hardware upscaled PlayStation vertex shader for ps1-gpu-vk.
// Transforms 1x VRAM coordinates [0..1024] x [0..512] into Vulkan NDC [-1..1] x [-1..1]
// with optional reversed-Z PGXP depth (0.5 / max(z, 0.5)) and 1/z perspective interpolation.

layout(location = 0) in vec4 in_pos;   // x, y (1x VRAM), z (>0, or 0 for QuickFill depth clear), persp_flag (0 or 1)
layout(location = 1) in vec4 in_col_u; // r, g, b (0..255), u
layout(location = 2) in float in_v;    // v
layout(location = 3) in uint in_meta;  // index into HwPrimMeta SSBO

layout(location = 0) out vec3 v_col;
layout(location = 1) out vec2 v_uv;
layout(location = 2) flat out uint v_meta;

void main() {
    vec2 ndc = vec2(in_pos.x * (2.0 / 1024.0) - 1.0, in_pos.y * (2.0 / 512.0) - 1.0);
    if (in_pos.w > 0.5) {
        // Perspective-correct PGXP: clip.w = z, clip.z = 0.5 -> depth = 0.5 / z (reversed-Z in (0, 1]).
        float w = max(in_pos.z, 0.5);
        gl_Position = vec4(ndc * w, 0.5, w);
    } else {
        // Affine geometry: clip.w = 1.0, reversed-Z depth = 0.5 / max(z, 0.5) (or 0.0 for QuickFill).
        float depth = (in_pos.z <= 0.0) ? 0.0 : (0.5 / max(in_pos.z, 0.5));
        gl_Position = vec4(ndc, depth, 1.0);
    }
    v_col = in_col_u.rgb;
    v_uv = vec2(in_col_u.a, in_v);
    v_meta = in_meta;
}
