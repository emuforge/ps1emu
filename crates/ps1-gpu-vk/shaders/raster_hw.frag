#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// Hardware upscaled PlayStation fragment shader for ps1-gpu-vk.
// Implements exact 4bpp/8bpp/15bpp CLUT + texture window addressing, high-res 15bpp RTT
// sampling, all 7 texture filters, hardware dFdx/dFdy anisotropy, PS1 modulation, dithering,
// TrueColor24Bit, mask bit output in alpha, and 2-pass textured semi-transparency STP split.

struct HwPrimMeta {
    uint flags;     // common.glsl FLAG_* + kind in bits 24..25
    uint tpage_xy;  // low16 = page_x, high16 = page_y
    uint clut_xy;   // low16 = clut_x, high16 = clut_y
    uint texwin;    // b0=win_mask_x, b1=win_mask_y, b2=win_off_x, b3=win_off_y
    uint uv_bounds; // u_min | v_min<<8 | u_max<<16 | v_max<<24
    uint _pad;
};

layout(set = 0, binding = 0, std430) readonly buffer Vram1xBuf {
    uint vram_1x[];
};

layout(set = 0, binding = 1, std430) readonly buffer HwMetaBuf {
    HwPrimMeta metas[];
};

layout(set = 0, binding = 2, std430) readonly buffer HiresMaskBuf {
    uint hires_mask[];
};

layout(set = 0, binding = 3, rgba8) uniform readonly image2D vram_hi_rtt;

layout(push_constant) uniform Push {
    uint scale;       // 1, 2, or 4
    uint filter_mode; // 0=Nearest, 1=Bilinear, 2=BilinearNoEdgeBleed, 3=Bilinear3dOnly, 4=ThreePoint, 5=Xbr, 6=Jinc2
    uint anisotropy;  // 1 = off, 2, 4, 8, 16
    uint color_mode;  // 0=Native15Bit, 1=ScaledDither, 2=NoDither15Bit, 3=TrueColor24Bit
    uint stp_filter;  // 0 = accept all, 1 = only STP==0, 2 = only STP!=0
} pc;

layout(location = 0) in vec3 v_col;
layout(location = 1) in vec2 v_uv;
layout(location = 2) flat in uint v_meta;

layout(location = 0) out vec4 out_color;

uint sample_texel_1x_raw(HwPrimMeta m, int u, int v) {
    uint tu = uint(u) & 255u;
    uint tv = uint(v) & 255u;
    if ((m.flags & FLAG_HAS_TEXWIN) != 0u) {
        uint wm_x = m.texwin & 255u;
        uint wm_y = (m.texwin >> 8u) & 255u;
        uint wo_x = (m.texwin >> 16u) & 255u;
        uint wo_y = (m.texwin >> 24u) & 255u;
        tu = (tu & wm_x) | wo_x;
        tv = (tv & wm_y) | wo_y;
    }

    uint page_x = m.tpage_xy & 0xFFFFu;
    uint page_y = m.tpage_xy >> 16u;
    uint depth  = (m.flags >> 11u) & 3u;
    uint vy = (page_y + tv) & VRAM_MASK_Y;
    uint row = vy << 10u;

    if (depth == 0u) {
        uint vx = (page_x + (tu >> 2u)) & VRAM_MASK_X;
        uint word = vram_1x[row | vx];
        uint idx = (word >> ((tu & 3u) << 2u)) & 15u;
        uint cx = ((m.clut_xy & 0xFFFFu) + idx) & VRAM_MASK_X;
        uint cy = (m.clut_xy >> 16u) & VRAM_MASK_Y;
        return vram_1x[(cy << 10u) | cx];
    } else if (depth == 1u) {
        uint vx = (page_x + (tu >> 1u)) & VRAM_MASK_X;
        uint word = vram_1x[row | vx];
        uint idx = (word >> ((tu & 1u) << 3u)) & 255u;
        uint cx = ((m.clut_xy & 0xFFFFu) + idx) & VRAM_MASK_X;
        uint cy = (m.clut_xy >> 16u) & VRAM_MASK_Y;
        return vram_1x[(cy << 10u) | cx];
    } else {
        uint vx = (page_x + tu) & VRAM_MASK_X;
        return vram_1x[row | vx];
    }
}

bool try_sample_hires_15bpp(HwPrimMeta m, float uf, float vf, out vec4 out_rgba) {
    uint depth = (m.flags >> 11u) & 3u;
    if (depth < 2u) {
        return false;
    }
    uint tu = uint(int(floor(uf))) & 255u;
    uint tv = uint(int(floor(vf))) & 255u;
    if ((m.flags & FLAG_HAS_TEXWIN) != 0u) {
        uint wm_x = m.texwin & 255u;
        uint wm_y = (m.texwin >> 8u) & 255u;
        uint wo_x = (m.texwin >> 16u) & 255u;
        uint wo_y = (m.texwin >> 24u) & 255u;
        tu = (tu & wm_x) | wo_x;
        tv = (tv & wm_y) | wo_y;
    }
    uint page_x = m.tpage_xy & 0xFFFFu;
    uint page_y = m.tpage_xy >> 16u;
    uint vx = (page_x + tu) & VRAM_MASK_X;
    uint vy = (page_y + tv) & VRAM_MASK_Y;
    uint bit = ((vy >> 3u) << 7u) | (vx >> 3u);
    if ((hires_mask[bit >> 5u] & (1u << (bit & 31u))) == 0u) {
        return false;
    }
    int s = int(pc.scale);
    float frac_u = clamp(fract(uf), 0.0, 0.999);
    float frac_v = clamp(fract(vf), 0.0, 0.999);
    int hx = int(vx) * s + int(frac_u * float(s));
    int hy = int(vy) * s + int(frac_v * float(s));
    out_rgba = imageLoad(vram_hi_rtt, ivec2(hx, hy));
    return true;
}

vec3 unpack_rgb555_f(uint px) {
    return vec3(float(px & 31u), float((px >> 5u) & 31u), float((px >> 10u) & 31u));
}

ivec4 unpack_uv_bounds(uint b) {
    return ivec4(
        int(b & 255u),
        int((b >> 8u) & 255u),
        int((b >> 16u) & 255u),
        int((b >> 24u) & 255u)
    );
}

vec4 sample_bilinear(HwPrimMeta m, float uf, float vf) {
    float fu = uf - 0.5;
    float fv = vf - 0.5;
    int u0 = int(floor(fu));
    int v0 = int(floor(fv));
    float wx = fu - float(u0);
    float wy = fv - float(v0);

    uint t00 = sample_texel_1x_raw(m, u0,     v0);
    uint t10 = sample_texel_1x_raw(m, u0 + 1, v0);
    uint t01 = sample_texel_1x_raw(m, u0,     v0 + 1);
    uint t11 = sample_texel_1x_raw(m, u0 + 1, v0 + 1);

    uint nearest = (wx < 0.5) ? ((wy < 0.5) ? t00 : t01) : ((wy < 0.5) ? t10 : t11);
    if (nearest == 0u) {
        return vec4(0.0);
    }

    float w00 = (t00 != 0u) ? (1.0 - wx) * (1.0 - wy) : 0.0;
    float w10 = (t10 != 0u) ? wx * (1.0 - wy) : 0.0;
    float w01 = (t01 != 0u) ? (1.0 - wx) * wy : 0.0;
    float w11 = (t11 != 0u) ? wx * wy : 0.0;
    float wsum = w00 + w10 + w01 + w11;
    vec3 rgb = (
        unpack_rgb555_f(t00) * w00 +
        unpack_rgb555_f(t10) * w10 +
        unpack_rgb555_f(t01) * w01 +
        unpack_rgb555_f(t11) * w11
    ) / max(wsum, 1e-5);
    return vec4(rgb, 1.0);
}

vec4 sample_bilinear_clamped(HwPrimMeta m, float uf, float vf, ivec4 bounds, uint center_stp) {
    float fu = clamp(uf - 0.5, float(bounds.x), float(bounds.z));
    float fv = clamp(vf - 0.5, float(bounds.y), float(bounds.w));
    int u0 = clamp(int(floor(fu)), bounds.x, bounds.z);
    int v0 = clamp(int(floor(fv)), bounds.y, bounds.w);
    int u1 = min(u0 + 1, bounds.z);
    int v1 = min(v0 + 1, bounds.w);
    float wx = clamp(fu - float(u0), 0.0, 1.0);
    float wy = clamp(fv - float(v0), 0.0, 1.0);

    uint t00 = sample_texel_1x_raw(m, u0, v0);
    uint t10 = sample_texel_1x_raw(m, u1, v0);
    uint t01 = sample_texel_1x_raw(m, u0, v1);
    uint t11 = sample_texel_1x_raw(m, u1, v1);

    float w00 = (t00 != 0u && (t00 & 0x8000u) == center_stp) ? (1.0 - wx) * (1.0 - wy) : 0.0;
    float w10 = (t10 != 0u && (t10 & 0x8000u) == center_stp) ? wx * (1.0 - wy) : 0.0;
    float w01 = (t01 != 0u && (t01 & 0x8000u) == center_stp) ? (1.0 - wx) * wy : 0.0;
    float w11 = (t11 != 0u && (t11 & 0x8000u) == center_stp) ? wx * wy : 0.0;
    float wsum = w00 + w10 + w01 + w11;
    if (wsum <= 1e-5) {
        return vec4(0.0);
    }
    vec3 rgb = (
        unpack_rgb555_f(t00) * w00 +
        unpack_rgb555_f(t10) * w10 +
        unpack_rgb555_f(t01) * w01 +
        unpack_rgb555_f(t11) * w11
    ) / wsum;
    return vec4(rgb, 1.0);
}

vec4 sample_three_point(HwPrimMeta m, float uf, float vf, ivec4 bounds) {
    float fu = clamp(uf - 0.5, float(bounds.x), float(bounds.z));
    float fv = clamp(vf - 0.5, float(bounds.y), float(bounds.w));
    int u0 = clamp(int(floor(fu)), bounds.x, bounds.z);
    int v0 = clamp(int(floor(fv)), bounds.y, bounds.w);
    int u1 = min(u0 + 1, bounds.z);
    int v1 = min(v0 + 1, bounds.w);
    float wx = clamp(fu - float(u0), 0.0, 1.0);
    float wy = clamp(fv - float(v0), 0.0, 1.0);

    uint t0, t1, t2;
    float b0, b1, b2;
    if (wx + wy <= 1.0) {
        t0 = sample_texel_1x_raw(m, u0, v0);
        t1 = sample_texel_1x_raw(m, u1, v0);
        t2 = sample_texel_1x_raw(m, u0, v1);
        b0 = 1.0 - wx - wy;
        b1 = wx;
        b2 = wy;
    } else {
        t0 = sample_texel_1x_raw(m, u1, v1);
        t1 = sample_texel_1x_raw(m, u0, v1);
        t2 = sample_texel_1x_raw(m, u1, v0);
        b0 = wx + wy - 1.0;
        b1 = 1.0 - wx;
        b2 = 1.0 - wy;
    }

    float w0 = (t0 != 0u) ? b0 : 0.0;
    float w1 = (t1 != 0u) ? b1 : 0.0;
    float w2 = (t2 != 0u) ? b2 : 0.0;
    float wsum = w0 + w1 + w2;
    if (wsum <= 1e-5) {
        return vec4(0.0);
    }
    vec3 rgb = (
        unpack_rgb555_f(t0) * w0 +
        unpack_rgb555_f(t1) * w1 +
        unpack_rgb555_f(t2) * w2
    ) / wsum;
    return vec4(rgb, 1.0);
}

float xbr_yuv_dist(uint c1, uint c2) {
    if (c1 == c2) {
        return 0.0;
    }
    if (c1 == 0u || c2 == 0u) {
        return 4096.0;
    }
    vec3 d = unpack_rgb555_f(c1) - unpack_rgb555_f(c2);
    float y = abs(0.299 * d.r + 0.587 * d.g + 0.114 * d.b);
    float u = abs(-0.168736 * d.r - 0.331264 * d.g + 0.5 * d.b);
    float v = abs(0.5 * d.r - 0.418688 * d.g - 0.081312 * d.b);
    return 48.0 * y + 7.0 * u + 6.0 * v;
}

uint sample_clamped_texel(HwPrimMeta m, int u, int v, ivec4 bounds) {
    return sample_texel_1x_raw(m, clamp(u, bounds.x, bounds.z), clamp(v, bounds.y, bounds.w));
}

vec3 sample_xbr(HwPrimMeta m, float uf, float vf, ivec4 bounds, uint center) {
    float uf_c = clamp(uf, float(bounds.x), float(bounds.z + 1) - 1e-4);
    float vf_c = clamp(vf, float(bounds.y), float(bounds.w + 1) - 1e-4);
    int cu = clamp(int(floor(uf_c)), bounds.x, bounds.z);
    int cv = clamp(int(floor(vf_c)), bounds.y, bounds.w);

    float half_step = 0.5 / float(pc.scale);
    float fx = clamp(uf_c - float(cu) + half_step, 0.0, 0.9999);
    float fy = clamp(vf_c - float(cv) + half_step, 0.0, 0.9999);

    int sx = (fx >= 0.5) ? 1 : -1;
    int sy = (fy >= 0.5) ? 1 : -1;
    float lx = (fx >= 0.5) ? (fx - 0.5) : (0.5 - fx);
    float ly = (fy >= 0.5) ? (fy - 0.5) : (0.5 - fy);

    uint e  = center;
    uint f  = sample_clamped_texel(m, cu + sx,     cv,          bounds);
    uint h  = sample_clamped_texel(m, cu,          cv + sy,     bounds);
    uint i  = sample_clamped_texel(m, cu + sx,     cv + sy,     bounds);
    uint b  = sample_clamped_texel(m, cu,          cv - sy,     bounds);
    uint d  = sample_clamped_texel(m, cu - sx,     cv,          bounds);
    uint c  = sample_clamped_texel(m, cu + sx,     cv - sy,     bounds);
    uint g  = sample_clamped_texel(m, cu - sx,     cv + sy,     bounds);
    uint f4 = sample_clamped_texel(m, cu + 2 * sx, cv,          bounds);
    uint i4 = sample_clamped_texel(m, cu + 2 * sx, cv + sy,     bounds);
    uint h5 = sample_clamped_texel(m, cu,          cv + 2 * sy, bounds);
    uint i5 = sample_clamped_texel(m, cu + sx,     cv + 2 * sy, bounds);

    float e_weight = xbr_yuv_dist(e, c) + xbr_yuv_dist(e, g)
                   + xbr_yuv_dist(i, h5) + xbr_yuv_dist(i, f4)
                   + 4.0 * xbr_yuv_dist(h, f);
    float i_weight = xbr_yuv_dist(h, d) + xbr_yuv_dist(h, i5)
                   + xbr_yuv_dist(f, i4) + xbr_yuv_dist(f, b)
                   + 4.0 * xbr_yuv_dist(e, i);

    vec3 e_rgb = unpack_rgb555_f(e);
    if (e_weight < i_weight && e != h && e != f) {
        uint blend_px = 0u;
        if (f != 0u && h != 0u) {
            blend_px = (xbr_yuv_dist(e, f) <= xbr_yuv_dist(e, h)) ? f : h;
        } else if (f != 0u) {
            blend_px = f;
        } else {
            blend_px = h;
        }
        if (blend_px != 0u) {
            float edri_left = xbr_yuv_dist(f, g);
            float edri_up   = xbr_yuv_dist(h, c);
            bool shallow = (2.0 * edri_left <= edri_up) && (e != g) && (d != g);
            bool steep   = (2.0 * edri_up <= edri_left) && (e != c) && (b != c);
            float alpha;
            if (shallow) {
                alpha = clamp((lx + 2.0 * ly - 0.5) * 2.0, 0.0, 1.0);
            } else if (steep) {
                alpha = clamp((2.0 * lx + ly - 0.5) * 2.0, 0.0, 1.0);
            } else {
                alpha = clamp((lx + ly - 0.375) * 4.0, 0.0, 1.0);
            }
            if (alpha > 0.0) {
                return mix(e_rgb, unpack_rgb555_f(blend_px), alpha);
            }
        }
    }
    return e_rgb;
}

float jinc_norm(float z) {
    float t = -0.25 * z * z;
    float s = 3.3500293e-19;
    s = s * t + 5.226046e-17;
    s = s * t + 6.89838e-15;
    s = s * t + 7.588218e-13;
    s = s * t + 6.829396e-11;
    s = s * t + 4.917165e-9;
    s = s * t + 2.7536125e-7;
    s = s * t + 1.1565172e-5;
    s = s * t + 3.4695517e-4;
    s = s * t + 6.9391034e-3;
    s = s * t + 8.3333336e-2;
    s = s * t + 0.5;
    return s * t + 1.0;
}

float jinc2_weight(float r) {
    if (r >= 2.0) {
        return 0.0;
    }
    if (r < 1e-5) {
        return 1.0;
    }
    float x = (7.0155868 * 0.5) * r;
    float w = (3.8317060 * 0.5) * r;
    return jinc_norm(x) * jinc_norm(w);
}

vec3 sample_jinc2(HwPrimMeta m, float uf, float vf, ivec4 bounds, uint center) {
    float fu = clamp(uf - 0.5, float(bounds.x), float(bounds.z));
    float fv = clamp(vf - 0.5, float(bounds.y), float(bounds.w));
    int u0 = clamp(int(floor(fu)), bounds.x, bounds.z);
    int v0 = clamp(int(floor(fv)), bounds.y, bounds.w);
    float wx = clamp(fu - float(u0), 0.0, 1.0);
    float wy = clamp(fv - float(v0), 0.0, 1.0);

    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    vec3 min_rgb = vec3(31.0);
    vec3 max_rgb = vec3(0.0);
    bool has_inner = false;

    for (int dy = -1; dy <= 2; dy++) {
        int tv = clamp(v0 + dy, bounds.y, bounds.w);
        float dv = float(dy) - wy;
        for (int dx = -1; dx <= 2; dx++) {
            int tu = clamp(u0 + dx, bounds.x, bounds.z);
            uint texel = sample_texel_1x_raw(m, tu, tv);
            if (texel == 0u) {
                continue;
            }
            vec3 c = unpack_rgb555_f(texel);
            if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
                min_rgb = min(min_rgb, c);
                max_rgb = max(max_rgb, c);
                has_inner = true;
            }
            float du = float(dx) - wx;
            float w = jinc2_weight(sqrt(du * du + dv * dv));
            acc += c * w;
            wsum += w;
        }
    }

    if (wsum <= 1e-4) {
        return unpack_rgb555_f(center);
    }
    vec3 res = acc / wsum;
    if (has_inner) {
        res = mix(res, clamp(res, min_rgb, max_rgb), 0.8);
    }
    return res;
}

bool sample_filtered_tex(
    HwPrimMeta m,
    uint kind,
    float uf,
    float vf,
    vec2 duv_dx,
    vec2 duv_dy,
    bool allow_aniso,
    out ivec3 out_rgb,
    out uint out_stp
) {
    bool tc24 = (pc.color_mode == COLOR_MODE_TRUE_COLOR_24);

    vec4 hires_rgba;
    if (try_sample_hires_15bpp(m, uf, vf, hires_rgba)) {
        ivec3 rgb8 = clamp(ivec3(round(hires_rgba.rgb * 255.0)), ivec3(0), ivec3(255));
        bool mask_set = hires_rgba.a >= 0.5;
        if (!mask_set && rgb8.r == 0 && rgb8.g == 0 && rgb8.b == 0) {
            return false;
        }
        out_rgb = tc24 ? rgb8 : (rgb8 >> 3);
        out_stp = mask_set ? 0x8000u : 0u;
        return true;
    }

    ivec4 bounds = (pc.scale > 1u || pc.filter_mode == 2u || pc.filter_mode >= 4u)
        ? unpack_uv_bounds(m.uv_bounds)
        : ivec4(0, 0, 255, 255);
    int cu = clamp(int(floor(uf)), bounds.x, bounds.z);
    int cv = clamp(int(floor(vf)), bounds.y, bounds.w);

    bool is_nearest = (pc.filter_mode == 0u) || (pc.filter_mode == 3u && kind == PRIM_RECT);
    if (is_nearest && (!allow_aniso || pc.anisotropy <= 1u)) {
        uint texel = sample_texel_1x_raw(m, cu, cv);
        if (texel == 0u) {
            return false;
        }
        out_rgb = tc24 ? unpack_vram_hi_rgb8(texel) : unpack_vram_hi_rgb5(texel);
        out_stp = texel & 0x8000u;
        return true;
    }

    uint center = sample_texel_1x_raw(m, cu, cv);
    if (center == 0u) {
        return false;
    }
    uint center_stp = center & 0x8000u;
    out_stp = center_stp;

    if (pc.scale > 1u) {
        uf = clamp(uf, float(bounds.x), float(bounds.z) + 0.9999);
        vf = clamp(vf, float(bounds.y), float(bounds.w) + 0.9999);
    }

    if (allow_aniso && pc.anisotropy > 1u) {
        float lx = length(duv_dx);
        float ly = length(duv_dy);
        vec2 major = (lx >= ly) ? duv_dx : duv_dy;
        float maj_len = max(lx, ly);
        float min_len = max(min(lx, ly), 1e-4);
        int taps = clamp(int(ceil(maj_len / min_len)), 1, int(pc.anisotropy));
        if (taps > 1 && maj_len > 0.25) {
            vec3 acc = vec3(0.0);
            float wsum = 0.0;
            for (int t = 0; t < taps; t++) {
                float frac = (float(t) + 0.5) / float(taps) - 0.5;
                vec2 uv_t = vec2(uf, vf) + major * frac;
                if (is_nearest) {
                    int tu = clamp(int(floor(uv_t.x)), bounds.x, bounds.z);
                    int tv = clamp(int(floor(uv_t.y)), bounds.y, bounds.w);
                    uint c_t = sample_texel_1x_raw(m, tu, tv);
                    if (c_t != 0u) {
                        acc += unpack_rgb555_f(c_t);
                        wsum += 1.0;
                    }
                } else if (pc.filter_mode == 1u || pc.filter_mode == 3u) {
                    vec4 s = sample_bilinear(m, uv_t.x, uv_t.y);
                    if (s.w > 0.0) {
                        acc += s.xyz;
                        wsum += 1.0;
                    }
                } else if (pc.filter_mode == 4u) {
                    vec4 s = sample_three_point(m, uv_t.x, uv_t.y, bounds);
                    if (s.w > 0.0) {
                        acc += s.xyz;
                        wsum += 1.0;
                    }
                } else {
                    vec4 s = sample_bilinear_clamped(m, uv_t.x, uv_t.y, bounds, center_stp);
                    if (s.w > 0.0) {
                        acc += s.xyz;
                        wsum += 1.0;
                    }
                }
            }
            if (wsum > 0.0) {
                vec3 avg = acc / wsum;
                out_rgb = tc24
                    ? clamp(ivec3(round(avg * (255.0 / 31.0))), ivec3(0), ivec3(255))
                    : clamp(ivec3(round(avg)), ivec3(0), ivec3(31));
                return true;
            }
        }
    }

    if (pc.filter_mode == 1u || (pc.filter_mode == 3u && kind != PRIM_RECT)) {
        vec4 s = sample_bilinear(m, uf, vf);
        vec3 rgb = (s.w > 0.0) ? s.xyz : unpack_rgb555_f(center);
        out_rgb = tc24
            ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
            : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
        return true;
    } else if (pc.filter_mode == 2u) {
        vec4 s = sample_bilinear_clamped(m, uf, vf, bounds, center_stp);
        vec3 rgb = (s.w > 0.0) ? s.xyz : unpack_rgb555_f(center);
        out_rgb = tc24
            ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
            : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
        return true;
    } else if (pc.filter_mode == 4u) {
        vec4 s = sample_three_point(m, uf, vf, bounds);
        vec3 rgb = (s.w > 0.0) ? s.xyz : unpack_rgb555_f(center);
        out_rgb = tc24
            ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
            : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
        return true;
    } else if (pc.filter_mode == 5u) {
        vec3 rgb = sample_xbr(m, uf, vf, bounds, center);
        out_rgb = tc24
            ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
            : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
        return true;
    } else if (pc.filter_mode == 6u) {
        vec3 rgb = sample_jinc2(m, uf, vf, bounds, center);
        out_rgb = tc24
            ? clamp(ivec3(round(rgb * (255.0 / 31.0))), ivec3(0), ivec3(255))
            : clamp(ivec3(round(rgb)), ivec3(0), ivec3(31));
        return true;
    }

    out_rgb = tc24 ? unpack_vram_hi_rgb8(center) : unpack_vram_hi_rgb5(center);
    return true;
}

vec3 rgb5_to_unorm(ivec3 c5) {
    ivec3 c8 = (c5 << 3) | (c5 >> 2);
    return vec3(c8) * (1.0 / 255.0);
}

void main() {
    // Compute screen-space UV derivatives before any non-uniform branch or discard.
    vec2 duv_dx = dFdx(v_uv);
    vec2 duv_dy = dFdy(v_uv);

    HwPrimMeta m = metas[v_meta];
    uint flags = m.flags;
    uint kind = (flags >> 24u) & 3u;

    if (kind == PRIM_QUICK_FILL) {
        out_color = vec4(v_col * (1.0 / 255.0), 0.0);
        return;
    }

    int x_hi = int(gl_FragCoord.x);
    int y_hi = int(gl_FragCoord.y);
    bool textured = (flags & FLAG_TEXTURED) != 0u;
    bool raw_tex  = (flags & FLAG_RAW_TEX) != 0u;
    bool dither   = (flags & FLAG_DITHER) != 0u;
    bool set_mask = (flags & FLAG_SET_MASK) != 0u;

    ivec3 col = clamp(ivec3(floor(v_col + 0.5)), ivec3(0), ivec3(255));

    if (!textured) {
        float out_a = set_mask ? 1.0 : 0.0;
        if (pc.color_mode == COLOR_MODE_TRUE_COLOR_24) {
            out_color = vec4(vec3(col) * (1.0 / 255.0), out_a);
            return;
        }
        if (dither && pc.color_mode != COLOR_MODE_NO_DITHER_15) {
            int dx_d = (pc.color_mode == COLOR_MODE_SCALED_DITHER) ? x_hi : (x_hi / int(pc.scale));
            int dy_d = (pc.color_mode == COLOR_MODE_SCALED_DITHER) ? y_hi : (y_hi / int(pc.scale));
            int d = dither_offset(dx_d, dy_d);
            col = clamp(col + ivec3(d), ivec3(0), ivec3(255));
        }
        out_color = vec4(rgb5_to_unorm(col >> 3), out_a);
        return;
    }

    ivec3 tex_rgb;
    uint tex_stp;
    if (!sample_filtered_tex(m, kind, v_uv.x, v_uv.y, duv_dx, duv_dy, kind != PRIM_RECT, tex_rgb, tex_stp)) {
        discard;
    }
    if (pc.stp_filter == 1u && tex_stp != 0u) {
        discard;
    }
    if (pc.stp_filter == 2u && tex_stp == 0u) {
        discard;
    }

    float out_a = ((tex_stp != 0u) || set_mask) ? 1.0 : 0.0;
    if (pc.color_mode == COLOR_MODE_TRUE_COLOR_24) {
        ivec3 rgb8 = raw_tex ? tex_rgb : min((tex_rgb * col) >> 7, ivec3(255));
        out_color = vec4(vec3(rgb8) * (1.0 / 255.0), out_a);
        return;
    }

    ivec3 c5;
    if (raw_tex) {
        c5 = tex_rgb;
    } else if (dither && pc.color_mode != COLOR_MODE_NO_DITHER_15) {
        int dx_d = (pc.color_mode == COLOR_MODE_SCALED_DITHER) ? x_hi : (x_hi / int(pc.scale));
        int dy_d = (pc.color_mode == COLOR_MODE_SCALED_DITHER) ? y_hi : (y_hi / int(pc.scale));
        int d = dither_offset(dx_d, dy_d);
        c5 = clamp(((tex_rgb * col) >> 4) + ivec3(d), ivec3(0), ivec3(255)) >> 3;
    } else {
        c5 = min((tex_rgb * col) >> 7, ivec3(31));
    }
    out_color = vec4(rgb5_to_unorm(c5), out_a);
}
