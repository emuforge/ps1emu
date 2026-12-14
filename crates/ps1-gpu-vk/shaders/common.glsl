// Shared std430 structures and exact PlayStation GPU math for ps1-gpu-vk compute shaders.

const uint VRAM_WIDTH  = 1024u;
const uint VRAM_HEIGHT = 512u;
const uint VRAM_MASK_X = 1023u;
const uint VRAM_MASK_Y = 511u;

// Primitive kinds.
const uint PRIM_QUICK_FILL = 0u;
const uint PRIM_TRIANGLE   = 1u;
const uint PRIM_LINE       = 2u;
const uint PRIM_RECT       = 3u;

// GpuPrim.flags bits.
const uint FLAG_GOURAUD        = 1u << 0u;
const uint FLAG_TEXTURED       = 1u << 1u;
const uint FLAG_RAW_TEX        = 1u << 2u;
const uint FLAG_SEMI_TRANS     = 1u << 3u;
const uint FLAG_DITHER         = 1u << 4u;
const uint FLAG_SET_MASK       = 1u << 5u;
const uint FLAG_CHECK_MASK     = 1u << 6u;
const uint FLAG_TEX_X_FLIP     = 1u << 7u;
const uint FLAG_TEX_Y_FLIP     = 1u << 8u;
const uint FLAG_HAS_TEXWIN     = 1u << 13u;
const uint FLAG_CONST_RGB      = 1u << 14u;
const uint FLAG_LINE_Y_MAJOR   = 1u << 15u;

// Packed draw primitive (160 bytes = 40 x 32-bit words, std430 aligned).
struct GpuPrim {
    // 1x inclusive clipped bounding box in [0..1023] x [0..511].
    int min_x;
    int min_y;
    int max_x;
    int max_y;

    // Primitive kind, flags, and packed texture metadata.
    uint kind;
    uint flags;
    uint tpage_xy; // low16 = page_x, high16 = page_y
    uint clut_xy;  // low16 = clut_x, high16 = clut_y

    // Edge equations (Triangle) or DDA / fill parameters.
    int e0_w; int e0_a; int e0_b; int e1_w;
    int e1_a; int e1_b; int e2_w; int e2_a;
    int e2_b; int p0;   int p1;   int p2;

    // 20.12 fixed-point RGB and UV attributes + gradients.
    int r_row; int r_dx; int r_dy;
    int g_row; int g_dx; int g_dy;
    int b_row; int b_dx; int b_dy;
    int u_row; int u_dx; int u_dy;
    int v_row; int v_dx; int v_dy;

    // Texture window + auxiliary parameters.
    uint texwin; // b0=win_mask_x, b1=win_mask_y, b2=win_off_x, b3=win_off_y
    int  aux0;   // Triangle: packed const RGB; Line: v0.x; Rect: unclipped x0
    int  aux1;   // Triangle: 0;                Line: v0.y; Rect: unclipped y0
    int  aux2;   // Triangle/Rect: packed UV bounds (u_min|v_min<<8|u_max<<16|v_max<<24); Line: steps
    int  aux3;   // Line: step_dir (+1 or -1 on major axis)
};

// PlayStation 4x4 Bayer dithering table.
const int DITHER_TABLE[16] = int[16](
    -4,  0, -3,  1,
     2, -2,  3, -1,
    -3,  1, -4,  0,
     3, -1,  2, -2
);

int dither_offset(int x, int y) {
    return DITHER_TABLE[((y & 3) << 2) | (x & 3)];
}

uint pack_rgb555(int r5, int g5, int b5, uint mask_bit) {
    return (uint(r5) & 31u) | ((uint(g5) & 31u) << 5u) | ((uint(b5) & 31u) << 10u) | mask_bit;
}

ivec3 blend_5bit(uint bg, int fr, int fg, int fb, uint mode) {
    int br = int(bg & 31u);
    int bgc = int((bg >> 5u) & 31u);
    int bb = int((bg >> 10u) & 31u);
    if (mode == 0u) {
        return ivec3((br + fr) >> 1, (bgc + fg) >> 1, (bb + fb) >> 1);
    } else if (mode == 1u) {
        return ivec3(min(br + fr, 31), min(bgc + fg, 31), min(bb + fb, 31));
    } else if (mode == 2u) {
        return ivec3(max(br - fr, 0), max(bgc - fg, 0), max(bb - fb, 0));
    } else {
        return ivec3(min(br + (fr >> 2), 31), min(bgc + (fg >> 2), 31), min(bb + (fb >> 2), 31));
    }
}

uint rgb555_to_rgba8(uint px) {
    uint r5 = px & 31u;
    uint g5 = (px >> 5u) & 31u;
    uint b5 = (px >> 10u) & 31u;
    uint r = (r5 << 3u) | (r5 >> 2u);
    uint g = (g5 << 3u) | (g5 >> 2u);
    uint b = (b5 << 3u) | (b5 >> 2u);
    return r | (g << 8u) | (b << 16u) | 0xFF000000u;
}
