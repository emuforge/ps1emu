#version 450

// Initializes hardware stencil bit 0 = 1 wherever vram_hi_img.a >= 0.5 (PS1 mask bit set).

layout(set = 0, binding = 0, rgba8) uniform readonly image2D vram_hi_img;

void main() {
    if (imageLoad(vram_hi_img, ivec2(gl_FragCoord.xy)).a < 0.5) {
        discard;
    }
}
