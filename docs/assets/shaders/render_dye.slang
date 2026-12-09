// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The render pass of the dye view: one full-screen triangle that shades the flow.
//
// It is its own module because a fragment shader may read a storage buffer but not write
// one, so it cannot share a binding table with the compute passes. The page paints the whole
// logo into a texture, and the fragment shader lays the flow over it: a tint by vorticity,
// then the dye. A solid cell (the glyph that the flow goes around) takes the colour of the
// glyph, a little fatter than its drawing, as the lattice sees it. The view needs a lattice
// of one plane.

import common;

public struct Style
{
    public float4 dye_color;
    public float4 vortex_positive;
    public float4 vortex_negative;
    public float4 solid_color;
    public float vortex_scale;  // vorticity that saturates the tint, inverse, in cells per step
    public float dye_gain;
    public float view_x0;       // first cell that is on screen along x
    public float view_x1;       // cell after the last one on screen along x
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> state;
[[vk::binding(2, 0)]] StructuredBuffer<float> dye;
[[vk::binding(3, 0)]] StructuredBuffer<uint> solid;
[[vk::binding(4, 0)]] ConstantBuffer<Style> style;
[[vk::binding(5, 0)]] Texture2D<float4> logo;
[[vk::binding(6, 0)]] SamplerState logo_sampler;

struct VertexOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOut vertex_main(uint vertex_id : SV_VertexID)
{
    // Three vertices that cover the screen: (0, 0), (2, 0), (0, 2) in uv.
    float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    VertexOut o;
    o.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

uint cell_index(int x, int y)
{
    int nx = int(params.nx);
    int ny = int(params.ny);
    return uint(clamp(y, 0, ny - 1)) * params.nx + uint(clamp(x, 0, nx - 1));
}

float dye_bilinear(float x, float y)
{
    float fx = x - 0.5;
    float fy = y - 0.5;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    return lerp(
        lerp(dye[cell_index(x0, y0)], dye[cell_index(x0 + 1, y0)], tx),
        lerp(dye[cell_index(x0, y0 + 1)], dye[cell_index(x0 + 1, y0 + 1)], tx),
        ty);
}

[shader("fragment")]
float4 fragment_main(VertexOut v) : SV_Target
{
    float x = lerp(style.view_x0, style.view_x1, v.uv.x);
    float y = v.uv.y * float(params.ny);
    int ix = int(floor(x));
    int iy = int(floor(y));
    // WGSL allows a texture sample only where every pixel of the quad reaches it, so the
    // sample comes before the early return of a solid cell.
    float3 backdrop = logo.Sample(logo_sampler, v.uv).rgb;
    if (solid[cell_index(ix, iy)] != 0u) return style.solid_color;

    float uy_r = state[cell_index(ix + 1, iy)].y;
    float uy_l = state[cell_index(ix - 1, iy)].y;
    float ux_u = state[cell_index(ix, iy + 1)].x;
    float ux_d = state[cell_index(ix, iy - 1)].x;
    float vorticity = 0.5 * ((uy_r - uy_l) - (ux_u - ux_d));
    float t = clamp(vorticity * style.vortex_scale, -1.0, 1.0);

    float3 color = backdrop;
    float4 tint = (t > 0.0) ? style.vortex_positive : style.vortex_negative;
    color = lerp(color, tint.rgb, abs(t) * tint.a);
    float d = clamp(dye_bilinear(x, y) * style.dye_gain, 0.0, 1.0);
    color = lerp(color, style.dye_color.rgb, d * style.dye_color.a);
    return float4(color, 1.0);
}
