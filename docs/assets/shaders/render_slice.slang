// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The render pass of the slice view: the slice plane over the dimmed logo.
//
// The speed deficit behind the plate tints the logo teal, a speed excess tints it purple, and
// the vorticity normal to the plane adds a red or blue haze. The page paints the logo into a texture.

import common;

public struct Style
{
    public float4 deficit_color;
    public float4 excess_color;
    public float4 vortex_positive;
    public float4 vortex_negative;
    public float deficit_gain;  // inverse of the deficit, as a fraction of u_ref, that saturates
    public float vortex_scale;  // inverse of the vorticity that saturates, in cells per step
    public float logo_dim;      // factor of the logo's own colour
    public float u_floor;       // a floor for the free stream of the plane, from the inflow of this frame
    public float view_x0;       // first cell that is on screen along x
    public float view_x1;       // cell after the last one on screen along x
    public float pad0;
    public float pad1;
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> slice;  // (omega_x, omega_y, omega_z, u_z)
[[vk::binding(2, 0)]] ConstantBuffer<Style> style;
[[vk::binding(3, 0)]] Texture2D<float4> logo;
[[vk::binding(4, 0)]] SamplerState logo_sampler;

struct VertexOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOut vertex_main(uint vertex_id : SV_VertexID)
{
    float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    VertexOut o;
    o.position = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

float4 slice_at(int x, int y)
{
    x = (x % int(params.nx) + int(params.nx)) % int(params.nx);
    y = (y % int(params.ny) + int(params.ny)) % int(params.ny);
    return slice[uint(y) * params.nx + uint(x)];
}

float4 slice_bilinear(float2 p)
{
    float2 q = p - 0.5;
    int x0 = int(floor(q.x));
    int y0 = int(floor(q.y));
    float tx = q.x - float(x0);
    float ty = q.y - float(y0);
    return lerp(
        lerp(slice_at(x0, y0), slice_at(x0 + 1, y0), tx),
        lerp(slice_at(x0, y0 + 1), slice_at(x0 + 1, y0 + 1), tx),
        ty);
}

[shader("fragment")]
float4 fragment_main(VertexOut v) : SV_Target
{
    // The sample comes first: WGSL allows it only where every pixel of the quad reaches it.
    float3 backdrop = logo.Sample(logo_sampler, v.uv).rgb * style.logo_dim;
    float4 s = slice_bilinear(float2(lerp(style.view_x0, style.view_x1, v.uv.x), v.uv.y * float(params.ny)));
    // The deficit is measured against the free stream of the plane itself: the mean speed along
    // its far edge, which the plate does not reach. A pulsed inflow then does not tint the plane.
    float free_stream = 0.0;
    for (int k = 0; k < 8; k++)
        free_stream += slice_at(int(style.view_x1) - 6, (k * int(params.ny)) / 8 + int(params.ny) / 16).w;
    free_stream = max(free_stream / 8.0, 0.25 * style.u_floor);
    float deficit = (free_stream - s.w) / free_stream;
    // A dead zone: a few percent of the free stream is noise of the pulse, not of the plate.
    float t = clamp((abs(deficit) - 0.04) * style.deficit_gain, 0.0, 1.0) * sign(deficit);
    float4 tint = (t > 0.0) ? style.deficit_color : style.excess_color;
    float3 color = lerp(backdrop, tint.rgb, abs(t) * tint.a);
    float w = clamp(s.z * style.vortex_scale, -1.0, 1.0);
    float4 haze = (w > 0.0) ? style.vortex_positive : style.vortex_negative;
    color = lerp(color, haze.rgb, abs(w) * haze.a);
    return float4(color, 1.0);
}
