// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The dye pass of the dye view: a passive scalar that the flow carries.
//
// It is its own module because it binds other buffers than the lattice step does. A
// semi-Lagrangian pass traces each cell back along the velocity and samples the old dye
// there with a bilinear weight. The inflow column carries a pattern of bands. The view needs
// a lattice of one plane with the flow along x.

import common;

public struct DyeParams
{
    public float stripe;  // period of the inflow dye bands, in cells
    public float decay;   // factor of the dye in one step
};

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> state;  // (ux, uy, uz, rho) of each cell
[[vk::binding(2, 0)]] StructuredBuffer<uint> solid;
[[vk::binding(3, 0)]] StructuredBuffer<float> dye_in;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> dye_out;
[[vk::binding(5, 0)]] ConstantBuffer<DyeParams> dye_params;

float dye_at(int x, int y)
{
    int nx = int(params.nx);
    int ny = int(params.ny);
    y = (y % ny + ny) % ny;
    x = (params.mode == MODE_CHANNEL) ? clamp(x, 0, nx - 1) : (x % nx + nx) % nx;
    uint idx = uint(y) * params.nx + uint(x);
    return (solid[idx] != 0u) ? 0.0 : dye_in[idx];
}

// Move the dye one step along the velocity.
[shader("compute")]
[numthreads(16, 16, 1)]
void advect(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.nx || id.y >= params.ny) return;
    uint idx = id.y * params.nx + id.x;
    if (solid[idx] != 0u)
    {
        dye_out[idx] = 0.0;
        return;
    }
    if (params.mode == MODE_CHANNEL && id.x == 0u)
    {
        float band = frac((float(id.y) + 0.5) / dye_params.stripe);
        dye_out[idx] = (band < 0.5) ? 1.0 : 0.0;
        return;
    }
    float2 u = state[idx].xy;
    float fx = float(id.x) - u.x;
    float fy = float(id.y) - u.y;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    dye_out[idx] = lerp(
        lerp(dye_at(x0, y0), dye_at(x0 + 1, y0), tx),
        lerp(dye_at(x0, y0 + 1), dye_at(x0 + 1, y0 + 1), tx),
        ty) * dye_params.decay;
}
