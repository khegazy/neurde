// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The slice pass: the vorticity and the flow-wise speed on the plane z = slice_z.
//
// The view that draws it is ``render_slice.slang``. A lattice of one plane has only its own
// plane, and the slice is the whole flow.

import common;

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float4> state;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> slice;  // (omega_x, omega_y, omega_z, u along the flow)

// The velocity of a cell: periodic along the axes of the plane, clamped along the flow axis.
float3 velocity(int3 p)
{
    int3 size = int3(int(params.nx), int(params.ny), int(params.nz));
    for (int a = 0; a < 3; a++)
    {
        if (params.mode == MODE_CHANNEL && a == int(params.flow_axis))
            p[a] = clamp(p[a], 0, size[a] - 1);
        else
            p[a] = (p[a] + size[a]) % size[a];
    }
    return state[cell_index(params, uint3(p))].xyz;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void extract_slice(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.nx || id.y >= params.ny) return;
    int3 p = int3(int(id.x), int(id.y), int(params.slice_z));
    float3 dx = 0.5 * (velocity(p + int3(1, 0, 0)) - velocity(p - int3(1, 0, 0)));
    float3 dy = 0.5 * (velocity(p + int3(0, 1, 0)) - velocity(p - int3(0, 1, 0)));
    float3 dz = 0.5 * (velocity(p + int3(0, 0, 1)) - velocity(p - int3(0, 0, 1)));
    float3 w = float3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
    slice[id.y * params.nx + id.x] = float4(w, velocity(p)[params.flow_axis]);
}
