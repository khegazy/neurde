// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The lattice Boltzmann step of the hero demo, for any lattice.
//
// The step pulls its populations from the neighbours, bounces back on solid cells and
// collides with the two-relaxation-time operator, all in one pass. A channel runs along
// ``flow_axis``: the first plane holds the inflow velocity and takes its density from the
// arriving populations (Zou-He), and the last plane takes the velocity of the plane before it
// and a density that ``outlet_anchor`` pulls towards 1. A small share keeps the mean density
// from drifting and lets the waves leave. Anchoring all of it (1) reflects the pressure waves
// of a long channel without loss: a channel of L cells then rings with period 4 L / c_s,
// which is 4000 steps for 576 cells. The other axes are periodic. The relaxation time rises with the non-equilibrium
// stress (the Smagorinsky eddy viscosity), which keeps the flow stable near tau = 1/2. The
// pointer pushes the fluid with a Gaussian body force. Both entry points read one population
// buffer and write another: the caller swaps them. ``lbm_d2q9.slang`` and
// ``lbm_d3q19.slang`` specialise the entry points.

module common_lbm;

import common;
import common_lattice;

[[vk::binding(0, 0)]] ConstantBuffer<Params> params;
[[vk::binding(1, 0)]] StructuredBuffer<float> f_in;      // Q * n populations, direction-major
[[vk::binding(2, 0)]] RWStructuredBuffer<float> f_out;
[[vk::binding(3, 0)]] StructuredBuffer<uint> solid;      // n cells, non-zero where solid
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> state;  // n cells of (ux, uy, uz, rho)

float3 axis_vector(uint axis)
{
    return float3(axis == 0u ? 1.0 : 0.0, axis == 1u ? 1.0 : 0.0, axis == 2u ? 1.0 : 0.0);
}

bool outside(uint3 id)
{
    return id.x >= params.nx || id.y >= params.ny || id.z >= params.nz;
}

// Start from rest with the inflow velocity along the flow axis, or with a Taylor-Green
// vortex in the x-y plane when the mode is periodic.
public void init_impl<L : ILattice>(uint3 id)
{
    if (outside(id)) return;
    uint n = params.nx * params.ny * params.nz;
    uint idx = cell_index(params, id);

    float3 u = params.u_in * axis_vector(params.flow_axis);
    float rho_dev = 0.0;
    if (params.mode == MODE_PERIODIC)
    {
        float kx = 6.2831853 / float(params.nx);
        float ky = 6.2831853 / float(params.ny);
        float x = (float(id.x) + 0.5) * kx;
        float y = (float(id.y) + 0.5) * ky;
        u = float3(-params.u_in * cos(x) * sin(y), params.u_in * sin(x) * cos(y), 0.0);
        // The pressure of the vortex, p = -rho u0^2 (cos 2x + cos 2y) / 4, and rho = 1 + 3 p.
        rho_dev = -0.75 * params.u_in * params.u_in * (cos(2.0 * x) + cos(2.0 * y));
    }
    if (solid[idx] != 0u)
    {
        u = float3(0.0);
        rho_dev = 0.0;
    }
    for (int i = 0; i < L.Q; i++)
        f_out[uint(i) * n + idx] = shifted_equilibrium<L>(i, rho_dev, u);
    state[idx] = float4(u, 1.0 + rho_dev);
}

// One fused stream, bounce-back and collide step.
public void step_impl<L : ILattice>(uint3 id)
{
    if (outside(id)) return;
    uint n = params.nx * params.ny * params.nz;
    uint idx = cell_index(params, id);
    int3 size = int3(int(params.nx), int(params.ny), int(params.nz));
    int3 pos = int3(id);
    int axis = int(params.flow_axis);
    bool channel = params.mode == MODE_CHANNEL;
    int s = pos[axis];
    int planes = size[axis];
    float3 flow = axis_vector(params.flow_axis);

    if (solid[idx] != 0u)
    {
        for (int i = 0; i < L.Q; i++)
            f_out[uint(i) * n + idx] = 0.0;
        state[idx] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Pull: the population of direction i comes from the node at x - c_i. Upstream of the
    // inflow plane the population is the equilibrium of the inflow.
    float g[L.Q];
    for (int i = 0; i < L.Q; i++)
    {
        int3 src = pos - L.velocity(i);
        bool upstream = false;
        for (int a = 0; a < 3; a++)
        {
            if (channel && a == axis)
            {
                upstream = src[a] < 0;
                src[a] = min(src[a], size[a] - 1);
            }
            else
            {
                src[a] = (src[a] + size[a]) % size[a];
            }
        }
        if (upstream)
        {
            g[i] = shifted_equilibrium<L>(i, 0.0, params.u_in * flow);
            continue;
        }
        uint from = cell_index(params, uint3(src));
        // Half-way bounce-back: a solid source returns the opposite population of this node.
        g[i] = (solid[from] != 0u) ? f_in[uint(L.opposite(i)) * n + idx] : f_in[uint(i) * n + from];
    }

    if (channel && s == planes - 1)
    {
        int3 before = pos;
        before[axis] -= 1;
        float4 neighbour = state[cell_index(params, uint3(before))];
        float rho_dev_out = (1.0 - params.outlet_anchor) * (neighbour.w - 1.0);
        for (int i = 0; i < L.Q; i++)
            f_out[uint(i) * n + idx] = shifted_equilibrium<L>(i, rho_dev_out, neighbour.xyz);
        state[idx] = float4(neighbour.xyz, 1.0 + rho_dev_out);
        return;
    }

    // rho (1 - u) = 1 + sum(g, c_a = 0) + 2 sum(g, c_a < 0): the density of the inflow plane
    // follows from the populations that arrive. Fixing the density as well would
    // over-constrain the plane and put a checkerboard in the pressure.
    if (channel && s == 0)
    {
        float sum = 1.0;
        for (int i = 0; i < L.Q; i++)
        {
            int along = L.velocity(i)[axis];
            if (along == 0) sum += g[i];
            else if (along < 0) sum += 2.0 * g[i];
        }
        float rho_in = sum / (1.0 - params.u_in);
        float3 u_in = params.u_in * flow;
        for (int i = 0; i < L.Q; i++)
            f_out[uint(i) * n + idx] = shifted_equilibrium<L>(i, rho_in - 1.0, u_in);
        state[idx] = float4(u_in, rho_in);
        return;
    }

    // The moments of the shifted populations.
    float rho_dev = 0.0;
    float3 m = float3(0.0);
    for (int i = 0; i < L.Q; i++)
    {
        rho_dev += g[i];
        m += float3(L.velocity(i)) * g[i];
    }
    float rho = 1.0 + rho_dev;

    // The pointer's body force. The velocity of the equilibrium carries half of it, and the
    // populations take the rest after the collision.
    float3 force = float3(0.0);
    if (params.pointer_radius > 0.0)
    {
        float dx = float(id.x) + 0.5 - params.pointer_x;
        float dy = float(id.y) + 0.5 - params.pointer_y;
        float dz = float(id.z) - float(params.slice_z);
        float r2 = params.pointer_radius * params.pointer_radius;
        float w = exp(-(dx * dx + dy * dy) / r2 - (dz * dz) / (params.pointer_depth * params.pointer_depth));
        force = float3(params.pointer_fx, params.pointer_fy, params.pointer_fz) * w;
    }
    float3 u = (m + 0.5 * force) / rho;
    float speed = length(u);
    if (speed > MAX_SPEED) u *= MAX_SPEED / speed;

    float e[L.Q];
    for (int i = 0; i < L.Q; i++)
        e[i] = shifted_equilibrium<L>(i, rho_dev, u);

    // The eddy viscosity of Hou et al.: the relaxation time rises with the non-equilibrium
    // stress, so that a strained cell keeps its populations positive.
    float3 diagonal = float3(0.0);
    float3 off_diagonal = float3(0.0);  // (xy, xz, yz)
    for (int i = 0; i < L.Q; i++)
    {
        float q = g[i] - e[i];
        float3 c = float3(L.velocity(i));
        diagonal += c * c * q;
        off_diagonal += float3(c.x * c.y, c.x * c.z, c.y * c.z) * q;
    }
    float stress = sqrt(dot(diagonal, diagonal) + 2.0 * dot(off_diagonal, off_diagonal));
    float tau0 = relaxation_time(params, s, planes);
    float c_s = params.smagorinsky;
    float tau = 0.5 * (tau0 + sqrt(tau0 * tau0 + 18.0 * sqrt(2.0) * c_s * c_s * stress / rho));
    float omega_plus = 1.0 / tau;
    float omega_minus = 1.0 / (0.5 + params.magic / (tau - 0.5));

    // Two-relaxation-time collision: the symmetric part of each opposite pair relaxes at
    // omega_plus, the antisymmetric part at omega_minus. The rest population has no pair.
    float post[L.Q];
    post[0] = g[0] - omega_plus * (g[0] - e[0]);
    for (int a = 1; a < L.Q; a++)
    {
        int b = L.opposite(a);
        if (a > b) continue;
        float gs = 0.5 * (g[a] + g[b]);
        float ga = 0.5 * (g[a] - g[b]);
        float es = 0.5 * (e[a] + e[b]);
        float ea = 0.5 * (e[a] - e[b]);
        float ds = omega_plus * (gs - es);
        float da = omega_minus * (ga - ea);
        post[a] = g[a] - ds - da;
        post[b] = g[b] - ds + da;
    }
    for (int i = 0; i < L.Q; i++)
        f_out[uint(i) * n + idx] = post[i] + 3.0 * L.weight(i) * dot(float3(L.velocity(i)), force);
    state[idx] = float4(u, rho);
}
