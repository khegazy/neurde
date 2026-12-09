// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The parameter block and the policies that every shader of the hero demo shares.
//
// The block is its own module so that the compute and the render shaders read one layout.
// ``docs/assets/js/fluid/runtime.js`` writes it as 20 four-byte words, in the order of the fields.

module common;

// The speed that the collision never exceeds, in lattice units (Mach 0.43).
//
// Ordinary flow stays below half of it. The limit only acts on a transient that would
// otherwise take the f32 scheme out of its low-Mach range, for example a hard pointer push.
public static const float MAX_SPEED = 0.25;

// Boundary modes. The axes other than the flow axis are periodic in both.
public static const uint MODE_PERIODIC = 0u;  // Taylor-Green start, periodic along every axis
public static const uint MODE_CHANNEL = 1u;   // inflow at the first plane along the flow axis, outflow at the last

public struct Params
{
    public uint nx;
    public uint ny;
    public uint nz;            // 1 for a two-dimensional lattice
    public uint mode;          // MODE_PERIODIC or MODE_CHANNEL
    public uint flow_axis;     // 0, 1 or 2: the axis that the inflow runs along
    public uint slice_z;       // plane that the pointer is centred on and the slice view reads
    public float omega_plus;   // relaxation rate of the symmetric part, 1 / tau
    public float omega_minus;  // relaxation rate of the antisymmetric part
    public float u_in;         // inflow speed, or the Taylor-Green amplitude
    public float sponge;       // width of the viscous layer at each end along the flow axis, in cells
    public float magic;        // the free parameter of the two-relaxation-time operator
    public float smagorinsky;  // the Smagorinsky constant, 0 for none
    public float pointer_x;    // pointer position, in cells
    public float pointer_y;
    public float pointer_fx;   // pointer force, in lattice units
    public float pointer_fy;
    public float pointer_fz;
    public float pointer_radius;  // in x and y, 0 for no pointer
    public float pointer_depth;   // along z
    public float outlet_anchor;   // share of its density deviation that the outflow plane removes, 0 to 1
};

public uint cell_index(Params p, uint3 c)
{
    return (c.z * p.ny + c.y) * p.nx + c.x;
}

// The relaxation time of a cell: ``tau`` in the interior, rising to 1 at both ends of a channel.
//
// ``s`` is the position along the flow axis and ``planes`` the number of planes. The layer
// damps the acoustic waves that the inflow and the outflow would reflect.
public float relaxation_time(Params p, int s, int planes)
{
    float tau = 1.0 / p.omega_plus;
    if (p.mode != MODE_CHANNEL || p.sponge <= 0.0) return tau;
    float d = min(float(s), float(planes - 1 - s));
    float ramp = max(0.0, 1.0 - d / p.sponge);
    return tau + (1.0 - tau) * ramp * ramp;
}
