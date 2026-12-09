// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The velocity sets of the hero demo, behind one interface.
//
// A kernel is written once for ``L : ILattice`` and specialised per lattice at compile time,
// so the loops over the directions unroll as they would for a hand-written lattice. A
// two-dimensional lattice has no z component, and the kernels run it on a grid of one plane.

module common_lattice;

public interface ILattice
{
    static const int Q;
    static int3 velocity(int i);
    static int opposite(int i);
    static float weight(int i);
}

// Directions: rest, the four axes (E, N, W, S), then the four diagonals (NE, NW, SW, SE).
public struct D2Q9 : ILattice
{
    public static const int Q = 9;
    static const int CX[9] = { 0, 1, 0, -1, 0, 1, -1, -1, 1 };
    static const int CY[9] = { 0, 0, 1, 0, -1, 1, 1, -1, -1 };
    static const int OPP[9] = { 0, 3, 4, 1, 2, 7, 8, 5, 6 };
    public static int3 velocity(int i) { return int3(CX[i], CY[i], 0); }
    public static int opposite(int i) { return OPP[i]; }
    public static float weight(int i)
    {
        return (i == 0) ? 4.0 / 9.0 : ((i < 5) ? 1.0 / 9.0 : 1.0 / 36.0);
    }
}

// Directions: rest, the six axes, then the twelve edge diagonals. Opposite directions are
// adjacent (1 and 2, 3 and 4, ...), so the opposite of i is i + 1 for odd i and i - 1 for even i.
public struct D3Q19 : ILattice
{
    public static const int Q = 19;
    static const int CX[19] = { 0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0 };
    static const int CY[19] = { 0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1 };
    static const int CZ[19] = { 0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1 };
    public static int3 velocity(int i) { return int3(CX[i], CY[i], CZ[i]); }
    public static int opposite(int i) { return (i == 0) ? 0 : (((i & 1) == 1) ? i + 1 : i - 1); }
    public static float weight(int i)
    {
        return (i == 0) ? 1.0 / 3.0 : ((i < 7) ? 1.0 / 18.0 : 1.0 / 36.0);
    }
}

// The shifted equilibrium g_i = f_i^eq - w_i of density rho = 1 + rho_dev.
//
// A population stored as g_i keeps the digits of the small deviation from rest in f32, the
// only float that WebGPU computes in.
public float shifted_equilibrium<L : ILattice>(int i, float rho_dev, float3 u)
{
    float cu = dot(float3(L.velocity(i)), u);
    float usq = dot(u, u);
    return L.weight(i) * (rho_dev + (1.0 + rho_dev) * (3.0 * cu + 4.5 * cu * cu - 1.5 * usq));
}
