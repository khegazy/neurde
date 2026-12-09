# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/mhd.py`: the MHD equilibria reproduce the lab-frame
moments of [@Dellar2002], on a shifted lattice as on an unshifted one, in two dimensions
and in three. (In three the magnetic stress carries the trace term ``-cs^2 tr(Pi)``,
``tr Pi = |B|^2 / 2``, which vanishes in two.)

``F``: ``sum f = rho``, ``sum f c = rho u`` and ``sum f c c = rho u u + rho c_s^2 I +
(B^2/2 I - B B)``; ``G_a``: ``sum G_a = B_a`` and ``sum G_a c_k = u_k B_a - B_k u_a``.
The velocity is a general lab velocity: with ``u`` equal to the shift the peculiar velocity
vanishes and a kernel written in the wrong frame cannot be told apart.
"""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.solvers import fresh_solver_for, solver_default_dtype

GRID = 8
RTOL = 1e-12
ATOL = 1e-13
SETUPS = {
    "2d": ("D2Q9", "[0.0,0.0]", "[x,y]"),
    "2d-shifted": ("D2Q9", "[0.1,0.0]", "[x,y]"),
    "3d": ("D3Q27", "[0.0,0.0,0.0]", "[x,y,z]"),
    "3d-shifted": ("D3Q27", "[0.1,0.0,-0.05]", "[x,y,z]"),
}


@pytest.mark.parametrize("setup", SETUPS)
def test_the_mhd_equilibria_have_the_lab_frame_moments(setup: str) -> None:
    lattice, shifts, axes = SETUPS[setup]
    D = len(shifts.split(","))
    grid = [GRID] * D
    solver = fresh_solver_for(
        "testing/minimal_mhd",
        f"case.discretization.spatial.grid=[{','.join(map(str, grid))}]",
        f"case.lattice.type={lattice}",
        f"case.lattice.shifts={shifts}",
        f"++case.boundary_conditions.Periodic.axes={axes}",
        "case.physics.output_variables=[]",
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    generator = torch.Generator().manual_seed(11)
    shape = (1, 1, *grid)
    density = 1.0 + 0.05 * torch.randn(shape, generator=generator).double()
    velocity = 0.05 * torch.randn((1, D, *grid), generator=generator).double()
    field = 0.05 * torch.randn((1, D, *grid), generator=generator).double()
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": density,
                "velocity": velocity,
                "magnetic_field": field,
                "temperature": torch.full_like(
                    density, solver.lattice.reference_temperature
                ),
            },
            units="lattice",
        )
        dists = solver.compute_equilibrium_populations(fields).dists

    c = solver.lattice.velocities.to(torch.float64)
    cs2 = solver.lattice.reference_temperature
    feq, geq = dists["Feq"], dists["Gmageq"]
    identity = torch.eye(D, dtype=torch.float64).view(1, D, D, *([1] * D))
    field_sq = (field**2).sum(dim=1, keepdim=True).unsqueeze(1)

    torch.testing.assert_close(
        feq.sum(dim=1, keepdim=True), density, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", feq, c),
        density * velocity,
        rtol=RTOL,
        atol=ATOL,
    )
    stress = (
        density.unsqueeze(1)
        * (velocity.unsqueeze(1) * velocity.unsqueeze(2) + cs2 * identity)
        + 0.5 * field_sq * identity
        - field.unsqueeze(1) * field.unsqueeze(2)
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qd,qe->bde...", feq, c, c), stress, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(geq.sum(dim=2), field, rtol=RTOL, atol=ATOL)
    flux = velocity.unsqueeze(1) * field.unsqueeze(2) - field.unsqueeze(
        1
    ) * velocity.unsqueeze(2)
    torch.testing.assert_close(
        torch.einsum("baq...,qk->bak...", geq, c),
        flux,
        rtol=RTOL,
        atol=ATOL,
    )
