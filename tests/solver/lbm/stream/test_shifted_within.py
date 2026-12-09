# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`shifted_within` (`...spatial/stream/interpolation.py`): the fractional shift of a
lattice that is shifted, kept out of the solid cells of an obstacle.

A shifted lattice displaces every population by a fraction of a cell, which mixes a cell
with its neighbours; beside a wall the plain shift reads the solid and gives it a share, so
the wall was porous (a flat wall made ``shift * rho_solid`` of mass a step per row, and a
closed box with a cylinder gained 0.2 % of its mass in 40 steps at the shipped shift, 7 %
at the supersonic cylinder's). The tests read the field, then a real closed box.
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.stream.interpolation import (
    LagrangeKernel,
    shifted,
    shifted_within,
)
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for, rollout_from_observables

DT = torch.float64
GRID = (24, 10)


def _field(seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 0.5 + torch.rand(1, 3, *GRID, generator=generator, dtype=DT)


def _slab() -> torch.Tensor:
    """Fluid everywhere but a block three cells wide and six tall."""
    fluid = torch.ones(GRID, dtype=torch.bool)
    fluid[8:11, 2:8] = False
    return fluid


KERNELS = [LagrangeKernel(1), LagrangeKernel(3)]


@pytest.mark.parametrize("kernel", KERNELS, ids=["linear", "cubic"])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_field_with_no_solid_is_shifted_as_it_was(
    kernel: LagrangeKernel, axis: int
) -> None:
    field = _field(0)
    taps = kernel.taps(0.37)

    inside = shifted_within(
        field,
        taps,
        dim=2 + axis,
        periodic=True,
        fluid=torch.ones(GRID, dtype=torch.bool),
    )

    torch.testing.assert_close(
        inside, shifted(field, taps, dim=2 + axis, periodic=True)
    )


@pytest.mark.parametrize("kernel", KERNELS, ids=["linear", "cubic"])
@pytest.mark.parametrize("shift", [0.05, 0.37, -0.6, 1.4])
@pytest.mark.parametrize("axis", [0, 1])
def test_the_fluid_keeps_what_it_holds_whatever_the_shift(
    kernel: LagrangeKernel, shift: float, axis: int
) -> None:
    """Every fluid cell's weights sum to one on the cells it pulls from and gives to, so
    the sum over the fluid of each population is exactly what it was."""
    field, fluid = _field(1), _slab()
    taps = kernel.taps(shift)

    out = shifted_within(field, taps, dim=2 + axis, periodic=True, fluid=fluid)

    torch.testing.assert_close(
        out[..., fluid].sum(dim=-1), field[..., fluid].sum(dim=-1), rtol=1e-13, atol=0
    )
    assert torch.equal(out[..., ~fluid], field[..., ~fluid])


@pytest.mark.parametrize("axis", [0, 1])
def test_the_fluid_does_not_read_the_solid(axis: int) -> None:
    """What a solid cell holds is not what the fluid beside it receives."""
    field, fluid = _field(2), _slab()
    taps = LagrangeKernel(3).taps(0.37)
    other = field.clone()
    other[..., ~fluid] = 100.0

    first = shifted_within(field, taps, dim=2 + axis, periodic=True, fluid=fluid)
    second = shifted_within(other, taps, dim=2 + axis, periodic=True, fluid=fluid)

    torch.testing.assert_close(first[..., fluid], second[..., fluid])


@pytest.mark.parametrize(
    ("case", "shifts", "velocity"),
    [
        ("ibm/cylinder_link_wall", "[0.05,0.01]", 0.0),
        ("ibm/cylinder_link_wall", "[0.05,0.01]", 0.1),
        ("flow_around_objects/cylinder", "[0.55,0.0]", 0.95),
        ("flow_around_objects/cylinder", "[0.55,0.0]", 0.0),
    ],
    ids=["ibm-rest", "ibm-flow", "supersonic-flow", "supersonic-rest"],
)
def test_a_closed_box_with_a_cylinder_keeps_its_mass_on_a_shifted_lattice(
    case: str, shifts: str, velocity: float
) -> None:
    """A periodic box, a stationary link-wall cylinder, the shipped shifts: the fluid
    holds the mass it started with, to round-off (it gained 0.2 % to 7 % in 40 steps
    before the shift kept out of the solid)."""
    nx, ny = 64, 48
    solver = fresh_solver_for(
        case,
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        "case.obstacles.0.center={cell:[32,24]}",
        "case.obstacles.0.radius=6",
        "~case.boundary_conditions",
        "++case.boundary_conditions={Periodic: {axes: [x, y]}}",
        f"case.lattice.shifts={shifts}",
    )
    manager = lbm_solver(solver).obstacles.walls
    assert manager is not None
    manager.setup(lbm_solver(solver))
    assert manager.fluid_mask is not None
    ones = torch.ones(1, 1, nx, ny, dtype=DT)

    recorded = rollout_from_observables(
        solver,
        {
            "density": ones,
            "velocity": torch.cat([velocity * ones, 0 * ones], dim=1),
            "temperature": 0.2 * ones,
        },
        steps=20,
    )

    mass = recorded["density"][0, 0][:, manager.fluid_mask].sum(dim=1)
    assert float((mass - mass[0]).abs().max()) < 1e-10 * float(mass[0])
