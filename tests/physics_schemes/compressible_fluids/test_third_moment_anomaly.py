# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/compressible_fluids`: the third-moment anomaly of the lattice,
and the extension of the pressure tensor that compensates it [@Saadat2021, Eqs. 27-31,
46].

On nodes with ``c^3 = c`` the third moment of any population is its momentum, so no
equilibrium carries the Maxwellian's ``3 p v + rho v^3`` there: the deviation
``Q~_aaa = rho v_a (1 - 3 R T) - rho v_a^3`` is the physics' to cancel. What is pinned
here is the deviation itself (against the third moment of the closure's own equilibrium),
what the difference of it reads (an obstacle, the halo of a tile), and
that the lattices it applies to are the ones the facts name. What the compensation does
to the transport is in ``test_collisions.py`` (the entropy mode in a moving gas),
``tests/solver/lbm/test_symmetries.py`` (the diagonal viscosity) and
``test_compressible_fluids.py`` (the population it adds to the collision).
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.solver import LBMSolver
from tests.support.contexts import halo_domain
from tests.support.externals import single_rank_process_group
from tests.support.physics import lattice
from tests.support.solvers import (
    compressible_physics,
    fresh_solver_for,
    solver_units,
)

CASE = "testing/minimal_compressible"
GRID = 8


def compressible_solver(
    *overrides: str,
    grid: tuple[int, int] = (GRID, GRID),
    domain: DomainDecomposition | None = None,
) -> BaseSolver:
    return fresh_solver_for(
        CASE,
        f"++case.discretization.spatial.grid={list(grid)}",
        "++case.discretization.temporal.grid=2",
        *overrides,
        domain=domain,
    )


def random_observables(
    seed: int, grid: tuple[int, int] = (GRID, GRID)
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (1, 1, *grid)
    return {
        "density": 1.0 + 0.5 * torch.rand(shape, generator=generator).double(),
        "velocity": 0.3 * torch.randn(1, 2, *grid, generator=generator).double(),
        "temperature": 0.2 + 0.1 * torch.rand(shape, generator=generator).double(),
    }


def carrier(
    solver: BaseSolver,
    observables: dict[str, torch.Tensor],
    obstacles: dict[str, torch.Tensor] | None = None,
) -> Fields:
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    return solver.make_fields(
        observables=observables, obstacles=obstacles, units="lattice"
    )


@pytest.mark.parametrize("shifts", ["[0.0,0.0]", "[0.3,0.1]"])
def test_the_anomaly_is_the_third_moment_the_equilibrium_lacks(shifts: str) -> None:
    """``sum c_a^3 F_eq - rho (v_a^3 + 3 T v_a)``: the closure's own equilibrium on the
    nodes (``c^3 = c``, so ``rho v_a``) against the Maxwellian third moment, at a
    random state, in the velocity of the lattice's frame."""
    solver = compressible_solver(f"++case.lattice.shifts={shifts}")
    solver = kinetic_solver_of(solver)
    physics = compressible_physics(solver)
    observables = random_observables(2)
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, observables)
        solver.equilibria["F"](fields)
        measured = physics.corrections.anomaly(fields)
        nodes = physics.lattice.grad_abscissae
        third = torch.stack(
            [
                torch.einsum("bq...,q->b...", fields.dists["Feq"], nodes[:, a] ** 3)
                for a in range(2)
            ],
            dim=1,
        )
        v = observables["velocity"] - physics.lattice.shifts.view(1, 2, 1, 1)
        maxwellian = observables["density"] * (
            v**3 + 3.0 * observables["temperature"] * v
        )

    torch.testing.assert_close(measured, third - maxwellian, rtol=1e-12, atol=1e-13)
    assert float(measured.abs().max()) > 1e-2, "no anomaly to see"


def test_the_difference_is_the_central_one_whatever_the_flow() -> None:
    """``(Q~_{i+1} - Q~_{i-1}) / 2`` on a periodic box, in a flow that is forward and
    backward of the lattice's frame alike (the frame velocity of the two axes has opposite
    signs here)."""
    solver = compressible_solver("++case.lattice.shifts=[0.55,0.0]")
    physics = compressible_physics(solver)
    observables = random_observables(3)
    observables["velocity"][:, 0] = 0.3
    observables["velocity"][:, 1] = 0.9
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, observables)
        divergence = physics.corrections.anomaly_divergence(fields)
        flux = physics.corrections.anomaly(fields)

    for axis in range(2):
        expected = 0.5 * (
            torch.roll(flux[:, axis], -1, dims=1 + axis)
            - torch.roll(flux[:, axis], 1, dims=1 + axis)
        )
        torch.testing.assert_close(
            divergence[:, axis], expected, rtol=1e-13, atol=1e-14
        )


def test_a_read_of_an_obstacle_repeats_the_reading_cell() -> None:
    """The observables inside an obstacle are not the fluid's: a fluid cell beside one reads
    its own value there, so the difference toward the obstacle is that cell's half step
    and the one between two fluid cells is untouched."""
    solver = fresh_solver_for(
        "ibm/cylinder_link_wall",
        "++case.discretization.spatial.grid=[48,24]",
        "++case.discretization.temporal.grid=2",
        "++case.obstacles.0.center={cell:[24,12]}",
        "++case.obstacles.0.radius=5",
    )
    physics = compressible_physics(solver)
    observables = random_observables(4, grid=(48, 24))
    with torch.no_grad(), solver_units(solver):
        fields = carrier(solver, observables)
        solid = fields.obstacles["solid_mask"]
        divergence = physics.corrections.anomaly_divergence(fields)
        flux = physics.corrections.anomaly(fields)

    assert int(solid.sum()) > 50
    for axis in range(2):
        q = flux[0, axis]
        behind, ahead = (torch.roll(solid, shift, dims=axis) for shift in (1, -1))
        before = torch.where(behind, q, torch.roll(q, 1, dims=axis))
        after = torch.where(ahead, q, torch.roll(q, -1, dims=axis))
        interior = torch.ones_like(solid)
        interior.narrow(axis, 0, 1).zero_()
        interior.narrow(axis, solid.shape[axis] - 1, 1).zero_()
        fluid = ~solid & interior
        assert int((fluid & (behind | ahead)).sum()) > 10
        torch.testing.assert_close(
            divergence[0, axis][fluid],
            (0.5 * (after - before))[fluid],
            rtol=1e-13,
            atol=1e-14,
        )
        unmasked = 0.5 * (torch.roll(q, -1, dims=axis) - torch.roll(q, 1, dims=axis))
        assert float((divergence[0, axis] - unmasked)[fluid].abs().max()) > 1e-3, (
            "the obstacle was not read"
        )


def test_a_rank_reads_the_halo_of_the_cells_next_to_it_as_the_grid_does() -> None:
    """One rank that owns the whole periodic box and carries a halo on ``x`` is the
    decomposed path with a real exchange and no peer: its difference over the halo is
    the grid's wrap."""
    observables = random_observables(5)
    whole = compressible_solver()
    with torch.no_grad(), solver_units(whole):
        expected = compressible_physics(whole).corrections.anomaly_divergence(
            carrier(whole, observables)
        )

    domain = halo_domain((GRID, GRID), halo_width=(1, 0), periodic=True)
    with single_rank_process_group():
        decomposed = compressible_solver(domain=domain)
        with torch.no_grad(), solver_units(decomposed):
            got = compressible_physics(decomposed).corrections.anomaly_divergence(
                carrier(decomposed, observables)
            )

    torch.testing.assert_close(got, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(
    ("name", "reference_temperature", "anomalous"),
    [
        ("D1Q3", None, True),
        ("D2Q9", None, True),
        ("D3Q27", None, True),
        ("D2Q16", None, False),
        ("D2Q25", 1.0, False),
    ],
)
def test_the_lattices_with_the_anomaly_are_the_ones_whose_nodes_cube_to_themselves(
    name: str, reference_temperature: float | None, anomalous: bool
) -> None:
    built = lattice(name, reference_temperature=reference_temperature)

    assert built.has_diagonal_third_moment_anomaly is anomalous


@pytest.mark.parametrize("name", ["D1Q3", "D2Q9", "D3Q27"])
def test_the_second_hermite_polynomial_adds_a_diagonal_stress_and_nothing_else(
    name: str,
) -> None:
    """The population the compensation spreads ``d_a Q~_aaa`` over: second moment
    ``delta_ab`` on the diagonal ``a`` and nothing in the mass, the momentum or any
    other second moment, on every lattice that has the anomaly."""
    velocities = lattice(name)
    theta = velocities.reference_temperature
    nodes = velocities.grad_abscissae.double()
    weights = velocities.static_weights.double()
    hermite = weights[:, None] * (nodes**2 - theta) / (2.0 * theta**2)
    for axis in range(velocities.D):
        column = hermite[:, axis]
        second = torch.einsum("q,qa,qb->ab", column, nodes, nodes)
        expected = torch.zeros(velocities.D, velocities.D, dtype=torch.float64)
        expected[axis, axis] = 1.0
        torch.testing.assert_close(second, expected, rtol=0, atol=1e-14)
        assert abs(float(column.sum())) < 1e-14
        torch.testing.assert_close(
            nodes.T @ column,
            torch.zeros(velocities.D, dtype=torch.float64),
            rtol=0,
            atol=1e-14,
        )
