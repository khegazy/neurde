# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The multipole sources deliver what they say, cell by cell, whatever the collision's
rate.

A population source built with the rate ``omega_s`` under a collision of rate ``omega``
delivers ``F (1 + (omega - omega_s) / 2)`` [@Xiao2025, Eqs. A.15 and A.19]: exactly ``F``
only when the two agree. A BGK collision has one ``omega``; an entropic stabilizer's is
``alpha / (2 tau)`` per cell and per step. So the source takes the rate the collision
reports, and for any state, equilibrium or not,

    sum_i (f'_i - f_i)     = q,
    sum_i (f'_i - f_i) c_i = F + q u

in every cell, where ``f'`` is the population after collision and source and ``u`` is the
source-corrected velocity.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case, set_multipole_sources
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    solver_default_dtype,
)

GRID = 8
COLLISIONS = [
    pytest.param("bgk", id="bgk"),
    pytest.param("entropic_bgk", id="entropic"),
    pytest.param("regularized", id="regularized"),
    pytest.param("recursive_regularized", id="recursive-regularized"),
    pytest.param("hrr", id="hrr"),
    pytest.param("mrt", id="mrt"),
]


@pytest.mark.parametrize("collision", COLLISIONS)
def test_the_sources_deliver_q_and_force_in_every_cell(collision: str) -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        f"collision@case.collision={collision}",
        *(() if collision == "entropic_bgk" else ("++case.collision.stabilizer=null",)),
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    physics, collide = solver.physics, solver.collision
    assert physics is not None and collide is not None
    generator = torch.Generator().manual_seed(2)
    shape = (1, 1, GRID, GRID)
    dtype = torch.float64
    q = 1e-3 * torch.randn(shape, generator=generator, dtype=dtype)
    force = 1e-3 * torch.randn((1, 2, GRID, GRID), generator=generator, dtype=dtype)

    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": 1.0
                + 0.05 * torch.randn(shape, generator=generator, dtype=dtype),
                "velocity": 0.05
                * torch.randn((1, 2, GRID, GRID), generator=generator, dtype=dtype),
                "temperature": torch.full(shape, 1.0 / 3.0, dtype=dtype),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        # Away from equilibrium, so that an entropic stabilizer's alpha leaves 2.
        populations = fields.dists["F"]
        fields.dists["F"] = populations * (
            1.0
            + 0.4
            * (
                2.0 * torch.rand(populations.shape, generator=generator, dtype=dtype)
                - 1.0
            )
        )
        before = fields.dists["F"].clone()
        fields.forcing["q"] = q
        fields.forcing["F_src"] = force
        physics.finalize_step_observables(fields)
        fields = solver.compute_equilibrium_populations(fields)
        solver.collide(fields)
        rate = collide.time_scale(fields)
        after = fields.dists["F_collided"]
        velocity = fields.observables["velocity"]

    c = solver.lattice.velocities.to(dtype)
    delivered_mass = (after - before).sum(dim=1, keepdim=True)
    delivered_momentum = torch.einsum("bq...,qd->bd...", after - before, c)
    torch.testing.assert_close(delivered_mass, q, rtol=1e-10, atol=1e-13)
    torch.testing.assert_close(
        delivered_momentum, force + q * velocity, rtol=1e-10, atol=1e-13
    )
    if collision == "entropic_bgk":
        constant = physics.get_collision_time_scale()
        assert (rate - constant).abs().max() > 1e-3


def test_the_stability_scale_does_not_see_the_source() -> None:
    """
    The entropic scale measures the populations' departure from their own equilibrium.

    The collision relaxes toward an equilibrium shifted by the sources' half steps, so
    ``feq - f`` carries ``F/2`` and ``q/2``; the stabilizer is given the equilibrium of
    ``sum f`` and ``sum f c / sum f`` instead. For the same populations the scale is
    therefore the same with the source on or off, and the collision's ``Feq`` is back on the
    carrier afterwards.
    """
    run_cfg = compose_case(
        "testing/minimal_weakly", [f"case.discretization.spatial.grid=[{GRID},{GRID}]"]
    )
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type="dipole",
                position=[GRID // 2 + 0.5, GRID // 2 + 0.5],  # the middle of the cell
                amplitude=1e-3,
                width=1.0,
                direction=[1.0, 0.0],
            )
        ],
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    physics = solver.physics
    stabilizer = None if solver.collision is None else solver.collision.stabilizer
    assert physics is not None and stabilizer is not None
    assert solver.collision is not None
    assert solver.collision.reads_state_equilibrium
    generator = torch.Generator().manual_seed(4)
    shape = (1, 1, GRID, GRID)
    dtype = torch.float64
    q = 1e-3 * torch.randn(shape, generator=generator, dtype=dtype)
    force = 1e-3 * torch.randn((1, 2, GRID, GRID), generator=generator, dtype=dtype)

    def scale_of(source: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad(), solver_default_dtype(solver):
            fields = solver.make_fields(
                observables={
                    "density": torch.ones(shape, dtype=dtype),
                    "velocity": torch.zeros((1, 2, GRID, GRID), dtype=dtype),
                    "temperature": torch.full(shape, 1.0 / 3.0, dtype=dtype),
                },
                units="lattice",
            )
            fields = solver.seed_populations_from_observables(fields)
            fields.dists["F"] = fields.dists["F"] * (
                1.0
                + 0.01
                * (
                    2.0
                    * torch.rand(
                        fields.dists["F"].shape,
                        generator=torch.Generator().manual_seed(9),
                        dtype=dtype,
                    )
                    - 1.0
                )
            )
            if source:
                fields.forcing["q"] = q
                fields.forcing["F_src"] = force
            physics.finalize_step_observables(fields)
            fields = solver.compute_equilibrium_populations(fields)
            fields.mesoscopic["time_scale"] = physics.get_collision_time_scale()
            carried = fields.dists["Feq"].clone()
            stabilizer(
                fields,
                state_equilibrium=solver.populations_equilibrium(fields),
            )
            return (
                fields.mesoscopic["stability_scale"],
                carried,
                fields.dists["Feq"],
            )

    forced, carried, after = scale_of(source=True)
    plain, _, _ = scale_of(source=False)

    assert float((forced - 2.0).abs().max()) > 1e-6
    torch.testing.assert_close(forced, plain, rtol=0.0, atol=1e-12)
    assert torch.equal(after, carried)
