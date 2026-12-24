# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume cases under `simulations/`: what they compose to and what they start
from."""

from __future__ import annotations

import pytest
from neurde.config.common.boundary_conditions import OutflowFace, PeriodicFace
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.context.dimension import physics_dimension_from_case
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from tests.support.cases import compose_case, solver_config_of
from tests.support.exact_mesh import density_error, exact_at
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_for


def test_sod_finite_volume_3d_is_a_three_dimensional_case() -> None:
    assert (
        physics_dimension_from_case(compose_case("sod/finite_volume_3d").simulation)
        == 3
    )


def test_sod_finite_volume_3d_is_open_along_x_and_periodic_across() -> None:
    run_cfg = compose_case("sod/finite_volume_3d")

    faces = resolve_finite_volume_axis_map(
        run_cfg.simulation.boundary_conditions, spatial_dim=3
    )

    open_x = OutflowFace(type="outflow")
    wrap = PeriodicFace(type="periodic")
    assert faces == {"x": (open_x, open_x), "y": (wrap, wrap), "z": (wrap, wrap)}


def test_sod_finite_volume_3d_starts_with_the_dense_gas_on_the_low_x_side() -> None:
    overrides = ("discretization.spatial.grid=[16,4,4]",)
    run_cfg = compose_case("sod/finite_volume_3d", overrides)
    solver = build_finite_volume(run_cfg)
    nx, ny, nz = finite_volume_solver(solver).context.grid.counts

    density = initial_fields(run_cfg, solver).observables["density"]

    assert density.shape[-3:] == (nx, ny, nz)
    mid = nx // 2
    assert float(density[:, :, mid - 1].mean()) > float(density[:, :, mid + 1].mean())


def test_the_3d_uniform_case_is_a_d3q64_finite_volume_case() -> None:
    run_cfg = compose_case("testing/finite_volume_3d_uniform")

    assert physics_dimension_from_case(run_cfg.simulation) == 3
    assert run_cfg.simulation.lattice.type == "D3Q64"
    assert solver_config_of(run_cfg, FiniteVolumeSolverConfig).cfl == 0.15


def test_the_3d_uniform_case_builds_a_finite_volume_solver_on_a_6_cubed_grid() -> None:
    solver = finite_volume_solver(solver_for("testing/finite_volume_3d_uniform"))

    assert solver.context.grid.D == 3
    assert solver.context.grid.counts == (6, 6, 6)


def test_the_3d_uniform_case_starts_with_populations_on_every_cell() -> None:
    run_cfg = compose_case("testing/finite_volume_3d_uniform")
    solver = solver_for("testing/finite_volume_3d_uniform")

    populations = initial_fields(run_cfg, solver).dists["ft"]

    assert populations.shape[-3:] == (6, 6, 6)


SEMI_LAGRANGIAN = (
    "~solver.transport",
    "++solver.transport={type: semi_lagrangian}",
    "++solver.cfl=0.2",
)


@pytest.mark.parametrize(
    ("transport", "bound"),
    [pytest.param((), 1.5e-3, marks=pytest.mark.slow), (SEMI_LAGRANGIAN, 5e-4)],
    ids=("face-flux", "semi-lagrangian"),
)
def test_the_vortex_is_carried_to_where_the_exact_solution_has_it(
    transport: tuple[str, ...], bound: float
) -> None:
    """Twenty accepted steps (a third of a time unit, the flow going one cell) from the
    painted vortex: the density is the exact one to a few parts in 10^4 (the sign of the
    flow, of its swirl and the wrap of the box are all in that, and a vortex that went
    the wrong way is 10 times off)."""
    elapsed, exact, observables = exact_at(
        "isentropic_vortex/default",
        ("discretization.spatial.grid=[32,32]", *transport),
        steps=20,
    )

    assert elapsed > 0.25
    assert density_error(exact, observables) < bound


@pytest.mark.parametrize(
    ("transport", "bound"),
    [pytest.param((), 2.5e-2, marks=pytest.mark.slow), (SEMI_LAGRANGIAN, 2.5e-2)],
    ids=("face-flux", "semi-lagrangian"),
)
def test_the_oblique_shock_tube_is_where_the_exact_solution_has_it(
    transport: tuple[str, ...], bound: float
) -> None:
    """Thirty accepted steps from a plane at 30 degrees to the mesh, scored away from
    the faces: the density is the 1-D exact solution along the normal, to the width of the
    shock on a 48-cell mesh (a front that had been painted or solved at another angle is
    ten times off)."""
    elapsed, exact, observables = exact_at(
        "oblique_riemann/default",
        ("discretization.spatial.grid=[48,48]", *transport),
        steps=30,
    )

    assert elapsed > 0.04
    assert float(exact.scored.double().mean()) > 0.8
    assert density_error(exact, observables) < bound
