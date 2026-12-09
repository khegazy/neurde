# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Which lattices the Guo forcing is validated for
(`neurde.solver.lbm.forcing.build`)."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.forcing import guo_population_projection
from neurde.solver.lbm.forcing.build import validate_guo_lattice
from tests.support.physics import lattice
from tests.support.solvers import fresh_solver_for, rollout_from_observables


@pytest.mark.parametrize(
    ("name", "shifts"),
    [
        pytest.param("D2Q9", (0.125, 0.0), id="D2Q9"),
        pytest.param("D3Q27", (0.0, 0.0, -0.125), id="D3Q27"),
    ],
)
def test_shifted_regression_lattices_are_accepted_and_project_a_force(
    name: str, shifts: tuple[float, ...]
) -> None:
    """A lattice the validator accepts carries the force: the projection's first moment
    is the force."""
    d = lattice(name, shifts=shifts)
    validate_guo_lattice(d)
    force = torch.full((1, d.D, 2, 2), 0.01, dtype=torch.float64)
    velocity = torch.full((1, d.D, 2, 2), 0.02, dtype=torch.float64)
    if d.D == 3:
        force, velocity = force.unsqueeze(-1), velocity.unsqueeze(-1)

    projection = guo_population_projection(lattice=d, force=force, velocity=velocity)

    first = torch.tensordot(projection, d.velocities, dims=([1], [0])).movedim(-1, 1)
    torch.testing.assert_close(first, force, rtol=1e-12, atol=1e-14)


def test_validate_guo_lattice_rejects_untested_d2q16() -> None:
    with pytest.raises(NotImplementedError, match="D2Q9 and D3Q27"):
        validate_guo_lattice(lattice("D2Q16"))


@pytest.mark.parametrize("case", ["testing/minimal_swe", "testing/minimal_mhd"])
def test_the_lbm_refuses_an_energy_source_when_it_builds(case: str) -> None:
    """
    `uniform_energy` adds to the energy equation, and the LBM's mechanical forcing
    applies a momentum source.

    It used to build and fail at the first step, with "accept exactly one 'momentum'
    source"; the law now says it has no LBM application.
    """
    with pytest.raises(NotImplementedError, match="uniform_energy.*no LBM application"):
        fresh_solver_for(
            case, "++case.physics.forcing_term={type: uniform_energy, rate: 0.01}"
        )


@pytest.mark.parametrize(
    ("lattice_name", "shifts", "grid"),
    [
        pytest.param("d2q9", "[0.0,0.0]", [8, 8], id="D2Q9-unshifted"),
        pytest.param("d2q9", "[0.3,0.2]", [8, 8], id="D2Q9-shifted"),
        pytest.param("d3q27", "[0.125,0.0,-0.125]", [8, 8, 8], id="D3Q27-shifted"),
    ],
)
def test_a_periodic_box_at_rest_gains_the_force_every_step_on_a_shifted_lattice(
    lattice_name: str, shifts: str, grid: list[int]
) -> None:
    """The run's velocity after ``k`` steps is ``k F`` to rounding: the half-force
    start, the Guo source and the shifted stream together add exactly ``F`` per step."""
    force, steps, dim = 1.0e-4, 12, len(grid)
    axes = ",".join("xyz"[:dim])
    solver = fresh_solver_for(
        "testing/minimal_random_modes",
        f"lattice={lattice_name}",
        f"case.lattice.shifts={shifts}",
        f"case.discretization.spatial.grid={grid}".replace(" ", ""),
        "~case.boundary_conditions",
        f"++case.boundary_conditions={{Periodic: {{axes: [{axes}]}}}}",
        "~case.physics.forcing_term",
        "++case.physics.forcing_term="
        f"{{type: constant, force: [{', '.join([str(force)] + ['0.0'] * (dim - 1))}]}}",
    )
    at_rest = {
        "density": torch.ones(1, 1, *grid, dtype=torch.float64),
        "velocity": torch.zeros(1, dim, *grid, dtype=torch.float64),
        "temperature": torch.full((1, 1, *grid), 1 / 3, dtype=torch.float64),
    }

    recorded = rollout_from_observables(
        solver,
        at_rest,
        steps=steps,
        equilibrium_start=True,
        record_observables=["velocity"],
    )["velocity"][0]  # (D, steps, *grid)

    along = recorded[0].reshape(steps, -1)
    expected = force * torch.arange(1, steps + 1, dtype=torch.float64)
    torch.testing.assert_close(
        along, expected.unsqueeze(1).expand_as(along), rtol=1e-10, atol=1e-14
    )
    assert float(recorded[1:].abs().max()) < 1e-14


def test_a_forced_mhd_run_refuses_a_wall_face() -> None:
    """The magnetic population has no wall face, so the force does not reach one: the
    wall face refuses the physics when the forced run builds, and an obstacle with a
    ``magnetic`` rule is the wall of an MHD channel."""
    with pytest.raises(NotImplementedError, match="single-population"):
        fresh_solver_for(
            "testing/minimal_mhd",
            "++case.physics.forcing_term={type: constant, force: [1.0e-5, 0.0]}",
            "~case.boundary_conditions",
            "++case.boundary_conditions={Periodic: {axes: [x]}, "
            "y: {low: {type: wall}, high: {type: wall}}}",
        )


@pytest.mark.parametrize("case", ["testing/minimal_swe", "testing/minimal_mhd"])
def test_the_lbm_refuses_a_force_centering_when_it_builds(case: str) -> None:
    """
    The finite-volume step centers its force in time, and the LBM has no such choice.

    A stated value used to build and change nothing.
    """
    with pytest.raises(NotImplementedError, match="force_centering"):
        fresh_solver_for(
            case,
            "++case.physics.forcing_term={type: constant, force: [1.0e-5, 0.0], "
            "force_centering: explicit}",
        )
