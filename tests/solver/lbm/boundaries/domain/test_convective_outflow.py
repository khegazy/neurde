# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The convective (Orlanski) outflow (`...boundaries.domain.convective_outflow`): the
blend itself and the face it writes on a real solver, step by step."""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.fields import Fields
from neurde.solver.lbm.boundaries.domain.convective_outflow import (
    ConvectiveOutflow,
)
from neurde.solver.lbm.forcing.population_source import held_back_populations
from tests.support.contexts import CPU64
from tests.support.ibm import lattice_fields
from tests.support.lbm import domain_boundary, face_boundary_solver, lbm_solver
from tests.support.solvers import fresh_solver_for, rollout_from_observables


@pytest.mark.parametrize(
    ("lam", "expected"),
    [
        pytest.param(1.0, [2.0, 3.0], id="unit-lambda-averages"),
        pytest.param(0.0, [1.0, 2.0], id="zero-lambda-keeps-previous"),
    ],
)
def test_orlanski_update_blends_previous_face_and_interior(
    lam: float, expected: list[float]
) -> None:
    """``(prev + lam * interior) / (1 + lam)``."""
    prev = torch.tensor([1.0, 2.0])
    interior = torch.tensor([3.0, 4.0])
    out = ConvectiveOutflow.orlanski_update(prev, interior, lam=lam)
    torch.testing.assert_close(out, torch.tensor(expected))


def test_convective_outflow_first_step_copies_interior() -> None:
    """Without history, face observables fall back to the adjacent interior slab, and the
    face populations are the equilibrium of those observables."""
    grid = (8, 4)
    solver = face_boundary_solver(
        "convective_outflow", grid=grid, speed="fixed", speed_value=0.5
    )
    solver = lbm_solver(solver)
    q = solver.lattice.Q
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.zeros(1, q, *grid, dtype=torch.float64),
            "G": torch.zeros(1, q, *grid, dtype=torch.float64),
        },
    )
    fields.observables["density"][:, :, -2, :] = 2.0
    fields.observables["density"][:, :, -1, :] = 0.5
    fields.observables["velocity"][:, 0, -2, :] = 0.4

    out = domain_boundary(solver)(solver, fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :],
        torch.full((1, 1, 4), 2.0, dtype=torch.float64),
    )
    torch.testing.assert_close(
        out.observables["velocity"][:, 0, -1, :],
        torch.full((1, 4), 0.4, dtype=torch.float64),
    )
    equilibrium = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    torch.testing.assert_close(out.dists["F"][:, :, -1, :], equilibrium[:, :, -1, :])


def test_a_face_reset_holds_back_the_half_step_of_the_sources() -> None:
    """Where the step has a source (the shallow water's pressure remainder), the face
    populations are the equilibrium of the observables the face was given less half the
    source at them, as every other population is, so the observables the face reports are
    those."""
    grid = (8, 4)
    solver = face_boundary_solver(
        "convective_outflow",
        grid=grid,
        case="testing/minimal_swe",
        speed="fixed",
        speed_value=0.5,
    )
    solver = lbm_solver(solver)
    q = solver.lattice.Q
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={"F": torch.zeros(1, q, *grid, dtype=torch.float64)},
    )
    observables = fields.observables
    observables["height"] = observables.pop("density")
    observables["height"][:, :, -2, :] = 1.2
    observables["velocity"][:, 0, -2, :] = 0.05

    out = domain_boundary(solver)(solver, fields)

    held_back = held_back_populations(solver, out, "F")
    equilibrium = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    assert held_back is not None and float(held_back[:, :, -1, :].abs().max()) > 0.0
    torch.testing.assert_close(
        out.dists["F"][:, :, -1, :], (equilibrium - held_back)[:, :, -1, :]
    )


def test_convective_outflow_second_step_applies_orlanski() -> None:
    """With ``lambda = 1`` the second step averages the remembered face and the new
    interior: ``(4 + 6) / 2``."""
    grid = (8, 4)
    solver = face_boundary_solver(
        "convective_outflow", grid=grid, speed="fixed", speed_value=1.0
    )
    solver = lbm_solver(solver)
    q = solver.lattice.Q
    fields = lattice_fields(
        grid,
        velocity=[1.0, 0.0],
        dists={
            "F": torch.zeros(1, q, *grid, dtype=torch.float64),
            "G": torch.zeros(1, q, *grid, dtype=torch.float64),
        },
    )
    fields.observables["density"][:, :, -2, :] = 4.0
    fields.observables["density"][:, :, -1, :] = 0.5
    boundary = domain_boundary(solver)

    fields = boundary(solver, fields)
    assert float(fields.observables["density"][0, 0, -1, 0]) == 4.0

    fields.observables["density"][:, :, -2, :] = 6.0
    fields = boundary(solver, fields)
    torch.testing.assert_close(
        fields.observables["density"][:, :, -1, :],
        torch.full((1, 1, 4), 5.0, dtype=torch.float64),
    )


def test_a_convective_outflow_steps_a_physics_whose_temperature_is_a_constant() -> None:
    """An isothermal physics' temperature is one value per sample, not a field with a
    face to advect: the outflow leaves it alone (it used to fail on the shape)."""
    grid = (16, 8)
    solver = face_boundary_solver(
        "convective_outflow",
        grid=grid,
        case="testing/minimal_weakly",
        speed="fixed",
        speed_value=0.3,
    )
    out = rollout_from_observables(
        solver,
        {
            "density": torch.ones(1, 1, *grid, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, *grid, dtype=torch.float64),
            "temperature": torch.ones(1, 1, *grid, dtype=torch.float64),
        },
        steps=3,
        resume_simulation=True,
        equilibrium_start=True,
    )

    assert bool(torch.isfinite(out["density"]).all())
    assert out["temperature"].shape[-2:] == (1, 1)


def test_a_convective_outflow_advects_the_mass_the_physics_has() -> None:
    """Shallow water's mass is a depth: the face takes the interior's depth on the first
    step, and no density is looked for (or made)."""
    grid = (8, 4)
    solver = lbm_solver(
        fresh_solver_for(
            "testing/minimal_swe", "case.discretization.spatial.grid=[8,4]"
        )
    )
    condition = ConvectiveOutflow.from_face_specs(
        2,
        [FaceSpec(axis=0, side="high")],
        numeric=CPU64,
        speed="fixed",
        speed_value=0.5,
    )
    condition.refresh_from_solver(solver)
    fields = Fields.ephemeral(
        dists={"F": torch.zeros(1, solver.lattice.Q, *grid, dtype=torch.float64)},
        mesoscopic={},
        observables={
            "height": torch.ones(1, 1, *grid, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, *grid, dtype=torch.float64),
            "temperature": torch.ones(1, 1, 1, 1, dtype=torch.float64),
        },
        units="lattice",
    )
    fields.observables["height"][:, :, -2, :] = 2.0
    fields.observables["height"][:, :, -1, :] = 0.5

    out = condition(solver, fields)

    torch.testing.assert_close(
        out.observables["height"][:, :, -1, :],
        torch.full((1, 1, 4), 2.0, dtype=torch.float64),
    )
    assert "density" not in out.observables
