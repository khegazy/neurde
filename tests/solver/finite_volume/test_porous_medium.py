# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A homogenized porous medium on the finite-volume step (``case.porous_medium``).

The step carries the pore variables of [@Gusev2026]: the mass per bulk volume
``eps rho`` and the pore velocity ``u / eps`` of the superficial velocity ``u`` are an
ordinary isothermal gas, and the medium is the momentum sources of the physics. These tests
pin the variables a case states and a file records, each source where it acts, and the flows
whose answer does not depend on the solver:

* a fluid at a uniform pressure stays at rest (the area term),
* the double shear layer against the volume-averaged model [@Whitaker1969] solved pseudo-spectrally
  (``tests.support.porous``), the check the lattice step is held to
  (``docs/lattice-boltzmann/homogenized-media.qmd``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.porous.physics import LBMPorousPhysics, PorousPhysics
from tests.support.cases import compose_case
from tests.support.finite_volume_porous import (
    CASE,
    DTYPE,
    medium_run,
    porosity_ramp,
    rolled,
    state_of,
    steps_for,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.porous import generalized_flow, porosity_file, vorticity
from tests.support.solvers import solver_default_dtype

N = 32


def test_the_pore_variables_of_a_state_are_its_own_and_come_back(
    tmp_path: Path,
) -> None:
    """The mass per bulk volume is the density less what the solid takes of the reference,
    ``rho - (1 - eps) rho_0``, and the pore velocity ``u / eps``."""
    solver, _ = medium_run(tmp_path, porosity_ramp(N))
    solver = finite_volume_solver(solver)
    physics = solver.physics
    assert isinstance(physics, PorousPhysics)
    eps = torch.tensor(porosity_ramp(N), dtype=DTYPE)[None, None]
    density = 1.0 + 1e-3 * torch.rand(1, 1, N, N, dtype=DTYPE)
    velocity = 0.05 * torch.rand(1, 2, N, N, dtype=DTYPE)

    mass, pore = physics.pore_variables(density, velocity, eps)

    torch.testing.assert_close(mass, density - (1.0 - eps))
    torch.testing.assert_close(pore, velocity / eps)
    back = physics.superficial_variables(mass, pore, eps)
    torch.testing.assert_close(back[0], density)
    torch.testing.assert_close(back[1], velocity)


def test_a_seed_carries_the_pore_variables_and_a_record_leaves_in_the_stated_ones(
    tmp_path: Path,
) -> None:
    field = porosity_ramp(N)
    solver, run_cfg = medium_run(tmp_path, field)
    solver = finite_volume_solver(solver)
    state = state_of(
        solver,
        field,
        pressure=3e-4,
        velocity=0.02 * np.random.default_rng(0).random((2, N, N)),
    )

    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables=solver.to_solver_units(dict(state)), units="lattice"
        )
        fields = stage_boundary(
            fields, InitializeContext.from_run(run_cfg, None), solver=solver
        )
        fields = solver.seed_populations_from_observables(fields)
        eps = fields.observables["porosity"]
        mass = fields.observables["density"]
        pore = fields.observables["velocity"]
        stated = solver.recorded(fields).observables

    torch.testing.assert_close(mass, state["density"] - (1.0 - eps))
    torch.testing.assert_close(pore, state["velocity"] / eps)
    torch.testing.assert_close(stated["density"], state["density"])
    torch.testing.assert_close(stated["velocity"], state["velocity"])


def test_the_area_term_is_in_the_face_flux_and_not_a_source(tmp_path: Path) -> None:
    """The pressure the walls of the pores take, ``p grad(eps)``, is what the face flux
    of a cell at rest leaves behind (``through_the_pores``): a source of the physics too
    would take it twice."""
    field = porosity_ramp(N)
    solver, _ = medium_run(tmp_path, field)
    solver = finite_volume_solver(solver)
    eps = torch.tensor(field, dtype=DTYPE)[None, None]
    observables = {
        "density": eps,
        "temperature": torch.full_like(eps, 0.3),
        "porosity": eps,
        "velocity": torch.zeros(1, 2, N, N, dtype=DTYPE),
    }

    assert solver.physics.physical_source(observables, solver.gradient).empty


def test_the_viscous_force_is_the_divergence_of_the_stress_the_pore_variables_lack(
    tmp_path: Path,
) -> None:
    """``d_j(rho nu (w_i d_j eps + w_j d_i eps))`` against the same by periodic central
    differences in numpy, for a smooth porosity and velocity."""
    x = np.arange(N) / N * 2 * np.pi
    field = 0.6 + 0.2 * np.sin(x)[:, None] * np.cos(2 * x)[None, :]
    solver, _ = medium_run(tmp_path, field)
    solver = finite_volume_solver(solver)
    assert solver.porous_viscosity is not None
    nu = float(solver.physics.require_kinematic_viscosity_lattice())
    w = np.stack(
        [np.cos(x)[:, None] * np.sin(x)[None, :], np.sin(2 * x)[:, None] * np.ones(N)]
    )
    mass = field * (1.0 + 1e-3 * np.cos(x)[:, None])
    observables = {
        "density": torch.tensor(mass, dtype=DTYPE)[None, None],
        "velocity": torch.tensor(w, dtype=DTYPE)[None],
        "porosity": torch.tensor(field, dtype=DTYPE)[None, None],
    }

    force = solver.porous_viscosity.source(observables, solver.gradient).force

    def d(f: np.ndarray, axis: int) -> np.ndarray:
        return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / 2.0

    slope = [d(field, 0), d(field, 1)]
    rho = mass / field
    expected = np.stack(
        [
            sum(d(rho * nu * (w[i] * slope[j] + w[j] * slope[i]), j) for j in range(2))
            for i in range(2)
        ]
    )
    assert force is not None
    np.testing.assert_allclose(force[0].numpy(), expected, atol=1e-12)


@pytest.mark.parametrize("width", (4.0, 16.0))
def test_a_fluid_at_a_uniform_pressure_stays_at_rest_in_a_ramp_of_porosity(
    tmp_path: Path, width: float
) -> None:
    """
    ``eps grad(p) = 0`` for a uniform pressure ``p``.

    The pore variables carry the
    density ``eps rho``, so a step that left the area term to a source would leave 0.03 to
    0.17 of speed here, and the discrete balance of the ramp, 1e-3 to 2e-3 of speed in
    a ramp four cells wide, when the source is the central difference. The face flux
    that carries the fluid's pressure through the pores, and no more
    (``through_the_pores``), leaves none: the fluid is uniform to the reconstruction,
    whatever it does to the porosity.
    """
    field = porosity_ramp(N, width)
    solver, run_cfg = medium_run(tmp_path, field, horizon=30.0)
    state = state_of(finite_volume_solver(solver), field, pressure=3e-4)

    _, record = rolled(solver, run_cfg, state, 200)

    assert record["velocity"].abs().max() < 1e-12
    torch.testing.assert_close(record["density"], state["density"])


def test_a_fluid_at_a_uniform_pressure_stays_at_rest_in_a_smooth_medium(
    tmp_path: Path,
) -> None:
    """The same in a medium that varies along both axes (``0.7 + 0.2 sin x cos y``)."""
    x = (np.arange(N) + 0.5) / N * 2 * np.pi
    field = 0.7 + 0.2 * np.sin(x)[:, None] * np.cos(x)[None, :]
    solver, run_cfg = medium_run(tmp_path, field, horizon=9.0)
    state = state_of(finite_volume_solver(solver), field, pressure=3e-4)

    _, record = rolled(solver, run_cfg, state, 60)

    assert record["velocity"].abs().max() < 1e-12


def test_the_double_shear_layer_in_a_varying_medium_follows_whitakers_model(
    tmp_path: Path,
) -> None:
    """
    The vorticity after 100 lattice times against the model [@Whitaker1969].

    The model is solved pseudo-spectrally, as the lattice step is held to
    (``tests.solver.lbm.forcing.test_porous_variables``): 6 % off at this size.
    """
    field = porosity_ramp(N)
    reynolds, horizon = 200.0, 100.0
    solver, run_cfg = medium_run(
        tmp_path,
        field,
        f"++case.physics.parameters.reynolds={reynolds}",
        horizon=horizon,
    )
    solver = finite_volume_solver(solver)
    nu = float(solver.physics.require_kinematic_viscosity_lattice())
    cells = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(cells, cells, indexing="ij")
    lam = 30.0
    start = 0.05 * np.stack(
        [
            np.where(Y <= 0.5, np.tanh(lam * (Y - 0.25)), np.tanh(lam * (0.75 - Y))),
            0.05 * np.sin(2 * np.pi * (X + 0.25)),
        ]
    )
    state = state_of(solver, field, velocity=start)

    time, record = rolled(solver, run_cfg, state, steps_for(horizon))

    exact = generalized_flow(start, field, viscosity=nu, steps=round(time))
    got, want = vorticity(record["velocity"][0].numpy()), vorticity(exact)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 0.08


def test_a_cell_relaxes_by_the_viscous_time_the_bruggeman_ratio_scales(
    tmp_path: Path,
) -> None:
    """``tau = J tau_0`` with ``J = eps^-exponent`` in each cell: the physics' own time
    and the ``(J - 1) tau_0`` the closure adds."""
    field = porosity_ramp(N)
    solver, _ = medium_run(
        tmp_path,
        field,
        "++case.subgrid.effective={type: bruggeman, exponent: 0.5}",
    )
    solver = finite_volume_solver(solver)
    eps = torch.tensor(field, dtype=DTYPE)[None, None]
    observables = {
        "density": eps,
        "velocity": torch.zeros(1, 2, N, N, dtype=DTYPE),
        "temperature": torch.full_like(
            eps, float(solver.lattice.reference_temperature)
        ),
        "porosity": eps,
    }
    fields = solver.make_fields(observables=observables, units="lattice")
    dt = torch.tensor(0.1, dtype=DTYPE)
    viscous = solver.physics.viscous_time(
        observables, dt=dt, node_variance=observables["temperature"]
    )

    torch.testing.assert_close(
        solver.collision.cell_viscous_time(fields, dt), eps.pow(-0.5) * viscous
    )


def test_a_subgrid_closure_adds_to_the_effective_viscosity_of_the_medium(
    tmp_path: Path,
) -> None:
    """In a fluid at rest the eddy viscosity is zero, so a closure stated beside the
    medium leaves the cell's time what the medium alone made it."""
    field = porosity_ramp(N)
    times = []
    for extra in (
        (),
        ("+subgrid/eddy@case.subgrid.eddy=vreman", "++case.subgrid.eddy.constant=0.1"),
    ):
        solver, _ = medium_run(
            tmp_path,
            field,
            "++case.subgrid.effective={type: bruggeman, exponent: 0.5}",
            *extra,
        )
        solver = finite_volume_solver(solver)
        eps = torch.tensor(field, dtype=DTYPE)[None, None]
        observables = {
            "density": eps,
            "velocity": torch.zeros(1, 2, N, N, dtype=DTYPE),
            "temperature": torch.full_like(
                eps, float(solver.lattice.reference_temperature)
            ),
            "porosity": eps,
        }
        fields = solver.make_fields(observables=observables, units="lattice")
        added = solver.collision.added_time(fields, torch.tensor(0.1, dtype=DTYPE))
        assert added is not None
        times.append(added)

    torch.testing.assert_close(times[1], times[0])


def test_a_medium_without_an_effective_viscosity_adds_no_time(tmp_path: Path) -> None:
    solver, _ = medium_run(tmp_path, porosity_ramp(N))

    assert finite_volume_solver(solver).collision.viscosity is None


def test_the_step_stages_the_viscous_force_of_the_medium_alone(tmp_path: Path) -> None:
    """The sources the staging reads are the medium's viscous force: the area term is in
    the face flux."""
    field = porosity_ramp(N)
    solver, _ = medium_run(tmp_path, field)
    solver = finite_volume_solver(solver)
    assert solver.porous_viscosity is not None
    eps = torch.tensor(field, dtype=DTYPE)[None, None]
    observables = {
        "density": eps * (1.0 + 1e-3 * torch.rand(1, 1, N, N, dtype=DTYPE)),
        "velocity": 0.03 * torch.rand(1, 2, N, N, dtype=DTYPE),
        "temperature": torch.full_like(
            eps, float(solver.lattice.reference_temperature)
        ),
        "porosity": eps,
    }

    staged = solver.physical_source(observables)

    viscous = solver.porous_viscosity.source(observables, solver.gradient)
    assert viscous.force is not None
    torch.testing.assert_close(staged.force, viscous.force)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            ["++case.subgrid.effective={type: tau_net}"],
            "learned closure",
        ),
    ],
    ids=("learned",),
)
def test_a_learned_effective_viscosity_is_refused(
    tmp_path: Path, overrides: list[str], message: str
) -> None:
    path = porosity_file(tmp_path / "porosity.h5", porosity_ramp(N))
    with pytest.raises(ValueError, match=message):
        compose_case(CASE, [f"++case.porous_medium={{path: {path}}}", *overrides])


def test_the_finite_volume_step_has_no_porosity_on_the_grid(tmp_path: Path) -> None:
    """The cells and the faces of the step differ in shape from the grid, so the
    physics holds none, and its observables carry the porosity of each."""
    solver, _ = medium_run(tmp_path, porosity_ramp(N))
    physics = finite_volume_solver(solver).physics
    assert isinstance(physics, LBMPorousPhysics)

    assert physics.medium_porosity() is None
