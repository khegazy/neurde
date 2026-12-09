# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume solver (`neurde/solver/finite_volume/solver.py`): the CFL step, the
conservative face-flux update, the trial the shared `KineticSolver.step` takes, and the
guards on what a step may be asked before a trial has run."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from neurde.fields import Fields
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import (
    ensure_trial_clock,
    face_pass_of,
    finite_volume_solver,
    invoke_step,
    prepare_trial_dt,
    uniform_energy_forcing_overrides,
)
from tests.support.solvers import build_finite_volume, fresh_solver_for, solver_for

RAW_SOD = "testing/finite_volume_raw_sod"
FINITE_VOLUME_2D = "testing/finite_volume_2d_uniform"
SMALL_SOD = "case.discretization.spatial.grid=[32]"

# --------------------------------------------------------------------------- #
# The conservative update
# --------------------------------------------------------------------------- #

CELLS = (2, 3, 4, 2)


def face_shape(normal_dim: int) -> tuple[int, ...]:
    """The cell shape with one more face than cells along *normal_dim*."""
    shape = list(CELLS)
    shape[normal_dim] += 1
    return tuple(shape)


def interior_difference(
    left: torch.Tensor, right: torch.Tensor, normal_dim: int, spacing: float
) -> torch.Tensor:
    """``(F_left[i + 1] - F_right[i]) / dx`` along *normal_dim*: the definition."""
    upper = [slice(None)] * left.ndim
    lower = [slice(None)] * left.ndim
    upper[normal_dim] = slice(1, None)
    lower[normal_dim] = slice(None, -1)
    return (left[tuple(upper)] - right[tuple(lower)]) / spacing


@pytest.mark.property
@pytest.mark.parametrize("normal_dim", [0, 1, 2])
@given(
    populations=st_k.signed_tensor((3, *CELLS), bound=100.0),
    seed=st_k.seeds(),
    spacing=st_k.finite_floats(0.1, 10.0),
    dt=st_k.finite_floats(1e-3, 1.0),
)
def test_a_face_flux_divergence_updates_every_population_conservatively(
    normal_dim: int,
    populations: torch.Tensor,
    seed: int,
    spacing: float,
    dt: float,
) -> None:
    """Each population loses ``dt`` times the difference of the flux leaving and
    entering its cell over the spacing; any number of populations ride the same normal
    axis."""
    solver = finite_volume_solver(fresh_solver_for(RAW_SOD))
    assert isinstance(solver.transport, DugksTransport)
    solver.transport.limiter = None  # the limiter has its own tests
    generator = torch.Generator().manual_seed(seed)
    shape = face_shape(normal_dim)
    fluxes = tuple(
        (
            100.0 * torch.rand(shape, generator=generator, dtype=torch.float64),
            100.0 * torch.rand(shape, generator=generator, dtype=torch.float64),
        )
        for _ in range(3)
    )
    pops = tuple(populations.unbind(0))
    dt_tensor = torch.tensor(dt, dtype=torch.float64)

    updated = solver.transport.advect_face_fluxes(
        pops,
        axes=(0,),
        spacings=(spacing,),
        normal_dims=(normal_dim,),
        compute_fluxes=lambda axis: fluxes,
        dt=dt_tensor,
    )

    for population, (left, right), result in zip(pops, fluxes, updated, strict=True):
        expected = population - dt_tensor * interior_difference(
            left, right, normal_dim, spacing
        )
        torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.property
@given(
    populations=st_k.signed_tensor((3, *CELLS), bound=100.0),
    seed=st_k.seeds(),
    dt=st_k.finite_floats(1e-3, 1.0),
)
def test_advecting_over_three_axes_applies_the_axis_updates_in_turn(
    populations: torch.Tensor, seed: int, dt: float
) -> None:
    """The per-axis updates accumulate sequentially, each axis with its own spacing."""
    solver = finite_volume_solver(fresh_solver_for(RAW_SOD))
    assert isinstance(solver.transport, DugksTransport)
    solver.transport.limiter = None  # the limiter has its own tests
    generator = torch.Generator().manual_seed(seed)
    axes = (0, 1, 2)
    spacings = (2.0, 3.0, 5.0)
    pops = tuple(populations.unbind(0))
    dt_tensor = torch.tensor(dt, dtype=torch.float64)
    flux_by_axis = {
        axis: tuple(
            (
                100.0
                * torch.rand(
                    face_shape(axis), generator=generator, dtype=torch.float64
                ),
                100.0
                * torch.rand(
                    face_shape(axis), generator=generator, dtype=torch.float64
                ),
            )
            for _ in range(3)
        )
        for axis in axes
    }

    updated = solver.transport.advect_face_fluxes(
        pops,
        axes=axes,
        spacings=spacings,
        normal_dims=axes,
        compute_fluxes=lambda axis: flux_by_axis[axis],
        dt=dt_tensor,
    )

    expected = pops
    for axis, spacing in zip(axes, spacings, strict=True):
        expected = tuple(
            population - dt_tensor * interior_difference(left, right, axis, spacing)
            for population, (left, right) in zip(
                expected, flux_by_axis[axis], strict=True
            )
        )
    for result, reference in zip(updated, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# The step the shared KineticSolver takes
# --------------------------------------------------------------------------- #


def test_a_refused_trial_is_retried_into_one_accepted_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The time-stepping policy refuses the first trial; the shared `step` halves the CFL
    number and retries, and the caller sees one accepted step and the count of trials
    refused on the way.

    The refusal is the policy's verdict on the first candidate, not a corrupted state:
    whether a bad cell is refused depends on how the collision relaxes it, so a state
    that happens to be refused under one viscosity is accepted under another.
    """
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    ensure_trial_clock(solver, fields)
    judge = solver.step_policy.candidate_is_acceptable
    judged: list[bool] = []

    def refuse_the_first(candidate: Fields) -> bool:
        judged.append(True)
        return len(judged) > 1 and judge(candidate)

    monkeypatch.setattr(solver.step_policy, "candidate_is_acceptable", refuse_the_first)

    result = solver.step(fields)

    assert result.accepted
    assert result.rejects == 1
    assert len(judged) == 2
    assert result.dt > 0.0
    assert result.stop_reason is None
    assert solver.step_policy.cfl < solver.step_policy.cfl_base


def test_a_step_that_cannot_be_taken_stops_on_the_policy_reason() -> None:
    """A state no CFL step can repair halves the CFL number until it is under the
    machine epsilon: ``ceil(log2(cfl_base / eps))`` refusals."""
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    fields.observables["temperature"][:, :, solver.context.grid.counts[0] // 2] = float(
        "nan"
    )
    ensure_trial_clock(solver, fields)
    policy = solver.step_policy
    halvings = math.ceil(math.log2(policy.cfl_base / solver.numeric.eps))

    result = solver.step(fields)

    assert not result.accepted
    assert result.rejects == halvings
    assert result.dt == 0.0
    assert result.stop_reason == "solver_stopped:cfl_min"


@pytest.mark.parametrize(
    "case",
    [
        (RAW_SOD, SMALL_SOD),
        (FINITE_VOLUME_2D, "case.discretization.spatial.grid=[10,10]"),
    ],
)
def test_a_trial_stages_the_populations_and_equilibria(case: tuple[str, str]) -> None:
    name, grid = case
    solver = fresh_solver_for(name, grid)
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    ensure_trial_clock(solver, fields)

    accepted, trial = solver.trial(fields)

    assert accepted
    for label in ("ft", "gt", "feq", "geq"):
        assert label in trial.dists
    assert {"density", "velocity", "temperature"} <= set(trial.observables)
    assert torch.isfinite(trial.observables["density"]).all()


def test_the_lattice_units_label_every_core_observable() -> None:
    """A rollout labels every recorded compressible observable."""
    solver = finite_volume_solver(solver_for("sod/default"))
    units = solver.context.units
    assert solver.context.units.system.name == "lattice"
    # The mesh is one-dimensional even though the velocity set is D2Q16, and a
    # density is mass per cell of the mesh.
    assert units["density"].label == "m0/cell"
    for name in solver.context.core_observables:
        assert units[name].label, name


# --------------------------------------------------------------------------- #
# What a step resets and what it refuses before a trial
# --------------------------------------------------------------------------- #


def test_observables_cannot_be_settled_before_a_trial_staged_the_advected_populations() -> (
    None
):
    solver = fresh_solver_for("sod/default", SMALL_SOD)
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    fields = initial_fields(run_cfg, solver)
    with pytest.raises(RuntimeError, match="advected scratch"):
        finite_volume_solver(solver).compute_observables(fields)


def test_characteristic_centering_accepts_one_finite_volume_step() -> None:
    """End-to-end: characteristic mode stages force and completes one trial."""
    solver = fresh_solver_for(
        "testing/finite_volume_2d_uniform",
        "case.discretization.spatial.grid=[6,6]",
        *uniform_energy_forcing_overrides(centering="characteristic"),
    )
    solver = finite_volume_solver(solver)
    assert solver.force_centering == "characteristic"
    assert face_pass_of(solver).force_centering == "characteristic"
    fields = uniform_fields(solver)
    prepare_trial_dt(solver, fields)
    fields, ok = invoke_step(solver, fields)
    assert ok
    assert torch.isfinite(fields.observables["density"]).all()
    assert torch.isfinite(fields.observables["temperature"]).all()


def test_the_solvers_collision_is_built_once_on_its_kinetics_and_numeric() -> None:
    solver = finite_volume_solver(solver_for(RAW_SOD, SMALL_SOD))

    assert solver.collision.kinetics is solver.kinetics
    assert solver.collision.numeric is solver.numeric
    assert face_pass_of(solver).force_centering == solver.force_centering


def test_the_finite_volume_solver_needs_no_initial_observables_from_the_rollout() -> (
    None
):
    """Finite-volume solver finalizes its own observables after the advect, so the rollout seeds none."""
    solver = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[4]")
    )

    assert solver.needs_rollout_initial_observables() is False
