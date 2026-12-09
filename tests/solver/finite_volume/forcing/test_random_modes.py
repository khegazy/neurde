# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The random-modes forcing law (`neurde/forcing/laws/random_modes.py`) on the finite-volume solver,
on both transports: an Ornstein-Uhlenbeck acceleration in a few Fourier modes, a
momentum source ``rho a`` with zero net momentum.

The law carries its state from step to step. The solver opens that carry once, before
the first stage; a refused trial gives it back; a resume restores it; and a centering
that would evaluate the law twice in a step is refused when the solver is built.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.solver.finite_volume.transport.dugks.face_pass import FacePassFluxResult
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, rest_box_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    written_rollout,
)
from tests.support.solvers import build_finite_volume, solver_default_dtype

TRANSPORTS = {
    "face_flux": (),
    "semi_lagrangian": (
        "~case.solver.transport",
        "++case.solver.transport={type: semi_lagrangian}",
    ),
}
"""The overrides that move a finite-volume case from the face-flux transport to the semi-
Lagrangian one."""

FROZEN = 1.0e9
"""A correlation time so long that the acceleration does not move in the run."""

GRID_2D = (
    "case.discretization.spatial.grid=[16,16]",
    "case.discretization.spatial.length=[16.0,16.0]",
)

BOXES: dict[str, tuple[str, tuple[str, ...], float]] = {
    "compressible": (
        "testing/finite_volume_2d_uniform",
        ("case.discretization.spatial.grid=[16,16]",),
        1.0e-6,
    ),
    "weakly compressible": (
        "testing/finite_volume_weakly_compressible_2d",
        (*GRID_2D, "case.physics.parameters.reynolds=1.0e6"),
        1.0e-9,
    ),
    "shallow water": (
        "shallow_water/finite_volume_wave",
        (*GRID_2D, "case.physics.parameters.kinematic_viscosity=1.0e-6"),
        1.0e-9,
    ),
    "compressible, three-dimensional": (
        "testing/finite_volume_3d_uniform",
        (),
        1.0e-6,
    ),
}
"""A periodic box per model: the case, its grid, and the stationary variance of the
acceleration that keeps ``a t`` small beside the sound speed over the steps taken."""

STEPS = 8


def law(correlation_time: float, variance: float, maximum_mode: float = 2.0) -> str:
    return (
        "+case.physics.forcing_term={type: random_modes, seed: 3, "
        f"correlation_time: {correlation_time}, variance: {variance}, "
        f"maximum_mode: {maximum_mode}"
        "}"
    )


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("box", BOXES)
def test_a_box_at_rest_under_a_frozen_random_acceleration_gains_a_t(
    box: str, transport: str
) -> None:
    """
    With the correlation time past the run the acceleration is the law's own ``a0``, so
    a gas at rest (the unforced run stays at rest exactly) is at ``u = a0 t``.

    The tolerance is the transport's own damping of the modes over the steps taken (0.1
    to 0.9 % measured); a source applied at half or double strength is 50 to 100 % off.
    """
    case, grid, variance = BOXES[box]
    maximum_mode = 1.0 if box.endswith("three-dimensional") else 2.0
    run_cfg = compose_case(
        case, (*grid, *TRANSPORTS[transport], law(FROZEN, variance, maximum_mode))
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    forcing = solver.forcing_term
    assert forcing is not None
    with torch.no_grad(), solver_default_dtype(solver):
        fields = rest_box_fields(run_cfg, solver)
        force = forcing.sources(fields.observables, dt=0.0, step=0, commit=False)[
            "momentum"
        ]
        out = solver(fields, pred_length=STEPS, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    expected = force * elapsed
    assert float(expected.abs().max()) > 0.0
    error = (out.observables["velocity"] - expected).abs().max()
    assert float(error) <= 0.02 * float(expected.abs().max())
    assert forcing.carry is not None
    assert int(forcing.carry["step"]) == STEPS


def test_the_carry_is_opened_before_the_first_stage_and_a_fresh_start_has_none() -> (
    None
):
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        (*BOXES["compressible"][1], law(FROZEN, 1.0e-6)),
    )
    solver = build_finite_volume(run_cfg)
    forcing = finite_volume_solver(solver).forcing_term
    assert forcing is not None
    assert forcing.carry is None

    with torch.no_grad(), solver_default_dtype(solver):
        solver(rest_box_fields(run_cfg, solver), pred_length=1, save_results=False)

    assert forcing.carry is not None
    assert int(forcing.carry["step"]) == 1


class CarryRecorder:
    """An observer that keeps the law's carry as each trial leaves it."""

    def __init__(self, law: ForcingLaw[Any]) -> None:
        self.law = law
        self.carries: list[ForcingState | None] = []
        self.accepted: list[bool] = []

    def after_collide(self, fields: Fields, scratch: StepScratch) -> None:
        pass

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        pass

    def after_reframe(self, fields: Fields) -> None:
        pass

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        self.carries.append(self.law.carry)
        self.accepted.append(accepted)


def test_a_refused_trial_gives_the_law_the_carry_it_started_from() -> None:
    """
    At ``finite_volume.cfl 10`` the face-flux step refuses trials of this box.

    A refused trial is the same step retried, which the law keys its next draw by: the
    carry it left behind (one step on) would make the retry raise 'state is for step n +
    1, not step n'. The carry after a refusal is the very object before the trial; after
    an acceptance it is a new one, a step on.
    """
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        (*BOXES["compressible"][1], law(1.0, 1.0e-4), "case.solver.cfl=10.0"),
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.forcing_term is not None
    recorder = CarryRecorder(solver.forcing_term)
    solver.observer = recorder
    with torch.no_grad(), solver_default_dtype(solver):
        out = solver(
            rest_box_fields(run_cfg, solver), pred_length=12, save_results=False
        )

    assert solver.rollout_stats.stop_reason == "completed"
    assert torch.isfinite(out.observables["velocity"]).all()
    assert not all(recorder.accepted)
    before: ForcingState | None = None
    steps_taken = 0
    for accepted, carry in zip(recorder.accepted, recorder.carries, strict=True):
        if accepted:
            steps_taken += 1
            assert carry is not None
            assert carry is not before
            assert int(carry["step"]) == steps_taken
        else:
            assert carry is before
        before = carry


@pytest.mark.parametrize("centering", ["midpoint", "trapezoid", "trapezoid_corrector"])
def test_a_centering_that_evaluates_the_law_twice_is_refused_for_a_stateful_law(
    centering: str,
) -> None:
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        (
            *BOXES["compressible"][1],
            "+case.physics.forcing_term={type: random_modes, seed: 3, "
            "correlation_time: 1.0, variance: 1.0e-6, maximum_mode: 2.0, "
            f"force_centering: {centering}}}",
        ),
    )

    with pytest.raises(
        NotImplementedError, match="advances its carry once per accepted"
    ):
        build_finite_volume(run_cfg)


@pytest.mark.parametrize("centering", ["explicit", "characteristic"])
def test_a_centering_that_evaluates_the_law_once_steps_a_stateful_law(
    centering: str,
) -> None:
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        (
            *BOXES["compressible"][1],
            "+case.physics.forcing_term={type: random_modes, seed: 3, "
            "correlation_time: 1.0, variance: 1.0e-6, maximum_mode: 2.0, "
            f"force_centering: {centering}}}",
        ),
    )
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        out = solver(initial_fields(run_cfg, solver), pred_length=3, save_results=False)

    assert finite_volume_solver(solver).rollout_stats.accepted_steps == 3
    assert torch.isfinite(out.observables["velocity"]).all()


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_resumed_random_modes_run_is_the_uninterrupted_one_bit_for_bit(
    tmp_path: Path, transport: str
) -> None:
    """The carry rides in the checkpoint: a resume that reopened it (or lost it) would
    draw other modes from the resumed step on."""
    case = "testing/finite_volume_2d_uniform"
    overrides = (
        "case.discretization.spatial.grid=[8,8]",
        "case.discretization.spatial.length=[0.5,0.5]",
        law(0.01, 4.0),
        "case.discretization.temporal.length=0.02",
        *TRANSPORTS[transport],
    )
    straight = written_rollout(
        case, *overrides, tmp_path=tmp_path / "straight", steps=400
    )
    interrupted_rollout(
        case, *overrides, tmp_path=tmp_path / "jobs", stop_at=2, steps=400
    )
    resumed = resumed_rollout(case, *overrides, tmp_path=tmp_path / "jobs", steps=400)

    with h5py.File(straight, "r") as a, h5py.File(resumed, "r") as b:
        velocity = a["observables/velocity"][...]
        assert velocity.shape[2] > 2
        assert np.abs(velocity).max() > 0.0
        for name in ("observables/velocity", "observables/density", "time/time"):
            np.testing.assert_array_equal(b[name][...], a[name][...])
