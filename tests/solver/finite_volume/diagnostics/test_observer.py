# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The per-step observer of the finite-volume solver
(`neurde/solver/finite_volume/diagnostics/observer.py`): the hooks fire in the order a trial runs,
each with the phase result it names, and installing an observer does not change the
run."""

from __future__ import annotations

from typing import Any

import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.solver.finite_volume.transport.dugks.face_pass import FacePassFluxResult
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume

RAW_SOD = "testing/finite_volume_raw_sod"
SMALL_SOD = "case.discretization.spatial.grid=[32]"


class Recorder:
    """An observer that keeps what it was told, in order."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def after_collide(self, fields: Fields, scratch: StepScratch) -> None:
        staged = (scratch.collided, scratch.prepared)
        self.events.append(("collide", [set(m or ()) for m in staged]))

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        self.events.append(("face_pass", (axis, result)))

    def after_reframe(self, fields: Fields) -> None:
        self.events.append(("reframe", fields))

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        self.events.append(("trial", (accepted, dt, failure)))

    def names(self) -> list[str]:
        return [name for name, _ in self.events]


def step(
    case: str, overrides: list[str], steps: int, observer: Recorder | None
) -> tuple[FiniteVolumeSolver, Fields]:
    """A fresh solver of *case* run for *steps* accepted steps with *observer*
    installed."""
    run_cfg = compose_case(case, overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    solver.observer = observer
    with torch.no_grad():
        final = solver(
            initial_fields(run_cfg, solver), pred_length=steps, save_results=False
        )
    return solver, final


def test_a_trial_calls_collide_then_each_face_pass_then_reframe_then_the_trial() -> (
    None
):
    recorder = Recorder()
    solver, _ = step(RAW_SOD, [SMALL_SOD], 2, recorder)

    assert solver.rollout_stats.accepted_steps == 2
    one_trial = ["collide", "face_pass", "reframe", "trial"]
    assert recorder.names() == one_trial * 2
    assert [payload[0] for name, payload in recorder.events if name == "trial"] == [
        True,
        True,
    ]


def test_the_face_pass_hook_is_called_once_per_spatial_axis_in_axis_order() -> None:
    recorder = Recorder()
    solver, _ = step(
        "sod/finite_volume_3d",
        ["case.discretization.spatial.grid=[16,4,4]"],
        1,
        recorder,
    )

    axes = [payload[0] for name, payload in recorder.events if name == "face_pass"]
    assert axes == list(range(solver.context.grid.D))
    assert recorder.names() == [
        "collide",
        *["face_pass"] * len(axes),
        "reframe",
        "trial",
    ]


def test_a_face_pass_hands_the_observer_its_result_with_a_finite_flux_per_population() -> (
    None
):
    recorder = Recorder()
    solver, _ = step(RAW_SOD, [SMALL_SOD], 1, recorder)

    results = [payload[1] for name, payload in recorder.events if name == "face_pass"]
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, FacePassFluxResult)
    labels = set(solver.physics.populations.labels)
    for flux in (result.flux0, result.flux1):
        assert set(flux) == labels
        assert all(torch.isfinite(value).all() for value in flux.values())


def test_the_collide_hook_sees_the_populations_collide_staged_and_the_trial_hook_the_step_size() -> (
    None
):
    recorder = Recorder()
    solver, _ = step(RAW_SOD, [SMALL_SOD], 1, recorder)

    collided, prepared = next(p for name, p in recorder.events if name == "collide")
    assert collided == prepared == set(solver.physics.populations.labels)
    accepted, dt, failure = next(p for name, p in recorder.events if name == "trial")
    assert accepted and dt > 0.0 and failure is None


def test_a_refused_trial_reaches_the_trial_hook_with_the_cell_it_failed_in() -> None:
    recorder = Recorder()
    solver, _ = step(
        RAW_SOD,
        [
            SMALL_SOD,
            "case.solver.cfl=8.0",
            "++case.solver.stabilizer_telemetry=true",
        ],
        3,
        recorder,
    )

    trials = [p for name, p in recorder.events if name == "trial"]
    refused = [p for p in trials if not p[0]]
    assert len(refused) == solver.rollout_stats.reject_count >= 1
    assert all(isinstance(failure, StepFailureSnapshot) for _, _, failure in refused)
    assert sum(accepted for accepted, _, _ in trials) == 3
    assert all(failure is None for accepted, _, failure in trials if accepted)


def test_a_run_with_an_observer_gives_the_fields_of_a_run_without_one_bit_for_bit() -> (
    None
):
    plain_solver, plain = step(RAW_SOD, [SMALL_SOD], 2, None)
    watched_solver, watched = step(RAW_SOD, [SMALL_SOD], 2, Recorder())

    assert plain_solver.observer is None
    for label in plain_solver.dist_labels:
        assert torch.equal(plain.dists.tensor(label), watched.dists.tensor(label))
    for name in ("density", "velocity", "temperature", "pressure", "time"):
        assert torch.equal(plain.observables[name], watched.observables[name])
