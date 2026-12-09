# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The step metrics of a finite-volume run (`neurde/solver/finite_volume/diagnostics/step_metrics.py`): the
step controls and the telemetry switch.

The member is built here from the objects it reads -- the stabilizer diagnostics and a
time-stepping policy's `trial_dt` / `cfl` -- with no solver: that it can be is the
point of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
from neurde.solver.finite_volume.diagnostics.step_metrics import StepMetrics
from neurde.solver.finite_volume.timestepping.policy import FiniteVolumeTimeStepping


@dataclass
class _Policy:
    """The two numbers the metrics read off the time-stepping policy."""

    trial_dt: float = 0.0
    cfl: float = 0.0


def _metrics(
    *, telemetry: bool, policy: _Policy | None = None
) -> tuple[StepMetrics, StabilizerDiagnostics]:
    diagnostics = StabilizerDiagnostics()
    diagnostics.reset_for_run(telemetry_enabled=telemetry)
    metrics = StepMetrics(
        diagnostics=diagnostics,
        step_policy=cast("FiniteVolumeTimeStepping", policy or _Policy()),
    )
    return metrics, diagnostics


def test_enabling_the_telemetry_turns_the_diagnostics_on_and_stays_on() -> None:
    metrics, diagnostics = _metrics(telemetry=False)

    metrics.enable_telemetry()
    metrics.enable_telemetry()

    assert diagnostics.telemetry_enabled


def test_the_step_metrics_carry_the_trial_dt_and_cfl_the_policy_holds_now() -> None:
    policy = _Policy(trial_dt=2.5e-3, cfl=0.4)
    metrics, _ = _metrics(telemetry=False, policy=policy)

    first = metrics.finite_volume_step()
    policy.trial_dt = 1.0e-3
    policy.cfl = 0.2
    second = metrics.finite_volume_step()

    assert (first.dt, first.cfl) == (2.5e-3, 0.4)
    assert (second.dt, second.cfl) == pytest.approx((1.0e-3, 0.2))
