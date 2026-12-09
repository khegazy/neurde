# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The telemetry protocol of `FiniteVolumeSolver` (`neurde/solver/finite_volume/solver.py`): what a finite-volume solver +
Finite-volume run reports per accepted step, assembled from its `metrics` member
(`neurde/solver/finite_volume/diagnostics/step_metrics.py`, tested without a solver in
`test_step_metrics.py`).

The solver is the real Sod build of the suite; the step metrics are read through
`SimulationStatistics`' public views.
"""

from __future__ import annotations

from neurde.fields import Fields
from neurde.simulation.statistics import SimulationStatistics
from tests.support.finite_volume_solver import (
    finite_volume_solver,
)
from tests.support.solvers import fresh_solver_for

GRID = 32
SOD = ("sod/default", f"case.discretization.spatial.grid=[{GRID}]")


def test_recording_a_step_fills_the_simulation_statistics() -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD))
    solver.simulation_statistics = SimulationStatistics(log_every_n=20)

    solver.rollout_record_step_metrics(accepted_step=1, fields=Fields.empty())

    stats = solver.simulation_statistics
    assert "finite_volume.step" in stats.logged_components()
    metrics = stats.to_tracker_metrics()
    assert metrics["sim_stats/finite_volume.step/dt"] == solver.step_policy.trial_dt
    assert metrics["sim_stats/finite_volume.step/cfl"] == float(solver.step_policy.cfl)


def test_nothing_is_recorded_when_no_one_is_listening() -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD))
    solver.simulation_statistics = SimulationStatistics(log_every_n=0)

    solver.rollout_record_step_metrics(accepted_step=1, fields=Fields.empty())

    assert solver.simulation_statistics.logged_components() == []


def test_the_snapshot_suffix_gives_the_trial_step_and_the_courant_number() -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD))
    fields = Fields.build(catalog=None, dists={}, mesoscopic={}, observables={})

    suffix = solver.rollout_snapshot_suffix(accepted_step=10, t=0.01, fields=fields)

    assert suffix.startswith("dt=")
    assert " cfl=" in suffix


def test_sim_stats_telemetry_turns_the_stabilizer_diagnostics_on_and_stays_on() -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD))
    assert not solver.diagnostics.telemetry_enabled

    solver.metrics.enable_telemetry()
    solver.metrics.enable_telemetry()

    assert solver.diagnostics.telemetry_enabled
