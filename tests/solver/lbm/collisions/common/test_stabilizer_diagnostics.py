# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the stabilizer reports about its own activity: ``lbm.stabilizer`` in the run's
statistics (the cadence log, the trackers, the rollout summary).
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, rollout_from_observables

CASE = "testing/minimal_compressible"


def test_the_piecewise_diagnostics_are_the_departure_its_scale_thresholds_on() -> None:
    """
    Four cells at ``eps`` 0, 0.005, 0.05 and 2 against the tolerances (0.01, 0.1, 1):

    the mean and maximum of ``eps``, half the cells above the first tolerance and a
    quarter above the last.
    """
    solver, _ = build_solver(compose_case(CASE))
    solver = lbm_solver(solver)
    fields = solver.make_fields(
        observables={
            "density": torch.ones(1, 1, 2, 2, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, 2, 2, dtype=torch.float64),
            "temperature": 0.2 * torch.ones(1, 1, 2, 2, dtype=torch.float64),
        },
        units="lattice",
    )
    fields.mesoscopic["stability_eps"] = torch.tensor(
        [[[[0.0, 0.005], [0.05, 2.0]]]], dtype=torch.float64
    )

    model = present(solver.collision).stabilizer
    assert isinstance(model, BaseStabilizer)
    sample = model.step_diagnostics(fields)

    assert sample is not None
    mean, peak, active, saturated = sample.values.tolist()
    assert mean == pytest.approx((0.0 + 0.005 + 0.05 + 2.0) / 4)
    assert (peak, active, saturated) == (2.0, 0.5, 0.25)


def run_and_capture(extra: list[str]) -> RecordingTracker:
    """A tracker that was sent the metrics of a short rollout of a density bump (a
    window at each cadence step, the run's summary at the end)."""
    run_cfg = compose_case(
        CASE,
        [
            "runtime_logging.every_n=10",
            "++case.discretization.temporal.grid=30",
            *extra,
        ],
    )
    solver, _ = build_solver(run_cfg)
    tracker = RecordingTracker()
    n = 48
    x = torch.arange(n, dtype=torch.float64)
    bump = torch.exp(-((x.view(n, 1) - 24) ** 2 + (x.view(1, n) - 24) ** 2) / 20.0)
    ones = torch.ones(1, 1, n, n, dtype=torch.float64)
    observables = {
        "density": ones * (1.0 + 0.3 * bump),
        "velocity": torch.zeros(1, 2, n, n, dtype=torch.float64),
        "temperature": 0.2 * ones,
    }
    rollout_from_observables(solver, observables, steps=30, experiment_tracker=tracker)
    return tracker


def test_a_run_reports_how_hard_its_stabilizer_worked() -> None:
    """A bump of 30 % at the cadence of ten steps: a window of the four numbers at each
    cadence step, and the run's average and maximum in the summary."""
    tracker = run_and_capture([])
    summary = tracker.run_scalars

    stabilizer = [m for m in tracker.metrics if "sim_stats/lbm.stabilizer/eps_max" in m]
    assert len(stabilizer) == 3
    assert all(m["sim_stats/lbm.stabilizer/eps_max"] > 0.0 for m in stabilizer)
    assert all(
        0.0 <= m["sim_stats/lbm.stabilizer/active_frac"] <= 1.0 for m in stabilizer
    )
    assert summary["sim_stats_summary/lbm.stabilizer/steps"] == 30.0
    assert (
        summary["sim_stats_summary/lbm.stabilizer/eps_max_max"]
        >= summary["sim_stats_summary/lbm.stabilizer/eps_max_avg"]
    )


def test_a_stabilizer_that_reports_nothing_adds_no_component() -> None:
    """The entropic one reports its Newton solve (``lbm.entropic``), not an ``eps``."""
    tracker = run_and_capture(
        [
            "++case.collision.stabilizer=null",
            "++case.collision.stabilizer={type: entropic, max_iterations: 50, input_dists: [F, Feq]}",
        ]
    )

    assert not any("lbm.stabilizer" in key for key in tracker.run_scalars)
    assert not any("lbm.stabilizer" in key for m in tracker.metrics for key in m)
    assert any("lbm.entropic" in key for key in tracker.run_scalars)


def test_a_negative_equilibrium_population_is_a_departure_not_a_quiet_cell() -> None:
    """``eps`` is the relative departure ``|F - Feq| / |Feq|``: a cell whose equilibrium has a
    negative population (a cold or fast gas on a shifted lattice, where positivity fails) was
    read through a negative denominator, so its ``eps`` came out below every tolerance and the
    stabilizer left the cell that most needed it on the plain collision."""
    solver, _ = build_solver(compose_case(CASE))
    solver = lbm_solver(solver)
    model = present(solver.collision).stabilizer
    assert isinstance(model, BaseStabilizer)
    q = solver.lattice.Q
    feq = torch.ones(1, q, 1, 1, dtype=torch.float64)
    feq[:, 1] = -0.5
    fields = solver.make_fields(
        observables={
            "density": torch.ones(1, 1, 1, 1, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, 1, 1, dtype=torch.float64),
            "temperature": 0.2 * torch.ones(1, 1, 1, 1, dtype=torch.float64),
        },
        units="lattice",
    )
    fields.dists["F"] = feq * 1.1
    fields.dists["Feq"] = feq
    fields.mesoscopic["time_scale"] = torch.ones(1, 1, 1, 1, dtype=torch.float64)

    model.stabilize(
        fields, features=None, mask=torch.ones(1, 1, 1, 1, dtype=torch.bool)
    )

    # every node, the negative one included, is 10 % from its equilibrium
    assert float(fields.mesoscopic["stability_eps"]) == pytest.approx(0.1)
