# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/rollout_telemetry.py`: what a rollout reports about itself.

The reject suffix, cadence and finish line are pure. Everything the loop prints and sends to
the tracker is read off a real short rollout of the simulate driver: its log through
``caplog`` and its tracker as `tests.support.externals.RecordingTracker`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from hypothesis import given
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.simulation.rollout_state import RolloutState
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.simulation.rollout_telemetry import (
    RolloutHeartbeatAnchors,
    estimate_rollout_eta_s,
    heartbeat_reject_suffix,
    log_rollout_finish_summary,
    log_rollout_physics_snapshot,
    maybe_emit_rollout_heartbeat,
    rollout_finish_summary,
    rollout_heartbeat_due,
)
from tests.support.assertions import log_messages
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import simulate, written_rollout
from tests.support.solvers import fresh_solver_for, rollout_clock
from tests.support.strategies import step_counts

LBM = ("testing/minimal_weakly", "case.discretization.spatial.grid=[4,4]")
FINITE_VOLUME = ("sod/default", "case.discretization.spatial.grid=[16]")
EVERY_TWO = "runtime_logging.every_n=2"


# ---- the reject suffix and the finish line -----------------------------------------------------


def test_a_clean_rollout_has_no_reject_suffix() -> None:
    stats = RolloutStatistics(accepted_steps=10, trial_attempts=10)

    assert heartbeat_reject_suffix(stats, RolloutHeartbeatAnchors(0.0, 0.0)) == ""


def test_the_suffix_shows_cumulative_rejects_and_those_since_the_last_heartbeat() -> (
    None
):
    stats = RolloutStatistics(accepted_steps=780, reject_count=12, trial_attempts=800)
    anchors = RolloutHeartbeatAnchors(0.0, 0.0, anchor_rejects=9)

    suffix = heartbeat_reject_suffix(stats, anchors)

    assert "rejects=12" in suffix
    assert "1.5%" in suffix
    assert "recent_rejects=3" in suffix


def test_a_clean_finish_summary_is_one_exact_line() -> None:
    stats = RolloutStatistics(accepted_steps=100, trial_attempts=100)

    assert (
        rollout_finish_summary(stats, stop_reason="completed")
        == "finished: 100 accepted, 100 trials, stop=completed"
    )


def test_a_finish_summary_with_rejects_gives_their_share_of_the_trials() -> None:
    stats = RolloutStatistics(accepted_steps=791, reject_count=12, trial_attempts=803)

    summary = rollout_finish_summary(stats, stop_reason="target_reached")

    assert "791 accepted" in summary
    assert "12 rejected (1.5%)" in summary
    assert "stop=target_reached" in summary


def test_the_finish_line_is_logged_with_the_rollout_tag(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    stats = RolloutStatistics(accepted_steps=3, trial_attempts=3)

    log_rollout_finish_summary(
        NeurdeProcessLog("tests.telemetry"), stats, stop_reason="completed"
    )

    assert log_messages(caplog) == [
        "[rollout] finished: 3 accepted, 3 trials, stop=completed"
    ]


def test_a_disabled_finish_summary_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")

    log_rollout_finish_summary(
        NeurdeProcessLog("tests.telemetry"),
        RolloutStatistics(),
        stop_reason="completed",
        enabled=False,
    )

    assert log_messages(caplog) == []


@pytest.mark.property
@given(
    every_n=step_counts(maximum=7),
    step=step_counts(minimum=0, maximum=60),
)
def test_a_heartbeat_is_due_on_every_nth_step_but_never_the_first(
    every_n: int, step: int
) -> None:
    due = rollout_heartbeat_due(step, io_progress_every_n=every_n)

    assert due == (step > 1 and step % every_n == 0)


# ---- the ETA ---------------------------------------------------------------------------


def test_eta_t_end_extrapolates_in_simulation_time() -> None:
    # sod-like: step 780, t=0.197, t_end=0.2, elapsed=72.6s
    eta = estimate_rollout_eta_s(
        elapsed_s=72.6,
        accepted_step=780,
        step_target=None,
        t_end_target=0.2,
        current_time=0.197247,
        s_per_step=0.08943,
        max_accepted_steps=200_000,
    )
    assert eta == pytest.approx(1.0, rel=0.05, abs=0.2)


def test_eta_t_end_respects_max_steps_cap_when_tighter() -> None:
    eta = estimate_rollout_eta_s(
        elapsed_s=100.0,
        accepted_step=199_990,
        step_target=None,
        t_end_target=10.0,
        current_time=1.0,
        s_per_step=1.0,
        max_accepted_steps=200_000,
    )
    assert eta == pytest.approx(10.0)


def test_eta_fixed_steps_uses_step_target() -> None:
    eta = estimate_rollout_eta_s(
        elapsed_s=50.0,
        accepted_step=50,
        step_target=100,
        t_end_target=None,
        current_time=0.0,
        s_per_step=0.5,
        max_accepted_steps=None,
    )
    assert eta == pytest.approx(25.0)


# ---- the snapshot lines ---------------------------------------------------------------


def test_the_snapshot_line_of_an_lbm_solver_is_step_time_and_bounds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    solver = fresh_solver_for(*LBM, logger=NeurdeProcessLog("tests.telemetry"))
    fields = Fields.build(
        catalog=None,
        dists={},
        mesoscopic={},
        observables={
            "density": torch.tensor([0.9, 1.1]),
            "temperature": torch.tensor([0.3]),
        },
    )
    caplog.clear()

    log_rollout_physics_snapshot(solver, accepted_step=7, t=3.5, fields=fields)

    first, second = log_messages(caplog)
    assert first.startswith("[lbm]") and "step=     7 t=3.500000" in first
    assert (
        "density=[0.9000,1.1000]" in second and "temperature=[0.3000,0.3000]" in second
    )


# ---- a real rollout reports ----------------------------------------------------------


def _simulate(case: tuple[str, str], *extra: str, tracker: RecordingTracker) -> None:
    simulate(compose_case(case[0], [case[1], EVERY_TWO, *extra]), tracker=tracker)


def test_a_fixed_step_rollout_logs_progress_the_snapshot_and_the_finish_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")

    _simulate(LBM, "case.discretization.temporal.grid=4", tracker=RecordingTracker())

    messages = log_messages(caplog)
    assert any("[rollout]" in m and "accepted step=2/4" in m for m in messages)
    assert any("[rollout]" in m and "accepted step=4/4" in m for m in messages)
    assert sum(m.startswith("[lbm]") and "step=" in m for m in messages) >= 2
    assert any("finished: 4 accepted, 4 trials, stop=completed" in m for m in messages)
    assert any("Rollout memory" in m for m in messages)


def test_a_rollout_that_saves_reports_where_its_wall_time_went(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    caplog.set_level("INFO")

    written_rollout(*LBM, EVERY_TWO, tmp_path=tmp_path, steps=3)

    messages = log_messages(caplog)
    assert any("Simulation step compute" in m for m in messages)
    assert any("I/O open/metadata (hdf5)" in m for m in messages)


def test_a_rollout_sends_its_perf_and_simulation_metrics_to_the_tracker() -> None:
    tracker = RecordingTracker()

    _simulate(LBM, "case.discretization.temporal.grid=4", tracker=tracker)

    heartbeats = [m for m in tracker.metrics if "sim/accepted_step" in m]
    assert [m["sim/accepted_step"] for m in heartbeats] == [2.0, 4.0]
    assert {"perf/ms_per_step", "perf/steps_per_s", "sim/t"} <= set(heartbeats[0])


def test_an_adaptive_rollout_shows_its_progress_toward_the_end_time_and_its_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    tracker = RecordingTracker()

    _simulate(FINITE_VOLUME, tracker=tracker)

    messages = log_messages(caplog)
    progress = [m for m in messages if "accepted step=" in m and "/0.200000" in m]
    assert progress and "%)" in progress[0]
    assert any(m.startswith("[finite_volume]") for m in messages)
    assert any("stop=target_reached" in m for m in messages)
    assert any(
        k.startswith("sim_stats/finite_volume.step/")
        for m in tracker.metrics
        for k in m
    )


def test_a_heartbeat_logs_tracks_and_moves_the_anchor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    solver = fresh_solver_for(*LBM, logger=NeurdeProcessLog("tests.telemetry"))
    tracker = RecordingTracker()
    solver.rollout_state = RolloutState.open(solver)
    solver.rollout_state.experiment_tracker = tracker
    anchors = RolloutHeartbeatAnchors(wall_t0=0.0, anchor_t=0.0)
    stats = RolloutStatistics(accepted_steps=2, reject_count=3, trial_attempts=5)
    fields = rollout_clock(solver, accepted_steps=2)

    emitted = maybe_emit_rollout_heartbeat(
        solver,
        fields=fields,
        stats=stats,
        anchors=anchors,
        accepted_step=2,
        step_target=4,
        t_end_target=None,
        runtime_log_enabled=True,
        io_progress_every_n=2,
    )

    assert emitted is True
    assert anchors.anchor_step == 2
    assert anchors.anchor_rejects == 3
    assert any("accepted step=2/4" in m for m in log_messages(caplog))
    assert tracker.metrics[-1]["sim/accepted_step"] == 2.0
