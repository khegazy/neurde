# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/rollout_state.py`: one rollout's reporting, and the clock its loop
advances.

The solvers are real ones of the suite's cases; the loop is the production accepted-
step loop run through the simulate driver.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pytest
import torch
from neurde.config.common.units import UnitsConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.exceptions import RolloutAbortedError
from neurde.simulation.flops import FlopCount, add_simulation_flops
from neurde.simulation.rollout_state import RolloutState
from neurde.simulation.statistics import SimulationStatistics, SolverStepStats
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from tests.support.assertions import extra, present
from tests.support.cases import (
    RADIUS_RAMP_IN_LENGTHS,
    SI_SCALED_CELL,
    SI_SCALED_STEP,
    UNIT_VARIANTS,
    compose_case,
)
from tests.support.externals import RecordingTracker, other_ranks_report
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import forcing_law_of, lbm_solver
from tests.support.rollout_files import simulate, written_rollout
from tests.support.solvers import (
    build_finite_volume,
    build_solver,
    fresh_solver_for,
    rollout_clock,
    solver_default_dtype,
)
from tests.support.unit_cases import reference_temperature_of

MAXENT = ("testing/control_steady_stop", "case.discretization.spatial.grid=[8,6]")
WORK = [
    ("stabilizer", "lbm.entropic", SolverStepStats(iter_mean=2.0, iter_p95=3.0)),
    ("equilibrium/G", "lbm.levermore", SolverStepStats(iter_mean=4.0, iter_p95=5.0)),
    ("equilibrium/F", "lbm.levermore_isothermal", SolverStepStats(iter_mean=1.0)),
]


def _shared_bag() -> SimulationStatistics:
    """What one injected bag held: the semantic spec the merge must reproduce."""
    bag = SimulationStatistics(log_every_n=2)
    for _, component, sample in WORK:
        bag.record(component, sample)
    return bag


def _run_with_own_bags() -> RolloutState:
    """A rollout of the real maxent solver whose reporting classes each hold a bag."""
    solver = fresh_solver_for(*MAXENT)
    run = RolloutState.open(solver)
    run.begin_simulation_statistics(log_every_n=2)
    solver = lbm_solver(solver)
    present(
        present(solver.collision).stabilizer
    ).simulation_statistics = SimulationStatistics(log_every_n=2)
    for equilibrium in solver.equilibria.values():
        equilibrium.simulation_statistics = SimulationStatistics(log_every_n=2)
    bags = run.stats_reporting_components()
    for owner, component, sample in WORK:
        bags[owner].record(component, sample)
    return run


def test_the_reporting_classes_are_named_by_what_reports() -> None:
    assert set(_run_with_own_bags().stats_reporting_components()) == {
        "solver",
        "stabilizer",
        "equilibrium/F",
        "equilibrium/G",
    }


def test_merging_the_component_bags_reproduces_the_shared_bag() -> None:
    """Metrics, tracker values, summaries and console lines: including which is
    `latest`."""
    merged = _run_with_own_bags().merged_step_stats()
    shared = _shared_bag()

    assert merged is not None
    assert merged.logged_components() == shared.logged_components()
    assert merged.to_tracker_metrics() == shared.to_tracker_metrics()
    assert merged.to_summary_dict() == shared.to_summary_dict()
    for component in shared.logged_components():
        assert merged.to_log_lines(component) == shared.to_log_lines(component)
        assert merged.format_summary_lines(component) == shared.format_summary_lines(
            component
        )


def test_the_cadence_is_the_runs_not_the_component_bags() -> None:
    run = _run_with_own_bags()
    merged = run.merged_step_stats()

    assert merged is not None
    assert run.stats_log_every_n == 2
    assert merged.log_every_n == 2


def test_a_solver_with_no_reporting_class_merges_to_nothing() -> None:
    run = RolloutState.open(fresh_solver_for("testing/finite_volume_raw_sod"))

    assert run.merged_step_stats() is None


# ---- the clock the loop advances ------------------------------------------------------


def test_the_loop_counts_accepted_steps_on_the_recorded_clock(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal_weakly",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=5,
    )

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["time/time_index"][:], np.arange(1, 6))
        np.testing.assert_allclose(f["time/time"][:], np.arange(1, 6))


def test_runtime_control_reads_its_track_at_each_accepted_step(tmp_path: Path) -> None:
    """The ramp ``0 -> 0.05`` over 40 accepted steps drives the inlet; the value applied
    at step ``n`` is on disk beside the fields it shaped."""
    path = written_rollout(
        "testing/control_inlet_ramp",
        "case.discretization.spatial.grid=[12,12]",
        tmp_path=tmp_path,
        steps=6,
    )

    with h5py.File(path, "r") as f:
        driven = f["boundary/x_low_velocity_x"][:]
        steps = f["time/time_index"][:]

    np.testing.assert_allclose(driven, 0.05 / 40 * steps)


@pytest.mark.parametrize("variant", ["lattice", "SI_scaled"])
def test_a_driven_face_is_recorded_in_the_units_its_track_was_written_in(
    variant: str, tmp_path: Path
) -> None:
    """
    The inlet ramp is authored in the case's units, so whatever system the case is in
    the recorded drive is the track's own value: the solver applied it converted and the
    carrier converted it back.

    (Applied unconverted it was recorded `factor` times too
    large in a scaled SI case.)
    """
    temperature = (
        (reference_temperature_of(0.2, length=SI_SCALED_CELL, time=SI_SCALED_STEP),)
        if variant == "SI_scaled"
        else ()
    )
    path = written_rollout(
        "testing/control_inlet_ramp",
        "case.discretization.spatial.grid=[12,12]",
        *UNIT_VARIANTS[variant],
        *temperature,
        tmp_path=tmp_path,
        steps=6,
    )

    with h5py.File(path, "r") as f:
        driven = f["boundary/x_low_velocity_x"][:]
        steps = f["time/time_index"][:]

    np.testing.assert_allclose(driven, 0.05 / 40 * steps)


def test_a_driven_radius_is_recorded_in_the_length_units_its_track_was_written_in(
    tmp_path: Path,
) -> None:
    """
    A cylinder authored and ramped in the case's length units (a scaled-SI cell is
    0.01) records the track's own value: the solver grew the cylinder in cells and the
    carrier measured it back in lengths.
    """
    path = written_rollout(
        "motion/cylinder_radius_ramp",
        *RADIUS_RAMP_IN_LENGTHS,
        tmp_path=tmp_path,
        steps=6,
    )

    with h5py.File(path, "r") as f:
        radius = f["obstacles/body_radius"][:]
        steps = f["time/time_index"][:]

    np.testing.assert_allclose(radius, 0.12 + 0.08 / 400 * steps, rtol=1e-12)


def test_a_driven_source_position_is_recorded_in_the_units_its_track_was_written_in(
    tmp_path: Path,
) -> None:
    """The glider's drift starts in the middle of cell (20, 44), which a cell of 0.01
    makes (0.205, 0.445) in the case's length units; the carrier holds it in cells and
    it is recorded in those lengths."""
    path = written_rollout(
        "testing/control_source_drive",
        *UNIT_VARIANTS["SI_scaled"],
        tmp_path=tmp_path,
        steps=6,
    )

    with h5py.File(path, "r") as f:
        x = f["forcing/glider_position_x"][:]
        y = f["forcing/glider_position_y"][:]

    np.testing.assert_allclose(x, 20.5 * SI_SCALED_CELL, rtol=1e-12)
    np.testing.assert_allclose(y, 44.5 * SI_SCALED_CELL, rtol=1e-12)


def test_runtime_control_drives_the_first_step_from_the_clock_it_starts_at() -> None:
    """
    Control runs after an accepted step, for the step after it, so the first step needs
    the tracks applied once before it: the case's own rate is `0.001`, the track's value
    at the start of the rollout is not.
    """
    solver = fresh_solver_for("testing/control_forcing_pulse")
    law = forcing_law_of(solver, LinearForcingTerm)
    assert float(present(law).rate) == 0.001
    track = present(
        compose_case("testing/control_forcing_pulse").runtime_control
    ).tracks["rate_pulse"]
    fields = rollout_clock(solver, accepted_steps=0)

    solver.start_runtime_control(fields)

    expected = extra(track, "height") * math.exp(
        -0.5 * (extra(track, "peak") / extra(track, "width")) ** 2
    )
    assert float(present(law).rate) == pytest.approx(expected)
    assert fields.forcing["rate"] == pytest.approx(expected)


def test_a_physical_time_track_and_an_accepted_step_track_drive_the_same_step(
    tmp_path: Path,
) -> None:
    """After step `n` control sets what step `n + 1` runs on, whichever clock the track
    reads; a physical-time track used to be handed the start of the step just finished
    and so ran one step behind a step-counted one."""
    rates = {}
    for clock in ("physical_time", "accepted_step"):
        path = written_rollout(
            "testing/control_forcing_pulse",
            "case.discretization.spatial.grid=[8,8]",
            f"++case.runtime_control.tracks.rate_pulse.time={clock}",
            tmp_path=tmp_path / clock,
            steps=8,
        )
        with h5py.File(path, "r") as f:
            rates[clock] = np.asarray(f["forcing/rate"])

    assert not np.allclose(rates["accepted_step"], rates["accepted_step"][0])
    np.testing.assert_allclose(rates["physical_time"], rates["accepted_step"])


def test_a_chained_rollout_normalizes_the_ibm_momentum_source() -> None:
    """
    A second ``solver.forward`` re-runs lattice normalization on ``observables``.

    Continuum IBM leaves a momentum source on `fields.forcing` after the first rollout;
    without unit registration that second normalize raises KeyError.
    """
    run_cfg = compose_case(
        "ibm/cylinder_stationary",
        [
            "runtime_logging.every_n=0",
            "case.discretization.spatial.grid=[32,32]",
            "case.obstacles.0.center={cell:[8,16]}",
            "case.obstacles.0.radius=4",
            "case.discretization.temporal.grid=4",
        ],
    )
    solver, discretization = build_solver(run_cfg)

    with solver_default_dtype(solver), torch.no_grad():
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields
        solver(fields, pred_length=4, save_results=False, record_forecast=False)
        assert solver.rollout_stats.stop_reason == "completed"
        assert "momentum_source" in fields.forcing
        solver(fields, pred_length=1, save_results=False, record_forecast=False)

    assert solver.rollout_stats.stop_reason == "completed"
    assert bool(torch.isfinite(fields.observables["density"]).all())


# ----------------------------- state checks ----------------------------------- #
# The acoustic physics' flow speed against the sound speed, read off every accepted
# step. The case's dipole (``sources.1``) is the one made strong: it drives a jet of
# about F / (rho omega), and its amplitude sets the speed the run reaches.

DRIVEN = "testing/control_source_drive"
DIPOLE_AMPLITUDE = "case.physics.forcing_term.sources.1.amplitude"


def _state_check_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "u_max" in r.getMessage()]


def _dipole_run(
    amplitude: float, mode: Literal["strict", "warn", "off"], *, steps: int
) -> NeurdeRunConfig:
    """The driven acoustic case with its dipole at *amplitude*, in validation *mode*."""
    run_cfg = compose_case(
        DRIVEN,
        [
            f"{DIPOLE_AMPLITUDE}={amplitude}",
            f"case.discretization.temporal.grid={steps}",
        ],
    )
    run_cfg.case.units = UnitsConfig(system="lattice", validation=mode)
    return run_cfg


def test_a_quiet_acoustic_flow_is_not_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")

    simulate(_dipole_run(0.02, "strict", steps=40))

    assert _state_check_messages(caplog) == []


def test_a_flow_past_the_accuracy_limit_is_reported_once_and_the_run_completes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The WARN is one line however many steps stay above it."""
    caplog.set_level("INFO")

    simulate(_dipole_run(0.05, "strict", steps=90))

    (message,) = _state_check_messages(caplog)
    assert "u_max WARN" in message and "FIX:" in message


def test_a_supersonic_flow_stops_a_strict_run_at_the_step_it_crosses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")

    with pytest.raises(RolloutAbortedError) as stopped:
        simulate(_dipole_run(0.5, "strict", steps=90))

    assert stopped.value.stop_reason == "solver_stopped:u_max"
    fail = [m for m in _state_check_messages(caplog) if "u_max FAIL" in m]
    assert len(fail) == 1 and "sound speed 0.577" in fail[0]
    assert f"step={stopped.value.accepted_steps}" in fail[0]


def test_a_warn_run_reports_the_supersonic_flow_and_leaves_stopping_to_the_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """As at startup, ``warn`` reports a FAIL and does not raise on it."""
    caplog.set_level("INFO")

    with pytest.raises(RolloutAbortedError) as stopped:
        simulate(_dipole_run(0.5, "warn", steps=90))

    assert stopped.value.stop_reason == "solver_stopped:nonfinite_observables"
    assert any("u_max FAIL" in m for m in _state_check_messages(caplog))


def test_an_off_run_does_not_check_the_flow(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")

    with pytest.raises(RolloutAbortedError):
        simulate(_dipole_run(0.5, "off", steps=90))

    assert _state_check_messages(caplog) == []


# ---- the run's numbers over every rank --------------------------------------------------


def test_one_rank_reduces_to_what_it_merged() -> None:
    run = _run_with_own_bags()

    reduced = run.reduced_step_stats()
    merged = run.merged_step_stats()

    assert reduced is not None and merged is not None
    assert reduced.to_summary_dict() == merged.to_summary_dict()
    assert run.flop_metrics(reduced) == {}, "no counting, no flops, on every rank"


def test_a_pull_reports_the_window_and_starts_it_over() -> None:
    """The cadence log's numbers: what the reporting classes counted since the last
    pull, the run's totals untouched."""
    run = _run_with_own_bags()
    bags = run.stats_reporting_components()

    first = run.pull_stats_window()

    assert first is not None
    assert first.to_tracker_metrics() == _shared_bag().to_tracker_metrics()

    quiet = run.pull_stats_window()
    assert quiet is not None
    assert quiet.logged_components() == [], "the first pull started the window over"
    assert quiet.to_summary_dict() == first.to_summary_dict(), "the run's totals stay"

    bags["stabilizer"].record("lbm.entropic", SolverStepStats(iter_mean=8.0))
    again = run.pull_stats_window()
    assert again is not None
    assert again.logged_components() == ["lbm.entropic"]
    assert again.to_tracker_metrics()["sim_stats/lbm.entropic/iter_mean"] == 8.0
    entropic = again.to_summary_dict()["lbm.entropic"]
    assert entropic["iter_mean_avg"] == pytest.approx((2.0 + 8.0) / 2)


def test_the_step_statistics_of_two_ranks_are_the_runs_not_one_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run_with_own_bags()
    local = run.merged_step_stats()
    assert local is not None
    other = SimulationStatistics(log_every_n=2)
    other.record("lbm.entropic", SolverStepStats(iter_mean=6.0, iter_max=9.0))
    other_ranks_report(monkeypatch, lambda _: [other])

    reduced = run.reduced_step_stats()

    assert reduced is not None
    entropic = reduced.to_summary_dict()["lbm.entropic"]
    assert entropic["iter_mean_avg"] == pytest.approx((2.0 + 6.0) / 2)
    assert entropic["iter_max"] == 9.0
    window = reduced.to_tracker_metrics()
    assert window["sim_stats/lbm.entropic/iter_mean"] == pytest.approx(4.0)
    assert window["sim_stats/lbm.entropic/iter_max"] == 9.0


def test_a_pull_reports_the_window_of_every_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run_with_own_bags()
    other = SimulationStatistics(log_every_n=2)
    other.record("lbm.entropic", SolverStepStats(iter_mean=6.0, iter_max=9.0))
    other_ranks_report(monkeypatch, lambda _: [other])

    pulled = run.pull_stats_window()

    assert pulled is not None
    window = pulled.to_tracker_metrics()
    assert window["sim_stats/lbm.entropic/iter_mean"] == pytest.approx(4.0)
    assert window["sim_stats/lbm.entropic/iter_max"] == 9.0


def test_the_flops_of_two_ranks_add(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = fresh_solver_for(*MAXENT)
    run = RolloutState.open(solver)
    run.begin_simulation_flops(enabled=True)
    run.note_flop_step()
    solver = kinetic_solver_of(solver)
    counted = 0
    for owner in solver.statistics_owners().values():
        owner.simulation_statistics = SimulationStatistics()
        add_simulation_flops(owner, "work", 100)
        counted += 100
    other = SimulationStatistics()
    other.record("flops.work", FlopCount(40))
    other_ranks_report(monkeypatch, lambda _: [other])

    reduced = run.flop_metrics(run.reduced_step_stats())

    assert reduced["flops/cumulative"] == counted + 40
    assert reduced["flops/components/work"] == counted + 40
    assert reduced["flops/steps_recorded"] == 1


def test_every_refused_trial_is_counted_in_the_rollout_statistics() -> None:
    """
    The loop notes each refusal as it happens, so the window and the run totals agree on
    them.

    Sod's tube at a CFL number of 2.5 is refused by the face-flux step without its
    realizability limiter (which keeps the cell that is refused in the set), twice in
    thirty steps; a run that refuses nothing reports zero, not nothing.
    """
    run_cfg = compose_case(
        "sod/default",
        [
            "case.discretization.spatial.grid=[64]",
            "case.solver.cfl=2.5",
            # the fifth-order default is not refused here: the paper's slope is
            "++case.solver.transport.reconstruction.scheme=van_leer",
        ],
    )
    solver = build_finite_volume(run_cfg)
    transport = finite_volume_solver(solver).transport
    assert isinstance(transport, DugksTransport)
    transport.limiter = None
    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=30, save_results=False)
    stats = finite_volume_solver(solver).rollout_stats

    assert stats.accepted_steps == 30
    assert stats.accepted_steps is not None
    assert stats.reject_count is not None and stats.reject_count >= 1
    assert stats.trial_attempts == stats.accepted_steps + stats.reject_count

    quiet_run = compose_case("sod/default")
    quiet = build_finite_volume(quiet_run)
    with torch.no_grad():
        quiet(initial_fields(quiet_run, quiet), pred_length=3, save_results=False)
    assert finite_volume_solver(quiet).rollout_stats.reject_count == 0


def test_a_tracked_run_reports_the_work_of_every_rank_at_its_heartbeats_and_its_end(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The heartbeat's `flops/*` and the end-of-rollout summaries come from the
    reduced numbers: with a second rank that did the same work, the totals double and
    the per-step means do not."""
    overrides = [
        "case.discretization.spatial.grid=[4,4]",
        "case.discretization.temporal.grid=4",
        "runtime_logging.every_n=2",
    ]

    def tracked() -> RecordingTracker:
        tracker = RecordingTracker()
        simulate(compose_case("testing/minimal_weakly", overrides), tracker=tracker)
        return tracker

    alone = tracked()
    other_ranks_report(monkeypatch, lambda value: [value])
    caplog.clear()
    doubled = tracked()
    assert "sample_count=128" in caplog.text, "the console summary too"

    def heartbeat_flops(tracker: RecordingTracker) -> list[float]:
        return [
            m["flops/cumulative"] for m in tracker.metrics if "flops/cumulative" in m
        ]

    assert heartbeat_flops(doubled) == [2 * flops for flops in heartbeat_flops(alone)]
    for key in ("flops/cumulative", "sim_stats_summary/lbm.entropic/sample_count"):
        assert doubled.run_scalars[key] == 2 * alone.run_scalars[key]
    for key in (
        "flops/per_accepted_step",
        "sim_stats_summary/lbm.entropic/iter_mean_avg",
        "sim_stats_summary/lbm.entropic/steps",
    ):
        expected = alone.run_scalars[key]
        factor = 2 if key == "flops/per_accepted_step" else 1
        assert doubled.run_scalars[key] == pytest.approx(factor * expected)


def test_the_cadence_log_reports_the_mean_of_each_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    With a log every step, each logged `dt` is that step's.

    With a log every four steps, each is the mean of the four since the last one (not
    the step it was logged on), and a second rank that took the same steps changes
    nothing.
    """

    def logged_dt(every_n: int) -> list[float]:
        overrides = [
            "case.discretization.spatial.grid=[32]",
            "case.discretization.temporal.length=0.0195",
            f"runtime_logging.every_n={every_n}",
        ]
        tracker = RecordingTracker()
        simulate(compose_case("sod/default", overrides), tracker=tracker)
        return [
            metrics["sim_stats/finite_volume.step/dt"]
            for metrics in tracker.metrics
            if "sim_stats/finite_volume.step/dt" in metrics
        ]

    per_step = logged_dt(1)
    assert len(per_step) == 8
    assert len(set(per_step)) > 1, "the last step is clipped to the end time"
    expected = [np.mean(per_step[:4]), np.mean(per_step[4:])]

    assert logged_dt(4) == pytest.approx(expected)
    other_ranks_report(monkeypatch, lambda value: [value])
    assert logged_dt(4) == pytest.approx(expected)
