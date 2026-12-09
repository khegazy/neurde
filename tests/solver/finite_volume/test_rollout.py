# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume rollout (`neurde/solver/finite_volume/rollout.py`): a bounded run takes as
many accepted steps as it was asked for, the clock accumulates over them, and a state no
step can be taken from stops the run and says why."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.io.rollout.read.series import load_observable_at_time_index
from neurde.simulation.clock import advance_clock
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.cases import compose_case, load_case_initialize
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import ensure_trial_clock, finite_volume_solver
from tests.support.solvers import build_finite_volume

RAW_SOD = "testing/finite_volume_raw_sod"
SMALL_SOD = "case.discretization.spatial.grid=[32]"


@pytest.mark.parametrize(
    "start",
    [initial_fields, lambda run_cfg, solver: uniform_fields(solver)],
    ids=("sod", "uniform"),
)
def test_a_raw_finite_volume_rollout_takes_the_accepted_steps_it_was_asked_for(
    start: Callable[[NeurdeRunConfig, BaseSolver], Fields],
) -> None:
    run_cfg = compose_case(RAW_SOD, ["case.discretization.spatial.grid=[64]"])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert type(solver) is FiniteVolumeSolver

    with torch.no_grad():
        solver(start(run_cfg, solver), pred_length=3, save_results=False)

    assert solver.rollout_stats.stop_reason == "completed"
    assert solver.rollout_stats.accepted_steps == 3


def test_a_3d_finite_volume_uniform_rollout_completes() -> None:
    run_cfg = compose_case("testing/finite_volume_3d_uniform")
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.context.grid.D == 3

    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=2, save_results=False)

    assert solver.rollout_stats.stop_reason == "completed"
    assert solver.rollout_stats.accepted_steps == 2


def test_a_3d_finite_volume_sod_rollout_completes() -> None:
    run_cfg = compose_case(
        "sod/finite_volume_3d", ["case.discretization.spatial.grid=[16,4,4]"]
    )
    solver = build_finite_volume(run_cfg)

    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=3, save_results=False)

    stats = finite_volume_solver(solver).rollout_stats
    assert stats.stop_reason == "completed"
    assert stats.accepted_steps == 3


def test_a_refused_trial_is_counted_and_the_rollout_still_completes() -> None:
    """The raw Sod IC at a CFL number past the stability limit refuses trials."""
    run_cfg = compose_case(RAW_SOD, [SMALL_SOD, "case.solver.cfl=8.0"])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)

    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=3, save_results=False)

    assert solver.rollout_stats.stop_reason == "completed"
    assert solver.rollout_stats.accepted_steps == 3
    assert solver.rollout_stats.reject_count >= 1
    assert solver.step_policy.cfl < solver.step_policy.cfl_base


# --------------------------------------------------------------------------- #
# The clock
# --------------------------------------------------------------------------- #


def test_a_fixed_step_rollout_accumulates_the_clock() -> None:
    run_cfg = compose_case("sod/default", ["case.discretization.spatial.grid=[64]"])
    solver = build_finite_volume(run_cfg)

    with torch.no_grad():
        out = solver(initial_fields(run_cfg, solver), pred_length=3, save_results=False)

    assert float(out.observables["time"]) > 1.5 * out.observables["dt"]
    assert out.observables["time_index"] == 3


def test_a_time_bounded_rollout_states_to_t_end() -> None:
    t_end = 0.01
    run_cfg = compose_case(
        "sod/default", [SMALL_SOD, f"case.discretization.temporal.length={t_end}"]
    )
    solver = build_finite_volume(run_cfg)

    with torch.no_grad():
        out = solver(
            initial_fields(run_cfg, solver), pred_length=None, save_results=False
        )

    stats = finite_volume_solver(solver).rollout_stats
    assert t_end <= float(out.observables["time"]) < 5 * t_end
    assert out.observables["time_index"] == stats.accepted_steps
    assert stats.accepted_steps >= 2
    assert float(out.observables["time"]) > 1.5 * out.observables["dt"]


def test_a_fixed_step_rollout_records_the_saved_cadence_frames(tmp_path: Path) -> None:
    """``io.save_every_n=2`` over 7 accepted steps records steps 1, 2, 4, 6 and 7."""
    run_cfg = compose_case(
        RAW_SOD,
        [
            "case.discretization.spatial.grid=[16]",
            "++io.async_writer=false",
            "++io.save_every_n=2",
            "++io.use_fill_value=true",
        ],
    )
    solver = build_finite_volume(run_cfg)
    path = tmp_path / "rollout.h5"

    with torch.no_grad():
        solver(
            initial_fields(run_cfg, solver),
            pred_length=7,
            save_results=True,
            save_dir=str(tmp_path),
            output_path=str(path),
        )

    recorded = {
        step
        for step in range(1, 8)
        if np.isfinite(load_observable_at_time_index(path, "density", step - 1)).all()
    }
    assert recorded == {1, 2, 4, 6, 7}


def test_a_rollout_with_no_file_keeps_the_forecast_in_memory_when_asked() -> None:
    """``record_forecast`` keeps one frame for each step, or for each step listed."""
    run_cfg = compose_case(RAW_SOD, ["case.discretization.spatial.grid=[16]"])
    solver = build_finite_volume(run_cfg)

    with torch.no_grad():
        every = forecast_on(
            solver(
                initial_fields(run_cfg, solver),
                pred_length=4,
                save_results=False,
                record_forecast=True,
            )
        )[1]
        listed = forecast_on(
            solver(
                initial_fields(run_cfg, solver),
                pred_length=4,
                save_results=False,
                record_forecast=True,
                record_forecast_steps=[2, 4],
            )
        )[1]
        last = forecast_on(
            solver(initial_fields(run_cfg, solver), pred_length=4, save_results=False)
        )[1]

    assert every["density"].shape == (1, 1, 4, 16)
    assert listed["density"].shape == (1, 1, 2, 16)
    assert listed["time_index"].flatten().tolist() == [2, 4]
    assert last["density"].shape == (1, 1, 16)


def test_a_finite_volume_run_writes_the_convective_clock_beside_the_physical_one(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case(
        RAW_SOD, ["case.discretization.spatial.grid=[16]", "++io.async_writer=false"]
    )
    solver = build_finite_volume(run_cfg)
    path = tmp_path / "rollout.h5"

    with torch.no_grad():
        solver(
            initial_fields(run_cfg, solver),
            pred_length=3,
            save_results=True,
            save_dir=str(tmp_path),
            output_path=str(path),
            record_observables=list(
                FiniteVolumeSolver.default_record_policy(solver.context).observables
            ),
        )

    with h5py.File(path) as handle:
        clock = {name: handle["time"][name][()] for name in handle["time"]}
    assert set(clock) == {"time", "time_convection", "time_index"}
    assert (clock["time_convection"] > 0).all()


# --------------------------------------------------------------------------- #
# A state no step can be taken from
# --------------------------------------------------------------------------- #


def test_a_rollout_stops_once_every_trial_in_a_row_is_refused() -> None:
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    solver.step_policy.cfl_min = 0.1 * solver.step_policy.cfl_base
    fields = initial_fields(run_cfg, solver)
    mid = solver.context.grid.counts[0] // 2
    fields.observables["temperature"][..., mid] = float("nan")

    with torch.no_grad():
        solver(fields, pred_length=20, save_results=False)

    stats = solver.rollout_stats
    assert stats.stop_reason == "solver_stopped:cfl_min"
    assert stats.accepted_steps < 20
    assert stats.reject_count == 4


def test_a_refused_trial_leaves_the_clock_at_the_last_accepted_step() -> None:
    """
    The carrier's ``dt`` is the accepted step; the abort is judged on the failed one.

    One accepted step, then a state every trial refuses. Each refusal halves the CFL
    number, so the refused trials shrink below the floor set here at three tenths of the
    accepted step.
    """
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    ensure_trial_clock(solver, fields)

    first = solver.step(fields)
    assert first.accepted
    accepted_dt = solver.step_policy.trial_dt
    advance_clock(first.fields.observables)
    time = first.fields.observables["time"].clone()
    mid = solver.context.grid.counts[0] // 2
    first.fields.dists["ft"][:, :, mid] = float("nan")
    solver.step_policy.min_dt = 0.3 * accepted_dt

    refused = solver.step(first.fields)

    assert not refused.accepted
    assert refused.stop_reason == "solver_stopped:min_dt"
    assert refused.dt == 0.0
    assert torch.equal(refused.fields.observables["time"], time)
    assert refused.fields.observables["dt"] == accepted_dt
    assert solver.step_policy.trial_dt < solver.step_policy.min_dt < accepted_dt


def _observable_only_start(run_cfg: NeurdeRunConfig, solver: BaseSolver) -> Fields:
    """The case's initial condition as its initializer hands it over: observables, no
    populations."""
    return load_case_initialize(run_cfg)(
        finite_volume_solver(solver), InitializeContext.from_run(run_cfg)
    ).fields


def test_a_rollout_seeds_an_observable_only_start_as_it_would_a_seeded_one() -> None:
    """The initializer gives the observables and the rollout the populations, so a rollout
    from the one is a rollout from the other."""
    overrides = [SMALL_SOD]
    steps = []
    for seed_first in (False, True):
        run_cfg = compose_case(RAW_SOD, overrides)
        solver = build_finite_volume(run_cfg)
        start = _observable_only_start(run_cfg, solver)
        assert not start.dists
        if seed_first:
            start = finite_volume_solver(solver).seed_populations_from_observables(
                start
            )
        with torch.no_grad():
            steps.append(solver(start, pred_length=2, save_results=False))

    observable_only, seeded = steps
    for label in ("ft", "gt"):
        assert torch.equal(observable_only.dists[label], seeded.dists[label])


def test_seeding_starts_a_fresh_run_and_a_resume_is_left_alone() -> None:
    run_cfg = compose_case(RAW_SOD, [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    start = _observable_only_start(run_cfg, solver)
    solver.force_applicator.unoffset = False

    resumed = solver.prepare_initial_state(start, resume=True)
    assert resumed is start
    assert not resumed.dists
    assert not solver.force_applicator.unoffset

    fresh = solver.prepare_initial_state(start, resume=False)
    assert {"ft", "gt", "feq", "geq"} <= set(fresh.dists)
    assert not solver.force_applicator.unoffset, "the consistent start holds its offset"

    solver.seed_populations_from_observables(
        _observable_only_start(run_cfg, solver), settle=False
    )
    assert solver.force_applicator.unoffset, "the equilibrium start has none"


def test_a_finite_volume_rollout_records_the_convective_clock_against_the_domain_length() -> (
    None
):
    """The crossing time is the domain's length over the reference speed, not its cell
    count: 64 cells over a length of 1."""
    run_cfg = compose_case(RAW_SOD, ["case.discretization.spatial.grid=[64]"])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    (length,) = solver.context.grid.lengths
    speed = solver.convection.convection_velocity_ref
    assert speed is not None
    crossing = length / speed
    reference = solver.convection_time_ref
    assert reference is not None
    assert float(reference) == pytest.approx(crossing)

    with torch.no_grad():
        forecast = solver(
            initial_fields(run_cfg, solver), pred_length=3, save_results=False
        )

    clock = {
        name: float(torch.as_tensor(forecast.observables[name]))
        for name in ("time", "time_convection")
    }
    assert clock["time_convection"] == pytest.approx(clock["time"] / crossing)
