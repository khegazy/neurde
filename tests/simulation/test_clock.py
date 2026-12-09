# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The clock is four entries on ``observables``, advanced by one rule.

``time += dt`` per accepted step, for every solver. Lattice Boltzmann's
``dt`` is the temporal resolution in lattice units -- exactly ``1.0`` whenever
the time scale is the resolution, which is every case today -- so eight steps
must give exactly ``8.0``, the value the goldens already pin.
"""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.clock import (
    UnsharedClockError,
    advance_clock,
    clock_in_case_units,
    ensure_clock,
    shared_step,
    start_clock,
    step_of,
    time_of,
    uniform_step,
)
from tests.support.assertions import narrow, present
from tests.support.solvers import fresh_solver_for, rollout_clock

F64 = torch.float64
CPU = torch.device("cpu")
STEPS = torch.tensor([3, 7, 5])


def test_eight_unit_steps_reach_exactly_eight() -> None:
    """The value every Lattice Boltzmann golden holds, reached by summation."""
    obs: dict = {}
    ensure_clock(obs, dt=1.0, dtype=F64, device=CPU)
    for _ in range(8):
        advance_clock(obs)
    assert narrow(obs["time"], torch.Tensor).item() == 8.0
    assert obs["time_index"] == 8


def test_the_step_is_a_float_and_the_index_an_int() -> None:
    """Neither is a tensor, so neither shows up where the goldens look."""
    obs: dict = {}
    ensure_clock(obs, dt=0.5, dtype=F64, device=CPU)
    advance_clock(obs)
    assert isinstance(obs["dt"], float)
    assert isinstance(obs["time_index"], int)
    assert isinstance(obs["time"], torch.Tensor)


def test_time_keeps_its_dtype_and_device() -> None:
    obs: dict = {}
    ensure_clock(obs, dt=0.25, dtype=torch.float32, device=CPU)
    advance_clock(obs)
    assert narrow(obs["time"], torch.Tensor).dtype == torch.float32
    assert obs["time"].device == CPU
    assert obs["time"].ndim == 0


def test_an_advance_does_not_move_a_snapshot() -> None:
    """A trial snapshot that held the old ``time`` must still hold it."""
    obs: dict = {}
    ensure_clock(obs, dt=1.0, dtype=F64, device=CPU)
    before = obs["time"]
    advance_clock(obs)
    assert before.item() == 0.0
    assert obs["time"] is not before


def test_a_resumed_clock_keeps_what_it_arrived_with() -> None:
    """``time`` and ``time_index`` are the previous run's; ``dt`` is this one's."""
    obs = {"time": torch.tensor(12.5, dtype=F64), "time_index": 25, "dt": 99.0}
    start = ensure_clock(obs, dt=0.5, dtype=F64, device=CPU)
    assert start == 25
    assert narrow(obs["time"], torch.Tensor).item() == 12.5
    assert obs["dt"] == 0.5


def test_a_fixed_step_clock_starts_where_the_index_says() -> None:
    obs: dict = {}
    start_clock(obs, index=4, dt=0.5, dtype=F64, device=CPU)
    assert obs["time_index"] == 4
    assert narrow(obs["time"], torch.Tensor).item() == 2.0


def test_a_fixed_step_clock_rebuilds_an_inherited_time() -> None:
    """A resumed ``time`` that went through the case's units need not be ``n * dt``."""
    obs = {"time": torch.tensor(3.0000000000000004, dtype=F64), "time_index": 3}
    start_clock(obs, index=3, dt=1.0, dtype=F64, device=CPU)
    assert narrow(obs["time"], torch.Tensor).item() == 3.0


def test_an_inherited_time_becomes_a_tensor_in_the_run_dtype() -> None:
    obs = {"time": 1.5, "time_index": 3}
    ensure_clock(obs, dt=0.5, dtype=torch.float32, device=CPU)
    assert isinstance(obs["time"], torch.Tensor)
    assert narrow(obs["time"], torch.Tensor).dtype == torch.float32
    assert narrow(obs["time"], torch.Tensor).item() == 1.5


def test_a_variable_step_sums() -> None:
    """A finite-volume run changes its step every accepted step."""
    obs: dict = {}
    start_clock(obs, index=0, dt=0.0, dtype=F64, device=CPU)
    for dt in (0.1, 0.05, 0.025):
        obs["dt"] = dt
        advance_clock(obs)
    assert narrow(obs["time"], torch.Tensor).item() == pytest.approx(0.175)
    assert step_of(obs) == 3


# ----------------- the clock an LBM rollout produces, end to end ------------- #
# ``time`` is PHYSICAL elapsed time: its lattice value is the accepted-step count, which
# the recorder multiplies by C_t. ``time_convection`` is DIMENSIONLESS, ``steps /
# convection_time_ref`` (docs/units/time-channels.qmd, "Time channels").


def test_a_rollout_writes_step_based_time_and_convective_crossings() -> None:
    solver = fresh_solver_for("testing/minimal_weakly")
    convection_time_ref = float(present(kinetic_solver_of(solver).convection_time_ref))

    observables = rollout_clock(solver, accepted_steps=7).observables

    assert observables["time_index"] == 7
    # The lattice step is exactly 1.0, so lattice time is the step count exactly; C_t
    # applies at recording time, which is what makes the "s" label truthful.
    assert float(observables["time"]) == 7.0
    assert float(observables["time_convection"]) == pytest.approx(
        7.0 / convection_time_ref
    )


def test_a_resumed_rollout_offsets_the_clock_by_its_start_index() -> None:
    solver = fresh_solver_for("testing/minimal_weakly")
    convection_time_ref = float(present(kinetic_solver_of(solver).convection_time_ref))

    observables = rollout_clock(solver, accepted_steps=3, start_index=10).observables

    assert observables["time_index"] == 13
    assert float(observables["time"]) == pytest.approx(13.0)
    assert float(observables["time_convection"]) == pytest.approx(
        13.0 / convection_time_ref
    )


def test_a_resumed_run_continues_the_index_and_the_sum() -> None:
    """Entry rebuilds ``time = index * dt``, and the next advance adds one step."""
    solver = fresh_solver_for("testing/minimal_weakly")
    first = rollout_clock(solver, accepted_steps=5)
    resumed = rollout_clock(
        solver, accepted_steps=0, start_index=first.observables["time_index"]
    )

    advance_clock(resumed.observables)

    assert resumed.observables["time_index"] == 6
    assert float(resumed.observables["time"]) == 6.0


def test_a_producer_without_a_convection_reference_emits_only_physical_time() -> None:
    """Producers with no convection reference (finite-volume solver, benchmarks) emit only the physical
    channel: the convective one is an optional capability."""
    solver = fresh_solver_for("testing/minimal_weakly")
    kinetic_solver_of(solver).convection.convection_time_ref = None

    observables = rollout_clock(solver, accepted_steps=4).observables

    assert "time_convection" not in observables
    assert float(observables["time"]) == pytest.approx(4.0)


def test_the_carrier_holds_lattice_time_and_the_case_units_convert_it() -> None:
    """The console, W&B ``sim/t`` and runtime control read the case's units: the
    carrier's lattice step count times the time scale."""
    solver = fresh_solver_for("testing/minimal_weakly")
    time_scale = float(present(kinetic_solver_of(solver).context.units["time"].factor))
    observables = rollout_clock(solver, accepted_steps=100).observables

    t, dt = clock_in_case_units(solver, observables)

    assert float(observables["time"]) == 100.0
    assert t == pytest.approx(100.0 * time_scale)
    assert dt == pytest.approx(time_scale)


# ---- samples that start at different steps -------------------------------------------


def test_samples_that_share_a_step_keep_the_scalar_clock() -> None:
    assert shared_step(torch.tensor([[4], [4], [4]])) == 4
    assert isinstance(shared_step(torch.tensor([[4], [4]])), int)


def test_samples_at_different_steps_keep_one_step_each() -> None:
    steps = shared_step(torch.tensor([[3], [7], [5]]))

    assert isinstance(steps, torch.Tensor)
    assert steps.tolist() == [3, 7, 5]


def test_a_per_sample_clock_starts_and_advances_each_sample_by_the_same_step() -> None:
    obs: dict = {}
    start_clock(obs, index=STEPS, dt=0.5, dtype=F64, device=CPU)

    assert obs["time"].tolist() == [1.5, 3.5, 2.5]
    advance_clock(obs)
    advance_clock(obs)

    assert obs["time_index"].tolist() == [5, 9, 7]
    assert obs["time"].tolist() == [2.5, 4.5, 3.5]
    assert narrow(obs["time"], torch.Tensor).dtype == F64


def test_what_reports_the_clock_reads_the_latest_sample() -> None:
    obs: dict = {}
    start_clock(obs, index=STEPS, dt=0.5, dtype=F64, device=CPU)

    assert time_of(obs) == 3.5


def test_what_acts_on_the_clock_refuses_samples_that_differ() -> None:
    with pytest.raises(UnsharedClockError, match=r"different steps.*\[3, 7, 5\]"):
        uniform_step(STEPS)
    obs: dict = {}
    start_clock(obs, index=STEPS, dt=1.0, dtype=F64, device=CPU)
    with pytest.raises(UnsharedClockError):
        step_of(obs)
    assert uniform_step(torch.tensor([6, 6])) == 6
