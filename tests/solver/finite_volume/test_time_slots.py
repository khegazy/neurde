# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the time-slot reservation of a finite-volume rollout in
:mod:`neurde.solver.finite_volume.rollout`."""

from __future__ import annotations

import math

from neurde.config.common.discretization import resolve_discretization
from neurde.config.components.io import IOConfig
from neurde.grid import TimeAxis
from neurde.io.gather.time_axis import project_record_length
from neurde.solver.finite_volume.rollout import (
    estimate_io_time_slots,
    resolve_io_time_slots,
)
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume


def test_finite_volume_resolve_io_time_slots_fixed_when_adaptive_off() -> None:
    """Without adaptive slots the reservation is the case's own ``temporal.grid``."""
    overrides = ("discretization.temporal.grid=42",)
    solver = finite_volume_solver(
        build_finite_volume(compose_case("sod/default", overrides))
    )
    time = time_of("sod/default", *overrides)

    assert (
        resolve_io_time_slots(solver, time, IOConfig(adaptive_time_slots=False)) == 42
    )


def rest_lattice_slots(solver: FiniteVolumeSolver, t_end: float) -> int:
    """
    The reservation the rest-lattice CFL bound gives: steps of ``cfl dx / (sqrt(3) c)``
    to reach *t_end*, with the profile's 1.25 safety factor and three spare slots.
    """
    dt_rest = (
        float(solver.step_policy.cfl)
        * min(solver.context.grid.spacings)
        / (float(solver.lattice.velocities.abs().max()) * math.sqrt(3.0))
    )
    return math.ceil(1.25 * t_end / dt_rest) + 3


def time_of(case: str, *overrides: str) -> TimeAxis:
    """The time axis a rollout reads its bound from: the run's own."""
    run_cfg = compose_case(case, overrides)
    return TimeAxis.from_config(
        resolve_discretization(run_cfg.simulation.discretization)
    )


def test_the_estimate_for_a_short_sod_run_stays_under_the_yaml_step_cap() -> None:
    overrides = (
        "discretization.spatial.grid=[32]",
        "discretization.temporal.length=0.05",
    )
    run_cfg = compose_case("sod/default", overrides)
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    time = time_of("sod/default", *overrides)

    estimate = estimate_io_time_slots(solver, time)

    assert 2 <= estimate < present(run_cfg.simulation.discretization.temporal.grid)


def test_the_sod_rest_bound_dominates_the_initial_condition() -> None:
    """Sod shock development needs the rest lattice bound, not the IC alone."""
    run_cfg = compose_case("sod/default")
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    time = time_of("sod/default")
    observables = initial_fields(run_cfg, solver).observables

    rest = estimate_io_time_slots(solver, time)
    with_ic = estimate_io_time_slots(solver, time, observables=observables)

    assert with_ic == rest == rest_lattice_slots(solver, present(time.duration))


def test_a_late_rmi_projection_outruns_the_initial_estimate() -> None:
    """The running minimum dt can imply more steps than the pre-rollout estimate."""
    run_cfg = compose_case("rmi_heavy_to_light/default")
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    time = time_of("rmi_heavy_to_light/default")
    t_end = time.duration
    assert t_end is not None
    accepted_step, current_time, min_dt = 6280, 0.159, 2.544529e-5

    projected = project_record_length(
        accepted_step=accepted_step,
        current_time=current_time,
        t_end=t_end,
        min_dt=min_dt,
    )

    assert projected >= accepted_step + (t_end - current_time) / min_dt
    assert projected > estimate_io_time_slots(solver, time)
