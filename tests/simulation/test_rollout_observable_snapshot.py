# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/simulation/rollout_observable_snapshot.py`: the step/time + bounds console
lines."""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_observable_snapshot import (
    find_nonfinite_rollout_observables,
    format_observable_bounds,
    format_rollout_observable_snapshot_lines,
    rollout_snapshot_observable_keys,
)
from tests.support.fields import observable_fields
from tests.support.solvers import solver_for

LBM = ("testing/minimal", "case.discretization.spatial.grid=[4,4]")
FINITE_VOLUME = ("sod/default", "case.discretization.spatial.grid=[8]")


@pytest.mark.parametrize(
    ("case", "grid"), [LBM, FINITE_VOLUME], ids=["lbm", "finite_volume"]
)
def test_a_rollout_watches_the_observables_its_physics_is_built_on(
    case: str, grid: str
) -> None:
    solver = kinetic_solver_of(solver_for(case, grid))
    fields = observable_fields(
        density=torch.tensor([0.5, 1.0]),
        temperature=torch.tensor([0.2]),
        not_core=torch.tensor([9.0]),
    )

    assert rollout_snapshot_observable_keys(solver, fields) == [
        "density",
        "temperature",
    ]


def test_bounds_skip_observables_the_fields_do_not_hold() -> None:
    fields = observable_fields(density=torch.tensor([0.125, 1.0]))

    assert (
        format_observable_bounds(fields, ["density", "temperature"])
        == "density=[0.1250,1]"
    )


def test_bounds_count_the_nonfinite_cells() -> None:
    fields = observable_fields(density=torch.tensor([1.0, float("nan"), 2.0]))

    assert format_observable_bounds(fields, ["density"]) == "density=[1,2] bad=1/3"


def test_nonfinite_observables_are_reported_with_their_cell_counts() -> None:
    solver = kinetic_solver_of(solver_for(*LBM))
    fields = observable_fields(
        density=torch.tensor([1.0, float("nan"), 2.0]),
        temperature=torch.tensor([0.2, 0.3]),
    )

    assert find_nonfinite_rollout_observables(solver, fields) == [("density", 1, 3)]


def test_every_watched_observable_is_counted_in_one_pass() -> None:
    """Nan and inf both count, each observable keeps its own count, and an empty one is
    reported as it always was."""
    solver = kinetic_solver_of(solver_for(*LBM))
    fields = observable_fields(
        density=torch.tensor([1.0, float("inf"), float("nan"), 2.0, 3.0]),
        temperature=torch.tensor([0.2, 0.3]),
        velocity=torch.empty(0),
    )

    assert find_nonfinite_rollout_observables(solver, fields) == [
        ("density", 2, 5),
        ("velocity", 0, 0),
    ]
    assert (
        find_nonfinite_rollout_observables(
            solver, fields, observable_keys=["temperature"]
        )
        == []
    )


@pytest.mark.parametrize(
    ("case", "grid", "suffix", "head"),
    [
        (*LBM, "", "step=   700 t=0.177153"),
        (
            *FINITE_VOLUME,
            "dt=2.515e-04 cfl=0.2",
            "step=   700 t=0.177153 dt=2.515e-04 cfl=0.2",
        ),
    ],
    ids=["lbm", "finite_volume_with_suffix"],
)
def test_the_snapshot_is_a_step_line_then_the_observable_bounds(
    case: str, grid: str, suffix: str, head: str
) -> None:
    solver = kinetic_solver_of(solver_for(case, grid))
    fields = observable_fields(
        density=torch.tensor([0.125, 1.0]), temperature=torch.tensor([0.1067, 0.1713])
    )

    lines = format_rollout_observable_snapshot_lines(
        solver, accepted_step=700, t=0.177153, fields=fields, suffix=suffix
    )

    assert lines == [head, "density=[0.1250,1] temperature=[0.1067,0.1713]"]
