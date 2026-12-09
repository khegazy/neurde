# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The carrier that a rollout returns, and what a second rollout does with it.

`BaseSolver.forward` promises that stepping the returned carrier again continues the
clock. The promise holds for every solver family, and it holds until a caller asks for
the in-memory forecast (``record_forecast=True``), which replaces the state on the
carrier with the recorded frames.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_control import RolloutControl
from neurde.solver.base import BaseSolver
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, solver_default_dtype

# One case of each family: a periodic weakly compressible lattice, and a finite-volume box.
CASES = [
    pytest.param(("testing/minimal_weakly",), id="lbm"),
    pytest.param(("testing/finite_volume_2d_uniform",), id="finite_volume"),
]
CALLS = 3


def _carrier(case: tuple[str, ...]) -> tuple[BaseSolver, Fields]:
    run_cfg = compose_case(case[0], ["runtime_logging.every_n=0"])
    solver, discretization = build_solver(run_cfg)
    with solver_default_dtype(solver):
        fields = run_initialize(
            kinetic_solver_of(solver), run_cfg, discretization
        ).fields
    return solver, fields


def _shapes(fields: Fields) -> dict[str, tuple[int, ...]]:
    return {
        **{key: tuple(value.shape) for key, value in fields.dists.items()},
        **{
            key: tuple(value.shape)
            for key, value in fields.observables.items()
            if isinstance(value, torch.Tensor)
        },
    }


@pytest.mark.parametrize("case", CASES)
def test_the_returned_carrier_steps_again_and_continues_the_clock(
    case: tuple[str, ...],
) -> None:
    """Three calls of one step: the shapes stay, and the clock reads 1, 2 and 3."""
    solver, fields = _carrier(case)
    shapes: dict[str, tuple[int, ...]] | None = None
    steps: list[int] = []
    with solver_default_dtype(solver), torch.no_grad():
        for _ in range(CALLS):
            fields = solver(fields, pred_length=1, save_results=False)
            now = _shapes(fields)
            shapes = now if shapes is None else shapes
            assert now == shapes
            steps.append(
                int(torch.as_tensor(fields.observables["time_index"]).reshape(-1)[0])
            )
    assert steps == [1, 2, 3]


def test_the_state_of_the_returned_carrier_has_the_grid_and_no_time_axis() -> None:
    """The density of a 1-step call is `[B, 1, *grid]`, as the painted state was."""
    solver, fields = _carrier(("testing/minimal_weakly",))
    painted = tuple(fields.observables["density"].shape)
    with solver_default_dtype(solver), torch.no_grad():
        stepped = solver(fields, pred_length=2, save_results=False)
    assert tuple(stepped.observables["density"].shape) == painted


def test_a_forecast_request_leaves_the_recorded_frames_on_the_carrier() -> None:
    """With ``record_forecast=True`` the density has one frame for each recorded
    step."""
    solver, fields = _carrier(("testing/minimal_weakly",))
    painted = tuple(fields.observables["density"].shape)
    steps = 3
    with solver_default_dtype(solver), torch.no_grad():
        forecast = solver(
            fields, pred_length=steps, save_results=False, record_forecast=True
        )
    density = forecast.observables["density"]
    assert tuple(density.shape) == (*painted[:2], steps, *painted[2:])
    assert tuple(forecast.observables["time_index"].shape) == (painted[0], 1, steps)


def test_steps_of_a_forecast_need_the_forecast() -> None:
    """Steps to record with no forecast to keep would record nothing, so they refuse."""
    with pytest.raises(ValueError, match="record_forecast"):
        RolloutControl.from_forward_kwargs(pred_length=4, record_forecast_steps=[2, 4])
    control = RolloutControl.from_forward_kwargs(
        pred_length=4, record_forecast=True, record_forecast_steps=[2, 4]
    )
    assert control.record_forecast_steps == [2, 4]
