# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`initial_state`: the state a rollout starts from, written as observables, for any
family."""

from __future__ import annotations

import pytest
import torch
from neurde.initialization.primitives import box_fractions, cells_from_middle
from neurde.initialization.state import initial_state
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.tensor import default_dtype
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.library_runs import STEPS, sod_observables, sod_tube, typed_sod_run
from tests.support.solvers import build_solver, fresh_solver_for


def test_a_finite_volume_state_is_painted_and_steps_with_nothing_else_done() -> None:
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)

    with torch.no_grad():
        stepped = solver(
            initial_state(solver, run_cfg, sod_observables),
            pred_length=STEPS,
            save_results=False,
        )

    density = stepped.observables["density"]
    assert stepped.observables["time_index"] == STEPS
    assert bool(torch.isfinite(density).all())
    assert float(density.min()) > 0.0


def test_the_domain_boundary_of_the_case_is_staged_on_the_solver() -> None:
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)
    solver = finite_volume_solver(solver)
    assert not solver.boundary.faces

    initial_state(solver, run_cfg, sod_observables)

    assert set(solver.boundary.faces) == {"x"}


def test_a_pressure_is_the_temperature_of_the_gas() -> None:
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)

    by_pressure = initial_state(solver, run_cfg, sod_observables).observables
    density, velocity, pressure = sod_tube(
        solver.context.grid.cell_centers(
            0, device=solver.numeric.device, dtype=solver.numeric.dtype
        )
    )
    r_specific = float(solver.physics.physics_parameters.R_specific)
    by_temperature = initial_state(
        solver,
        run_cfg,
        lambda _: {
            "density": density,
            "velocity": velocity,
            "temperature": pressure / (r_specific * density),
        },
    ).observables

    torch.testing.assert_close(
        by_pressure["temperature"], by_temperature["temperature"]
    )


def test_a_state_that_gives_both_a_pressure_and_a_temperature_is_refused() -> None:
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)

    with pytest.raises(ValueError, match="not both"):
        initial_state(
            solver,
            run_cfg,
            lambda x: {**sod_observables(x), "temperature": torch.ones_like(x)},
        )


def test_the_tensors_a_state_makes_are_in_the_precision_of_the_run() -> None:
    """A state that makes a tensor with no dtype (`torch.tensor`, `linspace`) gets the
    run's precision, not whatever the process default is, and the default is
    restored."""
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)
    seen: list[torch.dtype] = []

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        seen.append(torch.tensor(1.0).dtype)
        return sod_observables(x)

    with default_dtype(torch.float32):
        fields = initial_state(solver, run_cfg, observables)
        assert torch.get_default_dtype() == torch.float32

    assert seen == [torch.float64]
    assert fields.observables["density"].dtype == torch.float64


def test_a_lattice_state_is_the_one_the_case_paints() -> None:
    """The same function serves the LBM: the observables of the case's own initial state, as
    a state written here, are the carrier the case's `initialize` makes."""
    case = "testing/minimal"
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)

    painted = initial_state(
        solver,
        run_cfg,
        lambda x, y: {
            "density": torch.ones(x.numel(), y.numel()),
            "velocity": torch.zeros(x.numel(), y.numel(), 2),
            "temperature": torch.ones(x.numel(), y.numel()),
        },
    ).observables
    authored = initial_fields(run_cfg, solver).observables

    for name in ("density", "velocity", "temperature"):
        torch.testing.assert_close(painted[name], authored[name])


def test_a_lattice_state_steps() -> None:
    case = "testing/minimal"
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)
    cells = run_cfg.simulation.discretization.spatial.require_grid()

    with torch.no_grad():
        stepped = solver(
            initial_state(
                solver,
                run_cfg,
                lambda x, y: {
                    "density": 1.0 + 0.01 * torch.sin(x)[:, None] * torch.ones_like(y),
                    "velocity": torch.zeros(*cells, 2),
                    "temperature": torch.ones(*cells),
                },
            ),
            pred_length=3,
            save_results=False,
        )

    assert bool(torch.isfinite(stepped.observables["density"]).all())


def test_the_box_fractions_are_the_cell_centres_over_the_length_of_the_box() -> None:
    solver = kinetic_solver_of(fresh_solver_for("testing/finite_volume_2d_uniform"))
    grid = solver.context.grid
    centres = tuple(
        grid.cell_centers(
            axis, device=solver.numeric.device, dtype=solver.numeric.dtype
        )
        for axis in range(grid.D)
    )

    fractions = box_fractions(solver, *centres)

    for axis, (count, fraction) in enumerate(zip(grid.counts, fractions, strict=True)):
        along = fraction.movedim(axis, 0).reshape(count, -1)[:, 0]
        expected = (torch.arange(count, dtype=along.dtype) + 0.5) / count
        torch.testing.assert_close(along, expected, rtol=1e-14, atol=0.0)


def test_a_field_that_is_the_same_everywhere_may_be_a_plain_number() -> None:
    run_cfg = typed_sod_run()
    solver, _ = build_solver(run_cfg)

    state = initial_state(
        solver, run_cfg, lambda x: {"density": 2.0, "velocity": 0.0, "pressure": 1.0}
    ).observables

    assert state["density"].shape == state["velocity"][:, :1].shape
    assert bool((state["density"] == 2.0).all())
    assert bool((state["velocity"] == 0.0).all())


def test_the_distance_from_the_middle_of_the_box_is_in_cells_and_zero_across_it() -> (
    None
):
    solver = kinetic_solver_of(fresh_solver_for("testing/finite_volume_2d_uniform"))
    grid = solver.context.grid
    centres = tuple(
        grid.cell_centers(
            axis, device=solver.numeric.device, dtype=solver.numeric.dtype
        )
        for axis in range(grid.D)
    )

    offsets = cells_from_middle(solver, *centres)

    for axis, (count, offset) in enumerate(zip(grid.counts, offsets, strict=True)):
        along = offset.movedim(axis, 0).reshape(count, -1)[:, 0]
        torch.testing.assert_close(along, -along.flip(0), rtol=0.0, atol=1e-12)
        assert float(along[1] - along[0]) == pytest.approx(1.0)
