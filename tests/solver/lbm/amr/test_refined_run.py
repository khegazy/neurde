# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A refined lattice Boltzmann run through the solver: the case's `refinement` block builds the
coarse level and the slab, and `BaseSolver.forward` steps them as one run.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from neurde.config.components.refinement import PatchConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.clock import start_clock
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.amr.hierarchy import LbmHierarchy
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.fields import initial_fields
from tests.support.lbm_amr import BOX, CASE, CELL, PATCH, STEP, overrides
from tests.support.rollout_files import simulate
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    recorded,
    startup_validation_report,
)

SLAB = "++case.refinement={lo: [8, 0], hi: [24, 32], ratio: 2}"
RUN = (*overrides((BOX, BOX), CELL, STEP), SLAB)
"""The coarse box with the middle half of it, spanning the second axis, refined by
two."""


def refined(*extra: str) -> tuple[NeurdeRunConfig, LBMSolver]:
    run_cfg = compose_case(CASE, (*RUN, *extra))
    solver = kinetic_solver_of(fresh_solver_for(CASE, *RUN, *extra))
    assert isinstance(solver, LBMSolver)
    return run_cfg, solver


def test_a_case_with_a_patch_is_built_with_the_slab_the_hierarchy_checks() -> None:
    _, solver = refined()

    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    assert hierarchy.patch == PATCH
    assert hierarchy.fine.context.grid.counts == PATCH.shape
    assert hierarchy.fine.refinement is None


def test_a_case_without_a_patch_is_one_grid() -> None:
    solver = kinetic_solver_of(
        fresh_solver_for(CASE, *overrides((BOX, BOX), CELL, STEP))
    )

    assert solver.refinement is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ("++case.refinement.hi=[24, 16]",),
            "slab that spans every axis but one",
        ),
        (
            ("++case.refinement={lo: [8, 8], hi: [24, 24], ratio: 2}",),
            "slab that spans every axis but one",
        ),
        (("++case.refinement.ratio=1",), "at least 2"),
        (("++case.refinement.hi=[24, 40]",), "beyond"),
        (("++domain_decomposition.enabled=true",), "domain_decomposition"),
    ],
    ids=[
        "partial-slab",
        "box",
        "ratio-one",
        "past-the-box",
        "decomposed",
    ],
)
def test_a_patch_the_lattice_cannot_step_is_refused_when_the_run_is_built(
    extra: tuple[str, ...], message: str
) -> None:
    with pytest.raises((ValueError, NotImplementedError), match=message):
        refined(*extra)


def run_for(solver: BaseSolver, run_cfg: NeurdeRunConfig, steps: int) -> Fields:
    with torch.no_grad():
        fields = initial_fields(run_cfg, solver)
        return solver(
            fields,
            pred_length=steps,
            save_results=False,
            record_forecast=True,
            record_observables=["density"],
        )


def hand_loop(
    solver: BaseSolver, run_cfg: NeurdeRunConfig, steps: int
) -> tuple[Fields, Fields]:
    """The levels of *solver* stepped by hand: the hierarchy on explicit carriers, with
    no rollout around it and the patch interpolated from the initial coarse state."""
    solver = kinetic_solver_of(solver)
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
        fine = hierarchy.initial_patch(coarse)
        for _ in range(steps):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
    return coarse, fine


def test_the_solver_steps_the_two_levels_as_the_hand_loop_does() -> None:
    """Both levels agree with the hierarchy stepped on explicit carriers to round-off: the
    rollout converts the coarse carrier at its entry and records it in the case's units,
    and the patch holds its own."""
    steps = 12
    run_cfg, solver = refined()
    other_run, other = refined()

    forecast = run_for(solver, run_cfg, steps)

    coarse, fine = hand_loop(other, other_run, steps)
    _, observables = recorded(forecast)
    expected = solver.value_in_case_units("density", coarse.observables["density"])
    torch.testing.assert_close(
        observables["density"][:, :, -1], expected, rtol=1e-12, atol=1e-12
    )
    refinement = solver.refinement
    assert isinstance(refinement, LbmHierarchy)
    patch = refinement.state.fields
    assert patch is not None
    torch.testing.assert_close(patch.dists["F"], fine.dists["F"], rtol=0.0, atol=1e-14)


def test_both_levels_are_in_the_solvers_units_while_the_run_steps() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    inside: list[tuple[bool, bool]] = []
    step = hierarchy.step

    def spy(
        coarse: Fields, fine: Fields, *, time_left: float | None
    ) -> tuple[Fields, Fields, bool]:
        inside.append(
            (
                hierarchy.coarse.context.in_solver_units,
                hierarchy.fine.context.in_solver_units,
            )
        )
        return step(coarse, fine, time_left=time_left)

    with mock.patch.object(hierarchy, "step", spy):
        run_for(solver, run_cfg, 3)

    assert inside == [(True, True)] * 3
    assert not hierarchy.coarse.context.in_solver_units
    assert not hierarchy.fine.context.in_solver_units


def test_a_coarse_time_step_the_run_does_not_state_is_refused() -> None:
    run_cfg, solver = refined()
    run_cfg.case.discretization.temporal.resolution = None
    assert isinstance(solver.refinement, LbmHierarchy)
    patch = solver.refinement.patch

    with pytest.raises(ValueError, match="time step stated"):
        solver.refined_run(run_cfg, patch)


LATTICE_RUN = (
    "++case.discretization.spatial={grid: [16, 16], resolution: 1.0}",
    "++case.discretization.temporal={grid: 20, resolution: 1.0}",
    "++case.physics.parameters.reynolds=100.0",
    "++case.refinement={lo: [4, 0], hi: [12, 16], ratio: 2}",
)


def test_a_lattice_run_steps_the_patch_in_its_own_lattice() -> None:
    """Under ``units: lattice`` both levels have a cell and a step of 1, and the patch's
    viscosity is still a ratio times the coarse one: the Reynolds length is counted in the
    patch's cells."""
    run_cfg = compose_case(CASE, LATTICE_RUN)
    solver = fresh_solver_for(CASE, *LATTICE_RUN)
    solver = kinetic_solver_of(solver)
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)

    fine_run = solver.refined_run(run_cfg, hierarchy.patch)

    assert fine_run.case.discretization.temporal.resolution == 1.0
    coarse_nu = hierarchy.coarse.physics.kinematic_viscosity_lattice
    fine_nu = hierarchy.fine.physics.kinematic_viscosity_lattice
    assert coarse_nu is not None and fine_nu is not None
    assert float(fine_nu) == pytest.approx(2 * float(coarse_nu), rel=1e-12)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
        patch = hierarchy.initial_patch(coarse)
        mass = hierarchy.composite_integral(
            coarse.dists["F"].sum(dim=1, keepdim=True),
            patch.dists["F"].sum(dim=1, keepdim=True),
        )
    # the composite weighs a fine cell by a ratio**dim-th of a coarse one
    assert float(mass) == pytest.approx(float(coarse.dists["F"].sum()), rel=1e-12)


def test_both_levels_of_a_refined_run_pass_the_startup_validation() -> None:
    run_cfg, solver = refined()
    assert solver.refinement is not None
    assert isinstance(solver.refinement, LbmHierarchy)
    fine = build_solver(solver.refined_run(run_cfg, solver.refinement.patch))[0]

    report = startup_validation_report(fine)

    assert report is not None
    assert {r.status for r in report.results} == {"PASS"}


def flops_of_run(run_cfg: NeurdeRunConfig) -> float:
    """The cumulative FLOPs the production driver reports to its tracker at the end of
    *run_cfg*."""
    tracker = RecordingTracker()

    simulate(run_cfg, tracker=tracker)

    return float(tracker.run_scalars["flops/cumulative"])


def test_the_run_counts_the_work_of_both_levels() -> None:
    """The collision costs the same per cell on every level: the run's FLOPs are the coarse
    cells' and, for each of the ``ratio`` steps of the patch, the padded patch's."""
    refined_flops = flops_of_run(compose_case(CASE, RUN))
    coarse_flops = flops_of_run(compose_case(CASE, overrides((BOX, BOX), CELL, STEP)))

    assert coarse_flops > 0
    per_cell = coarse_flops / (BOX * BOX)
    patch_cells = PATCH.shape[0] * PATCH.shape[1]
    expected = per_cell * (BOX * BOX + PATCH.ratio * patch_cells)
    assert refined_flops == pytest.approx(expected, rel=1e-9)


def test_a_checkpoint_carries_the_patch_and_what_its_solver_carries() -> None:
    _, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    carried = object()

    with mock.patch.object(
        hierarchy.fine, "stateful_components", return_value={"forcing_term": carried}
    ):
        states = solver.stateful_components()

    assert states["patch"] is hierarchy.state
    assert states["patch/forcing_term"] is carried


def test_the_patches_modules_report_their_statistics_beside_the_coarse_levels() -> None:
    _, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)

    owners = solver.statistics_owners()

    assert owners["solver"] is solver
    assert owners["patch/solver"] is hierarchy.fine
    assert owners["patch/collision"] is hierarchy.fine.collision
    assert owners["collision"] is solver.collision


def test_the_coarse_mass_of_a_refined_run_is_conserved() -> None:
    """The coarse cells under the patch hold the mean of the fine ones, so the coarse sum is
    the composite integral: the mass the run's conservation monitor tracks."""
    run_cfg, solver = refined()

    forecast = run_for(solver, run_cfg, 12)

    _, observables = recorded(forecast)
    mass = observables["density"].sum(dim=(-1, -2))
    assert float((mass - mass[..., :1]).abs().max()) < 1e-12 * float(
        mass[..., 0].abs().max()
    )


def test_a_resumed_patch_is_kept_and_a_fresh_one_is_seeded_from_the_coarse_level() -> (
    None
):
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
        loaded = hierarchy.initial_patch(coarse)

    hierarchy.state.fields = loaded
    hierarchy.seed(coarse, resume=True)
    assert hierarchy.state.fields is loaded

    with torch.no_grad():
        hierarchy.seed(coarse, resume=False)
    assert hierarchy.state.fields is not loaded
    torch.testing.assert_close(
        hierarchy.state.fields.dists["F"], loaded.dists["F"], rtol=0.0, atol=0.0
    )


def test_a_checkpoint_without_a_patch_cannot_resume_a_refined_run() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)

    with pytest.raises(ValueError, match="carries no patch"):
        hierarchy.seed(coarse, resume=True)


def test_a_trial_without_a_patch_is_an_error() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)

    with pytest.raises(RuntimeError, match="no carrier"):
        hierarchy.trial(coarse, time_left=None)


def test_the_patch_is_the_carrier_the_step_hands_back() -> None:
    """A refused step gives back copies of both levels, so what the next one steps is
    what this one returned, not the object it was given."""
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
        hierarchy.seed(coarse, resume=False)
    patch = hierarchy.state.fields
    assert patch is not None
    other = patch.clone()

    with mock.patch.object(hierarchy, "step", return_value=(coarse, other, False)):
        accepted, returned = hierarchy.trial(coarse, time_left=None)

    assert not accepted
    assert returned is coarse
    assert hierarchy.state.fields is other


def test_each_level_enters_and_leaves_the_solvers_units_with_the_run() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)

    with (
        mock.patch.object(
            hierarchy.fine,
            "enter_solver_units",
            wraps=hierarchy.fine.enter_solver_units,
        ) as entered,
        mock.patch.object(
            hierarchy.fine,
            "leave_solver_units",
            wraps=hierarchy.fine.leave_solver_units,
        ) as left,
    ):
        run_for(solver, run_cfg, 2)

    # a seed on its own enters and leaves too, so the count is the run's and the seed's
    assert entered.call_count == left.call_count >= 1


def test_a_physical_time_step_is_a_ratio_th_of_the_coarse_one() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)

    fine_run = solver.refined_run(run_cfg, hierarchy.patch)

    assert fine_run.case.discretization.temporal.resolution == pytest.approx(
        STEP / PATCH.ratio
    )


def test_a_patch_across_an_axis_the_coarse_level_does_not_wrap_is_refused() -> None:
    with pytest.raises(ValueError, match="does not wrap"):
        refined(
            "~case.boundary_conditions.Periodic",
            "++case.boundary_conditions.x={low: {type: neuman}, high: {type: neuman}}",
            "++case.boundary_conditions.y={low: {type: neuman}, high: {type: neuman}}",
        )


def test_the_patches_clock_is_the_coarse_levels_in_steps_a_ratio_th_as_long() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)

    forecast = run_for(solver, run_cfg, 5)

    patch = hierarchy.state.fields
    assert patch is not None
    assert int(patch.observables["time_index"]) == PATCH.ratio * int(
        forecast.observables["time_index"]
    )
    torch.testing.assert_close(
        patch.observables["time"], PATCH.ratio * forecast.observables["time"]
    )


def test_a_seeded_patch_starts_on_the_coarse_levels_clock() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
    start_clock(
        coarse.observables,
        index=7,
        dt=1.0,
        dtype=solver.numeric.dtype,
        device=solver.numeric.device,
    )

    hierarchy.seed(coarse, resume=False)

    patch = hierarchy.state.fields
    assert patch is not None
    assert int(patch.observables["time_index"]) == 7 * PATCH.ratio
    assert float(patch.observables["time"]) == 7.0 * PATCH.ratio
    assert patch.observables["dt"] == 1.0


def test_a_refused_step_leaves_the_patches_clock_where_it_was() -> None:
    run_cfg, solver = refined()
    hierarchy = solver.refinement
    assert isinstance(hierarchy, LbmHierarchy)
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
    start_clock(
        coarse.observables,
        index=3,
        dt=1.0,
        dtype=solver.numeric.dtype,
        device=solver.numeric.device,
    )
    hierarchy.seed(coarse, resume=False)
    patch = hierarchy.state.fields
    assert patch is not None
    before = int(patch.observables["time_index"])

    with mock.patch.object(hierarchy, "step", return_value=(coarse, patch, False)):
        accepted, _ = hierarchy.trial(coarse, time_left=None)

    assert not accepted
    assert int(patch.observables["time_index"]) == before


def test_a_box_is_refused_before_a_solver_is_built_for_it() -> None:
    _, solver = refined()

    with pytest.raises(NotImplementedError, match="slab"):
        solver.refinement_patch(
            PatchConfig(lo=[8, 8], hi=[24, 24], ratio=2), periodic_axes={0, 1}
        )
