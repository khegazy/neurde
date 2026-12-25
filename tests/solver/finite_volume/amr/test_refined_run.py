# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A refined finite-volume run through the solver: the case's `refinement` block builds the coarse level
and the box patch, and `BaseSolver.forward` steps them as one run, retrying a refused step and
stopping at an end time as any run does.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from neurde.config.components.refinement import PatchConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.amr.hierarchy import FiniteVolumeHierarchy
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_amr import (
    BOX,
    CASE,
    GAS_CASE,
    PATCH,
    REYNOLDS_LENGTH,
    TRANSPORTS,
    smooth_state,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
    recorded,
    solver_default_dtype,
)

BOX_OF_CELLS = "++refinement={lo: [8, 8], hi: [24, 24], ratio: 2}"
"""The middle half of the periodic box, refined by two."""


def refined(*extra: str) -> tuple[NeurdeRunConfig, FiniteVolumeSolver]:
    run_cfg = compose_case(CASE, (BOX_OF_CELLS, *extra))
    return run_cfg, finite_volume_solver(build_finite_volume(run_cfg))


def hierarchy_of(solver: FiniteVolumeSolver) -> FiniteVolumeHierarchy:
    hierarchy = solver.refinement
    assert isinstance(hierarchy, FiniteVolumeHierarchy)
    return hierarchy


def run_for(solver: BaseSolver, run_cfg: NeurdeRunConfig, **control: object) -> Fields:
    with torch.no_grad():
        return solver(
            initial_fields(run_cfg, solver),
            save_results=False,
            record_observables=["density"],
            **control,  # type: ignore[arg-type]
        )


def test_a_case_with_a_patch_is_built_with_the_box_the_hierarchy_checks() -> None:
    _, solver = refined()

    hierarchy = hierarchy_of(solver)
    assert hierarchy.patch == PATCH
    assert hierarchy.fine.context.grid.counts == PATCH.shape
    assert hierarchy.fine.refinement is None


def test_a_case_without_a_patch_is_one_grid() -> None:
    solver = finite_volume_solver(fresh_solver_for(CASE))

    assert solver.refinement is None


def test_the_patches_padding_is_the_cells_a_face_reads_in_whole_coarse_cells() -> None:
    _, solver = refined()

    assert PATCH.ghost == -(-solver.transport.reach // PATCH.ratio) * PATCH.ratio


def test_the_patch_is_open_on_every_side() -> None:
    run_cfg, solver = refined()

    fine = solver.refined_run(run_cfg, hierarchy_of(solver).patch)

    assert fine.simulation.boundary_conditions.periodic_axes == ()
    assert fine.simulation.boundary_conditions.x is not None
    assert fine.simulation.boundary_conditions.y is not None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ("++refinement={lo: [0, 8], hi: [32, 24], ratio: 2}",),
            "not through axes",
        ),
        (
            ("++refinement={lo: [0, 8], hi: [24, 24], ratio: 2}",),
            "must lie inside",
        ),
        (("++refinement.hi=[24, 40]",), "beyond"),
        (("++domain_decomposition.enabled=true",), "domain_decomposition"),
    ],
    ids=["through", "against-the-edge", "past-the-box", "decomposed"],
)
def test_a_patch_the_finite_volume_step_cannot_carry_is_refused_when_the_run_is_built(
    extra: tuple[str, ...], message: str
) -> None:
    with pytest.raises((ValueError, NotImplementedError), match=message):
        refined(*extra)


def hand_loop(
    solver: BaseSolver, run_cfg: NeurdeRunConfig, steps: int
) -> tuple[Fields, Fields]:
    """The levels stepped on explicit carriers, with no rollout around them."""
    hierarchy = hierarchy_of(finite_volume_solver(solver))
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)
        fine = hierarchy.initial_patch(coarse)
        for _ in range(steps):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
    return coarse, fine


def test_the_solver_steps_the_two_levels_as_the_hand_loop_does() -> None:
    steps = 6
    run_cfg, solver = refined()
    other_run, other = refined()

    forecast = run_for(solver, run_cfg, pred_length=steps)

    coarse, fine = hand_loop(other, other_run, steps)
    _, observables = recorded(forecast)
    torch.testing.assert_close(
        observables["density"],
        solver.value_in_case_units("density", coarse.observables["density"]),
        rtol=1e-12,
        atol=1e-12,
    )
    hierarchy = hierarchy_of(solver)
    patch = hierarchy.state.fields
    assert patch is not None
    for label in hierarchy.labels:
        torch.testing.assert_close(
            patch.dists[label], fine.dists[label], rtol=0.0, atol=1e-12
        )
    assert float(forecast.observables["time"]) > 0.0


def test_a_run_bounded_by_an_end_time_ends_on_it() -> None:
    # not a multiple of the coarse step (0.15), so the last step has to be clipped
    t_end = 0.25
    overrides = (
        f"discretization.temporal.length={t_end}",
        "discretization.temporal.grid=200",
    )
    run_cfg, solver = refined(*overrides)

    out = run_for(solver, run_cfg, pred_length=None)

    plain_run = compose_case(CASE, overrides)
    plain = fresh_solver_for(CASE, *overrides)
    plain_out = run_for(plain, plain_run, pred_length=None)
    assert float(plain_out.observables["time"]) == pytest.approx(t_end, rel=1e-9)
    assert float(out.observables["time"]) == pytest.approx(t_end, rel=1e-9)


def test_a_refused_composite_step_is_retried_with_a_smaller_one() -> None:
    run_cfg, solver = refined()
    hierarchy = hierarchy_of(solver)
    cfl = hierarchy.fine.step_policy.cfl

    with mock.patch.object(
        hierarchy.fine.step_policy,
        "candidate_is_acceptable",
        side_effect=[False, True, True, True, True, True, True, True, True],
    ):
        run_for(solver, run_cfg, pred_length=2)

    assert solver.rollout_stats.accepted_steps == 2
    assert solver.rollout_stats.reject_count == 1
    assert hierarchy.fine.step_policy.cfl < cfl


def test_a_patch_that_cannot_be_stepped_ends_the_run() -> None:
    run_cfg, solver = refined()
    hierarchy = hierarchy_of(solver)

    with mock.patch.object(
        hierarchy.fine.step_policy, "candidate_is_acceptable", return_value=False
    ):
        run_for(solver, run_cfg, pred_length=5)

    assert solver.rollout_stats.stop_reason is not None
    assert solver.rollout_stats.stop_reason.startswith("solver_stopped:")
    assert solver.rollout_stats.accepted_steps == 0


def gas_run(transport: str) -> tuple[NeurdeRunConfig, FiniteVolumeSolver]:
    """The compressible gas, refined in the middle half of the box, on the *transport* of
    `TRANSPORTS`."""
    overrides = (
        *TRANSPORTS[transport],
        f"discretization.spatial.grid=[{BOX},{BOX}]",
        f"discretization.spatial.length=[{float(BOX)},{float(BOX)}]",
        BOX_OF_CELLS,
    )
    run_cfg = compose_case(GAS_CASE, overrides)
    solver = build_finite_volume(run_cfg)
    # the case's own initial state stages the domain boundary on the solver
    initial_fields(run_cfg, solver)
    return run_cfg, finite_volume_solver(solver)


@pytest.mark.parametrize("transport", ["dugks", "semi_lagrangian"])
def test_the_gas_steps_through_the_solver_as_the_hand_loop_does(
    transport: str,
) -> None:
    """Through the solver the levels' transfers and the flux register give the hand loop's
    state, and the coarse level near the patch is made of what the patch sent it."""
    steps = 4
    _, solver = gas_run(transport)
    _, other = gas_run(transport)

    with torch.no_grad(), solver_default_dtype(solver):
        forecast = solver(
            smooth_state(solver, (BOX, BOX), 1.0),
            pred_length=steps,
            save_results=False,
            record_observables=["density"],
        )
        hierarchy = hierarchy_of(other)
        coarse = smooth_state(other, (BOX, BOX), 1.0)
        fine = hierarchy.initial_patch(coarse)
        for _ in range(steps):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted

    _, observables = recorded(forecast)
    torch.testing.assert_close(
        observables["density"],
        other.value_in_case_units("density", coarse.observables["density"]),
        rtol=1e-12,
        atol=1e-12,
    )
    patch = hierarchy_of(solver).state.fields
    assert patch is not None
    torch.testing.assert_close(
        patch.observables["density"], fine.observables["density"], rtol=0.0, atol=1e-12
    )


def test_the_derived_patch_run_is_the_one_composed_by_hand() -> None:
    """The padded patch's cells and length, the coarse box's Reynolds length and an open
    boundary: what `tests.support.finite_volume_amr.levels` composes for its patch solver."""
    run_cfg, solver = refined()
    cell = 1.0 / PATCH.ratio
    by_hand = compose_case(
        CASE,
        (
            f"discretization.spatial.grid={list(PATCH.shape)}",
            f"discretization.spatial.length={[n * cell for n in PATCH.shape]}",
            REYNOLDS_LENGTH,
            "boundary_conditions=open_2d",
        ),
    )

    fine = solver.refined_run(run_cfg, PATCH)

    assert (
        fine.simulation.discretization.spatial
        == by_hand.simulation.discretization.spatial
    )
    assert fine.simulation.boundary_conditions == by_hand.simulation.boundary_conditions
    assert fine.simulation.physics == by_hand.simulation.physics
    assert fine.simulation.solver == by_hand.simulation.solver


def test_either_levels_policy_ends_the_run_and_both_say_why_a_step_was_refused() -> (
    None
):
    _, solver = refined()
    hierarchy = hierarchy_of(solver)
    coarse, fine = hierarchy.coarse.step_policy, hierarchy.fine.step_policy
    keep, stop = (False, None), (True, "solver_stopped:one_of_them")

    def answer(
        coarse_says: tuple[bool, str | None], fine_says: tuple[bool, str | None]
    ):
        with (
            mock.patch.object(coarse, "on_reject", return_value=coarse_says),
            mock.patch.object(fine, "on_reject", return_value=fine_says),
        ):
            return hierarchy.on_reject(consecutive_fails=2)

    assert answer(keep, keep) == (False, None)
    assert answer(stop, keep) == stop
    assert answer(keep, stop) == stop

    with (
        mock.patch.object(coarse, "log_reject") as coarse_log,
        mock.patch.object(fine, "log_reject") as fine_log,
    ):
        hierarchy.log_reject(t=0.5, accepted_steps=3, fail_index=2)
    for log in (coarse_log, fine_log):
        log.assert_called_once_with(t=0.5, accepted_steps=3, fail_index=2)


def test_the_patch_is_in_the_solvers_units_whatever_system_the_case_is_written_in() -> (
    None
):
    run_cfg, solver = refined("++units=none")
    with torch.no_grad():
        coarse = initial_fields(run_cfg, solver)

    patch = hierarchy_of(solver).initial_patch(coarse)

    assert set(patch.units.values()) == {"lattice"}


def test_the_patches_recorded_step_is_the_composite_step_not_its_own() -> None:
    run_cfg, solver = refined()

    forecast = run_for(solver, run_cfg, pred_length=3)

    patch = hierarchy_of(solver).state.fields
    assert patch is not None
    assert patch.observables["dt"] == forecast.observables["dt"]
    assert float(patch.observables["time"]) == pytest.approx(
        float(forecast.observables["time"])
    )


def test_a_patch_across_an_axis_is_refused_before_a_solver_is_built_for_it() -> None:
    _, solver = refined()

    with pytest.raises(NotImplementedError, match="not through axes"):
        solver.refinement_patch(
            PatchConfig(lo=[0, 8], hi=[32, 24], ratio=2), periodic_axes={0, 1}
        )
