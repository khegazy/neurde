# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A coarse level with a refined patch (`neurde/solver/finite_volume/amr/hierarchy.py`)."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from neurde.grid.patch import Patch
from neurde.grid.transfer import restrict
from neurde.solver.finite_volume.amr.hierarchy import CoarseState, FiniteVolumeHierarchy
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_amr import (
    CASE,
    PATCH,
    RESOLVED_STEPS,
    STEPS,
    composite_totals,
    levels,
    run_patch,
    trial_at,
    trial_in,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for


def test_the_ghost_cells_take_the_coarse_levels_populations_and_the_interior_stays() -> (
    None
):
    built = levels()
    hierarchy = built.hierarchy
    fine = hierarchy.initial_patch(built.coarse_fields)
    interior = (
        slice(None),
        slice(None),
        *(slice(PATCH.ghost, PATCH.ghost + n) for n in PATCH.interior),
    )
    kept = {label: fine.dists[label][interior].clone() for label in hierarchy.labels}
    coarse = built.coarse_fields.clone()
    for label in hierarchy.labels:
        coarse.dists[label] = 1.01 * coarse.dists[label]

    state = hierarchy.coarse_state(coarse)
    hierarchy.fill_ghosts(fine, state, coarse_dt=0.1, fine_dt=0.1)

    for label, expected in hierarchy.prolonged(state).items():
        ring = torch.ones_like(expected, dtype=torch.bool)
        ring[interior] = False
        torch.testing.assert_close(fine.dists[label][ring], expected[ring])
        torch.testing.assert_close(fine.dists[label][interior], kept[label])
    density = fine.dists[hierarchy.labels[0]].sum(dim=1, keepdim=True)
    torch.testing.assert_close(fine.observables["density"], density)


def test_the_coarse_state_between_two_times_is_linear_in_the_coordinates() -> None:
    one = CoarseState({"F": torch.full((1, 2, 3), 1.0)})
    two = CoarseState({"F": torch.full((1, 2, 3), 5.0)})

    assert torch.equal(one.between(two, 0.0).coordinates["F"], one.coordinates["F"])
    assert torch.equal(one.between(two, 1.0).coordinates["F"], two.coordinates["F"])
    middle = one.between(two, 0.25)
    assert torch.equal(middle.coordinates["F"], torch.full((1, 2, 3), 2.0))


def test_a_step_is_one_coarse_step_and_ratio_patch_steps_each_from_ghost_cells_of_its_time() -> (
    None
):
    """
    The patch steps ``ratio`` times a ``ratio``-th of the coarse step, and fills its
    ghost cells before each from the coarse level at the start of that step,
    interpolated in time:

    the first is the coarse level's state before its step, the later ones are not.
    """
    built = levels()
    hierarchy = built.hierarchy
    coarse = built.coarse_fields
    fine = hierarchy.initial_patch(coarse)
    steps: list[float] = []
    states_of_coarse = []
    trial = built.fine.trial
    coarse_state = hierarchy.coarse_state

    def recorded(fields):  # noqa: ANN001, ANN202 - spies on the hierarchy's own method
        state = coarse_state(fields)
        states_of_coarse.append(
            CoarseState(
                {label: value.clone() for label, value in state.coordinates.items()}
            )
        )
        return state

    def counted(fields):  # noqa: ANN001, ANN202 - spies on the solver's own method
        result = trial(fields)
        steps.append(built.fine.step_policy.trial_dt)
        return result

    with (
        mock.patch.object(
            hierarchy, "fill_ghosts", wraps=hierarchy.fill_ghosts
        ) as filled,
        mock.patch.object(built.fine, "trial", side_effect=counted),
        mock.patch.object(hierarchy, "coarse_state", side_effect=recorded),
    ):
        coarse, fine, accepted = hierarchy.step(coarse, fine)

    assert accepted
    before, after = states_of_coarse
    states = [call.args[1] for call in filled.call_args_list]
    assert len(states) == PATCH.ratio == len(steps)
    for index, state in enumerate(states):
        expected = before.between(after, index / PATCH.ratio)
        for label in hierarchy.labels:
            torch.testing.assert_close(
                state.coordinates[label], expected.coordinates[label]
            )
    assert not torch.equal(
        states[1].coordinates[hierarchy.labels[0]],
        states[0].coordinates[hierarchy.labels[0]],
    )
    assert steps == pytest.approx(
        [float(coarse.observables["dt"]) / PATCH.ratio] * PATCH.ratio
    )
    assert len(hierarchy.register.fine[0]) == PATCH.ratio


def test_a_patch_whose_cfl_step_shrinks_takes_more_and_unequal_steps_that_still_add_up() -> (
    None
):
    """The patch steps until it has covered the coarse step: when its CFL condition asks for
    less midway, the remainder is divided into the fewest equal steps it allows, and what is
    left of the box (mass and momentum, with the register's weights the lengths of those steps)
    does not move."""
    built = levels()
    hierarchy = built.hierarchy
    coarse = built.coarse_fields
    fine = hierarchy.initial_patch(coarse)
    start = composite_totals(built, coarse, fine)
    compute_dt = built.fine.step_policy.compute_dt
    calls: list[None] = []

    def shrinking(*, observables):  # noqa: ANN001, ANN202 - spies on the policy's own method
        calls.append(None)
        return compute_dt(observables=observables) * (1.0 if len(calls) <= 3 else 0.7)

    lengths: list[float] = []
    trial = built.fine.trial

    def counted(fields):  # noqa: ANN001, ANN202 - spies on the solver's own method
        result = trial(fields)
        lengths.append(float(result[1].observables["dt"]))
        return result

    with (
        mock.patch.object(built.fine.step_policy, "compute_dt", side_effect=shrinking),
        mock.patch.object(built.fine, "trial", side_effect=counted),
    ):
        coarse, fine, accepted = hierarchy.step(coarse, fine)

    assert accepted
    assert len(lengths) == 3
    assert lengths[1] == pytest.approx(lengths[2])
    assert lengths[0] == pytest.approx(2.0 * lengths[1])
    assert sum(lengths) == pytest.approx(float(coarse.observables["dt"]), rel=1e-12)
    end = composite_totals(built, coarse, fine)
    assert float(end[0] - start[0]) == pytest.approx(0.0, abs=1e-12 * float(start[0]))
    torch.testing.assert_close(end[1], start[1], rtol=0.0, atol=1e-12)


def test_when_the_coarse_level_is_the_one_limiting_the_patch_covers_its_shorter_step() -> (
    None
):
    """
    The coarse step is the smaller of the two CFL steps, the patch's scaled by the
    ratio:

    with the coarse level asking for half, the patch has half the time to cover, in one
    step.
    """
    built = levels()
    hierarchy = built.hierarchy
    coarse = built.coarse_fields
    fine = hierarchy.initial_patch(coarse)
    compute_dt = built.coarse.step_policy.compute_dt
    lengths: list[float] = []
    trial = built.fine.trial

    def counted(fields):  # noqa: ANN001, ANN202 - spies on the solver's own method
        result = trial(fields)
        lengths.append(float(result[1].observables["dt"]))
        return result

    def halved(*, observables):  # noqa: ANN001, ANN202 - spies on the policy's own method
        return 0.5 * compute_dt(observables=observables)

    unlimited = compute_dt(observables=coarse.observables)
    with (
        mock.patch.object(built.coarse.step_policy, "compute_dt", side_effect=halved),
        mock.patch.object(built.fine, "trial", side_effect=counted),
    ):
        coarse, fine, accepted = hierarchy.step(coarse, fine)

    assert accepted
    assert float(coarse.observables["dt"]) == pytest.approx(0.5 * unlimited)
    assert lengths == [pytest.approx(float(coarse.observables["dt"]))]


def test_a_patch_of_ratio_three_takes_three_steps_whatever_the_roundoff_of_their_sum() -> (
    None
):
    """Three times a step divided by that step is not always three in floating point: the
    count of steps does not take a fourth for the last digit."""
    built = levels(Patch(lo=(8, 8), hi=(24, 24), ratio=3, ghost=6))
    hierarchy = built.hierarchy
    coarse = built.coarse_fields
    fine = hierarchy.initial_patch(coarse)
    trial = built.fine.trial
    count: list[None] = []

    def counted(fields):  # noqa: ANN001, ANN202 - spies on the solver's own method
        count.append(None)
        return trial(fields)

    with mock.patch.object(built.fine, "trial", side_effect=counted):
        hierarchy.step(coarse, fine)

    assert len(count) == 3


def test_the_composite_grid_conserves_mass_and_momentum_over_its_steps() -> None:
    """What leaves the coarse level enters the patch, and the other way round: the
    integral over the coarse cells the patch does not cover and the patch's own cells of
    the conserved fields does not move in a closed box, to round-off."""
    built = levels()

    (mass0, momentum0), (mass, momentum), _, _ = run_patch(built, STEPS)

    assert float(mass - mass0) == pytest.approx(0.0, abs=1e-12 * float(mass0))
    torch.testing.assert_close(momentum, momentum0, rtol=0.0, atol=1e-12)


def test_without_the_flux_register_the_coarse_cells_beside_the_patch_lose_what_it_took() -> (
    None
):
    """The control of the conservation test: with the register's correction removed the
    momentum drifts by orders of magnitude more than round-off. The patch is off the
    wave's axis: the wave's antinodes are on the faces of the middle half of the box, where
    what the two interfaces lose cancels by symmetry."""
    built = levels(Patch(lo=(9, 8), hi=(25, 24), ratio=2, ghost=4))

    nothing = torch.zeros((1, 1, 32, 32), dtype=torch.bool)
    with mock.patch.object(built.hierarchy.register, "reflux", return_value=nothing):
        (_, momentum0), (_, momentum), _, _ = run_patch(built, STEPS)

    assert float((momentum - momentum0).abs().max()) > 1e-5


def test_a_patch_given_exact_ghost_cells_steps_like_the_uniform_fine_grid() -> None:
    """
    The unchanged step on the padded patch, with an open boundary, reproduces the fine
    grid of the whole box in the patch's cells once the ghost cells hold the fine data:
    the mechanism the patch relies on.

    The viscosity is the fluid's on every level.
    """
    built = levels()
    hierarchy = built.hierarchy
    patch = PATCH
    reference = built.reference_fields
    cut = (
        slice(None),
        slice(None),
        *(
            slice(patch.ratio * low - patch.ghost, patch.ratio * high + patch.ghost)
            for low, high in zip(patch.lo, patch.hi, strict=True)
        ),
    )
    inner = (
        slice(None),
        slice(None),
        *(
            slice(patch.ratio * low, patch.ratio * high)
            for low, high in zip(patch.lo, patch.hi, strict=True)
        ),
    )
    inside = (
        slice(None),
        slice(None),
        *(slice(patch.ghost, patch.ghost + n) for n in patch.interior),
    )
    fine = hierarchy.initial_patch(built.coarse_fields)
    for label in hierarchy.labels:
        fine.dists[label] = reference.dists[label][cut].clone()
    hierarchy.refresh(built.fine, fine)
    dt = 0.075

    for _ in range(3):
        for label in hierarchy.labels:
            padded = reference.dists[label][cut].clone()
            padded[inside] = fine.dists[label][inside]
            fine.dists[label] = padded
        hierarchy.refresh(built.fine, fine)
        fine = trial_at(built.fine, fine, dt)
        reference = trial_at(built.reference, reference, dt)

        for name in ("density", "velocity"):
            torch.testing.assert_close(
                fine.observables[name][inside],
                reference.observables[name][inner],
                rtol=0.0,
                atol=1e-13,
            )


def test_the_patch_resolves_what_the_coarse_level_alone_does_not() -> None:
    """Started from the fine grid's data, the coarse level alone drifts from it in the
    middle of the box; the composite holds the fine grid's solution there (away from the
    interface band, where the ghost cells are interpolated)."""
    built = levels()
    hierarchy = built.hierarchy
    reference = built.reference_fields
    alone_host = fresh_solver_for(CASE)
    alone_solver = finite_volume_solver(alone_host)
    alone = initial_fields(compose_case(CASE), alone_host)
    coarse = built.coarse_fields
    for fields, solver in ((coarse, built.coarse), (alone, alone_solver)):
        for label in hierarchy.labels:
            fields.dists[label] = restrict(reference.dists[label], PATCH.ratio, 2)
        hierarchy.refresh(solver, fields)
    fine = hierarchy.initial_patch(coarse)
    cut = (
        slice(None),
        slice(None),
        *(
            slice(PATCH.ratio * low - PATCH.ghost, PATCH.ratio * high + PATCH.ghost)
            for low, high in zip(PATCH.lo, PATCH.hi, strict=True)
        ),
    )
    for label in hierarchy.labels:
        fine.dists[label] = reference.dists[label][cut].clone()
    hierarchy.refresh(built.fine, fine)

    for _ in range(RESOLVED_STEPS):
        coarse, fine, accepted = hierarchy.step(coarse, fine)
        assert accepted
        dt = float(coarse.observables["dt"])
        reference = trial_in(built.reference, reference, dt, PATCH.ratio)
        alone = trial_at(alone_solver, alone, dt)

    core = (
        slice(None),
        slice(None),
        *(
            slice(low + 4, high - 4)
            for low, high in zip(PATCH.lo, PATCH.hi, strict=True)
        ),
    )
    truth = restrict(reference.observables["velocity"], PATCH.ratio, 2)[core]
    composite = (coarse.observables["velocity"][core] - truth).abs().max()
    coarse_only = (alone.observables["velocity"][core] - truth).abs().max()
    assert float(composite) < 0.25 * float(coarse_only)


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        (Patch(lo=(8, 8), hi=(24, 24), ratio=2, ghost=2), "fewer than the"),
        (Patch(lo=(1, 8), hi=(24, 24), ratio=2, ghost=4), "inside the domain"),
    ],
    ids=("too_few_ghost_cells", "touching_the_domain_edge"),
)
def test_a_patch_the_step_cannot_run_is_refused(patch: Patch, message: str) -> None:
    built = levels(patch)

    with pytest.raises((ValueError, NotImplementedError), match=message):
        built.hierarchy


def test_a_patch_of_another_fluid_is_refused() -> None:
    """The viscosity a physics derives from the grid is the patch solver's own unless it
    is built to the coarse level's value."""
    built = levels()
    other_host = fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid={list(PATCH.shape)}",
        f"case.discretization.spatial.length={[n * 0.5 for n in PATCH.shape]}",
        "boundary_conditions@case.boundary_conditions=open_2d",
    )

    with pytest.raises(ValueError, match="different fluids"):
        FiniteVolumeHierarchy(built.coarse, finite_volume_solver(other_host), PATCH)
