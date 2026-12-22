# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A coarse lattice Boltzmann level with a refined slab of it
(`neurde/solver/lbm/amr/hierarchy.py`).

Two of the tests run on a collision that does nothing (a viscosity so large that the
relaxation time is 1e8), so that what a population does is where the exchange puts it.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from neurde.fields import Fields
from neurde.grid.patch import Patch
from neurde.grid.transfer import restrict
from neurde.solver.lbm.amr.hierarchy import LbmHierarchy
from tests.support.lbm_amr import (
    BOX,
    PATCH,
    STEPS,
    Levels,
    conserved_totals,
    lbm_levels,
    refreshed,
)

WEIGHTS = (4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36)
"""The D2Q9 weights, in the order of the lattice's links: a fluid at rest."""
NOTHING = 1e-8
"""A Reynolds number so small that the collision does nothing."""
ROUND_OFF = 1e-12


def at_rest(built: Levels) -> tuple[Fields, Fields]:
    """The levels of the collisionless fluid, both at rest: what a spike then moves
    through."""
    coarse, fine = built.coarse_fields, built.fine_fields
    for carrier, solver in ((coarse, built.coarse), (fine, built.fine)):
        weights = torch.tensor(WEIGHTS, dtype=carrier.dists["F"].dtype).reshape(
            1, -1, 1, 1
        )
        carrier.dists["F"] = weights.expand_as(carrier.dists["F"]).clone()
        refreshed(solver, carrier)
    return coarse, fine


def test_the_composite_grid_conserves_mass_and_momentum_over_its_steps() -> None:
    """What streams from one level into the other is counted once, by each: the mass and
    the momentum of the coarse cells the patch does not cover and the patch's own do not
    move in a closed box, to round-off."""
    built = lbm_levels()
    hierarchy = built.hierarchy
    coarse, fine = built.coarse_fields, built.fine_fields
    start = conserved_totals(built, coarse, fine)

    with torch.no_grad():
        for _ in range(STEPS):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted

    drift = conserved_totals(built, coarse, fine) - start
    assert float(drift[0]) == pytest.approx(0.0, abs=ROUND_OFF * float(start[0]))
    assert float(drift[1:].abs().max()) < ROUND_OFF * float(start[0])


def test_without_the_coalescence_the_composite_grid_loses_what_the_patch_sent() -> None:
    """The control of the conservation test: the coarse cells beside the patch keep what
    streamed from the cells the patch covers, and the mass drifts by orders of magnitude more
    than round-off."""
    built = lbm_levels()
    hierarchy = built.hierarchy
    coarse, fine = built.coarse_fields, built.fine_fields
    start = conserved_totals(built, coarse, fine)

    with mock.patch.object(hierarchy, "_coalesce"), torch.no_grad():
        for _ in range(STEPS):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted

    drift = conserved_totals(built, coarse, fine) - start
    assert abs(float(drift[0])) > 1e-6 * float(start[0])


def test_a_population_the_coarse_level_sends_into_the_patch_spreads_over_its_cells() -> (
    None
):
    """A spike of one population in the coarse cell beside the patch, sent toward it, is in the
    four fine cells of that coarse cell's footprint, two cells deep, when the coarse step is
    over: the ghost cells hold the interpolated spike without colliding, and it moves into the
    patch a cell a step."""
    built = lbm_levels(reynolds=NOTHING)
    hierarchy = built.hierarchy
    coarse, fine = at_rest(built)
    cell, row = PATCH.lo[0] - 1, 5
    toward_patch = 3
    coarse.dists["F"][0, toward_patch, cell, row] += 1.0
    refreshed(built.coarse, coarse)

    with torch.no_grad():
        coarse, fine, accepted = hierarchy.step(coarse, fine)

    assert accepted
    moved = (fine.dists["F"][0, toward_patch] - WEIGHTS[toward_patch])[PATCH.inside]
    expected = torch.zeros_like(moved)
    expected[:2, 2 * row : 2 * row + 2] = 1.0
    torch.testing.assert_close(moved, expected, rtol=0.0, atol=1e-7)


def test_a_population_the_patch_sends_out_arrives_where_its_link_has_it_at_the_end_of_the_step() -> (
    None
):
    """A spike on a diagonal link in the patch's first cell, leaving it, is carried along the
    interface a cell a step: after the coarse step of two it is two fine rows on, which is the
    next coarse row (a quarter of it in the coarse cell: one of its four fine cells)."""
    built = lbm_levels(reynolds=NOTHING)
    hierarchy = built.hierarchy
    coarse, fine = at_rest(built)
    leaving, row = 7, 10
    fine.dists["F"][0, leaving, PATCH.ghost, row] += 1.0
    refreshed(built.fine, fine)

    with torch.no_grad():
        coarse, fine, accepted = hierarchy.step(coarse, fine)

    assert accepted
    received = coarse.dists["F"][0, leaving, PATCH.lo[0] - 1] - WEIGHTS[leaving]
    expected = torch.zeros_like(received)
    expected[row // 2 + 1] = 0.25
    torch.testing.assert_close(received, expected, rtol=0.0, atol=1e-7)


def test_a_patch_given_exact_ghost_cells_steps_like_the_uniform_fine_grid() -> None:
    """The unchanged step on the padded patch, periodic, reproduces the fine grid of the
    whole box in the patch's cells when the ghost cells hold what that grid's collision
    leaves: the mechanism the exchange relies on."""
    built = lbm_levels()
    reference = built.reference_fields
    fine = built.fine_fields
    ratio = PATCH.ratio
    cut = (
        slice(None),
        slice(None),
        slice(ratio * PATCH.lo[0] - PATCH.ghost, ratio * PATCH.hi[0] + PATCH.ghost),
        slice(None),
    )
    inner = (
        slice(None),
        slice(None),
        slice(ratio * PATCH.lo[0], ratio * PATCH.hi[0]),
        slice(None),
    )
    inside = (slice(None), slice(None), *PATCH.inside)

    with torch.no_grad():
        for _ in range(3):
            collided = reference.clone()
            built.reference.collide(collided)
            exact = collided.dists["F_collided"][cut]

            def overwrite(dists, exact=exact) -> None:  # noqa: ANN001
                dists["F_collided"] = torch.cat(
                    (
                        exact[:, :, : PATCH.ghost],
                        dists["F_collided"][:, :, PATCH.ghost : -PATCH.ghost],
                        exact[:, :, -PATCH.ghost :],
                    ),
                    dim=2,
                )

            built.fine.collided_hook = overwrite
            try:
                _, fine = built.fine.trial(fine)
            finally:
                built.fine.collided_hook = None
            _, reference = built.reference.trial(reference)

            torch.testing.assert_close(
                fine.dists["F"][inside],
                reference.dists["F"][inner],
                rtol=0.0,
                atol=1e-13,
            )


def test_the_patch_resolves_what_the_coarse_level_alone_does_not() -> None:
    """Started from the uniform fine grid's populations, the patch follows that grid
    within a half of a percent of the flow, and the composite is closer to it than the
    coarse level alone in the middle of the patch (away from the interfaces, where the
    ghost cells are interpolated)."""
    built = lbm_levels()
    hierarchy = built.hierarchy
    coarse, fine = built.coarse_fields, built.fine_fields
    alone = coarse.clone()
    reference = built.reference_fields
    ratio = PATCH.ratio

    with torch.no_grad():
        for _ in range(10):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
            _, alone = built.coarse.trial(alone)
            for _ in range(ratio):
                _, reference = built.reference.trial(reference)

    truth = restrict(reference.observables["velocity"], ratio, 2)
    core = (
        slice(None),
        slice(None),
        slice(PATCH.lo[0] + 2, PATCH.hi[0] - 2),
        slice(None),
    )
    composite = float((coarse.observables["velocity"] - truth)[core].abs().max())
    coarse_only = float((alone.observables["velocity"] - truth)[core].abs().max())
    inner = (
        slice(None),
        slice(None),
        slice(ratio * PATCH.lo[0], ratio * PATCH.hi[0]),
        slice(None),
    )
    patch_error = float(
        (
            fine.observables["velocity"][(slice(None), slice(None), *PATCH.inside)]
            - reference.observables["velocity"][inner]
        )
        .abs()
        .max()
    )

    assert composite < 0.6 * coarse_only
    assert patch_error < 0.01 * float(truth.abs().max())


def test_the_initial_patch_is_the_coarse_state_interpolated() -> None:
    """The limited-linear interpolation keeps the mean of the fine cells of a coarse
    cell equal to it, so the patch carries what the coarse cells under it did; the
    observables and the equilibria are what its populations imply."""
    built = lbm_levels()
    coarse = built.coarse_fields

    with torch.no_grad():
        fine = built.hierarchy.initial_patch(coarse)

    inside = (slice(None), slice(None), *PATCH.inside)
    torch.testing.assert_close(
        restrict(fine.dists["F"][inside], PATCH.ratio, 2),
        coarse.dists["F"][(slice(None), slice(None), *PATCH.covered)],
        rtol=0.0,
        atol=1e-14,
    )
    assert fine.dists["F"].shape == built.fine_fields.dists["F"].shape
    torch.testing.assert_close(
        fine.observables["density"], fine.dists["F"].sum(dim=1, keepdim=True)
    )
    assert set(fine.observables) == set(coarse.observables)
    assert fine.observables["temperature"].shape == (1, 1, 1, 1)
    assert fine.units["dists"] == "lattice"


@pytest.mark.parametrize(
    ("patch", "error", "message"),
    [
        (
            Patch(lo=(8, 8), hi=(24, 24), ratio=2, ghost=2),
            NotImplementedError,
            "spans every axis but one",
        ),
        (
            Patch(lo=(8, 2), hi=(24, BOX), ratio=2, ghost=2, through=(1,)),
            ValueError,
            "spans its",
        ),
        (
            Patch(lo=(1, 0), hi=(24, BOX), ratio=2, ghost=4, through=(1,)),
            NotImplementedError,
            "inside the domain",
        ),
    ],
    ids=("a_box", "a_slab_that_does_not_span", "a_slab_touching_the_domain_edge"),
)
def test_a_patch_the_exchange_cannot_run_is_refused(
    patch: Patch, error: type[Exception], message: str
) -> None:
    built = lbm_levels(patch)

    with pytest.raises(error, match=message):
        built.hierarchy


def test_a_patch_of_another_fluid_is_refused() -> None:
    """The patch's relaxation time follows from the fluid and its step: a Reynolds
    number of another value on the patch is another fluid."""
    built = lbm_levels()
    other = lbm_levels(reynolds=50.0)

    with pytest.raises(ValueError, match="different fluids"):
        LbmHierarchy(built.coarse, other.fine, PATCH)


def whole_box_errors(built: Levels, steps: int) -> tuple[float, float]:
    """The largest velocity error of the composite and of the coarse level alone against
    the uniform fine grid's, over the whole box, after *steps* coarse steps."""
    hierarchy = built.hierarchy
    coarse, fine = built.coarse_fields, built.fine_fields
    alone, reference = coarse.clone(), built.reference_fields
    with torch.no_grad():
        for _ in range(steps):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
            _, alone = built.coarse.trial(alone)
            for _ in range(PATCH.ratio):
                _, reference = built.reference.trial(reference)
    truth = restrict(reference.observables["velocity"], PATCH.ratio, 2)
    return (
        float((coarse.observables["velocity"] - truth).abs().max()),
        float((alone.observables["velocity"] - truth).abs().max()),
    )


def test_the_composite_is_closer_to_the_fine_grid_over_the_whole_box_than_the_coarse_level() -> (
    None
):
    """The cells beside the interface are as good as the coarse level's: the ghost cells
    are interpolated with the central slope, which is second order at the antinodes of
    the wave where a limited slope is zero (the limited slope of the finite-volume
    solver makes the whole-box error 1.5 times the coarse level's at this step)."""
    composite, coarse_only = whole_box_errors(lbm_levels(), 40)

    assert composite < 0.95 * coarse_only


def test_the_hybrid_collision_keeps_the_slab_no_worse_than_the_coarse_level_at_a_high_reynolds_number() -> (
    None
):
    """At a Reynolds number of 1000 (a collision time of 0.5055 on the coarse level) the
    noise of a nearly inviscid flow at the interface is not damped by BGK and the slab
    is several times worse than the coarse level alone; with the hybrid recursive
    regularized collision, whose damping does not vanish with the viscosity, it is
    not."""
    composite, coarse_only = whole_box_errors(
        lbm_levels(reynolds=1000.0, collision="mrt/hrr", sigma=0.9), 200
    )

    assert composite < 1.1 * coarse_only


def test_the_initial_patch_follows_a_smooth_wave_to_a_part_in_two_thousand() -> None:
    """
    The patch interpolated from the coarse level is the fine grid's populations to
    ``1.7e-4`` of a population of ``0.37``.

    The wave's antinodes are on the faces of the
    patch, between cell centres (the antinode on a cell centre, where the central slope
    is exact, gave ``8.6e-5``).
    """
    built = lbm_levels()
    inside = (slice(None), slice(None), *PATCH.inside)

    with torch.no_grad():
        patch = built.hierarchy.initial_patch(built.coarse_fields)

    error = (
        (patch.dists["F"][inside] - built.fine_fields.dists["F"][inside]).abs().max()
    )
    assert float(error) < 1.8e-4
