# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The transfer between a level and the next finer one (`neurde/grid/transfer.py`)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.grid.transfer import prolong, restrict
from neurde.utils.limiters import CENTRAL, MINMOD, SlopeLimiter
from tests.support import strategies as st_k

SLOPES = [pytest.param(MINMOD, id="minmod"), pytest.param(CENTRAL, id="central")]
"""The slopes a patch's interpolation may take."""


def _field(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize("slope", SLOPES)
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("ratio", [2, 3, 4])
def test_the_children_of_a_cell_average_to_the_cell(
    dim: int, ratio: int, slope: SlopeLimiter
) -> None:
    coarse = _field((2, 3, *[6] * dim), seed=dim * 10 + ratio)

    fine = prolong(coarse, ratio, dim, slope=slope)

    interior = coarse[(..., *[slice(1, -1)] * dim)]
    assert fine.shape[-dim:] == (4 * ratio,) * dim
    torch.testing.assert_close(
        restrict(fine, ratio, dim), interior, rtol=1e-13, atol=1e-13
    )


@pytest.mark.parametrize("slope", SLOPES)
@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("ratio", [2, 3])
def test_a_linear_field_is_reproduced_at_the_children_centres(
    dim: int, ratio: int, slope: SlopeLimiter
) -> None:
    n = 6
    slopes = [0.7, -1.3, 0.4][:dim]
    coarse_centres = [torch.arange(n, dtype=torch.float64) + 0.5 for _ in range(dim)]
    coarse = torch.full((n,) * dim, 2.0, dtype=torch.float64)
    for s, g in zip(
        slopes, torch.meshgrid(*coarse_centres, indexing="ij"), strict=True
    ):
        coarse = coarse + s * g
    cells = torch.arange(1, n - 1, dtype=torch.float64).repeat_interleave(ratio)
    within = (torch.arange(ratio * (n - 2), dtype=torch.float64) % ratio + 0.5) / ratio
    child_centres = [cells + within for _ in range(dim)]
    exact = 2.0 + sum(
        s * g
        for s, g in zip(
            slopes, torch.meshgrid(*child_centres, indexing="ij"), strict=True
        )
    )

    fine = prolong(coarse, ratio, dim, slope=slope)

    torch.testing.assert_close(fine, exact, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("slope", SLOPES)
@settings(deadline=None, max_examples=40)
@given(case=st_k.transfer_cases())
def test_a_child_stays_within_the_range_of_its_neighbours(
    case: st_k.TransferCase, slope: SlopeLimiter
) -> None:
    """Every child is inside its parent's neighbourhood, whichever slope: no new
    extremum (the limiter of `minmod`, the scaling of the slopes of a parent for
    `central`)."""
    dim, ratio = case.dim, case.ratio
    coarse = _field((6,) * dim, case.seed)

    fine = prolong(coarse, ratio, dim, slope=slope)

    windows = coarse
    for axis in range(dim):
        windows = windows.unfold(axis, 3, 1)
    flat = windows.reshape(*windows.shape[:dim], -1)
    low, high = flat.amin(-1), flat.amax(-1)
    for axis in range(dim):
        low = low.repeat_interleave(ratio, dim=axis)
        high = high.repeat_interleave(ratio, dim=axis)
    assert bool((fine >= low - 1e-12).all()) and bool((fine <= high + 1e-12).all())


@pytest.mark.parametrize("slope", SLOPES)
def test_the_slopes_of_three_axes_do_not_carry_a_corner_child_out_of_range(
    slope: SlopeLimiter,
) -> None:
    """A cell whose six neighbours differ from it by one has each axis's slope one, and the
    corner children of ratio four sit at 9/8 of it from the parent without the scaling of the
    slopes: the ``3 ** 3`` block's range is one."""
    coarse = torch.zeros((5, 5, 5), dtype=torch.float64)
    for axis in range(3):
        for step in (1, -1):
            index = [2, 2, 2]
            index[axis] += step
            coarse[tuple(index)] = float(step)

    fine = prolong(coarse, 4, 3, slope=slope)

    centre = fine[4:8, 4:8, 4:8]
    assert float(centre.abs().max()) == pytest.approx(1.0)
    assert float(centre.mean()) == pytest.approx(0.0, abs=1e-15)


def test_restriction_is_the_mean_of_each_block() -> None:
    fine = torch.arange(16.0).reshape(1, 4, 4)

    coarse = restrict(fine, 2, 2)

    expected = torch.tensor([[[2.5, 4.5], [10.5, 12.5]]])
    torch.testing.assert_close(coarse, expected)


def test_cells_that_do_not_divide_into_blocks_are_refused() -> None:
    with pytest.raises(ValueError, match="do not divide"):
        restrict(torch.zeros(5), 2, 1)


def test_the_central_slope_is_exact_for_a_quadratic_where_minmod_takes_the_smaller_side() -> (
    None
):
    """A quadratic's central difference is its derivative at every cell, so the children
    are right but for the curvature over the child's offset; the minmod slope is the
    smaller of the two one-sided differences, which is off by a cell's curvature on
    every cell that is not the vertex."""
    n, ratio = 12, 2
    centres = torch.arange(n, dtype=torch.float64)
    quadratic = centres**2
    children = (torch.arange(n * ratio, dtype=torch.float64) + 0.5) / ratio - 0.5
    exact = (children**2)[ratio:-ratio]

    errors = {
        name: float(
            (prolong(quadratic, ratio, 1, slope=slope)[: len(exact)] - exact)
            .abs()
            .max()
        )
        for name, slope in (("minmod", MINMOD), ("central", CENTRAL))
    }

    assert errors["central"] < 0.1
    assert errors["minmod"] > 0.25
