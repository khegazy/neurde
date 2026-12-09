# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The face values of the MP profile and the helpers of its constraint
(`neurde/solver/finite_volume/reconstruction/edges.py`, `monotone.py`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pytest
import torch
from hypothesis import given
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.reconstruction.edges import median, minmod4
from neurde.utils.limiters import minmod
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL


def linear5(cells: Sequence[torch.Tensor]) -> torch.Tensor:
    """The fifth-order upwind-biased value at the face ``j + 1/2``, from its weights."""
    f_m2, f_m1, f_0, f_p1, f_p2 = cells
    return (2.0 * f_m2 - 13.0 * f_m1 + 47.0 * f_0 + 27.0 * f_p1 - 3.0 * f_p2) / 60.0


def mp5(cells: Sequence[torch.Tensor]) -> torch.Tensor:
    """The value of the ``mp5`` profile at its high face."""
    return build_reconstruction("mp5").profile(cells).at(0.5)


SCHEMES = {"linear5": linear5, "mp5": mp5}
SIGNED = st_k.signed_tensor((8,), bound=10.0)


def averages(
    primitive: Callable[[torch.Tensor], torch.Tensor],
    n: int,
    offsets: Sequence[float] = (0.0,),
) -> list[torch.Tensor]:
    """The five averages of the derivative of *primitive* over the cells
    ``[k - 1/2, k + 1/2] / n``, ``k = -2..2``, one entry per shift of the middle cell's
    centre in *offsets*."""
    h = 1.0 / n
    shifts = torch.tensor(offsets, dtype=torch.float64)
    return [
        (primitive((k + 0.5) * h + shifts) - primitive((k - 0.5) * h + shifts)) / h
        for k in range(-2, 3)
    ]


def test_the_linear_value_is_exact_for_the_averages_of_a_quartic() -> None:
    quartic = lambda x: x**5 / 5 + 0.3 * x**3 / 3 - 0.7 * x**2 / 2 + x  # noqa: E731
    cells = averages(quartic, 1)

    exact = 0.5**4 + 0.3 * 0.5**2 - 0.7 * 0.5 + 1.0

    torch.testing.assert_close(
        linear5(cells), torch.tensor([exact], dtype=torch.float64)
    )


@pytest.mark.parametrize("value", [3.25, 0.0])
@pytest.mark.parametrize("name", list(SCHEMES))
def test_a_constant_has_its_value_at_the_face(name: str, value: float) -> None:
    cells = [torch.full((4,), value, dtype=torch.float64) for _ in range(5)]

    torch.testing.assert_close(SCHEMES[name](cells), cells[0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", ["mp5"])
def test_a_smooth_profile_gets_the_linear_value_where_nothing_is_cut_or_limited(
    name: str,
) -> None:
    sine = lambda x: -torch.cos(2 * math.pi * x) / (2 * math.pi)  # noqa: E731
    cells = averages(sine, 64, offsets=(0.0, 0.2, 0.5, 0.8))

    torch.testing.assert_close(
        SCHEMES[name](cells), linear5(cells), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("name", list(SCHEMES))
def test_the_face_value_converges_at_fifth_order_on_a_smooth_profile(name: str) -> None:
    sine = lambda x: -torch.cos(2 * math.pi * x) / (2 * math.pi)  # noqa: E731
    errors = []
    for n in (32, 64):
        error = SCHEMES[name](averages(sine, n, offsets=(0.1,))) - torch.sin(
            torch.tensor([2 * math.pi * (0.1 + 0.5 / n)], dtype=torch.float64)
        )
        errors.append(float(error.abs()))

    assert math.log2(errors[0] / errors[1]) > 4.5


@pytest.mark.parametrize("name", list(SCHEMES))
def test_a_profile_symmetric_about_the_cell_has_equal_values_at_its_two_faces(
    name: str,
) -> None:
    """The value at the face ``j - 1/2`` from the right is the same function of the reversed
    cells."""
    cells = [torch.tensor([v], dtype=torch.float64) for v in (0.2, 0.9, 1.0, 0.9, 0.2)]

    torch.testing.assert_close(
        SCHEMES[name](cells), SCHEMES[name](cells[::-1]), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("name", ["mp5"])
@pytest.mark.parametrize("jump", [1.0, 1e6, 1e-6])
def test_a_jump_makes_no_value_outside_the_range_of_the_cells(
    name: str, jump: float
) -> None:
    for position in range(1, 5):
        cells = [
            torch.tensor([jump if k >= position else 0.0], dtype=torch.float64)
            for k in range(5)
        ]
        value = SCHEMES[name](cells)

        assert float(value) >= -1e-12 * jump
        assert float(value) <= jump * (1.0 + 1e-12)


@pytest.mark.parametrize("name", ["mp5"])
def test_a_jump_in_single_precision_is_finite(name: str) -> None:
    cells = [
        torch.tensor([1.0e6 if k >= 3 else 0.0], dtype=torch.float32) for k in range(5)
    ]

    assert torch.isfinite(SCHEMES[name](cells)).all()


@pytest.mark.parametrize("name", ["mp5"])
def test_the_scheme_does_not_depend_on_the_scale_of_the_data(name: str) -> None:
    cells = list(torch.randn(5, 16, dtype=torch.float64))

    scaled = SCHEMES[name]([1.0e5 * c for c in cells])

    torch.testing.assert_close(
        scaled, 1.0e5 * SCHEMES[name](cells), rtol=1e-10, atol=0.0
    )


def test_mp5_holds_a_smooth_extremum_that_a_monotone_limit_would_clip() -> None:
    sine = lambda x: -torch.cos(2 * math.pi * x) / (2 * math.pi)  # noqa: E731
    cells = averages(sine, 24, offsets=(0.0,))  # a crest in the middle cell

    torch.testing.assert_close(mp5(cells), linear5(cells), rtol=RTOL, atol=ATOL)


@pytest.mark.property
@given(a=SIGNED, b=SIGNED)
def test_minmod_is_zero_where_the_signs_differ_and_the_smaller_where_they_agree(
    a: torch.Tensor, b: torch.Tensor
) -> None:
    limited = minmod(a, b)

    agree = (torch.sign(a) == torch.sign(b)) & (a != 0)
    assert torch.all(limited[~agree] == 0)
    torch.testing.assert_close(
        limited[agree].abs(), torch.minimum(a.abs(), b.abs())[agree]
    )


@pytest.mark.property
@given(a=SIGNED, b=SIGNED, c=SIGNED, d=SIGNED)
def test_the_four_way_minmod_is_zero_unless_all_four_agree_in_sign(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> None:
    limited = minmod4(a, b, c, d)

    sign = torch.sign(a)
    agree = (
        (sign != 0)
        & (sign == torch.sign(b))
        & (sign == torch.sign(c))
        & (sign == torch.sign(d))
    )
    assert torch.all(limited[~agree] == 0)


@pytest.mark.property
@given(a=SIGNED, b=SIGNED, c=SIGNED)
def test_the_median_of_a_value_and_two_bounds_lies_between_the_bounds(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> None:
    middle = median(a, b, c)

    assert torch.all(middle <= torch.maximum(b, c) + ATOL)
    assert torch.all(middle >= torch.minimum(b, c) - ATOL)
