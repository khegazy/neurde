# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The TENO profile of any order (`neurde/solver/finite_volume/reconstruction/teno.py`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import pytest
import torch
from neurde.solver.finite_volume.reconstruction import build_reconstruction, stencils
from neurde.solver.finite_volume.reconstruction.teno import (
    kernel_cache,
    oriented_profile,
    teno_profile,
    window_radius,
)
from neurde.utils.compile import compile_scope
from tests.support.assertions import ATOL, RTOL

POINTS = [5, 6, 7, 8, 9]
CENTRES = (0.13, 0.37, 0.61)


def averages_of(
    primitive: Callable[[torch.Tensor], torch.Tensor],
    points: int,
    n: int,
    centres: tuple[float, ...] = CENTRES,
) -> list[torch.Tensor]:
    """The averages of the derivative of *primitive* over the ``2 r + 1`` cells of the
    window of a scheme of *points* cells, of width ``1 / n``, one entry per middle cell
    in *centres*."""
    h = 1.0 / n
    x0 = torch.tensor(centres, dtype=torch.float64)
    radius = window_radius(points)
    return [
        (primitive(x0 + (k + 0.5) * h) - primitive(x0 + (k - 0.5) * h)) / h
        for k in range(-radius, radius + 1)
    ]


def window(
    points: int, values: dict[int, float], default: float = 0.0
) -> list[torch.Tensor]:
    radius = window_radius(points)
    return [
        torch.tensor([values.get(k, default)], dtype=torch.float64)
        for k in range(-radius, radius + 1)
    ]


def primitive_of(
    coefficients: Sequence[float],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The primitive of the polynomial with *coefficients* from the constant term."""

    def primitive(x: torch.Tensor) -> torch.Tensor:
        return sum(
            (c * x ** (n + 1) / (n + 1) for n, c in enumerate(coefficients)),
            torch.zeros_like(x),
        )

    return primitive


def sine(x: torch.Tensor) -> torch.Tensor:
    return -torch.cos(2 * math.pi * x) / (2 * math.pi)


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_converges_at_the_order_of_the_scheme_inside_the_whole_cell(
    points: int,
) -> None:
    """Nothing is cut on a resolved sine, so the profile is the polynomial through all the
    cells: of order ``K`` at the face and in the middle of the cell, not only at the face."""
    x0 = torch.tensor(CENTRES, dtype=torch.float64)
    for position in (-0.45, -0.1, 0.2, 0.5):
        errors = []
        for n in (16, 32):
            profile = teno_profile(averages_of(sine, points, n), points)
            exact = torch.sin(2 * math.pi * (x0 + position / n))
            errors.append(float((profile.at(position) - exact).abs().max()))

        assert math.log2(errors[0] / errors[1]) > points - 0.6, position


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_is_exact_for_a_polynomial_of_the_degree_of_the_scheme(
    points: int,
) -> None:
    coefficients = [0.7, -1.3, 0.4, 0.9, -0.5, 0.3, 0.2, -0.1, 0.05][:points]
    profile = teno_profile(
        averages_of(primitive_of(coefficients), points, 1, centres=(0.0,)),
        points,
        cutoff=0.0,
    )

    for x in (-0.5, -0.2, 0.1, 0.5):
        exact = sum(c * x**n for n, c in enumerate(coefficients))
        torch.testing.assert_close(
            profile.at(x),
            torch.tensor([exact], dtype=torch.float64),
            rtol=1e-10,
            atol=1e-10,
        )


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_has_the_average_of_the_cell(points: int) -> None:
    radius = window_radius(points)
    cells = list(torch.randn(2 * radius + 1, 9, dtype=torch.float64))

    profile = teno_profile(cells, points)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), cells[radius], rtol=RTOL, atol=1e-12
    )


@pytest.mark.parametrize("points", POINTS)
def test_the_oriented_profile_is_the_polynomial_through_all_the_cells_where_none_is_cut(
    points: int,
) -> None:
    """The coefficients the tensors carry are the exact generator's: the value at any
    ``x`` is the sum of the cells weighted by the exact interpolation of the full
    stencil."""
    cells = averages_of(sine, points, 24)
    low, high = stencils.full_stencil(points)
    radius = window_radius(points)
    profile = oriented_profile(cells, points)

    for x in (Fraction(1, 2), Fraction(-1, 3), Fraction(1, 10)):
        weights = stencils.coefficients((low, high), x)
        expected = sum(
            float(w) * cells[radius + low + i] for i, w in enumerate(weights)
        )
        torch.testing.assert_close(
            profile.at(float(x)), expected, rtol=1e-9, atol=1e-12
        )


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("value", [3.25, 0.0])
def test_a_constant_has_a_flat_profile(points: int, value: float) -> None:
    cells = window(points, {}, default=value)

    profile = teno_profile(cells, points)

    for x in (-0.5, 0.2, 0.5):
        torch.testing.assert_close(profile.at(x), cells[0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_of_the_reversed_cells_is_the_mirror_image_of_the_profile(
    points: int,
) -> None:
    radius = window_radius(points)
    cells = list(torch.randn(2 * radius + 1, 9, dtype=torch.float64))

    forward = teno_profile(cells, points)
    reflected = teno_profile(cells[::-1], points)

    for x in (-0.5, -0.2, 0.3, 0.5):
        torch.testing.assert_close(
            forward.at(x), reflected.at(-x), rtol=1e-9, atol=1e-10
        )


@pytest.mark.parametrize("points", [5, 6, 7, 8])
@pytest.mark.parametrize("jump", [1.0, 1e6, 1e-6])
def test_a_jump_makes_no_value_far_outside_the_range_of_the_cells(
    points: int, jump: float
) -> None:
    """A jump in the window is read by the stencils that do not cross it, so the profile
    at the faces and the middle of the cell stays near the range of the cells (the
    polynomials through the stencils the jump does not cross may extrapolate a
    little)."""
    radius = window_radius(points)
    for position in range(-radius + 1, radius + 1):
        profile = teno_profile(
            window(points, {k: jump for k in range(position, radius + 1)}), points
        )

        for x in (-0.5, 0.0, 0.5):
            value = float(profile.at(x))
            assert value >= -0.1 * jump
            assert value <= 1.1 * jump


@pytest.mark.parametrize("points", [5, 6, 8])
def test_a_jump_in_single_precision_is_finite(points: int) -> None:
    radius = window_radius(points)
    cells = [
        torch.tensor([1.0e6 if k >= 1 else 0.0], dtype=torch.float32)
        for k in range(-radius, radius + 1)
    ]

    profile = teno_profile(cells, points)

    assert profile.curvature is not None
    assert all(
        bool(torch.isfinite(term).all())
        for term in (profile.slope, profile.curvature, *profile.higher)
    )


@pytest.mark.parametrize("points", [5, 6, 8])
def test_the_scheme_does_not_depend_on_the_scale_of_the_data(points: int) -> None:
    radius = window_radius(points)
    cells = list(torch.randn(2 * radius + 1, 16, dtype=torch.float64))

    scaled = teno_profile([1.0e5 * c for c in cells], points)
    base = teno_profile(cells, points)

    for x in (-0.4, 0.3):
        torch.testing.assert_close(
            scaled.at(x), 1.0e5 * base.at(x), rtol=1e-9, atol=0.0
        )


@pytest.mark.parametrize("points", POINTS)
def test_cells_that_are_all_zero_give_a_zero_profile_and_not_nan(points: int) -> None:
    profile = teno_profile(window(points, {}), points)

    assert float(profile.at(0.3)) == 0.0


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_of_a_field_shifted_by_a_constant_is_shifted(points: int) -> None:
    """The indicators are formed from differences, so a density of one with a tiny
    perturbation does not lose them to the size of the mean."""
    radius = window_radius(points)
    base = list(torch.randn(2 * radius + 1, 12, dtype=torch.float64) * 1e-4)

    shifted = teno_profile([c + 1.0 for c in base], points)
    plain = teno_profile(base, points)

    for x in (-0.5, 0.2):
        torch.testing.assert_close(
            shifted.at(x), plain.at(x) + 1.0, rtol=1e-10, atol=1e-12
        )


def test_teno5_keeps_only_the_stencil_a_jump_does_not_cross() -> None:
    """A ramp and then a jump between the middle cell and the next: the two candidates that
    reach the jump are cut and the face value is that of the upwind one, which extrapolates
    the ramp to the face."""
    cells = window(5, {-2: 0.0, -1: 0.1, 0: 0.2, 1: 5.0, 2: 5.0})

    value = float(oriented_profile(cells, 5).at(0.5))

    assert value == pytest.approx((0.0 * 2 - 7 * 0.1 + 11 * 0.2) / 6, abs=1e-14)


@pytest.mark.parametrize("points", [6, 7, 8])
def test_a_jump_far_downwind_cuts_the_wide_stencils_and_leaves_a_smooth_value(
    points: int,
) -> None:
    """A jump at the far end of the window is seen by the widest downwind candidate only: the
    value is that of the narrower ones, not the linear scheme's through the jump."""
    radius = window_radius(points)
    cells = window(points, {radius: 1.0})

    cut = float(oriented_profile(cells, points).at(0.5))
    through = float(oriented_profile(cells, points, cutoff=0.0).at(0.5))

    assert abs(cut) < 1e-12
    assert abs(through) > 1e-4


def test_the_reconstruction_of_a_name_reads_the_window_of_its_scheme() -> None:
    for points in (5, 6, 7, 8, 10):
        reconstruction = build_reconstruction(f"teno{points}")

        assert reconstruction.radius == window_radius(points) == points // 2


def test_a_window_of_the_wrong_width_is_refused() -> None:
    with pytest.raises(ValueError, match="reads 7 cells"):
        build_reconstruction("teno6").profile(window(5, {}))


@pytest.mark.compile
@pytest.mark.parametrize("points", [5, 6, 8])
def test_the_compiled_profile_matches_the_eager_one_across_a_jump(points: int) -> None:
    """The profile is a function of tensors, compiled once per scheme and fused into few
    kernels; it gives the eager profile to rounding, on a window a jump cuts."""
    radius = window_radius(points)
    generator = torch.Generator().manual_seed(points)
    cells = [
        torch.randn(4, 30, generator=generator, dtype=torch.float64)
        + 3.0 * (k > radius)
        for k in range(2 * radius + 1)
    ]
    kernel_cache.clear()
    eager = oriented_profile(cells, points)

    with compile_scope(True):
        compiled = oriented_profile(cells, points)

    assert list(kernel_cache) == [(points, 1e-5 if points == 5 else 1e-7, 6)]
    for x in (-0.5, -0.2, 0.0, 0.5):
        torch.testing.assert_close(compiled.at(x), eager.at(x), rtol=RTOL, atol=ATOL)
