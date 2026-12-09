# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The profile of a cell (`neurde/solver/finite_volume/reconstruction/profile.py`)."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from neurde.solver.finite_volume.reconstruction.profile import Profile
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL

COEFFICIENTS = st_k.signed_tensor((3, 5), bound=10.0)


def profile_of(coefficients: torch.Tensor) -> Profile:
    mean, slope, curvature = coefficients
    return Profile(mean, slope, curvature)


@pytest.mark.property
@given(coefficients=COEFFICIENTS)
def test_the_average_of_a_profile_over_its_cell_is_its_mean(
    coefficients: torch.Tensor,
) -> None:
    profile = profile_of(coefficients)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), profile.mean, rtol=RTOL, atol=ATOL
    )


@pytest.mark.property
@given(coefficients=COEFFICIENTS)
def test_the_integral_over_two_intervals_is_the_integral_over_their_union(
    coefficients: torch.Tensor,
) -> None:
    profile = profile_of(coefficients)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.1) + profile.integral(0.1, 0.5),
        profile.integral(-0.5, 0.5),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.property
@given(coefficients=COEFFICIENTS)
def test_the_integral_is_the_quadrature_of_the_values(
    coefficients: torch.Tensor,
) -> None:
    """Simpson's rule is exact for a parabola."""
    profile = profile_of(coefficients)
    lo, hi = 0.2, 0.45

    simpson = (
        (hi - lo)
        / 6.0
        * (profile.at(lo) + 4.0 * profile.at(0.5 * (lo + hi)) + profile.at(hi))
    )

    torch.testing.assert_close(profile.integral(lo, hi), simpson, rtol=RTOL, atol=ATOL)


def test_a_piecewise_linear_profile_has_no_curvature_term() -> None:
    mean, slope = torch.tensor(2.0), torch.tensor(-3.0)

    linear = Profile(mean, slope)

    torch.testing.assert_close(linear.at(0.25), mean + slope * 0.25)
    torch.testing.assert_close(linear.integral(0.0, 0.5), mean * 0.5 + slope * 0.125)


@pytest.mark.property
@given(coefficients=COEFFICIENTS)
def test_scaling_keeps_the_average_and_scales_the_deviation_from_it(
    coefficients: torch.Tensor,
) -> None:
    profile = profile_of(coefficients)
    scaled = profile.scaled(0.25)

    torch.testing.assert_close(
        scaled.integral(-0.5, 0.5), profile.mean, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        scaled.at(0.4) - profile.mean,
        0.25 * (profile.at(0.4) - profile.mean),
        rtol=RTOL,
        atol=ATOL,
    )


HIGH = st_k.signed_tensor((5, 5), bound=10.0)


def polynomial_of(coefficients: torch.Tensor) -> Profile:
    """A profile of degree six: mean, slope, curvature and four higher terms."""
    mean, slope, curvature, *higher = coefficients
    return Profile(mean, slope, curvature, tuple(higher))


@pytest.mark.property
@given(coefficients=HIGH)
def test_the_higher_terms_of_a_profile_add_nothing_to_the_average(
    coefficients: torch.Tensor,
) -> None:
    profile = polynomial_of(coefficients)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), profile.mean, rtol=RTOL, atol=ATOL
    )


@pytest.mark.property
@given(coefficients=HIGH)
def test_the_integral_of_a_polynomial_profile_is_the_gauss_quadrature_of_its_values(
    coefficients: torch.Tensor,
) -> None:
    """Three-point Gauss-Legendre is exact up to degree five: the profile has degree
    four."""
    profile = polynomial_of(coefficients)
    lo, hi = -0.3, 0.45
    nodes = (-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0))
    weights = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
    half = 0.5 * (hi - lo)

    quadrature = half * sum(
        w * profile.at(0.5 * (lo + hi) + half * t)
        for t, w in zip(nodes, weights, strict=True)
    )

    torch.testing.assert_close(
        profile.integral(lo, hi), quadrature, rtol=RTOL, atol=ATOL
    )


@pytest.mark.property
@given(coefficients=HIGH)
def test_the_mirrored_profile_is_read_at_the_opposite_position(
    coefficients: torch.Tensor,
) -> None:
    profile = polynomial_of(coefficients)

    for x in (-0.5, -0.2, 0.35):
        torch.testing.assert_close(
            profile.mirrored().at(x), profile.at(-x), rtol=RTOL, atol=ATOL
        )


@pytest.mark.property
@given(first=HIGH, second=HIGH)
def test_the_mean_of_two_profiles_has_the_mean_of_their_values_and_the_average(
    first: torch.Tensor, second: torch.Tensor
) -> None:
    other = polynomial_of(second)
    one = polynomial_of(torch.cat([first[:1], first[1:]]))
    other = Profile(one.mean, other.slope, other.curvature, other.higher[:2])

    both = one.averaged_with(other)

    for x in (-0.5, 0.1, 0.45):
        torch.testing.assert_close(
            both.at(x), 0.5 * (one.at(x) + other.at(x)), rtol=RTOL, atol=ATOL
        )
    torch.testing.assert_close(both.integral(-0.5, 0.5), one.mean, rtol=RTOL, atol=ATOL)
