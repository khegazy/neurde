# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Slope limiters (`neurde/utils/limiters.py`)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hypothesis import given
from neurde.utils.limiters import (
    CENTRAL,
    LIMITER_CLASSES,
    MINMOD,
    CentralSlope,
    MinmodLimiter,
    SlopeLimiter,
    SuperbeeLimiter,
    SwebyLimiter,
    build_limiter,
    minmod,
    register_limiter,
)
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL

SLOPES = st_k.signed_tensor((16,), bound=10.0)


def test_sweby_is_registered_and_builds_with_beta_one_and_a_half() -> None:
    limiter = build_limiter("sweby")

    assert "sweby" in LIMITER_CLASSES
    assert isinstance(limiter, SwebyLimiter)
    assert limiter.beta == 1.5


@pytest.mark.property
@pytest.mark.parametrize(
    ("beta", "endpoint"),
    [(1.0, MinmodLimiter), (2.0, SuperbeeLimiter)],
    ids=("minmod", "superbee"),
)
@given(a=SLOPES, b=SLOPES)
def test_sweby_at_the_ends_of_its_beta_range_is_minmod_and_superbee(
    beta: float, endpoint: type, a: torch.Tensor, b: torch.Tensor
) -> None:
    torch.testing.assert_close(
        SwebyLimiter(beta=beta).limit(a, b),
        endpoint().limit(a, b),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.property
@given(a=SLOPES, b=SLOPES)
def test_sweby_is_zero_where_the_slopes_have_opposite_signs(
    a: torch.Tensor, b: torch.Tensor
) -> None:
    limited = SwebyLimiter().limit(a, b)

    opposite = (a * b) <= 0
    assert torch.all(limited[opposite] == 0)


@pytest.mark.property
@given(a=SLOPES, b=SLOPES)
def test_sweby_slopes_lie_between_the_minmod_and_superbee_envelopes(
    a: torch.Tensor, b: torch.Tensor
) -> None:
    limited = SwebyLimiter().limit(a, b).abs()

    assert torch.all(limited >= MinmodLimiter().limit(a, b).abs() - ATOL)
    assert torch.all(limited <= SuperbeeLimiter().limit(a, b).abs() + ATOL)


def test_minmod_is_the_smaller_slope_of_one_sign_and_zero_across_a_sign_change() -> (
    None
):
    a = torch.tensor([1.0, -2.0, 3.0, 0.5])
    b = torch.tensor([2.0, -1.0, -3.0, 0.0])

    torch.testing.assert_close(minmod(a, b), torch.tensor([1.0, -1.0, 0.0, 0.0]))
    torch.testing.assert_close(MINMOD.limit(a, b), minmod(a, b))


def test_the_central_slope_is_the_mean_of_the_two_differences_and_no_limiter() -> None:
    a = torch.tensor([1.0, -2.0, 3.0, 0.5])
    b = torch.tensor([2.0, -1.0, -3.0, 0.0])

    torch.testing.assert_close(
        CENTRAL.limit(a, b), torch.tensor([1.5, -1.5, 0.0, 0.25])
    )
    assert isinstance(CENTRAL, CentralSlope)
    assert CentralSlope.name not in LIMITER_CLASSES


class HalvedMinmod(SlopeLimiter):
    """The limiter of a project: half the minmod slope."""

    name = "halved_for_test"

    def limit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * minmod(a, b)


@pytest.fixture
def halved_limiter() -> Any:
    """Register the project's limiter for one test and take it away after."""
    register_limiter("halved_for_test")(HalvedMinmod)
    yield
    del LIMITER_CLASSES["halved_for_test"]


@pytest.mark.usefixtures("halved_limiter")
def test_a_limiter_that_a_project_registers_is_what_a_name_builds() -> None:
    limiter = build_limiter("halved_for_test")

    assert isinstance(limiter, HalvedMinmod)
    torch.testing.assert_close(
        limiter.limit(torch.tensor([1.0, -2.0]), torch.tensor([2.0, -1.0])),
        torch.tensor([0.5, -0.5]),
    )


@pytest.mark.usefixtures("halved_limiter")
def test_the_same_limiter_registered_twice_is_accepted_and_another_is_refused() -> None:
    assert register_limiter("halved_for_test")(HalvedMinmod) is HalvedMinmod
    with pytest.raises(ValueError, match="already registered"):
        register_limiter("halved_for_test")(MinmodLimiter)
    with pytest.raises(ValueError, match="already registered"):
        register_limiter("minmod")(HalvedMinmod)


def test_a_class_that_is_no_limiter_is_not_registered() -> None:
    with pytest.raises(TypeError, match="SlopeLimiter"):
        register_limiter("no_limiter_for_test")(dict)  # ty: ignore[invalid-argument-type]

    assert "no_limiter_for_test" not in LIMITER_CLASSES


def test_an_unknown_limiter_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match="limiter must be one of.*'van_leer'"):
        build_limiter("weno9")
