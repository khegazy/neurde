# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tensor Runge-Kutta helpers (neurde/utils/ode.py)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.utils.ode import (
    EULER,
    HEUN,
    LOBATTO_IIIC_2,
    MIDPOINT,
    RADAU_IIA_2,
    RK4,
    TABLEAUX,
    ButcherTableau,
    register_tableau,
    resolve_tableau,
    rk_step,
)
from tests.support import strategies as st_k


@pytest.mark.property
@pytest.mark.parametrize(
    "tableau", [EULER, MIDPOINT, RK4], ids=["euler", "midpoint", "rk4"]
)
@given(
    y0=st_k.signed_tensor((3,), bound=10.0),
    rate=st_k.signed_tensor((3,), bound=10.0),
    dt=st_k.finite_floats(0.01, 1.0),
)
@settings(max_examples=30)
def test_any_consistent_scheme_integrates_a_constant_rhs_exactly(
    tableau: ButcherTableau, y0: torch.Tensor, rate: torch.Tensor, dt: float
) -> None:
    """On ``y' = f`` (constant, zero included) every consistent RK advances by ``dt
    f``."""
    advanced = rk_step(y0, lambda _y: rate, dt, tableau=tableau)

    torch.testing.assert_close(advanced, y0 + dt * rate, rtol=1e-12, atol=1e-12)


def test_rk_step_euler_tableau_matches_forward_euler() -> None:
    y0 = torch.tensor([1.0, -1.0])

    def rhs(y: torch.Tensor) -> torch.Tensor:
        return 2.0 * y

    torch.testing.assert_close(
        rk_step(y0, rhs, 0.25, tableau=EULER), y0 + 0.25 * rhs(y0)
    )


def test_the_default_tableau_is_rk4_whether_it_is_named_or_given() -> None:
    y0 = torch.tensor([0.5, 1.5])

    def rhs(y: torch.Tensor) -> torch.Tensor:
        return -y

    default = rk_step(y0, rhs, 0.1)
    torch.testing.assert_close(default, rk_step(y0, rhs, 0.1, tableau=RK4))
    torch.testing.assert_close(default, rk_step(y0, rhs, 0.1, tableau="rk4"))


RALSTON = ButcherTableau(
    A=((0.0, 0.0), (2.0 / 3.0, 0.0)), b=(0.25, 0.75), c=(0.0, 2.0 / 3.0)
)


@pytest.fixture
def ralston() -> Any:
    """Register the project's tableau for one test and take it away after."""
    register_tableau("ralston_for_test", RALSTON)
    yield
    del TABLEAUX["ralston_for_test"]


@pytest.mark.usefixtures("ralston")
def test_a_tableau_that_a_project_registers_is_what_a_name_steps_with() -> None:
    y0 = torch.tensor([1.0, -2.0], dtype=torch.float64)

    def rhs(y: torch.Tensor) -> torch.Tensor:
        return y

    named = rk_step(y0, rhs, 0.1, tableau="Ralston_For_Test")

    assert resolve_tableau("ralston_for_test") is RALSTON
    torch.testing.assert_close(named, rk_step(y0, rhs, 0.1, tableau=RALSTON))
    torch.testing.assert_close(named, y0 * (1.0 + 0.1 + 0.1**2 / 2.0))


@pytest.mark.usefixtures("ralston")
def test_the_same_tableau_registered_twice_is_accepted_and_another_is_refused() -> None:
    assert register_tableau("ralston_for_test", RALSTON) is RALSTON
    with pytest.raises(ValueError, match="already registered"):
        register_tableau("ralston_for_test", HEUN)
    with pytest.raises(ValueError, match="already registered"):
        register_tableau("heun", RALSTON)


def test_a_name_in_capitals_is_not_registered() -> None:
    with pytest.raises(ValueError, match="lower case"):
        register_tableau("Ralston", RALSTON)

    assert "Ralston" not in TABLEAUX


def test_the_built_in_tableaux_resolve_by_name() -> None:
    assert [resolve_tableau(name) for name in ("euler", "midpoint", "heun", "rk4")] == [
        EULER,
        MIDPOINT,
        HEUN,
        RK4,
    ]


def test_an_unknown_tableau_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match="RK tableau must be one of.*'heun'"):
        resolve_tableau("rk45")


IMPLICIT = pytest.mark.parametrize(
    ("tableau", "order"),
    [(LOBATTO_IIIC_2, 2), (RADAU_IIA_2, 3)],
    ids=["lobatto_iiic_2", "radau_iia_2"],
)


def dot(x: tuple[float, ...], y: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(x, y, strict=True))


@IMPLICIT
def test_an_implicit_tableau_meets_the_order_conditions_that_it_claims(
    tableau: ButcherTableau, order: int
) -> None:
    b, c = tableau.b, tableau.c
    row_sums = tuple(sum(row) for row in tableau.A)

    assert dot(b, (1.0,) * tableau.stages) == pytest.approx(1.0, abs=1e-14)
    assert dot(b, c) == pytest.approx(0.5, abs=1e-14)
    assert row_sums == pytest.approx(c, abs=1e-14)
    if order >= 3:
        assert dot(b, tuple(x * x for x in c)) == pytest.approx(1.0 / 3.0, abs=1e-14)
        a_c = tuple(dot(row, c) for row in tableau.A)
        assert dot(b, a_c) == pytest.approx(1.0 / 6.0, abs=1e-14)


@IMPLICIT
def test_an_implicit_tableau_is_stiffly_accurate_and_not_explicit(
    tableau: ButcherTableau, order: int
) -> None:
    assert tableau.stiffly_accurate
    assert not tableau.explicit
    assert (
        resolve_tableau(f"{'lobatto_iiic' if order == 2 else 'radau_iia'}_2") is tableau
    )


def test_the_explicit_tableaux_are_explicit_and_not_stiffly_accurate() -> None:
    assert all(t.explicit for t in (EULER, MIDPOINT, HEUN, RK4))
    assert not any(t.stiffly_accurate for t in (EULER, MIDPOINT, RK4))


def test_the_explicit_step_refuses_an_implicit_tableau() -> None:
    y0 = torch.tensor([1.0])

    with pytest.raises(ValueError, match="explicit"):
        rk_step(y0, lambda y: -y, 0.1, tableau=RADAU_IIA_2)
