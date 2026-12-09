# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coefficients of the finite-volume BGK trapezoid
(`neurde/solver/finite_volume/collision/relaxation.py`) and the step rate they are functions of
(`neurde/units/relaxation.py`).

The collide [@Kallikounis2022, Eqs. 42-43], the bar-plus [@Kallikounis2022, Eqs. 39, 46]
and the recovery of the interface populations [@Kallikounis2022, Eq. 45] are each written
here in the relaxation time ``t`` and the step ``dt`` the paper states them in.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch
from neurde.solver.finite_volume.collision.relaxation import (
    bar_plus_coefficients,
    collide_coefficients,
    recovery_coefficients,
)
from neurde.units.relaxation import source_share, step_rate

TAU = torch.tensor([1e-6, 0.05, 0.3, 2.0, 1e4], dtype=torch.float64)


@pytest.mark.parametrize("as_tensor", (False, True), ids=("float-dt", "tensor-dt"))
def test_the_collide_coefficients_are_those_of_eqs_42_43(as_tensor: bool) -> None:
    dt = torch.tensor(0.2, dtype=torch.float64) if as_tensor else 0.2

    a, b = collide_coefficients(step_rate(TAU, dt))

    torch.testing.assert_close(
        a, (2.0 * TAU - 0.2) / (2.0 * TAU + 0.2), rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(b, 2.0 * 0.2 / (2.0 * TAU + 0.2), rtol=1e-12, atol=0)


@pytest.mark.parametrize("dt", (0.01, 0.2, 1.5))
def test_the_bar_plus_coefficients_are_the_fused_eqs_39_and_46(dt: float) -> None:
    """``(4 t - dt) / (2 (2 t + dt))`` on the transformed population and ``3 dt / (2 (2 t
    + dt))`` on the equilibrium (`test_bar_plus.py` takes the two paper steps in turn)."""
    a, b = bar_plus_coefficients(step_rate(TAU, dt))

    torch.testing.assert_close(
        a, (4.0 * TAU - dt) / (2.0 * (2.0 * TAU + dt)), rtol=1e-12, atol=1e-14
    )
    torch.testing.assert_close(
        b, 3.0 * dt / (2.0 * (2.0 * TAU + dt)), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("dt", (0.01, 0.2, 1.5))
def test_the_recovery_coefficients_invert_eq_45_at_the_half_step(dt: float) -> None:
    """``1 / (1 + alpha)`` on the bar variable and ``alpha / (1 + alpha)`` on the
    equilibrium, ``alpha = h / (2 t)`` with ``h = dt / 2``."""
    alpha = dt / (4.0 * TAU)

    a, b = recovery_coefficients(step_rate(TAU, dt))

    # ``a`` ~ 4 t / dt is a difference of two numbers near 2 when t << dt: absolute
    # to a few ulp of 1, which the term it multiplies (the bar variable) can bear
    torch.testing.assert_close(a, 1.0 / (1.0 + alpha), rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(b, alpha / (1.0 + alpha), rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "coefficients",
    (collide_coefficients, bar_plus_coefficients, recovery_coefficients),
)
def test_each_pair_of_coefficients_leaves_an_equilibrium_where_it_is(
    coefficients,
) -> None:
    omega = step_rate(TAU, 0.2)

    a, b = coefficients(omega)

    torch.testing.assert_close(a + b, torch.ones_like(TAU), rtol=1e-14, atol=1e-14)


def test_the_collide_coefficients_sum_to_one_exactly() -> None:
    """
    The two floats, not their fp sum: each rounded alone, ``a + b`` is off by up to an
    ulp (+8e-17 at ``tau = 0.554``, ``dt = 0.15``), and a collide ``a f + b feq`` of
    populations with ``sum feq = sum f`` then multiplies the mass of a box by it every
    step.

    Checked in exact rational arithmetic, for ``tau`` from far below ``dt`` (where
    ``a`` is negative) to far above it.
    """
    tau = torch.logspace(-4, 3, 400, dtype=torch.float64)

    for dt in (0.15, 0.2, 1e-3, 3.7e-6):
        a, b = collide_coefficients(step_rate(tau, dt))

        offsets = [
            Fraction(x) + Fraction(y) - 1
            for x, y in zip(a.tolist(), b.tolist(), strict=True)
        ]
        assert all(offset == 0 for offset in offsets), (dt, max(offsets))


@pytest.mark.parametrize("dt", (0.01, 1.0, 1.5))
def test_the_source_share_is_what_a_step_delivers_of_a_source(dt: float) -> None:
    """``2 t / (2 t + dt)``, which is ``1 - omega / 2`` and, at ``dt = 1``, the Guo
    prefactor ``1 - 1 / (2 tau)`` of the lattice (``tau = t + 1/2``); accurate when ``t``
    is far below ``dt``, and in floats as well."""
    share = source_share(TAU, dt)

    torch.testing.assert_close(share, 2.0 * TAU / (2.0 * TAU + dt), rtol=1e-12, atol=0)
    torch.testing.assert_close(
        share, 1.0 - 0.5 * step_rate(TAU, dt), rtol=1e-8, atol=1e-12
    )
    if dt == 1.0:
        torch.testing.assert_close(
            share, 1.0 - 0.5 / (TAU + 0.5), rtol=1e-8, atol=1e-12
        )
        assert source_share(0.3) == pytest.approx(1.0 - 0.5 / 0.8, rel=1e-15)


def test_the_step_rate_is_the_lattices_inverse_tau_at_unit_step() -> None:
    """``dt / (t + dt / 2)``; ``1 / tau`` with ``tau = t + 1/2`` at ``dt = 1``."""
    torch.testing.assert_close(step_rate(TAU, 1.0), 1.0 / (TAU + 0.5))
    torch.testing.assert_close(step_rate(TAU, 0.2), 0.2 / (TAU + 0.1))


@pytest.mark.parametrize(
    "coefficients",
    (collide_coefficients, bar_plus_coefficients, recovery_coefficients),
)
@pytest.mark.parametrize("dt", (1e-30, 1e-3, 1.0))
def test_each_pair_of_coefficients_is_finite_at_zero_viscous_time(
    coefficients, dt: float
) -> None:
    """``omega = 2`` at ``t = 0``: every coefficient is written in the rate, so the
    inviscid step is defined and the floor above it is a validity bound, not a repair of
    a singularity."""
    omega = step_rate(torch.zeros(3, dtype=torch.float64), dt)

    a, b = coefficients(omega)

    assert torch.equal(omega, torch.full_like(omega, 2.0))
    assert bool(torch.isfinite(a).all())
    assert bool(torch.isfinite(b).all())
