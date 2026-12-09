# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/relaxation.py`: the viscous time, the time scale and the relaxation rate of
a BGK step, for any lattice temperature.

``tau = 1/2 + nu / theta`` is ``time_scale_of(nu / theta)`` and its inverse is
``viscous_time_of(tau) * theta``, for a viscosity (theta_0) or a resistivity (theta_mag)
alike. The discrete form carries Henon's -1/2: ``eta = Theta (tau - 1/2)``
[@Dellar2002, Eqs. 56-57; @Dellar2024, Eq. 24], whereas the continuous
``eta = Theta tau`` would be a different number ([@Saadat2019, Eq. 40] for the momentum
form).
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.units.relaxation import (
    floor_viscous_time,
    relaxation_rate,
    step_rate,
    time_scale_of,
    viscous_time_of,
)
from tests.support import strategies as st_k


@pytest.mark.property
@given(
    transport=st_k.transport_coefficients(),
    theta=st_k.lattice_reference_temperatures(),
)
@settings(max_examples=50)
def test_the_time_scale_and_the_viscous_time_round_trip_the_discrete_relation(
    transport: float, theta: float
) -> None:
    """
    ``viscous_time_of(time_scale_of(nu / theta)) * theta == nu`` for any positive
    nu and theta, with ``nu = theta (tau - 1/2)``.

    The continuous form ``theta tau`` is a genuinely different number: it overshoots by
    ``theta / 2``, so dropping Henon's shift is not a rounding difference.
    """
    tau = time_scale_of(transport / theta)

    assert viscous_time_of(tau) * theta == pytest.approx(
        transport, rel=1e-12, abs=1e-15
    )
    assert transport == pytest.approx(theta * (tau - 0.5), rel=1e-12, abs=1e-15)
    assert theta * tau != pytest.approx(transport)


@pytest.mark.property
@given(transport=st_k.transport_coefficients())
@settings(max_examples=50)
def test_tau_on_a_third_lattice_is_three_nu_plus_one_half(transport: float) -> None:
    """
    On a theta_0 = 1/3 lattice ``tau = 1/2 + nu (1/theta_0)`` is the historical ``3 nu +
    1/2``, to the last bit.

    Several physics once wrote that constant, which silently assumes theta_0 = 1/3;
    ``1/float64(1/3)`` rounds to exactly 3.
    """
    assert time_scale_of(transport / (1.0 / 3.0)) == pytest.approx(
        3.0 * transport + 0.5, rel=1e-15, abs=0.0
    )


DTYPES = (torch.float64, torch.float32)
STEPS = (1e-30, 1e-3, 1.0)


@pytest.mark.property
@pytest.mark.parametrize("dtype", DTYPES, ids=("fp64", "fp32"))
@pytest.mark.parametrize("dt", STEPS)
@given(share=st_k.finite_floats(-3.0, 4.0))
@settings(max_examples=50)
def test_the_floored_viscous_time_is_valid_and_untouched_above_the_floor(
    dtype: torch.dtype, dt: float, share: float
) -> None:
    """
    ``t >= eps dt`` after the floor, ``t`` itself where it was above (bit for bit), and
    ``|1 - omega| <= 1`` of the step it gives, whatever the sign of what was asked: the
    collide factor of a trapezoid step has modulus at most one exactly for ``t >= 0``.

    The asked times are the floor times *share* (from below zero to above it) and
    *share* itself, a viscous time of order one beside a step as short as ``1e-30``.
    """
    eps = torch.finfo(dtype).eps
    floor = torch.tensor(eps * dt, dtype=dtype)
    step = torch.tensor(dt, dtype=dtype)
    asked = torch.stack([share * floor, torch.tensor(share, dtype=dtype), -floor])

    kept = floor_viscous_time(asked, eps, step)

    assert bool((kept >= floor).all())
    above = asked > floor
    assert torch.equal(kept[above], asked[above])
    assert bool((torch.abs(1.0 - step_rate(kept, step)) <= 1.0).all())


@pytest.mark.parametrize("dt", STEPS)
def test_the_floor_follows_the_step_it_is_taken_at(dt: float) -> None:
    """The same viscous time is above the floor of a short step and under that of a step
    that is ``1 / eps`` of it times longer: the bound is a share of ``dt``."""
    eps = torch.finfo(torch.float64).eps
    asked = torch.tensor([4.0 * eps * dt], dtype=torch.float64)

    short = floor_viscous_time(asked, eps, dt)
    long = floor_viscous_time(asked, eps, 16.0 * dt)

    assert torch.equal(short, asked)
    assert float(long) == eps * 16.0 * dt


def test_a_time_below_zero_has_a_collide_factor_beyond_minus_one() -> None:
    """Why the bound is ``t >= 0``: at ``t = 0`` the factor is ``-1``, below it the non-
    equilibrium modes grow, and the floor keeps ``omega`` under two."""
    times = torch.tensor([-0.01, 0.0, 0.01], dtype=torch.float64)

    factor = 1.0 - step_rate(times, 1.0)

    assert float(factor[0]) < -1.0
    assert float(factor[1]) == -1.0
    assert float(factor[2]) > -1.0
    kept = floor_viscous_time(times, torch.finfo(torch.float64).eps)
    assert bool((torch.abs(1.0 - step_rate(kept, 1.0)) <= 1.0).all())


@pytest.mark.property
@given(share=st_k.finite_floats(1e-6, 5.0), dt=st_k.finite_floats(1e-3, 4.0))
@settings(max_examples=50)
def test_the_viscous_time_inverts_the_time_scale_at_any_step(
    share: float, dt: float
) -> None:
    """``tau = t + dt / 2`` and ``t = tau - dt / 2`` are one relation, at the lattice's
    step and at a finite-volume one."""
    time = torch.tensor(share, dtype=torch.float64)

    tau = time_scale_of(time, dt)

    assert float(tau) == pytest.approx(share + 0.5 * dt, rel=1e-15)
    assert float(viscous_time_of(tau, dt)) == pytest.approx(share, rel=1e-12, abs=1e-15)


@pytest.mark.property
@given(share=st_k.finite_floats(1e-6, 5.0))
@settings(max_examples=50)
def test_the_rate_of_a_viscous_time_at_the_lattice_step_is_one_over_its_time_scale(
    share: float,
) -> None:
    """``step_rate(t, 1)`` is the lattice's ``omega = 1 / tau`` of ``tau = 1/2 + t``,
    bit for bit: the two solvers' rates are one definition."""
    time = torch.tensor(share, dtype=torch.float64)

    assert torch.equal(step_rate(time), relaxation_rate(time_scale_of(time)))
