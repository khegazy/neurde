# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/error_models.py`: the error and stability models of the lattice Boltzmann
method.

The closed forms are checked at values typed from their definitions, and the stability
scan against the speed the theory gives as its limit: ``(sqrt(3) - 1) c_s`` for a
second-order equilibrium [@Wissocq2020], which [@Sterling1996] finds numerically as 0.42
on the square lattice.
"""

from __future__ import annotations

import math

import pytest
from neurde.lattice.velocity_set import velocity_set
from neurde.units import error_models

THETA = 1.0 / 3.0
D2Q9 = velocity_set("D2Q9")
LINKS = D2Q9.links or ()
MODES = 24
"""Wavenumbers per axis of the scans: coarse enough for a quick test, fine away from
tau = 1/2."""
CEILING = (math.sqrt(3.0) - 1.0) / math.sqrt(3.0)


def test_a_mach_of_a_tenth_is_a_half_percent_density_variation() -> None:
    speed = 0.1 * math.sqrt(THETA)
    assert error_models.lattice_mach(speed, THETA) == pytest.approx(0.1, rel=1e-14)
    assert error_models.compressibility_error(speed, THETA) == pytest.approx(
        0.005, rel=1e-14
    )


@pytest.mark.parametrize("tolerance", [1e-4, 5e-3, 0.02])
def test_the_speed_for_a_compressibility_tolerance_inverts_the_error(
    tolerance: float,
) -> None:
    speed = error_models.speed_for_compressibility(tolerance, THETA)
    assert error_models.compressibility_error(speed, THETA) == pytest.approx(
        tolerance, rel=1e-13
    )


def test_the_stable_speed_is_the_critical_mach_in_cells_per_step() -> None:
    assert error_models.stable_speed(THETA) == pytest.approx(CEILING, rel=1e-14)
    assert CEILING == pytest.approx(0.42265, abs=1e-5)


def test_bgk_is_stable_below_the_critical_speed_and_unstable_above() -> None:
    args = (LINKS, D2Q9.weights, THETA, 1.0)
    assert error_models.bgk_is_stable(*args, [0.40, 0.0], modes=MODES)
    assert not error_models.bgk_is_stable(*args, [0.45, 0.0], modes=MODES)


def test_the_stable_speed_of_bgk_saturates_at_the_critical_speed() -> None:
    saturated = error_models.bgk_stable_speed(LINKS, D2Q9.weights, THETA, 1.5)
    assert saturated == pytest.approx(CEILING, abs=2e-3)


def test_the_stable_speed_of_bgk_rises_with_the_time_scale() -> None:
    speeds = [
        error_models.bgk_stable_speed(LINKS, D2Q9.weights, THETA, tau, modes=MODES)
        for tau in (0.51, 0.55, 0.6, 0.7, 0.8)
    ]
    assert speeds == sorted(speeds)
    assert speeds[0] < 0.5 * CEILING < speeds[-1] <= CEILING + 1e-3


def test_the_least_time_scale_inverts_the_stable_speed() -> None:
    speed = 0.2
    tau = error_models.bgk_min_time_scale(
        LINKS, D2Q9.weights, THETA, speed, modes=MODES
    )
    assert 0.5 < tau < 0.6
    below = error_models.bgk_stable_speed(
        LINKS, D2Q9.weights, THETA, tau - 2e-3, modes=MODES
    )
    above = error_models.bgk_stable_speed(
        LINKS, D2Q9.weights, THETA, tau + 2e-3, modes=MODES
    )
    assert below < speed < above


def test_a_speed_above_the_critical_one_has_no_stable_time_scale() -> None:
    with pytest.raises(ValueError, match="no time scale stabilizes"):
        error_models.bgk_min_time_scale(
            LINKS, D2Q9.weights, THETA, 1.1 * CEILING, modes=MODES
        )


@pytest.mark.parametrize(
    ("tau", "slip"),
    [(0.6, -0.00370), (0.8, -0.00203), (1.0, 0.00130), (1.5, 0.01693)],
)
def test_the_bounce_back_slip_is_what_a_d2q9_poiseuille_run_measures(
    tau: float, slip: float
) -> None:
    """Slip over the centreline velocity of a 16-cell BGK channel with halfway bounce-
    back and Guo forcing, measured to five digits."""
    assert error_models.bounce_back_slip(tau, 16) == pytest.approx(slip, abs=6e-6)


def test_the_bounce_back_slip_vanishes_at_the_calibrated_time_scale() -> None:
    tau = 0.5 + math.sqrt(3.0 / 16.0)
    assert error_models.bounce_back_slip(tau, 20) == pytest.approx(0.0, abs=1e-15)
    assert tau == pytest.approx(0.9330, abs=1e-4)


def test_the_slip_falls_as_the_square_of_the_width() -> None:
    assert error_models.bounce_back_slip(1.2, 32) == pytest.approx(
        error_models.bounce_back_slip(1.2, 16) / 4.0, rel=1e-14
    )


def test_the_kolmogorov_length_is_re_to_the_minus_three_quarters_of_the_scale() -> None:
    assert error_models.kolmogorov_ratio(1e4) == pytest.approx(1e-3, rel=1e-12)
    assert error_models.kolmogorov_points(1e4, 1.0) == pytest.approx(1e3, rel=1e-12)
    assert error_models.kolmogorov_points(1e4, 2.1) == pytest.approx(1e3 / 2.1)
