# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a mean flow switches on in the multipole sources [@Xiao2025, Eqs. 12-14, 19-20].

The paper's cases are all at rest; the terms that carry a velocity (``q u`` in the momentum
equation, ``Q u F`` in the force kernel) are derived but not exercised there. Two checks, on
every physics that carries the sources, with the fluid moving at ``U = 0.06 = 0.10 c_s``:

- a mass source injects momentum with it: ``d(sum rho u) = U d(sum rho)`` (Eq. 20's ``q u``);
- a dipole's wave is convected: its wavelength along the flow is ``(c_s +- U) / f``, so the
  phase lag over a fixed distance is ``c_s / (c_s +- U)`` of its value at rest.
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.support.acoustic_standing_wave import SOUND_SPEED
from tests.support.multipole import (
    CENTER,
    PHYSICS,
    harmonic_coefficients,
    sinusoidal_source,
    source_run,
)

MEAN_FLOW = 0.06
OMEGA = 0.15
NEAR, FAR = 14, 30
CONVECTION_TOLERANCE = 0.02


@pytest.mark.parametrize("physics", sorted(PHYSICS))
def test_a_mass_source_in_a_uniform_flow_carries_its_momentum(physics: str) -> None:
    results = source_run(
        physics,
        sinusoidal_source(
            "monopole", amplitude=1e-3, omega=0.05, width=2.0, ramp_periods=0.3
        ),
        steps=80,
        mean_velocity=MEAN_FLOW,
    )

    density = results["density"][0, 0].double().numpy()
    velocity = results["velocity"][0].double().numpy()
    mass = density.sum(axis=(-2, -1))
    momentum = (density * velocity[0]).sum(axis=(-2, -1))
    transverse = (density * velocity[1]).sum(axis=(-2, -1))
    injected_mass = mass[-1] - mass[0]
    injected_momentum = momentum[-1] - momentum[0]

    assert injected_mass > 0.1
    assert injected_momentum / injected_mass == pytest.approx(MEAN_FLOW, rel=1e-3)
    assert abs(transverse[-1] - transverse[0]) < 1e-9


def phase_lag(density: np.ndarray, side: int) -> float:
    """The phase the wave accrues from ``NEAR`` to ``FAR`` cells out on *side* of the
    source."""
    near = harmonic_coefficients(density[:, CENTER + side * NEAR, CENTER] - 1.0, OMEGA)
    far = harmonic_coefficients(density[:, CENTER + side * FAR, CENTER] - 1.0, OMEGA)
    return float((np.arctan2(*near[::-1]) - np.arctan2(*far[::-1])) % (2.0 * np.pi))


@pytest.mark.parametrize(
    "physics",
    [
        pytest.param(name, marks=pytest.mark.slow)
        if name == "weakly_compressible_entropic"
        else name
        for name in sorted(PHYSICS)
    ],
)
def test_a_dipole_wave_is_convected_by_the_mean_flow(physics: str) -> None:
    source = sinusoidal_source(
        "dipole", amplitude=1e-3, omega=OMEGA, width=2.0, direction=[1.0, 0.0]
    )

    at_rest = source_run(physics, source, steps=190)["density"][0, 0].double().numpy()
    moving = (
        source_run(physics, source, steps=190, mean_velocity=MEAN_FLOW)["density"][0, 0]
        .double()
        .numpy()
    )

    downstream = phase_lag(moving, +1) / phase_lag(at_rest, +1)
    upstream = phase_lag(moving, -1) / phase_lag(at_rest, -1)
    assert downstream == pytest.approx(
        SOUND_SPEED / (SOUND_SPEED + MEAN_FLOW), rel=CONVECTION_TOLERANCE
    )
    assert upstream == pytest.approx(
        SOUND_SPEED / (SOUND_SPEED - MEAN_FLOW), rel=CONVECTION_TOLERANCE
    )
