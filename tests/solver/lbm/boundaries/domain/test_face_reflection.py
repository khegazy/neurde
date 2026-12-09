# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a domain face does to a wave that reaches it: the reflection coefficient of a plane
acoustic pulse, on a real solver run through the production driver.

This is the physical test of a boundary condition for acoustics, and what tells a free
surface from a zero-gradient edge: a free surface (``p' = 0``) reflects with ``-1``, a rigid
wall with ``+1``, an absorber with ``0``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.reflection import plane_pulse_reflection

WAVELENGTH_46_CELLS = 0.0125
"""Cycles per step: 46 cells to the wavelength at the lattice sound speed, resolved."""


@pytest.mark.slow
def test_a_pressure_outlet_is_a_free_surface(tmp_path: Path) -> None:
    """Prescribing the rest density on the face holds ``p' = 0`` there: the pulse comes
    back inverted at nearly full strength."""
    coefficient = plane_pulse_reflection(
        "type: pressure_outlet, mass: 1.0",
        frequency=WAVELENGTH_46_CELLS,
        tmp_path=tmp_path,
    )

    assert coefficient == pytest.approx(-0.96, abs=0.05)


@pytest.mark.slow
def test_a_zero_gradient_face_is_not_a_free_surface(tmp_path: Path) -> None:
    """
    The ``neuman`` face copies its neighbour's populations.

    It is neither a free
    surface nor a rigid wall: it gives back about a quarter of the pulse, inverted.
    """
    coefficient = plane_pulse_reflection(
        "type: neuman", frequency=WAVELENGTH_46_CELLS, tmp_path=tmp_path
    )

    assert coefficient == pytest.approx(-0.26, abs=0.06)
