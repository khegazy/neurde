# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coefficients of the finite-volume BGK trapezoid, as maps of one step rate.

The file holds the three pairs ``(a, b)`` of the collide, the bar-plus and the recovery of
the interface populations. It is a separate file because ``collision.py`` and the DUGKS
transport (``bar_plus.py`` and the face-pass ``finalize.py``) all import them. The file
imports only ``torch``, so the transport does not import the collide.

The method is that of [@Kallikounis2022]. The collide ([@Kallikounis2022, Eqs. 42-43]),
the bar-plus ([@Kallikounis2022, Eq. 46]) and the recovery of the interface populations
([@Kallikounis2022, Eq. 45]) are each ``a x + b x_eq`` of a population ``x`` and its
equilibrium.
The numbers ``a`` and ``b`` are functions of the one number ``omega = dt / (t + dt / 2)``
(:func:`~neurde.units.relaxation.step_rate`). It is the rate that the lattice's BGK takes
at ``dt = 1``. Each pair sums to 1. A state at equilibrium therefore stays there, and the
mass of a population is kept when its equilibrium has it.

A population with a relaxation time of its own, such as the heat flux or a magnetic
field, takes the pair of that time.
"""

from __future__ import annotations

import torch

Tensor = torch.Tensor


def collide_coefficients(omega: Tensor) -> tuple[Tensor, Tensor]:
    """
    Return ``(a, b)`` of the collide of the cell's transformed populations.

    The coefficients are ``b = omega`` and ``a = 1 - omega = (2 t - dt) / (2 t + dt)``
    [@Kallikounis2022, Eqs. 42-43]. Here ``t`` is the viscous time and ``dt`` is the step.

    Each of the two, rounded on its own, is off by up to half an ulp. The floats then sum
    to ``1 +- 1e-16`` whatever fp addition says. Every step multiplies the mass of a
    uniform-``t`` box by that factor (+8e-17 a step at ``tau = 0.55``, ``dt = 0.15``).
    The function keeps whichever of the two is at least 1/2 as computed. The other is its
    complement, ``1 - x``, which is exact for ``x`` in ``[1/2, 2]``. This is Sterbenz's
    lemma [@Sterbenz1974]: for binary floats with ``y / 2 <= x <= 2 y``, the difference
    ``x - y`` is representable. So
    ``a + b == 1`` exactly. Also ``a < 1`` and ``b < 2`` for every ``t > 0``.

    Args:
        omega: The step rate ``dt / (t + dt / 2)``, of any shape.

    Returns:
        The pair ``(a, b)``, each of the shape of *omega*.
    """
    a = 1.0 - omega
    return a, torch.where(omega >= 0.5, omega, 1.0 - a)


def bar_plus_coefficients(omega: Tensor) -> tuple[Tensor, Tensor]:
    """
    Return ``(a, b)`` of the bar-plus from the transformed populations.

    The coefficients fuse [@Kallikounis2022, Eqs. 39, 46]. They are ``b = 3 omega / 4`` and
    ``a = (4 t - dt) / (2 (2 t + dt))``.

    Args:
        omega: The step rate ``dt / (t + dt / 2)``, of any shape.

    Returns:
        The pair ``(a, b)``, each of the shape of *omega*.
    """
    b = 0.75 * omega
    return 1.0 - b, b


def recovery_coefficients(omega: Tensor) -> tuple[Tensor, Tensor]:
    """
    Return ``(a, b)`` of the raw interface populations from the bar variable.

    The coefficients are ``a = 1 / (1 + alpha)`` and ``b = alpha / (1 + alpha)`` with
    ``alpha = dt / (4 t)`` [@Kallikounis2022, Eq. 45]. In the cell's step rate they are
    ``(4 - 2 omega) / (4 - omega)`` and ``omega / (4 - omega)``. The interface variable is
    the half step ``h = dt / 2``.

    Args:
        omega: The step rate ``dt / (t + dt / 2)`` of the cell, of any shape.

    Returns:
        The pair ``(a, b)``, each of the shape of *omega*.
    """
    denominator = 4.0 - omega
    return (4.0 - 2.0 * omega) / denominator, omega / denominator
