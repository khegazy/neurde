# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The monotonicity-preserving (MP) reconstruction of any odd order.

:mod:`neurde.solver.finite_volume.reconstruction.schemes` imports it. It joins the polynomial of
``teno.py`` to the MP constraint of ``edges.py``, which knows no profile.

The profile is the polynomial through the cells, with its face values held by the MP
constraint of [@Suresh1997].

The linear scheme of ``K`` cells (``K`` odd) is the polynomial of degree ``K - 1`` through
them (:func:`~neurde.solver.finite_volume.reconstruction.teno.polynomial_terms`). It has order ``K``
at the faces and inside the cell. The MP constraint
(:func:`~neurde.solver.finite_volume.reconstruction.edges.mp_limit`) acts on the values of the
polynomial at the faces. It reads the five cells around the face, whatever ``K``. It keeps
those values from ringing at a discontinuity.

The constraint can leave both face values as they are. A smooth flow does this for the
whole of a smooth extremum. The profile is then the polynomial itself, of order ``K`` in
the whole cell.

The constraint can bring either value to a bound. The profile is then the parabola of the
average of the cell and the two limited values, as in the original MP scheme. The
polynomial that gave the face values is not held between the faces. Reading it there at a
shock or at a spike would give back a bump that the limiter had just removed. A spike is a
local extremum, whose faces the constraint brings to the value of the cell itself.

One option was tried and not kept. It added to the polynomial the one parabola of no
average that gives it the limited values at the faces. That keeps the order of the
polynomial near the clip, but it does not keep the monotonicity.

A profile that always joined the two limited face values with the average in a parabola
would be third order inside the cell. A reconstruction read at the foot of a characteristic
would have the error of a third-order scheme where the face values are of fifth order. So
would one integrated over a swept interval. This is why the polynomial is the profile
where nothing is limited.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import torch

from neurde.solver.finite_volume.reconstruction.edges import MP_ALPHA, mp_limit
from neurde.solver.finite_volume.reconstruction.profile import Profile
from neurde.solver.finite_volume.reconstruction.teno import (
    polynomial_terms,
    window_radius,
)
from neurde.utils.compile import cached_compiled, compile_enabled

Tensor = torch.Tensor

MIN_POINTS = 5
"""
The least number of cells of an MP scheme.

The constraint reads five cells.
"""

kernel_cache: dict[tuple[int, float], Callable[..., list[Tensor]]] = {}
"""The compiled :func:`monotone_terms` of each scheme, by its points and ``alpha``."""


def monotone_terms(cells: Sequence[Tensor], points: int, alpha: float) -> list[Tensor]:
    """
    Compute the coefficients of ``x^n``, ``n = 1 .. points - 1``, of the MP profile.

    The profile is that of the middle cell. The function takes tensors alone, so that a compiled step fuses it.

    Args:
        cells: The ``points`` cell averages around the middle cell, in order along the axis.
        points: The number of cells of the scheme, odd and at least five.
        alpha: The reach of the upper limit of the MP constraint.

    Returns:
        The coefficients, from ``x`` up, as tensors of the shape of one cell.
    """
    radius = window_radius(points)
    mean = cells[radius]
    terms = polynomial_terms(cells, points)
    polynomial = Profile(mean, terms[0], terms[1], tuple(terms[2:]))
    around = cells[radius - 2 : radius + 3]
    unlimited_high, unlimited_low = polynomial.at(0.5), polynomial.at(-0.5)
    high, low = mp_limit(unlimited_high, unlimited_low, around, alpha)
    limited = (high != unlimited_high) | (low != unlimited_low)
    return [
        torch.where(limited, high - low, terms[0]),
        torch.where(limited, 3.0 * (low + high - 2.0 * mean), terms[1]),
        *(torch.where(limited, 0.0, term) for term in terms[2:]),
    ]


def monotone_profile(
    cells: Sequence[Tensor], points: int, alpha: float = MP_ALPHA
) -> Profile:
    """
    Build the MP profile of the middle cell of an odd number of cells.

    Args:
        cells: The ``points`` cell averages in order along the axis, tensors of one shape.
        points: The number of cells, odd and at least five.
        alpha: The reach of the upper limit of the MP constraint, default
            :data:`~neurde.solver.finite_volume.reconstruction.edges.MP_ALPHA`.

    Returns:
        The profile of the middle cell.

    Raises:
        ValueError: If ``points`` is even or below five, or ``cells`` does not have
            ``points`` entries.
    """
    if points < MIN_POINTS or points % 2 == 0:
        raise ValueError(f"MP has an odd number of points, at least five, got {points}")
    if len(cells) != points:
        raise ValueError(f"MP{points} reads {points} cells, got {len(cells)}")
    make = functools.partial(monotone_terms, points=points, alpha=alpha)
    kernel = (
        cached_compiled(kernel_cache, (points, alpha), lambda: make, dynamic=True)
        if compile_enabled()
        else make
    )
    terms = kernel(cells)
    return Profile(cells[points // 2], terms[0], terms[1], tuple(terms[2:]))
