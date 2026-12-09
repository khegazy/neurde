# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The speeds of the waves of an exact MHD Riemann solution, for the tests that check them.

The solution holds its waves in the scaled units of the solver. This oracle reads the
range of speeds of each wave back in the units of the problem, to compare with published
values and with the speeds that the sampled profile shows.
"""

from __future__ import annotations

from neurde.reference.riemann.mhd_1d import MhdRiemannSolution, WaveKind


def wave_speeds(
    solution: MhdRiemannSolution,
) -> tuple[tuple[WaveKind, float, float], ...]:
    """
    Return the kind and the range of speeds of each wave, from left to right.

    Args:
        solution: The exact solution.

    Returns:
        One ``(kind, slowest, fastest)`` for each wave, where the two speeds are equal
        for a discontinuity. They are in the units of the problem.
    """
    speed = solution.scales[1]
    return tuple(
        (w.kind, w.speed_low * speed, w.speed_high * speed) for w in solution.waves
    )
