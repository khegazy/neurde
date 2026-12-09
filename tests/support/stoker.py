# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Stoker's solution of the shallow-water dam break: a column of depth ``h_left`` against
one of depth ``h_right`` at rest (the high side on the right of the dam at ``x0``).

A rarefaction fan runs into the deep side, a shock into the shallow one, and between them
the depth is the plateau ``h_m`` that joins the fan's Riemann invariant to the shock's
jump (Stoker 1957, ``Water Waves``, Sec. 10.1). The oracle of a test, not a solver.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq


def stoker_depth(
    x: np.ndarray, t: float, *, g: float, h_deep: float, h_shallow: float, x0: float
) -> np.ndarray:
    """The depth at *x* and time *t* > 0 of the deep column on the right of ``x0``."""
    c_deep = math.sqrt(g * h_deep)

    def mismatch(h: float) -> float:
        return 2.0 * (c_deep - math.sqrt(g * h)) - (h - h_shallow) * math.sqrt(
            g * (h + h_shallow) / (2.0 * h * h_shallow)
        )

    plateau = brentq(mismatch, h_shallow, h_deep)
    plateau_speed = 2.0 * (c_deep - math.sqrt(g * plateau))
    c_plateau = math.sqrt(g * plateau)
    shock = plateau * plateau_speed / (plateau - h_shallow)
    xi = (x0 - x) / t
    depth = np.where(xi < -c_deep, h_deep, 0.0)
    fan = (xi >= -c_deep) & (xi < plateau_speed - c_plateau)
    depth = np.where(fan, (2.0 * c_deep - xi) ** 2 / (9.0 * g), depth)
    depth = np.where((xi >= plateau_speed - c_plateau) & (xi < shock), plateau, depth)
    return np.where(xi >= shock, h_shallow, depth)
