# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The monotonicity-preserving constraint of Suresh & Huynh on one face, written as the
paper has it (:func:`neurde.solver.finite_volume.reconstruction.edges.mp_limit` applies it to the
two faces of a cell and shares what they have in common)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from neurde.solver.finite_volume.reconstruction.edges import (
    MP_ALPHA,
    median,
    minmod,
    minmod4,
)

Tensor = torch.Tensor


def mp_limit_face(
    face: Tensor, cells: Sequence[Tensor], alpha: float = MP_ALPHA
) -> Tensor:
    """
    *face*, a value at the face ``j + 1/2``, held by the constraint on the five *cells*
    ``f_{j-2} ..

    f_{j+2}`` around it; the face ``j - 1/2`` is the same on the reversed
    cells.
    """
    f_m2, f_m1, f_0, f_p1, f_p2 = cells
    monotone = f_0 + minmod(f_p1 - f_0, alpha * (f_0 - f_m1))
    second_m, second_0, second_p = (
        f_m2 - 2.0 * f_m1 + f_0,
        f_m1 - 2.0 * f_0 + f_p1,
        f_0 - 2.0 * f_p1 + f_p2,
    )
    curvature_high = minmod4(
        4.0 * second_0 - second_p, 4.0 * second_p - second_0, second_0, second_p
    )
    curvature_low = minmod4(
        4.0 * second_m - second_0, 4.0 * second_0 - second_m, second_m, second_0
    )
    upper = f_0 + alpha * (f_0 - f_m1)
    middle = 0.5 * (f_0 + f_p1) - 0.5 * curvature_high
    large_curvature = f_0 + 0.5 * (f_0 - f_m1) + (alpha / 3.0) * curvature_low
    lowest = torch.maximum(
        torch.minimum(torch.minimum(f_0, f_p1), middle),
        torch.minimum(torch.minimum(f_0, upper), large_curvature),
    )
    highest = torch.minimum(
        torch.maximum(torch.maximum(f_0, f_p1), middle),
        torch.maximum(torch.maximum(f_0, upper), large_curvature),
    )
    return torch.where(
        (face - f_0) * (face - monotone) <= 0.0, face, median(face, lowest, highest)
    )
