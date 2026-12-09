# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
TENO with THINC: a hyperbolic-tangent step in the cells that hold a discontinuity.

:mod:`neurde.solver.finite_volume.reconstruction.schemes` imports it. It is separate from ``teno.py``,
which holds the polynomial and the TENO selection that this file builds on. The source is [@Takagi2023, Sec. 3].

A TENO scheme keeps the stencils that a discontinuity does not cross. This ENO-like choice
smears a contact over a long advection. THINC replaces the profile of a cell by
``f_a + f_d tanh(beta (X - d))``, with ``X = x + 1/2`` [@Takagi2023, Eq. 2.19]. THINC is the scheme of
[@Xiao2005]. Here ``f_a`` and
``f_d`` are the mean and half the difference of the two neighbours. The position of the
jump that gives the cell its average is
``d = 1/2 + ln((1 - T2/T1) / (1 + T2/T1)) / (2 beta)`` ([@Takagi2023, Eq. 2.20], whose ``1/2`` the text
layer of the PDF drops). The step is monotone and lies between the neighbours. ``beta``
sets how sharp it is.

The step needs the cell to hold the discontinuity, which a polynomial scheme does not say.
The cut-off flags ``delta_1`` and ``delta_2`` say on which side of a cell a discontinuity
lies. They are the flags of the two candidates of width three that lie downwind and upwind
of the face. The criterion is:

``zeta_i = 2`` if both are cut. It is ``1`` if only the downwind one is cut, a
discontinuity to the right of the cell. It is ``-1`` if only the upwind one is cut, a
discontinuity to the left. Otherwise it is ``0`` [@Takagi2023, Eq. 3.1].
A cell holds a discontinuity when its own ``zeta`` is zero, so that neither flag crosses
it. There must also be one to its left and one to its right within ``reach`` cells
[@Takagi2023, Eq. 3.2].
The paper uses ``reach = 3``. The more compact criterion of [@Yang2026] uses ``2``. It is the default, see :data:`THINC_REACH`.

A cell can hold a discontinuity while its neighbours are not monotone about it,
``(f_{i+1} - f_i)(f_i - f_{i-1}) <= 0``. No tanh can have its average then. The profile is
flat, the first-order reconstruction of the paper.

The ``zeta`` of a cell comes from the window of the TENO scheme centred on it. A population
is no characteristic variable. So the criterion is applied once for each cell, to the
observables of the gas (:func:`discontinuity_field`, on the density and the pressure, see
:mod:`neurde.solver.finite_volume.transport.discontinuities`). It is not applied to each population
in the window of each face. The scale separation compares the differences of a field with
its own size, so it also flags the noise of a nearly uniform field. A cell counts only when
its window spans :data:`THINC_SIGNIFICANCE` of the range of the field. The flags of a cell
are the same for the profile of every population, whatever frame a face reads them in. The
reconstruction takes them (:func:`thinc_profile`) and reads no more cells than ``teno<K>``.

The flags of the paper are those of the reconstruction biased toward the high face. A cell
holds a discontinuity when that criterion and its mirror image both say so. The mirror
image is the same criterion on the reversed cells, the flags of the reconstruction biased
toward the low face. Then the profile of the reversed cells is the mirror image of the
profile, and a mirrored problem is mirrored.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import torch

from neurde.solver.finite_volume.reconstruction.profile import Profile, Step
from neurde.solver.finite_volume.reconstruction.teno import (
    TENO_SHARPNESS,
    oriented_terms,
    selection,
    teno_cutoff,
    window_radius,
)
from neurde.utils.compile import cached_compiled, compile_enabled
from neurde.utils.tensor import dtype_eps

Tensor = torch.Tensor

THINC_STEEPNESS = 2.3
"""
``beta``, the steepness of the tanh step. A larger value is a sharper step.

[@Takagi2023] uses 1.8. The value 1.1 is the spectral property of the limiter of van Leer,
and 1.3 is that of superbee. [@Yang2026] ties it to the number of cells that a jump
crosses, and takes 2.3 with the compact criterion. A step of ``beta = 3`` was sharper
still on a scalar. The authors put the onset of anti-diffusion there.
"""

THINC_SIGNIFICANCE = 1e-2
"""
The share of the range of a field that the window of a cell must span.

A discontinuity found in the observables counts only above this share. The density and
the pressure of a smooth vortex carry noise that the scale separation flags as it flags
a shock.
"""

THINC_REACH = 2
"""
The number of cells on either side of a cell that the detecting criterion looks at.

The compact criterion of [@Yang2026] uses 2. The criterion of [@Takagi2023] uses 3. The
wider one let a scalar advected ten times round 100 cells overshoot by 75 %. This holds
for ``teno6`` with ``beta`` 2.3 or 1.8 alike. The compact one overshoots by 7 %, as
``teno6`` does, which overshoots by 8 %. The error is the same or smaller.
"""


def thinc_step(
    left: Tensor, middle: Tensor, right: Tensor, steepness: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Build the tanh profile of the cell *middle* between the cells *left* and *right*.

    The function returns whether a tanh profile with the average of the cell exists, which
    needs the three cells to be strictly monotone. It returns the centre ``f_a``, the
    half-jump ``f_d`` and the position ``d`` of the centre of the jump [@Takagi2023, Eqs. 2.19 and 2.20].
    Where no profile exists, the last three are finite and meaningless.

    Args:
        left: The average of the cell before the middle cell.
        middle: The average of the middle cell.
        right: The average of the cell after the middle cell.
        steepness: The steepness ``beta`` of the step.

    Returns:
        The monotone mask, the centre ``f_a``, the half-jump ``f_d`` and the position ``d``.
    """
    centre = 0.5 * (right + left)
    jump = 0.5 * (right - left)
    scale = torch.maximum(torch.maximum(left.abs(), middle.abs()), right.abs())
    monotone = (right - middle) * (middle - left) > dtype_eps(scale) * scale * scale
    safe_jump = torch.where(monotone, jump, torch.ones_like(jump))
    ratio = torch.tanh(
        0.5 * steepness * torch.where(monotone, (middle - centre) / safe_jump, 0.0)
    ) / math.tanh(0.5 * steepness)
    bound = 1.0 - dtype_eps(scale)
    ratio = ratio.clamp(-bound, bound)
    position = 0.5 + torch.log((1.0 - ratio) / (1.0 + ratio)) / (2.0 * steepness)
    return monotone, centre, jump, position


def discontinuity_mask(
    cells: Sequence[Tensor], points: int, reach: int, cut: float, sharpness: int
) -> Tensor:
    """
    Tell whether the middle of *cells* holds a discontinuity.

    The test is the criterion above and its mirror image on the reversed cells.

    Args:
        cells: The ``2 (points // 2 + reach) + 1`` values around the middle cell, of any one
            quantity, such as a population or a density.
        points: The number of cells of the TENO scheme.
        reach: The number of cells on either side that the criterion looks at.
        cut: The cut-off ``C_T`` of the TENO scheme.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        A boolean mask, true where the middle cell holds a discontinuity.
    """
    r = window_radius(points)
    centre = r + reach

    def holds_a_discontinuity(order: Sequence[Tensor]) -> Tensor:
        def zeta(m: int) -> Tensor:
            window = order[centre + m - r : centre + m + r + 1]
            _, keep = selection(window, points, cut, sharpness)
            downwind, upwind = keep[1] > 0.5, keep[2] > 0.5
            return torch.where(
                ~downwind & ~upwind,
                2,
                torch.where(~downwind, 1, torch.where(~upwind, -1, 0)),
            )

        zetas = {m: zeta(m) for m in range(-reach, reach + 1)}
        left = functools.reduce(
            torch.logical_or,
            ((zetas[m] == 1) | (zetas[m] == 2) for m in range(-reach, 0)),
        )
        right = functools.reduce(
            torch.logical_or,
            ((zetas[m] == -1) | (zetas[m] == 2) for m in range(1, reach + 1)),
        )
        return left & right & (zetas[0] == 0)

    return holds_a_discontinuity(cells) & holds_a_discontinuity(cells[::-1])


def discontinuity_cells(
    values: Tensor,
    *,
    axis: int,
    periodic: bool,
    points: int,
    cut: float,
    sharpness: int,
    significance: float,
    range_dims: tuple[int, ...],
) -> Tensor:
    """
    Find the cells that hold a discontinuity: the body of :func:`discontinuity_field`.

    The function takes one tensor, so it compiles.

    Args:
        values: The field to test.
        axis: The axis along which to test.
        periodic: Whether the axis is periodic.
        points: The number of cells of the TENO scheme.
        cut: The cut-off ``C_T`` of the TENO scheme.
        sharpness: The power ``q`` of the scale separation.
        significance: The share of the range of the field that the window of a cell must span.
        range_dims: The dimensions over which the range of the field is taken.

    Returns:
        A boolean mask of the shape of *values*.
    """
    reach = THINC_REACH
    r = window_radius(points) + reach
    n = values.shape[axis]
    first, last = values.narrow(axis, 0, 1), values.narrow(axis, n - 1, 1)
    if periodic:
        before, after = values.narrow(axis, n - r, r), values.narrow(axis, 0, r)
    else:
        before, after = (
            torch.cat((first,) * r, dim=axis),
            torch.cat((last,) * r, dim=axis),
        )
    padded = torch.cat((before, values, after), dim=axis)
    cells = [padded.narrow(axis, k, n) for k in range(2 * r + 1)]
    holds = discontinuity_mask(cells, points, reach, cut, sharpness)
    # The scale separation is relative: it flags the noise of a nearly uniform field as it
    # flags a shock. A discontinuity is a jump that matters to the field it is in: the window
    # of the cell spans at least *significance* of the range of the field (over *range_dims*).
    spread = functools.reduce(torch.maximum, cells) - functools.reduce(
        torch.minimum, cells
    )
    extent = values.amax(dim=range_dims, keepdim=True) - values.amin(
        dim=range_dims, keepdim=True
    )
    return holds & (spread > significance * extent)


def discontinuity_field(
    values: Tensor,
    axis: int,
    *,
    periodic: bool,
    points: int,
    significance: float = THINC_SIGNIFICANCE,
    range_dims: tuple[int, ...],
) -> Tensor:
    """
    Find the cells of *values* along *axis* that hold a discontinuity of it.

    The test is the criterion of :func:`discontinuity_mask` of the TENO scheme of *points*
    cells on the windows of the field. The ends continue by the other end on a periodic
    axis, and by the end cell otherwise. So a jump at the very edge is not seen.

    A jump counts only when the window of the cell spans *significance* of the range of the
    field over *range_dims* (:data:`THINC_SIGNIFICANCE`).

    Args:
        values: The field to test.
        axis: The axis along which to test.
        periodic: Whether the axis is periodic.
        points: The number of cells of the TENO scheme.
        significance: The share of the range of the field that the window must span.
        range_dims: The dimensions over which the range of the field is taken.

    Returns:
        A boolean mask of the shape of *values*.
    """
    make = functools.partial(
        discontinuity_cells,
        axis=axis,
        periodic=periodic,
        points=points,
        cut=teno_cutoff(points),
        sharpness=TENO_SHARPNESS,
        significance=significance,
        range_dims=range_dims,
    )
    kernel = (
        cached_compiled(
            discontinuity_cache,
            (axis, periodic, points, significance, range_dims),
            lambda: make,
            dynamic=True,
        )
        if compile_enabled()
        else make
    )
    return kernel(values)


thinc_cache: dict[tuple[int, float, float, int], Callable[..., list[Tensor]]] = {}
"""
The compiled :func:`thinc_terms` of each scheme.

The key is the points, the steepness, the cut-off and the sharpness.
"""

discontinuity_cache: dict[tuple[object, ...], Callable[..., Tensor]] = {}
"""The compiled :func:`discontinuity_cells` of each field layout and scheme."""


def thinc_terms(
    cells: Sequence[Tensor],
    flag: Tensor,
    points: int,
    steepness: float,
    cut: float,
    sharpness: int,
) -> list[Tensor]:
    """
    Compute the terms of the profile of the middle cell, with a step where *flag* holds.

    The profile is the TENO polynomial where the flag is false. It is a tanh step where the
    flag is true, or flat where the cell is not between its neighbours. The function takes
    tensors alone.

    Args:
        cells: The ``2 (points // 2) + 1`` averages around the middle cell.
        flag: Whether the cell holds a discontinuity, a boolean mask.
        points: The number of cells of the TENO scheme.
        steepness: The steepness ``beta`` of the step.
        cut: The cut-off ``C_T`` of the TENO scheme.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The polynomial terms, zero where the flag is true. Then the mask of the cells with a
        step, and the centre, the jump and the position of the step.
    """
    r = window_radius(points)
    middle = cells[r]
    high = oriented_terms(cells, points, cut, sharpness)
    low = oriented_terms(cells[::-1], points, cut, sharpness)
    terms = [
        0.5 * (h - m if n % 2 == 0 else h + m)
        for n, (h, m) in enumerate(zip(high, low, strict=True))
    ]
    monotone, step_centre, jump, position = thinc_step(
        cells[r - 1], middle, cells[r + 1], steepness
    )
    return [
        *(torch.where(flag, 0.0, term) for term in terms),
        flag & monotone,
        step_centre,
        jump,
        position,
    ]


def thinc_profile(
    cells: Sequence[Tensor],
    flag: Tensor,
    points: int,
    steepness: float = THINC_STEEPNESS,
    cutoff: float | None = None,
    sharpness: int = TENO_SHARPNESS,
) -> Profile:
    """
    Build the TENO profile of the middle cell of *cells*.

    The profile is a tanh step where *flag* is true.

    Args:
        cells: The ``2 (points // 2) + 1`` averages around the middle cell.
        flag: Whether the cell holds a discontinuity, a boolean mask.
        points: The number of cells of the TENO scheme.
        steepness: The steepness ``beta`` of the step, default :data:`THINC_STEEPNESS`.
        cutoff: The cut-off ``C_T``. ``None`` takes the cut-off of the scheme.
        sharpness: The power ``q`` of the scale separation.

    Returns:
        The profile of the middle cell.

    Raises:
        ValueError: If ``cells`` has the wrong number of cells.
    """
    width = 2 * window_radius(points) + 1
    if len(cells) != width:
        raise ValueError(f"TENO{points} reads {width} cells, got {len(cells)}")
    cut = teno_cutoff(points) if cutoff is None else cutoff
    make = functools.partial(
        thinc_terms, points=points, steepness=steepness, cut=cut, sharpness=sharpness
    )
    kernel = (
        cached_compiled(
            thinc_cache,
            (points, steepness, cut, sharpness),
            lambda: make,
            dynamic=True,
        )
        if compile_enabled()
        else make
    )
    *terms, holds, centre, jump, position = kernel(cells, flag)
    return Profile(
        cells[width // 2],
        terms[0],
        terms[1],
        tuple(terms[2:]),
        Step(holds, centre, jump, position, steepness),
    )
