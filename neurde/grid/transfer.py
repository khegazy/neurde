# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The two operators between a level and the next finer one: restriction and prolongation.

`restrict` and `prolong` are the transfer operators of the refinement hierarchies. The
LBM and finite-volume solvers share them (`neurde.solver.lbm.amr.hierarchy`,
`neurde.solver.finite_volume.amr.hierarchy`, `neurde.solver.finite_volume.amr.register`). They are separate
from `Patch` (`neurde.grid.patch`) because they act on tensors and `Patch` holds geometry
only.

Block-structured AMR keeps the solution of every level on a uniform grid. It moves the
solution between levels with two linear maps on the cell averages
[@Berger1989, Sec. 3].

* *restriction* (average-down) replaces the cells of a level that a finer level covers.
  Each new value is the conservative average of the finer cells that lie in the cell. So
  what the fine level holds is what the coarse level reports there.
* *prolongation* gives a fine cell a value from the coarse cells around it. It fills the
  ghost cells of a fine patch and the cells of a patch that is newly refined. It is
  linear in each cell. So the mean of the children of a cell is the cell's own value
  (conservative), and a linear field is reproduced exactly. The slope is the choice of
  the method. It is a limiter of :mod:`neurde.utils.limiters` or the unlimited `central`
  slope. `minmod` keeps a value inside the range of its neighbours and is zero at an
  extremum. The `central` slope is second order at an extremum. Prolongation scales the
  slope where it would carry a child out of that range.

Both operators act on the trailing *dim* axes of a tensor. Any axes can lead them (a
batch, a channel, the nodes of a population). Both are written for any dimension. A
method that transfers more than cell averages (a learned interpolant) supplies its own.
"""

from __future__ import annotations

import itertools

import torch

from neurde.utils.limiters import MINMOD, SlopeLimiter

Tensor = torch.Tensor


def restrict(fine: Tensor, ratio: int, dim: int) -> Tensor:
    """
    Average every block of ``ratio ** dim`` fine cells into one coarse cell.

    The blocks tile the trailing *dim* axes of *fine*.

    Args:
        fine: The field on the fine level, shape ``(..., *cells)``. Each of the last
            *dim* extents is a multiple of *ratio*.
        ratio: Fine cells per coarse cell along each axis.
        dim: The number of trailing spatial axes. With 0 the function returns *fine*.

    Returns:
        The block means, shape ``(..., *cells // ratio)``.

    Raises:
        ValueError: If an extent of the last *dim* axes is not a multiple of *ratio*.
    """
    if dim == 0:
        return fine
    lead = fine.shape[: fine.ndim - dim]
    counts = fine.shape[fine.ndim - dim :]
    if any(count % ratio for count in counts):
        raise ValueError(
            f"the cells {tuple(counts)} do not divide into blocks of {ratio} per axis"
        )
    split: list[int] = []
    for count in counts:
        split += [count // ratio, ratio]
    blocks = fine.reshape(*lead, *split)
    return blocks.mean(dim=tuple(len(lead) + 2 * a + 1 for a in range(dim)))


def prolong(
    coarse: Tensor,
    ratio: int,
    dim: int,
    *,
    margin: int = 1,
    slope: SlopeLimiter = MINMOD,
) -> Tensor:
    """
    Interpolate the children of the coarse cells inside a border.

    The interpolation is linear along each of the trailing *dim* axes. The border has
    *margin* cells on each side. It supplies the neighbours of the outermost cells'
    slopes. With ``n`` cells of *coarse* on an axis, the result covers ``(n - 2 margin)
    * ratio`` cells on that axis.

    The slope of a cell along an axis is *slope* of its two one-sided differences. Child
    ``j`` of a parent lies ``(j + 1/2) / ratio - 1/2`` coarse cells from the parent's
    centre. It takes that offset times the slope. The offsets of the children of a cell
    sum to zero, so their mean is the parent.

    The slopes of the axes add up in a corner child. The corner child lies
    ``(ratio - 1) / (2 ratio)`` of the sum of their magnitudes away from its parent. It
    can leave the range of the ``3 ** dim`` block of cells around it. With `minmod` this
    happens in three dimensions from a ratio of four, where the sum is ``9/8`` of a
    neighbour's difference. With an unlimited slope it happens wherever a neighbour is
    nearer the parent's value than the slope reaches. A parent whose corner children
    would leave the range has all its slopes scaled by one factor. The factor keeps the
    mean. It leaves a linear field alone, as a linear field never reaches the range's
    edge.

    Args:
        coarse: The field on the coarse level with its border, shape ``(..., *n)``.
        ratio: Children per coarse cell along each axis.
        dim: The number of trailing spatial axes.
        margin: Border cells on each side of every spatial axis. At least 1.
        slope: The limiter that turns two one-sided differences into a slope. The
            default is `minmod`. The LBM hierarchy passes the `central` slope.

    Returns:
        The children, shape ``(..., *m)`` with ``m = (n - 2 margin) * ratio`` on each
        spatial axis, in the precision and on the device of *coarse*.

    Raises:
        ValueError: If *margin* is below 1.
    """
    if margin < 1:
        raise ValueError(f"the slopes need a border of at least one cell, got {margin}")
    lead = coarse.ndim - dim
    inside = [slice(margin, -margin)] * dim
    base = coarse[(..., *inside)]

    def spread(cells: Tensor) -> Tensor:
        for axis in range(dim):
            cells = cells.repeat_interleave(ratio, dim=lead + axis)
        return cells

    def neighbour(*steps: int) -> Tensor:
        cut = [
            slice(margin + step, coarse.shape[lead + axis] - margin + step)
            for axis, step in enumerate(steps)
        ]
        return coarse[(..., *cut)]

    def along(axis: int, step: int) -> Tensor:
        return neighbour(*(step if a == axis else 0 for a in range(dim)))

    offsets = (
        torch.arange(ratio, dtype=coarse.dtype, device=coarse.device) + 0.5
    ) / ratio - 0.5
    slopes = [
        slope.limit(along(axis, 1) - base, base - along(axis, -1))
        for axis in range(dim)
    ]
    blocks = [neighbour(*steps) for steps in itertools.product((-1, 0, 1), repeat=dim)]
    low, high = torch.stack(blocks).amin(0), torch.stack(blocks).amax(0)
    reach = torch.stack(slopes).abs().sum(0) * (ratio - 1) / (2 * ratio)
    room = torch.minimum(high - base, base - low)
    scale = room / torch.where(reach > room, reach, torch.ones_like(reach))
    scale = torch.where(reach > room, scale, torch.ones_like(scale))

    fine = spread(base)
    for axis, along_slope in enumerate(slopes):
        shape = [1] * coarse.ndim
        shape[lead + axis] = base.shape[lead + axis] * ratio
        fine = fine + spread(along_slope * scale) * offsets.repeat(
            base.shape[lead + axis]
        ).reshape(shape)
    return fine
