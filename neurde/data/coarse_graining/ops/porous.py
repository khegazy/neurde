# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Average a field over the fluid of each coarse cell of a porous medium.

A fine cell holds ``phi``, the fraction of it that is fluid. The fraction is 1 in fluid,
0 in a grain and fractional where a grain cuts the cell. A field stored there is the
value in that fluid, and 0 inside a grain. Take a coarse cell of ``N`` fine cells, and
let ``<.>`` be the sum over the cell.

- The *intrinsic* average ``<phi q> / <phi>`` is the mean over the fluid. It is the
  right average for a state such as pressure or density. The plain mean ``<q> / N`` is
  the intrinsic average times the porosity, and it is low wherever there is solid.
- The *superficial* average ``<phi q> / N`` is the flux through the cell. It is the
  right average for a velocity in a medium whose grains are no longer resolved (the
  velocity of Darcy).
- The porosity is ``<phi> / N``.

The module also names the porosity dataset. It is separate from ``box.py`` because it
adds the fluid weighting on top of ``box_coarsen``, and only the hdf5 backend uses it.

References:
    - [@Whitaker1999, Ch. 1]: the volume average and the superficial average.
"""

from __future__ import annotations

from collections.abc import Sequence

import dask.array as da
import numpy as np

from neurde.config.task_models import TimeMethod
from neurde.data.coarse_graining.ops.box import box_coarsen
from neurde.fields import RolloutAxes
from neurde.io.rollout.layout import grouped_disk_path

POROSITY_DATASET = grouped_disk_path("observables", "porosity")
"""Where the coarse porosity is written, beside the other observables."""

_TIME_AXIS_OF_A_RECORD = 2
"""A spatial record of ``obstacles/`` has its time at axis 2 (``(X, Y, T)``, ``(X, Y, T,
Z)``), not first as a field of the rollout."""


def on_rollout_axes(record: da.Array | np.ndarray) -> da.Array:
    """
    Return a spatial ``obstacles/`` record on the rollout axes.

    Args:
        record: The record, with time at axis 2: ``(X, Y, T)`` or ``(X, Y, T, Z)``.

    Returns:
        The record as ``(1, 1, T, *spatial)``, the axes of a field.
    """
    moved = da.moveaxis(da.asarray(record), _TIME_AXIS_OF_A_RECORD, 0)
    return moved[None, None]


def record_chunks(
    chunks: Sequence[int | tuple[int, ...]], dims: RolloutAxes
) -> tuple[int | tuple[int, ...], ...]:
    """
    Return the chunks of an ``obstacles/`` record that match the chunks of a field.

    Args:
        chunks: Chunks of a field, with the rollout axes.
        dims: The rollout axes.

    Returns:
        The chunks in the axis order of the record.
    """
    record = [chunks[axis] for axis in dims.X]
    record.insert(_TIME_AXIS_OF_A_RECORD, chunks[dims.T])
    return tuple(record)


def fluid_average(
    field: da.Array | np.ndarray,
    fraction: da.Array | np.ndarray,
    dims: RolloutAxes,
    spatial_factors: Sequence[int],
    temporal_factor: int,
    *,
    superficial: bool,
    targets_spatial: Sequence[int] | None = None,
    time_method: TimeMethod = "mean",
    ignore_unrecorded: bool = False,
) -> da.Array:
    """
    Average a field over the fluid of each coarse cell.

    The average is intrinsic or superficial. It reduces time as ``box_coarsen`` does. A
    coarse cell with no fluid reads 0. A slot that a thinned rollout did not record
    stays NaN.

    Args:
        field: The field, with the rollout axes. It holds the fluid value, and 0 in a
            grain.
        fraction: The fluid fraction on the rollout axes (``on_rollout_axes``).
        dims: The rollout axes.
        spatial_factors: Block size along each spatial axis.
        temporal_factor: Number of fine steps in each window.
        superficial: True divides the sum by the number of fine cells (a flux). False
            divides it by the fluid fraction (a state).
        targets_spatial: Number of coarse cells along each spatial axis, as in
            ``box_coarsen``.
        time_method: Which frame a window gives: ``last``, ``center`` or ``mean``.
        ignore_unrecorded: With ``mean``, skip the frames that a thinned rollout left at
            NaN.

    Returns:
        The coarse field, as a Dask array.
    """
    options = {
        "targets_spatial": targets_spatial,
        "time_method": time_method,
        "ignore_unrecorded": ignore_unrecorded,
    }
    weights = da.asarray(fraction)
    flux = box_coarsen(
        da.asarray(field) * weights, dims, spatial_factors, temporal_factor, **options
    )
    if superficial:
        return flux
    volume = box_coarsen(weights, dims, spatial_factors, temporal_factor, **options)
    open_cell = volume > 0
    return da.where(
        open_cell,
        flux / da.where(open_cell, volume, 1.0),
        da.where(da.isnan(volume), np.nan, 0.0),
    )
