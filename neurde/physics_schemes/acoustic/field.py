# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic medium as a field that the file readers fill, on the grid of the solver.

A recipe (:class:`~neurde.physics_schemes.acoustic.parameters.AcousticFieldMedium`) names
two arrays of the assets of the case, the sound speed and the density. It says where
they lie on the grid. The files stay as published, and this file decides what the run
poses from the recipe and the grid.

The file reads the arrays, finds the whole number of data cells in a solver cell, and
averages the data onto the grid. ``medium.py`` is the only caller in the package. It is
a separate file so that the reading of SEG-Y and ``.npy`` files and the averaging stay
apart from the layered medium, which needs no file.

A solver cell covers a whole number ``f`` of the data cells along each axis. The
medium that the cell is made of is their effective medium for waves that are long against
the cell. Across a stack of fluid layers, the effective medium has the mean density
``<rho>`` and the mean compliance ``<1/K>``, with ``K = rho c^2``. Inertia and compliance
add in series [@Backus1962]. The sound speed of the cell is therefore
``c = 1 / sqrt(<rho> <1/K>)``. An average of the speed gives the wrong travel time, which
is the travel time of the slowness, and the wrong impedance.

The density is scalar here, and the exact effective density of inviscid layers is not.
Flow across the layers adds inertia in series, which gives ``<rho>``. Flow along the layers
is parallel conduction, which gives ``1 / <1/rho>``. The two agree to second order in the
contrast within a cell. This is what a scalar medium can state. A field whose cells are
far from uniform is only approximately the medium of the data. The block alignment is the
one that every coarsening in neurde shares
(:func:`~neurde.utils.blocks.block_mean`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from neurde.io.segy import read_segy_traces
from neurde.utils.blocks import block_mean

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from torch import Tensor

    from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters

SEGY_SUFFIXES = (".segy", ".sgy")
WHOLE_NUMBER_TOLERANCE = 1e-9
"""
The relative distance that a ratio of lengths may have from a whole number.

An authored ``5 m`` over ``1.25 m`` arrives a rounding error off 4, and it still counts
as 4.
"""


def read_array(path: Path) -> np.ndarray:
    """
    Read an array from a file.

    The file is a SEG-Y file or a ``.npy`` file. The axes of the array are the axes of
    the grid, in order.

    Args:
        path: The file. Its suffix selects the reader.

    Returns:
        A float64 array. For a SEG-Y file it holds the traces, of shape
        ``(traces, samples)``.

    Raises:
        ValueError: If the suffix is neither a SEG-Y suffix nor ``.npy``.
    """
    suffix = path.suffix.lower()
    if suffix in SEGY_SUFFIXES:
        return read_segy_traces(path).astype(np.float64)
    if suffix == ".npy":
        return np.load(path).astype(np.float64)
    raise ValueError(
        f"{path.name}: a medium field is a SEG-Y file or a .npy array, not {suffix!r}"
    )


def whole_number(value: float, what: str) -> int:
    """
    Return a value as an integer, which it must be to within ``WHOLE_NUMBER_TOLERANCE``.

    Args:
        value: The number to round.
        what: The name of the number, for the error message.

    Returns:
        The nearest integer.

    Raises:
        ValueError: If ``value`` is farther from the nearest integer than the tolerance,
            relative to the larger of 1 and ``abs(value)``.
    """
    nearest = round(value)
    if abs(value - nearest) > WHOLE_NUMBER_TOLERANCE * max(1.0, abs(value)):
        raise ValueError(f"{what} is {value!r}, not a whole number of cells")
    return nearest


def effective_medium(
    density: np.ndarray, sound_speed: np.ndarray, factors: Mapping[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the density and the sound speed of blocks of cells.

    The density is the mean density of the block. The sound speed follows from the mean
    density and the mean compliance ``1 / (rho c^2)``.

    Args:
        density: The density of the data cells.
        sound_speed: The sound speed of the data cells, of the same shape as ``density``.
        factors: The number of data cells in a block along each axis, by axis index.

    Returns:
        The mean density and the sound speed of the blocks, in this order.
    """
    compliance = 1.0 / (density * sound_speed**2)
    mean_density = np.asarray(block_mean(density, factors).compute())
    mean_compliance = np.asarray(block_mean(compliance, factors).compute())
    return mean_density, 1.0 / np.sqrt(mean_density * mean_compliance)


def medium_field(
    parameters: AcousticPhysicsParameters,
    grid: tuple[int, ...],
    assets: Mapping[str, Path],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """
    Read the density and the sound speed of each grid cell from the recipe files.

    The window starts at ``field_origin`` and covers the grid. The spacing of the data
    against the cell gives the whole number of data cells that a solver cell averages.
    The grid cannot be finer than the data, because that would interpolate the data. The
    function clips the sound speed before it averages.

    Args:
        parameters: The acoustic physics parameters. They must state a medium field.
        grid: The number of cells along each axis of the local grid.
        assets: The assets of the case, as paths by name.
        dtype: The floating-point type of the result.
        device: The device of the result.

    Returns:
        The density and the sound speed, in this order. Each has shape ``(1, 1, *grid)``
        and is in the units of the solver.

    Raises:
        ValueError: If the parameters state no medium field, an asset is not listed in
            ``assets``, the two arrays differ in shape or in axes from the grid, the grid
            is finer than the data, a length is not a whole number of cells, or the window
            lies outside the field.
    """
    speed_asset = parameters.field_sound_speed_asset
    density_asset = parameters.field_density_asset
    density_scale = parameters.field_density_scale
    speed_scale = parameters.field_sound_speed_scale
    spacing, origin = parameters.field_source_spacing, parameters.field_origin
    if (
        speed_asset is None
        or density_asset is None
        or spacing is None
        or origin is None
        or density_scale is None
        or speed_scale is None
    ):
        raise ValueError("these parameters state no medium field")
    missing = sorted({density_asset, speed_asset} - set(assets))
    if missing:
        raise ValueError(
            f"the medium field reads the assets {missing}, which the case does not "
            f"list under case.assets ({sorted(assets)})"
        )
    density = read_array(assets[density_asset]) * float(density_scale)
    sound_speed = read_array(assets[speed_asset]) * float(speed_scale)
    if density.shape != sound_speed.shape:
        raise ValueError(
            f"the density {density.shape} and the sound speed {sound_speed.shape} of "
            "the medium field have different shapes"
        )
    if density.ndim != len(grid):
        raise ValueError(
            f"the medium field has {density.ndim} axes, the grid {len(grid)}"
        )
    clip = parameters.field_sound_speed_clip
    if clip is not None:
        sound_speed = np.clip(sound_speed, float(clip[0]), float(clip[1]))

    if float(spacing) > 1.0 + WHOLE_NUMBER_TOLERANCE:
        raise ValueError(
            "the grid is finer than the medium field (its spacing is "
            f"{float(spacing):g} cells): coarsen the data's resolution, not interpolate"
        )
    factor = whole_number(1.0 / float(spacing), "the cell over the data's spacing")
    window = []
    for axis, cells in enumerate(grid):
        start = whole_number(
            float(origin[axis]) * factor,
            f"the window's start on axis {axis}, in data cells",
        )
        stop = start + cells * factor
        if start < 0 or stop > density.shape[axis]:
            raise ValueError(
                f"the window [{start}, {stop}) of axis {axis} is outside the medium "
                f"field's {density.shape[axis]} cells"
            )
        window.append(slice(start, stop))
    box = tuple(window)
    mean_density, mean_speed = effective_medium(
        density[box], sound_speed[box], dict.fromkeys(range(len(grid)), factor)
    )
    shape = (1, 1, *grid)
    return (
        torch.as_tensor(mean_density, dtype=dtype, device=device).reshape(shape),
        torch.as_tensor(mean_speed, dtype=dtype, device=device).reshape(shape),
    )
