# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute the vorticity of a coarsened velocity slab and choose the method.

The coarse-graining never box-averages the vorticity. It recomputes it from the coarse
velocity. The module holds the array maths and the choice of method, and it does no file
access.

It is separate from ``store/hdf5_vorticity.py`` because the adios2 backend and the hdf5
post-pass both need this code. The post-pass reads and writes h5py datasets slab by
slab, which array maths must not do. The post-pass is
:mod:`neurde.data.coarse_graining.store.hdf5_vorticity`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from neurde.fields import RolloutAxes
from neurde.io.rollout.layout import grouped_disk_path
from neurde.utils.derivatives import vorticity

VELOCITY_DATASET = grouped_disk_path("observables", "velocity")
VORTICITY_DATASET = grouped_disk_path("observables", "vorticity")


def select_vorticity_method(
    configured_method: str,
    *,
    attrs: Mapping[str, Any] | None = None,
) -> str | None:
    """
    Resolve the method that recomputes the vorticity.

    ``auto`` reads the ``boundary_conditions`` file attribute, the JSON of the case
    boundary conditions. It picks ``spectral`` for a periodic case and
    ``finite_difference`` otherwise. The check uses
    :attr:`~neurde.config.common.boundary_conditions.BoundaryConditions.is_periodic`.

    Args:
        configured_method: The ``vorticity`` setting: ``auto``, ``spectral``,
            ``finite_difference`` or ``none``.
        attrs: The attributes of the input file. None means the file has none.

    Returns:
        ``spectral`` or ``finite_difference``, or None when the setting is ``none``.

    Raises:
        ValueError: If the setting is ``auto`` and the attributes hold no
            ``boundary_conditions``. Set the method explicitly then.
    """
    if configured_method == "none":
        return None
    if configured_method == "auto":
        from neurde.config.common.boundary_conditions import (
            BOUNDARY_CONDITIONS_ATTR,
            load_boundary_conditions_attr,
        )

        bc = load_boundary_conditions_attr(attrs)
        if bc is None:
            raise ValueError(
                f"vorticity='auto' requires a {BOUNDARY_CONDITIONS_ATTR!r} file "
                "attribute (JSON case boundary_conditions). Set vorticity to "
                "'spectral', 'finite_difference', or 'none' explicitly."
            )
        return "spectral" if bc.is_periodic else "finite_difference"
    return configured_method


def compute_vorticity_slab(
    velocity_slab: np.ndarray, method: str, spacing: list[float]
) -> np.ndarray:
    """
    Compute the vorticity of a velocity slab.

    ``spectral`` differentiates every axis as periodic. ``finite_difference``
    (:func:`neurde.utils.derivatives.derivative`) differentiates no axis as periodic.

    Args:
        velocity_slab: The velocity, shape ``(D, *grid)``.
        method: ``spectral`` or ``finite_difference``.
        spacing: Grid spacing along each axis.

    Returns:
        The vorticity, shape ``(1, *grid)`` in 2-D and ``(3, *grid)`` in 3-D.

    Raises:
        ValueError: If ``method`` is not ``spectral`` or ``finite_difference``.
    """
    match method:
        case "spectral":
            non_periodic_axes: range = range(0)
        case "finite_difference":
            non_periodic_axes = range(velocity_slab.shape[0])
        case _:
            raise ValueError(
                f"Unknown vorticity method {method!r}; expected 'spectral' or "
                "'finite_difference'."
            )
    velocity = torch.from_numpy(np.asarray(velocity_slab, dtype=np.float64))
    result = vorticity(
        velocity, spacing=spacing, non_periodic_axes=non_periodic_axes
    ).numpy()
    return result[np.newaxis] if velocity_slab.shape[0] == 2 else result


def velocity_components_to_front(slab: np.ndarray, dims: RolloutAxes) -> np.ndarray:
    """
    Move the component axis of a velocity slab to the front.

    The slab has length-1 batch and time axes.

    Args:
        slab: The velocity, with the rollout axes.
        dims: The rollout axes.

    Returns:
        The velocity as ``(C, *grid)``.

    Raises:
        ValueError: If an axis other than the components and the grid has a length other
            than 1.
    """
    keep = [dims.C, *dims.X]
    others = [idx for idx in range(slab.ndim) if idx not in keep]
    moved = np.transpose(slab, others + keep)
    for _ in others:
        if moved.shape[0] != 1:
            raise ValueError(
                "expected singleton leftover axes when extracting velocity, "
                f"got {moved.shape}"
            )
        moved = moved[0]
    return moved


def restore_vorticity_layout(
    omega: np.ndarray,
    out_shape: list[int],
    dims: RolloutAxes,
) -> np.ndarray:
    """
    Place a vorticity back into the axis order of the output.

    Args:
        omega: The vorticity, shape ``(C, *grid)``.
        out_shape: Shape of the output slab, with the rollout axes.
        dims: The rollout axes.

    Returns:
        The zero array of shape ``out_shape``, with ``omega`` on its component and grid
        axes.
    """
    placed = np.zeros(tuple(out_shape), dtype=omega.dtype)
    keep = [dims.C, *dims.X]
    others = [idx for idx in range(placed.ndim) if idx not in keep]
    moved = np.transpose(placed, others + keep)
    dest = moved
    for _ in others:
        dest = dest[0]
    dest[...] = omega
    return placed
