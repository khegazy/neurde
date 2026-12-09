# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rewrite the ``discretization`` attribute of a coarsened HDF5 file.

``update_output_discretization_attr`` makes the grid, the length and the resolution
describe the coarse grid.

It is separate from ``store/hdf5.py`` because the rule has its own test, and ``hdf5.py``
is already long. The hdf5 backend calls it in each of its two write paths.
"""

from __future__ import annotations

import json

import h5py

from neurde.io.rollout.attrs import DISCRETIZATION_ATTR


def update_output_discretization_attr(
    fout: h5py.File,
    targets_spatial: list[int],
    temporal_factor: int,
) -> None:
    """
    Rewrite ``discretization`` so that it describes the coarsened grid.

    The backend copies the root attributes from the input file. So ``discretization``
    describes the fine grid until this rewrite. A file without the attribute stays as it
    is.

    A rollout in lattice units (``resolution = 1``) is a coarse run of its own, a
    lattice of unit spacing. So ``length`` is the new ``grid``. A rollout in physical
    units (any other resolution) keeps its domain. Its resolution grows by the factor
    that the grid shrank by, so ``length = grid * resolution`` holds on the coarse grid.
    The spatial resolution is one number, so the factor must be the same along every
    axis.

    The temporal grid shrinks by ``temporal_factor`` in the same way.

    Args:
        fout: The output file, open for writing, with the root attributes of the input.
        targets_spatial: Cells of the coarse grid along each spatial axis.
        temporal_factor: Number of fine time steps in each coarse frame.

    Raises:
        ValueError: If the grid coarsens each axis by a different factor and the
            resolution is not 1.
    """
    if DISCRETIZATION_ATTR not in fout.attrs:
        return

    d = json.loads(fout.attrs[DISCRETIZATION_ATTR])
    new_grid = list(targets_spatial)

    spatial = d.get("spatial", {})
    old_grid = spatial.get("grid")
    if old_grid is not None and len(old_grid) == len(new_grid):
        resolution = spatial.get("resolution", 1.0)
        if resolution == 1.0:
            spatial["length"] = [float(g) for g in new_grid]
        else:
            factors = {int(old) // new for old, new in zip(old_grid, new_grid)}
            if len(factors) != 1:
                raise ValueError(
                    f"the grid {list(old_grid)} -> {new_grid} coarsens each axis by a "
                    "different factor, which one spatial resolution cannot record"
                )
            spatial["resolution"] = resolution * factors.pop()
            spatial["length"] = [g * spatial["resolution"] for g in new_grid]
        spatial["grid"] = new_grid

    temporal = d.get("temporal", {})
    if temporal.get("grid") is not None:
        new_steps = int(temporal["grid"]) // temporal_factor
        resolution = temporal.get("resolution", 1.0)
        if resolution != 1.0:
            temporal["resolution"] = resolution * temporal_factor
        temporal["grid"] = new_steps
        temporal["length"] = float(new_steps) * temporal.get("resolution", 1.0)

    fout.attrs[DISCRETIZATION_ATTR] = json.dumps(d)
