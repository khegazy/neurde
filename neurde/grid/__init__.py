# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The grid and the time axis of a run: the structures every solver shares.

`SpatialGrid` (``neurde.grid.grid``) holds the cell counts, the domain's lengths and the
cell size. `TimeAxis` (``neurde.grid.time``) holds the number of steps, the duration and
the step. `LinkFrame` and `UNIT_LINKS` (``neurde.grid.link_frame``) hold the length of
each cell's links. This package re-exports these four names and defines
`discretization_attributes`. A caller imports them from here. The refinement helpers
`Patch` (``neurde.grid.patch``) and `restrict` and `prolong` (``neurde.grid.transfer``)
and the stream's link geometry `MediumLinks` (``neurde.grid.medium_links``) are imported
by their module path.
"""

from __future__ import annotations

from typing import Any

from neurde.grid.grid import SpatialGrid
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame
from neurde.grid.time import TimeAxis


def discretization_attributes(grid: SpatialGrid, time: TimeAxis) -> dict[str, Any]:
    """
    Build the ``discretization`` file attribute from a grid and a time axis.

    The attribute has the shape the config writes. It records the case's units, so a grid
    or an axis that is converted writes the record that it came from.

    Args:
        grid: The grid to record.
        time: The time axis to record.

    Returns:
        A dict with the key ``"spatial"`` (`SpatialGrid.to_attr_dict`) and the key
        ``"temporal"`` (`TimeAxis.to_attr_dict`).
    """
    return {"spatial": grid.case.to_attr_dict(), "temporal": time.case.to_attr_dict()}


__all__ = [
    "UNIT_LINKS",
    "LinkFrame",
    "SpatialGrid",
    "TimeAxis",
    "discretization_attributes",
]
