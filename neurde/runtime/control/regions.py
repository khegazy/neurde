# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Named spatial regions for runtime-control alarms.

The file holds the :class:`AlarmRegion` record and the function that builds it from a
validated config entry.

``monitors.py`` and ``engine.py`` import it, and ``dd.py`` reads it for a type. It holds
data only. So ``dd.py`` can read the record without importing ``monitors.py``, which
imports ``dd.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import Tensor

from neurde.config.components.runtime_control import AlarmRegionConfig, RegionType


@dataclass
class AlarmRegion:
    """
    One named spatial domain for alarm reductions.

    A mesh region voxelizes lazily on the first evaluation, because it needs the grid
    and the device of the solver. The coordinates in YAML are **global**, in the
    length units of the case, as for an obstacle. The conversion to cells and the
    localization to a rank are in ``neurde.runtime.control.dd``. The mesh knobs are those
    of the ``Mesh`` obstacle.

    Args:
        name: The region name, which alarms reference.
        type: ``box``, ``point`` or ``mesh``.
        low: Lowest corner of a box, one length for each axis, in the case's length
            units. The box includes the cell it rounds to.
        high: Highest corner of a box, one length for each axis, in the case's length
            units. The box includes the cell it rounds to.
        at: Position of a point from the corner of the box, one length for each axis, in
            the case's length units.
        path: Mesh file of a mesh region.
        translate: Translation of the mesh, one length for each axis, in the case's
            length units.
        scale: Length that one mesh asset unit measures, in the case's length units. One
            value or one for each axis.
        rotate_deg: Rotation of the mesh in degrees, one angle for each axis.
        invert: If true, the region is the complement of the mesh solid.
        node: Named geometry inside the mesh file.
        exp_dir: Directory in which a relative ``path`` is searched first.
        local_mask: Cached boolean mask of a mesh region on this rank's grid.
        local_mask_key: The layout, global grid and device for which ``local_mask`` was
            built.
    """

    name: str
    type: RegionType
    # box
    low: tuple[float, ...] | None = None
    high: tuple[float, ...] | None = None
    # point
    at: tuple[float, ...] | None = None
    # mesh (the knobs of Mesh obstacles)
    path: str | None = None
    translate: list[float] | None = None
    scale: float | list[float] | None = None
    rotate_deg: list[float] | None = None
    invert: bool = False
    node: str | None = None
    exp_dir: str | None = None
    local_mask: Tensor | None = field(default=None, repr=False)
    local_mask_key: tuple[Any, ...] | None = field(default=None, repr=False)


def build_alarm_region(name: str, cfg: AlarmRegionConfig) -> AlarmRegion:
    """
    Build the region that a validated ``alarm_regions`` entry names.

    Args:
        name: The region name.
        cfg: The validated ``alarm_regions`` entry.

    Returns:
        The region, with the entry's coordinate lists as tuples.
    """
    return AlarmRegion(
        name=name,
        type=cfg.type,
        low=None if cfg.low is None else tuple(cfg.low),
        high=None if cfg.high is None else tuple(cfg.high),
        at=None if cfg.at is None else tuple(cfg.at),
        path=cfg.path,
        translate=cfg.translate,
        scale=cfg.scale,
        rotate_deg=cfg.rotate_deg,
        invert=cfg.invert,
        node=cfg.node,
        exp_dir=cfg.exp_dir,
    )
