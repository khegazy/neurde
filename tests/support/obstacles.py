# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Obstacles a test builds by hand, as `load_case_obstacles` builds them from a case.

An obstacle here is the real link-wall geometry on the CPU: the same constructor, the same
wall-condition config, the same float64 mask. For an obstacle that has to sit in a run,
compose a case that authors it instead (`tests.support.cases`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
import trimesh
from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.case_obstacles import CaseObstacles
from neurde.obstacles.geometry import BaseObstacle, Box, Cylinder
from neurde.solver.lbm.boundaries.walls.links import BoundaryLinkSet
from tests.support.contexts import CPU64


def cylinder(
    center: Sequence[int],
    radius: float,
    *,
    grid: Sequence[int],
    wall: WallConditionConfig | None = None,
) -> Cylinder:
    """
    A cylinder of *radius* cells centred on *center*, in a domain of *grid* cells.

    An unbounded extrusion (a disk on a 2D grid) with a no-slip wall unless *wall*
    states another policy; *center* is in the physical ``[nx, ny, ...]`` order of the
    grid's counts, as a case's ``obstacles`` entry states it.
    """
    return Cylinder(
        center=list(center),
        radius=radius,
        spatial_grid=list(grid),
        numeric=CPU64,
        boundary_spec=wall or WallConditionConfig(type="solid_wall"),
    )


def box(
    low: Sequence[int],
    high: Sequence[int],
    *,
    grid: Sequence[int],
    wall: WallConditionConfig | None = None,
) -> Box:
    """
    An axis-aligned solid box between the inclusive cell corners *low* and *high*, in a
    domain of *grid* cells.

    A no-slip wall unless *wall* states another policy; the corners are in the physical
    ``[nx, ny, ...]`` order of the grid's counts, as a case's ``obstacles`` entry states them.
    """
    return Box(
        low=list(low),
        high=list(high),
        spatial_grid=list(grid),
        numeric=CPU64,
        boundary_spec=wall or WallConditionConfig(type="solid_wall"),
    )


def write_box_stl(
    path: Path,
    *,
    extents: Sequence[float] = (4.0, 4.0, 4.0),
    translate: Sequence[float] = (0.0, 0.0, 0.0),
) -> Path:
    """
    Write a watertight box mesh of *extents*, translated by *translate*, to *path*
    (STL).

    The asset a `Mesh` obstacle or a mesh path resolution is asked about: real
    geometry written to a temporary directory, not a stand-in for one.
    """
    mesh = trimesh.creation.box(extents=list(extents))
    mesh.apply_translation(list(translate))
    mesh.export(path)
    return path


def case_obstacles(*link_walls: BaseObstacle) -> CaseObstacles:
    """A case's obstacles that are these link walls and nothing else."""
    return CaseObstacles(link_walls=link_walls, continuum_ibm=())


def case_with_walls(present: bool, *, dimension: int = 2) -> CaseObstacles:
    """The obstacles of a case that has a link wall when *present*, in a *dimension*-D
    domain of 8 cells a side, and none otherwise."""
    if not present:
        return case_obstacles()
    return case_obstacles(
        Box(
            [0] * dimension,
            [3] * dimension,
            [8] * dimension,
            CPU64,
            WallConditionConfig(type="solid_wall"),
        )
    )


def link_vectors(
    links: BoundaryLinkSet, units: torch.Tensor, grid: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The fluid node and the lattice step of each of *links*, in float64 cells.

    The arguments of `BaseObstacle.link_fractions`, read from the links by index and not
    through the code that builds them for a solver.
    """
    nodes = torch.stack(torch.unravel_index(links.fluid_flat, tuple(grid)), dim=-1)
    return nodes.to(torch.float64), units[links.direction].to(torch.float64)


def first_inside(
    inside: Callable[[np.ndarray], np.ndarray],
    node: np.ndarray,
    step: np.ndarray,
    samples: int = 4001,
) -> float:
    """
    The fraction of the link from *node* along *step* at which *inside* first holds.

    A scan finds the first of *samples* points that *inside* accepts, and a bisection of
    the interval before it gives the crossing to roundoff. An oracle of a link fraction
    that does not read the code under test. ``inf`` when no point of the link is inside.
    """
    t = np.linspace(0.0, 1.0, samples)
    flags = inside(node + t[:, None] * step)
    if not flags.any():
        return math.inf
    k = int(np.argmax(flags))
    low, high = t[max(k - 1, 0)], t[k]
    for _ in range(60):
        mid = 0.5 * (low + high)
        if inside((node + mid * step)[None])[0]:
            high = mid
        else:
            low = mid
    return high
