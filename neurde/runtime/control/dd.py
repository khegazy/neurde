# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Domain-decomposition helpers for runtime control: alarm masks, reductions and stop sync.

The YAML and the tracks stay global, in the length units of the case. These helpers
measure a region in cells as an obstacle is, map it to the rank-local brick and make the
monitor scalars collective across ranks.

``monitors.py`` and ``engine.py`` import this file, and ``regions.py`` imports it for a
type. It is the only file of the package that calls ``torch.distributed``, so the
single-rank path of every other file stays free of it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.geometry import Box, Mesh, Sphere
from neurde.runtime.distributed.collectives import process_group_ready
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.runtime.control.regions import AlarmRegion
    from neurde.solver.base import BaseSolver


def solver_decomposition(solver: BaseSolver) -> DomainDecomposition:
    """
    Return the domain decomposition of the run's context.

    Args:
        solver: A solver.

    Returns:
        The layout of ``solver.context``. It describes the rank-local brick when the
        decomposition is enabled.
    """
    return solver.context.layout


def _dd_collective_active(decomposition: DomainDecomposition | None) -> bool:
    """Tell whether the decomposition is enabled on more than one rank."""
    if decomposition is None or not decomposition.enabled:
        return False
    if not process_group_ready():
        return False
    return dist.get_world_size() > 1


def alarm_region_local_mask(
    region: AlarmRegion, solver: BaseSolver, field: Tensor
) -> Tensor:
    """
    Build the boolean mask of an alarm region on this rank's grid.

    The corners of a box, the position of a point and the mesh placement are **global**,
    in the length units of the case. The function measures them in cells with the
    conversion of the obstacle of the same shape: a box as a ``Box``, a point as the
    centre of a ``Sphere`` and a mesh as a ``Mesh``. The cell size is that of the case's
    grid. Under domain decomposition the mask is the intersection of the region with this
    rank's local brick, and it can be empty. A mesh mask is voxelized once and cached on
    the region.

    Args:
        region: The alarm region.
        solver: A solver, which supplies the domain decomposition.
        field: The alarm quantity. Its axes after the first two are the rank-local
            spatial axes.

    Returns:
        A boolean tensor with the spatial shape of ``field``. It is true inside the
        region.

    Raises:
        ValueError: If a point or box has a different rank than the spatial axes, or the
            region type is unknown.
    """
    spatial = tuple(field.shape[2:])
    device = field.device
    dd = solver_decomposition(solver)
    cell_size = solver.context.grid.case.dx
    if dd is not None and dd.enabled:
        g0 = dd.global_start
    else:
        g0 = (0,) * len(spatial)

    if region.type == "point":
        assert region.at is not None
        if len(region.at) != len(spatial):
            raise ValueError(
                f"alarm_region {region.name!r} point rank {len(region.at)} "
                f"!= spatial {len(spatial)}"
            )
        mask = torch.zeros(spatial, dtype=torch.bool, device=device)
        cell = _point_cell(region.at, cell_size)
        local = tuple(cell[i] - g0[i] for i in range(len(spatial)))
        if all(0 <= local[i] < spatial[i] for i in range(len(spatial))):
            mask[local] = True
        return mask

    if region.type == "box":
        assert region.low is not None and region.high is not None
        if len(region.low) != len(spatial):
            raise ValueError(
                f"alarm_region {region.name!r} box rank {len(region.low)} "
                f"!= spatial {len(spatial)}"
            )
        mask = torch.zeros(spatial, dtype=torch.bool, device=device)
        corners = Box.in_cells({"low": region.low, "high": region.high}, cell_size)
        slices: list[slice] = []
        empty = False
        for i in range(len(spatial)):
            lo = max(0, corners["low"][i] - g0[i])
            hi = min(spatial[i] - 1, corners["high"][i] - g0[i])
            if lo > hi:
                empty = True
                break
            slices.append(slice(lo, hi + 1))
        if not empty:
            mask[tuple(slices)] = True
        return mask

    if region.type == "mesh":
        return _mesh_region_local_mask(region, field, dd, spatial, cell_size)

    raise ValueError(f"unknown alarm_region type {region.type!r}")


def _point_cell(at: tuple[float, ...], cell_size: float) -> tuple[int, ...]:
    """Return the cell that holds a position."""
    # The position converts as the centre of an obstacle does, to the cell index grid.
    centre = Sphere.in_cells({"center": at}, cell_size)["center"]
    return tuple(math.floor(c + 0.5) for c in centre)


def _mesh_region_local_mask(
    region: AlarmRegion,
    field: Tensor,
    dd: DomainDecomposition | None,
    spatial: tuple[int, ...],
    cell_size: float,
) -> Tensor:
    """Voxelize a mesh region, cache its rank-local mask and return it."""
    layout = ("off",) if dd is None else dd.layout_key
    if dd is not None and dd.enabled:
        global_grid = dd.global_grid
    else:
        global_grid = spatial
    cache_key = (layout, global_grid, str(field.device))
    if region.local_mask is not None and region.local_mask_key == cache_key:
        mask = region.local_mask
        if mask.device != field.device:
            mask = mask.to(device=field.device)
            region.local_mask = mask
        if tuple(mask.shape) != spatial:
            raise ValueError(
                f"alarm_region {region.name!r} mesh mask shape {tuple(mask.shape)} "
                f"!= field spatial {spatial}"
            )
        return mask

    from neurde.context.numeric import Numeric

    exp_dir = region.exp_dir
    kwargs: dict[str, Any] = {
        "path": region.path,
        "spatial_grid": global_grid,
        "numeric": Numeric(dtype=field.dtype, device=field.device),
        "invert": region.invert,
        "exp_dir": exp_dir,
        "node": region.node,
    }
    placement = {"translate": region.translate, "scale": region.scale}
    kwargs |= Mesh.in_cells(
        {name: value for name, value in placement.items() if value is not None},
        cell_size,
    )
    if region.rotate_deg is not None:
        kwargs["rotate_deg"] = region.rotate_deg
    kwargs["boundary_spec"] = WallConditionConfig(
        type="fixed_equilibrium",
        interior="active",
    )

    geom = Mesh(**kwargs)
    mask = geom.mask
    assert mask is not None
    global_mask = mask.to(dtype=torch.bool)
    if dd is not None and dd.enabled:
        local_mask = global_mask[dd.spatial_slice].contiguous()
    else:
        local_mask = global_mask
    if tuple(local_mask.shape) != spatial:
        raise ValueError(
            f"alarm_region {region.name!r} mesh mask shape {tuple(local_mask.shape)} "
            f"!= field spatial {spatial}"
        )
    region.local_mask = local_mask
    region.local_mask_key = cache_key
    return local_mask


def reduce_alarm_sample(
    *,
    mode: str,
    local_sum: float,
    local_count: float,
    local_min: float,
    local_max: float,
    local_ss_diff: float = 0.0,
    local_ss_ref: float = 0.0,
    domain_decomposition: DomainDecomposition | None = None,
) -> float | None:
    """
    Combine rank-local alarm statistics into a global scalar.

    Without an active decomposition the function reduces the local statistics. With one,
    it reduces them across ranks in float64. Empty global support returns ``None``.
    ``probe`` is the mean of a one-cell sample: the rank with the cell passes a count of
    1 and the others pass 0. ``rel_l2_delta`` returns
    ``sqrt(ss_diff) / (sqrt(ss_ref) + eps)``, with ``eps`` equal to
    ``dtype_eps(float64)``. The alarm sums accumulate in float64.

    Args:
        mode: The reduction: ``mean``, ``probe``, ``min``, ``max`` or ``rel_l2_delta``.
        local_sum: Sum of the masked values on this rank.
        local_count: Number of masked values on this rank.
        local_min: Minimum of the masked values on this rank, ``inf`` if there are none.
        local_max: Maximum of the masked values on this rank, ``-inf`` if there are
            none.
        local_ss_diff: Sum of the squared differences from the previous sample on this
            rank. Only ``rel_l2_delta`` reads it.
        local_ss_ref: Sum of the squares of the previous sample on this rank. Only
            ``rel_l2_delta`` reads it.
        domain_decomposition: The decomposition. ``None`` or a disabled one makes the
            reduction local.

    Returns:
        The scalar, or ``None`` when no rank has a masked value.

    Raises:
        ValueError: If ``mode`` is not a known reduction.
    """
    rel_l2_eps = dtype_eps(torch.float64)
    if not _dd_collective_active(domain_decomposition):
        if mode == "rel_l2_delta":
            if local_ss_ref <= 0.0 and local_ss_diff <= 0.0:
                return None
            return float((local_ss_diff**0.5) / ((local_ss_ref**0.5) + rel_l2_eps))
        if local_count <= 0.0:
            return None
        if mode == "mean" or mode == "probe":
            return local_sum / local_count
        if mode == "min":
            return local_min
        if mode == "max":
            return local_max
        raise ValueError(f"unsupported alarm reduce {mode!r}")

    device = torch.device("cpu")
    if mode == "rel_l2_delta":
        buf = torch.tensor(
            [local_ss_diff, local_ss_ref], dtype=torch.float64, device=device
        )
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        ss_diff, ss_ref = float(buf[0]), float(buf[1])
        if ss_ref <= 0.0 and ss_diff <= 0.0:
            return None
        return float((ss_diff**0.5) / ((ss_ref**0.5) + rel_l2_eps))

    if mode in ("mean", "probe"):
        buf = torch.tensor([local_sum, local_count], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        total_sum, total_count = float(buf[0]), float(buf[1])
        if total_count <= 0.0:
            return None
        return total_sum / total_count

    if mode == "min":
        buf = torch.tensor([local_min], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.MIN)
        val = float(buf[0])
        return None if val == float("inf") else val

    if mode == "max":
        buf = torch.tensor([local_max], dtype=torch.float64, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.MAX)
        val = float(buf[0])
        return None if val == float("-inf") else val

    raise ValueError(f"unsupported alarm reduce {mode!r}")


def sync_control_stop_reason(solver: BaseSolver) -> None:
    """
    Share a stop reason with every rank.

    If any rank set ``control_stop_reason``, every rank ends with a non-``None`` value.
    With several reasons, the first in rank order wins. The function does nothing
    without an active decomposition.

    Args:
        solver: The solver whose ``control_stop_reason`` the function updates.
    """
    dd = solver_decomposition(solver)
    if not _dd_collective_active(dd):
        return
    reason = solver.control_stop_reason
    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, reason)
    for item in gathered:
        if item is not None:
            solver.control_stop_reason = item
            return
