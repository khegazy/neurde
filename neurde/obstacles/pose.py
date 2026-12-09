# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pose of an obstacle as a checkpoint keeps it, and the helpers that apply a pose.

The checkpoint resume of the runtime control, the solver families and the IBM manager
import this module. It is separate from `bound` so that they read a pose without
importing a bound obstacle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from neurde.obstacles.geometry import PosedObstacle
from neurde.utils.layout import component_axis_index

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition


@dataclass(frozen=True, slots=True)
class ObstaclePose:
    """
    Where an obstacle is, how fast its wall moves and what a control drove.

    The pose holds the center of the obstacle, the velocity of its wall and the
    parameters that a control drove on its geometry.

    Args:
        center: The center, in cells, one value per axis. ``None`` for a geometry
            without a center.
        velocity: The wall velocity, in cells. ``None`` when the wall has none.
        parameters: What a control drove on the geometry, in cells, by dotted name. A
            finite-volume wall obstacle keeps these, because the case states where it
            started.
    """

    center: tuple[float, ...] | None = None
    velocity: tuple[float, ...] | None = None
    parameters: Mapping[str, float] = field(default_factory=dict)

    def to_checkpoint(self) -> dict[str, Any]:
        """
        Return the pose as the mapping a checkpoint stores.

        Returns:
            A dict. It has ``parameters`` when there are any, ``center`` as a list when
            set, and ``wall_velocity`` as a list when set.
        """
        out: dict[str, Any] = {}
        if self.parameters:
            out["parameters"] = dict(self.parameters)
        if self.center is not None:
            out["center"] = list(self.center)
        if self.velocity is not None:
            out["wall_velocity"] = list(self.velocity)
        return out

    @classmethod
    def from_checkpoint(cls, raw: Mapping[str, Any]) -> ObstaclePose:
        """
        Rebuild a pose from the mapping a checkpoint stores.

        Args:
            raw: The mapping that `to_checkpoint` wrote. A missing key gives ``None``,
                or an empty ``parameters``.

        Returns:
            The pose.
        """
        center, velocity = raw.get("center"), raw.get("wall_velocity")
        return cls(
            center=None if center is None else tuple(center),
            velocity=None if velocity is None else tuple(velocity),
            parameters=dict(raw.get("parameters", {})),
        )


def apply_absolute_center_components(
    geom: PosedObstacle, comps: Mapping[str, float], domain: DomainDecomposition
) -> None:
    """
    Move a geometry to the center whose components are given on the global grid.

    The components that *comps* does not name keep their value.

    Args:
        geom: The obstacle to move.
        comps: The new center components by axis name (``x``, ``y`` or ``z``), in cells
            on the global grid.
        domain: The domain decomposition. It converts the components to this rank's
            local grid.
    """
    center = geom.center.to(dtype=torch.float64).reshape(-1).clone()
    for comp, val in domain.to_local_pose(comps).items():
        center[component_axis_index(comp)] = val
    geom.move_to(center)


def wall_velocity_from_components(
    comps: Mapping[str, float],
    *,
    ndim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """
    Build a wall velocity vector from its components.

    Args:
        comps: The velocity components by axis name (``x``, ``y`` or ``z``).
        ndim: The number of spatial axes.
        dtype: The dtype of the vector.
        device: The device of the vector.

    Returns:
        A tensor of shape ``(ndim,)``. The components that *comps* does not name are
        zero.
    """
    wall_vel = torch.zeros(ndim, dtype=dtype, device=device)
    for comp, val in comps.items():
        wall_vel[component_axis_index(comp)] = val
    return wall_vel
