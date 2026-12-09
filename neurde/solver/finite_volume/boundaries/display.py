# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The overlay strips of the resolved faces of a finite-volume run.

The solver imports this file to build the boundary overlays of a rollout file. The style
of a strip is the ``display`` of the behaviour of the face type
(:class:`~neurde.solver.finite_volume.boundaries.behaviour.FiniteVolumeFaceBehaviour`). The file is
separate from the face resolution, which has no use for the rollout colour table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from neurde.config.common.boundary_conditions import FaceSide, GhostSpec
from neurde.io.rollout.geometry_metadata import BoundaryOverlay, face_strip_mask
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face
from neurde.utils.layout import SPATIAL_AXIS_NAMES


def face_overlays(
    faces: Mapping[str, tuple[GhostSpec, GhostSpec]],
    spatial_grid: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> list[BoundaryOverlay]:
    """
    Build the surface overlay strips of a face map.

    Axis ``a`` of the face map is axis ``a`` of ``spatial_grid``.

    Args:
        faces: The resolved ghost specs, ``{x: (low, high), ...}``, by axis name.
            An axis with no pair gets no strip.
        spatial_grid: The cell count of each spatial axis.
        device: The device of the masks. ``None`` is the default device of torch.

    Returns:
        One overlay for each face, one cell thick, in axis order and low side first.

    Raises:
        ValueError: If a face resolves to another face before it is drawn, and so has no
            style.
    """
    layers: list[BoundaryOverlay] = []
    grid = tuple(spatial_grid)
    sides: tuple[FaceSide, FaceSide] = ("low", "high")
    for axis, name in enumerate(SPATIAL_AXIS_NAMES[: len(grid)]):
        pair = faces.get(name)
        if pair is None:
            continue
        for spec, side in zip(pair, sides, strict=True):
            style = finite_volume_face(spec.type).display
            if style is None:
                raise ValueError(
                    f"the {spec.type!r} face has no style: it resolves to another face "
                    "before it is drawn"
                )
            layers.append(
                BoundaryOverlay(
                    mask=face_strip_mask(grid, axis=axis, side=side, device=device),
                    style=style,
                    kind="surface",
                )
            )
    return layers
