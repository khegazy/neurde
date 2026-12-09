# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The geometry of a rollout: its masks, styled overlays and boundary styles.

The masks are fluid, solid and blanked. The classification masks and the overlay layers
are what the recorder gathers and the offline viz draws. A boundary policy declares its
display style here. The solvers, the boundary classes, the recorder, both backends and
the viz layer all import it. It imports only the boundary config at run time, so none of
them forms a cycle through ``io``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from torch import Tensor

from neurde.config.common.boundary_conditions import FaceSide

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.obstacles.geometry import BaseObstacle

MASK_NAMES = ("fluid", "solid", "blanked")

OverlayKind = Literal["surface", "interior"]


@dataclass(frozen=True, slots=True)
class BoundaryDisplayStyle:
    """
    The viz tokens of a boundary policy.

    Args:
        key: The identifier of the style.
        label: The text of the legend entry.
        color: The color, as a CSS or hex string.
        hatch: A matplotlib hatch pattern, which every plot backend draws. `None` means
            no hatch.
        fill_interior: Whether the style suits volumetric inactive cells. A surface
            layer sets it false when the styles compose.
    """

    key: str
    label: str
    color: str
    hatch: str | None = None
    fill_interior: bool = False


@dataclass(frozen=True, slots=True)
class BoundaryOverlay:
    """
    One layer of a mask and a style, for scalar heatmaps, diagnostics and rollout viz.

    Args:
        mask: The boolean mask of the cells that the layer covers.
        style: The style that draws the layer.
        kind: ``surface`` or ``interior``.
    """

    mask: Tensor
    style: BoundaryDisplayStyle
    kind: OverlayKind


def compose_surface_style(
    momentum: BoundaryDisplayStyle | None,
    thermal: BoundaryDisplayStyle | None,
) -> BoundaryDisplayStyle:
    """
    Compose a surface style in which momentum owns the color and thermal owns the hatch.

    The result matches the solid-wall product of momentum and thermal. It does not
    collapse to the single color of a YAML ``type``. With no style at all, the result is
    a grey ``wall`` style.

    Args:
        momentum: The style of the momentum policy, or `None`.
        thermal: The style of the thermal policy, or `None`.

    Returns:
        The composed style. Its ``fill_interior`` is false.
    """
    if momentum is None and thermal is None:
        return BoundaryDisplayStyle(key="wall", label="wall", color="#7F7F7F")
    if thermal is None:
        assert momentum is not None
        return replace(momentum, fill_interior=False)
    if momentum is None:
        return replace(thermal, fill_interior=False)
    return BoundaryDisplayStyle(
        key=f"{momentum.key}+{thermal.key}",
        label=f"{momentum.label} + {thermal.label}",
        color=momentum.color,
        hatch=thermal.hatch if thermal.hatch is not None else momentum.hatch,
        fill_interior=False,
    )


def style_of(policy: object | None) -> BoundaryDisplayStyle | None:
    """
    Read ``DISPLAY`` from a policy instance or class.

    Args:
        policy: A policy instance or class, or `None`.

    Returns:
        The style, or `None` when the policy has no `BoundaryDisplayStyle` in
        ``DISPLAY``.
    """
    if policy is None:
        return None
    style = getattr(policy, "DISPLAY", None)
    if style is None:
        style = getattr(type(policy), "DISPLAY", None)
    return style if isinstance(style, BoundaryDisplayStyle) else None


def face_strip_mask(
    spatial_grid: Sequence[int],
    *,
    axis: int,
    side: FaceSide,
    device: torch.device | str | None = None,
) -> Tensor:
    """
    Build a boolean mask that is one cell thick on one face.

    Args:
        spatial_grid: The cells along each axis.
        axis: The axis of the face. It indexes *spatial_grid* directly, so the caller
            maps the physical axis to the memory axis.
        side: ``low`` for the first cell layer, any other side for the last.
        device: The device of the mask.

    Returns:
        The mask, shaped like the grid.

    Raises:
        IndexError: If *axis* is outside the grid.
    """
    grid = tuple(spatial_grid)
    mask = torch.zeros(grid, dtype=torch.bool, device=device)
    if axis < 0 or axis >= len(grid):
        raise IndexError(f"face axis {axis} out of range for grid {grid}")
    moved = torch.movedim(mask, axis, 0)
    if side == "low":
        moved[0] = True
    else:
        moved[-1] = True
    return torch.movedim(moved, 0, axis)


@dataclass(frozen=True, slots=True)
class RecordingOverlayLayer:
    """
    One persisted overlay: a ``uint8`` mask and its display attributes.

    Args:
        mask: The ``uint8`` mask.
        key: The identifier of the style.
        label: The text of the legend entry.
        color: The color, as a CSS or hex string.
        hatch: A matplotlib hatch pattern, or `None`.
        kind: ``surface`` or ``interior``.
        fill_interior: Whether the style suits volumetric inactive cells.
    """

    mask: np.ndarray
    key: str
    label: str
    color: str
    hatch: str | None
    kind: str
    fill_interior: bool


@dataclass(frozen=True, slots=True)
class RecordingGeometry:
    """
    The classification masks and the styled overlays for the gather and for offline viz.

    The invariant is ``blanked ⊆ solid`` and ``fluid == ~solid``, in the boolean sense.

    Args:
        fluid: The ``uint8`` mask of the fluid cells.
        solid: The ``uint8`` mask of the solid cells.
        blanked: The ``uint8`` mask of the cells that the viz blanks. They are solid
            cells.
        overlays: The overlay layers, in drawing order.
    """

    fluid: np.ndarray
    solid: np.ndarray
    blanked: np.ndarray
    overlays: tuple[RecordingOverlayLayer, ...]

    def validate(self) -> None:
        """
        Check the shapes and the dtypes of the masks and the invariant between them.

        Raises:
            ValueError: If a mask differs in shape from ``fluid``, a mask is not
                ``uint8``, ``blanked`` is not a subset of ``solid``, or ``fluid`` is not
                ``~solid``.
        """
        shape = self.fluid.shape
        for name in MASK_NAMES:
            arr = getattr(self, name)
            if arr.shape != shape:
                raise ValueError(
                    f"RecordingGeometry.{name} shape {arr.shape} != fluid {shape}"
                )
            if arr.dtype != np.uint8:
                raise ValueError(f"RecordingGeometry.{name} must be uint8")
        solid_b = self.solid.astype(bool)
        blanked_b = self.blanked.astype(bool)
        fluid_b = self.fluid.astype(bool)
        if np.any(blanked_b & ~solid_b):
            raise ValueError("RecordingGeometry invariant broken: blanked must ⊆ solid")
        if np.any(fluid_b != ~solid_b):
            raise ValueError("RecordingGeometry invariant broken: fluid must be ~solid")


@dataclass(frozen=True, slots=True)
class GeometryHistory:
    """
    The geometry of a rollout over its time slots.

    An obstacle that moves changes the masks from one frame to the next. The file keeps
    the geometry that the run starts with (the initial condition's) and, for each saved
    frame where it changed, the geometry from that slot on.

    Args:
        base: The geometry at the start of the run, before any change.
        slots: The time slots at which the geometry changed, ascending. Empty for a
            geometry that never moved.
        load: The function that returns the geometry of the change at one position of
            *slots*.
    """

    base: RecordingGeometry
    slots: np.ndarray
    load: Callable[[int], RecordingGeometry]

    def at(self, slot: int) -> RecordingGeometry:
        """
        Return the geometry that frame *slot* was recorded with.

        Args:
            slot: The time slot of the frame.

        Returns:
            The geometry of the last change at or before *slot*, or the base geometry
            when there is none.
        """
        position = int(np.searchsorted(self.slots, slot, side="right")) - 1
        return self.base if position < 0 else self.load(position)

    @property
    def moves(self) -> bool:
        """Whether the geometry changed during the run."""
        return len(self.slots) > 0


def _as_uint8_mask(mask: Tensor | np.ndarray) -> np.ndarray:
    if isinstance(mask, Tensor):
        arr = mask.detach().to(dtype=torch.bool, device="cpu").numpy()
    else:
        arr = np.asarray(mask, dtype=bool)
    return np.ascontiguousarray(arr.astype(np.uint8))


def overlay_layer_from_boundary_overlay(
    layer: BoundaryOverlay,
) -> RecordingOverlayLayer:
    """
    Convert a `BoundaryOverlay` to the layer that the file persists.

    Args:
        layer: The overlay to convert.

    Returns:
        The layer, with a ``uint8`` mask.
    """
    style = layer.style
    return RecordingOverlayLayer(
        mask=_as_uint8_mask(layer.mask),
        key=style.key,
        label=style.label,
        color=style.color,
        hatch=None if style.hatch is None else style.hatch,
        kind=layer.kind,
        fill_interior=style.fill_interior,
    )


def recording_geometry_from_masks(
    *,
    solid: Tensor | np.ndarray,
    blanked: Tensor | np.ndarray | None = None,
    overlays: Sequence[BoundaryOverlay] | Sequence[RecordingOverlayLayer] = (),
) -> RecordingGeometry:
    """
    Build the geometry with ``fluid = ~solid`` and an optional blanked mask.

    The function limits the blanked cells to the solid ones. A missing blanked mask is
    empty.

    Args:
        solid: The mask of the solid cells.
        blanked: The mask of the blanked cells. `None` means none.
        overlays: The overlays, as boundary overlays or as persisted layers.

    Returns:
        The validated geometry.
    """
    solid_u = _as_uint8_mask(solid)
    if blanked is None:
        blanked_u = np.zeros_like(solid_u)
    else:
        blanked_u = _as_uint8_mask(blanked)
        # Enforce ⊆ solid on write.
        blanked_u = blanked_u & solid_u
    fluid_u = (1 - solid_u).astype(np.uint8)
    out_layers: list[RecordingOverlayLayer] = []
    for layer in overlays:
        if isinstance(layer, RecordingOverlayLayer):
            out_layers.append(layer)
        else:
            out_layers.append(overlay_layer_from_boundary_overlay(layer))
    geom = RecordingGeometry(
        fluid=fluid_u,
        solid=solid_u,
        blanked=blanked_u,
        overlays=tuple(out_layers),
    )
    geom.validate()
    return geom


def assemble_recording_geometry(
    spatial_grid: Sequence[int],
    *,
    numeric: Numeric,
    solid: Tensor | None = None,
    blanked: Tensor | None = None,
    overlays: Sequence[BoundaryOverlay] = (),
) -> RecordingGeometry:
    """
    Assemble the classification masks and the styled overlays of a grid.

    The overlays keep the order given. A missing mask is empty, and the blanked cells
    must be on the grid of the solid ones.

    Args:
        spatial_grid: The cells along each axis.
        numeric: The numeric context of the run. Its device holds a default solid mask.
        solid: The mask of the solid cells. `None` means none.
        blanked: The mask of the blanked cells. `None` means none.
        overlays: The overlays, in drawing order.

    Returns:
        The geometry.

    Raises:
        ValueError: If the blanked mask and the solid mask differ in shape.
    """
    if solid is None:
        solid = torch.zeros(
            tuple(spatial_grid), dtype=torch.bool, device=numeric.device
        )
    if blanked is None:
        blanked = torch.zeros_like(solid, dtype=torch.bool)

    blanked = blanked.to(device=solid.device, dtype=torch.bool)
    if tuple(blanked.shape) != tuple(solid.shape):
        raise ValueError(
            f"blanked shape {tuple(blanked.shape)} != solid {tuple(solid.shape)}"
        )

    return recording_geometry_from_masks(
        solid=solid, blanked=blanked, overlays=overlays
    )


def mesh_obstacle_records(
    obstacles: Iterable[BaseObstacle] | None,
) -> list[dict[str, Any]]:
    """
    Collect the provenance and the solid masks of the obstacles loaded from a file.

    An obstacle without provenance is left out.

    Args:
        obstacles: The obstacles of the run. `None` or an empty collection gives no
            records.

    Returns:
        One dict for each obstacle, with ``provenance`` (a dict) and ``solid_mask``
        (``uint8``).
    """
    if not obstacles:
        return []
    records: list[dict[str, Any]] = []
    for obstacle in obstacles:
        if not obstacle.provenance:
            continue
        records.append(
            {
                "provenance": dict(obstacle.provenance),
                "solid_mask": obstacle.mask.detach().to("cpu").numpy().astype(np.uint8),
            }
        )
    return records


__all__ = [
    "MASK_NAMES",
    "BoundaryDisplayStyle",
    "BoundaryOverlay",
    "GeometryHistory",
    "OverlayKind",
    "RecordingGeometry",
    "RecordingOverlayLayer",
    "assemble_recording_geometry",
    "compose_surface_style",
    "face_strip_mask",
    "mesh_obstacle_records",
    "overlay_layer_from_boundary_overlay",
    "recording_geometry_from_masks",
    "style_of",
]
