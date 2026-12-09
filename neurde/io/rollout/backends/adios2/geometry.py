# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The mask, overlay and mesh-solid variables of a BP rollout (``geometry/...``).

The file builds the variables that a step carries, builds the overlay attribute, and
reads the masks and overlays back. The initial step holds the geometry that the run
starts with. An obstacle that moves adds a step of geometry alone before each saved frame
whose masks changed, so the slot of a change is the number of frames before its step.

``recording.py`` writes the variables and ``GroupedRolloutReader`` reads them. The file
mirrors ``hdf5/geometry.py``, so both backends store the same names for the geometry.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurde.io.rollout.geometry_metadata import (
    MASK_NAMES,
    GeometryHistory,
    RecordingGeometry,
    RecordingOverlayLayer,
    mesh_obstacle_records,
)
from neurde.io.rollout.read.bp import (
    GEOMETRY_PREFIX,
    carries_fields,
    open_bp_stream,
    read_bp_merged_attributes,
)

OVERLAYS_ATTR = "geometry_overlays"
"""The overlays' display attributes (a JSON list), apart from their masks."""

_MASKS = f"{GEOMETRY_PREFIX}masks/"
_OVERLAYS = f"{GEOMETRY_PREFIX}overlays/"


def geometry_variables(
    geometry: RecordingGeometry, obstacles: Iterable[Any] | None
) -> dict[str, torch.Tensor]:
    """
    Build the geometry variables of a step.

    The variables are the classification masks, the overlay masks and the mesh solids.
    Their names mirror the HDF5 groups: ``geometry/masks/<name>``,
    ``geometry/overlays/overlay_<i>/mask`` and ``geometry/mesh_<i>/solid_mask``.

    Args:
        geometry: The classification masks and overlays. The function validates it.
        obstacles: The run's obstacles, or ``None``. Only mesh obstacles contribute,
            each with its ``solid_mask``.

    Returns:
        The tensors by variable name.
    """
    variables: dict[str, torch.Tensor] = {}
    geometry.validate()
    for name in MASK_NAMES:
        variables[f"{_MASKS}{name}"] = torch.from_numpy(
            np.ascontiguousarray(getattr(geometry, name))
        )
    for index, layer in enumerate(geometry.overlays):
        variables[f"{_OVERLAYS}overlay_{index}/mask"] = torch.from_numpy(
            np.ascontiguousarray(layer.mask)
        )
    for index, record in enumerate(mesh_obstacle_records(obstacles)):
        variables[f"{GEOMETRY_PREFIX}mesh_{index}/solid_mask"] = torch.from_numpy(
            np.ascontiguousarray(record["solid_mask"])
        )
    return variables


def overlay_attributes(geometry: RecordingGeometry) -> dict[str, str]:
    """
    Build the BP attribute that carries the display attributes of the overlays.

    Args:
        geometry: The geometry whose overlays the attribute describes.

    Returns:
        A mapping with one attribute, ``geometry_overlays``. Its value is a JSON list
        with the key, label, color, hatch, kind and ``fill_interior`` of each overlay.
    """
    return {
        OVERLAYS_ATTR: json.dumps(
            [
                {
                    "key": layer.key,
                    "label": layer.label,
                    "color": layer.color,
                    "hatch": layer.hatch,
                    "kind": layer.kind,
                    "fill_interior": layer.fill_interior,
                }
                for layer in geometry.overlays
            ]
        )
    }


def _geometry_steps(path: Path) -> list[tuple[int, dict[str, np.ndarray]]]:
    """
    Read the geometry variables of every step that holds geometry.

    Args:
        path: Path of the ``.bp`` rollout.

    Returns:
        The steps in stream order, each with the number of frames before it and its
        masks and overlay masks by variable name. The first is the geometry that the
        run starts with.
    """
    steps: list[tuple[int, dict[str, np.ndarray]]] = []
    frames = 0
    with open_bp_stream(str(path)) as stream:
        for _ in stream:
            available = stream.available_variables() or {}
            names = [n for n in available if str(n).startswith((_MASKS, _OVERLAYS))]
            if names:
                steps.append(
                    (frames, {str(n): np.asarray(stream.read(n)).copy() for n in names})
                )
            if carries_fields(available):
                frames += 1
    return steps


def _geometry_of(
    arrays: dict[str, np.ndarray], layers: list[RecordingOverlayLayer]
) -> RecordingGeometry:
    """The geometry that the variables of one step hold, with *layers* styles."""
    for name in MASK_NAMES:
        if f"{_MASKS}{name}" not in arrays:
            raise KeyError(f"rollout missing {_MASKS}{name}")
    geometry = RecordingGeometry(
        fluid=np.asarray(arrays[f"{_MASKS}fluid"], dtype=np.uint8),
        solid=np.asarray(arrays[f"{_MASKS}solid"], dtype=np.uint8),
        blanked=np.asarray(arrays[f"{_MASKS}blanked"], dtype=np.uint8),
        overlays=tuple(
            replace(
                layer,
                mask=np.asarray(arrays[f"{_OVERLAYS}overlay_{i}/mask"], dtype=np.uint8),
            )
            for i, layer in enumerate(layers)
        ),
    )
    geometry.validate()
    return geometry


def _overlay_styles(path: Path) -> list[RecordingOverlayLayer]:
    """The overlay layers of a rollout, with their display styles and empty masks."""
    described = json.loads(
        read_bp_merged_attributes(str(path)).get(OVERLAYS_ATTR, "[]")
    )
    return [
        RecordingOverlayLayer(
            mask=np.empty(0, dtype=np.uint8),
            key=layer["key"],
            label=layer["label"],
            color=layer["color"],
            hatch=layer["hatch"],
            kind=layer["kind"],
            fill_interior=layer["fill_interior"],
        )
        for layer in described
    ]


def read_geometry_mask(path: Path, name: str) -> np.ndarray:
    """
    Read one classification mask of a BP rollout, as the run starts with it.

    The function reads it without the rest of the stream.

    Args:
        path: Path of the ``.bp`` rollout.
        name: The mask name: ``fluid``, ``solid`` or ``blanked``.

    Returns:
        The mask, a uint8 array of the spatial grid.

    Raises:
        KeyError: If no step of the rollout holds the mask.
    """
    variable = f"{_MASKS}{name}"
    with open_bp_stream(str(path)) as stream:
        for _ in stream:
            if variable in (stream.available_variables() or {}):
                return np.asarray(stream.read(variable), dtype=np.uint8).copy()
    raise KeyError(f"rollout missing {variable}")


def read_geometry_history(path: Path) -> GeometryHistory:
    """
    Read the geometry that a BP rollout starts with and the changes that it records.

    The function reads every geometry step, so the history holds each change in memory.

    Args:
        path: Path of the ``.bp`` rollout.

    Returns:
        The history. A rollout whose obstacles never moved has no changes.

    Raises:
        KeyError: If the rollout lacks one of the masks.
    """
    steps = _geometry_steps(path)
    if not steps:
        raise KeyError(f"rollout missing {_MASKS}fluid")
    layers = _overlay_styles(path)
    base = _geometry_of(steps[0][1], layers)
    changes = [_geometry_of(arrays, layers) for _, arrays in steps[1:]]
    return GeometryHistory(
        base=base,
        slots=np.asarray([slot for slot, _ in steps[1:]], dtype=np.int64),
        load=changes.__getitem__,
    )
