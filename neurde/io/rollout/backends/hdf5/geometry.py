# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The mask, overlay and mesh-provenance groups of an HDF5 rollout (``/geometry``).

The file writes and reads the ``geometry`` group: the classification masks, the overlay
layers and the provenance of mesh obstacles with their solid masks. ``masks`` and
``overlays`` hold the geometry that the run starts with. An obstacle that moves adds
``history``: the time slot of each change and, for each, the ``solid`` and ``blanked``
masks and the mask of each overlay layer (``fluid`` is ``~solid``).

``hdf5/writer.py`` writes the group, and
``GroupedRolloutReader`` reads it. The file mirrors ``adios2/geometry.py``, so both
backends store the same names for the geometry.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import h5py
import numpy as np

from neurde.io.rollout.contract import GEOMETRY_DISK_GROUP
from neurde.io.rollout.geometry_metadata import (
    MASK_NAMES,
    GeometryHistory,
    RecordingGeometry,
    RecordingOverlayLayer,
    mesh_obstacle_records,
)


def write_mesh_geometry(
    h5file: h5py.File,
    obstacles: Iterable[Any] | None,
) -> int:
    """
    Write the ``/geometry/mesh_{i}/`` groups of the mesh obstacles.

    Each group holds the provenance as attributes and the ``solid_mask`` dataset. A list
    or dict value becomes a JSON string. A bool, an integer or a float keeps its type.
    Any other value becomes a string.

    Args:
        h5file: The open rollout file.
        obstacles: The run's obstacles, or ``None``. Only mesh obstacles contribute.

    Returns:
        The number of mesh groups written.
    """
    records = mesh_obstacle_records(obstacles)
    if not records:
        return 0

    root = h5file.require_group(GEOMETRY_DISK_GROUP)
    for index, record in enumerate(records):
        group = root.require_group(f"mesh_{index}")
        prov = record["provenance"]
        for key, value in prov.items():
            if isinstance(value, (list, dict)):
                group.attrs[key] = json.dumps(value)
            elif isinstance(value, (bool, np.bool_)):
                group.attrs[key] = bool(value)
            elif isinstance(value, (int, np.integer)):
                group.attrs[key] = int(value)
            elif isinstance(value, (float, np.floating)):
                group.attrs[key] = float(value)
            else:
                group.attrs[key] = str(value)
        mask = np.ascontiguousarray(record["solid_mask"])
        if "solid_mask" in group:
            del group["solid_mask"]
        group.create_dataset(
            "solid_mask",
            data=mask,
            compression="gzip",
            compression_opts=4,
        )
    return len(records)


HISTORY_GROUP = "history"
"""The group of ``geometry`` that holds the changes of a moving geometry."""

HISTORY_CHUNK = 64
"""The number of changes in a chunk of the ``history/slot`` dataset."""


def write_recording_geometry(
    h5file: h5py.File,
    geometry: RecordingGeometry,
) -> None:
    """
    Write ``geometry/masks`` and ``geometry/overlays``, the start geometry of a run.

    The function validates *geometry* first. It stores each hatch of ``None`` as an
    empty string.

    Args:
        h5file: The open rollout file.
        geometry: The classification masks and overlays to store.
    """
    geometry.validate()
    root = h5file.require_group(GEOMETRY_DISK_GROUP)
    masks = root.require_group("masks")
    for name in MASK_NAMES:
        data = np.ascontiguousarray(getattr(geometry, name))
        if name in masks:
            del masks[name]
        masks.create_dataset(
            name,
            data=data,
            compression="gzip",
            compression_opts=4,
        )

    if "overlays" in root:
        del root["overlays"]
    overlays = root.create_group("overlays")
    for index, layer in enumerate(geometry.overlays):
        group = overlays.create_group(f"overlay_{index}")
        group.attrs["key"] = layer.key
        group.attrs["label"] = layer.label
        group.attrs["color"] = layer.color
        group.attrs["kind"] = layer.kind
        group.attrs["fill_interior"] = layer.fill_interior
        if layer.hatch is None:
            group.attrs["hatch"] = ""
        else:
            group.attrs["hatch"] = layer.hatch
        group.create_dataset(
            "mask",
            data=np.ascontiguousarray(layer.mask),
            compression="gzip",
            compression_opts=4,
        )


def append_geometry_change(
    h5file: h5py.File,
    slot: int,
    geometry: RecordingGeometry,
) -> None:
    """
    Record that the geometry is *geometry* from time slot *slot* on.

    The change goes at the end of ``geometry/history``, which the function creates at the
    first change. A second change at the same slot replaces the first. The datasets hold
    one entry for each change, chunked by entry, so a long run with an obstacle that
    moves grows by what it records and does not rewrite what it has.

    Args:
        h5file: The open rollout file.
        slot: The time slot of the first frame that has this geometry.
        geometry: The geometry from that slot on.

    Raises:
        ValueError: If *slot* is before the last change, or *geometry* has a different
            number of overlay layers from the one that the run started with.
    """
    geometry.validate()
    root = h5file[GEOMETRY_DISK_GROUP]
    n_layers = len(root["overlays"])
    if len(geometry.overlays) != n_layers:
        raise ValueError(
            f"the geometry has {len(geometry.overlays)} overlay layers and the run "
            f"started with {n_layers}"
        )
    masks = {
        "solid": geometry.solid,
        "blanked": geometry.blanked,
        **{f"overlay_{i}": layer.mask for i, layer in enumerate(geometry.overlays)},
    }
    shape = geometry.solid.shape
    history = root.require_group(HISTORY_GROUP)
    if "slot" not in history:
        history.create_dataset(
            "slot",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(HISTORY_CHUNK,),
        )
        for name in masks:
            history.create_dataset(
                name,
                shape=(0, *shape),
                maxshape=(None, *shape),
                dtype=np.uint8,
                chunks=(1, *shape),
                compression="gzip",
                compression_opts=4,
            )
    slots = history["slot"]
    n = slots.shape[0]
    if n and slot < int(slots[n - 1]):
        raise ValueError(
            f"the geometry changes at slot {slot}, before its last change at "
            f"{int(slots[n - 1])}"
        )
    entry = n - 1 if n and slot == int(slots[n - 1]) else n
    if entry == n:
        slots.resize(n + 1, axis=0)
        for name in masks:
            history[name].resize(n + 1, axis=0)
    slots[entry] = slot
    for name, mask in masks.items():
        history[name][entry] = np.ascontiguousarray(mask)


def write_geometry_group(
    h5file: h5py.File,
    obstacles: Iterable[Any] | None,
    *,
    recording_geometry: RecordingGeometry,
) -> int:
    """
    Write the mesh provenance and the classification and overlay geometry.

    Args:
        h5file: The open rollout file.
        obstacles: The run's obstacles, or ``None``.
        recording_geometry: The classification masks and overlays.

    Returns:
        The number of mesh groups written.
    """
    n_mesh = write_mesh_geometry(h5file, obstacles)
    write_recording_geometry(h5file, recording_geometry)
    return n_mesh


def read_geometry_mask(h5file: h5py.File, name: str) -> np.ndarray:
    """
    Read one classification mask of ``/geometry/masks``.

    Args:
        h5file: The open rollout file.
        name: The mask name: ``fluid``, ``solid`` or ``blanked``.

    Returns:
        The mask as the uint8 array that the writer stored.

    Raises:
        KeyError: If the file lacks the mask.
    """
    path = f"{GEOMETRY_DISK_GROUP}/masks/{name}"
    if path not in h5file:
        raise KeyError(f"rollout missing /{path}")
    return np.asarray(h5file[path][()], dtype=np.uint8)


def read_recording_geometry(h5file: h5py.File) -> RecordingGeometry:
    """
    Read ``geometry/masks`` and ``geometry/overlays``, the start geometry of a run.

    The file must hold both.

    Args:
        h5file: The open rollout file.

    Returns:
        The validated geometry of the file.

    Raises:
        KeyError: If the file lacks the ``geometry`` group, a mask or the overlays.
    """
    if GEOMETRY_DISK_GROUP not in h5file:
        raise KeyError("rollout missing /geometry (fluid/solid/blanked masks required)")
    root = h5file[GEOMETRY_DISK_GROUP]
    if "masks" not in root:
        raise KeyError("rollout missing /geometry/masks")
    masks = root["masks"]
    for name in MASK_NAMES:
        if name not in masks:
            raise KeyError(f"rollout missing /geometry/masks/{name}")
    fluid = np.asarray(masks["fluid"][()], dtype=np.uint8)
    solid = np.asarray(masks["solid"][()], dtype=np.uint8)
    blanked = np.asarray(masks["blanked"][()], dtype=np.uint8)

    layers: list[RecordingOverlayLayer] = []
    if "overlays" not in root:
        raise KeyError("rollout missing /geometry/overlays")
    overlays = root["overlays"]
    keys = sorted(
        overlays.keys(),
        key=lambda k: int(k.split("_", 1)[1]) if "_" in k else k,
    )
    for key in keys:
        group = overlays[key]
        hatch_raw = group.attrs.get("hatch", "")
        hatch = None if hatch_raw in ("", b"") else str(hatch_raw)
        layers.append(
            RecordingOverlayLayer(
                mask=np.asarray(group["mask"][()], dtype=np.uint8),
                key=str(group.attrs.get("key", key)),
                label=str(group.attrs.get("label", key)),
                color=str(group.attrs.get("color", "#7F7F7F")),
                hatch=hatch,
                kind=str(group.attrs.get("kind", "surface")),
                fill_interior=bool(group.attrs.get("fill_interior", False)),
            )
        )
    geom = RecordingGeometry(
        fluid=fluid,
        solid=solid,
        blanked=blanked,
        overlays=tuple(layers),
    )
    geom.validate()
    return geom


def read_geometry_history(h5file: h5py.File) -> GeometryHistory:
    """
    Read the geometry that a run starts with and the changes that it records.

    The history reads an entry from the file when :meth:`GeometryHistory.at` asks for it,
    so the file has to stay open while the history is in use.

    Args:
        h5file: The open rollout file.

    Returns:
        The history. A file with no ``geometry/history`` has no changes. The file must
        hold the starting geometry (:func:`read_recording_geometry` names what it lacks).
    """
    base = read_recording_geometry(h5file)
    history = h5file[GEOMETRY_DISK_GROUP].get(HISTORY_GROUP)
    if history is None:
        return GeometryHistory(
            base=base,
            slots=np.empty(0, dtype=np.int64),
            load=lambda _entry: base,
        )

    @functools.lru_cache(maxsize=4)
    def load(entry: int) -> RecordingGeometry:
        solid = np.asarray(history["solid"][entry], dtype=np.uint8)
        geometry = RecordingGeometry(
            fluid=(1 - solid).astype(np.uint8),
            solid=solid,
            blanked=np.asarray(history["blanked"][entry], dtype=np.uint8),
            overlays=tuple(
                replace(
                    layer,
                    mask=np.asarray(history[f"overlay_{i}"][entry], dtype=np.uint8),
                )
                for i, layer in enumerate(base.overlays)
            ),
        )
        geometry.validate()
        return geometry

    return GeometryHistory(
        base=base, slots=np.asarray(history["slot"][()], dtype=np.int64), load=load
    )
