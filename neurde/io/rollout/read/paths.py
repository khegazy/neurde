# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The path resolution and the layout discovery of grouped rollout files.

The file defines ``RolloutHandle``, lists the keys of each partition, builds a
``FieldInventory``, infers the layout profile, and resolves the disk path of a field.

The readers, ``scan.py``, the dataset resolver, the coarse-graining code and the viz
code import it. The path helpers work on any handle, so they sit below the reader
classes that use them.
"""

from __future__ import annotations

from collections.abc import Container, Iterable

import h5py

from neurde.io.rollout.attrs import LAYOUT_PROFILE_ATTR
from neurde.io.rollout.contract import GEOMETRY_DISK_GROUP
from neurde.io.rollout.layout import (
    DISTS_DISK_GROUP,
    LAYOUT_PROFILES,
    MESOSCOPIC_DISK_GROUP,
    OBSERVABLES_DISK_GROUP,
    OBSTACLES_DISK_GROUP,
    PAIRED_SIDES,
    TIME_KEYS,
    LayoutProfile,
    PairedSide,
    grouped_disk_path,
    paired_disk_path,
)
from neurde.io.rollout.read.file import ArrayDataset, InMemoryRolloutFile
from neurde.io.rollout.read.inventory import FieldInventory
from neurde.io.rollout.scan import attr_as_str

RolloutHandle = h5py.File | InMemoryRolloutFile
type RolloutNode = h5py.Dataset | h5py.Group | ArrayDataset


def _group_child_key(full_path: str, group: str) -> str | None:
    """Return the immediate child name under ``group/``, or ``None`` if unrelated."""
    prefix = f"{group}/"
    if not full_path.startswith(prefix):
        return None
    relative = full_path[len(prefix) :]
    if not relative or "/" in relative:
        return None
    return relative


def _is_dataset_node(obj: RolloutNode) -> bool:
    if isinstance(obj, h5py.Dataset):
        return True
    return getattr(obj, "shape", None) is not None and not isinstance(obj, h5py.Group)


def list_group_child_keys_from_paths(paths: Iterable[str], group: str) -> list[str]:
    """
    List the dataset names directly under ``group/`` from flat path strings.

    Args:
        paths: The flat dataset paths.
        group: The group path.

    Returns:
        The sorted names.
    """
    keys = {_group_child_key(path, group) for path in paths}
    return sorted(key for key in keys if key is not None)


def list_group_dataset_keys(handle: RolloutHandle, group: str) -> list[str]:
    """
    List the dataset names directly under ``group/`` with ``visititems``.

    The function works for nested HDF5 groups and for flat in-memory handles.

    Args:
        handle: The open rollout handle.
        group: The group path.

    Returns:
        The sorted names.
    """
    keys: set[str] = set()

    def visit(name: str, obj: RolloutNode) -> None:
        if not _is_dataset_node(obj):
            return
        child = _group_child_key(name, group)
        if child is not None:
            keys.add(child)

    handle.visititems(visit)
    return sorted(keys)


def list_observable_keys(handle: RolloutHandle) -> list[str]:
    """
    List the macroscopic field names under ``observables/``.

    The list excludes the ``time/`` keys. The function supports both layout profiles:

    - ``single``: ``observables/<key>`` is a dataset.
    - ``paired``: ``observables/<key>/{pred,target}`` are datasets.

    Args:
        handle: The open rollout handle.

    Returns:
        The sorted names.
    """
    prefix = f"{OBSERVABLES_DISK_GROUP}/"
    keys: set[str] = set()

    def visit(name: str, obj: RolloutNode) -> None:
        if not _is_dataset_node(obj):
            return
        if not name.startswith(prefix):
            return
        relative = name[len(prefix) :]
        parts = relative.split("/")
        if not parts or parts[0] in TIME_KEYS:
            return
        if len(parts) == 1:
            keys.add(parts[0])
        elif len(parts) == 2 and parts[1] in PAIRED_SIDES:
            keys.add(parts[0])

    handle.visititems(visit)
    return sorted(keys)


def list_observable_keys_from_paths(paths: Iterable[str]) -> list[str]:
    """
    List the observable names from flat grouped paths, such as ADIOS2 step payloads.

    Args:
        paths: The flat dataset paths.

    Returns:
        The sorted names.
    """
    prefix = f"{OBSERVABLES_DISK_GROUP}/"
    keys: set[str] = set()
    for path in paths:
        if not path.startswith(prefix):
            continue
        relative = path[len(prefix) :]
        parts = relative.split("/")
        if not parts or parts[0] in TIME_KEYS:
            continue
        if len(parts) == 1:
            keys.add(parts[0])
        elif len(parts) == 2 and parts[1] in PAIRED_SIDES:
            keys.add(parts[0])
    return sorted(keys)


def list_obstacle_keys(handle: RolloutHandle) -> list[str]:
    """
    List the obstacle records that a sample can read.

    These are the names under ``obstacles/`` and ``fluid_mask``. A run records no fluid
    mask of its own, because the masks of its geometry are the same cells
    (``geometry/masks`` and, for an obstacle that moves, ``geometry/history``). A file
    that holds a ``fluid_mask`` under ``obstacles/`` keeps it. A converted rollout can.

    Args:
        handle: The open rollout handle.

    Returns:
        The sorted names.
    """
    keys = list_group_dataset_keys(handle, OBSTACLES_DISK_GROUP)
    if "fluid_mask" not in keys and f"{GEOMETRY_DISK_GROUP}/masks/fluid" in handle:
        keys = sorted([*keys, "fluid_mask"])
    return keys


def list_mesoscopic_scalar_keys(handle: RolloutHandle) -> list[str]:
    """
    List the scalar mesoscopic fields directly under ``mesoscopic/``.

    The list excludes ``dists/``.

    Args:
        handle: The open rollout handle.

    Returns:
        The sorted names.
    """
    return [
        key
        for key in list_group_dataset_keys(handle, MESOSCOPIC_DISK_GROUP)
        if key != "dists"
    ]


def list_mesoscopic_scalar_keys_from_paths(paths: Iterable[str]) -> list[str]:
    """
    List the mesoscopic scalar names from flat grouped paths.

    The list excludes ``dists/``.

    Args:
        paths: The flat dataset paths.

    Returns:
        The names.
    """
    return [
        key
        for key in list_group_child_keys_from_paths(paths, MESOSCOPIC_DISK_GROUP)
        if key != "dists"
    ]


def discover_field_inventory(handle: RolloutHandle) -> FieldInventory:
    """
    Build a :class:`FieldInventory` from an open grouped rollout handle.

    Args:
        handle: The open rollout handle.

    Returns:
        The dists, mesoscopic, observables and obstacles names.
    """
    return FieldInventory(
        dists=tuple(list_group_dataset_keys(handle, DISTS_DISK_GROUP)),
        mesoscopic=tuple(list_mesoscopic_scalar_keys(handle)),
        observables=tuple(list_observable_keys(handle)),
        obstacles=tuple(list_obstacle_keys(handle)),
    )


def discover_field_inventory_from_paths(paths: Iterable[str]) -> FieldInventory:
    """
    Build a :class:`FieldInventory` from flat grouped path strings.

    Args:
        paths: The flat dataset paths.

    Returns:
        The dists, mesoscopic and observables names.
    """
    path_list = list(paths)
    return FieldInventory(
        dists=tuple(list_group_child_keys_from_paths(path_list, DISTS_DISK_GROUP)),
        mesoscopic=tuple(list_mesoscopic_scalar_keys_from_paths(path_list)),
        observables=tuple(list_observable_keys_from_paths(path_list)),
    )


def infer_layout_profile(handle: RolloutHandle) -> LayoutProfile:
    """
    Return the layout profile of a handle.

    The ``layout_profile`` attribute decides when it exists. Otherwise the profile is
    ``paired`` if any ``observables/<key>/pred`` dataset exists, and ``single`` if none
    does.

    Args:
        handle: The open rollout handle.

    Returns:
        The layout profile.

    Raises:
        ValueError: If the attribute names an unknown profile.
    """
    raw = handle.attrs.get(LAYOUT_PROFILE_ATTR)
    if raw is not None:
        value = attr_as_str(raw)
        if value in LAYOUT_PROFILES:
            return value  # type: ignore[return-value]
        raise ValueError(f"Unknown layout_profile {value!r}")

    for name, obj in _iter_visit(handle):
        if not _is_dataset_node(obj):
            continue
        if name.startswith("observables/") and name.endswith("/pred"):
            return "paired"
    return "single"


def _iter_visit(handle: RolloutHandle) -> list[tuple[str, RolloutNode]]:
    items: list[tuple[str, RolloutNode]] = []

    def visit(name: str, obj: RolloutNode) -> None:
        items.append((name, obj))

    handle.visititems(visit)
    return items


def grouped_dataset_path(available: Container[str], source: str, key: str) -> str:
    """
    Return the on-disk path of a dataset when it exists.

    Args:
        available: The paths that exist, as a container.
        source: The partition of the field.
        key: The field name.

    Returns:
        The path of ``(source, key)``.

    Raises:
        KeyError: If the dataset does not exist.
    """
    path = grouped_disk_path(source, key)
    if path not in available:
        raise KeyError(f"{source} field {key!r} not found at {path!r}.")
    return path


def observable_dataset_path(
    handle: RolloutHandle,
    field: str,
    *,
    side: PairedSide | None = None,
) -> str:
    """
    Return the grouped disk path of a macroscopic observable.

    For the ``single`` profile, omit *side*. For ``paired``, *side* selects ``pred`` or
    ``target``.

    Args:
        handle: The open rollout handle.
        field: The observable name.
        side: The paired side, or ``None`` for the ``single`` profile.

    Returns:
        The path of the dataset.

    Raises:
        KeyError: If the observable or its paired dataset does not exist.
        ValueError: If *side* is missing for a paired observable, or given for a
            single-profile one.
    """
    grouped = f"observables/{field}"
    if grouped not in handle and side is None:
        # Flat in-memory handles only store leaf paths.
        if any(
            key.startswith(f"{grouped}/") and key.rsplit("/", 1)[-1] in PAIRED_SIDES
            for key in handle.keys()
        ):
            raise ValueError(
                f"Observable {field!r} uses the paired layout; pass side='pred' "
                "or side='target'."
            )
        raise KeyError(
            f"Observable {field!r} not found at {grouped!r}. "
            f"Available keys: {sorted(handle.keys())}."
        )

    if grouped in handle:
        node = handle[grouped]
        if _is_dataset_node(node):
            if side is not None:
                raise ValueError(
                    f"Observable {field!r} is a single-profile dataset; "
                    f"got unexpected side={side!r}."
                )
            return grouped
        if side is None:
            raise ValueError(
                f"Observable {field!r} uses the paired layout; pass side='pred' "
                "or side='target'."
            )
        path = paired_disk_path("observables", field, side)
        if path not in handle:
            raise KeyError(
                f"Paired observable path {path!r} not found. "
                f"Available keys: {sorted(handle.keys())}."
            )
        return path

    if side is None:
        raise KeyError(
            f"Observable {field!r} not found at {grouped!r}. "
            f"Available keys: {sorted(handle.keys())}."
        )
    path = paired_disk_path("observables", field, side)
    if path not in handle:
        raise KeyError(
            f"Paired observable path {path!r} not found. "
            f"Available keys: {sorted(handle.keys())}."
        )
    return path
