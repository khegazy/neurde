# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The helpers that read an ADIOS2 BP stream step by step.

The file opens a BP stream and reads its attributes and steps. It counts the steps that
hold frames and extracts a field slab from the payload of one step.

``adios2/geometry.py``, ``adios2/grouped.py``, ``adios2/recording.py``,
``read/grouped.py`` and the coarse-graining ADIOS2 store import it. The helpers read a
stream without materializing it, and ``open_bp_stream`` is the only place that imports
``adios2``, so reading HDF5 never needs the package.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from neurde.io.rollout.contract import GEOMETRY_DISK_GROUP, IC_ROOT
from neurde.io.rollout.layout import TIME_DISK_PATHS
from neurde.io.rollout.read.paths import grouped_dataset_path

if TYPE_CHECKING:
    from adios2.stream import Stream

GEOMETRY_PREFIX = f"{GEOMETRY_DISK_GROUP}/"
IC_PREFIX = f"{IC_ROOT}/"
STATIC_PREFIXES = (GEOMETRY_PREFIX, IC_PREFIX)
"""
The prefixes of the variables written once: the geometry and the initial condition.

They sit in a step of their own or in the first step. Every other variable is a frame,
one per step.
"""


def carries_fields(available: Mapping[str, object]) -> bool:
    """
    Tell whether a step holds the variables of a frame.

    A step that holds only geometry, the initial condition or attributes holds none.

    Args:
        available: The variables of the step, by name.

    Returns:
        ``True`` if at least one variable is not a geometry or initial-condition
        variable.
    """
    return any(not name.startswith(STATIC_PREFIXES) for name in available)


def open_bp_stream(file_path: str) -> Stream:
    """
    Open a BP file for reading.

    Args:
        file_path: Path of the ``.bp`` file.

    Returns:
        The ADIOS2 stream in read mode.

    Raises:
        ImportError: If the ``adios2`` package is not installed.
        RuntimeError: If the ``adios2`` module has neither ``open`` nor ``Stream``.
    """
    try:
        import adios2
    except ImportError as exc:
        raise ImportError(
            "Reading BP datasets requires the 'adios2' Python package. "
            "Install adios2 to load '.bp' files."
        ) from exc

    open_fn = getattr(adios2, "open", None)
    if callable(open_fn):
        return open_fn(file_path, "r")
    stream_cls = getattr(adios2, "Stream", None)
    if stream_cls is None:
        raise RuntimeError(
            "adios2 module does not provide 'open' or 'Stream'; cannot read BP file."
        )
    return stream_cls(file_path, "r")


def read_bp_attributes(stream: Stream) -> dict[str, str]:
    """
    Read the attributes of the current step of a stream.

    An attribute that no reader method returns is skipped.

    Args:
        stream: The stream, positioned in a step.

    Returns:
        The attribute values by name, each as a string.
    """
    attrs: dict[str, str] = {}
    available = {}
    if hasattr(stream, "available_attributes"):
        available = stream.available_attributes() or {}
    for name in available.keys():
        value = None
        if hasattr(stream, "read_attribute_string"):
            try:
                value = stream.read_attribute_string(name)
            except Exception:  # adios2 is an optional extra: try the next reader
                value = None
        if value is None and hasattr(stream, "read_attribute"):
            try:
                value = stream.read_attribute(name)
            except Exception:  # adios2 is an optional extra: skip the attribute
                value = None
        if value is not None:
            attrs[str(name)] = str(value)
    return attrs


def stack_bp_steps(
    name: str, step_values: list[np.ndarray], *, framed: bool = False
) -> np.ndarray:
    """
    Build the time axis of a variable from the value it had in each step.

    A stream of frames has one frame per step, so even one step is a time axis of length
    one. The stream is *framed* when it holds an initial condition. A bulk export does
    not, and it is a single step that already holds the whole axis.

    Args:
        name: The variable name.
        step_values: The value of the variable in each step, in step order.
        framed: Whether the stream holds an initial condition.

    Returns:
        The values along a time axis. A time path or a value of up to one dimension
        becomes a 1-D series. A value of three or more axes is stacked at axis 2. Any
        other value is stacked at axis 0. A single step of a bulk export passes through.
    """
    if len(step_values) == 1 and not framed:
        return step_values[0]
    first = step_values[0]
    if name in TIME_DISK_PATHS or first.ndim <= 1:
        return np.asarray(
            [
                np.asarray(v).item() if np.asarray(v).size == 1 else v
                for v in step_values
            ]
        )
    if first.ndim >= 3:
        return np.stack(step_values, axis=2)
    return np.stack(step_values, axis=0)


def count_bp_data_steps(file_path: str) -> int:
    """
    Count the BP steps that carry field variables.

    The count excludes the steps of metadata and geometry.

    Args:
        file_path: Path of the ``.bp`` file.

    Returns:
        The number of steps that hold frames.
    """
    count = 0
    with open_bp_stream(file_path) as stream:
        for _ in stream:
            if carries_fields(stream.available_variables() or {}):
                count += 1
    return count


def bp_steps_through_data_step(file_path: str, data_steps: int) -> int | None:
    """
    Count the BP steps that hold the first frames, with the leading steps included.

    The leading steps are the metadata, the geometry and the initial condition. For
    *data_steps* of 0, the count is the number of steps before the first frame.

    Args:
        file_path: Path of the ``.bp`` file.
        data_steps: The number of frames to hold.

    Returns:
        The number of steps, or ``None`` when the file has fewer frames.
    """
    seen = 0
    leading = 0
    with open_bp_stream(file_path) as stream:
        for index, _ in enumerate(stream):
            if carries_fields(stream.available_variables() or {}):
                if data_steps <= 0:
                    return index
                seen += 1
                if seen == data_steps:
                    return index + 1
            elif seen == 0:
                leading = index + 1
    return leading if data_steps <= 0 else None


def read_bp_merged_attributes(file_path: str) -> dict[str, str]:
    """
    Merge the BP attributes across steps.

    A later step overrides the keys of an earlier one.

    Args:
        file_path: Path of the ``.bp`` file.

    Returns:
        The attribute values by name, each as a string.
    """
    merged: dict[str, str] = {}
    with open_bp_stream(file_path) as stream:
        for _ in stream:
            merged.update(read_bp_attributes(stream))
    return merged


def read_bp_step(
    file_path: str, step_index: int
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """
    Read the variables and the attributes up to one frame of a BP file.

    ADIOS2 BP5 exposes attributes only after a step begins, and the run's attributes sit
    in the first step, which holds no frame. The function therefore merges the
    attributes of every step up to the frame.

    Args:
        file_path: Path of the ``.bp`` file.
        step_index: The frame index, counted from 0 over the steps that carry fields.

    Returns:
        The payload and the attributes. The payload holds the variables of the frame by
        name. It is empty when the file has no such frame.
    """
    payload: dict[str, np.ndarray] = {}
    attrs: dict[str, str] = {}
    current = -1
    with open_bp_stream(file_path) as stream:
        # ADIOS2 BP5 exposes attributes only after entering a step, and the run's are
        # stamped in the first (the initial condition's, which holds no frame).
        for _step in stream:
            attrs.update(read_bp_attributes(stream))
            available = stream.available_variables() or {}
            if not carries_fields(available):
                continue
            current += 1
            if current != step_index:
                continue
            for name in available.keys():
                data = stream.read(name)
                if data is not None:
                    payload[str(name)] = np.asarray(data)
            break
    return payload, attrs


def extract_slab_from_bp_payload(
    payload: dict[str, np.ndarray],
    field: str,
    *,
    sim: int = 0,
    channel: int = 0,
    source: str = "observables",
) -> np.ndarray:
    """
    Extract one field slab ``(*spatial)`` from the payload of one BP step.

    Args:
        payload: The variables of the step, by disk path.
        field: The field name in *source*.
        sim: The trajectory index in a multi-sim file.
        channel: The component along the channel axis. It selects a slab when the field
            has a channel axis.
        source: The partition of the field, such as ``observables``.

    Returns:
        The slab as a float64 array.
    """
    path = grouped_dataset_path(payload, source, field)
    data = np.asarray(payload[path][sim], dtype=np.float64)
    if data.ndim >= 2:
        return np.asarray(data[channel], dtype=np.float64)
    return data


def extract_vector_slab_from_bp_payload(
    payload: dict[str, np.ndarray],
    field: str,
    *,
    sim: int = 0,
) -> np.ndarray:
    """
    Extract a vector observable ``(C, *spatial)`` from the payload of one BP step.

    Args:
        payload: The variables of the step, by disk path.
        field: The observable name.
        sim: The trajectory index in a multi-sim file.

    Returns:
        The observable as a float64 array with its channel axis.

    Raises:
        ValueError: If the observable has no channel axis.
    """
    path = grouped_dataset_path(payload, "observables", field)
    data = np.asarray(payload[path][sim], dtype=np.float64)
    if data.ndim < 2:
        raise ValueError(
            f"Expected vector field with channel axis at {path!r}; got shape {data.shape}"
        )
    return data
