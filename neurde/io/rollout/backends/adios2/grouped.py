# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The grouped-layout BP rollout: a loader into memory and the bulk writer.

The file holds ``load_bp_rollout``, which materializes a BP rollout as an in-memory
file, and ``write_grouped_rollout`` with its protocol adapter
``Adios2GroupedRolloutWriter``.

It mirrors ``hdf5/grouped.py`` behind ``GroupedRolloutWriter``, so
``neurde.io.rollout.write`` selects a backend by name. The loader lives here because
``read/file.py`` and the paired writer, which rewrites diagnostics, both import it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR, PHYSICAL_DIMENSION_ATTR
from neurde.io.rollout.backends.adios2.writer import (
    DEFAULT_BP_IO_CONFIG,
    Adios2StepWriter,
)
from neurde.io.rollout.discretization_metadata import discretization_to_attr_text
from neurde.io.rollout.layout import grouped_disk_path, time_disk_path
from neurde.io.rollout.read.bp import (
    IC_PREFIX,
    STATIC_PREFIXES,
    open_bp_stream,
    read_bp_merged_attributes,
    stack_bp_steps,
)
from neurde.io.rollout.read.file import InMemoryRolloutFile
from neurde.io.rollout.schema import schema_attrs
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import single_process_config


def load_bp_rollout(file_path: Path) -> InMemoryRolloutFile:
    """
    Materialize a BP rollout as an :class:`InMemoryRolloutFile`.

    The loader reads every step. A geometry or initial-condition variable keeps its last
    value, and every other variable is stacked along the time axis. A stream with an
    initial condition has one frame per step. A bulk export is one step.

    Args:
        file_path: Path of the ``.bp`` rollout.

    Returns:
        The datasets by variable name and the attributes merged across steps.
    """
    step_values: dict[str, list[np.ndarray]] = {}
    with open_bp_stream(str(file_path)) as stream:
        for _ in stream:
            available = stream.available_variables() or {}
            for name in available.keys():
                data = stream.read(name)
                if data is None:
                    continue
                values = step_values.setdefault(str(name), [])
                if str(name).startswith(STATIC_PREFIXES):
                    values.clear()  # a remask replaces the geometry, it is not a step
                values.append(np.asarray(data).copy())

    # A stream of frames holds an initial condition; a bulk export is one step.
    framed = any(name.startswith(IC_PREFIX) for name in step_values)
    datasets = {
        k: (
            initial_condition_layout(v[-1])
            if k.startswith(IC_PREFIX)
            else v[-1]
            if k.startswith(STATIC_PREFIXES)
            else stack_bp_steps(k, v, framed=framed)
        )
        for k, v in step_values.items()
        if len(v) > 0
    }
    attrs = read_bp_merged_attributes(str(file_path))
    return InMemoryRolloutFile(datasets=datasets, attrs=attrs)


def initial_condition_layout(value: np.ndarray) -> np.ndarray:
    """
    Lay out an initial-condition variable as an HDF5 file holds it.

    A field gets a time axis of length one at position 2, so its shape is
    ``(B, C, 1, *spatial)``. Any other value becomes a 1-D array of length one.

    Args:
        value: The variable read from the BP step.

    Returns:
        The variable in the HDF5 layout.
    """
    if value.ndim >= 3:
        return np.expand_dims(value, axis=2)
    return value.reshape(-1)


def write_grouped_rollout(
    output_path: Path,
    *,
    discretization: DiscretizationConfig,
    observables: dict[str, np.ndarray],
    dists: dict[str, np.ndarray],
    time: np.ndarray | None = None,
    time_convection: np.ndarray | None = None,
    time_index: np.ndarray | None = None,
    io_config: IOConfig | None = None,
) -> Path:
    """
    Write a grouped BP rollout compatible with ``NeurdeDataset``.

    The values of ``observables`` and ``dists`` carry the axes ``(B, C, T, *spatial)``
    before the call, and ``B`` is usually 1. One BP step holds the full time axis. The
    HDF5 bulk export of
    :func:`neurde.io.rollout.backends.hdf5.grouped.write_grouped_rollout` does the same.

    Args:
        output_path: Path of the ``.bp`` file to write. The function creates missing
            parent directories.
        discretization: The run's discretization, stored as a file attribute. The file
            records the rank of its grid as the physics dimension, since arrays carry no
            physics.
        observables: Observable arrays by name, each ``(B, C, T, *spatial)``.
        dists: Distribution arrays by name, with the same axes as ``observables``.
        time: Physical elapsed time of each time slot, shape ``(T,)``. ``None`` omits
            it.
        time_convection: Dimensionless convective time of each time slot, shape
            ``(T,)``. ``None`` omits it when the producer has no convection reference.
        time_index: Step index of each time slot, shape ``(T,)``. ``None`` omits it.
        io_config: The IO settings of the writer. ``None`` selects
            ``DEFAULT_BP_IO_CONFIG``.

    Returns:
        The path of the file written, equal to ``output_path``.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    extra_attributes: dict[str, str] = {
        **{key: str(value) for key, value in schema_attrs().items()},
        DISCRETIZATION_ATTR: discretization_to_attr_text(discretization),
        PHYSICAL_DIMENSION_ATTR: str(len(discretization.spatial.require_grid())),
    }

    writer = Adios2StepWriter(
        str(output_path),
        process_config=single_process_config(device_type="cpu"),
        domain_decomposition=DomainDecomposition.disabled(),
        io_config=io_config or DEFAULT_BP_IO_CONFIG,
        extra_attributes=extra_attributes,
    )
    try:
        step_payload: dict[str, np.ndarray] = {}
        for key, array in observables.items():
            step_payload[grouped_disk_path("observables", key)] = array
        for key, array in dists.items():
            step_payload[grouped_disk_path("dists", key)] = array
        if time is not None:
            step_payload[time_disk_path("time")] = time
        if time_convection is not None:
            step_payload[time_disk_path("time_convection")] = time_convection
        if time_index is not None:
            step_payload[time_disk_path("time_index")] = time_index
        writer.write_step(step_payload)
    finally:
        writer.close()

    return output_path


class Adios2GroupedRolloutWriter:
    """
    The ADIOS2 writer of grouped rollouts.

    It implements :class:`~neurde.io.rollout.backends.protocol.GroupedRolloutWriter`.

    Args:
        io_config: The IO settings that :meth:`write_grouped_rollout` passes on.
            ``None`` selects ``DEFAULT_BP_IO_CONFIG``.
    """

    def __init__(self, io_config: IOConfig | None = None) -> None:
        self._io_config = io_config

    def write_grouped_rollout(
        self,
        output_path: Path,
        *,
        discretization: DiscretizationConfig,
        observables: dict[str, np.ndarray],
        dists: dict[str, np.ndarray],
        time: np.ndarray | None = None,
        time_convection: np.ndarray | None = None,
        time_index: np.ndarray | None = None,
    ) -> Path:
        """
        Write a grouped BP rollout in one call.

        The method calls :func:`write_grouped_rollout` with the ``io_config`` of the
        writer.

        Args:
            output_path: Path of the ``.bp`` file to write.
            discretization: The run's discretization, stored as a file attribute.
            observables: Observable arrays by name, each ``(B, C, T, *spatial)``.
            dists: Distribution arrays by name, with the same axes as ``observables``.
            time: Physical elapsed time of each time slot, shape ``(T,)``. ``None``
                omits it.
            time_convection: Dimensionless convective time of each time slot, shape
                ``(T,)``. ``None`` omits it.
            time_index: Step index of each time slot, shape ``(T,)``. ``None`` omits it.

        Returns:
            The path of the file written, equal to ``output_path``.
        """
        return write_grouped_rollout(
            output_path,
            discretization=discretization,
            observables=observables,
            dists=dists,
            time=time,
            time_convection=time_convection,
            time_index=time_index,
            io_config=self._io_config,
        )
