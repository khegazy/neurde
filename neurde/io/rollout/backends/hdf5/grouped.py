# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The bulk writer of the grouped-layout HDF5 rollout.

The file holds ``write_grouped_rollout``, which writes observables, populations and
time arrays to a grouped-layout HDF5 file, and ``Hdf5GroupedRolloutWriter``, its
protocol adapter.

It mirrors ``adios2/grouped.py`` behind ``GroupedRolloutWriter``, so
``neurde.io.rollout.write`` selects a backend by name. The file has no read code, because
the readers live in ``neurde.io.rollout.read``.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import PHYSICAL_DIMENSION_ATTR
from neurde.io.rollout.discretization_metadata import write_discretization_attrs
from neurde.io.rollout.layout import grouped_disk_path, time_disk_path
from neurde.io.rollout.schema import schema_attrs


def write_grouped_rollout(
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
    Write grouped HDF5 rollout datasets compatible with ``NeurdeDataset``.

    The values of ``observables`` and ``dists`` carry the axes ``(B, C, T, *spatial)``
    before the call, and ``B`` is usually 1.

    Args:
        output_path: Path of the HDF5 file to write. The function creates missing parent
            directories.
        discretization: The run's discretization, stored as file attributes. The file
            records the rank of its grid as the physics dimension, since arrays carry no
            physics.
        observables: Observable arrays by name, each ``(B, C, T, *spatial)``.
        dists: Distribution arrays by name, with the same axes as ``observables``.
        time: Physical elapsed time of each time slot, shape ``(T,)``. ``None`` omits
            it.
        time_convection: Dimensionless convective time (domain crossings) of each time
            slot, shape ``(T,)``. ``None`` omits it when the producer has no convection
            reference.
        time_index: Step index of each time slot, shape ``(T,)``. ``None`` omits it.

    Returns:
        The path of the file written, equal to ``output_path``.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as handle:
        handle.attrs.update(schema_attrs())
        write_discretization_attrs(handle, discretization)
        handle.attrs[PHYSICAL_DIMENSION_ATTR] = len(
            discretization.spatial.require_grid()
        )

        for key, array in observables.items():
            handle.create_dataset(grouped_disk_path("observables", key), data=array)

        for key, array in dists.items():
            handle.create_dataset(grouped_disk_path("dists", key), data=array)

        if time is not None:
            handle.create_dataset(time_disk_path("time"), data=time)
        if time_convection is not None:
            handle.create_dataset(
                time_disk_path("time_convection"), data=time_convection
            )
        if time_index is not None:
            handle.create_dataset(time_disk_path("time_index"), data=time_index)

    return output_path


class Hdf5GroupedRolloutWriter:
    """
    The HDF5 writer of grouped rollouts.

    It implements :class:`~neurde.io.rollout.backends.protocol.GroupedRolloutWriter`.

    Args:
        io_config: Accepted so that ``get_grouped_rollout_writer`` builds every backend
            writer the same way. The ADIOS2 writer reads its engine settings from it. This
            writer does not use it.
    """

    def __init__(self, io_config: IOConfig | None = None) -> None:
        del io_config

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
        Write a grouped HDF5 rollout in one call.

        The method calls :func:`write_grouped_rollout`.

        Args:
            output_path: Path of the HDF5 file to write.
            discretization: The run's discretization, stored as file attributes.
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
        )
