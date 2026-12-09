# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The paired-layout HDF5 forecast writer.

The file holds ``Hdf5PairedForecastWriter``, which writes prediction and target arrays
with embedded diagnostics to a paired-layout forecast file.

It mirrors ``adios2/paired.py`` behind ``PairedForecastWriter``, so
``neurde.io.rollout.write`` selects a backend by name. The diagnostics layout that both
share lives in ``paired_write.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import LAYOUT_PROFILE_ATTR
from neurde.io.rollout.discretization_metadata import write_discretization_attrs
from neurde.io.rollout.paired_write import (
    DIAGNOSTICS_GROUP,
    diagnostics_arrays,
)


class Hdf5PairedForecastWriter:
    """
    The HDF5 writer of paired forecasts.

    It implements :class:`~neurde.io.rollout.backends.protocol.PairedForecastWriter`.

    Args:
        io_config: Accepted so that ``get_paired_forecast_writer`` builds every backend
            writer the same way. The ADIOS2 writer reads its engine settings from it. This
            writer does not use it.
    """

    def __init__(self, io_config: IOConfig | None = None) -> None:
        del io_config

    def write_paired_forecast(
        self,
        output_path: Path,
        *,
        arrays: Mapping[str, np.ndarray],
        discretization: DiscretizationConfig | None = None,
        diagnostics: Mapping[str, Mapping[str, np.ndarray]] | None = None,
        all_record_steps: Iterable[int] | None = None,
        rollout_attrs: Mapping[str, str] | None = None,
    ) -> Path:
        """
        Write a paired forecast HDF5 file (``layout_profile=paired``).

        The method writes ``diagnostics`` in the same file.

        Args:
            output_path: Path of the HDF5 file to write. The method replaces an existing
                file.
            arrays: Arrays by full disk path, for example ``observables/velocity/pred``.
            discretization: The run's discretization, stored as file attributes.
                ``None`` stores none.
            diagnostics: Scalar series by diagnostic name. Each value maps ``pred`` and
                ``target`` to one value per record step. ``None`` embeds none.
            all_record_steps: The step index of each record step. The method requires it
                when ``diagnostics`` is given.
            rollout_attrs: Extra file attributes by name. ``None`` adds none.

        Returns:
            The path of the file written, equal to ``output_path``.

        Raises:
            ValueError: If ``diagnostics`` is given without ``all_record_steps``.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {path: np.asarray(data) for path, data in arrays.items()}
        if diagnostics is not None:
            if all_record_steps is None:
                raise ValueError(
                    "all_record_steps is required when writing forecast diagnostics"
                )
            payload.update(diagnostics_arrays(diagnostics, all_record_steps))

        with h5py.File(output_path, "w") as handle:
            handle.attrs[LAYOUT_PROFILE_ATTR] = "paired"
            if discretization is not None:
                write_discretization_attrs(handle, discretization)
            for name, value in (rollout_attrs or {}).items():
                handle.attrs[name] = value
            for path, data in payload.items():
                handle.create_dataset(path, data=data)

        return output_path

    def write_forecast_diagnostics(
        self,
        output_path: Path,
        *,
        diagnostics: Mapping[str, Mapping[str, np.ndarray]],
        all_record_steps: Iterable[int],
    ) -> Path:
        """
        Embed or replace ``diagnostics/`` in an existing paired forecast HDF5 file.

        The method opens the file in append mode. It is idempotent. It removes any prior
        ``diagnostics`` group, then rewrites ``diagnostics/steps`` and
        ``diagnostics/<name>/{pred,target}``.

        Args:
            output_path: Path of the paired forecast file.
            diagnostics: Scalar series by diagnostic name. Each value maps ``pred`` and
                ``target`` to one value per record step.
            all_record_steps: The step index of each record step.

        Returns:
            The path of the file updated, equal to ``output_path``.
        """
        payload = diagnostics_arrays(diagnostics, all_record_steps)
        with h5py.File(output_path, "a") as handle:
            if DIAGNOSTICS_GROUP in handle:
                del handle[DIAGNOSTICS_GROUP]
            for path, data in payload.items():
                handle.create_dataset(path, data=data)
        return output_path
