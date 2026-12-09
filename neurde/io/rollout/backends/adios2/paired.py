# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The paired-layout BP forecast writer and the helper that removes a BP path.

The file holds ``Adios2PairedForecastWriter``, which writes prediction and target arrays
with embedded diagnostics to one BP file, and ``remove_bp_path``.

It mirrors ``hdf5/paired.py`` behind ``PairedForecastWriter``, so
``neurde.io.rollout.write`` selects a backend by name. ``neurde.io.rollout.write`` also
imports ``remove_bp_path`` to replace a BP file.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR, LAYOUT_PROFILE_ATTR
from neurde.io.rollout.backends.adios2.writer import (
    DEFAULT_BP_IO_CONFIG,
    Adios2StepWriter,
)
from neurde.io.rollout.discretization_metadata import (
    discretization_from_attr_text,
    discretization_to_attr_text,
)
from neurde.io.rollout.paired_write import diagnostics_arrays, strip_diagnostics_arrays
from neurde.io.rollout.scan import attr_as_str
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import single_process_config


def remove_bp_path(path: Path) -> None:
    """
    Delete a BP file or directory when it exists.

    Args:
        path: The BP path. A directory is removed with its content.
    """
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


class Adios2PairedForecastWriter:
    """
    The ADIOS2 writer of paired forecasts.

    It implements :class:`~neurde.io.rollout.backends.protocol.PairedForecastWriter`.

    Args:
        io_config: The IO settings of the BP writer. ``None`` selects
            ``DEFAULT_BP_IO_CONFIG``.
    """

    def __init__(self, io_config: IOConfig | None = None) -> None:
        self._io_config = io_config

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
        Write a paired forecast BP file (``layout_profile=paired``).

        One BP step holds the full time axis, as in the HDF5 paired writer. The method
        replaces an existing file. It writes ``diagnostics`` in the same step.

        Args:
            output_path: Path of the ``.bp`` file to write.
            arrays: Arrays by full disk path, for example ``observables/velocity/pred``.
            discretization: The run's discretization, stored as a file attribute.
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
        remove_bp_path(output_path)

        payload = {path: np.asarray(data) for path, data in arrays.items()}
        if diagnostics is not None:
            if all_record_steps is None:
                raise ValueError(
                    "all_record_steps is required when writing forecast diagnostics"
                )
            payload.update(diagnostics_arrays(diagnostics, all_record_steps))

        extra_attributes: dict[str, Any] = {LAYOUT_PROFILE_ATTR: "paired"}
        if discretization is not None:
            extra_attributes[DISCRETIZATION_ATTR] = discretization_to_attr_text(
                discretization
            )
        extra_attributes.update(rollout_attrs or {})

        writer = Adios2StepWriter(
            str(output_path),
            process_config=single_process_config(device_type="cpu"),
            domain_decomposition=DomainDecomposition.disabled(),
            io_config=self._io_config or DEFAULT_BP_IO_CONFIG,
            extra_attributes=extra_attributes,
        )
        try:
            writer.write_step(payload)
        finally:
            writer.close()

        return output_path

    def write_forecast_diagnostics(
        self,
        output_path: Path,
        *,
        diagnostics: Mapping[str, Mapping[str, np.ndarray]],
        all_record_steps: Iterable[int],
    ) -> Path:
        """
        Embed ``diagnostics/`` in an existing paired forecast BP file.

        A BP file of this layout cannot change in place. The method reloads the prior
        field arrays and rewrites the whole file with the new diagnostics. It drops the
        previous ``diagnostics/`` leaves first. Embed the diagnostics in the first
        :meth:`write_paired_forecast` call when the arrays are still in memory.

        Args:
            output_path: Path of the paired forecast ``.bp`` file.
            diagnostics: Scalar series by diagnostic name. Each value maps ``pred`` and
                ``target`` to one value per record step.
            all_record_steps: The step index of each record step.

        Returns:
            The path of the file rewritten, equal to ``output_path``.
        """
        from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout

        handle = load_bp_rollout(output_path)
        try:
            arrays = strip_diagnostics_arrays(
                {name: np.asarray(handle[name][:]) for name in handle.keys()}
            )
            discretization = None
            raw = handle.attrs.get(DISCRETIZATION_ATTR)
            if raw is not None:
                text = attr_as_str(raw)
                if text is not None:
                    discretization = discretization_from_attr_text(text)
        finally:
            handle.close()

        return self.write_paired_forecast(
            output_path,
            arrays=arrays,
            discretization=discretization,
            diagnostics=diagnostics,
            all_record_steps=all_record_steps,
        )
