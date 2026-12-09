# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The contracts that a backend meets to write a finished rollout file in one call.

:class:`GroupedRolloutWriter` writes a grouped simulation rollout and
:class:`PairedForecastWriter` writes a paired forecast. ``neurde.io.rollout.write``
selects the implementation by backend name.

The contracts are protocols in a file of their own. The HDF5 and ADIOS2 packages then
import neither each other nor the selector. The selector loads a backend module on its
first use, so an unused backend stays optional.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from neurde.config.common.discretization import DiscretizationConfig


@runtime_checkable
class GroupedRolloutWriter(Protocol):
    """
    The bulk writer of a grouped rollout, the output of a simulate run.

    Each backend package implements it. The implementation takes ``io_config`` in its
    constructor, because the loader builds every backend writer the same way. The ADIOS2
    writer reads its engine settings from it and the HDF5 writer ignores it.
    """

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
        Write a grouped rollout file in one call.

        The values of ``observables`` and ``dists`` carry the axes
        ``(B, C, T, *spatial)`` before the call.

        Args:
            output_path: Path of the file to write.
            discretization: The run's discretization, stored in the file
                attributes.
            observables: Observable arrays by name, each ``(B, C, T, *spatial)``.
                ``B`` is usually 1.
            dists: Distribution arrays by name, with the same axes as
                ``observables``.
            time: Physical elapsed time of each time slot, shape ``(T,)``.
                ``None`` omits it.
            time_convection: Dimensionless convective time of each time slot,
                shape ``(T,)``. ``None`` omits it.
            time_index: Step index of each time slot, shape ``(T,)``. ``None``
                omits it.

        Returns:
            The path of the file written, equal to ``output_path``.
        """
        ...


@runtime_checkable
class PairedForecastWriter(Protocol):
    """
    The bulk writer of a paired (eval forecast) rollout.

    ``write_paired_forecast`` can embed ``diagnostics`` in the same write session. This
    is the preferred way. ``write_forecast_diagnostics`` updates a file after the write.
    The HDF5 writer replaces the ``diagnostics/`` group in place. The ADIOS2 writer
    rewrites the BP file with the prior field arrays and the diagnostics.
    """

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
        Write a paired forecast file in one call.

        Args:
            output_path: Path of the file to write.
            arrays: Arrays by full disk path, for example
                ``observables/velocity/pred``.
            discretization: The run's discretization, stored in the file
                attributes. ``None`` stores none.
            diagnostics: Scalar series by diagnostic name. Each value maps
                ``pred`` and ``target`` to one value per record step. ``None``
                embeds none.
            all_record_steps: The step index of each record step. The writer
                requires it when ``diagnostics`` is given.
            rollout_attrs: Extra file attributes by name. ``None`` adds none.

        Returns:
            The path of the file written, equal to ``output_path``.
        """
        ...

    def write_forecast_diagnostics(
        self,
        output_path: Path,
        *,
        diagnostics: Mapping[str, Mapping[str, np.ndarray]],
        all_record_steps: Iterable[int],
    ) -> Path:
        """
        Embed diagnostics in an existing paired forecast file.

        Args:
            output_path: Path of the paired forecast file.
            diagnostics: Scalar series by diagnostic name. Each value maps
                ``pred`` and ``target`` to one value per record step.
            all_record_steps: The step index of each record step.

        Returns:
            The path of the file updated, equal to ``output_path``.
        """
        ...
