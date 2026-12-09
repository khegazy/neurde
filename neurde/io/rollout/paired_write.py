# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The on-disk diagnostics layout of a paired forecast file, and the helpers that use it.

The HDF5 and ADIOS2 paired writers share this file, so the layout is written once and
cannot drift between backends.

The layout is the same on both backends::

    diagnostics/steps
    diagnostics/<name>/pred
    diagnostics/<name>/target

The helpers flatten diagnostics into disk paths and strip them from a path map. See
:mod:`neurde.io.rollout.backends.protocol` and ``docs/utils/diagnostics.qmd`` for the
HDF5 append and the ADIOS2 rewrite.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

DIAGNOSTICS_GROUP = "diagnostics"
DIAGNOSTICS_STEPS_PATH = f"{DIAGNOSTICS_GROUP}/steps"


def diagnostics_arrays(
    diagnostics: Mapping[str, Mapping[str, np.ndarray]],
    all_record_steps: Iterable[int],
) -> dict[str, np.ndarray]:
    """
    Flatten the output of ``compute_for_forecast`` into disk paths.

    The layout is::

        diagnostics/steps              # (N,) int64
        diagnostics/<name>/pred        # (N,) float64
        diagnostics/<name>/target      # (N,) float64

    Args:
        diagnostics: The ``pred`` and ``target`` series of each diagnostic, by name.
        all_record_steps: The recorded steps, ``N`` of them.

    Returns:
        The arrays by disk path.
    """
    arrays: dict[str, np.ndarray] = {
        DIAGNOSTICS_STEPS_PATH: np.asarray(list(all_record_steps), dtype=np.int64),
    }
    for name, series in diagnostics.items():
        arrays[f"{DIAGNOSTICS_GROUP}/{name}/pred"] = np.asarray(
            series["pred"], dtype=np.float64
        )
        arrays[f"{DIAGNOSTICS_GROUP}/{name}/target"] = np.asarray(
            series["target"], dtype=np.float64
        )
    return arrays


def strip_diagnostics_arrays(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Drop the ``diagnostics/`` leaves from a map of paths to arrays.

    Args:
        arrays: The arrays by disk path.

    Returns:
        The arrays that are not under ``diagnostics/``, each as a numpy array.
    """
    prefix = f"{DIAGNOSTICS_GROUP}/"
    return {
        path: np.asarray(data)
        for path, data in arrays.items()
        if not path.startswith(prefix)
    }
