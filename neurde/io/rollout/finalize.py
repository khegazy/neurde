# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The run-summary metadata that a rollout carries when it finalizes.

The metadata has the accepted steps, the used time slots, the stop reason and, for an
adaptive run, its temporal grid. The recorder in `neurde/io/gather/recorder.py` calls it
and hands the result to whichever backend writes the file, so HDF5 attrs and ADIOS2
attributes receive the same values.
"""

from __future__ import annotations

import json
from typing import Any

from neurde.config.common.discretization import DiscretizationConfig
from neurde.io.rollout.attrs import (
    ACCEPTED_STEPS_ATTR,
    DISCRETIZATION_ATTR,
    STOP_REASON_ATTR,
    TIME_SLOTS_USED_ATTR,
)


def adaptive_discretization_json(
    disc: DiscretizationConfig,
    *,
    accepted_steps: int,
    elapsed_time: float,
) -> str:
    """
    Serialize the discretization of an adaptive run after its rollout completes.

    The spatial block is the one of *disc*. The temporal block has the type
    ``adaptive``, the accepted steps as its grid and the elapsed time as its length.

    Args:
        disc: The discretization of the run.
        accepted_steps: The number of accepted steps.
        elapsed_time: The time that the run covered.

    Returns:
        The JSON text of the discretization.
    """
    disc_data = {
        "spatial": {
            "type": disc.spatial.type,
            "grid": disc.spatial.grid,
            "length": disc.spatial.length,
            "resolution": disc.spatial.resolution,
            "unit": disc.spatial.unit,
        },
        "temporal": {
            "type": "adaptive",
            "grid": accepted_steps,
            "length": elapsed_time,
            "unit": disc.temporal.unit or "-",
        },
    }
    return json.dumps(disc_data)


def build_rollout_summary_metadata(
    *,
    accepted_steps: int,
    time_slots_used: int,
    stop_reason: str | None = None,
    discretization: DiscretizationConfig | None = None,
    elapsed_time: float | None = None,
) -> dict[str, Any]:
    """
    Build the run-summary metadata that a rollout writes at finalize.

    The result holds ``discretization`` only when both *discretization* and
    *elapsed_time* are given.

    Args:
        accepted_steps: The number of accepted steps.
        time_slots_used: The number of time slots that hold a frame.
        stop_reason: Why the run stopped. `None` leaves the key out.
        discretization: The discretization of an adaptive run.
        elapsed_time: The time that the run covered.

    Returns:
        The attributes by name.
    """
    metadata: dict[str, Any] = {
        ACCEPTED_STEPS_ATTR: accepted_steps,
        TIME_SLOTS_USED_ATTR: time_slots_used,
    }
    if stop_reason is not None:
        metadata[STOP_REASON_ATTR] = stop_reason
    if discretization is not None and elapsed_time is not None:
        metadata[DISCRETIZATION_ATTR] = adaptive_discretization_json(
            discretization,
            accepted_steps=accepted_steps,
            elapsed_time=elapsed_time,
        )
    return metadata


__all__ = [
    "adaptive_discretization_json",
    "build_rollout_summary_metadata",
]
