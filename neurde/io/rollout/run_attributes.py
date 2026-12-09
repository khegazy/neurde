# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The file-level attributes that every recorded rollout carries, whatever its backend.

`run_attributes` collects what a file says about the run that wrote it.
`completion_attributes` says how far the rollout got when the file closed.

The solver calls ``run_attributes`` when a rollout opens, and the recorder calls
``completion_attributes`` when it closes. Each backend stamps the result as its own
attributes, so the content lives here once and the stamping stays in the backend.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

from neurde.grid import discretization_attributes
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
    DISCRETIZATION_ATTR,
    LAST_COMPLETED_STEP_ATTR,
    NORMALIZATION_PLAN_ATTR,
    PHYSICAL_DIMENSION_ATTR,
    PRESSURE_CONVENTION_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
    SOLVER_ATTR,
    TOTAL_PRED_LENGTH_ATTR,
    UNITS_ATTR,
)
from neurde.io.rollout.lattice_metadata import lattice_rollout_attrs
from neurde.io.rollout.reference_metadata import reference_rollout_attrs
from neurde.io.rollout.schema import schema_attrs

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.units.scale_report import ScaleReport


def run_attributes(
    context: NeurdeContext,
    *,
    solver_type: str,
    scale_report: ScaleReport | None,
    pressure_convention: str | None,
    lattice: Lattice | None,
    save_config: Mapping[str, object] | None,
) -> dict[str, str | int | float]:
    """
    Collect what a rollout file says about the run that wrote it.

    The attributes are the schema contract and identity, the discretization, the solver,
    the number of axes to draw, the units and the characteristic scales, the resolved scale report,
    the pressure convention of the physics and the lattice. The reference metadata is
    included when the run has a saved config. A backend stamps these as its own
    attributes. HDF5 attrs take the values as they are. ADIOS2 attributes are strings.

    Args:
        context: The context of the run.
        solver_type: The registry name of the solver family, such as ``lbm``.
        scale_report: The resolved scale report, or ``None``.
        pressure_convention: The pressure convention that the physics records, or
            ``None`` when it records none.
        lattice: The velocity set that the file describes, or ``None`` for a run with
            none.
        save_config: The saved config of the run. Only a ``dict`` adds reference
            metadata.

    Returns:
        The attributes by name.
    """
    attrs: dict[str, str | int | float] = {
        **schema_attrs(context.identity),
        DISCRETIZATION_ATTR: json.dumps(
            discretization_attributes(context.grid, context.time)
        ),
        SOLVER_ATTR: solver_type,
        PHYSICAL_DIMENSION_ATTR: context.grid.physical_dimension,
        UNITS_ATTR: json.dumps(context.units_metadata()),
        CHARACTERISTIC_SCALES_ATTR: json.dumps(
            context.units.conversion.characteristic_scales
        ),
    }
    if scale_report is not None:
        attrs[NORMALIZATION_PLAN_ATTR] = scale_report.to_json()
    if pressure_convention is not None:
        attrs[PRESSURE_CONVENTION_ATTR] = pressure_convention
    if isinstance(save_config, dict):
        attrs.update(reference_rollout_attrs(save_config))
    attrs.update(lattice_rollout_attrs(lattice))
    return attrs


def completion_attributes(
    *,
    status: str,
    completed_steps: int,
    segment_pred_length: int,
    total_pred_length: int,
) -> dict[str, str | int]:
    """
    Build the attributes that say how far a rollout got when its file closed.

    Args:
        status: ``complete``, ``interrupted`` or ``failed``.
        completed_steps: The last step of the whole run that is on disk. A resumed run
            counts the steps before its segment.
        segment_pred_length: The length of the segment that wrote the file.
        total_pred_length: The length of the whole run.

    Returns:
        The attributes by name.
    """
    return {
        ROLLOUT_STATUS_ATTR: status,
        LAST_COMPLETED_STEP_ATTR: completed_steps,
        SEGMENT_PRED_LENGTH_ATTR: segment_pred_length,
        TOTAL_PRED_LENGTH_ATTR: total_pred_length,
    }
