# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reference attributes of a grouped rollout file, built from the composed run config.

`reference_rollout_attrs` builds ``group``, ``case_id``, ``gamma`` and the boundary
conditions. It is the write side of `read/reference.py`. It does not depend on a
backend, so the HDF5 and ADIOS2 writers share it through `run_attributes.py`.

It follows the layout of `lattice_metadata.py` and `discretization_metadata.py`, one
metadata family in one file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neurde.config.common.boundary_conditions import (
    BOUNDARY_CONDITIONS_ATTR,
    BoundaryConditions,
    dump_boundary_conditions_attr,
)
from neurde.io.rollout.attrs import CASE_ID_ATTR, GAMMA_ATTR, GROUP_ATTR


def reference_rollout_attrs(
    cfg: Mapping[str, Any],
) -> dict[str, str | int | float]:
    """
    Build the reference attributes of a grouped rollout file, for any IO backend.

    The ``group`` attribute holds the group of the case.

    Args:
        cfg: The save config of the run, a mapping with a ``case`` block.

    Returns:
        The attributes by name. A value that the config does not state is left out.
    """
    attrs: dict[str, str | int | float] = {}

    from neurde.reference.group import case_id_from_mapping, group_from_mapping

    group = group_from_mapping(cfg)
    if group:
        attrs[GROUP_ATTR] = group

    case_id = case_id_from_mapping(cfg)
    if case_id:
        attrs[CASE_ID_ATTR] = case_id

    case = cfg.get("simulation") or {}
    gamma = (case.get("physics") or {}).get("parameters", {}).get("specific_heat_ratio")
    if gamma is not None:
        attrs[GAMMA_ATTR] = float(gamma)

    bc = case.get("boundary_conditions")
    if bc is not None:
        attrs[BOUNDARY_CONDITIONS_ATTR] = dump_boundary_conditions_attr(
            BoundaryConditions.model_validate(bc)
        )

    return attrs
