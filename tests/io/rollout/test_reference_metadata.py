# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/reference_metadata.py`: what a reference rollout records of its
case."""

from __future__ import annotations

from typing import Any

import pytest
from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    load_boundary_conditions_attr,
)
from neurde.io.rollout.reference_metadata import (
    reference_rollout_attrs,
)
from neurde.reference.group import has_group_reference
from neurde.runtime.hydra.compose import compose_run_config
from neurde.runtime.hydra.simulate_save_config import simulate_save_config


def test_reference_rollout_attrs_include_boundary_conditions() -> None:
    attrs = reference_rollout_attrs(
        {
            "simulation": {
                "id": "Re-50k",
                "group": "hit",
                "boundary_conditions": {"Periodic": {"axes": ["x", "y", "z"]}},
            },
        }
    )
    assert load_boundary_conditions_attr(attrs) == BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["x", "y", "z"]}}
    )


def _sod_reference_cfg() -> dict[str, Any]:
    """The save config a sod simulate writes beside its rollout."""
    return simulate_save_config(
        compose_run_config(["sim=sod/default", "task=simulate"])
    )


def test_reference_rollout_attrs_from_sod_config():
    cfg = _sod_reference_cfg()
    attrs = reference_rollout_attrs(cfg)
    assert attrs["group"] == "sod"
    assert "case" not in attrs
    assert attrs["case_id"] == "default"
    assert attrs["gamma"] == pytest.approx(1.4)
    assert "benchmark_family" not in attrs
    assert has_group_reference("sod")
