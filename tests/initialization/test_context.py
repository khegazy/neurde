# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/initialization/context.py`: the context an initialize hook is handed."""

from __future__ import annotations

import pytest
from neurde.config.common.discretization import DiscretizationConfig
from neurde.initialization.context import InitializeContext
from tests.support.cases import compose_case
from tests.support.contexts import initialize_context


def test_a_finite_volume_context_carries_the_case_boundary_and_asks_for_resolved_faces() -> (
    None
):
    ctx = initialize_context("sod/default")
    assert ctx.case_id == "default"
    assert ctx.boundary_conditions.x is not None
    assert ctx.require_faces is True


def test_a_synthetic_context_is_periodic_and_resolves_no_faces() -> None:
    ctx = initialize_context("flow_around_objects/cylinder_synthetic_pretrain")
    assert ctx.boundary_conditions.is_periodic
    assert ctx.require_faces is False


def test_an_initializer_is_handed_the_case_physics() -> None:
    run_cfg = compose_case("testing/minimal")
    ctx = initialize_context("testing/minimal")
    assert ctx.physics == run_cfg.simulation.physics


def test_a_discretization_without_a_grid_is_refused_with_a_value_error() -> None:
    run_cfg = compose_case("testing/minimal")
    gridless = DiscretizationConfig.model_validate({"optimal": {}})

    with pytest.raises(ValueError, match="optimize_grid"):
        InitializeContext.from_run(run_cfg, gridless)
