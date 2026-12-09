# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a refined or a decomposed run cannot be, from the config alone.

The config refuses these runs when it is built, before any solver or context exists. A
validator does not run on an attribute that is set afterwards, so each test states the
run again through ``model_validate``.
"""

from __future__ import annotations

import pytest
from neurde.config.run_models import NeurdeRunConfig
from pydantic import ValidationError
from tests.solver.lbm.amr.test_refined_run import RUN
from tests.support.cases import compose_case
from tests.support.lbm_amr import CASE

FINITE_VOLUME_CASE = "sod/default"


OBSTACLE = (
    "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, center: {cell: [16, 16]}, "
    "radius: 4, wall: {type: solid_wall, momentum: stationary_noslip, "
    "thermal: isothermal}}]"
)


def refined(*extra: str) -> NeurdeRunConfig:
    """The refined box of the AMR tests, composed with *extra* overrides."""
    return compose_case(CASE, (*RUN, *extra))


def test_a_refined_run_the_patch_can_carry_is_accepted() -> None:
    assert refined().case.refinement is not None


def test_a_run_without_a_patch_may_be_decomposed_if_its_solver_allows() -> None:
    run_cfg = compose_case(CASE, ["domain_decomposition.enabled=true"])

    assert run_cfg.case.refinement is None


def test_a_decomposed_domain_is_refused() -> None:
    with pytest.raises(ValidationError, match="domain_decomposition"):
        refined("domain_decomposition.enabled=true")


def test_obstacles_are_refused() -> None:
    with pytest.raises(ValidationError, match="obstacles"):
        refined(OBSTACLE)


def test_a_forcing_term_is_refused() -> None:
    with pytest.raises(ValidationError, match="forcing term"):
        refined("++case.physics.forcing_term={type: linear, rate: 0.001}")


def test_a_coarse_grid_the_run_does_not_state_is_refused() -> None:
    with pytest.raises(ValidationError, match="spatial.grid"):
        refined("case.discretization.spatial.grid=null")


def test_a_patch_of_another_dimension_than_the_grid_is_refused() -> None:
    with pytest.raises(ValidationError, match="dimensions"):
        refined("++case.refinement={lo: [8], hi: [24], ratio: 2}")


def test_runtime_control_is_refused() -> None:
    control = "{alarm_regions: {box: {type: box, low: [0, 0], high: [1, 1]}}}"

    with pytest.raises(ValidationError, match="runtime control"):
        refined(f"++runtime_control={control}")


def test_an_empty_runtime_control_is_not_control() -> None:
    assert refined("++runtime_control={}").case.refinement is not None


@pytest.mark.parametrize(
    ("override", "match"),
    [
        pytest.param(
            "case.discretization.temporal.type=provided",
            "must be 'adaptive'",
            id="fixed step",
        ),
        pytest.param(
            "case.discretization.temporal.length=null",
            "requires length",
            id="no end time",
        ),
        pytest.param(
            "case.discretization.temporal.grid=null",
            "requires length",
            id="no step cap",
        ),
    ],
)
def test_a_finite_volume_run_ends_at_a_time_and_caps_its_steps(
    override: str, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        compose_case(FINITE_VOLUME_CASE, [override])
