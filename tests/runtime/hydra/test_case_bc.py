# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""BC fragment composition: what compose leaves of a case's ``boundary_conditions``."""

from __future__ import annotations

import pytest
from tests.support.cases import compose_case


def test_mvp_periodic_only() -> None:
    """The periodic-only case states ``Periodic`` and no per-axis face."""
    bc = compose_case("acoustic/mvp").simulation.boundary_conditions
    assert bc.Periodic is not None
    assert bc.x is None


def test_mhd_compose_uses_explicit_periodic() -> None:
    bc = compose_case("mhd/coalescence_instability").simulation.boundary_conditions
    assert bc.Periodic is not None
    assert bc.periodic_axes == (0, 1)


def test_a_misspelt_face_type_is_refused_when_the_case_is_composed() -> None:
    overrides = ["++boundary_conditions.x.low.type=neumann"]
    with pytest.raises(ValueError, match="neumann"):
        compose_case("sod/default", overrides)


def test_a_face_key_the_type_does_not_take_is_refused_when_the_case_is_composed() -> (
    None
):
    overrides = ["++boundary_conditions.x.low.sigma=3"]
    with pytest.raises(ValueError, match="sigma"):
        compose_case("sod/default", overrides)
