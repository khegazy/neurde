# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/driven.py`: what a case's bindings add to the run's variables.

A track that drives a forcing knob or one domain face produces a number per step that
nothing else in the run produces, so the name and dimension of each is declared from the
bindings.
"""

from __future__ import annotations

import pytest
from neurde.config.components.runtime_control import BindingConfig
from neurde.runtime.control.driven import boundary_face_key, driven_declarations
from neurde.runtime.control.targets import BoundaryFaceTarget, compile_binding_target
from tests.support.assertions import narrow


def declared(*targets: str) -> tuple[str, ...]:
    """The names *targets* declare when bound."""
    specs, _ = driven_declarations([_binding(target) for target in targets], D=2)
    return tuple(spec.name for spec in specs)


def _binding(target: str) -> BindingConfig:
    return BindingConfig(target=target, track="t")


def test_the_recorded_name_is_flat() -> None:
    """A dotted name would be a nested group nothing else in the layout has."""
    target = compile_binding_target("boundary.x.low.velocity.y", spatial_ndim=2)
    assert boundary_face_key(narrow(target, BoundaryFaceTarget)) == "x_low_velocity_y"


def test_a_driven_value_is_declared_with_its_own_dimension() -> None:
    """
    A driven value is authored in the case's frame, so it converts like anything
    else -- which needs a dimension, not just a label.
    """
    specs, dimensions = driven_declarations(
        [_binding("boundary.x.low.velocity"), _binding("forcing.params.rate")], D=2
    )
    by_name = {spec.name: spec for spec in specs}
    assert by_name["x_low_velocity_x"].partition == "boundary"
    assert by_name["x_low_velocity_x"].frame_policy == "convert"
    assert by_name["x_low_velocity_x"].record is True
    assert by_name["rate"].partition == "forcing"
    assert set(dimensions) == {"x_low_velocity_x", "x_low_velocity_y", "rate"}


def test_a_forcing_knob_with_no_dimension_is_refused() -> None:
    with pytest.raises(ValueError, match="no declared dimension"):
        declared("forcing.params.mystery")
