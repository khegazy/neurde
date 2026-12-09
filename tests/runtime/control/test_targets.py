# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/control/targets.py`: parsing a dotted binding path into its target."""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.runtime.control.targets import (
    BoundaryFaceTarget,
    ForcingParamTarget,
    compile_binding_slots,
    compile_binding_target,
)
from tests.support import strategies as st_k
from tests.support.assertions import narrow

AXES = ("x", "y", "z")


def test_a_forcing_knob_compiles_to_its_own_target() -> None:
    assert compile_binding_target("forcing.params.rate", spatial_ndim=2) == (
        ForcingParamTarget(param="rate")
    )


def test_a_face_binding_names_the_face_and_the_quantity() -> None:
    assert compile_binding_target("boundary.y.high.density", spatial_ndim=2) == (
        BoundaryFaceTarget(axis="y", side="high", param="density", component=None)
    )


@pytest.mark.property
@given(spatial_ndim=st_k.spatial_dimensions())
def test_a_vector_face_quantity_expands_to_one_slot_per_axis(spatial_ndim: int) -> None:
    """A velocity has components, and a track drives them independently."""
    slots = compile_binding_slots("boundary.x.low.velocity", spatial_ndim=spatial_ndim)
    assert [key for key, _ in slots] == [
        f"boundary.x.low.velocity.{axis}" for axis in AXES[:spatial_ndim]
    ]


def test_a_scalar_face_quantity_refuses_a_component() -> None:
    with pytest.raises(ValueError, match="scalar"):
        compile_binding_target("boundary.x.low.density.y", spatial_ndim=2)


def test_an_unknown_face_side_is_refused() -> None:
    with pytest.raises(ValueError, match="face side"):
        compile_binding_target("boundary.x.middle.density", spatial_ndim=2)


def test_a_source_knob_names_its_source_and_is_recorded_under_it() -> None:
    target = compile_binding_target(
        "forcing.params.sources.spinner.angle", spatial_ndim=2
    )
    assert target == ForcingParamTarget(param="angle", source="spinner")
    assert target.key == "spinner_angle"


@pytest.mark.property
@given(spatial_ndim=st_k.spatial_dimensions())
def test_a_source_position_expands_to_one_slot_per_axis(spatial_ndim: int) -> None:
    """A position has components, and a track drives them together or one by one."""
    slots = compile_binding_slots(
        "forcing.params.sources.glider.position", spatial_ndim=spatial_ndim
    )
    assert [key for key, _ in slots] == [
        f"forcing.params.sources.glider.position.{axis}" for axis in AXES[:spatial_ndim]
    ]
    assert [narrow(target, ForcingParamTarget).key for _, target in slots] == [
        f"glider_position_{axis}" for axis in AXES[:spatial_ndim]
    ]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        pytest.param(
            "forcing.params.sources.s.position", "needs a .x/.y/.z", id="position_axis"
        ),
        pytest.param("forcing.params.sources.s.gain.x", "scalar", id="gain_component"),
        pytest.param(
            "forcing.params.sources.s.width", "cannot be driven", id="unknown_param"
        ),
        pytest.param("forcing.params.sources.s", "unsupported", id="no_param"),
    ],
)
def test_a_malformed_source_binding_is_refused(path: str, expected: str) -> None:
    with pytest.raises(ValueError, match=expected):
        compile_binding_target(path, spatial_ndim=2)
