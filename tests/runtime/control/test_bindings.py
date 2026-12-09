# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/control/bindings.py`: how a vector track sample lands on dotted
targets."""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.runtime.control.bindings import expand_vector_binding
from tests.support import strategies as st_k

AXES = ("x", "y", "z")


def test_a_vector_geometry_corner_expands_to_one_target_per_component() -> None:
    assert expand_vector_binding("geometry.box.params.low", (1.0, 2.0)) == {
        "geometry.box.params.low.x": 1.0,
        "geometry.box.params.low.y": 2.0,
    }


@pytest.mark.property
@given(values=st_k.component_vectors())
@pytest.mark.parametrize(
    "target",
    [
        "obstacles.bullet.pose.center",
        "obstacles.bullet.pose.velocity",
        "geometry.g.params.high",
    ],
)
def test_a_vector_sample_expands_to_its_own_components_in_axis_order(
    target: str, values: tuple[float, ...]
) -> None:
    expanded = expand_vector_binding(target, values)
    assert expanded == {
        f"{target}.{axis}": value for axis, value in zip(AXES, values, strict=False)
    }


@pytest.mark.parametrize(
    ("target", "values", "message"),
    [
        pytest.param(
            "forcing.params.rate", (1.0, 2.0), "cannot bind", id="not_a_vector_target"
        ),
        pytest.param(
            "obstacles.b.pose.center.y", (1.0,), "needs component 1", id="short_sample"
        ),
    ],
)
def test_a_vector_that_does_not_fit_its_target_is_refused(
    target: str, values: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        expand_vector_binding(target, values)
