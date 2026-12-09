# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/solver/finite_volume/boundaries/state.py`: the resolved faces a finite-volume step
looks up by axis and side."""

from __future__ import annotations

from neurde.config.common.boundary_conditions import (
    FixedStateFace,
    OutflowFace,
    PeriodicFace,
    ReflectiveFace,
    SplitFace,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState


def test_a_face_spec_is_looked_up_by_axis_and_side() -> None:
    low = FixedStateFace(type="fixed_state", state=(1.0, 0.0, 0.0, 1.0))
    split = SplitFace(
        type="split",
        threshold=0.5,
        below_or_equal=OutflowFace(type="outflow"),
        above=OutflowFace(type="outflow"),
    )
    boundary = BoundaryState(
        {
            "x": (low, ReflectiveFace(type="reflective")),
            "y": (split, split),
        }
    )

    assert boundary.face(0, "low") == low
    assert boundary.face(0, "high") == ReflectiveFace(type="reflective")
    assert isinstance(boundary.face(1, "low"), SplitFace)


def test_an_axis_with_no_resolved_pair_is_open() -> None:
    assert BoundaryState().face(1, "high") == OutflowFace(type="outflow")
    assert BoundaryState({}).face(0, "low") == OutflowFace(type="outflow")


def test_a_periodic_axis_reads_back_as_periodic_on_both_sides() -> None:
    wrap = PeriodicFace(type="periodic")
    boundary = BoundaryState({"x": (wrap, wrap)})

    assert isinstance(boundary.face(0, "low"), PeriodicFace)
    assert isinstance(boundary.face(0, "high"), PeriodicFace)
