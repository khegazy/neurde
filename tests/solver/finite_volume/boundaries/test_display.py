# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/solver/finite_volume/boundaries/display.py`: the strips a finite-volume run draws its
domain faces with."""

from __future__ import annotations

from neurde.config.common.boundary_conditions import OutflowFace, PeriodicFace
from neurde.solver.finite_volume.boundaries.display import face_overlays
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face


def test_each_resolved_face_is_a_strip_in_the_style_of_its_type() -> None:
    wrap = PeriodicFace(type="periodic")
    open_face = OutflowFace(type="outflow")

    layers = face_overlays({"x": (wrap, wrap), "y": (open_face, open_face)}, (4, 5))

    assert [layer.style for layer in layers] == [
        finite_volume_face("periodic").display,
        finite_volume_face("periodic").display,
        finite_volume_face("outflow").display,
        finite_volume_face("outflow").display,
    ]
    low_x, high_x, low_y, high_y = (layer.mask for layer in layers)
    assert bool(low_x[0].all()) and int(low_x.sum()) == 5
    assert bool(high_x[-1].all()) and int(high_x.sum()) == 5
    assert bool(low_y[:, 0].all()) and int(low_y.sum()) == 4
    assert bool(high_y[:, -1].all()) and int(high_y.sum()) == 4


def test_an_axis_with_no_pair_draws_nothing() -> None:
    assert face_overlays({}, (4, 5)) == []
