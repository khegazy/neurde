# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`mesh_editor/model.py`: the sketch model, its validation, mirroring and history (no
Qt)."""

from __future__ import annotations

from mesh_editor.model import (
    BCKind,
    CaseSketch,
    EdgeId,
    MirrorAxis,
    SketchHistory,
    SolidPolygon,
    boundary_conditions_dict,
    mirror_point,
    mirror_solid,
)
from mesh_editor.presets import DEFAULT_WALL
from neurde.config.common.boundary_conditions import BoundaryConditions


def test_periodic_pair_validation() -> None:
    sketch = CaseSketch()
    sketch.set_edge(EdgeId.LEFT, BCKind.PERIODIC)
    sketch.set_edge(EdgeId.RIGHT, BCKind.NEUMAN)
    problems = sketch.validate()
    assert any("Periodic" in p for p in problems)

    sketch.set_edge(EdgeId.RIGHT, BCKind.PERIODIC)
    assert sketch.validate() == []


def test_boundary_conditions_dict_groups() -> None:
    sketch = CaseSketch()
    sketch.edges = {
        EdgeId.LEFT: BCKind.INLET,
        EdgeId.RIGHT: BCKind.NEUMAN,
        EdgeId.BOTTOM: BCKind.NEUMAN,
        EdgeId.TOP: BCKind.NEUMAN,
    }
    bc = boundary_conditions_dict(sketch.edges)
    assert bc["x"]["low"]["type"] == "inlet"
    assert bc["x"]["high"]["type"] == "neuman"
    assert bc["y"]["low"]["type"] == "neuman"
    assert bc["y"]["high"]["type"] == "neuman"
    assert "Periodic" not in bc
    assert BoundaryConditions.model_validate(bc).inlet_axes() == [0]

    sketch.edges[EdgeId.BOTTOM] = BCKind.PERIODIC
    sketch.edges[EdgeId.TOP] = BCKind.PERIODIC
    bc = boundary_conditions_dict(sketch.edges)
    assert bc["Periodic"]["axes"] == ["y"]
    assert BoundaryConditions.model_validate(bc).periodic_axes == (1,)


def test_mirror_point_midplanes() -> None:
    assert mirror_point(10, 40, axis=MirrorAxis.X, nx=100, ny=80) == (90.0, 40.0)
    assert mirror_point(10, 20, axis=MirrorAxis.Y, nx=100, ny=80) == (10.0, 60.0)


def test_mirror_solid_copy_preserves_wall() -> None:
    solid = SolidPolygon(
        vertices=[(10, 10), (30, 10), (30, 20), (10, 20)],
        name="rail",
        wall={**DEFAULT_WALL, "wall_temperature": 0.3},
    )
    mirrored = mirror_solid(solid, axis=MirrorAxis.Y, nx=100, ny=80, snap=None)
    assert mirrored.name == "rail_my"
    assert mirrored.wall == solid.wall
    assert mirrored.wall is not solid.wall
    # Top edge y=20 → y=60; bottom y=10 → y=70 after reverse.
    ys = {y for _, y in mirrored.vertices}
    assert ys == {60.0, 70.0}
    xs = {x for x, _ in mirrored.vertices}
    assert xs == {10.0, 30.0}


def test_case_sketch_mirror_solids_appends() -> None:
    sketch = CaseSketch(nx=100, ny=80)
    sketch.solids.append(
        SolidPolygon(
            vertices=[(10, 60), (30, 60), (30, 70), (10, 70)],
            name="rail_top",
        )
    )
    new_idx = sketch.mirror_solids([0], MirrorAxis.Y)
    assert new_idx == [1]
    assert len(sketch.solids) == 2
    assert sketch.solids[0].name == "rail_top"
    assert sketch.solids[1].name == "rail_top_my"
    # Midplane y=40: top rail near y=65 mirrors near y=15.
    assert all(y < 40 for _, y in sketch.solids[1].vertices)
    assert sketch.validate() == []


def test_sketch_history_undo_redo() -> None:
    sketch = CaseSketch(nx=50, ny=40)
    hist = SketchHistory()
    hist.push(sketch)
    sketch.solids.append(SolidPolygon(vertices=[(1, 1), (5, 1), (5, 5)], name="a"))
    assert hist.undo(sketch)
    assert sketch.solids == []
    assert hist.redo(sketch)
    assert len(sketch.solids) == 1
    assert sketch.solids[0].name == "a"
    hist.push(sketch)
    sketch.set_grid(80, 60)
    assert hist.undo(sketch)
    assert (sketch.nx, sketch.ny) == (50, 40)


def test_undo_and_redo_restore_the_extrude_height() -> None:
    sketch = CaseSketch(nx=50, ny=40, extrude_height=4.0)
    hist = SketchHistory()
    hist.push(sketch)
    sketch.extrude_height = 9.0
    assert hist.undo(sketch)
    assert sketch.extrude_height == 4.0
    assert hist.redo(sketch)
    assert sketch.extrude_height == 9.0
