# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`mesh_editor/export.py`: a sketch written out as a case fragment and its glTF scene
(no Qt)."""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh
import yaml
from mesh_editor.export import (
    build_fragment_dict,
    export_sketch,
    polygon_to_prism,
    solid_to_local_prism,
)
from mesh_editor.model import BCKind, CaseSketch, EdgeId, SolidPolygon
from mesh_editor.presets import DEFAULT_WALL
from tests.support.assertions import narrow


def test_polygon_to_prism_watertight() -> None:
    mesh = polygon_to_prism([(10, 10), (30, 10), (30, 30), (10, 30)], height=4.0)
    assert mesh.is_watertight
    assert mesh.extents[0] > 0


def test_solid_to_local_prism_centroid_origin() -> None:
    solid = SolidPolygon(vertices=[(20, 20), (40, 20), (40, 40), (20, 40)])
    mesh = solid_to_local_prism(solid, height=4.0)
    assert mesh.is_watertight
    # Local mesh should be centered near the origin in XY.
    bounds = mesh.bounds
    mid_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    assert abs(mid_xy[0]) < 1e-6
    assert abs(mid_xy[1]) < 1e-6


def test_export_sketch_writes_yaml_and_glb(tmp_path: Path) -> None:
    sketch = CaseSketch(nx=80, ny=60)
    sketch.solids.append(
        SolidPolygon(vertices=[(20, 20), (40, 20), (40, 40), (20, 40)])
    )
    yaml_path = tmp_path / "sketch.yaml"
    out_yaml, out_glb = export_sketch(sketch, yaml_path)
    assert out_yaml.is_file()
    assert out_glb is not None and out_glb.is_file()
    data = yaml.safe_load(out_yaml.read_text())
    assert data["discretization"]["spatial"]["grid"] == [80, 60]
    assert data["boundary_conditions"]["x"]["low"]["type"] == "inlet"
    mesh_cfg = data["obstacles"]["Mesh"]
    assert mesh_cfg["path"] == "sketch.glb"
    assert mesh_cfg["node"] == "solid_0"
    assert mesh_cfg["translate"] == [30.0, 30.0, 0.0]
    assert mesh_cfg["wall"] == DEFAULT_WALL

    scene = trimesh.load(str(out_glb), force=None)
    assert isinstance(scene, trimesh.Scene)
    assert "solid_0" in scene.geometry


def test_export_multi_solid_scene_and_yaml_list(tmp_path: Path) -> None:
    sketch = CaseSketch(nx=100, ny=80)
    sketch.solids.append(
        SolidPolygon(
            vertices=[(10, 10), (30, 10), (30, 20), (10, 20)],
            name="rail_top",
            wall={**DEFAULT_WALL, "wall_temperature": 0.2},
        )
    )
    sketch.solids.append(
        SolidPolygon(
            vertices=[(50, 40), (70, 40), (60, 55)],
            name="spike",
            wall={**DEFAULT_WALL, "wall_temperature": 0.5},
        )
    )
    yaml_path = tmp_path / "ramjet.yaml"
    _, glb_path = export_sketch(sketch, yaml_path)
    assert glb_path is not None
    data = yaml.safe_load(yaml_path.read_text())
    meshes = data["obstacles"]["Mesh"]
    assert isinstance(meshes, list) and len(meshes) == 2
    assert meshes[0]["node"] == "rail_top"
    assert meshes[0]["path"] == "ramjet.glb"
    assert meshes[0]["translate"] == [20.0, 15.0, 0.0]
    assert meshes[0]["wall"]["wall_temperature"] == 0.2
    assert meshes[1]["node"] == "spike"
    assert meshes[1]["wall"]["wall_temperature"] == 0.5

    scene = narrow(trimesh.load(str(glb_path), force=None), trimesh.Scene)
    assert set(scene.geometry.keys()) == {"rail_top", "spike"}


def test_the_translate_and_the_local_mesh_recompose_a_non_uniform_solid(
    tmp_path: Path,
) -> None:
    """
    The translate is a reference point, the vertex mean.

    The local mesh holds the vertices relative to it, so the two give back the sketched
    solid exactly, though the vertex mean of an L is not its area centroid.
    """
    corners = [
        (10.0, 10.0),
        (40.0, 10.0),
        (40.0, 14.0),
        (14.0, 14.0),
        (14.0, 30.0),
        (10.0, 30.0),
    ]
    sketch = CaseSketch(nx=100, ny=80)
    sketch.solids.append(SolidPolygon(vertices=corners, name="ell"))
    yaml_path = tmp_path / "ell.yaml"
    _, glb_path = export_sketch(sketch, yaml_path)
    assert glb_path is not None
    entry = yaml.safe_load(yaml_path.read_text())["obstacles"]["Mesh"]
    scene = narrow(trimesh.load(str(glb_path), force=None), trimesh.Scene)
    local = scene.geometry["ell"]
    placed = {
        (round(x + entry["translate"][0], 4), round(y + entry["translate"][1], 4))
        for x, y in local.vertices[:, :2]
    }
    assert placed == {(float(x), float(y)) for x, y in corners}
    closed = corners + corners[:1]
    twice_area = sum(
        x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(closed, closed[1:])
    )
    area_x = sum(
        (x0 + x1) * (x0 * y1 - x1 * y0)
        for (x0, y0), (x1, y1) in zip(closed, closed[1:])
    ) / (3.0 * twice_area)
    assert abs(area_x - entry["translate"][0]) > 0.5


def test_export_rejects_invalid(tmp_path: Path) -> None:
    sketch = CaseSketch()
    sketch.set_edge(EdgeId.LEFT, BCKind.PERIODIC)
    # RIGHT still Neuman by default
    with pytest.raises(ValueError, match="invalid sketch"):
        export_sketch(sketch, tmp_path / "bad.yaml")


def test_build_fragment_without_solids() -> None:
    sketch = CaseSketch()
    frag = build_fragment_dict(sketch, mesh_path="x.glb")
    assert "obstacles" not in frag
    assert "boundary_conditions" in frag
    assert frag["discretization"]["spatial"]["grid"] == [500, 300]


def test_export_of_three_solids_keeps_its_yaml_and_local_geometry(
    tmp_path: Path,
) -> None:
    sketch = CaseSketch(nx=100, ny=60)
    sketch.solids = [
        SolidPolygon(vertices=[(10, 10), (30, 10), (30, 25), (10, 25)], name="a"),
        SolidPolygon(vertices=[(50, 20), (70, 20), (60, 40)], name=" a "),
        SolidPolygon(vertices=[(5, 45), (15, 45), (15, 55), (5, 55)]),
    ]
    yaml_path = tmp_path / "frag.yaml"
    _, glb_path = export_sketch(sketch, yaml_path)
    assert glb_path is not None
    wall = dict(DEFAULT_WALL)
    entry = {"path": "frag.glb", "scale": 1.0, "rotate_deg": [0.0, 0.0, 0.0]}
    assert yaml.safe_load(yaml_path.read_text()) == {
        "discretization": {"spatial": {"grid": [100, 60], "resolution": 1}},
        "boundary_conditions": {
            "x": {"low": {"type": "inlet"}, "high": {"type": "neuman"}},
            "y": {"low": {"type": "neuman"}, "high": {"type": "neuman"}},
        },
        "obstacles": {
            "Mesh": [
                {**entry, "node": "a", "translate": [20.0, 17.5, 0.0], "wall": wall},
                {
                    **entry,
                    "node": "a_1",
                    "translate": [60.0, 80.0 / 3.0, 0.0],
                    "wall": wall,
                },
                {
                    **entry,
                    "node": "solid_2",
                    "translate": [10.0, 50.0, 0.0],
                    "wall": wall,
                },
            ]
        },
    }
    scene = narrow(trimesh.load(str(glb_path), force=None), trimesh.Scene)
    assert set(scene.geometry) == {"a", "a_1", "solid_2"}
    assert scene.geometry["a"].bounds[:, :2].tolist() == [[-10.0, -7.5], [10.0, 7.5]]
