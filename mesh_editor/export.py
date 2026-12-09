# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write a case sketch as a YAML case fragment and a multi-node watertight GLB.

The file imports no Qt, so the tests run it without PySide6. It is separate from
``model`` because only the export needs ``trimesh`` and ``shapely``, and neither the
model nor the canvas imports them. ``app`` calls ``export_sketch``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from mesh_editor.model import CaseSketch, SolidPolygon, boundary_conditions_dict
from mesh_editor.presets import DEFAULT_WALL

if TYPE_CHECKING:
    from trimesh import Scene, Trimesh


def polygon_to_prism(
    vertices_xy: list[tuple[float, float]],
    *,
    height: float = 4.0,
) -> Trimesh:
    """
    Extrude a closed XY polygon into a watertight prism along z.

    The function repairs an invalid polygon with a zero buffer. It centres the prism on
    ``z = 0`` so that a collapse of the solid to 2D still sees it.

    Args:
        vertices_xy: The corners ``(x, y)`` in order, in lattice units.
        height: The height of the prism along z, in lattice units.

    Returns:
        The prism, which spans ``-height / 2`` to ``height / 2`` in z.

    Raises:
        ImportError: If ``shapely`` is not installed.
        ValueError: If the polygon has fewer than three vertices, has no positive area,
            or gives a prism that is not watertight.
    """
    from trimesh.creation import extrude_polygon

    try:
        from shapely.geometry import Polygon
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Shapely is required to extrude mesh editor polygons (trimesh[easy])."
        ) from exc

    if len(vertices_xy) < 3:
        raise ValueError("polygon needs at least 3 vertices")
    poly = Polygon(vertices_xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        raise ValueError("polygon has non-positive area")
    mesh = extrude_polygon(poly, height=float(height))
    # Center extrude on z=0 so 2D OR-collapse still sees the solid.
    mesh.apply_translation([0.0, 0.0, -0.5 * float(height)])
    if not bool(mesh.is_watertight):
        raise ValueError("extruded prism is not watertight")
    return mesh


def solid_centroid_xy(solid: SolidPolygon) -> tuple[float, float]:
    """
    Return the mean of the vertices of a solid.

    Args:
        solid: The solid to measure.

    Returns:
        The mean ``(x, y)`` of the vertices, in lattice units. It is the vertex mean,
        not the area centroid.

    Raises:
        ValueError: If the solid has no vertices.
    """
    verts = solid.vertices
    if not verts:
        raise ValueError("solid has no vertices")
    cx = sum(float(x) for x, _ in verts) / len(verts)
    cy = sum(float(y) for _, y in verts) / len(verts)
    return cx, cy


def solid_to_local_prism(solid: SolidPolygon, *, height: float) -> Trimesh:
    """
    Extrude a solid around the mean of its vertices, placed at the origin.

    Args:
        solid: The solid to extrude.
        height: The height of the prism along z, in lattice units.

    Returns:
        The prism. ``mesh_entries_for_sketch`` writes the placement as the YAML
        ``obstacles.Mesh.translate``.
    """
    cx, cy = solid_centroid_xy(solid)
    local = [(float(x) - cx, float(y) - cy) for x, y in solid.vertices]
    return polygon_to_prism(local, height=height)


def ensure_solid_names(solids: list[SolidPolygon]) -> list[str]:
    """
    Give every solid a unique non-blank name.

    A missing or blank name becomes ``solid_<i>``. A repeated name gets the suffix
    ``_1``, ``_2`` and so on. The function writes each name into its solid and strips
    its blanks.

    Args:
        solids: The solids to name. The function changes them in place.

    Returns:
        The names, in the order of ``solids``.
    """
    used: set[str] = set()
    names: list[str] = []
    for i, solid in enumerate(solids):
        base = (solid.name or f"solid_{i}").strip() or f"solid_{i}"
        name = base
        suffix = 1
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        solid.name = name
        names.append(name)
    return names


def solids_to_scene(sketch: CaseSketch) -> Scene:
    """
    Build a Trimesh scene with one node for each solid.

    The geometry of each node is in local coordinates, with the mean of the vertices at
    the origin. The YAML carries the placement as ``translate``, and the GLB does not.
    The node and the geometry take the name of the solid. A solid with fewer than three
    vertices is skipped. The function names the solids as ``ensure_solid_names`` does.

    Args:
        sketch: The sketch to export. Its ``extrude_height`` sets the height of every
            prism.

    Returns:
        The scene.

    Raises:
        ValueError: If no solid has three vertices.
    """
    import trimesh

    solids = [s for s in sketch.solids if len(s.vertices) >= 3]
    if not solids:
        raise ValueError("no solids to export")
    names = ensure_solid_names(solids)
    scene = trimesh.Scene()
    for solid, name in zip(solids, names, strict=True):
        mesh = solid_to_local_prism(solid, height=sketch.extrude_height)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    return scene


def mesh_entries_for_sketch(
    sketch: CaseSketch,
    *,
    mesh_path: str,
    wall: dict[str, str | float] | None = None,
) -> list[dict[str, Any]]:
    """
    Build one ``Mesh`` YAML mapping for each solid.

    All entries share one path and differ by node, translation and wall. A solid with
    fewer than three vertices is skipped.

    Args:
        sketch: The sketch to export.
        mesh_path: The ``path`` of every entry: the name of the GLB beside the YAML.
        wall: The ``wall`` block for a solid that has none. ``None`` means
            ``DEFAULT_WALL``.

    Returns:
        The mappings, with the keys ``path``, ``node``, ``translate``, ``scale``,
        ``rotate_deg`` and ``wall``.
    """
    solids = [s for s in sketch.solids if len(s.vertices) >= 3]
    names = ensure_solid_names(solids)
    default_wall = dict(wall or DEFAULT_WALL)
    entries: list[dict[str, Any]] = []
    for solid, name in zip(solids, names, strict=True):
        cx, cy = solid_centroid_xy(solid)
        entries.append(
            {
                "path": mesh_path,
                "node": name,
                "translate": [float(cx), float(cy), 0.0],
                "scale": 1.0,
                "rotate_deg": [0.0, 0.0, 0.0],
                "wall": dict(solid.wall or default_wall),
            }
        )
    return entries


def build_fragment_dict(
    sketch: CaseSketch,
    *,
    mesh_path: str,
    wall: dict[str, str | float] | None = None,
) -> dict[str, Any]:
    """
    Build the case fragment as a mapping that ``yaml`` can dump.

    The ``obstacles.Mesh`` entry is a mapping for one solid and a list for several. It
    is absent when the sketch has no solid.

    Args:
        sketch: The sketch to export.
        mesh_path: The ``path`` of every mesh entry.
        wall: The ``wall`` block for a solid that has none. ``None`` means
            ``DEFAULT_WALL``.

    Returns:
        The mapping with the blocks ``discretization`` (the grid, at resolution 1),
        ``boundary_conditions`` and ``obstacles``.
    """
    fragment: dict[str, Any] = {
        "discretization": {
            "spatial": {
                "grid": [int(sketch.nx), int(sketch.ny)],
                "resolution": 1,
            }
        },
        "boundary_conditions": boundary_conditions_dict(sketch.edges),
    }
    entries = mesh_entries_for_sketch(sketch, mesh_path=mesh_path, wall=wall)
    if entries:
        # Single solid → mapping; multi-obstacle → list (same path, distinct nodes).
        fragment["obstacles"] = {"Mesh": entries[0] if len(entries) == 1 else entries}
    return fragment


def export_sketch(
    sketch: CaseSketch,
    yaml_path: Path | str,
    *,
    glb_name: str | None = None,
    wall: dict[str, str | float] | None = None,
) -> tuple[Path, Path | None]:
    """
    Write the YAML fragment and, when the sketch has a solid, a GLB beside it.

    The function creates the missing parent directories of the YAML file. The YAML
    starts with comment lines that say where to merge it. An exception that the mesh
    functions raise passes through.

    Args:
        sketch: The sketch to export.
        yaml_path: The path of the YAML file.
        glb_name: The file name of the GLB. ``None`` means the stem of the YAML file
            with the suffix ``.glb``.
        wall: The ``wall`` block for a solid that has none. ``None`` means
            ``DEFAULT_WALL``.

    Returns:
        A tuple of the YAML path and the GLB path. The GLB path is ``None`` when no
        solid has three vertices.

    Raises:
        ValueError: If ``sketch.validate()`` reports a problem.
    """
    problems = sketch.validate()
    if problems:
        raise ValueError("invalid sketch:\n- " + "\n- ".join(problems))

    yaml_path = Path(yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    glb_path: Path | None = None
    mesh_rel: str | None = None
    if any(len(s.vertices) >= 3 for s in sketch.solids):
        glb_path = yaml_path.with_name(glb_name or (yaml_path.stem + ".glb"))
        scene = solids_to_scene(sketch)
        scene.export(glb_path)
        mesh_rel = glb_path.name

    fragment = build_fragment_dict(
        sketch,
        mesh_path=mesh_rel or "mesh.glb",
        wall=wall,
    )
    if mesh_rel is None:
        fragment.pop("obstacles", None)

    header = (
        "# neurde case fragment — generated by mesh_editor\n"
        "# Merge into a case YAML (discretization / boundary_conditions / "
        "obstacles).\n"
        "# Placement lives in YAML translate; GLB nodes are local (centroid origin).\n"
    )
    text = header + yaml.safe_dump(fragment, sort_keys=False, default_flow_style=False)
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path, glb_path
