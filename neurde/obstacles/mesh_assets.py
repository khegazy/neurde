# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Mesh file resolution and content hashing for the ``Mesh`` obstacle.

The ``Mesh`` geometry and the loader import this module. It is separate from `geometry`.
The path rules, the file hash and the `Project` lookup of a group directory stay out of
the geometry classes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from neurde.config.project import Project

if TYPE_CHECKING:
    import trimesh


def group_dir_from_case_path(simulation_name: str | None) -> Path | None:
    """
    Return the directory of the group of a case.

    A case path ``group/case`` gives ``simulations/<group>``. Nested groups give the
    nested directory.

    Args:
        simulation_name: The case path, ``group/case``. ``None`` or an empty string means no
            case.

    Returns:
        The directory of the group under the simulations of the current project, or
        ``None`` if the path is empty or has no group part.
    """
    if not simulation_name:
        return None
    parts = simulation_name.split("/")
    if len(parts) < 2:
        return None
    return Project.current().simulations.joinpath(*parts[:-1])


def resolve_mesh_path(
    path: str | Path,
    *,
    exp_dir: str | Path | None = None,
) -> Path:
    """
    Resolve a mesh asset path to an existing file.

    An absolute path must exist. A relative path is tried under ``exp_dir`` if it is
    given, then under the working directory of the process.

    Args:
        path: The path of the mesh file. A leading ``~`` expands to the home directory.
        exp_dir: The directory under which a relative path is tried first. ``None``
            skips this step.

    Returns:
        The resolved absolute path of the file.

    Raises:
        FileNotFoundError: If no candidate is a file.
    """
    raw = Path(path).expanduser()
    if raw.is_absolute():
        if not raw.is_file():
            raise FileNotFoundError(f"Mesh file not found: {raw}")
        return raw.resolve()

    candidates: list[Path] = []
    if exp_dir is not None:
        candidates.append(Path(exp_dir) / raw)
    candidates.append(Path.cwd() / raw)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Mesh file not found: {path!r} (searched: {searched})")


def file_sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """
    Compute the SHA-256 digest of the contents of a file.

    Args:
        path: The file to hash.
        chunk_size: The number of bytes read at a time, default 1 MiB.

    Returns:
        The digest as a hexadecimal string.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def extract_scene_geometry(scene: trimesh.Scene, node: str) -> trimesh.Trimesh:
    """
    Copy one named geometry out of a Trimesh scene.

    *node* can be the name of a scene-graph frame or a geometry key. The method applies
    the world transform of that frame, so local meshes stay consistent with baked node
    placements, when there are any.

    Args:
        scene: The Trimesh scene.
        node: The name of the frame or the key of the geometry.

    Returns:
        A copy of the geometry in world coordinates.

    Raises:
        ValueError: If the scene has no such node or geometry.
        TypeError: If the geometry is not a triangle mesh.
    """
    import trimesh

    available = sorted(scene.geometry.keys())
    geom_name: str | None = None
    transform = np.eye(4, dtype=np.float64)

    if node in scene.graph.nodes:
        transform, attached = scene.graph.get(node)
        if attached is not None:
            geom_name = str(attached)
    if geom_name is None and node in scene.geometry:
        geom_name = node
        for frame in scene.graph.nodes_geometry:
            tf, attached = scene.graph.get(frame)
            if attached == node or frame == node:
                transform = tf
                break

    if geom_name is None or geom_name not in scene.geometry:
        raise ValueError(
            f"Mesh node {node!r} not found in scene (available geometries: {available})"
        )

    mesh = scene.geometry[geom_name].copy()
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"Scene node {node!r} is {type(mesh).__name__}, expected Trimesh"
        )
    mesh.apply_transform(transform)
    return mesh


def load_mesh_geometry(
    path: Path | str,
    *,
    node: str | None = None,
) -> trimesh.Trimesh:
    """
    Load a triangle mesh, optionally selecting a scene node.

    With ``node=None``, the method concatenates the geometries of a multi-geometry
    scene. This is the default single-obstacle behavior. With *node* set, it uses only
    that named obstacle. The method does not check that the mesh is watertight. The
    ``Mesh`` geometry does.

    Args:
        path: The path of the mesh file, already resolved.
        node: The name of a node of a multi-geometry scene. ``None`` takes the whole
            scene.

    Returns:
        The triangle mesh.

    Raises:
        ValueError: If *node* is set and the file is a single mesh and not a scene.
        TypeError: If the file does not hold a triangle mesh.
    """
    import trimesh

    resolved = Path(path)
    loaded = trimesh.load(str(resolved), force=None)
    if isinstance(loaded, trimesh.Scene):
        if node is None:
            mesh = loaded.dump(concatenate=True)
        else:
            mesh = extract_scene_geometry(loaded, node)
    elif isinstance(loaded, trimesh.Trimesh):
        if node is not None:
            raise ValueError(
                f"Mesh node={node!r} requested but {resolved} is a single "
                f"mesh, not a multi-geometry scene"
            )
        mesh = loaded
    else:
        raise TypeError(
            f"Mesh obstacle expected a triangle mesh at {resolved}, "
            f"got {type(loaded).__name__}"
        )

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(
            f"Mesh obstacle expected a triangle mesh at {resolved}, "
            f"got {type(mesh).__name__}"
        )
    return mesh
