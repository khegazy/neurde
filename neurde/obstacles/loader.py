# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the case's obstacles from the ``obstacles`` YAML list.

The context build and ``neurde.apps.check`` import this module. It is the one place that
knows the authored form of an obstacle. That form has a ``kind``, an ``enforcement`` and
keys that split into geometry arguments and a wall policy. The geometry classes know
none of these.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from neurde.config.common.obstacles import ContinuumIBMSpec
from neurde.config.common.walls import WallConditionConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import SolverRunConfig
from neurde.context.numeric import Numeric
from neurde.grid import SpatialGrid
from neurde.obstacles.case_obstacles import NO_OBSTACLES, CaseObstacles
from neurde.obstacles.geometry import (
    Airfoil,
    BaseObstacle,
    Box,
    Cylinder,
    Mask,
    Mesh,
    RigidWall,
    Sphere,
)
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.obstacles.mesh_assets import group_dir_from_case_path

_GEOMETRIES: dict[str, type[BaseObstacle]] = {
    cls.__name__: cls for cls in (Cylinder, Sphere, Box, Airfoil, RigidWall, Mesh, Mask)
}
"""The ``kind`` an obstacle is authored with, and the geometry it builds."""
MOVING_TARGETS = ("obstacles.", "geometry.")
"""
The runtime-control targets that move an obstacle.

They set its pose or the parameters of its geometry.
"""
_FIXED_EQUILIBRIUM = "FixedEquilibriumRegion"
"""A kind that is a :class:`Cylinder` whose wall is ``fixed_equilibrium``."""
_ENFORCEMENTS = ("link_wall", "continuum_ibm")
_ENTRY_KEYS = ("kind", "enforcement", "ibm", "drive")
"""
The keys of an entry that are neither a geometry argument nor a wall policy.

``drive`` is a schedule for the obstacle. The run model collects it into the runtime
control bindings, and the geometry never sees it.
"""
_WALL_SPEC_NESTING_KEYS = ("wall", "condition", "boundary_spec")
_WALL_SPEC_KEYS = frozenset(WallConditionConfig.model_fields)


def load_case_obstacles(
    run_cfg: SolverRunConfig, grid: SpatialGrid, numeric: Numeric
) -> CaseObstacles:
    """
    Load the obstacles of ``case.obstacles``, or none when it is unset.

    The counts of the grid are the physical ``[nx, ny, ...]``, the order of the obstacle
    ``center`` coordinates. The case authors the obstacles in its length units. The cell
    size of the grid, in those units, measures their lengths in cells. For a case with a
    porous medium, `refuse_in_a_medium` checks the obstacles, and its ``ValueError``
    passes through.

    Args:
        run_cfg: The composed run configuration.
        grid: The grid of the run.
        numeric: The precision and device of the run.

    Returns:
        The obstacles, or `NO_OBSTACLES` when ``case.obstacles`` is unset.
    """
    case = run_cfg.case
    if case.obstacles is None:
        return NO_OBSTACLES
    obstacles = load_obstacles(
        to_plain_value(case.obstacles),
        spatial_grid=list(grid.counts),
        cell_size=grid.dx,
        numeric=numeric,
        exp_dir=group_dir_from_case_path(run_cfg.case_path),
    )
    if case.porous_medium is not None:
        refuse_in_a_medium(run_cfg, obstacles)
    return obstacles


def refuse_in_a_medium(run_cfg: SolverRunConfig, obstacles: CaseObstacles) -> None:
    """
    Refuse an obstacle that a porous medium has no validated form of.

    The refusal holds whichever solver steps the obstacle. An obstacle that moves is
    refused: it has a runtime-control binding on its pose or its geometry, a wall
    velocity, a spin or a growing radius. An obstacle that holds a state is refused too:
    it has a fixed-equilibrium volume or a blanked immersed interior. Its density and
    velocity would be stated in one of the two conventions of a medium, the superficial
    one or the pore one. A wall at rest, link wall or immersed, is the obstacle that a
    medium takes.

    Args:
        run_cfg: The composed run configuration, for its runtime control bindings.
        obstacles: The obstacles of the case.

    Raises:
        ValueError: If an obstacle moves or holds a state.
    """
    reasons: list[str] = []
    for wall in obstacles.link_walls:
        spec = wall.boundary_spec
        if spec.type == "fixed_equilibrium" or spec.interior == "fixed_equilibrium":
            reasons.append(f"{wall.control_id!r} holds a fixed equilibrium")
        if spec.velocity is not None:
            reasons.append(f"{wall.control_id!r} has a wall velocity")
    for body in obstacles.continuum_ibm:
        if body.ibm.interior == "blanked":
            reasons.append(f"{body.control_id!r} blanks its interior")
        if body.ibm.angular_velocity is not None:
            reasons.append(f"{body.control_id!r} spins")
    control = run_cfg.runtime_control
    for binding in () if control is None else control.bindings:
        if binding.target.startswith(MOVING_TARGETS):
            reasons.append(f"{binding.target!r} moves it")
    if reasons:
        raise ValueError(
            "case.porous_medium takes obstacles at rest that state no density or velocity "
            "of their own; "
            + "; ".join(reasons)
            + ". A wall's velocity and a held state "
            "are authored in one of the two conventions of a medium (the superficial "
            "velocity, the pore one), and neither solver has a validated form of them "
            "(docs/lattice-boltzmann/homogenized-media.qmd)."
        )


def _assign_default_control_ids(entries: list[dict[str, Any]]) -> None:
    """Name each unnamed entry by its kind, with a number when the kind repeats."""
    counts = Counter(str(e.get("kind", "body")) for e in entries)
    seen: Counter[str] = Counter()
    for entry in entries:
        if entry.get("control_id") is not None or entry.get("name") is not None:
            continue
        kind = str(entry.get("kind", "body"))
        seen[kind] += 1
        if counts[kind] == 1:
            entry["control_id"] = kind
        else:
            entry["control_id"] = f"{kind}_{seen[kind] - 1}"


def _geometry_class(kind: str) -> type[BaseObstacle]:
    """Return the geometry class of an obstacle ``kind``."""
    cls = _GEOMETRIES.get("Cylinder" if kind == _FIXED_EQUILIBRIUM else kind)
    if cls is None:
        raise ValueError(
            f"unknown obstacle kind {kind!r}; the kinds are "
            f"{sorted([*_GEOMETRIES, _FIXED_EQUILIBRIUM])}"
        )
    return cls


def _split_wall_spec(
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Split an obstacle's keys into geometry kwargs and its wall policy.

    The policy is the nested ``wall``, ``condition`` or ``boundary_spec`` map plus any
    :class:`WallConditionConfig` key written at the top level of the obstacle.

    Args:
        params: The keys of the entry that are not entry keys.

    Returns:
        The geometry arguments and the wall policy keys.
    """
    geom: dict[str, Any] = {}
    spec: dict[str, Any] = {}
    for key, value in params.items():
        if key in _WALL_SPEC_NESTING_KEYS and isinstance(value, dict):
            spec.update(value)
        elif key in _WALL_SPEC_KEYS:
            spec[key] = value
        else:
            geom[key] = value
    return geom, spec


def _wall_for(kind: str, spec: dict[str, Any]) -> WallConditionConfig:
    """The wall a body of ``kind`` gets from its authored policy."""
    typed = dict(spec)
    if kind == _FIXED_EQUILIBRIUM:
        typed["type"] = "fixed_equilibrium"
    elif kind == "RigidWall":
        typed.setdefault("type", "link_bounce_back")
    return WallConditionConfig.model_validate(typed)


def load_obstacles(
    obstacles: list[dict[str, Any]] | None,
    *,
    spatial_grid: Sequence[int],
    cell_size: float,
    numeric: Numeric,
    exp_dir: str | Path | None = None,
) -> CaseObstacles:
    """
    Build the link-wall geometries and the continuum-IBM obstacles of a list.

    The case authors an obstacle in its length units. *cell_size* is the length of one
    cell in them. The loader measures what each geometry declares as a length in cells
    before it builds the geometry (:meth:`BaseObstacle.in_cells`). An entry without a
    ``name`` or a ``control_id`` is named after its kind. A ``Mesh`` entry searches
    *exp_dir* for a relative path. The wall policy of a ``RigidWall`` defaults to
    ``link_bounce_back``. An unknown ``kind`` or an invalid wall policy raises the error
    of the function that checks it.

    Args:
        obstacles: The entries of ``case.obstacles`` as plain mappings. ``None`` or an
            empty list means no obstacles.
        spatial_grid: The cell counts ``[nx, ny, ...]``, in the order of the ``center``
            coordinates.
        cell_size: The length of one cell, in the length units of the case.
        numeric: The precision and device of the run.
        exp_dir: The directory where a ``Mesh`` entry looks first for a relative path.

    Returns:
        The obstacles, split by enforcement. `NO_OBSTACLES` if the list is empty.

    Raises:
        ValueError: If an entry has no ``kind`` or ``enforcement``, the enforcement is
            unknown, a ``continuum_ibm`` entry has a wall policy, or a ``control_id``
            repeats.
        NotImplementedError: If a ``continuum_ibm`` entry has a kind that the IBM does
            not support.
    """
    if not obstacles:
        return NO_OBSTACLES

    entries = [dict(e) for e in obstacles]
    _assign_default_control_ids(entries)

    link_walls: list[BaseObstacle] = []
    ibm_obstacles: list[ContinuumIBMObstacle] = []
    enforced: dict[str, str] = {}

    for entry in entries:
        kind = entry.get("kind")
        if not kind:
            raise ValueError("each obstacles[] entry requires kind: Cylinder|Box|…")
        kind = str(kind)
        enforcement = entry.get("enforcement")
        if enforcement is None:
            raise ValueError(
                f"obstacles entry kind={kind!r} requires enforcement: "
                "link_wall | continuum_ibm"
            )
        if enforcement not in _ENFORCEMENTS:
            raise ValueError(
                f"unknown enforcement {enforcement!r} on kind={kind!r}; "
                "use link_wall or continuum_ibm"
            )
        geometry_cls = _geometry_class(kind)
        if enforcement == "continuum_ibm" and (
            kind == _FIXED_EQUILIBRIUM or not geometry_cls.continuum_ibm
        ):
            raise NotImplementedError(
                "continuum IBM supports kind in "
                f"{sorted(k for k, cls in _GEOMETRIES.items() if cls.continuum_ibm)}, "
                f"got {kind!r}"
            )

        geom_params, wall_spec = _split_wall_spec(
            {k: v for k, v in entry.items() if k not in _ENTRY_KEYS}
        )
        if enforcement == "link_wall":
            wall = _wall_for(kind, wall_spec)
        elif wall_spec:
            raise ValueError(
                f"the continuum_ibm obstacle {kind!r} takes ibm options, not a wall "
                f"policy ({sorted(wall_spec)})"
            )
        else:
            wall = WallConditionConfig(type="solid_wall")

        if geom_params.get("length") is None:
            geom_params.pop("length", None)
        if kind == "Mesh" and exp_dir is not None:
            geom_params.setdefault("exp_dir", exp_dir)
        geom_params = geometry_cls.in_cells(geom_params, cell_size)
        name, declared = (
            geom_params.pop("name", None),
            geom_params.pop("control_id", None),
        )
        control_id = str(name or declared)
        if control_id in enforced:
            raise ValueError(
                f"duplicate control_id {control_id!r} on obstacles "
                f"({enforced[control_id]} and {enforcement})"
            )
        enforced[control_id] = enforcement

        geometry = geometry_cls(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=wall,
            **geom_params,
        )
        geometry.control_id = control_id
        geometry.name = control_id
        if enforcement == "link_wall":
            link_walls.append(geometry)
        else:
            ibm_obstacles.append(
                ContinuumIBMObstacle(
                    geometry=geometry,
                    control_id=control_id,
                    ibm=ContinuumIBMSpec.model_validate(entry.get("ibm") or {}),
                )
            )

    return CaseObstacles(
        link_walls=tuple(link_walls), continuum_ibm=tuple(ibm_obstacles)
    )
