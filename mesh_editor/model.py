# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the state of a case sketch: grid, edge kinds, solids and undo history.

The file has no Qt, so ``export`` and the tests import it without PySide6. ``canvas``
edits the model, ``app`` shows it, and ``export`` writes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EdgeId(StrEnum):
    """One of the four edges of the rectangular domain."""

    LEFT = "left"  # dim 0, boundary 0
    RIGHT = "right"  # dim 0, boundary 1
    BOTTOM = "bottom"  # dim 1, boundary 0
    TOP = "top"  # dim 1, boundary 1


class BCKind(StrEnum):
    """The boundary kind of one edge, named as the case YAML names it."""

    INLET = "Inlet"
    NEUMAN = "Neuman"
    PERIODIC = "Periodic"


class MirrorAxis(StrEnum):
    """The domain midplane that a mirror reflects the solids across."""

    X = "x"  # reflect across x = nx / 2 (left ↔ right)
    Y = "y"  # reflect across y = ny / 2 (bottom ↔ top)


# The axis index and the side (0 low, 1 high) of each edge.
EDGE_AXIS_BOUNDARY: dict[EdgeId, tuple[int, int]] = {
    EdgeId.LEFT: (0, 0),
    EdgeId.RIGHT: (0, 1),
    EdgeId.BOTTOM: (1, 0),
    EdgeId.TOP: (1, 1),
}

# The edge on the other side of the domain.
OPPOSITE_EDGE: dict[EdgeId, EdgeId] = {
    EdgeId.LEFT: EdgeId.RIGHT,
    EdgeId.RIGHT: EdgeId.LEFT,
    EdgeId.BOTTOM: EdgeId.TOP,
    EdgeId.TOP: EdgeId.BOTTOM,
}

# A lattice point ``(x, y)``, in cells from the lower left corner of the domain.
Point2 = tuple[float, float]


@dataclass
class SolidPolygon:
    """
    A closed solid polygon in lattice index space.

    Args:
        vertices: The corners ``(x, y)`` in order, in cells from the lower left corner
            of the domain. The first point is not repeated at the end.
        name: The name of the solid in the GLB and the YAML. ``None`` means that the
            exporter names it.
        wall: The ``wall`` block of the obstacle. ``None`` means the default wall of the
            export.
    """

    vertices: list[Point2] = field(default_factory=list)
    name: str | None = None
    wall: dict[str, str | float] | None = None

    def closed_ring(self) -> list[Point2]:
        """
        Return the vertices with the first point repeated at the end.

        Returns:
            The closed ring, or an empty list when the solid has no vertices.
        """
        if not self.vertices:
            return []
        ring = list(self.vertices)
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        return ring


@dataclass
class CaseSketch:
    """
    A 2D lattice case sketch: grid, edge boundary kinds and solids.

    Args:
        nx: The cells along x.
        ny: The cells along y.
        edges: The boundary kind of each edge.
        solids: The solid polygons.
        extrude_height: The height of the GLB prisms along z, in lattice units.
    """

    nx: int = 500
    ny: int = 300
    edges: dict[EdgeId, BCKind] = field(
        default_factory=lambda: {
            EdgeId.LEFT: BCKind.INLET,
            EdgeId.RIGHT: BCKind.NEUMAN,
            EdgeId.BOTTOM: BCKind.NEUMAN,
            EdgeId.TOP: BCKind.NEUMAN,
        }
    )
    solids: list[SolidPolygon] = field(default_factory=list)
    extrude_height: float = 4.0

    def set_grid(self, nx: int, ny: int) -> None:
        """
        Set the grid size.

        Args:
            nx: The cells along x, at least 2.
            ny: The cells along y, at least 2.

        Raises:
            ValueError: If ``nx`` or ``ny`` is less than 2.
        """
        if nx < 2 or ny < 2:
            raise ValueError(f"grid must be at least 2x2, got ({nx}, {ny})")
        self.nx = int(nx)
        self.ny = int(ny)

    def set_edge(self, edge: EdgeId, kind: BCKind) -> None:
        """
        Set the boundary kind of one edge.

        The opposite edge does not change.

        Args:
            edge: The edge to set.
            kind: The new boundary kind.
        """
        self.edges[edge] = kind

    def validate(self) -> list[str]:
        """
        List the problems that block an export.

        A periodic edge needs a periodic opposite edge. A solid needs three vertices,
        all inside the grid ``[0, nx] x [0, ny]``. The list holds at most one grid
        message for each solid.

        Returns:
            The messages for a person to read. An empty list means that the sketch can
            be exported.
        """
        problems: list[str] = []
        for edge, opposite in OPPOSITE_EDGE.items():
            if edge in (EdgeId.RIGHT, EdgeId.TOP):
                continue  # check each pair once from LEFT/BOTTOM
            a = self.edges[edge]
            b = self.edges[opposite]
            if (a == BCKind.PERIODIC) != (b == BCKind.PERIODIC):
                problems.append(
                    f"Periodic BCs require both {edge.value} and {opposite.value} "
                    f"edges (got {a.value} / {b.value})"
                )
        for i, solid in enumerate(self.solids):
            if len(solid.vertices) < 3:
                problems.append(f"solid {i} needs at least 3 vertices")
                continue
            for x, y in solid.vertices:
                if not (0.0 <= x <= self.nx and 0.0 <= y <= self.ny):
                    problems.append(
                        f"solid {i} vertex ({x}, {y}) outside grid "
                        f"[0, {self.nx}] x [0, {self.ny}]"
                    )
                    break
        return problems

    def snap_point(self, x: float, y: float) -> Point2:
        """
        Round a point to integer lattice coordinates.

        Args:
            x: The x coordinate, in cells.
            y: The y coordinate, in cells.

        Returns:
            The point with both coordinates rounded to whole numbers.
        """
        return (float(round(x)), float(round(y)))

    def mirror_solids(
        self,
        indices: Iterable[int],
        axis: MirrorAxis,
    ) -> list[int]:
        """
        Append a mirrored copy of each solid in ``indices``.

        The source solids do not change. A copy keeps the ``wall`` mapping of its
        source. Its name is the name of the source with the suffix ``_mx`` or ``_my``,
        made unique with a numeric suffix when needed.

        Args:
            indices: The indices into ``solids`` of the sources. A repeated index counts
                once.
            axis: The midplane to reflect across.

        Returns:
            The indices of the new solids, in the order of the sorted source indices. An
            empty list means that ``indices`` is empty.

        Raises:
            IndexError: If an index is out of range.
        """
        unique = sorted({int(i) for i in indices})
        if not unique:
            return []
        for i in unique:
            if i < 0 or i >= len(self.solids):
                raise IndexError(f"solid index {i} out of range")

        used_names = {(s.name or "") for s in self.solids}
        new_indices: list[int] = []
        for i in unique:
            copy = mirror_solid(
                self.solids[i],
                axis=axis,
                nx=self.nx,
                ny=self.ny,
                snap=self.snap_point,
            )
            copy.name = _unique_name(copy.name or f"solid_{i}", used_names)
            used_names.add(copy.name)
            self.solids.append(copy)
            new_indices.append(len(self.solids) - 1)
        return new_indices


def mirror_point(
    x: float,
    y: float,
    *,
    axis: MirrorAxis,
    nx: int,
    ny: int,
) -> Point2:
    """
    Reflect a point across a domain midplane.

    Args:
        x: The x coordinate, in cells.
        y: The y coordinate, in cells.
        axis: The midplane. ``X`` maps ``x`` to ``nx - x``, and ``Y`` maps ``y`` to
            ``ny - y``.
        nx: The cells along x.
        ny: The cells along y.

    Returns:
        The reflected point.

    Raises:
        ValueError: If ``axis`` is neither ``X`` nor ``Y``.
    """
    if axis == MirrorAxis.X:
        return (float(nx) - float(x), float(y))
    if axis == MirrorAxis.Y:
        return (float(x), float(ny) - float(y))
    raise ValueError(f"unknown mirror axis: {axis!r}")


def mirror_solid(
    solid: SolidPolygon,
    *,
    axis: MirrorAxis,
    nx: int,
    ny: int,
    snap: Callable[[float, float], Point2] | None = None,
) -> SolidPolygon:
    """
    Return a copy of a solid mirrored across a domain midplane.

    The function reverses the vertex order after the reflection, so the winding stays
    consistent for the extrusion. It copies the ``wall`` mapping shallowly. The new name
    is the source name, or ``solid``, with the suffix ``_mx`` or ``_my``, unless the
    name already ends with it.

    Args:
        solid: The solid to mirror.
        axis: The midplane to reflect across.
        nx: The cells along x.
        ny: The cells along y.
        snap: A function that moves each reflected vertex, such as
            ``CaseSketch.snap_point``. ``None`` keeps the vertices as reflected.

    Returns:
        The new solid.

    Raises:
        ValueError: If the solid has fewer than three vertices.
    """
    if len(solid.vertices) < 3:
        raise ValueError("solid needs at least 3 vertices to mirror")
    verts: list[Point2] = []
    for x, y in solid.vertices:
        mx, my = mirror_point(x, y, axis=axis, nx=nx, ny=ny)
        if snap is not None:
            mx, my = snap(mx, my)
        verts.append((float(mx), float(my)))
    verts.reverse()
    suffix = f"_m{axis.value}"
    base = (solid.name or "solid").rstrip()
    name = base if base.endswith(suffix) else f"{base}{suffix}"
    wall = dict(solid.wall) if solid.wall is not None else None
    return SolidPolygon(vertices=verts, name=name, wall=wall)


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        return base
    n = 2
    while f"{base}_{n}" in used:
        n += 1
    return f"{base}_{n}"


def boundary_conditions_dict(
    edges: dict[EdgeId, BCKind],
) -> dict[str, Any]:
    """
    Build the ``boundary_conditions`` mapping of the YAML from the edge kinds.

    An inlet or neuman edge becomes ``{axis: {low or high: {type: ...}}}``. A periodic
    edge adds its axis to the ``Periodic`` entry and has no face entry of its own.

    Args:
        edges: The boundary kind of each edge.

    Returns:
        The mapping.
    """
    from neurde.utils.layout import SPATIAL_AXIS_NAMES

    grouped: dict[str, list[tuple[int, int]]] = {
        BCKind.INLET.value: [],
        BCKind.NEUMAN.value: [],
        BCKind.PERIODIC.value: [],
    }
    periodic_axes: set[int] = set()
    for edge, kind in edges.items():
        dim, boundary = EDGE_AXIS_BOUNDARY[edge]
        if kind == BCKind.PERIODIC:
            periodic_axes.add(dim)
            continue
        grouped[kind.value].append((dim, boundary))

    side_names = ("low", "high")
    kind_to_type = {
        BCKind.INLET.value: "inlet",
        BCKind.NEUMAN.value: "neuman",
    }

    out: dict[str, Any] = {}
    for name, pairs in grouped.items():
        if name == BCKind.PERIODIC.value:
            continue
        if not pairs:
            continue
        face_type = kind_to_type.get(name)
        if face_type is None:
            continue
        for dim, boundary in pairs:
            axis = SPATIAL_AXIS_NAMES[dim]
            side = side_names[boundary]
            out.setdefault(axis, {})[side] = {"type": face_type}
    if periodic_axes:
        out["Periodic"] = {
            "axes": [SPATIAL_AXIS_NAMES[d] for d in sorted(periodic_axes)]
        }
    return out


@dataclass(frozen=True)
class SketchSnapshot:
    """
    An immutable copy of the editable fields of a sketch, for undo and redo.

    Args:
        nx: The cells along x.
        ny: The cells along y.
        edges: The ``(edge, kind)`` pairs, sorted by the name of the edge.
        solids: Copies of the solids. They share no list or mapping with the sketch.
        extrude_height: The height of the GLB prisms along z.
    """

    nx: int
    ny: int
    edges: tuple[tuple[EdgeId, BCKind], ...]
    solids: tuple[SolidPolygon, ...]
    extrude_height: float


def snapshot_sketch(sketch: CaseSketch) -> SketchSnapshot:
    """
    Copy the editable state of a sketch.

    The snapshot holds the grid, the edge kinds, the solids and ``extrude_height``.

    Args:
        sketch: The sketch to copy.

    Returns:
        The snapshot.
    """
    solids = tuple(
        SolidPolygon(
            vertices=list(s.vertices),
            name=s.name,
            wall=dict(s.wall) if s.wall is not None else None,
        )
        for s in sketch.solids
    )
    edges = tuple(sorted(sketch.edges.items(), key=lambda kv: kv[0].value))
    return SketchSnapshot(
        nx=int(sketch.nx),
        ny=int(sketch.ny),
        edges=edges,
        solids=solids,
        extrude_height=sketch.extrude_height,
    )


def restore_sketch(sketch: CaseSketch, snap: SketchSnapshot) -> None:
    """
    Overwrite the editable state of a sketch from a snapshot.

    The sketch gets new solid objects, so the snapshot stays valid.

    Args:
        sketch: The sketch to change.
        snap: The snapshot to restore.
    """
    sketch.nx = int(snap.nx)
    sketch.ny = int(snap.ny)
    sketch.edges = {edge: kind for edge, kind in snap.edges}
    sketch.solids = [
        SolidPolygon(
            vertices=list(s.vertices),
            name=s.name,
            wall=dict(s.wall) if s.wall is not None else None,
        )
        for s in snap.solids
    ]
    sketch.extrude_height = snap.extrude_height


class SketchHistory:
    """
    A snapshot stack for undo and redo of a :class:`CaseSketch`.

    Args:
        max_depth: The most snapshots that the undo stack keeps. The oldest one is
            dropped beyond it.
    """

    def __init__(self, *, max_depth: int = 100) -> None:
        self.max_depth = int(max_depth)
        self._undo: list[SketchSnapshot] = []
        self._redo: list[SketchSnapshot] = []

    @property
    def can_undo(self) -> bool:
        """Whether the undo stack holds a snapshot."""
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """Whether the redo stack holds a snapshot."""
        return bool(self._redo)

    def clear(self) -> None:
        """Drop every snapshot of both stacks."""
        self._undo.clear()
        self._redo.clear()

    def push(self, sketch: CaseSketch) -> None:
        """
        Record the state of the sketch before an edit and clear the redo stack.

        Args:
            sketch: The sketch to record.
        """
        self.record(snapshot_sketch(sketch))

    def record(self, snapshot: SketchSnapshot) -> None:
        """
        Record a state of the sketch from before an edit and clear the redo stack.

        Use it when the snapshot must come before an edit that can fail, so that a failed
        edit leaves the history as it was.

        Args:
            snapshot: The state to record, as :func:`snapshot_sketch` returns it.
        """
        self._undo.append(snapshot)
        if len(self._undo) > self.max_depth:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self, sketch: CaseSketch) -> bool:
        """
        Restore the previous snapshot into the sketch.

        The current state goes onto the redo stack.

        Args:
            sketch: The sketch to restore.

        Returns:
            True if there was a snapshot to restore, and False otherwise.
        """
        if not self._undo:
            return False
        self._redo.append(snapshot_sketch(sketch))
        restore_sketch(sketch, self._undo.pop())
        return True

    def redo(self, sketch: CaseSketch) -> bool:
        """
        Restore the next snapshot of the redo stack into the sketch.

        The current state goes onto the undo stack.

        Args:
            sketch: The sketch to restore.

        Returns:
            True if there was a snapshot to restore, and False otherwise.
        """
        if not self._redo:
            return False
        self._undo.append(snapshot_sketch(sketch))
        restore_sketch(sketch, self._redo.pop())
        return True
