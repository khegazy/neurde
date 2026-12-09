# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The solid geometries of a case's obstacles.

The volumetric geometries are ``Cylinder``, ``Sphere``, ``Box``, ``Airfoil``, ``Mesh`` and
``Mask``.
The thin ``RigidWall`` has no interior cells.

The loader, the runtime control, the IO metadata and every solver family import these
classes. A geometry owns the mask and a wall policy (``boundary_spec``) and nothing of
the boundary physics. The physics is each solver family's. The lattice has its link
walls (:class:`~neurde.solver.lbm.boundaries.walls.manager.WallManager`), the
The finite-volume solver has its ghost walls, and the immersed boundary is in
:mod:`neurde.ibm`. The wall policy is a
:class:`~neurde.config.common.walls.WallConditionConfig`.

A geometry is built on the cell index grid. Its constructor takes cells, and a cell
``j`` is at coordinate ``j``, its centre. A case authors an obstacle in its own length
units. There, a position is a distance from the corner of the box. Cell ``j`` is centred
at ``j + 1/2`` cells. :meth:`BaseObstacle.in_cells` measures in cells the arguments that
a class declares as lengths. The loader calls it once, where it loads the obstacles. It
also puts a position on the cell index grid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, override

import numpy as np
import torch
from matplotlib.path import Path as PolygonPath

from neurde.config.common.walls import WallConditionConfig
from neurde.context.numeric import Numeric
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.obstacles.crossing import (
    HALFWAY,
    ball_crossing,
    extrusion_fractions,
    halfway_where_none,
    polygon_crossing,
)
from neurde.obstacles.mesh_assets import (
    file_sha256,
    load_mesh_geometry,
    resolve_mesh_path,
)
from neurde.obstacles.naca import AirfoilSection, parse_designation
from neurde.utils.layout import component_axis_index
from neurde.utils.tensor import tensor_to_numpy

if TYPE_CHECKING:
    import trimesh

    from neurde.runtime.distributed.layout import DomainDecomposition


POSITION_DECIMALS = 9
"""
The decimals of a cell that a position converted from lengths keeps.

See :meth:`BaseObstacle.in_cells`.
"""

CENTRE_TIE_BIAS = 1e-6
"""
The shift, in cells, of a cell centre before a mesh is asked if it holds it.

A centre on a face of the mesh is a tie. The shift breaks it the same way on every
axis: the face on the low side holds the centre and the face on the high side does
not. See :meth:`Mesh.create_mask`.
"""


class BaseObstacle:
    """
    A solid geometry: its mask, its wall policy and the numeric context of the run.

    A subclass sets ``mask`` in ``create_mask``. The constructor keeps each argument as
    an attribute of the same name.

    Args:
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        control_id: The name that a runtime control uses for the obstacle. ``None``
            leaves it unset.
        name: The name of the obstacle. ``None`` leaves it unset.

    Attributes:
        mask: The solid cells, on the grid that this obstacle is built for.
        length_params: The constructor arguments that are lengths, authored in the
            case's length units.
        position_params: The lengths that are positions, where something is and not how
            large it is. A position is authored from the corner of the box and built
            from the centre of the first cell, half a cell on.
        index_params: The constructor arguments that are cell indices: lengths, rounded
            to a whole cell.
        continuum_ibm: Whether a case can author the obstacle with ``continuum_ibm``
            enforcement. The obstacle then has a surface-marker rule
            (``neurde.ibm.markers.markers_for_geometry``).
        provenance: Where the geometry came from: the file that a mesh was loaded from
            and its hash. Empty for an obstacle built from parameters.
    """

    boundary_spec: WallConditionConfig
    numeric: Numeric
    spatial_grid: tuple[int, ...]
    control_id: str | None
    name: str | None
    mask: torch.Tensor
    length_params: ClassVar[frozenset[str]] = frozenset()
    position_params: ClassVar[frozenset[str]] = frozenset()
    index_params: ClassVar[frozenset[str]] = frozenset()
    continuum_ibm: ClassVar[bool] = False
    provenance: dict[str, Any]

    def __init__(
        self,
        *,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        control_id: str | None = None,
        name: str | None = None,
    ) -> None:
        self.spatial_grid = tuple(spatial_grid)
        self.numeric = numeric
        self.boundary_spec = boundary_spec
        self.control_id = control_id
        self.name = name
        self.provenance = {}

    @classmethod
    def in_cells(cls, params: Mapping[str, Any], cell_size: float) -> dict[str, Any]:
        """
        Convert the lengths in *params* to cells.

        An extent converts as ``length / cell_size``. A position is a distance from the
        corner of the box. On the cell index grid, where cell ``j`` is at ``j``, it is
        that distance less half a cell. An index is rounded to the nearest cell. So a
        corner written as a length cannot land one cell short through
        ``0.3 / 0.1 == 2.9999999999999996``. A position is held to a billionth of a cell
        for the same reason. The middle of cell 100 is ``100.5 * dx``. Taking half a
        cell back off ``(100.5 * dx) / dx`` must give 100, with no rounding error on
        either side of it. A mask edge on a cell centre would otherwise fall the other
        way.

        Args:
            params: The constructor arguments of the obstacle, by name. Lengths are in
                the case's length units.
            cell_size: The length of one cell, in the case's length units.

        Returns:
            A copy of *params*. Each length, position and index that is set is in cells.
            A sequence converts element by element.
        """
        out = dict(params)
        for name in cls.length_params | cls.index_params:
            value = out.get(name)
            if value is None:
                continue
            if name in cls.index_params:

                def to_cells(x: float) -> float:
                    return round(x / cell_size)

            elif name in cls.position_params:

                def to_cells(x: float) -> float:
                    return round(x / cell_size - 0.5, POSITION_DECIMALS)

            else:

                def to_cells(x: float) -> float:
                    return x / cell_size

            out[name] = (
                [to_cells(v) for v in value]
                if isinstance(value, Sequence)
                else to_cells(value)
            )
        return out

    def rotation_center(self) -> torch.Tensor:
        """
        Return the point that ω×r is measured from, in cells.

        Returns:
            The point, shape ``(D,)``.

        Raises:
            TypeError: If the obstacle cannot spin.
        """  # noqa: DOC202
        raise TypeError(
            f"angular_velocity / blanked ω×r unsupported for geometry "
            f"{type(self).__name__}"
        )

    @property
    def characteristic_radius(self) -> float:
        """
        Half the larger in-plane extent of the solid mask, in cells.

        The in-plane extent is the extent of the bounding box in the first two axes. A
        shape with a length of its own, such as a cylinder, states that length instead.

        Returns:
            The radius, in cells.

        Raises:
            ValueError: If the mask has no solid cell.
        """
        if not bool(self.mask.any()):
            raise ValueError("Obstacle has no radius and an empty mask")
        solid = torch.nonzero(self.mask, as_tuple=False)
        extents = [
            float((solid[:, d].max() - solid[:, d].min() + 1).item())
            for d in range(min(2, solid.shape[1]))
        ]
        return 0.5 * max(extents)

    def interior_mask(self, shrink: float) -> torch.Tensor:
        """
        Return the solid cells that lie at least ``shrink`` cells inside the surface.

        The continuum IBM keeps a shell of cells under its surface markers. It forces and
        blanks only the cells deeper than that shell. A ``shrink`` of 0 or below returns
        the mask. An obstacle with an analytic surface moves the surface inward. The
        default erodes the mask: a cell stays if every cell within ``max(1, floor(shrink))``
        cells of it on each axis is solid.

        Args:
            shrink: The inward shift of the surface, in cells.

        Returns:
            A boolean mask on the grid of the obstacle.

        Raises:
            NotImplementedError: If the mask is not 2-D or 3-D.
        """
        if shrink <= 0.0:
            return self.mask
        if self.mask.ndim not in (2, 3):
            raise NotImplementedError(
                f"the interior of an obstacle supports 2D/3D masks, got ndim={self.mask.ndim}"
            )
        k = max(1, math.floor(shrink))
        pool = (
            torch.nn.functional.max_pool2d
            if self.mask.ndim == 2
            else torch.nn.functional.max_pool3d
        )
        outside = (~self.mask).to(dtype=self.numeric.dtype)
        dilated = pool(outside[None, None], kernel_size=2 * k + 1, stride=1, padding=k)
        return ~(dilated[0, 0] > 0.5)

    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """
        Return where each link meets the wall, for the interpolated bounce-back.

        A link runs from a fluid node along a lattice step. Its fraction is the distance
        from the node to the wall, over the length of the step. An obstacle with a wall
        to cut implements this. The solver clamps the fractions to the range that the
        scheme accepts.

        Args:
            nodes: The fluid nodes of the links, shape ``(n, D)``, in float64, in the cell
                coordinates of the grid that the mask is built on. Cell ``j`` is at ``j``.
            steps: The lattice step of each link, shape ``(n, D)``, in float64.

        Returns:
            The fractions, shape ``(n,)``, in float64, in ``(0, 1]``. A link that meets no
            surface gets ``0.5``.

        Raises:
            TypeError: If the obstacle has no wall to cut links.
        """  # noqa: DOC202
        raise TypeError(
            f"geometry='bouzidi' needs an obstacle that cuts links: "
            f"{type(self).__name__} does not"
        )

    def set_param(self, param: str, value: float, *, component: str | None) -> None:
        """
        Set one parametric field of the obstacle.

        A field is ``radius``, ``length`` or ``low.x``, for example. An obstacle takes
        the parameters it declares and refuses the rest. The caller rebuilds the mask
        afterwards (:meth:`apply_params`).

        Args:
            param: The name of the parameter.
            value: The new value, in cells.
            component: The axis name (``x``, ``y`` or ``z``) for a vector parameter.
                ``None`` for a scalar parameter.

        Raises:
            TypeError: If the obstacle does not support the parameter.
        """
        raise TypeError(f"{type(self).__name__} does not support params.{param}")

    def apply_params(self, params: Mapping[str, float]) -> None:
        """
        Set each parameter of *params*, then rebuild the mask.

        Args:
            params: The new values, in cells. A key is ``name`` or ``name.component``.
        """
        for key, value in params.items():
            param, _, component = key.partition(".")
            self.set_param(param, value, component=component or None)
        self.create_mask()

    def localize(self, domain: DomainDecomposition) -> bool:
        """
        Cut the obstacle to the brick of this rank in a decomposed grid.

        The obstacle was built on the global grid. It stays as it is when the grid is
        not decomposed, or when its mask is not of the global grid. The second case is
        an obstacle that is already local.

        Args:
            domain: The domain decomposition of the grid.

        Returns:
            ``True`` if the method cut the obstacle, ``False`` if it left it as it was.
        """
        if not domain.enabled or tuple(self.mask.shape) != tuple(domain.global_grid):
            return False
        self.mask = self.mask[domain.spatial_slice].contiguous()
        self.spatial_grid = tuple(domain.local_grid)
        return True

    def create_mask(self) -> None:
        """Build the solid mask on the grid of the obstacle."""
        raise NotImplementedError


def resolve_geometry_id(obstacles: Sequence[BaseObstacle], obstacle_id: str) -> int:
    """
    Find the index of the obstacle that a control names.

    A string of digits is an index. Any other id is matched with the ``control_id`` or
    the ``name`` of each obstacle, then with the name of its class.

    Args:
        obstacles: The obstacles of the case, in order.
        obstacle_id: The id that the control uses.

    Returns:
        The index of the obstacle in *obstacles*.

    Raises:
        KeyError: If there are no obstacles, if an index is out of range, or if no
            obstacle matches the id.
    """
    if not obstacles:
        raise KeyError("there are no obstacles to resolve an obstacle against")
    if obstacle_id.isdigit():
        index = int(obstacle_id)
        if index < 0 or index >= len(obstacles):
            raise KeyError(f"obstacle index {index} out of range")
        return index
    for index, obstacle in enumerate(obstacles):
        cid = obstacle.control_id or obstacle.name
        if cid is not None and cid == obstacle_id:
            return index
    for index, obstacle in enumerate(obstacles):
        if type(obstacle).__name__ == obstacle_id:
            return index
    raise KeyError(
        f"no obstacle matching {obstacle_id!r}; "
        "set geometry.control_id / name or use class name / index"
    )


def _scalar_param(param: str, component: str | None) -> None:
    """Refuse a component on a scalar parameter."""
    if component is not None:
        raise ValueError(f"params.{param} is scalar; do not append a component")


class PosedObstacle(BaseObstacle):
    """
    An obstacle with a center and a radius, which a motion track or a control can move.

    Attributes:
        center: Where the obstacle is, in cells, on the grid that it is built for. Cell
            ``j`` is at ``j``.
        radius: The radius, in cells.
    """

    center: torch.Tensor
    radius: float

    def rotation_center(self) -> torch.Tensor:
        """
        Return the center of the obstacle.

        The center is the point that ω×r is measured from.

        Returns:
            The center, shape ``(D,)``, in cells, in the precision of the run.
        """
        return self.center.to(
            device=self.numeric.device, dtype=self.numeric.dtype
        ).reshape(-1)

    def move_to(self, center: torch.Tensor) -> None:
        """
        Put the obstacle at *center* and rebuild its mask.

        Args:
            center: The new center, in cells, shape ``(D,)``.
        """
        self.center = center
        self.create_mask()

    @override
    def localize(self, domain: DomainDecomposition) -> bool:
        """Cut the obstacle, then move its center to the local frame of the rank."""
        if not super().localize(domain):
            return False
        self.center = self.center - self.center.new_tensor(
            domain.global_start[: self.center.numel()]
        )
        return True

    def set_param(self, param: str, value: float, *, component: str | None) -> None:
        """
        Set ``radius`` of the obstacle.

        Any other parameter goes to the base class. A component on ``radius`` raises a
        ``ValueError``.

        Args:
            param: The name of the parameter.
            value: The new value, in cells.
            component: The axis name for a vector parameter. ``radius`` takes none.
        """
        if param != "radius":
            super().set_param(param, value, component=component)
            return
        _scalar_param(param, component)
        self.radius = value


class Cylinder(PosedObstacle):
    """
    A disk or a finite cylinder, as a solid mask in the cell-center convention.

    ``length`` is always a float. A finite value gives a 3D cylinder of that axial
    extent. ``math.inf``, the default, gives an unbounded extrusion. This is a 2D disk
    on a 2D grid, or an infinite cylinder along z on a 3D grid.

    Args:
        center: The center, in cells, one value per axis.
        radius: The radius, in cells.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        length: The axial extent along z, in cells. ``math.inf`` means unbounded.
        control_id: The name that a runtime control uses for the obstacle.
        name: The name of the obstacle.

    Raises:
        ValueError: If the center has the wrong dimension, a 2D cylinder has a finite
            length, or a 3D one has an infinite length.

    Attributes:
        length: The axial extent along z, in cells.
    """

    length: float
    length_params = frozenset({"center", "radius", "length"})
    position_params = frozenset({"center"})
    continuum_ibm = True

    def __init__(
        self,
        center: Sequence[float] | torch.Tensor,
        radius: float,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        length: float = math.inf,
        *,
        control_id: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=boundary_spec,
            control_id=control_id,
            name=name,
        )
        self.center = self.numeric.tensor(center)
        self.radius = radius
        self.length = length

        n_center = self.center.numel()
        n_grid = len(self.spatial_grid)
        if n_center != n_grid:
            raise ValueError(
                f"Cylinder center dim {n_center} must match spatial_grid dim {n_grid}"
            )
        if n_grid == 2 and math.isfinite(self.length):
            raise ValueError(
                f"2D cylinder (spatial_grid={self.spatial_grid}) cannot take a "
                f"finite length={self.length}; omit length or pass math.inf"
            )
        if n_grid == 3 and not math.isfinite(self.length):
            raise ValueError(
                "3D cylinder requires a finite length along the extrusion axis"
            )

        self.create_mask()

    @property
    @override
    def characteristic_radius(self) -> float:
        """The radius of the disk, in cells."""
        return self.radius

    @override
    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Cut the links at the wall of the disk, and at the end caps of a cylinder."""
        disk = self.center.to(nodes)[:2]
        window = (
            (self.center[2].item(), self.length / 2) if nodes.shape[1] == 3 else None
        )
        return extrusion_fractions(
            ball_crossing(nodes, steps, disk, self.radius, window),
            nodes,
            steps,
            lambda xy: torch.linalg.norm(xy - disk, dim=-1) <= self.radius,
            window,
        )

    def create_mask(self) -> None:
        """Build the mask of the disk or the finite cylinder."""
        self.mask = self.interior_mask(0.0)

    @override
    def interior_mask(self, shrink: float) -> torch.Tensor:
        """Keep the cells inside the disk or cylinder shrunk by *shrink*."""
        idxs_inp = [self.numeric.arange(size) for size in self.spatial_grid]
        indices = torch.meshgrid(*idxs_inp, indexing="ij")
        azimuthal_plane = torch.stack(indices[:2], dim=-1)
        center_dist = torch.sqrt(
            torch.sum((azimuthal_plane - self.center[:2]) ** 2, dim=-1)
        )
        mask = center_dist <= self.radius - shrink
        if math.isfinite(self.length):
            half = self.length / 2 - shrink
            mask = mask & ((indices[2] - self.center[2]).abs() <= half)
        return mask

    def set_param(self, param: str, value: float, *, component: str | None) -> None:
        """
        Set ``length`` of the cylinder.

        Any other parameter goes to the base class. A component on ``length`` raises a
        ``ValueError``.

        Args:
            param: The name of the parameter.
            value: The new value, in cells.
            component: The axis name for a vector parameter. ``length`` takes none.
        """
        if param != "length":
            super().set_param(param, value, component=component)
            return
        _scalar_param(param, component)
        self.length = value


class Sphere(PosedObstacle):
    """
    A ball as a solid mask in the cell-center convention, for 3D grids only.

    Use :class:`Cylinder` for 2D disks. A sphere supports ``enforcement: link_wall``
    (analytic Bouzidi ``q``) and ``enforcement: continuum_ibm`` (surface markers).

    Args:
        center: The center, in cells, three values.
        radius: The radius, in cells. Must be positive.
        spatial_grid: The cell counts ``[nx, ny, nz]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        control_id: The name that a runtime control uses for the obstacle.
        name: The name of the obstacle.

    Raises:
        ValueError: If the grid is not 3D, if the center does not have three values, or
            if the radius is not positive.
    """

    length_params = frozenset({"center", "radius"})
    position_params = frozenset({"center"})
    continuum_ibm = True

    def __init__(
        self,
        center: Sequence[float] | torch.Tensor,
        radius: float,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        *,
        control_id: str | None = None,
        name: str | None = None,
    ) -> None:
        wall = boundary_spec
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=wall,
            control_id=control_id,
            name=name,
        )
        if len(self.spatial_grid) != 3:
            raise ValueError(
                "Sphere requires a 3D spatial_grid; use Cylinder for 2D disks "
                f"(got spatial_grid={self.spatial_grid})"
            )
        self.center = self.numeric.tensor(center)
        if self.center.numel() != 3:
            raise ValueError(f"Sphere center must have length 3, got {center!r}")
        self.radius = radius
        if self.radius <= 0.0:
            raise ValueError(f"Sphere radius must be positive, got {self.radius}")
        self.create_mask()

    @override
    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Cut the links at the wall of the sphere."""
        return halfway_where_none(
            ball_crossing(nodes, steps, self.center.to(nodes), self.radius)
        )

    def create_mask(self) -> None:
        """Build the mask of the cells within the radius of the center."""
        self.mask = self.interior_mask(0.0)

    @override
    def interior_mask(self, shrink: float) -> torch.Tensor:
        """Keep the cells within ``radius - shrink`` of the center."""
        radius = self.radius - shrink
        if radius <= 0.0:
            return torch.zeros(
                self.spatial_grid, dtype=torch.bool, device=self.numeric.device
            )
        idxs = [self.numeric.arange(size) for size in self.spatial_grid]
        grids = torch.meshgrid(*idxs, indexing="ij")
        dist2 = (grids[0] - self.center[0]) ** 2
        for d in range(1, 3):
            dist2 = dist2 + (grids[d] - self.center[d]) ** 2
        return dist2 <= radius * radius


class Box(BaseObstacle):
    """
    An axis-aligned solid box with inclusive lattice index bounds.

    ``low`` and ``high`` are per-axis integer corners, at cell centers. They suit flat
    cavity walls and runtime parametric faces (``geometry.*.params.low|high``).

    Args:
        low: The lower corner, one cell index per axis, inclusive. The class keeps it as
            an ``int64`` tensor of shape ``(D,)``.
        high: The upper corner, one cell index per axis, inclusive. The class keeps it
            as an ``int64`` tensor of shape ``(D,)``. It is not below ``low`` on any
            axis.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        control_id: The name that a runtime control uses for the obstacle.
        name: The name of the obstacle.

    Raises:
        ValueError: If ``low`` or ``high`` does not have one value per axis, or if
            ``high`` is below ``low`` on an axis.
    """

    low: torch.Tensor
    high: torch.Tensor
    index_params = frozenset({"low", "high"})
    continuum_ibm = True

    def __init__(
        self,
        low: Sequence[int],
        high: Sequence[int],
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        *,
        control_id: str | None = None,
        name: str | None = None,
    ) -> None:
        wall = boundary_spec
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=wall,
            control_id=control_id,
            name=name,
        )
        low_t = torch.as_tensor(low, dtype=torch.int64, device=numeric.device).reshape(
            -1
        )
        high_t = torch.as_tensor(
            high, dtype=torch.int64, device=numeric.device
        ).reshape(-1)
        ndim = len(self.spatial_grid)
        if low_t.numel() != ndim or high_t.numel() != ndim:
            raise ValueError(
                f"Box low/high must have length {ndim}; got low={low!r}, high={high!r}"
            )
        if bool((high_t < low_t).any()):
            raise ValueError(f"Box requires high >= low on every axis; {low=} {high=}")
        self.low = low_t
        self.high = high_t
        self.create_mask()

    @override
    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Put the wall halfway along every link: a face lies between two cells."""
        return torch.full_like(nodes[:, 0], HALFWAY)

    def create_mask(self) -> None:
        """Build the mask of the cells between ``low`` and ``high``, inclusive."""
        self.mask = self.interior_mask(0.0)

    @override
    def interior_mask(self, shrink: float) -> torch.Tensor:
        """Move every face inward by ``shrink`` cells."""
        idxs = [self.numeric.arange(size) for size in self.spatial_grid]
        grids = torch.meshgrid(*idxs, indexing="ij")
        mask = torch.ones(
            self.spatial_grid, dtype=torch.bool, device=self.numeric.device
        )
        for ax, g in enumerate(grids):
            mask = (
                mask
                & (g >= self.low[ax].to(g) + shrink)
                & (g <= self.high[ax].to(g) - shrink)
            )
        return mask

    def rotation_center(self) -> torch.Tensor:
        """
        Return the middle of the box.

        The middle is the point that ω×r is measured from.

        Returns:
            The middle between ``low`` and ``high``, shape ``(D,)``, in cells.
        """
        numeric = self.numeric
        return 0.5 * (
            self.low.to(device=numeric.device, dtype=numeric.dtype)
            + self.high.to(device=numeric.device, dtype=numeric.dtype)
        )

    def set_param(self, param: str, value: float, *, component: str | None) -> None:
        """
        Set one axis of ``low`` or ``high``.

        The value is rounded to a whole cell. Any other parameter goes to the base
        class.

        Args:
            param: The name of the parameter, ``low`` or ``high``.
            value: The new value, in cells.
            component: The axis name (``x``, ``y`` or ``z``) of the corner value to set.

        Raises:
            ValueError: If ``low`` or ``high`` comes without a component.
        """
        if param not in ("low", "high"):
            super().set_param(param, value, component=component)
            return
        if component is None:
            raise ValueError(
                f"params.{param} requires a component "
                f"(e.g. geometry.<id>.params.{param}.x)"
            )
        low, high = self.low.clone(), self.high.clone()
        (low if param == "low" else high)[component_axis_index(component)] = round(
            value
        )
        self.low, self.high = low, high


class Airfoil(BaseObstacle):
    """
    A NACA airfoil, as a solid mask of the section's polygon.

    The section is analytic (:func:`~neurde.obstacles.naca.parse_designation`). The class
    scales it to ``chord`` cells, pitches it, places it and keeps the cells whose centres
    lie inside the outline. The outline lies in the first two axes. A 3-D grid takes the
    section as an extrusion along the third axis.

    Pitching turns the section by ``angle_of_attack_deg`` about the point ``pitch_pivot``
    chords behind the leading edge. A positive angle is nose up, for a flow that goes
    along +x. The leading edge is at ``leading_edge`` before the section pitches.

    A column or a row of the section with fewer than ``min_section_cells`` solid cells is
    cleared. The clearing removes a trailing-edge sliver that is one cell thick. It runs
    on the columns along the first axis, then on the rows along the second axis.

    Args:
        naca: The designation, such as ``"0012"``, ``"2412"``, ``"23012"`` or
            ``"0012-64"``. It is a string, because a YAML number drops the leading zeros.
        chord: The chord, in cells.
        leading_edge: The position of the leading edge before pitching, in cells, one
            value per axis.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The outline is computed in float64,
            so that the mask does not depend on the precision of the run.
        boundary_spec: The wall policy of the obstacle.
        angle_of_attack_deg: The pitch, in degrees.
        pitch_pivot: The pivot of the pitch, as a fraction of the chord behind the
            leading edge.
        span: The extent along the third axis, in cells. ``math.inf`` fills the axis. A
            finite value is centred on the third value of ``leading_edge``. A 2-D grid
            ignores it.
        closed_trailing_edge: If true, the half thickness is zero at the trailing edge.
        points: The number of outline stations on each surface.
        min_section_cells: The smallest number of solid cells in a column or a row.
        thickness: The thickness ratio, as a fraction of the chord. It replaces the
            thickness digits of ``naca``, so a design can change the thickness by any
            amount. ``None`` keeps the digits.
        control_id: The name that a runtime control uses for the obstacle.
        name: The name of the obstacle.

    Raises:
        TypeError: If ``naca`` is not a string.
        ValueError: If the designation is not valid, the chord, the span or the
            thickness is not positive, ``leading_edge`` has not one value per axis, the
            grid has fewer than two axes, or the section misses the grid.
    """

    length_params = frozenset({"chord", "leading_edge", "span"})
    position_params = frozenset({"leading_edge"})

    def __init__(
        self,
        naca: str,
        chord: float,
        leading_edge: Sequence[float],
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        angle_of_attack_deg: float = 0.0,
        pitch_pivot: float = 0.25,
        span: float = math.inf,
        closed_trailing_edge: bool = False,
        points: int = 1200,
        min_section_cells: int = 2,
        thickness: float | None = None,
        *,
        control_id: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=boundary_spec,
            control_id=control_id,
            name=name,
        )
        if not isinstance(naca, str):
            raise TypeError(
                f"Airfoil naca must be a string such as '0012', got {naca!r}: "
                "quote the designation in YAML"
            )
        if not 2 <= len(self.spatial_grid) <= 3:
            raise ValueError(
                f"Airfoil needs a 2-D or 3-D grid, got spatial_grid={self.spatial_grid}"
            )
        if len(leading_edge) != len(self.spatial_grid):
            raise ValueError(
                f"Airfoil leading_edge {list(leading_edge)} must have one value for "
                f"each axis of spatial_grid={self.spatial_grid}"
            )
        if not math.isfinite(chord) or chord <= 0.0:
            raise ValueError(f"Airfoil chord must be positive, got {chord}")
        if span <= 0.0:
            raise ValueError(f"Airfoil span must be positive, got {span}")
        if min_section_cells < 1:
            raise ValueError(
                f"Airfoil min_section_cells must be at least 1, got {min_section_cells}"
            )
        self.naca = naca
        self.chord = chord
        self.leading_edge = tuple(leading_edge)
        self.angle_of_attack_deg = angle_of_attack_deg
        self.pitch_pivot = pitch_pivot
        self.span = span
        self.closed_trailing_edge = closed_trailing_edge
        self.points = points
        self.min_section_cells = min_section_cells
        # Parsing here refuses a bad designation at construction.
        self.thickness = thickness
        self.section = self.build_section()
        self.global_grid = tuple(self.spatial_grid)
        self.lattice_origin: tuple[int, ...] = (0,) * len(self.spatial_grid)
        self.create_mask()

    @property
    @override
    def characteristic_radius(self) -> float:
        """Half the chord, in cells, so that twice the radius is the chord."""
        return 0.5 * self.chord

    def build_section(self) -> AirfoilSection:
        """
        Build the section of the designation, with the thickness ratio of ``thickness``.

        Returns:
            The section of ``naca``. Its thickness distribution has the ratio
            ``thickness`` when that is set, and the ratio of the digits otherwise.
        """
        return parse_designation(
            self.naca,
            closed_trailing_edge=self.closed_trailing_edge,
            thickness=self.thickness,
        )

    @override
    def set_param(self, param: str, value: float, *, component: str | None) -> None:
        """
        Set one parametric field of the airfoil.

        The fields are ``chord``, ``thickness``, ``angle_of_attack_deg``, ``pitch_pivot``,
        ``span`` and ``leading_edge``.

        ``leading_edge`` takes one axis as its component. The others are scalar. Any
        other parameter goes to the base class.

        Args:
            param: The name of the parameter.
            value: The new value. ``chord``, ``span`` and ``leading_edge`` are in cells,
                ``angle_of_attack_deg`` is in degrees and ``pitch_pivot`` is a fraction
                of the chord.
            component: The axis name (``x``, ``y`` or ``z``) of a ``leading_edge`` value.
                A scalar parameter takes none.

        Raises:
            ValueError: If ``leading_edge`` has no component, a scalar parameter has
                one, a ``chord`` or a ``span`` is not positive, or the ``thickness`` is
                not in (0, 1].
        """
        if param == "leading_edge":
            if component is None:
                raise ValueError(
                    "params.leading_edge requires a component "
                    "(e.g. geometry.<id>.params.leading_edge.y)"
                )
            edge = list(self.leading_edge)
            edge[component_axis_index(component)] = value
            self.leading_edge = tuple(edge)
        elif param == "thickness":
            _scalar_param(param, component)
            self.thickness = value
            self.section = self.build_section()
        elif param in ("chord", "angle_of_attack_deg", "pitch_pivot", "span"):
            _scalar_param(param, component)
            if param in ("chord", "span") and not value > 0.0:
                raise ValueError(f"Airfoil {param} must be positive, got {value}")
            setattr(self, param, value)
        else:
            super().set_param(param, value, component=component)

    def outline(self) -> np.ndarray:
        """
        Return the outline of the pitched section, in cells.

        Returns:
            The vertices, shape ``(2 * points - 1, 2)``, in float64, in the cell
            coordinates of the global grid. Column 0 is along the first axis and column 1
            along the second.
        """
        unit = self.section.polygon(
            self.points, dtype=torch.float64, device=torch.device("cpu")
        ).numpy()
        pivot = self.pitch_pivot * self.chord
        along = unit[:, 0] * self.chord - pivot
        across = unit[:, 1] * self.chord
        angle = math.radians(self.angle_of_attack_deg)
        cosine, sine = math.cos(angle), math.sin(angle)
        return np.column_stack(
            [
                self.leading_edge[0] + pivot + cosine * along + sine * across,
                self.leading_edge[1] - sine * along + cosine * across,
            ]
        )

    @override
    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """
        Cut the links at the outline of the section and at the end caps of a span.

        Args:
            nodes: The fluid nodes of the links, shape ``(n, D)``, in the cell
                coordinates of the grid that the mask is built on.
            steps: The lattice step of each link, shape ``(n, D)``.

        Returns:
            The fractions, shape ``(n,)``, in ``(0, 1]``. A link that meets no surface
            gets ``0.5``.
        """
        nodes = nodes + nodes.new_tensor(self.lattice_origin)
        outline = self.outline()
        polygon = PolygonPath(outline)
        window = (
            (self.leading_edge[2], self.span / 2)
            if nodes.shape[1] == 3 and math.isfinite(self.span)
            else None
        )
        return extrusion_fractions(
            polygon_crossing(nodes, steps, nodes.new_tensor(outline), window),
            nodes,
            steps,
            lambda xy: torch.as_tensor(
                polygon.contains_points(tensor_to_numpy(xy)), device=xy.device
            ),
            window,
        )

    def create_mask(self) -> None:
        """
        Build the mask of the cells whose centres lie inside the outline.

        The mask is built on the global grid, so that the cleanup of thin columns sees
        whole columns, and then cut to the brick of the rank.

        Raises:
            ValueError: If the section has no cell on the global grid.
        """
        outline = self.outline()
        nx, ny = self.global_grid[:2]
        low = np.maximum(np.floor(outline.min(axis=0)).astype(int) - 1, 0)
        high = np.minimum(
            np.ceil(outline.max(axis=0)).astype(int) + 1, [nx - 1, ny - 1]
        )
        section = np.zeros((nx, ny), dtype=bool)
        if (low <= high).all():
            gx, gy = np.meshgrid(
                np.arange(low[0], high[0] + 1),
                np.arange(low[1], high[1] + 1),
                indexing="ij",
            )
            inside = PolygonPath(outline).contains_points(
                np.column_stack([gx.ravel(), gy.ravel()])
            )
            section[low[0] : high[0] + 1, low[1] : high[1] + 1] = inside.reshape(
                gx.shape
            )
        section[section.sum(axis=1) < self.min_section_cells, :] = False
        section[:, section.sum(axis=0) < self.min_section_cells] = False
        if not section.any():
            raise ValueError(
                f"Airfoil {self.naca} has no solid cell on the grid {self.global_grid}. "
                f"The leading edge is at {list(self.leading_edge)} cells. The chord is "
                f"{self.chord} cells. A section keeps a column or a row only if it has "
                f"{self.min_section_cells} solid cells, so a thin section needs a longer "
                "chord."
            )
        mask = section
        if len(self.global_grid) == 3:
            z = np.arange(self.global_grid[2])
            within = np.abs(z - self.leading_edge[2]) <= self.span / 2
            mask = section[:, :, None] & within[None, None, :]
        brick = tuple(
            slice(start, start + count)
            for start, count in zip(self.lattice_origin, self.spatial_grid, strict=True)
        )
        self.mask = torch.as_tensor(
            mask[brick], dtype=torch.bool, device=self.numeric.device
        )

    @override
    def localize(self, domain: DomainDecomposition) -> bool:
        """
        Cut the obstacle to the brick of this rank in a decomposed grid.

        The outline stays in the coordinates of the global grid, and ``lattice_origin``
        is the index of the first cell of the brick. A later change of a parameter then
        rebuilds the global mask and cuts it again.

        Args:
            domain: The domain decomposition of the grid.

        Returns:
            ``True`` if the method cut the obstacle, ``False`` if it left it as it was.
        """
        if not domain.enabled or tuple(self.mask.shape) != tuple(domain.global_grid):
            return False
        self.lattice_origin = tuple(domain.global_start)
        self.spatial_grid = tuple(domain.local_grid)
        self.create_mask()
        return True


class RigidWall(BaseObstacle):
    """
    A zero-thickness wall between nodes ``position - 1`` and ``position``.

    The config loaders give it the wall policy link halfway bounce-back by default
    (``boundary_spec.type = link_bounce_back``).

    Args:
        axis: The axis normal to the wall.
        position: The index of the first cell layer beyond the wall along ``axis``.
        start: The first cell of the wall along the other axis.
        end: The end of the wall along the other axis, exclusive.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
    """

    axis: int
    position: int
    start: int
    end: int
    index_params = frozenset({"position", "start", "end"})

    def __init__(
        self,
        axis: int,
        position: int,
        start: int,
        end: int,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
    ) -> None:
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=boundary_spec,
        )
        self.axis = axis
        self.position = position
        self.start = start
        self.end = end
        self.create_mask()

    def create_mask(self) -> None:
        """Set an empty mask, because a thin wall has no interior nodes."""
        self.mask = torch.zeros(
            self.spatial_grid, dtype=torch.bool, device=self.numeric.device
        )


class Mesh(BaseObstacle):
    """
    A stationary triangle mesh, voxelized onto the lattice with Trimesh.

    Prefer GLB or GLTF assets, the interchange format that Trimesh recommends. STL and
    OBJ files also work when they are watertight. The voxel pitch is one lattice cell.
    For 2D grids, the filled voxels are OR-collapsed along Z.

    The constructor takes ``scale`` and ``translate`` in cells. A Mesh obstacle of a case
    states them as lengths in the case's units, and :meth:`BaseObstacle.in_cells`
    divides them by the cell size, as for :class:`Cylinder`. An alarm region of the
    runtime control states them the same way and calls :meth:`BaseObstacle.in_cells`
    before it builds the mask.

    For a scene with several obstacles, set ``node`` to a named geometry and place it
    with ``translate``. The YAML owns the placement, and the file can keep local
    coordinates.

    Args:
        path: The mesh file. A relative path is tried under *exp_dir*, then under the
            working directory.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the grid that the mask is
            built on.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        translate: The shift applied last, in cells, one value per axis.
        scale: The length of one asset unit, in cells. One value, or one per axis.
        rotate_deg: The Euler angles about x, y and z, in degrees.
        invert: If true, the solid is the complement of the voxelized mesh.
        node: The name of a frame or a geometry in a multi-geometry scene. ``None``
            takes the whole scene.
        exp_dir: The directory under which a relative *path* is tried first.

    Attributes:
        surface_mesh: The transformed mesh that ``create_mask`` voxelized, ``None``
            before.
        lattice_origin: The index in the global grid of the first cell of the local
            grid. It is zero on every axis until `localize` cuts the mask.
    """

    surface_mesh: trimesh.Trimesh | None = None
    lattice_origin: tuple[int, ...] | None = None
    length_params = frozenset({"translate", "scale"})
    continuum_ibm = True

    @override
    def localize(self, domain: DomainDecomposition) -> bool:
        """Cut the obstacle, then record the lattice origin of the rank."""
        if not super().localize(domain):
            return False
        self.lattice_origin = tuple(domain.global_start)
        return True

    def __init__(
        self,
        path: str,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        translate: Sequence[float] = (0.0, 0.0, 0.0),
        scale: float | Sequence[float] = 1.0,
        rotate_deg: Sequence[float] = (0.0, 0.0, 0.0),
        invert: bool = False,
        node: str | None = None,
        exp_dir: str | Path | None = None,
    ) -> None:
        super().__init__(
            spatial_grid=spatial_grid,
            numeric=numeric,
            boundary_spec=boundary_spec,
        )
        self.path = path
        self.node = None if node is None else node
        self.translate = list(translate)
        self.scale = scale
        self.rotate_deg = list(rotate_deg)
        self.invert = invert
        self.exp_dir = exp_dir
        self.provenance = {}
        self.create_mask()

    def rotation_center(self) -> torch.Tensor:
        """
        Return the centre of mass of the solid cells.

        The centre of mass is the point that ω×r is measured from.

        Returns:
            The centre of mass, shape ``(D,)``, in cells.

        Raises:
            ValueError: If the solid mask is empty.
        """
        cells = torch.nonzero(self.mask, as_tuple=False)
        if cells.numel() == 0:
            raise ValueError("Mesh blanked rotation needs a nonempty solid mask")
        return cells.to(device=self.numeric.device, dtype=self.numeric.dtype).mean(
            dim=0
        )

    @staticmethod
    def _cells_with_centre_inside(mesh: trimesh.Trimesh) -> np.ndarray:
        """
        Find the cells of a 3D lattice whose centre is inside a watertight mesh.

        Trimesh voxelizes at a pitch of one cell with voxel centres on whole numbers,
        which are the cell centres of the frame of the mesh. The voxelization marks the
        voxels that the surface crosses, and the fill marks the voxels that lie deep
        inside. A voxel that the surface crosses has its centre tested against the mesh,
        and so has each voxel that touches such a voxel. The deep ones are inside.

        Args:
            mesh: The mesh, in the frame of the cell indices.

        Returns:
            The integer cell coordinates of the solid, shape ``(M, 3)``.
        """
        from scipy import ndimage
        from trimesh.transformations import transform_points

        # Default trimesh voxelize (subdivide-to-pitch) raises ``max_iter exceeded``
        # on large editor boxes (long edges >> pitch). Raise the iteration budget,
        # then fall back to ray casting.
        try:
            voxels = mesh.voxelized(pitch=1.0, max_iter=256)
        except ValueError:
            voxels = mesh.voxelized(pitch=1.0, method="ray")
        surface = np.array(voxels.matrix, dtype=bool)
        filled = np.array(voxels.fill().matrix, dtype=bool)
        near = ndimage.binary_dilation(surface, structure=np.ones((3, 3, 3), bool))

        def cells_of(voxel_mask: np.ndarray) -> np.ndarray:
            index = np.argwhere(voxel_mask).astype(np.float64)
            return np.rint(transform_points(index, voxels.transform)).astype(np.int64)

        deep = cells_of(filled & ~near)
        edge = cells_of(near)
        # A centre on a face of the mesh counts for the face on its low side: the cell
        # row of a body of whole cells is then exactly its width.
        edge = edge[mesh.contains(edge + CENTRE_TIE_BIAS)]
        return np.concatenate([deep, edge])

    @override
    def link_fractions(self, nodes: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """
        Cut the links at the first triangle of the surface mesh that each ray hits.

        On a 2-D grid the rays run in the mid plane of the mesh along the third axis.

        Args:
            nodes: The fluid nodes of the links, shape ``(n, D)``, in float64, in cells.
            steps: The lattice step of each link, shape ``(n, D)``, in float64.

        Returns:
            The fractions, shape ``(n,)``, in float64. A link whose ray hits nothing in
            its length gets ``0.5``.

        Raises:
            ValueError: If the mesh has no surface mesh, which ``create_mask`` sets.
        """
        if self.surface_mesh is None:
            raise ValueError(
                "geometry='bouzidi' on Mesh requires surface_mesh "
                "(set during Mesh.create_mask)"
            )
        n, n_dim = nodes.shape
        start = nodes
        if self.lattice_origin is not None:
            start = start + nodes.new_tensor(self.lattice_origin[:n_dim])
        start_np, step_np = tensor_to_numpy(start), tensor_to_numpy(steps)
        origins = np.zeros((n, 3))
        directions = np.zeros((n, 3))
        origins[:, :n_dim] = start_np
        directions[:, :n_dim] = step_np
        if n_dim == 2:
            origins[:, 2] = self.surface_mesh.bounds[:, 2].mean()
        hits, ray, _triangle = self.surface_mesh.ray.intersects_location(
            ray_origins=origins, ray_directions=directions, multiple_hits=True
        )
        first = np.full(n, np.inf)
        if hits.size:
            along = step_np[ray]
            t = ((hits[:, :n_dim] - start_np[ray]) * along).sum(axis=-1) / (
                along * along
            ).sum(axis=-1)
            np.minimum.at(first, ray, np.where((t > 0.0) & (t <= 1.0), t, np.inf))
        return halfway_where_none(torch.as_tensor(first, device=nodes.device))

    def create_mask(self) -> None:
        """
        Voxelize the mesh onto the lattice and set the mask.

        The method scales, rotates and translates the mesh, in that order. The mask is
        the cells whose centre is inside the mesh. Cell ``j`` has its centre at
        coordinate ``j`` of the transformed mesh, so a body of ``n`` whole cells holds
        ``n`` of them along each axis. A centre on a face of the mesh counts for the
        face on its low side (:data:`CENTRE_TIE_BIAS`). A 2D grid takes the OR over the
        z coordinates of the cells, so the mesh must hold a whole z coordinate. The
        voxelization uses a pitch of one cell and falls back to ray casting if it raises
        a ``ValueError``. The method also records the provenance of the mesh file. The
        file lookup raises ``FileNotFoundError`` for a missing file.

        Raises:
            ValueError: If the mesh is not watertight, the voxelization is empty, the
                grid is not 2D or 3D, or the solid misses the grid.
        """
        import trimesh

        resolved = resolve_mesh_path(self.path, exp_dir=self.exp_dir)
        mesh = load_mesh_geometry(resolved, node=self.node)
        if not bool(mesh.is_watertight):
            raise ValueError(
                f"Mesh obstacle requires a watertight mesh for volume voxelization "
                f"({resolved} is not watertight"
                + (f", node={self.node!r}" if self.node else "")
                + ")"
            )

        mesh = mesh.copy()
        scale = self.scale
        if isinstance(scale, (int, float)):
            mesh.apply_scale(scale)
        else:
            sx, sy, sz = (list(scale) + [1.0, 1.0, 1.0])[:3]
            matrix = np.eye(4, dtype=np.float64)
            matrix[0, 0] = sx
            matrix[1, 1] = sy
            matrix[2, 2] = sz
            mesh.apply_transform(matrix)

        rx, ry, rz = (self.rotate_deg + [0.0, 0.0, 0.0])[:3]
        if any(abs(a) > 0.0 for a in (rx, ry, rz)):
            mesh.apply_transform(
                trimesh.transformations.euler_matrix(
                    np.deg2rad(rx),
                    np.deg2rad(ry),
                    np.deg2rad(rz),
                    axes="sxyz",
                )
            )

        tx, ty, tz = (self.translate + [0.0, 0.0, 0.0])[:3]
        mesh.apply_translation([tx, ty, tz])

        lattice = self._cells_with_centre_inside(mesh)
        if lattice.size == 0:
            raise ValueError(
                f"Mesh voxelization produced an empty solid for {resolved} "
                f"(check scale/translate against spatial_grid={self.spatial_grid}; "
                "a 2D grid needs the mesh to hold a whole z coordinate)"
            )

        n_dim = len(self.spatial_grid)
        if n_dim not in (2, 3):
            raise ValueError(
                f"Mesh obstacles support 2D or 3D grids; got D={n_dim} "
                f"spatial_grid={self.spatial_grid}"
            )
        mask_np = np.zeros(self.spatial_grid, dtype=bool)
        # A 2D grid is the OR over z: the z index of a cell is dropped.
        cells = lattice[:, :n_dim]
        inside = ((cells >= 0) & (cells < np.asarray(self.spatial_grid))).all(axis=1)
        mask_np[tuple(cells[inside].T)] = True

        if self.invert:
            mask_np = ~mask_np

        if not mask_np.any():
            raise ValueError(
                f"Mesh solid does not intersect spatial_grid={self.spatial_grid} "
                f"after transform (path={resolved})"
            )

        self.mask = torch.as_tensor(
            mask_np, dtype=torch.bool, device=self.numeric.device
        )

        self.surface_mesh = mesh
        self.lattice_origin = tuple(0 for _ in self.spatial_grid)

        self.provenance = {
            "path": str(resolved),
            "sha256": file_sha256(resolved),
            "translate": list(self.translate),
            "scale": (
                self.scale if isinstance(self.scale, (int, float)) else list(self.scale)
            ),
            "rotate_deg": list(self.rotate_deg),
            "invert": self.invert,
            "spatial_grid": list(self.spatial_grid),
        }
        if self.node is not None:
            self.provenance["node"] = self.node


class Mask(BaseObstacle):
    """
    Solid cells read from a recorded rollout's ``geometry/masks``.

    This is the geometry of a flow that is not authored as shapes. Examples are a packed
    channel whose obstacles differ from one trajectory to the next, and the cells that
    another solver marked as covered.

    ``path`` is a rollout file of either backend, HDF5 (``.h5``) or ADIOS2 (``.bp``).
    ``mask`` is the classification that the geometry takes its cells from. Its shape is
    the spatial grid of the case. A coarser case coarsens the file first
    (``neurde.apps.coarse_grain``). A cell is in the body when it is non-zero, and
    ``invert`` swaps the two. The geometry is stationary, because the mask is read once.

    A solid cell carries no length, so the wall sits halfway along each link from a
    fluid cell to a solid one. It is a staircase of the shapes that the mask came from.

    Args:
        path: The rollout file. A leading ``~`` expands to the home directory.
        spatial_grid: The cell counts ``[nx, ny, ...]`` of the case's spatial grid.
        numeric: The precision and device of the run. The geometry is computed in them.
        boundary_spec: The wall policy of the obstacle.
        mask: The classification to read: ``solid`` (default), ``fluid`` or ``blanked``.
        invert: If true, the geometry is the complement of the selected cells.
    """

    def __init__(
        self,
        path: str,
        spatial_grid: Sequence[int],
        numeric: Numeric,
        boundary_spec: WallConditionConfig,
        mask: str = "solid",
        invert: bool = False,
    ) -> None:
        super().__init__(
            spatial_grid=spatial_grid, numeric=numeric, boundary_spec=boundary_spec
        )
        self.path = Path(path).expanduser()
        self.source_mask = mask
        self.invert = invert
        self.create_mask()

    def create_mask(self) -> None:
        """
        Read the classification mask from the rollout file and set the mask.

        Raises:
            FileNotFoundError: If the rollout file does not exist.
            ValueError: If the shape of the file's mask differs from the spatial grid.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Mask obstacle file not found: {self.path}")
        with GroupedRolloutReader.open(self.path) as reader:
            cells = reader.read_geometry_mask(self.source_mask) != 0
        if cells.shape != self.spatial_grid:
            raise ValueError(
                f"Mask obstacle {self.path} ({self.source_mask}) has shape "
                f"{cells.shape}, not the case's spatial grid {self.spatial_grid}; "
                "coarse-grain the file to the grid first"
            )
        self.mask = torch.as_tensor(
            ~cells if self.invert else cells,
            dtype=torch.bool,
            device=self.numeric.device,
        )
