# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The walls of the finite-volume solver: solid cells whose faces are walls.

The face pass, the semi-Lagrangian transport and :class:`~neurde.solver.finite_volume.obstacles.FiniteVolumeObstacles`
import :class:`GhostWalls`. The file is separate from ``ghost_states.py`` and ``state.py``.
Those files hold the faces of the domain box. This file holds the faces of the obstacles.

A finite-volume step has no links to bounce back along. A wall is the face between a fluid
cell and a solid cell. For each wall face, the face pass reads a stencil. The solid side
of the stencil is the **reflection** of its fluid side. Every cell that the face reads
past the wall is a reflection. It is the reflection about the face of the fluid cell at
the same distance on the other side. This holds for the first and the second layer. It also holds for the cells
beside them along the face that the tangential MUSCL reads.

Each face builds its own stencil. So no rule says which face a cell belongs to. This
holds for a solid one cell thick, for a corner of a staircase and for a thin gap between
two walls.
The stencil of a wall face is exactly symmetric about it, which keeps the wall impermeable
to rounding. A cell of the stencil can be solid itself. The stencil reads it as the
fluid cell that it is a neighbor of. So there is no gradient toward it. Examples are the neighbor of a corner
along the face, and the second layer of a thin gap.

The reflection of a cell is its **ghost state**. The density is the density of the cell.
The velocity is ``2 u_wall - u = -u``: no slip, the wall at rest, so the face has the
velocity of the wall. A moving wall adds ``2 u_wall`` to it (:meth:`GhostWalls.ghost_observables`).
The temperature is the temperature of the cell (adiabatic) or ``2 T_wall - T``
(isothermal, so the face has ``T_wall``). For a gas hotter than the wall, ``T_wall^2 / T``
replaces ``2 T_wall - T``, which stays positive (see :meth:`GhostWalls.ghost_observables`). The
populations of the ghost depend on the reconstruction:

* ``reconstruction: halfway``: the populations of the cell, with every node taken as the
  node of the opposite abscissa. This is the bounce-back of the populations,
  ``f_g(v) = f(-v)``. It is exactly the reflection. It is adiabatic only, because a
  bounce-back keeps the temperature of the gas.
* ``reconstruction: grad``: the Grad wall reconstruction that the LBM obstacles use
  (:func:`~neurde.kinetic.polynomials.hermite.wall.reconstruct_ghost_populations`). The
  ghost has the reversed moments of the cell. The reversal of all velocities makes the
  ``n``-th moment ``(-1)^n`` times itself, up to the order in ``GHOST_ORDER``. The equilibrium part is that of
  the ghost state. The zeroth moment of the energy population is scaled with the ``rho T``
  of the ghost. Adiabatic, it is the halfway ghost. Isothermal, the density of the ghost is
  ``rho sqrt(T / T_ghost)``. It has no heat flux, because the wall absorbs it. Its stencil
  is not symmetric, so the mass flux of its faces is removed (:class:`WallFaces`).

Solid cells hold no state of their own. The solver returns them to a rest state after every
step (:meth:`GhostWalls.rest`).

The finite-volume papers do not have this wall. They use obstacle-fitted meshes, or a
ghost-cell immersed boundary with an image-point interpolation. This wall is the
finite-volume analog of the halfway link wall. It is a staircase wall at the cell face,
first order in the geometry of a curved obstacle. A free-slip wall (``momentum: free_slip``,
with the halfway reconstruction) reflects specularly. Only the normal velocity is
reversed. The nodes are taken with only their normal abscissa reversed. The tangential
neighbors that a node reads are those on its own side. Not built: a Robin wall or a
Bouzidi-like wall.

The semi-Lagrangian transport has no face to reflect about. Its window reads the cells
around a departure point. So :meth:`GhostWalls.ghost_moments` puts the reflection of the
fluid cell that a solid cell mirrors into the solid cells that the window reaches. This
holds for stationary no-slip walls only.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.equilibria import nontranslational_capacity
from neurde.kinetic.polynomials.hermite.wall import (
    grad_wall_order,
    reconstruct_ghost_populations,
)
from neurde.normalization.units_norm import convert_number
from neurde.obstacles.bound import BoundObstacle
from neurde.obstacles.geometry import PosedObstacle, resolve_geometry_id
from neurde.obstacles.pose import (
    ObstaclePose,
    apply_absolute_center_components,
    wall_velocity_from_components,
)
from neurde.obstacles.transfer import CellTransfer
from neurde.solver.finite_volume.transport.dugks.face_stencil import NormalStencilSlots
from neurde.solver.finite_volume.transport.ghosts import Neighbours
from neurde.utils.tensor import broadcast_spatial_mask, read_offset

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.fields import Fields
    from neurde.obstacles.geometry import BaseObstacle
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.dugks.face_stencil import (
        TangentStencilOneAxis,
    )
    from neurde.units.table import Units

Tensor = torch.Tensor

GHOST_ORDER = {
    "adiabatic": {GradPopulationContract.F: 3, GradPopulationContract.G: 2},
    "isothermal": {GradPopulationContract.F: 2, GradPopulationContract.G: 2},
}
"""
The moment order that the populations of a ghost cell keep.

The key is the thermal condition of the wall, then the Grad contract of the population.
The mass population carries the heat flux, which is third order. An adiabatic wall
reflects it, and its reversal keeps the energy flux of the face at zero. An isothermal
wall absorbs it, so its ghost has none.
"""


@dataclass(frozen=True)
class WallSpec:
    """
    What the wall does: the momentum and the thermal condition.

    Args:
        momentum: The momentum condition, ``stationary_noslip`` or ``free_slip``.
        thermal: The thermal condition, ``adiabatic`` or ``isothermal``.
        wall_temperature: The temperature of an isothermal wall, in lattice units, as the
            cell temperature is. ``None`` for an adiabatic wall.
        reconstruction: How the ghost populations are built, ``halfway`` or ``grad``. It is
            the ``reconstruction`` of the wall condition (``WallConditionConfig``), which
            holds the default, ``halfway``.
    """

    momentum: Literal["stationary_noslip", "free_slip"]
    thermal: Literal["adiabatic", "isothermal"]
    wall_temperature: float | None
    reconstruction: Literal["halfway", "grad"]


@dataclass(frozen=True)
class WallFaces:
    """
    The faces of a stencil between a fluid cell and an isothermal wall.

    The faces are in the face-canonical layout.

    The ghost of an adiabatic wall is the exact mirror image of its cell. So the stencil
    of the face is symmetric, and no mass crosses it. An isothermal ghost has another
    temperature, and the stencil is not symmetric. The wall is impermeable by definition. So
    the mass flux of the face, and what it carries with it, is removed from the flux of the
    fluid side. A wall that moves is not at rest in the lab. The mass that crosses its face is
    the gas that it sweeps, ``rho u_wall`` along the axis (*swept_left*, *swept_right*), and
    that mass stays.

    Args:
        fluid_left: The faces with the fluid on the left and the wall on the right,
            a boolean mask of shape ``(*faces)``.
        fluid_right: The faces with the wall on the left and the fluid on the right.
        swept_left: The mass flux that the face of a moving wall keeps, along the axis, at
            the faces of *fluid_left*, shape ``(*faces)``. ``None`` means the walls are at
            rest.
        swept_right: The same at the faces of *fluid_right*.
    """

    fluid_left: Tensor
    fluid_right: Tensor
    swept_left: Tensor | None = None
    swept_right: Tensor | None = None

    def stop_mass_flux(
        self,
        flux0: Mapping[str, Tensor],
        flux1: Mapping[str, Tensor],
        *,
        left_temperature: Tensor,
        right_temperature: Tensor,
        kinetics: Kinetics,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """
        Remove the mass flux of the face of the fluid side, and what it carries.

        The mass population loses ``m w``. Here ``m`` is its mass flux. The static
        weights ``w`` have the velocity of the cell as their first moment and its
        translational energy as their second. The energy population loses the internal energy
        ``(C_v - D/2) T m w``.

        Args:
            flux0: The fluxes into the left cell, by population label.
            flux1: The fluxes into the right cell, by population label.
            left_temperature: The temperature of the left cell of each face.
            right_temperature: The temperature of the right cell of each face.
            kinetics: The kinetics of the run.

        Returns:
            The fluxes into the left cell and into the right cell, with the mass flux removed at
            the wall faces.
        """
        sides = []
        for flux, faces, temperature, swept in (
            (flux0, self.fluid_left, left_temperature, self.swept_left),
            (flux1, self.fluid_right, right_temperature, self.swept_right),
        ):
            leak = flux[kinetics.populations.mass_label].sum(dim=1, keepdim=True)
            if swept is not None:
                leak = leak - swept
            stopped = {}
            for population in kinetics.populations.populations:
                lattice = kinetics.lattice_for(population.grad_contract)
                weights = lattice.static_weights.view(1, -1, *(1,) * (leak.ndim - 2))
                carried = leak * weights
                if population.label == kinetics.populations.energy_label:
                    carried = (
                        carried
                        * nontranslational_capacity(kinetics.Cv, float(lattice.D))
                        * temperature
                    )
                stopped[population.label] = torch.where(
                    broadcast_spatial_mask(faces, carried),
                    flux[population.label] - carried,
                    flux[population.label],
                )
            sides.append(stopped)
        return sides[0], sides[1]


@dataclass
class FiniteVolumeBoundObstacle(BoundObstacle):
    """
    A solid, as the mask of its cells and its wall, and how fast the wall is moving.

    Args:
        geometry: The geometry of the obstacle.
        spec: What the wall does.
        solid: The cells of the obstacle, a boolean mask of shape ``(*spatial)``.
    """

    spec: WallSpec
    solid: Tensor

    def drive(self, velocity: Tensor | None, *, name: str) -> None:
        """
        Set the velocity of the wall, and refuse a wall that cannot carry one.

        Args:
            velocity: The velocity of the wall, or ``None`` for a wall at rest.
            name: The name of the obstacle, for the error message.

        Raises:
            ValueError: If the velocity is not zero and the wall is not a no-slip wall with the
                Grad reconstruction.
        """
        if (
            velocity is not None
            and bool((velocity != 0).any())
            and (
                self.spec.reconstruction != "grad"
                or self.spec.momentum != "stationary_noslip"
            )
        ):
            raise ValueError(
                f"obstacle {name!r}: a moving wall is a no-slip wall with the Grad "
                "reconstruction (a bounce-back of the populations has no wall velocity; "
                "a specular wall has no shear to carry one)"
            )
        self.wall_velocity = velocity

    @property
    def stops_mass(self) -> bool:
        """
        Whether the face flux of this wall is made impermeable (:class:`WallFaces`).

        The ghost of the wall is not the mirror image of the cell. It is at another
        temperature, or the wall moves.
        """
        return self.spec.thermal == "isothermal" or self.wall_velocity is not None


def wall_spec_of(obstacle: BaseObstacle, units: Units) -> WallSpec:
    """
    Read the wall of a link-wall obstacle as a finite-volume wall.

    A wall that this solver does not do is refused, and the error says what is refused.

    Args:
        obstacle: The link-wall obstacle.
        units: The units table of the run. It converts the wall temperature from the
            case's units to lattice units.

    Returns:
        The wall spec, with the wall temperature in lattice units.

    Raises:
        ValueError: If the wall is not a ``solid_wall`` of halfway geometry with an
        active interior. It also raises for a thermal condition that this solver does
        not do, and for a Ladd correction. It raises for an isothermal wall without
        ``wall_temperature``, and for an isothermal wall with the halfway
        reconstruction.
    """
    wall = obstacle.boundary_spec
    name = obstacle.name or type(obstacle).__name__
    refused: list[str] = []
    if wall.type != "solid_wall":
        refused.append(f"type {wall.type!r}")
    if wall.geometry != "halfway":
        refused.append(f"geometry {wall.geometry!r}")
    if wall.interior != "active":
        refused.append(f"interior {wall.interior!r}")
    if wall.thermal not in (None, "none", "adiabatic", "isothermal"):
        refused.append(f"thermal {wall.thermal!r}")
    if wall.apply_ladd_correction:
        refused.append("apply_ladd_correction")
    if refused:
        raise ValueError(
            f"obstacle {name!r}: a finite-volume wall takes solid_wall, halfway geometry and "
            f"the Grad or halfway reconstruction, with a stationary wall (no slip or free "
            f"slip); refused: {', '.join(refused)}"
        )
    thermal: Literal["adiabatic", "isothermal"] = (
        "isothermal" if wall.thermal == "isothermal" else "adiabatic"
    )
    if thermal == "isothermal" and wall.wall_temperature is None:
        raise ValueError(
            f"obstacle {name!r}: an isothermal wall needs wall_temperature"
        )
    if thermal == "isothermal" and wall.reconstruction == "halfway":
        raise ValueError(
            f"obstacle {name!r}: a halfway wall is a bounce-back of the populations, which "
            "keeps the gas's temperature; an isothermal wall takes reconstruction: grad"
        )
    wall_temperature = (
        None
        if wall.wall_temperature is None
        else convert_number(units, "temperature", wall.wall_temperature)
    )
    return WallSpec(wall.momentum, thermal, wall_temperature, wall.reconstruction)


def mirror_sources(solid: Tensor, radius: int) -> tuple[Tensor, Tensor]:
    """
    Find the solid cells that a window reads, and the fluid cell that each reflects.

    The window has radius *radius*. A solid cell has a nearest fluid cell along an axis, ``d`` cells away. The face between
    them is ``d - 1/2`` from the solid cell. The solid cell reflects the cell ``2 d - 1`` away
    on that side. If that cell is not fluid, it reflects the cell ``d`` away. That happens
    for a solid or a gap thinner than the reflection. The nearest wins, and among equals the
    lower axis and side win. A cell with none along an axis within the radius reflects the
    nearest fluid cell in the box of the radius. It is the inside of a concave corner. A cell
    with no fluid in the box is not read, and the function leaves it out.

    Args:
        solid: The solid cells, a boolean mask of shape ``(*spatial)``.
        radius: The radius of the window, in cells.

    Returns:
        The flat indices ``(dst, src)`` in the grid ``solid``: the solid cells and the fluid
        cells that they reflect.
    """
    fluid = ~solid
    dim = solid.ndim
    index = torch.arange(solid.numel(), device=solid.device).reshape(solid.shape)
    source = torch.full_like(index, -1)
    for d in range(1, radius + 1):
        for axis in range(dim):
            for side in (-1, 1):
                near = [0] * dim
                near[axis] = side * d
                pending = solid & (source < 0) & read_offset(fluid, near, False)
                if not bool(pending.any()):
                    continue
                far = [0] * dim
                far[axis] = side * (2 * d - 1)
                pick = torch.where(
                    read_offset(fluid, far, False),
                    read_offset(index, far, -1),
                    read_offset(index, near, -1),
                )
                source = torch.where(pending, pick, source)
    box = sorted(
        itertools.product(range(-radius, radius + 1), repeat=dim),
        key=lambda o: (max(abs(k) for k in o), sum(k * k for k in o)),
    )
    for offset in box[1:]:
        pending = solid & (source < 0) & read_offset(fluid, offset, False)
        source = torch.where(pending, read_offset(index, offset, -1), source)
    dst = (solid & (source >= 0)).flatten().nonzero().flatten()
    return dst, source.flatten()[dst]


class GhostWalls:
    """
    The solid obstacles of a finite-volume run and their ghost cells.

    The ghost cells are those that the obstacles give a face pass.

    The solver builds it once from the link-wall obstacles of the case. The face pass of an
    axis hands :meth:`mirror_stencil` its cells in the face-canonical layout, with the normal
    axis last.

    Args:
        bound_obstacles: The obstacles with their walls. There must be at least one.
        kinetics: The kinetics of the run.
        numeric: The numeric of the run.

    Raises:
        ValueError: If ``bound_obstacles`` is empty.
    """

    def __init__(
        self,
        bound_obstacles: Sequence[FiniteVolumeBoundObstacle],
        *,
        kinetics: Kinetics,
        numeric: Numeric,
    ) -> None:
        if not bound_obstacles:
            raise ValueError("GhostWalls needs at least one obstacle")
        self.bound_obstacles = tuple(bound_obstacles)
        self.kinetics = kinetics
        self.numeric = numeric
        for population in kinetics.populations.populations:
            grad_wall_order(kinetics.lattice_for(population.grad_contract))
        self.reindex()

    def reindex(self) -> None:
        """Read the obstacle masks again, and the obstacle of each solid cell."""
        for obstacle in self.bound_obstacles:
            obstacle.solid = obstacle.geometry.mask.to(
                device=self.numeric.device, dtype=torch.bool
            )
        ids = torch.zeros(
            self.bound_obstacles[0].solid.shape,
            dtype=torch.long,
            device=self.numeric.device,
        )
        for index, obstacle in enumerate(self.bound_obstacles):
            ids[obstacle.solid] = index + 1
        self.ids = ids
        """The obstacle each solid cell belongs to, counted from 1; 0 for fluid
        ``(*spatial)``."""
        self.solid = ids > 0
        """The solid cells of every obstacle ``(*spatial)``."""
        self.mirrors: dict[int, tuple[Tensor, Tensor]] = {}
        """:func:`mirror_sources` of the solid cells, by window radius."""

    @classmethod
    def from_obstacles(
        cls,
        obstacles: Sequence[BaseObstacle],
        *,
        kinetics: Kinetics,
        numeric: Numeric,
        units: Units,
    ) -> GhostWalls:
        """
        Build the walls of the link-wall obstacles of a case.

        Args:
            obstacles: The link-wall obstacles.
            kinetics: The kinetics of the run.
            numeric: The numeric of the run.
            units: The units table of the run. It converts the wall temperature from the
                case's units to lattice units.

        Returns:
            The walls.
        """
        bound_obstacles = [
            FiniteVolumeBoundObstacle(
                obstacle,
                wall_spec_of(obstacle, units),
                obstacle.mask.to(device=numeric.device, dtype=torch.bool),
            )
            for obstacle in obstacles
        ]
        return cls(bound_obstacles, kinetics=kinetics, numeric=numeric)

    # ------------------------------------------------------------------ motion

    def move(
        self,
        *,
        centers: Mapping[str, Mapping[str, float]],
        params: Mapping[str, Mapping[str, float]],
        velocities: Mapping[str, Mapping[str, float]],
        layout: DomainDecomposition,
    ) -> CellTransfer:
        """
        Move the obstacles as a runtime control drives them, and read their masks again.

        *centers* and *params* are in cells, by the ``control_id`` of the obstacle. A centre is
        given by axis component, on the global grid of *layout*. A parameter is given by its
        dotted name. *velocities* are the wall velocities of the obstacles in the units of the
        solver, by component. An obstacle named in *centers* or *params* that has no velocity
        stated has its wall at rest again.

        Args:
            centers: The new centre of each obstacle to move.
            params: The new geometry parameters of each obstacle to change.
            velocities: The wall velocity of each obstacle.
            layout: The domain decomposition. It maps a centre to the local grid.

        Returns:
            The cells that the move changed hands in.

        Raises:
            TypeError: If an obstacle named in *centers* does not support ``pose.center``.
        """
        obstacles = [obstacle.geometry for obstacle in self.bound_obstacles]
        dim = self.ids.ndim
        old = self.solid.clone()
        for obstacle_id, components in centers.items():
            index = resolve_geometry_id(obstacles, obstacle_id)
            geometry = obstacles[index]
            if not isinstance(geometry, PosedObstacle):
                raise TypeError(
                    f"{type(geometry).__name__} does not support pose.center"
                )
            apply_absolute_center_components(geometry, components, layout)
        for obstacle_id, values in params.items():
            index = resolve_geometry_id(obstacles, obstacle_id)
            obstacles[index].apply_params(values)
            self.bound_obstacles[index].driven.update(values)
        for obstacle_id in {*centers, *params}:
            index = resolve_geometry_id(obstacles, obstacle_id)
            self.bound_obstacles[index].drive(None, name=obstacle_id)
        for obstacle_id, components in velocities.items():
            index = resolve_geometry_id(obstacles, obstacle_id)
            self.bound_obstacles[index].drive(
                wall_velocity_from_components(
                    components,
                    ndim=dim,
                    dtype=self.numeric.dtype,
                    device=self.numeric.device,
                ),
                name=obstacle_id,
            )
        self.reindex()
        return CellTransfer.from_solids(old, self.solid)

    def restore(self, poses: Mapping[str, ObstaclePose]) -> None:
        """
        Put the obstacles back where a checkpoint had them.

        The cells hold what the checkpoint saved for that mask, so the method hands nothing over.

        Args:
            poses: The pose of each obstacle, by ``control_id``.
        """
        geometries = [obstacle.geometry for obstacle in self.bound_obstacles]
        for obstacle_id, pose in poses.items():
            bound = self.bound_obstacles[resolve_geometry_id(geometries, obstacle_id)]
            bound.restore_geometry(pose)
            bound.drive(
                None if pose.velocity is None else self.numeric.tensor(pose.velocity),
                name=obstacle_id,
            )
        self.reindex()

    def _totals(
        self, observables: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Mass, momentum and total energy per cell ``(B, 1 | D | 1, *spatial)``."""
        density, velocity = (
            observables[self.kinetics.populations.mass_observable],
            observables["velocity"],
        )
        energy = density * (
            0.5 * (velocity**2).sum(dim=1, keepdim=True)
            + self.kinetics.Cv * observables["temperature"]
        )
        return density, density * velocity, energy

    def _store(
        self,
        observables: MutableMapping[str, Tensor],
        totals: tuple[Tensor, Tensor, Tensor],
        where: Tensor,
    ) -> None:
        """Write the density, velocity and temperature of *totals* into *where*."""
        mass, momentum, energy = totals
        speed = momentum / mass
        mask = broadcast_spatial_mask(where, mass)
        mask_u = broadcast_spatial_mask(where, speed)
        temperature = (
            energy / mass - 0.5 * (speed**2).sum(dim=1, keepdim=True)
        ) / self.kinetics.Cv
        observables[self.kinetics.populations.mass_observable] = torch.where(
            mask, mass, observables[self.kinetics.populations.mass_observable]
        )
        observables["velocity"] = torch.where(mask_u, speed, observables["velocity"])
        observables["temperature"] = torch.where(
            mask, temperature, observables["temperature"]
        )

    def transfer_gas(
        self, observables: MutableMapping[str, Tensor], transfer: CellTransfer
    ) -> Tensor:
        """
        Move the gas of the cells that a wall passed.

        The method returns the cells whose state changed.

        The wall uncovered some cells, and they take the state of the fluid beside them. The wall
        covered other cells, and they are dropped
        (:meth:`~neurde.obstacles.transfer.CellTransfer.extend`). The face of a wall that moves
        passes the gas that it sweeps in the face pass (:class:`WallFaces`). So a wall that
        advances compresses the gas, and one that retreats draws an expansion. As the
        wall crosses a cell, the cell gains or loses what the face passed since the wall
        reached it. The gain or loss is at most the gas of the cell that the wall
        sweeps. The density, the velocity and the temperature of the
        cells that changed follow from their totals.

        Args:
            observables: The observables of the cells. The method updates them in place.
            transfer: The cells that the move changed hands in.

        Returns:
            The cells whose state changed, a boolean mask.
        """
        totals = tuple(transfer.extend(total) for total in self._totals(observables))
        changed = transfer.covered | transfer.uncovered
        self._store(observables, (totals[0], totals[1], totals[2]), changed)
        return changed

    # ------------------------------------------------------------------ the stencil

    def mirror_stencil(
        self,
        normal: Mapping[str, NormalStencilSlots],
        tangents: Sequence[Mapping[str, TangentStencilOneAxis]],
        *,
        labels: Sequence[str],
        normal_axis: int,
    ) -> tuple[
        dict[str, NormalStencilSlots],
        list[dict[str, TangentStencilOneAxis]],
        WallFaces | None,
    ]:
        """
        Make the solid side of each wall face the reflection of its fluid side.

        The function takes *normal* and *tangents*, the splits of a face pass in the face-canonical
        layout. Both carry the obstacle index of the solid cell as the field ``"solid"``, 0 for
        fluid. The function consumes that field. The result has the keys of *labels* and the observables.
        The cell ``k`` cells past the face on the solid side is the reflection of the cell ``k``
        cells before it on the fluid side. This holds for every ``k`` that the windows hold, which
        is the radius of the reconstruction. A fluid-side cell that is itself solid is the nearer
        one. It is the inside of a concave corner.

        Args:
            normal: The normal stencil of each field, by name.
            tangents: The tangential stencils of each field, by name, one mapping for each
                tangential axis.
            labels: The labels of the populations.
            normal_axis: The index of the normal axis of the face.

        Returns:
            The normal stencils and the tangential stencils with the solid side reflected, and the
            faces whose mass flux the face pass removes. The last is ``None`` if no wall stops
            mass.
        """
        names = [*self.kinetics.frame_observables, *labels]
        width = normal["solid"].width
        ids = [window.round().long() for window in normal["solid"].cells]
        out = {name: list(normal[name].cells) for name in names}
        tangent_ids = [
            [[window.round().long() for window in line] for line in split["solid"]]
            for split in tangents
        ]
        tangent_out = [
            {
                name: [list(line) for line in split[name]]
                for name in names
                if name in split
            }
            for split in tangents
        ]
        left, right = width - 1, width
        wall_left = (ids[left] == 0) & (ids[right] > 0)
        wall_right = (ids[left] > 0) & (ids[right] == 0)
        face_wall = torch.where(wall_left, ids[right], ids[left]) - 1
        stopped = {
            "left": torch.zeros_like(wall_left),
            "right": torch.zeros_like(wall_right),
        }
        swept = {
            side: torch.zeros_like(out[self.kinetics.populations.mass_observable][0])
            for side in stopped
        }
        moving = False
        for side, wall in (("left", wall_left), ("right", wall_right)):
            # the windows by distance from the face on the fluid side and on the solid side
            direction = -1 if side == "left" else 1
            fluid = [
                (left if side == "left" else right) + direction * k
                for k in range(width)
            ]
            solid = [
                (right if side == "left" else left) - direction * k
                for k in range(width)
            ]
            for index, obstacle in enumerate(self.bound_obstacles):
                faces = wall & (face_wall == index)
                if not bool(faces.any()):
                    continue
                if obstacle.stops_mass:
                    stopped[side] = stopped[side] | faces
                if obstacle.wall_velocity is not None:
                    moving = True
                    swept[side] = torch.where(
                        faces,
                        out[self.kinetics.populations.mass_observable][fluid[0]]
                        * obstacle.wall_velocity[normal_axis],
                        swept[side],
                    )
                use = faces[0, 0]
                # A particle bounced back retraces its path, so the tangential neighbour a
                # reflected node reads on one side is the reflection of the fluid node's
                # neighbour on the other; a specular one keeps its tangential velocity and
                # reads the reflection of the neighbour on the same side.
                if obstacle.spec.momentum == "stationary_noslip":
                    tangent_near, tangent_far = (
                        ((0, 1), (3, 2)) if side == "left" else ((2, 3), (1, 0))
                    )
                else:
                    tangent_near, tangent_far = (
                        ((0, 1), (2, 3)) if side == "left" else ((2, 3), (0, 1))
                    )
                near_cell = {n: out[n][fluid[0]] for n in names}
                # the fluid side, a neighbour that is solid being the one nearer the face,
                # and the solid side, the reflection of the fluid side cell by cell
                flat = near_cell
                for k in range(width):
                    if k > 0:
                        flat = {
                            n: torch.where(
                                faces & (ids[fluid[k]] > 0), flat[n], out[n][fluid[k]]
                            )
                            for n in names
                        }
                        for n in names:
                            out[n][fluid[k]] = flat[n]
                    for n, value in self.reflect(
                        flat,
                        {n: out[n][solid[k]] for n in names},
                        obstacle,
                        use,
                        normal_axis=normal_axis,
                    ).items():
                        out[n][solid[k]] = value
                for t, split in enumerate(tangent_out):
                    for near_i, far_i in zip(tangent_near, tangent_far, strict=True):
                        flat = near_cell
                        for d in range(len(tangent_ids[t][near_i])):
                            solid_here = faces & (tangent_ids[t][near_i][d] > 0)
                            flat = {
                                n: torch.where(solid_here, flat[n], split[n][near_i][d])
                                for n in split
                            }
                            for n in split:
                                split[n][near_i][d] = flat[n]
                            for n, value in self.reflect(
                                flat,
                                {n: split[n][far_i][d] for n in split},
                                obstacle,
                                use,
                                normal_axis=normal_axis,
                            ).items():
                                split[n][far_i][d] = value
        normal_out = {name: NormalStencilSlots(tuple(out[name])) for name in names}
        tangent_result = [
            {
                name: (
                    tuple(lines[0]),
                    tuple(lines[1]),
                    tuple(lines[2]),
                    tuple(lines[3]),
                )
                for name, lines in split.items()
            }
            for split in tangent_out
        ]
        stops = any(obstacle.stops_mass for obstacle in self.bound_obstacles)
        wall_faces = (
            WallFaces(
                stopped["left"],
                stopped["right"],
                swept["left"] if moving else None,
                swept["right"] if moving else None,
            )
            if stops
            else None
        )
        return normal_out, tangent_result, wall_faces

    def reflect(
        self,
        source: Mapping[str, Tensor],
        target: Mapping[str, Tensor],
        obstacle: FiniteVolumeBoundObstacle,
        use: Tensor,
        *,
        normal_axis: int,
    ) -> dict[str, Tensor]:
        """
        Replace cells of *target* with the reflections of the cells of *source*.

        The cells of *target* have shape ``(B, C, *tangents, faces)``. The method replaces the
        cells at *use*, shape ``(*tangents, faces)``, with the reflections of the cells of
        *source* there (:meth:`ghost_state`).

        Args:
            source: The cells to reflect, by name.
            target: The cells to replace, by name.
            obstacle: The obstacle whose wall reflects.
            use: The faces where the reflection applies, a boolean mask.
            normal_axis: The index of the normal axis of the face.

        Returns:
            A copy of *target* with the reflections written in.
        """
        taken = {name: x[:, :, use] for name, x in source.items()}
        ghost = self.ghost_state(
            taken,
            obstacle.spec,
            normal_axis=normal_axis,
            floor=self.numeric.floor,
            wall_velocity=obstacle.wall_velocity,
        )
        out = {name: x.clone() for name, x in target.items()}
        for name, value in ghost.items():
            if name in out:
                out[name][:, :, use] = value
        return out

    @staticmethod
    def ghost_observables(
        rho: Tensor,
        u: Tensor,
        T: Tensor,
        spec: WallSpec,
        *,
        reversed_axes: Sequence[int],
        floor: float,
        wall_velocity: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Compute the density, the velocity and the temperature of the cell past a wall.

        The wall reflects the cell ``(rho, u, T)``. The velocity along *reversed_axes* is the one
        that puts the velocity of the wall at the face. The temperature is the one that puts the
        temperature of the wall at the face. An adiabatic wall keeps the temperature of the cell.

        Args:
            rho: The density of the cell.
            u: The velocity of the cell, shape ``(B, D, M)``.
            T: The temperature of the cell.
            spec: What the wall does.
            reversed_axes: The velocity axes that the reflection reverses.
            floor: The positivity floor of the temperature.
            wall_velocity: The velocity of the wall, shape ``(D,)``, or ``None`` for a wall at rest.

        Returns:
            The density, the velocity and the temperature of the ghost.
        """
        axes = list(reversed_axes)
        u_g = u.clone()
        u_g[:, axes] = -u[:, axes]
        if wall_velocity is not None:
            u_g[:, axes] += 2.0 * wall_velocity[axes].view(1, -1, *(1,) * (u.ndim - 2))
        if spec.thermal == "adiabatic":
            return rho, u_g, T
        assert spec.wall_temperature is not None
        T_w = spec.wall_temperature
        # The image that puts the wall's temperature at the face is `2 T_w - T`, which a
        # gas hotter than twice the wall takes to zero (its density factor below
        # diverges). Above the wall it is `T_w^2 / T` instead: the same value and slope
        # at `T = T_w`, positive for any `T`. (Below the wall the image is at most
        # `2 T_w`; the same extension there makes a cold cell's ghost far hotter.)
        T_cell = torch.clamp(T, min=floor)
        T_g = torch.where(T_cell > T_w, T_w * T_w / T_cell, 2.0 * T_w - T_cell)
        # A wall that is not the gas's temperature sends back what it receives: the
        # mass flux of a gas at rest goes as ``rho sqrt(T)``, so the ghost has the
        # density that keeps a wall impermeable to a gas at rest (Maxwell's diffuse
        # reflection). Only approximately in a flow: see the module notes.
        return rho * torch.sqrt(T / T_g), u_g, T_g

    def ghost_state(
        self,
        source: Mapping[str, Tensor],
        spec: WallSpec,
        *,
        normal_axis: int,
        floor: float,
        wall_velocity: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """
        Build the cell past the wall that reflects the cells *source*.

        The result has the observables of the ghost and its populations by label.
        Each *source* tensor has shape ``(B, C, M)``. A *source* without a density, as a tangential
        neighbor, has the zeroth moment of the mass population for it.

        Args:
            source: The observables and the populations of the cells to reflect, by name.
            spec: What the wall does.
            normal_axis: The index of the normal axis of the face.
            floor: The positivity floor of the temperature.
            wall_velocity: The velocity of the wall, shape ``(D,)``, or ``None`` for a wall at rest.

        Returns:
            The observables and the populations of the ghost cells, by name.
        """
        kinetics = self.kinetics
        u, T = source["velocity"], source["temperature"]
        mass = kinetics.populations.mass_observable
        rho = (
            source[mass]
            if mass in source
            else source[kinetics.populations.mass_label].sum(dim=1, keepdim=True)
        )
        reversed_axes = (
            tuple(range(u.shape[1]))
            if spec.momentum == "stationary_noslip"
            else (normal_axis,)
        )
        rho_g, u_g, T_g = self.ghost_observables(
            rho,
            u,
            T,
            spec,
            reversed_axes=reversed_axes,
            floor=floor,
            wall_velocity=wall_velocity,
        )
        frame_s = kinetics.frame_of(u, T, floor=floor)
        frame_g = kinetics.frame_of(u_g, T_g, floor=floor)
        ghost = {"velocity": u_g, "temperature": T_g}
        if mass in source:
            ghost[mass] = rho_g
        for population in kinetics.populations.populations:
            lattice = kinetics.lattice_for(population.grad_contract)
            if spec.reconstruction == "halfway":
                ghost[population.label] = source[population.label][
                    :, lattice.reflected_nodes(reversed_axes)
                ]
                continue
            zeroth = rho_g
            if population.label == kinetics.populations.energy_label:
                # the energy the cell's population holds, scaled with the ghost's
                # ``rho T`` (unchanged for an adiabatic wall: the non-equilibrium part
                # of the energy is reflected too)
                zeroth = (
                    source[population.label].sum(dim=1, keepdim=True)
                    * (rho_g * T_g)
                    / torch.clamp(rho * T, min=floor)
                )
            ghost[population.label] = reconstruct_ghost_populations(
                source[population.label],
                lattice=lattice,
                max_order=GHOST_ORDER[spec.thermal][population.grad_contract],
                u_stencil=frame_s.velocity,
                T_fluid=frame_s.temperature,
                u_ghost=frame_g.velocity,
                T_ghost=frame_g.temperature,
                zeroth=zeroth,
            )
        return ghost

    # ------------------------------------------------------- a semi-Lagrangian read

    def refuse_for_semi_lagrangian(self) -> None:
        """
        Refuse what the stencil of a face past a wall does not do.

        The stencil does not do a specular wall. The ghost of a cell that the diagonal of a
        corner reflects has no normal.

        Raises:
            ValueError: If an obstacle has a wall that is not no slip.
        """
        for obstacle in self.bound_obstacles:
            name = "" if obstacle.geometry is None else obstacle.geometry.name or ""
            if obstacle.spec.momentum != "stationary_noslip":
                raise ValueError(
                    f"obstacle {name!r}: a wall of the semi-Lagrangian transport is no slip; "
                    f"{obstacle.spec.momentum!r} needs the wall's normal at each ghost cell, "
                    "which a stencil past a corner does not have"
                )

    def ghost_moments(
        self,
        fields: Fields,
        moments: Mapping[str, Moments],
        frames: FrameMap,
        *,
        radius: int,
    ) -> dict[str, Moments]:
        """
        Replace the moments of the solid cells in a window with those of their ghosts.

        *moments* are the raw moments ``(B, *spatial)`` of the cells of each population, by label
        and exponent. The solid cells that a window of *radius* reads get the raw moments of their
        ghost cells. A ghost is the reflection of the fluid cell that the solid cell
        mirrors (:func:`mirror_sources`). The face pass makes it the same way
        (:meth:`ghost_state`). A read of the semi-Lagrangian transport then finds a wall as a
        window of cells.

        Args:
            fields: The carrier. It holds the populations of every cell.
            moments: The raw moments of the populations of the cells, by label and exponent.
            frames: The frame map of the run.
            radius: The radius of the window, in cells.

        Returns:
            The moments, with the solid cells that the window reads replaced.
        """
        if radius not in self.mirrors:
            self.mirrors[radius] = mirror_sources(self.solid, radius)
        dst, src = self.mirrors[radius]
        out = {label: dict(m) for label, m in moments.items()}
        if dst.numel() == 0:
            return out
        owner = self.ids.flatten()[dst] - 1
        written: set[tuple[str, tuple[int, ...]]] = set()
        for index, obstacle in enumerate(self.bound_obstacles):
            mine = owner == index
            if not bool(mine.any()):
                continue
            cells, mirrored = dst[mine], src[mine]
            carried_by_label = self.reflected_moments(
                fields, frames, mirrored, obstacle
            )
            for label, carried in carried_by_label.items():
                for exponent, value in moments[label].items():
                    if (label, exponent) not in written:
                        out[label][exponent] = value.clone()
                        written.add((label, exponent))
                    out[label][exponent].view(value.shape[0], -1)[:, cells] = carried[
                        exponent
                    ]
        return out

    def reflected_moments(
        self,
        fields: Fields,
        frames: FrameMap,
        mirrored: Tensor,
        obstacle: FiniteVolumeBoundObstacle,
    ) -> dict[str, Moments]:
        """
        Compute the raw moments of the ghost cells that reflect the cells *mirrored*.

        The ghost cells are those of *obstacle*. The cells *mirrored* are at flat indices.

        Args:
            fields: The carrier with the populations and the observables.
            frames: The frame map of the run.
            mirrored: The flat indices of the fluid cells that the ghosts reflect.
            obstacle: The obstacle whose wall reflects.

        Returns:
            The raw moments of each population, by label.
        """
        kinetics = self.kinetics
        observables = fields.observables
        # the density is the mass the populations hold now, which a sweep of an earlier
        # axis has changed; the velocity and the temperature are those of the cells
        source = {
            name: observables[name].flatten(2)[:, :, mirrored]
            for name in ("velocity", "temperature")
        }
        for label in kinetics.populations.labels:
            source[label] = fields.dists[label].flatten(2)[:, :, mirrored]
        ghost = self.ghost_state(
            source,
            obstacle.spec,
            normal_axis=0,
            floor=self.numeric.floor,
            wall_velocity=obstacle.wall_velocity,
        )
        frame = kinetics.frame_of(
            ghost["velocity"], ghost["temperature"], floor=self.numeric.floor
        )
        return {
            population.label: frames.stencil_entries(
                ghost[population.label],
                frame,
                dim=1,
                grad_contract=population.grad_contract,
            )
            for population in kinetics.populations.populations
        }

    def ghost_neighbours(
        self,
        observables: Mapping[str, Tensor],
        axis: int,
        beyond: Neighbours,
        *,
        periodic: bool,
    ) -> Neighbours:
        """
        Put the ghost cell of the wall into *beyond* where the cell past it is solid.

        *beyond* holds the observables of the cell past the lower and the upper face of each cell
        along *axis*. Where that cell is solid, the ghost cell of the wall replaces it. The ghost
        is the reflection of the cell itself, which a split flux reads as the other side of the
        face. A face of the domain that is not periodic keeps its own condition.

        Args:
            observables: The observables of the cells.
            axis: The index of the axis.
            beyond: The observables of the cell past each lower and upper face along *axis*.
            periodic: Whether the axis is periodic.

        Returns:
            The neighbours with the ghost cells of the walls.
        """
        floor = self.numeric.floor
        out = {"lower": dict(beyond.lower), "upper": dict(beyond.upper)}
        for side, step in (("lower", 1), ("upper", -1)):
            neighbour = self.ids.roll(step, axis)
            if not periodic:
                edge: list[slice | int] = [slice(None)] * self.ids.ndim
                edge[axis] = 0 if side == "lower" else -1
                neighbour[tuple(edge)] = 0
            for index, obstacle in enumerate(self.bound_obstacles):
                faces = (
                    ((neighbour == index + 1) & ~self.solid).unsqueeze(0).unsqueeze(0)
                )
                if not bool(faces.any()):
                    continue
                rho, u, T = self.ghost_observables(
                    observables[self.kinetics.populations.mass_observable],
                    observables["velocity"],
                    observables["temperature"],
                    obstacle.spec,
                    reversed_axes=range(observables["velocity"].shape[1]),
                    floor=floor,
                    wall_velocity=obstacle.wall_velocity,
                )
                for name, ghost in (
                    (self.kinetics.populations.mass_observable, rho),
                    ("velocity", u),
                    ("temperature", T),
                ):
                    out[side][name] = torch.where(faces, ghost, out[side][name])
        return Neighbours(lower=out["lower"], upper=out["upper"])

    def wall_faces(self, axis: int, *, periodic: bool) -> WallFaces:
        """
        Find the faces of *axis* with the gas on one side and a solid cell on the other.

        There are ``n + 1`` faces. A flux-form read removes the mass flux of these faces
        (:class:`WallFaces`). A wall is impermeable. The stencil of a face past a corner of a
        staircase obstacle is not the mirror image that makes it so for a flat one. The cell past
        an end of an axis that is not periodic is a ghost cell of the gas.

        Args:
            axis: The index of the axis.
            periodic: Whether the axis is periodic.

        Returns:
            The faces with the fluid on the left and the faces with the fluid on the right.
        """
        n = self.ids.shape[axis]
        if periodic:
            ends = (self.ids.narrow(axis, n - 1, 1), self.ids.narrow(axis, 0, 1))
        else:
            ends = (torch.zeros_like(self.ids.narrow(axis, 0, 1)),) * 2
        before = torch.cat((ends[0], self.ids), dim=axis) > 0
        after = torch.cat((self.ids, ends[1]), dim=axis) > 0
        return WallFaces(fluid_left=~before & after, fluid_right=before & ~after)

    # ------------------------------------------------------------------ the rest state

    def rest(self, observables: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Compute the observables that the solid cells hold between steps.

        The solid cells hold the mean density and the mean temperature of the fluid, and no
        velocity. Any state would do, because every face pass overwrites the cells that it reads.
        A state in the range of the fluid keeps the solid cells out of the eyes of the
        time-stepping policy and the CFL.

        Args:
            observables: The observables of the cells.

        Returns:
            The observables with the solid cells at rest.
        """
        solid = self.solid
        mass = self.kinetics.populations.mass_observable
        rho, T = observables[mass], observables["temperature"]
        count = (~solid).sum().clamp(min=1)
        out: dict[str, Tensor] = {}
        for name, values in ((mass, rho), ("temperature", T)):
            # what a step left in a solid cell is no state (a mask product would carry
            # a non-finite one into the mean, and so into every solid cell)
            mean = (
                torch.where(solid, torch.zeros_like(values), values).sum(
                    dim=tuple(range(2, values.ndim)), keepdim=True
                )
                / count
            )
            out[name] = torch.where(solid, mean, values)
        u = observables["velocity"]
        out["velocity"] = torch.where(solid, torch.zeros_like(u), u)
        return out
