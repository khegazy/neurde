# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``WallManager``: the owner of the obstacle walls of an LBM run.

The LBM solver owns one manager. The manager composes what the sibling modules define:
the link sets, the wall conditions and the fixed regions. It builds one policy for each
obstacle and applies the policies once per step after the stream.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from neurde.config.common.walls import WallConditionConfig
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, obstacle_field
from neurde.ibm.fixed_region import (
    FixedEquilibriumRegion,
    resolve_fixed_region_observables,
)
from neurde.io.rollout.geometry_metadata import (
    BoundaryOverlay,
    compose_surface_style,
    style_of,
)
from neurde.normalization.units_norm import convert_number
from neurde.obstacles.bound import BoundObstacle
from neurde.obstacles.geometry import (
    BaseObstacle,
    PosedObstacle,
    RigidWall,
    resolve_geometry_id,
)
from neurde.obstacles.identity import (
    CENTER_SUFFIX,
    VELOCITY_SUFFIX,
    obstacle_dimensions,
    obstacle_id_of,
    obstacle_output_key,
)
from neurde.obstacles.pose import (
    ObstaclePose,
    apply_absolute_center_components,
    wall_velocity_from_components,
)
from neurde.obstacles.transfer import CellTransfer
from neurde.solver.lbm.boundaries.boundary_ops import channel_weights
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    link_flux_shares,
)
from neurde.solver.lbm.boundaries.walls.bouzidi import BouzidiContext
from neurde.solver.lbm.boundaries.walls.conditions.free_slip import (
    FreeSlip,
)
from neurde.solver.lbm.boundaries.walls.conditions.magnetic import (
    MagneticWall,
)
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    AdiabaticWall,
    IsothermalWall,
    RobinWall,
)
from neurde.solver.lbm.boundaries.walls.links import (
    BoundaryLinkSet,
    ThinWallLinks,
    extract_fluid_solid_links,
    thin_wall_links,
)
from neurde.utils.cell_set import CellSet

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.solver.lbm.solver import LBMSolver


def _first_set(*values: float | None) -> float | None:
    """The first value that is not ``None``."""
    for value in values:
        if value is not None:
            return value
    return None


@dataclass
class LBMBoundObstacle(BoundObstacle):
    """
    An obstacle with the links and conditions of its wall on the lattice.

    Args:
        geometry: The obstacle geometry.
        spec: The wall condition of the case for this obstacle.
        links: The fluid-solid links. ``None`` until the manager builds them.
        momentum: The momentum condition.
        thermal: The thermal condition. ``None`` when the wall has none.
        magnetic: The magnetic wall. ``None`` in a run without a magnetic population.
        fixed_region: The volume that is held at equilibrium.
        thin_wall: The links across a thin wall.
        wall_velocity: Velocity of the wall, as in
            :class:`~neurde.obstacles.bound.BoundObstacle`.
        driven: Parameters that a runtime control set on the geometry, as in
            :class:`~neurde.obstacles.bound.BoundObstacle`.
    """

    spec: WallConditionConfig
    links: BoundaryLinkSet | None = None
    momentum: StationaryNoSlip | FreeSlip | None = None
    thermal: IsothermalWall | AdiabaticWall | RobinWall | None = None
    magnetic: MagneticWall | None = None
    fixed_region: FixedEquilibriumRegion | None = None
    thin_wall: ThinWallLinks | None = None

    def set_wall_velocity(self, wall_velocity: torch.Tensor) -> None:
        """
        Set the wall velocity on the obstacle and on the conditions that read it.

        Args:
            wall_velocity: The new velocity of the wall, shape ``(D,)``, in cells per
                step.
        """
        self.wall_velocity = wall_velocity
        if isinstance(self.momentum, StationaryNoSlip):
            self.momentum.wall_velocity = wall_velocity


class WallManager(nn.Module):
    """
    Owner of the post-stream solid boundary policies of a list of obstacle geometries.

    Build it in the context of the run. The numeric is ``context.numeric``. Call
    :meth:`setup` once the lattice of the solver exists. Then call
    :meth:`apply_post_stream` once per step, after the domain conditions and the stream.

    Args:
        obstacles: The obstacle geometries of the case. ``None`` means no obstacle.
        context: The context of the run.
    """

    @classmethod
    def variables(cls, D: int, ids: Sequence[str] = ()) -> tuple[VariableSpec, ...]:
        """
        Declare the variables that the obstacles record: cell masks and obstacle poses.

        The masks are outputs. The compiled ``bulk_mask`` of the solver follows the
        fluid mask, and the loss mask that a training run applies is the same field.
        Both change as the obstacles move. A mask is not a quantity, so neither carries
        a unit. Neither is recorded under ``obstacles/``: the geometry of the file holds
        the same cells, once for each frame whose masks changed, and a dataset reads
        the fluid mask from there.

        A pose is an output for a different reason. The position and the velocity of a
        moving or driven obstacle cannot be recovered from the fields it shaped, so the
        manager records them. They are named after the obstacle. The caller therefore
        passes the ids, and the manager does not discover them on the first write.

        Args:
            D: Number of spatial dimensions.
            ids: The ids of the obstacles.

        Returns:
            The specs of the two masks and, for each obstacle, its centre and its
            velocity.
        """
        specs = [
            obstacle_field(
                "solid_mask",
                D,
                owner=cls.__name__,
                frame_policy="passthrough",
                record=False,
            ),
            obstacle_field(
                "fluid_mask",
                D,
                owner=cls.__name__,
                frame_policy="passthrough",
                record=False,
            ),
        ]
        for obstacle_id in ids:
            specs.append(
                obstacle_field(
                    obstacle_output_key(obstacle_id, CENTER_SUFFIX),
                    D,
                    owner=cls.__name__,
                    kind="pose",
                    record=True,
                )
            )
            specs.append(
                obstacle_field(
                    obstacle_output_key(obstacle_id, VELOCITY_SUFFIX),
                    D,
                    owner=cls.__name__,
                    kind="pose",
                    record=True,
                )
            )
        return tuple(specs)

    def declare_units(self) -> None:
        """
        Add the masks and the pose of every obstacle to the units of the context.

        The poses are named after the obstacles that this manager holds. The instance
        therefore declares them.
        """
        ctx = self.context
        ids = tuple(
            obstacle_id_of(geometry, index)
            for index, geometry in enumerate(self.raw_obstacles)
        )
        ctx.declare(
            type(self).variables(ctx.grid.D, ids),
            {
                # Which cells are solid or fluid: a pure number, recorded as such.
                **dict.fromkeys(("solid_mask", "fluid_mask")),
                **obstacle_dimensions(ids),
            },
        )

    def publish(self, fields: Fields) -> None:
        """
        Put the masks and the poses on the carrier.

        ``setup`` runs before any carrier exists. The grid has to be masked before an
        initial condition can be painted on it. The manager therefore holds the masks
        until there is somewhere to put them. From the first carrier on, every reader
        reads the carrier and not the manager.

        Args:
            fields: The carrier to write to.
        """
        obstacles = fields.obstacles
        if self.solid_mask is not None and self.fluid_mask is not None:
            obstacles["solid_mask"] = self.solid_mask
            obstacles["fluid_mask"] = self.fluid_mask
        for index, bound in enumerate(self.bound_obstacles):
            geometry = bound.geometry
            obstacle_id = obstacle_id_of(geometry, index)
            if isinstance(geometry, PosedObstacle):
                obstacles[obstacle_output_key(obstacle_id, CENTER_SUFFIX)] = (
                    geometry.center
                )
            if bound.wall_velocity is not None:
                obstacles[obstacle_output_key(obstacle_id, VELOCITY_SUFFIX)] = (
                    bound.wall_velocity
                )

    def __init__(
        self, obstacles: Sequence[BaseObstacle] | None, context: NeurdeContext
    ) -> None:
        super().__init__()
        self.raw_obstacles: list[BaseObstacle] = list(obstacles or [])
        self.bound_obstacles: list[LBMBoundObstacle] = []
        self.solid_mask: torch.Tensor | None = None
        self.fluid_mask: torch.Tensor | None = None
        self._opposite: torch.Tensor | None = None
        self._setup_done = False
        self.context = context
        self.declare_units()

    @property
    def numeric(self) -> Numeric:
        """The run's precision and device."""
        return self.context.numeric

    def setup(self, solver: LBMSolver) -> None:
        """
        Build the link sets and the wall conditions of every obstacle.

        Call it once the lattice of the solver exists. A later call rebuilds the walls
        from the masks of the geometries. It keeps the driven parameters and the wall
        velocities of the previous obstacles.

        A ``link_bounce_back`` obstacle gets thin-wall links. A ``fixed_equilibrium``
        obstacle gets a fixed region. A ``solid_wall`` obstacle gets links and the
        momentum, magnetic, thermal and fixed-interior policies. The method also sets the
        solid and fluid masks.

        Args:
            solver: The LBM solver, whose lattice exists.

        Raises:
            NotImplementedError: If a thin wall meets a magnetic population, or a
                free-slip wall meets a decomposed grid.
            TypeError: If a ``link_bounce_back`` obstacle is not a ``RigidWall``.
            ValueError: If a Robin wall has neither an equilibrium temperature nor an
                initial temperature.
        """
        lattice = solver.lattice
        units = lattice.integer_links
        self._opposite = lattice.opposite_channels
        previous = self.bound_obstacles
        self.bound_obstacles = []
        solid = None

        for geometry in self.raw_obstacles:
            spec = geometry.boundary_spec
            bound = LBMBoundObstacle(geometry=geometry, spec=spec)
            type_name = spec.type

            if type_name == "link_bounce_back":
                if "Gmag" in solver.dist_labels:
                    raise NotImplementedError(
                        "a thin wall has no magnetic wall: its links are not a "
                        "link set the magnetic population is bounced over"
                    )
                if not isinstance(geometry, RigidWall):
                    raise TypeError(
                        "link_bounce_back is a thin-wall policy and needs a RigidWall, "
                        f"not {type(geometry).__name__}"
                    )
                bound.thin_wall = thin_wall_links(
                    axis=geometry.axis,
                    position=geometry.position,
                    start=geometry.start,
                    end=geometry.end,
                    spatial_grid=geometry.spatial_grid,
                    units=units,
                    opposite=self._opposite,
                    device=geometry.numeric.device,
                )
            else:
                mask = geometry.mask
                if solid is None:
                    solid = mask.clone()
                else:
                    solid = solid | mask

                if type_name == "fixed_equilibrium":
                    density, temperature, velocity = resolve_fixed_region_observables(
                        solver,
                        spec,
                        mass_observable=solver.physics.populations.mass_observable,
                    )
                    bound.fixed_region = FixedEquilibriumRegion(
                        mask=mask,
                        device=self.numeric.device,
                        dtype=self.numeric.dtype,
                        mass_observable=solver.physics.populations.mass_observable,
                        energy=solver.physics.populations.energy_label,
                        density=density,
                        temperature=temperature,
                        velocity=velocity,
                    )
                elif type_name == "solid_wall":
                    links = extract_fluid_solid_links(
                        mask,
                        units,
                        opposite=self._opposite,
                        domain_decomposition=solver.context.layout,
                    )
                    bound.links = links
                    if spec.reconstruction != "halfway":
                        raise ValueError(
                            "the LBM walls are halfway links: wall.reconstruction "
                            f"{spec.reconstruction!r} is a wall of the finite-volume solver"
                        )
                    wall_geometry = spec.geometry
                    bouzidi_ctx = (
                        BouzidiContext.from_solver(
                            solver, degree=spec.interpolation_degree
                        )
                        if wall_geometry == "bouzidi"
                        else None
                    )
                    if bouzidi_ctx is not None:
                        bouzidi_ctx.assign_fractions(geometry, links)
                    dd_layout = solver.context.layout
                    dd = (
                        dd_layout
                        if dd_layout is not None and dd_layout.enabled
                        else None
                    )
                    if spec.momentum == "free_slip":
                        if solver.context.layout.enabled:
                            raise NotImplementedError(
                                "a free-slip wall is not wired for a decomposed grid"
                            )
                    bound.momentum = StationaryNoSlip(
                        links=links,
                        device=self.numeric.device,
                        dtype=self.numeric.dtype,
                        apply_ladd_correction=spec.apply_ladd_correction,
                        wall_geometry=wall_geometry,
                        bouzidi=bouzidi_ctx,
                        lattice=lattice,
                        domain_decomposition=dd,
                    )
                    bound.magnetic = self._magnetic_wall(solver, spec, links)
                    if spec.interior == "fixed_equilibrium":
                        bound.fixed_region = self._fixed_interior(solver, spec, mask)
                    flux_weights = channel_weights(lattice, None)[0]
                    thermal = self._thermal_policy(solver, spec)
                    if thermal == "none":
                        bound.thermal = None
                    elif thermal == "isothermal":
                        bound.thermal = IsothermalWall(
                            links=links,
                            wall_geometry=wall_geometry,
                            lattice_units=units.to(dtype=self.numeric.dtype),
                            domain_decomposition=dd,
                        )
                    elif thermal == "adiabatic":
                        bound.thermal = AdiabaticWall(
                            links=links,
                            flux_share=link_flux_shares(links, flux_weights),
                            wall_geometry=wall_geometry,
                            lattice_units=units.to(dtype=self.numeric.dtype),
                            domain_decomposition=dd,
                            wall_flux=convert_number(
                                solver.context.units,
                                "temperature_flux",
                                spec.wall_flux or 0.0,
                            ),
                        )
                    elif thermal == "robin":
                        ic = solver.context.initial_conditions
                        k_r_case = spec.reaction_rate
                        assert k_r_case is not None  # WallConditionConfig requires it
                        k_r = convert_number(solver.context.units, "velocity", k_r_case)
                        t_eq = _first_set(
                            spec.equilibrium_temperature,
                            spec.wall_temperature,
                            ic.get("temperature"),
                        )
                        if t_eq is None:
                            raise ValueError(
                                "robin wall requires equilibrium_temperature "
                                "or initial_conditions.temperature"
                            )
                        t_eq_lat = solver.scalar_to("temperature", t_eq)
                        bound.thermal = RobinWall(
                            links=links,
                            flux_share=link_flux_shares(links, flux_weights),
                            reaction_rate=k_r,
                            equilibrium_temperature=float(t_eq_lat.item()),
                            wall_geometry=wall_geometry,
                            lattice_units=units.to(dtype=self.numeric.dtype),
                            domain_decomposition=dd,
                        )

            self.bound_obstacles.append(bound)

        for bound in self.bound_obstacles:
            if bound.spec.type == "solid_wall" and bound.spec.momentum == "free_slip":
                assert solid is not None
                bound.momentum = FreeSlip.build(bound.geometry.mask, solid, lattice)
        for bound, before in zip(self.bound_obstacles, previous):
            bound.driven = before.driven
            if before.wall_velocity is not None:
                bound.set_wall_velocity(before.wall_velocity)

        if solid is None and self.bound_obstacles:
            # Thin walls only: no volumetric solid.
            spatial = tuple(self.bound_obstacles[0].geometry.spatial_grid)
            solid = torch.zeros(spatial, dtype=torch.bool, device=self.numeric.device)
        if solid is not None:
            self.solid_mask = solid
            self.fluid_mask = ~solid

        self._setup_done = True

    def _thermal_policy(self, solver: LBMSolver, spec: WallConditionConfig) -> str:
        """The thermal policy of a wall: the spec's, else the physics' own."""
        has_energy = solver.physics.populations.energy_label is not None
        thermal = spec.thermal or ("isothermal" if has_energy else "none")
        if (
            spec.thermal == "isothermal"
            and spec.wall_temperature is not None
            and spec.interior != "fixed_equilibrium"
        ):
            raise ValueError(
                "a halfway isothermal wall is bounce-back and does not hold "
                "wall_temperature: drop wall_temperature, or give the obstacle "
                "interior: fixed_equilibrium, whose cells hold it"
            )
        if thermal != "none" and not has_energy:
            raise ValueError(
                f"a solid_wall with thermal: {thermal} sets the wall's temperature or "
                "heat flux on the energy population, and "
                f"{type(solver.physics).__name__} has none "
                f"(populations {solver.dist_labels}); write thermal: none "
                "or leave it unwritten"
            )
        return thermal

    def _fixed_interior(
        self, solver: LBMSolver, spec: WallConditionConfig, mask: torch.Tensor
    ) -> FixedEquilibriumRegion:
        """
        The obstacle's cells held at equilibrium.

        The temperature is the wall temperature when the spec gives one.

        Returns:
            The fixed region.
        """
        interior_spec = spec
        if spec.temperature is None and spec.wall_temperature is not None:
            interior_spec = spec.model_copy(
                update={"temperature": spec.wall_temperature}
            )
        density, temperature, velocity = resolve_fixed_region_observables(
            solver,
            interior_spec,
            mass_observable=solver.physics.populations.mass_observable,
        )
        return FixedEquilibriumRegion(
            mask=mask,
            device=self.numeric.device,
            dtype=self.numeric.dtype,
            mass_observable=solver.physics.populations.mass_observable,
            energy=solver.physics.populations.energy_label,
            density=density,
            temperature=temperature,
            velocity=velocity,
        )

    def _magnetic_wall(
        self, solver: LBMSolver, spec: WallConditionConfig, links: BoundaryLinkSet
    ) -> MagneticWall | None:
        """
        The wall of the magnetic population over *links*.

        Returns:
            The wall, or ``None`` for a run without a magnetic population.

        Raises:
            ValueError: If the spec and the physics disagree on a magnetic wall, or
                ``wall_field`` has the wrong number of components.
            NotImplementedError: If the domain is decomposed.
        """
        physics = type(solver.physics).__name__
        if "Gmag" not in solver.dist_labels:
            if spec.magnetic is not None:
                raise ValueError(
                    f"wall.magnetic is the wall of a magnetic population, which {physics} "
                    "does not have"
                )
            return None
        if spec.magnetic is None:
            raise ValueError(
                f"an obstacle in a {physics} run has to say what its wall does to the "
                "magnetic field: wall.magnetic: conducting | insulating"
            )
        domain = solver.context.layout
        if domain is not None and domain.enabled:
            raise NotImplementedError(
                "a magnetic wall is not supported on a decomposed domain"
            )
        dim = solver.context.grid.D
        field = spec.wall_field if spec.wall_field is not None else [0.0] * dim
        if len(field) != dim:
            raise ValueError(f"wall_field has {len(field)} components; need {dim}")
        return MagneticWall(
            links=links,
            kind=spec.magnetic,
            weights=self.numeric.tensor(solver.lattice.static_weights),
            wall_field=torch.stack(
                [solver.scalar_to("magnetic_field", v) for v in field]
            ),
        )

    def _apply_thin_wall_bb(
        self,
        solver: LBMSolver,
        dists: MutableMapping[str, torch.Tensor],
        bound: LBMBoundObstacle,
    ) -> MutableMapping[str, torch.Tensor]:
        wall = bound.thin_wall
        if wall is None:
            raise ValueError("a thin-wall bounce-back needs the links across the wall")
        for label in solver.dist_labels:
            dists[label] = wall.reflect(dists[label])
        return dists

    def _apply_fixed_region(
        self,
        solver: LBMSolver,
        bound: LBMBoundObstacle,
        fields: Fields,
    ) -> Fields:
        """Overwrite a volume after all link policies have consumed streamed values."""
        assert bound.fixed_region is not None

        labels = tuple(label for label in solver.dist_labels if label in fields.dists)
        return bound.fixed_region.apply(
            fields,
            equilibrium_for=lambda label: solver.equilibria[label],
            dist_labels=labels,
            solver=solver,
        )

    def apply_post_stream(
        self,
        solver: LBMSolver,
        fields: Fields,
    ) -> Fields:
        """
        Apply the wall policies of every obstacle to the streamed fields.

        The method visits each obstacle. A thin wall bounces its
        links back. A fixed equilibrium obstacle resets its volume. A ``solid_wall``
        obstacle applies its momentum condition to the mass population and its magnetic
        wall to ``Gmag``. It applies its thermal condition to the energy population.
        With no thermal policy, the energy population takes the momentum condition. A
        fixed interior resets the volume last.

        Args:
            solver: The LBM solver.
            fields: The fields after the stream.

        Returns:
            The fields, with the wall policies applied.

        Raises:
            KeyError: If the observables of a ``solid_wall`` obstacle lack the mass
                observable.
        """
        if not self._setup_done:
            self.setup(solver)
        for bound in self.bound_obstacles:
            type_name = bound.spec.type
            if type_name == "link_bounce_back":
                self._apply_thin_wall_bb(solver, fields.dists, bound)
                continue

            if type_name == "fixed_equilibrium":
                self._apply_fixed_region(solver, bound, fields)
                continue

            if type_name == "solid_wall":
                obs = fields.observables
                populations = solver.physics.populations
                mass = populations.mass_observable
                mass_label = populations.mass_label
                energy_label = populations.energy_label
                density = obs.get(mass)
                if density is None:
                    raise KeyError(f"solid_wall requires observables[{mass!r}]")
                lattice = solver.lattice
                weights = channel_weights(lattice, obs.get("temperature"))
                dists = fields.dists

                if mass_label in dists and bound.momentum is not None:
                    dists[mass_label] = bound.momentum.apply(
                        dists[mass_label],
                        density=density,
                        lattice_velocities=lattice.velocities,
                        weights=weights,
                    )
                if "Gmag" in dists and bound.magnetic is not None:
                    dists["Gmag"] = bound.magnetic.apply(dists["Gmag"])
                if energy_label is not None:
                    if isinstance(bound.thermal, (AdiabaticWall, RobinWall)):
                        # the physics imports what imports this module
                        from neurde.solver.lbm.physics.compressible_fluids import (
                            LBMCompressibleFluids,
                        )

                        physics = LBMCompressibleFluids.require(
                            solver.physics, reader="a thermal wall"
                        )
                        collided_density, collided_temperature = (
                            physics.get_collided_density_and_temperature(fields)
                        )
                        dists[energy_label] = bound.thermal.apply(
                            dists[energy_label],
                            temperature=collided_temperature,
                            energy_per_temperature_flux=(
                                physics.energy_population_per_temperature_flux(
                                    collided_density
                                )
                            ),
                        )
                    elif bound.thermal is None and bound.momentum is not None:
                        # No thermal policy: the momentum condition's mirror on G.
                        dists[energy_label] = bound.momentum.apply(
                            dists[energy_label],
                            density=density,
                            lattice_velocities=lattice.velocities,
                            weights=weights,
                        )
                    elif bound.thermal is not None:
                        dists[energy_label] = bound.thermal.apply(dists[energy_label])
                if bound.spec.interior == "fixed_equilibrium":
                    self._apply_fixed_region(solver, bound, fields)
                continue

        return fields

    def refresh_bouzidi_fractions(self, solver: LBMSolver) -> None:
        """
        Recompute the Bouzidi ``q`` from the current geometry pose, without a remask.

        Use it when a continuous pose update leaves the discrete solid mask unchanged
        (sub-cell motion).

        Args:
            solver: The LBM solver.
        """
        if not self._setup_done:
            self.setup(solver)
        ctx = BouzidiContext.from_solver(solver)
        for bound in self.bound_obstacles:
            if bound.spec.geometry != "bouzidi":
                continue
            if bound.links is None or bound.links.is_empty():
                continue
            ctx.assign_fractions(bound.geometry, bound.links)

    def remask(
        self,
        solver: LBMSolver,
        old_solid: torch.Tensor,
        fields: Fields,
    ) -> Fields:
        """
        Rebuild the link tables on the new masks, and move the gas of the cells passed.

        The method rebuilds the link tables on the new masks of the obstacles. The
        covered cells hand their populations to their fluid neighbors, and the uncovered
        cells are filled by them (:class:`CellTransfer`). The fluid keeps its mass,
        momentum and energy. The observables follow from the new populations. The equilibria
        that the next collision relaxes toward follow on the cells that changed.

        Only an obstacle that :meth:`require_movable` accepts is driven. Every wall that
        moves here therefore carries its velocity into the gas.

        Args:
            solver: The LBM solver.
            old_solid: Boolean mask of the solid cells before the move, shape
                ``(*grid)``.
            fields: The fields. The method moves their gas in place.

        Returns:
            The fields.
        """
        self.setup(solver)
        assert self.solid_mask is not None
        transfer = CellTransfer.from_solids(old_solid, self.solid_mask)
        if transfer.moved:
            self._move_gas(solver, fields, transfer)
        solver.recording_geometry_changed()
        return fields

    def _move_gas(
        self, solver: LBMSolver, fields: Fields, transfer: CellTransfer
    ) -> None:
        """
        Move the populations of the cells that an obstacle passed.

        The observables and the equilibria on the cells that changed are made again.
        """
        populations = solver.physics.populations
        if not any(label in fields.dists for label in populations.labels):
            return  # the run's first control, before any population exists
        for label in populations.labels:
            if label in fields.dists:
                fields.dists[label] = transfer.spread(
                    transfer.hand_over(fields.dists[label])
                )
        solver.compute_observables(fields)
        cells = CellSet.from_mask(transfer.affected)
        for label in populations.labels:
            key = f"{label}eq"
            if key not in fields.dists:
                continue
            equilibrium = solver.equilibria[label].at_cells(
                fields.observables, cells, like=fields, context="WallManagerMove"
            )
            fields.dists[key] = cells.write(fields.dists[key], equilibrium)

    def cell_map_overlays(self) -> list[BoundaryOverlay]:
        """
        Build the geometry and condition layers for scalar diagnostic maps.

        The maps include the Newton iteration counts. Surface layers mark the fluid cells
        that take part in wall links. The momentum condition gives the color and the
        thermal condition gives the hatch. Interior layers hatch the inactive solid
        volumes when ``interior: fixed_equilibrium``. An open interior
        (``interior: active``) has no volume layer.

        Returns:
            The layers. The list is empty before :meth:`setup` has run.
        """
        if not self._setup_done:
            return []
        layers: list[BoundaryOverlay] = []
        for bound in self.bound_obstacles:
            type_name = bound.spec.type
            if type_name == "solid_wall":
                links = bound.links
                if links is not None and not links.is_empty():
                    style = compose_surface_style(
                        style_of(bound.momentum),
                        style_of(bound.thermal),
                    )
                    layers.append(
                        BoundaryOverlay(
                            mask=links.fluid_mask,
                            style=style,
                            kind="surface",
                        )
                    )
                if (
                    bound.spec.interior == "fixed_equilibrium"
                    and bound.fixed_region is not None
                ):
                    interior_style = style_of(bound.fixed_region)
                    if interior_style is not None and interior_style.fill_interior:
                        layers.append(
                            BoundaryOverlay(
                                mask=bound.fixed_region.mask,
                                style=interior_style,
                                kind="interior",
                            )
                        )
            elif type_name == "fixed_equilibrium" and bound.fixed_region is not None:
                interior_style = style_of(bound.fixed_region)
                if interior_style is not None and interior_style.fill_interior:
                    layers.append(
                        BoundaryOverlay(
                            mask=bound.fixed_region.mask,
                            style=interior_style,
                            kind="interior",
                        )
                    )
            elif type_name == "link_bounce_back":
                if bound.thin_wall is not None:
                    mask = bound.thin_wall.mask_below | bound.thin_wall.mask_above
                    layers.append(
                        BoundaryOverlay(
                            mask=mask,
                            style=StationaryNoSlip.DISPLAY,
                            kind="surface",
                        )
                    )
        return layers

    def resolve_geometry_id(self, obstacle_id: str) -> tuple[int, BaseObstacle]:
        """
        Resolve a control id, name, class name or index to ``(bound_index, geometry)``.

        Args:
            obstacle_id: The control id, the name, the class name or the index of the
                obstacle.

        Returns:
            The index of the bound obstacle and its geometry.

        Raises:
            KeyError: If the manager holds no bound obstacle.
        """
        if not self.bound_obstacles:
            raise KeyError("the walls have no bound obstacles")
        geometries = [bound.geometry for bound in self.bound_obstacles]
        index = resolve_geometry_id(geometries, obstacle_id)
        return index, geometries[index]

    def require_movable(self, index: int, name: str) -> None:
        """
        Refuse to drive an obstacle whose wall cannot move with it.

        A bounce-back wall has no wall velocity. Ladd's correction gives it one. It
        delivers about a seventh of the wall velocity at the temperatures that a gas
        runs at.

        Args:
            index: Index of the bound obstacle.
            name: Name of the obstacle, for the error message.

        Raises:
            TypeError: If the obstacle is not a ``solid_wall``.
            ValueError: If the wall has no Ladd correction.
        """
        bound = self.bound_obstacles[index]
        if bound.spec.type != "solid_wall":
            raise TypeError(f"obstacle {name!r} is a {bound.spec.type} and cannot move")
        if not bound.spec.apply_ladd_correction:
            raise ValueError(
                f"obstacle {name!r} moves and its wall has no Ladd correction: a wall "
                "that moves needs wall.apply_ladd_correction: true"
            )

    def _volumetric_solid(self) -> torch.Tensor:
        """The solid cells of the obstacles as their geometries hold them now."""
        solid = (
            torch.zeros_like(self.solid_mask) if self.solid_mask is not None else None
        )
        for geometry in self.raw_obstacles:
            if geometry.boundary_spec.type == "link_bounce_back":
                continue
            solid = geometry.mask if solid is None else solid | geometry.mask
        assert solid is not None
        return solid

    def _commit_geometry_motion(
        self,
        solver: LBMSolver,
        fields: Fields,
        *,
        old_solid: torch.Tensor,
        wall_velocities: dict[int, torch.Tensor],
    ) -> None:
        """
        Set the new wall velocities, and rebuild what the changed masks affect.

        When a mask moved, the method rebuilds the links and the gas of the cells that
        the obstacle passed. When only the sub-cell position of an obstacle changed, it
        recomputes the Bouzidi fractions.
        """
        for index, velocity in wall_velocities.items():
            self.bound_obstacles[index].set_wall_velocity(velocity)
        if torch.equal(old_solid, self._volumetric_solid()):
            self.refresh_bouzidi_fractions(solver)
            return
        self.remask(solver, old_solid, fields)

    def apply_control_poses(
        self,
        solver: LBMSolver,
        fields: Fields,
        *,
        updates: Mapping[str, Mapping[str, float]],
        velocities: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        """
        Apply absolute center updates to obstacles, with a remask if the mask changes.

        Args:
            solver: The LBM solver.
            fields: The fields.
            updates: The new center components of each obstacle, by control id. The
                components are on the global grid.
            velocities: The wall velocity components of each obstacle, by control id. An
                obstacle with none gets a wall at rest.

        Raises:
            TypeError: If an obstacle does not support ``pose.center`` updates.
        """
        if not updates:
            return
        velocities = velocities or {}
        assert self.solid_mask is not None
        old_solid = self.solid_mask.clone()
        wall_velocities: dict[int, torch.Tensor] = {}
        for obstacle_id, comps in updates.items():
            idx, geom = self.resolve_geometry_id(obstacle_id)
            if not isinstance(geom, PosedObstacle):
                raise TypeError(
                    f"{type(geom).__name__} does not support pose.center updates"
                )
            self.require_movable(idx, obstacle_id)
            apply_absolute_center_components(geom, comps, solver.context.layout)
            wall_velocities[idx] = wall_velocity_from_components(
                velocities.get(obstacle_id, {}),
                ndim=len(geom.spatial_grid),
                dtype=self.numeric.dtype,
                device=self.numeric.device,
            )
        self._commit_geometry_motion(
            solver, fields, old_solid=old_solid, wall_velocities=wall_velocities
        )

    def apply_control_geometry_params(
        self,
        solver: LBMSolver,
        fields: Fields,
        *,
        updates: Mapping[str, Mapping[str, float]],
        velocities: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        """
        Apply parametric geometry updates (radius, box corners) to obstacles that move.

        A wall with no velocity stated is at rest again if it had one, as the wall of a
        moved center is.

        Args:
            solver: The LBM solver.
            fields: The fields.
            updates: The new geometry parameters of each obstacle, by control id.
            velocities: The wall velocity components of each obstacle, by control id.
        """
        if not updates:
            return
        velocities = velocities or {}
        assert self.solid_mask is not None
        old_solid = self.solid_mask.clone()
        wall_velocities: dict[int, torch.Tensor] = {}
        for geometry_id, params in updates.items():
            idx, geom = self.resolve_geometry_id(geometry_id)
            self.require_movable(idx, geometry_id)
            geom.apply_params(params)
            self.bound_obstacles[idx].driven.update(params)
            vel_comps = velocities.get(geometry_id, {})
            if vel_comps or self.bound_obstacles[idx].wall_velocity is not None:
                # a wall with no velocity stated is at rest again, as a moved centre's is
                wall_velocities[idx] = wall_velocity_from_components(
                    vel_comps,
                    ndim=len(geom.spatial_grid),
                    dtype=self.numeric.dtype,
                    device=self.numeric.device,
                )
        self._commit_geometry_motion(
            solver, fields, old_solid=old_solid, wall_velocities=wall_velocities
        )

    def apply_wall_velocities(
        self, velocities: Mapping[str, Mapping[str, float]]
    ) -> None:
        """
        Set the wall velocity of obstacles by control id, without moving them.

        An example is a lid that slides along a fixed wall.

        Args:
            velocities: The wall velocity components of each obstacle, by control id.
        """
        for obstacle_id, components in velocities.items():
            idx, geom = self.resolve_geometry_id(obstacle_id)
            self.bound_obstacles[idx].set_wall_velocity(
                wall_velocity_from_components(
                    components,
                    ndim=len(geom.spatial_grid),
                    dtype=self.numeric.dtype,
                    device=self.numeric.device,
                )
            )

    def apply_pose(self, obstacle_id: str, pose: ObstaclePose) -> None:
        """
        Restore the pose of an obstacle from a simulation checkpoint.

        The method neither rebuilds the links nor refills the populations.
        :meth:`finalize_pose_snapshots` rebuilds the links.

        Args:
            obstacle_id: The control id, the name, the class name or the index of the
                obstacle.
            pose: The pose that the checkpoint holds.
        """
        idx, _ = self.resolve_geometry_id(obstacle_id)
        bound = self.bound_obstacles[idx]
        bound.restore_geometry(pose)
        if pose.velocity is not None:
            bound.set_wall_velocity(self.numeric.tensor(pose.velocity))

    def finalize_pose_snapshots(self, solver: LBMSolver) -> None:
        """
        Rebuild the walls on the restored poses.

        Args:
            solver: The LBM solver.
        """
        if self._setup_done and self.bound_obstacles:
            self.setup(solver)
