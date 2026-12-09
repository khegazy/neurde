# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The continuum IBM manager: markers, the body force and the combined energy source.

``ContinuumIBMManager`` places Lagrangian markers on the obstacle surfaces. It assembles
the direct-forcing body force and the energy source, and it applies the ghost-node
temperature fills. It also holds the blanked-interior masks and the control updates of
the obstacle poses and geometry.

The LBM and finite-volume manager subclasses add the coupling of each solver, and
``neurde.solver.base.obstacles`` imports the base. The file is separate because it is
solver-neutral. It takes an ``IBMSetupContext`` and reads ``Fields``, so both subclasses
share it.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.ibm.fixed_region import (
        FixedEquilibriumRegion,
    )
    from neurde.physics_schemes.common.capabilities import GasThermodynamics
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.base import BaseSolver

from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, obstacle_field
from neurde.ibm.context import IBMSetupContext
from neurde.ibm.dd import (
    required_continuum_ibm_halo,
    validate_continuum_ibm_halo_widths,
)
from neurde.ibm.delta import get_delta_kernel
from neurde.ibm.energy import (
    force_work_lagrangian,
    heat_source_lagrangian,
)
from neurde.ibm.forcing import (
    effective_boundary_positions,
    force_gain,
    interpolate_at_markers,
    multi_direct_surface_force,
    reconstruct_dirichlet_targets,
    solid_inward_shift,
    spread_from_markers,
)
from neurde.ibm.ghost_neumann import (
    apply_adiabatic_ghost_temperature,
    apply_dirichlet_fluid_temperature,
    apply_dirichlet_ghost_temperature,
    build_ghost_stencil,
)
from neurde.ibm.markers import (
    markers_for_geometry,
    radial_normal_velocity,
    rigid_rotation_velocity,
    rigid_rotation_velocity_field,
)
from neurde.ibm.mls import build_mls_stencil
from neurde.ibm.weights import calibrate_lagrangian_weights
from neurde.normalization.units_norm import convert_number
from neurde.obstacles.geometry import (
    PosedObstacle,
    resolve_geometry_id,
)
from neurde.obstacles.identity import (
    MARKERS_SUFFIX,
    obstacle_dimensions,
    obstacle_output_key,
)
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.obstacles.pose import (
    ObstaclePose,
    apply_absolute_center_components,
    wall_velocity_from_components,
)
from neurde.utils.tensor import NEIGHBOR_COUNT_DTYPE

VOLUME_FORCE_SHRINK = 1.0
"""
The distance, in cells, that the volume force keeps from the surface.

The one-cell shell is the cells under the surface markers. Then the volume force and the
surface force do not count the interface ring twice.
"""
# Thermal modes that assemble ``energy_ibm_source`` (need dual-pop ``G``).
_ENERGY_IBM_THERMAL = ("t_passive", "isothermal", "hybrid_neumann", "hybrid_dirichlet")
# Sharp ghost-node temperature fill (post-stream).
GHOST_THERMAL = ("hybrid_neumann", "hybrid_dirichlet")
# Modes that prescribe a wall temperature scalar.
_WALL_TEMPERATURE_THERMAL = ("isothermal", "hybrid_dirichlet")


class ContinuumIBMManager(nn.Module):
    """
    The grid-native continuum IBM: markers, ``assemble_sources`` and the DD halo checks.

    The coupling of each solver lives in a subclass: the LBM Guo source and blanked
    overwrite in
    :class:`~neurde.solver.lbm.continuum_ibm_manager.LBMContinuumIBMManager`, and the
    finite-volume observable momentum in
    :class:`~neurde.solver.finite_volume.continuum_ibm_manager.FiniteVolumeContinuumIBMManager`.

    Args:
        obstacles: The continuum IBM obstacles of the run. ``None`` means none.
        numeric: The device, precision and guard settings of the run.

    Attributes:
        mass_observable: The observable that the physics conserves. :meth:`setup` sets it.
        energy_label: The label of the population that carries the energy, or ``None``
            for a physics with none. :meth:`setup` sets it.
        obstacles: The obstacles of the run.
        numeric: The device, precision and guard settings of the run.
    """

    @classmethod
    def variables(cls, D: int, ids: Sequence[str] = ()) -> tuple[VariableSpec, ...]:
        """
        Declare the variables that an immersed obstacle adds to the run.

        Each obstacle adds its markers. These are the Lagrangian points that the
        obstacle is discretised into. They move with the obstacle and the manager
        rebuilds them when the obstacle changes shape. They are an output. The forcing
        that reaches the grid comes from them, and a reader cannot recover where they
        were from the fields they shaped.

        The momentum and energy sources are not here. An obstacle is one of two
        contributors to them, and :mod:`neurde.forcing.variables` declares them once for
        both.

        Args:
            D: The number of spatial dimensions.
            ids: The control ids of the obstacles.

        Returns:
            One marker variable for each obstacle id.
        """
        return tuple(
            obstacle_field(
                obstacle_output_key(obstacle_id, MARKERS_SUFFIX),
                D,
                owner=cls.__name__,
                kind="markers",
            )
            for obstacle_id in ids
        )

    def declare_units(self, ctx: NeurdeContext) -> None:
        """
        Add the markers of each obstacle to the units of a context.

        The solver calls this method right after it builds the manager.

        Args:
            ctx: The context of the run.
        """
        ids = tuple(obstacle.control_id for obstacle in self.obstacles)
        ctx.declare(
            type(self).variables(ctx.grid.D, ids),
            obstacle_dimensions(ids),
        )

    def publish_markers(self, fields: Fields) -> None:
        """
        Put the current marker positions of each obstacle on the carrier.

        An obstacle with no positions is skipped.

        Args:
            fields: The carrier. The method writes the positions to
                ``fields.obstacles``.
        """
        for obstacle in self.obstacles:
            positions = obstacle.positions
            if positions is None:
                continue
            key = obstacle_output_key(obstacle.control_id, MARKERS_SUFFIX)
            fields.obstacles[key] = positions

    mass_observable: str

    def __init__(
        self, obstacles: list[ContinuumIBMObstacle] | None, numeric: Numeric
    ) -> None:
        super().__init__()
        self.obstacles: list[ContinuumIBMObstacle] = list(obstacles or [])
        self.numeric = numeric
        self._solver_ref: weakref.ref[BaseSolver] | None = None
        self._dist_labels: tuple[str, ...] = ()
        self.energy_label: str | None = None

    def find_obstacle(self, obstacle_id: str) -> ContinuumIBMObstacle | None:
        """
        Return the obstacle that a control names, or ``None`` when it names none.

        Args:
            obstacle_id: The control id, the name, the class name or the index, as
                :func:`resolve_geometry_id` reads it.

        Returns:
            The obstacle, or ``None``.
        """
        try:
            index = resolve_geometry_id(
                [obstacle.geometry for obstacle in self.obstacles], obstacle_id
            )
        except KeyError:
            return None
        return self.obstacles[index]

    def require_obstacle(self, obstacle_id: str) -> ContinuumIBMObstacle:
        """
        Return the obstacle that a control names.

        Args:
            obstacle_id: The control id, the name, the class name or the index, as
                :func:`resolve_geometry_id` reads it.

        Returns:
            The obstacle.

        Raises:
            KeyError: If no obstacle matches. The message says how an obstacle is named.
        """
        obstacle = self.find_obstacle(obstacle_id)
        if obstacle is None:
            raise KeyError(
                f"no continuum IBM obstacle matching {obstacle_id!r}; "
                "set control_id / name or use class name / index"
            )
        return obstacle

    def apply_control_poses(
        self,
        *,
        centers: Mapping[str, Mapping[str, float]],
        velocities: Mapping[str, Mapping[str, float]],
        domain: DomainDecomposition,
    ) -> None:
        """
        Move the named obstacles to the given centers and refresh their markers.

        A center is absolute, in cells, on the global grid. An obstacle that has an
        entry in ``velocities`` has its markers move with it. That entry is its
        ``wall_velocity``.

        Args:
            centers: The new center of each obstacle id, as a mapping from a component
                name to a value.
            velocities: The velocity of each obstacle id, as a mapping from a component
                name to a value, in cells per step in the units of the solver.
            domain: The domain decomposition. It maps a global center into the local
                grid.

        Raises:
            TypeError: If the geometry of an obstacle does not support ``pose.center``
                updates.
        """
        for obstacle_id, components in centers.items():
            obstacle = self.require_obstacle(obstacle_id)
            geometry = obstacle.geometry
            if not isinstance(geometry, PosedObstacle):
                raise TypeError(
                    f"{type(geometry).__name__} does not support pose.center updates"
                )
            apply_absolute_center_components(geometry, components, domain)
            if obstacle_id in velocities:
                self._prescribe(obstacle, velocities[obstacle_id])
            self.rebuild_markers(obstacle)

    def apply_prescribed_velocities(
        self, velocities: Mapping[str, Mapping[str, float]]
    ) -> None:
        """
        Set the marker velocity of the named obstacles without moving them.

        An example is a plate that slides along a fixed wall.

        Args:
            velocities: The velocity of each obstacle id, as a mapping from a component
                name to a value, in cells per step in the units of the solver.
        """
        for obstacle_id, components in velocities.items():
            self._prescribe(self.require_obstacle(obstacle_id), components)

    def _prescribe(
        self, obstacle: ContinuumIBMObstacle, components: Mapping[str, float]
    ) -> None:
        obstacle.wall_velocity = wall_velocity_from_components(
            components,
            ndim=len(obstacle.geometry.spatial_grid),
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )

    def restore(self, poses: Mapping[str, ObstaclePose]) -> None:
        """
        Put the obstacles where a checkpoint had them and refresh their markers.

        Args:
            poses: The saved pose of each obstacle id.
        """
        for obstacle_id, pose in poses.items():
            obstacle = self.require_obstacle(obstacle_id)
            obstacle.restore_geometry(pose)
            if pose.velocity is not None:
                obstacle.wall_velocity = self.numeric.tensor(pose.velocity)
            self.rebuild_markers(obstacle)

    def apply_control_geometry_params(
        self,
        *,
        updates: Mapping[str, Mapping[str, float]],
        radius_dots: Mapping[str, float] | None = None,
    ) -> None:
        """
        Remask the geometry of the obstacles and refresh their markers.

        For ``params.radius`` schedules, ``radius_dots[id] = ΔR/Δt`` drives the marker
        velocity ``u_d = R_dot n_hat``, in addition to the translational
        ``wall_velocity``. The method first sets the ``radius_dot`` of every obstacle to
        0. It does nothing when ``updates`` is empty.

        Args:
            updates: The new geometry parameters of each obstacle id, as a mapping from
                a parameter name to a value.
            radius_dots: The rate of change ``ΔR/Δt`` of the radius of each obstacle id.
                A missing id counts as 0. ``None`` means none.
        """
        if not updates:
            return
        radius_dots = radius_dots or {}
        for obstacle in self.obstacles:
            obstacle.radius_dot = 0.0

        for obstacle_id, params in updates.items():
            obstacle = self.require_obstacle(obstacle_id)
            obstacle.geometry.apply_params(params)
            obstacle.driven.update(params)
            if "radius" in params:
                obstacle.radius_dot = radius_dots.get(obstacle_id, 0.0)
            self.rebuild_markers(obstacle)

    @property
    def supports_energy_ibm(self) -> bool:
        """
        Whether the physics has a population that carries the energy.

        Thermal IBM needs such a population.
        """
        return self.energy_label is not None

    def _validate_physics_thermal_support(self, *, physics_name: str) -> None:
        """Reject a thermal obstacle on a physics with no energy population."""
        if self.supports_energy_ibm:
            return
        thermal_obstacles = [
            b.control_id for b in self.obstacles if b.ibm.thermal in _ENERGY_IBM_THERMAL
        ]
        if not thermal_obstacles:
            return
        raise ValueError(
            "continuum IBM thermal modes (t_passive / isothermal / "
            "hybrid_neumann / hybrid_dirichlet) require a dual-pop physics "
            f"with an energy population (got {physics_name} for obstacles "
            f"{thermal_obstacles}). Use ibm.thermal: none for momentum-only IBM "
            "on weakly_compressible_isothermal_fluids / shallow_water / acoustic, "
            "or switch to compressible_fluids."
        )

    def setup(self, ctx: IBMSetupContext) -> None:
        """
        Place the markers and validate the DD and thermal support.

        The method is independent of the solver. It stores the mass observable, the
        population labels and the energy label. It validates the halo width under a
        decomposition. It sets the prescribed temperature, the wall flux and the angular
        velocity of each obstacle from its ``ibm`` options, converted from the case's
        units to lattice units. It places the markers and gives an
        obstacle a zero wall velocity if it has none. It clears the fixed region and
        builds the ghost stencil of an obstacle with a hybrid thermal mode.

        The checks that the method calls also raise ``ValueError``. A thermal obstacle
        on a physics with no energy population fails, and so does a halo that is too
        narrow for the window.

        Args:
            ctx: The setup context from the solver.

        Raises:
            NotImplementedError: If the decomposition shards an axis, because the
                multi-rank assembly is not wired.
            ValueError: If an obstacle with an isothermal or hybrid Dirichlet mode has
                no ``ibm.wall_temperature``.
        """
        self.mass_observable = ctx.mass_observable
        self._dist_labels = ctx.dist_labels
        self.energy_label = ctx.energy_label
        dd = ctx.domain_decomposition
        if dd is not None and dd.enabled and self.obstacles:
            min_halo = 1
            for obstacle in self.obstacles:
                min_halo = max(
                    min_halo,
                    required_continuum_ibm_halo(
                        get_delta_kernel(obstacle.ibm.delta),
                        transfer=obstacle.ibm.transfer,
                        mls_basis=obstacle.ibm.mls_basis,
                    ),
                )
            validate_continuum_ibm_halo_widths(dd, min_halo=min_halo)
            sharded = list(dd.sharded_axes)
            if sharded:
                raise NotImplementedError(
                    "continuum IBM multi-rank assemble is not wired yet "
                    f"(halo_width>={min_halo} validated; it needs marker "
                    "ownership, a halo exchange before I and a reverse-halo "
                    "accumulate after S)"
                )
        self._validate_physics_thermal_support(physics_name=ctx.physics_name)
        for obstacle in self.obstacles:
            if obstacle.ibm.thermal in _WALL_TEMPERATURE_THERMAL:
                Tw = obstacle.ibm.wall_temperature
                if Tw is None:
                    raise ValueError(
                        f"ibm.wall_temperature required for {obstacle.ibm.thermal} obstacle "
                        f"{obstacle.control_id!r}"
                    )
                obstacle.prescribed_temperature = convert_number(
                    ctx.units, "temperature", Tw
                )
            obstacle.prescribed_wall_temperature_gradient = convert_number(
                ctx.units,
                "temperature_gradient",
                obstacle.ibm.wall_temperature_gradient,
            )
            spin = obstacle.ibm.angular_velocity
            if obstacle.angular_velocity is None and spin is not None:
                obstacle.angular_velocity = (
                    [convert_number(ctx.units, "angular_velocity", w) for w in spin]
                    if isinstance(spin, list)
                    else convert_number(ctx.units, "angular_velocity", spin)
                )
            stated = obstacle.stated_wall_velocity
            if obstacle.wall_velocity is None and stated is not None:
                obstacle.wall_velocity = self.numeric.tensor(
                    [convert_number(ctx.units, "velocity", u) for u in stated]
                )
            self._place_markers(obstacle)
            if obstacle.wall_velocity is None:
                assert obstacle.positions is not None
                dim = obstacle.positions.shape[-1]
                obstacle.wall_velocity = self.numeric.zeros((dim,))
            obstacle.fixed_region = None
            if obstacle.ibm.thermal in GHOST_THERMAL:
                obstacle.ghost_stencil = build_ghost_stencil(
                    obstacle.geometry, dtype=self.numeric.dtype
                )
            else:
                obstacle.ghost_stencil = None

    def _place_markers(self, obstacle: ContinuumIBMObstacle) -> None:
        """Place surface markers and set spreading weights (Δs or calibrated)."""
        pos, ds, normals = markers_for_geometry(
            obstacle.geometry,
            spacing=obstacle.ibm.marker_spacing,
            dtype=self.numeric.dtype,
            faces=obstacle.ibm.faces,
        )
        pos = pos.to(device=self.numeric.device)
        if normals is not None:
            normals = normals.to(device=self.numeric.device)
        ds = self.numeric.tensor(ds)
        obstacle.positions = pos
        obstacle.normals = normals
        obstacle.mls_stencil = None
        grid = tuple(obstacle.geometry.spatial_grid)
        if obstacle.ibm.transfer == "onesided_mls":
            obstacle.mls_stencil = build_mls_stencil(
                pos,
                normals,
                spatial_grid=grid,
                kernel=get_delta_kernel(obstacle.ibm.delta),
                basis=obstacle.ibm.mls_basis,
                bound_weights=obstacle.ibm.mls_bound_weights,
                psi_min=obstacle.ibm.mls_psi_min,
                psi_max=obstacle.ibm.mls_psi_max,
            )
        method = obstacle.ibm.weight_calibration
        xfer = obstacle.transfer_kwargs()
        if method == "none":
            obstacle.delta_s = ds
        else:
            obstacle.delta_s = calibrate_lagrangian_weights(
                pos,
                spatial_grid=grid,
                method=method,
                geometric_delta_s=ds,
                kernel=get_delta_kernel(obstacle.ibm.delta),
                **xfer,
            )

    def solid_mask(self) -> Tensor | None:
        """
        Return the union of the solid cells of every obstacle.

        Returns:
            A boolean mask on the spatial grid, or ``None`` when there is no obstacle.
        """
        solid: Tensor | None = None
        for obstacle in self.obstacles:
            mask = obstacle.geometry.mask
            solid = mask if solid is None else (solid | mask)
        return solid

    def geometry_changed(self) -> None:
        """
        Tell the solver that the solid or blanked cells moved.

        The solver then tells whoever records. The method does nothing when the manager
        has no reference to a solver.
        """
        solver = None if self._solver_ref is None else self._solver_ref()
        if solver is not None:
            solver.recording_geometry_changed()

    def blanked_regions(self) -> list[FixedEquilibriumRegion]:
        """
        Return the fixed regions of the obstacles whose deep interior is blanked.

        Returns:
            The regions, in the order of the obstacles.
        """
        return [
            obstacle.fixed_region
            for obstacle in self.obstacles
            if obstacle.ibm.interior == "blanked" and obstacle.fixed_region is not None
        ]

    def blanked_solid_mask(self) -> Tensor | None:
        """
        Return the union of the deep-interior masks of the blanked obstacles.

        Returns:
            A boolean mask on the spatial grid, or ``None`` when no obstacle is blanked.
        """
        regions = self.blanked_regions()
        if not regions:
            return None
        solid = regions[0].mask
        for region in regions[1:]:
            solid = solid | region.mask
        return solid

    def blanked_target_density(self, solver: BaseSolver) -> float:
        """
        Return the density to which the mass of the blanked cells returns to the fluid.

        The density is that of the first blanked region, in the units of the solver. It
        is 1 when the region has none, and when no obstacle is blanked. The first region
        gives the number of the case, and the density of the cells belongs to the solver.

        Args:
            solver: The solver. It maps the density of the region into its units.

        Returns:
            The target density.
        """
        regions = self.blanked_regions()
        if not regions or regions[0].density is None:
            return 1.0
        density = regions[0].density
        return float(solver.scalar_to(self.mass_observable, density))

    def rebuild_markers(self, obstacle: ContinuumIBMObstacle) -> None:
        """
        Refresh the markers of an obstacle after an update of its geometry or pose.

        An obstacle with a hybrid thermal mode also gets a new ghost stencil.

        Args:
            obstacle: The obstacle to refresh.
        """
        self._place_markers(obstacle)
        if obstacle.ibm.thermal in GHOST_THERMAL:
            obstacle.ghost_stencil = build_ghost_stencil(
                obstacle.geometry, dtype=self.numeric.dtype
            )

    def _redistribute_off_solid(self, field: Tensor, solid_mask: Tensor) -> Tensor:
        """
        Move solid-supported Eulerian values onto the fluid delta support.

        A blanked interior must not carry a Guo or energy source. Zeroing the solid half
        of a two-sided Peskin spread discards about half of the Lagrangian force. The
        method redistributes the solid integral onto the fluid cells that already have
        support, or onto all fluid cells if none has. This preserves ``Σ_x field`` and
        leaves the solid mask clean.

        Args:
            field: The Eulerian field, shape ``(B, C, *spatial)``.
            solid_mask: The boolean mask of the blanked cells on the spatial grid.

        Returns:
            The field with no value on the solid cells.

        Raises:
            ValueError: If ``field`` has fewer than 3 dimensions or the spatial shape of
                ``solid_mask`` differs from that of ``field``.
        """
        device = self.numeric.device
        dtype = self.numeric.dtype
        if field.ndim < 3:
            raise ValueError(
                f"expected (B, C, *spatial), got shape {tuple(field.shape)}"
            )
        m = solid_mask.to(device=device, dtype=dtype).reshape(1, 1, *solid_mask.shape)
        if m.shape[2:] != field.shape[2:]:
            raise ValueError(
                f"solid mask shape {tuple(solid_mask.shape)} incompatible with "
                f"field spatial {tuple(field.shape[2:])}"
            )
        solid_part = field * m
        fluid_part = field * (1.0 - m)
        support = (fluid_part.abs().sum(dim=1, keepdim=True) > 0).to(dtype)
        has_fluid_support = (support > 0).any()
        support = torch.where(has_fluid_support, support, 1.0 - m)
        reduce_dims = tuple(range(2, field.ndim))
        wsum = self.numeric.clamp_eps(support.sum(dim=reduce_dims, keepdim=True))
        lost = solid_part.sum(dim=reduce_dims, keepdim=True)
        return fluid_part + support * (lost / wsum)

    @staticmethod
    def fluid_interface_mask(solid_mask: Tensor) -> Tensor:
        """
        Select the fluid cells that have a solid face neighbour.

        The neighbours wrap periodically.

        Args:
            solid_mask: The solid mask on the spatial grid. The function converts it to
                boolean.

        Returns:
            A boolean mask with the shape of ``solid_mask``.

        Raises:
            NotImplementedError: If the mask is not 2D or 3D.
        """
        solid = solid_mask.to(dtype=torch.bool)
        rank = solid.ndim
        if rank not in (2, 3):
            raise NotImplementedError(
                f"fluid interface mask supports 2D/3D, got rank={rank}"
            )
        neigh = torch.zeros_like(solid, dtype=NEIGHBOR_COUNT_DTYPE)
        for d in range(rank):
            neigh = neigh + solid.roll(1, dims=d).to(dtype=NEIGHBOR_COUNT_DTYPE)
            neigh = neigh + solid.roll(-1, dims=d).to(dtype=NEIGHBOR_COUNT_DTYPE)
        return (~solid) & (neigh > 0)

    def apply_hybrid_thermal_observables(
        self,
        fields: Fields,
        *,
        physics: GasThermodynamics,
    ) -> bool:
        """
        Fill the temperature on the ghost nodes or the fluid rim.

        The fill acts on ``fields.observables``. The method is independent of the
        solver. The LBM and the finite-volume solver subclasses synchronize the populations separately when
        they need it. After a fill, it recomputes the specific energy and, if present,
        the pressure.

        Args:
            fields: The fields of the step. The method updates the observables in place.
            physics: The thermodynamics of the gas. It gives the energy from the
                temperature and the pressure.

        Returns:
            Whether any hybrid obstacle updated the temperature.

        Raises:
            KeyError: If an obstacle has a hybrid thermal mode and
                ``observables["temperature"]`` is missing.
        """
        hybrid = [
            b
            for b in self.obstacles
            if b.ibm.thermal in GHOST_THERMAL and b.ghost_stencil is not None
        ]
        if not hybrid:
            return False

        observables = fields.observables
        temperature = observables.get("temperature")
        if temperature is None:
            raise KeyError(
                "observables['temperature'] required for ibm.thermal in "
                "hybrid_neumann | hybrid_dirichlet"
            )
        velocity = observables["velocity"]
        updated = False

        for obstacle in hybrid:
            assert obstacle.ghost_stencil is not None
            stencil = obstacle.ghost_stencil
            if obstacle.ibm.thermal == "hybrid_neumann":
                if stencil.n_ghost == 0:
                    continue
                temperature = apply_adiabatic_ghost_temperature(
                    temperature,
                    stencil,
                    wall_temperature_gradient=obstacle.prescribed_wall_temperature_gradient,
                    kernel=get_delta_kernel(obstacle.ibm.delta),
                )
                updated = True
            else:
                assert obstacle.prescribed_temperature is not None
                Tw = obstacle.prescribed_temperature
                if obstacle.ibm.dirichlet_side == "fluid":
                    temperature, fill_coords = apply_dirichlet_fluid_temperature(
                        temperature,
                        stencil.solid,
                        wall_temperature=Tw,
                    )
                    if fill_coords.numel() == 0:
                        continue
                    updated = True
                else:
                    if stencil.n_ghost == 0:
                        continue
                    temperature = apply_dirichlet_ghost_temperature(
                        temperature,
                        stencil,
                        wall_temperature=Tw,
                        kernel=get_delta_kernel(obstacle.ibm.delta),
                    )
                    updated = True

        if not updated:
            return False

        observables["temperature"] = temperature
        energy = physics.get_specific_energy(velocity, temperature)
        observables["specific_energy"] = energy
        if "pressure" in observables:
            observables["pressure"] = physics.get_pressure(observables)
        return True

    def assemble_sources(
        self,
        fields: Fields,
        *,
        Cv: float | None = None,
        include_energy: bool = True,
        step_dt: float = 1.0,
    ) -> tuple[Tensor | None, Tensor | None]:
        """
        Assemble the body force and the energy source of the IBM.

        ``energy_ibm_source`` is ``None`` when ``include_energy`` is false or all
        obstacles use ``thermal: none``. Both values are ``None`` when there is no
        obstacle. The combined energy field is ``W+Q`` (production).

        A blanked interior carries no Guo or energy source, but keeps the Lagrangian
        integral. A two-sided delta puts about half of the force on the solid, so the
        method redistributes that part onto the fluid ring. Without it, the fluid ring
        is under-forced and the Couette flow leaks.

        Args:
            fields: The fields of the step. The method reads the velocity, the mass
                observable and the temperature.
            Cv: The specific heat at constant volume. An obstacle with a ``t_passive``,
                ``isothermal`` or hybrid thermal mode needs it.
            include_energy: Whether to assemble the energy source.
            step_dt: The time step of the isothermal heat source. The default is 1.

        Returns:
            The body force, shape ``(B, D, *spatial)``, and the energy source, shape
            ``(B, 1, *spatial)``. Either can be ``None`` as described above.

        Raises:
            NotImplementedError: If the grid is not 2D or 3D.
            ValueError: If the number of velocity channels differs from the spatial
                rank, or if an energy source is needed and ``Cv`` is ``None``.
            KeyError: If an energy source is needed and ``observables["temperature"]``
                is missing.
        """
        if not self.obstacles:
            return None, None
        observables = fields.observables
        velocity = observables["velocity"]
        density = observables[self.mass_observable]
        batch = velocity.shape[0]
        dim = velocity.shape[1]
        spatial = tuple(velocity.shape[2:])
        if len(spatial) not in (2, 3):
            raise NotImplementedError(
                f"continuum IBM assemble supports 2D or 3D, got D={len(spatial)}"
            )
        if dim != len(spatial):
            raise ValueError(
                f"velocity channels D={dim} must match spatial rank {len(spatial)}"
            )

        total_force = torch.zeros(
            batch,
            dim,
            *spatial,
            device=velocity.device,
            dtype=velocity.dtype,
        )
        need_energy = include_energy and any(
            b.ibm.thermal in _ENERGY_IBM_THERMAL for b in self.obstacles
        )
        if need_energy and Cv is None:
            raise ValueError(
                "Cv is required when any continuum IBM obstacle uses "
                "thermal: t_passive, isothermal, hybrid_neumann, or "
                "hybrid_dirichlet"
            )
        total_energy = (
            torch.zeros(
                batch,
                1,
                *spatial,
                device=velocity.device,
                dtype=velocity.dtype,
            )
            if need_energy
            else None
        )
        temperature = observables.get("temperature") if need_energy else None

        for obstacle in self.obstacles:
            assert obstacle.positions is not None and obstacle.delta_s is not None
            kern = get_delta_kernel(obstacle.ibm.delta)
            xfer = obstacle.transfer_kwargs()
            u_d = self._desired_velocity(
                obstacle, batch=batch, n_mark=obstacle.positions.shape[0]
            )
            T_d_iso = None
            if obstacle.ibm.target_reconstruction:
                u_d, T_d_iso = self._fodibm_r_targets(
                    obstacle,
                    velocity=velocity,
                    temperature=temperature,
                    u_boundary=u_d,
                    batch=batch,
                )
            force_b, lam, u_ib = multi_direct_surface_force(
                velocity,
                density,
                obstacle.positions,
                obstacle.delta_s,
                u_d,
                kernel=kern,
                stiffness=obstacle.ibm.stiffness,
                acceleration=obstacle.ibm.acceleration,
                force_iterations=obstacle.ibm.force_iterations,
                **xfer,
            )
            total_force = total_force + force_b
            rho_ib = interpolate_at_markers(
                density, obstacle.positions, kernel=kern, **xfer
            )

            if obstacle.ibm.interior == "volume_forced":
                f_vol, e_vol = self._volume_forced_sources(
                    obstacle,
                    velocity=velocity,
                    density=density,
                    temperature=temperature,
                    Cv=Cv if need_energy else None,
                    include_energy=need_energy
                    and obstacle.ibm.thermal in _ENERGY_IBM_THERMAL,
                )
                total_force = total_force + f_vol
                if total_energy is not None and e_vol is not None:
                    total_energy = total_energy + e_vol

            if total_energy is None or obstacle.ibm.thermal == "none":
                continue
            if temperature is None:
                raise KeyError(
                    "observables['temperature'] required for continuum IBM "
                    f"thermal={obstacle.ibm.thermal!r}"
                )
            assert Cv is not None

            energy_mark = force_work_lagrangian(u_d, u_ib, lam)
            if obstacle.ibm.thermal == "isothermal":
                assert obstacle.prescribed_temperature is not None
                T_ib = interpolate_at_markers(
                    temperature, obstacle.positions, kernel=kern, **xfer
                )
                if T_d_iso is None:
                    T_d_iso = temperature.new_full(
                        (batch, 1, u_ib.shape[-1]),
                        obstacle.prescribed_temperature,
                    )
                energy_mark = energy_mark + heat_source_lagrangian(
                    T_d_iso,
                    T_ib,
                    rho_ib,
                    Cv=Cv,
                    dt=step_dt,
                    stiffness=force_gain(obstacle.ibm),
                )
            # t_passive / hybrid_*: W only (ghost fill handles T constraint).
            total_energy = total_energy + spread_from_markers(
                energy_mark,
                obstacle.positions,
                obstacle.delta_s,
                spatial_grid=spatial,
                batch=batch,
                kernel=kern,
                **xfer,
            )

        # Blanked: no Guo / energy inside solid, but keep the Lagrangian
        # integral — two-sided δ puts ~half the force on solid; zeroing that
        # without redistribution under-forces the fluid ring (Couette leak).
        blanked_solid = None
        for obstacle in self.obstacles:
            if obstacle.ibm.interior == "blanked" and obstacle.fixed_region is not None:
                sm = obstacle.fixed_region.mask
                blanked_solid = sm if blanked_solid is None else (blanked_solid | sm)
        if blanked_solid is not None:
            total_force = self._redistribute_off_solid(total_force, blanked_solid)
            if total_energy is not None:
                total_energy = self._redistribute_off_solid(total_energy, blanked_solid)

        return total_force, total_energy

    def _volume_forced_sources(
        self,
        obstacle: ContinuumIBMObstacle,
        *,
        velocity: Tensor,
        density: Tensor,
        temperature: Tensor | None,
        Cv: float | None,
        include_energy: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """
        Return the Eulerian direct force on the deep-interior cells.

        The force drives the fluid to ``u_d``. It stops the freestream from leaking
        through a surface-only IBM with ``interior: fluid``. Prefer ``blanked`` when the
        solid volume must be an inactive reservoir, as for an impermeable thick
        obstacle.

        Args:
            obstacle: The obstacle with ``interior: volume_forced``.
            velocity: The fluid velocity, shape ``(B, D, *spatial)``.
            density: The fluid density, shape ``(B, 1, *spatial)``.
            temperature: The temperature field, or ``None``.
            Cv: The specific heat at constant volume, or ``None``.
            include_energy: Whether to return the energy source.

        Returns:
            The force, shape ``(B, D, *spatial)``, and the energy source, or ``None``
            when it is not included.

        Raises:
            ValueError: If an isothermal energy source is needed and the temperature or
                ``Cv`` is missing.
        """
        mask = obstacle.geometry.interior_mask(VOLUME_FORCE_SHRINK)
        batch = velocity.shape[0]
        dim = velocity.shape[1]
        m = mask.to(dtype=velocity.dtype).view(1, 1, *mask.shape)
        if obstacle.angular_velocity is not None:
            center = obstacle.geometry.rotation_center()
            grid = tuple(velocity.shape[2:])
            u_rot = rigid_rotation_velocity_field(
                spatial_grid=grid,
                center=center,
                omega=obstacle.angular_velocity,
                device=velocity.device,
                dtype=velocity.dtype,
            )
            u_des = u_rot.unsqueeze(0).expand(batch, dim, *grid)
            # Add uniform translation if prescribed.
            u_trans = self._desired_velocity(obstacle, batch=batch, n_mark=1)
            # Temporarily zero angular so _desired_velocity returns translation only.
            # (markers path already combined; here n_mark=1 skips ω×r.)
            u_des = u_des + u_trans.view(batch, dim, *([1] * (velocity.ndim - 2)))
        else:
            u_d = self._desired_velocity(obstacle, batch=batch, n_mark=1)
            u_des = u_d.view(batch, dim, *([1] * (velocity.ndim - 2)))
        rho = self.numeric.clamp_floor(density)
        force = force_gain(obstacle.ibm) * rho * (u_des - velocity) * m

        energy = None
        if include_energy and obstacle.ibm.thermal != "none":
            # W = ((u_d + u)/2) · F on masked cells; optional isothermal Q.
            u_avg = 0.5 * (u_des + velocity)
            energy = (u_avg * force).sum(dim=1, keepdim=True)
            if obstacle.ibm.thermal == "isothermal":
                if temperature is None or Cv is None:
                    raise ValueError(
                        "temperature and Cv required for volume_forced "
                        "isothermal energy"
                    )
                assert obstacle.prescribed_temperature is not None
                T_d = temperature.new_full(
                    temperature.shape, obstacle.prescribed_temperature
                )
                energy = energy + (
                    force_gain(obstacle.ibm) * rho * Cv * (T_d - temperature) * m
                )
        return force, energy

    def _fodibm_r_targets(
        self,
        obstacle: ContinuumIBMObstacle,
        *,
        velocity: Tensor,
        temperature: Tensor | None,
        u_boundary: Tensor,
        batch: int,
    ) -> tuple[Tensor, Tensor | None]:
        """
        Return the Dirichlet targets of FODIBM-R at the effective boundary ``X*``.

        The method reconstructs ``u^{Vt}``, and ``T^{Vt}`` for an isothermal obstacle,
        from the geometric boundary values and the fluid-side projection samples
        [@Mao2026, Sec. 2.4 and 2.5]. The projection uses a compact
        isotropic ``peskin_3`` kernel, so that the fluid probe does not pull in the
        solid interior.

        Args:
            obstacle: The obstacle with ``target_reconstruction``.
            velocity: The fluid velocity, shape ``(B, D, *spatial)``.
            temperature: The temperature field, or ``None``.
            u_boundary: The velocity at the geometric boundary, shape ``(B, D, N)``.
            batch: The batch size ``B``.

        Returns:
            The velocity targets, shape ``(B, D, N)``, and the temperature targets,
            shape ``(B, 1, N)``. The temperature targets are ``None`` for a
            non-isothermal obstacle.
        """
        assert obstacle.positions is not None and obstacle.normals is not None
        pos = obstacle.positions
        nrm = obstacle.normals
        xfer = obstacle.transfer_kwargs()
        x_star = effective_boundary_positions(
            pos, kernel=get_delta_kernel(obstacle.ibm.delta), **xfer
        )
        d_bv = solid_inward_shift(pos, x_star, nrm)
        d_n = obstacle.ibm.projection_distance
        proj = pos + d_n * nrm
        # Compact isotropic probe at P (paper uses d=1; peskin_3 support 1.5).
        u_p = interpolate_at_markers(velocity, proj, kernel="peskin_3", onesided=False)
        u_v = reconstruct_dirichlet_targets(u_boundary, u_p, d_bv=d_bv, d_pb=d_n)
        T_v = None
        if (
            obstacle.ibm.thermal == "isothermal"
            and obstacle.prescribed_temperature is not None
            and temperature is not None
        ):
            n_mark = pos.shape[0]
            T_b = temperature.new_full(
                (batch, 1, n_mark), obstacle.prescribed_temperature
            )
            T_p = interpolate_at_markers(
                temperature, proj, kernel="peskin_3", onesided=False
            )
            T_v = reconstruct_dirichlet_targets(T_b, T_p, d_bv=d_bv, d_pb=d_n)
        return u_v, T_v

    def _desired_velocity(
        self, obstacle: ContinuumIBMObstacle, *, batch: int, n_mark: int
    ) -> Tensor:
        assert obstacle.wall_velocity is not None and obstacle.positions is not None
        u = obstacle.wall_velocity
        dim = obstacle.positions.shape[-1]
        if u.ndim == 1:
            if u.numel() != dim:
                raise ValueError(f"wall_velocity length {u.numel()} != dim {dim}")
            base = u.view(1, dim, 1).expand(batch, dim, n_mark)
        elif u.ndim == 2 and u.shape == (n_mark, dim):
            base = u.transpose(0, 1).unsqueeze(0).expand(batch, dim, n_mark)
        elif u.ndim == 3 and u.shape[1] == dim:
            base = u
        else:
            raise ValueError(
                f"unsupported wall_velocity shape {tuple(u.shape)} "
                f"for N={n_mark}, D={dim}"
            )

        # Surface expansion / contraction: u += R_dot * n_hat (markers only).
        rdot = obstacle.radius_dot
        if abs(rdot) >= self.numeric.eps and n_mark > 1:
            if isinstance(obstacle.geometry, PosedObstacle):
                u_rad = radial_normal_velocity(
                    obstacle.positions, obstacle.geometry.center, rdot
                )
                base = base + u_rad.transpose(0, 1).unsqueeze(0).expand(
                    batch, dim, n_mark
                )

        # Rigid spin: u += ω × (X - c) on markers.
        if obstacle.angular_velocity is not None and n_mark > 1:
            center = obstacle.geometry.rotation_center()
            u_spin = rigid_rotation_velocity(
                obstacle.positions, center, obstacle.angular_velocity
            )
            base = base + u_spin.transpose(0, 1).unsqueeze(0).expand(batch, dim, n_mark)
        return base
