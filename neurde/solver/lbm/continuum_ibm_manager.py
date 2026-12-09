# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The LBM coupling of the continuum immersed-boundary obstacles.

The file holds ``LBMContinuumIBMManager``. It puts the momentum and energy sources of the
obstacles on ``fields.forcing`` for the Guo source of the collision. After streaming, it
overwrites blanked solid cells and fills the temperature of the hybrid thermal modes.

The base ``ContinuumIBMManager`` in ``neurde.ibm.manager`` is solver-neutral, and the finite-volume
solver has its own subclass. ``LBMObstacles`` in ``obstacles.py`` imports this one, so the
LBM-specific code stays out of the base and out of ``solver.py``.
"""

from __future__ import annotations

import weakref
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.fields import Fields
from neurde.ibm.blanked import (
    make_blanked_fixed_region,
    refresh_blanked_region_mask_and_velocity,
)
from neurde.ibm.context import IBMSetupContext
from neurde.ibm.delta import get_delta_kernel
from neurde.ibm.ghost_neumann import (
    apply_adiabatic_ghost_temperature,
    apply_dirichlet_fluid_temperature,
    apply_dirichlet_ghost_temperature,
    build_ghost_stencil,
)
from neurde.ibm.manager import (
    GHOST_THERMAL,
    ContinuumIBMManager,
)
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.physics_schemes.common.capabilities import GuoBodyForceTarget
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.solver.lbm.forcing.step import forcing_half_step_source
from neurde.utils.cell_set import CellSet

if TYPE_CHECKING:
    from neurde.solver.lbm.solver import LBMSolver


class LBMContinuumIBMManager(ContinuumIBMManager):
    """
    The continuum IBM manager of the LBM.

    It handles Guo forcing, blanked reservoirs and the hybrid thermal fill.

    Args:
        obstacles: The continuum IBM obstacles. None means no obstacles.
        numeric: The device and the precision of the run.
    """

    def bind(self, solver: LBMSolver) -> None:
        """
        Set up the obstacles on the grid of *solver* and remember it for the step hooks.

        Args:
            solver: The LBM solver. The manager keeps a weak reference to it.

        Raises:
            NotImplementedError: If the physics of *solver* does not apply the Guo body
                force.
        """
        if not isinstance(solver.physics, GuoBodyForceTarget):
            raise NotImplementedError(
                f"continuum IBM obstacles put a momentum source on the populations, which "
                f"{type(solver.physics).__name__} does not take (only physics that apply "
                "the Guo body force do); use a solid_wall obstacle"
            )
        super().setup(IBMSetupContext.from_solver(solver))
        self._solver_ref = weakref.ref(solver)
        for obstacle in self.obstacles:
            if obstacle.ibm.interior == "blanked":
                obstacle.fixed_region = make_blanked_fixed_region(
                    self, obstacle, solver=solver
                )
            else:
                obstacle.fixed_region = None

    def rebuild_markers(self, obstacle: ContinuumIBMObstacle) -> None:
        """
        Refresh the markers after an update of the geometry parameters or the pose.

        Args:
            obstacle: The obstacle whose markers the method places again.
        """
        self._place_markers(obstacle)
        refresh_blanked_region_mask_and_velocity(self, obstacle)
        if obstacle.ibm.thermal in GHOST_THERMAL:
            obstacle.ghost_stencil = build_ghost_stencil(
                obstacle.geometry, dtype=self.numeric.dtype
            )
        self.geometry_changed()

    def _return_blanked_mass_to_fluid(
        self,
        solver: LBMSolver,
        fields: Fields,
        *,
        solid_mask: Tensor,
        rho_target: float,
    ) -> None:
        """
        Before the solid overwrite, move ``Σ_solid(ρ − ρ_t)`` onto the fluid shell.

        Streaming into blanked cells and then resetting ``ρ → ρ_t`` makes a mass
        reservoir. Returning the excess or deficit to the interface fluid keeps the domain
        ``Σρ`` closed. The method scales ``F``, and ``G`` when present, on the shell by
        ``ρ_new/ρ``. The density then rises without a change of the local velocity and
        temperature that the dual-population moments imply. Scaling ``F`` alone cools the
        shell (``T ∼ E/ρ``) and wrecked Couette ``eps_T``.
        """
        observables = fields.observables
        dists = fields.dists
        populations = solver.physics.populations
        mass_label = populations.mass_label
        density = observables.get(self.mass_observable)
        if density is None or mass_label not in dists:
            return
        m = self.numeric.tensor(solid_mask).reshape(1, 1, *solid_mask.shape)
        excess = (density - rho_target) * m
        reduce_dims = tuple(range(2, density.ndim))
        total_excess = excess.sum(dim=reduce_dims, keepdim=True)
        if float(total_excess.abs().max()) < self.numeric.eps:
            return
        shell = self.numeric.tensor(self.fluid_interface_mask(solid_mask)).reshape(
            1, 1, *solid_mask.shape
        )
        wsum = self.numeric.clamp_eps(shell.sum(dim=reduce_dims, keepdim=True))
        rho_new = density + shell * (total_excess / wsum)
        scale = torch.where(
            shell > 0,
            rho_new / self.numeric.clamp_floor(density),
            torch.ones_like(density),
        )
        dists[mass_label] = dists[mass_label] * scale
        if (energy_label := populations.energy_label) is not None:
            dists[energy_label] = dists[energy_label] * scale
        observables[self.mass_observable] = rho_new

    @torch.compiler.disable
    def apply_blanked_post_stream(self, solver: LBMSolver, fields: Fields) -> Fields:
        """
        Overwrite blanked solid cells with fixed observables and equilibrium.

        Call this method after streaming, and after the link-wall policies if any.

        Args:
            solver: The LBM solver.
            fields: The carrier after streaming.

        Returns:
            The carrier with the blanked cells overwritten.

        Raises:
            TypeError: If *fields* is not a ``Fields``.
        """
        if not isinstance(fields, Fields):
            raise TypeError("apply_blanked_post_stream expects Fields")
        solid = self.blanked_solid_mask()
        if solid is None:
            return fields

        self._return_blanked_mass_to_fluid(
            solver,
            fields,
            solid_mask=solid,
            rho_target=self.blanked_target_density(solver),
        )

        labels = tuple(label for label in self._dist_labels if label in fields.dists)

        for region in self.blanked_regions():
            fields = region.apply(
                fields,
                equilibrium_for=lambda label: solver.equilibria[label],
                dist_labels=labels,
                solver=solver,
            )
        return fields

    @torch.compiler.disable
    def apply_hybrid_thermal_post_stream(
        self, solver: LBMSolver, fields: Fields
    ) -> Fields:
        """
        Fill the ghost-node or fluid-rim temperature for the hybrid thermal modes.

        The method updates ``fields`` in place with the equilibrium of the energy
        population.

        Args:
            solver: The LBM solver.
            fields: The carrier after streaming.

        Returns:
            *fields*.

        Raises:
            KeyError: If ``fields.observables`` has no ``temperature`` while an obstacle
                uses ``ibm.thermal`` in ``hybrid_neumann`` or ``hybrid_dirichlet``.
        """
        hybrid = [
            b
            for b in self.obstacles
            if b.ibm.thermal in GHOST_THERMAL and b.ghost_stencil is not None
        ]
        if not hybrid:
            return fields

        temperature = fields.observables.get("temperature")
        if temperature is None:
            raise KeyError(
                "observables['temperature'] required for ibm.thermal in "
                "hybrid_neumann | hybrid_dirichlet"
            )
        velocity = fields.observables["velocity"]
        physics = CompressibleFluids.require(
            solver.physics, reader="hybrid thermal IBM"
        )

        for obstacle in hybrid:
            assert obstacle.ghost_stencil is not None
            stencil = obstacle.ghost_stencil
            fill_coords: Tensor | None = None
            if obstacle.ibm.thermal == "hybrid_neumann":
                if stencil.n_ghost == 0:
                    continue
                temperature = apply_adiabatic_ghost_temperature(
                    temperature,
                    stencil,
                    wall_temperature_gradient=obstacle.prescribed_wall_temperature_gradient,
                    kernel=get_delta_kernel(obstacle.ibm.delta),
                )
                fill_coords = stencil.ghost_coords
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
                else:
                    if stencil.n_ghost == 0:
                        continue
                    temperature = apply_dirichlet_ghost_temperature(
                        temperature,
                        stencil,
                        wall_temperature=Tw,
                        kernel=get_delta_kernel(obstacle.ibm.delta),
                    )
                    fill_coords = stencil.ghost_coords
            fields.observables["temperature"] = temperature
            energy = physics.get_specific_energy(velocity, temperature)
            fields.observables["specific_energy"] = energy
            if "pressure" in fields.observables:
                fields.observables["pressure"] = physics.get_pressure(
                    fields.observables
                )
            energy_label = solver.physics.populations.energy_label
            if (
                energy_label is not None
                and fill_coords is not None
                and fill_coords.numel() > 0
            ):
                # Only the filled cells are given the equilibrium, so only they are
                # solved. Their temperature is the fill's, not the bulk's, so they
                # keep a warm start of their own.
                cells = CellSet.from_coords(fill_coords, tuple(temperature.shape[2:]))
                geq = solver.equilibria[energy_label].at_cells(
                    fields.observables,
                    cells,
                    like=fields,
                    region="hybrid_thermal",
                    context=f"ContinuumIBMHybridThermal:{obstacle.ibm.thermal}",
                )
                fields.dists[energy_label] = cells.write(
                    fields.dists[energy_label], geq
                )
        return fields

    def apply_assembled_sources(
        self,
        fields: Fields,
        *,
        Cv: float | None = None,
        include_energy: bool = True,
    ) -> None:
        """
        Put this step's momentum and energy sources on ``fields.forcing``.

        Args:
            fields: The carrier. The method publishes the markers on it and sets or removes
                its momentum and energy sources.
            Cv: The specific heat at constant volume. It is required when an obstacle uses
                the thermal mode ``t_passive``, ``isothermal``, ``hybrid_neumann`` or
                ``hybrid_dirichlet`` and *include_energy* is true.
            include_energy: Whether to assemble the energy source.
        """
        self.publish_markers(fields)
        forcing = fields.forcing
        force, energy = self.assemble_sources(
            fields, Cv=Cv, include_energy=include_energy
        )
        if force is None:
            forcing.pop("momentum_source", None)
        else:
            forcing["momentum_source"] = force

        if energy is None:
            forcing.pop("energy_source", None)
        else:
            forcing["energy_source"] = energy

    def before_collide(self, solver: LBMSolver, fields: Fields) -> None:
        """
        Assemble the momentum and energy sources before collide.

        The obstacles are assembled from the state the populations hold. That state is
        their moments without the half step of any source. An obstacle reads the flow it is
        in, not the flow its own last force has half moved. The method then reads the observables
        again with the half step of the new source, the law's included. This is the state
        the collision relaxes towards. The caller refreshes the equilibria afterwards.

        Args:
            solver: The LBM solver.
            fields: The carrier before the collision.
        """
        physics = solver.physics
        observables = fields.observables
        observables.update(physics.get_observables(physics.moments(fields.dists)))

        Cv = None
        if self.supports_energy_ibm:
            compressible = CompressibleFluids.require(physics, reader="continuum IBM")
            parameters = compressible.context.physics_parameters_as(
                CompressibleFluidsPhysicsParameters, reader="continuum IBM"
            )
            Cv = float(parameters.Cv)
        self.apply_assembled_sources(
            fields, Cv=Cv, include_energy=self.supports_energy_ibm
        )
        physics.finalize_step_observables(
            fields,
            None
            if solver.forcing_term is None
            else partial(
                forcing_half_step_source,
                solver,
                fields,
                step=observables["time_index"],
            ),
        )

    @torch.compiler.disable
    def after_stream(self, solver: LBMSolver, fields: Fields) -> Fields:
        """
        Apply the blanked interior, then the hybrid thermal fills, after link walls.

        Args:
            solver: The LBM solver.
            fields: The carrier after streaming.

        Returns:
            The carrier after both overwrites.
        """
        fields = self.apply_blanked_post_stream(solver, fields)
        return self.apply_hybrid_thermal_post_stream(solver, fields)


__all__ = ["LBMContinuumIBMManager"]
