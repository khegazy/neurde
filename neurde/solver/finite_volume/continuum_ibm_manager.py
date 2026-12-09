# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The continuum IBM manager of a finite-volume run.

The file holds the setup from the finite-volume solver and the coupling of the blanked interiors.

:class:`~neurde.solver.finite_volume.obstacles.FiniteVolumeObstacles` builds it, and the finite-volume solver calls
its blanked hooks after the advect. It is separate from
:class:`~neurde.ibm.manager.ContinuumIBMManager`, which both solver families share and
which does not know the finite-volume solver. The LBM has its own subclass.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.ibm.blanked import (
    apply_blanked_observables,
    apply_blanked_populations_from_equilibrium,
    make_blanked_fixed_region,
    refresh_blanked_region_mask_and_velocity,
    return_blanked_mass_to_fluid_observables,
)
from neurde.ibm.context import IBMSetupContext
from neurde.ibm.manager import ContinuumIBMManager
from neurde.obstacles.immersed import ContinuumIBMObstacle

if TYPE_CHECKING:
    from neurde.kinetic.populations import FiniteVolumePopulationModel
    from neurde.physics_schemes.common.capabilities import GasThermodynamics
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


class FiniteVolumeContinuumIBMManager(ContinuumIBMManager):
    """
    The continuum IBM manager of a finite-volume solver.

    The class inherits the markers and the assembly of the sources. It adds the setup
    from a finite-volume solver and the blanked fixed regions. It also adds the return
    of the blanked mass to the fluid and the overwrite of the blanked populations.
    """

    def setup_from_finite_volume(self, solver: FiniteVolumeSolver) -> None:
        """
        Set up the markers on the grid of a finite-volume solver.

        The method makes the blanked fixed regions too.

        The manager keeps a weak reference to the solver. An obstacle with a blanked interior
        gets a fixed region. Any other obstacle has none.

        Args:
            solver: The finite-volume solver that owns the manager.
        """
        ctx = IBMSetupContext.from_solver(solver)
        self.setup(ctx)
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
        Rebuild the markers of an obstacle after a change of its geometry or pose.

        The method also refreshes the mask and the velocity of the blanked region of the
        obstacle, and tells the solver that the geometry changed.

        Args:
            obstacle: The obstacle whose geometry or pose changed.
        """
        super().rebuild_markers(obstacle)
        refresh_blanked_region_mask_and_velocity(self, obstacle)
        self.geometry_changed()

    @torch.compiler.disable
    def apply_blanked_post_advect(
        self,
        solver: FiniteVolumeSolver,
        fields: Fields,
        thermodynamics: GasThermodynamics | None,
    ) -> bool:
        """
        Return the blanked mass to the fluid.

        The method overwrites the observables of the reservoir too.

        The solver calls this after the finite-volume advect finalizes the observables. The caller
        then refreshes ``feq`` and ``geq`` and calls :meth:`overwrite_blanked_populations`. The
        overwrite acts on the deep-interior cells of the blanked obstacles.

        A physics with no gas thermodynamics has no temperature to hold. Its temperature is the
        physics' own function of the mass of the reservoir.

        Args:
            solver: The finite-volume solver. It gives the target density and the frame temperature.
            fields: The fields of the step. The method updates the observables in place.
            thermodynamics: The thermodynamics of the gas. It gives the energy that the
                temperature of the reservoir implies. ``None`` for a physics with none.

        Returns:
            ``True`` if the run has blanked cells and the method updated them, else ``False``.
        """
        solid = self.blanked_solid_mask()
        if solid is None:
            return False

        return_blanked_mass_to_fluid_observables(
            self,
            fields,
            solid_mask=solid,
            rho_target=self.blanked_target_density(solver),
        )

        for region in self.blanked_regions():
            apply_blanked_observables(
                region,
                fields,
                physics=thermodynamics,
                mass_observable=self.mass_observable,
                solver=solver,
            )
        observables = fields.observables
        if thermodynamics is None and "temperature" in observables:
            observables["temperature"] = solver.kinetics.get_frame_temperature(
                observables
            ) * torch.ones_like(observables[self.mass_observable])
        return True

    @torch.compiler.disable
    def overwrite_blanked_populations(
        self, fields: Fields, populations: FiniteVolumePopulationModel
    ) -> None:
        """
        Write the blanked populations from their refreshed equilibria.

        Args:
            fields: The fields of the step. The method updates the populations in place.
            populations: The population model of the physics.
        """
        solid = self.blanked_solid_mask()
        if solid is None:
            return
        apply_blanked_populations_from_equilibrium(
            fields, populations=populations, solid_mask=solid
        )


__all__ = ["FiniteVolumeContinuumIBMManager"]
