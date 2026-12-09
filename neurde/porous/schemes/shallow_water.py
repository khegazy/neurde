# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The porous variant of the shallow-water physics, for both solvers.

The porosity ``eps`` of a plan-view medium is the fraction of the plane that the water
fills: a channel of width ``eps``, such as water among stems or buildings. The depth-averaged
equations in such a channel are the equations of a duct of area ``eps``. The conserved mass
per bulk area is ``eps h`` and the momentum is ``eps h u`` for the pore velocity ``u``. The
momentum flux is ``eps (h u u + g h^2 / 2)``, and the walls of the channel take the force
``g h^2 grad(eps) / 2``. The registered name is ``shallow_water``.

The file holds what depends on this scheme: the map between the superficial state that a case
states and the pore variables of the step. The viscous time takes the depth of the fluid
(:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.fluid_observables`). The face flux of the medium takes the force of the walls
(:func:`~neurde.porous.face_flux.through_the_pores`). The population of the step is the height,
and its second moment is the pressure per unit area, ``h`` times the frame temperature
``g h / 2``. The step therefore has the force of the walls in its flux with no term of its own
(:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.get_frame_temperature` gives the frame the
depth of the fluid). The force of the bed, ``-g (eps h) grad(z_b)``, is the force of the
physics at the mass that the cell carries.

The lattice step carries the same variables. The shifted equilibrium of the ``lattice``
pressure split has the constant pressure ``theta_0 M``, and the rest of the pressure is a force. The
pressure of the duct is ``eps g h^2 / 2 = g M^2 / (2 eps)``, so that the force of the pressure
(:meth:`pressure_remainder_force`) is the gradient of that, less ``theta_0 M``. The walls of the
channel add ``g h^2 grad(eps) / 2`` (:meth:`wall_force`). The medium at rest holds by the
offset of the stream, with the mass ``eps H`` of the reference depth ``H``
(:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`). The ``hydrostatic`` split puts
``g h`` in the equilibrium itself, where the porosity would enter the closure. The lattice step
refuses it in a medium. The bed of the medium is flat: the offset holds the depth ``H``.

References:
    - [@Gusev2026]: The duct of area ``eps`` and the pore variables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.porous.physics import LBMPorousPhysics, register_porous_physics

if TYPE_CHECKING:
    import torch

    from neurde.fields import Fields
    from neurde.grid import SpatialGrid

type Tensor = torch.Tensor


@register_porous_physics("shallow_water")
class PorousShallowWater(LBMPorousPhysics, ShallowWater):
    """
    The shallow-water physics in a medium of plan-view porosity.

    A case states the depth ``h`` of the water and the superficial velocity ``eps u``. The
    step carries the mass ``eps h`` per bulk area and the pore velocity ``u``.
    """

    @override
    def update_spatial_variables(self, grid: SpatialGrid) -> None:
        """
        Refuse the ``hydrostatic`` pressure split on the lattice step.

        Args:
            grid: The grid of the run.

        Raises:
            NotImplementedError: If the lattice step has the ``hydrostatic`` split.
        """
        super().update_spatial_variables(grid)
        if (
            self.solver_family == "lbm"
            and self.physics_parameters.pressure_split != "lattice"
        ):
            raise NotImplementedError(
                "shallow_water in a porous medium on the lattice step takes "
                "pressure_split: lattice. The hydrostatic split puts g h in the "
                "equilibrium, where a porosity enters the closure."
            )

    @override
    def pore_variables(
        self,
        superficial_density: Tensor,
        superficial_velocity: Tensor,
        porosity: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Compute ``eps h`` and ``u / eps`` from the depth and the superficial velocity.

        Args:
            superficial_density: The depth ``h`` of the water.
            superficial_velocity: The superficial velocity.
            porosity: The porosity ``eps``.

        Returns:
            The bulk mass, which is per bulk area here, and the pore velocity.
        """
        porosity = self.numeric.clamp_floor(porosity)
        return superficial_density * porosity, superficial_velocity / porosity

    @override
    def superficial_variables(
        self, bulk_mass: Tensor, pore_velocity: Tensor, porosity: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Compute the depth and the superficial velocity of a pore state.

        Args:
            bulk_mass: The mass per bulk area, ``eps h``.
            pore_velocity: The pore velocity.
            porosity: The porosity ``eps``.

        Returns:
            The depth and the superficial velocity.
        """
        porosity = self.numeric.clamp_floor(porosity)
        return bulk_mass / porosity, pore_velocity * porosity

    @override
    def dynamic_viscosity(self, intrinsic_density: Tensor) -> Tensor:
        """Return ``h nu`` for the kinematic viscosity of the relaxation."""
        return intrinsic_density * self.relaxation_viscosity()

    @override
    def rest_temperature(self) -> Tensor | float:
        """Return the temperature of the fluid at rest, that of the lattice."""
        return self.lattice.reference_temperature

    @override
    def rest_density(self) -> Tensor | float:
        """Return the depth ``H`` of the water at rest, the reference height."""
        return self.physics_parameters.reference.height

    @override
    def pressure_remainder_force(self, height: Tensor) -> Tensor:
        """
        Return ``-grad(g M^2 / (2 eps) - theta_0 M)``.

        It is the force that the equilibrium leaves out. The equilibrium has the pressure ``theta_0 M`` of the mass per bulk area ``M``. The
        momentum flux of the duct is ``eps g h^2 / 2`` for the depth ``h = M / eps``.

        Args:
            height: The mass per bulk area ``M`` that the populations carry.

        Returns:
            The force, shape ``(B, D, *s)``.
        """
        porosity = self.medium_porosity()
        if porosity is None:
            return super().pressure_remainder_force(height)
        porosity = self.numeric.clamp_floor(porosity)
        theta0 = self.lattice.reference_temperature
        return -self.stencil.gradient(
            porosity * self.get_hydrostatic_pressure(height / porosity)
            - theta0 * height,
            self.solid,
        )

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """Return the sources of the physics and the force of the walls of the pores."""
        return super().moment_source(fields, moments) + self.wall_force(
            fields, moments["height"]
        )

    @override
    def wall_force(self, fields: Fields, mass: Tensor) -> MomentSource:
        """
        Compute ``(g h^2 / 2 - theta_0 H) grad(eps)``.

        It is the force of the walls of the channel. The walls take ``g h^2 grad(eps) / 2`` for the depth ``h = M / eps``. The medium at rest
        holds the mass ``eps H``, whose streamed momentum ``-theta_0 H grad(eps)`` the offset of
        the stream takes out, so the force leaves that part out too. A fluid at the depth ``H``
        at rest then has no force at all, and the stencil that differences the porosity is the
        one that differences the pressure.

        Args:
            fields: The fields of the run. Their ``observables`` can hold the porosity.
            mass: The mass per bulk area ``M``.

        Returns:
            The force as a ``MomentSource``. It is empty where the observables hold no
            porosity.
        """
        porosity = fields.observables.get("porosity")
        if porosity is None:
            return MomentSource()
        porosity = self.numeric.clamp_floor(porosity)
        pressure = self.get_hydrostatic_pressure(mass / porosity)
        rest = self.lattice.reference_temperature * self.rest_density()
        return MomentSource(
            force=(pressure - rest) * self.stencil.gradient(porosity, self.solid)
        )
