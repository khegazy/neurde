# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The porous variant of the compressible ideal gas.

The porosity ``eps`` of the medium is the fraction of the volume that the gas fills, and the
matrix is rigid, at rest and thermally insulating. The equations of the gas in such a medium
are those of a duct of area ``eps``. The conserved variables per bulk volume are the mass
``eps rho``, the momentum ``eps rho w`` for the pore velocity ``w = u / eps`` and the total
energy ``eps E``. The fluxes are ``eps`` times those of the gas, and the walls take the force
``p grad(eps)`` on the momentum and do no work on the energy. The pressure is the pressure of the
fluid, ``p = rho R T``. The registered name is ``compressible_fluids``.

The file holds what depends on this scheme: the map between the superficial state that a case
states and the pore variables of the step, the pressure of the fluid, and its dynamic
viscosity. The temperature is intensive. The energy of the step is that of the bulk, and the
temperature that it gives back is the one of the gas (``E / rho = eps E / (eps rho)``). A case
states the density and the velocity of the gas and its temperature, and the step carries the mass
``eps rho`` and the velocity ``w``. The viscous time reads the density of the fluid
(:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.fluid_observables`, and the pressure of
this class on the lattice step).

The lattice step has the populations ``F`` and ``G`` of the mass and the energy. Their equilibrium
has the pressure ``M R T = eps p`` of the mass ``M`` and the temperature ``T``, which is the
momentum flux of the duct, so that the walls need only the force ``p grad(eps)``
(:meth:`wall_force`). The medium at rest holds the density ``rho_0`` and the temperature ``T_0``
of the reference, and the offset of the stream holds it in both populations
(:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`).

References:
    - [@Gusev2026]: The duct of area ``eps`` and the pore variables.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.porous.physics import LBMPorousPhysics, register_porous_physics

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from neurde.fields import Fields

type Tensor = torch.Tensor


@register_porous_physics("compressible_fluids")
class PorousCompressibleFluids(LBMPorousPhysics, CompressibleFluids):
    """
    The compressible ideal gas in a homogenized medium.

    A case states the density ``rho``, the velocity ``eps w`` and the temperature of the gas.
    The step carries the mass ``eps rho`` and the pore velocity ``w``.

    Attributes:
        rest_defect: The divergence of the energy-flux defect of the gas at rest, which the
            lattice step leaves out of the one that it compensates. ``None`` before the solver
            has built it, and on the finite-volume step.
    """

    rest_defect: Tensor | None = None

    @override
    def pore_variables(
        self,
        superficial_density: Tensor,
        superficial_velocity: Tensor,
        porosity: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Compute ``eps rho`` and ``u / eps`` from the density and superficial velocity.

        Args:
            superficial_density: The density ``rho`` of the gas.
            superficial_velocity: The superficial velocity.
            porosity: The porosity ``eps``.

        Returns:
            The bulk mass and the pore velocity.
        """
        porosity = self.numeric.clamp_floor(porosity)
        return superficial_density * porosity, superficial_velocity / porosity

    @override
    def superficial_variables(
        self, bulk_mass: Tensor, pore_velocity: Tensor, porosity: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Compute the density and the superficial velocity of a pore state.

        Args:
            bulk_mass: The mass per bulk volume, ``eps rho``.
            pore_velocity: The pore velocity.
            porosity: The porosity ``eps``.

        Returns:
            The density of the gas and the superficial velocity.
        """
        porosity = self.numeric.clamp_floor(porosity)
        return bulk_mass / porosity, pore_velocity * porosity

    @override
    def dynamic_viscosity(self, intrinsic_density: Tensor) -> Tensor:
        """Return the constant dynamic viscosity ``mu`` of the gas."""
        return self.physics_parameters.dynamic_viscosity * self.numeric.ones(
            intrinsic_density.shape
        )

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Compute the pressure ``R rho T`` of the density of the fluid.

        The density of the fluid is ``mass / eps``.

        Args:
            observables: The observables of the cells. ``density`` is the mass when the
                observables hold a ``porosity``.

        Returns:
            The pressure of the fluid.
        """
        porosity = observables.get("porosity")
        if porosity is None:
            return super().get_pressure(observables)
        return super().get_pressure(
            {
                **observables,
                "density": observables["density"] / self.numeric.clamp_floor(porosity),
            }
        )

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Close the state with the pressure of the density of the fluid.

        Where the medium has a porosity, the pressure is that of the density
        ``mass / eps``.

        Args:
            moments: The moments of the cells, by name.

        Returns:
            The observables of the cells, by name.
        """
        observables = super().get_observables(moments)
        porosity = self.medium_porosity()
        if porosity is not None:
            observables["pressure"] = self.get_pressure(
                {**observables, "porosity": porosity}
            )
        return observables

    @override
    def bind_rest(self, rest: Fields) -> None:
        """
        Hold the divergence of the energy-flux defect of the gas at rest.

        The maximum-entropy equilibrium of the energy has a defect ``2 rho (R T)^2`` in the flux
        of its flux, which the collision compensates by its divergence. Where the mass
        ``eps rho_0`` of the gas at rest varies, the divergence does not vanish and would move
        the heat flux of the gas at rest. The step leaves out its value at rest.

        Args:
            rest: The carrier of the gas at rest, with the equilibria of ``F`` and ``G``.
        """
        self.rest_defect = self.corrections.energy_flux_defect_divergence(rest)

    @override
    def hold_rest(self, fields: Fields) -> None:
        """
        Take the divergence of the defect at rest out of the one that the step stored.

        Args:
            fields: The carrier of the step, updated in place.
        """
        if self.rest_defect is not None:
            key = "energy_flux_defect_divergence"
            fields.mesoscopic[key] = fields.mesoscopic[key] - self.rest_defect

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """Return the sources of the physics and the force of the walls of the pores."""
        return super().moment_source(fields, moments) + self.wall_force(
            fields, moments["density"]
        )

    @override
    def rest_density(self) -> Tensor | float:
        """
        Return the density of the gas at rest, the reference density of the physics.

        Returns:
            The reference density of the physics. ``1`` where a case states none.
        """
        density = self.physics_parameters.reference.density
        return 1.0 if density is None else density

    @override
    def rest_temperature(self) -> Tensor | float:
        """
        Return the temperature of the gas at rest, the reference temperature.

        Returns:
            The reference temperature of the physics. The reference temperature of the
            lattice where a case states none.
        """
        temperature = self.physics_parameters.reference.temperature
        return (
            self.lattice.reference_temperature if temperature is None else temperature
        )

    @override
    def wall_force(self, fields: Fields, mass: Tensor) -> MomentSource:
        """
        Compute ``(p - p_0) grad(eps)``, the force of the walls of the pores.

        The walls take ``p grad(eps)`` for the pressure ``p = R rho T`` of the gas of the density
        ``rho = M / eps``. The equilibrium of the populations has ``M R T = eps p``, which is the
        momentum flux of the duct, so that this is the whole of the force. The medium at rest
        holds the pressure ``p_0 = R rho_0 T_0``, whose streamed momentum
        ``-p_0 grad(eps)`` the offset of the stream takes out, so the force leaves that part out
        too.

        Args:
            fields: The fields of the run. Their ``observables`` hold the porosity and the
                temperature.
            mass: The mass per bulk volume ``M``.

        Returns:
            The force as a ``MomentSource``. It is empty where the observables hold no
            porosity.
        """
        observables = fields.observables
        porosity = observables.get("porosity")
        if porosity is None:
            return MomentSource()
        pressure = self.get_pressure({**observables, "density": mass})
        rest = (
            self.physics_parameters.R_specific
            * self.rest_density()
            * self.rest_temperature()
        )
        return MomentSource(
            force=(pressure - rest)
            * self.stencil.gradient(self.numeric.clamp_floor(porosity))
        )
