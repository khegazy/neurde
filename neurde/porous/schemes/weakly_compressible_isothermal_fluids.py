# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The porous variant of the weakly compressible isothermal fluid.

The physics has one density population ``F`` and the pressure ``p' = c_s^2 (rho - rho_0)``.
In a medium of porosity ``eps`` both solvers carry the mass ``eps rho`` and the pore velocity
``u / eps`` (:mod:`neurde.porous.physics`). The fluid has the pressure ``p' = c_s^2 (rho -
rho_0)`` of its own density ``rho`` and records it. A case states the superficial density
``rho_0 + eps p / c_s^2``, which is the mass less what the solid takes of the reference,
``eps rho + (1 - eps) rho_0``. The registered name is ``weakly_compressible_isothermal_fluids``.

The file holds what depends on this scheme: the map between the stated and the pore variables,
the pressure that the physics records, and the force of the walls of the pores on the lattice
step.

References:
    - [@Whitaker1969]: The pressure force ``-eps grad(p)`` of the volume-averaged equation.
    - [@Gusev2026, Eqs. 3, 39]: The pore variables, and the force ``p grad(eps)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.porous.physics import LBMPorousPhysics, register_porous_physics

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.fields import Fields

type Tensor = torch.Tensor


@register_porous_physics("weakly_compressible_isothermal_fluids")
class PorousWeaklyCompressibleIsothermalFluids(
    LBMPorousPhysics, WeaklyCompressibleIsothermalFluids
):
    """
    The weakly compressible isothermal fluid in a homogenized medium.

    The recorded pressure is the pressure of the fluid itself, ``p' = c_s^2 (rho - rho_0)``
    of the density ``rho = mass / eps``.
    """

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Close the state, with the pressure of the density of the fluid."""
        observables = super().get_observables(moments)
        porosity = self.medium_porosity()
        if porosity is not None:
            observables["pressure"] = self.get_pressure(
                {**observables, "porosity": porosity}
            )
        return observables

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """Compute the recorded pressure of the density of the fluid, ``mass / eps``."""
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
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """Return the sources of the physics and the force of the walls of the pores."""
        return super().moment_source(fields, moments) + self.wall_force(
            fields, moments[self.populations.mass_observable]
        )

    @override
    def pore_variables(
        self,
        superficial_density: Tensor,
        superficial_velocity: Tensor,
        porosity: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Compute ``eps rho_f`` and ``u / eps`` from the LBM density.

        The LBM density is ``rho_0 + eps p / c_s^2``.

        The first result is the mass per bulk volume. It is the density less what the solid
        takes of the reference, ``(1 - eps) rho_0``. The velocity ``u`` is the superficial
        velocity.

        Args:
            superficial_density: The LBM density.
            superficial_velocity: The superficial velocity.
            porosity: The porosity ``eps``.

        Returns:
            The bulk mass and the pore velocity ``u / eps``.
        """
        porosity = self.numeric.clamp_floor(porosity)
        reference = self.physics_parameters.reference.density
        return (
            superficial_density - (1.0 - porosity) * reference,
            superficial_velocity / porosity,
        )

    @override
    def superficial_variables(
        self, bulk_mass: Tensor, pore_velocity: Tensor, porosity: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Compute the LBM density and the superficial velocity of a pore state.

        Args:
            bulk_mass: The mass per bulk volume.
            pore_velocity: The pore velocity.
            porosity: The porosity ``eps``.

        Returns:
            The LBM density and the superficial velocity.
        """
        porosity = self.numeric.clamp_floor(porosity)
        reference = self.physics_parameters.reference.density
        return bulk_mass + (1.0 - porosity) * reference, pore_velocity * porosity

    @override
    def dynamic_viscosity(self, intrinsic_density: Tensor) -> Tensor:
        """Return ``rho nu`` for the kinematic viscosity of the relaxation."""
        return intrinsic_density * self.relaxation_viscosity()

    @override
    def rest_temperature(self) -> Tensor | float:
        """Return the temperature of the fluid at rest, that of the lattice."""
        return self.lattice.reference_temperature

    @override
    def rest_density(self) -> Tensor | float:
        """Return the density ``rho_0`` of the fluid at rest, the reference density."""
        return self.physics_parameters.reference.density

    @override
    def wall_force(self, fields: Fields, mass: Tensor) -> MomentSource:
        """
        Compute the force ``p' grad(eps)`` of the walls of the pores.

        The pressure ``p' = c_s^2 (rho - rho_0)`` is that of the density ``rho = mass / eps``
        of the fluid. The populations carry the pressure ``c_s^2 mass`` of the mass per bulk
        volume, and the momentum flux of the pore variables is ``eps p'`` and not that. The
        walls of the pores take the difference, ``p' grad(eps)``, in excess of what the
        medium at rest holds (:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`).
        The gradient is the own gradient of the lattice
        (:meth:`~neurde.calculators.stencil.LatticeStencil.gradient`), which the stream uses to
        difference the mass.

        Args:
            fields: The fields of the run. Their ``observables`` can hold the porosity.
            mass: The mass per bulk volume, ``eps rho``.

        Returns:
            The force as a ``MomentSource``. It is empty if the observables hold no porosity.
        """
        porosity = fields.observables.get("porosity")
        if porosity is None:
            return MomentSource()
        porosity = self.numeric.clamp_floor(porosity)
        return MomentSource(
            force=self.get_pressure({"density": mass, "porosity": porosity})
            * self.stencil.gradient(porosity)
        )
