# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible fluids physics.

The registered ``compressible_fluids`` physics has the populations F and G for the LBM
and ft and gt for the finite-volume solver.

Each physics keeps its class in its own `physics.py`. The module
`neurde.physics_schemes.plugins` imports it so that ``@register_physics`` runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, override

import torch
from torch import Tensor

from neurde.calculators.stencil import LatticeStencil
from neurde.fields import Fields
from neurde.fields.variables.names import thermal_time_variable
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    GasThermodynamics,
    StatedByPressure,
    StencilReader,
)
from neurde.physics_schemes.common.equation_of_state import (
    pressure_from_internal_energy,
)
from neurde.physics_schemes.common.moments import density_moment
from neurde.physics_schemes.compressible_fluids.corrections import LatticeCorrections
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.registry import register_physics

if TYPE_CHECKING:
    from neurde.lattice import Lattice


@register_physics("compressible_fluids")
class CompressibleFluids(
    BasePhysics[CompressibleFluidsPhysicsParameters],
    GasThermodynamics,
    StatedByPressure,
    StencilReader,
):
    """
    The compressible ideal-gas physics with an energy population.

    The LBM populations are F and G. The finite-volume populations are ft and gt. The registered name is
    ``compressible_fluids``.

    Args:
        physics_config: The physics config of the case.
        lattice: The lattice the physics binds.
        context: The run's context.
        logger: The process log of the run.
    """

    density_moment = density_moment

    PhysicsParameters: Final = CompressibleFluidsPhysicsParameters

    # `collide` corrects G by the time scale F's collision applied, which the solver
    # publishes for every collision.
    reads = frozenset({"momentum_time_scale"})

    # The LBM's G carries twice the energy density, Sum_q G_q = 2*rho*E, so the energy is
    # half its sum (docs/kinetic-theory/compressible.qmd, "Moments of the populations"). The finite-volume pair (ft, gt) sums
    # differently: its gt is the internal-energy complement of the kinetic energy of ft,
    # rho E = Sum_q |v_q|^2 ft_q / 2 + Sum_q gt_q [@Kallikounis2022, Eq. 8], and each
    # term takes the nodes of its own population.
    pressure_convention: ClassVar[PressureConvention] = PressureConvention.ABSOLUTE

    preserves_geometry: ClassVar[bool] = True

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the populations, their observables and the energy relaxation scale.

        The two-population collision needs the energy relaxation scale.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The variable specs of the physics.
        """
        owner = cls.__name__
        return (
            observable("density", D, owner=owner),
            observable("velocity", D, owner=owner, vector=True),
            observable("specific_energy", D, owner=owner),
            observable("temperature", D, owner=owner),
            observable("pressure", D, owner=owner),
            mesoscopic("thermal_time_scale", owner=owner),
            thermal_time_variable(owner=owner),
            mesoscopic("anomaly_divergence", owner=owner, components=D),
            mesoscopic("energy_flux_defect_divergence", owner=owner, components=D),
            mesoscopic("time_scale", owner=owner),
        )

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def setup_system_parameters(self, lattice: Lattice) -> None:
        """
        Bind the lattice and difference the observables as a periodic domain does.

        The observables are differenced over a periodic grid until the solver binds its stencil
        (:meth:`bind_stencil`).

        Args:
            lattice: The lattice to bind.
        """
        super().setup_system_parameters(lattice)
        self.stencil = LatticeStencil(
            self.context.layout, lattice, frozenset(range(lattice.D))
        )
        self.corrections = LatticeCorrections(self)

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Return the observables of the moments.

        The velocity is ``u = j / rho``. The specific total energy is ``E = (rho E) / rho``, equal
        to ``Cv T + |u|^2/2``, in L^2/t^2. The method then computes the temperature that is left. The
        pressure is ``(gamma - 1)`` times :meth:`internal_energy`. It is ``R rho T`` where the
        density is above the floor.

        Args:
            moments: The density, the momentum density and the energy density.

        Returns:
            The density, velocity, specific energy, temperature and pressure.
        """
        density = moments["density"]
        density_safe = self.numeric.clamp_floor(density)
        velocity = moments["momentum_density"] / density_safe
        energy = moments["energy_density"] / density_safe
        observables = {
            "density": density,
            "velocity": velocity,
            "specific_energy": energy,
            "temperature": self.get_temperature_from_energy(velocity, energy),
        }
        observables["pressure"] = pressure_from_internal_energy(
            self.internal_energy(moments),
            self.physics_parameters.specific_heat_ratio,
        )
        return observables

    def internal_energy(self, moments: Mapping[str, Tensor]) -> Tensor:
        """
        Return the internal energy per volume ``E - |m|^2 / 2 rho``, unfloored.

        Args:
            moments: The density, the momentum density and the energy density.

        Returns:
            The internal energy, shape ``(B, 1, *spatial)``. It is negative where the
            kinetic energy is more than the total energy.
        """
        mass = self.numeric.clamp_floor(moments["density"])
        momentum = moments["momentum_density"]
        return (
            moments["energy_density"]
            - 0.5 * (momentum * momentum).sum(dim=1, keepdim=True) / mass
        )

    def get_temperature_from_energy(self, velocity: Tensor, energy: Tensor) -> Tensor:
        """
        Return the temperature that the specific total energy leaves.

        Args:
            velocity: The velocity, shape ``(B, D, *spatial)``.
            energy: The specific total energy, shape ``(B, 1, *spatial)``.

        Returns:
            The temperature ``(E - |u|^2 / 2) / Cv``, shape ``(B, 1, *spatial)``.
        """
        return (
            energy - torch.sum(velocity**2, dim=1, keepdim=True) / 2
        ) / self.physics_parameters.Cv

    def total_energy_moment(
        self, variables: Mapping[str, Tensor], order: int
    ) -> Tensor:
        """
        Return the moment of the energy population: ``2 rho E`` or ``2 (rho E + p) u``.

        ``E = C_v T + |u|^2 / 2``. ``C_v`` is ``R / (gamma - 1)`` for the
        ``specific_heat_ratio`` of the variables when they carry one, and the ``Cv`` of
        the parameters otherwise.

        Args:
            variables: The observables, with ``density``, ``velocity`` and
                ``temperature``.
            order: The order of the moment, 0 or 1.

        Returns:
            ``2 rho E``, shape ``(B, 1, *spatial)``, or the flux ``2 (rho E + p) u``,
            with the components of the velocity.
        """
        parameters = self.physics_parameters
        gamma = variables.get("specific_heat_ratio")
        heat_capacity = (
            parameters.Cv if gamma is None else parameters.R_specific / (gamma - 1.0)
        )
        return self.energy_moment(
            variables,
            order,
            heat_capacity=heat_capacity,
            r_specific=parameters.R_specific,
        )

    @classmethod
    def energy_moment(
        cls,
        variables: Mapping[str, Tensor],
        order: int,
        *,
        heat_capacity: Tensor,
        r_specific: Tensor,
    ) -> Tensor:
        """
        Return ``2 rho E`` or ``2 (rho E + p) u`` for the given gas constants.

        :meth:`total_energy_moment` passes the constants of the run. The Levermore
        equilibrium passes those of each cell, which a synthetic sample can carry, and a
        density of 1 for the moments per unit mass.

        Args:
            variables: The observables, with ``density``, ``velocity`` and
                ``temperature``. The components are on axis 1.
            order: The order of the moment, 0 or 1.
            heat_capacity: ``C_v``, broadcastable to the temperature.
            r_specific: ``R``, broadcastable to the temperature.

        Returns:
            ``2 rho E``, with one component on axis 1, or the flux, with the
            components of the velocity.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        velocity = variables["velocity"]
        energy = heat_capacity * variables["temperature"] + 0.5 * (
            velocity.square().sum(dim=1, keepdim=True)
        )
        moment0 = 2.0 * variables["density"] * energy
        match order:
            case 0:
                return moment0
            case 1:
                pressure = cls.ideal_gas_pressure(
                    variables["density"], variables["temperature"], r_specific
                )
                return 2.0 * torch.cat(
                    [
                        cls.energy_flux(0.5 * moment0, pressure, velocity, axis)
                        for axis in range(velocity.shape[1])
                    ],
                    dim=1,
                )
            case _:
                raise ValueError(f"total_energy_moment has no order {order}")

    @staticmethod
    def momentum_flux(
        momentum: Tensor, velocity: Tensor, pressure: Tensor, axis: int
    ) -> Tensor:
        """
        Return ``rho u u_a + p e_a``, the momentum flux of the Euler equations.

        Args:
            momentum: ``rho u``.
            velocity: ``u``.
            pressure: The pressure.
            axis: The spatial axis of the flux.

        Returns:
            The flux, shaped like the momentum.
        """
        diagonal = torch.zeros_like(momentum)
        diagonal[:, axis] = 1.0
        return momentum * velocity[:, axis : axis + 1] + pressure * diagonal

    @staticmethod
    def energy_flux(
        energy: Tensor, pressure: Tensor, velocity: Tensor, axis: int
    ) -> Tensor:
        """
        Return ``(E + p) u_a``, the energy flux of the Euler equations.

        Args:
            energy: The total energy per volume ``E``.
            pressure: The pressure.
            velocity: ``u``.
            axis: The spatial axis of the flux.

        Returns:
            The flux, shaped like the energy.
        """
        return (energy + pressure) * velocity[:, axis : axis + 1]

    @staticmethod
    def ideal_gas_pressure(
        density: Tensor, temperature: Tensor, r_specific: Tensor
    ) -> Tensor:
        """
        Return ``p = R rho T``, the equation of state of the gas.

        Args:
            density: The density.
            temperature: The temperature.
            r_specific: The specific gas constant.

        Returns:
            The pressure.
        """
        return r_specific * density * temperature

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @property
    @override
    def kinematic_viscosity_lattice(self) -> Tensor | None:
        """
        The lattice kinematic viscosity of the case, when the case states one.

        The collision relaxes by the dynamic viscosity (``get_collision_time_scale``).
        The value ``nu_l`` is the reference-state value that the case stated or that its
        freestream closure derived. It is ``None`` for a case that authors
        ``dynamic_viscosity``.
        """
        return self.solver_parameters.kinematic_viscosity

    @override
    def viscous_time(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: Tensor,
        node_variance: Tensor,
    ) -> Tensor:
        """
        Return the per-cell momentum relaxation time ``mu_l / p_l``.

        The numerator is the dynamic viscosity. The denominator is the local isothermal pressure
        ``p_l = rho * R_lat * T`` [@Saadat2019, Eq. 40]. The finite-volume solver ``tau = mu / p`` of
        [@Kallikounis2024, Eq. 84] is the same. The pressure is never adiabatic with ``gamma``. The
        viscosity is a constant ``mu`` whichever way a case authored it. A kinematic viscosity closes
        to ``rho_ref nu``.

        Args:
            observables: The observables of the state.
            dt: The time step. The method does not read it.
            node_variance: The variance of the lattice nodes. The method does not read it.

        Returns:
            The viscous time.
        """
        del dt, node_variance
        return self.physics_parameters.dynamic_viscosity / self.numeric.clamp_floor(
            self.get_pressure(observables)
        )

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """
        Return the body force (Guo) and the energy source of the physics.

        The energy source is ``W + Q`` of an immersed obstacle.

        Args:
            fields: The fields of the run.
            moments: The moments of the populations. The method does not read them.

        Returns:
            The source. It is empty when neither the force nor the energy source is present.
        """
        del moments
        force = fields.forcing.get("momentum_source")
        energy = fields.forcing.get("energy_source")
        return MomentSource(force=force, energy=energy)

    # -------------------------------------------------------------------------------- #
    #                                   CAPABILITIES                                   #
    # -------------------------------------------------------------------------------- #

    @property
    @override
    def gas_constant(self) -> Tensor:
        """The specific gas constant ``R_specific``."""
        return self.physics_parameters.R_specific

    @property
    @override
    def specific_heat_ratio(self) -> Tensor:
        return self.physics_parameters.specific_heat_ratio

    @property
    @override
    def heat_capacity(self) -> Tensor:
        return self.physics_parameters.Cv

    @property
    @override
    def prandtl(self) -> Tensor:
        return self.physics_parameters.prandtl

    @override
    def get_specific_energy(self, velocity: Tensor, temperature: Tensor) -> Tensor:
        return (
            temperature * self.physics_parameters.Cv
            + torch.sum(velocity**2, dim=1, keepdim=True) / 2
        )

    @override
    def thermal_time(self, viscous: Tensor) -> Tensor:
        """
        Return the heat-flux time ``tau_2 = tau_1 / Pr`` from the viscous one.

        The relation is ``Pr = tau_1 / tau_2``, with ``mu = tau_1 rho T`` and
        ``kappa = tau_2 rho C_p T`` [@Kallikounis2024, Eqs. 84-87]. It holds in whatever
        time units ``viscous`` is.

        Args:
            viscous: The viscous time ``tau_1``.

        Returns:
            The heat-flux time ``tau_2``.
        """
        return viscous / self.physics_parameters.prandtl

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the ideal-gas pressure ``p = R_specific rho T``.

        This is the single EOS producer for the LBM finalize, the collision-time denominators and
        the finite-volume solver ``Kinetics.pressure``. ``R_specific`` is the lattice-frame gas constant. Under the
        derived temperature scale ``R_lat = 1``.

        Args:
            observables: The observables of the state, with ``density`` and ``temperature``.

        Returns:
            The pressure.
        """
        return self.ideal_gas_pressure(
            observables["density"],
            observables["temperature"],
            self.physics_parameters.R_specific,
        )

    @override
    def get_temperature_from_pressure(self, pressure: Tensor, mass: Tensor) -> Tensor:
        """
        Return the temperature ``T = p / (R rho)``.

        The floor guards the state variable ``R rho``.

        Args:
            pressure: The pressure.
            mass: The density.

        Returns:
            The temperature, shaped like ``mass``.
        """
        return pressure / self.numeric.clamp_floor(self.gas_constant * mass)

    @override
    def get_density(self, pressure: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the density at *pressure* and *temperature*.

        A boundary that prescribes a pressure uses the result.

        The density is in the lattice frame. The divisor ``R_specific T`` is a state variable,
        and the floor guards it. A cold gas keeps its density and is not lifted to roundoff.

        Args:
            pressure: The prescribed pressure.
            temperature: The temperature of the state.

        Returns:
            The density.
        """
        return pressure / self.numeric.clamp_floor(self.gas_constant * temperature)

    @override
    def bind_stencil(self, stencil: LatticeStencil) -> None:
        self.stencil = stencil

    # -------------------------------------------------------------------------------- #
    #                                    SPECIFICS                                     #
    # -------------------------------------------------------------------------------- #

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #
