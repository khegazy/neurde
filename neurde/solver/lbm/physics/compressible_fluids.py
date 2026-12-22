# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible fluids physics for the lattice Boltzmann solver.

The populations are F and G.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from torch import Tensor

from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.forcing.energy_population import energy_population_source
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.common.capabilities import (
    GuoBodyForceTarget,
    SourcePopulations,
)
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.lbm.physics.base import LBMPhysics
from neurde.units.relaxation import relaxation_rate

if TYPE_CHECKING:
    from neurde.solver.lbm.collide_step import CollideStep


ENERGY_POPULATION_FACTOR = 2.0
"""The factor of the energy population ``G``, which carries ``2 rho E``."""


@register_physics_family("lbm")
class LBMCompressibleFluids(
    LBMPhysics[CompressibleFluidsPhysicsParameters],
    CompressibleFluids,
    GuoBodyForceTarget,
    SourcePopulations,
):
    """
    The compressible fluids physics as the lattice Boltzmann solver steps it.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (
            # The equilibrium of F carries the pressure tensor rho (u u + R T delta) at
            # the gas's own temperature: the product form does, exactly. The isothermal
            # closures carry the lattice's (`levermore_isothermal` reads no temperature,
            # its pressure is rho T_L: 33 % off at T = 0.25), `polynomial` has a
            # diagonal stress off by rho u^2 (1 - 3T) / (2T), and `entropic`, a closed
            # form derived at T_L, conserves neither mass nor momentum off it.
            LBMPopulation(
                "F",
                moment="density_moment",
                numeric_closures=frozenset({"extended"}),
            ),
            # The energy population has `sum G = 2 rho E` and the flux of the energy flux
            # of the gas: the closures that fix the energy (`levermore`, the product
            # form). A mass closure seeds it as a mass population (`sum G = rho`).
            LBMPopulation(
                "G",
                moment="total_energy_moment",
                numeric_closures=frozenset({"levermore", "extended"}),
            ),
        ),
        (
            Moment("density", Term("F", 0)),
            Moment("momentum_density", Term("F", 1)),
            Moment("energy_density", Term("G", 0, 0.5)),
        ),
        mass_label="F",
    )

    @override
    def after_equilibria(self, fields: Fields) -> None:
        """
        Store the corrections that the lattice reads off the equilibrium observables.

        See :meth:`LatticeCorrections.after_equilibria`.

        Args:
            fields: The fields of the run.
        """
        self.corrections.after_equilibria(fields)

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide the populations after equation 2 of [@Saadat2021].

        ``F`` relaxes at the momentum time scale. ``G`` relaxes at the same scale with the
        stabilizer scale of ``F`` set. The collision then adds what the lattice cannot carry and
        what the Prandtl number asks for to what the populations collided to
        (:class:`LatticeCorrections`).

        Args:
            fields: The fields of the run.
            step: The collide step that provides the relaxation and the source delivery.
        """
        times = self.viscous_times(fields.observables, **self.lattice_step())
        tau_momentum = step.relax("F", times["F"], stabilized=True)
        step.relax("G", times["G"], stabilized=False)  # G reuses the scale F set
        step.deliver_sources()

        corrections = self.corrections
        G_collided = fields.dists["G_collided"]
        # [@Saadat2021, Eqs. 28-31]: the extension of the equilibrium that cancels the
        # lattice's third-moment anomaly in the momentum equation
        if self.lattice.has_diagonal_third_moment_anomaly:
            fields.dists["F_collided"] = fields.dists[
                "F_collided"
            ] + corrections.anomaly_compensation(fields)

        # [@Saadat2019, Eqs. 40-41]: the energy population relaxes at the thermal time of
        # the viscous part
        tau_thermal = corrections.tau_energy_from_momentum(tau_momentum)
        fields.mesoscopic["thermal_time_scale"] = tau_thermal
        fields.mesoscopic["thermal_time"] = self.thermal_time(
            fields.mesoscopic[viscous_time_key(self.populations.mass_label)]
        )

        # [@Saadat2021, Eq. 46]: collided at the momentum rate with the rest, G needs the
        # difference of the rates times the heat flux of its quasi-equilibrium
        fields.dists["G_collided"] = (
            G_collided
            + corrections.heat_flux_excess(fields)
            * (relaxation_rate(tau_momentum) - relaxation_rate(tau_thermal))
            + corrections.energy_flux_compensation(fields)
        )

    @override
    def population_source(
        self, fields: Fields, source: MomentSource
    ) -> dict[str, Tensor]:
        """
        Return the energy source on the energy population, ``2 w_i S``.

        The weights are those of the lattice at the temperature of the cell. The
        energy rises by ``S`` a step with ``dt = 1``, because ``sum G = 2 rho E``. A
        share ``1 - 1/(2 tau)`` of the source enters after the collision, and the
        populations hold the half step back (:mod:`neurde.solver.lbm.forcing.population_source`).
        This is the discrete form of the continuum-IBM sources of [@Lerogeron2025]:
        ``W^IB = (u_B + u*) / 2 . f^IB`` and ``Q^IB = rho C_v (T_B - T*) / dt``.

        Args:
            fields: The state that holds the temperature.
            source: The moment source. Its ``energy`` is the rate ``S``.

        Returns:
            The energy population by label, or ``{}`` when the source has no energy.

        References:
            - [@Lerogeron2025]: the continuum-IBM sources ``W^IB`` and ``Q^IB``.
        """
        if source.energy is None:
            return {}
        label = self.populations.energy_label
        assert label is not None
        weights = self.lattice.weights(fields.observables["temperature"])
        return {
            label: energy_population_source(
                source.energy, weights, alpha=ENERGY_POPULATION_FACTOR
            )
        }

    def energy_population_per_temperature_flux(self, density: Tensor) -> Tensor:
        """
        Return ``2 rho Cv``, the energy population flux per unit temperature flux.

        A flux ``F`` of temperature is a flux ``rho Cv F`` of energy. ``G`` carries twice the energy
        density, ``sum_q G_q = 2 rho E``. See :meth:`finalize_step_observables`.

        Args:
            density: The density.

        Returns:
            The factor ``2 rho Cv``.
        """
        return 2.0 * density * self.physics_parameters.Cv

    def get_collided_density_and_temperature(
        self, fields: Fields
    ) -> tuple[Tensor, Tensor]:
        """
        Return the density and the temperature of ``F_collided`` and ``G_collided``.

        The temperature comes from ``sum G = 2 rho E``.

        Args:
            fields: The fields of the run. The method reads ``F_collided`` and ``G_collided``.

        Returns:
            The density and the temperature.
        """
        collided = {"F": fields.dists["F_collided"], "G": fields.dists["G_collided"]}
        closed = self.get_observables(self.moments(collided))
        return closed["density"], closed["temperature"]
