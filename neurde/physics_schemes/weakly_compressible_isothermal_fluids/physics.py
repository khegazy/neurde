# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registered ``WeaklyCompressibleIsothermalFluids`` physics.

The file defines the isothermal fluid physics with one density population ``F`` and the
weakly compressible Navier-Stokes limit. It states the populations of the LBM and the
finite-volume solver, the closure from moments to observables, the pressure
reference, and the capabilities that the solvers read.

Each physics keeps its class in its own ``physics.py``.
``neurde.physics_schemes.plugins`` imports this file so that ``@register_physics`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final, override

import torch
from torch import Tensor

from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    ShiftedPopulations,
    StatedByPressure,
)
from neurde.physics_schemes.common.isothermal import IsothermalPhysics
from neurde.physics_schemes.common.moments import density_moment
from neurde.physics_schemes.common.multipole import (
    MultipoleSourceTarget,
    multipole_source,
    multipole_variables,
)
from neurde.physics_schemes.registry import register_physics
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (
    WeaklyCompressibleFluidsPhysicsParameters,
)
from neurde.units.system import UnitSystem
from neurde.units.validation import CheckResult, check_second_order_peak_velocity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.fields import Fields
    from neurde.units.conversion import ConversionFactors


@register_physics("weakly_compressible_isothermal_fluids")
class WeaklyCompressibleIsothermalFluids(
    IsothermalPhysics[WeaklyCompressibleFluidsPhysicsParameters],
    MultipoleSourceTarget[WeaklyCompressibleFluidsPhysicsParameters],
    ShiftedPopulations,
    StatedByPressure,
):
    """
    The isothermal fluid physics with one density population ``F``.

    It is the weakly compressible Navier-Stokes limit, with ``p = c_s^2 rho``. The
    constructor is the one of :class:`~neurde.physics_schemes.base.physics.BasePhysics`.
    """

    density_moment = density_moment

    PhysicsParameters: Final = WeaklyCompressibleFluidsPhysicsParameters

    # density = Sum_q F_q
    pressure_convention: ClassVar[PressureConvention] = PressureConvention.FLUCTUATION

    preserves_geometry: ClassVar[bool] = True

    subgrid_eddy_viscosity: ClassVar[bool] = True

    absent_pressure_reference_hint: ClassVar[str] = (
        "Set parameters.p_ref (or an initial_conditions.pressure field, "
        "or parameters.gas_temperature) to record absolute pressure."
    )

    population_rest: Tensor | None = None
    rest_moments: dict[str, Tensor] | None = None
    """
    What each moment gains from the rest of the shifted mass population, by name.

    The shift is for the low precision capability [@Lehmann2022].
    """

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Declare the isothermal population, its observables and the source fields."""
        owner = cls.__name__
        return (
            observable("density", D, owner=owner),
            observable("velocity", D, owner=owner, vector=True),
            observable("temperature", D, owner=owner),
            observable("pressure", D, owner=owner),
            *multipole_variables(D, owner),
            mesoscopic("time_scale", owner=owner),
        )

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    def derived_reference_offsets(
        self, units: UnitSystem, conversion: ConversionFactors
    ) -> dict[str, tuple[float, str]]:
        """
        Engage the affine pressure offset with the resolved ``p_ref``.

        The method also stores ``p_ref`` in ``self.pressure_reference``. It stores ``None``
        if no ``p_ref`` resolves.

        Args:
            units: The unit system of the case.
            conversion: The conversion factors of the run.

        Returns:
            ``{"pressure": (p_ref, provenance)}``, or an empty dict if no ``p_ref``
            resolves.
        """
        resolved = self.physics_parameters.resolve_pressure_reference(
            units=units,
            initial_conditions=self.initial_conditions,
            conversion=conversion,
        )
        if resolved is None:
            self.pressure_reference = None
            return {}
        p_ref, provenance = resolved
        self.pressure_reference = p_ref
        return {"pressure": (p_ref, provenance)}

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Close the state: ``u = j / rho``, the isothermal temperature and pressure."""
        density = moments["density"]
        observables = {
            "density": density,
            "velocity": moments["momentum_density"] / self.numeric.clamp_floor(density),
            "temperature": self.constant_temperature(density),
        }
        observables["pressure"] = self.get_pressure(observables)
        return observables

    @override
    def moments(self, populations: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Compute the moments, with the rest that a low precision shift removes."""
        moments = super().moments(populations)
        for name, gain in (self.rest_moments or {}).items():
            moments[name] = moments[name] + gain
        return moments

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Compute the recorded pressure, the fluctuation ``p' = c_s^2 (rho - rho_0)``.

        The result is in the lattice frame. The undisturbed state records exactly zero and
        not ``c_s^2 rho_0``.

        Args:
            observables: The observables of the state, with ``density``.

        Returns:
            The fluctuation pressure.
        """
        return self.physics_parameters.fluid_sound_speed**2 * (
            observables["density"] - self.physics_parameters.reference.density
        )

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """Return the Guo body force and the multipole sources."""
        force = fields.forcing.get("momentum_source")
        return MomentSource(force=force) + multipole_source(fields)

    # -------------------------------------------------------------------------------- #
    #                                   CAPABILITIES                                   #
    # -------------------------------------------------------------------------------- #

    @override
    def bind_population_rest(self, rest: Tensor | None) -> None:
        """
        Store the mass population shifted by ``rest``, or whole if it is None.

        The shift is for the low precision capability [@Lehmann2022]. The gain of each
        moment is the rest sum of the zeroth-order terms of the mass population. A first
        moment of a symmetric set of links is not shifted, and neither is a moment of
        another population.
        """
        self.population_rest = rest
        self.rest_moments = None
        if rest is None:
            return
        mass = self.populations.mass_label
        self.rest_moments = {}
        for declared in self.populations.moments:
            weights = [
                term.factor
                for term in declared.terms
                if term.order == 0 and term.population == mass
            ]
            if weights:
                self.rest_moments[declared.name] = sum(weights) * rest.sum()

    @override
    def get_temperature_from_pressure(self, pressure: Tensor, mass: Tensor) -> Tensor:
        """Return the isothermal temperature, whatever the pressure."""
        # The stated pressure is not read, because ``p = c_s^2 rho`` is the fluid's own.
        del pressure
        return self.constant_temperature(mass) * torch.ones_like(mass)

    @override
    def get_density(self, pressure: Tensor, temperature: Tensor) -> Tensor:
        """
        Compute the density whose recorded pressure is a given pressure.

        This is the inverse of :meth:`get_pressure`, ``rho = rho_0 + p / cs^2``.

        The pressure that a boundary prescribes is in the units that the physics records
        it in. That is the fluctuation about ``p_ref``, because the unit table subtracts
        ``p_ref`` from an authored absolute pressure. A pressure outlet at the reference
        pressure therefore sits at the reference density. The fluid is isothermal, so the
        temperature does not enter.

        Args:
            pressure: The recorded pressure.
            temperature: The temperature. The method ignores it.

        Returns:
            The density.
        """
        del temperature
        return (
            self.physics_parameters.reference.density
            + pressure / self.physics_parameters.fluid_sound_speed**2
        )

    # -------------------------------------------------------------------------------- #
    #                                    SPECIFICS                                     #
    # -------------------------------------------------------------------------------- #

    def peak_velocity_check(self, fields: Fields) -> CheckResult:
        """
        Check the fastest flow speed of a state against the limits of the equilibrium.

        The velocity of a medium is the pore velocity ``u / eps``, and the check reads it
        so when the observables hold a porosity.

        Args:
            fields: The state after an accepted step, with a velocity.

        Returns:
            The check.
        """
        speed = self.context.grid.link_frame.in_unit_links(
            torch.linalg.vector_norm(
                fields.observables["velocity"], dim=1, keepdim=True
            )
        )
        return check_second_order_peak_velocity(
            speed.amax().item(),
            self.lattice.reference_sound_speed,
            self.context.units.system.tolerances.compressibility,
            porous="porosity" in fields.observables,
        )

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check the fastest flow speed against the limits of the second-order equilibrium.

        The equilibrium is the one of the lattice (see
        :func:`~neurde.units.validation.check_second_order_peak_velocity`). The finite-volume
        step has no such equilibrium to be unstable in. A surrogate that does not predict
        the velocity has nothing to check.

        Args:
            fields: The state after an accepted step.

        Returns:
            The checks of the base class, then the peak-velocity check. The method returns
            only the base checks on the finite-volume step, or if ``fields`` has no
            velocity.
        """
        checks = super().rollout_checks(fields)
        if self.solver_family != "lbm" or fields.observables.get("velocity") is None:
            return checks
        return [*checks, self.peak_velocity_check(fields)]
