# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The runtime parameters of the weakly compressible isothermal fluids physics.

The case holds the compose-time :class:`WeaklyCompressibleParameters`. The run holds
:class:`WeaklyCompressibleFluidsPhysicsParameters`, which use the isothermal lattice
thermodynamics.

Each physics keeps its runtime parameters in its own ``parameters.py``, on the shared
bases of ``neurde.physics_schemes.base.physics_parameters``. The physics class in
``physics.py`` imports this file, and ``from_case_parameters`` builds the tensors here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

import torch
from torch import Tensor

from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
)
from neurde.physics_schemes.base.physics_parameters import (
    IsothermalPhysicsParameters,
    ReferenceState,
)
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.units.similarity import SimilarityParameters
from neurde.utils.dict_utils import NOTHING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.numeric import Numeric
    from neurde.units.conversion import ConversionFactors
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True)
class WeaklyCompressibleReferenceState(ReferenceState):
    """
    The runtime reference density of isothermal weakly compressible flow.

    Args:
        density: The reference density ρ. It is typically the rest density of the lattice.
    """

    density: Tensor


@dataclass(frozen=True, slots=True)
class WeaklyCompressibleFluidsPhysicsParameters(
    IsothermalPhysicsParameters[WeaklyCompressibleParameters]
):
    """
    The runtime weakly compressible isothermal physics parameters.

    The thermodynamics are those of :class:`IsothermalPhysicsParameters`. ``reynolds``
    sets the transport together with ``mach`` and the lattice sound speed. The base classes
    add ``mach``, ``temperature``, ``R_specific`` and ``specific_heat_ratio``.

    Args:
        reference: The reference state. It holds the reference density.
        reynolds: The Reynolds number, for the scaling of the viscosity and the collision.
        p_ref: The authored ambient pressure for the fluctuation recording, in physical
            units. ``None`` means that the case authors none.
        molar_mass: Optional gas metadata. With ``gas_temperature`` it resolves the
            specific gas constant of the reference pressure.
        fluid: Optional gas metadata. It names the fluid that gives the specific gas
            constant, read like ``molar_mass``.
        gas_temperature: The physical temperature of the gas in kelvin. When it is
            set and no ``p_ref`` or initial pressure gives one, the reference pressure
            is ``rho R T`` of the gas.
    """

    reference: WeaklyCompressibleReferenceState
    reynolds: Tensor
    p_ref: float | None = None
    molar_mass: float | None = None
    fluid: str | None = None
    gas_temperature: float | None = None

    @override
    def similarity(self) -> SimilarityParameters:
        """
        Return the Reynolds and Mach numbers that the case states.

        Returns:
            The groups. The Knudsen number is ``Ma / Re``.
        """
        return SimilarityParameters.stated(reynolds=self.reynolds, mach=self.mach)

    def resolve_kinematic_viscosity(self, length: Tensor) -> Tensor:
        """
        Resolve the lattice viscosity ``nu_l = U L / Re``, with ``U = Ma c_s``.

        Args:
            length: The length ``L`` that the Reynolds number is measured on, in the
                solver's units.

        Returns:
            The lattice kinematic viscosity.
        """
        return self.velocity_init * length / self.reynolds

    @override
    def reference_offsets(
        self,
        *,
        units: UnitSystem,
        initial_conditions: Mapping[str, Any] = NOTHING,
        conversion: ConversionFactors | None = None,
    ) -> dict[str, float]:
        """
        Return the resolved ``p_ref`` as the pressure offset.

        The recorded value adds it back.

        Args:
            units: The unit system of the case.
            initial_conditions: The initial conditions of the case.
            conversion: The conversion factors of the run.

        Returns:
            ``{"pressure": p_ref}``, or an empty dict if no ``p_ref`` resolves.
        """
        resolved = self.resolve_pressure_reference(
            units=units, initial_conditions=initial_conditions, conversion=conversion
        )
        return {} if resolved is None else {"pressure": resolved[0]}

    def resolve_pressure_reference(
        self,
        *,
        units: UnitSystem,
        initial_conditions: Mapping[str, Any] = NOTHING,
        conversion: ConversionFactors | None = None,
    ) -> tuple[float, str] | None:
        """
        Resolve the physical reference pressure ``p_ref`` and where it came from.

        The method reads the slots of the precedence order (see
        :mod:`neurde.units.pressure_reference`). The first slot that holds a value wins.
        The order is the authored ``p_ref``, the mean of ``initial_conditions.pressure``,
        and the gas equation of state, which applies when ``gas_temperature`` is set.
        The parameters answer, so that the context can put the offset in its units table
        before any physics exists.

        Args:
            units: The unit system of the case.
            initial_conditions: The initial conditions of the case. The mean of the
                ``pressure`` entry gives ``p_ref`` if no ``p_ref`` is authored.
            conversion: The conversion factors of the run. The gas equation of state
                uses them.

        Returns:
            ``(p_ref, provenance)``, with the provenance ``config``, ``ic_mean`` or
            ``gas_eos``. ``None`` means that no slot holds a value. A lattice run returns
            ``None``.
        """
        if units.name in (None, "lattice"):
            return None
        if self.p_ref is not None:
            return self.p_ref, "config"
        ic_pressure = initial_conditions.get("pressure")
        if ic_pressure is not None:
            p_ref = float(torch.as_tensor(ic_pressure, dtype=torch.float64).mean())
            return p_ref, "ic_mean"
        if self.gas_temperature is not None:
            assert conversion is not None
            gas_constant = resolve_specific_gas_constant(
                molar_mass=self.molar_mass, fluid=self.fluid, units=units
            )
            return conversion.C_rho * gas_constant * self.gas_temperature, "gas_eos"
        return None

    @classmethod
    def from_case_parameters(
        cls,
        parameters: WeaklyCompressibleParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> WeaklyCompressibleFluidsPhysicsParameters:
        """
        Build the parameters of the run from the compose-closed block of the case.

        The method overrides ``BasePhysicsParameters.from_case_parameters``. The specific
        gas constant and the specific heat ratio are 1.

        Args:
            parameters: The compose-closed weakly compressible parameters of the case.
            numeric: The numeric of the run. It makes the tensors.
            reference_temperature: The θ₀ of the lattice. It is required.
            temperature_scale: The temperature unit of the run. The temperature is
                ``reference_temperature * temperature_scale``.
            units: The unit system. The method ignores it.

        Returns:
            The parameters of the run.

        Raises:
            ValueError: If ``reference_temperature`` is ``None``.
        """
        del units
        if reference_temperature is None:
            raise ValueError(
                "WeaklyCompressibleFluidsPhysicsParameters requires reference_temperature."
            )
        density = parameters.reference.density
        return cls(
            reference=WeaklyCompressibleReferenceState(
                density=numeric.tensor(density),
                length=numeric.optional(parameters.reference.length),
            ),
            mach=numeric.tensor(parameters.mach),
            temperature=numeric.tensor(reference_temperature * temperature_scale),
            R_specific=numeric.tensor(1.0),
            specific_heat_ratio=numeric.tensor(1.0),
            reynolds=numeric.tensor(parameters.reynolds),
            p_ref=parameters.p_ref,
            molar_mass=parameters.molar_mass,
            fluid=parameters.fluid,
            gas_temperature=parameters.gas_temperature,
        )
