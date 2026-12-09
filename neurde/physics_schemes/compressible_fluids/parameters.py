# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the runtime parameters of the compressible fluids physics.

The module defines `CompressibleReferenceState` and
`CompressibleFluidsPhysicsParameters`. The case schema is
:class:`CompressibleFluidsParameters`. It is the YAML ``physics.parameters`` block with
floats and hooks only, and the context does not store it. The runtime class holds
tensors on ``NeurdeContext.physics_parameters``. Only ``from_case_parameters`` builds it.

The physics, the equilibrium closures, the initializers and the LBM solver import the
runtime class. Each physics keeps its runtime parameters in its own `parameters.py`,
apart from the case schema in `neurde.config.physics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor

from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.physics_schemes.base.freestream import FreestreamHold
from neurde.physics_schemes.base.physics_parameters import (
    BasePhysicsParameters,
    ReferenceState,
)
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.units.similarity import SimilarityParameters

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True)
class CompressibleReferenceState(ReferenceState):
    """
    The runtime reference observables of a compressible ideal-gas run.

    Args:
        density: The reference mass density ``rho``. A reference rule can fill it.
        temperature: The reference temperature ``T`` for the equation of state and the Mach
            and Reynolds closure.
        length: The reference length ``L`` for the Reynolds number and the closures derived
            from the geometry.
        velocity: The freestream speed ``U``. It is often closed from ``mach`` and the sound
            speed.
    """

    density: Tensor | None = None
    temperature: Tensor | None = None
    length: Tensor | None = None
    velocity: Tensor | None = None


@dataclass(frozen=True, slots=True)
class CompressibleFluidsPhysicsParameters(
    BasePhysicsParameters[CompressibleFluidsParameters]
):
    """
    The runtime physics parameters of compressible Navier-Stokes, for an ideal gas.

    The class lifts the compose-closed :class:`CompressibleFluidsParameters` in the units of the
    case. Runtime control can patch its fields and re-close the freestream transport.

    Args:
        reference: The freestream and reference observables.
        specific_heat_ratio: The ratio of specific heats ``gamma``.
        R_specific: The specific gas constant. The lift resolves it from the case and the unit
            system.
        prandtl: The Prandtl number, the ratio of thermal diffusion to viscosity. The ``G``
            relaxation requires it.
        dynamic_viscosity: The dynamic viscosity ``mu`` in ``tau_F = 1/2 + mu / p``. A
            kinematic viscosity gives ``mu = rho_ref nu``.
        kinematic_viscosity: The kinematic viscosity ``nu``. The collision often uses
            ``mu = rho nu``.
        reynolds: The Reynolds number ``Re = U L / nu``, when the freestream holds ``Re``.
        mach: The Mach number ``Ma = U / c_s``.
        freestream_hold: The freestream driver that stays fixed when ``Ma`` or ``L`` is driven
            (see ``base/freestream``).
    """

    reference: CompressibleReferenceState
    specific_heat_ratio: Tensor
    R_specific: Tensor
    prandtl: Tensor
    dynamic_viscosity: Tensor
    kinematic_viscosity: Tensor | None = None
    reynolds: Tensor | None = None
    mach: Tensor | None = None
    freestream_hold: FreestreamHold | None = None

    @override
    def similarity(self) -> SimilarityParameters:
        """
        Return the Reynolds, Mach and Prandtl numbers that the case states.

        Returns:
            The groups. The Knudsen number is ``Ma / Re`` where both are stated.
        """
        return SimilarityParameters.stated(
            reynolds=self.reynolds, mach=self.mach, prandtl=self.prandtl
        )

    @override
    def default_convection_velocity(self, *, lattice_temperature: float) -> float:
        """
        Return the ideal-gas sound speed at the lattice temperature as the fallback.

        Args:
            lattice_temperature: The temperature that the reference temperature of the
                lattice stands for, in the units of the case.

        Returns:
            The sound speed ``sqrt(gamma R_specific T)``, in the units of the case.
        """
        gamma = float(self.specific_heat_ratio)
        gas_constant = float(self.R_specific)
        return (gamma * gas_constant * lattice_temperature) ** 0.5

    @classmethod
    def from_case_parameters(
        cls,
        parameters: CompressibleFluidsParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> CompressibleFluidsPhysicsParameters:
        """
        Resolve the gas constant against the unit system, then build the parameters.

        When the case gives no dynamic viscosity, ``mu = rho_ref nu``. A case that states no
        reference density is at unit density, as the lattice-frame cases are.

        Args:
            parameters: The compose-closed case parameters. They must include ``prandtl`` and a
                dynamic or a kinematic viscosity.
            numeric: The numeric policy of the run. It makes the tensors.
            reference_temperature: Unused. The signature follows the base class.
            temperature_scale: Unused. The signature follows the base class.
            units: The unit system of the run. It resolves the gas constant.

        Returns:
            The runtime parameters, in the units of the case.

        Raises:
            ValueError: If ``parameters`` has no ``prandtl``, or has neither a dynamic nor a
                kinematic viscosity.
        """
        del reference_temperature, temperature_scale
        R_specific = cls.resolved_gas_constant(parameters, units)
        if parameters.prandtl is None:
            raise ValueError(
                "CompressibleFluidsPhysicsParameters requires prandtl "
                "(compose-closed parameters must include it)."
            )
        reference = parameters.reference
        mu = parameters.dynamic_viscosity
        if mu is None:
            nu = parameters.kinematic_viscosity
            if nu is None:
                raise ValueError(
                    "CompressibleFluidsPhysicsParameters requires dynamic_viscosity "
                    "or kinematic_viscosity (a reynolds number closes to one "
                    "through the freestream)."
                )
            # mu = rho_ref nu. A case that states no reference density is at unit
            # density, as the lattice-frame cases are.
            density = None if reference is None else reference.density
            mu = nu if density is None else density * nu
        return cls(
            reference=CompressibleReferenceState(
                density=numeric.optional(
                    None if reference is None else reference.density
                ),
                temperature=numeric.optional(
                    None if reference is None else reference.temperature
                ),
                length=numeric.optional(
                    None if reference is None else reference.length
                ),
                velocity=numeric.optional(
                    None if reference is None else reference.velocity
                ),
            ),
            specific_heat_ratio=numeric.tensor(parameters.specific_heat_ratio),
            R_specific=numeric.tensor(R_specific),
            prandtl=numeric.tensor(parameters.prandtl),
            dynamic_viscosity=numeric.tensor(mu),
            kinematic_viscosity=numeric.optional(parameters.kinematic_viscosity),
            reynolds=numeric.optional(parameters.reynolds),
            mach=numeric.optional(parameters.mach),
            freestream_hold=parameters.freestream_hold,
        )

    @classmethod
    def resolved_gas_constant(
        cls,
        parameters: CompressibleFluidsParameters | None,
        units: UnitSystem | None,
    ) -> float:
        """
        Return the specific gas constant that this run uses.

        An explicit ``R_specific`` wins over ``molar_mass``, which wins over a named fluid, which
        wins over air. The constant is resolved against the unit system. Under ``units: none``
        (finite-volume solver) the lattice convention of 1 applies, the same as under ``units: lattice``. The
        method reads what the case authored, because the temperature scale needs the constant
        before the parameters exist.

        Args:
            parameters: The authored case parameters. ``None`` selects the default fluid.
            units: The unit system of the run.

        Returns:
            The specific gas constant, in the units of the run.
        """
        if parameters is None:
            return resolve_specific_gas_constant(units=units)
        return resolve_specific_gas_constant(
            R_specific=parameters.R_specific,
            molar_mass=parameters.molar_mass,
            fluid=parameters.fluid,
            units=units,
        )

    @classmethod
    def eos_temperature_scale(
        cls,
        parameters: CompressibleFluidsParameters | None,
        *,
        length: float,
        time: float,
        units: UnitSystem | None = None,
    ) -> float | None:
        """
        Return the temperature scale ``T_scale = length^2 / (R_phys time^2)``.

        With this scale the lattice gas constant is 1. The ideal-gas lattice temperature appears
        nonlinearly in the thermal equilibrium weights and sets the lattice sound speed. It is
        not a free gauge.

        Args:
            parameters: The authored case parameters. ``None`` selects the default fluid.
            length: The length scale of the run.
            time: The time scale of the run.
            units: The unit system of the run.

        Returns:
            The temperature scale, or ``None`` when the gas constant cannot be resolved. The
            configured temperature scale then stays as it is.
        """
        R_phys = cls.resolved_gas_constant(parameters, units)
        if not R_phys:
            return None
        return length**2 / (R_phys * time**2)

    @property
    def Cv(self) -> Tensor:
        """The specific heat at constant volume, ``R_specific / (gamma - 1)``."""
        return self.R_specific / (self.specific_heat_ratio - 1)

    @property
    def Cp(self) -> Tensor:
        """The specific heat at constant pressure, ``gamma Cv``."""
        return self.specific_heat_ratio * self.Cv

    @property
    def fluid_sound_speed(self) -> Tensor | None:
        """
        The thermodynamic sound speed ``sqrt(gamma R_specific T)``.

        It uses the reference ``T``. The value is ``None`` when ``mach`` or the
        reference temperature is unset.
        """
        if self.mach is None or self.reference.temperature is None:
            return None
        return torch.sqrt(
            self.specific_heat_ratio * self.R_specific * self.reference.temperature
        )

    @property
    def velocity_init(self) -> Tensor | None:
        """
        The freestream speed.

        The value is ``reference.velocity`` if set, else ``mach * fluid_sound_speed``.
        It is ``None`` when neither is available.
        """
        if self.reference.velocity is not None:
            return self.reference.velocity
        if self.mach is None or self.fluid_sound_speed is None:
            return None
        return self.mach * self.fluid_sound_speed
