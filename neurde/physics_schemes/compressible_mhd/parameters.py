# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the runtime parameters of the compressible ideal MHD physics.

The module defines `CompressibleMhdReferenceState` and
`CompressibleMhdPhysicsParameters`. The case schema is
:class:`CompressibleMhdParameters`. The runtime class is
:class:`CompressibleMhdPhysicsParameters`.

The physics, the equilibrium closures and the initializers import the runtime class.
Each physics keeps its runtime parameters in its own `parameters.py`, apart from the
case schema in `neurde.config.physics`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor

from neurde.config.physics.compressible_mhd import (
    CompressibleMhdParameters,
    CompressibleMhdReferenceSpec,
)
from neurde.physics_schemes.base.physics_parameters import (
    BasePhysicsParameters,
    ReferenceState,
)

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True, kw_only=True)
class CompressibleMhdReferenceState(ReferenceState):
    """
    The length and the speed of the Reynolds numbers, in the units of the solver.

    Args:
        length: The reference length ``L``.
        velocity: The reference speed ``U``.
    """

    length: Tensor | None = None
    velocity: Tensor | None = None


@dataclass(frozen=True, slots=True)
class CompressibleMhdPhysicsParameters(
    BasePhysicsParameters[CompressibleMhdParameters]
):
    """
    The runtime parameters of compressible ideal MHD.

    The dissipation is one of two kinds. A numerical dissipation sets ``relaxation_excess``
    and ``magnetic_relaxation_excess``, which are fractions of the step. Then ``viscosity`` and
    ``resistivity`` are ``None``. A physical dissipation sets ``viscosity`` and ``resistivity``
    to the ``nu`` and ``eta`` that the diffusion ``tau c_s^2`` of the populations takes. Then
    the excesses are ``None``. :meth:`viscous_time` and :meth:`magnetic_time` give the time that
    each relaxes by, whichever kind applies.

    Args:
        reference: The length and the speed of the Reynolds numbers.
        specific_heat_ratio: The ratio of specific heats ``gamma``.
        theta: The reference temperature of the lattice, which is the variance of its nodes,
            ``c_s^2``.
        relaxation_excess: ``tau - 1/2`` of the gas populations as a fraction of the step.
            ``None`` with a physical viscosity.
        magnetic_relaxation_excess: ``tau - 1/2`` of the magnetic and cleaning populations. It
            equals ``relaxation_excess`` when the case states none. ``None`` with a physical
            resistivity.
        viscosity: The viscosity ``nu = U L / Re``, or the authored one. ``None`` with a
            numerical dissipation.
        resistivity: The resistivity ``eta = nu / Pm``, ``U L / Rm`` or the authored one.
            ``None`` with a numerical dissipation.
        internal_energy_share: The share of the total energy that the internal energy must
            keep in a realizable cell.
        cleaning_speed: The speed ``c_h`` of the divergence-cleaning waves, in the own units of
            the lattice. It is the authored share of ``sqrt(theta)``, which no unit system
            rescales.
        cleaning_damping: The factor ``C_r``, the decay time of ``psi`` over the time of a wave
            across the domain.
    """

    reference: CompressibleMhdReferenceState

    specific_heat_ratio: Tensor
    theta: Tensor
    relaxation_excess: Tensor | None
    magnetic_relaxation_excess: Tensor | None
    viscosity: Tensor | None
    resistivity: Tensor | None
    internal_energy_share: Tensor
    cleaning_speed: Tensor
    cleaning_damping: Tensor

    @property
    def psi_energy_factor(self) -> Tensor:
        """
        The factor ``1 / (2 c_h^2)``.

        The energy density of ``psi`` is this factor times ``psi^2``. The factor is zero
        with no cleaning, where ``psi`` is zero as well.
        """
        speed = self.cleaning_speed
        safe = torch.where(speed > 0.0, speed, torch.ones_like(speed))
        return torch.where(speed > 0.0, 0.5 / (safe * safe), torch.zeros_like(speed))

    def viscous_time(self, dt: float | Tensor, variance: Tensor) -> Tensor:
        """
        Return the time that the gas populations relax by, beyond the half step.

        A numerical dissipation gives ``relaxation_excess dt``, where one step is *dt*.
        A physical dissipation gives ``nu / c^2``. Here ``c^2`` is *variance*, the
        variance of the nodes that hold the populations. The viscosity of the diffusion
        of the momentum is ``nu = tau c^2``. The variance of the lattice is ``theta``. A
        frame that follows the cell has its own in each cell, so the time is a field.

        Args:
            dt: The step, in the units of the solver.
            variance: The variance ``c^2`` of the nodes that hold the populations.

        Returns:
            The time that the populations relax by.
        """
        if self.viscosity is not None:
            return self.viscosity / variance
        assert self.relaxation_excess is not None
        return self.relaxation_excess * dt

    def magnetic_time(self, dt: float | Tensor, variance: Tensor) -> Tensor:
        """
        Return the time that the magnetic and cleaning populations relax by.

        The time is ``magnetic_relaxation_excess dt`` of the field, or ``eta / c^2`` for a physical
        resistivity. See :meth:`viscous_time`.

        Args:
            dt: The step, in the units of the solver.
            variance: The variance ``c^2`` of the nodes that hold the populations.

        Returns:
            The time that the populations relax by.
        """
        if self.resistivity is not None:
            return self.resistivity / variance
        assert self.magnetic_relaxation_excess is not None
        return self.magnetic_relaxation_excess * dt

    @property
    def reynolds(self) -> Tensor | None:
        """
        The Reynolds number ``U L / nu`` of a physical viscosity.

        The value is ``None`` without a physical viscosity or without a reference length
        and speed.
        """
        reference = self.reference
        if (
            self.viscosity is None
            or reference.velocity is None
            or reference.length is None
        ):
            return None
        return reference.velocity * reference.length / self.viscosity

    @property
    def magnetic_reynolds(self) -> Tensor | None:
        """The magnetic Reynolds number ``U L / eta``, as :attr:`reynolds`."""
        reference = self.reference
        if (
            self.resistivity is None
            or reference.velocity is None
            or reference.length is None
        ):
            return None
        return reference.velocity * reference.length / self.resistivity

    @property
    def prandtl_m(self) -> Tensor | None:
        """
        The magnetic Prandtl number ``nu / eta``, or ``None``.

        The value is ``None`` without a physical dissipation.
        """
        if self.viscosity is None or self.resistivity is None:
            return None
        return self.viscosity / self.resistivity

    @override
    def _scale_name(self, name: str) -> str:
        """``viscosity`` and ``resistivity`` are diffusivities."""
        return {
            "viscosity": "kinematic_viscosity",
            "resistivity": "magnetic_resistivity",
        }.get(name, name)

    @classmethod
    def from_case_parameters(
        cls,
        parameters: CompressibleMhdParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> CompressibleMhdPhysicsParameters:
        """
        Build the runtime parameters from the compose-closed case parameters.

        The cleaning speed is a share of the reference speed of the lattice. The viscosity is a
        relaxation time over it. The method therefore needs the reference temperature of the
        lattice.

        Args:
            parameters: The compose-closed case parameters.
            numeric: The numeric policy of the run. It makes the tensors.
            reference_temperature: The reference temperature of the lattice. Required.
            temperature_scale: Unused. The signature follows the base class.
            units: Unused. The signature follows the base class.

        Returns:
            The runtime parameters.

        Raises:
            ValueError: If ``reference_temperature`` is ``None``.
        """
        del temperature_scale, units
        if reference_temperature is None:
            raise ValueError(
                "compressible_mhd takes its cleaning speed as a share of the lattice's "
                "reference speed, and its viscosity as a relaxation time over it, so it "
                "needs the lattice's reference temperature"
            )
        reference = parameters.reference or CompressibleMhdReferenceSpec()
        speed, length = reference.velocity, reference.length
        viscosity = parameters.kinematic_viscosity
        if parameters.reynolds is not None:
            assert speed is not None and length is not None
            viscosity = speed * length / parameters.reynolds
        resistivity = parameters.magnetic_resistivity
        if parameters.prandtl_m is not None:
            assert viscosity is not None
            resistivity = viscosity / parameters.prandtl_m
        if parameters.magnetic_reynolds is not None:
            assert speed is not None and length is not None
            resistivity = speed * length / parameters.magnetic_reynolds
        magnetic_excess = (
            parameters.relaxation_excess
            if parameters.magnetic_relaxation_excess is None
            else parameters.magnetic_relaxation_excess
        )
        return cls(
            reference=CompressibleMhdReferenceState(
                length=numeric.optional(length),
                velocity=numeric.optional(speed),
            ),
            specific_heat_ratio=numeric.tensor(parameters.specific_heat_ratio),
            theta=numeric.tensor(reference_temperature),
            relaxation_excess=numeric.optional(parameters.relaxation_excess),
            magnetic_relaxation_excess=numeric.optional(
                None if viscosity is not None else magnetic_excess
            ),
            viscosity=numeric.optional(viscosity),
            resistivity=numeric.optional(resistivity),
            internal_energy_share=numeric.tensor(parameters.internal_energy_share),
            cleaning_speed=numeric.tensor(
                parameters.cleaning_speed * math.sqrt(reference_temperature)
            ),
            cleaning_damping=numeric.tensor(parameters.cleaning_damping),
        )
