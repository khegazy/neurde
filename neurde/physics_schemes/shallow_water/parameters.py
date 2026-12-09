# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the runtime parameters of the shallow-water physics.

The module defines `ShallowWaterReferenceState` and `ShallowWaterPhysicsParameters`. The
case schema is :class:`ShallowWaterParameters`. The runtime class is
:class:`ShallowWaterPhysicsParameters`.

The physics and the equilibrium closures import the runtime class. Each physics keeps
its runtime parameters in its own `parameters.py`, apart from the case schema in
`neurde.config.physics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.config.physics.shallow_water import ShallowWaterParameters
from neurde.physics_schemes.base.physics_parameters import (
    ReferenceState,
    ViscousPhysicsParameters,
)
from neurde.units.similarity import SimilarityParameters

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True)
class ShallowWaterReferenceState(ReferenceState):
    """
    The runtime reference depth for shallow-water runs.

    Args:
        height: The reference fluid depth ``h``. The celerity is ``sqrt(g h)``.
    """

    height: Tensor


@dataclass(frozen=True, slots=True)
class ShallowWaterPhysicsParameters(ViscousPhysicsParameters[ShallowWaterParameters]):
    """
    The runtime physics parameters of shallow water.

    The fields ``temperature``, ``R_specific`` and ``specific_heat_ratio`` are placeholders for
    shared LBM code. They hold ``theta_0`` in the units of the case, 1 and 1. The dynamics of
    shallow water use ``gravity`` and ``height``.

    Args:
        reference: The reference fluid depth.
        gravity: The gravitational acceleration ``g``.
        temperature: The placeholder temperature ``theta_0``, in the units of the case. It is not
            a shallow-water quantity.
        R_specific: The placeholder gas constant of the lattice.
        specific_heat_ratio: The placeholder ratio ``gamma`` of the lattice.
        Fr: The Froude number ``U / sqrt(g h)``. It drives ``velocity_init`` when set.
        reynolds: The Reynolds number of viscous shallow water.
        mach: An optional Mach number. The dynamics do not read it, and the scale report
            states it.
        kinematic_viscosity: The kinematic viscosity ``nu``.
        coriolis: The inertial frequency ``f``, in 1 / time. ``None`` means no rotation.
        stated_velocity_init: The explicit initial speed, used when ``Fr`` does not derive it.
        pressure_split: ``lattice`` (Case A, ``P0 = theta_0 h``) or ``hydrostatic`` (Case B,
            ``P0 = P``).
        bulk_viscosity_ratio: The ratio ``eta / nu``. ``None`` selects the bulk viscosity of the
            reference pressure.
    """

    lattice_variance: ClassVar[bool] = True

    reference: ShallowWaterReferenceState
    gravity: Tensor
    temperature: Tensor
    R_specific: Tensor
    specific_heat_ratio: Tensor
    Fr: Tensor | None = None
    reynolds: Tensor | None = None
    mach: Tensor | None = None
    kinematic_viscosity: Tensor | None = None
    coriolis: Tensor | None = None
    stated_velocity_init: Tensor | None = None
    pressure_split: str = "lattice"
    bulk_viscosity_ratio: Tensor | None = None

    @override
    def similarity(self) -> SimilarityParameters:
        """
        Return the Reynolds, Mach and Froude numbers that the case states.

        Returns:
            The groups. The Knudsen number is ``Ma / Re`` where both are stated.
        """
        return SimilarityParameters.stated(
            reynolds=self.reynolds, mach=self.mach, froude=self.Fr
        )

    @classmethod
    def from_case_parameters(
        cls,
        parameters: ShallowWaterParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> ShallowWaterPhysicsParameters:
        """
        Build the runtime parameters from the compose-closed case parameters.

        Args:
            parameters: The compose-closed case parameters.
            numeric: The numeric policy of the run. It makes the tensors.
            reference_temperature: The lattice variance ``theta_0``. Required.
            temperature_scale: The temperature unit of the run. The placeholder temperature is
                ``reference_temperature * temperature_scale``.
            units: Unused. The signature follows the base class.

        Returns:
            The runtime parameters.

        Raises:
            ValueError: If ``reference_temperature`` is ``None``.
        """
        del units
        if reference_temperature is None:
            raise ValueError(
                "ShallowWaterPhysicsParameters requires reference_temperature."
            )
        return cls(
            reference=ShallowWaterReferenceState(
                height=numeric.tensor(parameters.reference.height),
                length=numeric.optional(parameters.reference.length),
            ),
            gravity=numeric.tensor(parameters.gravity),
            temperature=numeric.tensor(reference_temperature * temperature_scale),
            R_specific=numeric.tensor(parameters.R_specific),
            specific_heat_ratio=numeric.tensor(parameters.specific_heat_ratio),
            Fr=numeric.optional(parameters.Fr),
            reynolds=numeric.optional(parameters.reynolds),
            mach=numeric.optional(parameters.mach),
            kinematic_viscosity=numeric.optional(parameters.kinematic_viscosity),
            coriolis=numeric.optional(parameters.coriolis),
            pressure_split=parameters.pressure_split,
            bulk_viscosity_ratio=numeric.optional(parameters.bulk_viscosity_ratio),
        )

    def coriolis_response(self, D: int) -> Tensor | None:
        """
        Return the acceleration response ``K = f [[0, 1], [-1, 0]]``.

        The response is the acceleration that the rotation brings per unit velocity. The
        acceleration is ``-f z x u``.

        Args:
            D: The number of spatial axes. The response has ``D`` trailing axes of size 1,
                so that it broadcasts over the grid.

        Returns:
            The response, shaped ``(n, 2, 2, *(1,) * D)`` for ``n`` values of ``f``, or
            ``None`` where the plane does not rotate.
        """
        if self.coriolis is None:
            return None
        turn = self.coriolis.new_tensor([[0.0, 1.0], [-1.0, 0.0]])
        return (self.coriolis.reshape(-1, 1, 1) * turn).reshape(-1, 2, 2, *(1,) * D)

    def resolve_kinematic_viscosity(self, length: Tensor) -> Tensor:
        """
        Return the authored lattice viscosity, or ``U L / Re``.

        The speed is ``U = velocity_init``.

        Args:
            length: The length ``L`` on which the Reynolds number is measured, in the units of the
                solver.

        Returns:
            The lattice kinematic viscosity.

        Raises:
            ValueError: If the parameters state neither ``kinematic_viscosity`` nor ``reynolds``.
        """
        if self.kinematic_viscosity is not None:
            return self.kinematic_viscosity
        if self.reynolds is None:
            raise ValueError("shallow water needs kinematic_viscosity or reynolds")
        return self.velocity_init * length / self.reynolds

    @property
    def celerity(self) -> Tensor:
        """The shallow-water wave celerity ``sqrt(g h)``."""
        return torch.sqrt(self.gravity * self.reference.height)

    @override
    def default_convection_velocity(self, *, lattice_temperature: float) -> float:
        """
        Return the celerity ``sqrt(g h)`` as the fallback convection speed.

        Args:
            lattice_temperature: The temperature of the lattice. The method does not read
                it.

        Returns:
            The celerity, in the units of the case.
        """
        del lattice_temperature
        return float(self.celerity)

    @property
    def velocity_init(self) -> Tensor:
        """
        The initial speed.

        The value is ``stated_velocity_init`` if set, else ``Fr * celerity``, else
        unity.
        """
        if self.stated_velocity_init is not None:
            return self.stated_velocity_init
        if self.Fr is not None:
            return self.Fr * self.celerity
        return torch.ones_like(self.celerity)
