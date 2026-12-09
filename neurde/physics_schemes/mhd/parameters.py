# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the runtime parameters of the isothermal MHD physics.

The module defines `MhdReferenceState` and `MhdPhysicsParameters`. The case schema is
:class:`MhdParameters`. The runtime class is :class:`MhdPhysicsParameters`. It holds the
isothermal lattice thermodynamics and the MHD transport.

`mhd/physics.py` imports the runtime class. Each physics keeps its runtime parameters in
its own `parameters.py`, apart from the case schema in `neurde.config.physics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, override

from torch import Tensor

from neurde.config.physics.mhd import MhdParameters
from neurde.physics_schemes.base.physics_parameters import (
    IsothermalPhysicsParameters,
    ReferenceState,
)

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True)
class MhdReferenceState(ReferenceState):
    """
    The runtime reference density for MHD.

    Args:
        density: The reference density ``rho``, when the case states it at compose time.
    """

    density: Tensor | None = None


MhdViscosityMode = Literal["reynolds", "kinematic_viscosity"]


MhdResistivityMode = Literal["prandtl_m", "magnetic_resistivity"]


@dataclass(frozen=True, slots=True)
class MhdPhysicsParameters(IsothermalPhysicsParameters[MhdParameters]):
    """
    The runtime physics parameters of MHD.

    The class stores transport as (mode, value) pairs that match the compose XOR rules. Use
    :meth:`resolve_kinematic_viscosity` and :meth:`resolve_magnetic_resistivity` on the grid.
    The properties ``reynolds``, ``kinematic_viscosity`` and the others mirror the authored
    names for lookup and frame conversion.

    Args:
        reference: The optional reference density.
        viscosity_mode: Whether ``viscosity_quantity`` is the Reynolds number or the kinematic
            viscosity.
        viscosity_quantity: The Reynolds number or the kinematic viscosity, per
            ``viscosity_mode``.
        resistivity_mode: Whether ``resistivity_quantity`` is the magnetic Prandtl number or
            the resistivity.
        resistivity_quantity: The magnetic Prandtl number or the resistivity ``eta``, per
            ``resistivity_mode``.
    """

    reference: MhdReferenceState
    viscosity_mode: MhdViscosityMode
    viscosity_quantity: Tensor
    resistivity_mode: MhdResistivityMode
    resistivity_quantity: Tensor

    @property
    def reynolds(self) -> Tensor | None:
        """The Reynolds number, or ``None`` with an authored kinematic viscosity."""
        if self.viscosity_mode == "reynolds":
            return self.viscosity_quantity
        return None

    @property
    def kinematic_viscosity(self) -> Tensor | None:
        """The kinematic viscosity, or ``None`` with an authored Reynolds number."""
        if self.viscosity_mode == "kinematic_viscosity":
            return self.viscosity_quantity
        return None

    @property
    def prandtl_m(self) -> Tensor | None:
        """The magnetic Prandtl number, or ``None`` with an authored resistivity."""
        if self.resistivity_mode == "prandtl_m":
            return self.resistivity_quantity
        return None

    @property
    def magnetic_resistivity(self) -> Tensor | None:
        """The magnetic resistivity, or ``None`` with an authored Prandtl number."""
        if self.resistivity_mode == "magnetic_resistivity":
            return self.resistivity_quantity
        return None

    def resolve_kinematic_viscosity(self, length: Tensor) -> Tensor:
        """
        Return the lattice viscosity ``nu``.

        The value is the authored ``nu`` or ``U L / Re``.

        The speed is ``U = Ma c_s``.

        Args:
            length: The length on which the Reynolds number is measured, in the units of the
                solver.

        Returns:
            The lattice kinematic viscosity.
        """
        if self.viscosity_mode == "kinematic_viscosity":
            return self.viscosity_quantity
        return self.velocity_init * length / self.viscosity_quantity

    def resolve_magnetic_resistivity(self, nu: Tensor) -> Tensor:
        """
        Return the lattice resistivity ``eta``.

        The value is the authored ``eta`` or ``nu / Pm``.

        Args:
            nu: The lattice kinematic viscosity.

        Returns:
            The lattice magnetic resistivity.
        """
        if self.resistivity_mode == "magnetic_resistivity":
            return self.resistivity_quantity
        return nu / self.resistivity_quantity

    @override
    def _scale_name(self, name: str) -> str:
        """The viscosity and resistivity quantities convert by the mode they hold."""
        if name == "viscosity_quantity":
            return self.viscosity_mode
        if name == "resistivity_quantity":
            return self.resistivity_mode
        return name

    @classmethod
    def from_case_parameters(
        cls,
        parameters: MhdParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> MhdPhysicsParameters:
        """
        Build the runtime parameters from the compose-closed case parameters.

        Args:
            parameters: The compose-closed case parameters. They must state ``reynolds`` or
                ``kinematic_viscosity``, and ``prandtl_m`` or ``magnetic_resistivity``.
            numeric: The numeric policy of the run. It makes the tensors.
            reference_temperature: The lattice variance ``theta_0``. Required.
            temperature_scale: The temperature unit of the run. The temperature is
                ``reference_temperature * temperature_scale``.
            units: Unused. The signature follows the base class.

        Returns:
            The runtime parameters.

        Raises:
            ValueError: If ``reference_temperature`` is ``None``.
            ValueError: If the case states neither ``reynolds`` nor ``kinematic_viscosity``.
            ValueError: If the case states neither ``prandtl_m`` nor ``magnetic_resistivity``.
        """
        del units
        if reference_temperature is None:
            raise ValueError("MhdPhysicsParameters requires reference_temperature.")
        if parameters.kinematic_viscosity is not None:
            viscosity_mode: MhdViscosityMode = "kinematic_viscosity"
            viscosity_quantity = numeric.tensor(parameters.kinematic_viscosity)
        else:
            viscosity_mode = "reynolds"
            if parameters.reynolds is None:
                raise ValueError("MHD requires reynolds or kinematic_viscosity.")
            viscosity_quantity = numeric.tensor(parameters.reynolds)
        if parameters.magnetic_resistivity is not None:
            resistivity_mode: MhdResistivityMode = "magnetic_resistivity"
            resistivity_quantity = numeric.tensor(parameters.magnetic_resistivity)
        else:
            resistivity_mode = "prandtl_m"
            if parameters.prandtl_m is None:
                raise ValueError("MHD requires prandtl_m or magnetic_resistivity.")
            resistivity_quantity = numeric.tensor(parameters.prandtl_m)
        return cls(
            reference=MhdReferenceState(
                density=numeric.optional(parameters.reference.density),
                length=numeric.optional(parameters.reference.length),
            ),
            mach=numeric.tensor(parameters.mach),
            temperature=numeric.tensor(reference_temperature * temperature_scale),
            R_specific=numeric.tensor(parameters.R_specific),
            specific_heat_ratio=numeric.tensor(parameters.specific_heat_ratio),
            viscosity_mode=viscosity_mode,
            viscosity_quantity=viscosity_quantity,
            resistivity_mode=resistivity_mode,
            resistivity_quantity=resistivity_quantity,
        )
