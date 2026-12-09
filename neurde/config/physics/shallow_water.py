# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``shallow_water`` physics config: reference state and parameters.

Each physics has its own file so that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.shallow_water` reads its parameters without the other
physics.

The block is what a case states for the shallow-water equations, validated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field, model_validator

from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    BaseReferenceSpec,
    PhysicsBlockConfig,
    reject_fluid_gas_constant_inputs,
)

if TYPE_CHECKING:
    pass


PressureSplit = Literal["lattice", "hydrostatic"]
"""
Which part of the pressure ``P = g h² / 2`` the equilibrium carries.

``lattice`` is Case A of [@Hosseini2025] (``P0 = theta_0 h``). The equilibrium is the
isothermal lattice one, and the rest, ``P - P0``, is a force. ``hydrostatic`` is Case B
(``P0 = P``). The equilibrium carries all of the pressure, and the force vanishes.
"""


DEFAULT_KINEMATIC_VISCOSITY = 0.01
"""
The viscosity of a case without ``kinematic_viscosity`` and ``reynolds``.

It is a number in the units of the case, like an authored ``kinematic_viscosity``. It
is the lattice viscosity under ``units: lattice``. Any other unit system converts it.
"""


class ShallowWaterReferenceSpec(BaseReferenceSpec):
    """The compose-time reference fluid depth and Reynolds length."""

    # The reference fluid depth, in the case's length units. The wave celerity is
    # `sqrt(g h)`.
    height: float
    length: float | None = Field(default=None, gt=0.0)
    """
    The length that the Reynolds number is measured on, in the case's units.

    When unset, it is the first length of the domain.
    """


class ShallowWaterParameters(BaseParameters):
    """The case parameters for the shallow-water equations (Hydra and compose)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    # The gravitational acceleration `g`, in the case's units.
    gravity: float
    # The reference fluid depth and the length that the Reynolds number is measured on.
    reference: ShallowWaterReferenceSpec
    # The Froude number `U / sqrt(g h)`, dimensionless. When set, it gives the initial
    # speed as `Fr sqrt(g h)`.
    Fr: float | None = None
    # The kinematic viscosity, in the case's units. A case sets one of this and
    # `reynolds`, and neither gives `DEFAULT_KINEMATIC_VISCOSITY`.
    kinematic_viscosity: float | None = Field(default=None, gt=0.0)
    # The Reynolds number `U L / nu`, dimensionless and positive, with `U` the initial
    # speed. A case sets one of this and `kinematic_viscosity`.
    reynolds: float | None = Field(default=None, gt=0.0)
    # An optional Mach number, dimensionless. The shallow-water dynamics do not read it.
    # The scale report of the run states it, and the Knudsen number `Ma / Re` with it.
    mach: float | None = None
    # A placeholder gas constant, 1 by default, for the code that all physics share. The
    # dynamics use `gravity` and the depth.
    R_specific: float = 1.0
    # A placeholder ratio of specific heats, 1 by default, as `R_specific`.
    specific_heat_ratio: float = 1.0
    coriolis: float | None = None
    """
    The inertial frequency ``f`` of a rotating plane, in 1 / time.

    The force on the water is ``-f h z x u``. ``None`` means no rotation.
    """
    pressure_split: PressureSplit = "lattice"
    """
    The reference pressure of the equilibrium [@Hosseini2025, Eqs. 28 and 29].

    ``lattice`` is Case A and ``hydrostatic`` is Case B.
    """
    bulk_viscosity_ratio: float | None = Field(default=None, ge=0.0)
    """
    The bulk viscosity over the shear one, ``eta / nu``.

    ``None`` takes the value that the reference pressure gives
    [@Hosseini2025, Eq. 36]. That value is ``kappa nu``, with ``kappa = (D + 2) / D - d ln P0 / d ln h``. In
    two dimensions ``kappa`` is 1 for Case A and 0 for Case B. In one dimension it is 2
    and 1.
    """

    @model_validator(mode="before")
    @classmethod
    def _no_fluid_gas_constant(cls, data: object) -> object:
        return reject_fluid_gas_constant_inputs(data, "shallow_water", cls)

    # Exactly one of ``kinematic_viscosity`` and ``reynolds``. A case that authors neither
    # gets :data:`DEFAULT_KINEMATIC_VISCOSITY`, so the composed config says what runs.
    @model_validator(mode="before")
    @classmethod
    def _one_viscosity_input(cls, data: object) -> object:
        """Require exactly one viscosity input, or default it."""
        if not isinstance(data, dict):
            return data
        nu, reynolds = data.get("kinematic_viscosity"), data.get("reynolds")
        if nu is not None and reynolds is not None:
            raise ValueError(
                "shallow_water.parameters: set kinematic_viscosity or reynolds, not "
                "both (reynolds gives nu = U L / Re on the grid)."
            )
        if nu is None and reynolds is None:
            return {**data, "kinematic_viscosity": DEFAULT_KINEMATIC_VISCOSITY}
        return data


@PHYSICS_CONFIGS.register
class ShallowWaterPhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of the ``shallow_water`` physics."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["shallow_water"] = "shallow_water"
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: ShallowWaterParameters | None = None
