# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``weakly_compressible_isothermal_fluids`` physics config.

The file holds the reference state and the parameters. Each physics has its own file so
that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.weakly_compressible_isothermal_fluids` reads its parameters
without the other physics.

The block is what a case states for weakly compressible isothermal flow, validated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field, model_validator

from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    BaseReferenceSpec,
    PhysicsBlockConfig,
)

if TYPE_CHECKING:
    pass


class WeaklyCompressibleReferenceSpec(BaseReferenceSpec):
    """
    The compose-time reference density and Reynolds length.

    The density defaults to the rest density 1.
    """

    # The reference mass density, in the case's units. It defaults to the rest density
    # 1.
    density: float = 1.0
    length: float | None = Field(default=None, gt=0.0)
    """
    The length that the Reynolds number is measured on, in the case's units.

    When unset, it is the first length of the domain.
    """


class WeaklyCompressibleParameters(BaseParameters):
    """
    The case parameters for weakly compressible isothermal flow.

    Hydra and compose read this block.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    # The Reynolds number `U L / nu`, dimensionless and positive, with `U = Ma c_s`. It
    # sets the viscosity.
    reynolds: float = Field(gt=0.0)
    # The Mach number `U / c_s`, dimensionless. With the sound speed of the lattice, it
    # gives the initial speed.
    mach: float
    # The ambient pressure that the recorded pressure refers to, in physical units. When
    # unset, the mean of `initial_conditions.pressure` applies, then the gas equation of
    # state (`gas_temperature`).
    p_ref: float | None = None
    # The mass per mole of the gas. With `gas_temperature` it gives the gas constant of
    # the reference pressure `rho R T`.
    molar_mass: float | None = None
    # The name of the gas, a key of the molar-mass table. Read like `molar_mass`. Both
    # unset, the gas is air.
    fluid: str | None = None
    gas_temperature: float | None = None
    """
    The physical temperature of the gas, in kelvin.

    It sets the reference pressure ``rho R T`` of the gas that ``fluid`` or
    ``molar_mass`` names, when neither ``p_ref`` nor an initial pressure gives one. The
    physics itself has no temperature but its lattice variance.
    """
    # The reference density and the length that the Reynolds number is measured on.
    reference: WeaklyCompressibleReferenceSpec = Field(
        default_factory=WeaklyCompressibleReferenceSpec
    )

    @model_validator(mode="after")
    def _gas_needs_a_temperature(self) -> WeaklyCompressibleParameters:
        if self.gas_temperature is None and (self.fluid or self.molar_mass):
            raise ValueError(
                "fluid and molar_mass give the gas constant of the reference pressure "
                "rho R T, which also needs gas_temperature, the physical temperature "
                "of the gas: the physics has none of its own"
            )
        return self


@PHYSICS_CONFIGS.register
class WeaklyCompressiblePhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of ``weakly_compressible_isothermal_fluids``."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["weakly_compressible_isothermal_fluids"] = (
        "weakly_compressible_isothermal_fluids"
    )
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: WeaklyCompressibleParameters | None = None
