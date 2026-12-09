# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``mhd`` physics config: reference state and parameters.

Each physics has its own file so that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.mhd` reads its parameters without the other physics.

The block is what a case states for magnetohydrodynamics, validated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Self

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


class MhdReferenceSpec(BaseReferenceSpec):
    """The compose-time reference density (default 1) and Reynolds length."""

    # The reference mass density, in the case's units. `None` states none.
    density: float | None = 1.0
    length: float | None = Field(default=None, gt=0.0)
    """
    The length that the Reynolds number is measured on, in the case's units.

    When unset, it is the first length of the domain.
    """


class MhdParameters(BaseParameters):
    """The case parameters for magnetohydrodynamics (Hydra and compose)."""

    model_config = ConfigDict(extra="forbid")

    # The freestream Mach number, dimensionless. With the sound speed of the lattice, it
    # gives the initial speed.
    mach: float
    # The Reynolds number, dimensionless and positive. It gives the viscosity as `U L /
    # Re`. A case sets exactly one of this and `kinematic_viscosity`.
    reynolds: float | None = Field(default=None, gt=0.0)
    # The magnetic Prandtl number `nu / eta`, dimensionless and positive. A case sets
    # exactly one of this and `magnetic_resistivity`.
    prandtl_m: float | None = Field(default=None, gt=0.0)
    # The kinematic viscosity, in the case's units. A case sets exactly one of this and
    # `reynolds`.
    kinematic_viscosity: float | None = Field(default=None, gt=0.0)
    # The magnetic resistivity `eta`, in the case's units. A case sets exactly one of
    # this and `prandtl_m`.
    magnetic_resistivity: float | None = Field(default=None, gt=0.0)
    # The gas constant in the sound speed `c_s^2 = gamma R_specific theta`. It is a
    # constant of the lattice and not a fluid property.
    R_specific: float = 1.0
    # The ratio `gamma` in the sound speed `c_s^2 = gamma R_specific theta`,
    # dimensionless.
    specific_heat_ratio: float = 1.0
    # The reference density and the length that the Reynolds number is measured on.
    reference: MhdReferenceSpec = Field(default_factory=MhdReferenceSpec)

    @model_validator(mode="before")
    @classmethod
    def _no_fluid_gas_constant(cls, data: object) -> object:
        return reject_fluid_gas_constant_inputs(data, "MHD", cls)

    @model_validator(mode="after")
    def _mhd_transport_one_of(self) -> Self:
        nu_direct = self.kinematic_viscosity is not None
        nu_from_re = self.reynolds is not None
        eta_direct = self.magnetic_resistivity is not None
        eta_from_prm = self.prandtl_m is not None
        if nu_direct == nu_from_re:
            raise ValueError(
                "MHD parameters: set exactly one of reynolds and kinematic_viscosity."
            )
        if eta_direct == eta_from_prm:
            raise ValueError(
                "MHD parameters: set exactly one of prandtl_m and magnetic_resistivity."
            )
        return self


@PHYSICS_CONFIGS.register
class MhdPhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of the ``mhd`` physics."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["mhd"] = "mhd"
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: MhdParameters | None = None
