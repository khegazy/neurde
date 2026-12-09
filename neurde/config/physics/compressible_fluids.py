# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``compressible_fluids`` physics config: reference state and parameters.

Each physics has its own file so that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.compressible_fluids` reads its parameters without the other
physics.

The block is what a case states for compressible fluids, validated.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from neurde.config.common.lattice import LatticeConfig
from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    BaseReferenceSpec,
    PhysicsBlockConfig,
)

if TYPE_CHECKING:
    pass


class CompressibleReferenceSpec(BaseReferenceSpec):
    """The freestream state and the scales that the dimensionless numbers refer to."""

    # The reference mass density, in the case's units. `None` means unit density where
    # the closure needs one.
    density: float | None = 1.0
    # The freestream temperature, in the case's units. It sets the sound speed
    # `sqrt(gamma R T)` that the Mach closure uses.
    temperature: float | None = None
    # The length that the Reynolds number is measured on, in the case's units. When
    # unset, the obstacles give it by `freestream_length`, else the first length of the
    # domain.
    length: float | None = None
    # The freestream speed, in the case's units. When `mach` is authored, the freestream
    # closure sets it to `Ma sqrt(gamma R T)`.
    velocity: float | None = None


class CompressibleFluidsParameters(BaseParameters):
    """
    The authored parameters for compressible fluid simulations.

    Hydra and compose read this block.
    """

    model_config = ConfigDict(extra="forbid")

    # The ratio `gamma = cp / cv` of specific heats, dimensionless.
    specific_heat_ratio: float
    # The Prandtl number, dimensionless and positive. The `G` relaxation needs it, so
    # the compose-closed block refuses `None`.
    prandtl: float | None = 0.71
    # The viscosity `mu` in `tau_F = 1/2 + mu / p`, in the case's units. A case states
    # at most one of this, `kinematic_viscosity` and `reynolds`.
    dynamic_viscosity: float | None = None
    # The kinematic viscosity, in the case's units. Without `dynamic_viscosity`, the run
    # uses `mu = rho_ref nu`.
    kinematic_viscosity: float | None = None
    # The specific gas constant, in the units of the run. It wins over `molar_mass` and
    # `fluid`, and `None` resolves it from them.
    R_specific: float | None = None
    # The mass per mole, in the mass unit of the run. It gives the gas constant when
    # `R_specific` is `None`.
    molar_mass: float | None = None
    # The name of a gas, a key of the molar-mass table. It gives the gas constant when
    # `R_specific` and `molar_mass` are `None`, and air when all three are.
    fluid: str | None = None
    # The Reynolds number `U L / nu`, dimensionless and positive, with `L` as
    # `reference.length`. With `mach`, it closes the viscosity.
    reynolds: float | None = None
    # The freestream Mach number `U / c_s`, dimensionless. The freestream closure turns
    # it into `reference.velocity`.
    mach: float | None = None
    # The driver that the closure holds when `mach` drives. `reynolds` derives the
    # viscosity from `reynolds`, and `viscosity` derives `reynolds` from
    # `kinematic_viscosity`.
    freestream_hold: Literal["reynolds", "viscosity"] | None = "reynolds"
    # Which obstacle length closes `reynolds` when `reference.length` is unset.
    # `first_diameter` is the first obstacle's diameter, and `min_transverse` the
    # smallest transverse length. `None` means `first_diameter`.
    freestream_length: Literal["first_diameter", "min_transverse"] | None = None
    # The freestream state and the scales of the dimensionless numbers. `None` states
    # none.
    reference: CompressibleReferenceSpec | None = Field(
        default_factory=CompressibleReferenceSpec
    )

    @model_validator(mode="after")
    def _warn_multiple_gas_constant_inputs(self) -> CompressibleFluidsParameters:
        given = [
            name
            for name, val in (
                ("R_specific", self.R_specific),
                ("molar_mass", self.molar_mass),
                ("fluid", self.fluid),
            )
            if val is not None
        ]
        if len(given) > 1:
            warnings.warn(
                f"parameters sets multiple gas-constant inputs {given}; "
                "precedence R_specific > molar_mass > fluid applies "
                "(the rest are ignored).",
                stacklevel=2,
            )
        return self

    # At most one of ``dynamic_viscosity``, ``kinematic_viscosity`` and ``reynolds``.
    # Each is a different statement of the one viscosity, so a case that gives two gives
    # two answers and leaves the precedence to the code. The freestream closure then
    # derives the others from the one that was authored. The compose-closed model, which
    # carries all of them, therefore does not apply this check.
    @model_validator(mode="after")
    def _one_viscosity_input(self) -> Self:
        """Require at most one viscosity input."""
        given = [
            name
            for name in ("dynamic_viscosity", "kinematic_viscosity", "reynolds")
            if getattr(self, name) is not None
        ]
        if len(given) > 1:
            raise ValueError(
                f"compressible_fluids parameters set {given}: author exactly one "
                "of dynamic_viscosity, kinematic_viscosity and reynolds (with mach), "
                "and the freestream closure derives the rest."
            )
        if self.reynolds is not None and self.reynolds <= 0:
            raise ValueError(
                f"compressible_fluids parameters: reynolds must be positive; "
                f"got {self.reynolds}."
            )
        return self

    @model_validator(mode="after")
    def _transport_is_positive(self) -> Self:
        for name in ("dynamic_viscosity", "kinematic_viscosity", "prandtl"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(
                    f"compressible_fluids parameters: {name} must be positive; "
                    f"got {value}."
                )
        return self

    @classmethod
    def validate_compose_closed(cls, parameters: BaseParameters) -> BaseParameters:
        """
        Validate the compose-closed parameters against the stricter closed model.

        Args:
            parameters: The parameters block after freestream closure and hooks.

        Returns:
            The parameters as a ``CompressibleFluidsComposeClosed``.
        """
        payload = parameters.model_dump(exclude_none=True)
        return CompressibleFluidsComposeClosed.model_validate(payload)


class CompressibleFluidsComposeClosed(CompressibleFluidsParameters):
    """
    The stricter model after freestream closure and hooks.

    The Hydra ``physics`` union does not use it.
    """

    @model_validator(mode="after")
    def _one_viscosity_input(self) -> Self:
        return self

    @model_validator(mode="after")
    def _require_prandtl(self) -> Self:
        if self.prandtl is None:
            raise ValueError("compressible_fluids parameters: set prandtl.")
        return self

    @model_validator(mode="after")
    def _require_viscosity(self) -> Self:
        if self.dynamic_viscosity is None and self.kinematic_viscosity is None:
            raise ValueError(
                "compressible_fluids parameters: set dynamic_viscosity or "
                "kinematic_viscosity (or author mach and reynolds for freestream "
                "closure)."
            )
        return self


@PHYSICS_CONFIGS.register
class CompressibleFluidsPhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of the ``compressible_fluids`` physics."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["compressible_fluids"] = "compressible_fluids"
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: CompressibleFluidsParameters | None = None
    # The lattice that the population `f` or `g` streams on, in place of the lattice of
    # the run. A population left out takes the lattice of the run. The finite-volume solver reads
    # it and requires zero shifts.
    population_lattices: dict[Literal["f", "g"], LatticeConfig] | None = None
