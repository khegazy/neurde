# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the subgrid closure configs of a case (``case.subgrid``).

The closures close what the grid does not resolve. Both step families read them from the
same block, and :mod:`neurde.subgrid` holds what they compute. This file is separate
because case_models embeds the block and the LBM and finite-volume solvers import its parts. The
refusals that both families share are at the end: the closure of a single isothermal
population that differences the velocity with a periodic wrap.

``eddy`` is a subgrid-scale closure of the filtered equations, an eddy viscosity raised
into the relaxation time. ``effective`` is the effective viscosity of a homogenized
medium whose grains the grid does not resolve (``case.porous_medium``). ``shock``
is the viscosity that a flow sensor adds where the scheme cannot carry a shock.

Volume-averaging a flow through a medium leaves three unclosed terms. The sources are
[@Whitaker1986; @Whitaker1996] and the generalized model of [@Guo2002b].

- The drag of the solid on the fluid, with the permeability ``K`` and the Forchheimer
  coefficient. The ``darcy_forchheimer`` forcing law closes it.
- The porosity in the inertia and the storage.
- An **effective viscosity** ``nu_e`` in the viscous term, which is not the viscosity of
  the fluid ([@Brinkman1949]). [@Guo2002b] writes ``J = nu_e / nu`` for the ratio.

``effective`` closes the third term.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from neurde.config.collisions.entropic.entropic import LearnedStabilizerConfig
from neurde.config.variants import Variants

DYNAMIC_CLOSURES = frozenset({"dynamic_gradient_smagorinsky"})
"""The closures that find their constant from the flow."""


class EddyConfig(BaseModel):
    """A subgrid-scale closure of the LBM (``neurde/solver/lbm/subgrid/eddy``)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    # Which eddy-viscosity closure: the name it registers under with
    # ``register_eddy_closure`` (the lattice step) or ``register_gradient_operator`` (both
    # steps). The solver checks the name against what is registered when it builds the
    # closure, so a closure of a plugin is a name too. A ``dynamic_gradient_smagorinsky``
    # closure states no ``constant``, and every other closure needs one.
    type: str
    constant: float | None = Field(default=None, gt=0.0)
    """
    The constant ``C`` of the closure.

    The eddy viscosity is ``(C dx)^2 D``. The filter width is the grid spacing, and
    ``D`` is the differential operator of the closure, a frequency. For ``smagorinsky``
    it is the strain rate ``|S|`` and ``C`` is ``C_s``. For ``wale`` it is the WALE
    operator and ``C`` is ``C_w``. For ``vreman`` it is Vreman's operator and ``C`` is
    ``C_v``, with ``C_v^2 = 2.5 C_s^2``. For ``sigma`` it is the singular-value operator
    and ``C`` is ``C_sigma``. A closure of a plugin defines ``D`` and reads ``C`` as it
    states.

    A dynamic closure finds its own constant from the flow and states none.
    """

    @model_validator(mode="after")
    def _a_closure_has_a_constant_unless_it_finds_its_own(self) -> EddyConfig:
        dynamic = self.type in DYNAMIC_CLOSURES
        if dynamic and self.constant is not None:
            raise ValueError(
                f"eddy: {self.type} finds its constant from the flow, so it takes none"
            )
        if not dynamic and self.constant is None:
            raise ValueError(f"eddy: {self.type} needs a constant")
        return self

    @property
    def static_constant(self) -> float:
        """The constant of a closure that has one (every one but a dynamic closure)."""
        assert self.constant is not None
        return self.constant


class EffectiveViscosityConfigBase(BaseModel):
    """The field that every effective-viscosity config has: the tag that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which closure: the tag of the model that reads the block."""


EFFECTIVE_VISCOSITY_CONFIGS = Variants(
    "effective viscosity", EffectiveViscosityConfigBase
)
"""The models of ``case.subgrid.effective`` by ``type``: a closure registers its own."""


@EFFECTIVE_VISCOSITY_CONFIGS.register
class BruggemanEffectiveViscosity(EffectiveViscosityConfigBase):
    """
    The viscosity of the fluid scaled by a power of the porosity of the cell.

    The law is ``nu_e = nu eps^-exponent``, so
    ``tau = 1/2 + (tau_0 - 1/2) eps^-exponent``. It is the effective-medium estimate
    ([@Bruggeman1935]) for an effective transport coefficient, applied to the viscous
    term. ``eps^-1/2`` is the tortuosity correction of a diffusivity.

    The law is a modelling choice and not a derivation. The Brinkman equation itself
    describes the flow only through a dilute solid ([@Durlofsky1987]).
    """

    # The tag that selects this config in ``EFFECTIVE_VISCOSITY_CONFIGS``.
    type: Literal["bruggeman"] = "bruggeman"
    porosity_observable: str = "porosity"
    """The observable that carries the fluid volume fraction of a cell."""
    # The power of the porosity in ``nu_e = nu eps^-exponent``. The default 0.5 is the
    # tortuosity correction of a diffusivity.
    exponent: float = Field(default=0.5, gt=0.0)
    porosity_floor: float = Field(default=1e-3, gt=0.0, le=1.0)
    """
    The smallest fluid fraction at which the law applies.

    ``eps = 0`` in a blocked cell would give an infinite viscosity. A roundoff floor
    would be amplified by the exponent. The floor is an algorithm threshold and not a
    dtype guard.
    """


@EFFECTIVE_VISCOSITY_CONFIGS.register
class TauNetEffectiveViscosity(LearnedStabilizerConfig, EffectiveViscosityConfigBase):
    """
    A learned viscosity ratio.

    The relaxation time is ``tau = 1/2 + (tau_0 - 1/2) exp(net)``. The net learns the
    log of the ratio, so ``tau > 1/2`` by construction and ``net = 0`` is the physical
    ``tau_0``. The last layer starts at zero.

    The model does not read the ``alpha_*`` fields of a learned stabilizer, because
    there is no ``alpha``. A kernel above 1 reads the features of the neighbours, which
    a decomposed domain does not exchange.
    """

    # The tag that selects this config in ``EFFECTIVE_VISCOSITY_CONFIGS``.
    type: Literal["tau_net"] = "tau_net"
    layer_widths: list[int] = Field(default_factory=lambda: [-1, 32, 32, 1])
    """
    The convolution widths.

    A leading -1 is the input channel count, and the last is 1.
    """
    # The convolution kernel size, in cells. An int serves every layer, and a list gives
    # one size per layer.
    kernel_size: int | list[int] = 3
    # The name of the activation between the convolutions. The last convolution has
    # none.
    activation: str = "gelu"
    log_clamp: float = Field(default=15.0, gt=0.0)
    """
    The clamp ``+-log_clamp`` on the log ratio, applied before ``exp``.

    The clamp only guards overflow. ``exp(15)`` is 3e6.
    """

    @model_validator(mode="after")
    def _one_log_ratio_channel(self) -> TauNetEffectiveViscosity:
        if self.layer_widths[-1] != 1:
            raise ValueError(
                f"effective_viscosity.layer_widths ends in 1 (one log-ratio channel), "
                f"got {self.layer_widths}"
            )
        return self


EffectiveViscosityConfig = Annotated[
    SerializeAsAny[EffectiveViscosityConfigBase],
    BeforeValidator(EFFECTIVE_VISCOSITY_CONFIGS.validate),
]
"""The ``effective`` block: the model that its ``type`` selects among
:data:`EFFECTIVE_VISCOSITY_CONFIGS`, which the built-in ones fill and a plugin adds
to."""


class ShockViscosityConfigBase(BaseModel):
    """The field that every shock-viscosity config has: the tag that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which sensor: the tag of the model that reads the block."""


SHOCK_VISCOSITY_CONFIGS = Variants("shock viscosity", ShockViscosityConfigBase)
"""The sensors of ``case.subgrid.shock`` by ``type``; a sensor registers itself."""


@SHOCK_VISCOSITY_CONFIGS.register
class PressureSensor(ShockViscosityConfigBase):
    """The shock viscosity that the curvature of the pressure switches on."""

    # The tag that selects this config in ``SHOCK_VISCOSITY_CONFIGS``.
    type: Literal["pressure_sensor"] = "pressure_sensor"
    # s_c: the viscosity that the sensor adds, in cells squared per step
    # ([@Lerogeron2025, Eq. A6]). 0 is no shock viscosity.
    coefficient: float = Field(ge=0.0)


@SHOCK_VISCOSITY_CONFIGS.register
class DucrosSensor(ShockViscosityConfigBase):
    """The shock viscosity in compressions, which vortical flow switches off."""

    # The tag that selects this config in ``SHOCK_VISCOSITY_CONFIGS``.
    type: Literal["ducros_sensor"] = "ducros_sensor"
    # C_beta ([@Jain2024, Eq. 15]): the viscosity per unit of the
    # dilatation's r-th derivative, in cells.
    coefficient: float = Field(ge=0.0)
    # a ([@Jain2024, Eq. 16]): how many times the enstrophy weighs against the dilatation squared
    # before the sensor turns off.
    vorticity_weight: float = Field(default=100.0, gt=0.0)
    # r ([@Jain2024, Eq. 15]): the order of the derivative of the dilatation.
    order: Literal[1, 2] = 1


ShockConfig = Annotated[
    SerializeAsAny[ShockViscosityConfigBase],
    BeforeValidator(SHOCK_VISCOSITY_CONFIGS.validate),
]
"""The ``shock`` block: the sensor that its ``type`` selects among
:data:`SHOCK_VISCOSITY_CONFIGS`, which the built-in ones fill and a plugin adds
to."""


class SubgridConfig(BaseModel):
    """
    The closures that a case states for what its grid does not resolve.

    An absent closure means none.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    eddy: EddyConfig | None = None
    """A subgrid-scale closure on top of the collision."""
    effective: EffectiveViscosityConfig | None = None
    """The effective viscosity of a homogenized medium: absent means the fluid's own."""
    shock: ShockConfig | None = None
    """The viscosity a flow sensor adds at a shock: absent means none."""


def require_isothermal_population(
    subject: str, *, physics: str, supported: bool
) -> None:
    """
    Refuse a physics that is not one isothermal population.

    *subject* takes the stress of the populations as ``-2 rho theta tau S``. That
    relation holds for a single isothermal population alone ([@Malaspinas2012, Sec. 5.2]).

    Args:
        subject: The name of the closure that needs the relation, for the error message.
        physics: The name of the physics, for the error message.
        supported: The ``subgrid_eddy_viscosity`` flag of the physics.

    Raises:
        ValueError: If ``supported`` is false.
    """
    if not supported:
        raise ValueError(
            f"{subject} takes the stress of the populations as -2 rho theta tau S, "
            "the relation of a single isothermal population (Malaspinas and Sagaut "
            f"2012, Sec. 5.2); {physics} is not one."
        )


def require_periodic_stencil(
    subject: str, *, periodic: bool, obstructed: bool, decomposed: bool
) -> None:
    """
    Refuse a domain on which the velocity cannot be differenced with a periodic wrap.

    *subject* takes a periodic domain without obstacles and undecomposed.

    Args:
        subject: The name of the closure that differences the velocity, for the error
            message.
        periodic: Whether the domain is periodic.
        obstructed: Whether the domain has obstacles.
        decomposed: Whether the domain is decomposed over ranks.

    Raises:
        ValueError: If the domain is decomposed, has obstacles or is not periodic.
    """
    if decomposed or obstructed or not periodic:
        raise ValueError(
            f"{subject} differences the velocity with a periodic wrap: it takes a "
            "periodic domain, without obstacles and undecomposed."
        )
