# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the forcing-term configs and FORCING_CONFIGS, the registry of them.

``ForcingTermConfig`` selects a config by ``type`` among the models that
``FORCING_CONFIGS`` holds. The built-in terms are linear, random modes, uniform energy,
constant, Darcy-Forchheimer, multipole sources and sum. A project adds a law by
registering its config here, beside its class in :mod:`neurde.forcing.registry`. A config
that extends ``LeafForcingTerm`` may also be a term of a sum. This file is separate
because each law in :mod:`neurde.forcing.laws` imports its config and
``neurde.config.physics.base`` embeds the block.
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

from neurde.config.common.sources import MultipoleSourceConfig
from neurde.config.variants import Variants

ForceCentering = Literal[
    "explicit",
    "midpoint",
    "trapezoid",
    "trapezoid_corrector",
    "characteristic",
]
"""
How DUGKS centers a population force in time across a step.

The LBM has no such choice and refuses a stated value.
"""


class ForcingTermConfigBase(BaseModel):
    """The field that every forcing-term config has: the tag that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    type: str
    """Which law: the tag of the model that reads the block."""


FORCING_CONFIGS = Variants("forcing term", ForcingTermConfigBase)
"""The models of a ``forcing_term`` by ``type``: a law registers its own."""


class CenteredForcingTermConfig(ForcingTermConfigBase):
    """
    A forcing-term config that states how a finite-volume step centers its force.

    A multipole source puts a mass source and a stress on the grid and has its own
    application, so it does not extend this class.
    """

    # How a finite-volume step centers the force in time across a step. ``None`` takes the
    # centering of the solver, ``explicit``. The LBM refuses a stated value. It stays
    # out of the ``exclude_none`` physics hash when unset.
    force_centering: ForceCentering | None = None


class LeafForcingTerm(CenteredForcingTermConfig):
    """
    The marker of a law that adds to the momentum (or energy) equation.

    A config that extends it can be a term of a ``sum``. A term does not state
    ``force_centering``, because the sum centers the total force once.
    """


LEAF_FORCING_CONFIGS = FORCING_CONFIGS.subset("forcing term of a sum", LeafForcingTerm)
"""The models of ``FORCING_CONFIGS`` that can be a term of a ``sum``, by ``type``."""

LinearForcingRatePolicy = Literal[
    "constant",
    "k_feedback",
    "bassenne",
    "component_bassenne",
]


@FORCING_CONFIGS.register
class LinearForcingTermConfig(LeafForcingTerm):
    """
    The linear forcing of homogeneous isotropic turbulence (HIT).

    ``rate`` is in the active solver time frame. ``solenoidal`` projects the force onto
    divergence-free modes each step. That reproduces what an incompressible spectral
    solver does through its pressure step. Without it, this feedback law amplifies
    acoustic modes. See ``LinearForcingTerm``.

    References:
        - [@Lundgren2003]: the linear forcing.
        - [@Rosales2005]: the physical-space implementation and its convergence.
        - [@Valino2010]: the linear forcing in a lattice Boltzmann method.
        - [@Bassenne2016]: the constant-energetics forcing.
        - [@Carroll2013]: the modification of the physical-space velocity forcing.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["linear"] = "linear"
    # The rate ``r`` in the force ``carrier * r * (u - mean(u))``, in inverse time of
    # the active solver time frame. ``rate_policy`` sets how the law uses it.
    rate: float = Field(gt=0.0)
    # Optional so that omitting it stays out of the ``exclude_none`` physics
    # hash and leaves existing dataset identities unchanged.
    rate_policy: LinearForcingRatePolicy | None = None
    # Target turbulent kinetic energy per unit mass, ``K = 1/2 <u_i' u_i'>``.
    # Required for adaptive policies unless ``target_u_rms`` is set instead.
    target_kinetic_energy: float | None = Field(default=None, gt=0.0)
    # Single-component rms target. The config converts it to ``target_kinetic_energy`` as
    # ``(D/2) * target_u_rms^2`` for spatial dimension ``D``.
    target_u_rms: float | None = Field(default=None, gt=0.0)
    # Bassenne proportional gain ``G``. When omitted, the default is
    # ``FORCING_BASSENNE_DEFAULT_GAIN`` (see ``neurde.constants``).
    gain: float | None = Field(default=None, gt=0.0)
    # Optional override for the Bassenne integral time ``t_inf = u'^2 / eps``.
    integral_time: float | None = Field(default=None, gt=0.0)
    # Optional so that omitting it stays out of the ``exclude_none`` physics
    # hash and leaves existing dataset identities unchanged.
    solenoidal: bool | None = None

    @model_validator(mode="after")
    def _validate_adaptive_policy_targets(self) -> LinearForcingTermConfig:
        policy = self.rate_policy or "constant"
        if policy == "constant":
            return self
        if self.target_kinetic_energy is None and self.target_u_rms is None:
            raise ValueError(
                f"linear forcing rate_policy={policy!r} requires "
                "target_kinetic_energy or target_u_rms."
            )
        return self


@FORCING_CONFIGS.register
class RandomModesForcingTermConfig(LeafForcingTerm):
    """
    A random, divergence-free acceleration of low wavenumber.

    ``correlation_time`` is in the active solver time. ``variance`` is the stationary
    acceleration-squared variance of each real, unprojected Fourier coefficient.
    ``maximum_mode`` is the cutoff radius in integer Fourier-index space.

    References:
        - [@Uhlenbeck1930]: the Ornstein-Uhlenbeck process.
        - [@Eswaran1988]: the stochastic forcing of turbulence.
        - [@Chouippe2015]: the stochastic forcing with particles.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["random_modes"] = "random_modes"
    # The seed of the random draws. Each draw keys on ``(seed, step, batch)``, so a
    # rejected retry repeats its draw.
    seed: int = Field(ge=0, strict=True)
    # The correlation time of the Ornstein-Uhlenbeck coefficients, in the active solver
    # time.
    correlation_time: float = Field(gt=0.0)
    # The stationary acceleration-squared variance of each real Fourier coefficient,
    # before the solenoidal projection.
    variance: float = Field(gt=0.0)
    # The cutoff radius in integer Fourier-index space. The law raises when it reaches
    # the Nyquist mode of any axis.
    maximum_mode: float = Field(gt=0.0)


@FORCING_CONFIGS.register
class UniformEnergyForcingTermConfig(LeafForcingTerm):
    """
    A constant source ``rate`` in the energy equation, the same in every cell.

    The finite-volume step applies the law on ``compressible_fluids``. The LBM
    refuses it.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["uniform_energy"] = "uniform_energy"
    # The energy source of every cell, the same everywhere. The law returns it unchanged
    # as the ``energy`` entry of the source dict.
    rate: float


@FORCING_CONFIGS.register
class ConstantForcingTermConfig(LeafForcingTerm):
    """
    A body force per unit mass that is uniform in space and time.

    This is the textbook Guo-Zheng-Shi case. A quiescent periodic fluid under a constant
    acceleration ``force`` gains ``force`` of velocity per unit time. The law is
    therefore the end-to-end check of the force application.

    References:
        - [@Guo2002a]: the Guo forcing term.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["constant"] = "constant"
    # One component per spatial axis, in the active solver time frame.
    force: list[float] = Field(min_length=1, max_length=3)


@FORCING_CONFIGS.register
class DarcyForchheimerForcingTermConfig(LeafForcingTerm):
    """
    The drag of a homogenized porous medium on the flow through it.

    The law is Darcy's linear law plus Forchheimer's quadratic law, on the porosity
    ``eps`` of the cell (``porous_medium``). With ``u`` the volume-averaged velocity,
    the law is the acceleration

    ``F = -(eps nu / K) u - (eps F_eps / sqrt(K)) |u| u + eps G``.

    The permeability is the Kozeny-Carman one, ``K = eps^3 d^2 / (C (1 - eps)^2)`` for
    grains of diameter ``d``. The inertial coefficient is Ergun's,
    ``F_eps = 1.75 / sqrt(150 eps^3)``. ``nu`` is the viscosity of the fluid, taken from
    the physics. A closure that scales the viscous transport of the medium
    (``subgrid.effective: bruggeman``) therefore composes with the law. ``G`` is an
    optional uniform driving acceleration. A ``sum`` adds any other law.

    ``grain_diameter`` is in cells, because the solver applies a body force in lattice
    units.

    The drag follows the velocity stiffly, so a finite-volume step takes only the ``explicit``
    ``force_centering`` with it.

    References:
        - [@Guo2002b, Eqs. 2-4]: the law and its two coefficients.
        - [@Rehman2024]: the constant, 180 by Carman, 150 by Ergun.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["darcy_forchheimer"] = "darcy_forchheimer"
    grain_diameter: float = Field(gt=0.0)
    """The diameter of the grains of the medium, in cells."""
    kozeny_constant: float = Field(default=150.0, gt=0.0)
    """
    The constant ``C`` of the permeability.

    150 is Ergun's value, which the inertial coefficient pairs with. 180 is Carman's
    value.
    """
    forchheimer: bool = True
    """
    Whether the quadratic drag acts.

    ``False`` gives Darcy's law alone.
    """
    porosity_floor: float = Field(default=1.0e-3, gt=0.0, le=1.0)
    """
    The lowest porosity that a cell takes.

    A cell below it takes this value. A blocked cell then has a large finite drag. The
    half step of the drag holds its flow at rest.
    """
    force: list[float] | None = Field(default=None, min_length=1, max_length=3)
    """``G``, one component per axis, in the active solver time frame."""


@FORCING_CONFIGS.register
class MultipoleSourcesForcingTermConfig(ForcingTermConfigBase):
    """
    Time-harmonic mass, force and stress sources: monopoles, dipoles and quadrupoles.

    This is the continuum law behind the lattice Boltzmann source terms of [@Xiao2025].
    It returns the right-hand sides of ``d rho / dt = q`` and
    ``d(rho u) / dt = ... + F + q u + G``. A physics whose single isothermal population
    carries them applies them with the Guo kernel. Those physics are ``acoustic`` and
    ``weakly_compressible_isothermal_fluids``.

    References:
        - [@Xiao2025]: the lattice Boltzmann source terms of the multipoles.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["multipole_sources"] = "multipole_sources"
    # The monopole, dipole and quadrupole sources that the law sums. At least one. A
    # driven source needs a ``control_id``.
    sources: list[MultipoleSourceConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_control_ids(self) -> MultipoleSourcesForcingTermConfig:
        """A driven source is found by its id, so ids are unique and a drive has one."""
        ids = [s.control_id for s in self.sources if s.control_id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError(f"source control_ids must be unique; got {ids}")
        for index, source in enumerate(self.sources):
            if source.drive and source.control_id is None:
                raise ValueError(
                    f"sources[{index}] has a drive block but no control_id; a driver "
                    "names the source it moves, so the id is what the binding targets"
                )
        return self


LeafForcingTermConfig = Annotated[
    SerializeAsAny[ForcingTermConfigBase],
    BeforeValidator(LEAF_FORCING_CONFIGS.validate),
]
"""
A law that can be a term of a sum.

It adds to the momentum (or energy) equation. The model is the one that its ``type``
selects among :data:`LEAF_FORCING_CONFIGS`.
"""


@FORCING_CONFIGS.register
class SumForcingTermConfig(CenteredForcingTermConfig):
    """
    Several forcing laws that act together.

    Their sources add, on the LBM and on the finite-volume solver. ``force_centering`` chooses how the one
    total force is centered across a step. A sum therefore states it and a term does
    not. A multipole source is not a term. It puts a mass source and a stress on the
    grid and has its own application.

    A runtime-control binding ``forcing.params.<knob>`` names the term that has the
    knob. The binding is refused when two terms have it.
    """

    # The tag that selects this config in ``FORCING_CONFIGS``.
    type: Literal["sum"] = "sum"
    # The laws that act together. At least two, and no term states ``force_centering``.
    terms: list[LeafForcingTermConfig] = Field(min_length=2)

    @model_validator(mode="after")
    def _the_sum_states_how_the_total_is_centered(self) -> SumForcingTermConfig:
        for index, term in enumerate(self.terms):
            if isinstance(term, LeafForcingTerm) and term.force_centering is not None:
                raise ValueError(
                    f"terms[{index}] ({term.type}) states force_centering: the total "
                    "force is centered once, so a sum states it, not a term"
                )
        return self


ForcingTermConfig = Annotated[
    SerializeAsAny[ForcingTermConfigBase],
    BeforeValidator(FORCING_CONFIGS.validate),
]
"""The ``forcing_term`` block: the model that its ``type`` selects among
:data:`FORCING_CONFIGS`, which the built-in laws fill and a plugin adds to."""
